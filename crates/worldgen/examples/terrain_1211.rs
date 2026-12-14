// terrain_1211: loads one Minecraft version's worldgen registry data (JSON in a
// Mojang server jar) through Calcite's own registries/codecs, installs it as the
// worldgen tables, then runs the overworld noise fill for the square
// 0..size x 0..size (seed 12345 by default — the same square mc-hyper's Java
// DensityBench times) and reports median build_terrain ns/chunk on this core.
//
//   cargo run --release -p calcite-worldgen --example terrain_1211 -- \
//       --jar <server-1.21.1-...>.jar [--dump <file>] [--seed 12345] [--size 32]
//       [--repeats 3] [--warmup 1] [--exact]
//
// --exact evaluates density in f64 with 1.21.1 Java's operation order (the default
// f32 pipeline mirrors 26.4's float Java and differs at density~0 boundaries).
//
// --dump writes the first timed repeat's fill in mc-hyper's dump format: one
// little-endian u16 per block position (index of the block's registry name into
// <file>.names.txt, one name per line, line N = index N, first-appearance order),
// traversal chunks x-major then z, sections bottom-to-top, then y, z, x. Compare
// with mc-hyper's tools/density/compare.ts.
//
// If the loaded registries reject the jar's data (26.4 codecs vs an older version's
// JSON), prints the grouped load errors and exits 2 without filling.

use std::collections::{BTreeMap, HashMap};
use std::io::BufWriter;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use calcite_gamefiles::zip::ZipArchive;
use calcite_registries::{File, LoadedRegistry, RegistryData, Source, Validator, WORLD_REGISTRIES, load, plain_text};
use calcite_worldgen::biome_manager::obfuscate_seed;
use calcite_worldgen::definition::settings;
use calcite_worldgen::{BiomeSource, CachedBiomes, CarverBiomes, LastResult, NoiseGenerator, NoiseGrid, ParameterList, ProtoChunk, RandomState};

const MIN_Y: i32 = -64;
const HEIGHT: i32 = 384;

/// Registries the terrain fill needs. Everything else in WORLD_REGISTRIES (features,
/// structures, enchantments, ...) is appended empty after load: tables::build requires
/// the registries' presence, but the fill never reads their entries, and several of
/// their 26.4 codecs reject 1.21.1 shapes outright.
const TERRAIN_REGISTRIES: &[&str] = &[
    "minecraft:dimension_type",
    "minecraft:worldgen/biome",
    "minecraft:worldgen/density_function",
    "minecraft:worldgen/material_condition",
    "minecraft:worldgen/material_rule",
    "minecraft:worldgen/noise",
    "minecraft:worldgen/noise_settings",
];

const EMPTY_REGISTRIES: &[&str] = &[
    // Carvers stay empty on purpose: Java's doFill (the stage being compared) does not
    // carve, and 1.21.1's carver configs do not fit 26.4's carver record anyway.
    "minecraft:worldgen/carver",
    "minecraft:worldgen/block_state_provider",
    "minecraft:worldgen/feature",
    "minecraft:worldgen/placed_feature",
    "minecraft:worldgen/processor_list",
    "minecraft:worldgen/structure",
    "minecraft:worldgen/structure_set",
    "minecraft:worldgen/template_pool",
];

fn terrain_subset() -> &'static [RegistryData] {
    let owned: Vec<RegistryData> = WORLD_REGISTRIES
        .iter()
        .filter(|data| TERRAIN_REGISTRIES.contains(&data.name))
        .map(|data| RegistryData { validator: Validator::None, ..*data })
        .collect();
    Box::leak(owned.into_boxed_slice())
}

/// A registries Source backed by the data/<namespace>/<folder>/*.json files of a
/// Mojang server jar, mirroring VanillaSource over calcite-data's pack files. 1.21.1
/// JSON is normalized to the shapes 26.4's codecs expect (field renames, the settings
/// aquifers/router restructure, biome carvers, dimension_type's new field).
struct JarSource {
    archive: ZipArchive,
}

impl JarSource {
    fn open(path: &Path) -> Result<JarSource, String> {
        Ok(JarSource { archive: ZipArchive::open(path)? })
    }
}

impl Source for JarSource {
    fn files(&self, folder: &str) -> Vec<File> {
        // 1.21.1 named the carver registry's folder configured_carver.
        let folders: &[&str] = if folder == "worldgen/carver" { &[folder, "worldgen/configured_carver"] } else { &[folder] };
        let mut found: Vec<(String, String, String)> = Vec::new(); // (sort path, namespace, entry)
        for entry in self.archive.entries() {
            if entry.is_directory() {
                continue;
            }
            let Some(rest) = entry.name.strip_prefix("data/") else { continue };
            let Some((namespace, path)) = rest.split_once('/') else { continue };
            if !folders.iter().any(|f| path.starts_with(f) && path[f.len()..].starts_with('/')) {
                continue;
            }
            found.push((path.to_owned(), namespace.to_owned(), entry.name.clone()));
        }
        found.sort();
        found
            .into_iter()
            .map(|(_, namespace, entry_name)| {
                let entry = self.archive.entry(&entry_name).expect("listed above");
                let path = entry_name.strip_prefix("data/").unwrap().split_once('/').unwrap().1;
                let relative = folders
                    .iter()
                    .find_map(|f| path.strip_prefix(&format!("{f}/")))
                    .expect("listed above");
                let stem = relative.strip_suffix(".json").unwrap_or(relative);
                let text = self
                    .archive
                    .read(entry)
                    .map(|bytes| String::from_utf8(bytes).unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()))
                    .map(|text| normalize(folder, stem, text))
                    .map_err(|error| error.to_string());
                File { id: format!("{namespace}:{relative}"), pack: "vanilla-jar".to_owned(), known: None, text }
            })
            .collect()
    }

    fn tag_exists(&self, registry: &str, tag: &str) -> bool {
        let Some((namespace, path)) = tag.split_once(':') else { return false };
        let folder = registry.strip_prefix("minecraft:").unwrap_or(registry);
        self.archive.entry(&format!("data/{namespace}/tags/{folder}/{path}.json")).is_some()
    }
}

/// 1.21.1 density-function field names -> 26.4's, recursively ("type"-bearing objects).
fn rename_density_keys(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            if map.contains_key("type") {
                // shift_a/b/shift take a noise reference in their "argument" field.
                let type_name = map.get("type").and_then(serde_json::Value::as_str).unwrap_or("").to_owned();
                if matches!(type_name.as_str(), "minecraft:shift_a" | "minecraft:shift_b" | "minecraft:shift") {
                    if let Some(v) = map.remove("argument") {
                        map.insert("noise".to_owned(), v);
                    }
                }
                for (old, new) in [("argument1", "left"), ("argument2", "right"), ("argument", "input")] {
                    if let Some(v) = map.remove(old) {
                        map.insert(new.to_owned(), v);
                    }
                }
                // 1.21.1's y_clamped_gradient is 26.4's gradient on the y axis with
                // clamp_to_edge tiling: Mth.clampedMap(y, from_y, to_y, ...) either way.
                if map.get("type").and_then(serde_json::Value::as_str) == Some("minecraft:y_clamped_gradient") {
                    map.insert("type".to_owned(), serde_json::Value::String("minecraft:gradient".to_owned()));
                    map.insert("axis".to_owned(), serde_json::Value::String("y".to_owned()));
                    for old in ["from_y", "to_y"] {
                        if let Some(v) = map.remove(old) {
                            map.insert(old.replace("_y", "_coordinate"), v);
                        }
                    }
                }
            }
            for v in map.values_mut() {
                rename_density_keys(v);
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(rename_density_keys),
        _ => {}
    }
}

/// 1.21.1 NormalNoise parameters {"amplitudes": [...], "firstOctave": k} -> 26.4's
/// legacy-normalized shape. With base_amplitude 1 and amplitude_modifiers = amplitudes,
/// Calcite's octave stack (parity normalization (1/6)/expectedDeviation(span), per-octave
/// factor pow2(n-1)/(pow2(n)-1) halving) reproduces 1.21.1's PerlinNoise + valueFactor.
fn normalize_noise_params(value: &mut serde_json::Value) {
    use serde_json::Value;
    match value {
        Value::Object(map) => {
            if map.contains_key("amplitudes") && map.contains_key("firstOctave") {
                let amplitudes = map.remove("amplitudes").unwrap_or(Value::Null);
                let count = amplitudes.as_array().map_or(0, Vec::len);
                let octave = map.remove("firstOctave").unwrap_or(Value::Null);
                map.insert("base_octave".to_owned(), octave);
                map.insert("base_amplitude".to_owned(), serde_json::json!(1.0));
                map.insert("octave_count".to_owned(), serde_json::json!(count));
                map.insert("normalize".to_owned(), serde_json::Value::String("legacy".to_owned()));
                map.insert("amplitude_modifiers".to_owned(), amplitudes);
            }
            for v in map.values_mut() {
                normalize_noise_params(v);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(normalize_noise_params),
        _ => {}
    }
}

fn normalize(folder: &str, stem: &str, text: String) -> String {
    use serde_json::Value;
    let Ok(mut value) = serde_json::from_str::<Value>(&text) else {
        return text;
    };
    normalize_noise_params(&mut value);
    match folder {
        "worldgen/noise" => {}
        "worldgen/density_function" => rename_density_keys(&mut value),
        "worldgen/biome" => {
            if let Value::Object(map) = &mut value {
                if let Some(Value::Object(carvers)) = map.get("carvers") {
                    let mut merged = Vec::new();
                    for key in ["air", "liquid"] {
                        if let Some(Value::Array(list)) = carvers.get(key) {
                            merged.extend(list.iter().cloned());
                        }
                    }
                    map.insert("carvers".to_owned(), Value::Array(merged));
                }
            }
        }
        "dimension_type" => {
            if let Value::Object(map) = &mut value {
                map.insert("has_ender_dragon_fight".to_owned(), Value::Bool(stem == "the_end"));
            }
        }
        "worldgen/noise_settings" => {
            rename_density_keys(&mut value);
            // 1.21.1 block states {"Name": ..., "Properties": {...}} -> 26.4's {"id", "properties"}.
            fn rename_block_states(value: &mut serde_json::Value) {
                match value {
                    serde_json::Value::Object(map) => {
                        for (old, new) in [("Name", "id"), ("Properties", "properties")] {
                            if let Some(v) = map.remove(old) {
                                map.insert(new.to_owned(), v);
                            }
                        }
                        for v in map.values_mut() {
                            rename_block_states(v);
                        }
                    }
                    serde_json::Value::Array(items) => items.iter_mut().for_each(rename_block_states),
                    _ => {}
                }
            }
            rename_block_states(&mut value);
            if let Value::Object(settings) = &mut value {
                if let Some(rule) = settings.remove("surface_rule") {
                    settings.insert("material_rule".to_owned(), rule);
                }
                // The compared stage is 1.21.1's doFill, which runs before the separate
                // buildSurface step: no surface rules — the vein filler (when the
                // router carries vein functions) over the default block, matching
                // NoiseChunk's MaterialRuleList order (aquifer is handled separately).
                let default_block = settings
                    .get("default_block")
                    .and_then(|b| b.get("id"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("minecraft:stone")
                    .to_owned();
                let vein = {
                    let router = settings.get("noise_router");
                    let get = |key: &str| router.and_then(|r| r.get(key)).cloned();
                    match (get("vein_toggle"), get("vein_ridged"), get("vein_gap")) {
                        (Some(toggle), Some(ridged), Some(gap)) => Some(serde_json::json!({
                            "type": "minecraft:ore_vein_legacy",
                            "toggle": toggle,
                            "ridged": ridged,
                            "gap": gap,
                        })),
                        _ => None,
                    }
                };
                let block_rule = serde_json::json!({"type": "minecraft:block", "result_state": default_block});
                let material_rule = match vein {
                    Some(vein) => serde_json::json!({"type": "minecraft:sequence", "sequence": [vein, block_rule]}),
                    None => block_rule,
                };
                settings.insert("material_rule".to_owned(), material_rule);
                if let Some(Value::Object(mut router)) = settings.remove("noise_router") {
                    // 1.21.1 spawn_target points are Climate.ParameterPoint ranges keyed
                    // by climate name; 26.4 keys them by density-function reference.
                    // (Spawn finding only — irrelevant to the fill, but must decode.)
                    let router_ref = |key: &str| router.get(key).filter(|v| v.is_string()).cloned();
                    if let Some(Value::Array(points)) = settings.get_mut("spawn_target") {
                        for point in points.iter_mut() {
                            if let Value::Object(ranges) = point {
                                let named = [
                                    ("continentalness", router_ref("continents")),
                                    ("depth", router_ref("depth")),
                                    ("erosion", router_ref("erosion")),
                                    ("humidity", router_ref("vegetation")),
                                    ("temperature", router_ref("temperature")),
                                    ("weirdness", router_ref("ridges")),
                                    ("offset", Some(Value::String("minecraft:overworld/offset".to_owned()))),
                                ];
                                let mut mapped = serde_json::Map::new();
                                for (name, reference) in named {
                                    if let (Some(range), Some(reference)) = (ranges.remove(name), reference) {
                                        let range = match range {
                                            Value::Array(_) => range,
                                            scalar => Value::Array(vec![scalar.clone(), scalar]),
                                        };
                                        if let Value::String(id) = reference {
                                            mapped.insert(id, range);
                                        }
                                    }
                                }
                                *ranges = mapped;
                            }
                        }
                    }
                    let take = |router: &mut serde_json::Map<String, Value>, key: &str| router.remove(key).unwrap_or(Value::Null);
                    let (min_y, top, cell_height) = {
                        let noise = settings.get("noise");
                        let get = |key: &str, fallback: i64| noise.and_then(|n| n.get(key)).and_then(Value::as_i64).unwrap_or(fallback);
                        (get("min_y", -64), get("min_y", -64) + get("height", 384), get("size_vertical", 2) * 4)
                    };
                    // 1.21.1 NoiseChunk.computePreliminarySurfaceLevel: first y (stepping
                    // down from the top by cell_height) whose initial density exceeds
                    // 0.390625 — 26.4 encodes it as find_top_surface(initial - 0.390625).
                    let initial = take(&mut router, "initial_density_without_jaggedness");
                    let preliminary = serde_json::json!({
                        "type": "minecraft:find_top_surface",
                        "density": {"type": "minecraft:add", "left": initial, "right": -0.390625},
                        "upper_bound": top,
                        "lower_bound": min_y,
                        "cell_height": cell_height,
                    });
                    let chunk_surface = serde_json::json!({
                        "type": "minecraft:upscale",
                        "input": preliminary.clone(),
                        "x": {"mode": "interpolate_linear", "cell_size": 16},
                        "y": {"mode": "interpolate_linear", "cell_size": 1},
                        "z": {"mode": "interpolate_linear", "cell_size": 16},
                    });
                    // 1.21.1's deep-dark test (erosion < -0.225 && depth > 0.9), which
                    // 26.4 encodes as this exclusion function.
                    let exclusion = serde_json::json!({
                        "type": "minecraft:min",
                        "left": {"type": "minecraft:sub", "left": -0.225, "right": router.get("erosion").cloned().unwrap_or(Value::Null)},
                        "right": {"type": "minecraft:max", "left": {"type": "minecraft:sub", "left": router.get("depth").cloned().unwrap_or(Value::Null), "right": 0.9}, "right": 0.0},
                    });
                    settings.insert(
                        "noise_router".to_owned(),
                        serde_json::json!({
                            "temperature": take(&mut router, "temperature"),
                            "vegetation": take(&mut router, "vegetation"),
                            "continents": take(&mut router, "continents"),
                            "erosion": take(&mut router, "erosion"),
                            "depth": take(&mut router, "depth"),
                            "ridges": take(&mut router, "ridges"),
                            "chunk_surface_level": chunk_surface,
                            "final_density": take(&mut router, "final_density"),
                        }),
                    );
                    settings.insert(
                        "aquifers".to_owned(),
                        serde_json::json!({
                            "barrier": take(&mut router, "barrier"),
                            "fluid_level_floodedness": take(&mut router, "fluid_level_floodedness"),
                            "fluid_level_spread": take(&mut router, "fluid_level_spread"),
                            "lava": take(&mut router, "lava"),
                            "exclusion": exclusion,
                            "surface_level": preliminary,
                        }),
                    );
                }
            }
        }
        _ => {}
    }
    value.to_string()
}

fn region(source: &BiomeSource, state: &RandomState, last: &mut LastResult, [x, z]: [i32; 2]) -> Vec<ProtoChunk> {
    (0..9)
        .map(|index| {
            let mut chunk = ProtoChunk::new(x + index % 3 - 1, z + index / 3 - 1, MIN_Y, HEIGHT);
            source.create_noise_biomes(state, None, &mut chunk, last);
            chunk
        })
        .collect()
}

fn upscale(seed: i64, chunks: &mut [ProtoChunk]) {
    let center = &chunks[4];
    let [x, z] = [center.x(), center.z()];
    let grid = NoiseGrid::gather([x, z], center.min_y() >> 4, center.section_count(), |quart| {
        let slot = ((quart[2] >> 2) - z + 1) * 3 + (quart[0] >> 2) - x + 1;
        chunks[slot as usize].noise_biomes().expect("every chunk of the region has noise biomes").noise_biome(quart)
    });
    let cached = CachedBiomes::new(grid, obfuscate_seed(seed));
    chunks[4].fill_biomes(|min, _| cached.fill_section(min));
}

fn loadavg() -> String {
    match std::fs::read_to_string("/proc/loadavg") {
        Ok(text) => text.split_whitespace().take(3).collect::<Vec<_>>().join(","),
        Err(_) => "?".to_owned(),
    }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|pair| pair[0] == name).map(|pair| pair[1].clone())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let jar_path = arg(&args, "--jar").expect("--jar <server jar>");
    let seed: i64 = arg(&args, "--seed").map_or(12345, |value| value.parse().expect("--seed is a number"));
    let size: i32 = arg(&args, "--size").map_or(32, |value| value.parse().expect("--size is a number"));
    let repeats: usize = arg(&args, "--repeats").map_or(3, |value| value.parse().expect("--repeats is a number"));
    let warmup: usize = arg(&args, "--warmup").map_or(1, |value| value.parse().expect("--warmup is a number"));
    let dump_path: Option<PathBuf> = arg(&args, "--dump").map(PathBuf::from);
    assert!(size >= 1 && repeats >= 1, "bad size/repeats");

    let source = JarSource::open(Path::new(&jar_path)).unwrap_or_else(|error| panic!("cannot open {jar_path}: {error}"));
    let subset = terrain_subset();
    let registries = match load(&source, subset, plain_text) {
        Ok(registries) => registries,
        Err(errors) => {
            // Categorize each failure by its first distinguishing token so the blocker
            // list reads as codec differences, not a dump of 305 near-identical chains.
            fn signature(message: &str) -> String {
                for prefix in ["No key ", "Unknown registry key in ResourceKey[minecraft:root / "] {
                    if let Some(at) = message.find(prefix) {
                        let rest = &message[at + prefix.len()..];
                        let key: String = rest.chars().take_while(|c| !c.is_whitespace() && *c != ']').collect();
                        return format!("{prefix}{key}");
                    }
                }
                for shape in ["Not a string", "Not a number", "Not a json array", "Unbound values in registry"] {
                    if message.contains(shape) {
                        return shape.to_owned();
                    }
                }
                "other".to_owned()
            }
            let mut by_registry: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for error in &errors {
                by_registry.entry(error.registry.clone()).or_default().push(format!("{}: {}", error.element, error.exception.join(" / ")));
            }
            println!(
                "BLOCKED loading {} through Calcite's {} world registries/codecs: {} errors in {} registries",
                jar_path,
                subset.len(),
                errors.len(),
                by_registry.len()
            );
            for (registry, messages) in &by_registry {
                let folder = registry.strip_prefix("minecraft:").unwrap_or(registry);
                let total = if registry == "minecraft:root" { 0 } else { source.files(folder).len() };
                let mut buckets: BTreeMap<String, usize> = BTreeMap::new();
                for message in messages {
                    *buckets.entry(signature(message)).or_default() += 1;
                }
                let detail = buckets.iter().map(|(sig, n)| format!("{sig} x{n}")).collect::<Vec<_>>().join("; ");
                println!("registry {registry}: {} errors{} [{detail}]", messages.len(), if total > 0 { format!(" of {total} entries") } else { String::new() });
                if let Some(message) = messages.first() {
                    println!("  first: {}…", message.get(..400.min(message.len())).unwrap_or(message));
                }
                for bucket in buckets.keys() {
                    if let Some(example) = messages.iter().find(|message| signature(message) == *bucket) {
                        if let Some(at) = example.find("Unknown registry key") {
                            let rest = &example[at..];
                            println!("  e.g. {}…", rest.get(..220.min(rest.len())).unwrap_or(rest));
                        }
                    }
                }
            }
            std::process::exit(2);
        }
    };
    for registry in &registries {
        if registry.data.name.starts_with("minecraft:worldgen/") {
            println!("loaded {} entries={}", registry.data.name, registry.entries.len());
        }
    }
    // tables::build requires these registries present in the slice; the fill never
    // reads their entries, so append them empty rather than loading their codecs.
    let mut registries = registries;
    for name in EMPTY_REGISTRIES {
        let data = WORLD_REGISTRIES.iter().find(|data| data.name == *name).expect("a world registry");
        registries.push(LoadedRegistry { data, entries: Vec::new() });
    }
    calcite_worldgen::tables::install(&registries);

    let settings = settings("minecraft:overworld").expect("the overworld settings exist in the loaded data");
    let mut state = RandomState::new(seed, settings);
    if args.iter().any(|arg| arg == "--exact") {
        state.set_exact(true);
    }
    if args.iter().any(|arg| arg == "--probe") {
        // final_density (f32 path) at the known boundary-flip positions.
        let mut ctx = calcite_worldgen::context::SamplerContext::uncached();
        for (x, y, z) in [
            (62, 27, 332),
            (187, 72, 85),
            (208, 32, 99),
            (220, 58, 281),
            (230, 39, 88),
            (259, 101, 191),
            (288, 109, 231),
            (311, 71, 163),
            (322, 79, 161),
            (388, 34, 40),
            (384, -43, 192),
            (425, 65, 364),
            (436, 33, 108),
            (463, -46, 284),
            (511, -35, 321),
        ] {
            let v = state.sample(&mut ctx, state.final_density(), x, y, z);
            println!("probe ({x},{y},{z}) final_density_f32={v:e} bits={:08x}", v.to_bits());
        }
        return;
    }
    let generator = NoiseGenerator::new(settings);
    let list = ParameterList::preset("minecraft:overworld").expect("the overworld biome preset exists in the loaded data");
    let source = BiomeSource::MultiNoise(&list);
    let mut last = LastResult::default();
    let mut carvers = CarverBiomes::default();

    let chunks = (size * size) as usize;
    let mut fill_ns: Vec<f64> = Vec::new();
    let mut dump_ids: Vec<u16> = Vec::new();
    let mut dump_names: Vec<&'static str> = Vec::new();
    let mut dump_index: HashMap<&'static str, u16> = HashMap::new();
    for pass in 0..warmup + repeats {
        let timed = pass >= warmup;
        let capturing = timed && dump_path.is_some() && fill_ns.is_empty();
        let mut total = std::time::Duration::ZERO;
        for x in 0..size {
            for z in 0..size {
                let mut region = region(&source, &state, &mut last, [x, z]);
                upscale(seed, &mut region);
                let chunk = &mut region[4];
                let start = Instant::now();
                generator.build_terrain(&state, (&source, &mut last, &mut carvers), (None, None), chunk);
                total += start.elapsed();
                if capturing {
                    for index in 0..chunk.section_count() {
                        let section = chunk.section(index);
                        for y in 0..16 {
                            for zz in 0..16 {
                                for xx in 0..16 {
                                    let name = section.block_state(xx, y, zz).block().name();
                                    let id = *dump_index.entry(name).or_insert_with(|| {
                                        let id = dump_names.len() as u16;
                                        dump_names.push(name);
                                        id
                                    });
                                    dump_ids.push(id);
                                }
                            }
                        }
                    }
                }
            }
        }
        if timed {
            let ns = total.as_secs_f64() * 1e9 / chunks as f64;
            fill_ns.push(ns);
            println!("repeat {}: {:.1} ns/chunk loadavg={}", fill_ns.len(), ns, loadavg());
        } else {
            println!("warmup {}: done loadavg={}", pass + 1, loadavg());
        }
    }
    let mut sorted = fill_ns.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sorted[sorted.len() / 2];
    println!(
        "calcite1211 seed={} chunks={} ({}x{}) minY={} height={} warmup={} repeats={}",
        seed, chunks, size, size, MIN_Y, HEIGHT, warmup, repeats
    );
    println!("median_fill_ns_per_chunk={median:.1} loadavg={}", loadavg());
    println!("repeats_ns_per_chunk={}", fill_ns.iter().map(|ns| format!("{ns:.1}")).collect::<Vec<_>>().join(","));

    if let Some(path) = &dump_path {
        assert_eq!(dump_ids.len(), chunks * (HEIGHT as usize / 16) * 4096, "dump entry count for {} chunks", chunks);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).unwrap_or_else(|error| panic!("cannot create {}: {error}", parent.display()));
            }
        }
        let mut out = BufWriter::with_capacity(1 << 20, std::fs::File::create(path).unwrap_or_else(|error| panic!("cannot create {}: {error}", path.display())));
        for id in &dump_ids {
            out.write_all(&id.to_le_bytes()).unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
        }
        out.flush().unwrap();
        let names_path = PathBuf::from(format!("{}.names.txt", path.display()));
        let mut names = String::new();
        for name in &dump_names {
            names.push_str(name);
            names.push('\n');
        }
        std::fs::write(&names_path, names).unwrap_or_else(|error| panic!("cannot write {}: {error}", names_path.display()));
        println!("dump={} entries={} chunks={} names={} sidecar={}", path.display(), dump_ids.len(), chunks, dump_names.len(), names_path.display());
    }
}
