// terrain_1211: loads one Minecraft version's worldgen registry data (JSON in a
// Mojang server jar) through Calcite's own registries/codecs, installs it as the
// worldgen tables, then runs the overworld noise fill for the square
// 0..size x 0..size (seed 12345 by default — the same square mc-hyper's Java
// DensityBench times) and reports median build_terrain ns/chunk on this core.
//
//   cargo run --release -p calcite-worldgen --example terrain_1211 -- \
//       --jar <server-1.21.1-...>.jar [--dump <file>] [--seed 12345] [--size 32]
//       [--repeats 3] [--warmup 1]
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
use calcite_registries::{File, Source, WORLD_REGISTRIES, load, plain_text};
use calcite_worldgen::biome_manager::obfuscate_seed;
use calcite_worldgen::definition::settings;
use calcite_worldgen::{BiomeSource, CachedBiomes, CarverBiomes, LastResult, NoiseGenerator, NoiseGrid, ParameterList, ProtoChunk, RandomState};

const MIN_Y: i32 = -64;
const HEIGHT: i32 = 384;

/// A registries Source backed by the data/<namespace>/<folder>/*.json files of a
/// Mojang server jar, mirroring VanillaSource over calcite-data's pack files.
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
        let mut found: Vec<(String, String, String)> = Vec::new(); // (sort path, namespace, entry)
        for entry in self.archive.entries() {
            if entry.is_directory() {
                continue;
            }
            let Some(rest) = entry.name.strip_prefix("data/") else { continue };
            let Some((namespace, path)) = rest.split_once('/') else { continue };
            if !path.starts_with(folder) || !path[folder.len()..].starts_with('/') {
                continue;
            }
            found.push((path.to_owned(), namespace.to_owned(), entry.name.clone()));
        }
        found.sort();
        found
            .into_iter()
            .map(|(_, namespace, entry_name)| {
                let entry = self.archive.entry(&entry_name).expect("listed above");
                let relative = entry_name
                    .strip_prefix("data/")
                    .unwrap()
                    .split_once('/')
                    .unwrap()
                    .1
                    .strip_prefix(&format!("{folder}/"))
                    .unwrap();
                let text = self
                    .archive
                    .read(entry)
                    .map(|bytes| String::from_utf8(bytes).unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()))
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
    let registries = match load(&source, &WORLD_REGISTRIES, plain_text) {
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
                WORLD_REGISTRIES.len(),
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
    calcite_worldgen::tables::install(&registries);

    let settings = settings("minecraft:overworld").expect("the overworld settings exist in the loaded data");
    let state = RandomState::new(seed, settings);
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
