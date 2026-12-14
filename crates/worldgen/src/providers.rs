use crate::definition::Anchor;

#[derive(Clone, Copy, Debug)]
pub struct Generation {
    pub min_y: i32,
    pub depth: i32,
    pub sea_level: i32,
    pub cell_width: i32,
    pub cell_height: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct GeneratorShape {
    pub min_y: i32,
    pub height: i32,
    pub sea_level: i32,
    pub legacy_random_source: bool,
}

impl GeneratorShape {
    pub fn generation(&self, level_min_y: i32, level_height: i32) -> Generation {
        Generation {
            min_y: level_min_y.max(self.min_y),
            depth: level_height.min(self.height),
            sea_level: self.sea_level,
            cell_width: 4,
            cell_height: 8,
        }
    }
}

impl Generation {
    pub fn resolve(&self, anchor: Anchor) -> i32 {
        match anchor {
            Anchor::Absolute(y) => y,
            Anchor::AboveBottom(offset) => self.min_y + offset,
            Anchor::BelowTop(offset) => self.depth - 1 + self.min_y - offset,
            Anchor::RelativeToSeaLevel(offset) => self.sea_level + offset,
        }
    }
}
