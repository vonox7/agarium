use crate::math::V2;
use crate::world::Body;

/// Inclusive bucket range.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

#[inline]
fn range(cell: f32, dim: usize, min: V2, max: V2) -> Range {
    let inv = 1.0 / cell;
    let c = |v: f32| ((v * inv).max(0.0) as usize).min(dim - 1);
    Range { x0: c(min.x), y0: c(min.y), x1: c(max.x), y1: c(max.y) }
}

/// Uniform grid over moving bodies, rebuilt every tick with a counting sort
/// (two passes, no per-bucket allocations). Bodies are inserted by center only;
/// queries widen their rectangle by the largest radius when they need overlap.
#[derive(Clone, Debug)]
pub struct BodyGrid {
    pub cell: f32,
    pub dim: usize,
    starts: Vec<u32>,
    items: Vec<u32>,
    cursor: Vec<u32>,
    pub max_radius: f32,
}

impl BodyGrid {
    pub fn new(world: f32, cell: f32) -> Self {
        let dim = ((world / cell).ceil() as usize).max(1);
        BodyGrid { cell, dim, starts: vec![0; dim * dim + 1], items: Vec::new(), cursor: Vec::new(), max_radius: 0.0 }
    }

    #[inline]
    fn bucket_of(&self, p: V2) -> usize {
        let inv = 1.0 / self.cell;
        let x = ((p.x * inv).max(0.0) as usize).min(self.dim - 1);
        let y = ((p.y * inv).max(0.0) as usize).min(self.dim - 1);
        y * self.dim + x
    }

    pub fn build(&mut self, bodies: &[Body]) {
        let nb = self.dim * self.dim;
        self.starts.clear();
        self.starts.resize(nb + 1, 0);
        self.max_radius = 0.0;
        for b in bodies.iter().filter(|b| b.alive) {
            let k = self.bucket_of(b.pos);
            self.starts[k + 1] += 1;
            if b.radius > self.max_radius {
                self.max_radius = b.radius;
            }
        }
        for i in 0..nb {
            self.starts[i + 1] += self.starts[i];
        }
        self.cursor.clear();
        self.cursor.extend_from_slice(&self.starts[..nb]);
        self.items.clear();
        self.items.resize(self.starts[nb] as usize, 0);
        for (i, b) in bodies.iter().enumerate() {
            if b.alive {
                let k = self.bucket_of(b.pos);
                let c = &mut self.cursor[k];
                self.items[*c as usize] = i as u32;
                *c += 1;
            }
        }
    }

    #[inline]
    pub fn range(&self, min: V2, max: V2) -> Range {
        range(self.cell, self.dim, min, max)
    }

    #[inline]
    pub fn bucket(&self, x: usize, y: usize) -> &[u32] {
        let k = y * self.dim + x;
        &self.items[self.starts[k] as usize..self.starts[k + 1] as usize]
    }

    /// Calls `f` with every body index whose center lies in buckets touching [min, max].
    #[inline]
    pub fn for_each(&self, min: V2, max: V2, mut f: impl FnMut(usize)) {
        let r = self.range(min, max);
        for y in r.y0..=r.y1 {
            for x in r.x0..=r.x1 {
                for &i in self.bucket(x, y) {
                    f(i as usize);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Pellet {
    pub pos: V2,
    pub color: u8,
}

/// Pellets live directly in their bucket. They never move, so the grid is
/// never rebuilt: eating is a `retain` on a few small buckets.
#[derive(Clone, Debug)]
pub struct PelletGrid {
    pub cell: f32,
    pub dim: usize,
    pub buckets: Vec<Vec<Pellet>>,
    pub count: u32,
}

impl PelletGrid {
    pub fn new(world: f32, cell: f32) -> Self {
        let dim = ((world / cell).ceil() as usize).max(1);
        PelletGrid { cell, dim, buckets: vec![Vec::new(); dim * dim], count: 0 }
    }

    pub fn insert(&mut self, p: Pellet) {
        let r = range(self.cell, self.dim, p.pos, p.pos);
        self.buckets[r.y0 * self.dim + r.x0].push(p);
        self.count += 1;
    }

    #[inline]
    pub fn range(&self, min: V2, max: V2) -> Range {
        range(self.cell, self.dim, min, max)
    }

    #[inline]
    pub fn for_each<'s>(&'s self, min: V2, max: V2, mut f: impl FnMut(&'s Pellet)) {
        let r = self.range(min, max);
        for y in r.y0..=r.y1 {
            let row = y * self.dim;
            for x in r.x0..=r.x1 {
                for p in &self.buckets[row + x] {
                    if p.pos.x >= min.x && p.pos.x <= max.x && p.pos.y >= min.y && p.pos.y <= max.y {
                        f(p);
                    }
                }
            }
        }
    }
}
