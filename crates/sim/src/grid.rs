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
///
/// Each bucket also keeps the sum of its pellet positions, and so does each
/// block of `BLOCK` x `BLOCK` buckets, so far-away food can be read as one
/// lump (count at its centroid) instead of pellet by pellet: see
/// [`PelletGrid::for_each_lump`]. Sums are recomputed from the pellets on
/// every change (never added and subtracted), so they stay exact and
/// deterministic.
#[derive(Clone, Debug)]
pub struct PelletGrid {
    pub cell: f32,
    pub dim: usize,
    buckets: Vec<Vec<Pellet>>,
    /// Per bucket: sum of pellet positions.
    sums: Vec<V2>,
    /// Per block: sum of pellet positions and count.
    blocks: Vec<(V2, u32)>,
    bdim: usize,
    pub count: u32,
}

/// Buckets per block side (for lumping far food).
const BLOCK: usize = 4;
/// A bucket (block) is read as one lump when it is at least this many bucket
/// (block) sizes away from the asking point. Then a lump spans less than
/// ~40° as seen from there, and its centroid stands in well for its pellets
/// (the food sum stays within ~0.1% of the exact one).
/// A far bucket on the edge of the view counts when its centroid is in view.
const LUMP_DIST: f32 = 1.5;

impl PelletGrid {
    pub fn new(world: f32, cell: f32) -> Self {
        let dim = ((world / cell).ceil() as usize).max(1);
        let bdim = dim.div_ceil(BLOCK);
        PelletGrid { cell, dim, buckets: vec![Vec::new(); dim * dim], sums: vec![V2::ZERO; dim * dim], blocks: vec![(V2::ZERO, 0); bdim * bdim], bdim, count: 0 }
    }

    pub fn insert(&mut self, p: Pellet) {
        let r = range(self.cell, self.dim, p.pos, p.pos);
        self.buckets[r.y0 * self.dim + r.x0].push(p);
        self.count += 1;
        self.refresh(r.x0, r.y0);
    }

    /// Removes every pellet strictly inside the circle; returns how many.
    pub fn eat_circle(&mut self, pos: V2, r: f32) -> usize {
        let r2 = r * r;
        let rg = self.range(pos - V2::new(r, r), pos + V2::new(r, r));
        let mut eaten = 0usize;
        for gy in rg.y0..=rg.y1 {
            // Distance from the circle's center to this row of buckets, whose
            // rectangles are widened by 1 (a pellet on a bucket edge may be filed
            // in the neighbor by rounding), so a skipped bucket surely loses nothing.
            let (y0, y1) = (gy as f32 * self.cell - 1.0, (gy + 1) as f32 * self.cell + 1.0);
            let dy = (y0 - pos.y).max(pos.y - y1).max(0.0);
            for gx in rg.x0..=rg.x1 {
                let (x0, x1) = (gx as f32 * self.cell - 1.0, (gx + 1) as f32 * self.cell + 1.0);
                let dx = (x0 - pos.x).max(pos.x - x1).max(0.0);
                if dx * dx + dy * dy > r2 {
                    continue; // the circle misses this bucket
                }
                let bucket = &mut self.buckets[gy * self.dim + gx];
                // Mostly nothing is eaten: check before rewriting the bucket.
                if !bucket.iter().any(|p| (p.pos - pos).len2() <= r2) {
                    continue;
                }
                let before = bucket.len();
                bucket.retain(|p| (p.pos - pos).len2() > r2);
                if bucket.len() != before {
                    eaten += before - bucket.len();
                    self.refresh(gx, gy);
                }
            }
        }
        self.count -= eaten as u32;
        eaten
    }

    /// Recompute the sums of bucket (x, y) and of its block.
    fn refresh(&mut self, x: usize, y: usize) {
        let k = y * self.dim + x;
        self.sums[k] = self.buckets[k].iter().fold(V2::ZERO, |a, p| a + p.pos);
        let (bx, by) = (x / BLOCK, y / BLOCK);
        let mut sum = V2::ZERO;
        let mut n = 0u32;
        for yy in by * BLOCK..((by + 1) * BLOCK).min(self.dim) {
            for xx in bx * BLOCK..((bx + 1) * BLOCK).min(self.dim) {
                let kk = yy * self.dim + xx;
                sum += self.sums[kk];
                n += self.buckets[kk].len() as u32;
            }
        }
        self.blocks[by * self.bdim + bx] = (sum, n);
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

    /// The pellets in [min, max] as `f(position, count)`: near `from` one by
    /// one (count 1), farther away whole buckets or blocks of buckets at once
    /// (their centroid and pellet count). For sums of smooth functions of
    /// the distance, like a bot's food sense, this is close to visiting every
    /// pellet, at a fraction of the cost.
    pub fn for_each_lump(&self, min: V2, max: V2, from: V2, mut f: impl FnMut(V2, f32)) {
        let r = self.range(min, max);
        let inside = |x0: f32, y0: f32, size: f32| x0 >= min.x && y0 >= min.y && x0 + size <= max.x && y0 + size <= max.y;
        let far = |x0: f32, y0: f32, size: f32| {
            let dx = (x0 - from.x).max(from.x - (x0 + size)).max(0.0);
            let dy = (y0 - from.y).max(from.y - (y0 + size)).max(0.0);
            dx * dx + dy * dy >= (LUMP_DIST * size) * (LUMP_DIST * size)
        };
        let bsize = self.cell * BLOCK as f32;
        for by in r.y0 / BLOCK..=r.y1 / BLOCK {
            for bx in r.x0 / BLOCK..=r.x1 / BLOCK {
                let (x0, y0) = (bx as f32 * bsize, by as f32 * bsize);
                if inside(x0, y0, bsize) && far(x0, y0, bsize) {
                    let (sum, n) = self.blocks[by * self.bdim + bx];
                    if n > 0 {
                        f(sum * (1.0 / n as f32), n as f32);
                    }
                    continue;
                }
                for y in (by * BLOCK).max(r.y0)..=((by + 1) * BLOCK - 1).min(r.y1) {
                    for x in (bx * BLOCK).max(r.x0)..=((bx + 1) * BLOCK - 1).min(r.x1) {
                        let k = y * self.dim + x;
                        let bucket = &self.buckets[k];
                        if bucket.is_empty() {
                            continue;
                        }
                        let (x0, y0) = (x as f32 * self.cell, y as f32 * self.cell);
                        if far(x0, y0, self.cell) {
                            let c = self.sums[k] * (1.0 / bucket.len() as f32);
                            if c.x >= min.x && c.x <= max.x && c.y >= min.y && c.y <= max.y {
                                f(c, bucket.len() as f32);
                            }
                            continue;
                        }
                        for p in bucket {
                            if p.pos.x >= min.x && p.pos.x <= max.x && p.pos.y >= min.y && p.pos.y <= max.y {
                                f(p.pos, 1.0);
                            }
                        }
                    }
                }
            }
        }
    }
}
