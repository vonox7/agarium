//! Perception shared by all built-in bots: what is on screen right now.
//!
//! Fairness: a bot sees exactly its viewport, like a human player. It knows
//! where a map edge is only while that edge is on screen, and it does not
//! remember anything between thinks.
//!
//! Speed: every think reads the view once. Bodies are copied into
//! [`Perception::seen`] (for strategies that want more than the summed
//! senses), and pellets are read through
//! [`sim::Observation::for_each_food_lump`], which groups far-away food.

use sim::{Kind, Observation, V2, split_reach};


/// Food is read in the middle of the view only: this share of its width and
/// height (half its area). Food near the screen edge is far away, and other
/// cells usually eat it first.
pub const FOOD_VIEW: f32 = 0.71;

/// Direction sectors of the radar's food sense ([`Perception::food_sectors`]).
pub const SECTORS: usize = 8;

/// Sector of direction `d`: 0 = +x, counter-clockwise in math terms, each
/// 45° wide and centred on its direction. Comparisons only (no atan2).
#[inline]
pub fn sector_of(d: V2) -> usize {
    const T: f32 = 0.414_213_57; // tan(22.5°)
    let (ax, ay) = (d.x.abs(), d.y.abs());
    if ay <= T * ax {
        if d.x >= 0.0 { 0 } else { 4 }
    } else if ax <= T * ay {
        if d.y > 0.0 { 2 } else { 6 }
    } else {
        match (d.x > 0.0, d.y > 0.0) {
            (true, true) => 1,
            (false, true) => 3,
            (false, false) => 5,
            (true, false) => 7,
        }
    }
}

/// A body in view (not one of mine), copied out of the world once per think.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub pos: V2,
    pub radius: f32,
    pub mass: f32,
    pub kind: Kind,
}

/// Everything a bot "feels" this think, as steering vectors.
#[derive(Clone, Debug, Default)]
pub struct Senses {
    pub center: V2,
    /// (pos, radius, mass) of my biggest cell.
    pub big: (V2, f32, f32),
    pub smallest_mass: f32,
    pub n_cells: usize,
    pub mass: f32,
    /// Direction of the densest food, scaled 0..1 by how much food there is.
    pub food: V2,
    /// Repulsion from visible cells that can eat me (grows sharply when close).
    pub danger: V2,
    /// Direction to the best edible cell, scaled 0..1 by how much edible
    /// mass is there (the cell and the edible cells around it, relative to
    /// my biggest cell, full at 1/4).
    pub prey: V2,
    pub prey_pos: Option<V2>,
    /// Pull toward all edible cells at once: each pulls by its size (relative
    /// to my biggest cell, full at 1/4) and closeness squared. Unbounded sum.
    pub prey_field: V2,
    /// Best prey cell's own mass / my biggest cell's mass (for split checks).
    pub prey_ratio: f32,
    /// A split now would land on the best prey.
    pub split_shot: bool,
    /// Push away from viruses that would pop my biggest cell.
    pub virus: V2,
    /// Pull toward the nearest virus big enough to hide under.
    pub hide: V2,
    /// Push away from map edges on screen.
    pub wall: V2,
    /// Map edges on screen (0..4).
    pub edges: u8,
    pub threatened: bool,
}

#[derive(Default)]
pub struct Perception {
    /// Other bodies in view at the last think (cells, ejected mass, viruses).
    pub seen: Vec<Seen>,
    /// Food per direction sector at the last think, weighted by closeness
    /// (`1 / (1 + d² / near²)`, near = my biggest radius + 150); ejected mass
    /// is not included. Only filled when made with [`Perception::radar`].
    pub food_sectors: [f32; SECTORS],
    need: Need,
    cells: Vec<(V2, f32, f32)>,
    thinks: u32,
    /// Last food read: (sum vector, count).
    food_last: (V2, f32),
    /// Edible cells (pos, mass, distance from my center).
    edible: Vec<(V2, f32, f32)>,
    /// The edible cells binned into squares of the cluster reach (counting
    /// sort: bin k holds `order[start[k]..start[k + 1]]`).
    bin_of: Vec<u32>,
    start: Vec<u32>,
    order: Vec<u32>,
}

/// Which senses a bot reads; the rest are not computed (they stay zero).
#[derive(Clone, Copy, Debug, Default)]
struct Need {
    /// danger, prey_field, virus, hide (and threatened).
    steering: bool,
    /// prey, prey_pos, prey_ratio, split_shot (the cluster search).
    prey: bool,
    /// food_sectors.
    sectors: bool,
}

impl Perception {
    fn with(need: Need) -> Self {
        Perception { cells: Vec::with_capacity(16), need, ..Default::default() }
    }

    /// Every sense in [`Senses`] (the field bot).
    pub fn new() -> Self {
        Perception::with(Need { steering: true, prey: true, sectors: false })
    }

    /// The steering vectors, without the prey cluster search (the neural bot).
    pub fn steering() -> Self {
        Perception::with(Need { steering: true, prey: false, sectors: false })
    }

    /// Only my cells, food, walls, [`Perception::seen`] and
    /// [`Perception::food_sectors`] (the radar, which reads the bodies itself).
    pub fn radar() -> Self {
        Perception::with(Need { steering: false, prey: false, sectors: true })
    }

    pub fn sense(&mut self, o: &Observation, threat_margin: f32, wall_margin: f32) -> Senses {
        let cfg = o.cfg();
        let (ratio, vratio) = (cfg.eat_ratio, cfg.virus_eat_ratio);
        self.cells.clear();
        self.cells.extend(o.my_cells().map(|b| (b.pos, b.radius, b.mass)));
        self.seen.clear();
        self.edible.clear();
        // Food is read every 2nd think (it changes slowly) and reused in
        // between. The phase is a hashed bit of the player index: bots think
        // in slots of index mod think interval (see `Match::step`), and a hash
        // splits every slot about in half for any interval, so each tick about
        // half the thinking bots read food (no heavy and light ticks).
        self.thinks += 1;
        let fresh = (self.thinks + (o.me.wrapping_mul(0x9E37_79B9) >> 31)) % 2 == 1;
        if fresh {
            self.food_sectors = [0.0; SECTORS];
        }
        let center = o.my_center();
        let mut s = Senses { center, ..Default::default() };
        if self.cells.is_empty() {
            return s;
        }
        let cells = &self.cells;
        s.big = cells.iter().copied().fold(cells[0], |a, c| if c.2 > a.2 { c } else { a });
        s.smallest_mass = cells.iter().fold(f32::MAX, |m, c| m.min(c.2));
        s.n_cells = cells.len();
        s.mass = o.my_mass();
        let big = s.big;

        // Food: one pass over the middle of the view, far pellets in lumps.
        let mut food = V2::ZERO;
        let mut food_n = 0.0f32;
        let near = big.1 + 150.0;
        let inv_near2 = 1.0 / (near * near);
        let sectors = &mut self.food_sectors;
        if !fresh {
            (food, food_n) = self.food_last;
        } else if self.need.sectors {
            o.for_each_food_lump(FOOD_VIEW, |pos, n| {
                let d = pos - center;
                let d2 = d.len2();
                food += d * (n / d2.max(400.0));
                food_n += n;
                sectors[sector_of(d)] += n / (1.0 + d2 * inv_near2);
            });
        } else {
            o.for_each_food_lump(FOOD_VIEW, |pos, n| {
                let d = pos - center;
                food += d * (n / d.len2().max(400.0));
                food_n += n;
            });
        }
        if fresh {
            self.food_last = (food, food_n);
        }

        let nearest = |p: V2| *cells.iter().min_by(|a, c| (a.0 - p).len2().total_cmp(&(c.0 - p).len2())).unwrap();
        let smallest = s.smallest_mass;
        let threat = |pos: V2, mass: f32, radius: f32| -> Option<V2> {
            // Cannot eat even my smallest cell (so not the nearest one either).
            if mass < ratio * smallest {
                return None;
            }
            let (mp, mr, mm) = nearest(pos);
            if mass < ratio * mm {
                return None;
            }
            let reach = if mass * 0.5 >= ratio * mm { split_reach(cfg, mass) } else { radius };
            let range = reach + mr + threat_margin;
            let d = pos - mp;
            let dist = d.len().max(1.0);
            if dist >= range {
                return None;
            }
            let t = 1.0 - dist / range;
            Some(-d * (t * t * (mass / mm).min(5.0) / dist))
        };

        let view = (o.view_max - o.view_min).len() * 0.5;
        let (seen, edible) = (&mut self.seen, &mut self.edible);
        let mut nearest_virus: Option<(f32, V2)> = None;
        let (steering, prey) = (self.need.steering, self.need.prey);
        o.for_each_body(|b| {
            seen.push(Seen { pos: b.pos, radius: b.radius, mass: b.mass, kind: b.kind });
            if !steering && b.kind != Kind::Ejected {
                return;
            }
            let to = b.pos - center;
            let dc = to.len().max(1.0);
            match b.kind {
                Kind::Cell => {
                    if let Some(v) = threat(b.pos, b.mass, b.radius) {
                        s.danger += v;
                        s.threatened = true;
                    } else if big.2 >= ratio * b.mass {
                        let t = (1.0 - dc / view).max(0.0);
                        s.prey_field += to * ((b.mass / big.2 * 4.0).min(1.0) * t * t / dc);
                        if prey {
                            edible.push((b.pos, b.mass, dc));
                        }
                    }
                }
                Kind::Ejected => {
                    if big.2 >= ratio * b.mass {
                        food += to * (b.mass * 0.5 / (dc * dc));
                        food_n += 3.0;
                    }
                }
                Kind::Virus => {
                    if nearest_virus.is_none_or(|v| dc < v.0) {
                        nearest_virus = Some((dc, b.pos));
                    }
                    if big.2 >= vratio * b.mass && s.n_cells < cfg.max_cells as usize {
                        let d = b.pos - big.0;
                        let dist = d.len().max(1.0);
                        let gap = dist - big.1 - b.radius;
                        if gap < 150.0 {
                            let t = 1.0 - gap.max(0.0) / 150.0;
                            s.virus -= d * (t * t / dist);
                        }
                    }
                }
            }
        });

        s.food = food.norm_or(V2::ZERO) * (food_n / 30.0).min(1.0);
        // Best prey: most edible mass per distance, counting the whole cluster
        // around a cell (the pieces of a player who just hit a virus, or split
        // cells), not just the cell itself. One piece of a popped player is
        // small, but all 16 of them are a feast. Cells are binned into squares
        // of the reach, so a cluster only checks the 3 x 3 bins around it.
        let best = if !prey { None } else { cluster_best(edible, &mut self.bin_of, &mut self.start, &mut self.order, (big.1 * 2.0).max(250.0)) };
        if let Some((_, pos, mass, cluster)) = best {
            let dist = (pos - big.0).len();
            s.prey_pos = Some(pos);
            s.prey_ratio = mass / big.2;
            s.prey = (pos - center).norm_or(V2::ZERO) * (cluster / big.2 * 4.0).min(1.0);
            s.split_shot = big.2 * 0.5 >= ratio * mass && dist < split_reach(cfg, big.2) * 0.85 && dist > big.1 * 0.5;
        }
        if s.threatened && s.smallest_mass * vratio < cfg.virus_mass {
            if let Some((d, pos)) = nearest_virus {
                if d < 800.0 {
                    s.hide = (pos - center).norm_or(V2::ZERO);
                }
            }
        }
        let m = big.1 + wall_margin;
        let w = o.visible_edges();
        s.edges = w.iter().filter(|e| e.is_some()).count() as u8;
        let push = |c: f32, wall: Option<f32>, sign: f32| match wall {
            Some(x) if (c - x).abs() < m => sign * (1.0 - (c - x).abs() / m),
            _ => 0.0,
        };
        s.wall = V2::new(
            push(center.x, w[0], 1.0) + push(center.x, w[2], -1.0),
            push(center.y, w[1], 1.0) + push(center.y, w[3], -1.0),
        );
        s
    }
}

/// The best prey among `edible` (pos, mass, distance): highest cluster mass
/// (all edible cells within `reach` of it, itself included) per distance.
/// Returns (score, pos, own mass, cluster mass). Considers the first 64.
fn cluster_best(edible: &[(V2, f32, f32)], bin_of: &mut Vec<u32>, start: &mut Vec<u32>, order: &mut Vec<u32>, reach: f32) -> Option<(f32, V2, f32, f32)> {
    let first = edible.first()?;
    let (mut lo, mut hi) = (first.0, first.0);
    for e in edible {
        lo = V2::new(lo.x.min(e.0.x), lo.y.min(e.0.y));
        hi = V2::new(hi.x.max(e.0.x), hi.y.max(e.0.y));
    }
    // Bins at least `reach` wide (so 3 x 3 bins hold every cell in reach),
    // at most 8 x 8 of them.
    let size = reach.max((hi.x - lo.x).max(hi.y - lo.y) / 8.0);
    let inv = 1.0 / size;
    let w = (((hi.x - lo.x) * inv) as usize + 1).min(8);
    let h = (((hi.y - lo.y) * inv) as usize + 1).min(8);
    let bin = |p: V2| (((p.y - lo.y) * inv) as usize).min(h - 1) * w + (((p.x - lo.x) * inv) as usize).min(w - 1);
    start.clear();
    start.resize(w * h + 1, 0);
    bin_of.clear();
    for e in edible {
        let k = bin(e.0);
        bin_of.push(k as u32);
        start[k + 1] += 1;
    }
    for k in 0..w * h {
        start[k + 1] += start[k];
    }
    order.clear();
    order.resize(edible.len(), 0);
    let mut fill = [0u32; 64];
    fill[..w * h].copy_from_slice(&start[..w * h]);
    for (i, &k) in bin_of.iter().enumerate() {
        order[fill[k as usize] as usize] = i as u32;
        fill[k as usize] += 1;
    }
    // Upper bound per cell: all edible mass in its 3 x 3 bins. Exact clusters
    // are only summed for cells whose bound can still beat the best so far,
    // starting with the highest bound.
    let n = edible.len().min(64);
    let mut bin_mass = [0.0f32; 64];
    for (i, &k) in bin_of.iter().enumerate() {
        bin_mass[k as usize] += edible[i].1;
    }
    let bound = |i: usize| {
        let k = bin_of[i] as usize;
        let (bx, by) = (k % w, k / w);
        let mut m = 0.0f32;
        for y in by.saturating_sub(1)..=(by + 1).min(h - 1) {
            for x in bx.saturating_sub(1)..=(bx + 1).min(w - 1) {
                m += bin_mass[y * w + x];
            }
        }
        m / edible[i].2
    };
    let mut bounds = [0.0f32; 64];
    for (i, b) in bounds.iter_mut().enumerate().take(n) {
        *b = bound(i);
    }
    let top = (0..n).fold(0, |b, i| if bounds[i] > bounds[b] { i } else { b });
    let reach2 = reach * reach;
    let mut best: Option<(f32, V2, f32, f32)> = None;
    for i in std::iter::once(top).chain(0..n) {
        if best.is_some_and(|x| bounds[i] <= x.0) {
            continue;
        }
        let (pos, mass, dist) = edible[i];
        let k = bin_of[i] as usize;
        let (bx, by) = (k % w, k / w);
        let mut cluster = 0.0f32;
        for y in by.saturating_sub(1)..=(by + 1).min(h - 1) {
            let (a, b) = (start[y * w + bx.saturating_sub(1)], start[y * w + (bx + 1).min(w - 1) + 1]);
            for &j in &order[a as usize..b as usize] {
                let e = &edible[j as usize];
                if (e.0 - pos).len2() < reach2 {
                    cluster += e.1;
                }
            }
        }
        let score = cluster / dist;
        if best.is_none_or(|x| score > x.0) {
            best = Some((score, pos, mass, cluster));
        }
    }
    best
}
