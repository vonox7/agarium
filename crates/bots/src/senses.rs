//! Perception shared by all built-in bots: what is on screen right now.
//!
//! Fairness: a bot sees exactly its viewport, like a human player. It knows
//! where a map edge is only while that edge is on screen. It remembers
//! nothing between thinks, except (with [`Perception::tracking`]) where the
//! cells it saw were at its last think, to tell how they move: a human sees
//! motion too.
//!
//! Speed: every think reads the view once. Bodies are copied into
//! [`Perception::seen`] (for strategies that want more than the summed
//! senses), and pellets are read through
//! [`sim::Observation::for_each_food_lump`], which groups far-away food.

use sim::{Body, Kind, Observation, V2, split_reach};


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
    pub owner: u32,
    /// How fast it moves (units per second), from where it was at the last
    /// think. Zero unless made with [`Perception::tracking`], for anything
    /// but cells, and for cells not seen at the last think (or that just
    /// split, shot forward or appeared).
    pub vel: V2,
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
    /// Food of the last read (every 2nd think): the lumps near me (position,
    /// pellets), measured again from where I am now on the next think, and
    /// the far ones already summed (food vector, pellets, sectors), which a
    /// move of a few hundred units barely changes.
    lumps: Vec<(V2, f32)>,
    far: (V2, f32, [f32; SECTORS]),
    /// Edible cells (pos, mass, distance from my center).
    edible: Vec<(V2, f32, f32)>,
    /// The edible cells binned into squares of the cluster reach (counting
    /// sort: bin k holds `order[start[k]..start[k + 1]]`).
    bin_of: Vec<u32>,
    start: Vec<u32>,
    order: Vec<u32>,
    /// Cells seen at the last think (owner, pos, mass), sorted by owner, and
    /// that think's tick. Only kept with [`Need::motion`].
    prev: Vec<(u32, V2, f32)>,
    prev_tick: Option<u32>,
    /// Seconds ahead to judge threats and prey at (where they will be if they
    /// keep moving), and how much more a threat counts while it comes closer
    /// (less while it moves away). See [`Perception::tracking`].
    threat_ahead: f32,
    prey_ahead: f32,
    approach: f32,
    /// See [`crate::genome::slack_genes`].
    threat_slack: f32,
    prey_slack: f32,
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
    /// Velocities of the cells in view (see [`Seen::vel`]), used to judge
    /// threats and prey where they will be.
    motion: bool,
}

impl Perception {
    fn with(need: Need) -> Self {
        Perception { cells: Vec::with_capacity(16), need, ..Default::default() }
    }

    /// Every sense in [`Senses`] (the field bot).
    pub fn new() -> Self {
        Perception::with(Need { steering: true, prey: true, sectors: false, motion: false })
    }

    /// Every sense, plus motion: each cell in view gets a velocity from where
    /// it was at the last think. Threats are judged where they will be
    /// `threat_ahead` seconds from now if they keep going, prey where it will
    /// be `prey_ahead` seconds from now, and a threat's push is scaled by
    /// `1 + approach * closing` (closing: its speed toward me as a share of
    /// its top speed, -1..1; never below 1/4). With all 0 it senses exactly
    /// like [`Perception::new`].
    pub fn tracking(threat_ahead: f32, prey_ahead: f32, approach: f32) -> Self {
        Perception { threat_ahead, prey_ahead, approach, ..Perception::with(Need { steering: true, prey: true, sectors: false, motion: true }) }
    }

    /// With margins on the eat rule ([`crate::genome::slack_genes`]).
    pub fn with_slack(mut self, threat_slack: f32, prey_slack: f32) -> Self {
        self.threat_slack = threat_slack;
        self.prey_slack = prey_slack;
        self
    }

    /// A cell of this mass times mine (or more) is a threat.
    pub fn threat_ratio(&self, o: &Observation) -> f32 {
        o.cfg().eat_ratio * (1.0 - self.threat_slack)
    }

    /// I need this many times a cell's mass to count it as prey.
    pub fn prey_ratio(&self, o: &Observation) -> f32 {
        o.cfg().eat_ratio * (1.0 + self.prey_slack)
    }

    /// The steering vectors, without the prey cluster search.
    pub fn steering() -> Self {
        Perception::with(Need { steering: true, prey: false, sectors: false, motion: false })
    }

    /// Only my cells, food, walls, [`Perception::seen`] and
    /// [`Perception::food_sectors`] (the radar, which reads the bodies itself).
    pub fn radar() -> Self {
        Perception::with(Need { steering: false, prey: false, sectors: true, motion: false })
    }

    pub fn sense(&mut self, o: &Observation, threat_margin: f32, wall_margin: f32) -> Senses {
        let cfg = o.cfg();
        let vratio = cfg.virus_eat_ratio;
        // Threats and prey with their margins; ejected mass by the rule itself.
        let (ratio, pratio, eratio) = (self.threat_ratio(o), self.prey_ratio(o), cfg.eat_ratio);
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

        // Food: one pass over the middle of the view, far pellets in lumps,
        // every 2nd think. The pellets near me are kept and measured again
        // from where I am at the next think (a small cell moves ~150 units in
        // between, and the nearest pellets count most); far ones are summed
        // once.
        let near = big.1 + 150.0;
        let inv_near2 = 1.0 / (near * near);
        let sectors_on = self.need.sectors;
        let add = |d: V2, n: f32, food: &mut V2, food_n: &mut f32, sec: &mut [f32; SECTORS]| {
            let d2 = d.len2();
            *food += d * (n / d2.max(400.0));
            *food_n += n;
            if sectors_on {
                sec[sector_of(d)] += n / (1.0 + d2 * inv_near2);
            }
        };
        if fresh {
            let (lumps, far) = (&mut self.lumps, &mut self.far);
            lumps.clear();
            *far = (V2::ZERO, 0.0, [0.0; SECTORS]);
            let far2 = (3.0 * near).powi(2);
            o.for_each_food_lump(FOOD_VIEW, |pos, n| {
                let d = pos - center;
                if d.len2() > far2 {
                    add(d, n, &mut far.0, &mut far.1, &mut far.2);
                } else {
                    lumps.push((pos, n));
                }
            });
        }
        let (mut food, mut food_n) = (self.far.0, self.far.1);
        self.food_sectors = self.far.2;
        for &(pos, n) in &self.lumps {
            add(pos - center, n, &mut food, &mut food_n, &mut self.food_sectors);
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
        // Motion: matched against the cells of the last think, if it was
        // recent (a bot just back from being eaten starts over).
        let tick = o.tick();
        let since = self.prev_tick.map(|t| tick.wrapping_sub(t));
        let track = self.need.motion && since.is_some_and(|d| (1..=12).contains(&d));
        let secs = since.unwrap_or(1) as f32 * cfg.dt();
        let (prev, threat_ahead, prey_ahead, approach) = (&self.prev, self.threat_ahead, self.prey_ahead, self.approach);
        o.for_each_body(|b| {
            let vel = if track && b.kind == Kind::Cell { velocity(prev, b, secs, o.speed(b.radius)) } else { V2::ZERO };
            seen.push(Seen { pos: b.pos, radius: b.radius, mass: b.mass, kind: b.kind, owner: b.owner, vel });
            if !steering && !prey && b.kind != Kind::Ejected {
                return;
            }
            let to = b.pos - center;
            let dc = to.len().max(1.0);
            match b.kind {
                Kind::Cell => {
                    // A threat counts where it is or where it is heading,
                    // whichever is worse: cells have no inertia, so one
                    // moving away can turn back at once.
                    let ahead = if threat_ahead != 0.0 { threat(b.pos + vel * threat_ahead, b.mass, b.radius) } else { None };
                    let here = threat(b.pos, b.mass, b.radius);
                    let worst = match (here, ahead) {
                        (Some(h), Some(a)) => Some(if a.len2() > h.len2() { a } else { h }),
                        (h, a) => h.or(a),
                    };
                    if let Some(v) = worst {
                        if approach != 0.0 && vel != V2::ZERO {
                            // v points from the threat to me: moving along it = coming closer.
                            let closing = (vel.dot(v.norm_or(V2::ZERO)) / o.speed(b.radius).max(1.0)).clamp(-1.0, 1.0);
                            s.danger += v * (1.0 + approach * closing).max(0.25);
                        } else {
                            s.danger += v;
                        }
                        s.threatened = true;
                    } else if big.2 >= pratio * b.mass {
                        let pos = b.pos + vel * prey_ahead;
                        let to = pos - center;
                        let dc = to.len().max(1.0);
                        let t = (1.0 - dc / view).max(0.0);
                        s.prey_field += to * ((b.mass / big.2 * 4.0).min(1.0) * t * t / dc);
                        if prey {
                            edible.push((pos, b.mass, dc));
                        }
                    }
                }
                Kind::Ejected => {
                    if big.2 >= eratio * b.mass {
                        food += to * (b.mass * 0.5 / (dc * dc));
                        food_n += 3.0;
                    }
                }
                Kind::Virus if steering => {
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
                Kind::Virus => {}
            }
        });
        if self.need.motion {
            self.prev.clear();
            self.prev.extend(self.seen.iter().filter(|b| b.kind == Kind::Cell).map(|b| (b.owner, b.pos, b.mass)));
            self.prev.sort_by_key(|p| p.0);
            self.prev_tick = Some(tick);
        }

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
            s.split_shot = big.2 * 0.5 >= pratio * mass && dist < split_reach(cfg, big.2) * 0.85 && dist > big.1 * 0.5;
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

/// Where a split now would land on prey, for the nets (cheaper than the
/// field bot's cluster search): the biggest cell that a split half of my
/// biggest cell can eat, within 85% of its jump and beyond half its radius,
/// measured from that cell. None when there is none or I cannot split.
/// `prey_ratio`: see [`Perception::prey_ratio`].
pub fn split_target(o: &Observation, s: &Senses, seen: &[Seen], prey_ratio: f32) -> Option<V2> {
    let cfg = o.cfg();
    let (bp, br, bm) = s.big;
    if s.n_cells == 0 || bm < cfg.min_split_mass || s.n_cells >= cfg.max_cells as usize {
        return None;
    }
    let reach2 = (split_reach(cfg, bm) * 0.85).powi(2);
    let near2 = (br * 0.5).powi(2);
    let mut best: Option<(f32, V2)> = None;
    for b in seen {
        if b.kind != Kind::Cell || bm * 0.5 < prey_ratio * b.mass {
            continue;
        }
        let d2 = (b.pos - bp).len2();
        if d2 < reach2 && d2 > near2 && best.is_none_or(|x| b.mass > x.0) {
            best = Some((b.mass, b.pos));
        }
    }
    best.map(|x| x.1)
}

/// Velocity of cell `b` (units per second) from the cells seen `secs` ago
/// (owner, pos, mass; sorted by owner): the nearest one of the same player
/// with a similar mass (a cell grows or halves between thinks, not more).
/// Zero when none is near enough to have got here at the cell's own top
/// speed: a cell that just split or shot forward (a jump that soon stops,
/// not a motion to extrapolate) or one that just came into view.
fn velocity(prev: &[(u32, V2, f32)], b: &Body, secs: f32, top_speed: f32) -> V2 {
    let lo = prev.partition_point(|p| p.0 < b.owner);
    let mut best: Option<(f32, V2)> = None;
    for p in prev[lo..].iter().take_while(|p| p.0 == b.owner) {
        let r = b.mass / p.2.max(1e-3);
        if !(0.4..=2.5).contains(&r) {
            continue;
        }
        let d2 = (b.pos - p.1).len2();
        if best.is_none_or(|x| d2 < x.0) {
            best = Some((d2, p.1));
        }
    }
    let Some((d2, was)) = best else { return V2::ZERO };
    let lim = top_speed * secs * 1.5 + 20.0;
    if d2 > lim * lim || secs <= 0.0 {
        return V2::ZERO;
    }
    (b.pos - was) * (1.0 / secs)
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
