//! Pursuit scans nearby bodies every decision and food every other decision.

use sim::{Kind, Observation, V2, split_reach};

/// Another player's cell in view, judged against me.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub pos: V2,
    pub radius: f32,
    pub mass: f32,
    pub owner: u32,
    /// Its normal move speed (units per second).
    pub speed: f32,
    /// Can eat at least my smallest cell.
    pub threat: bool,
    /// Share of my mass in cells it can eat (0..1).
    pub share: f32,
    /// Distance to its reach, filled when Pursuit selects threats.
    pub gap: f32,
    /// Distance from its center within which it can eat me now: its radius,
    /// or its split reach when half of it could still eat my nearest cell.
    pub reach: f32,
    /// My biggest cell can eat it.
    pub edible: bool,
}

#[derive(Default)]
pub struct Scan {
    thinks: u32,
    pub lumps: Vec<(V2, f32)>,
    pub mine: Vec<(V2, f32, f32)>,
    pub cells: Vec<Cell>,
    /// Viruses: (pos, radius, mass).
    pub viruses: Vec<(V2, f32, f32)>,
    /// Ejected mass: (pos, mass).
    pub ejected: Vec<(V2, f32)>,
    pub center: V2,
    /// My biggest cell (pos, radius, mass) and my smallest cell's mass.
    pub big: (V2, f32, f32),
    pub small: f32,
    pub mass: f32,
    pub edges: [Option<f32>; 4],
    /// Move speed of my biggest (slowest) cell.
    pub speed: f32,
    /// I need this many times a cell's mass to count it as prey.
    pub prey_ratio: f32,
    /// Food was read this think (else the lumps are the last read's).
    pub fresh: bool,
    /// Pellets per second my cells sweep (see [`Scan::eat_secs`]).
    pub eat_rate: f32,
    /// My cells' masses, ascending, and their running sums (for [`Cell::share`]).
    masses: Vec<f32>,
    sums: Vec<f32>,
}

#[inline]
pub fn speed(o: &Observation, r: f32) -> f32 {
    o.speed(r.max(1.0))
}

impl Scan {
    /// Read the view. False when I have no cells. The slacks: see
    /// [`crate::genome::slack_genes`].
    pub fn read(&mut self, o: &Observation, threat_slack: f32, prey_slack: f32) -> bool {
        let cfg = o.cfg();
        self.mine.clear();
        self.mine.extend(o.my_cells().map(|b| (b.pos, b.radius, b.mass)));
        self.cells.clear();
        self.viruses.clear();
        self.ejected.clear();
        self.thinks += 1;
        let fresh = self.lumps.is_empty() || (self.thinks + (o.me.wrapping_mul(0x9E37_79B9) >> 31)) % 2 == 1;
        self.fresh = fresh;
        if fresh {
            let lumps = &mut self.lumps;
            lumps.clear();
            o.for_each_food_lump(0.48, |p, n| lumps.push((p, n)));
        }
        if self.mine.is_empty() {
            return false;
        }
        self.center = o.my_center();
        self.big = self.mine.iter().copied().fold(self.mine[0], |a, c| if c.2 > a.2 { c } else { a });
        self.small = self.mine.iter().fold(f32::MAX, |m, c| m.min(c.2));
        self.mass = o.my_mass();
        self.edges = o.visible_edges();
        self.speed = speed(o, self.big.1);
        let tr = cfg.eat_ratio * (1.0 - threat_slack);
        let pr = cfg.eat_ratio * (1.0 + prey_slack);
        self.prey_ratio = pr;
        self.masses.clear();
        self.masses.extend(self.mine.iter().map(|c| c.2));
        self.masses.sort_by(f32::total_cmp);
        self.sums.clear();
        let mut acc = 0.0;
        for &m in &self.masses {
            acc += m;
            self.sums.push(acc);
        }
        let width: f32 = self.mine.iter().map(|c| c.1).sum::<f32>().min(self.big.1 * 3.0);
        self.eat_rate = (Self::density(o) * 2.0 * width * self.speed).max(1e-6);
        let (big, small) = (self.big, self.small);
        let (masses, sums) = (&self.masses, &self.sums);
        let total = acc.max(1.0);
        let (cells, viruses, ejected) = (&mut self.cells, &mut self.viruses, &mut self.ejected);
        o.for_each_body_scaled(0.68, |b| match b.kind {
            Kind::Cell => {
                let mut threat = false;
                let mut reach = b.radius;
                let mut share = 0.0;
                // A cell just below the eat ratio counts too: it grows (or I
                // shrink) and can eat me a moment later. What it threatens is
                // the share of my mass in cells it can eat (after a split or
                // a pop, most cells only threaten some small pieces).
                if b.mass >= tr * small {
                    threat = true;
                    let k = masses.partition_point(|&m| b.mass >= tr * m);
                    share = if k > 0 { sums[k - 1] / total } else { 0.0 };
                    if b.mass * 0.5 >= tr * small {
                        // split_reach from the radius (no square root): the
                        // half's radius is radius / sqrt 2.
                        reach = b.radius + (cfg.split_dist_factor * b.radius * std::f32::consts::FRAC_1_SQRT_2).max(cfg.split_min_dist);
                    }
                }
                let edible = big.2 >= pr * b.mass;
                cells.push(Cell {
                    pos: b.pos,
                    radius: b.radius,
                    mass: b.mass,
                    owner: b.owner,
                    speed: 0.0, // Computed only for threats selected for a race.
                    threat,
                    share,
                    gap: 0.0,
                    reach,
                    edible,
                });
            }
            Kind::Virus => viruses.push((b.pos, b.radius, b.mass)),
            Kind::Ejected => ejected.push((b.pos, b.mass)),
        });
        true
    }

    /// Keep `p` inside the visible map edges (by `pad`).
    pub fn clamp(&self, p: V2, pad: f32) -> V2 {
        let e = &self.edges;
        let mut q = p;
        if let Some(x) = e[0] {
            q.x = q.x.max(x + pad);
        }
        if let Some(y) = e[1] {
            q.y = q.y.max(y + pad);
        }
        if let Some(x) = e[2] {
            q.x = q.x.min(x - pad);
        }
        if let Some(y) = e[3] {
            q.y = q.y.min(y - pad);
        }
        q
    }

    /// Distance from `p` to the nearest visible map edge (infinite if none).
    pub fn wall_dist(&self, p: V2) -> f32 {
        let e = &self.edges;
        let mut d = f32::INFINITY;
        if let Some(x) = e[0] {
            d = d.min(p.x - x);
        }
        if let Some(y) = e[1] {
            d = d.min(p.y - y);
        }
        if let Some(x) = e[2] {
            d = d.min(x - p.x);
        }
        if let Some(y) = e[3] {
            d = d.min(y - p.y);
        }
        d
    }

    /// Pellets per unit of area on average (from the rules).
    pub fn density(o: &Observation) -> f32 {
        let c = o.cfg();
        c.pellet_count as f32 / (c.world_size * c.world_size)
    }

    /// Seconds my biggest cell needs to eat a lump of `n` pellets, sweeping
    /// a lane as wide as itself at full speed (0 for a single pellet).
    pub fn eat_secs(&self, n: f32) -> f32 {
        // All my cells sweep (pieces after a split or pop spread out): the
        // lane is about the sum of their widths, at most 3x the biggest's.
        if n <= 1.0 { 0.0 } else { n / self.eat_rate }
    }

    /// Would my biggest cell pop on this virus?
    pub fn pops_on(&self, o: &Observation, virus_mass: f32) -> bool {
        self.big.2 >= o.cfg().virus_eat_ratio * virus_mass && self.mine.len() < o.cfg().max_cells as usize
    }

    /// Can I eat viruses now (pop on them for their mass)? Only when my
    /// biggest cell pops on one and nothing in view could eat the pieces
    /// (`piece` of my mass).
    pub fn virus_feast(&self, o: &Observation, piece: f32) -> bool {
        let cfg = o.cfg();
        self.pops_on(o, cfg.virus_mass) && !self.cells.iter().any(|c| c.mass >= cfg.eat_ratio * self.mass * piece)
    }

    /// The best split target: an edible cell my biggest cell's half could
    /// eat, within 85% of my split reach, the most mass per distance.
    /// `min_prey`: the smallest target, as a share of my biggest cell.
    pub fn split_target(&self, o: &Observation, min_prey: f32) -> Option<Cell> {
        let cfg = o.cfg();
        let (bp, br, bm) = self.big;
        let reach = split_reach(cfg, bm) * 0.85;
        self.cells
            .iter()
            .filter(|c| bm * 0.5 >= self.prey_ratio * c.mass && c.mass >= bm * min_prey)
            .filter(|c| {
                let d = (c.pos - bp).len();
                d < reach && d > br * 0.5
            })
            .max_by(|a, b| (a.mass / (a.pos - bp).len().max(1.0)).total_cmp(&(b.mass / (b.pos - bp).len().max(1.0))))
            .copied()
    }
}
