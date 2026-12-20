//! Perception shared by all built-in bots: what is on screen right now, plus
//! a short memory of what was seen recently, like a human player has.
//!
//! Fairness rules: a bot only learns where the map edges are once an edge has
//! been inside its viewport, and only remembers cells it has actually seen
//! (forgotten after a few seconds, or as soon as their last known spot is back
//! in view and they are not there anymore).

use sim::{Kind, Observation, V2, split_reach};

#[derive(Clone, Copy, Debug)]
pub struct Remembered {
    pub owner: u32,
    pub pos: V2,
    pub mass: f32,
    pub radius: f32,
    pub tick: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Memory {
    /// Known world edges: left x, top y, right x, bottom y.
    pub walls: [Option<f32>; 4],
    /// Biggest cell of each other player seen recently.
    pub cells: Vec<Remembered>,
    /// Virus positions seen recently (viruses rarely move).
    pub viruses: Vec<(V2, f32, u32)>,
    pub forget_ticks: u32,
    scratch: Vec<Remembered>,
}

impl Memory {
    pub fn new(forget_secs: f32, tick_rate: u32) -> Self {
        Memory { forget_ticks: (forget_secs * tick_rate as f32) as u32, ..Default::default() }
    }

    pub fn update(&mut self, o: &Observation) {
        let t = o.tick();
        for (k, e) in o.visible_edges().iter().enumerate() {
            if e.is_some() {
                self.walls[k] = *e;
            }
        }
        // Biggest visible cell per player.
        let seen = &mut self.scratch;
        seen.clear();
        let mut viruses_now: Vec<(V2, f32)> = Vec::new();
        o.for_each_body(|b| match b.kind {
            Kind::Cell => match seen.iter_mut().find(|r| r.owner == b.owner) {
                Some(r) if r.mass >= b.mass => {}
                Some(r) => *r = Remembered { owner: b.owner, pos: b.pos, mass: b.mass, radius: b.radius, tick: t },
                None => seen.push(Remembered { owner: b.owner, pos: b.pos, mass: b.mass, radius: b.radius, tick: t }),
            },
            Kind::Virus => viruses_now.push((b.pos, b.radius)),
            Kind::Ejected => {}
        });
        let forget = self.forget_ticks;
        self.cells.retain(|r| {
            t.saturating_sub(r.tick) <= forget && !o.in_view(r.pos) && !seen.iter().any(|s| s.owner == r.owner)
        });
        self.cells.extend(seen.iter().copied());
        self.viruses.retain(|v| t.saturating_sub(v.2) <= forget * 6 && !o.in_view(v.0));
        self.viruses.extend(viruses_now.into_iter().map(|(p, r)| (p, r, t)));
    }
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
    /// Same, from remembered (off-screen) threats.
    pub mem_danger: V2,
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
    /// Push away from known walls.
    pub wall: V2,
    pub threatened: bool,
}

pub struct Perception {
    pub memory: Memory,
    cells: Vec<(V2, f32, f32)>,
}

impl Perception {
    pub fn new(forget_secs: f32) -> Self {
        Perception { memory: Memory::new(forget_secs, 25), cells: Vec::with_capacity(16) }
    }

    pub fn sense(&mut self, o: &Observation, threat_margin: f32, wall_margin: f32) -> Senses {
        self.memory.update(o);
        let cfg = o.cfg();
        let (ratio, vratio) = (cfg.eat_ratio, cfg.virus_eat_ratio);
        self.cells.clear();
        self.cells.extend(o.my_cells().map(|b| (b.pos, b.radius, b.mass)));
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

        let mut food = V2::ZERO;
        let mut food_n = 0u32;
        o.for_each_pellet(|p| {
            let d = p.pos - center;
            food += d * (1.0 / d.len2().max(400.0));
            food_n += 1;
        });

        let nearest = |p: V2| {
            *cells.iter().min_by(|a, c| (a.0 - p).len2().total_cmp(&(c.0 - p).len2())).unwrap()
        };
        let threat = |pos: V2, mass: f32, radius: f32| -> Option<V2> {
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
        // Edible cells (pos, mass), to value prey as clusters below.
        let mut edible: Vec<(V2, f32)> = Vec::new();
        let mut nearest_virus: Option<(f32, V2)> = None;
        o.for_each_body(|b| {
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
                        edible.push((b.pos, b.mass));
                    }
                }
                Kind::Ejected => {
                    if big.2 >= ratio * b.mass {
                        food += to * (b.mass * 0.5 / (dc * dc));
                        food_n += 3;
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
        for r in &self.memory.cells {
            if !o.in_view(r.pos) {
                if let Some(v) = threat(r.pos, r.mass, r.radius) {
                    s.mem_danger += v;
                }
            }
        }
        if nearest_virus.is_none() {
            for v in &self.memory.viruses {
                let d = (v.0 - center).len();
                if nearest_virus.is_none_or(|n| d < n.0) {
                    nearest_virus = Some((d, v.0));
                }
            }
        }

        s.food = food.norm_or(V2::ZERO) * (food_n as f32 / 30.0).min(1.0);
        // Best prey: most edible mass per distance, counting the whole cluster
        // around a cell (the pieces of a player who just hit a virus, or split
        // cells), not just the cell itself. One piece of a popped player is
        // small, but all 16 of them are a feast.
        let reach = (big.1 * 2.0).max(250.0);
        let mut best: Option<(f32, V2, f32, f32)> = None;
        for &(pos, mass) in edible.iter().take(64) {
            let cluster: f32 = edible.iter().filter(|e| (e.0 - pos).len2() < reach * reach).map(|e| e.1).sum();
            let score = cluster / (pos - center).len().max(1.0);
            if best.is_none_or(|x| score > x.0) {
                best = Some((score, pos, mass, cluster));
            }
        }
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
        let w = &self.memory.walls;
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
