use crate::genome::{Gene, gene};
use crate::senses::{Perception, Senses};
use sim::{Action, Agent, Kind, Observation, Rng, V2};
use std::fmt::Write;

/// Gene layout of the potential-field bot.
pub fn genes() -> Vec<Gene> {
    vec![
        Gene::new("food", 1.0, 0.0, 5.0),
        Gene::new("prey", 1.0, 0.0, 8.0),
        Gene::new("threat", 4.0, 0.0, 20.0),
        Gene::new("threat_margin", 250.0, 0.0, 1200.0),
        Gene::new("memory", 0.5, 0.0, 2.0),
        Gene::new("virus", 0.5, 0.0, 4.0),
        Gene::new("wall", 2.0, 0.0, 8.0),
        Gene::new("wall_margin", 200.0, 0.0, 800.0),
        Gene::new("hide", 0.0, 0.0, 10.0),
        Gene::new("split_kill", 0.0, 0.0, 1.0),
        Gene::new("split_max_cells", 4.0, 1.0, 16.0),
        Gene::new("split_min_prey", 0.06, 0.0, 0.4),
        Gene::new("forget_secs", 4.0, 0.0, 20.0),
        Gene::new("virus_shot", 0.0, 0.0, 1.0),
    ]
}

/// A planned virus shot: eject into `virus` until it bursts, which fires a
/// new virus along the same line into a big enemy behind it.
#[derive(Clone, Copy)]
pub struct Shot {
    pub virus: V2,
    /// Ejects still needed before the virus bursts.
    pub feeds_left: u32,
}

/// Look for a virus within ejecting range with a big enemy behind it, on the
/// line from this (single) cell through the virus. Big = would burst on a
/// virus. Only if the ejects needed are cheap compared to our own mass.
pub fn find_virus_shot(o: &Observation) -> Option<Shot> {
    if o.my_cell_count() != 1 {
        return None;
    }
    let me = o.my_cells().next()?;
    let (c, r, mass) = (me.pos, me.radius, me.mass);
    let cfg = o.cfg();
    // How far things travel: impulse speed / tick rate / (1 - decay per tick).
    let glide = |speed: f32| speed / cfg.tick_rate as f32 / (1.0 - cfg.momentum_decay);
    let (blob_reach, virus_reach) = (glide(cfg.eject_speed), glide(cfg.virus_shoot_speed));
    let big = cfg.virus_eat_ratio * cfg.virus_mass * 1.5;
    let (mut viruses, mut enemies) = (Vec::new(), Vec::new());
    o.for_each_body(|b| match b.kind {
        Kind::Virus => viruses.push(b),
        Kind::Cell if !o.is_mine(b) && b.mass >= big && b.mass <= cfg.virus_pop_max_mass => enemies.push(b),
        _ => {}
    });
    let mut best: Option<(f32, Shot)> = None;
    for v in &viruses {
        let to_v = v.pos - c;
        let d = to_v.len();
        let gap = d - r - v.radius;
        // In reach of the blobs, but not touching (we might be big enough to pop).
        if !(20.0..blob_reach * 0.8).contains(&gap) {
            continue;
        }
        let feeds_left = cfg.virus_feeds_to_split.saturating_sub(v.feeds).max(1);
        if mass - feeds_left as f32 * cfg.eject_cost < (cfg.min_eject_mass * 2.0).max(mass * 0.6) {
            continue;
        }
        let dir = to_v * (1.0 / d);
        for e in &enemies {
            let w = e.pos - v.pos;
            let along = w.x * dir.x + w.y * dir.y;
            let off = (w - dir * along).len();
            if along > 0.0 && along < virus_reach + e.radius && off < e.radius * 0.7 {
                let score = e.mass;
                if best.is_none_or(|b| score > b.0) {
                    best = Some((score, Shot { virus: v.pos, feeds_left }));
                }
            }
        }
    }
    best.map(|b| b.1)
}

/// Steering = weighted sum of the sensed vectors. Different weights give
/// clearly different personalities (hunter, farmer, coward...).
pub struct FieldBot {
    g: Vec<f32>,
    rng: Rng,
    per: Perception,
    wander: V2,
    last: Option<(Senses, V2, bool)>,
    shot: Option<Shot>,
}

impl FieldBot {
    pub fn new(genome: &[f32], seed: u64) -> Self {
        FieldBot { per: Perception::new(gene(genome, 12)), g: genome.to_vec(), rng: Rng::new(seed), wander: V2::ZERO, last: None, shot: None }
    }
}

impl Agent for FieldBot {
    fn think(&mut self, o: &Observation) -> Action {
        let g = &self.g;
        let s = self.per.sense(o, gene(g, 3), gene(g, 7));
        if s.n_cells == 0 {
            return Action::toward(s.center);
        }
        let mut force = s.food * g[0]
            + s.prey * g[1]
            + (s.danger + s.mem_danger * g[4]) * g[2]
            + s.virus * g[5]
            + s.wall * g[6]
            + s.hide * g[8];
        let split = g[9] > 0.5
            && s.split_shot
            && !s.threatened
            && (s.n_cells as f32) <= g[10]
            && s.prey_ratio >= g[11];
        if split {
            let p = s.prey_pos.unwrap();
            self.shot = None;
            self.last = Some((s, p, true));
            return Action::toward(p).with_split(true);
        }
        // Virus shot: nearly stand still, aim through the virus, press W.
        self.shot = if g.get(13).copied().unwrap_or(0.0) > 0.5 { find_virus_shot(o) } else { None };
        if let Some(shot) = self.shot {
            let aim = s.center + (shot.virus - s.center).norm_or(V2::ZERO) * 30.0;
            self.last = Some((s, shot.virus, false));
            return Action::toward(aim).with_eject(true);
        }
        if force.len2() < 1e-6 {
            // Nothing interesting in view: roam in a random direction.
            if self.wander == V2::ZERO || self.rng.f32() < 0.02 {
                let a = self.rng.range(0.0, std::f32::consts::TAU);
                self.wander = V2::new(a.cos(), a.sin());
            }
            force = self.wander;
        }
        let target = s.center + force.norm_or(V2::ZERO) * 600.0;
        self.last = Some((s, target, false));
        Action::toward(target)
    }

    fn inspect(&self) -> Option<String> {
        let (s, target, split) = self.last.as_ref()?;
        let g = &self.g;
        let terms = [
            ("food", s.food, g[0]),
            ("prey", s.prey, g[1]),
            ("danger", s.danger, g[2]),
            ("memory", s.mem_danger, g[2] * g[4]),
            ("virus", s.virus, g[5]),
            ("wall", s.wall, g[6]),
            ("hide", s.hide, g[8]),
        ];
        let mut j = String::from("{\"type\":\"field\",\"terms\":[");
        for (k, (n, v, w)) in terms.iter().enumerate() {
            let _ = write!(j, "{}[\"{n}\",{:.4},{:.4},{:.3}]", if k > 0 { "," } else { "" }, v.x, v.y, w);
        }
        let d = *target - s.center;
        let _ = write!(
            j,
            "],\"dir\":[{:.4},{:.4}],\"split\":{split},\"shot\":{},\"threatened\":{},\"walls\":{},\"remembered\":{}}}",
            d.norm_or(V2::ZERO).x,
            d.norm_or(V2::ZERO).y,
            self.shot.map_or("null".into(), |s| format!("{}", s.feeds_left)),
            s.threatened,
            self.per.memory.walls.iter().filter(|w| w.is_some()).count(),
            self.per.memory.cells.len()
        );
        Some(j)
    }
}
