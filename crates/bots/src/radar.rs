//! "Radar" neural net: the view around the bot is split into 8 direction
//! sectors, each with 4 channels (food, threat, prey, obstacle). That keeps
//! spatial layout (unlike summed vectors: two threats on opposite sides do
//! not cancel out) with only 32 inputs, so it stays small enough to evolve
//! quickly and to draw every unit's receptive field.
//!
//! Inputs: 8 sectors x [food, threat, prey, obstacle] + [size, split shot, cells, merge ready].
//! Network: 36 -> 8 (tanh) -> 4 (tanh): move x, move y, split, eject.

use crate::genome::Gene;
use crate::senses::Perception;
use sim::{Action, Agent, Kind, Observation, V2, split_reach};
use std::f32::consts::TAU;
use std::fmt::Write;

pub const SECTORS: usize = 8;
pub const CHANNELS: [&str; 4] = ["food", "threat", "prey", "obstacle"];
pub const GLOBALS: [&str; 4] = ["size", "split shot", "cells", "merge ready"];
pub const NI: usize = SECTORS * CHANNELS.len() + GLOBALS.len();
pub const NH: usize = 8;
pub const OUTPUTS: [&str; 4] = ["move x", "move y", "split", "eject"];
pub const NO: usize = OUTPUTS.len();
pub const N_GENES: usize = NH * NI + NH + NO * NH + NO;

/// Input index of (sector, channel).
#[inline]
pub fn idx(sector: usize, channel: usize) -> usize {
    channel * SECTORS + sector
}

/// Center angle of a sector (sector 0 points to +x, counter-clockwise in math terms;
/// world y points down, so on screen sector 2 is "down").
pub fn sector_angle(s: usize) -> f32 {
    s as f32 * TAU / SECTORS as f32
}

pub fn genes() -> Vec<Gene> {
    let d = default_genome();
    (0..N_GENES).map(|i| Gene::new(&format!("g{i}"), d[i], -4.0, 4.0)).collect()
}

/// Hand-wired start: hidden 0/1 compute the x/y steering as a weighted sum
/// over sectors (go toward food & prey, away from threats & obstacles),
/// hidden 2 fires on a clean split shot. Hidden 3..7 start silent.
pub fn default_genome() -> Vec<f32> {
    let mut g = vec![0.0; N_GENES];
    // Small enough that the steering units stay in tanh's linear range:
    // larger weights saturate them, the direction snaps to 8 compass points
    // and changing a weight changes nothing (untrainable).
    let weights = [0.075f32, -0.3, 0.15, -0.18]; // food, threat, prey, obstacle
    for s in 0..SECTORS {
        let (sin, cos) = sector_angle(s).sin_cos();
        for (c, w) in weights.iter().enumerate() {
            g[idx(s, c)] = w * cos; // h0 = x
            g[NI + idx(s, c)] = w * sin; // h1 = y
        }
    }
    g[2 * NI + SECTORS * 4 + 1] = 3.0; // h2 <- split shot
    let b1 = NH * NI;
    g[b1 + 2] = -1.5;
    let w2 = b1 + NH;
    g[w2] = 2.5;
    g[w2 + NH + 1] = 2.5;
    g[w2 + 2 * NH + 2] = 3.0;
    g[w2 + NO * NH + 2] = -0.5;
    g[w2 + NO * NH + 3] = -1.0; // eject off, but not on the edge
    g
}

/// Directions for training to search along (in gene units): changes that
/// keep the net's symmetry. Steering is the same rule in every direction, so
/// random changes to single weights mostly break it; these change how
/// strongly each channel steers, at what angle (go around instead of straight
/// toward / away), and the split unit. 16 directions instead of 332 weights.
pub fn search_basis() -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    for c in 0..CHANNELS.len() {
        for rot in [false, true] {
            let mut d = vec![0.0f32; N_GENES];
            for s in 0..SECTORS {
                let (sin, cos) = sector_angle(s).sin_cos();
                // Strength: (cos, sin); angle: (-sin, cos).
                let (dx, dy) = if rot { (-sin, cos) } else { (cos, sin) };
                d[idx(s, c)] = dx;
                d[NI + idx(s, c)] = dy;
            }
            out.push(d);
        }
    }
    let one = |i: usize| {
        let mut d = vec![0.0f32; N_GENES];
        d[i] = 1.0;
        d
    };
    let (b1, w2) = (NH * NI, NH * NI + NH);
    let b2 = w2 + NO * NH;
    for k in 0..GLOBALS.len() {
        out.push(one(2 * NI + SECTORS * CHANNELS.len() + k)); // split unit <- globals
    }
    out.push(one(b1 + 2)); // split unit bias
    out.push(one(b2 + 2)); // split output bias
    // Steering gain: both outputs together.
    let mut d = vec![0.0f32; N_GENES];
    d[w2] = 1.0;
    d[w2 + NH + 1] = 1.0;
    out.push(d);
    // Same for the steering units' biases is not symmetric; skip. Eject threshold:
    out.push(one(b2 + 3));
    out
}

pub struct RadarBot {
    g: Vec<f32>,
    per: Perception,
    x: [f32; NI],
    h: [f32; NH],
    y: [f32; NO],
}

impl RadarBot {
    pub fn new(genome: &[f32]) -> Self {
        let mut g = genome.to_vec();
        g.resize(N_GENES, 0.0);
        RadarBot { g, per: Perception::new(5.0), x: [0.0; NI], h: [0.0; NH], y: [0.0; NO] }
    }
}

#[inline]
fn sector_of(d: V2) -> usize {
    let a = d.y.atan2(d.x).rem_euclid(TAU);
    ((a / TAU * SECTORS as f32 + 0.5) as usize) % SECTORS
}

impl Agent for RadarBot {
    fn think(&mut self, o: &Observation) -> Action {
        let s = self.per.sense(o, 250.0, 200.0);
        if s.n_cells == 0 {
            return Action::toward(s.center);
        }
        let cfg = o.cfg();
        let c = s.center;
        let (big, small) = (s.big, s.smallest_mass);
        let view = (o.view_max - o.view_min).len() * 0.5;
        let mut x = [0.0f32; NI];

        o.for_each_pellet(|p| {
            let d = p.pos - c;
            x[idx(sector_of(d), 0)] += 1.0 / (1.0 + d.len() / 250.0);
        });
        let put_max = |x: &mut [f32; NI], d: V2, ch: usize, v: f32| {
            let i = idx(sector_of(d), ch);
            if v > x[i] {
                x[i] = v;
            }
        };
        let threat_of = |pos: V2, mass: f32, radius: f32| -> Option<f32> {
            if mass < cfg.eat_ratio * small {
                return None;
            }
            let reach = if mass * 0.5 >= cfg.eat_ratio * small { split_reach(cfg, mass) } else { radius };
            let range = reach + big.1 + 400.0;
            let dist = (pos - c).len();
            (dist < range).then(|| (1.0 - dist / range) * (mass / small / 2.0).min(1.0).max(0.5))
        };
        o.for_each_body(|b| {
            let d = b.pos - c;
            match b.kind {
                Kind::Cell => {
                    if let Some(t) = threat_of(b.pos, b.mass, b.radius) {
                        put_max(&mut x, d, 1, t);
                    } else if big.2 >= cfg.eat_ratio * b.mass {
                        let v = (b.mass / big.2 * 4.0).min(1.0) * (1.0 - d.len() / view).max(0.0);
                        put_max(&mut x, d, 2, v);
                    }
                }
                Kind::Ejected => {
                    if big.2 >= cfg.eat_ratio * b.mass {
                        x[idx(sector_of(d), 0)] += 3.0 / (1.0 + d.len() / 250.0);
                    }
                }
                Kind::Virus => {
                    if big.2 >= cfg.virus_eat_ratio * b.mass {
                        let gap = d.len() - big.1 - b.radius;
                        put_max(&mut x, d, 3, (1.0 - gap.max(0.0) / 400.0).max(0.0));
                    }
                }
            }
        });
        for r in &self.per.memory.cells {
            if !o.in_view(r.pos) {
                if let Some(t) = threat_of(r.pos, r.mass, r.radius) {
                    put_max(&mut x, r.pos - c, 1, t * 0.6);
                }
            }
        }
        // Known walls are obstacles in their direction.
        let m = big.1 + 500.0;
        let w = self.per.memory.walls;
        for (k, dir) in [V2::new(-1.0, 0.0), V2::new(0.0, -1.0), V2::new(1.0, 0.0), V2::new(0.0, 1.0)].into_iter().enumerate() {
            if let Some(pos) = w[k] {
                let dist = if k % 2 == 0 { (c.x - pos).abs() } else { (c.y - pos).abs() };
                if dist < m {
                    put_max(&mut x, dir, 3, 1.0 - dist / m);
                }
            }
        }
        for i in 0..SECTORS {
            x[idx(i, 0)] = (x[idx(i, 0)] / 6.0).tanh();
        }
        let gi = SECTORS * 4;
        x[gi] = (s.mass.max(1.0).log10() - 1.0) / 3.0;
        x[gi + 1] = s.split_shot as u8 as f32;
        x[gi + 2] = s.n_cells as f32 / cfg.max_cells as f32;
        x[gi + 3] = o.my_merge_progress();
        self.x = x;

        let g = &self.g;
        let (b1, w2) = (NH * NI, NH * NI + NH);
        let b2 = w2 + NO * NH;
        for h in 0..NH {
            let mut a = g[b1 + h];
            for i in 0..NI {
                a += g[h * NI + i] * self.x[i];
            }
            self.h[h] = a.tanh();
        }
        for k in 0..NO {
            let mut a = g[b2 + k];
            for h in 0..NH {
                a += g[w2 + k * NH + h] * self.h[h];
            }
            self.y[k] = a.tanh();
        }
        if self.y[2] > 0.0 && s.split_shot {
            return Action::toward(s.prey_pos.unwrap_or(c)).with_split(true);
        }
        let dir = V2::new(self.y[0], self.y[1]);
        let dir = if dir.len2() < 1e-4 { s.food.norm_or(V2::new(1.0, 0.0)) } else { dir.norm_or(V2::ZERO) };
        Action::toward(c + dir * 600.0).with_eject(self.y[3] > 0.0)
    }

    fn inspect(&self) -> Option<String> {
        let list = |j: &mut String, v: &[f32]| {
            for (k, x) in v.iter().enumerate() {
                let _ = write!(j, "{}{:.3}", if k > 0 { "," } else { "" }, x);
            }
        };
        let mut j = format!("{{\"type\":\"radar\",\"sectors\":{SECTORS},\"ni\":{NI},\"nh\":{NH},\"no\":{NO},\"channels\":[");
        j.push_str(&CHANNELS.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(","));
        j.push_str("],\"globals\":[");
        j.push_str(&GLOBALS.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(","));
        j.push_str("],\"outputs\":[");
        j.push_str(&OUTPUTS.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(","));
        j.push_str("],\"x\":[");
        list(&mut j, &self.x);
        j.push_str("],\"h\":[");
        list(&mut j, &self.h);
        j.push_str("],\"y\":[");
        list(&mut j, &self.y);
        j.push_str("],\"g\":[");
        list(&mut j, &self.g);
        j.push_str("]}");
        Some(j)
    }
}
