//! "Radar" net: the view around the bot is split into 8 direction sectors,
//! each with 4 channels (food, threat, prey, obstacle).
//!
//! It decides where to go by scoring each of the 8 directions with one small
//! shared net, then steering along a softmax-weighted blend of them. The net
//! for direction s sees, per channel, the value straight ahead (sector s),
//! beside it (s-1 and s+1, summed) and behind it (s+4), plus 4 globals: 16
//! features -> 6 tanh hidden units -> 1 score. Sharing one net across the
//! directions makes the bot behave the same in every direction by design,
//! and blending makes the direction change smoothly with every weight, so
//! training gets a signal from all of them. (The first radar summed sectors
//! into x/y through tanh units; those saturated, the direction snapped to 8
//! compass points and weights barely mattered.)
//!
//! Split: one linear unit over the globals plus the strongest prey and threat
//! signal anywhere. (Bots do not eject.) Nothing checks whether a split would
//! land: when to split is the net's to learn. It splits toward where it goes.

use crate::genome::Gene;
use crate::senses::{Perception, sector_of};
use sim::{Action, Agent, Kind, Observation, V2, split_reach};
use std::f32::consts::TAU;
use std::fmt::Write;

pub const SECTORS: usize = crate::senses::SECTORS;
/// Food weight (≈ close pellets) at which a sector counts as full when it is the richest.
const FOOD_FULL: f32 = 4.0;
pub const CHANNELS: [&str; 4] = ["food", "threat", "prey", "obstacle"];
pub const GLOBALS: [&str; 3] = ["size", "cells", "merge ready"];
/// Sensed values: 8 sectors x 4 channels + globals.
pub const NI: usize = SECTORS * CHANNELS.len() + GLOBALS.len();
pub const PLACES: [&str; 3] = ["ahead", "beside", "behind"];
/// Features of one direction.
pub const NF: usize = CHANNELS.len() * PLACES.len() + GLOBALS.len();
pub const NH: usize = 6;
/// Inputs of the split unit: globals + strongest prey + strongest threat.
pub const NA: usize = GLOBALS.len() + 2;
pub const HEADS: [&str; 1] = ["split"];
/// Layout: W1 (NH x NF), b1 (NH), W2 (NH: hidden -> score), then per head NA weights + bias.
pub const N_GENES: usize = NH * NF + NH + NH + HEADS.len() * (NA + 1);
pub const B1: usize = NH * NF;
pub const W2: usize = B1 + NH;
pub const HEAD: usize = W2 + NH;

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

/// Names of the direction features, in order.
pub fn feature_names() -> Vec<String> {
    let mut v: Vec<String> = CHANNELS.iter().flat_map(|c| PLACES.iter().map(move |p| format!("{c} {p}"))).collect();
    v.extend(GLOBALS.iter().map(|g| g.to_string()));
    v
}

/// Names of the split unit inputs.
pub fn head_input_names() -> Vec<String> {
    let mut v: Vec<String> = GLOBALS.iter().map(|g| g.to_string()).collect();
    v.push("most prey".into());
    v.push("most threat".into());
    v
}

pub fn genes() -> Vec<Gene> {
    let d = default_genome();
    let f = feature_names();
    let a = head_input_names();
    (0..N_GENES)
        .map(|i| {
            let name = if i < B1 {
                format!("{} > h{}", f[i % NF], i / NF + 1)
            } else if i < W2 {
                format!("bias h{}", i - B1 + 1)
            } else if i < HEAD {
                format!("h{} > score", i - W2 + 1)
            } else {
                let (k, j) = ((i - HEAD) / (NA + 1), (i - HEAD) % (NA + 1));
                if j < NA { format!("{} > {}", a[j], HEADS[k]) } else { format!("bias {}", HEADS[k]) }
            };
            Gene::new(&name, d[i], -4.0, 4.0)
        })
        .collect()
}

/// Hand-wired start: hidden 1 likes food and prey ahead, dislikes threats and
/// obstacles ahead or beside, and likes a threat behind (running away).
/// Split starts just below firing on the strongest prey (it is never told
/// whether a split would land, so blind splits lose mass; training decides
/// when). Hidden 2..6 start silent for training to use.
pub fn default_genome() -> Vec<f32> {
    let mut g = vec![0.0; N_GENES];
    let f = |c: usize, p: usize| c * PLACES.len() + p;
    for (i, w) in [
        (f(0, 0), 1.0f32),
        (f(0, 1), 0.3),
        (f(1, 0), -3.0),
        (f(1, 1), -1.5),
        (f(1, 2), 1.0),
        (f(2, 0), 1.5),
        (f(3, 0), -2.0),
        (f(3, 1), -0.5),
    ] {
        g[i] = w;
    }
    g[W2] = 3.0;
    g[HEAD + GLOBALS.len()] = 1.0; // most prey > split
    g[HEAD + NA] = -1.05; // split bias: off even at full prey, barely
    g
}

pub struct RadarBot {
    g: Vec<f32>,
    per: Perception,
    /// Sensed values (8 sectors x 4 channels + globals).
    x: [f32; NI],
    /// Hidden activations per direction.
    h: [[f32; NH]; SECTORS],
    /// Score and softmax share per direction.
    score: [f32; SECTORS],
    p: [f32; SECTORS],
    dir: V2,
    /// Split unit value.
    y: [f32; HEADS.len()],
    /// Units that feed the score (the others cannot change what it does: skipped).
    live: Vec<usize>,
    stats: Option<crate::units::Sink>,
}

impl RadarBot {
    pub fn new(genome: &[f32]) -> Self {
        let mut g = genome.to_vec();
        g.resize(N_GENES, 0.0);
        RadarBot { g, per: Perception::radar(), x: [0.0; NI], h: [[0.0; NH]; SECTORS], score: [0.0; SECTORS], p: [0.0; SECTORS], dir: V2::ZERO, y: [0.0; HEADS.len()], live: Vec::new(), stats: None }
            .with_live()
    }

    fn with_live(mut self) -> Self {
        self.live = (0..NH).filter(|&j| self.g[W2 + j] != 0.0).collect();
        self
    }

    /// Record hidden activations into `sink` while playing.
    pub fn with_stats(mut self, sink: crate::units::Sink) -> Self {
        self.stats = Some(sink);
        self
    }

    /// Features of direction `s`.
    pub fn features(x: &[f32; NI], s: usize) -> [f32; NF] {
        let mut f = [0.0f32; NF];
        for c in 0..CHANNELS.len() {
            f[c * 3] = x[idx(s, c)];
            f[c * 3 + 1] = x[idx((s + 1) % SECTORS, c)] + x[idx((s + SECTORS - 1) % SECTORS, c)];
            f[c * 3 + 2] = x[idx((s + SECTORS / 2) % SECTORS, c)];
        }
        f[CHANNELS.len() * 3..].copy_from_slice(&x[SECTORS * CHANNELS.len()..]);
        f
    }

    fn decide(&mut self) {
        let g = &self.g;
        for s in 0..SECTORS {
            let f = Self::features(&self.x, s);
            let mut score = 0.0;
            for &j in &self.live {
                let mut a = g[B1 + j];
                for (i, fi) in f.iter().enumerate() {
                    a += g[j * NF + i] * fi;
                }
                let h = a.tanh();
                self.h[s][j] = h;
                score += g[W2 + j] * h;
            }
            self.score[s] = score;
        }
        if let Some(st) = &self.stats {
            let mut st = st.borrow_mut();
            st.n += 1.0;
            for &j in &self.live {
                let m = (0..SECTORS).map(|s| self.h[s][j] as f64).sum::<f64>() / SECTORS as f64;
                let var = (0..SECTORS).map(|s| (self.h[s][j] as f64 - m).powi(2)).sum::<f64>() / SECTORS as f64;
                st.sum[j] += m;
                st.sum2[j] += m * m;
                st.spread[j] += var.sqrt();
            }
        }
        let max = self.score.iter().cloned().fold(f32::MIN, f32::max);
        for (p, sc) in self.p.iter_mut().zip(&self.score) {
            *p = (sc - max).exp();
        }
        let sum: f32 = self.p.iter().sum();
        let mut dir = V2::ZERO;
        for (s, p) in self.p.iter_mut().enumerate() {
            *p /= sum;
            let (sin, cos) = sector_angle(s).sin_cos();
            dir = dir + V2::new(cos, sin) * *p;
        }
        self.dir = dir;
        let gi = SECTORS * CHANNELS.len();
        let most = |c: usize| (0..SECTORS).map(|s| self.x[idx(s, c)]).fold(0.0f32, f32::max);
        let mut a = [0.0f32; NA];
        a[..GLOBALS.len()].copy_from_slice(&self.x[gi..]);
        a[GLOBALS.len()] = most(2);
        a[GLOBALS.len() + 1] = most(1);
        for (k, y) in self.y.iter_mut().enumerate() {
            let o = HEAD + k * (NA + 1);
            let v = g[o + NA] + a.iter().enumerate().map(|(i, ai)| g[o + i] * ai).sum::<f32>();
            *y = v.tanh();
        }
    }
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

        // Food: nearby pellets count much more than far ones (inverse square
        // past the cell's own size), so the sectors differ clearly. Summed
        // per sector by the perception, in its pass over the food.
        let near = big.1 + 150.0;
        let food_w = |d: V2| 1.0 / (1.0 + d.len2() / (near * near));
        x[..SECTORS].copy_from_slice(&self.per.food_sectors);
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
        for b in &self.per.seen {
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
                        x[idx(sector_of(d), 0)] += 3.0 * food_w(d);
                    }
                }
                Kind::Virus => {
                    if big.2 >= cfg.virus_eat_ratio * b.mass {
                        let gap = d.len() - big.1 - b.radius;
                        put_max(&mut x, d, 3, (1.0 - gap.max(0.0) / 400.0).max(0.0));
                    }
                }
            }
        }
        // Map edges on screen are obstacles in their direction.
        let m = big.1 + 500.0;
        let w = o.visible_edges();
        for (k, dir) in [V2::new(-1.0, 0.0), V2::new(0.0, -1.0), V2::new(1.0, 0.0), V2::new(0.0, 1.0)].into_iter().enumerate() {
            if let Some(pos) = w[k] {
                let dist = if k % 2 == 0 { (c.x - pos).abs() } else { (c.y - pos).abs() };
                if dist < m {
                    put_max(&mut x, dir, 3, 1.0 - dist / m);
                }
            }
        }
        // Relative to the richest sector (1 = the best direction for food), so
        // plenty of food everywhere still shows where there is most; a little
        // food stays small.
        let richest = (0..SECTORS).map(|i| x[idx(i, 0)]).fold(FOOD_FULL, f32::max);
        for i in 0..SECTORS {
            x[idx(i, 0)] /= richest;
        }
        let gi = SECTORS * CHANNELS.len();
        x[gi] = (s.mass.max(1.0).log10() - 1.0) / 3.0;
        x[gi + 1] = s.n_cells as f32 / cfg.max_cells as f32;
        x[gi + 2] = o.my_merge_progress();
        self.x = x;
        self.decide();
        // The blend can cancel out (equal pulls from opposite sides): then
        // follow the strongest direction.
        let dir = if self.dir.len2() < 1e-6 {
            let best = (0..SECTORS).max_by(|&a, &b| self.p[a].total_cmp(&self.p[b])).unwrap_or(0);
            let (sin, cos) = sector_angle(best).sin_cos();
            V2::new(cos, sin)
        } else {
            self.dir.norm_or(V2::ZERO)
        };
        Action::toward(c + dir * 600.0).with_split(self.y[0] > 0.0)
    }

    fn inspect(&self) -> Option<String> {
        let list = |j: &mut String, v: &[f32]| {
            for (k, x) in v.iter().enumerate() {
                let _ = write!(j, "{}{:.3}", if k > 0 { "," } else { "" }, x);
            }
        };
        let names = |v: &[String]| v.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(",");
        let mut j = format!("{{\"type\":\"radar\",\"sectors\":{SECTORS},\"nf\":{NF},\"nh\":{NH},\"na\":{NA},\"channels\":[");
        j.push_str(&CHANNELS.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(","));
        j.push_str("],\"globals\":[");
        j.push_str(&GLOBALS.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(","));
        j.push_str("],\"features\":[");
        j.push_str(&names(&feature_names()));
        j.push_str("],\"heads\":[\"split\"],\"headInputs\":[");
        j.push_str(&names(&head_input_names()));
        j.push_str("],\"x\":[");
        list(&mut j, &self.x);
        j.push_str("],\"h\":[");
        list(&mut j, &self.h.concat());
        j.push_str("],\"score\":[");
        list(&mut j, &self.score);
        j.push_str("],\"p\":[");
        list(&mut j, &self.p);
        let _ = write!(j, "],\"dir\":[{:.3},{:.3}],\"y\":[", self.dir.x, self.dir.y);
        list(&mut j, &self.y);
        j.push_str("],\"g\":[");
        list(&mut j, &self.g);
        j.push_str("]}");
        Some(j)
    }
}
