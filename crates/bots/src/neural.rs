//! The neural net: steering that cannot depend on which way the screen is turned.
//!
//! The field bot steers along a weighted sum of arrows (food, danger, prey,
//! virus, wall, hide) with fixed weights. This net keeps the arrows as
//! arrows and only learns *how much each one counts right now*:
//!
//!   move = g_food·food + g_danger·danger + g_prey·prey + g_virus·virus + g_wall·wall
//!        + g_hide·hide + g_sidestep·sidestep
//!
//! (sidestep: across the danger arrow, to the side where food, prey and open
//! space are; it makes "run past the threat" one gain instead of a balance
//! of several), where the gains g come from a small net (17 → 6 tanh → 7
//! gains + split)
//! that sees only facts that stay the same when the whole scene is rotated:
//! the arrows' lengths, how danger lines up with prey, food and walls (dot
//! products), size, merge ready, and the decision inputs (threat/prey reach
//! and size, danger strength, cells). Rotating the scene rotates the move
//! exactly, at any angle, diagonals included: nothing about directions has
//! to be learned, and every weight trains on every situation. (The x/y nets
//! learn "steer along x" and "steer along y" separately.)
//!
//! (Its first design read the arrows' x and y parts as separate inputs and
//! learned "steer along x" and "steer along y" as separate skills; in
//! training it never got better than its hand-wired start. This design gained
//! 10% over its start in 80 generations, on every one of 5 seeds; README.)
//!
//! Split: the net decides when, with "split shot" as an input (a split now
//! would land on the best prey, as the hunter checks), and the split is aimed
//! at that prey, not along the move.
//!
//! Hand-wired start: gains = the output biases, set to fixed values (a field
//! bot; hide and sidestep 0); unit 1 drives split from "prey near", off with
//! a margin, and "split shot" starts at 0 (wiring it like the hunter's split
//! check measured 10% worse: splitting costs a bot with one life more than
//! it gains; training decides); units 2 and 3 start with small fixed incoming weights and no
//! outgoing weight (the bot plays as without them, and training can use them
//! at once).

use crate::genome::Gene;
use crate::senses::Perception;
use sim::{Action, Agent, Kind, Observation, V2, split_reach};
use std::fmt::Write;

pub const ARROWS: [&str; 7] = ["food", "danger", "prey", "virus", "wall", "hide", "sidestep"];
pub const INPUTS: [&str; 17] = [
    "food strength", "danger strength", "prey strength", "virus strength", "wall strength", "danger·prey", "danger·food",
    "danger·wall", "size", "merge ready", "threat reach", "threat size", "danger raw", "prey reach", "prey size", "cells",
    "split shot",
];
pub const OUTPUTS: [&str; 8] = ["food gain", "danger gain", "prey gain", "virus gain", "wall gain", "hide gain", "sidestep gain", "split"];
/// Output index of split (the last; the arrow gains come first).
pub const SPLIT: usize = ARROWS.len();
/// Input index of "split shot".
pub const SHOT: usize = 16;
pub const NI: usize = INPUTS.len();
pub const NH: usize = 6;
pub const NO: usize = OUTPUTS.len();
/// Layout like neural: W1 (NH x NI), b1 (NH), W2 (NO x NH), b2 (NO).
pub const N_WEIGHTS: usize = NH * NI + NH + NO * NH + NO;
/// The weights, then the slacks ([`crate::genome::slack_genes`]).
pub const N_GENES: usize = N_WEIGHTS + 2;
pub const SLACK: usize = N_WEIGHTS;
pub const B1: usize = NH * NI;
pub const W2: usize = B1 + NH;
pub const B2: usize = W2 + NO * NH;

pub fn genes() -> Vec<Gene> {
    let d = default_genome();
    let mut g: Vec<Gene> = (0..N_WEIGHTS)
        .map(|i| {
            let name = if i < B1 {
                format!("{} > h{}", INPUTS[i % NI], i / NI + 1)
            } else if i < W2 {
                format!("bias h{}", i - B1 + 1)
            } else if i < B2 {
                format!("h{} > {}", (i - W2) % NH + 1, OUTPUTS[(i - W2) / NH])
            } else {
                format!("bias {}", OUTPUTS[i - B2])
            };
            Gene::new(&name, d[i], -4.0, 4.0)
        })
        .collect();
    g.extend(crate::genome::slack_genes());
    g
}

pub fn default_genome() -> Vec<f32> {
    let mut g = vec![0.0f32; N_GENES];
    // Gains: neural's hand-wired steering weights.
    for (o, v) in [0.8f32, 2.5, 1.2, 1.0, 1.5].into_iter().enumerate() {
        g[B2 + o] = v;
    }
    // Unit 1: split when prey is near (off with margin; see the module docs).
    g[2] = 4.0; // prey strength
    g[B1] = -3.85;
    g[W2 + SPLIT * NH] = 3.0;
    g[B2 + SPLIT] = -1.5;
    // Units 2 and 3: small fixed incoming weights, no outgoing weight yet.
    let mut k = 0.37f32;
    for j in 1..3 {
        for i in 0..NI {
            k = (k * 7.13 + 0.29).fract();
            g[j * NI + i] = (k - 0.5) * 0.5;
        }
    }
    g
}

pub struct NeuralBot {
    g: Vec<f32>,
    per: Perception,
    x: [f32; NI],
    h: [f32; NH],
    y: [f32; NO],
    live: Vec<usize>,
    stats: Option<crate::units::Sink>,
    /// The arrows of the last think (for the brain panel) and the move direction.
    arrows: [V2; ARROWS.len()],
    dir: V2,
}

impl NeuralBot {
    pub fn new(genome: &[f32]) -> Self {
        let mut g = genome.to_vec();
        g.resize(N_GENES, 0.0);
        let live = (0..NH).filter(|&h| (0..NO).any(|o| g[W2 + o * NH + h] != 0.0)).collect();
        let per = Perception::steering().with_slack(g[SLACK], g[SLACK + 1]);
        NeuralBot { g, per, x: [0.0; NI], h: [0.0; NH], y: [0.0; NO], live, stats: None, arrows: [V2::ZERO; ARROWS.len()], dir: V2::ZERO }
    }

    pub fn with_stats(mut self, sink: crate::units::Sink) -> Self {
        self.stats = Some(sink);
        self
    }

    fn forward(&mut self) {
        let g = &self.g;
        for &h in &self.live {
            let mut a = g[B1 + h];
            for i in 0..NI {
                a += g[h * NI + i] * self.x[i];
            }
            self.h[h] = a.tanh();
        }
        for o in 0..NO {
            let mut a = g[B2 + o];
            for &h in &self.live {
                a += g[W2 + o * NH + h] * self.h[h];
            }
            // Gains stay linear (a squashed gain would hide changes); split is tanh.
            self.y[o] = if o == SPLIT { a.tanh() } else { a };
        }
        if let Some(st) = &self.stats {
            let mut st = st.borrow_mut();
            st.n += 1.0;
            for &h in &self.live {
                let v = self.h[h] as f64;
                st.sum[h] += v;
                st.sum2[h] += v * v;
            }
        }
    }
}

/// Distance (beyond reach) over which "reach" inputs fall from 1 to 0.
const REACH_FALLOFF: f32 = 600.0;

/// The decision inputs (see the module docs), each 0..1:
/// * threat reach: 1 when a cell that can eat one of mine is within its reach
///   of it (its split jump if it can split onto it, else its own radius),
///   falling to 0 at REACH_FALLOFF beyond that. The closest such threat.
/// * threat size: that threat's mass relative to my biggest cell (log scale:
///   0 = same, 1 = 8x and more).
/// * danger strength: the summed danger before it is squashed (log scale).
/// * prey reach: like threat reach, for cells my biggest cell's split half
///   can eat, measured against my split jump. The best one (reach x size).
/// * prey size: that prey as a share of what a split half can eat.
/// * cells: my cell count / the most cells allowed.
/// `ratio`, `pratio`: threat and prey ratios (see [`Perception::threat_ratio`]).
pub(crate) fn decision(o: &Observation, s: &crate::senses::Senses, seen: &[crate::senses::Seen], ratio: f32, pratio: f32) -> [f32; 6] {
    let cfg = o.cfg();
    let (bp, _, bm) = s.big;
    let reach_of = |gap: f32| (1.0 - gap / REACH_FALLOFF).clamp(0.0, 1.0);
    let my_reach = split_reach(cfg, bm);
    let can_split = bm >= cfg.min_split_mass && s.n_cells < cfg.max_cells as usize;
    let (mut threat, mut threat_mass) = (0.0f32, 0.0f32);
    let (mut prey, mut prey_size, mut best) = (0.0f32, 0.0f32, 0.0f32);
    let mine: Vec<(V2, f32, f32)> = o.my_cells().map(|c| (c.pos, c.radius, c.mass)).collect();
    for b in seen.iter().filter(|b| b.kind == Kind::Cell) {
        // Threat: can eat at least my smallest cell.
        if b.mass >= ratio * s.smallest_mass {
            for &(p, r, m) in &mine {
                if b.mass < ratio * m {
                    continue;
                }
                let reach = if b.mass * 0.5 >= ratio * m { split_reach(cfg, b.mass) } else { b.radius };
                let t = reach_of((b.pos - p).len() - r - reach);
                if t > threat {
                    threat = t;
                    threat_mass = b.mass;
                }
            }
        } else if can_split && bm * 0.5 >= pratio * b.mass {
            // Prey for a split half of my biggest cell.
            let t = reach_of((b.pos - bp).len() - my_reach);
            let size = (b.mass / (bm * 0.5 / pratio)).min(1.0);
            if t * size > best {
                best = t * size;
                prey = t;
                prey_size = size;
            }
        }
    }
    let threat_size = if threat > 0.0 { ((threat_mass / bm.max(1.0)).max(1.0).log2() / 3.0).min(1.0) } else { 0.0 };
    let danger = (s.danger.len().ln_1p() / 21.0f32.ln()).min(1.0);
    [threat, threat_size, danger, prey, prey_size, s.n_cells as f32 / cfg.max_cells as f32]
}

/// Across `danger` (same length), to the side `toward` leans to (food, prey,
/// away from walls); with no lean, counter-clockwise. Turns with the scene,
/// so the net stays direction-free.
pub(crate) fn sidestep(danger: V2, toward: V2) -> V2 {
    let p = danger.perp();
    if p.dot(toward) < 0.0 { p * -1.0 } else { p }
}

pub(crate) fn squash(v: V2) -> V2 {
    let m = v.len();
    if m < 1e-6 { V2::ZERO } else { v * (m.tanh() / m) }
}

impl Agent for NeuralBot {
    fn think(&mut self, o: &Observation) -> Action {
        let s = self.per.sense(o, 250.0, 200.0);
        if s.n_cells == 0 {
            return Action::toward(s.center);
        }
        let danger = squash(s.danger);
        let (food, prey, wall) = (s.food, squash(s.prey_field * 2.0), squash(s.wall));
        let arrows = [food, danger, prey, squash(s.virus * 2.0), wall, s.hide, sidestep(danger, food + prey + wall)];
        let unit = |v: V2| v.norm_or(V2::ZERO);
        let dot = |a: V2, b: V2| unit(a).x * unit(b).x + unit(a).y * unit(b).y;
        let (tr, pr) = (self.per.threat_ratio(o), self.per.prey_ratio(o));
        let d = decision(o, &s, &self.per.seen, tr, pr);
        let target = crate::senses::split_target(o, &s, &self.per.seen, pr);
        let size = ((s.mass.max(1.0)).log10() - 1.0) / 3.0;
        self.x = [
            arrows[0].len(),
            arrows[1].len(),
            arrows[2].len(),
            arrows[3].len(),
            arrows[4].len(),
            dot(arrows[1], arrows[2]),
            dot(arrows[1], arrows[0]),
            dot(arrows[1], arrows[4]),
            size,
            o.my_merge_progress(),
            d[0],
            d[1],
            d[2],
            d[3],
            d[4],
            d[5],
            target.is_some() as u8 as f32,
        ];
        self.forward();
        let mut dir = V2::ZERO;
        for (k, a) in arrows.iter().enumerate() {
            dir += *a * self.y[k];
        }
        let dir = if dir.len2() < 1e-6 { s.food.norm_or(V2::new(1.0, 0.0)) } else { dir.norm_or(V2::ZERO) };
        self.arrows = arrows;
        self.dir = dir;
        // A split goes for the best prey, not along the blended move.
        match target {
            Some(p) if self.y[SPLIT] > 0.0 => Action::toward(p).with_split(true),
            _ => Action::toward(s.center + dir * 600.0).with_split(self.y[SPLIT] > 0.0),
        }
    }

    fn inspect(&self) -> Option<String> {
        let list = |j: &mut String, v: &[f32]| {
            for (k, x) in v.iter().enumerate() {
                let _ = write!(j, "{}{:.3}", if k > 0 { "," } else { "" }, x);
            }
        };
        let names = |v: &[&str]| v.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(",");
        let mut j = format!("{{\"type\":\"net\",\"ni\":{NI},\"nh\":{NH},\"no\":{NO},\"inputs\":[{}],\"outputs\":[{}],\"arrowNames\":[{}],\"arrows\":[", names(&INPUTS), names(&OUTPUTS), names(&ARROWS));
        list(&mut j, &self.arrows.iter().flat_map(|a| [a.x, a.y]).collect::<Vec<_>>());
        let _ = write!(j, "],\"dir\":[{:.3},{:.3}],\"x\":[", self.dir.x, self.dir.y);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The move does not depend on how the scene is turned: the inputs are
    /// lengths and dot products, so rotating every arrow rotates the move.
    #[test]
    fn inputs_do_not_change_when_the_scene_rotates() {
        let rot = |v: V2, a: f32| V2::new(v.x * a.cos() - v.y * a.sin(), v.x * a.sin() + v.y * a.cos());
        let arrows = [V2::new(0.3, 0.1), V2::new(-0.5, 0.7), V2::new(0.2, -0.4), V2::ZERO, V2::new(0.0, 0.9)];
        let feats = |a: &[V2; 5]| {
            let unit = |v: V2| v.norm_or(V2::ZERO);
            let dot = |p: V2, q: V2| unit(p).x * unit(q).x + unit(p).y * unit(q).y;
            [a[0].len(), a[1].len(), a[2].len(), dot(a[1], a[2]), dot(a[1], a[0]), dot(a[1], a[4])]
        };
        for ang in [0.3f32, 0.785, 2.0, 4.1] {
            let r = arrows.map(|v| rot(v, ang));
            for (x, y) in feats(&arrows).iter().zip(feats(&r)) {
                assert!((x - y).abs() < 1e-5);
            }
        }
    }
}
