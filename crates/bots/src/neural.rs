//! A deliberately tiny neural net (13 → 6 → 3, 105 weights) on top of the
//! same senses the field bot uses. Small enough to draw every weight and
//! watch every activation live in the UI; the genetic search evolves it.

use crate::genome::Gene;
use crate::senses::Perception;
use sim::{Action, Agent, Observation, V2};
use std::fmt::Write;

pub const INPUTS: [&str; 13] = [
    "food x", "food y", "danger x", "danger y", "prey x", "prey y", "virus x", "virus y", "wall x", "wall y", "size", "prey near",
    "merge ready",
];
pub const OUTPUTS: [&str; 3] = ["move x", "move y", "split"];
pub const NI: usize = INPUTS.len();
pub const NH: usize = 6;
pub const NO: usize = OUTPUTS.len();
/// Layout: W1 (NH x NI, row per hidden unit), b1 (NH), W2 (NO x NH), b2 (NO).
pub const N_GENES: usize = NH * NI + NH + NO * NH + NO;

pub fn genes() -> Vec<Gene> {
    let d = default_genome();
    let mut g = Vec::with_capacity(N_GENES);
    for h in 0..NH {
        for i in 0..NI {
            g.push(Gene::new(&format!("w1_{h}_{i}"), d[g.len()], -4.0, 4.0));
        }
    }
    for h in 0..NH {
        g.push(Gene::new(&format!("b1_{h}"), d[g.len()], -4.0, 4.0));
    }
    for o in 0..NO {
        for h in 0..NH {
            g.push(Gene::new(&format!("w2_{o}_{h}"), d[g.len()], -4.0, 4.0));
        }
    }
    for o in 0..NO {
        g.push(Gene::new(&format!("b2_{o}"), d[g.len()], -4.0, 4.0));
    }
    g
}

/// Hand-wired starting point so evolution starts from a working bot:
/// h0/h1 sum the x/y steering senses (danger weighted most). h2 listens to
/// "prey near" and drives split, but starts well below the firing point: the
/// net is never told whether a split would land, so splitting whenever prey
/// is near loses ~15% (measured). It used to sit just below the threshold,
/// and the first training steps tipped it over that cliff; now the split
/// unit needs a clear push (+0.4 on its bias) before it fires. The other
/// units start silent for training to use.
pub fn default_genome() -> Vec<f32> {
    let mut g = vec![0.0f32; N_GENES];
    let w1 = |g: &mut Vec<f32>, h: usize, i: usize, v: f32| g[h * NI + i] = v;
    for (axis, h) in [(0usize, 0usize), (1, 1)] {
        w1(&mut g, h, axis, 0.8); // food
        w1(&mut g, h, 2 + axis, 2.5); // danger
        w1(&mut g, h, 4 + axis, 1.2); // prey
        w1(&mut g, h, 6 + axis, 1.0); // virus
        w1(&mut g, h, 8 + axis, 1.5); // wall
    }
    w1(&mut g, 2, 11, 4.0);
    let b1 = NH * NI;
    g[b1 + 2] = -3.85; // h2 at most tanh(0.15) = 0.15 -> split 3 * 0.15 - 1.5 < 0: off, with margin
    let w2 = b1 + NH;
    g[w2] = 2.0; // move x <- h0
    g[w2 + NH + 1] = 2.0; // move y <- h1
    g[w2 + 2 * NH + 2] = 3.0; // split <- h2
    g[w2 + NO * NH + 2] = -1.5;
    g
}

pub struct NeuralBot {
    g: Vec<f32>,
    per: Perception,
    x: [f32; NI],
    h: [f32; NH],
    y: [f32; NO],
    /// Units that feed an output (the others cannot change what it does: skipped).
    live: Vec<usize>,
    stats: Option<crate::units::Sink>,
}

impl NeuralBot {
    pub fn new(genome: &[f32]) -> Self {
        let mut g = genome.to_vec();
        g.resize(N_GENES, 0.0);
        let w2 = NH * NI + NH;
        let live = (0..NH).filter(|&h| (0..NO).any(|o| g[w2 + o * NH + h] != 0.0)).collect();
        NeuralBot { g, per: Perception::steering(), x: [0.0; NI], h: [0.0; NH], y: [0.0; NO], live, stats: None }
    }

    /// Record hidden activations into `sink` while playing.
    pub fn with_stats(mut self, sink: crate::units::Sink) -> Self {
        self.stats = Some(sink);
        self
    }

    fn forward(&mut self) {
        let g = &self.g;
        let b1 = NH * NI;
        let w2 = b1 + NH;
        let b2 = w2 + NO * NH;
        for &h in &self.live {
            let mut a = g[b1 + h];
            for i in 0..NI {
                a += g[h * NI + i] * self.x[i];
            }
            self.h[h] = a.tanh();
        }
        for o in 0..NO {
            let mut a = g[b2 + o];
            for &h in &self.live {
                a += g[w2 + o * NH + h] * self.h[h];
            }
            self.y[o] = a.tanh();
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

fn squash(v: V2) -> V2 {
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
        let wall = squash(s.wall);
        let virus = squash(s.virus * 2.0);
        let size = ((s.mass.max(1.0)).log10() - 1.0) / 3.0;
        let prey = squash(s.prey_field * 2.0);
        self.x = [
            s.food.x, s.food.y, danger.x, danger.y, prey.x, prey.y, virus.x, virus.y, wall.x, wall.y, size,
            prey.len(),
            o.my_merge_progress(),
        ];
        self.forward();
        let dir = V2::new(self.y[0], self.y[1]);
        let dir = if dir.len2() < 1e-4 { s.food.norm_or(V2::new(1.0, 0.0)) } else { dir.norm_or(V2::ZERO) };
        // "split" output: press space, toward where it moves. (Bots do not eject.)
        Action::toward(s.center + dir * 600.0).with_split(self.y[2] > 0.0)
    }

    fn inspect(&self) -> Option<String> {
        let mut j = String::from("{\"type\":\"net\",\"inputs\":[");
        let list = |j: &mut String, v: &[f32]| {
            for (k, x) in v.iter().enumerate() {
                let _ = write!(j, "{}{:.3}", if k > 0 { "," } else { "" }, x);
            }
        };
        j.push_str(&INPUTS.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(","));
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
        let _ = write!(j, "],\"ni\":{NI},\"nh\":{NH},\"no\":{NO}}}");
        Some(j)
    }
}
