//! Hidden units of the nets (neural, radar), as training sees them.
//!
//! Training only tries changes to the *active* units: every extra weight in
//! the search makes each game's signal per weight weaker, and a silent unit
//! (zero weights in and out) gets almost no signal anyway. So a run starts
//! with the hand-wired units and grows one at a time on request:
//! * **grow**: small random weights in, zero weight out. The bot plays exactly
//!   as before, but the new unit already reacts to the senses, so a trial
//!   change to its outgoing weight shows in play right away (Net2Net/GradMax
//!   style: grow without changing what the net does).
//! * **prune**: a unit whose output barely varies is just a constant. Its
//!   average is folded into what it feeds (neural: the output biases; radar:
//!   nothing, a constant shift of every direction score changes nothing) and
//!   its weights are zeroed. How much a unit matters is measured in play
//!   ([`UnitStats`], [`effects`]): how much its output varies, times its
//!   outgoing weight.

use crate::{neural, radar};
use std::cell::RefCell;
use std::rc::Rc;

/// Hidden units of a kind (0: not a net).
pub fn count(kind: &str) -> usize {
    match kind {
        "neural" => neural::NH,
        "radar" => radar::NH,
        _ => 0,
    }
}

/// For each gene, the hidden unit it belongs to (None: always trained,
/// such as output biases and the split head).
pub fn of_genes(kind: &str) -> Vec<Option<usize>> {
    match kind {
        "neural" => {
            use neural::{NH, NI, NO};
            let mut v = Vec::with_capacity(neural::N_GENES);
            v.extend((0..NH * NI).map(|i| Some(i / NI)));
            v.extend((0..NH).map(Some));
            v.extend((0..NO * NH).map(|i| Some(i % NH)));
            v.extend((0..NO).map(|_| None));
            v
        }
        "radar" => {
            use radar::{B1, HEAD, N_GENES, NF, W2};
            (0..N_GENES)
                .map(|i| match i {
                    _ if i < B1 => Some(i / NF),
                    _ if i < W2 => Some(i - B1),
                    _ if i < HEAD => Some(i - W2),
                    _ => None,
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

/// The units a fresh run trains: the hand-wired ones (neural: move x, move y,
/// split; radar: the first unit), plus any unit the genome already uses.
pub fn initial(kind: &str, genome: &[f32]) -> Vec<bool> {
    let wired: &[usize] = match kind {
        "neural" => &[0, 1, 2],
        "radar" => &[0],
        _ => &[],
    };
    let mut a = vec![false; count(kind)];
    for &j in wired {
        a[j] = true;
    }
    for (i, u) in of_genes(kind).into_iter().enumerate() {
        if let (Some(j), Some(&v)) = (u, genome.get(i))
            && v != 0.0
        {
            a[j] = true;
        }
    }
    a
}

/// Unit `j` gets small random incoming weights (from `normal`), bias 0 and
/// zero outgoing weights: the bot plays exactly as before.
pub fn grow(kind: &str, genome: &mut [f32], j: usize, mut normal: impl FnMut() -> f32) {
    // About 1/sqrt(inputs): the unit's input sum is then of order 1, inside tanh's useful range.
    let (row, n) = match kind {
        "neural" => (j * neural::NI, neural::NI),
        "radar" => (j * radar::NF, radar::NF),
        _ => return,
    };
    let sd = 1.0 / (n as f32).sqrt();
    clear(kind, genome, j);
    for w in &mut genome[row..row + n] {
        *w = (normal() * sd).clamp(-1.0, 1.0);
    }
}

/// Unit `j` removed: its average output `mean` (measured in play) folded into
/// what it feeds, then all its weights zeroed.
pub fn prune(kind: &str, genome: &mut [f32], j: usize, mean: f32) {
    if kind == "neural" {
        use neural::{NH, NI, NO};
        let (w2, b2) = (NH * NI + NH, NH * NI + NH + NO * NH);
        for o in 0..NO {
            genome[b2 + o] = (genome[b2 + o] + genome[w2 + o * NH + j] * mean).clamp(-4.0, 4.0);
        }
    }
    clear(kind, genome, j);
}

fn clear(kind: &str, genome: &mut [f32], j: usize) {
    for (g, u) in genome.iter_mut().zip(of_genes(kind)) {
        if u == Some(j) {
            *g = 0.0;
        }
    }
}

/// Hidden activations seen in play, summed over a bot's decisions.
#[derive(Clone, Debug, Default)]
pub struct UnitStats {
    pub n: f64,
    /// Per unit: sum of the activation and of its square (neural: over time;
    /// radar: averaged over the 8 directions).
    pub sum: Vec<f64>,
    pub sum2: Vec<f64>,
    /// Radar: per unit, sum of its spread across the 8 directions (standard
    /// deviation), which is all that matters to the softmax.
    pub spread: Vec<f64>,
}

impl UnitStats {
    pub fn new(units: usize) -> Self {
        UnitStats { n: 0.0, sum: vec![0.0; units], sum2: vec![0.0; units], spread: vec![0.0; units] }
    }
}

pub type Sink = Rc<RefCell<UnitStats>>;

/// Per unit: (effect, average output). Effect = how much the unit moves what
/// it feeds, on average (neural: standard deviation of its output times the
/// summed size of its outgoing weights; radar: its spread across directions
/// times its weight into the score). Units that feed nothing have effect 0.
pub fn effects(kind: &str, genome: &[f32], st: &UnitStats) -> Vec<(f32, f32)> {
    let n = st.n.max(1.0);
    (0..count(kind))
        .map(|j| {
            let mean = st.sum[j] / n;
            let out: f64 = match kind {
                "neural" => {
                    let w2 = neural::NH * neural::NI + neural::NH;
                    (0..neural::NO).map(|o| genome[w2 + o * neural::NH + j].abs() as f64).sum()
                }
                _ => genome[radar::W2 + j].abs() as f64,
            };
            let vary = if kind == "radar" { st.spread[j] / n } else { (st.sum2[j] / n - mean * mean).max(0.0).sqrt() };
            ((vary * out) as f32, mean as f32)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn genes_map_to_units() {
        for kind in ["neural", "radar"] {
            let u = of_genes(kind);
            assert_eq!(u.len(), crate::genes(kind).unwrap().len());
            for j in 0..count(kind) {
                assert!(u.iter().filter(|&&x| x == Some(j)).count() > 3);
            }
        }
        // Fresh runs train the hand-wired units only.
        assert_eq!(initial("neural", &neural::default_genome()), [true, true, true, false, false, false]);
        assert_eq!(initial("radar", &radar::default_genome()), [true, false, false, false, false, false]);
    }

    #[test]
    fn grow_keeps_outputs_and_prune_zeroes() {
        let mut g = neural::default_genome();
        let before = g.clone();
        let mut k = 0.0f32;
        grow("neural", &mut g, 4, || {
            k += 0.37;
            k.sin()
        });
        let u = of_genes("neural");
        for (i, (a, b)) in before.iter().zip(&g).enumerate() {
            if u[i] != Some(4) {
                assert_eq!(a, b);
            }
        }
        let w2 = neural::NH * neural::NI + neural::NH;
        assert!((0..neural::NO).all(|o| g[w2 + o * neural::NH + 4] == 0.0), "grown unit feeds nothing yet");
        assert!(g[4 * neural::NI..5 * neural::NI].iter().any(|&w| w != 0.0));
        // Pruning h2 (split unit): its average is folded into the split bias.
        let b2 = w2 + neural::NO * neural::NH;
        let split_bias = g[b2 + 2];
        prune("neural", &mut g, 2, -0.5);
        assert!((g[b2 + 2] - (split_bias - 1.5)).abs() < 1e-6);
        assert!(g.iter().zip(&u).all(|(&v, &x)| x != Some(2) || v == 0.0));
    }
}
