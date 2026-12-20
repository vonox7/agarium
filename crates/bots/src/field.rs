use crate::genome::{Gene, gene, slack_genes};
use crate::senses::{Perception, Senses};
use sim::{Action, Agent, Observation, Rng, V2};
use std::fmt::Write;

/// Gene layout of the potential-field bot: its own genes, then the slacks.
pub fn genes() -> Vec<Gene> {
    let mut g = own_genes();
    g.extend(slack_genes());
    g
}

/// The field bot's genes without the slacks (the tracker adds its own after these).
fn own_genes() -> Vec<Gene> {
    vec![
        Gene::new("food", 1.0, 0.0, 5.0),
        Gene::new("prey", 1.0, 0.0, 8.0),
        Gene::new("threat", 4.0, 0.0, 20.0),
        Gene::new("threat_margin", 250.0, 0.0, 1200.0),
        Gene::new("virus", 0.5, 0.0, 4.0),
        Gene::new("wall", 2.0, 0.0, 8.0),
        Gene::new("wall_margin", 200.0, 0.0, 800.0),
        Gene::new("hide", 0.0, 0.0, 10.0),
        Gene::new("split_kill", 0.0, 0.0, 1.0),
        Gene::new("split_max_cells", 4.0, 1.0, 16.0),
        Gene::new("split_min_prey", 0.06, 0.0, 0.4),
    ]
}

/// Field genes before the slacks.
pub const OWN: usize = 11;
/// Gene layout of the tracker: the field bot's own genes, three that use
/// motion (see [`Perception::tracking`]), then the slacks. With the motion
/// genes at 0 it plays exactly like the field bot with the same genes.
pub fn tracker_genes() -> Vec<Gene> {
    let mut g = own_genes();
    g.push(Gene::new("threat_ahead", 0.25, 0.0, 2.0));
    g.push(Gene::new("prey_ahead", 0.5, 0.0, 2.0));
    g.push(Gene::new("approach", 1.0, 0.0, 4.0));
    g.extend(slack_genes());
    g
}

/// Steering = weighted sum of the sensed vectors. Different weights give
/// clearly different personalities (hunter, farmer, coward...).
pub struct FieldBot {
    g: Vec<f32>,
    rng: Rng,
    per: Perception,
    wander: V2,
    last: Option<(Senses, V2, bool)>,
}

impl FieldBot {
    pub fn new(genome: &[f32], seed: u64) -> Self {
        let per = Perception::new().with_slack(gene(genome, OWN), gene(genome, OWN + 1));
        FieldBot { per, g: genome.to_vec(), rng: Rng::new(seed), wander: V2::ZERO, last: None }
    }

    /// The tracker: a field bot that sees how cells move ([`tracker_genes`]).
    pub fn tracker(genome: &[f32], seed: u64) -> Self {
        let per = Perception::tracking(gene(genome, OWN), gene(genome, OWN + 1), gene(genome, OWN + 2)).with_slack(gene(genome, OWN + 3), gene(genome, OWN + 4));
        FieldBot { per, ..FieldBot::new(genome, seed) }
    }
}

impl Agent for FieldBot {
    fn think(&mut self, o: &Observation) -> Action {
        let g = &self.g;
        let s = self.per.sense(o, gene(g, 3), gene(g, 6));
        if s.n_cells == 0 {
            return Action::toward(s.center);
        }
        let mut force = s.food * g[0]
            + s.prey * g[1]
            + s.danger * g[2]
            + s.virus * g[4]
            + s.wall * g[5]
            + s.hide * g[7];
        let split = g[8] > 0.5
            && s.split_shot
            && !s.threatened
            && (s.n_cells as f32) <= g[9]
            && s.prey_ratio >= g[10];
        if split {
            let p = s.prey_pos.unwrap();
            self.last = Some((s, p, true));
            return Action::toward(p).with_split(true);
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
            ("virus", s.virus, g[4]),
            ("wall", s.wall, g[5]),
            ("hide", s.hide, g[7]),
        ];
        let mut j = String::from("{\"type\":\"field\",\"terms\":[");
        for (k, (n, v, w)) in terms.iter().enumerate() {
            let _ = write!(j, "{}[\"{n}\",{:.4},{:.4},{:.3}]", if k > 0 { "," } else { "" }, v.x, v.y, w);
        }
        let d = *target - s.center;
        let _ = write!(
            j,
            "],\"dir\":[{:.4},{:.4}],\"split\":{split},\"threatened\":{},\"walls\":{}}}",
            d.norm_or(V2::ZERO).x,
            d.norm_or(V2::ZERO).y,
            s.threatened,
            s.edges
        );
        Some(j)
    }
}
