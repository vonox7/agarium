use crate::genome::{Gene, gene};
use sim::{Action, Agent, Observation, Rng, V2};

pub fn random_genes() -> Vec<Gene> {
    vec![
        Gene::new("retarget", 0.15, 0.0, 1.0),
        Gene::new("radius", 800.0, 50.0, 3000.0),
        Gene::new("split_prob", 0.01, 0.0, 0.5),
        Gene::new("eject_prob", 0.01, 0.0, 0.5),
    ]
}

/// Baseline: pure random motion (and random splits/ejects). The floor any
/// real strategy must beat.
pub struct RandomBot {
    rng: Rng,
    g: Vec<f32>,
    target: Option<V2>,
}

impl RandomBot {
    pub fn new(genome: &[f32], seed: u64) -> Self {
        RandomBot { rng: Rng::new(seed), g: genome.to_vec(), target: None }
    }
}

impl Agent for RandomBot {
    fn think(&mut self, o: &Observation) -> Action {
        let c = o.my_center();
        let r = gene(&self.g, 1);
        if self.target.is_none() || self.rng.f32() < gene(&self.g, 0) {
            self.target = Some(c + V2::new(self.rng.range(-r, r), self.rng.range(-r, r)));
        }
        let split = self.rng.f32() < gene(&self.g, 2);
        let eject = self.rng.f32() < gene(&self.g, 3);
        Action::toward(self.target.unwrap()).with_split(split).with_eject(eject)
    }
}
