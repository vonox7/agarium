use crate::genome::{Gene, gene};
use crate::senses::Memory;
use sim::{Action, Agent, Observation, Rng, V2};

pub fn wanderer_genes() -> Vec<Gene> {
    vec![Gene::new("turn_secs", 8.0, 0.5, 60.0)]
}

pub fn random_genes() -> Vec<Gene> {
    vec![
        Gene::new("retarget", 0.15, 0.0, 1.0),
        Gene::new("radius", 800.0, 50.0, 3000.0),
        Gene::new("split_prob", 0.01, 0.0, 0.5),
        Gene::new("eject_prob", 0.01, 0.0, 0.5),
    ]
}

/// Baseline: keeps a heading, turns now and then, bounces off walls it has
/// seen. Eats only what it bumps into.
pub struct Wanderer {
    rng: Rng,
    heading: V2,
    turn_secs: f32,
    mem: Memory,
}

impl Wanderer {
    pub fn new(genome: &[f32], seed: u64) -> Self {
        Wanderer { rng: Rng::new(seed), heading: V2::ZERO, turn_secs: gene(genome, 0).max(0.1), mem: Memory::new(1.0, 25) }
    }
}

impl Agent for Wanderer {
    fn think(&mut self, o: &Observation) -> Action {
        self.mem.update(o);
        let c = o.my_center();
        let think_secs = 3.0 / o.cfg().tick_rate as f32;
        if self.heading == V2::ZERO || self.rng.f32() < think_secs / self.turn_secs {
            let a = self.rng.range(0.0, std::f32::consts::TAU);
            self.heading = V2::new(a.cos(), a.sin());
        }
        let w = self.mem.walls;
        let near = |c: f32, wall: Option<f32>| wall.is_some_and(|x| (c - x).abs() < 300.0);
        if near(c.x, w[0]) { self.heading.x = self.heading.x.abs(); }
        if near(c.x, w[2]) { self.heading.x = -self.heading.x.abs(); }
        if near(c.y, w[1]) { self.heading.y = self.heading.y.abs(); }
        if near(c.y, w[3]) { self.heading.y = -self.heading.y.abs(); }
        Action::toward(c + self.heading * 600.0)
    }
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
