//! Training: an evolution strategy over a bot's genome, split into
//! independent "arena" games so a pool of workers (one wasm instance each)
//! can run them in parallel.
//!
//! Every generation, all candidates play together: each gets `copies` bots in
//! the same arenas as a fixed set of opponents. Candidates are the current
//! bot ("center"), pairs of small opposite changes to it (center + e and
//! center - e), and the unchanged starting genome ("start") as a yardstick.
//!
//! Score, per candidate, from samples taken every second:
//! * **life**: mean ln(1 + mass / 10), zero after death. Only the first
//!   life counts for every part: bots under test never respawn, and the
//!   opponents (who do, so the map stays full) stop scoring when first eaten.
//! * **place**: leaderboard place, top-heavy: 1st counts 1, 2nd 1/2, 3rd 1/3...
//! * **size**: its mass as a share of the leader's mass.
//!
//! Place and size can count only the end of each game (`last_secs`, e.g. 10:
//! the last 10 seconds). Life always counts the whole game.
//!
//! Each part is divided by the opponents' average for that part, so 1.0 =
//! "as good as an average fixed opponent", and the weighted mean of the three
//! is the fitness. Use fresh comparison games to measure progress because
//! the population of trial bots changes with the center.
//!
//! Update (OpenAI-style evolution strategy): a game cannot be differentiated,
//! so there is no backpropagation; instead the gradient is *estimated*. Each
//! pair (+e, -e) shares an arena but gets different spawns. Their score
//! differences (as ranks, robust to outliers), weighted by
//! their directions e, add up to an estimate of "which way is better". Adam
//! steps the center that way. Genes are scaled to 0..1 by their ranges.
//! Training is open-ended: it runs until paused.
//!
//! Nets (neural, radar) only train their *active* hidden units (see
//! [`bots::units`]): a run starts with the hand-wired ones, and units are
//! added or pruned by hand between generations. Fewer weights tried at once
//! give each game a clearer signal per weight.

use crate::Match;
use bots::{Gene, Spec};
use sim::{Config, Rng, World};
use std::fmt::Write;

/// One candidate's result: (life, place, size), both relative to the
/// opponents' average (`rel`) and as raw values (`raw`). See [`Scorer`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Score {
    pub rel: [f64; 3],
    pub raw: [f64; 3],
}

impl Score {
    pub fn total(&self, w: [f64; 3]) -> f64 {
        let ws = (w[0] + w[1] + w[2]).max(1e-9);
        (self.rel[0] * w[0] + self.rel[1] * w[1] + self.rel[2] * w[2]) / ws
    }
    fn add(&mut self, o: &Score, f: f64) {
        for k in 0..3 {
            self.rel[k] += o.rel[k] * f;
            self.raw[k] += o.raw[k] * f;
        }
    }
}

/// Running per-player sums of the score parts, sampled every second:
/// * **life**: ln(1 + mass / 10), averaged over the whole game, 0 from the
///   first death on. It joins staying alive and growing: dying early costs
///   every second left, and survivors still differ by how big they got. (It
///   replaced "time alive", the same 1.0 for most bots: 80-90% of the tuned
///   radar and coward candidates live the whole game, so it told nothing.)
/// * **place**: leaderboard place, top-heavy (1st 1, 2nd 1/2, 3rd 1/3...).
/// * **size**: mass as a share of the leader's.
///
/// Time alive is still kept, for display ([`Scorer::alive`]).
pub struct Scorer {
    /// life, place, size, time alive.
    sums: Vec<[f64; 4]>,
    samples: u32,
    /// Samples counted for place and size (those after `from_tick`).
    late: u32,
    from_tick: u32,
    every: u32,
    order: Vec<(f32, usize)>,
}

impl Scorer {
    pub fn new(players: usize, tick_rate: u32) -> Self {
        Scorer { sums: vec![[0.0; 4]; players], samples: 0, late: 0, from_tick: 0, every: tick_rate.max(1), order: Vec::new() }
    }
    /// Place and size only from the last `last_secs` seconds of a game of
    /// `ticks` ticks (0 = the whole game); life always counts the whole game.
    pub fn tail(players: usize, tick_rate: u32, ticks: u32, last_secs: f64) -> Self {
        let mut s = Scorer::new(players, tick_rate);
        if last_secs > 0.0 {
            s.from_tick = ticks.saturating_sub((last_secs * tick_rate as f64).round() as u32);
        }
        s
    }
    pub fn observe(&mut self, w: &World) {
        if !w.tick.is_multiple_of(self.every) {
            return;
        }
        self.samples += 1;
        let late = w.tick > self.from_tick;
        self.late += late as u32;
        self.order.clear();
        self.order.extend(w.players.iter().enumerate().filter(|(_, p)| p.alive).map(|(i, p)| (p.mass, i)));
        self.order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let top = self.order.first().map_or(1.0, |o| o.0.max(1.0)) as f64;
        for (rank, &(mass, i)) in self.order.iter().enumerate() {
            // Only the first life counts: once eaten, a player scores 0 for the
            // rest of the game, even if it respawns. Dying is final.
            if w.players[i].stats.deaths > 0 {
                continue;
            }
            let s = &mut self.sums[i];
            s[0] += (1.0 + mass as f64 / 10.0).ln();
            s[3] += 1.0;
            if late {
                s[1] += 1.0 / (rank + 1) as f64;
                s[2] += mass as f64 / top;
            }
        }
    }
    /// Raw averages for player `i`: life, place, size.
    pub fn raw(&self, i: usize) -> [f64; 3] {
        let (n, late) = (self.samples.max(1) as f64, self.late.max(1) as f64);
        let s = self.sums[i];
        [s[0] / n, s[1] / late, s[2] / late]
    }
    /// Share of the game player `i` was alive on its first life.
    pub fn alive(&self, i: usize) -> f64 {
        self.sums[i][3] / self.samples.max(1) as f64
    }
}

/// About how many bots under test a training game has (copies are rounded
/// down to fit): with 3x as many opponents that is a 200-bot game.
const TEST_BOTS: usize = 52;

/// What to train and how. Parsed from `key = value` lines.
#[derive(Clone, Debug)]
pub struct Settings {
    pub base: Spec,
    pub pop: usize,
    /// Generations to run; 0 = until stopped.
    pub gens: u32,
    pub games: usize,
    pub copies: usize,
    pub ticks: u32,
    pub seed: u64,
    pub opponents: String,
    /// Size of the trial changes and of the update steps, in 0..1 gene units.
    pub sigma: f32,
    pub lr: f32,
    /// Genes tried per generation (0 = all).
    pub block: usize,
    /// Rank candidates within each game before averaging (robust to lucky games).
    pub game_ranks: bool,
    /// Scale each step by the share of its direction that is signal, not game
    /// luck (see [`GenStats::signal`]).
    pub shrink: bool,
    /// Place and size count only the last this many seconds of each game (0 = all of it).
    pub last_secs: f64,
    pub weights: [f64; 3],
    /// Start from random weights instead of the strategy's genome (shows that
    /// training finds good weights on its own; the strategy is the reference).
    pub random: bool,
    /// Initial half-range for random neural weights and biases only.
    pub neural_init: f32,
    /// The text this was parsed from (saved with the run).
    pub text: String,
}

impl Settings {
    pub fn parse(text: &str) -> Result<Settings, String> {
        let mut kv = std::collections::HashMap::new();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let (k, v) = line.split_once('=').ok_or_else(|| format!("bad line '{line}'"))?;
            kv.insert(k.trim().to_string(), v.trim().to_string());
        }
        fn get<T: std::str::FromStr>(kv: &std::collections::HashMap<String, String>, k: &str, d: T) -> Result<T, String> {
            kv.get(k).map_or(Ok(d), |v| v.parse().map_err(|_| format!("bad value for {k}: '{v}'")))
        }
        let base = bots::parse_spec(kv.get("from").map_or("neural", |s| s.as_str()))?;
        let minutes: f64 = get(&kv, "minutes", 2.0)?;
        let w = |k: &str| get(&kv, k, 1.0f64);
        // Center + `pairs` pairs of opposite trial changes.
        let pop = 1 + 2 * get(&kv, "pairs", 12usize)?.clamp(2, 100);
        // Bots under test (all candidates + the start bot) are at most ~25%
        // of a game; the rest is the normal bot mix. Otherwise the bot mostly
        // learns to beat near-copies of itself, and that crowd is noise.
        let copies = get(&kv, "copies", (TEST_BOTS / (pop + 1)).max(1))?.clamp(1, 20);
        let opponents = kv.get("opponents").cloned().unwrap_or_else(|| (3 * copies * (pop + 1)).max(100).to_string());
        // "w_alive" was the original name of the first part.
        let weights = [if kv.contains_key("w_life") { w("w_life")? } else { w("w_alive")? }, w("w_place")?, w("w_size")?];
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) || weights == [0.0; 3] {
            return Err("score weights must be nonnegative and at least one must be positive".into());
        }
        let neural_init = get(&kv, "neural_init", 0.25f32)?;
        if !(neural_init > 0.0 && neural_init <= 4.0) {
            return Err("neural_init must be in (0, 4]".into());
        }
        Ok(Settings {
            neural_init,
            pop,
            gens: get(&kv, "gens", 0)?,
            games: get(&kv, "games", 8usize)?.clamp(1, 64),
            copies,
            ticks: (minutes * 60.0 * Config::default().tick_rate as f64).clamp(250.0, 25.0 * 3600.0) as u32,
            seed: get(&kv, "seed", 1)?,
            opponents,
            // Measured on fresh games after 40 generations: field bots, neural
            // (sensitive, small steps) and radar (shared direction scorer).
            sigma: get(&kv, "sigma", match base.kind.as_str() { "neural" => 0.015, "radar" => 0.08, _ => 0.05 })?,
            lr: get(&kv, "lr", match base.kind.as_str() { "neural" => 0.004, "radar" => 0.03, _ => 0.015 })?,
            block: get(&kv, "block", 0usize)?,
            game_ranks: get(&kv, "game_ranks", 1u8)? != 0,
            shrink: get(&kv, "shrink", 1u8)? != 0,
            last_secs: get(&kv, "last_secs", 0.0f64)?.max(0.0),
            weights,
            random: get(&kv, "random", 0u8)? != 0,
            text: text.to_string(),
            base,
        })
    }
}

/// One arena game: everything a worker needs, as text.
pub struct Job {
    pub seed: u64,
    pub ticks: u32,
    pub copies: usize,
    pub opponents: String,
    pub kind: String,
    pub generation: u32,
    /// See [`Settings::last_secs`].
    pub last_secs: f64,
    /// Candidate genomes; the last one is the unchanged starting genome.
    pub cands: Vec<Vec<f32>>,
}

impl Job {
    pub fn to_text(&self) -> String {
        let mut s = format!(
            "seed={}\nticks={}\ncopies={}\nopponents={}\nkind={}\ngen={}\nlast={}\n",
            self.seed, self.ticks, self.copies, self.opponents, self.kind, self.generation, self.last_secs
        );
        for c in &self.cands {
            s.push_str("cand=");
            for (k, v) in c.iter().enumerate() {
                let _ = write!(s, "{}{v}", if k > 0 { " " } else { "" });
            }
            s.push('\n');
        }
        s
    }
    pub fn parse(text: &str) -> Result<Job, String> {
        let mut j = Job { seed: 0, ticks: 0, copies: 1, opponents: String::new(), kind: String::new(), generation: 0, last_secs: 0.0, cands: Vec::new() };
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            let num = |v: &str| v.parse::<u64>().map_err(|_| format!("bad {k}"));
            match k {
                "seed" => j.seed = num(v)?,
                "last" => j.last_secs = v.parse().map_err(|_| "bad last")?,
                "ticks" => j.ticks = num(v)? as u32,
                "copies" => j.copies = num(v)? as usize,
                "gen" => j.generation = num(v)? as u32,
                "opponents" => j.opponents = v.to_string(),
                "kind" => j.kind = v.to_string(),
                "cand" => j.cands.push(v.split_whitespace().map(|x| x.parse::<f32>().map_err(|_| "bad gene".to_string())).collect::<Result<_, _>>()?),
                _ => {}
            }
        }
        Ok(j)
    }

    /// Roster: opponents, then `copies` bots per candidate.
    fn roster(&self) -> Result<(Vec<Spec>, usize), String> {
        let mut roster = bots::parse_roster(&self.opponents)?;
        let first = roster.len();
        let last = self.cands.len().saturating_sub(1);
        for (c, g) in self.cands.iter().enumerate() {
            let label = if c == last { "start".to_string() } else { format!("g{}·#{}", self.generation + 1, c + 1) };
            for _ in 0..self.copies {
                roster.push(Spec { kind: self.kind.clone(), label: label.clone(), genome: g.clone() });
            }
        }
        Ok((roster, first))
    }

    fn start(&self) -> Result<(Match, usize), String> {
        let (roster, first) = self.roster()?;
        let mut m = Match::with_bots(Config::default(), self.seed, &roster, None, crate::THINK_INTERVAL);
        // Bots under test have one life: no respawn after being eaten.
        for i in first..roster.len() {
            m.set_once(i);
        }
        Ok((m, first))
    }

    /// Plays the game headless; one score per candidate (copies averaged).
    pub fn run(&self) -> Result<Vec<Score>, String> {
        let mut sc: Option<Scorer> = None;
        let first = self.play(|w| sc.get_or_insert_with(|| Scorer::tail(w.players.len(), w.cfg.tick_rate, self.ticks, self.last_secs)).observe(w))?;
        let sc = sc.ok_or("no ticks")?;
        // Normalize by the opponents' average.
        let mut avg = [0.0f64; 3];
        for i in 0..first {
            let r = sc.raw(i);
            for k in 0..3 {
                avg[k] += r[k] / first.max(1) as f64;
            }
        }
        Ok((0..self.cands.len())
            .map(|c| {
                let mut s = Score::default();
                for j in 0..self.copies {
                    let raw = sc.raw(first + c * self.copies + j);
                    let one = Score { raw, rel: [0, 1, 2].map(|k| raw[k] / avg[k].max(1e-9)) };
                    s.add(&one, 1.0 / self.copies as f64);
                }
                s
            })
            .collect())
    }

    /// Plays the game headless, showing `obs` the world after every tick.
    /// Returns the index of the first bot under test (candidate c's copies
    /// follow at `first + c * copies`).
    pub fn play(&self, mut obs: impl FnMut(&World)) -> Result<usize, String> {
        let (mut m, first) = self.start()?;
        for _ in 0..self.ticks {
            m.step();
            obs(&m.world);
        }
        Ok(first)
    }

    /// Plays the same game again, recording it as a replay.
    pub fn record(&self) -> Result<Vec<u8>, String> {
        let (mut m, _) = self.start()?;
        for _ in 0..self.ticks {
            m.step();
        }
        Ok(m.replay_bytes())
    }
}

pub fn scores_to_text(s: &[Score]) -> String {
    let mut out = String::new();
    for x in s {
        let _ = writeln!(out, "{} {} {} {} {} {}", x.rel[0], x.rel[1], x.rel[2], x.raw[0], x.raw[1], x.raw[2]);
    }
    out
}

pub fn scores_from_text(t: &str) -> Result<Vec<Score>, String> {
    t.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f64> = l.split_whitespace().map(|x| x.parse().map_err(|_| "bad score".to_string())).collect::<Result<_, _>>()?;
            if v.len() != 6 {
                return Err("bad score line".into());
            }
            Ok(Score { rel: [v[0], v[1], v[2]], raw: [v[3], v[4], v[5]] })
        })
        .collect()
}

/// One finished generation, for the charts.
#[derive(Clone, Debug)]
pub struct GenStats {
    /// The current bot as it played this generation.
    pub center: Score,
    pub best: Score,
    /// Average of the trial changes.
    pub mean: Score,
    pub worst: Score,
    pub start: Score,
    pub center_total: f64,
    pub best_total: f64,
    pub mean_total: f64,
    pub worst_total: f64,
    pub start_total: f64,
    /// The center's genes this generation, scaled to 0..1.
    pub theta: Vec<f32>,
    /// How far the update moved the center (root mean square, 0..1 units).
    pub step: f64,
    /// Every candidate's score (center first).
    pub totals: Vec<f64>,
    /// Hidden units trained this generation.
    pub active: Vec<bool>,
    /// Cosine between the directions from the even and the odd games
    /// (1 = same direction, 0 = unrelated: luck). NaN if unknown.
    pub agree: f64,
    /// Size of the trial changes this generation.
    pub sigma: f32,
    /// Share of the step direction that is signal rather than game luck,
    /// 0..1, estimated from how much the games' own directions differ (each
    /// game gives one; the step follows their average). The step was scaled
    /// by it (with `shrink`). NaN if unknown (older runs).
    pub signal: f64,
}

pub struct Trainer {
    pub s: Settings,
    pub genes: Vec<Gene>,
    pub generation: u32,
    /// The current bot, genes scaled to 0..1.
    theta: Vec<f32>,
    /// Adam moments.
    m: Vec<f32>,
    v: Vec<f32>,
    results: Vec<Option<Vec<Score>>>,
    pub history: Vec<GenStats>,
    /// Hidden units trained (nets; empty otherwise).
    pub active: Vec<bool>,
    /// Last measured effect of each hidden unit: (generation, (effect, average output) per unit).
    effects: Option<(u32, Vec<(f32, f32)>)>,
    /// Size of the trial changes: the setting (runs saved while it still
    /// adapted keep the size they had).
    sigma: f32,
    /// With `random`: the strategy the run would otherwise have started from,
    /// to measure the trained bot against.
    pub reference: Option<Spec>,
}

/// Average agreement (cosine between the directions of the two game halves)
/// below which the lab calls the signal mostly luck, and above which clear.
pub const AGREE_LOW: f64 = 0.15;
pub const AGREE_HIGH: f64 = 0.5;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    if na * nb > 0.0 { (dot / (na * nb)).clamp(-1.0, 1.0) } else { f64::NAN }
}

const B1: f32 = 0.9;
const B2: f32 = 0.999;

impl Trainer {
    pub fn new(s: Settings) -> Result<Trainer, String> {
        let genes = bots::genes(&s.base.kind).ok_or("unknown kind")?;
        if s.base.genome.len() != genes.len() {
            return Err("genome does not fit its algorithm".into());
        }
        bots::parse_roster(&s.opponents)?;
        let n = genes.len();
        let mut t = Trainer { theta: Vec::new(), m: vec![0.0; n], v: vec![0.0; n], results: vec![None; s.games], generation: 0, history: Vec::new(), genes, active: bots::units::initial(&s.base.kind, &s.base.genome), effects: None, sigma: s.sigma, reference: None, s };
        if t.s.random {
            t.randomize();
        }
        t.theta = t.scale(&t.s.base.genome);
        Ok(t)
    }

    /// Keep the original as the reference and leave inactive units off.
    /// Full-range neural weights (±4) can saturate tanh and put steering
    /// gains far from zero compared with the typical trial change (0.12).
    /// Start small, but keep the full range available for learning. The
    /// two perception margins and other algorithms use their usual ranges.
    fn randomize(&mut self) {
        self.reference = Some(self.s.base.clone());
        let mut rng = Rng::new(self.s.seed ^ 0x5241_4E44_4F4D);
        let units = bots::units::of_genes(&self.s.base.kind);
        for (i, ge) in self.genes.iter().enumerate() {
            if units.get(i).copied().flatten().is_none_or(|j| self.active.get(j).copied().unwrap_or(true)) {
                self.s.base.genome[i] = if self.s.base.kind == "neural" && i < bots::neural::N_WEIGHTS {
                    rng.range(-self.s.neural_init, self.s.neural_init)
                } else {
                    rng.range(ge.min, ge.max)
                };
            }
        }
    }

    fn scale(&self, g: &[f32]) -> Vec<f32> {
        g.iter().zip(&self.genes).map(|(&v, ge)| ((v - ge.min) / (ge.max - ge.min).max(1e-9)).clamp(0.0, 1.0)).collect()
    }
    fn unscale(&self, u: &[f32]) -> Vec<f32> {
        u.iter().zip(&self.genes).map(|(&x, ge)| ge.min + x.clamp(0.0, 1.0) * (ge.max - ge.min)).collect()
    }

    pub fn done(&self) -> bool {
        self.s.gens > 0 && self.generation >= self.s.gens
    }

    /// Hidden units trained in generation `g`.
    fn active_at(&self, g: u32) -> &[bool] {
        if g == self.generation { &self.active } else { self.history.get(g as usize).map_or(&self.active, |h| &h.active) }
    }

    /// Size of the trial changes in generation `g`.
    fn sigma_at(&self, g: u32) -> f32 {
        if g == self.generation { self.sigma } else { self.history.get(g as usize).map_or(self.sigma, |h| h.sigma) }
    }

    /// Genes generation `g` may change: all but those of inactive hidden units.
    fn trainable(&self, g: u32) -> Vec<usize> {
        let a = self.active_at(g);
        let units = bots::units::of_genes(&self.s.base.kind);
        (0..self.genes.len()).filter(|&i| units.get(i).copied().flatten().is_none_or(|j| a.get(j).copied().unwrap_or(true))).collect()
    }

    /// The trial directions of generation `g`: fixed by the seed, so they
    /// need not be stored to replay or resume.
    fn noise(&self, g: u32) -> Vec<Vec<f32>> {
        let mut rng = Rng::new(self.s.seed ^ (g as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut normal = move || {
            // Box-Muller.
            let (a, b) = (rng.f32().max(1e-7), rng.f32());
            (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        };
        let n = self.genes.len();
        let pairs = (self.s.pop - 1) / 2;
        let block = self.block(g);
        (0..pairs)
            .map(|_| {
                let mut e = vec![0.0f32; n];
                for &j in &block {
                    e[j] = normal();
                }
                e
            })
            .collect()
    }

    /// The genes generation `g` tries changes to: all of them, or (`block`
    /// set, for the nets) a random handful. Hundreds of weights at once give
    /// each game almost no signal per weight; a handful per generation does.
    fn block(&self, g: u32) -> Vec<usize> {
        let mut idx = self.trainable(g);
        let n = idx.len();
        if self.s.block == 0 || self.s.block >= n {
            return idx;
        }
        let mut rng = Rng::new(self.s.seed.wrapping_add(0xB10C) ^ (g as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
        for i in 0..self.s.block {
            let j = i + (rng.f32() * (n - i) as f32) as usize % (n - i);
            idx.swap(i, j);
        }
        let mut b = idx[..self.s.block].to_vec();
        b.sort_unstable();
        b
    }

    /// Candidates of generation `g` (center, then +e/-e pairs), as genomes.
    fn candidates(&self, g: u32) -> Option<Vec<Vec<f32>>> {
        let theta = if g == self.generation { &self.theta } else { &self.history.get(g as usize)?.theta };
        let sg = self.sigma_at(g);
        let mut out = vec![self.unscale(theta)];
        for e in self.noise(g) {
            for sign in [1.0f32, -1.0] {
                let u: Vec<f32> = theta.iter().zip(&e).map(|(t, e)| t + sign * sg * e).collect();
                out.push(self.unscale(&u));
            }
        }
        Some(out)
    }

    /// Game `game` of generation `g` (the current one, or an earlier one).
    pub fn job(&self, g: u32, game: usize) -> Option<Job> {
        let mut cands = self.candidates(g)?;
        // The fixed bot every game also has: the starting bot, or from random
        // weights the strategy itself (the random start is no yardstick).
        cands.push(self.reference.as_ref().unwrap_or(&self.s.base).genome.clone());
        Some(Job {
            seed: self.s.seed.wrapping_mul(1_000_003).wrapping_add(g as u64 * 1000 + game as u64),
            ticks: self.s.ticks,
            copies: self.s.copies,
            opponents: self.s.opponents.clone(),
            kind: self.s.base.kind.clone(),
            generation: g,
            last_secs: self.s.last_secs,
            cands,
        })
    }

    /// Results of one game of the current generation. Returns true when that
    /// completed the generation (and the next one is ready).
    pub fn submit(&mut self, game: usize, scores: Vec<Score>) -> Result<bool, String> {
        if scores.len() != self.s.pop + 1 {
            return Err(format!("expected {} scores, got {}", self.s.pop + 1, scores.len()));
        }
        *self.results.get_mut(game).ok_or("bad game")? = Some(scores);
        if self.results.iter().any(Option::is_none) {
            return Ok(false);
        }
        self.finish_generation();
        Ok(true)
    }

    /// Direction estimate from some games of the current generation: sum over
    /// pairs of (rank(+e) - rank(-e)) * e.
    fn direction(&self, games: &[&Vec<Score>]) -> Vec<f32> {
        let n = self.s.pop;
        let w = self.s.weights;
        let trials: Vec<usize> = (1..n).collect();
        // Centered ranks of the trial changes (index 1..n): -0.5 (worst) .. +0.5 (best).
        // Ties share their average rank (many candidates are alive the whole
        // game: by order, +e would always rank below its -e twin).
        let centered = |v: &dyn Fn(usize) -> f64| {
            let mut order = trials.clone();
            order.sort_by(|&a, &b| v(a).total_cmp(&v(b)));
            let mut r = vec![0.0f32; n];
            let top = (trials.len() - 1).max(1) as f32;
            let mut k = 0;
            while k < order.len() {
                let mut e = k;
                while e + 1 < order.len() && v(order[e + 1]) == v(order[k]) {
                    e += 1;
                }
                for &i in &order[k..=e] {
                    r[i] = (k + e) as f32 / 2.0 / top - 0.5;
                }
                k = e + 1;
            }
            r
        };
        let ng = games.len().max(1) as f32;
        // For the direction, each score part is ranked within each game, then
        // mixed by the weights: the place part swings wildly (a few seconds
        // at 1st count as much as minutes at 20th), so by its raw value one
        // lucky game would decide; by rank it is one vote among many.
        let mut rank = vec![0.0f32; n];
        if self.s.game_ranks {
            let wsum: f64 = w.iter().sum::<f64>().max(1e-9);
            for g in games {
                for k in 0..3 {
                    if w[k] <= 0.0 {
                        continue;
                    }
                    let r = centered(&|i| g[i].rel[k]);
                    for (a, b) in rank.iter_mut().zip(&r) {
                        *a += b * (w[k] / wsum) as f32 / ng;
                    }
                }
            }
        } else {
            let fit = |i: usize| games.iter().map(|g| g[i].total(w)).sum::<f64>();
            rank = centered(&fit);
        }
        let eps = self.noise(self.generation);
        let k = eps.len() as f32;
        let mut grad = vec![0.0f32; self.genes.len()];
        for (p, e) in eps.iter().enumerate() {
            let d = rank[1 + 2 * p] - rank[2 + 2 * p];
            for (g, x) in grad.iter_mut().zip(e) {
                *g += d * x / (k * self.sigma);
            }
        }
        grad
    }

    fn finish_generation(&mut self) {
        let n = self.s.pop;
        let w = self.s.weights;
        let games = std::mem::replace(&mut self.results, vec![None; self.s.games]);
        let mut avg = vec![Score::default(); n + 1];
        for g in games.iter().flatten() {
            for (a, s) in avg.iter_mut().zip(g) {
                a.add(s, 1.0 / self.s.games as f64);
            }
        }
        let fit: Vec<f64> = avg[..n].iter().map(|s| s.total(w)).collect();
        let trials: Vec<usize> = (1..n).collect();
        let all: Vec<&Vec<Score>> = games.iter().flatten().collect();
        let grad = self.direction(&all);
        // Signal check: do the even and the odd games point the same way?
        // Near 0 = this generation's direction is mostly game luck.
        let agree = if all.len() >= 2 {
            let (a, b): (Vec<_>, Vec<_>) = all.iter().enumerate().partition(|(i, _)| i % 2 == 0);
            let half = |v: Vec<(usize, &&Vec<Score>)>| self.direction(&v.into_iter().map(|x| *x.1).collect::<Vec<_>>());
            cosine(&half(a), &half(b))
        } else {
            f64::NAN
        };
        // Signal share: the step follows the average of the games' directions
        // g_i. Its expected squared length = signal power + noise power, the
        // noise power = their spread / games. Keeping the signal's share
        // (positive-part James-Stein) makes a step of pure luck about 0.
        // The direction is linear in the games only when ranked per game.
        let signal = if all.len() >= 2 && self.s.game_ranks {
            let per: Vec<Vec<f32>> = all.iter().map(|g| self.direction(std::slice::from_ref(g))).collect();
            let ng = per.len() as f64;
            let norm2: f64 = grad.iter().map(|x| (*x as f64).powi(2)).sum();
            let spread: f64 = per.iter().map(|g| g.iter().zip(&grad).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>()).sum::<f64>() / (ng - 1.0);
            if norm2 > 0.0 { (1.0 - spread / ng / norm2).max(0.0) } else { 0.0 }
        } else {
            f64::NAN
        };
        let scale = if self.s.shrink && signal.is_finite() { signal as f32 } else { 1.0 };
        let old = self.theta.clone();
        let train = self.trainable(self.generation);
        let dims = if self.s.block > 0 && self.s.block < train.len() { self.s.block } else { 0 };
        if dims > 0 {
            // A few directions: momentum, then a step of fixed length (lr per
            // direction), so it stays within the directions searched.
            for (m, g) in self.m.iter_mut().zip(&grad) {
                *m = 0.8 * *m + 0.2 * g;
            }
            let len = self.m.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            let k = scale * self.s.lr * (dims as f32).sqrt() / len;
            for (t, m) in self.theta.iter_mut().zip(&self.m) {
                *t = (*t + k * m).clamp(0.0, 1.0);
            }
        } else {
            // Adam (ascent).
            let t = self.generation as i32 + 1;
            let (c1, c2) = (1.0 - B1.powi(t), 1.0 - B2.powi(t));
            for &j in &train {
                self.m[j] = B1 * self.m[j] + (1.0 - B1) * grad[j];
                self.v[j] = B2 * self.v[j] + (1.0 - B2) * grad[j] * grad[j];
                let step = scale * self.s.lr * (self.m[j] / c1) / ((self.v[j] / c2).sqrt() + 1e-8);
                self.theta[j] = (self.theta[j] + step).clamp(0.0, 1.0);
            }
        }
        let step = (old.iter().zip(&self.theta).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / old.len().max(1) as f64).sqrt();

        let (best, worst) = trials.iter().fold((1, 1), |(b, wo), &i| (if fit[i] > fit[b] { i } else { b }, if fit[i] < fit[wo] { i } else { wo }));
        let mut mean = Score::default();
        for s in &avg[1..n] {
            mean.add(s, 1.0 / (n - 1) as f64);
        }
        self.history.push(GenStats {
            center: avg[0],
            best: avg[best],
            mean,
            worst: avg[worst],
            start: avg[n],
            center_total: fit[0],
            best_total: fit[best],
            mean_total: mean.total(w),
            worst_total: fit[worst],
            start_total: avg[n].total(w),
            theta: old,
            step,
            totals: fit,
            active: self.active.clone(),
            agree,
            sigma: self.sigma,
            signal,
        });
        self.generation += 1;
    }

    /// Go back to the bot that played generation `g` (the one tested after
    /// `g` generations), e.g. when later steps made it clearly worse. Only
    /// between generations. The momentum is dropped, so the next steps do not
    /// head straight back the way that went wrong.
    pub fn revert_to(&mut self, g: u32) -> Result<(), String> {
        if self.results.iter().any(Option::is_some) {
            return Err("a generation is in progress".into());
        }
        let h = self.history.get(g as usize).ok_or("no such generation")?;
        // Its hidden units too: units added since start over, pruned ones come back.
        (self.theta, self.active) = (h.theta.clone(), h.active.clone());
        self.effects = None;
        self.m.iter_mut().for_each(|m| *m = 0.0);
        Ok(())
    }

    fn between_generations(&self) -> Result<(), String> {
        if self.results.iter().any(Option::is_some) { Err("a generation is in progress".into()) } else { Ok(()) }
    }

    /// Forget the update momentum of unit `j`'s genes (they start over).
    fn reset_unit(&mut self, j: usize) {
        for (i, u) in bots::units::of_genes(&self.s.base.kind).into_iter().enumerate() {
            if u == Some(j) {
                self.m[i] = 0.0;
                self.v[i] = 0.0;
            }
        }
    }

    /// Start training another hidden unit (the first inactive one): small
    /// random weights in, zero out, so the bot plays as before. Between
    /// generations only. Returns the unit.
    pub fn add_unit(&mut self) -> Result<usize, String> {
        self.between_generations()?;
        let j = self.active.iter().position(|a| !a).ok_or("all hidden units are in use")?;
        let mut rng = Rng::new(self.s.seed ^ 0x6A09_E667 ^ ((self.generation as u64) << 8 | j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut g = self.unscale(&self.theta);
        bots::units::grow(&self.s.base.kind, &mut g, j, || {
            let (a, b) = (rng.f32().max(1e-7), rng.f32());
            (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        });
        self.theta = self.scale(&g);
        self.active[j] = true;
        self.reset_unit(j);
        Ok(j)
    }

    /// Stop training hidden unit `j` and remove it: its average output (from
    /// the last [`Trainer::set_effects`]; 0 if never measured) is folded into
    /// what it feeds and its weights are zeroed. Between generations only.
    pub fn prune_unit(&mut self, j: usize) -> Result<(), String> {
        self.between_generations()?;
        if !self.active.get(j).copied().unwrap_or(false) {
            return Err("that unit is not in use".into());
        }
        let mean = self.effects.as_ref().and_then(|e| e.1.get(j)).map_or(0.0, |e| e.1);
        let mut g = self.unscale(&self.theta);
        bots::units::prune(&self.s.base.kind, &mut g, j, mean);
        self.theta = self.scale(&g);
        self.active[j] = false;
        self.reset_unit(j);
        if let Some(e) = self.effects.as_mut().and_then(|e| e.1.get_mut(j)) {
            *e = (0.0, 0.0);
        }
        Ok(())
    }

    /// A game measuring the current bot's hidden units (None if not a net).
    pub fn probe(&self) -> Option<Probe> {
        (!self.active.is_empty()).then(|| Probe {
            seed: self.s.seed.wrapping_mul(7_919).wrapping_add(self.generation as u64),
            ticks: (90 * Config::default().tick_rate).min(self.s.ticks),
            opponents: self.s.opponents.clone(),
            kind: self.s.base.kind.clone(),
            generation: self.generation,
            genome: self.unscale(&self.theta),
        })
    }

    /// Results of a [`Probe`] (its text output).
    pub fn set_effects(&mut self, text: &str) -> Result<(), String> {
        let (g, e) = Probe::parse_result(text)?;
        if e.len() != self.active.len() {
            return Err("wrong number of units".into());
        }
        self.effects = Some((g, e));
        Ok(())
    }

    /// The current bot (what training has arrived at so far).
    pub fn champion_spec(&self) -> Spec {
        Spec { kind: self.s.base.kind.clone(), label: format!("{}-trained", self.s.base.label), genome: self.unscale(&self.theta) }
    }

    /// Everything needed to continue this run later (at a generation
    /// boundary; games of the current generation in flight are not saved).
    pub fn save(&self) -> String {
        let fl = |v: &[f32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        let f64s = |v: &[f64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        let sc = |s: &Score| f64s(&[s.rel[0], s.rel[1], s.rel[2], s.raw[0], s.raw[1], s.raw[2]]);
        let mut o = String::from("agarium-training 2\n");
        let _ = writeln!(o, "settings {}", self.s.text.replace('\n', "\u{1f}"));
        let _ = writeln!(o, "base {} {} {}", self.s.base.kind, self.s.base.label, fl(&self.s.base.genome));
        if let Some(r) = &self.reference {
            let _ = writeln!(o, "ref {} {} {}", r.kind, r.label, fl(&r.genome));
        }
        let _ = writeln!(o, "gen {}", self.generation);
        let _ = writeln!(o, "theta {}\nm {}\nv {}", fl(&self.theta), fl(&self.m), fl(&self.v));
        let units = |a: &[bool]| a.iter().map(|&x| if x { '1' } else { '0' }).collect::<String>();
        if !self.active.is_empty() {
            let _ = writeln!(o, "active {}", units(&self.active));
        }
        let _ = writeln!(o, "sigma {}", self.sigma);
        for h in &self.history {
            let _ = writeln!(
                o,
                "h {} {} {} {} {} | {} | {} | {} | {} | {} | {} {} {}",
                sc(&h.center),
                sc(&h.best),
                sc(&h.mean),
                sc(&h.worst),
                sc(&h.start),
                f64s(&[h.center_total, h.best_total, h.mean_total, h.worst_total, h.start_total]),
                h.step,
                fl(&h.theta),
                f64s(&h.totals),
                units(&h.active),
                h.agree,
                h.sigma,
                h.signal
            );
        }
        o
    }

    pub fn load(text: &str) -> Result<Trainer, String> {
        let mut lines = text.lines();
        if lines.next() != Some("agarium-training 2") {
            return Err("saved by an older version of the trainer".into());
        }
        let nums = |v: &str| -> Result<Vec<f64>, String> { v.split_whitespace().map(|x| x.parse::<f64>().map_err(|_| format!("bad number '{x}'"))).collect() };
        let f32s = |v: &str| -> Result<Vec<f32>, String> { Ok(nums(v)?.into_iter().map(|x| x as f32).collect()) };
        let score = |v: &[f64]| Score { rel: [v[0], v[1], v[2]], raw: [v[3], v[4], v[5]] };
        let mut t: Option<Trainer> = None;
        let mut saw_active = false;
        for line in lines {
            let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
            if key == "settings" {
                let txt = rest.replace('\u{1f}', "\n");
                // The starting strategy may be gone; the saved "base" line replaces it.
                let mut st = Settings::parse(&txt).or_else(|_| {
                    Settings::parse(&txt.lines().filter(|l| !l.trim_start().starts_with("from")).collect::<Vec<_>>().join("\n"))
                })?;
                st.text = txt;
                t = Some(Trainer::new(st)?);
                continue;
            }
            let tr = t.as_mut().ok_or("settings missing")?;
            match key {
                "base" => {
                    let mut p = rest.splitn(3, ' ');
                    let (kind, label, g) = (p.next().unwrap_or(""), p.next().unwrap_or(""), p.next().unwrap_or(""));
                    if kind != tr.s.base.kind {
                        // Settings fell back to another algorithm: redo its defaults.
                        let mut st = tr.s.clone();
                        st.base = Spec { kind: kind.into(), label: label.into(), genome: f32s(g)? };
                        if !st.text.contains("sigma") {
                            st.sigma = match kind { "neural" => 0.015, "radar" => 0.08, _ => 0.05 };
                        }
                        if !st.text.contains("lr") {
                            st.lr = match kind { "neural" => 0.004, "radar" => 0.03, _ => 0.015 };
                        }
                        *tr = Trainer::new(st)?;
                    } else {
                        tr.s.base = Spec { kind: kind.into(), label: label.into(), genome: f32s(g)? };
                    }
                }
                "ref" => {
                    let mut p = rest.splitn(3, ' ');
                    let (kind, label, g) = (p.next().unwrap_or(""), p.next().unwrap_or(""), p.next().unwrap_or(""));
                    tr.reference = Some(Spec { kind: kind.into(), label: label.into(), genome: f32s(g)? });
                }
                "gen" => tr.generation = rest.trim().parse().map_err(|_| "bad gen")?,
                "theta" => tr.theta = f32s(rest)?,
                "m" => tr.m = f32s(rest)?,
                "v" => tr.v = f32s(rest)?,
                "sigma" => tr.sigma = rest.trim().parse().map_err(|_| "bad sigma")?,
                "active" => {
                    saw_active = true;
                    tr.active = rest.trim().chars().map(|c| c == '1').collect();
                }
                "h" => {
                    let parts: Vec<&str> = rest.split(" | ").collect();
                    if !(5..=7).contains(&parts.len()) {
                        return Err("bad history line".into());
                    }
                    let a = nums(parts[0])?;
                    let b = nums(parts[1])?;
                    if a.len() != 30 || b.len() != 5 {
                        return Err("bad history line".into());
                    }
                    tr.history.push(GenStats {
                        center: score(&a[0..6]),
                        best: score(&a[6..12]),
                        mean: score(&a[12..18]),
                        worst: score(&a[18..24]),
                        start: score(&a[24..30]),
                        center_total: b[0],
                        best_total: b[1],
                        mean_total: b[2],
                        worst_total: b[3],
                        start_total: b[4],
                        step: parts[2].trim().parse().map_err(|_| "bad step")?,
                        theta: f32s(parts[3])?,
                        totals: nums(parts[4])?,
                        // Runs saved before units could be switched off trained all of them.
                        active: match parts.get(5) {
                            Some(a) => a.trim().chars().map(|c| c == '1').collect(),
                            None => vec![true; bots::units::count(&tr.s.base.kind)],
                        },
                        agree: parts.get(6).and_then(|p| p.split_whitespace().next()?.parse().ok()).unwrap_or(f64::NAN),
                        sigma: parts.get(6).and_then(|p| p.split_whitespace().nth(1)?.parse().ok()).unwrap_or(tr.s.sigma),
                        signal: parts.get(6).and_then(|p| p.split_whitespace().nth(2)?.parse().ok()).unwrap_or(f64::NAN),
                    });
                }
                _ => {}
            }
        }
        let mut tr = t.ok_or("settings missing")?;
        if !saw_active {
            // Older save: every unit the current bot uses (and the hand-wired ones).
            tr.active = bots::units::initial(&tr.s.base.kind, &tr.unscale(&tr.theta));
        }
        let n = tr.genes.len();
        // Runs saved before the slack genes (last, 0 = the eat rule, scaled 0):
        // they join at 0 with no momentum, so the run continues as it was.
        let pad = |v: &mut Vec<f32>| {
            if v.len() + 2 == n {
                v.extend([0.0, 0.0]);
            }
        };
        for v in [&mut tr.theta, &mut tr.m, &mut tr.v] {
            pad(v);
        }
        for h in &mut tr.history {
            pad(&mut h.theta);
        }
        let kind = tr.s.base.kind.clone();
        tr.s.base.genome = bots::upgrade_genome(&kind, std::mem::take(&mut tr.s.base.genome));
        if let Some(r) = tr.reference.as_mut() {
            r.genome = bots::upgrade_genome(&r.kind, std::mem::take(&mut r.genome));
        }
        if tr.active.len() != bots::units::count(&tr.s.base.kind) || tr.theta.len() != n || tr.m.len() != n || tr.v.len() != n || tr.history.len() != tr.generation as usize {
            return Err("saved run is incomplete".into());
        }
        Ok(tr)
    }

    /// Everything the lab page draws.
    pub fn json(&self) -> String {
        let f = |v: f64| if v.is_finite() { format!("{v:.4}") } else { "null".into() };
        let sc = |s: &Score| format!("[{},{},{},{},{},{}]", f(s.rel[0]), f(s.rel[1]), f(s.rel[2]), f(s.raw[0]), f(s.raw[1]), f(s.raw[2]));
        let list = |v: &[f32]| v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",");
        let mut j = format!(
            "{{\"gen\":{},\"gens\":{},\"pop\":{},\"games\":{},\"copies\":{},\"ticks\":{},\"kind\":\"{}\",\"label\":{},\"weights\":[{},{},{}],\"genes\":[",
            self.generation,
            self.s.gens,
            self.s.pop,
            self.s.games,
            self.s.copies,
            self.s.ticks,
            self.s.base.kind,
            crate::analysis::json_string(&self.s.base.label),
            self.s.weights[0],
            self.s.weights[1],
            self.s.weights[2]
        );
        j.push_str(
            &self
                .genes
                .iter()
                .map(|g| format!("[{},{},{},{}]", crate::analysis::json_string(&g.name), g.min, g.max, g.default))
                .collect::<Vec<_>>()
                .join(","),
        );
        let bools = |a: &[bool]| a.iter().map(|&x| if x { "1" } else { "0" }).collect::<Vec<_>>().join(",");
        let _ = write!(j, "],\"random\":{},\"sigma\":{},\"agreeLow\":{AGREE_LOW},\"agreeHigh\":{AGREE_HIGH},\"active\":[{}],\"effects\":", self.reference.is_some(), f(self.sigma as f64), bools(&self.active));
        match &self.effects {
            Some((g, e)) => {
                let _ = write!(j, "{{\"gen\":{g},\"effect\":[{}],\"mean\":[{}]}}", e.iter().map(|x| f(x.0 as f64)).collect::<Vec<_>>().join(","), e.iter().map(|x| f(x.1 as f64)).collect::<Vec<_>>().join(","));
            }
            None => j.push_str("null"),
        }
        let _ = write!(j, ",\"start\":[{}],\"current\":[{}],", list(&self.s.base.genome), list(&self.unscale(&self.theta)));
        match &self.reference {
            Some(r) => {
                let _ = write!(j, "\"ref\":[{}],", list(&r.genome));
            }
            None => j.push_str("\"ref\":null,"),
        }
        j.push_str("\"history\":[");
        for (i, h) in self.history.iter().enumerate() {
            let _ = write!(
                j,
                "{}{{\"center\":{},\"best\":{},\"mean\":{},\"worst\":{},\"start\":{},\"t\":[{},{},{},{},{}],\"step\":{},\"champ\":[{}],\"totals\":[{}],\"active\":[{}],\"agree\":{},\"sigma\":{},\"signal\":{}}}",
                if i > 0 { "," } else { "" },
                sc(&h.center),
                sc(&h.best),
                sc(&h.mean),
                sc(&h.worst),
                sc(&h.start),
                f(h.center_total),
                f(h.best_total),
                f(h.mean_total),
                f(h.worst_total),
                f(h.start_total),
                f(h.step),
                list(&self.unscale(&h.theta)),
                h.totals.iter().map(|&v| f(v)).collect::<Vec<_>>().join(","),
                bools(&h.active),
                f(h.agree),
                f(h.sigma as f64),
                f(h.signal)
            );
        }
        j.push_str("]}");
        j
    }
}

/// A game measuring how much each hidden unit of a net matters in play
/// (see [`bots::units::effects`]): 20 copies of the bot among the opponents.
pub struct Probe {
    pub seed: u64,
    pub ticks: u32,
    pub opponents: String,
    pub kind: String,
    pub generation: u32,
    pub genome: Vec<f32>,
}

impl Probe {
    const COPIES: usize = 20;

    pub fn to_text(&self) -> String {
        let g = self.genome.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
        format!("seed={}\nticks={}\nopponents={}\nkind={}\ngen={}\ngenome={g}\n", self.seed, self.ticks, self.opponents, self.kind, self.generation)
    }

    pub fn parse(text: &str) -> Result<Probe, String> {
        let mut p = Probe { seed: 0, ticks: 0, opponents: String::new(), kind: String::new(), generation: 0, genome: Vec::new() };
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            let num = |v: &str| v.parse::<u64>().map_err(|_| format!("bad {k}"));
            match k {
                "seed" => p.seed = num(v)?,
                "ticks" => p.ticks = num(v)? as u32,
                "gen" => p.generation = num(v)? as u32,
                "opponents" => p.opponents = v.to_string(),
                "kind" => p.kind = v.to_string(),
                "genome" => p.genome = v.split_whitespace().map(|x| x.parse::<f32>().map_err(|_| "bad gene".to_string())).collect::<Result<_, _>>()?,
                _ => {}
            }
        }
        Ok(p)
    }

    /// Plays the game; result text: the generation, then "effect mean" per unit.
    pub fn run(&self) -> Result<String, String> {
        let units = bots::units::count(&self.kind);
        if units == 0 {
            return Err("not a net".into());
        }
        let spec = Spec { kind: self.kind.clone(), label: "probe".into(), genome: self.genome.clone() };
        let mut roster = bots::parse_roster(&self.opponents)?;
        let first = roster.len();
        roster.extend(std::iter::repeat_n(spec.clone(), Self::COPIES));
        let mut m = Match::with_bots(Config::default(), self.seed, &roster, None, crate::THINK_INTERVAL);
        let sink: bots::units::Sink = std::rc::Rc::new(std::cell::RefCell::new(bots::units::UnitStats::new(units)));
        for i in first..roster.len() {
            m.agents[i] = bots::make_probe(&spec, sink.clone());
        }
        for _ in 0..self.ticks {
            m.step();
        }
        let e = bots::units::effects(&self.kind, &bots::upgrade_genome(&self.kind, self.genome.clone()), &sink.borrow());
        let mut o = format!("{}\n", self.generation);
        for (eff, mean) in e {
            let _ = writeln!(o, "{eff} {mean}");
        }
        Ok(o)
    }

    fn parse_result(text: &str) -> Result<(u32, Vec<(f32, f32)>), String> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let g = lines.next().and_then(|l| l.trim().parse().ok()).ok_or("bad probe result")?;
        let e = lines
            .map(|l| {
                let v: Vec<f32> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                if v.len() == 2 { Ok((v[0], v[1])) } else { Err("bad probe result".to_string()) }
            })
            .collect::<Result<_, _>>()?;
        Ok((g, e))
    }
}

/// A comparison game: a mixed roster, scored per strategy (label) against the
/// average of all players.
pub struct Compare {
    pub seed: u64,
    pub ticks: u32,
    pub roster: String,
    /// Strategies (labels) whose bots have one life (no respawn), like the
    /// bots under test in training games.
    pub once: Vec<String>,
}

impl Compare {
    pub fn to_text(&self) -> String {
        format!("seed={}\nticks={}\nroster={}\nonce={}\n", self.seed, self.ticks, self.roster, self.once.join(","))
    }
    pub fn parse(text: &str) -> Result<Compare, String> {
        let mut c = Compare { seed: 0, ticks: 0, roster: String::new(), once: Vec::new() };
        for line in text.lines() {
            match line.split_once('=') {
                Some(("seed", v)) => c.seed = v.parse().map_err(|_| "bad seed")?,
                Some(("ticks", v)) => c.ticks = v.parse().map_err(|_| "bad ticks")?,
                Some(("roster", v)) => c.roster = v.to_string(),
                Some(("once", v)) => c.once = v.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
                _ => {}
            }
        }
        Ok(c)
    }

    fn start(&self) -> Result<Match, String> {
        let roster = bots::parse_roster(&self.roster)?;
        let mut m = Match::with_bots(Config::default(), self.seed, &roster, None, crate::THINK_INTERVAL);
        for (i, s) in roster.iter().enumerate() {
            if self.once.contains(&s.label) {
                m.set_once(i);
            }
        }
        Ok(m)
    }

    /// Per strategy, in roster order: (label, number of bots, score, virus pops per bot).
    pub fn run(&self) -> Result<Vec<(String, u32, Score, f64)>, String> {
        Ok(self.run_curve(0, 0)?.pop().map(|(_, r)| r).unwrap_or_default())
    }

    /// Like `run`, but also scored as if the game had ended after `from`,
    /// `from + every`, ... ticks (and always at the end): the score of a
    /// shorter game with the same seed, since the game and the scoring do not
    /// depend on its length. `every = 0`: only at the end.
    pub fn run_curve(&self, from: u32, every: u32) -> Result<Vec<(u32, Vec<(String, u32, Score, f64)>)>, String> {
        let mut m = self.start()?;
        let mut sc = Scorer::new(m.world.players.len(), m.world.cfg.tick_rate);
        // Virus pops in the first life only, like the score.
        let mut first_pops = vec![0u32; m.world.players.len()];
        let mut out = Vec::new();
        for t in 1..=self.ticks {
            m.step();
            sc.observe(&m.world);
            for (f, p) in first_pops.iter_mut().zip(&m.world.players) {
                if p.stats.deaths == 0 {
                    *f = p.stats.virus_pops;
                }
            }
            let snap = every > 0 && t >= from && (t - from).is_multiple_of(every);
            if snap || t == self.ticks {
                out.push((t, Self::summary(&m, &sc, &first_pops)));
            }
        }
        Ok(out)
    }

    fn summary(m: &Match, sc: &Scorer, first_pops: &[u32]) -> Vec<(String, u32, Score, f64)> {
        let n = m.info.len();
        let mut avg = [0.0f64; 3];
        for i in 0..n {
            let r = sc.raw(i);
            for k in 0..3 {
                avg[k] += r[k] / n as f64;
            }
        }
        let mut out: Vec<(String, u32, Score, f64)> = Vec::new();
        for (i, p) in m.info.iter().enumerate() {
            let raw = sc.raw(i);
            let one = Score { raw, rel: [0, 1, 2].map(|k| raw[k] / avg[k].max(1e-9)) };
            let pops = first_pops[i] as f64;
            match out.iter_mut().find(|e| e.0 == p.strategy) {
                Some(e) => {
                    e.1 += 1;
                    e.2.add(&one, 1.0);
                    e.3 += pops;
                }
                None => out.push((p.strategy.clone(), 1, one, pops)),
            }
        }
        for e in &mut out {
            let k = e.1 as f64;
            e.2 = Score { rel: e.2.rel.map(|v| v / k), raw: e.2.raw.map(|v| v / k) };
            e.3 /= k;
        }
        out
    }

    pub fn record(&self) -> Result<Vec<u8>, String> {
        let mut m = self.start()?;
        for _ in 0..self.ticks {
            m.step();
        }
        Ok(m.replay_bytes())
    }
}

/// Per snapshot of `Compare::run_curve`: a line `@<ticks>`, then its `compare_to_text`.
pub fn compare_curve_to_text(r: &[(u32, Vec<(String, u32, Score, f64)>)]) -> String {
    let mut o = String::new();
    for (t, s) in r {
        let _ = writeln!(o, "@{t}");
        o.push_str(&compare_to_text(s));
    }
    o
}

/// One line per strategy: label, bots, the six score numbers, virus pops per bot (tab-separated).
pub fn compare_to_text(r: &[(String, u32, Score, f64)]) -> String {
    let mut o = String::new();
    for (l, n, s, pops) in r {
        let _ = writeln!(o, "{l}\t{n}\t{}\t{pops}", scores_to_text(std::slice::from_ref(s)).trim());
    }
    o
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_an_empty_objective() {
        assert!(Settings::parse("w_life=0\nw_place=0\nw_size=0").is_err());
        assert!(Settings::parse("w_life=0\nw_place=1\nw_size=0").is_ok());
    }

    /// Candidates that score the same give no direction (ties share a rank).
    #[test]
    fn tied_scores_give_no_direction() {
        let t = Trainer::new(Settings::parse("from = hunter\npairs = 4").unwrap()).unwrap();
        let same = Score { rel: [1.0, 0.5, 0.5], raw: [1.0, 0.1, 0.1] };
        let game = vec![same; t.s.pop + 1];
        assert!(t.direction(&[&game, &game]).iter().all(|&g| g == 0.0));
    }

    #[test]
    fn small_random_neural_start_preserves_shape_and_resume() {
        let settings = "from=neural\nrandom=1\nseed=700";
        let t = Trainer::new(Settings::parse(settings).unwrap()).unwrap();
        let wide = Trainer::new(Settings::parse(&format!("{settings}\nneural_init=4")).unwrap()).unwrap();
        let units = bots::units::of_genes("neural");
        let g = &t.s.base.genome;
        for (i, &v) in g.iter().enumerate() {
            if i >= bots::neural::N_WEIGHTS {
                assert_eq!(v, wide.s.base.genome[i]);
            } else if units[i].is_some_and(|j| !t.active[j]) {
                assert_eq!(v, 0.0);
            } else {
                assert!(v.abs() <= 0.25);
                assert_eq!(v * 16.0, wide.s.base.genome[i]);
            }
        }
        assert_ne!(g, &wide.s.base.genome);
        assert_eq!(t.reference, wide.reference);
        // Even old runs with no explicit initialization setting keep their
        // saved genome and exact next batch of perturbations.
        let legacy = wide.save().replace("\u{1f}neural_init=4", "");
        let resumed = Trainer::load(&legacy).unwrap();
        assert_eq!(resumed.job(0, 0).unwrap().to_text(), wide.job(0, 0).unwrap().to_text());
    }

    /// `random = 1`: a random start inside the gene ranges, the strategy kept
    /// as the reference, and both survive saving and loading the run.
    #[test]
    fn random_start_keeps_the_strategy_as_reference() {
        let t = Trainer::new(Settings::parse("from = radar\nrandom = 1\nseed = 3").unwrap()).unwrap();
        let r = t.reference.clone().expect("reference");
        assert_eq!(r.genome, bots::parse_spec("radar").unwrap().genome);
        assert_ne!(t.s.base.genome, r.genome);
        for (v, g) in t.s.base.genome.iter().zip(&t.genes) {
            assert!(*v >= g.min && *v <= g.max);
        }
        let l = Trainer::load(&t.save()).unwrap();
        assert_eq!(l.s.base.genome, t.s.base.genome);
        assert_eq!(l.reference.unwrap().genome, r.genome);
        assert!(Trainer::new(Settings::parse("from = radar").unwrap()).unwrap().reference.is_none());
    }
}
