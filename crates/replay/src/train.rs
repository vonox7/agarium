//! Training: genetic search over a bot's genome, split into independent
//! "arena" games so a pool of workers (one wasm instance each) can run them
//! in parallel.
//!
//! Every generation, the population plays together: each candidate gets
//! `copies` bots in the same arena as a fixed set of opponents, plus the
//! unchanged starting genome ("start") as a yardstick. Several arenas with
//! different seeds make one generation.
//!
//! Score, per candidate, from samples taken every second:
//! * **alive**: share of the time it is alive.
//! * **place**: leaderboard place, top-heavy: 1st counts 1, 2nd 1/2, 3rd 1/3...
//! * **size**: its mass as a share of the leader's mass.
//!
//! Each part is divided by the opponents' average for that part, so 1.0 =
//! "as good as an average fixed opponent", and the weighted mean of the three
//! is the fitness. Because opponents never change, scores are comparable
//! across generations.
//!
//! Selection: elitism + tournament, uniform crossover, Gaussian mutation
//! scaled to each gene's range. Game outcomes are noisy, so elites keep
//! their score history and the champion is the genome with the best *mean*
//! over at least two generations.

use crate::Match;
use bots::{Gene, Spec};
use sim::{Config, Rng, World};
use std::fmt::Write;

/// One candidate's result: (alive, place, size), both relative to the
/// opponents' average (`rel`) and as raw values (`raw`).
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

/// Running per-player sums of the three score parts.
pub struct Scorer {
    sums: Vec<[f64; 3]>,
    samples: u32,
    every: u32,
    order: Vec<(f32, usize)>,
}

impl Scorer {
    pub fn new(players: usize, tick_rate: u32) -> Self {
        Scorer { sums: vec![[0.0; 3]; players], samples: 0, every: tick_rate.max(1), order: Vec::new() }
    }
    pub fn observe(&mut self, w: &World) {
        if !w.tick.is_multiple_of(self.every) {
            return;
        }
        self.samples += 1;
        self.order.clear();
        self.order.extend(w.players.iter().enumerate().filter(|(_, p)| p.alive).map(|(i, p)| (p.mass, i)));
        self.order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let top = self.order.first().map_or(1.0, |o| o.0.max(1.0)) as f64;
        for (rank, &(mass, i)) in self.order.iter().enumerate() {
            let s = &mut self.sums[i];
            s[0] += 1.0;
            s[1] += 1.0 / (rank + 1) as f64;
            s[2] += mass as f64 / top;
        }
    }
    /// Raw averages for player `i`.
    pub fn raw(&self, i: usize) -> [f64; 3] {
        let n = self.samples.max(1) as f64;
        self.sums[i].map(|v| v / n)
    }
}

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
    pub mutation: f32,
    pub weights: [f64; 3],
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
        let n_genes = bots::genes(&base.kind).ok_or("unknown kind")?.len();
        let minutes: f64 = get(&kv, "minutes", 2.0)?;
        let w = |k: &str| get(&kv, k, 1.0f64);
        Ok(Settings {
            pop: get(&kv, "pop", 24usize)?.clamp(4, 200),
            gens: get(&kv, "gens", 30)?,
            games: get(&kv, "games", 8usize)?.clamp(1, 64),
            copies: get(&kv, "copies", 4usize)?.clamp(1, 20),
            ticks: (minutes * 60.0 * Config::default().tick_rate as f64).clamp(250.0, 25.0 * 3600.0) as u32,
            seed: get(&kv, "seed", 1)?,
            opponents: kv.get("opponents").cloned().unwrap_or_else(|| "hunter:30,farmer:30,coward:20,neural:10,random:10".into()),
            mutation: get(&kv, "mutation", (6.0 / n_genes as f32).min(0.3))?,
            weights: [w("w_alive")?, w("w_place")?, w("w_size")?],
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
    /// Candidate genomes; the last one is the unchanged starting genome.
    pub cands: Vec<Vec<f32>>,
}

impl Job {
    pub fn to_text(&self) -> String {
        let mut s = format!(
            "seed={}\nticks={}\ncopies={}\nopponents={}\nkind={}\ngen={}\n",
            self.seed, self.ticks, self.copies, self.opponents, self.kind, self.generation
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
        let mut j = Job { seed: 0, ticks: 0, copies: 1, opponents: String::new(), kind: String::new(), generation: 0, cands: Vec::new() };
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            let num = |v: &str| v.parse::<u64>().map_err(|_| format!("bad {k}"));
            match k {
                "seed" => j.seed = num(v)?,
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
        Ok((Match::with_bots(Config::default(), self.seed, &roster, None, 3), first))
    }

    /// Plays the game headless; one score per candidate (copies averaged).
    pub fn run(&self) -> Result<Vec<Score>, String> {
        let (mut m, first) = self.start()?;
        let mut sc = Scorer::new(m.world.players.len(), m.world.cfg.tick_rate);
        for _ in 0..self.ticks {
            m.step();
            sc.observe(&m.world);
        }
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
    pub best: Score,
    pub mean: Score,
    pub worst: Score,
    pub start: Score,
    pub best_total: f64,
    pub mean_total: f64,
    pub worst_total: f64,
    pub start_total: f64,
    /// Champion's mean score so far and how many generations it was tested in.
    pub champ_total: f64,
    pub champ_evals: u32,
    pub champ: Vec<f32>,
    /// Population average per gene.
    pub pop_mean: Vec<f32>,
    /// Spread of every candidate's score this generation.
    pub totals: Vec<f64>,
}

pub struct Trainer {
    pub s: Settings,
    pub genes: Vec<Gene>,
    pub generation: u32,
    pop: Vec<Vec<f32>>,
    /// Running (sum of totals, count) per population slot.
    hist: Vec<(f64, u32)>,
    pub champion: (Vec<f32>, f64, u32),
    rng: Rng,
    results: Vec<Option<Vec<Score>>>,
    pub history: Vec<GenStats>,
    /// Population of every generation, for replaying its games later
    /// (after a resume, only the last few are kept).
    pops: Vec<Option<Vec<Vec<f32>>>>,
}

impl Trainer {
    pub fn new(s: Settings) -> Result<Trainer, String> {
        let genes = bots::genes(&s.base.kind).ok_or("unknown kind")?;
        bots::parse_roster(&s.opponents)?;
        let mut rng = Rng::new(s.seed ^ 0x000E_701E);
        let base = s.base.genome.clone();
        let pop = (0..s.pop).map(|i| if i == 0 { base.clone() } else { mutate(&base, &genes, &mut rng, s.mutation * 2.0, 0.08) }).collect();
        Ok(Trainer {
            hist: vec![(0.0, 0); s.pop],
            champion: (base, f64::MIN, 0),
            results: vec![None; s.games],
            generation: 0,
            history: Vec::new(),
            pops: Vec::new(),
            genes,
            rng,
            pop,
            s,
        })
    }

    pub fn done(&self) -> bool {
        self.s.gens > 0 && self.generation >= self.s.gens
    }

    /// Game `game` of generation `gen` (the current one, or an earlier one).
    pub fn job(&self, g: u32, game: usize) -> Option<Job> {
        let pop = if g == self.generation { &self.pop } else { self.pops.get(g as usize)?.as_ref()? };
        let mut cands = pop.clone();
        cands.push(self.s.base.genome.clone());
        Some(Job {
            seed: self.s.seed.wrapping_mul(1_000_003).wrapping_add(g as u64 * 1000 + game as u64),
            ticks: self.s.ticks,
            copies: self.s.copies,
            opponents: self.s.opponents.clone(),
            kind: self.s.base.kind.clone(),
            generation: g,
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
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| fit[b].total_cmp(&fit[a]));
        for (i, f) in fit.iter().enumerate() {
            self.hist[i].0 += f;
            self.hist[i].1 += 1;
        }
        // Champion: best mean among genomes tested at least twice (anything in gen 1).
        for i in 0..n {
            let (sum, k) = self.hist[i];
            let m = sum / k as f64;
            let c = &self.champion;
            if (k >= 2 || self.generation == 0) && (m > c.1 || (c.2 < 2 && k >= 2)) {
                self.champion = (self.pop[i].clone(), m, k);
            }
        }
        let mut mean = Score::default();
        for s in &avg[..n] {
            mean.add(s, 1.0 / n as f64);
        }
        let mut pop_mean = vec![0.0f32; self.genes.len()];
        for g in &self.pop {
            for (m, v) in pop_mean.iter_mut().zip(g) {
                *m += v / n as f32;
            }
        }
        self.history.push(GenStats {
            best: avg[order[0]],
            worst: avg[order[n - 1]],
            start: avg[n],
            best_total: fit[order[0]],
            worst_total: fit[order[n - 1]],
            mean_total: fit.iter().sum::<f64>() / n as f64,
            start_total: avg[n].total(w),
            mean,
            champ_total: self.champion.1,
            champ_evals: self.champion.2,
            champ: self.champion.0.clone(),
            pop_mean,
            totals: fit.clone(),
        });

        // Next generation.
        let elite = (n / 6).max(1);
        let mut next: Vec<Vec<f32>> = order[..elite].iter().map(|&i| self.pop[i].clone()).collect();
        let mut next_hist: Vec<(f64, u32)> = order[..elite].iter().map(|&i| self.hist[i]).collect();
        while next.len() < n {
            let a = tournament(&fit, &mut self.rng);
            let b = tournament(&fit, &mut self.rng);
            let child: Vec<f32> = self.pop[a].iter().zip(&self.pop[b]).map(|(x, y)| if self.rng.f32() < 0.5 { *x } else { *y }).collect();
            next.push(mutate(&child, &self.genes, &mut self.rng, self.s.mutation, 0.06));
            next_hist.push((0.0, 0));
        }
        self.pops.push(Some(std::mem::replace(&mut self.pop, next)));
        self.hist = next_hist;
        self.generation += 1;
    }

    /// Everything needed to continue this run later (at a generation
    /// boundary; games of the current generation in flight are not saved).
    /// Keeps the populations of the last `keep_pops` generations.
    pub fn save(&self, keep_pops: usize) -> String {
        let fl = |v: &[f32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        let sc = |s: &Score| s.rel.iter().chain(&s.raw).map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        let mut o = String::from("agarium-training 1\n");
        let _ = writeln!(o, "settings {}", self.s.text.replace('\n', "\u{1f}"));
        let _ = writeln!(o, "base {} {} {}", self.s.base.kind, self.s.base.label, fl(&self.s.base.genome));
        let _ = writeln!(o, "gen {}\nrng {}\nmutation {}", self.generation, self.rng.state(), self.s.mutation);
        for (g, (sum, n)) in self.pop.iter().zip(&self.hist) {
            let _ = writeln!(o, "member {sum} {n} {}", fl(g));
        }
        let _ = writeln!(o, "champ {} {} {}", self.champion.1, self.champion.2, fl(&self.champion.0));
        for h in &self.history {
            let _ = writeln!(
                o,
                "h {} {} {} {} | {} {} {} {} {} {} | {} | {} | {}",
                sc(&h.best),
                sc(&h.mean),
                sc(&h.worst),
                sc(&h.start),
                h.best_total,
                h.mean_total,
                h.worst_total,
                h.start_total,
                h.champ_total,
                h.champ_evals,
                fl(&h.champ),
                fl(&h.pop_mean),
                h.totals.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")
            );
        }
        let first = self.pops.len().saturating_sub(keep_pops);
        for (g, p) in self.pops.iter().enumerate().skip(first) {
            for m in p.iter().flatten() {
                let _ = writeln!(o, "pop {g} {}", fl(m));
            }
        }
        o
    }

    pub fn load(text: &str) -> Result<Trainer, String> {
        let mut lines = text.lines();
        if lines.next() != Some("agarium-training 1") {
            return Err("not a saved training run".into());
        }
        let nums = |v: &str| -> Result<Vec<f64>, String> { v.split_whitespace().map(|x| x.parse::<f64>().map_err(|_| format!("bad number '{x}'"))).collect() };
        let f32s = |v: &str| -> Result<Vec<f32>, String> { Ok(nums(v)?.into_iter().map(|x| x as f32).collect()) };
        let score = |v: &[f64]| Score { rel: [v[0], v[1], v[2]], raw: [v[3], v[4], v[5]] };
        let mut t: Option<Trainer> = None;
        let (mut pop, mut hist) = (Vec::new(), Vec::new());
        for line in lines {
            let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
            if key == "settings" {
                let mut st = Settings::parse(&rest.replace('\u{1f}', "\n")).or_else(|_| {
                    // The starting strategy may be gone; the saved "base" line replaces it.
                    let txt: Vec<&str> = rest.split('\u{1f}').filter(|l| !l.trim_start().starts_with("from")).collect();
                    Settings::parse(&txt.join("\n"))
                })?;
                st.text = rest.replace('\u{1f}', "\n");
                t = Some(Trainer::new(st)?);
                continue;
            }
            let tr = t.as_mut().ok_or("settings missing")?;
            match key {
                "base" => {
                    let mut p = rest.splitn(3, ' ');
                    let (kind, label, g) = (p.next().unwrap_or(""), p.next().unwrap_or(""), p.next().unwrap_or(""));
                    tr.genes = bots::genes(kind).ok_or("unknown kind")?;
                    tr.s.base = Spec { kind: kind.into(), label: label.into(), genome: f32s(g)? };
                }
                "gen" => tr.generation = rest.trim().parse().map_err(|_| "bad gen")?,
                "rng" => tr.rng = Rng::from_state(rest.trim().parse().map_err(|_| "bad rng")?),
                "mutation" => tr.s.mutation = rest.trim().parse().map_err(|_| "bad mutation")?,
                "member" => {
                    let v = nums(rest)?;
                    hist.push((v[0], v[1] as u32));
                    pop.push(v[2..].iter().map(|&x| x as f32).collect());
                }
                "champ" => {
                    let v = nums(rest)?;
                    tr.champion = (v[2..].iter().map(|&x| x as f32).collect(), v[0], v[1] as u32);
                }
                "h" => {
                    let parts: Vec<&str> = rest.split(" | ").collect();
                    if parts.len() != 5 {
                        return Err("bad history line".into());
                    }
                    let a = nums(parts[0])?;
                    let b = nums(parts[1])?;
                    if a.len() != 24 || b.len() != 6 {
                        return Err("bad history line".into());
                    }
                    tr.history.push(GenStats {
                        best: score(&a[0..6]),
                        mean: score(&a[6..12]),
                        worst: score(&a[12..18]),
                        start: score(&a[18..24]),
                        best_total: b[0],
                        mean_total: b[1],
                        worst_total: b[2],
                        start_total: b[3],
                        champ_total: b[4],
                        champ_evals: b[5] as u32,
                        champ: f32s(parts[2])?,
                        pop_mean: f32s(parts[3])?,
                        totals: nums(parts[4])?,
                    });
                }
                "pop" => {
                    let (g, v) = rest.split_once(' ').ok_or("bad pop line")?;
                    let g: usize = g.parse().map_err(|_| "bad pop line")?;
                    if tr.pops.len() <= g {
                        tr.pops.resize(g + 1, None);
                    }
                    tr.pops[g].get_or_insert_with(Vec::new).push(f32s(v)?);
                }
                _ => {}
            }
        }
        let mut tr = t.ok_or("settings missing")?;
        if pop.len() != tr.s.pop {
            return Err("saved run is incomplete".into());
        }
        tr.pop = pop;
        tr.hist = hist;
        tr.pops.resize(tr.generation as usize, None);
        Ok(tr)
    }

    pub fn champion_spec(&self) -> Spec {
        Spec { kind: self.s.base.kind.clone(), label: format!("{}-trained", self.s.base.label), genome: self.champion.0.clone() }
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
        let _ = write!(j, "],\"start\":[{}],\"history\":[", list(&self.s.base.genome));
        for (i, h) in self.history.iter().enumerate() {
            let _ = write!(
                j,
                "{}{{\"best\":{},\"mean\":{},\"worst\":{},\"start\":{},\"t\":[{},{},{},{},{}],\"evals\":{},\"champ\":[{}],\"popMean\":[{}],\"totals\":[{}]}}",
                if i > 0 { "," } else { "" },
                sc(&h.best),
                sc(&h.mean),
                sc(&h.worst),
                sc(&h.start),
                f(h.best_total),
                f(h.mean_total),
                f(h.worst_total),
                f(h.start_total),
                f(h.champ_total),
                h.champ_evals,
                list(&h.champ),
                list(&h.pop_mean),
                h.totals.iter().map(|&v| f(v)).collect::<Vec<_>>().join(",")
            );
        }
        j.push_str("]}");
        j
    }
}

fn tournament(fit: &[f64], rng: &mut Rng) -> usize {
    let mut best = rng.below(fit.len() as u32) as usize;
    for _ in 0..2 {
        let c = rng.below(fit.len() as u32) as usize;
        if fit[c] > fit[best] {
            best = c;
        }
    }
    best
}

fn mutate(g: &[f32], genes: &[Gene], rng: &mut Rng, prob: f32, sigma: f32) -> Vec<f32> {
    g.iter()
        .zip(genes)
        .map(|(&v, gene)| {
            if rng.f32() >= prob {
                return v;
            }
            // Approximate normal: sum of uniforms.
            let n = (rng.f32() + rng.f32() + rng.f32() - 1.5) * 2.0;
            (v + n * sigma * (gene.max - gene.min)).clamp(gene.min, gene.max)
        })
        .collect()
}

/// A plain bot match (the "Watch a bot match" recording), made on demand.
pub fn record_match(seed: u64, minutes: f64, bots_n: u32) -> Vec<u8> {
    let roster = bots::default_roster(bots_n);
    let mut m = Match::with_bots(Config::default(), seed, &roster, None, 3);
    let ticks = (minutes * 60.0 * m.world.cfg.tick_rate as f64) as u32;
    for _ in 0..ticks {
        m.step();
    }
    m.replay_bytes()
}

/// A comparison game: a mixed roster, scored per strategy (label) against the
/// average of all players.
pub struct Compare {
    pub seed: u64,
    pub ticks: u32,
    pub roster: String,
}

impl Compare {
    pub fn to_text(&self) -> String {
        format!("seed={}\nticks={}\nroster={}\n", self.seed, self.ticks, self.roster)
    }
    pub fn parse(text: &str) -> Result<Compare, String> {
        let mut c = Compare { seed: 0, ticks: 0, roster: String::new() };
        for line in text.lines() {
            match line.split_once('=') {
                Some(("seed", v)) => c.seed = v.parse().map_err(|_| "bad seed")?,
                Some(("ticks", v)) => c.ticks = v.parse().map_err(|_| "bad ticks")?,
                Some(("roster", v)) => c.roster = v.to_string(),
                _ => {}
            }
        }
        Ok(c)
    }

    fn start(&self) -> Result<Match, String> {
        let roster = bots::parse_roster(&self.roster)?;
        Ok(Match::with_bots(Config::default(), self.seed, &roster, None, 3))
    }

    /// Per strategy, in roster order: (label, number of bots, score).
    pub fn run(&self) -> Result<Vec<(String, u32, Score)>, String> {
        let mut m = self.start()?;
        let mut sc = Scorer::new(m.world.players.len(), m.world.cfg.tick_rate);
        for _ in 0..self.ticks {
            m.step();
            sc.observe(&m.world);
        }
        let n = m.info.len();
        let mut avg = [0.0f64; 3];
        for i in 0..n {
            let r = sc.raw(i);
            for k in 0..3 {
                avg[k] += r[k] / n as f64;
            }
        }
        let mut out: Vec<(String, u32, Score)> = Vec::new();
        for (i, p) in m.info.iter().enumerate() {
            let raw = sc.raw(i);
            let one = Score { raw, rel: [0, 1, 2].map(|k| raw[k] / avg[k].max(1e-9)) };
            match out.iter_mut().find(|e| e.0 == p.strategy) {
                Some(e) => {
                    e.1 += 1;
                    e.2.add(&one, 1.0);
                }
                None => out.push((p.strategy.clone(), 1, one)),
            }
        }
        for e in &mut out {
            let k = e.1 as f64;
            e.2 = Score { rel: e.2.rel.map(|v| v / k), raw: e.2.raw.map(|v| v / k) };
        }
        Ok(out)
    }

    pub fn record(&self) -> Result<Vec<u8>, String> {
        let mut m = self.start()?;
        for _ in 0..self.ticks {
            m.step();
        }
        Ok(m.replay_bytes())
    }
}

pub fn compare_to_text(r: &[(String, u32, Score)]) -> String {
    let mut o = String::new();
    for (l, n, s) in r {
        let _ = writeln!(o, "{l}\t{n}\t{}", scores_to_text(std::slice::from_ref(s)).trim());
    }
    o
}
