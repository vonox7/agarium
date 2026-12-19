//! Per-tick statistics collected while a game runs (live or replayed),
//! turned into a report for the CLI (text) and the web UI (JSON).

use crate::format::PlayerInfo;
use sim::{Event, PlayerStats, World};
use std::fmt::Write;

pub struct Analyzer {
    pub tick_rate: u32,
    pub sample_every: u32,
    pub info: Vec<PlayerInfo>,
    pub strategies: Vec<String>,
    strat_of: Vec<usize>,
    /// Mass of each player, sampled every `sample_every` ticks.
    pub series: Vec<Vec<f32>>,
    pub peak: Vec<f32>,
    alive_ticks: Vec<u32>,
    mass_sum: Vec<f64>,
    lives: Vec<u32>,
    life_sum: Vec<u64>,
    longest_life: Vec<u32>,
    /// strategy x strategy: eliminations (killer row, victim column).
    pub kill_matrix: Vec<u32>,
    /// (tick, killer, victim, victim's peak mass in the life that ended)
    pub kill_feed: Vec<(u32, u32, u32, f32)>,
    /// Peak mass in the current life.
    life_peak: Vec<f32>,
    pub stats: Vec<PlayerStats>,
    pub ticks: u32,
}

pub struct StrategyRow {
    pub name: String,
    pub count: u32,
    pub avg_mass: f64,
    pub avg_peak: f64,
    pub kills: u32,
    pub deaths: u32,
    pub avg_life_s: f64,
    pub pellets_per_min: f64,
    pub mass_share: f64,
    pub best_peak: f32,
}

impl Analyzer {
    pub fn new(info: &[PlayerInfo], tick_rate: u32) -> Self {
        let mut strategies: Vec<String> = Vec::new();
        let strat_of = info
            .iter()
            .map(|p| match strategies.iter().position(|s| *s == p.strategy) {
                Some(i) => i,
                None => {
                    strategies.push(p.strategy.clone());
                    strategies.len() - 1
                }
            })
            .collect();
        let n = info.len();
        let ns = strategies.len();
        Analyzer {
            tick_rate,
            sample_every: tick_rate,
            info: info.to_vec(),
            strategies,
            strat_of,
            series: vec![Vec::new(); n],
            peak: vec![0.0; n],
            alive_ticks: vec![0; n],
            mass_sum: vec![0.0; n],
            lives: vec![0; n],
            life_sum: vec![0; n],
            longest_life: vec![0; n],
            kill_matrix: vec![0; ns * ns],
            kill_feed: Vec::new(),
            life_peak: vec![0.0; n],
            stats: vec![PlayerStats::default(); n],
            ticks: 0,
        }
    }

    /// Call after every `world.step`.
    pub fn observe(&mut self, w: &World) {
        let ns = self.strategies.len();
        for ev in &w.events {
            if let Event::Death { player, killer, life_ticks } = *ev {
                let p = player as usize;
                self.lives[p] += 1;
                self.life_sum[p] += life_ticks as u64;
                self.longest_life[p] = self.longest_life[p].max(life_ticks);
                if let Some(k) = killer {
                    self.kill_matrix[self.strat_of[k as usize] * ns + self.strat_of[p]] += 1;
                    self.kill_feed.push((w.tick, k, player, self.life_peak[p]));
                }
                self.life_peak[p] = 0.0;
            }
        }
        for (i, p) in w.players.iter().enumerate() {
            if p.alive {
                self.alive_ticks[i] += 1;
                self.mass_sum[i] += p.mass as f64;
                if p.mass > self.peak[i] {
                    self.peak[i] = p.mass;
                }
                if p.mass > self.life_peak[i] {
                    self.life_peak[i] = p.mass;
                }
            }
        }
        if w.tick % self.sample_every == 0 {
            for (i, p) in w.players.iter().enumerate() {
                self.series[i].push(if p.alive { p.mass } else { 0.0 });
            }
        }
        self.ticks = w.tick;
    }

    /// Copy cumulative counters (pellets, splits...) from the world.
    pub fn finalize(&mut self, w: &World) {
        for (i, p) in w.players.iter().enumerate() {
            self.stats[i] = p.stats.clone();
            // Count the life in progress too, so long survivors are not ignored.
            if p.alive {
                let cur = w.tick - p.spawn_tick;
                self.longest_life[i] = self.longest_life[i].max(cur);
            }
        }
    }

    pub fn avg_mass(&self, i: usize) -> f64 {
        // Averaged over the whole game, dead time counting as zero.
        self.mass_sum[i] / self.ticks.max(1) as f64
    }

    fn avg_life_s(&self, i: usize) -> f64 {
        let (lives, sum) = (self.lives[i], self.life_sum[i]);
        if lives == 0 { self.alive_ticks[i] as f64 / self.tick_rate as f64 } else { sum as f64 / lives as f64 / self.tick_rate as f64 }
    }

    /// Share of all player mass held by each strategy, per sample.
    pub fn strategy_share(&self) -> Vec<Vec<f32>> {
        let ns = self.strategies.len();
        let samples = self.series.first().map_or(0, |s| s.len());
        let mut out = vec![vec![0.0f32; samples]; ns];
        for t in 0..samples {
            let total: f32 = self.series.iter().map(|s| s[t]).sum();
            if total <= 0.0 {
                continue;
            }
            for (i, s) in self.series.iter().enumerate() {
                out[self.strat_of[i]][t] += s[t] / total;
            }
        }
        out
    }

    pub fn strategy_rows(&self) -> Vec<StrategyRow> {
        let share = self.strategy_share();
        let minutes = self.ticks.max(1) as f64 / self.tick_rate as f64 / 60.0;
        self.strategies
            .iter()
            .enumerate()
            .map(|(s, name)| {
                let members: Vec<usize> = (0..self.info.len()).filter(|&i| self.strat_of[i] == s).collect();
                let n = members.len().max(1) as f64;
                let sh = &share[s];
                StrategyRow {
                    name: name.clone(),
                    count: members.len() as u32,
                    avg_mass: members.iter().map(|&i| self.avg_mass(i)).sum::<f64>() / n,
                    avg_peak: members.iter().map(|&i| self.peak[i] as f64).sum::<f64>() / n,
                    kills: members.iter().map(|&i| self.stats[i].kills).sum(),
                    deaths: members.iter().map(|&i| self.stats[i].deaths).sum(),
                    avg_life_s: members.iter().map(|&i| self.avg_life_s(i)).sum::<f64>() / n,
                    pellets_per_min: members.iter().map(|&i| self.stats[i].pellets as f64).sum::<f64>() / n / minutes,
                    mass_share: if sh.is_empty() { 0.0 } else { sh.iter().map(|&v| v as f64).sum::<f64>() / sh.len() as f64 },
                    best_peak: members.iter().map(|&i| self.peak[i]).fold(0.0, f32::max),
                }
            })
            .collect()
    }

    pub fn text_report(&self) -> String {
        let mut s = String::new();
        let secs = self.ticks as f64 / self.tick_rate as f64;
        let _ = writeln!(s, "Game length: {:.0}s ({} ticks), {} players\n", secs, self.ticks, self.info.len());
        let _ = writeln!(
            s,
            "{:<10} {:>5} {:>9} {:>9} {:>9} {:>6} {:>6} {:>6} {:>9} {:>10} {:>7}",
            "strategy", "bots", "avg mass", "avg peak", "best", "kills", "deaths", "K/D", "life (s)", "pellets/m", "share"
        );
        let mut rows = self.strategy_rows();
        rows.sort_by(|a, b| b.mass_share.total_cmp(&a.mass_share));
        for r in rows {
            let _ = writeln!(
                s,
                "{:<10} {:>5} {:>9.1} {:>9.1} {:>9.0} {:>6} {:>6} {:>6.2} {:>9.1} {:>10.1} {:>6.1}%",
                r.name,
                r.count,
                r.avg_mass,
                r.avg_peak,
                r.best_peak,
                r.kills,
                r.deaths,
                r.kills as f64 / r.deaths.max(1) as f64,
                r.avg_life_s,
                r.pellets_per_min,
                r.mass_share * 100.0
            );
        }
        let ns = self.strategies.len();
        let _ = writeln!(s, "\nEliminations (row ate column):");
        let _ = write!(s, "{:<10}", "");
        for n in &self.strategies {
            let _ = write!(s, " {:>9}", n);
        }
        let _ = writeln!(s);
        for (a, name) in self.strategies.iter().enumerate() {
            let _ = write!(s, "{:<10}", name);
            for b in 0..ns {
                let _ = write!(s, " {:>9}", self.kill_matrix[a * ns + b]);
            }
            let _ = writeln!(s);
        }
        let mut idx: Vec<usize> = (0..self.info.len()).collect();
        idx.sort_by(|&a, &b| self.peak[b].total_cmp(&self.peak[a]));
        let _ = writeln!(s, "\nTop players by peak mass:");
        for &i in idx.iter().take(10) {
            let _ = writeln!(
                s,
                "  {:<22} {:<9} peak {:>7.0}  avg {:>6.0}  kills {:>3}  deaths {:>3}",
                self.info[i].name,
                self.info[i].strategy,
                self.peak[i],
                self.avg_mass(i),
                self.stats[i].kills,
                self.stats[i].deaths
            );
        }
        s
    }

    pub fn json_report(&self) -> String {
        let mut s = String::with_capacity(256 * 1024);
        let _ = write!(
            s,
            "{{\"ticks\":{},\"tick_rate\":{},\"sample_every\":{},\"strategies\":[",
            self.ticks, self.tick_rate, self.sample_every
        );
        let share = self.strategy_share();
        for (k, r) in self.strategy_rows().iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"name\":{},\"count\":{},\"avg_mass\":{:.1},\"avg_peak\":{:.1},\"best_peak\":{:.0},\"kills\":{},\"deaths\":{},\"avg_life_s\":{:.1},\"pellets_per_min\":{:.1},\"mass_share\":{:.4},\"share_series\":",
                jstr(&r.name),
                r.count,
                r.avg_mass,
                r.avg_peak,
                r.best_peak,
                r.kills,
                r.deaths,
                r.avg_life_s,
                r.pellets_per_min,
                r.mass_share
            );
            push_series(&mut s, &share[k], 1000.0);
            s.push('}');
        }
        s.push_str("],\"kill_matrix\":[");
        for (k, v) in self.kill_matrix.iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            let _ = write!(s, "{v}");
        }
        s.push_str("],\"agents\":[");
        for i in 0..self.info.len() {
            if i > 0 {
                s.push(',');
            }
            let st = &self.stats[i];
            let _ = write!(
                s,
                "{{\"id\":{i},\"name\":{},\"strategy\":{},\"human\":{},\"peak\":{:.0},\"avg_mass\":{:.1},\"alive_pct\":{:.1},\"kills\":{},\"deaths\":{},\"longest_life_s\":{:.1},\"pellets\":{},\"cells_eaten\":{},\"mass_eaten\":{:.0},\"splits\":{},\"ejects\":{},\"virus_pops\":{},\"series\":",
                jstr(&self.info[i].name),
                jstr(&self.info[i].strategy),
                self.info[i].human,
                self.peak[i],
                self.avg_mass(i),
                self.alive_ticks[i] as f64 * 100.0 / self.ticks.max(1) as f64,
                st.kills,
                st.deaths,
                self.longest_life[i] as f64 / self.tick_rate as f64,
                st.pellets,
                st.cells_eaten,
                st.mass_eaten,
                st.splits,
                st.ejects,
                st.virus_pops
            );
            push_series(&mut s, &self.series[i], 1.0);
            s.push('}');
        }
        s.push_str("],\"kill_feed\":[");
        for (k, &(t, a, b, m)) in self.kill_feed.iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            let _ = write!(s, "[{t},{a},{b},{m:.0}]");
        }
        s.push_str("]}");
        s
    }
}

fn push_series(s: &mut String, v: &[f32], scale: f32) {
    s.push('[');
    for (k, x) in v.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        let _ = write!(s, "{}", (x * scale).round() as i64);
    }
    s.push(']');
}

fn jstr(v: &str) -> String {
    let mut s = String::with_capacity(v.len() + 2);
    s.push('"');
    for c in v.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(s, "\\u{:04x}", c as u32);
            }
            c => s.push(c),
        }
    }
    s.push('"');
    s
}

pub fn json_string(v: &str) -> String {
    jstr(v)
}
