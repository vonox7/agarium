//! Headless runner: play bot-only matches as fast as the CPU allows, write
//! replays, verify them and print analysis reports.

mod evolve;

use replay::{Analyzer, Match, ReplayData, ReplaySim};
use sim::Config;
use std::collections::HashMap;
use std::time::Instant;

const USAGE: &str = "agarium - headless Agarium simulator

USAGE:
  agarium run        [--bots SPEC] [--minutes M] [--seed N] [--think K] [--out FILE] [--json FILE]
  agarium tournament [--bots SPEC] [--minutes M] [--games G] [--seed N] [--think K] [--out-dir DIR]
  agarium bench      [--bots SPEC] [--ticks T] [--seed N]
  agarium verify     FILE
  agarium report     FILE [--json FILE]
  agarium evolve     [--from SPEC] [--pop P] [--gens G] [--games N] [--copies C] [--minutes M]
                     [--opponents ROSTER] [--mutation R] [--out FILE] [--log FILE]
  agarium genes      KIND|PRESET

ROSTER is a bot count using the default mix (\"200\") or a list of
name[{gene=v;...}][@genome-file][:count], e.g.
  \"hunter:40, hunter{prey=6;threat=2}:20, neural@best.genome:30, random:10\"
Strategies: hunter, farmer, coward (field algorithm); neural, radar, wanderer, random (default weights).
--think K: bots decide every K ticks (default 3; 25 ticks = 1s).";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        println!("{USAGE}");
        return;
    };
    let opts = Opts::parse(&args[1..]);
    let res = match cmd.as_str() {
        "run" => run(&opts),
        "tournament" => tournament(&opts),
        "bench" => bench(&opts),
        "verify" => verify(&opts),
        "report" => report(&opts),
        "evolve" => evolve::evolve(&opts),
        "genes" => genes(&opts),
        _ => Err(USAGE.to_string()),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

pub struct Opts {
    kv: HashMap<String, String>,
    pos: Vec<String>,
}

impl Opts {
    fn parse(a: &[String]) -> Self {
        let mut kv = HashMap::new();
        let mut pos = Vec::new();
        let mut i = 0;
        while i < a.len() {
            if let Some(k) = a[i].strip_prefix("--") {
                kv.insert(k.to_string(), a.get(i + 1).cloned().unwrap_or_default());
                i += 2;
            } else {
                pos.push(a[i].clone());
                i += 1;
            }
        }
        Opts { kv, pos }
    }
    pub fn get<T: std::str::FromStr>(&self, k: &str, d: T) -> Result<T, String> {
        match self.kv.get(k) {
            Some(v) => v.parse().map_err(|_| format!("bad value for --{k}: {v}")),
            None => Ok(d),
        }
    }
    pub fn str(&self, k: &str, d: &str) -> String {
        self.kv.get(k).cloned().unwrap_or_else(|| d.to_string())
    }
    fn file(&self) -> Result<String, String> {
        self.pos.first().cloned().ok_or_else(|| "missing FILE".to_string())
    }
}

struct RunResult {
    analyzer: Analyzer,
    bytes: Vec<u8>,
    secs: f64,
    ticks: u32,
}

fn play(strategies: &[bots::Spec], seed: u64, ticks: u32, think: u32, progress: bool) -> RunResult {
    let cfg = Config::default();
    let mut m = Match::with_bots(cfg, seed, strategies, None, think);
    let mut an = Analyzer::new(&m.info, m.world.cfg.tick_rate);
    let t0 = Instant::now();
    let step = (ticks / 20).max(1);
    for t in 0..ticks {
        m.step();
        an.observe(&m.world);
        if progress && t % step == 0 {
            eprint!("\r  simulating... {:>3}%", t as u64 * 100 / ticks as u64);
        }
    }
    if progress {
        eprint!("\r");
    }
    let secs = t0.elapsed().as_secs_f64();
    an.finalize(&m.world);
    RunResult { analyzer: an, bytes: m.replay_bytes(), secs, ticks }
}

fn roster(o: &Opts) -> Result<Vec<bots::Spec>, String> {
    bots::parse_roster(&o.str("bots", "200"))
}

fn ticks_for(o: &Opts) -> Result<u32, String> {
    let minutes: f64 = o.get("minutes", 5.0)?;
    Ok((minutes * 60.0 * Config::default().tick_rate as f64) as u32)
}

fn run(o: &Opts) -> Result<(), String> {
    let strategies = roster(o)?;
    let seed: u64 = o.get("seed", 1)?;
    let ticks = ticks_for(o)?;
    let out = o.str("out", "game.agarium");
    let r = play(&strategies, seed, ticks, o.get("think", 3)?, true);
    let game_secs = ticks as f64 / Config::default().tick_rate as f64;
    std::fs::write(&out, &r.bytes).map_err(|e| e.to_string())?;
    println!(
        "Simulated {:.0}s of game in {:.2}s ({:.0}x real time, {:.3} ms/tick). Replay: {} ({:.1} KB)\n",
        game_secs,
        r.secs,
        game_secs / r.secs,
        r.secs * 1000.0 / r.ticks as f64,
        out,
        r.bytes.len() as f64 / 1024.0
    );
    print!("{}", r.analyzer.text_report());
    if let Some(j) = o.kv.get("json") {
        std::fs::write(j, r.analyzer.json_report()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn tournament(o: &Opts) -> Result<(), String> {
    let strategies = roster(o)?;
    let games: u64 = o.get("games", 5)?;
    let seed: u64 = o.get("seed", 1)?;
    let ticks = ticks_for(o)?;
    let think = o.get("think", 3)?;
    let out_dir = o.kv.get("out-dir").cloned();
    if let Some(d) = &out_dir {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    // name -> (sum share, sum avg mass, kills, deaths, sum life, wins)
    let mut agg: Vec<(String, f64, f64, u32, u32, f64, u32)> = Vec::new();
    for g in 0..games {
        let r = play(&strategies, seed + g, ticks, think, false);
        let rows = r.analyzer.strategy_rows();
        let winner = rows.iter().max_by(|a, b| a.mass_share.total_cmp(&b.mass_share)).map(|r| r.name.clone());
        for row in &rows {
            let e = match agg.iter_mut().position(|a| a.0 == row.name) {
                Some(i) => &mut agg[i],
                None => {
                    agg.push((row.name.clone(), 0.0, 0.0, 0, 0, 0.0, 0));
                    agg.last_mut().unwrap()
                }
            };
            e.1 += row.mass_share;
            e.2 += row.avg_mass;
            e.3 += row.kills;
            e.4 += row.deaths;
            e.5 += row.avg_life_s;
            e.6 += (winner.as_deref() == Some(&row.name)) as u32;
        }
        if let Some(d) = &out_dir {
            std::fs::write(format!("{d}/game-{}.agarium", seed + g), &r.bytes).map_err(|e| e.to_string())?;
        }
        println!("game {}/{} (seed {}) done in {:.1}s, winner: {}", g + 1, games, seed + g, r.secs, winner.unwrap_or_default());
    }
    let n = games as f64;
    agg.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("\n{:<10} {:>8} {:>10} {:>8} {:>8} {:>6} {:>9} {:>5}", "strategy", "share", "avg mass", "kills", "deaths", "K/D", "life (s)", "wins");
    for a in agg {
        println!(
            "{:<10} {:>7.1}% {:>10.1} {:>8.1} {:>8.1} {:>6.2} {:>9.1} {:>5}",
            a.0,
            a.1 / n * 100.0,
            a.2 / n,
            a.3 as f64 / n,
            a.4 as f64 / n,
            a.3 as f64 / a.4.max(1) as f64,
            a.5 / n,
            a.6
        );
    }
    Ok(())
}

fn bench(o: &Opts) -> Result<(), String> {
    let strategies = roster(o)?;
    let seed: u64 = o.get("seed", 1)?;
    let ticks: u32 = o.get("ticks", 3000)?;
    let r = play(&strategies, seed, ticks, 3, false);
    let data = ReplayData::decode(&r.bytes)?;
    let mut sim = ReplaySim::new(&data);
    let t0 = Instant::now();
    while !sim.done(&data) {
        sim.step(&data)?;
    }
    let sim_secs = t0.elapsed().as_secs_f64();
    let w = &sim.world;
    println!("{} bots, {} pellets, {} bodies at end, {} ticks", strategies.len(), w.pellets.count, w.bodies.len(), ticks);
    println!("  game (sim + AI): {:>7.3} ms/tick  ({:>6.0} ticks/s)", r.secs * 1e3 / ticks as f64, ticks as f64 / r.secs);
    println!("  sim only:        {:>7.3} ms/tick  ({:>6.0} ticks/s)", sim_secs * 1e3 / ticks as f64, ticks as f64 / sim_secs);
    println!("  AI share:        {:>6.1}%", (1.0 - sim_secs / r.secs).max(0.0) * 100.0);
    println!("  replay size:     {:.1} KB for {:.0}s of game", r.bytes.len() as f64 / 1024.0, ticks as f64 / 25.0);
    Ok(())
}

fn load(o: &Opts) -> Result<ReplayData, String> {
    let f = o.file()?;
    let bytes = std::fs::read(&f).map_err(|e| format!("{f}: {e}"))?;
    ReplayData::decode(&bytes)
}

fn verify(o: &Opts) -> Result<(), String> {
    let data = load(o)?;
    let mut sim = ReplaySim::new(&data);
    let t0 = Instant::now();
    while !sim.done(&data) {
        sim.step(&data)?;
    }
    println!(
        "OK: {} ticks re-simulated in {:.2}s, {} checksums matched, {} action records",
        data.end_tick,
        t0.elapsed().as_secs_f64(),
        data.checksums.len(),
        data.entries.len()
    );
    Ok(())
}

fn report(o: &Opts) -> Result<(), String> {
    let data = load(o)?;
    let mut sim = ReplaySim::new(&data);
    let mut an = Analyzer::new(&data.players, data.cfg.tick_rate);
    while !sim.done(&data) {
        sim.step(&data)?;
        an.observe(&sim.world);
    }
    an.finalize(&sim.world);
    print!("{}", an.text_report());
    if let Some(j) = o.kv.get("json") {
        std::fs::write(j, an.json_report()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn genes(o: &Opts) -> Result<(), String> {
    let name = o.file()?;
    let spec = bots::parse_spec(&name)?;
    let genes = bots::genes(&spec.kind).ok_or("unknown kind")?;
    println!("{} (kind '{}'), {} genes:", spec.label, spec.kind, genes.len());
    for (g, v) in genes.iter().zip(&spec.genome) {
        println!("  {:<18} {:>9.3}   range [{}, {}]", g.name, v, g.min, g.max);
    }
    Ok(())
}
