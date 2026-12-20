// Experiment, step 2: does training on place and size from only the end of
// each game (`last_secs`) make better bots than sampling the whole game?
//
// For each training seed, trains one bot per `last_secs` variant (lab
// settings otherwise), then plays all of them together with the start bot in
// fresh games and scores them with every variant's metric, so no variant
// only grades itself. The seed is the unit: differences are paired per seed.
//
// cargo run --release -p agarium-replay --example es_tail -- [from] [seeds] [gens] [eval games] [eval minutes]
use replay::train::{Job, Scorer, Settings, Trainer};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

const VARIANTS: [(f64, &str); 4] = [(0.0, "every second (now)"), (60.0, "last 50%"), (10.0, "last 10 s"), (1.0, "final only")];

fn run_parallel<T: Send, J: Sync>(jobs: &[J], f: impl Fn(&J) -> T + Sync) -> Vec<T> {
    let threads = thread::available_parallelism().map_or(8, |n| n.get());
    let next = AtomicUsize::new(0);
    let out: Vec<Mutex<Option<T>>> = jobs.iter().map(|_| Mutex::new(None)).collect();
    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs.len() {
                        break;
                    }
                    *out[i].lock().unwrap() = Some(f(&jobs[i]));
                }
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn settings(from: &str, seed: u64, last: f64) -> Settings {
    let net = from == "neural" || from == "radar";
    let text = format!("from = {from}\npairs = {}\ngames = 12\nminutes = 2\nseed = {seed}\nauto_sigma = 1\nlast_secs = {last}", if net { 24 } else { 12 });
    Settings::parse(&text).unwrap()
}

fn train(from: &str, seed: u64, last: f64, gens: u32) -> Vec<f32> {
    let mut t = Trainer::new(settings(from, seed, last)).unwrap();
    for g in 0..gens {
        let jobs: Vec<_> = (0..t.s.games).map(|k| t.job(g, k).unwrap()).collect();
        for (k, r) in run_parallel(&jobs, |j| j.run().unwrap()).into_iter().enumerate() {
            t.submit(k, r).unwrap();
        }
    }
    t.champion_spec().genome
}

/// One eval game: per metric (VARIANTS order), per candidate, total score
/// (equal weights, relative to the opponents' average).
fn eval(job: &Job) -> Vec<Vec<f64>> {
    let mut sc: Vec<Scorer> = Vec::new();
    let first = job
        .play(|w| {
            if sc.is_empty() {
                sc = VARIANTS.iter().map(|&(l, _)| Scorer::tail(w.players.len(), w.cfg.tick_rate, job.ticks, l)).collect();
            }
            for s in &mut sc {
                s.observe(w);
            }
        })
        .unwrap();
    sc.iter()
        .map(|s| {
            let mut avg = [0.0; 3];
            for i in 0..first {
                let r = s.raw(i);
                for k in 0..3 {
                    avg[k] += r[k] / first as f64;
                }
            }
            (0..job.cands.len())
                .map(|c| {
                    (0..job.copies)
                        .map(|j| {
                            let r = s.raw(first + c * job.copies + j);
                            (0..3).map(|k| r[k] / avg[k].max(1e-9)).sum::<f64>() / 3.0
                        })
                        .sum::<f64>()
                        / job.copies as f64
                })
                .collect()
        })
        .collect()
}

fn mean_se(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt();
    (m, sd / (v.len() as f64).sqrt())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let from = a.get(1).cloned().unwrap_or("neural".into());
    let seeds: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let gens: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(60);
    let eval_games: u64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(24);
    let eval_min: f64 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let t0 = std::time::Instant::now();
    let nv = VARIANTS.len();
    // res[seed][metric][candidate]: mean over eval games
    let mut res: Vec<Vec<Vec<f64>>> = Vec::new();
    for seed in 0..seeds {
        let base = settings(&from, 500 + seed, 0.0);
        let mut cands: Vec<Vec<f32>> = VARIANTS.iter().map(|&(l, _)| train(&from, 500 + seed, l, gens)).collect();
        cands.push(base.base.genome.clone());
        let copies = 10;
        let jobs: Vec<Job> = (0..eval_games)
            .map(|k| Job {
                seed: 9_000_000 + seed * 1000 + k,
                ticks: (eval_min * 60.0 * sim::Config::default().tick_rate as f64) as u32,
                copies,
                opponents: base.opponents.clone(),
                kind: base.base.kind.clone(),
                generation: 0,
                last_secs: 0.0,
                cands: cands.clone(),
            })
            .collect();
        let games = run_parallel(&jobs, eval);
        let mean: Vec<Vec<f64>> = (0..nv).map(|m| (0..=nv).map(|c| games.iter().map(|g| g[m][c]).sum::<f64>() / games.len() as f64).collect()).collect();
        let mut line = format!("seed {seed}:");
        for c in 0..=nv {
            line += &format!(" {:.3}", mean[0][c]);
        }
        eprintln!("{line} (whole-game metric; last = start bot) · {:.0}s", t0.elapsed().as_secs_f64());
        res.push(mean);
    }

    println!("\n{from}: {seeds} training seeds × {gens} generations per variant; eval {eval_games} games of {eval_min} min per seed, 10 copies each, alongside the start bot\n");
    println!("Eval score (1.0 = average opponent), mean ± standard error over seeds, by metric:\n");
    let mut head = format!("{:<22}", "trained with");
    for (_, n) in VARIANTS {
        head += &format!(" {:>20}", format!("metric: {n}").chars().take(20).collect::<String>());
    }
    println!("{head}");
    for c in 0..=nv {
        let mut line = format!("{:<22}", if c < nv { VARIANTS[c].1 } else { "start (untrained)" });
        for m in 0..nv {
            let (mu, se) = mean_se(&res.iter().map(|r| r[m][c]).collect::<Vec<_>>());
            line += &format!(" {:>20}", format!("{mu:.3} ± {se:.3}"));
        }
        println!("{line}");
    }
    println!("\nDifference to the bot trained with \"every second\" (paired per seed):\n");
    println!("{head}");
    for c in 1..nv {
        let mut line = format!("{:<22}", VARIANTS[c].1);
        for m in 0..nv {
            let (mu, se) = mean_se(&res.iter().map(|r| r[m][c] - r[m][0]).collect::<Vec<_>>());
            line += &format!(" {:>20}", format!("{mu:+.3} ± {se:.3}"));
        }
        println!("{line}");
    }
}
