// Experiment: does training with these settings improve a bot?
//
// Trains with lab-like settings (plus overrides), and every `every`
// generations tests the current bot against the start bot like the lab does:
// fresh 2-minute games, 20 copies of each among 120 normal bots, one life,
// whole-game score. Prints the ratio (trained / start) ± standard error.
//
// cargo run --release -p agarium-replay --example es_tune -- <from> <gens> <every> <seeds> [key=value;key=value...]
use replay::train::{Job, Settings, Trainer};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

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

/// Trained vs start: ratio of total scores per game, mean ± standard error.
pub fn test(kind: &str, trained: &[f32], start: &[f32], games: u64, seed: u64) -> (f64, f64) {
    let jobs: Vec<Job> = (0..games)
        .map(|k| Job { seed: 900_000_000 + seed * 10_000 + k, ticks: 3000, copies: 20, opponents: "120".into(), kind: kind.into(), generation: 0, last_secs: 0.0, cands: vec![trained.to_vec(), start.to_vec()] })
        .collect();
    let r: Vec<f64> = run_parallel(&jobs, |j| {
        let s = j.run().unwrap();
        s[0].total([1.0; 3]) / s[1].total([1.0; 3]).max(1e-9)
    });
    let n = r.len() as f64;
    let m = r.iter().sum::<f64>() / n;
    (m, (r.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() / n.sqrt())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let from = a.get(1).cloned().unwrap_or("radar".into());
    let gens: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(60);
    let every: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
    let seeds: u64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(2);
    let extra = a.get(5).cloned().unwrap_or_default().replace(';', "\n");
    let test_games = 48;
    let t0 = std::time::Instant::now();
    for seed in 0..seeds {
        let net = from.starts_with("neural") || from.starts_with("radar");
        let text = format!("from = {from}\npairs = {}\ngames = 12\nminutes = 2\nseed = {}\nauto_sigma = 1\nlast_secs = 10\n{extra}", if net { 24 } else { 12 }, 700 + seed);
        let mut t = Trainer::new(Settings::parse(&text).unwrap()).unwrap();
        let start = t.s.base.genome.clone();
        let mut line = format!("seed {seed}:");
        for g in 0..gens {
            let jobs: Vec<_> = (0..t.s.games).map(|k| t.job(g, k).unwrap()).collect();
            for (k, r) in run_parallel(&jobs, |j| j.run().unwrap()).into_iter().enumerate() {
                t.submit(k, r).unwrap();
            }
            if (g + 1) % every == 0 {
                let h = &t.history[t.history.len() - every as usize..];
                let agree = h.iter().map(|x| x.agree).filter(|x| x.is_finite()).sum::<f64>() / every as f64;
                let (m, se) = test(&t.s.base.kind, &t.champion_spec().genome, &start, test_games, seed * 100 + g as u64);
                let inside = h.iter().map(|x| x.center_total / x.start_total.max(1e-9)).sum::<f64>() / every as f64;
                line += &format!(" | g{}: {m:.3}±{se:.3} (in training {inside:.2}, agree {agree:+.2}, sigma {:.3})", g + 1, t.history.last().unwrap().sigma);
                eprintln!("{line} · {:.0}s", t0.elapsed().as_secs_f64());
            }
        }
        println!("{from} [{}] {line}", extra.replace('\n', "; "));
    }
}
