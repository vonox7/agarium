// Experiment: does training work from random weights? Trains from a random
// genome (`random = 1`) and every few generations plays the current bot, the
// random start bot and the built-in strategy together in fresh games, and
// prints how far the settings are from the built-in's (root mean square, in
// shares of each gene's range).
//
// cargo run --release -p agarium-replay --example es_random -- [from] [gens] [every] [eval games]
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let from = a.get(1).cloned().unwrap_or("hunter".into());
    let gens: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(40);
    let every: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    let eval_games: u64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(24);
    let net = from == "neural" || from == "radar";
    let text = format!("from = {from}\npairs = {}\ngames = 12\nminutes = 2\nseed = 7\nauto_sigma = 1\nlast_secs = 10\nrandom = 1", if net { 24 } else { 12 });
    let mut t = Trainer::new(Settings::parse(&text).unwrap()).unwrap();
    let reference = t.reference.clone().unwrap();
    let start = t.s.base.genome.clone();
    let t0 = std::time::Instant::now();
    for g in 0..=gens {
        if g % every == 0 {
            let cands = vec![t.champion_spec().genome, start.clone(), reference.genome.clone()];
            let jobs: Vec<Job> = (0..eval_games)
                .map(|k| Job { seed: 9_000_000 + g as u64 * 1000 + k, ticks: 3000, copies: 20, opponents: "120".into(), kind: t.s.base.kind.clone(), generation: 0, last_secs: 0.0, cands: cands.clone() })
                .collect();
            let res = run_parallel(&jobs, |j| j.run().unwrap());
            let tot = |s: &replay::train::Score| s.total([1.0, 1.0, 1.0]);
            let m = |c: usize| res.iter().map(|r| tot(&r[c])).sum::<f64>() / res.len() as f64;
            let (cur, rnd, refb) = (m(0), m(1), m(2));
            let vs = |o: usize| {
                let v: Vec<f64> = res.iter().map(|r| tot(&r[0]) / tot(&r[o]).max(1e-9)).collect();
                let mu = v.iter().sum::<f64>() / v.len() as f64;
                let sd = (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt();
                (mu, sd / (v.len() as f64).sqrt(), v.iter().cloned().fold(0.0, f64::max))
            };
            let (r1, s1, mx1) = vs(1);
            let (r2, s2, _) = vs(2);
            let cur_g = t.champion_spec().genome;
            let dist = (cur_g.iter().zip(&reference.genome).zip(&t.genes).map(|((a, b), ge)| ((a - b) / (ge.max - ge.min)).powi(2)).sum::<f32>() / cur_g.len() as f32).sqrt();
            println!("gen {g:3}: dist {:.1}% | scores cur {cur:.3} rnd {rnd:.3} ref {refb:.3} | cur/rnd {r1:.2}±{s1:.2} (max game {mx1:.1}) | cur/ref {r2:.2}±{s2:.2} | {:.0}s", dist * 100.0, t0.elapsed().as_secs_f64());
        }
        if g == gens {
            break;
        }
        let jobs: Vec<_> = (0..t.s.games).map(|k| t.job(g, k).unwrap()).collect();
        for (k, r) in run_parallel(&jobs, |j| j.run().unwrap()).into_iter().enumerate() {
            t.submit(k, r).unwrap();
        }
    }
}
