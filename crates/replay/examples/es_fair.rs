// Experiment: does replaying a game with each +e/-e pair swapped (same seed,
// so each twin gets the other's spawn) cancel spawn luck?
//
// For `games` seeds, plays the trainer's game as is and again with every
// pair's genomes swapped. Per pair and game, d = score(+e) - score(-e).
// If spawns dominate, d and d' (swapped) are negatively correlated and the
// average of the two is far less noisy than two independent games.
// Then compares, at equal compute (2 x games games), the split-half cosine of
// the direction estimate: independent seeds vs swapped twins.
//
// cargo run --release -p agarium-replay --example es_fair -- <from> [games] [reps] [settings]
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

fn swapped(j: &Job) -> Job {
    let mut cands = j.cands.clone();
    let pairs = (cands.len() - 2) / 2;
    for p in 0..pairs {
        cands.swap(1 + 2 * p, 2 + 2 * p);
    }
    Job { seed: j.seed, ticks: j.ticks, copies: j.copies, opponents: j.opponents.clone(), kind: j.kind.clone(), generation: j.generation, last_secs: j.last_secs, cands }
}

fn corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let c: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    c / (va * vb).sqrt()
}

fn cos(a: &[f64], b: &[f64]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    d / (a.iter().map(|x| x * x).sum::<f64>() * b.iter().map(|x| x * x).sum::<f64>()).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let from = a.get(1).cloned().unwrap_or("pursuit".into());
    let games: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(24);
    let reps: u64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(6);
    let extra = a.get(4).cloned().unwrap_or_default().replace(';', "\n");
    let mut rhos = Vec::new();
    let (mut cos_ind, mut cos_sw) = (Vec::new(), Vec::new());
    for rep in 0..reps {
        let text = format!("from = {from}\npairs = 12\ngames = {}\nminutes = 2\nseed = {}\n{extra}", 2 * games, 300 + rep);
        let t = Trainer::new(Settings::parse(&text).unwrap()).unwrap();
        let w = t.s.weights;
        let genes = t.genes.len();
        // 2*games independent games, plus a swapped twin of the first `games`.
        let base: Vec<Job> = (0..2 * games).map(|k| t.job(0, k).unwrap()).collect();
        let mut jobs: Vec<Job> = base.iter().map(|j| swapped(j)).take(games).collect();
        jobs.splice(0..0, base);
        let totals: Vec<Vec<f64>> = run_parallel(&jobs, |j| j.run().unwrap().iter().map(|s| s.total(w)).collect());
        let cands = &jobs[0].cands;
        let pairs = (cands.len() - 2) / 2;
        // Pair score differences d[game][pair] = +e minus -e (swapped games: unswap).
        let d = |k: usize, sw: bool| -> Vec<f64> {
            (0..pairs).map(|p| { let (x, y) = (totals[k][1 + 2 * p], totals[k][2 + 2 * p]); if sw { y - x } else { x - y } }).collect()
        };
        let (mut d1, mut d2) = (Vec::new(), Vec::new());
        for k in 0..games {
            d1.extend(d(k, false));
            d2.extend(d(k + 2 * games, true));
        }
        let rho = corr(&d1, &d2);
        rhos.push(rho);
        // Direction from a set of pair differences (per game), in gene units.
        let e: Vec<Vec<f64>> = (0..pairs).map(|p| (0..genes).map(|j| (cands[1 + 2 * p][j] - cands[2 + 2 * p][j]) as f64 / (t.genes[j].max - t.genes[j].min) as f64).collect()).collect();
        let dir = |rows: &[Vec<f64>]| -> Vec<f64> {
            let mut g = vec![0.0; genes];
            for r in rows {
                for p in 0..pairs {
                    for j in 0..genes {
                        g[j] += r[p] * e[p][j];
                    }
                }
            }
            g
        };
        // Independent: halves = games 0..g and g..2g.
        let ind: Vec<Vec<f64>> = (0..2 * games).map(|k| d(k, false)).collect();
        let ci = cos(&dir(&ind[..games]), &dir(&ind[games..]));
        // Swapped twins: each unit = game + its twin (same compute); halves of the units.
        let tw: Vec<Vec<f64>> = (0..games).map(|k| d(k, false).iter().zip(d(k + 2 * games, true)).map(|(x, y)| x + y).collect()).collect();
        let h = games / 2;
        // Both designs: `games` plays per half (independent: `games` seeds; twins: `games`/2 seeds x 2).
        let cs = cos(&dir(&tw[..h]), &dir(&tw[h..]));
        cos_ind.push(ci);
        cos_sw.push(cs);
        println!("rep {rep}: corr(d, d swapped) {rho:+.2} · split-half cos: independent {ci:+.2} · swapped twins {cs:+.2}");
    }
    let ms = |v: &[f64]| {
        let n = v.len() as f64;
        let m = v.iter().sum::<f64>() / n;
        (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() / n.sqrt())
    };
    let (r, rs) = ms(&rhos);
    let (i, is) = ms(&cos_ind);
    let (s, ss) = ms(&cos_sw);
    println!("{from}: corr {r:+.3}±{rs:.3} · split-half cos, {games} plays per half: independent {i:+.3}±{is:.3}, swapped twins {s:+.3}±{ss:.3}");
}
