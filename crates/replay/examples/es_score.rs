// Experiment: how should place and size be sampled over a training game?
//
// Plays ordinary training generations (same candidates, same games) and
// scores every game several ways at once. Only the time weighting of the
// place and size parts differs; "alive" (share of the game until first
// eaten) is the same in all variants. For each variant it reports how much
// one generation's direction agrees between two disjoint halves of its
// games (the trainer's "agree": 0 = luck, 1 = clear signal), using the
// trainer's own per-game ranking. Same games for every variant, so the
// differences between variants are paired.
//
// cargo run --release -p agarium-replay --example es_score -- [from] [reps] [games] [pre] [minutes]
use replay::train::{Settings, Trainer};
use std::thread;

/// Per player: (alive this sample, place term, size term) per sample.
type Series = Vec<Vec<(bool, f64, f64)>>;

const VARIANTS: [&str; 6] = ["every second (now)", "skip first 30 s", "last 50%", "ramp (weight ~ t)", "last 10 s", "final only"];

fn weight(v: usize, s: usize, n: usize) -> f64 {
    // s = 0..n, one sample per second.
    let t = (s + 1) as f64 / n as f64;
    match v {
        0 => 1.0,
        1 => f64::from(s + 1 > 30),
        2 => f64::from(t > 0.5),
        3 => t,
        4 => f64::from(s + 10 >= n),
        _ => f64::from(s + 1 == n),
    }
}

/// Plays one game; per player, the samples.
fn play(job: &replay::train::Job) -> (usize, Series) {
    let mut series: Series = Vec::new();
    let mut order: Vec<(f32, usize)> = Vec::new();
    let first = job
        .play(|w| {
            if !w.tick.is_multiple_of(w.cfg.tick_rate) {
                return;
            }
            if series.is_empty() {
                series = vec![Vec::new(); w.players.len()];
            }
            order.clear();
            order.extend(w.players.iter().enumerate().filter(|(_, p)| p.alive).map(|(i, p)| (p.mass, i)));
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let top = order.first().map_or(1.0, |o| o.0.max(1.0)) as f64;
            let mut row = vec![(false, 0.0, 0.0); w.players.len()];
            for (rank, &(mass, i)) in order.iter().enumerate() {
                if w.players[i].stats.deaths == 0 {
                    row[i] = (true, 1.0 / (rank + 1) as f64, mass as f64 / top);
                }
            }
            for (s, r) in series.iter_mut().zip(row) {
                s.push(r);
            }
        })
        .unwrap();
    if std::env::var("DBG").is_ok() {
        let dead = series.iter().filter(|p| !p.last().unwrap().0).count();
        eprintln!("players {} first {first} samples {} dead-at-end {dead}", series.len(), series[0].len());
    }
    (first, series)
}

/// Per variant, per candidate: rel [alive, place, size] (copies averaged).
fn score(first: usize, copies: usize, cands: usize, series: &Series) -> Vec<Vec<[f64; 3]>> {
    let n = series[0].len();
    (0..VARIANTS.len())
        .map(|v| {
            let wsum: f64 = (0..n).map(|s| weight(v, s, n)).sum::<f64>().max(1e-9);
            let raw = |i: usize| {
                let mut r = [0.0; 3];
                for (s, &(a, p, z)) in series[i].iter().enumerate() {
                    r[0] += f64::from(a as u8) / n as f64;
                    let w = weight(v, s, n) / wsum;
                    r[1] += p * w;
                    r[2] += z * w;
                }
                r
            };
            let mut avg = [0.0; 3];
            for i in 0..first {
                let r = raw(i);
                for k in 0..3 {
                    avg[k] += r[k] / first as f64;
                }
            }
            (0..cands)
                .map(|c| {
                    let mut out = [0.0; 3];
                    for j in 0..copies {
                        let r = raw(first + c * copies + j);
                        for k in 0..3 {
                            out[k] += r[k] / avg[k].max(1e-9) / copies as f64;
                        }
                    }
                    out
                })
                .collect()
        })
        .collect()
}

/// Like the trainer (game_ranks): each part ranked among the trials within
/// each game, mixed by `w`, averaged over games; then sum over pairs of
/// (rank(+e) - rank(-e)) * (+e - -e).
fn direction(games: &[&Vec<[f64; 3]>], cands: &[Vec<f32>], genes: &[bots::Gene], w: [f64; 3]) -> Vec<f64> {
    let n = cands.len() - 1; // without the start bot
    let wsum: f64 = w.iter().sum::<f64>().max(1e-9);
    let mut rank = vec![0.0; n];
    for g in games {
        for k in 0..3 {
            if w[k] <= 0.0 {
                continue;
            }
            let mut idx: Vec<usize> = (1..n).collect();
            idx.sort_by(|&a, &b| g[a][k].total_cmp(&g[b][k]));
            for (r, &i) in idx.iter().enumerate() {
                rank[i] += (r as f64 / (n - 2) as f64 - 0.5) * w[k] / wsum / games.len() as f64;
            }
        }
    }
    let mut grad = vec![0.0; genes.len()];
    for p in 0..(n - 1) / 2 {
        let (a, b) = (1 + 2 * p, 2 + 2 * p);
        let d = rank[a] - rank[b];
        for (j, ge) in genes.iter().enumerate() {
            grad[j] += d * ((cands[a][j] - cands[b][j]) / (ge.max - ge.min)) as f64;
        }
    }
    grad
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n = (a.iter().map(|x| x * x).sum::<f64>() * b.iter().map(|x| x * x).sum::<f64>()).sqrt();
    if n > 0.0 { dot / n } else { f64::NAN }
}

fn mean_se(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt();
    (m, sd / (v.len() as f64).sqrt())
}

fn run_parallel<T: Send, J: Sync>(jobs: &[J], f: impl Fn(&J) -> T + Sync) -> Vec<T> {
    let threads = thread::available_parallelism().map_or(8, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<T>>> = jobs.iter().map(|_| std::sync::Mutex::new(None)).collect();
    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
    let from = a.get(1).cloned().unwrap_or("neural".into());
    let reps: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let games: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);
    let pre: u32 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    let minutes: f64 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let t0 = std::time::Instant::now();

    // Optionally train `pre` generations first (lab defaults), then measure there:
    // the start genome may be unusually easy to improve.
    let mut base: Option<bots::Spec> = None;
    if pre > 0 {
        let text = format!("from = {from}\ngames = 12\nminutes = {minutes}\nseed = 77");
        let mut t = Trainer::new(Settings::parse(&text).unwrap()).unwrap();
        for g in 0..pre {
            let jobs: Vec<_> = (0..t.s.games).map(|k| t.job(g, k).unwrap()).collect();
            let res = run_parallel(&jobs, |j| j.run().unwrap());
            for (k, r) in res.into_iter().enumerate() {
                t.submit(k, r).unwrap();
            }
            if g % 10 == 9 {
                let h = t.history.last().unwrap();
                eprintln!("pre gen {}: center/start {:.3} · {:.0}s", g + 1, h.center_total / h.start_total.max(1e-9), t0.elapsed().as_secs_f64());
            }
        }
        base = Some(t.champion_spec());
    }

    let nv = VARIANTS.len();
    // [variant][part: total, place only, size only] -> cosines over reps
    let mut cos = vec![[Vec::new(), Vec::new(), Vec::new()]; nv];
    for rep in 0..reps {
        let text = format!("from = {from}\ngames = {games}\nminutes = {minutes}\nseed = {}", 1000 + rep);
        let mut st = Settings::parse(&text).unwrap();
        if let Some(b) = &base {
            st.base = b.clone();
        }
        let t = Trainer::new(st).unwrap();
        let w = t.s.weights;
        let jobs: Vec<_> = (0..games).map(|k| t.job(0, k).unwrap()).collect();
        let cands = jobs[0].cands.clone();
        let (copies, nc) = (t.s.copies, cands.len());
        // per game, per variant, per candidate
        let scored: Vec<Vec<Vec<[f64; 3]>>> = run_parallel(&jobs, |j| {
            let (first, series) = play(j);
            score(first, copies, nc, &series)
        });
        let mut line = format!("rep {rep}:");
        for v in 0..nv {
            let (even, odd): (Vec<_>, Vec<_>) = scored.iter().map(|g| &g[v]).enumerate().partition(|(i, _)| i % 2 == 0);
            let even: Vec<_> = even.into_iter().map(|x| x.1).collect();
            let odd: Vec<_> = odd.into_iter().map(|x| x.1).collect();
            for (k, wk) in [w, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into_iter().enumerate() {
                let c = cosine(&direction(&even, &cands, &t.genes, wk), &direction(&odd, &cands, &t.genes, wk));
                cos[v][k].push(c);
            }
            line += &format!(" {:+.2}", cos[v][0].last().unwrap());
        }
        eprintln!("{line} · {:.0}s", t0.elapsed().as_secs_f64());
    }

    println!("\n{from}, {minutes} min games, {games} games/generation, {reps} generations measured{}", if pre > 0 { format!(", after {pre} generations of training") } else { String::new() });
    println!("Agreement of the two game halves' directions (cosine, mean ± standard error; higher = less luck):\n");
    println!("{:<22} {:>14} {:>14} {:>14}", "place/size sampled", "total score", "place only", "size only");
    for v in 0..nv {
        let f = |k: usize| {
            let (m, se) = mean_se(&cos[v][k]);
            format!("{m:+.3} ± {se:.3}")
        };
        println!("{:<22} {:>14} {:>14} {:>14}", VARIANTS[v], f(0), f(1), f(2));
    }
    // Paired: each variant minus "now", per generation.
    println!("\nDifference to \"every second\" (paired, same games):");
    for v in 1..nv {
        let d: Vec<f64> = cos[v][0].iter().zip(&cos[0][0]).map(|(a, b)| a - b).collect();
        let (m, se) = mean_se(&d);
        println!("{:<22} {m:+.3} ± {se:.3}", VARIANTS[v]);
    }
}
