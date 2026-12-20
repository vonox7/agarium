// Experiment: does training with these settings improve a bot?
//
// Trains with lab-like settings (plus overrides), and every `every`
// generations tests the current bot against the start bot like the lab does:
// fresh 2-minute games, 20 copies of each among 120 normal bots, one life,
// whole-game score. Prints the ratio of mean scores ± one paired standard
// error. With random=1 the original strategy remains the reference. Set
// gens=0 for a control. Set RAW=1 to print seed,current,reference per game.
// Fixed horizon, no automatic rollbacks or manual unit changes.
//
// cargo run --release -p agarium-replay --example es_tune -- <from> <gens> <every> <seeds> [key=value;key=value...] [test_games] [first_seed]
use replay::train::{Compare, Settings, Trainer};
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

/// Use the lab's actual comparison roster, normalization and one-life rules.
/// Print the old mean of game ratios next to the ratio of mean scores.
fn test(t: &Trainer, games: u64) {
    let mut current = if t.generation == 0 { t.s.base.clone() } else { t.champion_spec() };
    let mut start = t.reference.as_ref().unwrap_or(&t.s.base).clone();
    current.label = "lab-current".into();
    start.label = "lab-start".into();
    let seeds: Vec<_> = (0..games)
        .map(|k| 900_000_000 + t.s.seed * 1_000_000 + t.generation as u64 * 1000 + k)
        .collect();
    let scores = run_parallel(&seeds, |&seed| {
        bots::set_custom(vec![current.clone(), start.clone()]);
        let job = Compare {
            seed,
            ticks: 3000,
            roster: "lab-current:20, lab-start:20, 120".into(),
            once: vec![current.label.clone(), start.label.clone()],
        };
        let r = job.run().unwrap();
        (r[0].2.total(t.s.weights), r[1].2.total(t.s.weights))
    });
    let n = scores.len() as f64;
    let mean = |f: &dyn Fn(f64, f64) -> f64| scores.iter().map(|&(x, y)| f(x, y)).sum::<f64>() / n;
    let reference = mean(&|_, y| y);
    assert!(reference > 0., "no reference score");
    let ratio = mean(&|x, _| x) / reference;
    let se = (mean(&|x, y| (x - ratio * y).powi(2)) / (n - 1.)).sqrt() / reference;
    let old = mean(&|x, y| x / y);
    let reversed = mean(&|x, y| y / x);
    let wins = scores.iter().filter(|(x, y)| x > y).count();
    println!(
        "seed {} g{}: {ratio:.4} ± {se:.4}, old {old:.4} (reversed {reversed:.4}), {wins}/{games} wins",
        t.s.seed, t.generation
    );
    if std::env::var_os("RAW").is_some() {
        for (s, (x, y)) in seeds.iter().zip(scores) {
            println!("{s},{x},{y}");
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let from = a.get(1).map_or("neural", String::as_str);
    let gens: u32 = a.get(2).map_or(40, |s| s.parse().unwrap());
    let every: u32 = a.get(3).map_or(40, |s| s.parse().unwrap());
    let seeds: u64 = a.get(4).map_or(3, |s| s.parse().unwrap());
    let extra = a.get(5).cloned().unwrap_or_default().replace(';', "\n");
    let games: u64 = a.get(6).map_or(96, |s| s.parse().unwrap());
    let offset: u64 = a.get(7).map_or(700, |s| s.parse().unwrap());
    assert!(every > 0 && games > 1);
    for seed in offset..offset + seeds {
        let net = matches!(bots::parse_spec(from).unwrap().kind.as_str(), "neural" | "radar");
        let text = format!(
            "from = {from}\npairs = {}\ngames = 12\nminutes = 2\nseed = {seed}\n{extra}",
            if net { 24 } else { 12 }
        );
        let mut t = Trainer::new(Settings::parse(&text).unwrap()).unwrap();
        if gens == 0 || t.s.random {
            test(&t, games);
        }
        for g in 0..gens {
            let jobs: Vec<_> = (0..t.s.games).map(|k| t.job(g, k).unwrap()).collect();
            for (k, r) in run_parallel(&jobs, |j| j.run().unwrap()).into_iter().enumerate() {
                t.submit(k, r).unwrap();
            }
            if (g + 1) % every == 0 || g + 1 == gens {
                let h = &t.history[(g / every * every) as usize..];
                let mean = |f: fn(&replay::train::GenStats) -> f64| h.iter().map(f).sum::<f64>() / h.len() as f64;
                print!(
                    "agree {:+.3}, signal {:.3}, zero steps {}/{}, ",
                    mean(|x| x.agree),
                    mean(|x| x.signal),
                    h.iter().filter(|x| x.step == 0.).count(),
                    h.len()
                );
                test(&t, games);
            }
        }
    }
}
