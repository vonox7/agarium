// Experiment: how much does each gene matter on its own?
//
// For each gene, plays games where variants of the bot (that gene at a few
// points across its range, every other gene at its default) share an arena
// with the unchanged bot: `copies` bots of each, one life, among 120 normal
// bots, like the lab's test games. Prints each variant's score relative to
// the unchanged bot in the same game (mean of per-game ratios ± 1 SE).
//
// cargo run --release -p agarium-replay --example es_sweep -- <kind> [games] [copies] [points]
use replay::train::Compare;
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
    let kind = a.get(1).cloned().unwrap_or("pursuit".into());
    let games: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(96);
    let copies: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
    let points: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
    let genes = bots::genes(&kind).expect("kind with genes");
    let w = [1.0, 1.0, 1.0];
    let fmt = |v: f32| format!("{}", (v * 1000.0).round() / 1000.0);
    let base = format!("{kind}{{{}={}}}", genes[0].name, fmt(genes[0].default));

    // One job per (gene, game): all of that gene's variants plus the base.
    let mut variants: Vec<Vec<(f32, String)>> = Vec::new();
    for g in &genes {
        let span = g.max - g.min;
        let vs = (0..points)
            .map(|k| g.min + span * k as f32 / (points - 1) as f32)
            .filter(|v| (v - g.default).abs() > 0.02 * span)
            .map(|v| (v, format!("{kind}{{{}={}}}", g.name, fmt(v))))
            .filter(|(_, l)| *l != base)
            .collect();
        variants.push(vs);
    }
    // Control: identical twins of the base under other labels (true ratio = 1).
    let mut genes = genes;
    let twin = genes[1].clone();
    let tl = |k: usize| format!("{kind}{{{}={}{}}}", twin.name, "0".repeat(k + 1), fmt(twin.default));
    variants.push((0..points.min(5)).map(|k| (twin.default, tl(k))).collect());
    let mut tg = twin.clone();
    tg.name = "TWIN-CONTROL".into();
    genes.push(tg);
    let jobs: Vec<(usize, u64)> = (0..genes.len()).flat_map(|gi| (0..games).map(move |k| (gi, k))).collect();
    let res: Vec<Vec<f64>> = run_parallel(&jobs, |&(gi, k)| {
        let vs = &variants[gi];
        let mut roster: Vec<String> = vs.iter().map(|(_, l)| format!("{l}:{copies}")).collect();
        roster.push(format!("{base}:{copies}"));
        roster.push("120".into());
        let mut once: Vec<String> = vs.iter().map(|(_, l)| l.clone()).collect();
        once.push(base.clone());
        let cmp = Compare { seed: 700_000_000 + 1000 * gi as u64 + k, ticks: 3000, roster: roster.join(", "), once };
        let r = cmp.run().unwrap();
        let tot = |l: &str| r.iter().find(|e| e.0 == l).unwrap_or_else(|| panic!("{l} missing")).2.total(w);
        let b = tot(&base);
        let mut out: Vec<f64> = vs.iter().map(|(_, l)| tot(l)).collect();
        out.push(b);
        out
    });
    println!("{kind}: {games} games per gene, {copies} copies each, score relative to the unchanged bot in the same game");
    for (gi, g) in genes.iter().enumerate() {
        let rows: Vec<&Vec<f64>> = jobs.iter().zip(&res).filter(|(j, _)| j.0 == gi).map(|(_, r)| r).collect();
        let mut line = format!("{:>16} (default {:>7}):", g.name, fmt(g.default));
        for (vi, (v, _)) in variants[gi].iter().enumerate() {
            // Ratio of mean scores (unbiased for equal bots, unlike the mean of
            // per-game ratios), with a paired delta-method standard error.
            let x: Vec<f64> = rows.iter().map(|r| r[vi]).collect();
            let y: Vec<f64> = rows.iter().map(|r| *r.last().unwrap()).collect();
            let n = x.len() as f64;
            let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
            let m = mx / my;
            let d: Vec<f64> = x.iter().zip(&y).map(|(a, b)| a - m * b).collect();
            let md = d.iter().sum::<f64>() / n;
            let se = (d.iter().map(|v| (v - md).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() / n.sqrt() / my;
            let flag = if (m - 1.0).abs() > 2.5 * se { "*" } else { " " };
            line += &format!("  {:>7}: {:.3}±{:.3}{flag}", fmt(*v), m, se);
        }
        println!("{line}");
    }
}
