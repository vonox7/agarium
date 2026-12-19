//! Genetic search over bot genomes.
//!
//! Every generation, the whole population plays together: each candidate
//! gets `copies` bots inside the same arena as a fixed opponent roster, and
//! several such games (different seeds) run in parallel on all cores.
//! Fitness = average mass over the game (dead time counts as 0), averaged
//! over the candidate's copies and games. Selection: elitism + tournament,
//! uniform crossover, Gaussian mutation scaled to each gene's range.
//!
//! Game outcomes are noisy, so the best score of one generation is often just
//! luck. Elites therefore keep their score history across generations and the
//! saved champion is the genome with the best *mean* over >= 2 evaluations.

use crate::Opts;
use bots::{Gene, Spec};
use replay::{Analyzer, Match};
use sim::{Config, Rng};
use std::io::Write;
use std::time::Instant;

pub fn evolve(o: &Opts) -> Result<(), String> {
    let base = bots::parse_spec(&o.str("from", "neural"))?;
    let genes: Vec<Gene> = bots::genes(&base.kind).ok_or("unknown kind")?;
    let pop_n: usize = o.get("pop", 24)?;
    let gens: u32 = o.get("gens", 20)?;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let games: usize = o.get("games", threads.min(8))?;
    let copies: usize = o.get("copies", 5)?;
    let minutes: f64 = o.get("minutes", 2.0)?;
    // Mutate ~6 genes per child on average, whatever the genome size.
    let rate: f32 = o.get("mutation", (6.0 / genes.len() as f32).min(0.3))?;
    let seed: u64 = o.get("seed", 1)?;
    let out = o.str("out", "best.genome");
    let log_path = o.str("log", "evolve-log.csv");
    let opponents = bots::parse_roster(&o.str("opponents", "hunter:30,farmer:30,coward:20,neural:10,wanderer:5,random:5"))?;
    let ticks = (minutes * 60.0 * Config::default().tick_rate as f64) as u32;
    let mut rng = Rng::new(seed ^ 0xE70_1E);

    println!(
        "Evolving '{}' ({} genes): population {pop_n}, {gens} generations, {games} games/gen x {:.1} min, {copies} copies each, {} opponents",
        base.label,
        genes.len(),
        minutes,
        opponents.len()
    );

    let mut pop: Vec<Vec<f32>> = (0..pop_n)
        .map(|i| if i == 0 { base.genome.clone() } else { mutate(&base.genome, &genes, &mut rng, rate * 2.0, 0.08) })
        .collect();
    // Running (sum, count) of fitness per population slot; reset for new children.
    let mut hist: Vec<(f64, u32)> = vec![(0.0, 0); pop_n];
    let mut champion: (Vec<f32>, f64, u32) = (base.genome.clone(), f64::MIN, 0);
    let mut log = std::fs::File::create(&log_path).map_err(|e| e.to_string())?;
    let _ = writeln!(log, "generation,best,mean,worst,baseline,seconds");

    for g in 0..gens {
        let t0 = Instant::now();
        let fit = evaluate(&pop, &base, &opponents, games, copies, ticks, seed + g as u64 * 1000);
        let mut order: Vec<usize> = (0..pop_n).collect();
        order.sort_by(|&a, &b| fit[b].total_cmp(&fit[a]));
        let mean = fit.iter().sum::<f64>() / pop_n as f64;
        let best = order[0];
        let baseline = if g == 0 { fit[0] } else { f64::NAN };
        for (i, f) in fit.iter().enumerate() {
            hist[i].0 += f;
            hist[i].1 += 1;
        }
        // Champion: best mean among genomes evaluated at least twice (or anything in gen 1).
        for i in 0..pop_n {
            let (sum, n) = hist[i];
            let mean = sum / n as f64;
            if (n >= 2 || g == 0) && (mean > champion.1 || (champion.2 < 2 && n >= 2)) {
                champion = (pop[i].clone(), mean, n);
            }
        }
        println!(
            "gen {:>3}: best {:>7.1}  mean {:>7.1}  worst {:>7.1}  ({:.1}s){}",
            g + 1,
            fit[best],
            mean,
            fit[order[pop_n - 1]],
            t0.elapsed().as_secs_f64(),
            if g == 0 { format!("  baseline (unmutated) {:.1}", fit[0]) } else { format!("  champion mean {:.1} over {} evals", champion.1, champion.2) }
        );
        let _ = writeln!(log, "{},{:.2},{:.2},{:.2},{:.2},{:.2}", g + 1, fit[best], mean, fit[order[pop_n - 1]], baseline, t0.elapsed().as_secs_f64());
        let _ = best;
        let spec = Spec { kind: base.kind.clone(), label: format!("{}-evo", base.label), genome: champion.0.clone() };
        std::fs::write(&out, spec.to_text()).map_err(|e| e.to_string())?;

        // Next generation.
        let elite = (pop_n / 6).max(1);
        let mut next: Vec<Vec<f32>> = order[..elite].iter().map(|&i| pop[i].clone()).collect();
        let mut next_hist: Vec<(f64, u32)> = order[..elite].iter().map(|&i| hist[i]).collect();
        while next.len() < pop_n {
            let a = tournament(&fit, &mut rng);
            let b = tournament(&fit, &mut rng);
            let child: Vec<f32> = pop[a].iter().zip(&pop[b]).map(|(x, y)| if rng.f32() < 0.5 { *x } else { *y }).collect();
            next.push(mutate(&child, &genes, &mut rng, rate, 0.06));
            next_hist.push((0.0, 0));
        }
        pop = next;
        hist = next_hist;
    }
    println!("\nBest genome written to {out} (use it as '{}-evo@{out}:N' in --bots). History: {log_path}", base.label);
    Ok(())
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

/// All candidates share every arena; returns mean fitness per candidate.
fn evaluate(pop: &[Vec<f32>], base: &Spec, opponents: &[Spec], games: usize, copies: usize, ticks: u32, seed: u64) -> Vec<f64> {
    let mut roster: Vec<Spec> = opponents.to_vec();
    let first = roster.len();
    for (c, g) in pop.iter().enumerate() {
        for _ in 0..copies {
            roster.push(Spec { kind: base.kind.clone(), label: format!("cand{c}"), genome: g.clone() });
        }
    }
    let results: Vec<Vec<f64>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..games)
            .map(|k| {
                let roster = &roster;
                s.spawn(move || {
                    let mut m = Match::with_bots(Config::default(), seed + k as u64, roster, None, 3);
                    let mut an = Analyzer::new(&m.info, m.world.cfg.tick_rate);
                    for _ in 0..ticks {
                        m.step();
                        an.observe(&m.world);
                    }
                    (0..pop.len())
                        .map(|c| (0..copies).map(|j| an.avg_mass(first + c * copies + j)).sum::<f64>() / copies as f64)
                        .collect::<Vec<f64>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (0..pop.len()).map(|c| results.iter().map(|r| r[c]).sum::<f64>() / games as f64).collect()
}
