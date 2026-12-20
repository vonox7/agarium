//! AI strategies.
//!
//! * A **kind** is an algorithm (`field`, `tracker`, `neural`, `radar`, `pursuit`, `random`) with
//!   a list of named genes.
//! * A **spec** is a kind + label + concrete genome. Presets such as
//!   `hunter`, `farmer` or `coward` are just field-bot genomes.
//!
//! To add a new algorithm: implement [`sim::Agent`], give it a gene list, and
//! register it in [`genes`], [`preset`] and [`make_agent`].

mod field;
mod random;
mod scan;
pub mod pursuit;
pub mod genome;
pub mod neural;
pub mod radar;
pub mod senses;
pub mod units;

pub use field::FieldBot;
pub use genome::{Gene, Spec};
pub use neural::NeuralBot;
pub use radar::RadarBot;
pub use random::RandomBot;

use sim::Agent;
use std::cell::RefCell;

thread_local! {
    /// The user's own strategies (trained or imported), usable by name like presets.
    static CUSTOM: RefCell<Vec<Spec>> = const { RefCell::new(Vec::new()) };
}

/// Replace the user's strategies. Names must not clash with presets.
pub fn set_custom(specs: Vec<Spec>) {
    CUSTOM.with(|c| *c.borrow_mut() = specs);
}

/// Is `name` usable as a new strategy name? Lowercase letters, digits, `-` and `_`.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 24
        && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
        && !presets().iter().any(|p| p == name)
        && !KINDS.contains(&name)
        && name != "glutton"
        && name != "start"
}

pub const KINDS: &[&str] = &["field", "tracker", "neural", "radar", "random", "pursuit"];
/// Built-in strategies usable by name in rosters (see also [`presets`]).
pub const PRESETS: &[&str] = &["hunter", "farmer", "coward", "tracker", "neural", "radar", "random", "pursuit"];
/// Suffix of a tuned built-in's hand-made original: `radar-base`.
pub const BASE_SUFFIX: &str = "-base";

/// Every built-in strategy name: [`PRESETS`], plus `<name>-base` for each
/// built-in that has a tuned genome (presets/ folder). The tuned genome runs
/// under the plain name, the hand-made original keeps playing as `-base`.
/// The default mix is all of them, the same number of bots each.
pub fn presets() -> Vec<String> {
    let mut out = Vec::new();
    for p in PRESETS {
        out.push(p.to_string());
        if is_tuned(p) {
            out.push(format!("{p}{BASE_SUFFIX}"));
        }
    }
    out
}

/// Does built-in `name` run a tuned genome from the presets/ folder?
pub fn is_tuned(name: &str) -> bool {
    TUNED.iter().any(|t| t.0 == name)
}

pub fn genes(kind: &str) -> Option<Vec<Gene>> {
    Some(match kind {
        "field" => field::genes(),
        "tracker" => field::tracker_genes(),
        "neural" => neural::genes(),
        "radar" => radar::genes(),
        "pursuit" => pursuit::genes(),
        "random" => random::random_genes(),
        _ => return None,
    })
}

fn defaults(kind: &str) -> Vec<f32> {
    genes(kind).unwrap_or_default().iter().map(|g| g.default).collect()
}

include!(concat!(env!("OUT_DIR"), "/tuned.rs"));

/// A strategy by name: tuned built-in (presets/ folder), hand-made built-in,
/// or one of the user's.
pub fn preset(name: &str) -> Option<Spec> {
    let name = if name == "glutton" { "farmer" } else { name };
    if let Some((_, text)) = TUNED.iter().find(|t| t.0 == name)
        && let Ok(mut s) = Spec::from_text(text)
    {
        s.label = name.to_string();
        return Some(s);
    }
    if let Some(orig) = name.strip_suffix(BASE_SUFFIX)
        && is_tuned(orig)
        && let Some(mut s) = builtin(orig)
    {
        s.label = name.to_string();
        return Some(s);
    }
    builtin(name).or_else(|| CUSTOM.with(|c| c.borrow().iter().find(|s| s.label == name).cloned()))
}

/// The hand-made built-in strategies, and each algorithm's defaults.
pub fn builtin(name: &str) -> Option<Spec> {
    // Old name, kept so earlier rosters and replays still load.
    let name = if name == "glutton" { "farmer" } else { name };
    // The hand-made field strategies (slacks at 0: the eat rule itself).
    let field = |label: &str, g: [f32; field::OWN]| Spec { kind: "field".into(), label: label.into(), genome: [&g[..], &[0.0, 0.0]].concat() };
    //                     food prey threat margin virus wall wmarg hide split smax minp
    Some(match name {
        "hunter" => field("hunter", [1.0, 3.0, 4.0, 200.0, 0.5, 2.0, 200.0, 0.0, 1.0, 4.0, 0.06]),
        "farmer" => field("farmer", [1.5, 0.8, 5.0, 350.0, 0.5, 2.0, 200.0, 0.0, 0.0, 1.0, 0.06]),
        "coward" => field("coward", [1.0, 0.3, 10.0, 700.0, 0.4, 2.0, 250.0, 6.0, 0.0, 1.0, 0.06]),
        "field" => Spec { kind: "field".into(), label: "field".into(), genome: defaults("field") },
        // The hunter's weights, plus motion: compare with `hunter`, or with
        // `tracker{lookahead=0;approach=0}`, which plays exactly like it.
        "tracker" => {
            let hunter = builtin("hunter")?.genome;
            let mut g = hunter[..field::OWN].to_vec();
            g.extend_from_slice(&defaults("tracker")[field::OWN..field::OWN + 3]);
            g.extend_from_slice(&hunter[field::OWN..]);
            Spec { kind: "tracker".into(), label: "tracker".into(), genome: g }
        }
        "neural" => Spec { kind: "neural".into(), label: "neural".into(), genome: neural::default_genome() },
        "radar" => Spec { kind: "radar".into(), label: "radar".into(), genome: radar::default_genome() },
        "random" | "pursuit" => Spec { kind: name.into(), label: name.into(), genome: defaults(name) },
        _ => return None,
    })
}

/// Bring a net genome saved with an older shape up to date: new inputs get
/// a zero weight in every hidden unit (appended at the end of its row), new
/// outputs a zero row and bias (appended last, and silent: tanh(0) = 0 never
/// fires). Outputs since removed (the last one, "eject") are dropped. Field
/// and random genome lists drop their removed last gene.
pub fn upgrade_genome(kind: &str, g: Vec<f32>) -> Vec<f32> {
    // Genomes from before the slacks (always last) get them at 0: the same play.
    let slacks = |mut g: Vec<f32>, n: usize| {
        if g.len() + 2 == n {
            g.extend([0.0, 0.0]);
        }
        g
    };
    match kind {
        "neural" => slacks(upgrade_neural(g), neural::N_GENES),
        "radar" => slacks(upgrade_radar(g), radar::N_GENES),
        // Field: "memory" (4) and "forget_secs" (12) were removed, and before
        // that the last gene ("virus_shot", 13). 13 genes is also today's
        // length (11 + the slacks): the old list has forget_secs (default 4)
        // last, where today's has prey_slack (at most 0.5).
        "field" if g.len() == 14 || (g.len() == 13 && g[12] > 0.5) => {
            slacks(g.iter().enumerate().filter(|&(i, _)| i != 4 && i < 12).map(|(_, v)| *v).collect(), field::genes().len())
        }
        "field" => slacks(g, field::genes().len()),
        "tracker" => slacks(g, field::tracker_genes().len()),
        // Pursuit kept only margin and patience (see pursuit::REMOVED).
        "pursuit" => pursuit::upgrade(g),
        // Their last gene was removed (eject_prob).
        "random" => {
            let n = genes(kind).map_or(g.len(), |v| v.len());
            if g.len() == n + 1 { g[..n].to_vec() } else { g }
        }
        _ => g,
    }
}

/// Genes of bots that are gone: genome files that still name them load fine.
pub const REMOVED_GENES: &[&str] = &["virus_shot", "eject_prob", "memory", "forget_secs"];

/// Neural genomes: the current shape is kept. The arrow-gain net before the
/// "split shot" input and the hide and sidestep arrows (144 genes) gets zero
/// weights for them: the same gains, and the same split decisions (now aimed
/// at the prey). Older nets (x/y inputs, 105..141 genes) do not map onto the
/// arrow-gain design and start over from its hand-wired genome.
fn upgrade_neural(g: Vec<f32>) -> Vec<f32> {
    use neural::{B1, B2, N_GENES, N_WEIGHTS, NH, NI, SPLIT, W2};
    const OLD_NI: usize = 16;
    const OLD_NO: usize = 6;
    const OLD: usize = NH * OLD_NI + NH + OLD_NO * NH + OLD_NO;
    match g.len() {
        N_GENES | N_WEIGHTS => g,
        OLD => {
            let mut out = vec![0.0f32; N_GENES];
            for h in 0..NH {
                out[h * NI..h * NI + OLD_NI].copy_from_slice(&g[h * OLD_NI..(h + 1) * OLD_NI]);
            }
            let (ob1, ow2) = (NH * OLD_NI, NH * OLD_NI + NH);
            let ob2 = ow2 + OLD_NO * NH;
            out[B1..B1 + NH].copy_from_slice(&g[ob1..ob1 + NH]);
            // Old outputs: 5 gains, then split.
            for o in 0..OLD_NO {
                let to = if o == OLD_NO - 1 { SPLIT } else { o };
                out[W2 + to * NH..W2 + (to + 1) * NH].copy_from_slice(&g[ow2 + o * NH..ow2 + (o + 1) * NH]);
                out[B2 + to] = g[ob2 + o];
            }
            out
        }
        _ => neural::default_genome(),
    }
}

/// Radar genomes: the current shape is kept. Older shapes, newest first:
/// * before the "split shot" input of the split unit (108 genes): it gets a
///   zero weight (the same split decisions, now aimed at the prey).
/// * with the "eject" unit (114 genes): that unit is dropped.
/// * with the "split shot" global (16 features, 6 head inputs, 122 genes):
///   that input's weights are dropped; the old split unit was only ever used
///   behind the split check, so it is reset to the default.
/// * anything older (the x/y design) does not map onto the direction scorer
///   and starts over.
fn upgrade_radar(g: Vec<f32>) -> Vec<f32> {
    use radar::{HEAD, N_GENES, N_WEIGHTS, NA, NF, NH};
    // Before "split shot" went into the split unit: NA - 1 inputs + bias.
    const NO_SHOT: usize = HEAD + NA;
    const WITH_EJECT: usize = NO_SHOT + NA;
    const OLD_NF: usize = NF + 1;
    const OLD_NA: usize = NA;
    const SHOT: usize = 13; // feature index of "split shot" (after 12 channel features + size)
    match g.len() {
        N_GENES | N_WEIGHTS => g,
        NO_SHOT => {
            let mut out = g[..HEAD + NA - 1].to_vec();
            out.push(0.0);
            out.push(g[NO_SHOT - 1]);
            out
        }
        WITH_EJECT => upgrade_radar(g[..NO_SHOT].to_vec()),
        n if n == NH * OLD_NF + 2 * NH + 2 * (OLD_NA + 1) => {
            let mut out = Vec::with_capacity(N_GENES);
            for h in 0..NH {
                out.extend(g[h * OLD_NF..(h + 1) * OLD_NF].iter().enumerate().filter(|(i, _)| *i != SHOT).map(|(_, w)| *w));
            }
            let b1 = NH * OLD_NF;
            out.extend_from_slice(&g[b1..b1 + 2 * NH]);
            out.extend_from_slice(&radar::default_genome()[HEAD..]);
            debug_assert_eq!(out.len(), N_GENES);
            out
        }
        _ => radar::default_genome(),
    }
}

/// Instantiate a bot. `seed` makes its own randomness reproducible.
pub fn make_agent(spec: &Spec, seed: u64) -> Option<Box<dyn Agent>> {
    Some(match spec.kind.as_str() {
        "field" => Box::new(FieldBot::new(&spec.genome, seed)),
        "tracker" => Box::new(FieldBot::tracker(&spec.genome, seed)),
        "neural" => Box::new(NeuralBot::new(&upgrade_genome("neural", spec.genome.clone()))),
        "radar" => Box::new(RadarBot::new(&upgrade_genome("radar", spec.genome.clone()))),
        "pursuit" => Box::new(pursuit::PursuitBot::new(&upgrade_genome("pursuit", spec.genome.clone()))),
        "random" => Box::new(RandomBot::new(&spec.genome, seed)),
        _ => return None,
    })
}

/// A net bot that adds its hidden activations to `sink` as it plays (see
/// [`units::effects`]). None for kinds without hidden units.
pub fn make_probe(spec: &Spec, sink: units::Sink) -> Option<Box<dyn Agent>> {
    Some(match spec.kind.as_str() {
        "neural" => Box::new(NeuralBot::new(&upgrade_genome("neural", spec.genome.clone())).with_stats(sink)),
        "radar" => Box::new(RadarBot::new(&upgrade_genome("radar", spec.genome.clone())).with_stats(sink)),
        _ => return None,
    })
}

/// Parse a roster. Either a total ("200", default mix) or comma-separated
/// entries `name[{gene=v;...}][@genome-file][:count]` or `N` (N bots in the
/// default mix), e.g.
/// `hunter:40, hunter{prey=6;threat=2}:20, neural@best.genome:30, random:10`.
pub fn parse_roster(spec: &str) -> Result<Vec<Spec>, String> {
    if let Ok(total) = spec.trim().parse::<u32>() {
        return Ok(default_roster(total));
    }
    let mut out = Vec::new();
    for item in split_top(spec) {
        // A bare number inside a list: that many bots in the default mix.
        if let Ok(n) = item.parse::<u32>() {
            out.extend(default_roster(n));
            continue;
        }
        let (body, count) = match item.rsplit_once(':') {
            Some((b, c)) if !c.contains('}') => (b.trim(), c.trim().parse::<u32>().map_err(|_| format!("bad count in '{item}'"))?),
            _ => (item.as_str(), 1),
        };
        out.extend(std::iter::repeat_n(parse_spec(body)?, count as usize));
    }
    Ok(out)
}

/// One entry without count: `name`, `name{a=1;b=2}`, `@file`, `name@file`.
pub fn parse_spec(s: &str) -> Result<Spec, String> {
    let (head, file) = match s.split_once('@') {
        Some((h, f)) => (h.trim(), Some(f.trim())),
        None => (s.trim(), None),
    };
    let (name, overrides) = match head.split_once('{') {
        Some((n, rest)) => (n.trim(), Some(rest.trim_end_matches('}'))),
        None => (head, None),
    };
    let mut spec = match file {
        Some(f) => {
            let text = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
            let mut sp = Spec::from_text(&text)?;
            if !name.is_empty() {
                sp.label = name.to_string();
            }
            sp
        }
        None => preset(name).ok_or_else(|| format!("unknown strategy '{name}' (presets: {})", presets().join(", ")))?,
    };
    if let Some(o) = overrides {
        spec = spec.with_overrides(o)?;
        spec.label = format!("{}{{{}}}", spec.label, o);
    }
    Ok(spec)
}

fn split_top(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut depth) = (Vec::new(), String::new(), 0);
    for c in s.chars() {
        match c {
            '{' => depth += 1,
            '}' => depth -= 1,
            ',' if depth == 0 => {
                if !cur.trim().is_empty() {
                    out.push(cur.trim().to_string());
                }
                cur.clear();
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// The default mix: `total` bots spread evenly over every built-in strategy
/// ([`presets`]); the first `total % n` get one more.
pub fn default_roster(total: u32) -> Vec<Spec> {
    let names = presets();
    let n = names.len() as u32;
    let mut out = Vec::with_capacity(total as usize);
    for (i, name) in names.iter().enumerate() {
        let count = total / n + u32::from((i as u32) < total % n);
        out.extend(std::iter::repeat_n(preset(name).unwrap(), count as usize));
    }
    out
}

#[cfg(test)]
mod upgrade_tests {
    use super::*;

    /// A radar genome saved with the old "split shot" global keeps its
    /// direction scorer.
    #[test]
    fn old_radar_genome_drops_split_shot() {
        use radar::{HEAD, NF, NH};
        // 6 rows of 16 features (the 14th was "split shot"), b1, w2, two heads of 6 inputs + bias.
        let old: Vec<f32> = (0..122).map(|i| i as f32 + 1.0).collect();
        let up = upgrade_genome("radar", old.clone());
        assert_eq!(up.len(), radar::N_GENES);
        for h in 0..NH {
            let row: Vec<f32> = old[h * 16..(h + 1) * 16].iter().enumerate().filter(|(i, _)| *i != 13).map(|(_, v)| *v).collect();
            assert_eq!(&up[h * NF..(h + 1) * NF], &row[..]);
        }
        assert_eq!(&up[NH * NF..HEAD], &old[96..108]);
        assert_eq!(&up[HEAD..], &radar::default_genome()[HEAD..]);
    }

    /// Radar genomes from before "split shot" went into the split unit (108
    /// genes, or 114 with the eject unit) keep every weight; the new one is 0.
    #[test]
    fn old_radar_genome_gets_split_shot() {
        use radar::{HEAD, NA};
        for n in [108, 114] {
            let old: Vec<f32> = (0..n).map(|i| i as f32 + 1.0).collect();
            let up = upgrade_genome("radar", old.clone());
            assert_eq!(up.len(), radar::N_GENES);
            assert_eq!(&up[..HEAD + NA - 1], &old[..HEAD + NA - 1]);
            assert_eq!(up[HEAD + NA - 1], 0.0, "split shot > split");
            assert_eq!(up[HEAD + NA], old[107], "split bias");
        }
    }

    /// A neural genome from before "split shot", hide and sidestep keeps every
    /// weight; the new ones are 0.
    #[test]
    fn old_neural_genome_keeps_its_weights() {
        use neural::{B2, NH, NI, SPLIT, W2};
        let old: Vec<f32> = (0..144).map(|i| i as f32 + 1.0).collect();
        let up = upgrade_genome("neural", old.clone());
        assert_eq!(up.len(), neural::N_GENES);
        assert_eq!(&up[..16], &old[..16]);
        assert_eq!(up[16], 0.0, "split shot > h1");
        assert_eq!(&up[NI..NI + 16], &old[16..32]);
        assert_eq!(&up[W2..W2 + NH], &old[102..108], "food gain row");
        assert_eq!(&up[W2 + SPLIT * NH..W2 + (SPLIT + 1) * NH], &old[132..138], "split row");
        assert!(up[W2 + 5 * NH..W2 + 7 * NH].iter().all(|&w| w == 0.0), "hide and sidestep rows");
        assert_eq!(up[B2 + SPLIT], old[143]);
        assert_eq!(&up[B2..B2 + 5], &old[138..143]);
        assert_eq!(up[B2 + 5], 0.0);
    }

    /// Neural genomes of the older x/y design start over from the hand-wired net.
    #[test]
    fn old_neural_genomes_start_over() {
        for n in [105, 112, 141] {
            assert_eq!(upgrade_genome("neural", vec![0.5; n]), neural::default_genome());
        }
        let g: Vec<f32> = (0..neural::N_GENES).map(|i| i as f32).collect();
        assert_eq!(upgrade_genome("neural", g.clone()), g);
    }

    /// Genome files naming a removed gene still load.
    #[test]
    fn removed_genes_are_ignored() {
        let s = Spec::from_text("kind = field\nlabel = x\nfood = 2\nvirus_shot = 1\n").unwrap();
        assert_eq!(s.genome.len(), field::genes().len());
        assert_eq!(s.genome[0], 2.0);
        assert!(Spec::from_text("kind = random\neject_prob = 0.2\n").is_ok());
        let list = |kind: &str, n: usize| Spec::from_text(&format!("kind = {kind}\ngenes = {}\n", vec!["0.5"; n].join(" ")));
        assert_eq!(list("field", 14).unwrap().genome.len(), 13);
        // 13 genes: today's list (prey_slack <= 0.5 last) or the one with
        // memory and forget_secs (default 4 last).
        assert_eq!(list("field", 13).unwrap().genome, vec![0.5; 13]);
        let old = Spec::from_text("kind = field\ngenes = 0 1 2 3 4 5 6 7 8 9 10 11 12\n").unwrap();
        assert_eq!(old.genome, vec![0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 0.0, 0.0]);
        assert_eq!(list("random", 4).unwrap().genome.len(), 3);
    }

    /// Pursuit genomes from before it kept only margin and patience still load.
    #[test]
    fn old_pursuit_genomes_load() {
        let list: Vec<f32> = (0..15).map(|i| i as f32 * 0.01).collect();
        let s = Spec::from_text(&format!("kind = pursuit\ngenes = {}\n", list.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "))).unwrap();
        assert_eq!(s.genome, vec![0.0, 0.03]);
        let s = Spec::from_text("kind = pursuit\nmargin = 0.5\ndanger = 80\npatience = 0.2\ngreedy = 0\nprey_slack = 0.3\n").unwrap();
        assert_eq!(s.genome, vec![0.5, 0.2]);
        assert_eq!(preset("pursuit").unwrap().genome, vec![0.0, 0.06]);
    }

    /// Genomes from before the slack genes get both at 0 (the eat rule
    /// itself), everything else unchanged.
    #[test]
    fn slacks_join_at_zero() {
        let cases = [
            ("field", field::OWN, field::genes().len()),
            ("tracker", field::OWN + 3, field::tracker_genes().len()),
            ("neural", neural::N_WEIGHTS, neural::N_GENES),
            ("radar", radar::N_WEIGHTS, radar::N_GENES),
        ];
        for (kind, old, now) in cases {
            let g: Vec<f32> = (0..old).map(|i| (i % 7) as f32 * 0.1 + 0.05).collect();
            let up = upgrade_genome(kind, g.clone());
            assert_eq!(up.len(), now, "{kind}");
            assert_eq!(&up[..old], &g[..], "{kind}");
            assert_eq!(&up[old..], &[0.0, 0.0], "{kind}");
            assert_eq!(genes(kind).unwrap().len(), now);
            let names: Vec<String> = genes(kind).unwrap()[old..].iter().map(|g| g.name.clone()).collect();
            assert_eq!(names, ["threat_slack", "prey_slack"], "{kind}");
        }
        // Pursuit has fixed margins instead of the slack genes.
        for p in presets() {
            let s = preset(&p).unwrap();
            if s.kind != "random" && s.kind != "pursuit" && !is_tuned(&p) {
                assert_eq!(s.genome.len(), genes(&s.kind).unwrap().len(), "{p}");
                assert_eq!(&s.genome[s.genome.len() - 2..], &[0.0, 0.0], "{p}");
            }
        }
    }
}
