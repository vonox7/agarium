//! AI strategies.
//!
//! * A **kind** is an algorithm (`field`, `neural`, `radar`, `random`) with
//!   a list of named genes.
//! * A **spec** is a kind + label + concrete genome. Presets such as
//!   `hunter`, `farmer` or `coward` are just field-bot genomes.
//!
//! To add a new algorithm: implement [`sim::Agent`], give it a gene list, and
//! register it in [`genes`], [`preset`] and [`make_agent`].

mod field;
mod random;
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

pub const KINDS: &[&str] = &["field", "neural", "radar", "random"];
/// Built-in strategies usable by name in rosters (see also [`presets`]).
pub const PRESETS: &[&str] = &["hunter", "farmer", "coward", "neural", "radar", "random"];
/// Suffix of a tuned built-in's hand-made original: `radar-base`.
pub const BASE_SUFFIX: &str = "-base";

/// Default roster shares for "N bots".
pub const DEFAULT_MIX: &[(&str, u32)] =
    &[("hunter", 27), ("farmer", 24), ("coward", 18), ("neural", 13), ("radar", 13), ("random", 5)];

/// Every built-in strategy name: [`PRESETS`], plus `<name>-base` for each
/// built-in that has a tuned genome (presets/ folder). The tuned genome runs
/// under the plain name, the hand-made original keeps playing as `-base`, so
/// both are in the default mix, like hunter, farmer and coward.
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

/// The default mix with each tuned built-in's share split between it and its
/// hand-made original (`-base`).
pub fn default_mix() -> Vec<(String, u32)> {
    let mut out = Vec::new();
    for &(name, share) in DEFAULT_MIX {
        if is_tuned(name) {
            out.push((name.to_string(), share - share / 2));
            out.push((format!("{name}{BASE_SUFFIX}"), share / 2));
        } else {
            out.push((name.to_string(), share));
        }
    }
    out
}

pub fn genes(kind: &str) -> Option<Vec<Gene>> {
    Some(match kind {
        "field" => field::genes(),
        "neural" => neural::genes(),
        "radar" => radar::genes(),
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
    let field = |label: &str, g: [f32; 11]| Spec { kind: "field".into(), label: label.into(), genome: g.to_vec() };
    //                     food prey threat margin virus wall wmarg hide split smax minp
    Some(match name {
        "hunter" => field("hunter", [1.0, 3.0, 4.0, 200.0, 0.5, 2.0, 200.0, 0.0, 1.0, 4.0, 0.06]),
        "farmer" => field("farmer", [1.5, 0.8, 5.0, 350.0, 0.5, 2.0, 200.0, 0.0, 0.0, 1.0, 0.06]),
        "coward" => field("coward", [1.0, 0.3, 10.0, 700.0, 0.4, 2.0, 250.0, 6.0, 0.0, 1.0, 0.06]),
        "field" => Spec { kind: "field".into(), label: "field".into(), genome: defaults("field") },
        "neural" => Spec { kind: "neural".into(), label: "neural".into(), genome: neural::default_genome() },
        "radar" => Spec { kind: "radar".into(), label: "radar".into(), genome: radar::default_genome() },
        "random" => Spec { kind: name.into(), label: name.into(), genome: defaults(name) },
        _ => return None,
    })
}

/// Bring a net genome saved with an older shape up to date: new inputs get
/// a zero weight in every hidden unit (appended at the end of its row), new
/// outputs a zero row and bias (appended last, and silent: tanh(0) = 0 never
/// fires). Outputs since removed (the last one, "eject") are dropped. Field
/// and random genome lists drop their removed last gene.
pub fn upgrade_genome(kind: &str, g: Vec<f32>) -> Vec<f32> {
    let (ni, nh, no) = match kind {
        "neural" => (neural::NI, neural::NH, neural::NO),
        "radar" => return upgrade_radar(g),
        // Field: "memory" (4) and "forget_secs" (12) were removed, and before
        // that the last gene ("virus_shot", 13).
        "field" if g.len() == 13 || g.len() == 14 => {
            return g.iter().enumerate().filter(|&(i, _)| i != 4 && i < 12).map(|(_, v)| *v).collect();
        }
        // Their last gene was removed (eject_prob).
        "random" => {
            let n = genes(kind).map_or(g.len(), |v| v.len());
            return if g.len() == n + 1 { g[..n].to_vec() } else { g };
        }
        _ => return g,
    };
    let full = nh * ni + nh + no * nh + no;
    if g.len() == full {
        return g;
    }
    // Which (inputs, outputs) shape was this saved with? len = nh * (inputs +
    // 1 + outputs) + outputs, so len % nh tells the output count (1..=nh).
    let shape = (1..=nh).find_map(|old_no| {
        let rest = nh + old_no * nh + old_no;
        (g.len() >= rest && (g.len() - rest).is_multiple_of(nh) && (g.len() - rest) / nh <= ni).then(|| ((g.len() - rest) / nh, old_no))
    });
    let Some((old_ni, old_no)) = shape else { return g };
    let keep = old_no.min(no);
    let mut out = Vec::with_capacity(full);
    for h in 0..nh {
        out.extend_from_slice(&g[h * old_ni..(h + 1) * old_ni]);
        out.resize(out.len() + (ni - old_ni), 0.0);
    }
    let b1 = nh * old_ni;
    out.extend_from_slice(&g[b1..b1 + nh]);
    let w2 = b1 + nh;
    out.extend_from_slice(&g[w2..w2 + keep * nh]);
    out.resize(out.len() + (no - keep) * nh, 0.0);
    let b2 = w2 + old_no * nh;
    out.extend_from_slice(&g[b2..b2 + keep]);
    out.resize(full, 0.0);
    out
}

/// Genes of bots that are gone: genome files that still name them load fine.
pub const REMOVED_GENES: &[&str] = &["virus_shot", "eject_prob", "memory", "forget_secs"];

/// Radar genomes: the current shape is kept. Older shapes, newest first:
/// * with the "eject" unit (114 genes): that unit is dropped.
/// * with the "split shot" global (16 features, 6 head inputs, 122 genes):
///   that input's weights are dropped; the old split unit was only ever used
///   behind the split check, so it is reset to the default (off).
/// * anything older (the x/y design) does not map onto the direction scorer
///   and starts over.
fn upgrade_radar(g: Vec<f32>) -> Vec<f32> {
    use radar::{HEAD, N_GENES, NA, NF, NH};
    const WITH_EJECT: usize = N_GENES + NA + 1;
    const OLD_NF: usize = NF + 1;
    const OLD_NA: usize = NA + 1;
    const SHOT: usize = 13; // feature index of "split shot" (after 12 channel features + size)
    match g.len() {
        N_GENES => g,
        WITH_EJECT => g[..N_GENES].to_vec(),
        n if n == NH * OLD_NF + 2 * NH + 2 * (OLD_NA + 1) => {
            let mut out = Vec::with_capacity(N_GENES);
            for h in 0..NH {
                out.extend(g[h * OLD_NF..(h + 1) * OLD_NF].iter().enumerate().filter(|(i, _)| *i != SHOT).map(|(_, w)| *w));
            }
            let b1 = NH * OLD_NF;
            out.extend_from_slice(&g[b1..b1 + 2 * NH]);
            out.extend_from_slice(&radar::default_genome()[HEAD..HEAD + NA + 1]);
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
        "neural" => Box::new(NeuralBot::new(&upgrade_genome("neural", spec.genome.clone()))),
        "radar" => Box::new(RadarBot::new(&upgrade_genome("radar", spec.genome.clone()))),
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

pub fn default_roster(total: u32) -> Vec<Spec> {
    let mix = default_mix();
    let sum: u32 = mix.iter().map(|m| m.1).sum();
    let mut out: Vec<Spec> = Vec::with_capacity(total as usize);
    for (i, (name, share)) in mix.iter().enumerate() {
        let n = if i + 1 == mix.len() { total - out.len() as u32 } else { total * share / sum };
        out.extend(std::iter::repeat_n(preset(name).unwrap(), n as usize));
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
        use radar::{HEAD, NA, NF, NH};
        let new: Vec<f32> = (0..HEAD + 2 * (NA + 1)).map(|i| i as f32 + 1.0).collect();
        // Build the old shape by inserting a -1 for "split shot" everywhere.
        let mut old = Vec::new();
        for h in 0..NH {
            let row = &new[h * NF..(h + 1) * NF];
            old.extend_from_slice(&row[..13]);
            old.push(-1.0);
            old.extend_from_slice(&row[13..]);
        }
        old.extend_from_slice(&new[NH * NF..HEAD]);
        for k in 0..2 {
            let u = &new[HEAD + k * (NA + 1)..HEAD + (k + 1) * (NA + 1)];
            old.push(u[0]);
            old.push(-1.0);
            old.extend_from_slice(&u[1..]);
        }
        assert_eq!(old.len(), 122);
        let up = upgrade_genome("radar", old);
        let d = radar::default_genome();
        assert_eq!(up.len(), radar::N_GENES);
        assert_eq!(&up[..HEAD], &new[..HEAD]);
        assert_eq!(&up[HEAD..], &d[HEAD..]);
    }

    /// A radar genome with the eject unit keeps everything else.
    #[test]
    fn old_radar_genome_drops_eject() {
        let old: Vec<f32> = (0..radar::N_GENES + radar::NA + 1).map(|i| i as f32).collect();
        assert_eq!(old.len(), 114);
        assert_eq!(upgrade_genome("radar", old.clone()), old[..radar::N_GENES].to_vec());
    }

    /// A neural genome with the eject output keeps every other weight.
    #[test]
    fn old_neural_genome_drops_eject() {
        use neural::{NH, NI, NO};
        let old: Vec<f32> = (0..NH * NI + NH + (NO + 1) * NH + NO + 1).map(|i| i as f32).collect();
        assert_eq!(old.len(), 112);
        let up = upgrade_genome("neural", old.clone());
        let w2 = NH * NI + NH;
        let b2 = w2 + (NO + 1) * NH;
        assert_eq!(up.len(), neural::N_GENES);
        assert_eq!(&up[..w2 + NO * NH], &old[..w2 + NO * NH]);
        assert_eq!(&up[w2 + NO * NH..], &old[b2..b2 + NO]);
    }

    /// Genome files naming a removed gene still load.
    #[test]
    fn removed_genes_are_ignored() {
        let s = Spec::from_text("kind = field\nlabel = x\nfood = 2\nvirus_shot = 1\n").unwrap();
        assert_eq!(s.genome.len(), field::genes().len());
        assert_eq!(s.genome[0], 2.0);
        assert!(Spec::from_text("kind = random\neject_prob = 0.2\n").is_ok());
        let list = |kind: &str, n: usize| Spec::from_text(&format!("kind = {kind}\ngenes = {}\n", vec!["0.5"; n].join(" ")));
        assert_eq!(list("field", 14).unwrap().genome.len(), 11);
        assert_eq!(list("field", 13).unwrap().genome.len(), 11);
        let old = Spec::from_text("kind = field\ngenes = 0 1 2 3 4 5 6 7 8 9 10 11 12\n").unwrap();
        assert_eq!(old.genome, vec![0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        assert_eq!(list("random", 4).unwrap().genome.len(), 3);
    }
}
