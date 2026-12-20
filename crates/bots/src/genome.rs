//! Genomes: every bot kind is fully described by a flat list of named f32
//! genes with sensible ranges. That makes variants trivial ("hunter with
//! prey=5"), lets replays store exactly which parameters each bot ran with,
//! and is what the genetic search mutates.

use std::fmt::Write;

#[derive(Clone, Debug)]
pub struct Gene {
    pub name: String,
    pub default: f32,
    pub min: f32,
    pub max: f32,
}

impl Gene {
    pub fn new(name: &str, default: f32, min: f32, max: f32) -> Self {
        Gene { name: name.to_string(), default, min, max }
    }
}

/// A concrete bot: which algorithm, what it is called in reports, its genes.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub kind: String,
    pub label: String,
    pub genome: Vec<f32>,
}

impl Spec {
    /// Apply "name=value" overrides; unknown names are an error.
    pub fn with_overrides(mut self, overrides: &str) -> Result<Spec, String> {
        let genes = crate::genes(&self.kind).ok_or("unknown kind")?;
        for kv in overrides.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or_else(|| format!("expected gene=value, got '{kv}'"))?;
            let i = genes
                .iter()
                .position(|g| g.name == k.trim())
                .ok_or_else(|| format!("'{}' has no gene '{}' (genes: {})", self.kind, k.trim(), names(&genes)))?;
            self.genome[i] = v.trim().parse().map_err(|_| format!("bad number '{v}'"))?;
        }
        Ok(self)
    }

    /// Human-readable genome file (`key = value` lines; `genes = ...` for long genomes).
    pub fn to_text(&self) -> String {
        let genes = crate::genes(&self.kind).unwrap_or_default();
        let mut s = format!("# Agarium genome\nkind = {}\nlabel = {}\n", self.kind, self.label);
        if genes.len() <= 24 {
            for (g, v) in genes.iter().zip(&self.genome) {
                let _ = writeln!(s, "{} = {}", g.name, v);
            }
        } else {
            s.push_str("genes =");
            for v in &self.genome {
                let _ = write!(s, " {v}");
            }
            s.push('\n');
        }
        s
    }

    pub fn from_text(text: &str) -> Result<Spec, String> {
        let mut kind = None;
        let mut label = None;
        let mut pairs = Vec::new();
        let mut list = None;
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let (k, v) = line.split_once('=').ok_or_else(|| format!("bad line '{line}'"))?;
            let (k, v) = (k.trim(), v.trim());
            match k {
                "kind" => kind = Some(v.to_string()),
                "label" => label = Some(v.to_string()),
                "genes" => {
                    list = Some(v.split_whitespace().map(|x| x.parse::<f32>().map_err(|_| format!("bad number '{x}'"))).collect::<Result<Vec<_>, _>>()?)
                }
                _ if crate::REMOVED_GENES.contains(&k) => {}
                _ => pairs.push(format!("{k}={v}")),
            }
        }
        let kind = kind.ok_or("genome file has no 'kind'")?;
        let mut spec = crate::builtin(&kind).ok_or_else(|| format!("unknown kind '{kind}'"))?;
        spec.kind = kind.clone();
        if let Some(l) = list {
            let l = crate::upgrade_genome(&kind, l);
            if l.len() != spec.genome.len() {
                return Err(format!("'{kind}' needs {} genes, file has {}", spec.genome.len(), l.len()));
            }
            spec.genome = l;
        }
        // Genes since fixed or removed from Pursuit: older files still load.
        if kind == "pursuit" {
            pairs.retain(|p| !crate::pursuit::REMOVED.contains(&p.split_once('=').map_or("", |(k, _)| k)));
        }
        spec = spec.with_overrides(&pairs.join(","))?;
        spec.label = label.unwrap_or(kind);
        Ok(spec)
    }
}

fn names(g: &[Gene]) -> String {
    g.iter().map(|g| g.name.as_str()).collect::<Vec<_>>().join(", ")
}

/// The two margins every perceiving bot has, last in its gene list. Both 0 =
/// exactly the eat rule. A cell counts as a threat from
/// `eat_ratio * (1 - threat_slack)` times my cell's mass (it may grow, or I
/// shrink, before it reaches me), and as prey only up to
/// `1 / (eat_ratio * (1 + prey_slack))` of my biggest cell (it may grow, and
/// it must be eaten whole).
pub fn slack_genes() -> [Gene; 2] {
    [Gene::new("threat_slack", 0.0, 0.0, 0.3), Gene::new("prey_slack", 0.0, 0.0, 0.5)]
}

#[inline]
pub fn gene(genome: &[f32], i: usize) -> f32 {
    genome.get(i).copied().unwrap_or(0.0)
}
