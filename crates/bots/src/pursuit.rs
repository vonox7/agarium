//! The pursuit bot: "who gets there first".
//!
//! Every cell's speed is a known function of its radius, so from positions
//! alone a bot can tell, for any point, whether it gets there before a
//! threat does (the points it wins form an Apollonius circle around the
//! slower one). The worst case is assumed: every threat comes straight for
//! the point, and one that can split reaches its split distance at once.
//!
//! Each think it tries points along 16 headings at 2 travel times (and
//! viruses, when popping on them is safe), keeps the ones it reaches with a
//! time lead over every threat (checked along the way, not only at the end),
//! and takes the one with the most food per second of travel. With no safe point it
//! goes where its lead is largest. No steering vectors, no velocities.

use crate::genome::{Gene, gene};
use crate::scan::{Cell, Scan, speed};
use sim::{Action, Agent, Observation, V2};
use std::fmt::Write;

pub fn genes() -> Vec<Gene> {
    vec![
        // Seconds of lead over every threat a point needs to count as safe.
        Gene::new("margin", 0.0, 0.0, 3.0),
        // Seconds added to every travel time (prefers bigger, farther meals when larger).
        Gene::new("patience", 0.06, 0.005, 3.0),
    ]
}

// Fixed settings. Each was a gene; a one-at-a-time sweep (es_sweep, 120
// games per point) found every value within the ranges noted below plays
// the same within noise, so they are no longer trained.
/// Score lost per second of missing lead (40..200 all alike; 0 is far worse).
const DANGER: f32 = 65.0;
/// Seconds of travel of the farthest heading points (0.3..1.2 alike).
const HORIZON: f32 = 0.8;
/// Score per second of lead above the margin, keeps a distance (0..8 alike).
const COMFORT: f32 = 3.0;
/// Split onto prey only with at most this many cells (1..16 within ~7%).
const SPLIT_MAX_CELLS: f32 = 4.0;
/// Smallest split target, as a share of my biggest cell (0.18..0.45 alike).
const SPLIT_MIN_PREY: f32 = 0.3;
/// Weight of a virus's mass when it is safe to pop on it (0.8..4 alike; 0 is far worse).
const VIRUS_FOOD: f32 = 1.0;
/// Popping is safe when nothing in view could eat this share of my mass (2..10 alike).
const VIRUS_PIECE: f32 = 10.0;
/// Margins of the threat and prey rules (see [`crate::genome::slack_genes`]; flat over their ranges).
const THREAT_SLACK: f32 = 0.13;
const PREY_SLACK: f32 = 0.3;
// Removed outright, as their best value (0) switched them off: chasing
// other players' cells ("prey"), a bonus for keeping the heading
// ("commit"), counting only the best food per direction ("greedy"); and
// the switch for splitting onto prey ("split_kill", best on).
/// Genes of earlier Pursuit genomes that are now fixed or gone.
pub const REMOVED: &[&str] = &[
    "danger", "prey", "horizon", "comfort", "split_kill", "split_max_cells", "virus_food", "virus_piece", "commit", "greedy", "split_min_prey", "threat_slack", "prey_slack",
];
/// Old genome lists (15 genes): margin and patience were genes 0 and 3.
pub fn upgrade(g: Vec<f32>) -> Vec<f32> {
    if g.len() == 15 { vec![g[0], g[3]] } else { g }
}

const HEADINGS: usize = 16;
/// Threats raced against (the nearest ones, by how soon they could reach me).
const MAX_THREATS: usize = 8;
/// cos^4 of 0, 22.5, 45 and 67.5 degrees: how much food pulls headings beside its own.
const KERNEL: [f32; 4] = [1.0, 0.728_6, 0.25, 0.021_4];

/// Heading (of 16) nearest to direction `d`, by comparisons (no atan2).
fn sector16(dirs: &[V2; HEADINGS], d: V2) -> usize {
    const T: f32 = 0.198_912_37; // tan(11.25°)
    let k = 2 * crate::senses::sector_of(d);
    let c = dirs[k];
    let (along, cross) = (c.dot(d), c.x * d.y - c.y * d.x);
    if cross.abs() <= T * along {
        k
    } else if cross > 0.0 {
        k + 1
    } else {
        (k + HEADINGS - 1) % HEADINGS
    }
}

pub struct PursuitBot {
    g: Vec<f32>,
    dirs: [V2; HEADINGS],
    scan: Scan,
    /// Last heading (index), to break near-ties the same way as before.
    last: usize,
    note: Option<(V2, f32, f32, &'static str, [f32; HEADINGS])>,
    /// Food per heading of the last food read.
    bins: Option<[f32; HEADINGS]>,
    /// Buffer for the threats of a think.
    threats: Vec<Cell>,
}

impl PursuitBot {
    pub fn new(genome: &[f32]) -> Self {
        let mut dirs = [V2::ZERO; HEADINGS];
        for (k, d) in dirs.iter_mut().enumerate() {
            let (s, c) = libm::sincosf(std::f32::consts::TAU * k as f32 / HEADINGS as f32);
            *d = V2::new(c, s);
        }
        let scan = Scan::default();
        PursuitBot { g: genome.to_vec(), dirs, scan, last: 0, note: None, bins: None, threats: Vec::new() }
    }

    /// The race along the straight path from my center to `to` (2 points
    /// on the way), against every threat: (smallest lead in seconds, risk,
    /// share at risk). Risk: the worst missing lead (below `margin`, at most
    /// 5 s) times the share of my mass that threat can eat; share at risk:
    /// the largest such share. Viruses I can hide under shelter me from
    /// threats too big for them.
    fn race(&self, o: &Observation, to: V2, threats: &[Cell], can_hide: bool, margin: f32) -> (f32, f32, f32) {
        let s = &self.scan;
        let c = s.center;
        let (mut lead, mut risk, mut at_risk) = (f32::INFINITY, 0.0f32, 0.0f32);
        if threats.is_empty() {
            return (lead, risk, at_risk);
        }
        let big_virus = o.cfg().virus_eat_ratio * o.cfg().virus_mass;
        let n = threats.len().min(MAX_THREATS);
        let mut ls = [f32::INFINITY; MAX_THREATS];
        let shelter = can_hide && threats[..n].iter().any(|t| t.mass >= big_virus);
        for k in [0.5, 1.0] {
            let p = c + (to - c) * k;
            let hidden = shelter && s.viruses.iter().any(|v| (v.0 - p).len2() < v.1 * v.1);
            let mine = (p - c).len() / s.speed;
            for (t, l) in threats[..n].iter().zip(&mut ls) {
                if hidden && t.mass >= big_virus {
                    continue;
                }
                // Not clamped at 0: inside its reach, how deep counts too (so
                // running out of it always improves the lead).
                let theirs = ((p - t.pos).len() - t.reach) / t.speed;
                *l = l.min(theirs - mine);
            }
        }
        for (t, &l) in threats[..n].iter().zip(&ls) {
            lead = lead.min(l);
            if l < margin {
                risk = risk.max(t.share * (margin - l).min(5.0));
                at_risk = at_risk.max(t.share);
            }
        }
        (lead, risk, at_risk)
    }
}

impl Agent for PursuitBot {
    fn think(&mut self, o: &Observation) -> Action {
        if !self.scan.read(o, THREAT_SLACK, PREY_SLACK) {
            return Action::toward(o.my_center());
        }
        let g = &self.g;
        let (margin, patience) = (gene(g, 0), gene(g, 1));
        let (danger, horizon, comfort) = (DANGER, HORIZON, COMFORT);
        let s = &self.scan;
        let cfg = o.cfg();
        let c = s.center;
        let (_, br, bm) = s.big;
        let mut threats = std::mem::take(&mut self.threats);
        threats.clear();
        threats.extend(s.cells.iter().filter(|t| t.threat && t.share >= 0.02).copied());
        let can_hide = s.small * cfg.virus_eat_ratio < cfg.virus_mass;
        let feast = s.virus_feast(o, VIRUS_PIECE);
        let pops = s.pops_on(o, cfg.virus_mass) && !feast;

        // Split onto prey when the landing spot is safe for the half.
        if (s.mine.len() as f32) <= SPLIT_MAX_CELLS && !threats.iter().any(|t| (t.pos - c).len() < t.reach + br * 2.0) {
            if let Some(p) = s.split_target(o, SPLIT_MIN_PREY) {
                let half_r = br * std::f32::consts::FRAC_1_SQRT_2;
                // Anyone who could eat the half must be too far from where it lands.
                let safe = s.cells.iter().filter(|t| t.mass >= cfg.eat_ratio * bm * 0.5 && t.owner != p.owner).all(|t| {
                    let theirs = ((p.pos - t.pos).len() - t.radius - half_r).max(0.0) / speed(o, t.radius);
                    theirs > margin + 0.4
                });
                if safe {
                    self.note = Some((p.pos, 0.0, 0.0, "split", [0.0; HEADINGS]));
                    self.threats = threats;
                    return Action::toward(p.pos).with_split(true);
                }
            }
        }

        // Food per heading: every lump pulls the headings near its direction
        // (cos^4) by the mass it gives per second of getting there and eating
        // it (a lump is spread out: big ones take long to eat).
        // Binned into 16 sectors first, then spread by the kernel (cheaper
        // than every lump against every heading).
        // Every 2nd think (when the food is read) binned anew, else the last
        // bins (a few dozen units of movement barely change them).
        let fresh = s.fresh || self.bins.is_none();
        let mut bins = if fresh { [0.0f32; HEADINGS] } else { self.bins.unwrap_or([0.0; HEADINGS]) };
        let pm = cfg.pellet_mass;
        let dirs = &self.dirs;
        let mut add = |p: V2, mass: f32, eat: f32| {
            let d = p - c;
            let v = mass / ((d.len() - br).max(0.0) / s.speed + eat + patience);
            let k = sector16(dirs, d);
            bins[k] += v;
        };
        if fresh {
            for &(p, n) in &s.lumps {
                add(p, n * pm, s.eat_secs(n));
            }
            for &(p, m) in &s.ejected {
                if bm >= cfg.eat_ratio * m {
                    add(p, m, 0.0);
                }
            }
        }
        let bins_now = bins;
        let mut food = [0.0f32; HEADINGS];
        for (h, f) in food.iter_mut().enumerate() {
            for (j, k) in KERNEL.iter().enumerate() {
                *f += k * if j == 0 { bins[h] } else { bins[(h + j) % HEADINGS] + bins[(h + HEADINGS - j) % HEADINGS] };
            }
        }
        // Threats that cannot matter within the farthest travel time are left out.
        let far = horizon + margin + 3.0;
        // So are threats to only a sliver of me (a few small pieces after a
        // pop). The nearest few (by the gap to their reach) are raced against.
        for t in &mut threats {
            t.gap = (t.pos - c).len() - t.reach;
        }
        if threats.len() > MAX_THREATS {
            threats.select_nth_unstable_by(MAX_THREATS, |a, b| a.gap.total_cmp(&b.gap));
            threats.truncate(MAX_THREATS);
        }
        for t in &mut threats {
            t.speed = speed(o, t.radius);
        }
        threats.retain(|t| t.gap / t.speed < far + horizon * s.speed / t.speed);
        let reach_max = s.speed * horizon + br * 2.0;
        let near_viruses: Vec<(V2, f32, f32)> =
            if pops { s.viruses.iter().filter(|v| (v.0 - c).len() < reach_max + v.1).copied().collect() } else { Vec::new() };
        let mut best: (f32, V2, f32, f32) = (f32::MIN, c, 0.0, 0.0);
        let mut best_h = self.last;
        let mut target = "food";
        let mut judge = |to: V2, value: f32, h: Option<usize>, kind| {
            let to = s.clamp(to, br);
            let t = (to - c).len() / s.speed;
            // The race only lowers a score: skip it when even a safe spot
            // could not beat the best so far.
            let gain = if h.is_some() { value } else { value / (t + patience) };
            if gain + comfort * 2.0 <= best.0 {
                return;
            }
            let (lead, mut risk, mut at_risk) = self.race(o, to, &threats, can_hide, margin);
            if pops {
                // A virus on the way: as bad as a threat to all of me that is already there.
                for v in &near_viruses {
                    for k in 1..=3 {
                        let p = c + (to - c) * (k as f32 / 3.0);
                        if (p - v.0).len() < v.1 + br * 0.9 {
                            risk = risk.max(margin + 1.0);
                            at_risk = 1.0;
                        }
                    }
                }
            }
            // A cornered spot: walls cost lead too (no room to run on).
            let wall = s.wall_dist(to) - br;
            if wall < br * 2.0 && lead < margin + 1.0 {
                risk += 1.0 - wall.max(0.0) / (br * 2.0);
            }
            // Safety first: food counts only for the share of me that is safe.
            let score = gain * (1.0 - 0.9 * at_risk) - danger * risk + if risk == 0.0 { comfort * (lead - margin).min(2.0) } else { 0.0 };
            if score > best.0 {
                best = (score, to, lead, value);
                target = kind;
                if let Some(h) = h {
                    best_h = h;
                }
            }
        };
        // Start at the richest heading to prune races without sorting.
        let richest = (0..HEADINGS).max_by(|&a, &b| food[a].total_cmp(&food[b])).unwrap();
        for h in (0..HEADINGS).map(|i| (richest + i) % HEADINGS) {
            for k in [1.0, 0.4] {
                judge(c + self.dirs[h] * (s.speed * horizon * k + br * 0.5), food[h], Some(h), "food");
            }
        }
        if feast {
            for v in &s.viruses {
                judge(v.0, VIRUS_FOOD * v.2, None, "virus");
            }
        }
        self.last = best_h;
        self.bins = Some(bins_now);
        self.threats = threats;
        let (_, to, lead, value) = best;
        self.note = Some((to, lead, value, target, food));
        // Aim past the point so the cells keep full speed.
        let d = (to - c).norm_or(self.dirs[best_h]);
        Action::toward(c + d * ((to - c).len().max(br + 200.0)))
    }

    fn inspect(&self) -> Option<String> {
        let (to, lead, value, target, food) = self.note?;
        let split = target == "split";
        let dir = (to - self.scan.center).norm_or(self.dirs[self.last]);
        let mut j = String::new();
        let _ = write!(j, "{{\"type\":\"pursuit\",\"dir\":[{:.4},{:.4}],\"lead\":{:.3},\"value\":{:.2},\"split\":{split},\"target\":\"{target}\",\"food\":{food:?}}}", dir.x, dir.y, lead.min(99.0), value);
        Some(j)
    }
}
