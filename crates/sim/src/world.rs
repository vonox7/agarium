use crate::config::{Config, mass_to_radius};
use crate::grid::{BodyGrid, Pellet, PelletGrid};
use crate::math::V2;
use crate::rng::Rng;

pub const NO_OWNER: u32 = u32::MAX;
pub const PELLET_COLORS: u32 = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A piece of a player.
    Cell,
    /// Mass shot out by a player (`owner` = who ejected it).
    Ejected,
    /// Spiky hazard: pops cells bigger than it, hides cells smaller than it.
    Virus,
}

#[derive(Clone, Debug)]
pub struct Body {
    pub kind: Kind,
    pub owner: u32,
    pub pos: V2,
    /// Position at the start of the tick, for render interpolation.
    pub prev: V2,
    /// Impulse velocity (split / eject / virus shot); decays every tick.
    pub vel: V2,
    pub mass: f32,
    pub radius: f32,
    /// Tick from which this cell may merge with its siblings.
    pub merge_tick: u32,
    /// Tick of the last split that created or shrank this body.
    pub split_tick: u32,
    pub feeds: u32,
    pub alive: bool,
    /// Last movement speed: (bits of the radius it was computed for, speed).
    /// Saves a `powf` per cell and tick while the radius stays the same.
    pub speed_cache: (u32, f32),
}

/// What a player wants this tick. Targets are whole world units so that the
/// exact same value is simulated live and when replaying the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Action {
    pub tx: i16,
    pub ty: i16,
    pub split: bool,
    pub eject: bool,
    /// Dead player with manual respawn: come back this tick.
    pub respawn: bool,
}

impl Action {
    pub fn toward(p: V2) -> Self {
        Action { tx: p.x.round() as i16, ty: p.y.round() as i16, split: false, eject: false, respawn: false }
    }
    pub fn with_split(mut self, s: bool) -> Self {
        self.split = s;
        self
    }
    pub fn with_eject(mut self, e: bool) -> Self {
        self.eject = e;
        self
    }
    #[inline]
    pub fn target(&self) -> V2 {
        V2::new(self.tx as f32, self.ty as f32)
    }
}

#[derive(Clone, Debug, Default)]
pub struct PlayerStats {
    pub pellets: u32,
    pub splits: u32,
    pub ejects: u32,
    pub virus_pops: u32,
    /// Players eliminated (we ate their last cell).
    pub kills: u32,
    pub deaths: u32,
    /// Enemy cells eaten, and their total mass.
    pub cells_eaten: u32,
    pub mass_eaten: f32,
    pub spawns: u32,
}

#[derive(Clone, Debug)]
pub struct Player {
    pub name: String,
    pub color: u32,
    pub alive: bool,
    pub respawn_tick: u32,
    pub spawn_tick: u32,
    pub target: V2,
    /// Indices into `World::bodies`, valid between ticks.
    pub cells: Vec<u32>,
    pub mass: f32,
    pub center: V2,
    pub last_eater: Option<u32>,
    pub stats: PlayerStats,
    /// Stays dead until an action asks to respawn (the human player).
    pub manual_respawn: bool,
    /// Deaths that count against `max_lives`.
    pub lives_lost: u32,
    /// Last [`World::view_half`]: (bits of the `powf` base it was computed
    /// from, result). Bots ask every tick and the size changes far less often.
    view: std::cell::Cell<(u32, V2)>,
}

#[derive(Clone, Copy, Debug)]
pub enum Event {
    Spawn { player: u32 },
    /// `eater` ate one of `victim`'s cells.
    Eat { eater: u32, victim: u32, mass: f32 },
    /// `player` lost its last cell. `killer` ate it.
    Death { player: u32, killer: Option<u32>, life_ticks: u32 },
}

#[derive(Clone, Debug)]
pub struct World {
    pub cfg: Config,
    pub tick: u32,
    pub rng: Rng,
    pub bodies: Vec<Body>,
    pub pellets: PelletGrid,
    pub players: Vec<Player>,
    /// Events of the last tick only.
    pub events: Vec<Event>,
    pub grid: BodyGrid,
    pub virus_alive: u32,
    scratch: Vec<usize>,
}

/// Distinct, deterministic player colors (golden-ratio hue walk, no trig).
pub fn player_color(i: u32) -> u32 {
    let h = (i as f32 * 0.618_034 + 0.13).fract();
    hsv(h, 0.62, 0.96)
}

pub fn hsv(h: f32, s: f32, v: f32) -> u32 {
    let h6 = h * 6.0;
    let k = h6.floor();
    let f = h6 - k;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let (r, g, b) = match k as i32 % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    let c = |x: f32| (x * 255.0).round() as u32;
    c(r) | (c(g) << 8) | (c(b) << 16)
}

/// How far a split shoots a cell of total `mass`, measured from the parent's center.
pub fn split_reach(cfg: &Config, mass: f32) -> f32 {
    let r_half = mass_to_radius(mass * 0.5);
    mass_to_radius(mass) + (cfg.split_dist_factor * r_half).max(cfg.split_min_dist)
}

impl World {
    pub fn new(cfg: Config, seed: u64, names: &[String]) -> World {
        let ws = cfg.world_size;
        let mut w = World {
            tick: 0,
            rng: Rng::new(seed),
            bodies: Vec::with_capacity(4096),
            pellets: PelletGrid::new(ws, 200.0),
            players: names
                .iter()
                .enumerate()
                .map(|(i, n)| Player {
                    name: n.clone(),
                    color: player_color(i as u32),
                    alive: false,
                    respawn_tick: 0,
                    spawn_tick: 0,
                    target: V2::new(ws * 0.5, ws * 0.5),
                    cells: Vec::new(),
                    mass: 0.0,
                    center: V2::ZERO,
                    last_eater: None,
                    stats: PlayerStats::default(),
                    manual_respawn: false,
                    lives_lost: 0,
                    view: std::cell::Cell::new((u32::MAX, V2::ZERO)),
                })
                .collect(),
            events: Vec::new(),
            grid: BodyGrid::new(ws, 400.0),
            virus_alive: 0,
            scratch: Vec::new(),
            cfg,
        };
        for _ in 0..w.cfg.pellet_count {
            w.spawn_pellet();
        }
        for _ in 0..w.cfg.virus_count {
            w.spawn_virus();
        }
        for p in 0..w.players.len() {
            w.spawn_player(p);
        }
        w.refresh();
        w
    }

    #[inline]
    pub fn speed(&self, radius: f32) -> f32 {
        self.cfg.speed_k * libm::powf(radius, self.cfg.speed_exp)
    }

    fn merge_ticks(&self, mass: f32) -> u32 {
        ((self.cfg.merge_base_secs + self.cfg.merge_mass_secs * mass) * self.cfg.tick_rate as f32) as u32
    }

    /// From now on every player has `lives` lives (deaths so far don't count).
    pub fn start_lives(&mut self, lives: u32) {
        self.cfg.max_lives = lives;
        self.cfg.lives_from_tick = self.tick;
        for p in &mut self.players {
            p.lives_lost = 0;
        }
    }

    /// Used up all lives (only with `max_lives`): never comes back.
    pub fn out_of_lives(&self, p: usize) -> bool {
        self.cfg.max_lives > 0 && self.players[p].lives_lost >= self.cfg.max_lives
    }

    fn alive_cells(&self, p: usize) -> u32 {
        self.players[p].cells.iter().filter(|&&i| self.bodies[i as usize].alive).count() as u32
    }

    /// Advance one fixed tick. `actions[i]` belongs to player `i`.
    pub fn step(&mut self, actions: &[Action]) {
        self.tick += 1;
        self.events.clear();
        for p in 0..self.players.len() {
            let a = actions.get(p).copied().unwrap_or_default();
            if !self.players[p].alive {
                if a.respawn && self.players[p].manual_respawn && !self.out_of_lives(p) {
                    self.players[p].respawn_tick = self.tick;
                }
                continue;
            }
            self.players[p].target = a.target();
            if a.split {
                self.split_player(p);
            }
            if a.eject {
                self.eject_player(p);
            }
        }
        self.move_bodies();
        self.resolve_own_cells();
        self.keep_cells_inside();
        self.separate_viruses();
        self.grid.build(&self.bodies);
        self.eat_bodies();
        self.eat_pellets();
        self.feed_viruses();
        self.enforce_max_mass();
        self.cleanup();
    }

    // ---- actions -------------------------------------------------------

    fn split_player(&mut self, p: usize) {
        let target = self.players[p].target;
        let mut order = std::mem::take(&mut self.scratch);
        order.clear();
        order.extend(self.players[p].cells.iter().map(|&i| i as usize));
        // Biggest first; stable sort keeps ties in index order (deterministic).
        order.sort_by(|&a, &b| self.bodies[b].mass.total_cmp(&self.bodies[a].mass));
        let mut count = self.alive_cells(p);
        let mut did = false;
        for &i in &order {
            if count >= self.cfg.max_cells {
                break;
            }
            let b = &self.bodies[i];
            if !b.alive || b.mass < self.cfg.min_split_mass {
                continue;
            }
            let dir = (target - b.pos).norm_or(V2::new(1.0, 0.0));
            let half = b.mass * 0.5;
            self.launch_piece(i, half, dir);
            count += 1;
            did = true;
        }
        self.scratch = order;
        if did {
            self.players[p].stats.splits += 1;
        }
    }

    /// Moves `mass` out of body `i` into a new sibling cell shot along `dir`.
    fn launch_piece(&mut self, i: usize, mass: f32, dir: V2) {
        let merge = self.tick + self.merge_ticks(self.bodies[i].mass);
        let r_new = mass_to_radius(mass);
        let travel = (self.cfg.split_dist_factor * r_new).max(self.cfg.split_min_dist);
        let speed = travel * (1.0 - self.cfg.momentum_decay) * self.cfg.tick_rate as f32;
        let parent = &mut self.bodies[i];
        parent.mass -= mass;
        parent.radius = mass_to_radius(parent.mass);
        parent.merge_tick = merge;
        parent.split_tick = self.tick;
        let piece = Body {
            kind: Kind::Cell,
            owner: parent.owner,
            pos: parent.pos,
            prev: parent.pos,
            vel: dir * speed,
            mass,
            radius: r_new,
            merge_tick: merge,
            split_tick: self.tick,
            feeds: 0,
            alive: true,
            speed_cache: (u32::MAX, 0.0),
        };
        let owner = piece.owner as usize;
        self.players[owner].cells.push(self.bodies.len() as u32);
        self.bodies.push(piece);
    }

    fn eject_player(&mut self, p: usize) {
        let target = self.players[p].target;
        let n = self.players[p].cells.len();
        let mut did = false;
        for k in 0..n {
            let i = self.players[p].cells[k] as usize;
            let b = &self.bodies[i];
            if !b.alive || b.mass < self.cfg.min_eject_mass {
                continue;
            }
            let dir = (target - b.pos).norm_or(V2::new(1.0, 0.0));
            let jitter = self.rng.range(-0.08, 0.08);
            let dir = (dir + dir.perp() * jitter).norm_or(dir);
            let b = &mut self.bodies[i];
            b.mass -= self.cfg.eject_cost;
            b.radius = mass_to_radius(b.mass);
            let blob_r = mass_to_radius(self.cfg.eject_blob_mass);
            let pos = b.pos + dir * (b.radius + blob_r);
            self.bodies.push(Body {
                kind: Kind::Ejected,
                owner: p as u32,
                pos,
                prev: pos,
                vel: dir * self.cfg.eject_speed,
                mass: self.cfg.eject_blob_mass,
                radius: blob_r,
                merge_tick: 0,
                split_tick: self.tick,
                feeds: 0,
                alive: true,
                speed_cache: (u32::MAX, 0.0),
            });
            did = true;
        }
        if did {
            self.players[p].stats.ejects += 1;
        }
    }

    // ---- physics -------------------------------------------------------

    fn move_bodies(&mut self) {
        let dt = self.cfg.dt();
        let ws = self.cfg.world_size;
        let decay = self.cfg.momentum_decay;
        let mass_keep = 1.0 - self.cfg.decay_per_sec * dt;
        let (k, e, min_decay) = (self.cfg.speed_k, self.cfg.speed_exp, self.cfg.decay_min_mass);
        let players = &self.players;
        for b in self.bodies.iter_mut() {
            b.prev = b.pos;
            let mut step = b.vel * dt;
            b.vel = b.vel * decay;
            if b.vel.len2() < 4.0 {
                b.vel = V2::ZERO;
            }
            if b.kind == Kind::Cell {
                let d = players[b.owner as usize].target - b.pos;
                let dist = d.len();
                if dist > 0.5 {
                    if b.speed_cache.0 != b.radius.to_bits() {
                        b.speed_cache = (b.radius.to_bits(), k * libm::powf(b.radius, e));
                    }
                    let max_step = b.speed_cache.1 * dt * (dist / 40.0).min(1.0);
                    step += d * (max_step.min(dist) / dist);
                }
                if b.mass > min_decay {
                    b.mass *= mass_keep;
                    b.radius = mass_to_radius(b.mass);
                }
            }
            b.pos += step;
            b.pos.x = b.pos.x.clamp(0.0, ws);
            b.pos.y = b.pos.y.clamp(0.0, ws);
        }
    }

    /// Sibling cells keep apart until they may merge. While they wait they
    /// sink into each other a tiny bit (the closer the merge, the deeper);
    /// over the last `merge_lead_secs` they slide together visibly, and once
    /// allowed they are pulled into each other with growing force and fuse.
    fn resolve_own_cells(&mut self) {
        let tick = self.tick;
        let noclip = self.cfg.split_noclip_ticks;
        let creep = self.cfg.merge_creep;
        let lead = (self.cfg.merge_lead_secs * self.cfg.tick_rate as f32).max(1.0);
        let rate = self.cfg.tick_rate as f32;
        for p in 0..self.players.len() {
            let n = self.players[p].cells.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    let ia = self.players[p].cells[i] as usize;
                    let ib = self.players[p].cells[j] as usize;
                    let (a, b) = two_mut(&mut self.bodies, ia, ib);
                    if !a.alive || !b.alive {
                        continue;
                    }
                    let d = b.pos - a.pos;
                    let rs = a.radius + b.radius;
                    let merge_at = a.merge_tick.max(b.merge_tick);
                    let mergeable = tick >= merge_at;
                    // Mergeable siblings attract a little beyond touching distance.
                    let reach = if mergeable { rs * 1.15 } else { rs };
                    let d2 = d.len2();
                    if d2 >= reach * reach {
                        continue;
                    }
                    let dist = d2.sqrt();
                    let nrm = if dist > 1e-3 { d * (1.0 / dist) } else { V2::new(1.0, 0.0) };
                    let total = a.mass + b.mass;
                    if mergeable {
                        let (big_r, small_r) = if a.mass >= b.mass { (a.radius, b.radius) } else { (b.radius, a.radius) };
                        if dist < big_r - small_r * 0.35 {
                            let (big, small) = if a.mass >= b.mass { (a, b) } else { (b, a) };
                            // Keep the combined centre of mass where it was.
                            big.pos = (big.pos * big.mass + small.pos * small.mass) * (1.0 / total);
                            big.prev = big.pos;
                            big.mass = total;
                            big.radius = mass_to_radius(big.mass);
                            small.alive = false;
                        } else {
                            // Pull grows quickly the longer the pair has been allowed to merge.
                            let since = (tick - merge_at) as f32 / rate;
                            let pull = (0.10 + since * 0.9).min(0.45) * dist;
                            a.pos += nrm * (pull * b.mass / total);
                            b.pos -= nrm * (pull * a.mass / total);
                        }
                    } else if tick >= a.split_tick + noclip && tick >= b.split_tick + noclip {
                        let start = a.split_tick.max(b.split_tick);
                        let span = (merge_at - start).max(1) as f32;
                        let progress = (tick - start) as f32 / span;
                        let left = (merge_at - tick) as f32;
                        let rush = if left < lead { 1.0 - left / lead } else { 0.0 };
                        // Allowed overlap: slow linear creep, then an ease-in rush.
                        let overlap = rs * (creep * progress + 0.45 * rush * rush);
                        let push = rs - overlap - dist;
                        if push > 0.0 {
                            a.pos -= nrm * (push * b.mass / total);
                            b.pos += nrm * (push * a.mass / total);
                        } else if rush > 0.0 {
                            // Draw them together during the rush instead of just allowing it.
                            let pull = (-push).min(rs * 0.03 * rush);
                            a.pos += nrm * (pull * b.mass / total);
                            b.pos -= nrm * (pull * a.mass / total);
                        }
                    }
                }
            }
        }
    }

    /// Cells stay inside the map: they may press into the wall by a few
    /// percent of their radius (drawn as a slight squash), never more.
    fn keep_cells_inside(&mut self) {
        let ws = self.cfg.world_size;
        for b in self.bodies.iter_mut() {
            if b.kind == Kind::Cell {
                let m = (b.radius * 0.92).min(ws * 0.5);
                b.pos.x = b.pos.x.clamp(m, ws - m);
                b.pos.y = b.pos.y.clamp(m, ws - m);
            }
        }
    }

    /// Settled viruses never overlap: push pairs apart (viruses still flying
    /// after being shot are left alone until they stop).
    fn separate_viruses(&mut self) {
        let mut vs = std::mem::take(&mut self.scratch);
        vs.clear();
        vs.extend(self.bodies.iter().enumerate().filter(|(_, b)| b.alive && b.kind == Kind::Virus).map(|(i, _)| i));
        for x in 0..vs.len() {
            for y in (x + 1)..vs.len() {
                let (a, b) = two_mut(&mut self.bodies, vs[x], vs[y]);
                if a.vel != V2::ZERO || b.vel != V2::ZERO {
                    continue;
                }
                let d = b.pos - a.pos;
                let rs = (a.radius + b.radius) * 1.05;
                let d2 = d.len2();
                if d2 >= rs * rs {
                    continue;
                }
                let dist = d2.sqrt();
                let nrm = if dist > 1e-3 { d * (1.0 / dist) } else { V2::new(1.0, 0.0) };
                let push = (rs - dist) * 0.5;
                a.pos -= nrm * push;
                b.pos += nrm * push;
            }
        }
        let ws = self.cfg.world_size;
        for &i in &vs {
            let b = &mut self.bodies[i];
            b.pos.x = b.pos.x.clamp(b.radius, ws - b.radius);
            b.pos.y = b.pos.y.clamp(b.radius, ws - b.radius);
        }
        self.scratch = vs;
    }

    fn eat_bodies(&mut self) {
        let n = self.bodies.len();
        let (ratio, vratio, overlap, voverlap) = (self.cfg.eat_ratio, self.cfg.virus_eat_ratio, self.cfg.eat_overlap, self.cfg.virus_overlap);
        let mut pops = std::mem::take(&mut self.scratch);
        pops.clear();
        for a in 0..n {
            if !self.bodies[a].alive || self.bodies[a].kind != Kind::Cell {
                continue;
            }
            let apos = self.bodies[a].pos;
            let owner = self.bodies[a].owner;
            let r0 = self.bodies[a].radius;
            let reach = V2::new(r0, r0);
            let rg = self.grid.range(apos - reach, apos + reach);
            for gy in rg.y0..=rg.y1 {
                for gx in rg.x0..=rg.x1 {
                    for &bi in self.grid.bucket(gx, gy) {
                        let bi = bi as usize;
                        if bi == a {
                            continue;
                        }
                        let (am, ar) = (self.bodies[a].mass, self.bodies[a].radius);
                        let b = &self.bodies[bi];
                        if !b.alive {
                            continue;
                        }
                        let d2 = (b.pos - apos).len2();
                        let covered = |r: f32, k: f32| {
                            let t = ar - r * k;
                            t > 0.0 && d2 < t * t
                        };
                        let eat = match b.kind {
                            Kind::Cell => b.owner != owner && am >= ratio * b.mass && covered(b.radius, overlap),
                            Kind::Ejected => {
                                am >= ratio * b.mass
                                    && d2 < ar * ar
                                    && !(b.owner == owner && self.tick < b.split_tick + 8)
                            }
                            Kind::Virus => am >= vratio * b.mass && covered(b.radius, voverlap),
                        };
                        if !eat {
                            continue;
                        }
                        let (bm, bk, bo) = (b.mass, b.kind, b.owner);
                        self.bodies[bi].alive = false;
                        let ab = &mut self.bodies[a];
                        ab.mass += bm;
                        ab.radius = mass_to_radius(ab.mass);
                        match bk {
                            Kind::Cell => {
                                self.events.push(Event::Eat { eater: owner, victim: bo, mass: bm });
                                let s = &mut self.players[owner as usize].stats;
                                s.cells_eaten += 1;
                                s.mass_eaten += bm;
                                self.players[bo as usize].last_eater = Some(owner);
                            }
                            Kind::Virus => pops.push(a),
                            Kind::Ejected => {}
                        }
                    }
                }
            }
        }
        for &a in &pops {
            self.pop_cell(a);
        }
        self.scratch = pops;
    }

    /// A cell that ate a virus bursts into as many pieces as it has free slots.
    fn pop_cell(&mut self, i: usize) {
        if !self.bodies[i].alive {
            return;
        }
        let p = self.bodies[i].owner as usize;
        let slots = self.cfg.max_cells.saturating_sub(self.alive_cells(p));
        let mass = self.bodies[i].mass;
        let pieces = slots.min((mass * 0.5 / self.cfg.start_mass) as u32);
        if pieces == 0 {
            return;
        }
        self.players[p].stats.virus_pops += 1;
        let piece_mass = mass * 0.5 / pieces as f32;
        let offset = self.rng.range(0.0, std::f32::consts::TAU);
        for k in 0..pieces {
            let ang = offset + std::f32::consts::TAU * k as f32 / pieces as f32;
            let (s, c) = libm::sincosf(ang);
            self.launch_piece(i, piece_mass, V2::new(c, s));
        }
    }

    fn eat_pellets(&mut self) {
        let pm = self.cfg.pellet_mass;
        for a in 0..self.bodies.len() {
            let b = &self.bodies[a];
            if !b.alive || b.kind != Kind::Cell {
                continue;
            }
            let eaten = self.pellets.eat_circle(b.pos, b.radius);
            if eaten > 0 {
                let b = &mut self.bodies[a];
                b.mass += eaten as f32 * pm;
                b.radius = mass_to_radius(b.mass);
                self.players[b.owner as usize].stats.pellets += eaten as u32;
            }
        }
    }

    /// Viruses swallow ejected mass; after enough feeds they shoot a new virus.
    fn feed_viruses(&mut self) {
        let n = self.bodies.len();
        for v in 0..n {
            if !self.bodies[v].alive || self.bodies[v].kind != Kind::Virus {
                continue;
            }
            let vpos = self.bodies[v].pos;
            let r = self.bodies[v].radius;
            let rg = self.grid.range(vpos - V2::new(r, r), vpos + V2::new(r, r));
            let mut shoot: Option<V2> = None;
            for gy in rg.y0..=rg.y1 {
                for gx in rg.x0..=rg.x1 {
                    for &bi in self.grid.bucket(gx, gy) {
                        let bi = bi as usize;
                        let b = &self.bodies[bi];
                        if !b.alive || b.kind != Kind::Ejected {
                            continue;
                        }
                        let vr = self.bodies[v].radius;
                        if (b.pos - vpos).len2() >= vr * vr {
                            continue;
                        }
                        let (bm, bvel) = (b.mass, b.vel);
                        self.bodies[bi].alive = false;
                        let vb = &mut self.bodies[v];
                        vb.mass += bm;
                        vb.radius = mass_to_radius(vb.mass);
                        vb.feeds += 1;
                        if vb.feeds >= self.cfg.virus_feeds_to_split {
                            vb.feeds = 0;
                            vb.mass = self.cfg.virus_mass;
                            vb.radius = mass_to_radius(vb.mass);
                            shoot = Some(bvel.norm_or(V2::new(1.0, 0.0)));
                        }
                    }
                }
            }
            if let Some(dir) = shoot {
                let m = self.cfg.virus_mass;
                self.bodies.push(Body {
                    kind: Kind::Virus,
                    owner: NO_OWNER,
                    pos: vpos,
                    prev: vpos,
                    vel: dir * self.cfg.virus_shoot_speed,
                    mass: m,
                    radius: mass_to_radius(m),
                    merge_tick: 0,
                    split_tick: self.tick,
                    feeds: 0,
                    alive: true,
                    speed_cache: (u32::MAX, 0.0),
                });
            }
        }
    }

    fn enforce_max_mass(&mut self) {
        let max = self.cfg.max_cell_mass;
        for i in 0..self.bodies.len() {
            let b = &self.bodies[i];
            if !b.alive || b.kind != Kind::Cell || b.mass <= max {
                continue;
            }
            let p = b.owner as usize;
            if self.alive_cells(p) < self.cfg.max_cells {
                let dir = V2::new(self.rng.range(-1.0, 1.0), self.rng.range(-1.0, 1.0)).norm_or(V2::new(1.0, 0.0));
                let half = self.bodies[i].mass * 0.5;
                self.launch_piece(i, half, dir);
            } else {
                let b = &mut self.bodies[i];
                b.mass = max;
                b.radius = mass_to_radius(max);
            }
        }
    }

    // ---- bookkeeping ---------------------------------------------------

    fn cleanup(&mut self) {
        self.bodies.retain(|b| b.alive);
        self.refresh_cell_lists();
        for p in 0..self.players.len() {
            let pl = &mut self.players[p];
            if pl.alive && pl.cells.is_empty() {
                pl.alive = false;
                if self.tick >= self.cfg.lives_from_tick {
                    pl.lives_lost += 1;
                }
                let out = self.cfg.max_lives > 0 && pl.lives_lost >= self.cfg.max_lives;
                pl.respawn_tick = if pl.manual_respawn || out { u32::MAX } else { self.tick + self.cfg.respawn_ticks };
                pl.stats.deaths += 1;
                let killer = pl.last_eater;
                let life = self.tick - pl.spawn_tick;
                if let Some(k) = killer {
                    self.players[k as usize].stats.kills += 1;
                }
                self.events.push(Event::Death { player: p as u32, killer, life_ticks: life });
            }
        }
        for p in 0..self.players.len() {
            if !self.players[p].alive && self.tick >= self.players[p].respawn_tick {
                self.spawn_player(p);
            }
        }
        let deficit = self.cfg.pellet_count.saturating_sub(self.pellets.count);
        for _ in 0..deficit.min(self.cfg.pellet_spawn_per_tick) {
            self.spawn_pellet();
        }
        if self.virus_alive < self.cfg.virus_count {
            self.spawn_virus();
        }
        self.refresh();
    }

    fn refresh_cell_lists(&mut self) {
        for p in self.players.iter_mut() {
            p.cells.clear();
        }
        self.virus_alive = 0;
        for (i, b) in self.bodies.iter().enumerate() {
            match b.kind {
                Kind::Cell => self.players[b.owner as usize].cells.push(i as u32),
                Kind::Virus => self.virus_alive += 1,
                Kind::Ejected => {}
            }
        }
    }

    /// Recompute per-player aggregates and the body grid (used by observations).
    fn refresh(&mut self) {
        for p in self.players.iter_mut() {
            let (mut m, mut c) = (0.0f32, V2::ZERO);
            for &i in &p.cells {
                let b = &self.bodies[i as usize];
                m += b.mass;
                c += b.pos * b.mass;
            }
            p.mass = m;
            if m > 0.0 {
                p.center = c * (1.0 / m);
            }
        }
        self.grid.build(&self.bodies);
    }

    fn spawn_pellet(&mut self) {
        let (ws, m, fade) = (self.cfg.world_size, self.cfg.pellet_margin, self.cfg.pellet_wall_fade);
        // Fewer pellets near the walls: bots avoid edges, so food piles up
        // there otherwise. Density ramps from 0 at the margin to full at `fade`.
        let mut pos = V2::new(self.rng.range(m, ws - m), self.rng.range(m, ws - m));
        for _ in 0..4 {
            let d = pos.x.min(pos.y).min(ws - pos.x).min(ws - pos.y) - m;
            if fade <= 0.0 || self.rng.f32() * fade < d {
                break;
            }
            pos = V2::new(self.rng.range(m, ws - m), self.rng.range(m, ws - m));
        }
        let color = self.rng.below(PELLET_COLORS) as u8;
        self.pellets.insert(Pellet { pos, color });
    }

    /// Spawn a virus clear of other bodies (well clear of cells that would pop on
    /// it), and out of sight if `virus_spawn_hidden`.
    /// Returns false (try again next tick) if no such spot was found.
    fn spawn_virus(&mut self) -> bool {
        let ws = self.cfg.world_size;
        let m = self.cfg.virus_mass;
        let r = mass_to_radius(m);
        let hidden = self.cfg.virus_spawn_hidden != 0;
        let (pop_mass, clear) = (self.cfg.virus_eat_ratio * m, self.cfg.virus_spawn_clear);
        let mut found = None;
        'try_pos: for _ in 0..12 {
            let pos = V2::new(self.rng.range(300.0, ws - 300.0), self.rng.range(300.0, ws - 300.0));
            for b in &self.bodies {
                if !b.alive {
                    continue;
                }
                let gap = match b.kind {
                    Kind::Virus => r * 3.0,
                    Kind::Cell if b.mass >= pop_mass => r + 80.0 + b.radius * clear,
                    _ => r + 80.0,
                };
                if (b.pos - pos).len() < b.radius + gap {
                    continue 'try_pos;
                }
            }
            if hidden {
                for p in 0..self.players.len() {
                    if !self.players[p].alive {
                        continue;
                    }
                    let h = self.view_half(p) + V2::new(r, r);
                    let d = pos - self.players[p].center;
                    if d.x.abs() < h.x && d.y.abs() < h.y {
                        continue 'try_pos;
                    }
                }
            }
            found = Some(pos);
            break;
        }
        let Some(pos) = found else { return false };
        self.bodies.push(Body {
            kind: Kind::Virus,
            owner: NO_OWNER,
            pos,
            prev: pos,
            vel: V2::ZERO,
            mass: m,
            radius: r,
            // Viruses never merge: for them this marks "spawned in place at tick
            // merge_tick - 1" (0 = shot from another virus), so viewers can grow it in.
            merge_tick: self.tick + 1,
            split_tick: 0,
            feeds: 0,
            alive: true,
            speed_cache: (u32::MAX, 0.0),
        });
        self.virus_alive += 1;
        true
    }

    /// Pick a spot away from cells that could eat a newborn. Brute force:
    /// spawns are rare and this runs while the grid is being rebuilt.
    fn find_spawn_pos(&mut self) -> V2 {
        let ws = self.cfg.world_size;
        let danger = self.cfg.start_mass * self.cfg.eat_ratio;
        let mut best = V2::new(ws * 0.5, ws * 0.5);
        let mut best_gap = f32::MIN;
        for _ in 0..8 {
            let p = V2::new(self.rng.range(100.0, ws - 100.0), self.rng.range(100.0, ws - 100.0));
            let mut gap = f32::MAX;
            for b in &self.bodies {
                if b.alive && b.kind == Kind::Cell && b.mass >= danger {
                    gap = gap.min((b.pos - p).len() - b.radius);
                }
            }
            if gap > 600.0 {
                return p;
            }
            if gap > best_gap {
                best_gap = gap;
                best = p;
            }
        }
        best
    }

    fn spawn_player(&mut self, p: usize) {
        let pos = self.find_spawn_pos();
        let m = self.cfg.start_mass;
        let idx = self.bodies.len() as u32;
        self.bodies.push(Body {
            kind: Kind::Cell,
            owner: p as u32,
            pos,
            prev: pos,
            vel: V2::ZERO,
            mass: m,
            radius: mass_to_radius(m),
            merge_tick: 0,
            split_tick: 0,
            feeds: 0,
            alive: true,
            speed_cache: (u32::MAX, 0.0),
        });
        let pl = &mut self.players[p];
        pl.cells.push(idx);
        pl.alive = true;
        pl.target = pos;
        pl.center = pos;
        pl.last_eater = None;
        pl.spawn_tick = self.tick;
        pl.stats.spawns += 1;
        self.events.push(Event::Spawn { player: p as u32 });
    }

    // ---- queries -------------------------------------------------------

    /// Half-size of what player `p` can see (16:9).
    pub fn view_half(&self, p: usize) -> V2 {
        let pl = &self.players[p];
        let sum_r: f32 = pl.cells.iter().map(|&i| self.bodies[i as usize].radius).sum();
        let base_r = mass_to_radius(self.cfg.start_mass);
        let x = (sum_r / base_r).max(1.0);
        // Same input, same result: only `powf` is skipped (bit-identical).
        let (key, half) = pl.view.get();
        if key == x.to_bits() {
            return half;
        }
        let h = self.cfg.view_base * libm::powf(x, self.cfg.view_exp);
        let half = V2::new(h * 16.0 / 9.0, h);
        pl.view.set((x.to_bits(), half));
        half
    }

    /// Order-sensitive hash of the full state, used to detect replay desyncs.
    pub fn checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(self.tick as u64);
        mix(self.rng.state());
        mix(self.pellets.count as u64);
        for b in &self.bodies {
            mix(((b.pos.x.to_bits() as u64) << 32) | b.pos.y.to_bits() as u64);
            mix(((b.mass.to_bits() as u64) << 32) | (b.owner as u64 ^ b.kind as u64));
        }
        h
    }
}

fn two_mut<T>(v: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    debug_assert!(a != b);
    if a < b {
        let (l, r) = v.split_at_mut(b);
        (&mut l[a], &mut r[0])
    } else {
        let (l, r) = v.split_at_mut(a);
        (&mut r[0], &mut l[b])
    }
}
