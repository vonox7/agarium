//! Browser front end. Everything game-related (simulation, AI, replay
//! playback, camera, culling, draw-list building, reports) runs here in wasm.
//! JS only forwards input, uploads the instance buffer to WebGL2 in one
//! instanced draw call, and shows HTML panels.
//!
//! The interface is plain `extern "C"` exports over linear memory: no
//! bindings generator, no per-frame allocations, no copies except the final
//! GPU upload straight from a view into wasm memory.

use replay::analysis::json_string;
use replay::{train, Analyzer, Match, Recorder, ReplayData, ReplaySim};
use sim::{Action, Agent, Config, Kind, V2, World, hsv};
use std::cell::RefCell;
use std::fmt::Write;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
unsafe extern "C" {
    fn js_log(ptr: *const u8, len: usize);
}

#[cfg(target_arch = "wasm32")]
fn log(s: &str) {
    unsafe { js_log(s.as_ptr(), s.len()) }
}

/// Outside the browser (e.g. `cargo test` on the workspace) there is no console.
#[cfg(not(target_arch = "wasm32"))]
fn log(s: &str) {
    eprintln!("{s}");
}

/// One circle for the GPU: center, radius, RGB + kind in the alpha byte.
#[repr(C)]
#[derive(Clone, Copy)]
struct Inst {
    x: f32,
    y: f32,
    r: f32,
    c: u32,
    /// Outline: radius factor (x/255) at 32 evenly spaced angles; soft-body dents.
    shape: [u8; SHAPE_N],
}

const SHAPE_N: usize = 32;
const ROUND: [u8; SHAPE_N] = [255; SHAPE_N];

/// Squash a cell's outline where it presses against neighbours, viruses or
/// the map edge (a little like a water balloon). Purely visual, and every
/// term is continuous in the positions, so shapes change smoothly.
/// When another cell sinks deep inside (about to be eaten, or two cells
/// sliding over each other) the outline wobbles a little, like jelly.
fn cell_shape(w: &World, i: usize, alpha: f32, time: f32) -> [u8; SHAPE_N] {
    let b = &w.bodies[i];
    let c = b.prev.lerp(b.pos, alpha);
    let r = b.radius;
    let mut dent = [0.0f32; SHAPE_N];
    let mut wobble = 0.0f32;
    let reach = r + w.grid.max_radius;
    w.grid.for_each(c - V2::new(reach, reach), c + V2::new(reach, reach), |j| {
        let o = &w.bodies[j];
        if j == i || o.kind == Kind::Ejected {
            return;
        }
        let d = o.prev.lerp(o.pos, alpha) - c;
        let dist = d.len();
        let overlap = r + o.radius - dist;
        if overlap <= 0.0 || dist < 1e-3 {
            return;
        }
        // Fade out when a smaller body sinks inside me (being eaten / hiding).
        let fade = if o.radius < r { smoothstep(r - o.radius, r - o.radius * 0.2, dist) } else { 1.0 };
        if o.kind == Kind::Cell && b.kind == Kind::Cell {
            // ...and wobble instead, more for deeper and for relatively bigger cells.
            let depth_in = smoothstep(r + o.radius * 0.6, r - o.radius * 0.6, dist);
            wobble = wobble.max(depth_in * (o.radius / r).min(1.0).sqrt());
        }
        if fade <= 0.0 {
            return;
        }
        // Dent depth: grows with the overlap but saturates gently at ~7% of my
        // radius; a bigger neighbour pushes harder than a small one.
        let share = o.radius / (r + o.radius);
        let cap = r * 0.07;
        let depth = cap * (1.0 - (-overlap * share / cap).exp()) * fade;
        // Angular half-width of the contact (law of cosines), plus a soft shoulder.
        let cos_half = ((dist * dist + r * r - o.radius * o.radius) / (2.0 * dist * r)).clamp(-1.0, 1.0);
        let half = cos_half.acos().max(0.15) + 0.35;
        let phi = d.y.atan2(d.x);
        for k in 0..SHAPE_N {
            let a = k as f32 * std::f32::consts::TAU / SHAPE_N as f32;
            let mut da = (a - phi).abs() % std::f32::consts::TAU;
            if da > std::f32::consts::PI {
                da = std::f32::consts::TAU - da;
            }
            if da < half {
                // Smooth bump: 1 at the contact centre, 0 at the shoulder.
                let x = da / half;
                let wgt = 0.5 + 0.5 * (std::f32::consts::PI * x).cos();
                dent[k] += depth * wgt;
            }
        }
    });
    let ws = w.cfg.world_size;
    let mut f = [1.0f32; SHAPE_N];
    // Wobble: two slow travelling waves, at most ~3.5% of the radius.
    let amp = wobble * 0.035;
    let seed = (i as u32 % 97) as f32;
    for k in 0..SHAPE_N {
        let a = k as f32 * std::f32::consts::TAU / SHAPE_N as f32;
        let u = V2::new(a.cos(), a.sin());
        let mut v = 1.0 - (dent[k].min(r * 0.12)) / r;
        if amp > 0.0 {
            let wave = 0.6 * (5.0 * a + time * 3.1 + seed).sin() + 0.4 * (3.0 * a - time * 2.3 + seed * 0.7).sin();
            v -= amp * (0.5 + 0.5 * wave);
        }
        // The wall is hard: the outline never crosses it.
        let mut t = f32::MAX;
        if u.x < -1e-4 { t = t.min(c.x / -u.x); }
        if u.x > 1e-4 { t = t.min((ws - c.x) / u.x); }
        if u.y < -1e-4 { t = t.min(c.y / -u.y); }
        if u.y > 1e-4 { t = t.min((ws - c.y) / u.y); }
        if t < r {
            v = v.min((t / r).max(0.85));
        }
        f[k] = v;
    }
    let mut out = [255u8; SHAPE_N];
    for k in 0..SHAPE_N {
        let v = 0.25 * f[(k + SHAPE_N - 1) % SHAPE_N] + 0.5 * f[k] + 0.25 * f[(k + 1) % SHAPE_N];
        out[k] = (v.min(1.0) * 255.0).round() as u8;
    }
    out
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

const K_PELLET: u32 = 0;
const K_CELL: u32 = 1;
const K_EJECT: u32 = 2;
const K_VIRUS: u32 = 3;
const K_FOCUS: u32 = 4;
const PELLET_R: f32 = 6.5;
const KEYFRAME_EVERY: u32 = 250;
/// Floats per label: screen x, y, radius px, player, mass, target x, target y.
const LABEL_STRIDE: usize = 7;

/// Muted pastels: food should read as background texture, not confetti.
/// Colours are packed R | G<<8 | B<<16 (byte order of the instance buffer).
const fn rgb(hex: u32) -> u32 {
    ((hex >> 16) & 0xff) | (hex & 0xff00) | ((hex & 0xff) << 16)
}

const PELLET_PALETTE: [u32; 12] = [
    rgb(0x8f9bd6), rgb(0x8fc4d9), rgb(0x8fd6c4), rgb(0xa6d69b), rgb(0xcbd69b), rgb(0xd9c99b), rgb(0xd9b08f), rgb(0xd99aa6), rgb(0xd69bc6), rgb(0xb69bd6), rgb(0x9fa6e0),
    rgb(0x9bd6b4),
];

/// One clear, mid-bright hue per algorithm (white labels stay readable on all).
/// A training candidate's label: "g<generation>·#<n>".
fn is_candidate(s: &str) -> bool {
    s.strip_prefix('g').and_then(|r| r.split_once("·#")).is_some_and(|(a, b)| a.parse::<u32>().is_ok() && b.parse::<u32>().is_ok())
}

fn strategy_color(s: &str) -> u32 {
    match s {
        "human" => rgb(0xffc83d),
        "hunter" => rgb(0xf0525c),
        "farmer" | "glutton" => rgb(0xf08a34),
        "coward" => rgb(0x3e9cf0),
        "pursuit" => rgb(0x56cadd),
        "tracker" => rgb(0xc9925a),
        "neural" => rgb(0xa66cf5),
        "radar" => rgb(0xe8559e),
        "field" => rgb(0x2fbfae),
        "random" => rgb(0x737d92),
        // Training games: candidates ("g12·#3") and the unchanged starting bot.
        "start" => rgb(0xe6ecf8),
        other if is_candidate(other) => rgb(0xb4f03c),
        // A tuned built-in's hand-made original: the same hue, darker.
        other if other.ends_with(bots::BASE_SUFFIX) && other.len() > bots::BASE_SUFFIX.len() => {
            let c = strategy_color(&other[..other.len() - bots::BASE_SUFFIX.len()]);
            let ch = |k: u32| (((c >> k) & 0xff) * 3 / 5) << k;
            ch(0) | ch(8) | ch(16)
        }
        other => {
            let h = other.bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
            hsv((h % 1000) as f32 / 1000.0, 0.6, 0.85)
        }
    }
}

/// Strategy colour with a small per-player brightness offset, so bots of the
/// same algorithm stay recognisable as a family but distinguishable.
fn player_shade(c: u32, i: usize) -> u32 {
    let f = [1.0f32, 0.86, 1.1, 0.93, 1.05][i % 5];
    let ch = |k: u32| -> u32 { (((c >> k) & 0xff) as f32 * f).min(255.0) as u32 };
    (ch(16) << 16) | (ch(8) << 8) | ch(0)
}

struct PlayState {
    m: Match,
    an: Analyzer,
}

struct ReplayState {
    data: ReplayData,
    sim: ReplaySim,
    keyframes: Vec<ReplaySim>,
    pre: Option<(ReplaySim, Analyzer)>,
    report: String,
    /// Statistics of the whole replay, kept so the match can continue live.
    an: Option<Analyzer>,
}

enum Mode {
    Idle,
    Play(Box<PlayState>),
    Replay(Box<ReplayState>),
}

impl Mode {
    fn world(&self) -> Option<&World> {
        match self {
            Mode::Idle => None,
            Mode::Play(p) => Some(&p.m.world),
            Mode::Replay(r) => Some(&r.sim.world),
        }
    }
}

struct App {
    mode: Mode,
    inst: Vec<Inst>,
    tmp: Vec<(f32, Inst, u32, Kind, usize)>,
    labels: Vec<f32>,
    out: Vec<u8>,
    inbuf: Vec<u8>,
    acc: f32,
    speed: f32,
    paused: bool,
    error: Option<String>,
    cam: [f32; 3],
    cam_ready: bool,
    /// Camera is sliding to a newly followed player.
    cam_glide: bool,
    /// Followed player was alive last frame (a respawn glides instead of jumping).
    focus_alive: bool,
    /// Free camera easing toward this view (overview).
    cam_target: Option<[f32; 3]>,
    follow: Option<u32>,
    mouse: V2,
    want_split: bool,
    want_eject: bool,
    want_respawn: bool,
    strat_colors: Vec<u32>,
    sim_ms: f32,
    /// Replay mode: a fresh copy of the followed bot, fed the replayed
    /// observations so its "brain" can be inspected live.
    shadow: Option<(u32, Box<dyn Agent>)>,
    /// Watching bots, rewound: the live match, set aside (frozen) while its
    /// recording plays as a replay. `resume_live` puts it back as it was.
    live: Option<Box<PlayState>>,
}

thread_local! {
    static APP: RefCell<App> = RefCell::new(App::new());
}

fn with<R>(f: impl FnOnce(&mut App) -> R) -> R {
    APP.with(|a| f(&mut a.borrow_mut()))
}

impl App {
    fn new() -> Self {
        std::panic::set_hook(Box::new(|info| log(&format!("panic: {info}"))));
        App {
            mode: Mode::Idle,
            inst: Vec::with_capacity(32 * 1024),
            tmp: Vec::with_capacity(4096),
            labels: Vec::with_capacity(1024),
            out: Vec::new(),
            inbuf: Vec::new(),
            acc: 0.0,
            speed: 1.0,
            paused: false,
            error: None,
            cam: [6000.0, 6000.0, 0.5],
            cam_ready: false,
            cam_glide: false,
            focus_alive: false,
            cam_target: None,
            follow: None,
            mouse: V2::ZERO,
            want_split: false,
            want_eject: false,
            want_respawn: false,
            strat_colors: Vec::new(),
            sim_ms: 0.0,
            shadow: None,
            live: None,
        }
    }

    fn world(&self) -> Option<&World> {
        self.mode.world()
    }

    fn put(&mut self, s: String) -> usize {
        self.out = s.into_bytes();
        self.out.len()
    }

    fn reset_view(&mut self) {
        self.acc = 0.0;
        self.cam_ready = false;
        self.error = None;
        self.paused = false;
    }

    fn start_play(&mut self, seed: u64, roster: &str, think: u32, human: bool) -> Result<(), String> {
        let strategies = bots::parse_roster(roster)?;
        if strategies.is_empty() {
            return Err("the roster is empty".into());
        }
        self.live = None;
        let m = Match::with_bots(Config::default(), seed, &strategies, human.then_some("You"), think);
        let an = Analyzer::new(&m.info, m.world.cfg.tick_rate);
        self.strat_colors = m.info.iter().enumerate().map(|(i, p)| player_shade(strategy_color(&p.strategy), i)).collect();
        self.mode = Mode::Play(Box::new(PlayState { m, an }));
        self.follow = Some(0);
        self.speed = 1.0;
        self.reset_view();
        Ok(())
    }

    fn load_replay(&mut self, bytes: &[u8]) -> Result<(), String> {
        let data = ReplayData::decode(bytes)?;
        self.live = None;
        let sim = ReplaySim::new(&data);
        let an = Analyzer::new(&data.players, data.cfg.tick_rate);
        self.strat_colors = data.players.iter().enumerate().map(|(i, p)| player_shade(strategy_color(&p.strategy), i)).collect();
        self.follow = data.players.iter().position(|p| p.human).map(|i| i as u32);
        self.shadow = None;
        self.mode = Mode::Replay(Box::new(ReplayState {
            keyframes: vec![sim.clone()],
            pre: Some((sim.clone(), an)),
            sim,
            data,
            report: String::new(),
            an: None,
        }));
        self.speed = 1.0;
        self.reset_view();
        Ok(())
    }

    /// Runs the whole replay once in chunks: builds seek keyframes and the report.
    fn preprocess(&mut self, max_ticks: u32) -> f32 {
        let Mode::Replay(r) = &mut self.mode else { return 1.0 };
        let Some((sim, an)) = &mut r.pre else { return 1.0 };
        for _ in 0..max_ticks {
            if sim.done(&r.data) {
                break;
            }
            if let Err(e) = sim.step(&r.data) {
                self.error = Some(e);
                r.pre = None;
                return 1.0;
            }
            an.observe(&sim.world);
            if sim.world.tick % KEYFRAME_EVERY == 0 {
                r.keyframes.push(sim.clone());
            }
        }
        if sim.done(&r.data) {
            an.finalize(&sim.world);
            r.report = an.json_report();
            r.an = r.pre.take().map(|p| p.1);
            return 1.0;
        }
        sim.world.tick as f32 / r.data.end_tick.max(1) as f32
    }

    fn seek(&mut self, tick: u32) {
        let Mode::Replay(r) = &mut self.mode else { return };
        // The inspected bot must observe the new position even when paused.
        self.shadow = None;
        let tick = tick.min(r.data.end_tick);
        let cur = r.sim.world.tick;
        if tick < cur || tick - cur > KEYFRAME_EVERY {
            let k = ((tick / KEYFRAME_EVERY) as usize).min(r.keyframes.len() - 1);
            r.sim = r.keyframes[k].clone();
        }
        while r.sim.world.tick < tick {
            if let Err(e) = r.sim.step(&r.data) {
                self.error = Some(e);
                break;
            }
        }
        self.acc = 0.0;
    }

    /// Bots-only live game: set it aside and play its recording as a replay
    /// (seek, slow motion, brains). The replay ends exactly where the game stopped.
    fn rewind_live(&mut self) -> Result<(), String> {
        let Mode::Play(p) = &self.mode else { return Err("no live game".into()) };
        if p.m.info.iter().any(|i| i.human) {
            return Err("only a game of bots can be rewound".into());
        }
        let bytes = p.m.replay_bytes();
        let Mode::Play(p) = std::mem::replace(&mut self.mode, Mode::Idle) else { unreachable!() };
        if let Err(e) = self.load_replay(&bytes) {
            self.mode = Mode::Play(p);
            return Err(e);
        }
        self.live = Some(p);
        Ok(())
    }

    /// Back from a rewind: the live game continues from where it was set aside.
    fn resume_live(&mut self) -> Result<(), String> {
        let p = self.live.take().ok_or("nothing to resume")?;
        self.mode = Mode::Play(p);
        self.error = None;
        self.shadow = None;
        self.acc = 0.0;
        Ok(())
    }

    fn extend_live(&mut self) -> Result<(), String> {
        let Mode::Replay(r) = &mut self.mode else { return Err("not watching a replay".into()) };
        if r.data.players.iter().any(|p| p.human) {
            return Err("only bot matches can continue live".into());
        }
        let Some(an) = r.an.take() else { return Err("the replay is still being analyzed".into()) };
        // Continue from the replay's last tick.
        let mut sim = r.sim.clone();
        while !sim.done(&r.data) {
            sim.step(&r.data)?;
        }
        let mut world = sim.world;
        world.start_lives(10);
        let agents = r
            .data
            .players
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let spec = bots::Spec { kind: p.kind.clone(), label: p.strategy.clone(), genome: p.genome.clone() };
                bots::make_agent(&spec, r.data.seed ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            })
            .collect();
        let recorder = Recorder::resume(&r.data, world.cfg.clone());
        let m = Match::resume(world, r.data.players.clone(), agents, r.data.think_interval, recorder);
        self.mode = Mode::Play(Box::new(PlayState { m, an }));
        self.shadow = None;
        self.acc = 0.0;
        self.paused = false;
        Ok(())
    }

    fn tick_ms(&self) -> f32 {
        1000.0 / self.world().map_or(25, |w| w.cfg.tick_rate) as f32
    }

    fn advance(&mut self, dt: f32) -> u32 {
        let tick_ms = self.tick_ms();
        let mut n = 0;
        match &mut self.mode {
            Mode::Idle => {}
            Mode::Play(p) => {
                if self.paused {
                    return 0;
                }
                // Bots only (watching): playback speed applies, like in a replay.
                let watch = !p.m.info.iter().any(|i| i.human);
                let speed = if watch { self.speed } else { 1.0 };
                let max_n = (8.0 * speed).ceil() as u32;
                self.acc += dt.min(250.0) * speed;
                while self.acc >= tick_ms && n < max_n {
                    let target = V2::new(self.cam[0], self.cam[1]) + self.mouse * (1.0 / self.cam[2]);
                    if p.m.info.first().is_some_and(|i| i.human) {
                        let mut a = Action::toward(target).with_split(self.want_split).with_eject(self.want_eject);
                        a.respawn = self.want_respawn;
                        p.m.set_action(0, a);
                    }
                    self.want_split = false;
                    self.want_eject = false;
                    self.want_respawn = false;
                    p.m.step();
                    p.an.observe(&p.m.world);
                    self.acc -= tick_ms;
                    n += 1;
                }
                if n == max_n {
                    self.acc = 0.0;
                }
            }
            Mode::Replay(r) => {
                if self.paused || r.pre.is_some() || r.sim.done(&r.data) {
                    return 0;
                }
                self.acc += dt.min(250.0) * self.speed;
                while self.acc >= tick_ms && n < 2000 && !r.sim.done(&r.data) {
                    // Match::step staggers decisions by player before moving.
                    if let Some((f, agent)) = &mut self.shadow {
                        let w = &r.sim.world;
                        let player = &w.players[*f as usize];
                        let due = w.tick == player.spawn_tick || (w.tick + *f) % r.data.think_interval.max(1) == 0;
                        if Some(*f) == self.follow && player.alive && due {
                            agent.think(&w.observe(*f as usize));
                        }
                    }
                    if let Err(e) = r.sim.step(&r.data) {
                        self.error = Some(e);
                        self.paused = true;
                        break;
                    }
                    self.acc -= tick_ms;
                    n += 1;
                }
                if r.sim.done(&r.data) {
                    self.acc = 0.0;
                }
            }
        }
        n
    }

    fn color_of(&self, w: &World, owner: u32) -> u32 {
        let _ = w;
        self.strat_colors.get(owner as usize).copied().unwrap_or(0xffffff)
    }

    /// Build the draw list for a `vw` x `vh` pixel viewport.
    fn frame(&mut self, vw: f32, vh: f32, dt: f32) -> u32 {
        let alpha = if self.paused { 1.0 } else { (self.acc / self.tick_ms()).clamp(0.0, 1.0) };
        let mut inst = std::mem::take(&mut self.inst);
        let mut tmp = std::mem::take(&mut self.tmp);
        let mut labels = std::mem::take(&mut self.labels);
        inst.clear();
        tmp.clear();
        labels.clear();
        // Move the mode out so the camera (on self) can be updated while reading the world.
        let mode = std::mem::replace(&mut self.mode, Mode::Idle);
        if let Some(w) = mode.world() {
            // --- camera
            let focus = self.follow.filter(|&f| (f as usize) < w.players.len() && w.players[f as usize].alive);
            let was_alive = self.focus_alive;
            self.focus_alive = focus.is_some();
            if let Some(f) = focus {
                let pl = &w.players[f as usize];
                let (mut c, mut m) = (V2::ZERO, 0.0);
                for &i in &pl.cells {
                    let b = &w.bodies[i as usize];
                    c += b.prev.lerp(b.pos, alpha) * b.mass;
                    m += b.mass;
                }
                let half = w.view_half(f as usize);
                let target_scale = (vh / (2.0 * half.y)).max(vw / (2.0 * half.x));
                if !was_alive && self.cam_ready {
                    // Respawned (or the followed player came back): slide, don't jump.
                    self.cam_glide = true;
                }
                if m > 0.0 {
                    let c = c * (1.0 / m);
                    if self.cam_glide {
                        // Just switched to another player: slide over quickly
                        // (~90 ms time constant), then lock on.
                        let k = 1.0 - (-dt / 90.0).exp();
                        self.cam[0] += (c.x - self.cam[0]) * k;
                        self.cam[1] += (c.y - self.cam[1]) * k;
                        let px = ((c.x - self.cam[0]).abs() + (c.y - self.cam[1]).abs()) * self.cam[2];
                        if px < 1.0 {
                            self.cam_glide = false;
                        }
                    } else {
                        self.cam[0] = c.x;
                        self.cam[1] = c.y;
                    }
                }
                let k = if self.cam_ready { (dt * 0.004).min(1.0) } else { 1.0 };
                self.cam[2] += (target_scale - self.cam[2]) * k;
                self.cam_ready = true;
            } else if let Some(t) = self.cam_target {
                let k = 1.0 - (-dt / 140.0).exp();
                for j in 0..3 {
                    self.cam[j] += (t[j] - self.cam[j]) * k;
                }
                if ((t[0] - self.cam[0]).abs() + (t[1] - self.cam[1]).abs()) * self.cam[2] < 0.5 && (t[2] / self.cam[2] - 1.0).abs() < 0.002 {
                    self.cam = t;
                    self.cam_target = None;
                }
            } else if !self.cam_ready {
                let ws = w.cfg.world_size;
                self.cam = [ws * 0.5, ws * 0.5, vh / ws * 0.95];
                self.cam_ready = true;
            }
            let [cx, cy, s] = self.cam;
            let half = V2::new(vw * 0.5 / s, vh * 0.5 / s);
            let (lo, hi) = (V2::new(cx, cy) - half, V2::new(cx, cy) + half);

            // --- pellets (skip when they would be sub-pixel)
            if PELLET_R * s > 0.6 {
                let pad = V2::new(PELLET_R, PELLET_R);
                w.pellets.for_each(lo - pad, hi + pad, |p| {
                    inst.push(Inst { x: p.pos.x, y: p.pos.y, r: PELLET_R, c: PELLET_PALETTE[p.color as usize] | K_PELLET << 24, shape: ROUND });
                });
            }

            // --- bodies, sorted small to large so bigger cells cover smaller ones
            let pad = V2::new(w.grid.max_radius, w.grid.max_radius);
            w.grid.for_each(lo - pad, hi + pad, |i| {
                let b = &w.bodies[i];
                let p = b.prev.lerp(b.pos, alpha);
                if p.x + b.radius < lo.x || p.x - b.radius > hi.x || p.y + b.radius < lo.y || p.y - b.radius > hi.y {
                    return;
                }
                let (col, kind) = match b.kind {
                    Kind::Cell => {
                        let k = if Some(b.owner) == self.follow { K_FOCUS } else { K_CELL };
                        (self.color_of(w, b.owner), k)
                    }
                    Kind::Ejected => (self.color_of(w, b.owner), K_EJECT),
                    Kind::Virus => (0x55e37a, K_VIRUS),
                };
                // A freshly spawned virus grows in over one second instead of popping up.
                let mut vr = b.radius;
                if b.kind == Kind::Virus && b.merge_tick > 0 {
                    let age = (w.tick as f32 + alpha - (b.merge_tick - 1) as f32) / w.cfg.tick_rate as f32;
                    if age < 1.0 {
                        vr *= smoothstep(0.0, 1.0, age).max(0.05);
                    }
                }
                tmp.push((b.radius, Inst { x: p.x, y: p.y, r: vr, c: col | kind << 24, shape: ROUND }, b.owner, b.kind, i));
            });
            tmp.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(r, mut i, owner, kind, bi) in &tmp {
                if kind != Kind::Ejected {
                    i.shape = cell_shape(w, bi, alpha, (w.tick as f32 + alpha) / w.cfg.tick_rate as f32);
                }
                inst.push(i);
                let rpx = r * s;
                if kind == Kind::Cell && rpx > 12.0 {
                    labels.extend_from_slice(&[
                        (i.x - cx) * s + vw * 0.5,
                        (i.y - cy) * s + vh * 0.5,
                        rpx,
                        owner as f32,
                        r * r / 100.0, // mass = (r/10)^2
                        // where this player is steering its mouse, in screen pixels
                        (w.players[owner as usize].target.x - cx) * s + vw * 0.5,
                        (w.players[owner as usize].target.y - cy) * s + vh * 0.5,
                    ]);
                }
            }
        }
        self.mode = mode;
        let n = inst.len() as u32;
        self.inst = inst;
        self.tmp = tmp;
        self.labels = labels;
        n
    }

    fn hud(&self) -> String {
        let mut s = String::with_capacity(1024);
        let Some(w) = self.world() else {
            return "{\"mode\":\"idle\"}".into();
        };
        let (mode, end, ready) = match &self.mode {
            Mode::Play(_) => ("play", w.tick, true),
            Mode::Replay(r) => ("replay", r.data.end_tick, r.pre.is_none()),
            Mode::Idle => ("idle", 0, true),
        };
        let _ = write!(
            s,
            "{{\"mode\":\"{mode}\",\"tick\":{},\"end\":{end},\"rate\":{},\"ready\":{ready},\"paused\":{},\"speed\":{},\"follow\":{},\"bodies\":{},\"pellets\":{},\"cam_scale\":{:.4},\"sim_ms\":{:.3}",
            w.tick,
            w.cfg.tick_rate,
            self.paused,
            self.speed,
            self.follow.map_or(-1, |f| f as i64),
            w.bodies.len(),
            w.pellets.count,
            self.cam[2],
            self.sim_ms,
        );
        if let Some(f) = self.follow.map(|f| f as usize).filter(|&f| f < w.players.len()) {
            let p = &w.players[f];
            let rank = 1 + w.players.iter().filter(|o| o.mass > p.mass).count();
            let killer = p.last_eater.map(|k| json_string(&w.players[k as usize].name)).unwrap_or("null".into());
            let respawn = p.respawn_tick.saturating_sub(w.tick) as f32 / w.cfg.tick_rate as f32;
            let _ = write!(
                s,
                ",\"me\":{{\"alive\":{},\"mass\":{:.0},\"cells\":{},\"rank\":{rank},\"killer\":{killer},\"respawn_in\":{respawn:.1},\"kills\":{},\"pellets\":{}}}",
                p.alive,
                p.mass,
                p.cells.len(),
                p.stats.kills,
                p.stats.pellets
            );
        }
        let mut top: Vec<(usize, f32)> = w.players.iter().enumerate().filter(|p| p.1.alive).map(|(i, p)| (i, p.mass)).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        // Top 10, plus the human and the followed player wherever they are.
        let human = match &self.mode {
            Mode::Play(p) => p.m.info.iter().position(|i| i.human),
            Mode::Replay(r) => r.data.players.iter().position(|i| i.human),
            Mode::Idle => None,
        };
        let left = (0..w.players.len()).filter(|&i| !w.out_of_lives(i)).count();
        let live_ext = self.live.is_none() && matches!(&self.mode, Mode::Replay(r) if r.an.is_some() && !r.data.players.iter().any(|p| p.human));
        let _ = write!(
            s,
            ",\"alive\":{},\"players\":{},\"lives\":{},\"left\":{left},\"can_extend\":{live_ext}",
            top.len(),
            w.players.len(),
            w.cfg.max_lives
        );
        s.push_str(",\"lb\":[");
        let mut first = true;
        for (k, &(i, m)) in top.iter().enumerate() {
            if k < 10 || Some(i) == human || Some(i as u32) == self.follow {
                if !first {
                    s.push(',');
                }
                first = false;
                let _ = write!(s, "[{i},{m:.0},{}]", k + 1);
            }
        }
        s.push(']');
        if let (Some(h), Mode::Play(_)) = (human, &self.mode) {
            let p = &w.players[h];
            let killer = p.last_eater.map(|k| json_string(&w.players[k as usize].name)).unwrap_or("null".into());
            let killer_id = p.last_eater.map_or(-1, |k| k as i64);
            let life = w.tick.saturating_sub(p.spawn_tick) as f32 / w.cfg.tick_rate as f32;
            let _ = write!(
                s,
                ",\"human\":{{\"id\":{h},\"alive\":{},\"killer\":{killer},\"killer_id\":{killer_id},\"life\":{life:.1},\"kills\":{},\"deaths\":{}}}",
                p.alive, p.stats.kills, p.stats.deaths
            );
        }
        if let Some(e) = &self.error {
            let _ = write!(s, ",\"error\":{}", json_string(e));
        }
        s.push('}');
        s
    }

    fn names(&self) -> String {
        let info = match &self.mode {
            Mode::Play(p) => &p.m.info,
            Mode::Replay(r) => &r.data.players,
            Mode::Idle => return "[]".into(),
        };
        let w = self.world().unwrap();
        let mut s = String::from("[");
        for (i, p) in info.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"name\":{},\"strategy\":{},\"kind\":{},\"human\":{},\"color\":{},\"scolor\":{}}}",
                json_string(&p.name),
                json_string(&p.strategy),
                json_string(&p.kind),
                p.human,
                w.players[i].color,
                self.strat_colors[i]
            );
        }
        s.push(']');
        s
    }

    fn brain(&mut self) -> Option<String> {
        let f = self.follow?;
        match &mut self.mode {
            Mode::Play(p) => p.m.agents.get(f as usize)?.as_ref()?.inspect(),
            Mode::Replay(r) => {
                let info = r.data.players.get(f as usize)?;
                if self.shadow.as_ref().is_none_or(|s| s.0 != f) {
                    let spec = bots::Spec { kind: info.kind.clone(), label: info.strategy.clone(), genome: info.genome.clone() };
                    let mut agent = bots::make_agent(&spec, f as u64)?;
                    if r.sim.world.players[f as usize].alive {
                        agent.think(&r.sim.world.observe(f as usize));
                    }
                    self.shadow = Some((f, agent));
                }
                self.shadow.as_ref()?.1.inspect()
            }
            Mode::Idle => None,
        }
    }

    fn minimap(&mut self) -> usize {
        let mut v: Vec<f32> = Vec::new();
        if let Some(w) = self.world() {
            for (i, p) in w.players.iter().enumerate() {
                if p.alive {
                    v.extend_from_slice(&[p.center.x, p.center.y, p.mass, i as f32]);
                }
            }
        }
        self.out = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        v.len() / 4
    }

    fn pick(&self, px: f32, py: f32, vw: f32, vh: f32) -> i32 {
        let Some(w) = self.world() else { return -1 };
        let [cx, cy, s] = self.cam;
        let p = V2::new(cx + (px - vw * 0.5) / s, cy + (py - vh * 0.5) / s);
        let mut best: Option<(f32, u32)> = None;
        for b in &w.bodies {
            if b.kind == Kind::Cell && (b.pos - p).len2() < b.radius * b.radius && best.is_none_or(|x| b.radius > x.0) {
                best = Some((b.radius, b.owner));
            }
        }
        best.map_or(-1, |b| b.1 as i32)
    }
}

// ---- exports ---------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn in_buf(len: usize) -> *mut u8 {
    with(|a| {
        a.inbuf = vec![0; len];
        a.inbuf.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn out_ptr() -> *const u8 {
    with(|a| a.out.as_ptr())
}

/// Starts a game against the roster written into `in_buf` (e.g. "200" or
/// "hunter:40, radar:20"). Returns 1, or -(error length) with the message in out.
#[unsafe(no_mangle)]
pub extern "C" fn start_play(seed: u32, think: u32, human: u32) -> i32 {
    with(|a| {
        let spec = String::from_utf8_lossy(&std::mem::take(&mut a.inbuf)).into_owned();
        match a.start_play(seed as u64, &spec, think.max(1), human != 0) {
            Ok(()) => 1,
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Loads the replay previously written into `in_buf`. Returns 1 on success;
/// on failure the error text is in the out buffer (length returned negated).
#[unsafe(no_mangle)]
pub extern "C" fn load_replay() -> i32 {
    with(|a| {
        let bytes = std::mem::take(&mut a.inbuf);
        match a.load_replay(&bytes) {
            Ok(()) => 1,
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Switch from the running game to a replay of it.
#[unsafe(no_mangle)]
pub extern "C" fn watch_own_replay() -> i32 {
    with(|a| {
        let Mode::Play(p) = &a.mode else { return 0 };
        let bytes = p.m.replay_bytes();
        match a.load_replay(&bytes) {
            Ok(()) => 1,
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Encodes the running game's replay into the out buffer; returns its length.
#[unsafe(no_mangle)]
pub extern "C" fn save_replay() -> usize {
    with(|a| {
        let Mode::Play(p) = &a.mode else { return 0 };
        a.out = p.m.replay_bytes();
        a.out.len()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn preprocess(max_ticks: u32) -> f32 {
    with(|a| a.preprocess(max_ticks))
}

#[unsafe(no_mangle)]
pub extern "C" fn set_mouse(dx: f32, dy: f32) {
    with(|a| a.mouse = V2::new(dx, dy));
}

#[unsafe(no_mangle)]
pub extern "C" fn press_split() {
    with(|a| a.want_split = true);
}

#[unsafe(no_mangle)]
pub extern "C" fn press_eject() {
    with(|a| a.want_eject = true);
}

#[unsafe(no_mangle)]
pub extern "C" fn advance(dt_ms: f32, sim_ms: f32) -> u32 {
    with(|a| {
        a.sim_ms = sim_ms;
        a.advance(dt_ms)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn frame(vw: f32, vh: f32, dt_ms: f32) -> u32 {
    with(|a| a.frame(vw, vh, dt_ms))
}

#[unsafe(no_mangle)]
pub extern "C" fn inst_ptr() -> *const f32 {
    with(|a| a.inst.as_ptr() as *const f32)
}

#[unsafe(no_mangle)]
pub extern "C" fn label_ptr() -> *const f32 {
    with(|a| a.labels.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn label_count() -> u32 {
    with(|a| (a.labels.len() / LABEL_STRIDE) as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn cam_x() -> f32 {
    with(|a| a.cam[0])
}
#[unsafe(no_mangle)]
pub extern "C" fn cam_y() -> f32 {
    with(|a| a.cam[1])
}
#[unsafe(no_mangle)]
pub extern "C" fn cam_scale() -> f32 {
    with(|a| a.cam[2])
}
#[unsafe(no_mangle)]
pub extern "C" fn world_size() -> f32 {
    with(|a| a.world().map_or(12000.0, |w| w.cfg.world_size))
}

#[unsafe(no_mangle)]
pub extern "C" fn hud() -> usize {
    with(|a| {
        let s = a.hud();
        a.put(s)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn names() -> usize {
    with(|a| {
        let s = a.names();
        a.put(s)
    })
}

/// Analysis report JSON (live game: computed now; replay: from preprocessing).
#[unsafe(no_mangle)]
pub extern "C" fn report() -> usize {
    with(|a| {
        let s = match &mut a.mode {
            Mode::Play(p) => {
                p.an.finalize(&p.m.world);
                p.an.json_report()
            }
            Mode::Replay(r) => r.report.clone(),
            Mode::Idle => "{}".into(),
        };
        a.put(s)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn seek(tick: u32) {
    with(|a| a.seek(tick));
}

#[unsafe(no_mangle)]
pub extern "C" fn set_speed(s: f32) {
    with(|a| a.speed = s.clamp(0.05, 256.0));
}

#[unsafe(no_mangle)]
pub extern "C" fn set_paused(p: u32) {
    with(|a| a.paused = p != 0);
}

/// Follow a player (camera tracks it); -1 for a free camera.
/// The player at leaderboard place `rank` (1 = biggest, players alive), or -1.
#[unsafe(no_mangle)]
pub extern "C" fn player_at_rank(rank: u32) -> i32 {
    with(|a| {
        let Some(w) = a.world() else { return -1 };
        let mut top: Vec<(usize, f32)> = w.players.iter().enumerate().filter(|p| p.1.alive).map(|(i, p)| (i, p.mass)).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        rank.checked_sub(1).and_then(|r| top.get(r as usize)).map_or(-1, |t| t.0 as i32)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn follow(id: i32) {
    with(|a| {
        let next = if id < 0 { None } else { Some(id as u32) };
        if next.is_some() && next != a.follow && a.cam_ready {
            a.cam_glide = true;
        }
        a.follow = next;
        a.cam_target = None;
        if a.follow.is_none() {
            a.cam_ready = true;
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn pick(px: f32, py: f32, vw: f32, vh: f32) -> i32 {
    with(|a| a.pick(px, py, vw, vh))
}

/// Free camera: pan by a pixel delta.
#[unsafe(no_mangle)]
pub extern "C" fn pan(dx: f32, dy: f32) {
    with(|a| {
        a.cam_target = None;
        a.cam[0] -= dx / a.cam[2];
        a.cam[1] -= dy / a.cam[2];
    });
}

/// Free camera: zoom by `f` around pixel offset (ox, oy) from the screen center.
#[unsafe(no_mangle)]
pub extern "C" fn zoom(f: f32, ox: f32, oy: f32) {
    with(|a| {
        a.cam_target = None;
        let s0 = a.cam[2];
        let s1 = (s0 * f).clamp(0.02, 4.0);
        a.cam[0] += ox / s0 - ox / s1;
        a.cam[1] += oy / s0 - oy / s1;
        a.cam[2] = s1;
    });
}

/// Free camera that glides out to show the whole map.
#[unsafe(no_mangle)]
pub extern "C" fn overview(vw: f32, vh: f32) {
    with(|a| {
        let Some(ws) = a.world().map(|w| w.cfg.world_size) else { return };
        a.follow = None;
        a.cam_glide = false;
        a.cam_ready = true;
        a.cam_target = Some([ws * 0.5, ws * 0.5, vw.min(vh) / ws * 0.92]);
    });
}

/// Watching bots: pause the live game and replay what happened so far
/// (preprocess it like any replay). Returns 1, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn rewind_live() -> i32 {
    with(|a| match a.rewind_live() {
        Ok(()) => 1,
        Err(e) => -(a.put(e) as i32),
    })
}

/// Leave a rewind: the live game carries on. Returns 1, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn resume_live() -> i32 {
    with(|a| match a.resume_live() {
        Ok(()) => 1,
        Err(e) => -(a.put(e) as i32),
    })
}

/// Bot replay at its end: keep the match going live, with 10 lives per bot
/// from now on, until one player is left. Returns 1, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn extend_live() -> i32 {
    with(|a| match a.extend_live() {
        Ok(()) => 1,
        Err(e) => -(a.put(e) as i32),
    })
}

/// Human player: come back after being eaten (recorded in the replay).
#[unsafe(no_mangle)]
pub extern "C" fn respawn() {
    with(|a| a.want_respawn = true);
}

#[unsafe(no_mangle)]
pub extern "C" fn stop() {
    with(|a| {
        a.mode = Mode::Idle;
        a.live = None;
    });
}

/// JSON describing the followed bot's last decision, or 0 if none.
#[unsafe(no_mangle)]
pub extern "C" fn brain() -> usize {
    with(|a| match a.brain() {
        Some(s) => a.put(s),
        None => 0,
    })
}

/// Alive players as f32 quads (x, y, mass, id) in the out buffer; returns the count.
#[unsafe(no_mangle)]
pub extern "C" fn minimap() -> usize {
    with(|a| a.minimap())
}

// ---- training (see replay::train) ---------------------------------------
//
// Workers call `arena_run` / `arena_record` / `compare_run` on their own
// wasm instance; the page's instance holds the `Trainer`.

thread_local! {
    static TRAINER: RefCell<Option<train::Trainer>> = const { RefCell::new(None) };
}

fn input_text(a: &mut App) -> String {
    String::from_utf8_lossy(&std::mem::take(&mut a.inbuf)).into_owned()
}

/// Worker: plays the job in `in_buf`; scores (text) in out. Returns length, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn arena_run() -> i32 {
    with(|a| {
        let text = input_text(a);
        match train::Job::parse(&text).and_then(|j| j.run()) {
            Ok(s) => a.put(train::scores_to_text(&s)) as i32,
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Worker: replays the job in `in_buf` with recording; replay bytes in out.
#[unsafe(no_mangle)]
pub extern "C" fn arena_record() -> i32 {
    with(|a| {
        let text = input_text(a);
        match train::Job::parse(&text).and_then(|j| j.record()) {
            Ok(b) => {
                a.out = b;
                a.out.len() as i32
            }
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Page: new training run from the settings in `in_buf`. 1, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn train_new() -> i32 {
    with(|a| {
        let text = input_text(a);
        match train::Settings::parse(&text).and_then(train::Trainer::new) {
            Ok(t) => {
                TRAINER.with(|tr| *tr.borrow_mut() = Some(t));
                1
            }
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Page: job text for game `game` of generation `gen` into out; 0 if none.
#[unsafe(no_mangle)]
pub extern "C" fn train_job(g: u32, game: u32) -> usize {
    let job = TRAINER.with(|t| t.borrow().as_ref().and_then(|t| t.job(g, game as usize)).map(|j| j.to_text()));
    with(|a| job.map_or(0, |j| a.put(j)))
}

/// Page: scores (text in `in_buf`) for game `game` of the current generation.
/// 1 = that finished the generation, 0 = more games pending, negative = error.
#[unsafe(no_mangle)]
pub extern "C" fn train_submit(game: u32) -> i32 {
    with(|a| {
        let text = input_text(a);
        let r = train::scores_from_text(&text)
            .and_then(|s| TRAINER.with(|t| t.borrow_mut().as_mut().ok_or("no training".to_string())?.submit(game as usize, s)));
        match r {
            Ok(done) => done as i32,
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Page: the whole training state as JSON (see `Trainer::json`).
#[unsafe(no_mangle)]
pub extern "C" fn train_state() -> usize {
    let j = TRAINER.with(|t| t.borrow().as_ref().map_or("null".to_string(), |t| t.json()));
    with(|a| a.put(j))
}

/// Page: the champion as a genome file.
#[unsafe(no_mangle)]
pub extern "C" fn train_champion() -> usize {
    let j = TRAINER.with(|t| t.borrow().as_ref().map_or(String::new(), |t| t.champion_spec().to_text()));
    with(|a| a.put(j))
}

/// Page: the run's starting bot as a genome file (exact, unlike the JSON).
#[unsafe(no_mangle)]
pub extern "C" fn train_start() -> usize {
    let j = TRAINER.with(|t| t.borrow().as_ref().map_or(String::new(), |t| t.s.base.to_text()));
    with(|a| a.put(j))
}

/// Page: with random start weights, the strategy the run measures itself
/// against, as a genome file (empty otherwise).
#[unsafe(no_mangle)]
pub extern "C" fn train_reference() -> usize {
    let j = TRAINER.with(|t| t.borrow().as_ref().and_then(|t| t.reference.as_ref()).map_or(String::new(), |r| r.to_text()));
    with(|a| a.put(j))
}

// ---- the user's strategies, comparisons, saved runs ---------------------

/// Sets the user's strategies: genome texts in `in_buf`, separated by a line
/// `%%`. Returns how many, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn set_strategies() -> i32 {
    with(|a| {
        let text = input_text(a);
        let specs: Result<Vec<bots::Spec>, String> =
            text.split("\n%%\n").filter(|t| !t.trim().is_empty()).map(bots::Spec::from_text).collect();
        match specs {
            Ok(s) => {
                let n = s.len() as i32;
                bots::set_custom(s);
                n
            }
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Checks a genome text in `in_buf`; out: {"kind","label","genome":[..]} or the error.
#[unsafe(no_mangle)]
pub extern "C" fn parse_genome() -> i32 {
    with(|a| {
        let text = input_text(a);
        match bots::Spec::from_text(&text) {
            Ok(s) => {
                let g = s.genome.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
                let j = format!("{{\"kind\":{},\"label\":{},\"valid\":{},\"genome\":[{g}]}}", json_string(&s.kind), json_string(&s.label), bots::valid_name(&s.label));
                a.put(j) as i32
            }
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Every built-in strategy, tuned originals (`radar-base`) included:
/// JSON [[name, kind], ...] in out.
#[unsafe(no_mangle)]
pub extern "C" fn builtins() -> usize {
    with(|a| {
        let j = bots::presets()
            .iter()
            .filter_map(|n| bots::preset(n).map(|s| format!("[{},{}]", json_string(n), json_string(&s.kind))))
            .collect::<Vec<_>>()
            .join(",");
        a.put(format!("[{j}]"))
    })
}

/// Genome text of a preset or user strategy named in `in_buf`; 0 if unknown.
#[unsafe(no_mangle)]
pub extern "C" fn strategy_text() -> usize {
    with(|a| {
        let name = input_text(a);
        bots::preset(name.trim()).map_or(0, |s| a.put(s.to_text()))
    })
}

/// Worker: plays the comparison game in `in_buf`; per-strategy scores in out.
#[unsafe(no_mangle)]
pub extern "C" fn compare_run() -> i32 {
    with(|a| {
        let text = input_text(a);
        // Optional `curve=<from>,<every>` (ticks): also scored at shorter lengths.
        let curve = text.lines().find_map(|l| l.strip_prefix("curve=")).and_then(|v| {
            let (f, e) = v.split_once(',')?;
            Some((f.trim().parse::<u32>().ok()?, e.trim().parse::<u32>().ok()?))
        });
        let r = train::Compare::parse(&text).and_then(|c| match curve {
            Some((f, e)) => c.run_curve(f, e).map(|r| train::compare_curve_to_text(&r)),
            None => c.run().map(|r| train::compare_to_text(&r)),
        });
        match r {
            Ok(t) => a.put(t) as i32,
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Worker: records the comparison game in `in_buf`; replay bytes in out.
#[unsafe(no_mangle)]
pub extern "C" fn compare_record() -> i32 {
    with(|a| {
        let text = input_text(a);
        match train::Compare::parse(&text).and_then(|c| c.record()) {
            Ok(b) => {
                a.out = b;
                a.out.len() as i32
            }
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Page: the training run as text (to store and resume). 0 if none.
#[unsafe(no_mangle)]
pub extern "C" fn train_save() -> usize {
    let t = TRAINER.with(|t| t.borrow().as_ref().map(|t| t.save()));
    with(|a| t.map_or(0, |t| a.put(t)))
}

/// Page: continue a run saved with `train_save` (text in `in_buf`). 1, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn train_load() -> i32 {
    with(|a| {
        let text = input_text(a);
        match train::Trainer::load(&text) {
            Ok(t) => {
                TRAINER.with(|tr| *tr.borrow_mut() = Some(t));
                1
            }
            Err(e) => -(a.put(e) as i32),
        }
    })
}

/// Page: go back to the bot of generation `g` (see `Trainer::revert_to`). 1, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn train_revert(g: u32) -> i32 {
    let r = TRAINER.with(|t| t.borrow_mut().as_mut().ok_or("no training".to_string())?.revert_to(g));
    match r {
        Ok(()) => 1,
        Err(e) => -(with(|a| a.put(e)) as i32),
    }
}

/// Page: forget the training run.
#[unsafe(no_mangle)]
pub extern "C" fn train_clear() {
    TRAINER.with(|t| *t.borrow_mut() = None);
}

// ---- hidden units of the nets (see bots::units) ----------------------------

fn train_result(r: Result<i32, String>) -> i32 {
    match r {
        Ok(v) => v,
        Err(e) => -(with(|a| a.put(e)) as i32),
    }
}

/// Page: train one more hidden unit (between generations). The unit index + 1, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn train_add_unit() -> i32 {
    train_result(TRAINER.with(|t| t.borrow_mut().as_mut().ok_or("no training".to_string())?.add_unit().map(|j| j as i32 + 1)))
}

/// Page: prune hidden unit `j` (between generations). 1, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn train_prune_unit(j: u32) -> i32 {
    train_result(TRAINER.with(|t| t.borrow_mut().as_mut().ok_or("no training".to_string())?.prune_unit(j as usize).map(|_| 1)))
}

/// Page: a probe job (text) measuring the current bot's hidden units; 0 if not a net.
#[unsafe(no_mangle)]
pub extern "C" fn train_probe() -> usize {
    let p = TRAINER.with(|t| t.borrow().as_ref().and_then(|t| t.probe()).map(|p| p.to_text()));
    with(|a| p.map_or(0, |p| a.put(p)))
}

/// Page: a probe's result (text in `in_buf`). 1, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn train_set_effects() -> i32 {
    let text = with(input_text);
    train_result(TRAINER.with(|t| t.borrow_mut().as_mut().ok_or("no training".to_string())?.set_effects(&text).map(|_| 1)))
}

/// Worker: plays the probe job in `in_buf`; its result (text) in out. Length, or -(error length).
#[unsafe(no_mangle)]
pub extern "C" fn probe_run() -> i32 {
    with(|a| {
        let text = input_text(a);
        match train::Probe::parse(&text).and_then(|p| p.run()) {
            Ok(s) => a.put(s) as i32,
            Err(e) => -(a.put(e) as i32),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewind_preserves_live_match_and_bot_state() {
        let mut watch = App::new();
        let mut control = App::new();
        for app in [&mut watch, &mut control] {
            app.start_play(42, "hunter:4,random:3", 3, false).unwrap();
            for _ in 0..60 {
                app.advance(200.0);
            }
        }
        let end = control.world().unwrap().tick;
        let checksum = control.world().unwrap().checksum();
        watch.rewind_live().unwrap();
        while watch.preprocess(100) < 1.0 {}
        assert!(watch.error.is_none());
        watch.follow = Some(0);
        watch.seek(end - 50);
        assert!(watch.brain().is_some());
        watch.seek(end - 100);
        assert!(watch.shadow.is_none());
        watch.seek(end);
        assert_eq!(watch.world().unwrap().checksum(), checksum);
        watch.seek(0);
        watch.resume_live().unwrap();
        assert_eq!(watch.world().unwrap().tick, end);
        assert_eq!(watch.world().unwrap().checksum(), checksum);
        for _ in 0..20 {
            watch.advance(200.0);
            control.advance(200.0);
        }
        let (Mode::Play(a), Mode::Play(b)) = (&watch.mode, &control.mode) else { panic!() };
        assert_eq!(a.m.replay_bytes(), b.m.replay_bytes());
        assert!(watch.resume_live().is_err());
    }
}
