use crate::format::{PlayerInfo, Recorder};
use sim::{Action, Agent, Config, V2, World};

/// How a bot's "hand" moves its mouse. Bots decide where they *want* the
/// cursor; the cursor then travels there like a skilled human's would: a
/// critically damped spring (fast start, smooth landing) with a top speed
/// measured in screen widths per second. Split/eject presses wait until the
/// cursor roughly points where the bot aimed, like a human aiming first.
#[derive(Clone, Copy, Debug)]
pub struct MouseModel {
    /// Spring stiffness (rad/s); ~1/omega is the reaction time constant.
    pub omega: f32,
    /// Maximum cursor speed in screen widths per second.
    pub max_screens_per_sec: f32,
    /// Longest a split/eject press waits for the aim (ticks).
    pub max_aim_wait: u32,
    /// Turn the model off (bots set the cursor instantly, as before).
    pub enabled: bool,
}

impl Default for MouseModel {
    fn default() -> Self {
        MouseModel { omega: 14.0, max_screens_per_sec: 3.0, max_aim_wait: 8, enabled: true }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Cursor {
    /// Cursor offset from the player's centre (world units), and its velocity.
    off: V2,
    vel: V2,
    /// What the bot wants.
    intent: Action,
    split: bool,
    eject: bool,
    wait: u32,
}

/// Ticks between two decisions of a bot (25 ticks = 1 s): 160 ms, about a
/// human's reaction time. Bots are staggered over the ticks, so each tick
/// a quarter of them think. Training, lab tests and the live game's default
/// all use it, so bots are trained under the conditions they play in.
pub const THINK_INTERVAL: u32 = 4;

/// A live game: world + agents + recorder. The human (if any) has no agent;
/// its action is set from outside each tick via [`Match::set_action`].
pub struct Match {
    pub world: World,
    pub agents: Vec<Option<Box<dyn Agent>>>,
    pub actions: Vec<Action>,
    pub info: Vec<PlayerInfo>,
    pub think_interval: u32,
    pub recorder: Recorder,
    pub mouse: MouseModel,
    cursors: Vec<Cursor>,
}

impl Match {
    pub fn new(cfg: Config, seed: u64, roster: Vec<(PlayerInfo, Option<Box<dyn Agent>>)>, think_interval: u32) -> Self {
        let (info, agents): (Vec<_>, Vec<_>) = roster.into_iter().unzip();
        let n = info.len();
        let names: Vec<String> = info.iter().map(|p| p.name.clone()).collect();
        let mut world = World::new(cfg.clone(), seed, &names);
        for (pl, i) in world.players.iter_mut().zip(&info) {
            pl.manual_respawn = i.human || i.once;
        }
        Match {
            actions: vec![Action::default(); info.len()],
            recorder: Recorder::new(seed, cfg, think_interval, info.clone()),
            world,
            agents,
            info,
            think_interval: think_interval.max(1),
            mouse: MouseModel::default(),
            cursors: vec![Cursor::default(); n],
        }
    }

    /// Continue a game from a world state (e.g. the end of a replay), recording into `recorder`.
    pub fn resume(world: World, info: Vec<PlayerInfo>, agents: Vec<Option<Box<dyn Agent>>>, think_interval: u32, recorder: Recorder) -> Self {
        let n = info.len();
        Match {
            actions: world.players.iter().map(|p| Action::toward(p.center)).collect(),
            recorder,
            world,
            agents,
            info,
            think_interval: think_interval.max(1),
            mouse: MouseModel::default(),
            cursors: vec![Cursor::default(); n],
        }
    }

    /// Standard roster: optional human at index 0, then one bot per strategy entry.
    pub fn with_bots(cfg: Config, seed: u64, specs: &[bots::Spec], human: Option<&str>, think_interval: u32) -> Self {
        let mut roster: Vec<(PlayerInfo, Option<Box<dyn Agent>>)> = Vec::new();
        if let Some(name) = human {
            let info = PlayerInfo { name: name.to_string(), strategy: "human".into(), kind: "human".into(), genome: vec![], human: true, once: false };
            roster.push((info, None));
        }
        let mut counts: Vec<(String, u32)> = Vec::new();
        for (i, s) in specs.iter().enumerate() {
            // Name bots after what they run: "hunter 3", "neural 12"...
            let n = match counts.iter_mut().find(|c| c.0 == s.label) {
                Some(c) => {
                    c.1 += 1;
                    c.1
                }
                None => {
                    counts.push((s.label.clone(), 1));
                    1
                }
            };
            let agent = bots::make_agent(s, seed ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let info = PlayerInfo { name: format!("{} {n}", s.label), strategy: s.label.clone(), kind: s.kind.clone(), genome: s.genome.clone(), human: false, once: false };
            roster.push((info, agent));
        }
        Match::new(cfg, seed, roster, think_interval)
    }

    /// Player `i` gets one life: once eaten it stays out (call before the first step).
    pub fn set_once(&mut self, i: usize) {
        self.info[i].once = true;
        self.world.players[i].manual_respawn = true;
        self.recorder.set_once(i);
    }

    /// Every living bot thinks now and its cursor already points where it
    /// wants (for a game continued from a copied world, so no bot first
    /// steers toward a stale or default target).
    pub fn think_all(&mut self) {
        for (i, agent) in self.agents.iter_mut().enumerate() {
            let Some(agent) = agent else { continue };
            let pl = &self.world.players[i];
            if !pl.alive {
                continue;
            }
            let a = agent.think(&self.world.observe(i));
            let half = self.world.view_half(i);
            let mut want = a.target() - pl.center;
            want.x = want.x.clamp(-half.x, half.x);
            want.y = want.y.clamp(-half.y, half.y);
            self.cursors[i] = Cursor { off: want, intent: a, split: a.split, eject: a.eject, ..Cursor::default() };
            self.actions[i] = Action::toward(pl.center + want);
        }
    }

    pub fn set_action(&mut self, player: usize, a: Action) {
        self.actions[player] = a;
    }

    pub fn step(&mut self) {
        let tick = self.world.tick;
        let k = self.think_interval;
        for (i, agent) in self.agents.iter_mut().enumerate() {
            let Some(agent) = agent else { continue };
            let pl = &self.world.players[i];
            if !pl.alive {
                continue;
            }
            let cur = &mut self.cursors[i];
            let born = tick == pl.spawn_tick;
            // Staggered thinking spreads AI cost evenly over ticks; newborns think at once.
            if born || (tick + i as u32) % k == 0 {
                let obs = self.world.observe(i);
                let a = agent.think(&obs);
                if born {
                    *cur = Cursor::default();
                }
                cur.intent = a;
                // Each think replaces the wish: a split still waiting for the
                // aim is dropped when the bot no longer wants it (it may be
                // fleeing by now), and kept (still waiting) when it does.
                if !(a.split || a.eject) {
                    cur.wait = 0;
                }
                cur.split = a.split;
                cur.eject = a.eject;
            }
            self.actions[i] = if self.mouse.enabled {
                move_cursor(cur, &self.mouse, &self.world, i)
            } else {
                let a = Action { split: cur.split, eject: cur.eject, ..cur.intent };
                cur.split = false;
                cur.eject = false;
                a
            };
        }
        self.recorder.record(&self.world, &self.actions);
        self.world.step(&self.actions);
        for a in &mut self.actions {
            a.split = false;
            a.eject = false;
            a.respawn = false;
        }
    }

    pub fn replay_bytes(&self) -> Vec<u8> {
        self.recorder.finish(self.world.tick)
    }
}

/// Advance one bot's cursor by one tick and turn it into the action the
/// simulation sees.
fn move_cursor(cur: &mut Cursor, m: &MouseModel, w: &World, p: usize) -> Action {
    let pl = &w.players[p];
    let half = w.view_half(p);
    // A mouse can't leave the screen.
    let mut want = cur.intent.target() - pl.center;
    want.x = want.x.clamp(-half.x, half.x);
    want.y = want.y.clamp(-half.y, half.y);
    let vmax = m.max_screens_per_sec * 2.0 * half.x;
    const SUB: u32 = 4;
    let h = w.cfg.dt() / SUB as f32;
    for _ in 0..SUB {
        let acc = (want - cur.off) * (m.omega * m.omega) - cur.vel * (2.0 * m.omega);
        cur.vel += acc * h;
        let sp2 = cur.vel.len2();
        if sp2 > vmax * vmax {
            cur.vel = cur.vel * (vmax / sp2.sqrt());
        }
        cur.off += cur.vel * h;
    }
    // Press split/eject once the cursor points (roughly) where the bot aimed.
    let mut press = (false, false);
    if cur.split || cur.eject {
        let (a, b) = (cur.off, want);
        let aligned = a.dot(b) > 0.95 * (a.len() * b.len()) || (a - b).len() < 0.1 * b.len().max(40.0);
        cur.wait += 1;
        if aligned || cur.wait > m.max_aim_wait {
            press = (cur.split, cur.eject);
            cur.split = false;
            cur.eject = false;
            cur.wait = 0;
        }
    }
    let ws = w.cfg.world_size;
    let t = pl.center + cur.off;
    Action::toward(V2::new(t.x.clamp(0.0, ws), t.y.clamp(0.0, ws))).with_split(press.0).with_eject(press.1)
}
