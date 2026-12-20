//! Replay = seed + rules + roster + every player's action changes.
//!
//! Because the simulation is deterministic, re-running it with the logged
//! actions reproduces the whole game exactly, including every pellet. AI code
//! is not needed (or even present) at replay time, so strategies can change
//! freely without breaking old replays. State checksums are stored every few
//! seconds so a desync is detected right where it happens.
//!
//! File layout: `b"AGARIUM" 0x04`, u32 payload length, deflate(payload).

use crate::codec::{R, Reader, Writer};
use sim::{Action, Config, World};

const MAGIC: &[u8; 8] = b"AGARIUM\x04";
pub const CHECKSUM_EVERY: u32 = 250;

#[derive(Clone, Debug)]
pub struct PlayerInfo {
    pub name: String,
    /// Label used to group players in reports (e.g. "hunter", "hunter{prey=6}").
    pub strategy: String,
    /// Algorithm and parameters, so the UI can rebuild the agent to inspect it.
    pub kind: String,
    pub genome: Vec<f32>,
    pub human: bool,
    /// One life: never respawns (bots under test in training games).
    /// Stored in the same byte as `human` (bit 1), so older replays read as before.
    pub once: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub tick: u32,
    pub player: u32,
    pub action: Action,
}

#[derive(Clone, Debug)]
pub struct ReplayData {
    pub seed: u64,
    pub cfg: Config,
    pub think_interval: u32,
    pub players: Vec<PlayerInfo>,
    pub end_tick: u32,
    pub checksums: Vec<(u32, u64)>,
    pub entries: Vec<Entry>,
}

impl ReplayData {
    pub fn names(&self) -> Vec<String> {
        self.players.iter().map(|p| p.name.clone()).collect()
    }

    pub fn decode(bytes: &[u8]) -> R<ReplayData> {
        if bytes.len() < 12 || &bytes[..7] != &MAGIC[..7] {
            return Err("not a replay file (bad magic)".into());
        }
        if bytes[7] != MAGIC[7] {
            return Err("this replay was made by an older version of Agarium and can't be replayed with today's rules".into());
        }
        let payload = miniz_oxide::inflate::decompress_to_vec(&bytes[12..]).map_err(|e| format!("inflate: {e:?}"))?;
        let mut r = Reader::new(&payload);
        let seed = r.u64()?;
        let think_interval = r.var()? as u32;
        let mut cfg = Config::default();
        for _ in 0..r.var()? {
            let name = r.str()?;
            let w = r.u32()?;
            cfg.set_word(&name, w);
        }
        let mut players = Vec::new();
        for _ in 0..r.var()? {
            let (name, strategy, kind) = (r.str()?, r.str()?, r.str()?);
            let genome = (0..r.var()?).map(|_| r.u32().map(f32::from_bits)).collect::<R<Vec<f32>>>()?;
            let flags = r.u8()?;
            players.push(PlayerInfo { name, strategy, kind, genome, human: flags & 1 != 0, once: flags & 2 != 0 });
        }
        let end_tick = r.var()? as u32;
        let mut checksums = Vec::new();
        for _ in 0..r.var()? {
            checksums.push((r.var()? as u32, r.u64()?));
        }
        let n = r.var()? as usize;
        let stream = r.bytes(n)?;
        let entries = decode_stream(stream, players.len())?;
        Ok(ReplayData { seed, cfg, think_interval, players, end_tick, checksums, entries })
    }
}

fn decode_stream(stream: &[u8], n_players: usize) -> R<Vec<Entry>> {
    let mut r = Reader::new(stream);
    let mut last = vec![Action::default(); n_players];
    let mut out = Vec::new();
    let mut tick = 0u32;
    while !r.done() {
        tick += r.var()? as u32;
        let count = r.var()?;
        let mut player = 0u32;
        for k in 0..count {
            let d = r.var()? as u32;
            player = if k == 0 { d } else { player + d };
            let pl = last.get_mut(player as usize).ok_or("bad player index")?;
            let flags = r.u8()?;
            let tx = (pl.tx as i64 + r.zig()?) as i16;
            let ty = (pl.ty as i64 + r.zig()?) as i16;
            let action = Action { tx, ty, split: flags & 1 != 0, eject: flags & 2 != 0, respawn: flags & 4 != 0 };
            *pl = action;
            out.push(Entry { tick, player, action });
        }
    }
    Ok(out)
}

/// Builds the action stream while a match is played.
#[derive(Clone)]
pub struct Recorder {
    seed: u64,
    cfg: Config,
    think_interval: u32,
    players: Vec<PlayerInfo>,
    last: Vec<Action>,
    stream: Writer,
    last_tick: u32,
    checksums: Vec<(u32, u64)>,
    changed: Vec<u32>,
}

impl Recorder {
    /// Player `i` gets one life (see [`PlayerInfo::once`]).
    pub fn set_once(&mut self, i: usize) {
        self.players[i].once = true;
    }

    pub fn new(seed: u64, cfg: Config, think_interval: u32, players: Vec<PlayerInfo>) -> Self {
        let n = players.len();
        Recorder {
            seed,
            cfg,
            think_interval,
            players,
            last: vec![Action::default(); n],
            stream: Writer::default(),
            last_tick: 0,
            checksums: Vec::new(),
            changed: Vec::new(),
        }
    }

    /// Call right before `world.step(actions)`.
    pub fn record(&mut self, world: &World, actions: &[Action]) {
        let tick = world.tick;
        if tick % CHECKSUM_EVERY == 0 {
            self.checksums.push((tick, world.checksum()));
        }
        self.changed.clear();
        for (i, a) in actions.iter().enumerate() {
            if *a != self.last[i] {
                self.changed.push(i as u32);
            }
        }
        if self.changed.is_empty() {
            return;
        }
        let changed = std::mem::take(&mut self.changed);
        self.write_group(tick, changed.iter().map(|&i| (i, actions[i as usize])), changed.len());
        self.changed = changed;
    }

    /// Append one tick's action changes (players in ascending order).
    fn write_group(&mut self, tick: u32, items: impl Iterator<Item = (u32, Action)>, count: usize) {
        let w = &mut self.stream;
        w.var((tick - self.last_tick) as u64);
        w.var(count as u64);
        let mut prev = 0u32;
        for (k, (i, a)) in items.enumerate() {
            w.var(if k == 0 { i } else { i - prev } as u64);
            prev = i;
            let l = &mut self.last[i as usize];
            w.u8(a.split as u8 | (a.eject as u8) << 1 | (a.respawn as u8) << 2);
            w.zig(a.tx as i64 - l.tx as i64);
            w.zig(a.ty as i64 - l.ty as i64);
            // One-shot flags are cleared after the tick, mirror that here.
            *l = Action { split: false, eject: false, respawn: false, ..a };
        }
        self.last_tick = tick;
    }

    /// Continue recording after a finished replay: the new file holds the old
    /// game plus whatever comes next. `cfg` may add rules that only start later
    /// (such as `lives_from_tick`), so the old part still replays the same.
    pub fn resume(data: &ReplayData, cfg: Config) -> Self {
        let mut r = Recorder::new(data.seed, cfg, data.think_interval, data.players.clone());
        let mut i = 0;
        while i < data.entries.len() {
            let t = data.entries[i].tick;
            let j = i + data.entries[i..].iter().take_while(|e| e.tick == t).count();
            r.write_group(t, data.entries[i..j].iter().map(|e| (e.player, e.action)), j - i);
            i = j;
        }
        r.checksums = data.checksums.clone();
        r
    }

    /// Encode everything recorded so far; `end_tick` is the world's current tick.
    pub fn finish(&self, end_tick: u32) -> Vec<u8> {
        let mut w = Writer::default();
        w.u64(self.seed);
        w.var(self.think_interval as u64);
        let words = self.cfg.to_words();
        w.var(words.len() as u64);
        for (name, v) in words {
            w.str(name);
            w.u32(v);
        }
        w.var(self.players.len() as u64);
        for p in &self.players {
            w.str(&p.name);
            w.str(&p.strategy);
            w.str(&p.kind);
            w.var(p.genome.len() as u64);
            for g in &p.genome {
                w.u32(g.to_bits());
            }
            w.u8(p.human as u8 | (p.once as u8) << 1);
        }
        w.var(end_tick as u64);
        w.var(self.checksums.len() as u64);
        for &(t, h) in &self.checksums {
            w.var(t as u64);
            w.u64(h);
        }
        w.var(self.stream.buf.len() as u64);
        w.buf.extend_from_slice(&self.stream.buf);

        let mut out = Vec::with_capacity(w.buf.len() / 3);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(w.buf.len() as u32).to_le_bytes());
        out.extend_from_slice(&miniz_oxide::deflate::compress_to_vec(&w.buf, 6));
        out
    }
}

/// Re-simulates a replay. Cheap to clone, so viewers keep periodic clones as
/// keyframes for instant seeking.
#[derive(Clone)]
pub struct ReplaySim {
    pub world: World,
    actions: Vec<Action>,
    cursor: usize,
    ck_cursor: usize,
}

impl ReplaySim {
    pub fn new(data: &ReplayData) -> Self {
        ReplaySim {
            world: {
                let mut w = World::new(data.cfg.clone(), data.seed, &data.names());
                for (pl, info) in w.players.iter_mut().zip(&data.players) {
                    pl.manual_respawn = info.human || info.once;
                }
                w
            },
            actions: vec![Action::default(); data.players.len()],
            cursor: 0,
            ck_cursor: 0,
        }
    }

    pub fn done(&self, data: &ReplayData) -> bool {
        self.world.tick >= data.end_tick
    }

    /// Current action of every player (what they were steering toward).
    pub fn actions(&self) -> &[Action] {
        &self.actions
    }

    pub fn step(&mut self, data: &ReplayData) -> R<()> {
        let t = self.world.tick;
        while let Some(&(ct, h)) = data.checksums.get(self.ck_cursor) {
            if ct > t {
                break;
            }
            if ct == t && self.world.checksum() != h {
                return Err(format!("replay desync at tick {t}: simulation rules differ from the recording"));
            }
            self.ck_cursor += 1;
        }
        while let Some(e) = data.entries.get(self.cursor) {
            if e.tick != t {
                break;
            }
            self.actions[e.player as usize] = e.action;
            self.cursor += 1;
        }
        self.world.step(&self.actions);
        for a in &mut self.actions {
            a.split = false;
            a.eject = false;
            a.respawn = false;
        }
        Ok(())
    }
}
