use crate::config::Config;
use crate::grid::Pellet;
use crate::math::V2;
use crate::world::{Action, Body, Kind, World};

/// An AI strategy. Called every few ticks for a living player; returns what
/// it wants to do. Implementations may keep any internal state they like.
///
/// Agents only ever see an [`Observation`], i.e. what a human would see on
/// screen, so strategies compete on equal terms with the human player.
pub trait Agent {
    fn think(&mut self, obs: &Observation) -> Action;

    /// Optional, for the UI: JSON describing the last decision
    /// (neural activations, steering terms...).
    fn inspect(&self) -> Option<String> {
        None
    }
}

/// A player's view of the world: its own cells plus everything inside its
/// viewport (which grows with its size, exactly like the human camera).
pub struct Observation<'a> {
    world: &'a World,
    pub me: u32,
    pub view_min: V2,
    pub view_max: V2,
}

impl World {
    pub fn observe(&self, player: usize) -> Observation<'_> {
        let half = self.view_half(player);
        let c = self.players[player].center;
        Observation { world: self, me: player as u32, view_min: c - half, view_max: c + half }
    }
}

impl<'a> Observation<'a> {
    pub fn tick(&self) -> u32 {
        self.world.tick
    }
    pub fn cfg(&self) -> &Config {
        &self.world.cfg
    }
    /// Normal (unboosted) move speed of a cell of this radius, units per second.
    pub fn speed(&self, radius: f32) -> f32 {
        self.world.speed(radius)
    }
    pub fn alive(&self) -> bool {
        self.world.players[self.me as usize].alive
    }
    pub fn my_mass(&self) -> f32 {
        self.world.players[self.me as usize].mass
    }
    /// Mass-weighted center of my cells.
    pub fn my_center(&self) -> V2 {
        self.world.players[self.me as usize].center
    }
    pub fn my_cells(&self) -> impl Iterator<Item = &'a Body> + '_ {
        let w = self.world;
        w.players[self.me as usize].cells.iter().map(move |&i| &w.bodies[i as usize])
    }
    /// How close my split cells are to being able to merge again:
    /// 0 = just split, 1 = can merge now (also 1 when not split at all).
    /// A human gets this from remembering when they split; bots read it here.
    pub fn my_merge_progress(&self) -> f32 {
        let tick = self.world.tick;
        let mut p = 1.0f32;
        if self.my_cell_count() < 2 {
            return p;
        }
        for b in self.my_cells() {
            if b.merge_tick > tick {
                let span = (b.merge_tick - b.split_tick).max(1) as f32;
                p = p.min((tick - b.split_tick.min(tick)) as f32 / span);
            }
        }
        p.clamp(0.0, 1.0)
    }
    pub fn my_cell_count(&self) -> usize {
        self.world.players[self.me as usize].cells.len()
    }
    #[inline]
    pub fn is_mine(&self, b: &Body) -> bool {
        b.kind == Kind::Cell && b.owner == self.me
    }
    /// Every other body (cells, ejected mass, viruses) at least partly in view.
    pub fn for_each_body(&self, f: impl FnMut(&'a Body)) {
        self.for_each_body_scaled(1.0, f);
    }
    /// Bodies in the central fraction of the view, including overlapping edges.
    pub fn for_each_body_scaled(&self, scale: f32, mut f: impl FnMut(&'a Body)) {
        let w = self.world;
        let pad = V2::new(w.grid.max_radius, w.grid.max_radius);
        let inset = (self.view_max - self.view_min) * (0.5 * (1.0 - scale.clamp(0.0, 1.0)));
        let (lo, hi) = (self.view_min + inset, self.view_max - inset);
        w.grid.for_each(lo - pad, hi + pad, |i| {
            let b = &w.bodies[i];
            if b.pos.x + b.radius >= lo.x
                && b.pos.x - b.radius <= hi.x
                && b.pos.y + b.radius >= lo.y
                && b.pos.y - b.radius <= hi.y
                && !(b.kind == Kind::Cell && b.owner == self.me)
            {
                f(b);
            }
        });
    }
    pub fn for_each_pellet(&self, f: impl FnMut(&'a Pellet)) {
        self.world.pellets.for_each(self.view_min, self.view_max, f);
    }
    /// Pellets in the middle of the view as `f(position, count)`: the view
    /// shrunk around its center to `scale` of its width and height. Near my
    /// center one by one, far away grouped into lumps (see
    /// [`crate::PelletGrid::for_each_lump`]).
    pub fn for_each_food_lump(&self, scale: f32, f: impl FnMut(V2, f32)) {
        let mid = (self.view_min + self.view_max) * 0.5;
        let half = (self.view_max - self.view_min) * (0.5 * scale);
        self.world.pellets.for_each_lump(mid - half, mid + half, self.my_center(), f);
    }
    #[inline]
    pub fn in_view(&self, p: V2) -> bool {
        p.x >= self.view_min.x && p.x <= self.view_max.x && p.y >= self.view_min.y && p.y <= self.view_max.y
    }
    /// World edges currently on screen: [left x, top y, right x, bottom y].
    /// This is the only way an agent learns where the map ends.
    pub fn visible_edges(&self) -> [Option<f32>; 4] {
        let ws = self.world.cfg.world_size;
        let (lo, hi) = (self.view_min, self.view_max);
        [
            (lo.x <= 0.0).then_some(0.0),
            (lo.y <= 0.0).then_some(0.0),
            (hi.x >= ws).then_some(ws),
            (hi.y >= ws).then_some(ws),
        ]
    }
}

