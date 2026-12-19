//! Deterministic simulation core. No I/O, no clocks, no hash-ordered
//! containers and no platform math: the same inputs produce bit-identical
//! worlds on native and wasm, which is what makes action-log replays work.

mod agent;
mod config;
mod grid;
mod math;
mod rng;
mod world;

pub use agent::{Agent, Observation};
pub use config::{Config, Word, mass_to_radius};
pub use grid::{BodyGrid, Pellet, PelletGrid};
pub use math::V2;
pub use rng::Rng;
pub use world::{
    Action, Body, Event, Kind, NO_OWNER, PELLET_COLORS, Player, PlayerStats, World, hsv, player_color, split_reach,
};
