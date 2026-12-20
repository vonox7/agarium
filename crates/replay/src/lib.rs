//! Matches, replay recording/playback and post-game analysis.

pub mod analysis;
mod codec;
pub mod format;
mod game;
pub mod train;

pub use analysis::Analyzer;
pub use format::{CHECKSUM_EVERY, Entry, PlayerInfo, Recorder, ReplayData, ReplaySim};
pub use game::{Match, THINK_INTERVAL};
