/// A value that can be stored as a 32-bit word in replay headers.
pub trait Word: Copy {
    fn to_word(self) -> u32;
    fn from_word(w: u32) -> Self;
}
impl Word for f32 {
    fn to_word(self) -> u32 {
        self.to_bits()
    }
    fn from_word(w: u32) -> Self {
        f32::from_bits(w)
    }
}
impl Word for u32 {
    fn to_word(self) -> u32 {
        self
    }
    fn from_word(w: u32) -> Self {
        w
    }
}

macro_rules! config {
    ($($(#[$doc:meta])* $name:ident : $ty:ty = $def:expr),* $(,)?) => {
        /// Every gameplay constant. Stored by name in each replay, so a replay
        /// always re-simulates with the rules it was recorded with.
        #[derive(Clone, Debug, PartialEq)]
        pub struct Config { $($(#[$doc])* pub $name: $ty),* }

        impl Default for Config {
            fn default() -> Self { Config { $($name: $def),* } }
        }

        impl Config {
            pub fn to_words(&self) -> Vec<(&'static str, u32)> {
                vec![$((stringify!($name), Word::to_word(self.$name))),*]
            }
            /// Unknown names are ignored; missing names keep their defaults.
            pub fn set_word(&mut self, name: &str, w: u32) -> bool {
                match name {
                    $(stringify!($name) => { self.$name = Word::from_word(w); true })*
                    _ => false,
                }
            }
        }
    };
}

config! {
    world_size: f32 = 12_000.0,
    tick_rate: u32 = 25,
    pellet_count: u32 = 10_000,
    pellet_mass: f32 = 0.5,
    /// Pellets never spawn closer than this to the map edge.
    pellet_margin: f32 = 60.0,
    /// Pellet density ramps up over this distance from the margin.
    pellet_wall_fade: f32 = 600.0,
    pellet_spawn_per_tick: u32 = 40,
    virus_count: u32 = 30,
    virus_mass: f32 = 100.0,
    virus_feeds_to_split: u32 = 7,
    virus_shoot_speed: f32 = 1400.0,
    start_mass: f32 = 10.0,
    min_split_mass: f32 = 35.0,
    max_cells: u32 = 16,
    /// Split travel distance = max(split_min_dist, split_dist_factor * new_radius).
    split_dist_factor: f32 = 3.0,
    split_min_dist: f32 = 260.0,
    /// Freshly split cells pass through their siblings for this many ticks.
    split_noclip_ticks: u32 = 12,
    eject_cost: f32 = 16.0,
    eject_blob_mass: f32 = 13.0,
    min_eject_mass: f32 = 32.0,
    eject_speed: f32 = 1100.0,
    /// Per-tick multiplier applied to impulse velocity (splits, ejects, viruses).
    momentum_decay: f32 = 0.88,
    /// Eater mass must be >= this times the victim's mass.
    eat_ratio: f32 = 1.25,
    /// How far the victim must be covered: center distance < r_eater - r_victim * overlap.
    /// 0 = eaten as soon as its center is under the eater; 1/3 is agar.io
    /// (Ogar: eatDistance = R - r / 3), so the victim is mostly swallowed first.
    eat_overlap: f32 = 0.33,
    /// The same for touching a virus (bigger cells pop on it).
    virus_overlap: f32 = 0.4,
    virus_eat_ratio: f32 = 1.33,
    merge_base_secs: f32 = 20.0,
    merge_mass_secs: f32 = 0.02,
    /// While waiting to merge, siblings may sink into each other by up to this
    /// fraction of their combined radius (a subtle visual "pull")...
    merge_creep: f32 = 0.08,
    /// ...and over the last `merge_lead_secs` they visibly slide together.
    merge_lead_secs: f32 = 1.5,
    /// 1 = viruses only (re)spawn where no player can see them. Off by default:
    /// late in a game big players see most of the middle, so hidden spots are
    /// all near the edges. New viruses grow in on screen instead (renderer).
    virus_spawn_hidden: u32 = 0,
    /// New viruses keep this many radii clear of the edge of any cell big
    /// enough to pop on them, so a slow whale never finds one spawned right
    /// in its path (it would have no time to steer around it).
    virus_spawn_clear: f32 = 1.0,
    decay_per_sec: f32 = 0.002,
    decay_min_mass: f32 = 40.0,
    max_cell_mass: f32 = 22_500.0,
    respawn_ticks: u32 = 50,
    /// Lives per player (0 = unlimited). Deaths count from `lives_from_tick` on;
    /// a player out of lives stays dead, so the last one alive wins.
    max_lives: u32 = 0,
    lives_from_tick: u32 = 0,
    /// Cell speed = speed_k * radius^speed_exp (units per second). Agar.io
    /// (reverse-engineered): 86.05 / radius^0.45 per 40 ms tick.
    speed_k: f32 = 2150.0,
    speed_exp: f32 = -0.45,
    /// Visible half-height = view_base * (sum_radius / start_radius)^view_exp; width is 16:9.
    view_base: f32 = 750.0,
    view_exp: f32 = 0.4,
}

impl Config {
    #[inline]
    pub fn dt(&self) -> f32 {
        1.0 / self.tick_rate as f32
    }
}

#[inline]
pub fn mass_to_radius(mass: f32) -> f32 {
    mass.sqrt() * 10.0
}
