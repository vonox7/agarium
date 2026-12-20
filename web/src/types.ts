// Types for the wasm module's raw exports and the JSON it produces.
// Keep in sync with crates/web/src/lib.rs and crates/replay/src/analysis.rs.

declare global {
  /** Set by build.sh: appended to the worker and wasm URLs so a deploy never mixes versions. */
  const BUILD_ID: string;
}

/** Pointers are byte offsets into `memory`; strings/JSON come back via `out_ptr()` + returned length. */
export interface AgariumExports {
  memory: WebAssembly.Memory;
  in_buf(len: number): number;
  out_ptr(): number;
  /** roster spec must be written to in_buf first; 1 = ok, negative = -(error length) */
  start_play(seed: number, think: number, human: number): number;
  /** 1 = ok, negative = -(error message length) */
  load_replay(): number;
  watch_own_replay(): number;
  save_replay(): number;
  /** Re-simulates up to `maxTicks`; returns progress 0..1 (1 = done). */
  preprocess(maxTicks: number): number;
  set_mouse(dx: number, dy: number): void;
  press_split(): void;
  press_eject(): void;
  advance(dtMs: number, simMs: number): number;
  /** Builds the draw list; returns the instance count (48 bytes each at inst_ptr). */
  frame(width: number, height: number, dtMs: number): number;
  inst_ptr(): number;
  label_ptr(): number;
  label_count(): number;
  cam_x(): number;
  cam_y(): number;
  cam_scale(): number;
  world_size(): number;
  hud(): number;
  names(): number;
  report(): number;
  brain(): number;
  minimap(): number;
  seek(tick: number): void;
  set_speed(s: number): void;
  set_paused(p: number): void;
  follow(id: number): void;
  pick(px: number, py: number, vw: number, vh: number): number;
  pan(dx: number, dy: number): void;
  zoom(f: number, ox: number, oy: number): void;
  /** Free camera gliding out to the whole map. */
  overview(vw: number, vh: number): void;
  /** Human player: respawn after being eaten. */
  respawn(): void;
  /** Bot replay at its end: continue live with 10 lives each. 1 = ok, negative = -(error length). */
  extend_live(): number;
  rewind_live(): number;
  resume_live(): number;
  stop(): void;
  // ---- training (workers) ----
  /** Job text in in_buf; scores text in out. Length, or -(error length). */
  arena_run(): number;
  /** Job text in in_buf; replay bytes in out. */
  arena_record(): number;
  /** A plain bot match recording; replay bytes in out. */
  // ---- training (page) ----
  /** Settings text in in_buf. 1 = ok, negative = -(error length). */
  train_new(): number;
  /** Job text for (generation, game) in out; 0 = none. */
  train_job(gen: number, game: number): number;
  /** Scores text in in_buf. 1 = generation finished, 0 = more pending, negative = error. */
  train_submit(game: number): number;
  train_state(): number;
  train_champion(): number;
  train_start(): number;
  train_reference(): number;
  player_at_rank(rank: number): number;
  train_revert(g: number): number;
  train_add_unit(): number;
  train_prune_unit(j: number): number;
  train_probe(): number;
  train_set_effects(): number;
  probe_run(): number;
  /** Run as text (to resume later); 0 = none. */
  train_save(): number;
  /** Saved run text in in_buf. 1 = ok, negative = -(error length). */
  train_load(): number;
  train_clear(): void;
  // ---- the user's strategies ----
  /** Genome texts in in_buf, separated by a line `%%`. Count, or -(error length). */
  set_strategies(): number;
  /** Genome text in in_buf; JSON {kind, label, valid, genome} in out, or -(error length). */
  parse_genome(): number;
  /** Built-in strategies, tuned originals (`radar-base`) included: JSON [[name, kind], ...] in out. */
  builtins(): number;
  /** Name in in_buf; genome text in out (0 = unknown). */
  strategy_text(): number;
  /** Worker: comparison game text in in_buf; per-strategy scores in out. */
  compare_run(): number;
  compare_record(): number;
}

/** A strategy the user trained or imported. `text` is its genome file. */
export interface MyStrategy {
  name: string;
  kind: string;
  text: string;
  /** What it was trained from, and its champion score then. */
  from?: string;
  score?: number;
  saved: number;
}

/** [life, place, size] relative to the opponents' average, then the same raw. */
export type Score6 = [number, number, number, number, number, number];

export interface TrainGen {
  /** The current bot as it played this generation. */
  center: Score6;
  best: Score6;
  mean: Score6;
  worst: Score6;
  start: Score6;
  /** Fitness totals: center, best trial, mean of trials, worst trial, start. */
  t: [number, number, number, number, number];
  /** How far the update moved the bot (root mean square, in 0..1 gene units). */
  step: number;
  /** Genes that entered this generation, before its update. */
  champ: number[];
  /** Every candidate's score (center first, then the trial changes). */
  totals: number[];
  /** Hidden units trained this generation (1 = on). */
  active: number[];
  /** Cosine between the directions from the even and the odd games (null: unknown). */
  agree: number | null;
  /** Size of the trial changes this generation. */
  sigma: number;
  /** Share of the step direction that is signal, not luck (0..1; the step was scaled by it). Null: unknown (older runs). */
  signal: number | null;
}

export interface TrainState {
  gen: number;
  gens: number;
  pop: number;
  games: number;
  copies: number;
  ticks: number;
  kind: string;
  label: string;
  weights: [number, number, number];
  /** [name, min, max, default] */
  genes: [string, number, number, number][];
  start: number[];
  /** Started from random weights: the strategy's own genome (the yardstick), else null. */
  ref: number[] | null;
  /** The current bot (after the last update). */
  current: number[];
  /** Size of the trial changes. */
  sigma: number;
  /** Started from random weights; tests also measure it against the unchanged strategy. */
  random: boolean;
  /** Signal thresholds: below = mostly luck, above = clear. */
  agreeLow: number;
  agreeHigh: number;
  /** Hidden units trained now (nets; 1 = on). */
  active: number[];
  /** Last measured effect of each hidden unit in play, and its average output. */
  effects: { gen: number; effect: number[]; mean: number[] } | null;
  history: TrainGen[];
}

export interface PlayerMeta {
  name: string;
  strategy: string;
  kind: string;
  human: boolean;
  /** 0xBBGGRR */
  color: number;
  scolor: number;
}

export interface Hud {
  mode: 'idle' | 'play' | 'replay';
  /** Players alive / in the game. */
  alive: number;
  players: number;
  /** Lives per player (0 = unlimited) and players not yet out of lives. */
  lives: number;
  left: number;
  /** Replay of a bot match that can continue live. */
  can_extend: boolean;
  tick: number;
  end: number;
  rate: number;
  ready: boolean;
  paused: boolean;
  speed: number;
  follow: number;
  bodies: number;
  pellets: number;
  cam_scale: number;
  me?: { alive: boolean; mass: number; cells: number; rank: number; killer: string | null; respawn_in: number; kills: number; pellets: number };
  /** [player id, mass, rank]: the top 10, plus the human and the followed player. */
  lb: [number, number, number][];
  /** Play mode with a human: their state, even while the camera follows someone else. */
  human?: { id: number; alive: boolean; killer: string | null; killer_id: number; life: number; kills: number; deaths: number };
  error?: string;
}

export interface StrategyStats {
  name: string;
  count: number;
  avg_mass: number;
  avg_peak: number;
  best_peak: number;
  kills: number;
  deaths: number;
  avg_life_s: number;
  pellets_per_min: number;
  mass_share: number;
  /** per sample, share * 1000 */
  share_series: number[];
}

export interface AgentStats {
  id: number;
  name: string;
  strategy: string;
  human: boolean;
  peak: number;
  avg_mass: number;
  alive_pct: number;
  kills: number;
  deaths: number;
  longest_life_s: number;
  pellets: number;
  cells_eaten: number;
  mass_eaten: number;
  splits: number;
  ejects: number;
  virus_pops: number;
  /** mass per sample */
  series: number[];
  [key: string]: number | string | boolean | number[];
}

export interface Report {
  ticks: number;
  tick_rate: number;
  sample_every: number;
  strategies: StrategyStats[];
  /** strategies x strategies, row-major, row ate column */
  kill_matrix: number[];
  agents: AgentStats[];
  /** [tick, killer id, victim id, victim's peak mass in the life that ended] */
  kill_feed: [number, number, number, number][];
}

export interface BrainNet {
  type: 'net';
  inputs: string[];
  outputs: string[];
  /** The five arrows (food, danger, prey, virus, wall) as x, y pairs; their gains are y[0..5]. */
  arrowNames: string[];
  arrows: number[];
  /** The direction they add up to (unit). */
  dir: [number, number];
  x: number[];
  h: number[];
  y: number[];
  /** genome: W1 (nh x ni), b1, W2 (no x nh), b2 */
  g: number[];
  ni: number;
  nh: number;
  no: number;
}

export interface BrainField {
  type: 'field';
  /** [name, x, y, weight] */
  terms: [string, number, number, number][];
  dir: [number, number];
  split: boolean;
  threatened: boolean;
  walls: number;
}

export interface BrainRadar {
  type: 'radar';
  sectors: number;
  channels: string[];
  globals: string[];
  /** Names of the 15 features each direction is scored on. */
  features: string[];
  heads: string[];
  headInputs: string[];
  /** Sensed values: channel-major (channel * sectors + sector), then globals. */
  x: number[];
  /** Hidden activations, direction-major (sector * nh + unit). */
  h: number[];
  /** Score and share (softmax) per direction. */
  score: number[];
  p: number[];
  /** Where it goes: the share-weighted blend of the directions. */
  dir: [number, number];
  /** Split unit. */
  y: number[];
  g: number[];
  nf: number;
  nh: number;
  na: number;
}

export interface BrainPursuit {
  type: 'pursuit';
  target: 'food' | 'prey' | 'virus' | 'split';
  food: number[];
  dir: [number, number];
  lead: number;
  split: boolean;
}

export type Brain = BrainPursuit | BrainNet | BrainField | BrainRadar;

export interface ReportActions {
  follow: ((id: number) => void) | null;
  seek: ((tick: number, id: number) => void) | null;
}
