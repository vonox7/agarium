# Agarium

**▶ Play in your browser: https://vonox7.github.io/agarium/**

An eat-or-be-eaten cell game (the agar-like genre) in Rust, built for speed and for
experimenting with AI strategies. One human against hundreds of bots, and a training lab that
evolves new strategies, all in the browser via WebAssembly + WebGL2.

## Quick start

```sh
./build.sh                 # wasm + TS bundle -> dist/
bunx serve dist            # or: python3 -m http.server -d dist
bun run typecheck          # strict TypeScript check of web/src
cargo test --release       # includes the replay determinism test
```

Pushing to `main` deploys `dist/` to GitHub Pages (`.github/workflows/pages.yml`;
enable Pages with source "GitHub Actions" in the repo settings).

## Layout

| Crate / dir      | What it is |
|------------------|------------|
| `crates/sim`     | Deterministic simulation: world, physics, eating, splitting, viruses, spatial grids, `Agent` trait, `Observation`. No deps but `libm`. |
| `crates/bots`    | Strategies + genomes, shared perception with memory. |
| `crates/replay`  | `Match` runner, replay recording/playback, analysis/report, training (`train.rs`: scoring, arenas, evolution strategy). |
| `crates/web`     | wasm module: game, replay viewer, camera, culling, draw list, report JSON, training exports. Raw `extern "C"` exports, no bindgen. |
| `web/src`        | TypeScript UI: WebGL2 renderer (1 instanced draw call), HUD, report charts, brain view, training lab, worker pool. |

## Performance

* Fixed 25 Hz tick, counting-sort body grid rebuilt per tick, pellets stored in static buckets.
* 200 bots + 10k pellets: ~0.03 ms/tick sim-only, ~0.2 ms/tick including all AI (~170x real time on one core).
* Rendering: wasm writes 16-byte circle instances straight into linear memory, JS uploads that view, one `drawArraysInstanced`.
* Headless games (training, recordings) run in Web Workers, one wasm instance each, so they use every core
  without shared memory (no special server headers needed). Wasm runs at about 80–85% of native speed per core
  (measured in Chrome, Safari, Node and Bun); a 2-minute game with 220 bots takes ~0.9 s, and 10 workers give ~8x.

## Replays

A replay stores seed, all rules (`Config`), the roster (strategy + full genome per bot) and every
action *change*. Since the simulation is bit-deterministic (no platform math, no hash ordering, wasm == native),
re-simulating reproduces every tick; checksums every 10 s detect desyncs. Bots are not needed for playback, so
replays survive AI changes. The viewer pre-simulates once (~0.4 s for 4 minutes) to build keyframes for instant seeking
and the report. `cargo test` checks that recorded games replay exactly.

## AI

Agents see exactly a human-sized viewport (`Observation`). On top, `bots::senses::Memory` gives what a human
remembers: map edges only once seen, other players seen in the last few seconds, virus positions.

Two separate ideas:

* An **algorithm** (`kind` in code) is the code that decides: `field`, `neural`, `radar`, `random`.
  Each has a named gene list.
* A **strategy** is one set of weights (a genome) for an algorithm. The `field` algorithm ships with three
  hand-made strategies; the nets ship with default weights. Gene overrides (`coward{threat=20}`) and
  the training lab create new strategies.

| algorithm | built-in strategies | idea |
|---|---|---|
| `field` | `hunter` (chases prey, splits onto it), `farmer` (eats food, avoids fights), `coward` (flees, hides under viruses) | weighted steering field: food, prey, threat, memory, virus, wall, hide, split-kill; virus shots (eject into a virus until it fires at a big enemy behind it) |
| `neural` | default weights | tiny MLP 13 → 6 → 4 (move x/y, split, eject) on the summed steering vectors (food, danger, all edible cells, viruses, walls) + size, prey strength and merge readiness; no hand-made split check (112 weights) |
| `radar` | default weights | Egocentric radar (8 directions × {food, threat, prey, obstacle} + size, cells, merge ready); one shared net (15 → 6 → 1) scores each direction from what is ahead, beside and behind it, and the bot steers along the softmax blend; linear split and eject units, no hand-made split check (114 weights) |
| `random` | default | baseline |

`glutton` is accepted as an old name for `farmer`.

Rosters (custom game): `"200"` (default mix) or `"hunter:40, hunter{prey=6;threat=2}:20, radar:30, random:10"`.

### Training

The **Training lab** (start screen → *Train a bot*) runs an evolution strategy. A game can't be differentiated,
so there is no backpropagation; the gradient is *estimated* from games instead:

* **A generation**: the current bot, 12 pairs of small opposite changes to it (+e / −e; 24 pairs for the nets)
  and the unchanged starting bot all play the same games, a few copies each among fixed opponents, one game per
  worker.
* **Score**: time alive, leaderboard place (top-heavy: 1st counts 1, 2nd ½, 3rd ⅓…) and size (share of the
  leader's mass), each divided by the opponents' average and mixed by adjustable weights.
* **Update**: both halves of a pair played the very same games, so their difference cancels most of the luck.
  The differences (as ranks) weighted by their directions give the gradient estimate; Adam steps the bot along
  it. Genes are scaled to 0..1 by their ranges. The ranks are taken per score part within each game: the place
  part is extremely heavy-tailed (one game's sd is ~2.3× its mean, vs 0.01 for time alive), so by raw value a
  single lucky game would decide.
* **Radar** is built to be trainable: one small shared net scores each of the 8 directions from 15 features (each
  channel ahead, beside and behind, plus 3 globals; 6 tanh units, 114 weights in all), and the bot steers along the
  softmax-weighted blend. The same weights judge every direction, and the blend makes the direction change smoothly
  with every weight. (The first design summed sectors into x/y through tanh units, which saturated: the direction
  snapped to compass points, weight changes did nothing, and training only made it worse.)

**Measuring progress**: before the first generation (the *baseline*) and every 5 generations (and on pause),
the current bot and the run's unchanged starting bot, 20 of each, play 24 fresh games (seeds never used in
training) among the built-ins, compared game by game. That test is the lab's progress line (every game a dot), with ±2 standard
errors. The baseline is the starting bot against itself, so its ± range shows what luck alone looks like.
Clicking a generation shows its test per part: time alive, typical leaderboard place (from the top-heavy
average) and size as a share of the leader's mass. The in-training score (current bot vs the 3 start bots inside
the training games) is not shown: most bots in those games are near-copies of the current bot, so the start bot
is judged in a crowd that drifts with training. That number is noisy and runs low (hunter showed 0.94× there
while the fresh test showed 1.37×).

**Going back**: the evolution strategy never undoes a step, so a run of unlucky steps can make the bot worse.
When a test is more than 2 combined standard errors below the best test so far, training goes back to that
generation's bot (`Trainer::revert_to`, momentum dropped) and continues from there. The baseline counts as 1.0,
so a bad first stretch goes back to the starting bot.

**Cliffs**: neural's split unit used to sit just below its threshold; +0.08 on one bias (2–3 steps) switched on
"split whenever prey is near" and cost 15% (0.85× in fresh games), which is what the first generations kept
doing. Its output bias now leaves a margin (play is identical: the default never splits either way).

**Proposing a better built-in**: when the latest test is clearly better (≥ +3% and more than 2.5 standard
errors above 1.0) for a run started from a built-in with the default weights, *Propose as the new built-in*
opens GitHub with a new file `crates/bots/presets/<name>/<date>-x<score>.genome` ready to commit as a pull
request. `build.rs` embeds the newest file per folder as that built-in's genome. After 40 generations (lab
settings, 48 fresh games each): hunter 1.37×, neural 1.14×, radar 1.13×, farmer 1.10×, coward 1.08× the
built-in it started from, all more than 4 standard errors above 1.0.

The lab has three tabs:

* **Train**: the above. Save the current bot under a name of your own.
* **Compare**: any strategies, built-in or yours, as equal groups of bots in the same games (4–32 games, all
  workers), scored like training against the average player, with ± ranges so you can tell luck from skill.
  Any game can be replayed.
* **My strategies**: saved and imported bots (stored in the browser as genome texts). Play against one,
  compare it, train it further, download it, or copy a share link (`#s=name~kind~genes`, the genes as
  base64 float32) that adds it for whoever opens it. Your strategies also appear in the custom game roster.

### Adding a strategy

Implement `sim::Agent` (`think` → `Action`, optional `inspect` → JSON for the brain panel), add a gene list,
register it in `crates/bots/src/lib.rs` (`genes`, `preset`, `make_agent`). It is then usable in rosters, the web
menu, reports and training.

## Web UI

The start screen runs a live bot match in the background. From there:

- **Play** (mouse, `Space` split, `W` eject, `P` pause). When you are eaten, play again (`Enter`) or watch the
  bots (`F`) and jump back in later.
- **Watch a bot match**: a fresh 4-minute match, simulated in a worker in about 2 seconds. The camera follows the leader, one player, or the whole map; click any
  cell or leaderboard row to follow it and see its decision making live (steering field, net activations, radar);
  `↑`/`↓` follow the next bigger / smaller player on the leaderboard.
  In the last minute, **Keep it going** continues the match live: every bot gets 10 lives and the last one left wins.
- **Train a bot**: the training lab (see Training), full screen; the background match pauses while it is open
  or training runs. `←`/`→` step through generations (`Shift`: ±5, one test apart), `Home`/`End`.
- **Open a replay** (`.agarium`, or drop it on the page). Your own games can be saved and watched from the menu.

The report (`R`) has KPIs, a strategy table, mass share over time, top players, who-ate-whom, the peak-mass
distribution, a sortable player table with sparklines, and the biggest players eaten (click to jump there).
Press `H` for the legend and `D` for performance numbers.
