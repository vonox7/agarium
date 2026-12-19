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
| `crates/replay`  | `Match` runner, replay recording/playback, analysis/report, training (`train.rs`: scoring, arenas, genetic search). |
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
| `neural` | default weights | tiny MLP 13 → 6 → 4 (move x/y, split, eject) on the summed steering vectors + merge readiness (112 weights) |
| `radar` | default weights | MLP 36 → 8 → 4 (move x/y, split, eject) on an egocentric radar: 8 directions × {food, threat, prey, obstacle} + size, split shot, cells, merge ready (332 weights) |
| `random` | default | baseline |

`glutton` is accepted as an old name for `farmer`.

Rosters (custom game): `"200"` (default mix) or `"hunter:40, hunter{prey=6;threat=2}:20, radar:30, random:10"`.

### Training

The **Training lab** (start screen → *Train a bot*) runs a genetic search:

* **A generation**: every candidate plays as a few copies among fixed opponents, in several games at once (one per
  worker). The unchanged starting bot plays along as a yardstick.
* **Score**: time alive, leaderboard place (top-heavy: 1st counts 1, 2nd ½, 3rd ⅓…) and size (share of the
  leader's mass), each divided by the opponents' average and mixed by adjustable weights. 1.0 = as good as an
  average opponent, so scores are comparable across generations.
* **Next generation**: elitism (best sixth) + tournament selection, uniform crossover, Gaussian mutation scaled to
  each gene's range. Game outcomes are noisy, so the **champion** is the genome with the best *mean* over at least
  two generations.
* The page shows score per generation (every candidate as a dot, to show the noise), each generation's score parts,
  how the champion's genes drift, and any training game can be replayed in the viewer. The champion downloads as a
  `.genome` text file.

Run sizes: Quick (~5 s on a 14-core laptop), Normal (~30 s), Long (minutes). The run is saved in the browser
after every generation, so a reload continues where it stopped.

The lab has three tabs:

* **Train**: the above. Save the champion under a name of your own.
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
  cell or leaderboard row to follow it and see its decision making live (steering field, net activations, radar).
  In the last minute, **Keep it going** continues the match live: every bot gets 10 lives and the last one left wins.
- **Train a bot**: the training lab (see Training).
- **Open a replay** (`.agarium`, or drop it on the page). Your own games can be saved and watched from the menu.

The report (`R`) has KPIs, a strategy table, mass share over time, top players, who-ate-whom, the peak-mass
distribution, a sortable player table with sparklines, and the biggest players eaten (click to jump there).
Press `H` for the legend and `D` for performance numbers.
