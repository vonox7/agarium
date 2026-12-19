# Agarium

**▶ Play in your browser: https://vonox7.github.io/agarium/**

An eat-or-be-eaten cell game (the agar-like genre) in Rust, built for speed and for
experimenting with AI strategies. One human against hundreds of bots, in the browser
via WebAssembly + WebGL2, plus a headless simulator for tournaments and genetic search.

## Quick start

```sh
./build.sh                 # wasm + TS bundle + CLI + sample replay -> dist/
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
| `crates/replay`  | `Match` runner, replay recording/playback, analysis/report. |
| `crates/cli`     | `agarium`: run, tournament, bench, verify, report, evolve, genes. |
| `crates/web`     | wasm module: game, replay viewer, camera, culling, draw list, report JSON. Raw `extern "C"` exports, no bindgen. |
| `web/src`        | TypeScript UI: WebGL2 renderer (1 instanced draw call), HUD, report charts, brain view. |

## Performance

* Fixed 25 Hz tick, counting-sort body grid rebuilt per tick, pellets stored in static buckets.
* 200 bots + 10k pellets: ~0.03 ms/tick sim-only, ~0.2 ms/tick including all AI (~170x real time on one core).
* Rendering: wasm writes 16-byte circle instances straight into linear memory, JS uploads that view, one `drawArraysInstanced`.

## Replays

A replay stores seed, all rules (`Config`), the roster (strategy + full genome per bot) and every
action *change*. Since the simulation is bit-deterministic (no platform math, no hash ordering, wasm == native),
re-simulating reproduces every tick; checksums every 10 s detect desyncs. Bots are not needed for playback, so
replays survive AI changes. The viewer pre-simulates once (~0.4 s for 4 minutes) to build keyframes for instant seeking
and the report. `agarium verify` checks a file natively.

## AI

Agents see exactly a human-sized viewport (`Observation`). On top, `bots::senses::Memory` gives what a human
remembers: map edges only once seen, other players seen in the last few seconds, virus positions.

Two separate ideas:

* An **algorithm** (`kind` in code) is the code that decides: `field`, `neural`, `radar`, `random`.
  Each has a named gene list.
* A **strategy** is one set of weights (a genome) for an algorithm. The `field` algorithm ships with three
  hand-made strategies; the nets ship with default weights. Gene overrides (`coward{threat=20}`) and
  `agarium evolve` create new strategies.

| algorithm | built-in strategies | idea |
|---|---|---|
| `field` | `hunter` (chases prey, splits onto it), `farmer` (eats food, avoids fights), `coward` (flees, hides under viruses) | weighted steering field: food, prey, threat, memory, virus, wall, hide, split-kill; virus shots (eject into a virus until it fires at a big enemy behind it) |
| `neural` | default weights | tiny MLP 13 → 6 → 4 (move x/y, split, eject) on the summed steering vectors + merge readiness (112 weights) |
| `radar` | default weights | MLP 36 → 8 → 4 (move x/y, split, eject) on an egocentric radar: 8 directions × {food, threat, prey, obstacle} + size, split shot, cells, merge ready (332 weights) |
| `random` | default | baseline |

`glutton` is accepted as an old name for `farmer`. Net genomes saved before the `eject` output (or the
`merge ready` input) existed load with zero weights there, so they behave exactly as before.

Rosters: `"200"` (default mix) or `"hunter:40, hunter{prey=6;threat=2}:20, radar@radar.genome:30, random:10"`.

```sh
agarium genes hunter                         # list genes, defaults and ranges
agarium run --bots 200 --minutes 5 --out game.agarium
agarium tournament --games 8 --minutes 4
agarium evolve --from radar --pop 24 --gens 30 --out radar.genome
agarium tournament --bots "radar:30, radar-evo@radar.genome:30, hunter:60, farmer:60"
```

`evolve` runs all candidates together in several parallel arenas per generation (all cores),
fitness = time-averaged mass. Because game outcomes are noisy, elites keep their score history and the
saved champion is the genome with the best *mean* over several evaluations. Always confirm a champion with a
`tournament` on other seeds.

### Adding a strategy

Implement `sim::Agent` (`think` → `Action`, optional `inspect` → JSON for the brain panel), add a gene list,
register it in `crates/bots/src/lib.rs` (`genes`, `preset`, `make_agent`). It is then usable in rosters, the web
menu, reports and `evolve`.

## Web UI

The start screen runs a live bot match in the background. From there:

- **Play** (mouse, `Space` split, `W` eject, `P` pause). When you are eaten, play again (`Enter`) or watch the
  bots (`F`) and jump back in later.
- **Watch a bot match**: a 4-minute recording. The camera follows the leader, one player, or the whole map; click any
  cell or leaderboard row to follow it and see its decision making live (steering field, net activations, radar).
  In the last minute, **Keep it going** continues the match live: every bot gets 10 lives and the last one left wins.
- **Open a replay** (`.agarium`, or drop it on the page). Your own games can be saved and watched from the menu.

The report (`R`) has KPIs, a strategy table, mass share over time, top players, who-ate-whom, the peak-mass
distribution, a sortable player table with sparklines, and the biggest players eaten (click to jump there).
Press `H` for the legend and `D` for performance numbers.
