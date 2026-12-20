# Agarium

**▶ Play in your browser: https://vonox7.github.io/agarium/**

An eat-or-be-eaten cell game (the agar-like genre) in Rust, built for speed and for
experimenting with AI strategies. One human against hundreds of bots, and a training lab that
evolves new strategies, all in the browser via WebAssembly + WebGL2.

## Screenshots

<img width="1728" height="821" alt="image" src="https://github.com/user-attachments/assets/f24b5f5d-a6e4-4d4b-9d04-e24c8989602d" />

<img width="1728" height="882" alt="image" src="https://github.com/user-attachments/assets/c0ec26a1-f95c-487b-9242-33750468527d" />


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
| `crates/bots`    | Strategies + genomes, shared perception (one pass over the view per think). |
| `crates/replay`  | `Match` runner, replay recording/playback, analysis/report, training (`train.rs`: scoring, arenas, evolution strategy). |
| `crates/web`     | wasm module: game, replay viewer, camera, culling, draw list, report JSON, training exports. Raw `extern "C"` exports, no bindgen. |
| `web/src`        | TypeScript UI: WebGL2 renderer (1 instanced draw call), HUD, report charts, brain view, training lab, worker pool. |

## Performance

* Fixed 25 Hz tick, counting-sort body grid rebuilt per tick, pellets stored in static buckets.
* 200 bots + 10k pellets: ~0.03 ms/tick sim-only, ~0.2 ms/tick including all AI (~170x real time on one core).
* Rendering: wasm writes 16-byte circle instances straight into linear memory, JS uploads that view, one `drawArraysInstanced`.
* Headless games (training, recordings) run in Web Workers, one wasm instance each, so they use every core
  without shared memory (no special server headers needed). Wasm runs at about 80–85% of native speed per core
  (measured in Chrome, Safari, Node and Bun). A 2-minute training game (~200 bots) takes ~0.45 s training hunter and
  ~0.67 s training radar in Chrome on an M4 Pro; a lab generation (12 games on 13 workers) ~0.7 s / ~1.0 s.
* Bot thinking is most of a game. Bots think every 4 ticks (160 ms, `replay::THINK_INTERVAL`, staggered so a quarter
  think each tick). Each think reads the view once, food only in its middle half and every 2nd think (staggered
  too), far food in lumps, and only the senses the bot uses (`bots::senses::Perception`). The lab's tests run at
  low priority alongside training instead of pausing it.

## Replays

A replay stores seed, all rules (`Config`), the roster (strategy + full genome per bot) and every
action *change*. Since the simulation is bit-deterministic (no platform math, no hash ordering, wasm == native),
re-simulating reproduces every tick; checksums every 10 s detect desyncs. Bots are not needed for playback, so
replays survive AI changes. The viewer pre-simulates once (~0.4 s for 4 minutes) to build keyframes for instant seeking
and the report. `cargo test` checks that recorded games replay exactly.

## AI

Agents see exactly a human-sized viewport (`Observation`) and remember nothing between thinks (except the
`tracker`, see below): a map edge counts only while it is on screen. `bots::senses::Perception` reads the view
once per think (bodies copied into a list; food read in the middle half of the view, far-away food in lumps of a
grid bucket or block at its centroid, read every 2nd think; the pellets near the bot are measured again from
where it is on the think in between) and computes only the senses the bot uses.

A bot's split waits until its cursor points where it aimed (`MouseModel`). Each think replaces that wish: a
split still waiting is dropped when the next think no longer wants it (before, ~10% of all bot splits went off
after the bot had stopped wanting them, some while fleeing).

Two separate ideas:

* An **algorithm** (`kind` in code) is the code that decides: `field`, `tracker`, `neural`, `radar`, `random`.
  Each has a named gene list.
* A **strategy** is one set of weights (a genome) for an algorithm. The `field` algorithm ships with three
  hand-made strategies; the nets ship with default weights. Gene overrides (`coward{threat=20}`) and
  the training lab create new strategies.

| algorithm | built-in strategies | idea |
|---|---|---|
| `field` | `hunter` (chases prey, splits onto it), `farmer` (eats food, avoids fights), `coward` (flees, hides under viruses) | weighted steering field: food, prey, threat, virus, wall, hide, split-kill |
| `tracker` | `tracker` (the hunter's weights + motion) | the field bot plus **motion**: it remembers where the cells it saw were at its last think, so every cell in view has a velocity. Threats count where they are or where they will be in `threat_ahead` seconds, whichever is worse; prey is chased (and split at) where it will be in `prey_ahead` seconds; a threat pushes `1 + approach × closing` times as hard (closing: its speed toward me, -1..1). With all three at 0 it plays exactly like the hunter |
| `neural` | default weights | arrow-gain net: steers along seven arrows (food, danger, edible cells, viruses, walls, hide under a virus, sidestep across the danger toward open space), each times a gain from a tiny MLP 17 → 6 → 7 gains + split. Its inputs don't depend on direction (arrow lengths, how danger lines up with prey/food/walls, size, merge readiness, threat/prey in split reach and their size, raw danger, cells, split shot), so it behaves the same whichever way it faces. Splits go for the best prey in split reach (164 weights) |
| `radar` | default weights | Egocentric radar (8 directions × {food, threat, prey, obstacle} + size, cells, merge ready); one shared net (15 → 6 → 1) scores each direction from what is ahead, beside and behind it, and the bot steers along the softmax blend; linear split unit (globals, most prey, most threat, split shot), splits go for the best prey in split reach (109 weights). Threats are judged against each of its cells; a cell its biggest cell can eat is prey even if it threatens a small piece |
| `random` | default | baseline |

`glutton` is accepted as an old name for `farmer`.

**Bots don't eject (`W`).** Only the human can. Ejecting made training too complicated, so it was taken out
of every bot: the nets' eject output, the random bot's `eject_prob` and the field bots' virus shots
(`virus_shot`: eject into a virus until it fires a new virus at a big enemy behind it). Old genomes still load;
the removed weights are dropped. **TODO: add ejecting back once the bots are well trained without it** (as a new
output that starts silent, like the split unit, so trained weights keep playing the same).

**Tuned built-ins**: a genome file in `crates/bots/presets/<name>/` (from the lab's *Propose as the new built-in*)
becomes that built-in: `radar` now runs the tuned genome. The hand-made original keeps playing as `radar-base`;
both are in the default mix and have their own checkbox in the custom game.

**Slack genes** (`threat_slack`, `prey_slack`, last in every gene list but `random`'s): margins on the eat rule.
A cell counts as a threat from `1.25 × (1 − threat_slack)` times my cell's mass, and as prey only up to
`1 / (1.25 × (1 + prey_slack))` of my biggest cell: cells grow and shrink while a bot closes in, and 25–60% of
deaths are to an eater just past 1.25×. Both start at 0 (exactly the rule, so every built-in plays as before;
older genomes, share links and saved runs get them at 0) and are trained like any gene. Measured (32 games,
10 bots per variant against the unchanged bot): neural gains with `prey_slack = 0.25` (1.20 vs 1.02) and
`threat_slack = 0.2` (1.14), radar-base with `prey_slack = 0.25` (1.18 vs 1.08), hunter and tracker with
`threat_slack = 0.2` (+0.1, noisy); farmer, coward and the tuned radar change within noise.

**Prey** is judged per cell, so the pieces of a player who hit a virus (or split) are each edible prey. The field
bots value the best prey by the edible mass of its whole cluster (a popped player's 16 pieces count together), not
just the one cell. Radar still uses the strongest single prey per direction: summing them cost the tuned radar ~10%
(its weights were trained on the old input), so that change waits for a retrain.

**Motion** (`tracker`, measured natively: 64 games, 20 of each among 120 default-mix bots, one life): tracker 1.13x ±
0.08 the hunter in the same games; prediction alone (`approach=0`) 1.22x ± 0.12, approach alone 1.06x ± 0.09.
Judging threats *only* where they will be was much worse (0.65 vs hunter 0.81 against the average player): cells
have no inertia, so one moving away can turn back at once. Hence "where it is or will be, whichever is worse", and
`threat_ahead` 1 s already costs again.

**Split shot** (nets): both nets now get "a split now would land" (`bots::senses::split_target`: the biggest cell a
split half can eat within 85% of the jump) and always split at that prey, not along their move. Wiring it in by hand
like the hunter's split check made both nets worse (neural 1.02 vs 1.13, radar-base 1.05 vs 1.13 against the average
player): with one life, splitting costs more than it gains. So it starts at weight 0 and training decides. Old
genomes keep every weight (the new inputs and arrows start at 0).

**Default mix**: every built-in strategy (each `-base` included) gets the same number of bots, ±1. The custom game
has a checkbox per strategy (all on by default) and one opponent count, spread evenly over the checked ones.

Rosters (training, comparisons, tests): `"200"` (default mix) or `"hunter:40, hunter{prey=6;threat=2}:20, radar:30, random:10"`;
a bare number in a list adds that many default-mix bots (`"radar:20, radar-base:20, 120"`).

### Training

The **Training lab** (start screen → *Train a bot*) runs an evolution strategy. A game can't be differentiated,
so there is no backpropagation; the gradient is *estimated* from games instead:

* **A generation**: the current bot, 12 pairs of small opposite changes to it (+e / −e; 24 pairs for the nets)
  and the unchanged starting bot all play the same games, one game per worker. Bots under test are about 25% of
  each game (2 copies per candidate for field bots, 1 for the nets); the other 75% are the normal default mix,
  so the bot does not mostly learn to beat near-copies of itself.
* **Score**: life (ln(1 + mass/10) averaged over the whole game, 0 from the first death on; it replaced time alive, which was 1.0 for 80-90% of radar and coward candidates), leaderboard place (top-heavy: 1st counts 1, 2nd ½, 3rd ⅓…) and size (share of the
  leader's mass), each divided by the opponents' average and mixed by adjustable weights. **Only the first life
  counts**: bots under test never respawn (dying is final, every part is 0 from then on), and opponents, who do
  respawn so the map stays full, stop scoring when first eaten. (With respawns, time alive was ~98% for everyone
  and told nothing.)
* **Update**: both halves of a pair played the very same games, so their difference cancels most of the luck.
  Ties (many candidates live the whole game) share their average rank; ranked by position, +e used to rank
  below its -e twin on every tie (75% of radar pairs tie on time alive), a made-up direction that also inflated
  the agreement between game halves.
  The differences (as ranks) weighted by their directions give the gradient estimate; Adam steps the bot along
  it. Genes are scaled to 0..1 by their ranges. The ranks are taken per score part within each game: the place
  part is extremely heavy-tailed (one game's sd is ~2.3× its mean, vs 0.01 for time alive), so by raw value a
  single lucky game would decide.
* **Radar** is built to be trainable: one small shared net scores each of the 8 directions from 15 features (each
  channel ahead, beside and behind, plus 3 globals; 6 tanh units, 108 weights in all), and the bot steers along the
  softmax-weighted blend. The same weights judge every direction, and the blend makes the direction change smoothly
  with every weight. (The first design summed sectors into x/y through tanh units, which saturated: the direction
  snapped to compass points, weight changes did nothing, and training only made it worse.)

**Signal-scaled steps**: every game gives its own direction; the step follows their average. Its signal share
(1 - spread of the games' directions / games / squared length of the average, at least 0: positive-part
James-Stein) scales each step, so a generation that is mostly luck barely moves the bot (`shrink = 0` turns it off).
Typical shares: neural ~0.5, radar ~0.4, coward ~0.25, hunter often 0. The lab's *signal* shows it.

**Trend**: one test has about ±0.05 of luck while training gains ~1% per 5 generations, so the test line alone looks
random. The chart draws a trend: a local linear fit at every generation, each test weighted by 1/se² and by closeness
(Gaussian, lastGen/6 generations, 8..40), with its own ±2 standard errors and slope; it restarts after going back.

**Measuring progress**: before the first generation (the *baseline*) and every 5 generations (and on pause),
the current bot and the run's unchanged starting bot, 20 of each (one life each), play 24 fresh games (seeds never used in
training) among 120 bots of the default mix, compared game by game. That test is the lab's progress line (every game a dot), with ±2 standard
errors. The baseline is the starting bot against itself, so its ± range shows what luck alone looks like.
Clicking a generation shows its test per part: time alive, typical leaderboard place (from the top-heavy
average) and size as a share of the leader's mass. The in-training score (current bot vs the 3 start bots inside
the training games) is not shown: most bots in those games are near-copies of the current bot, so the start bot
is judged in a crowd that drifts with training. That number is noisy and runs low (hunter showed 0.94× there
while the fresh test showed 1.37×).

**Going back**: the evolution strategy never undoes a step, so a run of unlucky steps can make the bot worse.
The best of many noisy tests is mostly a lucky one, so going back compares smoothed values: each earlier test
averaged with its neighbors, the current bot by its last two tests. When those are more than 2.5 combined
standard errors below the best, training goes back to that generation's bot (`Trainer::revert_to`, momentum
dropped, its hidden units restored) and continues from there. The baseline counts as exactly 1.0, so a bad first
stretch goes back to the starting bot. (Before this, comparing one test with the single best test sent runs back
every 30 or so generations for nothing.)

**Signal**: each generation the games are split into even and odd halves, and the cosine between the two
directions they give is stored (`agree`). Near 0, the step follows game luck. Measured split-half (24 games):
untuned hunter at sigma 0.05 gives +0.79; the tuned coward at 0.05 gives -0.22 (no signal: it sits at an
optimum, small changes barely matter) but +0.63 at 0.3; neural gives +0.57 at its start but -0.10 after 60
generations at 0.015 (+0.85 at 0.05). With `auto_sigma` (the lab's default), the trial size grows 1.3x
every 5 generations while the average agreement is below 0.15 and shrinks 0.85x above 0.5, within 0.5x..8x the
setting. It is stored per generation, so older generations replay exactly.

**Neural redesign** (measured natively, 80 generations, 48 fresh test games, gain over the run's start). The first
neural read the arrows' x and y parts as separate inputs (13 -> 6 -> move x, move y, split): it learned "steer along
x" and "steer along y" as separate skills, and never got better than its hand-wired start: 0.96-1.03x, before and
after the speed-ups, at sigma 0.015 or 0.05 and 1x or 3x the step size; its score inside the training games stayed
flat too (hunter's rose 0.91 to 1.10x the opponents, 1.49x in the fresh test). Six decision inputs (threat/prey
reach and size, raw danger, cells) and steering by the outputs before tanh did not help either (1.025 +- 0.005,
5 seeds). The arrow-gain design (same arrows, gains from direction-free inputs, so rotating the scene rotates the
move exactly and nothing about directions is learned) gained 1.101 +- 0.019 over 5 seeds (1.07, 1.12, 1.07, 1.17,
1.08), ahead of the old design on every seed (paired +0.07, p ~ 0.05); its hand-wired start was already 1.06 +- 0.05x
the old one. Old neural genomes do not map onto it and start over from its hand-wired weights.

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
* **Compare**: any strategies, built-in or yours, as equal groups of bots in the same games (4–32 games, or
  *Auto*, all workers), scored like training against the average player, with ± ranges so you can tell luck from
  skill. *Auto* keeps playing until, 3 finished games in a row, the last 5 games moved no strategy's average by
  more than ⅓ of its standard error (at least 10 games, at most 200). Each strategy also shows its virus pops
  (first life) and its score against the leader, game by game (paired, with z). Two charts: every game as a dot
  on two chosen axes (score, alive, place, size, virus pops; averages with ±2 standard errors; click a dot to
  watch that game), and each average score as the games come in. Its link (`#compare=radar,radar-base`) opens
  the tab with exactly those picked. Any game can be replayed.
* **My strategies**: saved and imported bots (stored in the browser as genome texts). Play against one,
  compare it, train it further, download it, or copy a share link (`#s=name~kind~genes`, the genes as
  base64 float32) that adds it for whoever opens it. Your strategies also appear in the custom game roster.

### Adding a strategy

Implement `sim::Agent` (`think` → `Action`, optional `inspect` → JSON for the brain panel), add a gene list,
register it in `crates/bots/src/lib.rs` (`genes`, `preset`, `make_agent`). It is then usable in rosters, the web
menu, reports and training.

## Web UI

The start screen runs a live bot match in the background. Three main actions:

- **Play** (mouse, `Space` split, `W` eject, `P` pause). When you are eaten, play again (`Enter`) or watch the
  bots (`F`) and jump back in later.
- **Watch**: the same live game as Play (same custom-game roster and seed), just with no human in it. The camera
  follows the leader, one player, or the whole map; click any cell or leaderboard row to follow it and see its
  decision making live (steering field, net activations, radar); `↑`/`↓` follow the next bigger / smaller player
  on the leaderboard. It can be saved and replayed from the menu like your own games.
- **Train**: the training lab (see Training), full screen; the background match pauses while it is open
  or training runs. `←`/`→` step through generations (`Shift`: ±5, one test apart), `Home`/`End`.

*Open a replay* (`.agarium`, or drop it on the page) is a small link at the bottom. A bot replay can **Keep it going**
live at its end: every bot gets 10 lives and the last one left wins.

The report (`R`) has KPIs, a strategy table, mass share over time, top players, who-ate-whom, the peak-mass
distribution, a sortable player table with sparklines, and the biggest players eaten (click to jump there).
Press `H` for the legend and `D` for performance numbers.

Every view has its own link, and the browser's back/forward buttons move between views (`web/src/nav.ts`):
`#play`, `#watch` (a new live game, or back to the running one), `#train`, `#mine`, `#compare=a,b` (those
strategies picked), `#report` and `#replay` (of the running game or replay; the menu if there is none), no hash =
the menu.
