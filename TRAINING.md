# Neural training experiments

The starting point matters. The shipped `neural` is already trained. Its [genome](crates/bots/presets/neural/20261220-1625-x1.27.genome) records 145 generations and a test under an older scoring rule. The hand-wired `neural-base` is a different starting point. Training from random weights is a third task.

## Method

The native Rust trainer ran 40 generations per seed, with 24 opposite pairs, 12 two-minute games per generation, equal score weights, σ = 0.015 and learning rate 0.004. Each trial had one bot per game. The starting bot and center were also present, along with 150 default opponents. No unit edits, early stopping, checkpoint selection or browser rollbacks. The final bot was evaluated whether or not its training scores looked good.

Tests used the lab's `Compare` roster and scoring. Twenty copies of each side played together with 120 default opponents. Each test bot had one life. The metric is a weighted score of log mass over time, reciprocal leaderboard rank and share of the leader's mass, normalized per part by the average player. A ratio of 1 means equal average scores. It is not a win probability.

All ± values below are **one standard error across test games** for that fixed pair of bots. For paired scores X and Y, the estimate is R = mean(X) / mean(Y) and its standard error is sd(X − RY) / (√n × mean(Y)). Training seeds 700–702 used separate test sets, with the same test seeds across configurations at a given checkpoint. These are three runs per condition. They do not measure performance in longer games, other opponent mixes, or games against humans.

## Identical-bot control

Two groups of the shipped bot played 480 games. Averaging the game ratios gave **1.0119×** in one direction and **1.0162×** in the other. Both groups appeared better because unusually small denominators get extra weight. Dividing the groups' mean scores instead gave **0.9969 ± 0.0077×** and **1.0031×** in reverse. The two estimates are now reciprocals.

Even with corrected scoring, the 20 consecutive batches of 24 games ranged from **0.9614× to 1.0587×**. A small bump on the chart can easily be noise. The proposal threshold applies to a single test. Screening many generations can pick a lucky result.

## Random weights

The only experimental change was the initial range of neural weights and biases. The same seeds generated the same draws scaled by 1/16. Perception margins, inactive units, trial sizes and optimizer settings stayed fixed. All numbers compare with the **shipped neural**, including generation zero. Each cell uses 48 fresh test games.

| Seed | ±4 initial | ±4 after 40 | ±0.25 initial | ±0.25 after 40 |
| --- | ---: | ---: | ---: | ---: |
| 700 | 0.0492 ± 0.0017 | 0.0447 ± 0.0013 | 0.0466 ± 0.0017 | 0.8804 ± 0.0191 |
| 701 | 0.2319 ± 0.0081 | 0.6488 ± 0.0136 | 0.5555 ± 0.0159 | 0.8739 ± 0.0178 |
| 702 | 0.0970 ± 0.0036 | 0.1079 ± 0.0037 | 0.0872 ± 0.0029 | 0.8343 ± 0.0172 |

The smaller initialization improved the final score on all three seeds. It sometimes also improved the starting policy, particularly for seed 701. Seeds 700 and 702 both started slightly worse with the smaller weights, then gained over 74 percentage points of the shipped score. None reached parity.

| Initial range | Mean initial score | Mean final score | Updates of exactly zero | Mean split-half cosine |
| --- | ---: | ---: | ---: | ---: |
| ±4 | 0.126 | 0.267 | 45 / 120 | 0.076 |
| ±0.25 | 0.230 | 0.863 | 8 / 120 | 0.450 |

The default trial standard deviation in a neural weight is 0.015 × 8 = 0.12. A full-range draw can leave a steering gain several units from zero, or push a hidden unit into the flat part of tanh. Small trials then have little influence on behavior. This is a plausible explanation for the result. The experiment directly measured scores, update sizes and agreement, without isolating individual neurons.

## Training an existing bot

The table compares each trained bot with **its own unmodified starting bot**, using 96 fresh games per seed. The last condition changes only the size of the trial perturbations. The old README described automatic adjustment, but the code used a fixed σ throughout each run.

| Start and trial size | Seed 700 | Seed 701 | Seed 702 | Mean | Zero updates | Mean split-half cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped, σ = 0.015 | 1.0031 ± 0.0163 | 1.0279 ± 0.0171 | 1.0186 ± 0.0163 | 1.017 | 59 / 120 | 0.032 |
| Hand-wired, σ = 0.015 | 1.0186 ± 0.0180 | 1.0318 ± 0.0177 | 1.0315 ± 0.0197 | 1.027 | 31 / 120 | 0.139 |
| Shipped, σ = 0.05 | 0.9037 ± 0.0158 | 0.9163 ± 0.0158 | 0.9347 ± 0.0133 | 0.918 | 5 / 120 | 0.398 |

At the default trial size the shipped bot gained **1.7%** on average. All three individual results were within two standard errors of parity. The hand-wired bot gained **2.7%** over its own start. These small effects are hard to distinguish from noise in a single 24-game lab test. No default run cleared the lab's proposal threshold of at least 3% and 2.5 standard errors at generation 40.

Increasing σ to 0.05 made the halves agree much more often and almost eliminated zero updates, yet all three final bots played worse. The two halves see the same trial genomes. They can agree about which large changes are bad without identifying an improvement over the unperturbed bot. The trial size stays at 0.015.

The five conditions above used 7,200 training games and 1,920 evaluation games including the control. This count excludes a preliminary run of the previous native benchmark, which placed the test bots after the opponents and normalized scores against opponents alone. Its measurements are not mixed into these tables.

## Reproduce

Run from the repository root with the presets from commit `e703cb3`. New presets also change the default opponent mix. The native benchmark uses the same trainer and comparison scorer as the lab. Its seed schedule and fixed horizon make runs repeatable. Browser worker count can reduce the lab's games per generation from 12 to as few as four.

```sh
cargo build --release -p agarium-replay --example es_tune
target/release/examples/es_tune neural 0 1 1 '' 480
target/release/examples/es_tune neural 40 40 3 'random=1;neural_init=4' 48
target/release/examples/es_tune neural 40 40 3 'random=1;neural_init=0.25' 48
target/release/examples/es_tune neural 40 40 3 '' 96
target/release/examples/es_tune neural-base 40 40 3 '' 96
target/release/examples/es_tune neural 40 40 3 'sigma=0.05' 96
```

Set `RAW=1` before a command for each game's seed and two scores. For the control, group successive rows into batches of 24 and divide each batch's sum of current scores by its sum of reference scores. For each training run, `agree` reports mean cosine similarity of the update directions estimated by even and odd games, `signal` reports the average estimated step multiplier, and `zero steps` counts generations in which the genome did not move.
