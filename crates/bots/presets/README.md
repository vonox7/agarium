# Tuned built-in strategies

`<name>/<date>-<score>.genome` files replace the hand-made genome of the built-in strategy
`<name>` (hunter, farmer, coward, tracker, neural, radar). The newest file per folder wins, so the
history of improvements stays in the repo. The hand-made original stays available as
`<name>-base` (e.g. `radar-base`), and both are in the default bot mix (every built-in the same number of bots).

The Training lab proposes these as pull requests: after training a built-in strategy, it
tests the result against the current built-in on fresh games and offers the PR only if the
improvement is clearly more than luck.
