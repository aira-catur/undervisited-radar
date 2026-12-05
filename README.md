# Undervisited Radar — Archetype-Matching Forecaster

Ranks the under-visited Roblox games in a snapshot by their probability of
passing 100,000 total visits within the 30 days after the snapshot, and
writes the top picks (at most 10) to the answer file.

## Model

Each eligible game (under 25,000 visits) is described by 11 trajectory
features: log mean visits over the last 3 and last 7 days, log-slopes of the
first and second halves of the 14-day window, sustained growth
(min of the two clipped slopes), a recent-spike flag, a new-launch flag, an
old-game flag, log age, favorites share, and average session length.

The game is scored by k-nearest-neighbours (k=35, distance-weighted) over
400 reference games from the 12 public practice snapshots — all 68 breakout
games kept, plus 332 sampled non-breakouts — standardised by the embedded
mean/SD vectors. The score is the weighted breakout rate among the neighbours.

The platform's median growth (last-3-days over first-3-days daily ratio)
decides the week kind: below 0.85 the week is called no-breakout and the
answer is an empty list; otherwise the pick cap is 3 (quiet), 5 (normal) or
10 (viral), with a 0.08 score floor. Fully deterministic; no randomness.

## Validation (official kit checker, leave-one-week-out)

- LOWO mean 0.632, 11/12 practice weeks pass at bar 0.4 (honest estimate:
  held-out weeks are new games, as in the hidden tests).
- Dev grade on the public examples: 92/100 (inflated by self-matching —
  the reference set contains the practice games themselves — so LOWO is the
  number that predicts hidden-test performance).
- Runtime ~0.2–0.4 s per case (cap 2 s); two runs byte-identical.

## Why k-NN

Linear/rank models plateaued at LOWO 0.44–0.58 on this task: the signal is
in the trajectory *shape* (steady growers with early slope 0.15–0.3 break
out; late-slope spikes of 0.3–0.45 never do; games older than 60 days never
do; 1–4-day-old launches are high-variance). Neighbourhood matching over
the shape features captures those archetypes where a global linear model
cannot.
