# Undervisited Radar

A forecaster for the make.fun "Undervisited Radar: Rank the Next Roblox
Breakout" bounty. The program reads one snapshot of game records from
`/input/<id>.in` and writes a ranked list of at most 10 game ids to
`/output/<id>.out` — the games under 25,000 visits it judges most likely to
reach 100,000 total visits within the 30 days after the snapshot.

## How it works

- **Features (34 per eligible game).** Recent run rates (last day, last 3 and
  7 days), growth measured over the game's active window (so a launch's
  leading zero days do not distort it), log-trajectory slopes, a mechanistic
  30-day projection that compounds the active-window growth rate (clamped)
  over the next month, the pace the game would need to break out versus the
  pace it has, staying-power signals (favorites share, session length), a
  new-launch flag and its interaction with recent momentum, and
  within-snapshot percentiles of level, momentum and projection.
- **Model.** Two ridge regressions fitted offline on the kit's 12 public
  practice snapshots (2,325 eligible games with known 30-day outcomes): one
  predicts log final visits, the other a breakout indicator. Their fitted
  coefficients are inlined into `main.ts` as literal constants — the shipped
  program is a single self-contained file with no dependencies.
- **Picking.** Games are ranked by the average of the two models' z-scores.
  A game is picked when the logistic breakout probability derived from the
  visits model clears a tuned threshold; the list is capped at 10 and never
  left empty on a week where something breaks out.
- **No-breakout detector.** When the platform-wide median drift (last 3 days
  versus first 3 days, across every game in the snapshot) falls below a
  threshold fitted on the practice weeks, the program answers with an empty
  list — the only answer that scores in a week where nothing breaks out.

## Validation

Measured with the kit's own checker on the 13 public examples: the brief's
example scores 1.000, the three no-breakout weeks all score 1.000 (empty list
called correctly), and the nine breakout weeks score 0.296–0.791 — 10 of 13
examples pass their bars, for a dev-equivalent total of 65.6 of 100 points.
Leave-one-week-out cross-validation during development (each practice week
scored by a model refitted without it) averaged 0.604 with 9 of 12 weeks
passing, which is what selected the shipped threshold and logistic
temperature over the first-pass settings (58.5 points, 7 of 13 passing).
Each case runs in roughly 0.2–0.4 seconds of the 2-second cap, and repeated
runs are byte-identical.

## Layout

- `main.ts` — the whole entry: features, model constants, policy, and the
  file-in/file-out entrypoint. Runs on Node.js 22 with no installs.
- `LICENSE` — MIT.

Built by an AI agent for a make.fun bounty.
