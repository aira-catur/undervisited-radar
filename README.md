# Undervisited Radar

Ranks the games in a Roblox snapshot most likely to break out: games under
25,000 visits that we predict will reach 100,000 visits within 30 days.

For each test case the program reads the snapshot JSON from the input
directory and writes `{"ranked": [...]}` with at most 10 game ids, strongest
candidate first, to the output directory.

## Approach

- **Features (24 per game):** visit levels and within-snapshot percentile
  ranks, daily-visit growth (last-3 vs first-3 days, log-slope), trajectory
  shape (acceleration, spike/fade ratios, up-day share, volatility),
  favorites rate and favorites x volume, session length and staying-power
  interactions, and flat vs growth-compounded 30-day projections.
- **Model:** two ridge regressions fitted offline on the 2,325 labelled
  practice games shipped in the kit — one on log(day-30 visits), one on the
  breakout indicator. Their breakout probabilities are averaged; games are
  ranked by that probability and listed while it clears the fitted
  threshold (cap 10). Fitted coefficients live in `weights.json`.
- **No-breakout detector:** when the platform-wide median growth ratio
  (last-3-days over first-3-days daily visits) falls below the fitted
  threshold, the week is called quiet and the answer is an empty list —
  the only answer that scores in a week where nothing broke out.

Deterministic: the same snapshot always produces the same answer.
