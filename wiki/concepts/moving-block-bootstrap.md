---
title: Moving-block bootstrap
description: Autocorrelation-preserving bootstrap for RMSE/skill intervals; adaptive
  block length and paired comparison.
created: '2026-10-06'
updated: '2026-10-06'
---

# Moving-block bootstrap

Interval estimation for RMSE / skill that preserves serial correlation, used for dashboard trace exports ([[sources/06-dashboard-and-series-exports]]).

## Why not an ordinary bootstrap
Residual lag-1 autocorrelation on the held-out window is 0.94-0.97, so effective sample size is ~60-120 against 4,501 rows (`n_eff = n(1-|a1|)/(1+|a1|)`). Row resampling assumes independence and gives intervals roughly 9x too narrow: third-decimal differences look decisive when they are noise.

## Mechanism
- Resample contiguous blocks; block length from the series' own decorrelation time `tau = -1/ln|a1|` (tau = 1 if |a1| is 0 or not < 1), `block = min(max(3*tau, 10), max(n//8, 10))`. A 336 h MA decorrelates far slower than a 72 h one, so block length is not fixed.
- Default 2,000 draws (seed 0); the RMSE interval is the 2.5-97.5 percentile of the bootstrapped RMSEs. Output also records `acf1`, `n`, `n_eff` and `block`.
- Fewer than 40 finite errors -> no interval.
- **Paired** mode against a reference model resamples the difference of squared errors on the same blocks (`vs_ref_lo`/`vs_ref_hi`): both models see the same weather, so the shared component cancels and the comparison is much sharper than two separate intervals.
- Skill intervals need no second bootstrap: `skill = 1 - mse/mse_ref` and the climatology `mse_ref` is a constant of the window, so it is stored per frame.

Relevant to judging gaps inside a [[concepts/rashomon-set]] and the optimism in [[concepts/select-test-partitioning]].

