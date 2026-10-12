---
title: Rashomon set
description: Set of near-optimal models under a domain-anchored loss threshold; select
  within it by use case rather than reporting the single best.
created: '2026-10-06'
updated: '2026-10-06'
---

# Rashomon set

The set of candidate models whose loss is acceptably close to the best, i.e. models that are "equally good" on the data but may differ in complexity, inputs and robustness. The study's thesis is that, under data sparsity, one should **enumerate the model space, find the Rashomon set, then select within it by the stated use case** rather than reporting the single lowest-loss model. Implemented in the `guntersville.rashomon` module and driven by [[entities/rashomon-assimilation-sweep]] [[sources/04-rashomon-set-analysis]].

## Definition used here

- **Threshold is domain-anchored, not statistical.** Membership is `loss <= cfg.MSE_ACCEPTANCE` (the study's own acceptance criterion in degC^2), via `rashomon_set(..., absolute_threshold=...)`. Only if no candidate qualifies does the driver fall back to a relative tolerance of 10% above the best (`epsilon=0.10, relative=True`).
- **Rashomon ratio** = |R| / |F|, the fraction of the enumerated space that meets the requirement.
- **Rashomon curve** (set size vs tolerance) and a **Pareto front** of loss vs `effective_dof` are also produced.

## Selecting within the set

Within R the analysis reads off: most accurate, simplest (min effective dof), fewest sensors (min `n_inputs_required`), most robust (max robustness). The headline claim it tests is "simplicity is nearly free" — the RMSE cost of moving from the most accurate member to the simplest. Goal-directed selection uses `rash.STANDARD_GOALS` (`assimilation`, `interpretable`, `data_limited`) scored by `rash.apply_goals`, each with constraints that may leave no eligible candidate.

## Pitfalls it guards against

- **Selection on the test set.** The original study chose MA window, hyperparameters and feature set by minimum TEST MSE and then reported that same test score. Here a separate selection window picks hyperparameters; test is touched only for the final score.
- **Scoring against a drifted reference** — see the target gage drift cutoff in [[entities/rashomon-assimilation-sweep]].
- **Membership does not imply deployability**: every member can be infeasible for a different task; see [[concepts/task-feasibility]].
