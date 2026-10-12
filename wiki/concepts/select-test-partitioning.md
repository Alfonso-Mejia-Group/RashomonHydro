---
title: Select/test partitioning and embargo
description: Train/select/test split with trailing-edge embargo so model ranking never
  reads held-out data; selection-bias accounting.
created: '2026-10-06'
updated: '2026-10-06'
---

# Select/test partitioning and embargo

How the candidate bench avoids letting the held-out data choose the model ([[sources/06-dashboard-and-series-exports]]).

## Three disjoint partitions
- **train** (< 2023-07-01) fits models; **select** (2023-07-01 to 2024-02-01) ranks, shortlists and probes the flexibility ceiling; **test** (2024-02-01 to 2024-09-15) is read once, after ranking, and its scores are stored as `holdout_*`.
- The test end stops at the target-sensor drift (~2024-09-15).
- Earlier code named the select window but never used it: all 416 candidates were ranked on test and the winner's test score reported. Picking the best of N by test score and reporting it is **selection bias**, however honest each metric is. The flexibility ceiling (which decides whether flexible classes get pruned) must also come from select, or test decides which models are even considered.

## Embargo (trailing edge only)
`embargo = (ma/2 if align == "center" else 0) + INTERP_MAXGAP` hours, cut from the END of train and select.
- A centred MA at t spans t +/- ma/2; measured with a step marker, exactly ma/2 rows before a boundary carry post-boundary values (36 h at ma=72, 168 h at ma=336). Right-aligned MA is causal and needs none.
- `INTERP_MAXGAP` is added because linear interpolation of inputs is bidirectional: a pre-boundary gap can be filled from a post-boundary reading.
- The start of a partition is not embargoed: looking back into the previous partition is past data, legitimate at deployment.

## Missing target vs missing predictor
Drop rows missing a predictor, not rows missing only the target. A plain `dropna()` deleted 947 held-out hours when the Taildeck gage was offline. Those rows cannot be scored (metrics are computed only where truth exists) but can be predicted and plotted. MA columns roll over a fixed duration, not a row count, so a window never averages across such holes.

## Selection-bias report
Per use, the winner by select `level_skill` is compared to its own holdout score (**optimism** = select - holdout) and to the best holdout score of any candidate (**cost of honest selection**). Uncertainty on such gaps needs a [[concepts/moving-block-bootstrap]].
