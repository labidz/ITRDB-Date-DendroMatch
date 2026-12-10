# Kill test result: learned tree-ring dating vs classical crossdating

Run 2026-12-09 on Kaggle (2 x T4), following `preregistration.md` with no changes to data, model, or analysis.
Details of the run: `run_log.md`.

## Decision: PASS

The pre-registered rule needed both conditions; both hold, with the whole 95% interval above the bar's sign.

Primary comparison: test blocks, 50-ring pieces, 5,273 queries from 1,819 sites, top-1 dating accuracy.

| Method | Accuracy (%) | 95% CI (site bootstrap) |
|---|---|---|
| Learned matcher (mean of 3 seeds) | **69.21** | 67.74 – 70.78 |
| Best classical of 16, chosen on test (R1max_FUSE) | 60.42 | 58.82 – 62.06 |
| No-learning distance pooling, lambda chosen on validation (AP, 100 km) | 60.17 | 58.51 – 61.82 |

| Difference | Points | 95% CI | Bar | Met |
|---|---|---|---|---|
| Model - best classical | +8.79 | 7.72 – 9.80 | >= 5, CI > 0 | yes |
| Model - AP | +9.04 | 7.99 – 10.09 | >= 2, CI > 0 | yes |

The model makes 22% fewer dating errors than the best classical method (error 30.8% vs 39.6%).
Simple pooling across references does not help (AP 60.17 vs single best reference 60.42), so the gain is from the
learned scoring, not from pooling.

## Secondary results (pre-registered, not used for the decision)

Seeds at L = 50: 69.28, 69.22, 69.14 (mean 69.21, SD 0.07). Validation at L = 50: model 68.78, AP 60.20
(AP by lambda: 10 km 54.32, 25 km 58.23, 50 km 60.08, 100 km 60.20, 200 km 59.42, infinite 57.77).

By piece length (test). "Best of 16" is the best classical variant at that length, chosen on test.

| Rings | Queries | Sites | Median candidate years | Model | Best of 16 | AP | Model - best | Errors cut |
|---|---|---|---|---|---|---|---|---|
| 30 | 3,706 | 1,870 | 378.5 | 47.58 | 38.26 (R2s_TH) | 38.64 | +9.32 | 15% |
| 50 | 5,273 | 1,819 | 360 | 69.21 | 60.42 (R1max_FUSE) | 60.17 | +8.79 | 22% |
| 80 | 3,365 | 1,709 | 329 | 83.40 | 77.53 (R1max_FUSE) | 76.52 | +5.87 | 26% |
| 100 | 3,106 | 1,590 | 322 | 87.93 | 83.03 (R1max_FUSE) | 81.04 | +4.90 | 29% |

Dates that can be trusted (L = 50, threshold set on validation for 99% precision, applied to test):
model dates 22.2% of pieces (precision 99.6, 99.7, 99.5% by seed); R1max_FUSE 17.7% (99.25%); AP 20.1% (98.96%).
That is 4.5 more points of pieces dated at that precision, 25% more than the best classical method.

All 16 classical variants at L = 50 (test): R1max TBP 54.35, TH 59.97, SPL 56.80, FUSE 60.42; R2mean TBP 41.70,
TH 46.94, SPL 43.58, FUSE 46.33; R2s TBP 54.20, TH 58.20, SPL 57.52, FUSE 58.60; R3master TBP 50.27, TH 55.26,
SPL 54.11, FUSE 55.30.

## Exploratory breakdowns (L = 50, test; accuracy as a fraction)

Distance to the nearest reference:

| km | Queries | Model | R1max_FUSE | AP | Gain (points) |
|---|---|---|---|---|---|
| 0–10 | 2,060 | 0.758 | 0.665 | 0.645 | +9.3 |
| 10–25 | 1,518 | 0.695 | 0.615 | 0.612 | +8.0 |
| 25–50 | 818 | 0.673 | 0.592 | 0.598 | +8.1 |
| 50–100 | 624 | 0.580 | 0.489 | 0.526 | +9.1 |
| 100–200 | 211 | 0.483 | 0.379 | 0.384 | +10.4 |
| 200–300 | 42 | 0.437 | 0.333 | 0.405 | +10.4 |

Region: Europe 0.679 vs 0.599 (3,333 queries); USA 0.752 vs 0.642 (1,479); Canada 0.616 vs 0.541 (368);
Mexico 0.502 vs 0.430 (93). Windows containing a missing ring: 0.644 vs 0.562 (160); without: 0.694 vs 0.606 (5,113).

Genus (14 genera with at least 30 queries; model vs R1max_FUSE vs AP): Abies 0.744 / 0.650 / 0.632 (391);
Acer 0.711 / 0.610 / 0.659 (82); Carya 0.489 / 0.367 / 0.367 (30); Chamaecyparis 0.504 / 0.346 / 0.423 (78);
Fagus 0.768 / 0.720 / 0.710 (428); Larix 0.709 / 0.578 / 0.537 (365); Liriodendron 0.821 / 0.718 / 0.718 (39);
Picea 0.686 / 0.629 / 0.595 (1,275); Pinus 0.658 / 0.549 / 0.546 (1,157); Pseudotsuga 0.797 / 0.712 / 0.699 (153);
Quercus 0.697 / 0.618 / 0.644 (985); Taxodium 0.176 / 0.111 / 0.250 (36); Thuja 0.578 / 0.433 / 0.500 (30);
Tsuga 0.773 / 0.642 / 0.722 (151). The model beats the best classical method in all 14 and AP in 13 (not Taxodium).
Smallest gains: Fagus (+4.8) and Picea (+5.7).

## Self-review (as a strict reviewer)

What supports the result:
- Pre-registered rule, fixed before the run; nothing was tuned on test; the classical baseline was given its
  best variant on the test set itself, which favours the baseline.
- Same queries, same reference chronologies and the same candidate years for every method (checked in code:
  both use the master-coverage windows and the same index for the true year).
- Spatial split by 5-degree blocks; a query's own site group is never a reference.
- The gain holds at every length, in every region and in every common genus, and is very stable across seeds.
- The gain does not shrink with distance (+10 points at 100–300 km). Near-duplicate copies of the same trees in
  two ITRDB files would sit close together, so they cannot explain the gain; they could still inflate the absolute
  accuracy of every method a little.

What a reviewer will still demand before a paper:
1. Stronger and established baselines: the classical methods are our own implementation of the standard
   statistics, not COFECHA-, CDendro- or dplR-style procedures, and there is no learned baseline yet
   (a Siamese CNN, a transformer matcher, embeddings from recent time-series foundation models).
2. At least 5 seeds (3 so far, though the spread is only 0.07 points).
3. A leakage audit: flag reference sites that share near-identical series with the query site.
4. Realistic restricted dating windows (when an approximate age is known) alongside the full-span task.
5. Ablations (learned features vs classical features vs metadata vs pooling), out-of-distribution tests
   (train on one continent, test on another; Asia, South America, Oceania as extra benchmarks), efficiency,
   and an analysis of the failures (Taxodium, Castanea, short pieces).
6. The theory section (step 3 of the plan) is not written yet.
