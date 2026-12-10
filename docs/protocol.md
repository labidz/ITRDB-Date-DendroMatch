# Full study protocol: learned tree-ring dating benchmark

Written 2026-12-10, before any code for this study ran on real data. It extends the passed kill test
(`results/dendro_killtest/`). Nothing below is tuned on test data.

## Data
- ITRDB raw ring-width files (NOAA template text), same parsing, duplicate removal, tree ids, site groups and
  reference rule as the kill test (20 nearest same-genus sites from other site groups within 300 km).
- Region set A: Europe, USA, Canada, Mexico (identical files, site order, blocks, splits and queries as the kill
  test, so its result can be reproduced). References for set A come from set A only.
- Region set B (never used for training or model selection): Asia, South America, Africa, Australia/Oceania.
  References for set B may come from any region.

## Evaluation tracks
- Track A, unseen regions: test blocks of set A (5-degree blocks, 60/20/20 train/validation/test, seed 20261209).
- Track B, unseen continents: all eligible set-B sites, zero-shot.
- Track C, dating with a prior: the Track A and B test queries with the candidate years restricted to a window
  of 101 (and 41) consecutive end years that contains the true year at a uniformly random position
  (seeded per query), as when an approximate age is known from radiocarbon or history.
- Queries per site: up to 3 series from different trees at 50 rings, up to 2 at 30, 80 and 100 rings (as before).
- Primary metric: top-1 dating accuracy. Secondary: top-5 accuracy, rank of the true year, share of queries dated
  at 99% precision (threshold chosen on validation).

## Methods
- Classical, no learning (16): TBP, TH, spline+AR (COFECHA-like) and their fusion with GLK, each pooled by
  best reference, mean, Stouffer, or regional master. Reported as the best of 16 chosen on test (favours them).
- Distance-weighted pooling (AP): lambda in {10, 25, 50, 100, 200 km, infinite} chosen on validation at 50 rings.
- GBM-Rank: LightGBM LambdaRank over 27 per-candidate features made from the classical statistics; fitted on
  10,000 training-block queries (2,000 of them held out for early stopping); 5 seeds.
- Siamese-CNN: a generic deep template matcher (shared 4-layer 1-D CNN, normalised cross-correlation per
  embedding channel, best reference); same inputs, training budget and schedule as the main model; 5 seeds.
- DendroMatch (main model): unchanged from the kill test (4 epochs x 3,000 steps, epoch chosen on validation
  at 50 rings); 5 seeds (0-4).

## Ablations and sensitivity (short schedule: 1 epoch x 3,000 steps; seeds 0-2; compared with the full model
trained on the same short schedule)
No learned correlation features; no classical statistics; no reference metadata; no learned pooling (plain mean
of evidence); no regional master; half width; double width; 25% of training sites.

## Robustness (Track A test, 50 rings; main model, Siamese-CNN, GBM-Rank, best classical, AP)
Multiplicative measurement noise (lognormal sd 0.10 and 0.25); one missing ring inside the window;
one false (split) ring inside the window. Number of references: the 1, 3, 5, 10 or all nearest
reference sites (regional master rebuilt from those references; candidate span unchanged).

## Leakage audit
For every test query, the largest correlation (TBP indices, >= 30 shared years, true calendar alignment)
between the query's series and any series in its reference sites. Queries above 0.8 are flagged; the primary
comparison is repeated on unflagged queries.

## Statistics
Per-seed accuracy (mean +- SD); seed-averaged per-query correctness for intervals; 95% CIs by site cluster
bootstrap (2,000 resamples); p-values by site-level sign-flip permutation (10,000); Holm correction over the
12 primary comparisons (main model vs best classical, AP, GBM-Rank and Siamese-CNN on Track A, Track B and
Track C at 50 rings); effect sizes: accuracy difference, relative error reduction, Cohen's h, McNemar odds ratio.

## Theory test (extreme-value law of crossdating)
Prediction: P(correct | z*, N) = Phi(z*)^(theta (N - 1)), where z* is the true year's score standardised by the
wrong years' scores, N the number of candidate years and theta an extremal index. theta is fitted once per
method on validation (full candidate span, 50 rings) and then used, unchanged, to predict test accuracy on
every track, length and window size. The law is supported if predictions fall within 2 points of observed
accuracy for most cells and beat the independence version (theta = 1).

## Efficiency and failures
Parameters, training time, inference time per 1,000 queries (GPU and CPU) and per query for the classical
methods. Accuracy by genus, region, distance to the nearest reference, number of references, window
sensitivity and autocorrelation, and missing rings; agreement table of the main model vs best classical.

## Hardware
Kaggle notebook, 2 x NVIDIA T4, 4 CPU cores, 30 GB RAM.

## Amendment 1 (2026-12-10, after the pipeline smoke test, before any full-run result)
ITRDB now holds 5,383 set-A files, 3 more European files than the kill test's snapshot (5,380). Because sites are
ordered by file name, the random query windows of later sites differ from the kill test, so the kill test's
numbers will not be reproduced query for query. Validation counts are unchanged (3,457 queries at 50 rings);
test has 5,282 instead of 5,273. The full study uses the 2026-12-10 snapshot, which becomes the benchmark's
frozen version: every downloaded file is listed with its size and MD5 in `snapshot_manifest.csv.gz`.
Nothing else changes.
