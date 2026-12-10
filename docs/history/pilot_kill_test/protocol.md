# Pre-registration: kill test for learned tree-ring dating

Written 2026-12-09, before any code for this test was run on real data. It follows the headroom check
(`results/dendro_headroom/`, decision GO: classical dating from other sites 64.1%, own site 89.7% at 50 rings).

## Hypothesis
A learned matcher that scores every candidate year against every nearby reference chronology and pools the evidence
dates 50-ring pieces from trees in unseen regions at least 5 points more accurately than the best classical method,
and at least 2 points more accurately than a no-learning, distance-weighted pooling of the classical scores.

## Data and splits
- Same ITRDB files, parsing, duplicate removal, tree ids, site groups and reference rule as the headroom check
  (Europe, USA, Canada, Mexico; references = the 20 nearest same-genus sites from other groups within 300 km).
- Regions: 5 x 5 degree latitude-longitude blocks, each block assigned at random (seed 20261209) to train (60%),
  validation (20%) or test (20%). Query trees come only from sites in their split's blocks. Reference chronologies
  may come from any block (they are the public reference data a dater would use); a site's own group is never a reference.
- Eligible query site: at least one reference.
- Evaluation queries (validation and test): per site, up to 3 series from different trees at L = 50 rings (primary)
  and up to 2 at each of L = 30, 80, 100; one random window per series, inside the series and inside the regional
  master's coverage, at least 3 years from either edge. Fixed seed.
- Candidate end years: every end year whose whole window is covered by the regional master (union of the references).
  This is the full span, so it is harder than the restricted set used in the headroom check.

## Methods
Classical (no learning; the same code as the headroom check): TBP, TH, SPL, FUSE statistics, each with
R1 max t over references, R2 mean t, R2s Stouffer and R3 regional master: 16 variants.

No-learning pooling (AP): sum over references of w_k * FUSE_k(E) divided by sqrt(sum of w_k^2) over the references
valid at E, with w_k = exp(-distance_k / lambda); lambda in {10, 25, 50, 100, 200 km, infinite}, chosen by validation
accuracy at L = 50.

Learned matcher (fixed in advance, nothing tuned on test):
- Inputs per candidate year and reference: the four classical statistics (t TBP, t TH, t SPL, z GLK), 8 learned
  correlation features (a small 1-D CNN embeds the query and each reference; normalised masked cross-correlation in
  the embedding), the share of valid pairs, and reference metadata (log distance, log number of series,
  coverage share, a flag for the regional master, which is added as one more reference).
- Evidence per reference and year: MLP (hidden 32). Pooling: learned positive weight per reference
  (from its metadata and its best, mean and spread of the fused score) times its evidence, summed, plus a learned
  positive multiple of the best evidence over references. Softmax over candidate years; cross-entropy loss.
- Training: training-block queries sampled on the fly; window length per batch from {30, 40, 50, 60, 80, 100} with
  probabilities {0.15, 0.15, 0.40, 0.10, 0.10, 0.10}; batch 16; AdamW, learning rate 2e-3 with cosine decay,
  weight decay 1e-4, gradient clipping 1.0; 4 epochs of 3,000 steps; the epoch with the best validation accuracy at
  L = 50 is kept. Seeds 0, 1, 2.

## Primary comparison (test blocks, L = 50, top-1 dating accuracy)
- Model accuracy = per-query correctness averaged over the 3 seeds.
- Best classical = the best of the 16 classical variants on the test set itself (an optimistic choice for the baseline).
- AP = the validation-chosen lambda.
- Paired 95% bootstrap CIs resampling query sites (2,000 resamples).

## Decision
- PASS: model - best classical >= 5 points with CI lower bound > 0, AND model - AP >= 2 points with CI lower bound > 0.
- PARTIAL: model - best classical >= 5 points with CI lower bound > 0, but the AP condition fails
  (the gain comes from pooling, not from learning).
- KILL: otherwise.
- Exploratory results cannot rescue a KILL.

## Secondary (reported, not used for the decision)
L = 30, 80, 100; per-seed accuracy (mean +- SD); share of queries dated at 99% precision (confidence threshold chosen on
validation: classical = score margin between the best and second-best year, model = top softmax probability);
accuracy by genus, by distance to the nearest reference, and for windows that contain a missing ring.

## Hardware
Kaggle notebook, GPU (T4), internet on.
