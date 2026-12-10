# Pre-registration: headroom check for learned tree-ring dating (crossdating)

Written 2026-12-09, before any tree-ring data was downloaded or analysed.

## Question
Is there enough room above the classical crossdating methods for a learned model to gain 5 or more points of dating accuracy?
This check trains no model. It compares how well classical methods date a short piece of a tree when they use
(a) chronologies from other nearby sites (the realistic case) and (b) the tree's own site (the best case).
The gap G between (b) and (a) is an upper bound on what better use of nearby references could add,
because part of the own-site signal (local stand conditions) cannot be recovered from other sites.

## Data
- ITRDB raw ring-width files in NOAA template text format (`*-rwl-noaa.txt`) from
  `europe/`, `northamerica/usa/`, `northamerica/canada/`, `northamerica/mexico/` under
  https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/ (download date recorded in the output).
- Total ring width only: file code = letters followed by digits (drops earlywood `e`, latewood `l` and other
  suffixed variants); files whose variable descriptions mention earlywood, latewood, density or blue intensity are dropped.
- Time unit CE only. Widths in mm (if a file's median width is above 20 it is divided by 100). Negative values set missing.
- Each series = its longest contiguous run of measured years, kept if at least 30 rings. Zero width = missing ring (kept as 0).
- Exact duplicate series (same start year and same widths to 0.001 mm) are kept once (first site code alphabetically).
- Site groups: sites of the same genus within 2 km of each other form one group (likely re-collections of one stand).
- Genus = first word of `Species_Name`. Site coordinates = mid-point of the bounding latitudes and longitudes.

## Classical methods (all standard, no learning)
Zero widths (missing rings) are replaced by half the smallest positive width of that series before logarithms, and
every transformed series or query window is clipped at its median +- 4 robust SD (1.4826 x MAD).
(Changed on 2026-12-09 before any real data was downloaded. The first version floored widths at 0.001 mm; in the
synthetic pipeline test a single missing ring then dominated the correlation, and even the own-site reference dated
only about 40% of windows containing a zero against 100% of windows without one. Classical baselines must not be
handicapped this way.)
- TBP (Baillie-Pilcher): ln(100 * w / centred 5-year mean), Pearson r, t = r sqrt(n-2) / sqrt(1-r^2).
- TH (Hollstein): 100 * ln(w_t / w_{t-1}), Pearson r, t.
- SPL (COFECHA-like): ln w minus a Gaussian low-pass with 50% response at 32 years, then AR(p <= 3, by AIC) prewhitening, Pearson r, t.
- FUSE: (t_TBP + t_TH + z_GLK) / sqrt(3), where GLK is the sign agreement of year-to-year changes (from TH) and
  z_GLK = 2 sqrt(n) (GLK - 0.5).
- Site chronology (per method) = mean of the transformed series in years with at least 3 series.

## Tasks
- Eligible query site: at least 4 trees, and at least one same-genus reference site from another group within 300 km.
  References = the 20 nearest such sites.
- Queries: per eligible site, up to 3 series from different trees for L = 50 rings (primary) and up to 2 for each of
  L = 30, 80, 100. One random window of length L per series, inside both the regional master's coverage and the
  own-site chronology's coverage, at least 3 years from either edge. Fixed seed 20261209.
- Conditions:
  - R1: best t over the references (max), R2: mean t over the references covering the window,
    R2s: Stouffer pooling (sum of t / sqrt(k) over the k references covering the window),
  - R3: regional master = mean of the reference site chronologies, R4 (best case): own-site chronology without the query's tree
    (tree = series name without trailing letters), years with at least 3 series.
  - (R2s added on 2026-12-09 while writing the code, before any data was downloaded: a plain mean of t favours
    windows covered by few references; adding a variant can only make the regional baseline stronger.)
  - R4 also drops any series that correlates above 0.85 with the query series (TBP transform, at least 30 shared
    years), to catch second cores of the same tree that the name rule misses (added before any data; it can only
    lower the best case, so it biases G downward).
  - Amendment 1 (2026-12-09, after downloading and printing 12 example files, before any dating was run):
    many ITRDB files number their cores with a final digit instead of a letter (for example 222011, 222012,
    222021), so the letter rule left two cores of one tree as two "trees". New rule: strip trailing letters;
    if there were none, drop the final character (taken as the core number). This also groups some genuinely
    different trees (for example ghs1 and ghs2), which removes more series from the own-site reference and can
    only lower G. Eligibility (at least 4 trees) counts these tree ids.
- Candidate end years: the same set for all conditions = years where both the regional master and the own-site chronology
  cover the whole window. A position needs at least 80% valid pairs. Correct = the top-scoring end year equals the true one.

## Primary metric and decision
- Primary metric: top-1 dating accuracy at L = 50.
- Best regional = the best of 4 methods x 4 conditions (R1, R2, R2s, R3); best own-site = the best of 4 methods under R4,
  each chosen by point estimate. G = acc(best own-site) - acc(best regional), in percentage points, with a
  paired 95% bootstrap CI that resamples query sites (2,000 resamples).
- Sanity check first: own-site TBP accuracy at L = 100 must be at least 90%. If not, the result is INVALID
  (pipeline problem, fixed and rerun), not a KILL.
- KILL if G < 5 points.
- GO (run the full model kill test) if G >= 10 points and the CI lower bound >= 5.
- Otherwise BORDERLINE: I recommend dropping the idea; the user decides.

## Reported but not used for the decision
All 20 method x condition accuracies at every L; regional accuracy over the full master span; missing-ring prevalence
(share of zero-width rings, share of series with any, by genus); share of L = 50 windows that contain a zero.

## Hardware
Kaggle notebook, CPU only, internet on.
