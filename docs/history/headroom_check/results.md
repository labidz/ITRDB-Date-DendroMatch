# Results: headroom check for learned tree-ring dating

Run 2026-12-09 on Kaggle (CPU, 4 cores, 31 GB RAM; numpy 2.1.3, scipy 1.16.3, pandas 2.3.3).
Code: `pilot/dhc.py` (notebook `pilot/dendro_headroom.ipynb`). Pre-registration: `preregistration.md` (with Amendment 1).
Numbers below are copied from the notebook output (`summary.json` and an exploratory console query on `queries.csv`).

## Data
- Downloaded 2026-12-09 11:37 UTC: Europe 1,962 / USA 2,585 / Canada 691 / Mexico 142 total-ring-width text files
  (5,380 files, 507.5 MB, all downloaded).
- Parsed: 5,345 usable (4 too short, 1 without series, 6 in BP years, 21 unreadable, 3 not total width);
  107 files rescaled from 0.01 mm units.
- 10,632 exact duplicate series removed. Final: 5,296 sites, 208,063 series, 38.5 million rings.
  Tree ids for 70,579 series came from the last-digit rule (Amendment 1).
- Missing rings (zero widths): 160,551 = 4.17 per 1,000 rings (about 1 in 240); 15.3% of series have at least one.
  Most common in Taxodium (5.76 per 1,000; 43.7% of series), Pinus (7.17; 23.6%), Pseudotsuga (4.71; 28.8%),
  Larix (5.97; 26.3%), Juniperus (4.55; 26.1%); rare in Quercus (0.71; 1.6%), Fagus (0.28; 1.3%), Picea (1.18; 4.3%).

## Primary result (L = 50 rings)
| | accuracy % | 95% CI (site bootstrap) |
|---|---|---|
| Best regional classical method (max t over the 20 nearest references, fused statistic) | 64.12 | 63.16 - 65.09 |
| Best case: own-site chronology without the query's tree (Hollstein) | 89.70 | 89.14 - 90.28 |
| Gap G (points) | **25.58** | 24.68 - 26.48 |

- Sanity check: own-site TBP accuracy at 100 rings = 97.19% (needed >= 90%): passed.
- 14,130 queries from 4,715 sites; median 185 candidate end years (chance about 0.5%); median 20 references.
- **Decision (pre-registered rule): GO** (G >= 10 and CI lower bound >= 5).

## All methods and lengths (top-1 accuracy)
| condition | L=50 | L=30 | L=80 | L=100 |
|---|---|---|---|---|
| queries | 14,130 | 9,591 | 9,019 | 8,484 |
| R1 max t, TBP | 0.5938 | 0.3727 | 0.7690 | 0.8233 |
| R2 mean t, TBP | 0.5762 | 0.3644 | 0.7478 | 0.8041 |
| R2s Stouffer, TBP | 0.5694 | 0.3678 | 0.7381 | 0.7951 |
| R3 master, TBP | 0.5851 | 0.3747 | 0.7551 | 0.8152 |
| R4 own site, TBP | 0.8689 | 0.6866 | 0.9541 | 0.9719 |
| R1 max t, TH | 0.6411 | 0.4361 | 0.7960 | 0.8430 |
| R2 mean t, TH | 0.6213 | 0.4185 | 0.7690 | 0.8210 |
| R2s Stouffer, TH | 0.6130 | 0.4220 | 0.7619 | 0.8129 |
| R3 master, TH | 0.6318 | 0.4281 | 0.7794 | 0.8342 |
| R4 own site, TH | 0.8970 | 0.7531 | 0.9623 | 0.9776 |
| R1 max t, SPL | 0.6236 | 0.3975 | 0.7892 | 0.8443 |
| R2 mean t, SPL | 0.6108 | 0.3943 | 0.7753 | 0.8283 |
| R2s Stouffer, SPL | 0.6057 | 0.4003 | 0.7658 | 0.8228 |
| R3 master, SPL | 0.6251 | 0.4082 | 0.7839 | 0.8445 |
| R4 own site, SPL | 0.8946 | 0.7179 | 0.9666 | 0.9809 |
| R1 max t, FUSE | 0.6412 | 0.4311 | 0.7984 | 0.8477 |
| R2 mean t, FUSE | 0.6211 | 0.4133 | 0.7756 | 0.8285 |
| R2s Stouffer, FUSE | 0.6163 | 0.4176 | 0.7668 | 0.8194 |
| R3 master, FUSE | 0.6301 | 0.4225 | 0.7814 | 0.8373 |
| R4 own site, FUSE | 0.8957 | 0.7429 | 0.9626 | 0.9782 |
| R3 master over its full span, TBP / TH / SPL / FUSE | 0.504 / 0.551 / 0.539 / 0.552 | 0.290 / 0.346 / 0.316 / 0.344 | 0.692 / 0.722 / 0.724 / 0.721 | 0.759 / 0.782 / 0.790 / 0.787 |

## Exploratory (not used for the decision; L = 50)
Accuracy by distance to the nearest same-genus reference site:

| nearest reference | queries | R1 max FUSE | R3 master FUSE | R4 own TH |
|---|---|---|---|---|
| 0-10 km | 5,120 | 0.716 | 0.686 | 0.908 |
| 10-25 km | 3,295 | 0.677 | 0.662 | 0.901 |
| 25-50 km | 2,607 | 0.618 | 0.609 | 0.878 |
| 50-100 km | 1,934 | 0.548 | 0.567 | 0.896 |
| 100-200 km | 922 | 0.444 | 0.470 | 0.883 |
| 200-300 km | 252 | 0.329 | 0.365 | 0.889 |

- By region (R1 max FUSE / own TH): Europe 0.624 / 0.902 (4,679 queries), USA 0.651 / 0.899 (7,147),
  Canada 0.672 / 0.892 (1,929), Mexico 0.517 / 0.835 (375).
- Windows containing a missing ring were dated better, not worse: 0.699 vs 0.637 regional (0.901 vs 0.897 own site),
  probably because they come from dry sites with a strong shared signal.
- By genus (R1 max FUSE / own TH): Pinus 0.603 / 0.886 (4,489), Picea 0.661 / 0.888 (2,578), Quercus 0.674 / 0.917 (1,967),
  Pseudotsuga 0.745 / 0.949 (1,376), Tsuga 0.670 / 0.873 (719), Abies 0.671 / 0.923 (672), Larix 0.727 / 0.947 (527),
  Fagus 0.723 / 0.944 (447).

## What this means
- There is real room: classical methods date only 64% of 50-ring pieces from other sites' chronologies, against 90%
  with the tree's own site. The pre-registered rule says GO.
- But G is an upper bound. Even with a reference site within 10 km, regional dating reaches 72% against 91% own-site,
  so roughly 19 points of the gap look like stand-level signal that no other site carries. A model can only win the
  part that better use of other sites can recover.
- Simple pooling does not help on average: the regional master and mean or Stouffer pooling all trail the best single
  reference, except when the nearest reference is more than 50 km away (master ahead by 2-4 points). Any gain has to come
  from smarter weighting of references or better features, not from averaging.
- Missing rings are not a weak spot for classical dating here (with robust handling), so they cannot carry the paper.
- The full kill test needs at least +5 points over 64.1% on held-out regions. That is plausible but not assured.
