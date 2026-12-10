# Run outputs

Add here the output files of the two Kaggle runs. On Kaggle, open each notebook's **Output** tab and download them.

## Full study (`kaggle/dendro_fullstudy.ipynb`, folder `/kaggle/working/dfs/`) -> `results/dfs/`

| File | Contents |
|---|---|
| `snapshot_manifest.csv.gz` | the frozen data snapshot: name, size and MD5 of all 6,639 ITRDB files |
| `download.json`, `prep.json` | download log; benchmark counts (sites, splits, pieces) |
| `queries.csv.gz` | all 34,491 pieces: site, split, length, position, true year, candidate counts, age-prior windows |
| `all_queries.csv.gz` | per-piece correctness and rank of the true year for every method and seed |
| `summary.json`, `report.txt` | every statistic reported in the paper |
| `classical_main.csv.gz`, `classical_extra.csv.gz` | classical and distance-pooled results; robustness and reference-count runs |
| `audit.csv.gz` | leakage audit: largest correlation of each test piece with its reference series |
| `gbm_s0.txt` ... `gbm_s4.txt`, `gbm.json` | GBM-Rank models |
| `jobs/*.pt`, `jobs/*.json`, `jobs/*.csv.gz` | trained weights, logs and per-piece results of every network (DendroMatch, Siamese-CNN, ablations) |
| `cpu_timing.json`, `log_*.txt`, `analyse_log.txt` | timing and logs |

## Extra checks (`kaggle/dendro_extras.ipynb`, folder `/kaggle/working/extra/`) -> `results/extra/`

| File | Contents |
|---|---|
| `sites.csv.gz` | site table: coordinates, split, eligibility (map in Figure 3) |
| `extra_summary.json`, `extra_log.txt` | leakage subsets (Table 5), benchmark description (Table 2), reproducibility check |

Raw ITRDB files are not redistributed; `snapshot_manifest.csv.gz` identifies them.
