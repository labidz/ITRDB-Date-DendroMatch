# ITRDB-Date and DendroMatch

Code for the paper **"Learning to crossdate tree rings: a global benchmark and an evidence-pooling network"**
by Rohul Amin, Sumya Aktar and Md. Mehedi Rahman Rana.

- **ITRDB-Date** is a benchmark of 34,491 tree-ring dating problems built from 6,639 raw ring-width files of the
  International Tree-Ring Data Bank (ITRDB). It has three tracks: unseen regions (Track A), unseen continents
  (Track B) and dating with an approximate age (Track C).
- **DendroMatch** is a 2,531-parameter network. It scores an undated piece against every reference site at every
  candidate year and learns how much to trust each site.

The repository contains the exact code that produced the paper's results (checksums below), the Kaggle notebooks
that ran it, the study protocol, and scripts that redraw every figure.

## Repository layout

| Path | Contents |
|---|---|
| `src/dhc.py` | Shared library: ITRDB download and parsing, ring-width indices (TBP, TH, SPL), sliding *t* and GLK statistics, site chronologies. Its own `main` is the earlier headroom check. |
| `src/dfs.py` | Full study pipeline: `download`, `prep`, `cpu`, `gpu 0`, `gpu 1`, `analyse` (DendroMatch, Siamese-CNN, GBM-Rank, classical rules, ablations, robustness, leakage audit). |
| `src/dfs_analyse.py` | Statistics, extreme-value-law test and the report (`python dfs.py analyse`). |
| `src/dfs_extra.py` | Extra checks: leakage subsets, benchmark description, snapshot reproducibility, site table for the map. |
| `kaggle/` | The notebooks that ran the study on Kaggle (`dendro_fullstudy.ipynb`, `dendro_extras.ipynb`, plus a smoke-test version) and the scripts that build them. |
| `figures/` | One script per figure (`make_all.py` draws all of them into `figures/output/`). |
| `figure_data/` | Numbers plotted in Figures 5-8 (`figdata.json`), the site table behind the map in Figure 3 (`site_map_tokens.py`), Natural Earth land outlines. |
| `docs/protocol.md` | The study protocol, written before the full run, with its one amendment. |
| `docs/history/` | Protocols and results of the two earlier steps: the classical headroom check and the pilot ("kill test"). |
| `pilot/` | Code and notebook of the pilot. |
| `results/` | Output files of the runs (see `results/README.md`). |

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The study ran on a Kaggle notebook with two NVIDIA T4 GPUs, four CPU cores and 30 GB of memory. Downloading the data
needs internet access to `www.ncei.noaa.gov`.

## Reproducing the study

### On Kaggle (as in the paper)

1. Create a notebook. Set the accelerator to **GPU T4 x2** and turn **Internet** on.
2. Import `kaggle/dendro_fullstudy.ipynb` and run all cells. The notebook:
   - writes the code to `/kaggle/working/dfs/code`;
   - downloads the ITRDB files (about 5 minutes) and builds the benchmark;
   - runs two GPU queues and one CPU queue in parallel;
   - writes the report.

   The paper's run took 4 h 53 min. Outputs are in `/kaggle/working/dfs/`.
3. For the extra checks, create a CPU notebook with Internet on, add the output of step 2 as input, import
   `kaggle/dendro_extras.ipynb` and run all cells (about 9 minutes). Outputs are in `/kaggle/working/extra/`.

`kaggle/dendro_fullstudy_smoke.ipynb` is a quick pipeline test with tiny settings.

### Locally

```bash
export DFS_DATA=$PWD/data          # raw files and the prepared store
export DFS_OUT=$PWD/results/dfs    # outputs
cd src
python dfs.py download   # ITRDB raw files and snapshot_manifest.csv.gz (file names, sizes, MD5)
python dfs.py prep       # parse, chronologies, references, splits, pieces (queries.csv.gz)
python dfs.py cpu        # classical rules, distance pooling, GBM-Rank, robustness, reference counts, leakage audit
python dfs.py gpu 0      # GPU queue 0 (model training jobs); falls back to CPU without CUDA
python dfs.py gpu 1      # GPU queue 1
python dfs.py analyse    # statistics, theory test: report.txt, summary.json, all_queries.csv.gz
EXTRA_IN=$DFS_OUT EXTRA_OUT=$PWD/../results/extra python dfs_extra.py
```

`cpu`, `gpu 0` and `gpu 1` can run at the same time, as they did on Kaggle.

| Variable | Default | Meaning |
|---|---|---|
| `DFS_DATA` | `/tmp/dfs_data` | raw ITRDB files and the prepared store |
| `DFS_OUT` | `/kaggle/working/dfs` | outputs |
| `DFS_QUICK` | `0` | `1` gives tiny training settings (smoke test) |
| `DFS_QSTRIDE` | `1` | evaluate every k-th piece (smoke test: 40) |
| `DFS_PREP_WORKERS` | CPU count | parallel workers for `prep` |
| `DFS_CPU_WORKERS` | `2` | parallel workers for `cpu` |
| `DFS_ONLY` | | comma-separated GPU job tags to run, e.g. `MAIN_s0` |

`python dfs.py synth` writes synthetic files in the ITRDB format for testing the pipeline without downloading.

### The data snapshot

The ITRDB files are not redistributed here; `dfs.py download` fetches them from NOAA's National Centers for
Environmental Information. The paper uses the snapshot of 10 December 2026: 6,639 files, listed with their sizes and
MD5 checksums in `snapshot_manifest.csv.gz` (see `results/README.md`). `dfs_extra.py` downloads the files again,
compares them with this manifest, drops files that are not in the snapshot and checks that the regenerated benchmark
is identical. Files that NOAA changes later cannot be restored from NOAA; the manifest shows which they are.

## Where the paper's numbers come from

| Paper | Source |
|---|---|
| Tables 3, 4, 6, 7, B1, B2; Figures 5-8; all accuracies, intervals, tests, ablations, robustness, calibration and timing | `report.txt` and `summary.json` from `dfs.py analyse` |
| Table 2 (benchmark), Table 5 (leakage), reproducibility check | `report.txt`, and the log and `extra_summary.json` of `dfs_extra.py` |
| Figure 3 (map) | `sites.csv.gz` of `dfs_extra.py`, transcribed in `figure_data/site_map_tokens.py` |
| Figure 2 | `figures/fig2_skeleton_co021.py` (ITRDB site co021, as distributed with the dplR R package) |
| Figures 1 and 4 | simulated illustration and schematic (`figures/fig1_problem.py`, `figures/fig4_method.py`) |

## Figures

```bash
pip install matplotlib pillow scipy pyreadr
python figures/make_all.py
```

The scripts write PNG files to `figures/output/`. They use plain matplotlib, so details of the styling can differ
slightly from the published figures. Figure 2 downloads `co021.rda` from the dplR GitHub repository on first use, and
Figure 3 uses the Natural Earth land outlines in `figure_data/`.

## Protocol and earlier steps

`docs/protocol.md` was written before the full study ran. Its one amendment, which records the data snapshot, was
made before any full-run result. The study followed two earlier steps:

- a classical headroom check, in `docs/history/headroom_check/`;
- a pilot ("kill test") of DendroMatch on the Europe and North America data with the same split, in
  `docs/history/pilot_kill_test/` and `pilot/`.

The pilot's Track A test accuracy was known when the protocol was written; Track B was first evaluated in the full
run. These documents call themselves pre-registrations. They are internal protocols written before each run and
were not registered publicly.

## Code as run

The files in `src/` are byte-identical to the code that ran on Kaggle; the notebooks in `kaggle/` embed the same
files.

| File | MD5 |
|---|---|
| `src/dhc.py` | `00b7060765acfca17a3b1cf0e5c55196` |
| `src/dfs.py` | `8647a87a9092f90cc8f4f63092463a9b` |
| `src/dfs_analyse.py` | `c70bc5a5a8dc4d1bb189966cd12d2986` |
| `src/dfs_extra.py` | `887495fc753ec0397edf00d207395421` |

Docstrings in these files refer to protocol paths of the development folder (`results/dendro_*/...`); in this
repository the same documents are in `docs/`.

## Data and licences

- Tree-ring data: International Tree-Ring Data Bank, NOAA National Centers for Environmental Information. Please
  cite the ITRDB and the original contributors of the sites you use.
- Figure 2 uses ITRDB site co021 (Schulman 1963) as distributed with dplR (Bunn 2008).
- Land outlines: Natural Earth (public domain).
- Code: MIT licence (see `LICENSE`).

## Citation

See `CITATION.cff`. Contact: Rohul Amin, rohul@baust.edu.bd.
