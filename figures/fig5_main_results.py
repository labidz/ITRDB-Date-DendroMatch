"""Figure 5 of the paper (fig5_main_results.png). Run from any folder: python figures/fig5_main_results.py"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from figstyle import apply_figure_style, panel_letter, render_check, panel_crops, natural_earth_land  # noqa: E402
import glob as _glob, os, pathlib, json
import numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / 'figure_data'
FIG = HERE / 'output'; FIG.mkdir(exist_ok=True)
apply_figure_style(sizes=(9, 8, 7))
FD = json.load(open(DATA / 'figdata.json'))
METH = FD['methods']
PAL = {'Best classical': '#4d4d4d', 'Distance pooling': '#a6a6a6', 'GBM-Rank': '#7fb2d5', 'Siamese-CNN': '#7cc1a4', 'DendroMatch': '#D55E00'}
MK = {'Best classical': 's', 'Distance pooling': 'D', 'GBM-Rank': '^', 'Siamese-CNN': 'v', 'DendroMatch': 'o'}
LW = {m: (1.6 if m == 'DendroMatch' else 0.9) for m in METH}
TC = {
 'A': {'full': [[60.66, 59.05, 62.27], [60.39, 58.76, 62.01], [66.26, 64.64, 67.83], [65.43, 63.88, 67.04], [68.84, 67.34, 70.41]],
       '101': [[69.41, 67.85, 70.91], [69.14, 67.58, 70.57], [73.94, 72.48, 75.36], [73.42, 71.93, 74.84], [75.69, 74.24, 77.08]],
       '41': [[75.14, 73.68, 76.55], [75.84, 74.36, 77.20], [79.79, 78.44, 81.10], [78.65, 77.31, 79.94], [81.08, 79.83, 82.37]]},
 'B': {'full': [[47.11, 44.90, 49.36], [48.29, 45.99, 50.64], [53.03, 50.67, 55.39], [51.90, 49.59, 54.23], [55.17, 52.93, 57.50]],
       '101': [[58.22, 55.98, 60.51], [59.10, 56.81, 61.28], [62.46, 60.21, 64.69], [61.70, 59.54, 63.91], [64.36, 62.10, 66.52]],
       '41': [[64.44, 62.12, 66.61], [65.55, 63.31, 67.84], [68.52, 66.18, 70.72], [67.54, 65.36, 69.63], [70.64, 68.55, 72.82]]}}
for tr in 'AB':
    for j, m in enumerate(METH):
        assert abs(TC[tr]['full'][j][0] - FD['by_length'][tr][m][1][0]) < 1e-9
        assert abs(TC[tr]['101'][j][0] - FD['windows_L50'][tr]['w101'][j]) < 1e-9 and abs(TC[tr]['41'][j][0] - FD['windows_L50'][tr]['w41'][j]) < 1e-9

# Methods:
# 1. Top-1 dating accuracy on held-out test queries (ITRDB, 2026-12-10 snapshot), copied from the full-study report.
# 2. Learned methods: mean of 5 training seeds; error bars: 95% site-cluster bootstrap intervals (2,000 resamples).
# 3. Best classical: best of 16 classical variants chosen on the test set itself for each setting (favours it).
# 4. Distance pooling: distance-weighted Stouffer pooling, length scale chosen on validation (100 km).
# 5. Panels c-d: 50-ring pieces; candidate years = full span, or a window of 101 or 41 years containing the true year.
fig, axes = plt.subplots(2, 2, figsize=(5.15, 4.7), gridspec_kw=dict(hspace=0.62, wspace=0.08))
fig.subplots_adjust(left=0.11, right=0.995, top=0.86, bottom=0.09)
dodge = dict(zip(METH, np.linspace(-2.4, 2.4, 5)))
for ax, tr, title, letter in [(axes[0, 0], 'A', 'Unseen regions (Track A)', 'a'), (axes[0, 1], 'B', 'Unseen continents (Track B)', 'b')]:
    Ls = np.array(FD['by_length'][tr]['L'])
    for m in METH:
        v = np.array(FD['by_length'][tr][m])
        ax.errorbar(Ls + dodge[m], v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=PAL[m], marker=MK[m],
                    ms=4 if m == 'DendroMatch' else 3.2, lw=LW[m], elinewidth=0.7, capsize=0, zorder=5 if m == 'DendroMatch' else 3)
    ax.set_xticks(Ls); ax.set_xlabel('Piece length (rings)')
    ax.set_title(title); ax.set_ylim(24, 92); ax.set_xlim(24, 106)
    panel_letter(ax, letter, dx=-0.17 if letter == 'a' else -0.06)
axes[0, 0].set_ylabel('Accuracy (%)')
axes[0, 1].tick_params(labelleft=False)
handles = [Line2D([], [], color=PAL[m], marker=MK[m], lw=LW[m], ms=4 if m == 'DendroMatch' else 3.2) for m in METH]
fig.legend(handles, ['Best classical', 'Distance pooling', 'GBM-Rank', 'Siamese-CNN', 'DendroMatch (ours)'],
           loc='upper center', bbox_to_anchor=(0.55, 1.0), ncol=3, fontsize=7, handlelength=1.8, columnspacing=1.2, labelspacing=0.3)
spans = ['full', '101', '41']
lab = {'full': 'all (~400)', '101': '101', '41': '41'}
for ax, tr, title, letter in [(axes[1, 0], 'A', 'Age prior, Track A (50 rings)', 'c'), (axes[1, 1], 'B', 'Age prior, Track B (50 rings)', 'd')]:
    for j, m in enumerate(METH):
        v = np.array([TC[tr][s][j] for s in spans])
        x = np.arange(3) + (j - 2) * 0.13
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=PAL[m], marker=MK[m],
                    ms=4 if m == 'DendroMatch' else 3.2, lw=0, elinewidth=0.7, capsize=0, zorder=5 if m == 'DendroMatch' else 3)
    ax.set_xticks(range(3)); ax.set_xticklabels([lab[s] for s in spans])
    ax.set_xlabel('Candidate years searched')
    ax.set_title(title); ax.set_xlim(-0.5, 2.5); ax.set_ylim(42, 86)
    panel_letter(ax, letter, dx=-0.17 if letter == 'c' else -0.06)
axes[1, 0].set_ylabel('Accuracy (%)')
axes[1, 1].tick_params(labelleft=False)
out = FIG / 'fig5_main_results.png'
fig.savefig(out)
plt.close(fig)
