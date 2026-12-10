"""Figure 6 of the paper (fig6_references_ablations.png). Run from any folder: python figures/fig6_references_ablations.py"""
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
REN = {'No learned pooling': 'No learned pooling (plain mean)', 'No site metadata': 'No site descriptors',
       'No learned features': 'No learned features (CNN)'}

# Methods:
# 1. Track A test set, 50-ring pieces (5,282 queries, 1,822 sites); numbers copied from the full-study report.
# 2. Panel a: each method re-run with only the k nearest reference sites (regional master rebuilt from them); 'all' = up to 20.
#    Learned methods: mean of 5 seeds; best classical fixed to the variant chosen with all references (R1max_TH).
# 3. Panel b: each component removed in turn; change in accuracy vs the full model trained on the same short schedule
#    (1 x 3,000 steps, 3 seeds); bars: 95% site-cluster bootstrap intervals of the difference; filled = interval excludes 0.
fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.15, 2.75), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=1.0))
fig.subplots_adjust(left=0.1, right=0.995, top=0.8, bottom=0.16)
ks = FD['n_references']['k']; xs = np.arange(len(ks))
for m in METH:
    ax.plot(xs, FD['n_references'][m], color=PAL[m], marker=MK[m], lw=LW[m], ms=4 if m == 'DendroMatch' else 3.2,
            zorder=5 if m == 'DendroMatch' else 3)
dm, cl = FD['n_references']['DendroMatch'], FD['n_references']['Best classical']
for xi, side in [(0, -1), (4, 1)]:
    xb = xi + side * 0.22
    ax.plot([xb, xb], [cl[xi], dm[xi]], color=PAL['DendroMatch'], lw=0.9)
    for yv in (cl[xi], dm[xi]):
        ax.plot([xb - side * 0.06, xb], [yv, yv], color=PAL['DendroMatch'], lw=0.9)
ax.text(0, 41.5, f'+{dm[0] - cl[0]:.1f}', fontsize=7, color=PAL['DendroMatch'], ha='center', va='center')
ax.text(4.3, (cl[4] + dm[4]) / 2, f'+{dm[4] - cl[4]:.1f}', fontsize=7, color=PAL['DendroMatch'], ha='left', va='center')
ax.set_xticks(xs); ax.set_xticklabels(['1', '3', '5', '10', 'all'])
ax.set_xlabel('Reference sites used'); ax.set_ylabel('Accuracy (%)')
ax.set_title('Effect of reference count')
ax.set_ylim(40, 72); ax.set_xlim(-0.6, 4.95)
handles = [Line2D([], [], color=PAL[m], marker=MK[m], lw=LW[m], ms=4 if m == 'DendroMatch' else 3.2) for m in METH]
fig.legend(handles, ['Best classical', 'Distance pooling', 'GBM-Rank', 'Siamese-CNN', 'DendroMatch (ours)'], loc='upper center',
           bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7, handlelength=1.6, columnspacing=1.0, labelspacing=0.3)
panel_letter(ax, 'a', dx=-0.3)

rows = FD['ablation']['rows'][::-1]
y = np.arange(len(rows))
for yi, (name, d, lo, hi) in zip(y, rows):
    sig = lo > 0 or hi < 0
    col = '#222222' if sig else '#a0a0a0'
    bx.plot([lo, hi], [yi, yi], color=col, lw=1.2)
    bx.plot(d, yi, 'o', color=col, ms=4, mfc=col if sig else 'white')
bx.axvline(0, color='#666666', lw=0.7, ls='--')
bx.set_yticks(y); bx.set_yticklabels([REN.get(r[0], r[0]) for r in rows])
bx.set_xlabel('Change in accuracy (points)')
bx.set_title('Component ablations')
bx.set_xlim(-4.8, 0.9); bx.set_ylim(-0.6, len(rows) - 0.4)
bx.spines['left'].set_visible(False); bx.tick_params(axis='y', length=0)
fig.text(0.475, 0.8 + 0.02 * 0.64, 'b', fontsize=10, fontweight='bold', va='bottom', ha='left')
out = FIG / 'fig6_references_ablations.png'
fig.savefig(out, pad_inches=0.02)
plt.close(fig)
