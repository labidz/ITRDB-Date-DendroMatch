"""Figure 7 of the paper (fig7_robustness.png). Run from any folder: python figures/fig7_robustness.py"""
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
DIST = [('0-10', 75.0, 66.0, 2060), ('10-25', 70.1, 62.9, 1521), ('25-50', 66.5, 58.4, 827), ('50-100', 57.3, 48.8, 627),
        ('100-200', 48.7, 41.0, 205), ('200-300', 37.6, 33.3, 42)]
assert sum(d[3] for d in DIST) == 5282

# Methods:
# 1. Numbers copied from the full-study report; learned methods are means of 5 seeds; 50-ring pieces throughout.
# 2. Panel a (Track A test): the piece is perturbed before dating: multiplicative log-normal noise (SD 0.10 or 0.25),
#    one ring removed (missing) or one ring split in two (false) at a random position in the middle half.
#    'exact' = first ring dated to the right year; '+-1 yr' = off by at most one year.
# 3. Panel b (Track A test, DendroMatch vs best classical): queries binned by distance to the nearest reference site;
#    queries per bin: 2,060, 1,521, 827, 627, 205, 42.
# 4. Panel c (Track B): unseen continents. Panel d (Track A): share of pieces whose confidence passes a threshold set on
#    validation to give 99% precision; GBM-Rank missed the 99% target on test (97.7-98.5%).
fig = plt.figure(figsize=(5.15, 4.9))
gs = fig.add_gridspec(2, 2, hspace=0.6, wspace=0.66, width_ratios=[1.0, 1.1])
fig.subplots_adjust(left=0.215, right=0.985, top=0.85, bottom=0.085)
ax = fig.add_subplot(gs[0, 0])
conds = FD['robustness']['conditions']
CL = {'none': 'No change', 'noise10': 'Noise, 10%', 'noise25': 'Noise, 25%', 'missing+-1': 'Missing ring, ±1 yr',
      'false+-1': 'False ring, ±1 yr', 'missing': 'Missing ring, exact', 'false': 'False ring, exact'}
yy = np.arange(len(conds))[::-1]
for m in METH:
    ax.scatter(FD['robustness'][m], yy, color=PAL[m], marker=MK[m], s=18 if m == 'DendroMatch' else 12,
               zorder=5 if m == 'DendroMatch' else 3, edgecolors='none')
for yv in yy:
    ax.axhline(yv, color='#eeeeee', lw=0.6, zorder=0)
ax.set_yticks(yy); ax.set_yticklabels([CL[c] for c in conds])
ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.set_xlim(0, 75); ax.set_ylim(-0.6, len(conds) - 0.4); ax.set_xlabel('Accuracy (%)')
ax.set_title('Perturbed pieces (Track A)')
bx = fig.add_subplot(gs[0, 1])
xb = np.arange(len(DIST))
bx.plot(xb, [d[1] for d in DIST], color=PAL['DendroMatch'], marker='o', lw=1.6, ms=4, zorder=5)
bx.plot(xb, [d[2] for d in DIST], color=PAL['Best classical'], marker='s', lw=0.9, ms=3.2)
bx.set_xticks(xb); bx.set_xticklabels([d[0] for d in DIST], rotation=35, ha='right', rotation_mode='anchor')
bx.set_xlabel('Nearest reference (km)'); bx.set_ylabel('Accuracy (%)')
bx.set_ylim(28, 80); bx.set_xlim(-0.4, 5.4)
bx.set_title('By distance (Track A)')
cx = fig.add_subplot(gs[1, 0])
cn = FD['continents_L50']['names']; nq = FD['continents_L50']['queries']
yc = np.arange(len(cn))[::-1]
for m in METH:
    cx.scatter(FD['continents_L50'][m], yc, color=PAL[m], marker=MK[m], s=18 if m == 'DendroMatch' else 12,
               zorder=5 if m == 'DendroMatch' else 3, edgecolors='none')
for yv in yc:
    cx.axhline(yv, color='#eeeeee', lw=0.6, zorder=0)
cx.set_yticks(yc); cx.set_yticklabels([f'{c} ({n:,})' for c, n in zip(cn, nq)])
cx.tick_params(axis='y', length=0); cx.spines['left'].set_visible(False)
cx.set_xlim(38, 66); cx.set_ylim(-0.6, len(cn) - 0.4); cx.set_xlabel('Accuracy (%)')
cx.set_title('By continent (Track B)')
dx_ = fig.add_subplot(gs[1, 1])
yd = np.arange(len(METH))[::-1]
for yv, m in zip(yd, METH):
    v = FD['trusted_99'][m]
    dx_.barh(yv, v, color=PAL[m] if m != 'GBM-Rank' else 'white', edgecolor=PAL[m], hatch='////' if m == 'GBM-Rank' else None,
             height=0.62, lw=0.8)
    dx_.text(v + 0.6, yv, f'{v:.1f}', va='center', fontsize=7, color='#333333')
dx_.set_yticks(yd); dx_.set_yticklabels(['Best classical', 'Distance pooling', 'GBM-Rank*', 'Siamese-CNN', 'DendroMatch'])
dx_.tick_params(axis='y', length=0); dx_.spines['left'].set_visible(False)
dx_.set_xlim(0, 30); dx_.set_xlabel('Pieces dated (%)')
dx_.set_title('Selective dating (Track A)')
fig.canvas.draw()
r = fig.canvas.get_renderer()
ta = (ax._left_title if ax._left_title.get_text() else ax.title).get_window_extent(r).transformed(fig.transFigure.inverted())
for a, letter in [(ax, 'a'), (bx, 'b'), (cx, 'c'), (dx_, 'd')]:
    pos = a.get_position()
    if letter in 'ac':
        x = 0.005
    else:
        x = max(pos.x0 - 0.10, ta.x1 + 0.02) if letter == 'b' else pos.x0 - 0.13
    fig.text(x, pos.y1 + 0.012 + 0.0, letter, fontsize=10, fontweight='bold', va='bottom', ha='left')
print('panel a title ends at', round(ta.x1, 3), '| panel b axes starts at', round(bx.get_position().x0, 3))
handles = [Line2D([], [], color=PAL[m], marker=MK[m], lw=0, ms=4.5 if m == 'DendroMatch' else 3.8) for m in METH]
fig.legend(handles, ['Best classical', 'Distance pooling', 'GBM-Rank', 'Siamese-CNN', 'DendroMatch (ours)'], loc='upper center',
           bbox_to_anchor=(0.55, 1.0), ncol=3, fontsize=7, handlelength=0.8, columnspacing=1.2, handletextpad=0.3, labelspacing=0.3)
out = FIG / 'fig7_robustness.png'
fig.savefig(out, pad_inches=0.02)
plt.close(fig)
