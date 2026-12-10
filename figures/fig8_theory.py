"""Figure 8 of the paper (fig8_theory.png). Run from any folder: python figures/fig8_theory.py"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from figstyle import apply_figure_style, panel_letter, render_check, panel_crops, natural_earth_land  # noqa: E402
import glob as _glob, os, pathlib, json
import numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import norm
from scipy.optimize import brentq
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / 'figure_data'
FIG = HERE / 'output'; FIG.mkdir(exist_ok=True)
apply_figure_style(sizes=(9, 8, 7))
FD = json.load(open(DATA / 'figdata.json'))
TH = FD['theory_cells']
C_CL, C_DM = '#4d4d4d', '#D55E00'
SPAN_MK = {'full': 'o', 'w101': 's', 'w41': '^'}
def parse(key):
    tr = key[0]; rest = key[1:]
    for sp in ['full', 'w101', 'w41']:
        if rest.endswith(sp):
            return tr, int(rest[:-len(sp)]), sp
cells = {m: [(parse(k), v[0], v[1]) for k, v in TH[m]['cells'].items()] for m in ['R1max_FUSE', 'MAIN']}
within = {m: int((np.array([abs(o - p) for _, o, p in cells[m]]) <= 2).sum()) for m in cells}
xg = np.linspace(-6, 12, 6001)
def acc(N, d, theta):
    return float(np.trapezoid(norm.pdf(xg - d) * norm.cdf(xg) ** (theta * (N - 1)), xg))
theta = TH['R1max_FUSE']['theta']
ds = [brentq(lambda d: acc(360, d, theta) - a, 0, 10) for a in (0.4, 0.6, 0.8)]
Ns = np.unique(np.round(np.logspace(1, 3.3, 60)).astype(int))

# Methods:
# 1. Panels a-b: extreme-value law P(correct | z*) = Phi(z*)^(theta (N - 1)); theta fitted once per method by maximum
#    likelihood on validation pieces (50 rings, full span), then used unchanged to predict the 24 test cells
#    (2 tracks x 4 piece lengths x 3 candidate spans). Predicted and observed accuracies copied from the full-study report;
#    mean absolute errors are the report's (0.99 and 2.59 points). Best-reference fusion: theta 1.236; DendroMatch (seed 0):
#    theta reached the search bound (50). The dashed line is perfect agreement.
# 2. Panel c: Gaussian case of the law, acc(N) = integral phi(x - d) Phi(x)^(theta (N - 1)) dx with theta 1.236,
#    evaluated by the trapezoid rule; d chosen so that accuracy at 360 candidate years is 40, 60 or 80%.
fig, axs = plt.subplots(1, 3, figsize=(5.15, 2.3), gridspec_kw=dict(wspace=0.55, width_ratios=[1, 1, 1.1]))
fig.subplots_adjust(left=0.085, right=0.99, top=0.80, bottom=0.2)
for ax, m, col, title, letter in [(axs[0], 'R1max_FUSE', C_CL, 'Classical score', 'a'),
                                  (axs[1], 'MAIN', C_DM, 'DendroMatch', 'b')]:
    ax.plot([20, 100], [20, 100], color='#999999', lw=0.7, ls='--', zorder=1)
    for (tr, L, sp), o, p in cells[m]:
        ax.scatter(p, o, marker=SPAN_MK[sp], s=14, facecolors=col if tr == 'A' else 'white', edgecolors=col, lw=0.7, zorder=3)
    ax.set_xlim(25, 97); ax.set_ylim(25, 97); ax.set_aspect('equal')
    ax.set_xticks([30, 60, 90]); ax.set_yticks([30, 60, 90])
    ax.set_xlabel('Predicted (%)')
    ax.text(96, 27, f'error {TH[m]["mae"]:.2f} pts\n{within[m]}/24 within 2', ha='right', va='bottom', fontsize=7, color=col)
    ax.set_title(title)
    panel_letter(ax, letter, dx=-0.38)
axs[0].set_ylabel('Observed (%)')
cx = axs[2]
for d, shade in zip(ds, ('#969696', '#5a5a5a', '#1a1a1a')):
    cx.plot(Ns, [100 * acc(N, d, theta) for N in Ns], color=shade, lw=1.1)
    cx.text(Ns[-1] * 1.1, 100 * acc(Ns[-1], d, theta), f'd {d:.1f}', fontsize=7, color=shade, va='center')
for N in (41, 101, 360):
    cx.axvline(N, color='#dddddd', lw=0.7, zorder=0)
cx.set_xscale('log'); cx.set_xlim(10, 2000 * 3.2)
cx.set_xticks([10, 41, 101, 360, 2000]); cx.set_xticklabels(['10', '41', '101', '360', '2k'])
cx.minorticks_off()
cx.set_ylim(20, 100); cx.set_xlabel('Candidate years N'); cx.set_ylabel('Accuracy (%)')
cx.set_title('Gaussian case')
panel_letter(cx, 'c', dx=-0.36)
h = [Line2D([], [], marker=SPAN_MK[s], lw=0, color='#555555', mfc='#555555', ms=4) for s in ['full', 'w101', 'w41']]
h += [Line2D([], [], marker='o', lw=0, color='#555555', mfc='#555555', ms=4), Line2D([], [], marker='o', lw=0, color='#555555', mfc='white', ms=4)]
fig.legend(h, ['all years', '101-yr window', '41-yr window', 'Track A', 'Track B'], loc='upper center', bbox_to_anchor=(0.5, 1.0),
           ncol=5, fontsize=7, handlelength=0.8, columnspacing=0.9, handletextpad=0.3)
out = FIG / 'fig8_theory.png'
fig.savefig(out, pad_inches=0.02)
plt.close(fig)
