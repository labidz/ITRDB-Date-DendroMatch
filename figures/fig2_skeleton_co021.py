"""Figure 2 of the paper (fig2_skeleton_co021.png): skeleton plots of measured ring widths, Mesa Verde (ITRDB co021).

Needs pyreadr. The raw ring widths are the dplR package's copy of ITRDB site co021 (Schulman 1963), downloaded on
first use from the dplR GitHub repository.
"""
import pathlib
import sys
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from figstyle import apply_figure_style  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / 'figure_data'
FIG = HERE / 'output'; FIG.mkdir(exist_ok=True)
URL = 'https://raw.githubusercontent.com/AndyBunn/dplR/master/data/co021.rda'
rda = DATA / 'co021.rda'
if not rda.exists():
    urllib.request.urlretrieve(URL, rda)
co = list(pyreadr.read_r(str(rda)).values())[0]
co.index = co.index.astype(int)


def prep(w):
    w = np.array(w, dtype=float); pos = w[w > 0]
    w[w <= 0] = 0.5 * pos.min() if len(pos) else 1e-6
    return w


def narrowness(w):
    """1 - w_t / mean of the four neighbouring rings (t-2, t-1, t+1, t+2); NaN at the two rings at each end."""
    w = prep(w); nb = np.full(len(w), np.nan)
    nb[2:-2] = (w[:-4] + w[1:-3] + w[3:-1] + w[4:]) / 4.0
    return 1.0 - w / nb


NR = pd.DataFrame(index=co.index, columns=co.columns, dtype=float)
for c in co.columns:
    s = co[c].dropna(); NR.loc[s.index, c] = narrowness(s.values)
TH, Y0, Y1 = 0.30, 1840, 1910
win = NR.loc[Y0:Y1]
share = (win >= TH).sum(axis=1) / win.notna().sum(axis=1)
show, used = [], set()
for c in sorted(co.columns):            # one series from each of five ID groups (first three digits)
    if c[:3] not in used and win[c].notna().all():
        show.append(c); used.add(c[:3])
    if len(show) == 5:
        break
MARK = share[share >= 0.9].index.tolist()
print('series shown:', show)
print('years with at least 90% of series narrow:', MARK)
print('years with all series narrow:', share[share >= 0.999].index.tolist())

# Methods:
# 1. Data: raw ring widths of 35 Douglas-fir series from Mesa Verde, Colorado (ITRDB site co021, as distributed with
#    the dplR R package, data/co021.rda); years 1840-1910.
# 2. Narrowness of a ring: 1 - width / mean width of the two rings before and the two after it (zero widths set to half the
#    smallest positive width of the series); a ring counts as narrow when it is at least 30% narrower than that mean.
# 3. Top: skeleton plot of five series, each from a different ID group (first three digits of the series code), the first
#    in ID order that cover 1840-1910; a line is drawn for every narrow ring, its length proportional to narrowness.
# 4. Bottom: share of all series with data in that year that have a narrow ring; shaded years: at least 90% of series narrow.
apply_figure_style(sizes=(9, 8, 7))
C_RING, C_BAR, C_MARK = '#6b4423', '#9a9a9a', '#e9e2d6'
fig = plt.figure(figsize=(5.15, 2.85))
gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.0], hspace=0.12)
fig.subplots_adjust(left=0.135, right=0.965, top=0.90, bottom=0.135)
ax = fig.add_subplot(gs[0]); bx = fig.add_subplot(gs[1], sharex=ax)
for a in (ax, bx):
    for y in MARK:
        a.axvspan(y - 0.5, y + 0.5, color=C_MARK, lw=0, zorder=0)
for i, c in enumerate(show):
    base = len(show) - 1 - i
    ax.plot([Y0 - 0.5, Y1 + 0.5], [base, base], color='#cfcfcf', lw=0.5, zorder=1)
    v = win[c]
    for y, n in v[v >= TH].items():
        ax.plot([y, y], [base, base + 0.85 * min(n, 1.0)], color=C_RING, lw=1.3, solid_capstyle='butt', zorder=3)
ax.set_yticks(range(len(show))); ax.set_yticklabels([f'Tree {k}' for k in 'EDCBA'])
ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.set_ylim(-0.25, len(show) - 0.05)
plt.setp(ax.get_xticklabels(), visible=False)
for y in MARK:
    ax.text(y, len(show) - 0.02, str(y), rotation=90, ha='center', va='bottom', fontsize=7, color='#555555')
bx.bar(share.index, 100 * share.values, width=0.8, color=[C_RING if y in MARK else C_BAR for y in share.index], lw=0, zorder=2)
bx.set_ylim(0, 100); bx.set_yticks([0, 50, 100]); bx.set_ylabel('Narrow\nrings (%)')
bx.set_xlim(Y0 - 1, Y1 + 1); bx.set_xlabel('Year')
fig.savefig(FIG / 'fig2_skeleton_co021.png', pad_inches=0.02)
plt.close(fig)
