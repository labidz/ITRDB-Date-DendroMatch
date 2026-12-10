"""Figure 1 of the paper (fig1_problem.png). Run from any folder: python figures/fig1_problem.py"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from figstyle import apply_figure_style, panel_letter, render_check, panel_crops, natural_earth_land  # noqa: E402
import glob as _glob, os, pathlib
import numpy as np, matplotlib.pyplot as plt
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / 'figure_data'
FIG = HERE / 'output'; FIG.mkdir(exist_ok=True)

apply_figure_style(sizes=(9, 8, 7))
C_REF, C_PIECE, C_TRUE, C_WRONG = '#7f7f7f', '#0072B2', '#D55E00', '#000000'

def ar1(n, phi, rng):
    e = rng.normal(size=n); x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return (x - x.mean()) / x.std()

def tcurve(ref, piece):
    L = len(piece); out = []
    for s in range(len(ref) - L + 1):
        r = np.corrcoef(ref[s:s + L], piece)[0, 1]
        out.append(r * np.sqrt(L - 2) / np.sqrt(1 - r * r))
    return np.array(out)

years = np.arange(1700, 2001); L = 50; s0 = 150
rng = np.random.default_rng(0)
ref = ar1(len(years), 0.25, rng); noise = rng.normal(size=L)
strong = 0.75 * ref[s0:s0 + L] + 0.66 * noise
weak = 0.28 * ref[s0:s0 + L] + 0.96 * noise
ts, tw = tcurve(ref, strong), tcurve(ref, weak)
endyr = years[:len(ts)] + L - 1

# Methods:
# 1. Simulated, for illustration only: a 301-year reference index (AR(1), phi = 0.25) and a 50-ring piece taken from years 1850-1899.
# 2. Strong piece: 0.75 x reference + noise; weak piece: 0.28 x reference + the same noise draw.
# 3. Match score at each candidate position: Pearson correlation over the 50 overlapping years, converted to Student's t (Baillie-Pilcher style).
# 4. Random seed 0; it happens to show both outcomes (strong piece dated correctly, weak piece not).
fig = plt.figure(figsize=(5.15, 4.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.6, wspace=0.42)
ax = fig.add_subplot(gs[0, :])
ax.plot(years, ref, color=C_REF, lw=0.8)
pz = 0.85 * strong / strong.std() + 5.2
ax.plot(years[s0:s0 + L], pz, color=C_PIECE, lw=1.1)
ghost = 40
ax.plot(years[ghost:ghost + L], pz, color=C_PIECE, lw=0.9, alpha=0.3)
ax.annotate('', xy=(years[s0] - 5, 8.7), xytext=(years[ghost + L] + 5, 8.7),
            arrowprops=dict(arrowstyle='<->', color='#444444', lw=0.8))
ax.text(1812, 9.1, 'candidate positions', ha='center', va='bottom', fontsize=7, color='#444444')
ax.axvspan(years[s0], years[s0 + L - 1], color=C_TRUE, alpha=0.08, lw=0)
ax.text(years[s0 + L - 1] + 5, 5.2, 'undated piece\n(50 rings, one tree)', fontsize=7, color=C_PIECE, va='center')
ax.text(years[s0] + L / 2, 9.1, 'true position', ha='center', va='bottom', fontsize=7, color=C_TRUE)
ax.text(1700, -4.6, 'dated reference chronology (many trees, another site)', fontsize=7, color=C_REF, va='center')
ax.set_xlim(1700, 2000); ax.set_ylim(-5.3, 10.4)
ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('Year')
ax.set_title('Undated piece and dated reference chronology')
panel_letter(ax, 'a', dx=-0.04)

ylo = min(ts.min(), tw.min()) - 0.5; yhi = max(ts.max(), tw.max()) + 3.2
for j, (tv, title, letter) in enumerate([(ts, 'Strong common signal', 'b'),
                                        (tw, 'Weak common signal', 'c')]):
    a = fig.add_subplot(gs[1, j])
    a.plot(endyr, tv, color=C_REF, lw=0.7)
    a.plot(endyr[s0], tv[s0], 'o', ms=4.5, color=C_TRUE, zorder=3)
    w = int(np.argmax(np.where(np.arange(len(tv)) == s0, -np.inf, tv)))
    a.plot(endyr[w], tv[w], 'v', ms=4.5, color=C_WRONG, zorder=3)
    a.set_title(title)
    a.set_xlabel('Candidate year of last ring')
    if j == 0:
        a.set_ylabel('Match score (t)')
    a.set_xlim(1745, 2005); a.set_ylim(ylo, yhi)
    if j == 0:
        a.annotate('true date', xy=(endyr[s0], tv[s0]), xytext=(1915, tv[s0] + 0.9), fontsize=7, color=C_TRUE,
                   arrowprops=dict(arrowstyle='-', color=C_TRUE, lw=0.6))
        a.annotate('best wrong year', xy=(endyr[w], tv[w]), xytext=(1752, 6.3), fontsize=7, color=C_WRONG,
                   arrowprops=dict(arrowstyle='-', color=C_WRONG, lw=0.6))
    else:
        a.annotate('true date', xy=(endyr[s0], tv[s0]), xytext=(1905, 6.3), fontsize=7, color=C_TRUE,
                   arrowprops=dict(arrowstyle='-', color=C_TRUE, lw=0.6))
        a.annotate('best wrong year', xy=(endyr[w], tv[w]), xytext=(1752, 8.4), fontsize=7, color=C_WRONG,
                   arrowprops=dict(arrowstyle='-', color=C_WRONG, lw=0.6))
    panel_letter(a, letter)

out = FIG / 'fig1_problem.png'
fig.savefig(out)
plt.close(fig)
