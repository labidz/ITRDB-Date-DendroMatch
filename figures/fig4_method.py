"""Figure 4 of the paper (fig4_method.png). Run from any folder: python figures/fig4_method.py"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from figstyle import apply_figure_style, panel_letter, render_check, panel_crops, natural_earth_land  # noqa: E402
import glob as _glob, os, pathlib
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / 'figure_data'
FIG = HERE / 'output'; FIG.mkdir(exist_ok=True)

apply_figure_style(sizes=(9, 8, 7))
C_PIECE, C_TRUE, C_REF, C_W, C_HEAD = '#0072B2', '#D55E00', '#7f7f7f', '#0072B2', '#1d4f7a'
rng = np.random.default_rng(3)
K, NY, ytrue = 10, 48, 31
strength = np.array([1.6, 1.3, 0.2, 1.0, 0.1, 0.8, 0.3, 1.1, 0.0, 0.6])
E = rng.normal(0, 0.55, (K, NY)); E[:, ytrue] += strength * 1.3
wts = 0.25 + 0.75 * strength / strength.max()
pooled = (wts[:, None] * E).sum(0) + 0.6 * E.max(0)

# Methods:
# 1. Schematic of DendroMatch; the evidence grid, weights and pooled score are simulated for illustration, not model output.
# 2. Evidence grid: 10 references x 48 candidate years, Gaussian noise plus a true-year signal whose size differs by reference.
# 3. Weights grow with each reference's simulated informativeness; pooled score = weighted sum over references + 0.6 x max.
fig = plt.figure(figsize=(5.15, 3.45))
ax0 = fig.add_axes([0, 0, 1, 1]); ax0.axis('off'); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1)

def box(x, y, w, h, fc='#f4f4f4', ec='#bbbbbb'):
    ax0.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', fc=fc, ec=ec, lw=0.6))

def arrow(x0, y0, x1, y1):
    ax0.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color='#444444', lw=0.8, mutation_scale=7))

ax0.text(0.01, 0.975, 'Input', fontsize=8, va='top', fontweight='bold', color=C_HEAD)
box(0.01, 0.72, 0.20, 0.19)
ax0.text(0.02, 0.895, 'Undated piece', fontsize=7, va='top', color=C_PIECE)
axq = fig.add_axes([0.025, 0.735, 0.17, 0.11]); axq.axis('off')
axq.plot(rng.normal(size=50).cumsum() * 0.2 + rng.normal(size=50), color=C_PIECE, lw=0.8)
box(0.01, 0.10, 0.20, 0.58)
ax0.text(0.02, 0.665, 'Dated reference\nsites (up to 20,\nsame genus,\nwithin 300 km)', fontsize=7, va='top', color='#333333', linespacing=1.15)
axr = fig.add_axes([0.025, 0.115, 0.17, 0.36]); axr.axis('off')
for j in range(5):
    axr.plot(rng.normal(size=100) * 0.25 + j * 1.25, color=C_REF if j else '#333333', lw=0.6)
axr.text(101, 0, ' master', fontsize=7, va='center', color='#333333')
for j, lab in zip(range(1, 5), ['site 1', 'site 2', 'site 3', '...']):
    axr.text(101, j * 1.25, ' ' + lab, fontsize=7, va='center', color=C_REF)
axr.set_xlim(0, 150)

box(0.24, 0.28, 0.175, 0.63, fc='#eef4fa', ec='#9fbfdc')
ax0.text(0.25, 0.895, 'Evidence', fontsize=8, va='top', fontweight='bold', color=C_HEAD)
ax0.text(0.25, 0.77, 'for each reference\nand candidate year:\n\n- match scores\n  (t-values, sign\n  agreement)\n- learned features\n  (small 1-D CNN)\n- site descriptors\n  (distance, depth)\n\nnetwork $g$\n→ evidence', fontsize=7, va='top', color='#222222', linespacing=1.15)
arrow(0.21, 0.81, 0.24, 0.81); arrow(0.21, 0.40, 0.24, 0.40)

axh = fig.add_axes([0.47, 0.44, 0.27, 0.40])
axh.imshow(E, aspect='auto', cmap='viridis', interpolation='nearest')
axh.add_patch(plt.Rectangle((ytrue - 0.5, -0.5), 1, K, fill=False, ec=C_TRUE, lw=1.1))
axh.set_xticks([]); axh.set_yticks([])
for s in axh.spines.values(): s.set_visible(False)
axh.set_title(r'Evidence $\varepsilon_k(e)$', fontsize=8, loc='left', pad=11)
axh.text(ytrue, -0.7, 'true year', ha='center', va='bottom', fontsize=7, color=C_TRUE)
axh.set_ylabel('reference', fontsize=7, labelpad=2)
axh.set_xlabel('candidate year', fontsize=7, labelpad=2)
arrow(0.415, 0.78, 0.465, 0.78)

axw = fig.add_axes([0.75, 0.44, 0.055, 0.40])
axw.barh(np.arange(K), wts, color=C_W, height=0.7)
axw.set_ylim(K - 0.5, -0.5); axw.set_xlim(0, 1.15); axw.axis('off')
axw.set_title(r'trust $a_k$', fontsize=7, loc='left', pad=11)
ax0.text(0.83, 0.895, 'Pooling', fontsize=8, va='top', fontweight='bold', color=C_HEAD)
ax0.text(0.83, 0.77, 'trust network $w$:\nweight $a_k$ per\nreference from\nits descriptors\nand match\nsummary', fontsize=7, va='top', color='#222222', linespacing=1.15)

axs = fig.add_axes([0.47, 0.08, 0.27, 0.17])
axs.plot(np.arange(NY), pooled, color='#222222', lw=0.9)
axs.plot(ytrue, pooled[ytrue], 'o', ms=4, color=C_TRUE)
axs.set_xlim(-0.5, NY - 0.5); axs.set_yticks([]); axs.set_xticks([])
for s in ['top', 'right', 'left']: axs.spines[s].set_visible(False)
axs.set_title(r'Pooled score $S(e)$', fontsize=8, loc='left', pad=2)
arrow(0.605, 0.385, 0.605, 0.29)
ax0.text(0.83, 0.29, 'Decision', fontsize=8, va='top', fontweight='bold', color=C_HEAD)
ax0.text(0.83, 0.185, 'date: highest\n$S(e)$; confidence:\nsoftmax\nprobability', fontsize=7, va='top', color='#222222', linespacing=1.15)
arrow(0.75, 0.165, 0.822, 0.165)

out = FIG / 'fig4_method.png'
fig.savefig(out, pad_inches=0.02)
plt.close(fig)
