"""Figure 3 of the paper (fig3_benchmark.png). Run from any folder: python figures/fig3_benchmark.py"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from figstyle import apply_figure_style, panel_letter, render_check, panel_crops, natural_earth_land  # noqa: E402
import glob as _glob, os, pathlib, json, re, collections, importlib.util
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / 'figure_data'
FIG = HERE / 'output'; FIG.mkdir(exist_ok=True)
apply_figure_style(sizes=(9, 8, 7))
spec = importlib.util.spec_from_file_location('smt', str(DATA / 'site_map_tokens.py'))
smt = importlib.util.module_from_spec(spec); spec.loader.exec_module(smt)
toks = [(c, int(a), int(b), int(n)) for c, a, b, n in re.findall(r'(?<![\w+-])([rvtoRVTO])(-?\d+)([+-]\d+)x(\d+)', ''.join(smt.SLICES))]
assert len(toks) == 1733 and sum(t[3] for t in toks) == 6492
land = json.load(open(natural_earth_land(DATA)))
polys = []
for f in land['features']:
    g = f['geometry']
    for poly in ([g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']):
        polys.append(np.array(poly[0]))
blocks = {}
for c, a, b, n in toks:
    if c.lower() in 'rvt':
        blocks[(a // 5, b // 5)] = c.lower()
assert collections.Counter(blocks.values()) == {'r': 96, 'v': 36, 't': 35}
COL = {'r': '#bdbdbd', 'v': '#F0E442', 't': '#0072B2'}
EDGE = {'r': '#9a9a9a', 'v': '#c9b800', 't': '#00507d'}
C_B, C_SITE, C_TRUE, C_Q = '#009E73', '#222222', '#D55E00', '#0072B2'
def draw_land(ax):
    ax.add_collection(PatchCollection([Polygon(p, closed=True) for p in polys], facecolor='#f3f3f3', edgecolor='#cfcfcf', lw=0.3, zorder=0))
def draw_blocks(ax, alpha=0.6):
    for (bi, bj), c in blocks.items():
        ax.add_patch(Rectangle((bj * 5, bi * 5), 5, 5, facecolor=COL[c], edgecolor=EDGE[c], lw=0.3, alpha=alpha, zorder=1))
def draw_sites(ax, scale):
    for cls, col in [('rvt', C_SITE), ('o', C_B)]:
        arr = np.array([(a + 0.5, b + 0.5, n) for c, a, b, n in toks if c in cls], float)
        ax.scatter(arr[:, 1], arr[:, 0], s=scale * np.sqrt(arr[:, 2]), color=col, lw=0, zorder=3)

# Methods:
# 1. Sites: the benchmark's 6,236 ITRDB sites that have at least one reference site, counted per 1-degree cell
#    (transcribed from the Kaggle run's log and checked against its totals); dot area grows with the number of sites.
# 2. Europe and North America folders: split by 5-degree latitude-longitude blocks into training (96 blocks),
#    validation (36) and test (35) at random with seed 20261209; squares show the blocks (all sites, with or without references).
# 3. Asia, South America, Africa and Oceania: never used for training or model selection (Track B).
# 4. Land: Natural Earth 1:110m land polygons, plate carree (longitude-latitude) projection.
# 5. Panels c-d are schematics with invented positions and years.
fig = plt.figure(figsize=(5.15, 4.95))
gsa = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], width_ratios=[1.25, 1, 1], hspace=0.34, wspace=0.3)
fig.subplots_adjust(left=0.045, right=0.99, top=0.94, bottom=0.04)
ax = fig.add_subplot(gsa[0, :])
draw_land(ax); draw_blocks(ax); draw_sites(ax, 0.9)
ax.set_xlim(-180, 180); ax.set_ylim(-58, 80); ax.set_aspect('equal')
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
ax.set_title('ITRDB sites and spatial blocks', pad=4)
ax.add_patch(Rectangle((-12, 34), 54, 38, fill=False, ec='#555555', lw=0.6, ls='--', zorder=4))
handles = [Rectangle((0, 0), 1, 1, fc=COL['r'], ec=EDGE['r'], alpha=0.6), Rectangle((0, 0), 1, 1, fc=COL['v'], ec=EDGE['v'], alpha=0.6),
           Rectangle((0, 0), 1, 1, fc=COL['t'], ec=EDGE['t'], alpha=0.6),
           Line2D([], [], marker='o', lw=0, color=C_SITE, ms=3), Line2D([], [], marker='o', lw=0, color=C_B, ms=3)]
ax.legend(handles, ['training block', 'validation block', 'test block (Track A)', 'site', 'Track B site'],
          loc='lower left', bbox_to_anchor=(-0.01, -0.03), fontsize=7, ncol=1, handlelength=1.0, handletextpad=0.4, labelspacing=0.25)

bx = fig.add_subplot(gsa[1, 0])
draw_land(bx); draw_blocks(bx, 0.65); draw_sites(bx, 2.2)
bx.set_xlim(-12, 42); bx.set_ylim(34, 72); bx.set_aspect('equal')
bx.set_xticks([]); bx.set_yticks([])
for s in bx.spines.values(): s.set_visible(True); s.set_color('#555555'); s.set_lw(0.6); s.set_ls('--')
bx.set_title('Europe (enlarged)', pad=6)

cx = fig.add_subplot(gsa[1, 1])
rng = np.random.default_rng(5)
cx.add_patch(Circle((0, 0), 300, fill=False, ec='#888888', lw=0.7, ls='--'))
same = []
for k in range(14):
    r = 300 * np.sqrt(rng.uniform(0.02, 0.95)); th = rng.uniform(0, 2 * np.pi)
    same.append((r * np.cos(th), r * np.sin(th)))
same = np.array(same)
for x, y in same:
    cx.plot([0, x], [0, y], color='#bbbbbb', lw=0.5, zorder=1)
cx.scatter(same[:, 0], same[:, 1], s=9, color=C_SITE, lw=0, zorder=3)
oth = np.array([[150, -170], [-210, 60], [90, 220]])
cx.scatter(oth[:, 0], oth[:, 1], s=10, facecolors='white', edgecolors='#777777', lw=0.7, zorder=3)
cx.scatter([340, -330], [180, -160], s=9, color='#bbbbbb', lw=0, zorder=3)
cx.scatter([12], [-14], marker='x', s=16, color='#777777', lw=0.9, zorder=4)
cx.scatter([0], [0], marker='*', s=55, color=C_Q, lw=0, zorder=5)
cx.text(0, -340, '300 km', ha='center', va='top', fontsize=7, color='#777777')
cx.set_xlim(-400, 400); cx.set_ylim(-420, 360); cx.set_aspect('equal'); cx.axis('off')
cx.set_title('Reference selection', pad=6)
hc = [Line2D([], [], marker='*', lw=0, color=C_Q, ms=6), Line2D([], [], marker='o', lw=0, color=C_SITE, ms=3),
      Line2D([], [], marker='o', lw=0, mfc='white', mec='#777777', ms=3.5), Line2D([], [], marker='x', lw=0, color='#777777', ms=4)]
cx.legend(hc, ['undated site', 'reference', 'other genus', 'same stand'], loc='upper center', bbox_to_anchor=(0.5, 0.0), fontsize=7,
          ncol=2, handlelength=0.8, handletextpad=0.3, columnspacing=0.6, labelspacing=0.2)

dx_ = fig.add_subplot(gsa[1, 2])
true = 1750
rows = [('all years', 1520, 1880), ('101-yr window', true - 63, true + 37), ('41-yr window', true - 12, true + 28)]
for i, (lab, lo, hi) in enumerate(rows):
    y = 2 - i
    dx_.plot([lo, hi], [y, y], color='#555555', lw=4.5, solid_capstyle='butt', alpha=0.35 if i == 0 else 0.75)
    dx_.text(1520, y + 0.33, lab, fontsize=7, va='bottom', ha='left', color='#333333')
dx_.axvline(true, color=C_TRUE, lw=1.0, ymin=0.16, ymax=0.9)
dx_.text(true, -0.62, 'true year', color=C_TRUE, fontsize=7, ha='center', va='top')
dx_.set_xlim(1510, 1890); dx_.set_ylim(-1.15, 2.75); dx_.axis('off')
dx_.set_title('Track C windows', pad=6)

fig.canvas.draw()
r = fig.canvas.get_renderer()
for a, letter in [(ax, 'a'), (bx, 'b'), (cx, 'c'), (dx_, 'd')]:
    t = a._left_title if a._left_title.get_text() else a.title
    tb = t.get_window_extent(r).transformed(fig.transFigure.inverted())
    fig.text(tb.x0 - 0.01, tb.y1, letter, fontsize=10, fontweight='bold', ha='right', va='top')
out = FIG / 'fig3_benchmark.png'
fig.savefig(out, pad_inches=0.02)
plt.close(fig)
