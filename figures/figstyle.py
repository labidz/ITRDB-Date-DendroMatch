"""Plain-matplotlib stand-ins for the figure helpers used while drafting the paper.

apply_figure_style sets the type sizes (titles and axis labels 9 pt, legends 8 pt, ticks 7 pt), open axes,
outward ticks, frameless legends, left-aligned titles and 400-dpi tight saving. render_check and panel_crops
are no-ops here (they were layout checks during drafting). Small styling differences from the published
figures are possible.
"""
import pathlib
import urllib.request

import matplotlib as mpl

NE_URL = 'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson'


def apply_figure_style(frame=None, font=None, sizes=(9, 8, 7), grid=False):
    base, mid, small = sizes
    mpl.rcParams.update({
        'font.size': base, 'axes.titlesize': base, 'axes.labelsize': base, 'legend.fontsize': mid,
        'xtick.labelsize': small, 'ytick.labelsize': small, 'axes.titlelocation': 'left', 'axes.titleweight': 'normal',
        'axes.spines.top': False, 'axes.spines.right': False, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'legend.frameon': False, 'axes.grid': bool(grid), 'savefig.dpi': 400, 'savefig.bbox': 'tight',
        'pdf.fonttype': 42, 'ps.fonttype': 42})


def panel_letter(ax, letter, dx=-0.18, dy=1.02, case='lower', fontsize=None):
    size = fontsize or mpl.rcParams['axes.titlesize'] + 1
    text = letter.lower() if case == 'lower' else letter.upper()
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=size, fontweight='bold', ha='left', va='bottom')


def render_check(fig, bbox_inches=None, final_width_in=None, min_pt=None):
    return dict.fromkeys(('overlaps', 'outside', 'cut', 'small', 'on_data'), ())


def panel_crops(fig, dpi=None, pad_px=6, bbox_inches=None, pad_inches=None):
    return {}


def natural_earth_land(folder):
    """Path of the Natural Earth 1:110m land GeoJSON (public domain), downloaded on first use."""
    path = pathlib.Path(folder) / 'ne_110m_land.geojson'
    if not path.exists():
        urllib.request.urlretrieve(NE_URL, path)
    return path
