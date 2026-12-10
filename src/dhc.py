#!/usr/bin/env python3
"""Headroom check for learned tree-ring dating (results/dendro_headroom/preregistration.md).

Classical crossdating only (no learning). Modes:
  download  fetch ITRDB raw ring-width files (NOAA template text) for Europe and North America
  synth     write synthetic files in the same format (pipeline test)
  analyse   parse, build chronologies, date short windows, bootstrap, decision
"""
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

OUT = os.environ.get('DHC_OUT', '/kaggle/working/dhc')
RAW = os.path.join(OUT, 'raw')
BASE = 'https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/'
REGIONS = ['europe/', 'northamerica/usa/', 'northamerica/canada/', 'northamerica/mexico/']
SEED = 20261209
LS = [50, 30, 80, 100]
NQ = {50: 3, 30: 2, 80: 2, 100: 2}
RADIUS_KM, GROUP_KM, NREF = 300.0, 2.0, 20
MIN_TREES, MIN_DEPTH, MIN_RUN, EDGE, MINFRAC, EPS = 4, 3, 30, 3, 0.8, 0.001
SIG = math.sqrt(math.log(2) / (2 * math.pi ** 2)) * 32.0      # Gaussian low-pass, 50% response at 32 years
BASIC = ['TBP', 'TH', 'SPL']
METHODS = BASIC + ['FUSE']
REG_CONDS = ['R1max', 'R2mean', 'R2s', 'R3master']
CONDS = REG_CONDS + ['R4own']
B = int(os.environ.get('DHC_B', '2000'))
WORKERS = int(os.environ.get('DHC_WORKERS', str(os.cpu_count() or 2)))
LIMIT = int(os.environ.get('DHC_LIMIT', '0'))
UA = {'User-Agent': 'Mozilla/5.0 (academic research; tree-ring crossdating benchmark)'}
TRW_RE = re.compile(r'^([a-z]+[0-9]+)-rwl-noaa\.txt$', re.I)
VAR_BAD = re.compile(r'earlywood|latewood|density|blue', re.I)
KEYS = {'Site_Name': 'name', 'Northernmost_Latitude': 'lat_n', 'Southernmost_Latitude': 'lat_s',
        'Easternmost_Longitude': 'lon_e', 'Westernmost_Longitude': 'lon_w', 'Species_Name': 'species',
        'Tree_Species_Code': 'spcode', 'Time_Unit': 'time_unit'}


# ----------------------------------------------------------------------------------------------- download
def get(url, tries=4, timeout=90):
    err = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(3 * (i + 1))
    raise err


def download():
    os.makedirs(RAW, exist_ok=True)
    jobs, listing = [], {}
    for reg in REGIONS:
        html = get(BASE + reg).decode('utf-8', 'replace')
        names = sorted(set(re.findall(r'href="([^"?/][^"]*?-rwl-noaa\.txt)"', html)))
        keep = [n for n in names if TRW_RE.match(n)]
        if LIMIT:
            keep = keep[:LIMIT]
        listing[reg] = dict(listed=len(names), kept=len(keep))
        print(f'{reg}: {len(names)} text files listed, {len(keep)} total-ring-width candidates', flush=True)
        jobs += [(reg, n) for n in keep]

    def fetch(job):
        reg, n = job
        dest = os.path.join(RAW, reg.strip('/').replace('/', '_') + '_' + n)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            return 'cached'
        try:
            data = get(BASE + reg + n)
        except Exception as e:  # noqa: BLE001
            return 'fail ' + type(e).__name__
        with open(dest + '.part', 'wb') as f:
            f.write(data)
        os.replace(dest + '.part', dest)
        return 'ok'

    tally, t0 = {}, time.time()
    with ThreadPoolExecutor(12) as ex:
        for i, r in enumerate(ex.map(fetch, jobs)):
            tally[r] = tally.get(r, 0) + 1
            if (i + 1) % 500 == 0:
                print(f'  {i + 1}/{len(jobs)} {tally} {time.time() - t0:.0f}s', flush=True)
    size = sum(os.path.getsize(os.path.join(RAW, f)) for f in os.listdir(RAW))
    info = dict(date_utc=time.strftime('%Y-%m-%d %H:%M', time.gmtime()), listing=listing, tally=tally,
                files=len(os.listdir(RAW)), megabytes=round(size / 1e6, 1))
    json.dump(info, open(os.path.join(OUT, 'download.json'), 'w'), indent=1)
    print('download done', info, flush=True)


# ----------------------------------------------------------------------------------------------- synthetic
def synth():
    """Clusters of sites sharing a regional signal; each site adds a stand signal; each tree adds noise."""
    rng = np.random.default_rng(1)
    os.makedirs(RAW, exist_ok=True)
    years = np.arange(1500, 2001)

    def ar1(n, phi=0.3):
        e = rng.normal(size=n)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        return x
    k = 0
    for c, (lat, lon, genus, reg) in enumerate([(45, 10, 'Pinus', 'europe'), (46, 12, 'Quercus', 'europe'),
                                                 (35, -110, 'Pinus', 'northamerica_usa'),
                                                 (37, -112, 'Pinus', 'northamerica_usa')]):
        regional = ar1(len(years))
        for s in range(8):
            k += 1
            code = f'{"syn" if reg == "europe" else "sya"}{k:03d}'
            stand = ar1(len(years), 0.5) * 0.6
            cols, names = [], []
            for t in range(rng.integers(5, 10)):
                start = int(rng.integers(1500, 1850))
                end = int(rng.integers(start + 80, 2001))
                age = np.arange(end - start + 1)
                idx = slice(start - 1500, end - 1500 + 1)
                sig = 0.25 * (regional[idx] + stand[idx] + rng.normal(scale=0.9, size=len(age)))
                w = (0.4 + 2.0 * np.exp(-age / 60)) * np.exp(sig)
                w[sig < -0.95] = 0.0                     # rare locally absent rings
                for core in 'AB':
                    v = np.full(len(years), np.nan)
                    v[idx] = np.round(w * np.exp(rng.normal(scale=0.05, size=len(age))), 2)
                    cols.append(v)
                    names.append(f'{code.upper()}{t:02d}{core}_raw')
            dlat, dlon = rng.normal(scale=0.6), rng.normal(scale=0.6)
            hdr = ['# Tree Ring', f'#   Site_Name: synthetic {code}', f'#   Northernmost_Latitude: {lat + dlat:.4f}',
                   f'#   Southernmost_Latitude: {lat + dlat:.4f}', f'#   Easternmost_Longitude: {lon + dlon:.4f}',
                   f'#   Westernmost_Longitude: {lon + dlon:.4f}', f'#   Species_Name: {genus} synthetica',
                   '#   Tree_Species_Code: SYNT', '#   Time_Unit: CE', '# Missing_Values: NA',
                   '## age_CE\tage, , , year Common Era, , , , ,N']
            hdr += [f'## {n}\ttree ring width, , , millimeter, , , , ,N' for n in names]
            body = ['age_CE\t' + '\t'.join(names)]
            arr = np.array(cols).T
            for i, y in enumerate(years):
                if np.isfinite(arr[i]).any():
                    body.append(str(y) + '\t' + '\t'.join('NA' if not np.isfinite(x) else f'{x:g}' for x in arr[i]))
            with open(os.path.join(RAW, f'{reg}_{code}-rwl-noaa.txt'), 'w') as f:
                f.write('\n'.join(hdr + body) + '\n')
    # an earlywood file that must be dropped by the variable check
    with open(os.path.join(RAW, f'europe_syn999-rwl-noaa.txt'), 'w') as f:
        f.write('#   Site_Name: early\n#   Time_Unit: CE\n## X01A_raw\tearlywood width, , , millimeter\n'
                'age_CE\tX01A_raw\n' + '\n'.join(f'{y}\t0.5' for y in range(1800, 1900)) + '\n')
    print('synthetic files', len(os.listdir(RAW)))


# ----------------------------------------------------------------------------------------------- parsing
def fnum(s):
    try:
        return float(str(s).split()[0])
    except Exception:  # noqa: BLE001
        return float('nan')


def parse_file(fname):
    base = fname[:-len('-rwl-noaa.txt')]
    region, code = base.rsplit('_', 1)
    with open(os.path.join(RAW, fname), encoding='utf-8', errors='replace') as f:
        lines = f.read().splitlines()
    meta, bad, hdr = {}, False, None
    for i, ln in enumerate(lines):
        if ln.startswith('#'):
            s = ln.lstrip('#').strip()
            if ln.startswith('##'):
                if not s.lower().startswith('age') and VAR_BAD.search(s):
                    bad = True
                continue
            m = re.match(r'([A-Za-z_]+)\s*:\s*(.*)$', s)
            if m and m.group(1) in KEYS and KEYS[m.group(1)] not in meta:
                meta[KEYS[m.group(1)]] = m.group(2).strip()
            continue
        if ln.strip():
            hdr = i
            break
    if bad:
        return None, 'not_total_width'
    if hdr is None:
        return None, 'no_data'
    if 'BP' in meta.get('time_unit', 'CE').upper():
        return None, 'BP'
    body = [ln for ln in lines[hdr:] if ln.strip() and not ln.startswith('#')]
    try:
        df = pd.read_csv(io.StringIO('\n'.join(body)), sep='\t', na_values=['NA', 'NaN', 'nan', ''],
                         low_memory=False)
    except Exception:  # noqa: BLE001
        return None, 'read_fail'
    if df.shape[1] < 2 or 'bp' in str(df.columns[0]).lower():
        return None, 'bad_table'
    yrs = pd.to_numeric(df.iloc[:, 0], errors='coerce').to_numpy()
    vals = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    ok = np.isfinite(yrs)
    if ok.sum() < MIN_RUN:
        return None, 'short'
    yrs, vals = yrs[ok].astype(int), vals[ok]
    y0 = int(yrs.min())
    full = np.full((int(yrs.max()) - y0 + 1, vals.shape[1]), np.nan)
    full[yrs - y0] = vals
    full[full < 0] = np.nan
    if not np.isfinite(full).any():
        return None, 'empty'
    med = float(np.nanmedian(full))
    scaled = med > 20
    if scaled:
        full = full / 100.0
    lat = np.nanmean([fnum(meta.get('lat_n')), fnum(meta.get('lat_s'))]) if ('lat_n' in meta or 'lat_s' in meta) else np.nan
    lon = np.nanmean([fnum(meta.get('lon_e')), fnum(meta.get('lon_w'))]) if ('lon_e' in meta or 'lon_w' in meta) else np.nan
    sp = meta.get('species', '').strip()
    genus = sp.split()[0].capitalize() if sp else ('SP_' + meta.get('spcode', 'NA')[:2].upper())
    series = []
    for j, col in enumerate(df.columns[1:]):
        v = full[:, j]
        fin = np.isfinite(v).astype(int)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], fin, [0]])))
        if len(edges) == 0:
            continue
        st, en = edges[0::2], edges[1::2]
        k = int(np.argmax(en - st))
        if en[k] - st[k] < MIN_RUN:
            continue
        name = re.sub(r'_raw$', '', str(col))
        stem = re.sub(r'[A-Za-z]+$', '', name)
        digit_rule = stem == name            # no core letter: take the last digit as the core number
        if digit_rule:
            stem = name[:-1]
        tree = stem.rstrip('-_. ') or name
        series.append(dict(name=name, tree=tree, digit_rule=digit_rule, start=y0 + int(st[k]),
                           w=v[st[k]:en[k]].astype(np.float64)))
    if not series:
        return None, 'no_series'
    return dict(code=code, region=region, lat=float(lat), lon=float(lon), genus=genus,
                spcode=meta.get('spcode', ''), scaled=bool(scaled), series=series), 'ok'


# ----------------------------------------------------------------------------------------------- transforms
def prep(w):
    """Zero widths (missing rings) -> half the smallest positive width of the series, so logs stay finite."""
    w = np.array(w, dtype=float)
    pos = w[w > 0]
    w[w <= 0] = 0.5 * pos.min() if len(pos) else EPS
    return w


def winsor(x, k=4.0):
    """Clip at median +- k robust SD (1.4826 MAD) so one extreme year cannot dominate a correlation."""
    med = np.nanmedian(x)
    mad = 1.4826 * np.nanmedian(np.abs(x - med))
    if np.isfinite(mad) and mad > 0:
        x = np.clip(x, med - k * mad, med + k * mad)
    return x


def t_tbp(w):
    w = prep(w)
    x = np.log(100.0 * w / np.convolve(w, np.ones(5) / 5.0, mode='same'))
    x[:2] = np.nan
    x[-2:] = np.nan
    return winsor(x)


def t_th(w):
    w = prep(w)
    x = np.empty(len(w))
    x[0] = np.nan
    x[1:] = 100.0 * np.log(w[1:] / w[:-1])
    return winsor(x)


def prewhiten(x, pmax=3):
    n = len(x)
    xc = x - x.mean()
    best_aic, best = np.inf, xc
    for p in range(pmax + 1):
        if n - p < 12:
            break
        if p == 0:
            res = xc.copy()
        else:
            Y = xc[p:]
            X = np.column_stack([xc[p - i - 1:n - i - 1] for i in range(p)])
            beta = np.linalg.lstsq(X, Y, rcond=None)[0]
            res = np.full(n, np.nan)
            res[p:] = Y - X @ beta
        m = n - p
        aic = m * math.log(float(np.nansum(res ** 2)) / m + 1e-12) + 2 * p
        if aic < best_aic:
            best_aic, best = aic, res
    return best


def t_spl(w):
    lw = np.log(prep(w))
    return winsor(prewhiten(lw - gaussian_filter1d(lw, SIG, mode='nearest')))


TRANS = {'TBP': t_tbp, 'TH': t_th, 'SPL': t_spl}


# ----------------------------------------------------------------------------------------------- sliding scores
def slide_t(ref, q, L):
    rm = np.isfinite(ref).astype(float)
    r0 = np.where(rm > 0, ref, 0.0)
    qm = np.isfinite(q).astype(float)
    q0 = np.where(qm > 0, q, 0.0)
    n = np.correlate(rm, qm, 'valid')
    sq = np.correlate(rm, q0, 'valid')
    sr = np.correlate(r0, qm, 'valid')
    sqq = np.correlate(rm, q0 * q0, 'valid')
    srr = np.correlate(r0 * r0, qm, 'valid')
    sqr = np.correlate(r0, q0, 'valid')
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (n * sqr - sq * sr) / np.sqrt((n * sqq - sq * sq) * (n * srr - sr * sr))
        t = r * np.sqrt(np.maximum(n - 2, 0)) / np.sqrt(np.maximum(1 - r * r, 1e-9))
    t[~(n >= MINFRAC * L)] = -np.inf
    t[~np.isfinite(t)] = -np.inf
    return t


def slide_glk(ref_th, q_th, L):
    gr = np.sign(np.nan_to_num(ref_th, nan=0.0))
    gq = np.sign(np.nan_to_num(q_th, nan=0.0))
    agree = (np.correlate((gr > 0).astype(float), (gq > 0).astype(float), 'valid')
             + np.correlate((gr < 0).astype(float), (gq < 0).astype(float), 'valid'))
    tot = np.correlate((gr != 0).astype(float), (gq != 0).astype(float), 'valid')
    with np.errstate(invalid='ignore', divide='ignore'):
        z = 2.0 * np.sqrt(tot) * (agree / tot - 0.5)
    z[~(tot >= MINFRAC * (L - 1))] = -np.inf
    z[~np.isfinite(z)] = -np.inf
    return z


def score_ref(chron, qx, L):
    """chron: dict method -> array on a year grid starting at chron['y0']. Returns (E0, dict method -> scores)."""
    if len(chron['TBP']) < L:
        return chron['y0'] + L - 1, {m: np.full(0, -np.inf) for m in METHODS}
    s = {m: slide_t(chron[m], qx[m], L) for m in BASIC}
    g = slide_glk(chron['TH'], qx['TH'], L)
    with np.errstate(invalid='ignore'):
        f = (s['TBP'] + s['TH'] + g) / math.sqrt(3.0)
    f[~np.isfinite(f)] = -np.inf
    s['FUSE'] = f
    return chron['y0'] + L - 1, s


# ----------------------------------------------------------------------------------------------- chronologies
SITES, SER_T, CHRON, NEIGH, DIST_NEAR = [], [], [], [], None
SAME_TREE_R = 0.85


def transform_site(si):
    """Each series of a site with its three transformed versions (on the series' own years)."""
    return [dict(start=x['start'], tree=x['tree'], n=len(x['w']), **{m: TRANS[m](x['w']) for m in BASIC})
            for x in SITES[si]['series']]


def chron_of(sers):
    """Chronology: per-method mean of transformed series in years with >= MIN_DEPTH series (cov = depth ok)."""
    if not sers:
        return None
    y0 = min(x['start'] for x in sers)
    n = max(x['start'] + x['n'] for x in sers) - y0
    depth = np.zeros(n)
    out = dict(y0=y0)
    for x in sers:
        depth[x['start'] - y0:x['start'] - y0 + x['n']] += 1
    for m in BASIC:
        tot, cnt = np.zeros(n), np.zeros(n)
        for x in sers:
            a = x['start'] - y0
            v = x[m]
            ok = np.isfinite(v)
            tot[a:a + x['n']] += np.where(ok, v, 0.0)
            cnt[a:a + x['n']] += ok
        with np.errstate(invalid='ignore', divide='ignore'):
            v = tot / cnt
        v[(depth < MIN_DEPTH) | (cnt < 1)] = np.nan
        out[m] = v
    out['cov'] = depth >= MIN_DEPTH
    return out


def overlap_r(x, y):
    """Pearson r of the TBP-transformed series x and y over shared years (nan if < 30 shared valid years)."""
    a = max(x['start'], y['start'])
    b = min(x['start'] + x['n'], y['start'] + y['n'])
    if b - a < 30:
        return np.nan
    u = x['TBP'][a - x['start']:b - x['start']]
    v = y['TBP'][a - y['start']:b - y['start']]
    ok = np.isfinite(u) & np.isfinite(v)
    if ok.sum() < 30:
        return np.nan
    return float(np.corrcoef(u[ok], v[ok])[0, 1])


def master_of(chs):
    """Regional master: per-method mean of site chronologies on a common grid; covered where any site covers."""
    y0 = min(c['y0'] for c in chs)
    y1 = max(c['y0'] + len(c['TBP']) - 1 for c in chs)
    n = y1 - y0 + 1
    out = dict(y0=y0, cov=np.zeros(n, bool))
    for m in BASIC:
        tot, cnt = np.zeros(n), np.zeros(n)
        for c in chs:
            a = c['y0'] - y0
            v = c[m]
            ok = np.isfinite(v)
            tot[a:a + len(v)] += np.where(ok, v, 0.0)
            cnt[a:a + len(v)] += ok
        with np.errstate(invalid='ignore', divide='ignore'):
            out[m] = np.where(cnt > 0, tot / cnt, np.nan)
    for c in chs:
        a = c['y0'] - y0
        out['cov'][a:a + len(c['cov'])] |= c['cov']
    return out


def window_ok(cov_y0, cov, a, L, edge):
    """True if years [a-edge, a+L-1+edge] all covered."""
    i0 = a - edge - cov_y0
    i1 = a + L - 1 + edge - cov_y0
    return i0 >= 0 and i1 < len(cov) and bool(cov[i0:i1 + 1].all())


def place(grid_y0, grid_n, E0, sc):
    out = np.full(grid_n, -np.inf)
    a = E0 - grid_y0
    lo, hi = max(a, 0), min(a + len(sc), grid_n)
    if hi > lo:
        out[lo:hi] = sc[lo - a:hi - a]
    return out


def eval_site(si):
    s = SITES[si]
    refs = NEIGH[si]
    if not refs:
        return []
    rng = np.random.default_rng([SEED, si])
    ref_ch = [CHRON[j] for j in refs]
    mast = master_of(ref_ch)
    sers = SER_T[si]
    rows = []
    for L in LS:
        order = rng.permutation(len(s['series']))
        used_trees, made = set(), 0
        for k in order:
            if made >= NQ[L]:
                break
            x = s['series'][k]
            if x['tree'] in used_trees or len(x['w']) < L + 2 * EDGE:
                continue
            keep = [y for j, y in enumerate(sers) if j != k and y['tree'] != x['tree']
                    and not (overlap_r(sers[k], y) > SAME_TREE_R)]
            own = chron_of(keep)
            if own is None or not own['cov'].any():
                continue
            starts = [a for a in range(x['start'] + EDGE, x['start'] + len(x['w']) - L - EDGE + 1)
                      if window_ok(mast['y0'], mast['cov'], a, L, EDGE) and window_ok(own['y0'], own['cov'], a, L, EDGE)]
            if not starts:
                continue
            a = int(starts[rng.integers(len(starts))])
            used_trees.add(x['tree'])
            made += 1
            w = x['w'][a - x['start']:a - x['start'] + L]
            qx = {m: TRANS[m](w) for m in BASIC}
            e_true = a + L - 1
            # common candidate grid: end years whose whole window is covered by master and own
            gy0 = max(mast['y0'], own['y0']) + L - 1
            gy1 = min(mast['y0'] + len(mast['cov']), own['y0'] + len(own['cov'])) - 1
            if gy1 < gy0:
                continue
            gn = gy1 - gy0 + 1
            cand = np.array([window_ok(mast['y0'], mast['cov'], E - L + 1, L, 0)
                             and window_ok(own['y0'], own['cov'], E - L + 1, L, 0) for E in range(gy0, gy1 + 1)])
            fy0 = mast['y0'] + L - 1
            fn = len(mast['cov']) - L + 1
            cand_full = np.array([window_ok(mast['y0'], mast['cov'], E - L + 1, L, 0) for E in range(fy0, fy0 + fn)])
            res = {}
            per_ref = [score_ref(c, qx, L) for c in ref_ch]
            E0, scm = score_ref(mast, qx, L)
            E0o, sco = score_ref(own, qx, L)
            for m in METHODS:
                stack = np.array([place(gy0, gn, e0, sc[m]) for e0, sc in per_ref])
                fin = np.isfinite(stack)
                k_cov = fin.sum(0)
                sums = np.where(fin, stack, 0.0).sum(0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    sc_mean = np.where(k_cov > 0, sums / np.maximum(k_cov, 1), -np.inf)
                    sc_st = np.where(k_cov > 0, sums / np.sqrt(np.maximum(k_cov, 1)), -np.inf)
                sc_max = stack.max(0)
                sc_mast = place(gy0, gn, E0, scm[m])
                sc_own = place(gy0, gn, E0o, sco[m])
                for cname, sc in zip(CONDS, [sc_max, sc_mean, sc_st, sc_mast, sc_own]):
                    sc = np.where(cand, sc, -np.inf)
                    res[f'{cname}_{m}'] = int(gy0 + int(np.argmax(sc)) == e_true and np.isfinite(sc.max()))
                full = place(fy0, fn, E0, scm[m])
                full = np.where(cand_full, full, -np.inf)
                res[f'R3full_{m}'] = int(fy0 + int(np.argmax(full)) == e_true and np.isfinite(full.max()))
            rows.append(dict(site=s['code'], region=s['region'], genus=s['genus'], L=L, end=e_true,
                             n_refs=len(refs), d_near=float(DIST_NEAR[si]), n_cand=int(cand.sum()),
                             n_cand_full=int(cand_full.sum()), has_zero=int((w == 0).any()), **res))
    return rows


def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def boot_acc(df, cols, B=B, seed=SEED):
    """Cluster bootstrap over sites: per-column accuracy draws (B x len(cols))."""
    g = df.groupby('site')
    sums = g[cols].sum().to_numpy(float)
    ns = g.size().to_numpy(float)
    rng = np.random.default_rng(seed)
    S = len(ns)
    W = rng.multinomial(S, np.full(S, 1.0 / S), size=B).astype(float)
    return (W @ sums) / (W @ ns)[:, None]


def analyse():
    global SITES, SER_T, CHRON, NEIGH, DIST_NEAR
    t0 = time.time()
    files = sorted(f for f in os.listdir(RAW) if f.endswith('-rwl-noaa.txt'))
    with Pool(WORKERS) as pool:
        parsed = pool.map(parse_file, files, chunksize=16)
    status = {}
    for _, st in parsed:
        status[st] = status.get(st, 0) + 1
    sites = [p for p, st in parsed if st == 'ok' and np.isfinite(p['lat']) and np.isfinite(p['lon'])]
    print(f'parsed {len(files)} files: {status}; with coordinates: {len(sites)}; '
          f'unit-rescaled files: {sum(s["scaled"] for s in sites)}  ({time.time() - t0:.0f}s)', flush=True)
    # exact duplicate series
    seen, dup = set(), 0
    for s in sorted(sites, key=lambda z: z['code']):
        keep = []
        for x in s['series']:
            key = (x['start'], len(x['w']), hashlib.md5(np.round(x['w'], 3).tobytes()).hexdigest())
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            keep.append(x)
        s['series'] = keep
    sites = [s for s in sites if s['series']]
    SITES = sites
    nser = sum(len(s['series']) for s in sites)
    ndig = sum(x['digit_rule'] for s in sites for x in s['series'])
    print(f'exact duplicate series removed: {dup}; sites: {len(sites)}; series: {nser}; '
          f'tree id from the last-digit rule: {ndig}', flush=True)
    # missing rings (zeros)
    rings = sum(len(x['w']) for s in sites for x in s['series'])
    zeros = sum(int((x['w'] == 0).sum()) for s in sites for x in s['series'])
    ser_z = sum(int((x['w'] == 0).any()) for s in sites for x in s['series'])
    gen = {}
    for s in sites:
        d = gen.setdefault(s['genus'], [0, 0, 0, 0])
        for x in s['series']:
            d[0] += len(x['w'])
            d[1] += int((x['w'] == 0).sum())
            d[2] += 1
            d[3] += int((x['w'] == 0).any())
    top = sorted(gen.items(), key=lambda kv: -kv[1][0])[:12]
    missing = dict(rings=rings, zero_rings=zeros, zero_per_1000=round(1000 * zeros / max(rings, 1), 3),
                   series=nser, series_with_zero=ser_z, share_series_with_zero=round(ser_z / max(nser, 1), 4),
                   by_genus={k: dict(rings=v[0], zero_per_1000=round(1000 * v[1] / max(v[0], 1), 3), series=v[2],
                                     share_series_with_zero=round(v[3] / max(v[2], 1), 4)) for k, v in top})
    print('missing rings:', json.dumps(missing)[:600], flush=True)
    # chronologies
    with Pool(WORKERS) as pool:
        SER_T = pool.map(transform_site, range(len(sites)), chunksize=16)
    CHRON = [chron_of(x) for x in SER_T]
    print(f'chronologies built ({time.time() - t0:.0f}s)', flush=True)
    # groups (same genus within GROUP_KM) and neighbours
    lat = np.array([s['lat'] for s in sites])
    lon = np.array([s['lon'] for s in sites])
    genus = np.array([s['genus'] for s in sites])
    N = len(sites)
    parent = list(range(N))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    D = np.zeros((N, N), np.float32)
    for i in range(N):
        D[i] = haversine(lat[i], lon[i], lat, lon)
    for i in range(N):
        for j in np.flatnonzero((D[i] < GROUP_KM) & (genus == genus[i])):
            if j > i:
                parent[find(i)] = find(int(j))
    grp = np.array([find(i) for i in range(N)])
    has_ch = np.array([bool(c['cov'].any()) for c in CHRON])
    NEIGH, DIST_NEAR = [], np.full(N, np.nan)
    for i in range(N):
        ok = (genus == genus[i]) & (grp != grp[i]) & (D[i] <= RADIUS_KM) & has_ch
        idx = np.flatnonzero(ok)
        idx = idx[np.argsort(D[i, idx])][:NREF]
        NEIGH.append([int(j) for j in idx])
        if len(idx):
            DIST_NEAR[i] = D[i, idx[0]]
    elig = [i for i in range(N) if NEIGH[i] and len({x['tree'] for x in sites[i]['series']}) >= MIN_TREES]
    print(f'groups: {len(set(grp))}; eligible query sites: {len(elig)} ({time.time() - t0:.0f}s)', flush=True)
    rows = []
    with Pool(WORKERS) as pool:
        for k, r in enumerate(pool.imap_unordered(eval_site, elig, chunksize=4)):
            rows += r
            if (k + 1) % 200 == 0:
                print(f'  evaluated {k + 1}/{len(elig)} sites, {len(rows)} queries ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'queries.csv'), index=False)
    summary = dict(files=len(files), parse_status=status, sites=len(sites), series=nser, duplicates_removed=dup,
                   eligible_sites=len(elig), missing_rings=missing, by_L={})
    for L in LS:
        d = df[df.L == L]
        acc = {c: round(float(d[c].mean()), 4) for c in d.columns if c.split('_')[0] in CONDS + ['R3full']}
        summary['by_L'][L] = dict(queries=len(d), sites=int(d.site.nunique()), acc=acc,
                                  median_candidates=float(d.n_cand.median()), median_refs=float(d.n_refs.median()),
                                  share_windows_with_zero=round(float(d.has_zero.mean()), 4))
    d = df[df.L == 50]
    reg_cols = [f'{c}_{m}' for c in REG_CONDS for m in METHODS]
    own_cols = [f'R4own_{m}' for m in METHODS]
    best_reg = max(reg_cols, key=lambda c: d[c].mean())
    best_own = max(own_cols, key=lambda c: d[c].mean())
    bs = boot_acc(d, [best_reg, best_own])
    gap = 100 * (d[best_own].mean() - d[best_reg].mean())
    gb = 100 * (bs[:, 1] - bs[:, 0])
    lo, hi = np.percentile(gb, [2.5, 97.5])
    d100 = df[df.L == 100]
    sanity = float(d100['R4own_TBP'].mean()) if len(d100) else float('nan')
    if not sanity >= 0.90:
        decision = 'INVALID'
    elif gap < 5:
        decision = 'KILL'
    elif gap >= 10 and lo >= 5:
        decision = 'GO'
    else:
        decision = 'BORDERLINE'
    ci = {}
    for c in [best_reg, best_own]:
        b1 = boot_acc(d, [c])[:, 0]
        ci[c] = [round(100 * float(d[c].mean()), 2)] + [round(100 * float(v), 2) for v in np.percentile(b1, [2.5, 97.5])]
    summary.update(primary=dict(L=50, best_regional=best_reg, best_own_site=best_own, acc_pct_ci=ci,
                                gap_points=round(gap, 2), gap_ci=[round(lo, 2), round(hi, 2)],
                                sanity_own_TBP_L100=round(sanity, 4), decision=decision),
                   runtime_s=round(time.time() - t0))
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary['primary'], indent=1))
    print('DECISION:', decision, flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else 'analyse'
    {'download': download, 'synth': synth, 'analyse': analyse}[mode]()
