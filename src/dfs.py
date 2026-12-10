#!/usr/bin/env python3
"""Full study: learned tree-ring dating benchmark (results/dendro_fullstudy/protocol.md).

Modes:
  download        ITRDB raw ring widths: region set A (Europe, North America) and B (Asia, S. America, Africa, Oceania)
  synth           synthetic files in the same format (pipeline test)
  prep            parse, chronologies, references, splits, queries (set A identical to the kill test)
  cpu             GBM-Rank training, classical + GBM evaluation, robustness and reference-count runs, leakage audit
  gpu <0|1>       one GPU queue of model training jobs (main model, Siamese-CNN, ablations, sensitivity)
  analyse         all tables, statistics, theory test
"""
import functools
import hashlib
import json
import math
import os
import pickle
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dhc  # noqa: E402

QUICK = os.environ.get('DFS_QUICK', '0') == '1'
DATA = os.environ.get('DFS_DATA', '/tmp/dfs_data')
OUT = os.environ.get('DFS_OUT', '/kaggle/working/dfs')
RAW = os.path.join(DATA, 'raw')
STORE = os.path.join(DATA, 'store.pkl')
JOBS = os.path.join(OUT, 'jobs')
dhc.RAW, dhc.OUT = RAW, DATA

SEED = 20261209
BLOCK_DEG = float(os.environ.get('DFS_BLOCK_DEG', '5'))
SPLIT_P = (0.6, 0.2, 0.2)
REG_A = ['europe/', 'northamerica/usa/', 'northamerica/canada/', 'northamerica/mexico/']
REG_B = ['asia/', 'southamerica/', 'africa/', 'australia/']
SET_A = {'europe', 'northamerica_usa', 'northamerica_canada', 'northamerica_mexico'}
SET_B = {'asia', 'southamerica', 'africa', 'australia'}
CONT = {'europe': 'Europe', 'northamerica_usa': 'North America', 'northamerica_canada': 'North America',
        'northamerica_mexico': 'North America', 'asia': 'Asia', 'southamerica': 'South America',
        'africa': 'Africa', 'australia': 'Oceania'}
LS = [50, 30, 80, 100]
NQ = {50: 3, 30: 2, 80: 2, 100: 2}
EDGE, MINFRAC, BASIC, METHODS = dhc.EDGE, dhc.MINFRAC, dhc.BASIC, dhc.METHODS
LAMBDAS = [10.0, 25.0, 50.0, 100.0, 200.0, 1e9]
CLASSIC = [f'{c}_{m}' for c in ['R1max', 'R2mean', 'R2s', 'R3master'] for m in METHODS]


def ap_name(lam):
    return 'AP' + ('inf' if lam > 1e8 else str(int(lam)))


AP_NAMES = [ap_name(x) for x in LAMBDAS]
CLS_ALL = CLASSIC + AP_NAMES
THEORY_CLS = ['R1max_FUSE', 'R3master_SPL'] + AP_NAMES
GBM_FEATS = CLS_ALL + ['FUSE_2nd', 'KVALID', 'GLK_max', 'GLK_master', 'L']
GBM_SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
N_GBM_FIT, N_GBM_ES = (300, 100) if QUICK else (8000, 2000)
W50, W20 = 101, 41
KS = [1, 3, 5, 10]
PERTS = ['noise10', 'noise25', 'missing', 'false']
BATCH = 16
L_TRAIN = ([30, 40, 50, 60, 80, 100], [0.15, 0.15, 0.40, 0.10, 0.10, 0.10])
SCALE = np.array([1.0, 0.01, 1.0], np.float32)          # TH is 100 x log ratio
NMETA = 4
CPU_WORKERS = int(os.environ.get('DFS_CPU_WORKERS', '2'))
QSTRIDE = int(os.environ.get('DFS_QSTRIDE', '1'))          # >1 only for smoke tests: every QSTRIDE-th query
PREP_WORKERS = int(os.environ.get('DFS_PREP_WORKERS', str(os.cpu_count() or 2)))
D = None
GBM = []

VARIANTS = {
    'full': dict(arch='dm', cnn=True, stats=True, meta=True, pool='learned', master=True, C=8, H=32, frac=1.0),
    'nocnn': dict(arch='dm', cnn=False, stats=True, meta=True, pool='learned', master=True, C=8, H=32, frac=1.0),
    'nostats': dict(arch='dm', cnn=True, stats=False, meta=True, pool='learned', master=True, C=8, H=32, frac=1.0),
    'nometa': dict(arch='dm', cnn=True, stats=True, meta=False, pool='learned', master=True, C=8, H=32, frac=1.0),
    'nopool': dict(arch='dm', cnn=True, stats=True, meta=True, pool='mean', master=True, C=8, H=32, frac=1.0),
    'nomaster': dict(arch='dm', cnn=True, stats=True, meta=True, pool='learned', master=False, C=8, H=32, frac=1.0),
    'narrow': dict(arch='dm', cnn=True, stats=True, meta=True, pool='learned', master=True, C=4, H=16, frac=1.0),
    'wide': dict(arch='dm', cnn=True, stats=True, meta=True, pool='learned', master=True, C=16, H=64, frac=1.0),
    'data25': dict(arch='dm', cnn=True, stats=True, meta=True, pool='learned', master=True, C=8, H=32, frac=0.25),
    'siamese': dict(arch='siamese', master=True, frac=1.0),
}
SHORT = ['full', 'nocnn', 'nostats', 'nometa', 'nopool', 'nomaster', 'narrow', 'wide', 'data25']


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def cover_windows(cov, L):
    """ok[e]: the window [e, e + L - 1] of the grid is fully covered."""
    n = len(cov) - L + 1
    if n <= 0:
        return np.zeros(0, bool)
    c = np.concatenate([[0], np.cumsum(~cov)])
    return (c[L:L + n] - c[:n]) == 0


def load():
    global D
    if D is None:
        with open(STORE, 'rb') as f:
            D = pickle.load(f)
    return D


def series_of(q):
    return D['sites'][q['site']]['series'][q['ser']]


def window_of(q):
    x = series_of(q)
    return x['w'][q['a'] - x['start']:q['a'] - x['start'] + q['L']].astype(np.float64)


def region_of(fname):
    return fname[:-len('-rwl-noaa.txt')].rsplit('_', 1)[0]


# ----------------------------------------------------------------------------------------------- download
def download():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    jobs, listing = [], {}
    for reg in REG_A + REG_B:
        html = dhc.get(dhc.BASE + reg).decode('utf-8', 'replace')
        names = sorted(set(re.findall(r'href="([^"?/][^"]*?-rwl-noaa\.txt)"', html)))
        keep = [n for n in names if dhc.TRW_RE.match(n)]
        listing[reg] = dict(listed=len(names), kept=len(keep))
        log(f'{reg}: {len(names)} text files listed, {len(keep)} total-ring-width candidates')
        jobs += [(reg, n) for n in keep]

    def fetch(job):
        reg, n = job
        dest = os.path.join(RAW, reg.strip('/').replace('/', '_') + '_' + n)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            return 'cached'
        try:
            data = dhc.get(dhc.BASE + reg + n)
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
            if (i + 1) % 1000 == 0:
                log(f'  {i + 1}/{len(jobs)} {tally} {time.time() - t0:.0f}s')
    files = sorted(f for f in os.listdir(RAW) if f.endswith('-rwl-noaa.txt'))
    man = []
    for f in files:                                   # frozen snapshot of the benchmark: name, size, md5
        b = open(os.path.join(RAW, f), 'rb').read()
        man.append(dict(file=f, bytes=len(b), md5=hashlib.md5(b).hexdigest()))
    pd.DataFrame(man).to_csv(os.path.join(OUT, 'snapshot_manifest.csv.gz'), index=False)
    info = dict(date_utc=time.strftime('%Y-%m-%d %H:%M', time.gmtime()), listing=listing, tally=tally,
                files=len(files), megabytes=round(sum(os.path.getsize(os.path.join(RAW, f)) for f in files) / 1e6, 1))
    json.dump(info, open(os.path.join(OUT, 'download.json'), 'w'), indent=1)
    log('download done', json.dumps(info))


def synth():
    """Synthetic set A (dhc.synth) plus two synthetic set-B clusters."""
    dhc.synth()
    rng = np.random.default_rng(2)
    years = np.arange(1500, 2001)

    def ar1(n, phi=0.3):
        e = rng.normal(size=n)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        return x
    k = 0
    for lat, lon, genus, reg in [(50, 100, 'Larix', 'asia'), (-40, -71, 'Nothofagus', 'southamerica')]:
        regional = ar1(len(years))
        for s in range(6):
            k += 1
            code = f'syb{k:03d}'
            stand = ar1(len(years), 0.5) * 0.6
            cols, names = [], []
            for t in range(rng.integers(5, 10)):
                start = int(rng.integers(1500, 1850))
                end = int(rng.integers(start + 80, 2001))
                age = np.arange(end - start + 1)
                idx = slice(start - 1500, end - 1500 + 1)
                sig = 0.25 * (regional[idx] + stand[idx] + rng.normal(scale=0.9, size=len(age)))
                w = (0.4 + 2.0 * np.exp(-age / 60)) * np.exp(sig)
                for core in 'AB':
                    v = np.full(len(years), np.nan)
                    v[idx] = np.round(w * np.exp(rng.normal(scale=0.05, size=len(age))), 2)
                    cols.append(v)
                    names.append(f'{code.upper()}{t:02d}{core}_raw')
            dlat, dlon = rng.normal(scale=0.6), rng.normal(scale=0.6)
            hdr = ['# Tree Ring', f'#   Site_Name: synthetic {code}', f'#   Northernmost_Latitude: {lat + dlat:.4f}',
                   f'#   Southernmost_Latitude: {lat + dlat:.4f}', f'#   Easternmost_Longitude: {lon + dlon:.4f}',
                   f'#   Westernmost_Longitude: {lon + dlon:.4f}', f'#   Species_Name: {genus} synthetica',
                   '#   Tree_Species_Code: SYNT', '#   Time_Unit: CE', '# Missing_Values: NA']
            hdr += [f'## {n}\ttree ring width, , , millimeter, , , , ,N' for n in names]
            body = ['age_CE\t' + '\t'.join(names)]
            arr = np.array(cols).T
            for i, y in enumerate(years):
                if np.isfinite(arr[i]).any():
                    body.append(str(y) + '\t' + '\t'.join('NA' if not np.isfinite(x) else f'{x:g}' for x in arr[i]))
            with open(os.path.join(RAW, f'{reg}_{code}-rwl-noaa.txt'), 'w') as f:
                f.write('\n'.join(hdr + body) + '\n')
    log('synthetic files', len(os.listdir(RAW)))


# ----------------------------------------------------------------------------------------------- prep
def mean_sens(w):
    w = np.asarray(w, float)
    s = w[1:] + w[:-1]
    ok = s > 0
    return float(np.mean(np.abs(2 * (w[1:] - w[:-1])[ok] / s[ok]))) if ok.any() else float('nan')


def ac1(w):
    w = np.asarray(w, float)
    if len(w) < 3 or np.std(w[:-1]) == 0 or np.std(w[1:]) == 0:
        return float('nan')
    return float(np.corrcoef(w[:-1], w[1:])[0, 1])


def sample_q(i, L, rng):
    """Same draws as the kill test's sample_item; returns (series index, start year) or None."""
    s, M = D['sites'][i], D['mg'][i]
    for _ in range(20):
        k = int(rng.integers(len(s['series'])))
        x = s['series'][k]
        n = len(x['w'])
        if n < L + 2 * EDGE:
            continue
        a = int(rng.integers(x['start'] + EDGE, x['start'] + n - L - EDGE + 1))
        if not dhc.window_ok(M['y0'], M['cov'], a, L, EDGE):
            continue
        return k, a
    return None


def prep():
    global D
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    allf = sorted(f for f in os.listdir(RAW) if f.endswith('-rwl-noaa.txt'))
    fa = [f for f in allf if region_of(f) in SET_A]
    fb = [f for f in allf if region_of(f) in SET_B]
    with Pool(PREP_WORKERS) as pool:
        pa = pool.map(dhc.parse_file, fa, chunksize=16)
        pb = pool.map(dhc.parse_file, fb, chunksize=16)
    seen, dup = set(), [0]

    def clean(parsed):
        sites = [p for p, st in parsed if st == 'ok' and np.isfinite(p['lat']) and np.isfinite(p['lon'])]
        for s in sorted(sites, key=lambda z: z['code']):
            keep = []
            for x in s['series']:
                key = (x['start'], len(x['w']), hashlib.md5(np.round(x['w'], 3).tobytes()).hexdigest())
                if key in seen:
                    dup[0] += 1
                    continue
                seen.add(key)
                keep.append(x)
            s['series'] = keep
        return [s for s in sites if s['series']]
    sa = clean(pa)
    dup_a = dup[0]
    sb = clean(pb)
    sites = sa + sb
    NA = len(sa)
    for i, s in enumerate(sites):
        s['set'] = 'A' if i < NA else 'B'
    dhc.SITES = sites
    with Pool(PREP_WORKERS) as pool:
        ser_t = pool.map(dhc.transform_site, range(len(sites)), chunksize=16)
    chron = [dhc.chron_of(x) for x in ser_t]
    del ser_t
    N = len(sites)
    log(f'{len(fa)} + {len(fb)} files, {NA} + {N - NA} sites, {sum(len(s["series"]) for s in sites)} series, '
        f'{dup_a} + {dup[0] - dup_a} duplicates removed ({time.time() - t0:.0f}s)')
    lat = np.array([s['lat'] for s in sites])
    lon = np.array([s['lon'] for s in sites])
    genus = np.array([s['genus'] for s in sites])
    Dm = np.zeros((N, N), np.float32)
    for i in range(N):
        Dm[i] = dhc.haversine(lat[i], lon[i], lat, lon)
    parent = list(range(N))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(N):
        for j in np.flatnonzero((Dm[i] < dhc.GROUP_KM) & (genus == genus[i])):
            if j > i:
                parent[find(i)] = find(int(j))
    grp = np.array([find(i) for i in range(N)])
    has_ch = np.array([bool(c['cov'].any()) for c in chron])
    in_a = np.arange(N) < NA
    neigh = []
    for i in range(N):
        ok = (genus == genus[i]) & (grp != grp[i]) & (Dm[i] <= dhc.RADIUS_KM) & has_ch
        if i < NA:
            ok &= in_a                                # set A: references from set A only (as in the kill test)
        idx = np.flatnonzero(ok)
        idx = idx[np.argsort(Dm[i, idx])][:dhc.NREF]
        neigh.append([(int(j), float(Dm[i, j])) for j in idx])
    blk = [(int(math.floor(lat[i] / BLOCK_DEG)), int(math.floor(lon[i] / BLOCK_DEG))) for i in range(NA)]
    ub = sorted(set(blk))
    u = np.random.default_rng(SEED).random(len(ub))
    bsplit = {b: ('train' if v < SPLIT_P[0] else 'val' if v < SPLIT_P[0] + SPLIT_P[1] else 'test')
              for b, v in zip(ub, u)}
    split = [bsplit[b] for b in blk] + ['ood'] * (N - NA)
    mg = {}
    for i in range(N):
        if not neigh[i]:
            continue
        chs = [chron[j] for j, _ in neigh[i]]
        mast = dhc.master_of(chs)
        G, K = len(mast['cov']), len(chs)
        grid = np.full((K + 1, 3, G), np.nan, np.float32)
        meta = np.zeros((K + 1, NMETA), np.float32)
        for k, ((j, dist), c) in enumerate(zip(neigh[i], chs)):
            a = c['y0'] - mast['y0']
            for mi, m in enumerate(BASIC):
                grid[k, mi, a:a + len(c[m])] = c[m]
            meta[k] = [math.log1p(dist), math.log1p(len(sites[j]['series'])), float(c['cov'].mean()), 0.0]
        for mi, m in enumerate(BASIC):
            grid[K, mi] = mast[m]
        meta[K] = [math.log1p(neigh[i][0][1]), math.log1p(sum(len(sites[j]['series']) for j, _ in neigh[i])),
                   float(mast['cov'].mean()), 1.0]
        mg[i] = dict(y0=int(mast['y0']), cov=mast['cov'], grid=grid, meta=meta,
                     dist=np.array([d for _, d in neigh[i]], np.float64), nbr=[j for j, _ in neigh[i]])
    queries = []
    for i in sorted(mg):
        if split[i] == 'train':
            continue
        s, M = sites[i], mg[i]
        for L in LS:
            rng = np.random.default_rng([SEED, i, L])
            used, made = set(), 0
            for k in rng.permutation(len(s['series'])):
                if made >= NQ[L]:
                    break
                x = s['series'][k]
                if x['tree'] in used or len(x['w']) < L + 2 * EDGE:
                    continue
                starts = [a for a in range(x['start'] + EDGE, x['start'] + len(x['w']) - L - EDGE + 1)
                          if dhc.window_ok(M['y0'], M['cov'], a, L, EDGE)]
                if not starts:
                    continue
                a = int(starts[rng.integers(len(starts))])
                used.add(x['tree'])
                made += 1
                w = x['w'][a - x['start']:a - x['start'] + L]
                qid = len(queries)
                e = a - M['y0']
                cand = cover_windows(M['cov'], L)
                r2 = np.random.default_rng([SEED, qid, 99])
                lo50 = e - int(r2.integers(0, W50))
                lo20 = e - int(r2.integers(0, W20))
                queries.append(dict(qid=qid, site=i, split=split[i], L=L, ser=int(k), a=a, e=e,
                                    has_zero=int((w == 0).any()), genus=s['genus'], region=s['region'],
                                    cont=CONT.get(s['region'], s['region']), set=s['set'],
                                    d_near=neigh[i][0][1], n_refs=len(neigh[i]), nser=len(s['series']),
                                    ms=mean_sens(w), ac1=ac1(w), ncand=int(cand.sum()),
                                    lo50=lo50, lo20=lo20, n50=int(cand[max(lo50, 0):lo50 + W50].sum()),
                                    n20=int(cand[max(lo20, 0):lo20 + W20].sum())))
    D = dict(sites=[dict(code=s['code'], region=s['region'], genus=s['genus'], lat=s['lat'], lon=s['lon'], set=s['set'],
                         series=[dict(start=x['start'], tree=x['tree'], w=x['w'].astype(np.float32))
                                 for x in s['series']]) for s in sites],
             split=split, mg=mg, queries=queries, NA=NA)
    # GBM-Rank training items: training-block windows drawn like the model's training windows
    tr = [i for i in mg if split[i] == 'train']
    rng = np.random.default_rng([SEED, 4242])
    items = []
    while len(items) < N_GBM_FIT + N_GBM_ES:
        L = int(rng.choice(L_TRAIN[0], p=L_TRAIN[1]))
        i = tr[int(rng.integers(len(tr)))]
        r = sample_q(i, L, rng)
        if r is not None:
            items.append(dict(site=i, ser=r[0], a=r[1], L=L, e=r[1] - mg[i]['y0']))
    D['gbm_items'] = items
    with open(STORE, 'wb') as f:
        pickle.dump(D, f, protocol=4)
    pd.DataFrame(queries).to_csv(os.path.join(OUT, 'queries.csv.gz'), index=False)
    cnt = {sp: dict(sites=sum(1 for i in mg if split[i] == sp),
                    blocks=sum(1 for b in ub if bsplit[b] == sp)) for sp in ['train', 'val', 'test']}
    cnt['ood'] = dict(sites=sum(1 for i in mg if split[i] == 'ood'))
    qd = pd.DataFrame(queries)
    qc = qd.groupby(['split', 'L']).size().to_dict() if len(qd) else {}
    oc = qd[qd.split == 'ood'].groupby('cont').size().to_dict() if len(qd) else {}
    info = dict(sites_A=NA, sites_B=N - NA, eligible=len(mg), duplicates=dup[0], splits=cnt,
                queries={f'{k[0]}_L{k[1]}': int(v) for k, v in qc.items()}, ood_by_continent=oc,
                store_mb=round(os.path.getsize(STORE) / 1e6, 1), seconds=round(time.time() - t0))
    json.dump(info, open(os.path.join(OUT, 'prep.json'), 'w'), indent=1)
    log('prep done', json.dumps(info))


# ----------------------------------------------------------------------------------------------- scoring helpers
def ref_scores(row3, qx, L):
    """Scores of one reference row (3, G) for every start offset: TBP, TH, SPL, GLK, FUSE (as dhc.score_ref)."""
    if row3.shape[1] < L:
        return None
    ch = {m: row3[mi].astype(np.float64) for mi, m in enumerate(BASIC)}
    s = {m: dhc.slide_t(ch[m], qx[m], L) for m in BASIC}
    g = dhc.slide_glk(ch['TH'], qx['TH'], L)
    with np.errstate(invalid='ignore'):
        f = (s['TBP'] + s['TH'] + g) / math.sqrt(3.0)
    f[~np.isfinite(f)] = -np.inf
    s['GLK'] = g
    s['FUSE'] = f
    return s


def classical_all(M, w, L):
    qx = {m: dhc.TRANS[m](w) for m in BASIC}
    grid = M['grid']
    K = grid.shape[0] - 1
    E = grid.shape[2] - L + 1
    per = [ref_scores(grid[k], qx, L) for k in range(K + 1)]
    out = {}
    for m in METHODS:
        st = np.array([per[k][m] for k in range(K)])
        fin = np.isfinite(st)
        kc = fin.sum(0)
        sums = np.where(fin, st, 0.0).sum(0)
        out[f'R1max_{m}'] = st.max(0)
        out[f'R2mean_{m}'] = np.where(kc > 0, sums / np.maximum(kc, 1), -np.inf)
        out[f'R2s_{m}'] = np.where(kc > 0, sums / np.sqrt(np.maximum(kc, 1)), -np.inf)
        out[f'R3master_{m}'] = per[K][m]
    st = np.array([per[k]['FUSE'] for k in range(K)])
    fin = np.isfinite(st)
    for lam in LAMBDAS:
        wk = np.exp(-M['dist'] / lam)[:, None]
        num = np.where(fin, wk * st, 0.0).sum(0)
        den = np.sqrt(np.where(fin, wk * wk, 0.0).sum(0))
        out[ap_name(lam)] = np.where(den > 0, num / np.maximum(den, 1e-12), -np.inf)
    srt = np.sort(np.where(fin, st, -np.inf), axis=0)
    glk = np.array([per[k]['GLK'] for k in range(K)])
    extra = dict(FUSE_2nd=srt[-2] if K >= 2 else np.full(E, -np.inf), KVALID=fin.sum(0).astype(float),
                 GLK_max=glk.max(0), GLK_master=per[K]['GLK'], L=np.full(E, float(L)))
    return out, extra


def gbm_matrix(out, extra):
    cols = [out[c] for c in CLS_ALL] + [extra[c] for c in ['FUSE_2nd', 'KVALID', 'GLK_max', 'GLK_master', 'L']]
    X = np.stack(cols, 1)
    X = np.where(np.isfinite(X), X, -30.0)
    return np.clip(X, -30.0, 30.0).astype(np.float32)


def metrics(v, cand, e, lo50, lo20, conf=None, zstats=False):
    """Top-1, rank, window accuracy, confidence and the standardised true score of one score vector."""
    v = np.where(cand, v, -np.inf)
    E = len(v)
    r = dict(c=0, c1=0, r=E + 1, w50=0, w20=0, conf=0.0)
    if zstats:
        r.update(z=np.nan, zw=np.nan)
    if not (0 <= e < E) or not np.isfinite(v[e]):
        return r
    top = int(np.argmax(v))
    r['c'] = int(top == e)
    r['c1'] = int(abs(top - e) <= 1)
    idx = np.arange(E)
    r['r'] = int(1 + (v > v[e]).sum() + ((v == v[e]) & (idx < e)).sum())
    for key, lo, W in [('w50', lo50, W50), ('w20', lo20, W20)]:
        m = (idx >= lo) & (idx < lo + W)
        r[key] = int(int(np.argmax(np.where(m, v, -np.inf))) == e)
    fin = v[np.isfinite(v)]
    if conf is None:
        if len(fin) >= 2:
            p2 = np.partition(fin, len(fin) - 2)[-2:]
            r['conf'] = float(p2[1] - p2[0])
    else:
        r['conf'] = float(conf)
    if zstats:
        wrong = np.isfinite(v) & (idx != e)
        if wrong.sum() >= 2:
            mu, sd = float(v[wrong].mean()), float(v[wrong].std())
            if sd > 0:
                r['z'] = (float(v[e]) - mu) / sd
                r['zw'] = (float(v[wrong].max()) - mu) / sd
    return r


def restrict_mg(M, k):
    """The k nearest references plus a regional master rebuilt from them (candidate span unchanged)."""
    K = M['grid'].shape[0] - 1
    if k >= K:
        return M
    g = M['grid'][:k]
    with np.errstate(invalid='ignore', divide='ignore'):
        fin = np.isfinite(g)
        mast = np.where(fin.any(0), np.nansum(np.where(fin, g, 0.0), 0) / np.maximum(fin.sum(0), 1), np.nan)
    grid = np.concatenate([g, mast[None].astype(np.float32)], 0)
    meta = M['meta'][:k + 1].copy()
    meta[k] = M['meta'][K]
    nser = float(np.expm1(M['meta'][:k, 1]).sum())
    meta[k, 1] = math.log1p(nser)
    meta[k, 2] = float(np.isfinite(mast).any(0).mean())
    return dict(y0=M['y0'], cov=M['cov'], grid=grid, meta=meta, dist=M['dist'][:k], nbr=M['nbr'][:k])


def perturb(q, kind):
    """The query window after one perturbation; the true start year is unchanged."""
    x = series_of(q)
    off, L = q['a'] - x['start'], q['L']
    s = x['w'].astype(np.float64)
    rng = np.random.default_rng([SEED, q['qid'], 1 + PERTS.index(kind)])
    if kind in ('noise10', 'noise25'):
        sd = 0.10 if kind == 'noise10' else 0.25
        return s[off:off + L] * np.exp(rng.normal(0.0, sd, L))
    k = int(rng.integers(L // 4, 3 * L // 4))
    if kind == 'missing':                                  # ring k lost: later rings shift one year earlier
        return np.concatenate([s[off:off + k], s[off + k + 1:off + L + 1]])
    seg = s[off:off + L - 1]                               # false ring: ring k split into two halves
    return np.concatenate([seg[:k], [seg[k] / 2.0, seg[k] / 2.0], seg[k + 1:]])


def make_task(q, kind):
    """(M, window) for a query under a perturbation or a reference-count restriction."""
    M = D['mg'][q['site']]
    if kind == 'main':
        return M, window_of(q)
    if kind.startswith('k'):
        return restrict_mg(M, int(kind[1:])), window_of(q)
    return M, perturb(q, kind)


# ----------------------------------------------------------------------------------------------- CPU stages
def _gbm_rows(it):
    M = D['mg'][it['site']]
    x = D['sites'][it['site']]['series'][it['ser']]
    w = x['w'][it['a'] - x['start']:it['a'] - x['start'] + it['L']].astype(np.float64)
    cand = cover_windows(M['cov'], it['L'])
    if not (0 <= it['e'] < len(cand)) or not cand[it['e']]:
        return None
    out, extra = classical_all(M, w, it['L'])
    X = gbm_matrix(out, extra)
    idx = np.flatnonzero(cand)
    return X[idx], (idx == it['e']).astype(np.int32)


def gbm_stage():
    import lightgbm as lgb
    t0 = time.time()
    items = D['gbm_items']
    with Pool(CPU_WORKERS) as pool:
        rows = pool.map(_gbm_rows, items, chunksize=8)
    fit = [r for r in rows[:N_GBM_FIT] if r is not None]
    es = [r for r in rows[N_GBM_FIT:] if r is not None]
    Xf, yf = np.concatenate([r[0] for r in fit]), np.concatenate([r[1] for r in fit])
    Xe, ye = np.concatenate([r[0] for r in es]), np.concatenate([r[1] for r in es])
    gf, ge = [len(r[1]) for r in fit], [len(r[1]) for r in es]
    log(f'GBM data: fit {len(fit)} queries / {len(yf)} rows, early-stop {len(es)} queries ({time.time() - t0:.0f}s)')
    info = dict(fit_queries=len(fit), es_queries=len(es), fit_rows=int(len(yf)), feature_seconds=round(time.time() - t0),
                features=GBM_FEATS, models=[])
    for s in GBM_SEEDS:
        t1 = time.time()
        params = dict(objective='lambdarank', metric='ndcg', eval_at=[1], learning_rate=0.05, num_leaves=31,
                      min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                      num_threads=CPU_WORKERS, seed=s, verbose=-1)
        dtr = lgb.Dataset(Xf, yf, group=gf, feature_name=GBM_FEATS, free_raw_data=False)
        dva = lgb.Dataset(Xe, ye, group=ge, reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=60 if QUICK else 1500, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(10 if QUICK else 100, verbose=False)])
        bst.save_model(os.path.join(OUT, f'gbm_s{s}.txt'), num_iteration=bst.best_iteration)
        imp = dict(zip(GBM_FEATS, bst.feature_importance('gain').round(1).tolist()))
        info['models'].append(dict(seed=s, best_iteration=int(bst.best_iteration),
                                   es_ndcg1=round(float(bst.best_score['valid_0']['ndcg@1']), 4),
                                   seconds=round(time.time() - t1), gain=imp))
        log(f'GBM seed {s}: {bst.best_iteration} trees, held-out top-1 {bst.best_score["valid_0"]["ndcg@1"]:.4f} '
            f'({time.time() - t1:.0f}s)')
    json.dump(info, open(os.path.join(OUT, 'gbm.json'), 'w'), indent=1)


def load_gbm():
    import lightgbm as lgb
    global GBM
    GBM = []
    for s in GBM_SEEDS:
        p = os.path.join(OUT, f'gbm_s{s}.txt')
        if os.path.exists(p):
            GBM.append((s, lgb.Booster(model_file=p)))


def eval_classical(task):
    qid, kind = task
    q = D['queries'][qid]
    M, w = make_task(q, kind)
    L = q['L']
    cand = cover_windows(D['mg'][q['site']]['cov'], L)
    out, extra = classical_all(M, w, L)
    row = dict(qid=qid, kind=kind)
    for name in CLS_ALL:
        r = metrics(out[name], cand, q['e'], q['lo50'], q['lo20'], zstats=name in THEORY_CLS)
        for k, v in r.items():
            row[f'{k}_{name}'] = v
    if GBM:
        X = gbm_matrix(out, extra)
        for s, bst in GBM:
            r = metrics(bst.predict(X, num_threads=1).astype(np.float64), cand, q['e'], q['lo50'], q['lo20'],
                        zstats=True)
            for k, v in r.items():
                row[f'{k}_GBM{s}'] = v
    return row


def run_pool(fn, tasks, label, chunksize=4):
    t0, rows = time.time(), []
    with Pool(CPU_WORKERS) as pool:
        for k, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=chunksize)):
            rows.append(r)
            if (k + 1) % 2000 == 0:
                log(f'  {label}: {k + 1}/{len(tasks)} ({time.time() - t0:.0f}s)')
    log(f'{label} done: {len(tasks)} tasks ({time.time() - t0:.0f}s)')
    return rows, time.time() - t0


def keep(qid):
    return qid % QSTRIDE == 0


def test50():
    return [q['qid'] for q in D['queries'] if q['split'] == 'test' and q['L'] == 50 and keep(q['qid'])]


@functools.lru_cache(maxsize=800)
def site_tbp(j):
    return [(x['start'], dhc.t_tbp(x['w'].astype(np.float64))) for x in D['sites'][j]['series']]


def corr_over(s1, a1, s2, a2):
    lo, hi = max(s1, s2), min(s1 + len(a1), s2 + len(a2))
    if hi - lo < 30:
        return np.nan
    u, v = a1[lo - s1:hi - s1], a2[lo - s2:hi - s2]
    ok = np.isfinite(u) & np.isfinite(v)
    if ok.sum() < 30:
        return np.nan
    u, v = u[ok], v[ok]
    if u.std() == 0 or v.std() == 0:
        return np.nan
    return float(np.corrcoef(u, v)[0, 1])


def audit_one(qid):
    q = D['queries'][qid]
    x = series_of(q)
    tx = dhc.t_tbp(x['w'].astype(np.float64))
    best, n = np.nan, 0
    for j in D['mg'][q['site']]['nbr']:
        for st, ty in site_tbp(j):
            r = corr_over(x['start'], tx, st, ty)
            if np.isfinite(r):
                n += 1
                if not (r <= best):
                    best = r
    return dict(qid=qid, leak_r=best, leak_n=n)


def cpu():
    load()
    os.makedirs(OUT, exist_ok=True)
    timing = {}
    for name, fn in [('gbm', gbm_stage), ('classical', None), ('extra', None), ('audit', None)]:
        try:
            t0 = time.time()
            if name == 'gbm':
                fn()
            elif name == 'classical':
                load_gbm()
                sub = test50()[:200]
                t1 = time.time()
                feats = []
                for qid in sub:
                    q = D['queries'][qid]
                    feats.append(classical_all(D['mg'][q['site']], window_of(q), q['L']))
                timing['classical_only_seconds_per_query'] = round((time.time() - t1) / max(len(sub), 1), 5)
                if GBM:
                    t1 = time.time()
                    for out_, extra_ in feats:
                        X = gbm_matrix(out_, extra_)
                        for _, bst in GBM:
                            bst.predict(X, num_threads=1)
                    timing['gbm_predict_seconds_per_query_5_models'] = round((time.time() - t1) / max(len(sub), 1), 5)
                del feats
                tasks = [(q['qid'], 'main') for q in D['queries'] if keep(q['qid'])]
                rows, sec = run_pool(eval_classical, tasks, 'classical + GBM evaluation')
                pd.DataFrame(rows).sort_values('qid').to_csv(os.path.join(OUT, 'classical_main.csv.gz'), index=False)
                timing['classical_seconds_per_query'] = sec * CPU_WORKERS / max(len(tasks), 1)
            elif name == 'extra':
                load_gbm()
                t50 = test50()
                tasks = [(qid, k) for k in PERTS + [f'k{k}' for k in KS] for qid in t50]
                rows, _ = run_pool(eval_classical, tasks, 'robustness + reference-count runs')
                pd.DataFrame(rows).to_csv(os.path.join(OUT, 'classical_extra.csv.gz'), index=False)
            else:
                qids = sorted((q['qid'] for q in D['queries'] if q['split'] in ('test', 'ood') and keep(q['qid'])),
                              key=lambda k: D['queries'][k]['site'])
                rows, _ = run_pool(audit_one, qids, 'leakage audit', chunksize=32)
                pd.DataFrame(rows).sort_values('qid').to_csv(os.path.join(OUT, 'audit.csv.gz'), index=False)
            timing[name + '_seconds'] = round(time.time() - t0)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            log(f'CPU STAGE FAILED: {name}')
    json.dump(timing, open(os.path.join(OUT, 'cpu_timing.json'), 'w'), indent=1)
    log('cpu queue done', json.dumps(timing))


# ----------------------------------------------------------------------------------------------- models
def make_model(cfg):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def xc(a, v):
        return F.conv1d(a.unsqueeze(0), v.unsqueeze(1), groups=a.shape[0]).squeeze(0)

    def mcorr(R, Rm, Q, Qm):
        n = xc(Rm, Qm)
        sq = xc(Rm, Q)
        sr = xc(R, Qm)
        sqq = xc(Rm, Q * Q)
        srr = xc(R * R, Qm)
        sqr = xc(R, Q)
        num = n * sqr - sq * sr
        den = (n * sqq - sq * sq).clamp_min(1e-6) * (n * srr - sr * sr).clamp_min(1e-6)
        return (num / torch.sqrt(den)).clamp(-0.999, 0.999), n

    if cfg['arch'] == 'siamese':
        class Siamese(nn.Module):
            def __init__(self, C=8, W=32):
                super().__init__()
                self.C = C
                self.enc = nn.Sequential(nn.Conv1d(6, W, 5, padding=2), nn.GELU(), nn.Conv1d(W, W, 5, padding=2),
                                         nn.GELU(), nn.Conv1d(W, W, 3, padding=1), nn.GELU(),
                                         nn.Conv1d(W, C, 3, padding=1))
                self.head = nn.Linear(C, 1)

            def forward(self, Q, Qm, R, Rm, meta, kval, L):
                B, K, _, G = R.shape
                C = self.C
                mq = Qm.amax(1, keepdim=True)
                mr = Rm.amax(2)
                hq = self.enc(torch.cat([Q, Qm], 1)) * mq
                hr = self.enc(torch.cat([R, Rm], 2).reshape(B * K, 6, G)).view(B, K, C, G) * mr[:, :, None]
                rl, nl = mcorr(hr.reshape(-1, G), mr[:, :, None].expand(B, K, C, G).reshape(-1, G),
                               hq.unsqueeze(1).expand(B, K, C, L).reshape(-1, L),
                               mq.unsqueeze(1).expand(B, K, C, L).reshape(-1, L))
                E = G - L + 1
                zl = (rl * torch.sqrt(nl.clamp_min(0))).view(B, K, C, E)
                n = nl.view(B, K, C, E)[:, :, 0]
                valid = (n >= MINFRAC * L) & kval[:, :, None]
                s = self.head(0.2 * zl.permute(0, 1, 3, 2)).squeeze(-1)
                S = torch.where(valid, s, torch.full_like(s, -1e4)).amax(1)
                return torch.where(valid.any(1), S, torch.full_like(S, -1e4))
        return Siamese()

    C, H = cfg['C'], cfg['H']

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Conv1d(6, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, C, 3, padding=1))

        def forward(self, x):
            return self.net(x)

    nin = (4 if cfg['stats'] else 0) + (C if cfg['cnn'] else 0) + 1 + (NMETA if cfg['meta'] else 0)

    class DendroMatch(nn.Module):
        def __init__(self):
            super().__init__()
            if cfg['cnn']:
                self.encq, self.encr = Enc(), Enc()
            self.mlp = nn.Sequential(nn.Linear(nin, H), nn.GELU(), nn.Linear(H, 1))
            if cfg['pool'] == 'learned':
                self.wref = nn.Sequential(nn.Linear((NMETA if cfg['meta'] else 0) + 3, 16), nn.GELU(), nn.Linear(16, 1))
                self.g = nn.Parameter(torch.tensor(0.0))

        def forward(self, Q, Qm, R, Rm, meta, kval, L):
            B, K, _, G = R.shape
            E = G - L + 1
            Qx = Q.unsqueeze(1).expand(B, K, 3, L).reshape(-1, L)
            Qmx = Qm.unsqueeze(1).expand(B, K, 3, L).reshape(-1, L)
            r, n = mcorr(R.reshape(-1, G), Rm.reshape(-1, G), Qx, Qmx)
            r, n = r.view(B, K, 3, E), n.view(B, K, 3, E)
            t = r * torch.sqrt((n - 2).clamp_min(0)) / torch.sqrt(1 - r * r)
            ok = n >= MINFRAC * L
            t = torch.where(ok, t, torch.zeros_like(t))
            gr = torch.sign(R[:, :, 1]).reshape(-1, G)
            gq = torch.sign(Q[:, 1]).unsqueeze(1).expand(B, K, L).reshape(-1, L)
            agree = xc((gr > 0).float(), (gq > 0).float()) + xc((gr < 0).float(), (gq < 0).float())
            tot = xc((gr != 0).float(), (gq != 0).float())
            z = (2 * torch.sqrt(tot) * (agree / tot.clamp_min(1) - 0.5)).view(B, K, E)
            tot = tot.view(B, K, E)
            valid = ok.all(2) & (tot >= MINFRAC * (L - 1)) & kval[:, :, None]
            z = torch.where(valid, z, torch.zeros_like(z))
            parts = []
            if cfg['stats']:
                parts += [0.2 * t, 0.2 * z.unsqueeze(2)]
            if cfg['cnn']:
                mq = Qm.amax(1, keepdim=True)
                mr = Rm.amax(2)
                hq = self.encq(torch.cat([Q, Qm], 1)) * mq
                hr = self.encr(torch.cat([R, Rm], 2).reshape(B * K, 6, G)).view(B, K, C, G) * mr[:, :, None]
                rl, nl = mcorr(hr.reshape(-1, G), mr[:, :, None].expand(B, K, C, G).reshape(-1, G),
                               hq.unsqueeze(1).expand(B, K, C, L).reshape(-1, L),
                               mq.unsqueeze(1).expand(B, K, C, L).reshape(-1, L))
                zl = (rl * torch.sqrt(nl.clamp_min(0))).view(B, K, C, E)
                parts.append(0.2 * zl)
            frac = n[:, :, 0] / L
            parts.append(frac.unsqueeze(2))
            if cfg['meta']:
                parts.append(meta[:, :, :, None].expand(B, K, NMETA, E))
            feats = torch.cat(parts, 2)
            e = self.mlp(feats.permute(0, 1, 3, 2)).squeeze(-1)
            e = torch.where(valid, e, torch.zeros_like(e))
            vf = valid.float()
            if cfg['pool'] == 'mean':
                S = (e * vf).sum(1) / vf.sum(1).clamp_min(1)
                return torch.where(valid.any(1), S, torch.full_like(S, -1e4))
            src = (t[:, :, 0] + t[:, :, 1] + z) / math.sqrt(3.0) if cfg['stats'] else e
            cnt = vf.sum(2).clamp_min(1)
            fmax = torch.where(valid, src, torch.full_like(src, -10.0)).amax(2)
            fmean = (src * vf).sum(2) / cnt
            fstd = torch.sqrt((((src - fmean[:, :, None]) ** 2) * vf).sum(2) / cnt + 1e-6)
            win = [meta] if cfg['meta'] else []
            a = F.softplus(self.wref(torch.cat(win + [0.2 * torch.stack([fmax, fmean, fstd], 2)], 2))).squeeze(-1)
            a = a * kval
            S = (a[:, :, None] * e).sum(1) + F.softplus(self.g) * torch.where(valid, e, torch.full_like(e, -1e4)).amax(1)
            return torch.where(valid.any(1), S, torch.full_like(S, -1e4))

    return DendroMatch()


def build_batch(items, L, dev, master=True):
    """items: (M, window, true start index). Same layout as the kill test."""
    import torch
    B = len(items)
    Kp = max(M['grid'].shape[0] for M, _, _ in items)
    Gm = max(M['grid'].shape[2] for M, _, _ in items)
    R = np.zeros((B, Kp, 3, Gm), np.float32)
    Rm = np.zeros((B, Kp, 3, Gm), np.float32)
    meta = np.zeros((B, Kp, NMETA), np.float32)
    kval = np.zeros((B, Kp), bool)
    cand = np.zeros((B, Gm - L + 1), bool)
    tgt = np.zeros(B, np.int64)
    Q = np.zeros((B, 3, L), np.float32)
    Qm = np.zeros((B, 3, L), np.float32)
    for b, (M, w, e_true) in enumerate(items):
        g = M['grid']
        K, _, G = g.shape
        fin = np.isfinite(g)
        R[b, :K, :, :G] = np.where(fin, g, 0.0) * SCALE[None, :, None]
        Rm[b, :K, :, :G] = fin
        meta[b, :K] = M['meta']
        kval[b, :K] = True
        if not master:
            kval[b, K - 1] = False
        cw = cover_windows(M['cov'], L)
        cand[b, :len(cw)] = cw
        tgt[b] = e_true
        for mi, m in enumerate(BASIC):
            v = dhc.TRANS[m](w)
            f = np.isfinite(v)
            Q[b, mi] = np.where(f, v, 0.0) * SCALE[mi]
            Qm[b, mi] = f

    def T(a):
        return torch.from_numpy(a).to(dev)
    return T(Q), T(Qm), T(R), T(Rm), T(meta), T(kval), T(cand), T(tgt)


def model_eval(model, qids, dev, cfg, kind='main', zstats=True):
    """Per-query metrics of a model; queries batched by length and grid size (halved on GPU out-of-memory)."""
    import torch
    model.eval()
    out = []
    qs = [D['queries'][k] for k in qids]
    with torch.no_grad():
        for L in sorted({q['L'] for q in qs}):
            ql = sorted((q for q in qs if q['L'] == L), key=lambda q: D['mg'][q['site']]['grid'].shape[2])
            for j in range(0, len(ql), BATCH):
                out += eval_chunk(model, ql[j:j + BATCH], L, dev, cfg, kind, zstats)
    return out


def eval_chunk(model, chunk, L, dev, cfg, kind, zstats):
    import torch
    try:
        return _eval_chunk(model, chunk, L, dev, cfg, kind, zstats)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(chunk) == 1:
            raise
        h = len(chunk) // 2
        return (eval_chunk(model, chunk[:h], L, dev, cfg, kind, zstats)
                + eval_chunk(model, chunk[h:], L, dev, cfg, kind, zstats))


def _eval_chunk(model, chunk, L, dev, cfg, kind, zstats):
    import torch
    out = []
    items = []
    for q in chunk:
        M, w = make_task(q, kind)
        items.append((M, w, q['e']))
    Q, Qm, R, Rm, meta, kval, cand, tgt = build_batch(items, L, dev, cfg.get('master', True))
    S = model(Q, Qm, R, Rm, meta, kval, L).masked_fill(~cand, -1e9)
    Bn, E = S.shape
    idx = torch.arange(E, device=S.device)[None]
    st = S.gather(1, tgt[:, None])
    okt = st[:, 0] > -1e3                        # the true year has evidence from some reference
    top = S.argmax(1)
    c = (top == tgt) & okt
    c1 = ((top - tgt).abs() <= 1) & okt
    rk = torch.where(okt, 1 + (S > st).sum(1) + ((S == st) & (idx < tgt[:, None])).sum(1),
                     torch.full_like(tgt, E + 1))
    lo50 = torch.tensor([q['lo50'] for q in chunk], device=S.device)[:, None]
    lo20 = torch.tensor([q['lo20'] for q in chunk], device=S.device)[:, None]
    c50 = (S.masked_fill(~((idx >= lo50) & (idx < lo50 + W50)), -1e9).argmax(1) == tgt) & okt
    c20 = (S.masked_fill(~((idx >= lo20) & (idx < lo20 + W20)), -1e9).argmax(1) == tgt) & okt
    p = torch.softmax(S, 1).max(1).values
    ev = cand & (S > -1e3)
    wrong = ev & (idx != tgt[:, None])
    nw = wrong.sum(1).clamp_min(1)
    mu = (S * wrong).sum(1) / nw
    sd = torch.sqrt((((S - mu[:, None]) ** 2) * wrong).sum(1) / nw).clamp_min(1e-6)
    z = (st[:, 0] - mu) / sd
    zw = (S.masked_fill(~wrong, -1e9).amax(1) - mu) / sd
    okz = (wrong.sum(1) >= 2) & (st[:, 0] > -1e3)
    for b, q in enumerate(chunk):
        r = dict(qid=q['qid'], kind=kind, c=int(c[b]), c1=int(c1[b]), r=int(rk[b]), w50=int(c50[b]), w20=int(c20[b]),
                 conf=float(p[b]))
        if zstats:
            r['z'] = float(z[b]) if bool(okz[b]) else float('nan')
            r['zw'] = float(zw[b]) if bool(okz[b]) else float('nan')
        out.append(r)
    return out


def job_list(g):
    """Two balanced GPU queues: main model and Siamese-CNN (5 seeds, full schedule), short runs (3 seeds)."""
    full = (2, 20) if QUICK else (4, 3000)
    short = (1, 20) if QUICK else (1, 3000)
    seeds5 = [0, 1] if QUICK else [0, 1, 2, 3, 4]
    seeds3 = [0] if QUICK else [0, 1, 2]
    big = [dict(name='MAIN', variant='full', seed=s, sched=full, extra=True) for s in seeds5]
    big += [dict(name='SIAM', variant='siamese', seed=s, sched=full, extra=True) for s in seeds5]
    small = [dict(name='S_' + v, variant=v, seed=s, sched=short, extra=False) for s in seeds3 for v in SHORT]
    q0, q1 = [], []
    t0 = t1 = 0.0
    for j in big + small:
        est = (31 if j['name'] == 'MAIN' else 25) if j['sched'] == full else 9
        if t0 <= t1:
            q0.append(j)
            t0 += est
        else:
            q1.append(j)
            t1 += est
    return [q0, q1][g]


def run_job(job, dev):
    import torch
    cfg = VARIANTS[job['variant']]
    seed = job['seed']
    epochs, steps = job['sched']
    tag = f'{job["name"]}_s{seed}'
    torch.manual_seed(seed)
    rng = np.random.default_rng([SEED, seed, 7])
    tr = [i for i in D['mg'] if D['split'][i] == 'train']
    if cfg['frac'] < 1:
        r2 = np.random.default_rng([SEED, seed, 25])
        tr = sorted(int(i) for i in r2.choice(tr, max(1, int(round(cfg['frac'] * len(tr)))), replace=False))
    qs = D['queries']
    val50 = [q['qid'] for q in qs if q['split'] == 'val' and q['L'] == 50 and keep(q['qid'])]
    model = make_model(cfg).to(dev)
    nparam = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    total = steps * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    best, hist, t0, oom = (-1.0, None, -1), [], time.time(), 0
    log(f'[{tag}] start: variant {job["variant"]}, {epochs} x {steps} steps, {len(tr)} training sites, {nparam} parameters')
    for ep in range(epochs):
        model.train()
        run = 0.0
        for st in range(steps):
            L = int(rng.choice(L_TRAIN[0], p=L_TRAIN[1]))
            items = []
            while len(items) < BATCH:
                i = tr[int(rng.integers(len(tr)))]
                s, M = D['sites'][i], D['mg'][i]
                it = None
                for _ in range(20):                          # identical draws to the kill test's sample_item
                    x = s['series'][int(rng.integers(len(s['series'])))]
                    n = len(x['w'])
                    if n < L + 2 * EDGE:
                        continue
                    a = int(rng.integers(x['start'] + EDGE, x['start'] + n - L - EDGE + 1))
                    if not dhc.window_ok(M['y0'], M['cov'], a, L, EDGE):
                        continue
                    it = (M, x['w'][a - x['start']:a - x['start'] + L].astype(np.float64), a - M['y0'])
                    break
                if it is not None:
                    items.append(it)
            try:
                Q, Qm, R, Rm, meta, kval, cand, tgt = build_batch(items, L, dev, cfg.get('master', True))
                S = model(Q, Qm, R, Rm, meta, kval, L).masked_fill(~cand, -1e9)
                loss = torch.nn.functional.cross_entropy(S, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                run += float(loss.item())
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                Q = Qm = R = Rm = meta = kval = cand = tgt = S = loss = None
                torch.cuda.empty_cache()
                oom += 1
            sched.step()
            if (st + 1) % 500 == 0 or (QUICK and st + 1 == steps):
                log(f'[{tag}] epoch {ep} step {st + 1}: loss {run / ((st % 500) + 1):.3f} ({time.time() - t0:.0f}s)')
                run = 0.0
        acc = float(np.mean([r['c'] for r in model_eval(model, val50, dev, cfg, zstats=False)]))
        hist.append(dict(epoch=ep, val_acc50=round(acc, 4), seconds=round(time.time() - t0)))
        log(f'[{tag}] epoch {ep}: validation accuracy at 50 rings {acc:.4f}')
        if acc > best[0]:
            best = (acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
    train_sec = time.time() - t0
    model.load_state_dict(best[1])
    torch.save(best[1], os.path.join(JOBS, f'{tag}.pt'))
    rows = []
    t1 = time.time()
    sets = ['test', 'ood'] + (['val'] if job['extra'] else [])
    rows += model_eval(model, [q['qid'] for q in qs if q['split'] in sets and keep(q['qid'])], dev, cfg)
    eval_sec = time.time() - t1
    info = dict(job=job, params=nparam, best_epoch=best[2], best_val_acc50=round(best[0], 4), history=hist, oom_steps=oom,
                train_seconds=round(train_sec), eval_seconds=round(eval_sec), eval_queries=len(rows))
    if job['extra']:
        t50 = test50()
        t2 = time.time()
        _ = model_eval(model, t50, dev, cfg, zstats=False)
        info['gpu_seconds_per_1000_L50'] = round(1000 * (time.time() - t2) / max(len(t50), 1), 2)
        for kind in PERTS + [f'k{k}' for k in KS]:
            rows += model_eval(model, t50, dev, cfg, kind=kind, zstats=False)
        if seed == 0:
            cpu_model = make_model(cfg)
            cpu_model.load_state_dict(best[1])
            sub = t50[:200]
            t3 = time.time()
            _ = model_eval(cpu_model, sub, torch.device('cpu'), cfg, zstats=False)
            info['cpu_seconds_per_1000_L50'] = round(1000 * (time.time() - t3) / max(len(sub), 1), 2)
    pd.DataFrame(rows).to_csv(os.path.join(JOBS, f'{tag}.csv.gz'), index=False)
    info['total_seconds'] = round(time.time() - t0)
    json.dump(info, open(os.path.join(JOBS, f'{tag}.json'), 'w'), indent=1)
    log(f'[{tag}] done: best epoch {best[2]}, validation {best[0]:.4f}, {info["total_seconds"]}s')


def gpu(g):
    import torch
    load()
    os.makedirs(JOBS, exist_ok=True)
    dev = torch.device(f'cuda:{g}' if torch.cuda.is_available() else 'cpu')
    jobs = job_list(g)
    only = [t for t in os.environ.get('DFS_ONLY', '').split(',') if t]
    if only:
        jobs = [j for j in jobs if f'{j["name"]}_s{j["seed"]}' in only]
    log(f'GPU queue {g} on {dev}: {len(jobs)} jobs: ' + ', '.join(f'{j["name"]}_s{j["seed"]}' for j in jobs))
    for job in jobs:
        tag = f'{job["name"]}_s{job["seed"]}'
        if os.path.exists(os.path.join(JOBS, f'{tag}.json')):
            log(f'[{tag}] already done, skipped')
            continue
        try:
            run_job(job, dev)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            log(f'JOB FAILED: {tag}')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log(f'GPU queue {g} finished')


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'analyse':
        import dfs_analyse
        dfs_analyse.main()
    elif mode == 'gpu':
        gpu(int(sys.argv[2]))
    else:
        {'download': download, 'synth': synth, 'prep': prep, 'cpu': cpu}[mode]()
