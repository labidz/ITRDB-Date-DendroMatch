#!/usr/bin/env python3
"""Extra checks for the paper, run once on a Kaggle CPU session with the full study's output attached as input.

A. Leakage: the primary comparisons repeated on queries whose largest correlation with any reference series is
   <= 0.8 (and <= 0.9), for Track A and Track B, against every baseline (classical method fixed as in the report).
B. Benchmark description: queries, sites, references, distances and candidate counts per split.
C. Reproducibility: re-download the ITRDB files, compare with the frozen snapshot manifest (name, size, MD5), remove
   files that are not in the snapshot, re-run prep and compare the regenerated query table with the original one.
D. Site table (coordinates, split, eligibility) for the benchmark map, saved as sites.csv.gz and printed compactly.

Prints no '=' characters (the log reader filters them)."""
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


HERE = os.path.dirname(os.path.abspath(__file__))
IN = os.environ.get('EXTRA_IN') or os.path.dirname(sorted(glob.glob('/kaggle/input/**/all_queries.csv.gz',
                                                                   recursive=True))[0])
OUTX = os.environ.get('EXTRA_OUT', '/kaggle/working/extra')
SYNTH = os.environ.get('EXTRA_SYNTH', '0') == '1'
CODE = os.path.join(OUTX, 'code')
os.makedirs(CODE, exist_ok=True)
origin = {}
for n in ['dhc.py', 'dfs.py', 'dfs_analyse.py']:
    p = os.path.join(IN, 'code', n)
    src = p if os.path.exists(p) else os.path.join(HERE, n)
    shutil.copy(src, os.path.join(CODE, n))
    origin[n] = ('run output' if src == p else 'embedded copy') + ' md5 ' + hashlib.md5(open(src, 'rb').read()).hexdigest()[:12]
os.environ['DFS_OUT'] = os.path.join(OUTX, 'dfs')
os.environ['DFS_DATA'] = os.environ.get('EXTRA_DATA', '/tmp/dfs_extra_data')
os.environ.setdefault('DFS_PREP_WORKERS', '4')
sys.path.insert(0, CODE)
import dhc  # noqa: E402
import dfs  # noqa: E402

log('input folder', IN)
log('code', json.dumps(origin))
SUMMARY = {}


def pct(x):
    return round(100.0 * float(x), 2)


def ci(d, col):
    d = d[['site', col]].dropna()
    b = dhc.boot_acc(d, [col], B=2000, seed=dfs.SEED)[:, 0]
    return [pct(d[col].mean()), pct(np.percentile(b, 2.5)), pct(np.percentile(b, 97.5))]


def diff_ci(d, a, b):
    d = d[['site', a, b]].dropna()
    bs = dhc.boot_acc(d, [a, b], B=2000, seed=dfs.SEED)
    dd = 100 * (bs[:, 0] - bs[:, 1])
    return [round(100 * float(d[a].mean() - d[b].mean()), 2), round(float(np.percentile(dd, 2.5)), 2),
            round(float(np.percentile(dd, 97.5)), 2)]


# ------------------------------------------------------------------------------------------- A. leakage subsets
def part_a():
    T = pd.read_csv(os.path.join(IN, 'all_queries.csv.gz'))
    out = {}
    for track, sp, b16 in [('A', 'test', 'R1max_TH'), ('B', 'ood', 'R1max_FUSE')]:
        d = T[(T.split == sp) & (T.L == 50)]
        for thr in [0.8, 0.9]:
            c = d[~(d['leak_r'] > thr)]
            row = dict(queries=len(c), of=len(d), sites=int(c.site.nunique()), MAIN=ci(c, 'c_MAIN'))
            for comp in [b16, 'AP100', 'GBM', 'SIAM']:
                col = f'c_{comp}'
                if col in c.columns:
                    row[comp] = ci(c, col)
                    row['diff_vs_' + comp] = diff_ci(c, 'c_MAIN', col)
            out[f'{track}_le_{thr}'] = row
            log(f'LEAK track {track} r<{thr}: {row["queries"]} of {row["of"]} queries ({row["sites"]} sites); ' +
                '; '.join(f'{k} {v}' for k, v in row.items() if k not in ('queries', 'of', 'sites')))
    SUMMARY['leak_subsets'] = out


# ------------------------------------------------------------------------------------------- B. description
def part_b():
    T = pd.read_csv(os.path.join(IN, 'all_queries.csv.gz'))
    Q = pd.read_csv(os.path.join(IN, 'queries.csv.gz'))
    out = {}
    for sp in ['val', 'test', 'ood']:
        d = Q[Q.split == sp]
        e = T[T.split == sp]
        out[sp] = dict(queries=len(d), evaluated=len(e), sites=int(d.site.nunique()),
                       genera=int(d.genus.nunique()), refs_median=float(d.n_refs.median()),
                       refs_20_share=round(float((d.n_refs == 20).mean()), 3),
                       dnear_median_km=round(float(d.d_near.median()), 1),
                       dnear_q90_km=round(float(d.d_near.quantile(0.9)), 1),
                       ncand_median=float(d.ncand.median()), ncand_q10=float(d.ncand.quantile(0.1)),
                       ncand_q90=float(d.ncand.quantile(0.9)), has_zero_share=round(float(d.has_zero.mean()), 4),
                       by_L={int(k): int(v) for k, v in d.groupby('L').size().items()},
                       by_cont={str(k): int(v) for k, v in d.groupby('cont').size().items()})
        log(f'DESC {sp}: ' + json.dumps(out[sp]).replace('"', ''))
    SUMMARY['description'] = out


# ------------------------------------------------------------------------------------------- C. reproducibility
def manifest(raw):
    rows = []
    for f in sorted(x for x in os.listdir(raw) if x.endswith('-rwl-noaa.txt')):
        b = open(os.path.join(raw, f), 'rb').read()
        rows.append(dict(file=f, bytes=len(b), md5=hashlib.md5(b).hexdigest()))
    return pd.DataFrame(rows)


def part_c():
    t0 = time.time()
    os.makedirs(dfs.RAW, exist_ok=True)
    os.makedirs(dfs.OUT, exist_ok=True)
    if SYNTH:
        dfs.synth()
    else:
        dfs.download()
    new = manifest(dfs.RAW)
    old = pd.read_csv(os.path.join(IN, 'snapshot_manifest.csv.gz'))
    m = old.merge(new, on='file', how='outer', suffixes=('_old', '_new'), indicator=True)
    both = m['_merge'] == 'both'
    same = both & (m.md5_old == m.md5_new)
    changed = both & (m.md5_old != m.md5_new)
    only_new = m['_merge'] == 'right_only'
    only_old = m['_merge'] == 'left_only'
    rep = dict(snapshot_files=len(old), downloaded=len(new), identical=int(same.sum()), changed=int(changed.sum()),
               new_not_in_snapshot=int(only_new.sum()), missing_now=int(only_old.sum()),
               changed_files=m.loc[changed, 'file'].tolist()[:20], missing_files=m.loc[only_old, 'file'].tolist()[:20],
               download_minutes=round((time.time() - t0) / 60, 1))
    for f in m.loc[only_new, 'file']:                     # restore the frozen snapshot
        os.remove(os.path.join(dfs.RAW, f))
    log('REPRO manifest ' + json.dumps(rep).replace('"', ''))
    t1 = time.time()
    dfs.prep()
    rep['prep_minutes'] = round((time.time() - t1) / 60, 1)
    qn = pd.read_csv(os.path.join(dfs.OUT, 'queries.csv.gz')).sort_values('qid').reset_index(drop=True)
    qo = pd.read_csv(os.path.join(IN, 'queries.csv.gz')).sort_values('qid').reset_index(drop=True)
    rep['queries_old'], rep['queries_new'] = len(qo), len(qn)
    if len(qo) == len(qn) and list(qo.columns) == list(qn.columns):
        bad = np.zeros(len(qo), bool)
        for c in qo.columns:
            if pd.api.types.is_float_dtype(qo[c]) or pd.api.types.is_float_dtype(qn[c]):
                a, b = qo[c].to_numpy(float), qn[c].to_numpy(float)
                bad |= ~(np.isclose(a, b, rtol=1e-6, atol=1e-9) | (np.isnan(a) & np.isnan(b)))
            else:
                bad |= (qo[c].astype(str).to_numpy() != qn[c].astype(str).to_numpy())
        rep['query_rows_differing'] = int(bad.sum())
    else:
        rep['query_rows_differing'] = 'shape or columns differ'
    log('REPRO queries ' + json.dumps({k: rep[k] for k in ['queries_old', 'queries_new', 'query_rows_differing',
                                                           'prep_minutes']}).replace('"', ''))
    SUMMARY['reproducibility'] = rep


# ------------------------------------------------------------------------------------------- D. site table
def part_d():
    D = dfs.D if dfs.D is not None else dfs.load()
    split, elig = D['split'], set(D['mg'])
    rows = []
    for i, s in enumerate(D['sites']):
        ser = s['series']
        rows.append(dict(i=i, code=s['code'], region=s['region'], genus=s['genus'], lat=round(float(s['lat']), 4),
                         lon=round(float(s['lon']), 4), set=s['set'], split=split[i], eligible=int(i in elig),
                         nseries=len(ser), rings=int(sum(len(x['w']) for x in ser)),
                         first=int(min(x['start'] for x in ser)),
                         last=int(max(x['start'] + len(x['w']) - 1 for x in ser))))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUTX, 'sites.csv.gz'), index=False)
    lens = np.array([len(x['w']) for s in D['sites'] for x in s['series']])
    desc = dict(sites=len(S), sites_A=int((S.set == 'A').sum()), sites_B=int((S.set == 'B').sum()),
                eligible=int(S.eligible.sum()), series=int(len(lens)), rings=int(lens.sum()),
                series_len_median=float(np.median(lens)), series_len_q10=float(np.quantile(lens, 0.1)),
                series_len_q90=float(np.quantile(lens, 0.9)), first_year=int(S['first'].min()),
                last_year=int(S['last'].max()), year_q05=int(S['first'].quantile(0.05)),
                genera=int(S.genus.nunique()), genera_eligible=int(S[S.eligible == 1].genus.nunique()),
                sites_by_split={k: int(v) for k, v in S[S.eligible == 1].groupby('split').size().items()},
                sites_by_region={k: int(v) for k, v in S.groupby('region').size().items()},
                top_genera={k: int(v) for k, v in S.genus.value_counts().head(12).items()})
    log('SITES ' + json.dumps(desc).replace('"', ''))
    SUMMARY['sites'] = desc
    # 5-degree blocks of set A with their split
    A = S[S.set == 'A']
    blk = sorted({(int(math.floor(a / dfs.BLOCK_DEG)), int(math.floor(b / dfs.BLOCK_DEG)), sp)
                  for a, b, sp in zip(A.lat, A.lon, A.split)})
    code = {'train': 'r', 'val': 'v', 'test': 't', 'ood': 'o'}
    toks = [f'{code[sp]}{a}{b:+d}' for a, b, sp in blk]
    for k in range(0, len(toks), 120):
        print('BLK ' + ' '.join(toks[k:k + 120]), flush=True)
    # 1-degree cells: split class (upper case: no reference site, not in the benchmark) and count
    S['cls'] = [code[sp] if e else code[sp].upper() for sp, e in zip(S.split, S.eligible)]
    S['la'] = np.floor(S.lat).astype(int)
    S['lo'] = np.floor(S.lon).astype(int)
    g = S.groupby(['cls', 'la', 'lo']).size().reset_index(name='n')
    toks = [f'{c}{a}{b:+d}x{n}' for c, a, b, n in g.itertuples(index=False)]
    for k in range(0, len(toks), 90):
        print('MAP ' + ' '.join(toks[k:k + 90]), flush=True)
    log(f'map tokens {len(toks)}, block tokens {len(blk)}')


if __name__ == '__main__':
    for name, fn in [('A', part_a), ('B', part_b), ('C', part_c), ('D', part_d)]:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            log(f'PART {name} FAILED: {type(e).__name__}')
    json.dump(SUMMARY, open(os.path.join(OUTX, 'extra_summary.json'), 'w'), indent=1, default=str)
    log(f'EXTRA DONE in {(time.time() - T0) / 60:.1f} min')
