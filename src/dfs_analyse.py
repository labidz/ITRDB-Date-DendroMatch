"""Analysis for the full study (results/dendro_fullstudy/protocol.md). Run through `python dfs.py analyse`."""
import glob
import json
import math
import os
import traceback

import numpy as np
import pandas as pd
from scipy.stats import norm

import dfs
import dhc

OUT = dfs.OUT
SEED = dfs.SEED
LS = dfs.LS
CLASSIC = dfs.CLASSIC
AP_NAMES = dfs.AP_NAMES
B_BOOT = 2000
B_PERM = 10000
S = {}          # summary
LINES = []      # printed report


def say(*a):
    s = ' '.join(str(x) for x in a)
    LINES.append(s)
    print(s, flush=True)


def pct(x):
    return round(100.0 * float(x), 2)


# ----------------------------------------------------------------------------------------------- loading
def load_all():
    Q = pd.read_csv(os.path.join(OUT, 'queries.csv.gz'))
    T = Q.copy()
    p = os.path.join(OUT, 'classical_main.csv.gz')
    if os.path.exists(p):
        C = pd.read_csv(p).drop(columns=['kind'])
        C = C.rename(columns={c: c.replace('_GBM', '_GBM#') for c in C.columns if '_GBM' in c})
        T = T.merge(C, on='qid', how='left')
    X = None
    p = os.path.join(OUT, 'classical_extra.csv.gz')
    if os.path.exists(p):
        X = pd.read_csv(p)
        X = X.rename(columns={c: c.replace('_GBM', '_GBM#') for c in X.columns if '_GBM' in c})
    jobs, extra = {}, {}
    for js in sorted(glob.glob(os.path.join(dfs.JOBS, '*.json'))):
        info = json.load(open(js))
        name, seed = info['job']['name'], info['job']['seed']
        csv = js[:-5] + '.csv.gz'
        if not os.path.exists(csv):
            continue
        d = pd.read_csv(csv)
        key = f'{name}#{seed}'
        jobs.setdefault(name, {})[seed] = info
        m = d[d.kind == 'main'].drop(columns=['kind'])
        m = m.rename(columns={c: f'{c}_{key}' for c in m.columns if c != 'qid'})
        T = T.merge(m, on='qid', how='left')
        e = d[d.kind != 'main']
        if len(e):
            extra[key] = e
    A = None
    p = os.path.join(OUT, 'audit.csv.gz')
    if os.path.exists(p):
        A = pd.read_csv(p)
        T = T.merge(A, on='qid', how='left')
    return T, X, jobs, extra


def fam_seeds(T, fam, metric='c'):
    return sorted(int(c.split('#')[1]) for c in T.columns if c.startswith(f'{metric}_{fam}#'))


def add_family_means(T, fams):
    for fam in fams:
        seeds = fam_seeds(T, fam)
        if not seeds:
            continue
        for m in ['c', 'w50', 'w20']:
            cols = [f'{m}_{fam}#{s}' for s in seeds if f'{m}_{fam}#{s}' in T.columns]
            T[f'{m}_{fam}'] = T[cols].mean(1)
        T[f't5_{fam}'] = T[[f'r_{fam}#{s}' for s in seeds]].le(5).mean(1)
        T[f'maj_{fam}'] = (T[[f'c_{fam}#{s}' for s in seeds]].mean(1) > 0.5).astype(float)
    for c in CLASSIC + AP_NAMES:
        if f'r_{c}' in T.columns:
            T[f't5_{c}'] = (T[f'r_{c}'] <= 5).astype(float)
            T[f'maj_{c}'] = T[f'c_{c}']
    return T


# ----------------------------------------------------------------------------------------------- statistics
def boot(df, cols, B=B_BOOT):
    d = df[['site'] + cols].dropna()
    return dhc.boot_acc(d, cols, B=B, seed=SEED)


def ci(df, col):
    d = df[['site', col]].dropna()
    if len(d) == 0:
        return [float('nan')] * 3
    b = boot(d, [col])[:, 0]
    return [pct(d[col].mean())] + [pct(x) for x in np.percentile(b, [2.5, 97.5])]


def diff_ci(df, a, b):
    d = df[['site', a, b]].dropna()
    bs = boot(d, [a, b])
    dd = 100 * (bs[:, 0] - bs[:, 1])
    return [round(100 * float(d[a].mean() - d[b].mean()), 2)] + [round(float(x), 2) for x in np.percentile(dd, [2.5, 97.5])]


def perm_p(df, a, b, B=B_PERM):
    d = df[['site', a, b]].dropna()
    s = (d[a] - d[b]).groupby(d.site).sum().to_numpy(float)
    T0 = abs(s.sum())
    rng = np.random.default_rng(SEED)
    hits = 0
    for k in range(0, B, 1000):
        n = min(1000, B - k)
        f = rng.choice(np.array([-1.0, 1.0]), size=(n, len(s)))
        hits += int((np.abs(f @ s) >= T0 - 1e-9).sum())
    return (1 + hits) / (B + 1)


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def cohen_h(p1, p2):
    return 2 * math.asin(math.sqrt(max(0.0, min(1.0, p1)))) - 2 * math.asin(math.sqrt(max(0.0, min(1.0, p2))))


def mcnemar_or(df, a, b):
    d = df[[a, b]].dropna()
    x, y = d[a] > 0.5, d[b] > 0.5
    n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
    return round(n10 / max(n01, 1), 2), n10, n01


def best_of(df, metric, pool=CLASSIC):
    cols = [f'{metric}_{c}' for c in pool if f'{metric}_{c}' in df.columns]
    if not cols or len(df) == 0:
        return None
    return max(cols, key=lambda c: df[c].mean()).split('_', 1)[1]


def seed_stats(df, fam, metric='c'):
    seeds = fam_seeds(df, fam, metric)
    v = [100 * df[f'{metric}_{fam}#{s}'].mean() for s in seeds]
    v = [x for x in v if np.isfinite(x)]
    if not v:
        return None
    return dict(mean=round(float(np.mean(v)), 2), sd=round(float(np.std(v, ddof=1)), 2) if len(v) > 1 else None,
                n=len(v), per_seed=[round(x, 2) for x in v])


def fmt(c):
    if c is None or any(not np.isfinite(x) for x in c):
        return 'n/a'
    return f'{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]'


# ----------------------------------------------------------------------------------------------- sections
def sec_main(T, ap):
    say('\n=== 1. Main results (top-1 accuracy %, 95% site-bootstrap CI; learned methods: mean of seeds) ===')
    out = {}
    fams = [f for f in ['GBM', 'SIAM', 'MAIN'] if f'c_{f}' in T.columns]
    for track, sp in [('A', 'test'), ('B', 'ood')]:
        for L in LS:
            d = T[(T.split == sp) & (T.L == L)]
            if len(d) == 0:
                continue
            b16 = best_of(d, 'c')
            row = dict(queries=len(d), sites=int(d.site.nunique()), median_candidates=float(d.ncand.median()),
                       best16=b16, acc={})
            for name in [b16, 'R3master_SPL', ap] + fams:
                if name and f'c_{name}' in d.columns:
                    row['acc'][name] = ci(d, f'c_{name}')
            for f in fams:
                row.setdefault('seeds', {})[f] = seed_stats(d, f)
            if L == 50:
                row['top5'] = {n: pct(d[f't5_{n}'].mean()) for n in [b16, ap] + fams if f't5_{n}' in d.columns}
                for wk in ['w50', 'w20']:
                    bw = best_of(d, wk)
                    row[wk] = dict(best16=bw, median_candidates=float(d['n' + wk[1:]].median()))
                    for name in [bw, ap] + fams:
                        if f'{wk}_{name}' in d.columns:
                            row[wk][name] = ci(d, f'{wk}_{name}')
            out[f'{track}_L{L}'] = row
            say(f'Track {track} L={L}: {row["queries"]} queries, {row["sites"]} sites, median {row["median_candidates"]:.0f} '
                f'candidate years')
            for name, c in row['acc'].items():
                extra = ''
                if name in fams and row['seeds'].get(name):
                    st = row['seeds'][name]
                    extra = f'   seeds {st["mean"]:.2f} +- {st["sd"] if st["sd"] is not None else 0:.2f} (n={st["n"]})'
                lab = f'best-of-16 = {name}' if name == b16 else ('AP (val lambda) = ' + name if name == ap else name)
                say(f'    {lab:34s} {fmt(c)}{extra}')
            if L == 50:
                say('    top-5: ' + ', '.join(f'{k} {v:.2f}' for k, v in row['top5'].items()))
                for wk, lab in [('w50', 'Track C, 101-year window'), ('w20', 'Track C, 41-year window')]:
                    r = row[wk]
                    say(f'    {lab}: ' + '; '.join(f'{k} {fmt(v)}' for k, v in r.items()
                                                    if k not in ('best16', 'median_candidates')) + f' (best-of-16 = {r["best16"]})')
    S['main'] = out


def sec_tests(T, ap):
    say('\n=== 2. Primary comparisons (50 rings): differences in points, Holm-adjusted permutation p ===')
    rows = []
    fams = [f for f in ['GBM', 'SIAM'] if f'c_{f}' in T.columns]
    for lab, sp, metric in [('A full', 'test', 'c'), ('B full', 'ood', 'c'), ('C (A, 101-yr window)', 'test', 'w50')]:
        d = T[(T.split == sp) & (T.L == 50)]
        if len(d) == 0 or f'{metric}_MAIN' not in d.columns:
            continue
        b16 = best_of(d, metric)
        for base in [b16, ap] + fams:
            a, b = f'{metric}_MAIN', f'{metric}_{base}'
            if b not in d.columns:
                continue
            pm, pb = d[a].mean(), d[b].mean()
            maj_a = f'maj_MAIN' if metric == 'c' else a
            maj_b = (f'maj_{base}' if f'maj_{base}' in d.columns else b) if metric == 'c' else b
            orr = mcnemar_or(d, maj_a, maj_b)
            rows.append(dict(track=lab, baseline=base, model=pct(pm), base=pct(pb), diff=diff_ci(d, a, b),
                             p=perm_p(d, a, b), cohen_h=round(cohen_h(pm, pb), 3),
                             error_cut_pct=round(100 * ((1 - pb) - (1 - pm)) / (1 - pb), 1) if pb < 1 - 1e-9 else None,
                             mcnemar_or=orr[0], discordant=[orr[1], orr[2]]))
    if rows:
        adj = holm(np.array([r['p'] for r in rows]))
        for r, a in zip(rows, adj):
            r['p_holm'] = float(a)
            say(f'  {r["track"]:24s} vs {r["baseline"]:14s} model {r["model"]:6.2f} base {r["base"]:6.2f} '
                f'diff {r["diff"][0]:+.2f} [{r["diff"][1]:+.2f}, {r["diff"][2]:+.2f}]  p_holm {a:.4g}  h {r["cohen_h"]:.3f}  '
                f'errors cut {r["error_cut_pct"]}%  OR {r["mcnemar_or"]} ({r["discordant"][0]}/{r["discordant"][1]})')
    S['tests'] = rows


def sec_ablation(T):
    say('\n=== 3. Ablations and sensitivity (short schedule, Track A test, 50 rings; mean +- SD over seeds) ===')
    out = {}
    d = T[(T.split == 'test') & (T.L == 50)]
    db = T[(T.split == 'ood') & (T.L == 50)]
    ref = 'S_full'
    for v in dfs.SHORT:
        fam = 'S_' + v
        if f'c_{fam}' not in d.columns:
            continue
        st = seed_stats(d, fam)
        row = dict(test=st, ood=seed_stats(db, fam) if len(db) else None)
        if fam != ref and f'c_{ref}' in d.columns:
            row['delta_vs_full'] = diff_ci(d, f'c_{fam}', f'c_{ref}')
        out[v] = row
        dl = row.get('delta_vs_full')
        say(f'  {v:9s} A {st["mean"]:6.2f} +- {st["sd"] if st["sd"] is not None else 0:.2f}'
            + (f'   B {row["ood"]["mean"]:6.2f}' if row['ood'] else '')
            + (f'   delta vs full {dl[0]:+.2f} [{dl[1]:+.2f}, {dl[2]:+.2f}]' if dl else ''))
    S['ablation'] = out


def sec_robust(T, X, extra, ap, b16):
    say('\n=== 4. Robustness and number of references (Track A test, 50 rings; accuracy %) ===')
    if X is None:
        return
    out = {}
    d0 = T[(T.split == 'test') & (T.L == 50)]
    base = {'MAIN': d0['c_MAIN'].mean() if 'c_MAIN' in d0 else np.nan,
            'SIAM': d0['c_SIAM'].mean() if 'c_SIAM' in d0 else np.nan,
            'GBM': d0['c_GBM'].mean() if 'c_GBM' in d0 else np.nan,
            b16: d0[f'c_{b16}'].mean(), ap: d0[f'c_{ap}'].mean()}
    out['none'] = {k: pct(v) for k, v in base.items()}
    say('  ' + 'none'.ljust(9) + '  '.join(f'{k} {pct(v):6.2f}' for k, v in base.items()))
    for kind in dfs.PERTS + [f'k{k}' for k in dfs.KS]:
        x = X[X.kind == kind]
        if len(x) == 0:
            continue
        for met, lab in [('c', kind), ('c1', kind + '+-1')]:
            if met == 'c1' and kind not in ('missing', 'false'):
                continue
            row = {}
            for fam in ['MAIN', 'SIAM']:
                vals = [e[e.kind == kind][met].mean() for k, e in extra.items() if k.split('#')[0] == fam and met in e]
                if vals:
                    row[fam] = pct(np.mean(vals))
            g = [c for c in x.columns if c.startswith(f'{met}_GBM#')]
            if g:
                row['GBM'] = pct(x[g].mean(1).mean())
            row[b16] = pct(x[f'{met}_{b16}'].mean())
            row[ap] = pct(x[f'{met}_{ap}'].mean())
            out[lab] = row
            say('  ' + lab.ljust(11) + '  '.join(f'{k} {v:6.2f}' for k, v in row.items()))
    S['robustness'] = out


def sec_leak(T, ap):
    say('\n=== 5. Leakage audit (largest correlation of a test series with any series in its reference sites) ===')
    if 'leak_r' not in T.columns:
        return
    out = {}
    for sp in ['test', 'ood']:
        d = T[T.split == sp]
        r = d['leak_r']
        out[sp] = dict(queries=len(d), with_value=int(r.notna().sum()), median=round(float(r.median()), 3),
                       p99=round(float(r.quantile(0.99)), 3), share_gt_0_8=round(float((r > 0.8).mean()), 4),
                       share_gt_0_9=round(float((r > 0.9).mean()), 4))
        say(f'  {sp}: median r {out[sp]["median"]}, 99th pct {out[sp]["p99"]}, share > 0.8 {out[sp]["share_gt_0_8"]:.4f}, '
            f'share > 0.9 {out[sp]["share_gt_0_9"]:.4f}')
    d = T[(T.split == 'test') & (T.L == 50)]
    clean = d[~(d['leak_r'] > 0.8)]
    b16 = best_of(d, 'c')
    if 'c_MAIN' in d.columns:
        out['clean_L50'] = dict(queries=len(clean), MAIN=ci(clean, 'c_MAIN'), best16=b16, best16_acc=ci(clean, f'c_{b16}'),
                                AP=ci(clean, f'c_{ap}'), diff_vs_best16=diff_ci(clean, 'c_MAIN', f'c_{b16}'),
                                diff_vs_AP=diff_ci(clean, 'c_MAIN', f'c_{ap}'))
        o = out['clean_L50']
        say(f'  unflagged test queries at 50 rings: {o["queries"]}; MAIN {fmt(o["MAIN"])}; {b16} {fmt(o["best16_acc"])}; '
            f'diff {o["diff_vs_best16"]}; vs AP {o["diff_vs_AP"]}')
    S['leakage'] = out


def sec_cover(T, ap, b16):
    say('\n=== 6. Dates trusted at 99% precision (threshold set on validation, 50 rings) ===')
    v = T[(T.split == 'val') & (T.L == 50)]
    t = T[(T.split == 'test') & (T.L == 50)]
    out = {}

    def cov(cv, ov, ct, ot):
        return dfs_cover(v[cv].to_numpy(), v[ov].to_numpy(), t[ct].to_numpy(), t[ot].to_numpy())
    for name in [b16, ap]:
        if f'conf_{name}' in v.columns:
            out[name] = cov(f'conf_{name}', f'c_{name}', f'conf_{name}', f'c_{name}')
    for fam in ['GBM', 'SIAM', 'MAIN']:
        per = []
        for s in fam_seeds(T, fam):
            cn, on = f'conf_{fam}#{s}', f'c_{fam}#{s}'
            if cn in v.columns and v[cn].notna().any():
                per.append(cov(cn, on, cn, on))
        if per:
            out[fam] = dict(coverage=round(float(np.mean([p['coverage'] for p in per])), 4),
                            precision=[p['precision'] for p in per])
    for k, r in out.items():
        say(f'  {k:14s} coverage {r["coverage"]}  precision {r["precision"]}')
    S['coverage_99'] = out


def dfs_cover(conf_val, ok_val, conf_test, ok_test, target=0.99):
    m = np.isfinite(conf_val)
    conf_val, ok_val = conf_val[m], ok_val[m]
    order = np.argsort(-conf_val)
    prec = np.cumsum(ok_val[order]) / np.arange(1, len(order) + 1)
    good = np.flatnonzero(prec >= target)
    if len(good) == 0:
        return dict(threshold=None, coverage=0.0, precision=None)
    thr = conf_val[order][good.max()]
    sel = conf_test >= thr
    return dict(threshold=float(thr), coverage=round(float(sel.mean()), 4),
                precision=round(float(ok_test[sel].mean()), 4) if sel.any() else None)


def sec_continent(T, ap):
    say('\n=== 7. Track B by continent (50 rings, accuracy %) ===')
    d = T[(T.split == 'ood') & (T.L == 50)]
    if len(d) == 0:
        return
    b16 = best_of(d, 'c')
    out = {}
    for cont, g in d.groupby('cont'):
        row = dict(queries=len(g), sites=int(g.site.nunique()))
        for name in [b16, ap, 'GBM', 'SIAM', 'MAIN']:
            if f'c_{name}' in g.columns:
                row[name] = pct(g[f'c_{name}'].mean())
        out[cont] = row
        say(f'  {cont:14s} ' + '  '.join(f'{k} {v}' for k, v in row.items()))
    S['continents'] = dict(best16=b16, rows=out)


def sec_fail(T, b16):
    say('\n=== 8. Failure analysis (Track A test, 50 rings; accuracy %: MAIN / best classical) ===')
    d = T[(T.split == 'test') & (T.L == 50)].copy()
    if 'c_MAIN' not in d.columns:
        return
    out = {}
    bins = {'d_near': [0, 10, 25, 50, 100, 200, 300], 'n_refs': [0, 1, 5, 10, 20]}
    for k, edges in bins.items():
        d[k + '_bin'] = pd.cut(d[k], edges, include_lowest=True).astype(str)
    for k in ['ms', 'ac1', 'nser']:
        d[k + '_bin'] = pd.qcut(d[k].rank(method='first'), 4, labels=['Q1', 'Q2', 'Q3', 'Q4']).astype(str)
    for k in ['d_near_bin', 'n_refs_bin', 'ms_bin', 'ac1_bin', 'nser_bin', 'has_zero', 'region', 'genus']:
        g = d.groupby(k).agg(n=('qid', 'size'), MAIN=('c_MAIN', 'mean'), base=(f'c_{b16}', 'mean'))
        if k == 'genus':
            g = g[g.n >= 30]
        out[k] = {str(i): dict(n=int(r.n), MAIN=pct(r.MAIN), base=pct(r.base)) for i, r in g.iterrows()}
        say(f'  {k}: ' + '; '.join(f'{i} {v["MAIN"]:.1f}/{v["base"]:.1f} (n={v["n"]})' for i, v in out[k].items()))
    x, y = d['maj_MAIN'] > 0.5, d[f'c_{b16}'] > 0.5
    out['agreement'] = dict(both=int((x & y).sum()), model_only=int((x & ~y).sum()), classical_only=int((~x & y).sum()),
                            neither=int((~x & ~y).sum()))
    say('  agreement (MAIN majority vs best classical): ' + json.dumps(out['agreement']))
    S['failures'] = out


def sec_efficiency(jobs):
    say('\n=== 9. Efficiency ===')
    out = {}
    for name, seeds in jobs.items():
        inf = list(seeds.values())
        out[name] = dict(params=inf[0]['params'], train_min=round(np.mean([i['train_seconds'] for i in inf]) / 60, 1),
                         best_epochs=[i['best_epoch'] for i in inf])
        for k in ['gpu_seconds_per_1000_L50', 'cpu_seconds_per_1000_L50']:
            v = [i[k] for i in inf if k in i]
            if v:
                out[name][k] = round(float(np.mean(v)), 2)
    for p in ['cpu_timing.json', 'gbm.json']:
        fp = os.path.join(OUT, p)
        if os.path.exists(fp):
            j = json.load(open(fp))
            if p == 'gbm.json':
                out['GBM'] = dict(trees=[m['best_iteration'] for m in j['models']],
                                  train_min=round(np.mean([m['seconds'] for m in j['models']]) / 60, 1),
                                  feature_min=round(j['feature_seconds'] / 60, 1))
            else:
                out['classical'] = j
    for k, v in out.items():
        say(f'  {k}: {json.dumps(v)}')
    S['efficiency'] = out


def fit_theta(z, N, c):
    lphi = norm.logcdf(z)
    grid = np.exp(np.linspace(np.log(0.001), np.log(50.0), 1200))
    best, bt = -np.inf, 1.0
    for th in grid:
        lp = th * (N - 1) * lphi
        p = np.clip(np.exp(lp), 1e-9, 1 - 1e-9)
        ll = float(np.sum(c * np.log(p) + (1 - c) * np.log(1 - p)))
        if ll > best:
            best, bt = ll, th
    return bt


def ev_pred(z, N, th):
    return np.exp(th * (N - 1) * norm.logcdf(z))


def ece(p, c, bins=10):
    e, n = 0.0, len(p)
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            e += m.sum() / n * abs(c[m].mean() - p[m].mean())
    return e


def sec_theory(T, ap):
    say('\n=== 10. Theory test: extreme-value law P(correct) = Phi(z*)^(theta (N - 1)) ===')
    out = {}
    methods = [('R1max_FUSE', ''), (ap, ''), ('R3master_SPL', ''), ('GBM', '#0'), ('SIAM', '#0'), ('MAIN', '#0')]
    val = T[(T.split == 'val') & (T.L == 50)]
    for name, sfx in methods:
        key = name + sfx
        zc, cc = f'z_{key}', f'c_{key}'
        if zc not in T.columns:
            continue
        v = val[[zc, cc, 'ncand']].dropna()
        if len(v) < 10:
            continue
        th = fit_theta(v[zc].to_numpy(), v['ncand'].to_numpy(float), v[cc].to_numpy(float))
        cells, err_fit, err_ind = [], [], []
        for track, sp in [('A', 'test'), ('B', 'ood')]:
            for L in LS:
                d = T[(T.split == sp) & (T.L == L)]
                for wk, ncol, ccol in [('full', 'ncand', cc), ('w101', 'n50', f'w50_{key}'), ('w41', 'n20', f'w20_{key}')]:
                    if ccol not in d.columns:
                        continue
                    g = d[[zc, ncol, ccol]].dropna()
                    if len(g) < 10:
                        continue
                    obs = pct(g[ccol].mean())
                    pf = pct(ev_pred(g[zc].to_numpy(), g[ncol].to_numpy(float), th).mean())
                    pi = pct(ev_pred(g[zc].to_numpy(), g[ncol].to_numpy(float), 1.0).mean())
                    cells.append(dict(track=track, L=L, window=wk, n=len(g), observed=obs, predicted=pf, theta1=pi))
                    err_fit.append(abs(pf - obs))
                    err_ind.append(abs(pi - obs))
        t50 = T[(T.split == 'test') & (T.L == 50)][[zc, cc, 'ncand'] + ([f'conf_{key}'] if key in ('MAIN#0', 'SIAM#0') else [])].dropna()
        p = ev_pred(t50[zc].to_numpy(), t50['ncand'].to_numpy(float), th)
        row = dict(theta=round(float(th), 4), cells=cells, mae_fit=round(float(np.mean(err_fit)), 2) if err_fit else None,
                   mae_theta1=round(float(np.mean(err_ind)), 2) if err_ind else None,
                   share_within_2pts=round(float(np.mean(np.array(err_fit) <= 2.0)), 3) if err_fit else None,
                   ece_ev=round(float(ece(p, t50[cc].to_numpy(float))), 4))
        if key in ('MAIN#0', 'SIAM#0'):
            row['ece_softmax'] = round(float(ece(t50[f'conf_{key}'].to_numpy(float), t50[cc].to_numpy(float))), 4)
        out[key] = row
        say(f'  {key:14s} theta {row["theta"]:.3f}  mean |pred - obs| {row["mae_fit"]} pts (theta=1: {row["mae_theta1"]}) '
            f'within 2 pts {row["share_within_2pts"]}  ECE {row["ece_ev"]}'
            + (f' (softmax ECE {row["ece_softmax"]})' if 'ece_softmax' in row else ''))
        say('      ' + '; '.join(f'{c["track"]}{c["L"]}{c["window"]} {c["observed"]:.1f}/{c["predicted"]:.1f}' for c in cells))
    S['theory'] = out


def main():
    T, X, jobs, extra = load_all()
    if 'c_R1max_FUSE' in T.columns:
        T = T[T['c_R1max_FUSE'].notna()].copy()          # queries that were evaluated
    T = add_family_means(T, ['GBM', 'SIAM', 'MAIN'] + ['S_' + v for v in dfs.SHORT])
    v50 = T[(T.split == 'val') & (T.L == 50)]
    ap = max(AP_NAMES, key=lambda c: v50[f'c_{c}'].mean()) if f'c_{AP_NAMES[0]}' in v50.columns and len(v50) else AP_NAMES[3]
    t50 = T[(T.split == 'test') & (T.L == 50)]
    b16 = best_of(t50, 'c') or 'R1max_FUSE'
    S['choices'] = dict(ap=ap, ap_val_acc={c: pct(v50[f'c_{c}'].mean()) for c in AP_NAMES if f'c_{c}' in v50.columns},
                        best16_A_L50=b16)
    say(f'AP lambda chosen on validation: {ap}; best classical on Track A test at 50 rings: {b16}')
    for fn in [lambda: sec_main(T, ap), lambda: sec_tests(T, ap), lambda: sec_ablation(T),
               lambda: sec_robust(T, X, extra, ap, b16), lambda: sec_leak(T, ap), lambda: sec_cover(T, ap, b16),
               lambda: sec_continent(T, ap), lambda: sec_fail(T, b16), lambda: sec_efficiency(jobs),
               lambda: sec_theory(T, ap)]:
        try:
            fn()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            say('SECTION FAILED')
    json.dump(S, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
    T.to_csv(os.path.join(OUT, 'all_queries.csv.gz'), index=False)
    with open(os.path.join(OUT, 'report.txt'), 'w') as f:
        f.write('\n'.join(LINES) + '\n')
    say('\nANALYSIS DONE')
