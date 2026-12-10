#!/usr/bin/env python3
"""Pre-registered kill test: learned tree-ring dating vs classical crossdating
(results/dendro_killtest/preregistration.md).

Modes: prep | baselines | train | analyse   (the raw files come from `dhc.py download`)
"""
import hashlib
import json
import math
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dhc  # noqa: E402

OUT = os.environ.get('DKT_OUT', '/kaggle/working/dkt')
STORE = os.path.join(OUT, 'store.pkl')
SEED = 20261209
BLOCK_DEG = float(os.environ.get('DKT_BLOCK_DEG', '5'))
SPLIT_P = (0.6, 0.2, 0.2)
LS = [50, 30, 80, 100]
NQ = {50: 3, 30: 2, 80: 2, 100: 2}
EDGE, MINFRAC, BASIC, METHODS = dhc.EDGE, dhc.MINFRAC, dhc.BASIC, dhc.METHODS
LAMBDAS = [10.0, 25.0, 50.0, 100.0, 200.0, 1e9]
CLASSIC = [f'{c}_{m}' for c in ['R1max', 'R2mean', 'R2s', 'R3master'] for m in METHODS]
STEPS = int(os.environ.get('DKT_STEPS', '3000'))
EPOCHS = int(os.environ.get('DKT_EPOCHS', '4'))
BATCH = 16
SEEDS = [int(s) for s in os.environ.get('DKT_SEEDS', '0,1,2').split(',')]
ALL_SEEDS = [int(s) for s in os.environ.get('DKT_ALL_SEEDS', '0,1,2').split(',')]
L_TRAIN = ([30, 40, 50, 60, 80, 100], [0.15, 0.15, 0.40, 0.10, 0.10, 0.10])
SCALE = np.array([1.0, 0.01, 1.0], np.float32)          # TH is 100 x log ratio
WORKERS = dhc.WORKERS
NMETA = 4
C_EMB, HID = 8, 32
D = None


def ap_name(lam):
    return 'AP' + ('inf' if lam > 1e8 else str(int(lam)))


AP_NAMES = [ap_name(x) for x in LAMBDAS]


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


def window_of(q):
    x = D['sites'][q['site']]['series'][q['ser']]
    return x['w'][q['a'] - x['start']:q['a'] - x['start'] + q['L']].astype(np.float64)


# ----------------------------------------------------------------------------------------------- prep
def prep():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(dhc.RAW) if f.endswith('-rwl-noaa.txt'))
    with Pool(WORKERS) as pool:
        parsed = pool.map(dhc.parse_file, files, chunksize=16)
    sites = [p for p, st in parsed if st == 'ok' and np.isfinite(p['lat']) and np.isfinite(p['lon'])]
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
    dhc.SITES = sites
    with Pool(WORKERS) as pool:
        ser_t = pool.map(dhc.transform_site, range(len(sites)), chunksize=16)
    chron = [dhc.chron_of(x) for x in ser_t]
    del ser_t
    N = len(sites)
    print(f'{len(files)} files, {N} sites, {sum(len(s["series"]) for s in sites)} series, '
          f'{dup} duplicates removed ({time.time() - t0:.0f}s)', flush=True)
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
    neigh = []
    for i in range(N):
        idx = np.flatnonzero((genus == genus[i]) & (grp != grp[i]) & (Dm[i] <= dhc.RADIUS_KM) & has_ch)
        idx = idx[np.argsort(Dm[i, idx])][:dhc.NREF]
        neigh.append([(int(j), float(Dm[i, j])) for j in idx])
    blk = [(int(math.floor(lat[i] / BLOCK_DEG)), int(math.floor(lon[i] / BLOCK_DEG))) for i in range(N)]
    ub = sorted(set(blk))
    u = np.random.default_rng(SEED).random(len(ub))
    bsplit = {b: ('train' if v < SPLIT_P[0] else 'val' if v < SPLIT_P[0] + SPLIT_P[1] else 'test')
              for b, v in zip(ub, u)}
    split = [bsplit[b] for b in blk]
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
                     dist=np.array([d for _, d in neigh[i]], np.float64))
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
                queries.append(dict(qid=len(queries), site=i, split=split[i], L=L, ser=int(k), a=a,
                                    has_zero=int((w == 0).any()), genus=s['genus'], region=s['region'],
                                    d_near=neigh[i][0][1], n_refs=len(neigh[i])))
    store = dict(sites=[dict(code=s['code'], region=s['region'], genus=s['genus'], lat=s['lat'], lon=s['lon'],
                             series=[dict(start=x['start'], tree=x['tree'], w=x['w'].astype(np.float32))
                                     for x in s['series']]) for s in sites],
                 split=split, mg=mg, queries=queries)
    with open(STORE, 'wb') as f:
        pickle.dump(store, f, protocol=4)
    cnt = {sp: dict(sites=sum(1 for i in mg if split[i] == sp),
                    blocks=sum(1 for b in ub if bsplit[b] == sp)) for sp in ['train', 'val', 'test']}
    qc = pd.DataFrame(queries).groupby(['split', 'L']).size().to_dict() if queries else {}
    info = dict(sites=N, eligible=len(mg), duplicates=dup, splits=cnt,
                queries={f'{k[0]}_L{k[1]}': int(v) for k, v in qc.items()},
                store_mb=round(os.path.getsize(STORE) / 1e6, 1), seconds=round(time.time() - t0))
    json.dump(info, open(os.path.join(OUT, 'prep.json'), 'w'), indent=1)
    print(json.dumps(info), flush=True)


# ----------------------------------------------------------------------------------------------- classical
def classical_scores(i, w, L):
    M = D['mg'][i]
    qx = {m: dhc.TRANS[m](w) for m in BASIC}
    grid = M['grid']
    K = grid.shape[0] - 1
    per = []
    for k in range(K + 1):
        ch = dict(y0=0, **{m: grid[k, mi].astype(np.float64) for mi, m in enumerate(BASIC)})
        per.append(dhc.score_ref(ch, qx, L)[1])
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
    return out


def eval_classic(q):
    M = D['mg'][q['site']]
    L = q['L']
    cand = cover_windows(M['cov'], L)
    e_true = q['a'] - M['y0']
    row = dict(qid=q['qid'])
    for name, v in classical_scores(q['site'], window_of(q), L).items():
        v = np.where(cand, v, -np.inf)
        top = int(np.argmax(v))
        row[name] = int(bool(np.isfinite(v[top])) and top == e_true)
        fin = v[np.isfinite(v)]
        if len(fin) >= 2:
            p2 = np.partition(fin, len(fin) - 2)[-2:]
            row['m_' + name] = float(p2[1] - p2[0])
        else:
            row['m_' + name] = 0.0
    row['n_cand'] = int(cand.sum())
    return row


def baselines():
    t0 = time.time()
    load()
    qs = D['queries']
    rows = []
    with Pool(WORKERS) as pool:
        for k, r in enumerate(pool.imap_unordered(eval_classic, qs, chunksize=8)):
            rows.append(r)
            if (k + 1) % 2000 == 0:
                print(f'  classical: {k + 1}/{len(qs)} queries ({time.time() - t0:.0f}s)', flush=True)
    pd.DataFrame(rows).sort_values('qid').to_csv(os.path.join(OUT, 'baselines.csv'), index=False)
    print(f'baselines done: {len(rows)} queries ({time.time() - t0:.0f}s)', flush=True)


# ----------------------------------------------------------------------------------------------- model
def make_model():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    C = C_EMB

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

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Conv1d(6, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, C, 3, padding=1))

        def forward(self, x):
            return self.net(x)

    class DendroMatch(nn.Module):
        def __init__(self):
            super().__init__()
            self.encq, self.encr = Enc(), Enc()
            self.mlp = nn.Sequential(nn.Linear(4 + C + 1 + NMETA, HID), nn.GELU(), nn.Linear(HID, 1))
            self.wref = nn.Sequential(nn.Linear(NMETA + 3, 16), nn.GELU(), nn.Linear(16, 1))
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
            mq = Qm.amax(1, keepdim=True)
            mr = Rm.amax(2)
            hq = self.encq(torch.cat([Q, Qm], 1)) * mq
            hr = self.encr(torch.cat([R, Rm], 2).reshape(B * K, 6, G)).view(B, K, C, G) * mr[:, :, None]
            rl, nl = mcorr(hr.reshape(-1, G), mr[:, :, None].expand(B, K, C, G).reshape(-1, G),
                           hq.unsqueeze(1).expand(B, K, C, L).reshape(-1, L),
                           mq.unsqueeze(1).expand(B, K, C, L).reshape(-1, L))
            zl = (rl * torch.sqrt(nl.clamp_min(0))).view(B, K, C, E)
            frac = n[:, :, 0] / L
            feats = torch.cat([0.2 * t, 0.2 * z.unsqueeze(2), 0.2 * zl, frac.unsqueeze(2),
                               meta[:, :, :, None].expand(B, K, NMETA, E)], 2)
            e = self.mlp(feats.permute(0, 1, 3, 2)).squeeze(-1)
            e = torch.where(valid, e, torch.zeros_like(e))
            fuse = (t[:, :, 0] + t[:, :, 1] + z) / math.sqrt(3.0)
            vf = valid.float()
            cnt = vf.sum(2).clamp_min(1)
            fmax = torch.where(valid, fuse, torch.full_like(fuse, -10.0)).amax(2)
            fmean = (fuse * vf).sum(2) / cnt
            fstd = torch.sqrt((((fuse - fmean[:, :, None]) ** 2) * vf).sum(2) / cnt + 1e-6)
            a = F.softplus(self.wref(torch.cat([meta, 0.2 * torch.stack([fmax, fmean, fstd], 2)], 2))).squeeze(-1)
            a = a * kval
            S = (a[:, :, None] * e).sum(1) + F.softplus(self.g) * torch.where(valid, e, torch.full_like(e, -1e4)).amax(1)
            return torch.where(valid.any(1), S, torch.full_like(S, -1e4))

    return DendroMatch()


def build_batch(items, L, dev):
    import torch
    B = len(items)
    Kp = max(D['mg'][i]['grid'].shape[0] for i, _, _ in items)
    Gm = max(D['mg'][i]['grid'].shape[2] for i, _, _ in items)
    R = np.zeros((B, Kp, 3, Gm), np.float32)
    Rm = np.zeros((B, Kp, 3, Gm), np.float32)
    meta = np.zeros((B, Kp, NMETA), np.float32)
    kval = np.zeros((B, Kp), bool)
    cand = np.zeros((B, Gm - L + 1), bool)
    tgt = np.zeros(B, np.int64)
    Q = np.zeros((B, 3, L), np.float32)
    Qm = np.zeros((B, 3, L), np.float32)
    for b, (i, w, e_true) in enumerate(items):
        M = D['mg'][i]
        g = M['grid']
        K, _, G = g.shape
        fin = np.isfinite(g)
        R[b, :K, :, :G] = np.where(fin, g, 0.0) * SCALE[None, :, None]
        Rm[b, :K, :, :G] = fin
        meta[b, :K] = M['meta']
        kval[b, :K] = True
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


def sample_item(i, L, rng):
    s, M = D['sites'][i], D['mg'][i]
    for _ in range(20):
        x = s['series'][int(rng.integers(len(s['series'])))]
        n = len(x['w'])
        if n < L + 2 * EDGE:
            continue
        a = int(rng.integers(x['start'] + EDGE, x['start'] + n - L - EDGE + 1))
        if not dhc.window_ok(M['y0'], M['cov'], a, L, EDGE):
            continue
        return i, x['w'][a - x['start']:a - x['start'] + L].astype(np.float64), a - M['y0']
    return None


def run_model(model, qs, dev):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for L in sorted({q['L'] for q in qs}):
            ql = sorted((q for q in qs if q['L'] == L), key=lambda q: D['mg'][q['site']]['grid'].shape[2])
            for j in range(0, len(ql), BATCH):
                chunk = ql[j:j + BATCH]
                items = [(q['site'], window_of(q), q['a'] - D['mg'][q['site']]['y0']) for q in chunk]
                Q, Qm, R, Rm, meta, kval, cand, tgt = build_batch(items, L, dev)
                S = model(Q, Qm, R, Rm, meta, kval, L).masked_fill(~cand, -1e9)
                p = torch.softmax(S, 1).max(1).values
                top = S.argmax(1)
                for q, tp, pm, tg in zip(chunk, top.tolist(), p.tolist(), tgt.tolist()):
                    out.append(dict(qid=q['qid'], correct=int(tp == tg), conf=float(pm)))
    return out


def train():
    import torch
    load()
    gpu = os.environ.get('DKT_GPU', '0')
    dev = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
    tr = [i for i in D['mg'] if D['split'][i] == 'train']
    val = [q for q in D['queries'] if q['split'] == 'val']
    test = [q for q in D['queries'] if q['split'] == 'test']
    val50 = [q for q in val if q['L'] == 50]
    print(f'device {dev}; train sites {len(tr)}; val queries {len(val)} (L50 {len(val50)}); test queries {len(test)}',
          flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng([SEED, seed, 7])
        model = make_model().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        total = STEPS * EPOCHS
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
        best, hist, t0 = (-1.0, None, -1), [], time.time()
        for ep in range(EPOCHS):
            model.train()
            run = 0.0
            for st in range(STEPS):
                L = int(rng.choice(L_TRAIN[0], p=L_TRAIN[1]))
                items = []
                while len(items) < BATCH:
                    it = sample_item(tr[int(rng.integers(len(tr)))], L, rng)
                    if it is not None:
                        items.append(it)
                Q, Qm, R, Rm, meta, kval, cand, tgt = build_batch(items, L, dev)
                S = model(Q, Qm, R, Rm, meta, kval, L).masked_fill(~cand, -1e9)
                loss = torch.nn.functional.cross_entropy(S, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                run += float(loss.item())
                if (st + 1) % 500 == 0:
                    print(f'  seed {seed} epoch {ep} step {st + 1}: loss {run / 500:.3f} ({time.time() - t0:.0f}s)',
                          flush=True)
                    run = 0.0
            acc = float(np.mean([r['correct'] for r in run_model(model, val50, dev)]))
            hist.append(dict(epoch=ep, val_acc50=round(acc, 4), seconds=round(time.time() - t0)))
            print(f'seed {seed} epoch {ep}: validation accuracy at 50 rings {acc:.4f}', flush=True)
            if acc > best[0]:
                best = (acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        model.load_state_dict(best[1])
        torch.save(best[1], os.path.join(OUT, f'model_s{seed}.pt'))
        pd.DataFrame(run_model(model, val, dev)).to_csv(os.path.join(OUT, f'model_val_s{seed}.csv'), index=False)
        pd.DataFrame(run_model(model, test, dev)).to_csv(os.path.join(OUT, f'model_test_s{seed}.csv'), index=False)
        json.dump(dict(seed=seed, best_epoch=best[2], best_val_acc50=best[0], history=hist),
                  open(os.path.join(OUT, f'train_s{seed}.json'), 'w'), indent=1)
        print(f'seed {seed} done: best epoch {best[2]}, validation {best[0]:.4f} ({time.time() - t0:.0f}s)', flush=True)


# ----------------------------------------------------------------------------------------------- analysis
def cover_at_precision(conf_val, ok_val, conf_test, ok_test, target=0.99):
    order = np.argsort(-conf_val)
    prec = np.cumsum(ok_val[order]) / np.arange(1, len(order) + 1)
    good = np.flatnonzero(prec >= target)
    if len(good) == 0:
        return dict(threshold=None, coverage=0.0, precision=None)
    thr = conf_val[order][good.max()]
    sel = conf_test >= thr
    return dict(threshold=float(thr), coverage=round(float(sel.mean()), 4),
                precision=round(float(ok_test[sel].mean()), 4) if sel.any() else None)


def analyse():
    load()
    qs = pd.DataFrame(D['queries'])
    df = qs.merge(pd.read_csv(os.path.join(OUT, 'baselines.csv')), on='qid')
    for s in ALL_SEEDS:
        m = pd.concat([pd.read_csv(os.path.join(OUT, f'model_{p}_s{s}.csv')) for p in ['val', 'test']])
        df = df.merge(m.rename(columns={'correct': f'M{s}', 'conf': f'conf{s}'}), on='qid')
    mcols = [f'M{s}' for s in ALL_SEEDS]
    df['MODEL'] = df[mcols].mean(1)
    val, test = df[df.split == 'val'], df[df.split == 'test']
    v50, t50 = val[val.L == 50], test[test.L == 50]
    ap = max(AP_NAMES, key=lambda c: v50[c].mean())
    best = max(CLASSIC, key=lambda c: t50[c].mean())
    bs = dhc.boot_acc(t50, ['MODEL', best, ap])
    d1, d2 = 100 * (t50.MODEL.mean() - t50[best].mean()), 100 * (t50.MODEL.mean() - t50[ap].mean())
    c1 = np.percentile(100 * (bs[:, 0] - bs[:, 1]), [2.5, 97.5])
    c2 = np.percentile(100 * (bs[:, 0] - bs[:, 2]), [2.5, 97.5])
    if d1 >= 5 and c1[0] > 0 and d2 >= 2 and c2[0] > 0:
        decision = 'PASS'
    elif d1 >= 5 and c1[0] > 0:
        decision = 'PARTIAL'
    else:
        decision = 'KILL'

    def ci(col):
        b = dhc.boot_acc(t50, [col])[:, 0]
        return [round(100 * float(t50[col].mean()), 2)] + [round(100 * float(x), 2) for x in np.percentile(b, [2.5, 97.5])]
    seeds = {s: round(100 * float(t50[f'M{s}'].mean()), 2) for s in ALL_SEEDS}
    by_L = {}
    for L in LS:
        t = test[test.L == L]
        by_L[L] = dict(queries=len(t), sites=int(t.site.nunique()), MODEL=round(100 * float(t.MODEL.mean()), 2),
                       AP=round(100 * float(t[ap].mean()), 2), best_classical=round(100 * float(t[best].mean()), 2),
                       classical={c: round(100 * float(t[c].mean()), 2) for c in CLASSIC},
                       median_candidates=float(t.n_cand.median()))
    cov99 = {}
    for name, cv, ct in [(best, 'm_' + best, 'm_' + best), (ap, 'm_' + ap, 'm_' + ap)]:
        cov99[name] = cover_at_precision(v50[cv].to_numpy(), v50[name].to_numpy(), t50[ct].to_numpy(),
                                         t50[name].to_numpy())
    per_seed = [cover_at_precision(v50[f'conf{s}'].to_numpy(), v50[f'M{s}'].to_numpy(), t50[f'conf{s}'].to_numpy(),
                                   t50[f'M{s}'].to_numpy()) for s in ALL_SEEDS]
    cov99['MODEL'] = dict(coverage=round(float(np.mean([p['coverage'] for p in per_seed])), 4),
                          precision=[p['precision'] for p in per_seed])
    t50 = t50.copy()
    t50['dbin'] = pd.cut(t50.d_near, [0, 10, 25, 50, 100, 200, 300]).astype(str)
    explore = {k: t50.groupby(k)[['MODEL', best, ap]].agg(['mean', 'size']).round(3).to_string()
               for k in ['dbin', 'genus', 'has_zero', 'region']}
    train_info = [json.load(open(os.path.join(OUT, f'train_s{s}.json'))) for s in ALL_SEEDS]
    summary = dict(primary=dict(L=50, test_queries=len(t50), test_sites=int(t50.site.nunique()),
                                model=ci('MODEL'), best_classical=best, best_classical_acc=ci(best),
                                ap=ap, ap_acc=ci(ap), diff_vs_classical=[round(d1, 2)] + [round(x, 2) for x in c1],
                                diff_vs_ap=[round(d2, 2)] + [round(x, 2) for x in c2], decision=decision),
                   seeds=seeds, seed_sd=round(float(np.std(list(seeds.values()), ddof=1)), 2) if len(seeds) > 1 else None,
                   val_acc50=dict(MODEL=round(100 * float(v50.MODEL.mean()), 2), AP=round(100 * float(v50[ap].mean()), 2),
                                  ap_by_lambda={c: round(100 * float(v50[c].mean()), 2) for c in AP_NAMES}),
                   training=[dict(seed=t['seed'], best_epoch=t['best_epoch'], history=t['history']) for t in train_info],
                   by_L=by_L, coverage_at_99_precision=cov99)
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    df.to_csv(os.path.join(OUT, 'all_queries.csv'), index=False)
    print(json.dumps(summary['primary'], indent=1))
    print('seeds', seeds, 'validation', summary['val_acc50'])
    print(json.dumps(by_L, indent=1)[:4000])
    print('coverage at 99% precision', json.dumps(cov99))
    for k, v in explore.items():
        print(v)
    print('DECISION:', decision, flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    {'prep': prep, 'baselines': baselines, 'train': train, 'analyse': analyse}[sys.argv[1]]()
