"""CIFAR-10H under the tail that best predicts held-out votes (exploratory, 2026-12-05).

The truth adds m pseudo-votes to the classes without votes, spread in the confusion shape (the mean
vote profile of images with the same top answer); m = 0.9 is the mass tuned by lrd.cifar_tail on
held-out votes without looking at DRO versus shrinkage, and m = 1.8 is an upper scenario (the same tail
share at twice the votes).  Same images, N, draws and grid as cifar10h/sensitivity.py; in addition the
per-image results are kept, so that:
  * the ratio of each member at its risk-optimal radius to oracle shrinkage gets a 90% interval by
    resampling images (the radius and the weight are re-chosen on every resample);
  * the practical comparison can be redone: each member at the bootstrap coverage radius (as P4) and
    at a radius cross-fitted across images (chosen on one half of the images, scored on the other,
    50 random halvings), against add-one-half, Hausser-Strimmer, and shrinkage cross-fitted the same way.
Also reported: the Good-Turing estimate of each image's unseen mass against the truth's tail share.

Run from the repository root:  python cifar10h/tail_main.py    (writes cifar10h/tail_main.json and the
per-image arrays cifar10h/tail_main_m*.npz, which are not committed)
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

from lrd.checks.calibration import hausser_strimmer
from lrd.prob import kl

sys.path.insert(0, 'cifar10h')
from run import MEMBERS, N_CLASSES, NS, DRAWS, MC, mean_norm, robust  # noqa: E402
from sensitivity import GRID, BETAS  # noqa: E402

BOOT = 200
MASSES = [0.9, 1.8]
NAMES = ['r=1', 'r=2', 'r=inf']
B = 1000


def image(args):
    p, counts, seed = args
    rng = np.random.default_rng(seed)
    u = np.ones(N_CLASSES) / N_CLASSES
    S = len(NS)
    out = dict(mem=np.empty((3, S, DRAWS, len(GRID))), shr=np.empty((S, DRAWS, len(BETAS))),
               kt=np.empty((S, DRAWS)), hs=np.empty((S, DRAWS)), at_boot=np.empty((3, S, DRAWS)))
    for i, N in enumerate(NS):
        for d in range(DRAWS):
            c = counts[i, d]; ph = c / N
            out['kt'][i, d] = kl(p, (c + 0.5) / (N + N_CLASSES / 2))
            out['hs'][i, d] = kl(p, hausser_strimmer(c))
            out['shr'][i, d] = [kl(p, (1 - b) * ph + b * u) for b in BETAS]
            for k, r in enumerate(MEMBERS):
                out['mem'][k, i, d] = [kl(p, robust(ph, float(e), r)) for e in GRID]
                out['at_boot'][k, i, d] = kl(p, robust(ph, mean_norm(rng, ph, N, r, BOOT), r))
    return out


def ratios(mem, shr):
    """Per N: member at its group-optimal grid radius over shrinkage at its group-optimal weight."""
    m = mem.mean((0, 3)).min(-1)                     # (member, N): min over grid of the mean curve
    s = shr.mean((0, 2)).min(-1)                     # (N,)
    return m / s[None, :]


def analyse(R, rng):
    mem = R['mem']                                   # (img, member, N, draw, grid)
    shr = R['shr']                                   # (img, N, draw, beta)
    n = len(shr)
    base = ratios(mem, shr)
    bs = np.empty((B,) + base.shape)
    for b in range(B):
        idx = rng.integers(0, n, n)
        bs[b] = ratios(mem[idx], shr[idx])
    best_bs = bs.min(1)                              # best member chosen after the fact, per resample
    out = {nm: dict(ratio=base[k].tolist(), ci90=np.quantile(bs[:, k], [.05, .95], axis=0).T.tolist())
           for k, nm in enumerate(NAMES)}
    out['best_member'] = dict(ratio=base.min(0).tolist(), ci90=np.quantile(best_bs, [.05, .95], axis=0).T.tolist())
    # practical: bootstrap coverage radius (paired with KT / HS), and cross-fitted radius
    prac = {}
    for k, nm in enumerate(NAMES):
        for base_nm in ('kt', 'hs'):
            d = R['at_boot'][:, k].mean(2) - R[base_nm].mean(2)            # (img, N)
            rows = []
            for i in range(len(NS)):
                di = d[:, i][np.isfinite(d[:, i])]
                bm = [rng.choice(di, len(di)).mean() for _ in range(B)]
                rows.append(dict(N=NS[i], mean_diff=float(di.mean()), ci90=np.quantile(bm, [.05, .95]).tolist()))
            prac[f'{nm} at bootstrap radius - {base_nm}'] = rows
    mean_mem = mem.mean(3)                           # (img, member, N, grid)
    mean_shr = shr.mean(2)                           # (img, N, beta)
    kt, hs = R['kt'].mean(2), R['hs'].mean(2)
    cf = {f'{nm} - {x}': [] for nm in NAMES for x in ('shrink', 'kt', 'hs')}
    for _ in range(50):
        perm = rng.permutation(n); a, b = perm[: n // 2], perm[n // 2:]
        for k, nm in enumerate(NAMES):
            j = mean_mem[a, k].mean(0).argmin(-1)                          # (N,) radius chosen on half a
            mb = np.take_along_axis(mean_mem[b, k], j[None, :, None], -1)[..., 0].mean(0)
            js = mean_shr[a].mean(0).argmin(-1)
            sb = np.take_along_axis(mean_shr[b], js[None, :, None], -1)[..., 0].mean(0)
            hb = np.array([np.mean(hs[b, i][np.isfinite(hs[b, i])]) for i in range(len(NS))])
            cf[f'{nm} - shrink'].append((mb / sb).tolist())
            cf[f'{nm} - kt'].append((mb / kt[b].mean(0)).tolist())
            cf[f'{nm} - hs'].append((mb / hb).tolist())
    out['cross_fitted_ratio'] = {key: dict(mean=np.mean(v, 0).tolist(), q05_q95=np.quantile(v, [.05, .95], axis=0).T.tolist())
                                 for key, v in cf.items()}
    out['bootstrap_radius'] = prac
    return out


if __name__ == '__main__':
    C = np.load('data/cifar10h-counts.npy')
    P0 = C / C.sum(1, keepdims=True)
    top = P0.max(1)
    D = np.flatnonzero(top < 0.9)
    U = np.sort(np.random.default_rng(0).choice(np.flatnonzero(top >= 0.9), 500, replace=False))
    imgs = np.concatenate([D, U]); stratum = np.array(['D'] * len(D) + ['U'] * len(U))
    prof = np.array([P0[np.argmax(P0, 1) == k].mean(0) for k in range(N_CLASSES)])
    w = np.where(C == 0, prof[np.argmax(C, 1)], 0.0); tot = w.sum(1, keepdims=True)
    w = np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)
    gt = (C == 1).sum(1) / C.sum(1)
    summary = dict(NS=NS, GRID=[float(GRID[0]), float(GRID[-1]), len(GRID)], n_D=len(D), n_U=len(U))
    for m in MASSES:
        P = (C + m * w) / (C.sum(1, keepdims=True) + m * (tot > 0))
        share = (m * (tot[:, 0] > 0)) / (C.sum(1) + m * (tot[:, 0] > 0))
        g = np.random.default_rng(2026)
        counts = np.empty((len(imgs), len(NS), DRAWS, N_CLASSES), int)
        for j, im in enumerate(imgs):
            for i, N in enumerate(NS):
                for d in range(DRAWS):
                    counts[j, i, d] = g.multinomial(N, P[im])
        seeds = np.random.SeedSequence(2027).spawn(len(imgs))
        t = time.time()
        with Pool(8) as pool:
            res = pool.map(image, [(P[im], counts[j], seeds[j]) for j, im in enumerate(imgs)], chunksize=8)
        R = {k: np.stack([r[k] for r in res]) for k in res[0]}
        np.savez_compressed(f'cifar10h/tail_main_m{m}.npz', stratum=stratum, **R)
        rng = np.random.default_rng(11)
        summary[f'm={m}'] = dict(minutes=(time.time() - t) / 60,
                                 tail_share=dict(D=float(share[D].mean()), U=float(share[U].mean())),
                                 good_turing=dict(D=float(gt[D].mean()), U=float(gt[U].mean())),
                                 D=analyse({k: v[stratum == 'D'] for k, v in R.items()}, rng),
                                 U=analyse({k: v[stratum == 'U'] for k, v in R.items()}, rng))
        print(f'm={m}: {summary[f"m={m}"]["minutes"]:.1f} min', flush=True)
        json.dump(summary, open('cifar10h/tail_main.json', 'w'), indent=1)
    print('saved cifar10h/tail_main.json')
