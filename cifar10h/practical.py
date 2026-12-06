"""CIFAR-10H: a radius a practitioner could choose, by held-out votes (exploratory, 2026-12-06).

The cross-fitted comparison of tail_main.py chooses the radius by excess risk against the truth, an
oracle at the dataset level.  Here each image's N training votes are split into two folds (seeded);
every method is fit on one fold and scored by its log-loss on the other, both ways.  The held-out
log-loss is summed over the images of a group, and one radius (or weight) per group and N is chosen
by it, as a practitioner tuning a single setting for a dataset would.  The chosen value is then
applied to the full sample of each image and scored by the excess risk against the truth.

Arms: the three members (radius grid), uniform shrinkage (weight grid), add-one-half and
Hausser-Strimmer (no tuning).  Truths: the vote shares (pre-registered) and the estimated tail
(0.9 pseudo-votes on unvoted classes, confusion shape).  Draws as in sensitivity.py.  Intervals:
90% over images, re-choosing the radius and the weight on every resample.

Run from the repository root:  python cifar10h/practical.py      (writes cifar10h/practical.json)
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

from lrd.checks.calibration import hausser_strimmer
from lrd.prob import kl

sys.path.insert(0, 'cifar10h')
from run import MEMBERS, N_CLASSES, NS, DRAWS, robust  # noqa: E402

GRID = np.geomspace(1e-6, 1.0, 37)
BETAS = np.geomspace(1e-6, 1.0, 37)
NAMES = ['r=1', 'r=2', 'r=inf']
B = 1000


def heldout(x, c):
    return float(-(c * np.log(np.maximum(x, 1e-300))).sum())


def image(args):
    p, counts, seed = args
    rng = np.random.default_rng(seed)
    u = np.ones(N_CLASSES) / N_CLASSES
    S = len(NS)
    out = dict(cv_mem=np.zeros((3, S, len(GRID))), cv_shr=np.zeros((S, len(BETAS))),
               ex_mem=np.zeros((3, S, len(GRID))), ex_shr=np.zeros((S, len(BETAS))),
               kt=np.zeros(S), hs=np.zeros(S), hs_finite=np.zeros(S))
    for i, N in enumerate(NS):
        for d in range(DRAWS):
            c = counts[i, d]; ph = c / N
            votes = rng.permutation(np.repeat(np.arange(N_CLASSES), c))
            folds = [np.bincount(votes[: N // 2], minlength=N_CLASSES), np.bincount(votes[N // 2:], minlength=N_CLASSES)]
            for a, b in ((0, 1), (1, 0)):
                tr, te = folds[a], folds[b]; pt = tr / tr.sum()
                out['cv_shr'][i] += [heldout((1 - be) * pt + be * u, te) for be in BETAS]
                for k, r in enumerate(MEMBERS):
                    out['cv_mem'][k, i] += [heldout(robust(pt, float(e), r), te) for e in GRID]
            out['ex_shr'][i] += np.array([kl(p, (1 - be) * ph + be * u) for be in BETAS]) / DRAWS
            for k, r in enumerate(MEMBERS):
                out['ex_mem'][k, i] += np.array([kl(p, robust(ph, float(e), r)) for e in GRID]) / DRAWS
            out['kt'][i] += kl(p, (c + 0.5) / (N + N_CLASSES / 2)) / DRAWS
            h = kl(p, hausser_strimmer(c))
            if np.isfinite(h):
                out['hs'][i] += h; out['hs_finite'][i] += 1
    return out


def chosen(R, idx):
    """Excess risk (mean over images) of each arm at the value chosen by the summed held-out log-loss."""
    jm = R['cv_mem'][idx].sum(0).argmin(-1)                                  # (member, N)
    js = R['cv_shr'][idx].sum(0).argmin(-1)                                  # (N,)
    mem = np.take_along_axis(R['ex_mem'][idx], jm[None, :, :, None], -1)[..., 0].mean(0)   # (member, N)
    shr = np.take_along_axis(R['ex_shr'][idx], js[None, :, None], -1)[..., 0].mean(0)      # (N,)
    kt = R['kt'][idx].mean(0)
    hs = R['hs'][idx].sum(0) / np.maximum(R['hs_finite'][idx].sum(0), 1)
    return mem, shr, kt, hs, GRID[jm], BETAS[js]


def analyse(R, rng):
    n = len(R['kt']); all_ = np.arange(n)
    mem, shr, kt, hs, eps, beta = chosen(R, all_)
    keys = {f'{nm} / {base}': None for nm in NAMES for base in ('shrink', 'kt', 'hs')}
    keys['shrink / kt'] = None
    def table(mem, shr, kt, hs):
        t = {}
        for k, nm in enumerate(NAMES):
            t[f'{nm} / shrink'] = mem[k] / shr; t[f'{nm} / kt'] = mem[k] / kt; t[f'{nm} / hs'] = mem[k] / hs
        t['shrink / kt'] = shr / kt; t['shrink / hs'] = shr / hs
        return t
    base = table(mem, shr, kt, hs)
    bs = {key: [] for key in base}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        tb = table(*chosen(R, idx)[:4])
        for key in tb:
            bs[key].append(tb[key])
    out = {key: dict(ratio=base[key].tolist(), ci90=np.quantile(bs[key], [.05, .95], axis=0).T.tolist()) for key in base}
    out['chosen_eps'] = {nm: eps[k].tolist() for k, nm in enumerate(NAMES)}
    out['chosen_beta'] = beta.tolist()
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
    truths = {'votes': P0, 'conftail=0.9': (C + 0.9 * w) / (C.sum(1, keepdims=True) + 0.9 * (tot > 0))}
    summary = dict(NS=NS, grid=[1e-6, 1.0, 37], folds=2)
    for name, P in truths.items():
        g = np.random.default_rng(2026)
        counts = np.empty((len(imgs), len(NS), DRAWS, N_CLASSES), int)
        for j, im in enumerate(imgs):
            for i, N in enumerate(NS):
                for d in range(DRAWS):
                    counts[j, i, d] = g.multinomial(N, P[im])
        seeds = np.random.SeedSequence(2028).spawn(len(imgs))
        t = time.time()
        with Pool(8) as pool:
            res = pool.map(image, [(P[im], counts[j], seeds[j]) for j, im in enumerate(imgs)], chunksize=8)
        R = {k: np.stack([r[k] for r in res]) for k in res[0]}
        rng = np.random.default_rng(12)
        summary[name] = dict(minutes=(time.time() - t) / 60,
                             D=analyse({k: v[stratum == 'D'] for k, v in R.items()}, rng),
                             U=analyse({k: v[stratum == 'U'] for k, v in R.items()}, rng))
        print(f'{name}: {summary[name]["minutes"]:.1f} min', flush=True)
        json.dump(summary, open('cifar10h/practical.json', 'w'), indent=1)
    print('saved cifar10h/practical.json')
