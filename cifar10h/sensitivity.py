"""CIFAR-10H sensitivity analysis (exploratory, not pre-registered; RESULTS.md, Deviations 2026-12-03).

Two changes to the main run, both asked for by an external review:
  * the radius and shrinkage grids extend down to 1e-7 (the main run stopped at 1e-4, where the best
    radius was censored at N = 256), and
  * besides the vote shares, two lightly smoothed truths, (c + a) / (votes + 10 a) with a = 0.1 and
    0.5 pseudo-votes per class, which have no zero classes and so meet the theorem's assumption, and
    a third ('conf') that adds five pseudo-votes spread like the average vote profile of all images
    with the same top class, so that the tail follows how annotators actually confuse classes instead
    of being flat.  'conftail=m' (added 2026-12-05) puts m pseudo-votes on the unvoted classes only,
    in the confusion shape, with m near the tail mass that best predicts held-out votes
    (lrd.cifar_tail), since the 'conf' truth's tail turned out to be far lighter than that.

The images (strata D and U) are those of the main run.  For each truth the training draws come from
default_rng(2026), iterated image -> N -> draw as in run.py, so the vote-share truth reuses the
pre-registered draws exactly.  The bootstrap radius (P4) is not recomputed.

Run from the repository root:  python cifar10h/sensitivity.py      (writes cifar10h/sensitivity.json)
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

from lrd.checks.calibration import _refined_log_argmin, hausser_strimmer
from lrd.prob import kl

sys.path.insert(0, 'cifar10h')
from run import MEMBERS, N_CLASSES, NS, DRAWS, MC, mean_norm, robust  # noqa: E402

GRID = np.geomspace(1e-7, 1.0, 43)              # six points per decade, as in the main run
BETAS = np.geomspace(1e-7, 1.0, 43)
TRUTHS = {'votes': 0.0, 'a=0.1': 0.1, 'a=0.5': 0.5, 'conf': 'conf',
          'conftail=0.9': ('conftail', 0.9), 'conftail=1.8': ('conftail', 1.8)}
NAMES = ['r=1', 'r=2', 'r=inf']
SLOPE_NS = [16, 32, 64, 128, 256]


def image(args):
    p, counts, seed = args
    rng = np.random.default_rng(seed)
    u = np.ones(N_CLASSES) / N_CLASSES
    S = len(NS)
    out = dict(mem=np.empty((3, S, DRAWS, len(GRID))), shr=np.empty((S, DRAWS, len(BETAS))),
               kt=np.empty((S, DRAWS)), hs=np.empty((S, DRAWS)),
               cert=np.empty((3, S)), at_cert=np.empty((3, S, DRAWS)))
    for k, r in enumerate(MEMBERS):
        for i, N in enumerate(NS):
            out['cert'][k, i] = mean_norm(rng, p, N, r, MC)
    for i, N in enumerate(NS):
        for d in range(DRAWS):
            c = counts[i, d]; ph = c / N
            out['kt'][i, d] = kl(p, (c + 0.5) / (N + N_CLASSES / 2))
            out['hs'][i, d] = kl(p, hausser_strimmer(c))
            out['shr'][i, d] = [kl(p, (1 - b) * ph + b * u) for b in BETAS]
            for k, r in enumerate(MEMBERS):
                out['mem'][k, i, d] = [kl(p, robust(ph, float(e), r)) for e in GRID]
                out['at_cert'][k, i, d] = kl(p, robust(ph, out['cert'][k, i], r))
    return out


def best(curve, x):
    """(argmin, value, censored) of a mean risk curve on a log grid, refined by a parabola."""
    i = int(np.argmin(curve))
    if i in (0, len(curve) - 1):
        return float(x[i]), float(curve[i]), True
    la = _refined_log_argmin(np.log(x), curve)
    val = min(float(curve[i]), float(np.polyval(np.polyfit(np.log(x)[i - 1:i + 2], curve[i - 1:i + 2], 2), la)))
    return float(np.exp(la)), val, False


def slope(ns, y):
    return float(np.polyfit(np.log(ns), np.log(y), 1)[0])


def analyse(R, mask):
    out = {}
    for k, nm in enumerate(NAMES):
        curves = R['mem'][mask][:, k].mean(2)            # (img, N, grid)
        eps, val, cens = map(list, zip(*[best(curves[:, i].mean(0), GRID) for i in range(len(NS))]))
        cert = R['cert'][mask][:, k].mean(0)
        r_cert = R['at_cert'][mask][:, k].mean((0, 2))
        si = [NS.index(n) for n in SLOPE_NS]
        out[nm] = dict(eps_star=eps, risk_star=val, censored=cens, cert=cert.tolist(),
                       excess_at_cert=(r_cert / np.array(val) - 1).tolist(),
                       slope_16_256=slope(SLOPE_NS, np.array(eps)[si]),
                       slope_16_128=slope(SLOPE_NS[:-1], np.array(eps)[si[:-1]]),
                       slope_cert=slope(SLOPE_NS, cert[si]))
    sc = R['shr'][mask].mean(2)
    b, v, c = map(list, zip(*[best(sc[:, i].mean(0), BETAS) for i in range(len(NS))]))
    out['shrink'] = dict(beta_star=b, risk_star=v, censored=c)
    for nm in NAMES:
        out[nm]['ratio_to_shrink'] = [a / s for a, s in zip(out[nm]['risk_star'], v)]
    for nm in ('kt', 'hs'):
        x = R[nm][mask]
        out[nm] = dict(risk=[float(np.mean(x[:, i][np.isfinite(x[:, i])])) for i in range(len(NS))])
    return out


if __name__ == '__main__':
    C = np.load('data/cifar10h-counts.npy')
    P0 = C / C.sum(1, keepdims=True)
    top = P0.max(1)
    D = np.flatnonzero(top < 0.9)
    U = np.sort(np.random.default_rng(0).choice(np.flatnonzero(top >= 0.9), 500, replace=False))
    imgs = np.concatenate([D, U])
    stratum = np.array(['D'] * len(D) + ['U'] * len(U))

    summary = dict(GRID=[float(GRID[0]), float(GRID[-1]), len(GRID)], NS=NS, n_D=len(D), n_U=len(U))
    prof = np.array([P0[np.argmax(P0, 1) == k].mean(0) for k in range(N_CLASSES)])   # (top class, class)
    only = [a for a in sys.argv[1:]] or list(TRUTHS)
    try:
        summary = {**json.load(open('cifar10h/sensitivity.json')), **summary}
    except FileNotFoundError:
        pass
    for name in only:
        a = TRUTHS[name]
        if a == 'conf':
            P = (C + 5.0 * prof[np.argmax(C, 1)]) / (C.sum(1, keepdims=True) + 5.0)
        elif isinstance(a, tuple):                   # m pseudo-votes on the unvoted classes only,
            w = np.where(C == 0, prof[np.argmax(C, 1)], 0.0)        # spread in the confusion shape
            tot = w.sum(1, keepdims=True)
            w = np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)
            P = (C + a[1] * w) / (C.sum(1, keepdims=True) + a[1] * (tot > 0))
        else:
            P = (C + a) / (C.sum(1, keepdims=True) + N_CLASSES * a)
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
        summary[name] = dict(min_p_D=float(P[D].min()), minutes=(time.time() - t) / 60,
                             D=analyse(R, stratum == 'D'), U=analyse(R, stratum == 'U'))
        print(f'{name}: {summary[name]["minutes"]:.1f} min', flush=True)
        json.dump(summary, open('cifar10h/sensitivity.json', 'w'), indent=1)
    print('saved cifar10h/sensitivity.json')
