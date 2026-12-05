"""CIFAR-10H main run (PREREGISTRATION.md, section Design).  Writes cifar10h/results.npz.

Run from the repository root:  PYTHONPATH=. python cifar10h/run.py
All training draws come from one generator, default_rng(2026), iterated image -> N -> draw, and are
drawn up front so the parallel workers see exactly the pre-registered draws.  The Monte Carlo of
the exact confidence radius and the bootstrap of the practical one use per-image child seeds of
SeedSequence(2027) (the pre-registration did not fix their generators; logged under Deviations).
"""
import time
from multiprocessing import Pool

import numpy as np

from lrd.checks.calibration import hausser_strimmer
from lrd.checks.path import box_clip, ho_yeung
from lrd.core import dual
from lrd.prob import kl
from lrd.solver import solve

NS = [8, 16, 32, 64, 128, 256]
DRAWS = 4
GRID = np.geomspace(1e-4, 1.0, 25)
BETAS = np.concatenate([[0.0], np.geomspace(1e-4, 1.0, 25)])
MEMBERS = [1, 2, np.inf]
MC, BOOT = 2000, 200
N_CLASSES = 10


def robust(ph, eps, r):
    if r == np.inf:
        return ho_yeung(ph, eps)
    if r == 1:
        return box_clip(ph, eps)
    return solve(ph, eps, r)


def mean_norm(rng, p, N, r, size):
    """E || p_hat - p ||_{r*} by Monte Carlo, p_hat ~ Multinomial(N, p) / N."""
    s = rng.multinomial(N, p, size=size) / N
    return float(np.linalg.norm(s - p, ord=dual(r), axis=1).mean())


def image(args):
    p, counts, seed = args                      # counts: (len(NS), DRAWS, n) training counts
    rng = np.random.default_rng(seed)
    u = np.ones(N_CLASSES) / N_CLASSES
    S, Dr = len(NS), DRAWS
    out = dict(mem=np.empty((3, S, Dr, len(GRID))), shr=np.empty((S, Dr, len(BETAS))),
               kt=np.empty((S, Dr)), hs=np.empty((S, Dr)), plug=np.empty((S, Dr)),
               cert=np.empty((3, S)), at_cert=np.empty((3, S, Dr)),
               boot=np.empty((3, S, Dr)), at_boot=np.empty((3, S, Dr)))
    for k, r in enumerate(MEMBERS):
        for i, N in enumerate(NS):
            out['cert'][k, i] = mean_norm(rng, p, N, r, MC)
    for i, N in enumerate(NS):
        for d in range(Dr):
            c = counts[i, d]; ph = c / N
            out['plug'][i, d] = kl(p, ph)
            out['kt'][i, d] = kl(p, (c + 0.5) / (N + N_CLASSES / 2))
            out['hs'][i, d] = kl(p, hausser_strimmer(c))
            out['shr'][i, d] = [kl(p, (1 - b) * ph + b * u) for b in BETAS]
            for k, r in enumerate(MEMBERS):
                out['mem'][k, i, d] = [kl(p, robust(ph, float(e), r)) for e in GRID]
                out['at_cert'][k, i, d] = kl(p, robust(ph, out['cert'][k, i], r))
                eb = mean_norm(rng, ph, N, r, BOOT)
                out['boot'][k, i, d] = eb
                out['at_boot'][k, i, d] = kl(p, robust(ph, eb, r))
    return out


if __name__ == '__main__':
    C = np.load('data/cifar10h-counts.npy')
    P = C / C.sum(1, keepdims=True)
    top = P.max(1)
    D = np.flatnonzero(top < 0.9)
    U = np.sort(np.random.default_rng(0).choice(np.flatnonzero(top >= 0.9), 500, replace=False))
    imgs = np.concatenate([D, U])
    stratum = np.array(['D'] * len(D) + ['U'] * len(U))

    g = np.random.default_rng(2026)             # pre-registered training draws, image -> N -> draw
    counts = np.empty((len(imgs), len(NS), DRAWS, N_CLASSES), int)
    for a, j in enumerate(imgs):
        for i, N in enumerate(NS):
            for d in range(DRAWS):
                counts[a, i, d] = g.multinomial(N, P[j])
    seeds = np.random.SeedSequence(2027).spawn(len(imgs))

    t = time.time()
    with Pool(8) as pool:
        res = pool.map(image, [(P[j], counts[a], seeds[a]) for a, j in enumerate(imgs)], chunksize=8)
    print(f'{len(imgs)} images in {(time.time() - t) / 60:.1f} min')
    stack = {k: np.stack([r[k] for r in res]) for k in res[0]}
    np.savez_compressed('cifar10h/results.npz', imgs=imgs, stratum=stratum, top=top[imgs], P=P[imgs],
                        counts=counts, NS=NS, GRID=GRID, BETAS=BETAS, **stack)
    print('saved cifar10h/results.npz')
