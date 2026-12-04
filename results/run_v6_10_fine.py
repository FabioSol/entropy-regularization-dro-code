"""Check V6.10 (C5.1) on a finer grid: is the 2% margin of the oracle comparison grid-limited?

Same 18 settings and 200 draws per setting as V6.10, with 81 radii and 81 shrinkage weights from 1e-5
(sixteen points per decade) instead of 14 radii and 19 weights from 1e-4.  Settings run in parallel,
each with its own child seed of SeedSequence(99), so the draws differ from V6.10's.  A minimum on the
edge of a grid is flagged.  The box and l1 members use their closed forms (lrd.checks.path), which
agree with lrd.solver.solve (CIFAR-10H gate G0, check C3.9).

Run from code/:  PYTHONPATH=. python results/run_v6_10_fine.py      (writes results/v6_10_fine.json)
"""
import json
import time
from multiprocessing import Pool

import numpy as np

from lrd.checks.calibration import hausser_strimmer
from lrd.checks.path import box_clip, ho_yeung
from lrd.prob import kl
from lrd.solver import solve

RS = [1, 2, np.inf]
EGRID = np.geomspace(1e-5, 1.0, 81)
BGRID = np.concatenate([[0.0], np.geomspace(1e-5, 0.99, 81)])
DRAWS = 200
CELLS = [(n, a, N) for n in (4, 8) for a in (0.3, 1.0, 3.0) for N in (8, 32, 128)]


def robust(ph, eps, r):
    if r == np.inf:
        return ho_yeung(ph, eps)
    if r == 1:
        return box_clip(ph, eps)
    return solve(ph, eps, r)


def cell(args):
    (n, alpha, N), seed = args
    rng = np.random.default_rng(seed)
    u = np.ones(n) / n
    P = rng.dirichlet(np.ones(n) * alpha, size=DRAWS)
    frisk = np.zeros((len(RS), len(EGRID))); srisk = np.zeros(len(BGRID)); hs = 0.0
    for p in P:
        cnt = rng.multinomial(N, p); ph = cnt / N
        hs += kl(p, hausser_strimmer(cnt))
        srisk += [kl(p, (1 - b) * ph + b * u) for b in BGRID]
        for k, r in enumerate(RS):
            frisk[k] += [kl(p, robust(ph, float(e), r)) for e in EGRID]
    frisk /= DRAWS; srisk /= DRAWS
    fam = frisk.min(1); k = int(np.argmin(fam)); i = int(np.argmin(frisk[k])); j = int(np.argmin(srisk))
    return dict(n=n, alpha=alpha, N=N, shrink=float(srisk[j]), beta=float(BGRID[j]),
                shrink_edge=j in (0, len(BGRID) - 1), family=float(fam[k]), best_r=str(RS[k]),
                eps=float(EGRID[i]), family_edge=i in (0, len(EGRID) - 1),
                by_r=[float(x) for x in fam], ratio=float(fam[k] / srisk[j]), hs_ratio=float(hs / DRAWS / srisk[j]))


if __name__ == '__main__':
    seeds = np.random.SeedSequence(99).spawn(len(CELLS))
    t = time.time()
    with Pool(8) as pool:
        res = pool.map(cell, list(zip(CELLS, seeds)), chunksize=1)
    ratios = [c['ratio'] for c in res]
    out = dict(minutes=(time.time() - t) / 60, grid=dict(eps=[1e-5, 1.0, 81], beta=[1e-5, 0.99, 81]),
               wins_over_2pct=sum(r < 0.98 for r in ratios), ratio_min=min(ratios), ratio_max=max(ratios),
               any_edge=any(c['family_edge'] or c['shrink_edge'] for c in res), cells=res)
    json.dump(out, open('results/v6_10_fine.json', 'w'), indent=1)
    print(f"{out['minutes']:.1f} min; wins > 2%: {out['wins_over_2pct']}/18; "
          f"ratio in [{out['ratio_min']:.3f}, {out['ratio_max']:.3f}]; edge minima: {out['any_edge']}")
