"""Gate G0 of PREREGISTRATION.md: the endpoint closed forms equal lrd.solver.solve on CIFAR-10H nominals."""
import numpy as np
from lrd.checks.path import ho_yeung, box_clip
from lrd.solver import solve

if __name__ == '__main__':
    C = np.load('data/cifar10h-counts.npy'); P = C / C.sum(1, keepdims=True)
    D = np.flatnonzero(P.max(1) < 0.9)
    rng = np.random.default_rng(99)
    imgs = rng.choice(D, 100, replace=False)
    worst = {1: 0.0, np.inf: 0.0}; n = 0
    for j in imgs:
        for N in (8, 64, 256):
            ph = rng.multinomial(N, P[j]) / N
            for e in (1e-3, 1e-2, 0.1, 0.5):
                worst[np.inf] = max(worst[np.inf], float(np.abs(solve(ph, e, np.inf, sat_slack=-2.0) - ho_yeung(ph, e)).max()))
                worst[1] = max(worst[1], float(np.abs(solve(ph, e, 1, sat_slack=-2.0) - box_clip(ph, e)).max()))
                n += 1
    for r, w in worst.items():
        print(f'G0 r={r}: max |solver - closed form| = {w:.2e} over {n} cases -> {"PASS" if w < 1e-7 else "FAIL"}')
