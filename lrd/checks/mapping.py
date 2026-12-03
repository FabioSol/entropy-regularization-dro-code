"""v3 check X3.3: the parameter maps of the mapping table (chapter 3, tab:mapping).

Each part verifies one row numerically, against the definition in the cited paper:
  * ALS (Goibert et al. 2019): TV(q, delta_y) <= alpha is the l1 ball of radius 2 alpha; its loss
    CE + alpha (z_y - z_min) is the exact worst case over that ball (LP), and equals the l1 member's
    penalised loss CE + 2 alpha D_inf(z) exactly when y ranks first.
  * MbLS at margin 0 (Liu et al. 2022): lambda * sum_k max(0, max z - z_k) = n lambda (max z - mean z),
    the support function of G = u - simplex at -log x, so eps = n lambda.
  * Relaxed maximum entropy (Altun & Smola 2006; Dudik et al. 2007, l1 and l2): the unshifted penalty
    eps ||zeta||_r gives the same prediction as eps D_r(zeta), r in {1, 2, inf}.
  * Dudik et al. 2007, l2-squared: on one p_hat, CE + (a/2)||zeta||^2 traces the r = 2 path, with
    a = eps / ||zeta*(eps)||_2 depending on the data.
  * Confidence penalty: on a one-hot label its optimum lies on the line from e_k to u (label smoothed).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import Result, check
from ..core import D
from ..solver import solve
from ..worst_case import worst_case


def _x(z):
    return np.exp(z - logsumexp(z))


def _fit(ph, pen, z0=None, smooth=False):
    """argmin_zeta CE(ph, softmax(zeta)) + pen(zeta), returned as a probability vector."""
    n = len(ph)
    f = lambda z: -ph @ (z - logsumexp(z)) + pen(z)
    z0 = np.log(np.maximum(ph, 1e-3)) if z0 is None else z0
    if smooth:
        res = minimize(f, z0, method='BFGS', options=dict(gtol=1e-11, maxiter=10000))
    else:
        res = minimize(f, z0, method='Powell', options=dict(xtol=1e-12, ftol=1e-14, maxiter=200000))
        res = minimize(f, res.x, method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-15, maxiter=200000))
    return _x(res.x)


@check('X3.3', 'chapter 3: the parameter maps of the mapping table', 'tab:names')
def x3_3():
    rng = np.random.default_rng(33)
    n = 5; details = []; ok = True

    # ALS: exact worst case over the l1 ball of radius 2 alpha, and agreement with the bound iff y ranks first
    gap_exact, agree_top, strict_other = 0.0, True, True
    for _ in range(200):
        z = rng.normal(size=n) * 2; y = int(rng.integers(n)); alpha = float(rng.uniform(0.02, 0.4))
        lx = z - logsumexp(z); e = np.eye(n)[y]
        als = -lx[y] + alpha * (z[y] - z.min())
        lp = worst_case(e, -lx, 2 * alpha, 1)
        bound = -lx[y] + 2 * alpha * D(z, np.inf)
        gap_exact = max(gap_exact, abs(als - lp))
        if y == int(np.argmax(z)):
            agree_top &= abs(bound - als) < 1e-10
        else:
            strict_other &= bound > als + 1e-12
    part = gap_exact < 1e-7 and agree_top and strict_other
    ok &= part
    details.append(f'ALS: |ALS loss - LP worst case over l1 ball 2alpha| <= {gap_exact:.1e}; '
                   f'equals l1 bound when y ranks first: {agree_top}; strictly below otherwise: {strict_other}')

    # MbLS at m = 0: lambda * sum_k (max z - z_k) = n lambda (max z - mean z)
    worst = 0.0
    for _ in range(200):
        z = rng.normal(size=n); lam = float(rng.uniform(0, 1))
        worst = max(worst, abs(lam * np.sum(z.max() - z) - n * lam * (z.max() - z.mean())))
    ok &= worst < 1e-12
    details.append(f'MbLS m=0: sum form vs n*lambda*(max - mean) max error {worst:.1e} (so eps = n*lambda)')

    # Relaxed maxent: unshifted eps*||zeta||_r gives the same prediction as eps*D_r
    ph = np.array([.45, .25, .15, .10, .05]); worst = {}
    for r, eps in ((1, 0.05), (2, 0.08), (np.inf, 0.1)):
        x_un = _fit(ph, lambda z: eps * np.linalg.norm(z, ord=r), smooth=(r == 2))
        worst[r] = float(np.abs(x_un - solve(ph, eps, r)).max())
    part = all(v < 1e-5 for v in worst.values())
    ok &= part
    details.append('relaxed maxent, unshifted ||zeta||_r vs D_r: max |x diff| '
                   + ', '.join(f'r={r}: {v:.1e}' for r, v in worst.items()))

    # Dudik l2-squared: same path on one p_hat with a = eps / ||zeta*||_2
    w2 = 0.0
    for eps in (0.03, 0.08, 0.15):
        xs = solve(ph, eps, 2); zc = np.log(xs) - np.log(xs).mean()
        a = eps / np.linalg.norm(zc)
        xq = _fit(ph, lambda z: 0.5 * a * z @ z, z0=zc, smooth=True)
        w2 = max(w2, float(np.abs(xq - xs).max()))
    ok &= w2 < 1e-5
    details.append(f'l2-squared with a = eps/||zeta*||: same prediction as r = 2, max |x diff| {w2:.1e}')

    # Confidence penalty on a one-hot label: optimum on the label-smoothing line, mu increasing in beta
    e = np.eye(n)[0]; mus = []; spread = 0.0
    for beta in (0.2, 0.5, 1.0, 2.0):
        x = _fit(e, lambda z: beta * float(_x(z) @ (z - logsumexp(z))), z0=np.zeros(n) + np.eye(n)[0], smooth=True)
        spread = max(spread, float(np.ptp(x[1:])))
        mus.append(float(1 - (x[0] - 1 / n) / (1 - 1 / n)))
    part = spread < 1e-6 and all(b > a for a, b in zip(mus, mus[1:]))
    ok &= part
    details.append(f'confidence penalty, one-hot: other classes equal to {spread:.1e}; '
                   f'mu = {", ".join(f"{m:.3f}" for m in mus)} for beta = 0.2, 0.5, 1, 2')

    return Result(passed=bool(ok), summary='all mapping-table parameter maps verified' if ok else 'a map failed',
                  details=details)
