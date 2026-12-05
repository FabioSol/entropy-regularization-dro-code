"""CIFAR-10H analysis: P1-P5 of PREREGISTRATION.md, from cifar10h/results.npz.  Writes summary.json.

Run from the repository root:  PYTHONPATH=. python cifar10h/analyze.py
"""
import json

import numpy as np

from lrd.checks.calibration import _refined_log_argmin

R = np.load('cifar10h/results.npz')
NS, GRID, BETAS = [int(n) for n in R['NS']], R['GRID'], R['BETAS']
LG = np.log(GRID)
NAMES = ['r=1', 'r=2', 'r=inf']
SLOPE_NS = [16, 32, 64, 128, 256]
SI = [NS.index(n) for n in SLOPE_NS]
B = 1000


def best(curve, x):
    """(argmin, value, censored) of a mean risk curve on log grid x, refined by a parabola."""
    i = int(np.argmin(curve))
    cens = i in (0, len(curve) - 1)
    la = _refined_log_argmin(np.log(x), curve) if not cens else np.log(x[i])
    val = float(np.interp(la, np.log(x), curve)) if cens else min(float(curve[i]), float(
        np.polyval(np.polyfit(np.log(x)[i - 1:i + 2], curve[i - 1:i + 2], 2), la)))
    return float(np.exp(la)), val, cens


def slope(y):
    return float(np.polyfit(np.log(SLOPE_NS), np.log(y), 1)[0])


def analyse(mask, rng, boot=True):
    mem = R['mem'][mask]                         # (img, 3, N, draw, grid)
    shr = R['shr'][mask][:, :, :, 1:]            # drop beta = 0 (the plug-in, often infinite)
    out = {}
    for k, nm in enumerate(NAMES):
        curves = mem[:, k].mean(2)               # (img, N, grid): per-image mean over draws
        eps, val, cens = zip(*[best(curves[:, i].mean(0), GRID) for i in range(len(NS))])
        cert = R['cert'][mask][:, k].mean(0)     # mean exact confidence radius per N
        r_cert = R['at_cert'][mask][:, k].mean((0, 2))
        excess = r_cert / np.array(val) - 1
        o = dict(eps_star=list(eps), risk_star=list(val), censored=list(cens), cert=cert.tolist(),
                 risk_cert=r_cert.tolist(), excess_at_cert=excess.tolist(),
                 slope_eps_star=slope(np.array(eps)[SI]), slope_cert=slope(cert[SI]))
        if boot:
            bs = []
            for _ in range(B):
                idx = rng.integers(0, len(curves), len(curves))
                cb = curves[idx].mean(0)
                bs.append(slope(np.array([best(cb[i], GRID)[0] for i in SI])))
            o['slope_eps_star_ci'] = [float(q) for q in np.quantile(bs, [.05, .95])]
        out[nm] = o
    sc = shr.mean(2)                             # (img, N, beta)
    out['shrink'] = dict(zip(['beta_star', 'risk_star', 'censored'],
                             map(list, zip(*[best(sc[:, i].mean(0), BETAS[1:]) for i in range(len(NS))]))))
    for nm in ('kt', 'hs', 'plug'):
        v = R[nm][mask]
        out[nm] = dict(risk=[float(np.mean(v[:, i])) for i in range(len(NS))],
                       share_infinite=[float(np.mean(~np.isfinite(v[:, i]))) for i in range(len(NS))])
    # P4 (exploratory): member at the practical (bootstrap) confidence radius vs KT and vs HS, paired
    p4 = {}
    for k, nm in enumerate(NAMES):
        for base in ('kt', 'hs'):
            d = R['at_boot'][mask][:, k].mean(2) - R[base][mask].mean(2)    # (img, N)
            rows = []
            for i in range(len(NS)):
                di = d[:, i][np.isfinite(d[:, i])]
                bm = [rng.choice(di, len(di)).mean() for _ in range(B)]
                rows.append(dict(N=NS[i], mean_diff=float(di.mean()), ci=[float(q) for q in np.quantile(bm, [.05, .95])],
                                 n_finite=int(len(di))))
            p4[f'{nm} vs {base}'] = rows
    out['P4'] = p4
    return out


def verdicts(Dres, Ures):
    v = {}
    i64, i16, i256 = NS.index(64), NS.index(16), NS.index(256)
    v['P1'] = {nm: dict(slope_eps_star=Dres[nm]['slope_eps_star'], ci=Dres[nm]['slope_eps_star_ci'],
                        slope_cert=Dres[nm]['slope_cert'],
                        supported=bool(Dres[nm]['slope_eps_star_ci'][1] < -0.5 and abs(Dres[nm]['slope_cert'] + 0.5) <= 0.05))
               for nm in NAMES}
    v['P2'] = {nm: dict(excess_64=Dres[nm]['excess_at_cert'][i64], excess_16=Dres[nm]['excess_at_cert'][i16],
                        excess_256=Dres[nm]['excess_at_cert'][i256],
                        supported=bool(Dres[nm]['excess_at_cert'][i64] >= 0.10
                                       and Dres[nm]['excess_at_cert'][i256] > Dres[nm]['excess_at_cert'][i16]))
               for nm in NAMES}
    ratios = {nm: [Dres[nm]['risk_star'][i] / Dres['shrink']['risk_star'][i] for i in range(len(NS))] for nm in NAMES}
    v['P3'] = dict(ratio_member_over_shrink=ratios,
                   supported=bool(all(min(r) >= 0.98 for r in ratios.values())))
    v['P5'] = {nm: dict(eps_U=Ures[nm]['eps_star'], eps_D=Dres[nm]['eps_star'],
                        supported=bool(all(a < b for a, b in zip(Ures[nm]['eps_star'], Dres[nm]['eps_star']))))
               for nm in NAMES}
    return v


if __name__ == '__main__':
    st, top = R['stratum'], R['top']
    rng = np.random.default_rng(7)
    Dres = analyse(st == 'D', rng)
    Ures = analyse(st == 'U', rng, boot=False)
    Dplus = analyse((st == 'D') & (top < 0.7), rng, boot=False)
    v = verdicts(Dres, Ures)
    json.dump(dict(verdicts=v, D=Dres, U=Ures, Dplus=Dplus), open('cifar10h/summary.json', 'w'), indent=1)
    for p, d in v.items():
        print(p, json.dumps(d, default=lambda x: round(x, 4) if isinstance(x, float) else x)[:600])
