"""Thesis figures (v3).  One colour per member, the same in every figure.

Member colours are slots 1-3 of the dataviz reference palette (blue, orange, aqua), which
validate together on a light surface (lightness, chroma, CVD and contrast checks).
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from .paths import CODE, figure

MEMBERS = [1, 2, np.inf]
COLOR = {1: '#2a78d6', 2: '#eb6834', np.inf: '#1baf7a'}
# Keys are the code's index r (the penalty exponent, r = q*); labels use the thesis's member index q (the ball's norm).
NAME = {1: r'$q = \infty$ (box)', 2: r'$q = 2$ (Euclidean)', np.inf: r'$q = 1$ ($\ell_1$ ball)'}
INK, INK_MUTED, GRID = '#0b0b0b', '#52514e', '#e6e5e0'


def _key(r):
    return 'inf' if r == np.inf else str(r)


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK_MUTED)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK_MUTED, labelsize=8, width=0.6)
    ax.grid(True, which='major', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def cert_constant(p, r, draws=400_000, seed=0):
    """c_cert = E||Z||_{r*} with Z ~ N(0, diag(p) - pp^T): the confidence radius is c_cert / sqrt(N)."""
    from .core import dual
    p = np.asarray(p, float)
    z = np.random.default_rng(seed).multivariate_normal(np.zeros(len(p)), np.diag(p) - np.outer(p, p), size=draws)
    return float(np.linalg.norm(z, ord=dual(r), axis=1).mean())


def fig_ratio(path=CODE / 'results' / 'v6_6.json', out='fig_ratio.pdf', with_prediction=False):
    """How many times the confidence radius exceeds the best radius, against N (data of check V6.6).

    The ratio has no units, so the three members are comparable, unlike the radii themselves.
    Solid: simulated (1000 draws per N), with the 90% bootstrap band of the best radius.
    Dashed (with_prediction=True only): the asymptotic prediction c_cert sqrt(N) / c_r(p).  Left out of
    chapter 1: below N ~ 1/gap^2 the endpoint members are pre-asymptotic, and the ratio amplifies the
    noise of eps*, so the comparison with theory belongs in chapter 4 (N eps* -> c_r up to N = 8192).
    """
    from .checks.calibration import rate_constant
    d = json.load(open(path))
    Ns = np.array(d['Ns'], float)
    p = np.array([.5, .25, .15, .10])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    _style(ax)
    ax.axhline(1, color=INK_MUTED, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.text(Ns[0], 1.08, 'equal radii', color=INK_MUTED, fontsize=7.5, va='bottom')
    NN = np.geomspace(Ns[0], Ns[-1], 100)
    for r in MEMBERS:
        k, c = _key(r), COLOR[r]
        cert, star = np.array(d['cert'][k]), np.array(d['star'][k])
        lo, hi = np.array(d['star_band'][k])
        ax.fill_between(Ns, cert / hi, cert / lo, color=c, alpha=0.15, linewidth=0)
        if with_prediction:
            ax.plot(NN, cert_constant(p, r) * np.sqrt(NN) / rate_constant(p, r)[2], color=c, linewidth=1,
                    linestyle=(0, (4, 2)), alpha=0.8)
        ax.plot(Ns, cert / star, color=c, linewidth=2, marker='o', markersize=4,
                markeredgecolor='white', markeredgewidth=0.8)
        dy = {1: 6, 2: 0, np.inf: -6}[r]   # the two endpoint members end close together
        ax.annotate(NAME[r], (Ns[-1], cert[-1] / star[-1]), xytext=(6, dy), textcoords='offset points',
                    color=INK, fontsize=7.5, va='center')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xticks(Ns); ax.set_xticklabels([str(int(n)) for n in Ns])
    ax.minorticks_off()
    yt = [1, 2, 5, 10, 20, 50, 100]
    ax.set_yticks(yt); ax.set_yticklabels([f'{y:g}' for y in yt])
    ax.set_xlabel('number of labels $N$', color=INK, fontsize=8.5)
    ax.set_ylabel('confidence radius / best radius', color=INK, fontsize=8.5)
    ax.set_xlim(Ns[0] * 0.85, Ns[-1] * 1.15)
    ax.set_ylim(0.7, 200)
    fig.savefig(figure(out), bbox_inches='tight')
    plt.close(fig)
    return {_key(r): (np.array(d['cert'][_key(r)]) / np.array(d['star'][_key(r)])).round(2).tolist() for r in MEMBERS}


def fig_example(out='fig_example.pdf'):
    """Margin figure for chapter 1: the running example as bars, per class.

    Training labels, label smoothing (alpha = 0.1), and the robust prediction of the l1-ball member
    at eps = 0.1 (five probability points move from cat to wolf), solved with lrd.solver.
    """
    from .solver import solve
    classes = ['cat', 'dog', 'fox', 'wolf']
    phat = np.array([.50, .25, .15, .10])
    ls = 0.9 * phat + 0.1 / 4
    xs = solve(phat, 0.1, np.inf)
    series = [('empirical distribution', phat, '#c3c2b7'), ('label smoothing', ls, INK_MUTED),
              ('DRO estimator', xs, COLOR[np.inf])]
    fig, ax = plt.subplots(figsize=(2.1, 2.0))
    _style(ax)
    ax.grid(False, axis='x')
    w, gap = 0.26, 0.02
    xpos = np.arange(len(classes))
    for i, (name, v, c) in enumerate(series):
        ax.bar(xpos + (i - 1) * (w + gap), v, width=w, color=c, label=name, linewidth=0)
    # direct labels on the two classes the robust prediction changes: cat's to the right of its bar,
    # where the dog bars leave room (above it, the label would run into the taller neighbours)
    xr = xpos[0] + (w + gap) + w / 2
    ax.annotate(f'{xs[0]:.2f}', (xr, xs[0]), xytext=(2, 0), textcoords='offset points',
                ha='left', va='center', fontsize=6.5, color=INK)
    ax.annotate(f'{xs[3]:.2f}', (xpos[3] + (w + gap), xs[3]), xytext=(0, 2), textcoords='offset points',
                ha='center', va='bottom', fontsize=6.5, color=INK)
    ax.set_xticks(xpos); ax.set_xticklabels(classes, fontsize=7.5, color=INK)
    ax.set_yticks([0, .25, .5]); ax.set_yticklabels(['0', '0.25', '0.5'])
    ax.set_ylim(0, 0.56)
    ax.set_ylabel('probability', color=INK, fontsize=7.5)
    ax.legend(frameon=False, fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1,
              handlelength=1, handleheight=0.8, labelcolor=INK)
    fig.savefig(figure(out), bbox_inches='tight')
    plt.close(fig)
    return dict(phat=phat.tolist(), ls=ls.round(4).tolist(), robust=np.round(xs, 6).tolist())


def fig_risk_curves(path=CODE / 'results' / 'risk_curves.json', out='fig_risk_curves.pdf'):
    """Chapter 1, Fig 1.2: the expected error of the robust estimate against the radius, relative to its
    minimum, for the Euclidean member on the four-animal example, at three sample sizes.

    Marks the best radius (bottom of the curve) and the confidence radius E||p_hat - p||_2.
    Returns, per N: best radius, confidence radius, and the extra error at the confidence radius.
    """
    d = json.load(open(path))
    grid = np.array(d['grid']); lg = np.log(grid)
    c = COLOR[d['r']]
    fig, axes = plt.subplots(1, len(d['Ns']), figsize=(6.2, 2.2), sharey=True)
    summary = {}
    for ax, N in zip(axes, d['Ns']):
        k = str(N)
        rel = np.array(d['risk'][k]) / min(d['risk'][k])
        i = int(np.argmin(rel))                       # parabolic refinement of the minimum in log eps
        a, b, cc = np.polyfit(lg[i - 1:i + 2], rel[i - 1:i + 2], 2)
        lb = -b / (2 * a); best = float(np.exp(lb)); rel_best = float(np.polyval([a, b, cc], lb))
        rel = rel / rel_best
        cert = d['cert'][k]
        rel_cert = float(np.interp(np.log(cert), lg, rel))
        summary[N] = dict(best=best, cert=cert, ratio=cert / best, extra_pct=100 * (rel_cert - 1))
        _style(ax)
        ax.plot(grid, rel, color=c, linewidth=2)
        ax.plot([best], [1], 'o', color=INK, markersize=5, markeredgecolor='white', markeredgewidth=0.8, zorder=3)
        ax.plot([cert], [rel_cert], 'o', color=c, markersize=6, markeredgecolor='white', markeredgewidth=0.8, zorder=3)
        ax.annotate('risk-optimal', (best, 1), xytext=(0, -11), textcoords='offset points', ha='center',
                    fontsize=7, color=INK)
        ax.annotate(f'coverage\n+{100 * (rel_cert - 1):.0f}%', (cert, rel_cert), xytext=(-6, 4),
                    textcoords='offset points', ha='right', va='bottom', fontsize=7, color=INK)
        ax.set_xscale('log')
        ax.set_title(f'$N = {N}$ labels', fontsize=8, color=INK)
        ax.set_xlabel(r'radius $\varepsilon$', fontsize=8, color=INK)
        ax.set_xlim(grid[0], grid[-1])
    axes[0].set_ylabel('excess risk relative to the optimum', fontsize=8, color=INK)
    axes[0].set_ylim(0.72, 2.6)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(figure(out), bbox_inches='tight')
    plt.close(fig)
    return summary


def fig_paths(out='fig_paths.pdf'):
    """Chapter 3, Fig 3.1: four paths from p_hat = (0.7, 0.22, 0.08) to the uniform distribution on
    the three-class simplex: the l1 and Euclidean members, label smoothing, the confidence penalty.
    Ported from v2 (labels.ipynb) with the v3 colours: members in their member colours, relatives in
    greys with distinct dashes."""
    from mpl_toolkits.axes_grid1.inset_locator import mark_inset
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    from .core import dual, nrm
    from .solver import solve
    V = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]], float)
    cart = lambda q: np.asarray(q) @ V
    ph = np.array([0.7, 0.22, 0.08]); u = np.ones(3) / 3
    sty = [(COLOR[np.inf], '-', 2.0, r'$q = 1$ ($\ell_1$ ball)'), (COLOR[2], '-', 2.0, r'$q = 2$ (Euclidean)'),
           (INK_MUTED, (0, (5, 2)), 1.4, 'label smoothing'), ('#9a998f', (0, (1.2, 1.6)), 1.6, 'confidence penalty')]

    def path_r(r):
        sat = nrm(ph - u, dual(r))
        return np.array([solve(ph, float(e), r) for e in np.linspace(0, sat * 0.999, 160)])

    def path_cp():
        res = [ph]
        for b in np.geomspace(1e-3, 80, 160):
            def F(z):
                z = z - z.mean(); lx = z - logsumexp(z)
                return -ph @ lx + b * np.sum(np.exp(lx) * lx)
            z = minimize(F, np.zeros(3), method='Nelder-Mead',
                         options=dict(xatol=1e-11, fatol=1e-13, maxiter=30000)).x
            z = z - z.mean(); res.append(np.exp(z - logsumexp(z)))
        return np.array(res)

    P = [path_r(np.inf), path_r(2.0), np.array([(1 - a) * ph + a * u for a in np.linspace(0, 1, 160)]), path_cp()]
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.add_patch(plt.Polygon(V, fill=False, edgecolor=INK_MUTED, lw=1.0))
    for (ox, oy), lab in zip([(-.07, -.04), (1.05, -.04), (.5, np.sqrt(3) / 2 + .045)], ['class 1', 'class 2', 'class 3']):
        ax.text(ox, oy, lab, ha='center', va='center', fontsize=9, color=INK)
    uu = cart(u); mids = (V + np.roll(V, -1, axis=0)) / 2
    for v in np.vstack([V, mids]):
        ax.plot([uu[0], v[0]], [uu[1], v[1]], color=GRID, lw=.6, zorder=1)
    ax.plot(*uu, '+', color=INK, ms=10, mew=1.2, zorder=5); ax.text(uu[0] + .02, uu[1] + .03, '$u$', fontsize=10, color=INK)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-.16, 1.16); ax.set_ylim(-.10, .98)
    for X, (c, ls, lw, lab) in zip(P, sty):
        ax.plot(*cart(X).T, color=c, lw=lw, ls=ls, label=lab, zorder=4)
    ax.plot(*cart(ph), 'o', color=INK, ms=6, zorder=7)
    ax.text(cart(ph)[0] - .01, cart(ph)[1] - .05, r'$\hat p$', ha='center', fontsize=10, color=INK)
    ax.legend(loc='upper right', fontsize=8, frameon=False, borderaxespad=0.2, labelcolor=INK, handlelength=2.6)
    axi = ax.inset_axes([0.58, 0.30, 0.40, 0.40]); axi.set_facecolor('white'); axi.set_zorder(9)
    for X, (c, ls, lw, lab) in zip(P, sty):
        axi.plot(*cart(X).T, color=c, lw=lw + 0.6, ls=ls, zorder=4)
    axi.plot(*cart(ph), 'o', color=INK, ms=5, zorder=7)
    axi.text(cart(ph)[0], cart(ph)[1] - .018, r'$\hat p$', ha='center', fontsize=9, color=INK)
    axi.plot(*cart(u), '+', color=INK, ms=8, mew=1.1, zorder=5)
    axi.text(cart(u)[0] + .006, cart(u)[1] + .006, '$u$', fontsize=9, color=INK)
    pc, uc = cart(ph), cart(u)
    axi.set_xlim(min(pc[0], uc[0]) - .03, max(pc[0], uc[0]) + .03)
    axi.set_ylim(min(pc[1], uc[1]) - .02, max(pc[1], uc[1]) + .03)
    axi.set_aspect('equal'); axi.set_xticks([]); axi.set_yticks([])
    for sp in axi.spines.values():
        sp.set_edgecolor(INK_MUTED); sp.set_linewidth(.6)
    mark_inset(ax, axi, loc1=2, loc2=3, fc='none', ec=GRID, lw=.7)
    fig.savefig(figure(out), bbox_inches='tight')
    plt.close(fig)


def fig_rate_constant(path=CODE / 'results' / 'v6_7.json', out='fig_rate_constant.pdf'):
    """Chapter 4, Fig 4.1: N eps*(N) against N for each member, on the running example (solid) and the
    second source (dashed), with the predicted constants c_r(p) as thin horizontal lines and 90% batch
    bands (data of check V6.7)."""
    d = json.load(open(path))
    Ns = np.array(d['Ns'], float)
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.3))
    for ax, r in zip(axes, MEMBERS):
        _style(ax)
        c = COLOR[r]
        for si, ls in ((0, '-'), (1, (0, (4, 2)))):
            v = d['curves'][f'{si}|{_key(r)}']
            ax.fill_between(Ns, v['lo'], v['hi'], color=c, alpha=0.12 if si == 0 else 0.07, linewidth=0)
            ax.plot(Ns, v['n_eps'], color=c, lw=1.8 if si == 0 else 1.3, ls=ls)
            ax.axhline(v['c'], color=INK_MUTED, lw=0.7, ls=ls)
        ax.set_xscale('log')
        ax.set_xticks([16, 128, 1024, 8192]); ax.set_xticklabels(['16', '128', '1024', '8192'])
        ax.minorticks_off()
        ax.set_title(NAME[r], fontsize=8, color=INK)
        ax.set_xlabel('number of labels $N$', fontsize=8, color=INK)
    axes[0].set_ylabel(r'$N\,\varepsilon^\star(N)$', fontsize=8.5, color=INK)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(figure(out), bbox_inches='tight')
    plt.close(fig)


def fig_cifar_risk(path=CODE / 'cifar10h' / 'results.npz', Ns=(16, 64, 256), r=2, out='fig_cifar_risk.pdf'):
    """Chapter 5: CIFAR-10H, stratum D (top-class share < 0.9).  Mean error of the robust prediction
    against the radius, relative to its minimum, for one member, at three sample sizes; marks the best
    single radius and the mean error at each image's own exact confidence radius (P2 of the
    pre-registration).  A best radius on the grid's lower edge is drawn as an open marker (censored)."""
    R = np.load(path)
    D = R['stratum'] == 'D'
    NS, GRID = [int(n) for n in R['NS']], R['GRID']
    k = MEMBERS.index(r)
    c = COLOR[r]
    fig, axes = plt.subplots(1, len(Ns), figsize=(6.2, 2.2), sharey=True)
    out_d = {}
    for ax, N in zip(axes, Ns):
        i = NS.index(N)
        curve = R['mem'][D][:, k, i].mean(axis=(0, 1))
        j = int(np.argmin(curve)); best = float(curve[j]); cens = j == 0
        cert = float(R['cert'][D][:, k, i].mean()); r_cert = float(R['at_cert'][D][:, k, i].mean())
        _style(ax)
        ax.plot(GRID, curve / best, color=c, lw=2)
        ax.plot([GRID[j]], [1], 'o', color=INK if not cens else 'white', markeredgecolor=INK,
                markersize=5, zorder=3)
        ax.plot([cert], [r_cert / best], 'o', color=c, markersize=6, markeredgecolor='white', zorder=3)
        ax.annotate(r'risk-optimal $\leq 10^{-4}$' if cens else 'risk-optimal', (GRID[j], 1), xytext=(4 if cens else 0, -11),
                    textcoords='offset points', ha='left' if cens else 'center', fontsize=7, color=INK)
        ax.annotate(f'coverage\n+{100 * (r_cert / best - 1):.0f}%', (cert, r_cert / best), xytext=(-6, 4),
                    textcoords='offset points', ha='right', va='bottom', fontsize=7, color=INK)
        ax.set_xscale('log'); ax.set_title(f'$N = {N}$ votes', fontsize=8, color=INK)
        ax.set_xlabel(r'radius $\varepsilon$', fontsize=8, color=INK)
        out_d[N] = dict(best_eps=float(GRID[j]), censored=cens, cert=cert, extra_pct=100 * (r_cert / best - 1))
    axes[0].set_ylabel('excess risk relative to the optimum', fontsize=8, color=INK)
    axes[0].set_yscale('log'); axes[0].set_yticks([1, 2, 4, 8]); axes[0].set_yticklabels(['1', '2', '4', '8'])
    axes[0].set_ylim(0.7, 14)
    for ax in axes:
        ax.yaxis.set_minor_locator(plt.NullLocator()); ax.xaxis.set_minor_locator(plt.NullLocator())
    fig.tight_layout(w_pad=1.0)
    fig.savefig(figure(out), bbox_inches='tight')
    plt.close(fig)
    return out_d


def fig_geom(path=CODE / 'results' / 'v6_10.json', out='fig_geom.pdf'):
    """Chapter 5, Fig 5.1: the family's best error over oracle uniform shrinkage's best error, per
    setting of the coding design (data of check V6.10).  One panel per Dirichlet concentration, from
    uneven to nearly uniform sources; circles n = 4 classes, squares n = 8.  The family is the best over
    members and radii, so it is drawn in ink rather than a member colour."""
    d = json.load(open(path))
    alphas = [0.3, 1.0, 3.0]
    names = {0.3: r'uneven sources ($\alpha = 0.3$)', 1.0: r'$\alpha = 1$', 3.0: r'nearly uniform ($\alpha = 3$)'}
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.2), sharey=True)
    for ax, a in zip(axes, alphas):
        _style(ax)
        ax.axhline(1.0, color=INK_MUTED, lw=0.8)
        ax.axhline(0.98, color=INK_MUTED, lw=0.8, ls=(0, (1.5, 2)))
        for n, mk in ((4, 'o'), (8, 's')):
            cs = sorted([c for c in d['cells'] if c['alpha'] == a and c['n'] == n], key=lambda c: c['N'])
            ax.plot([c['N'] for c in cs], [c['ratio'] for c in cs], color=INK, lw=1, marker=mk, markersize=5,
                    markerfacecolor=INK if n == 4 else 'white', markeredgecolor=INK, label=f'{n} classes')
        ax.set_xscale('log'); ax.set_xticks([8, 32, 128]); ax.set_xticklabels(['8', '32', '128'])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_title(names[a], fontsize=8, color=INK)
        ax.set_xlabel('number of labels $N$', fontsize=8, color=INK)
    axes[0].set_ylabel('family / shrinkage', fontsize=8, color=INK)
    axes[0].text(8, 0.982, '2% better', fontsize=6.5, color=INK_MUTED, va='top')
    axes[-1].legend(frameon=False, fontsize=7, loc='upper right', labelcolor=INK)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(figure(out), bbox_inches='tight')
    plt.close(fig)


def fig_sweep(out='fig_sweep.pdf'):
    """Chapter 6: held-out accuracy of the three members against strength eps / eps_c (eps_c the
    smallest exact collapse threshold over seeds), one panel per noise rate, mean over 16 seeds with
    95% bands; the unpenalised model (solid grey) and the prototype rule (dashed) as reference lines.
    Data: the frozen noise_sweep.json (one-hot nominal), as in v2 Fig 7.2 and checks V7.4/V7.5."""
    from . import noise_sweep
    sw = noise_sweep.load_sweep()
    rhos = [0.0, 0.1, 0.2, 0.4]
    keys = {1: 'D_1', 2: 'D_2', np.inf: 'D_inf'}
    t95 = 2.131                                             # t quantile, 15 degrees of freedom
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 2.3), sharey=True)
    for ax, rho in zip(axes, rhos):
        R = sw['res'][f'onehot|{rho}']
        _style(ax)
        a0 = np.array(R['D_1']['per_seed'], float)[:, 0]   # strength 0: the unpenalised model
        ax.axhline(a0.mean(), color=INK_MUTED, lw=0.9)
        ax.axhline(R['prototype']['best'], color=INK, lw=0.9, ls=(0, (4, 2)))
        for r in MEMBERS:
            o = R[keys[r]]; g = np.array(o['grid']); A = np.array(o['per_seed'], float)
            live = (np.array(o['collapsed_frac']) == 0) & (g > 0)
            x = g[live] / min(o['eps_c']); m = A[:, live].mean(0)
            se = A[:, live].std(0, ddof=1) / np.sqrt(A.shape[0])
            ax.fill_between(x, m - t95 * se, m + t95 * se, color=COLOR[r], alpha=0.15, lw=0)
            ax.plot(x, m, color=COLOR[r], lw=1.6, label=NAME[r])
        ax.set_xscale('log'); ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(['0.01', '0.1', '1'])
        ax.set_title(rf'noise $\rho = {rho}$', fontsize=8, color=INK)
        ax.set_xlabel(r'$\varepsilon / \varepsilon_c$', fontsize=8, color=INK)
    axes[0].set_ylabel('held-out accuracy', fontsize=8, color=INK)
    axes[0].legend(frameon=False, fontsize=6.5, loc='lower left', labelcolor=INK)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(figure(out), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    print(fig_example())
    print(fig_ratio())
    print(fig_risk_curves())
    fig_paths()
    fig_rate_constant()
    fig_geom()
    fig_sweep()
    print(fig_cifar_risk())
