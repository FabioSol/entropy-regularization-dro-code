"""v3 checks for the running example (cat, dog, fox, wolf): every number chapters 1 and 3 quote.

The ids X1.* and X3.* are v3-only; phase 6 of PLAN.md renumbers all checks by v3 chapter.
Each pass criterion compares against the value as printed in the thesis, at the printed
precision, and also checks the underlying claim (fusion, exactness of the worst case) at
solver precision.
"""
import numpy as np

from . import SOLVER_TOL, TIE_MARGIN, Result, check
from ..core import D, centre, dual, nrm
from ..prob import entropy, kl
from ..solver import saturation_radius, solve
from ..worst_case import worst_case

PHAT = np.array([.50, .25, .15, .10])
MEMBERS = [1, 2, np.inf]


@check('X1.1', 'chapter 1: the worked example (label smoothing, robust prediction, worst cases)',
       'sec:intro-literal')
def x1_1():
    """Pass: label smoothing at 0.1 is (0.475, 0.25, 0.16, 0.115); the l1 member at eps = 0.1 is
    (0.45, 0.25, 0.15, 0.15) to solver precision; the expected log-loss of predicting p_hat is
    1.21 nats under p_hat and 1.288 in the worst case over the l1 ball (exact LP); the robust
    prediction's worst case is 1.275 = H(x*) (exact LP), below 1.288."""
    ls = 0.9 * PHAT + 0.1 / 4
    xs = solve(PHAT, 0.1, np.inf)
    nominal = float(PHAT @ -np.log(PHAT))
    w_phat = worst_case(PHAT, -np.log(PHAT), 0.1, 1)
    w_star = worst_case(PHAT, -np.log(xs), 0.1, 1)
    ok = (np.allclose(ls, [.475, .25, .16, .115], atol=1e-12)
          and np.abs(xs - [.45, .25, .15, .15]).max() < SOLVER_TOL
          and round(nominal, 2) == 1.21 and round(w_phat, 3) == 1.288
          and round(w_star, 3) == 1.275 and abs(w_star - entropy(xs)) < SOLVER_TOL and w_star < w_phat)
    return Result(
        passed=ok,
        summary=f'nominal {nominal:.3f}, worst for p_hat {w_phat:.4f}, worst for x* {w_star:.4f} = H(x*) {entropy(xs):.4f}',
        details=[f'label smoothing {ls}', f'x*(0.1, l1) {np.round(xs, 9)}'],
        metrics=dict(nominal=nominal, worst_phat=w_phat, worst_star=w_star))


def risk_curves(Ns=(64, 256, 1024), draws=1000, grid=np.geomspace(1e-4, 0.25, 41), r=2, seed=11):
    """Fig 1.2's data: R(eps) = E KL(p || x*(eps)) on the running example, common random numbers
    within each N, and the confidence radius E||p_hat - p||_{r*} from the same draws."""
    p = PHAT
    rng = np.random.default_rng(seed)
    out = dict(Ns=list(Ns), grid=np.asarray(grid).tolist(), r=r, risk={}, cert={})
    for N in Ns:
        ph = rng.multinomial(N, p, size=draws) / N
        out['cert'][N] = float(np.mean([nrm(q - p, dual(r)) for q in ph]))
        out['risk'][N] = np.array([[kl(p, solve(q, float(e), r)) for e in grid] for q in ph]).mean(0).tolist()
    return out


def excess_at_cert(curves):
    """Per N: the extra error at the confidence radius over the parabola-refined minimum (in %)."""
    lg = np.log(curves['grid']); res = {}
    for N in curves['Ns']:
        risk = np.array(curves['risk'][N]); i = int(np.argmin(risk))
        a, b, c = np.polyfit(lg[i - 1:i + 2], risk[i - 1:i + 2], 2)
        lb = -b / (2 * a); best = float(np.polyval([a, b, c], lb))
        res[N] = dict(best_eps=float(np.exp(lb)), cert=curves['cert'][N],
                      extra_pct=100 * (float(np.interp(np.log(curves['cert'][N]), lg, risk)) / best - 1))
    return res


@check('X1.2', 'chapter 1: the confidence radius costs 39%, 55% and 72% extra error (Fig 1.2)',
       'fig:intro-rate', slow=True)
def x1_2():
    """Pass: at N = 64, 256, 1024 (Euclidean member) the confidence radius lies right of the best
    radius, its extra error rounds to 39, 55 and 72 percent, and it grows with N."""
    ex = excess_at_cert(risk_curves())
    pct = [round(ex[N]['extra_pct']) for N in (64, 256, 1024)]
    ok = pct == [39, 55, 72] and all(ex[N]['cert'] > ex[N]['best_eps'] for N in ex)
    return Result(passed=ok, summary=f'extra error at the confidence radius: {pct} % at N = 64, 256, 1024',
                  details=[f'N={N}: best {v["best_eps"]:.4g}, confidence {v["cert"]:.4g}, extra {v["extra_pct"]:.1f}%'
                           for N, v in ex.items()],
                  metrics=ex)


@check('X3.1', 'chapter 3: centres and penalty values on the running example (Table 3.1)', 'tab:landmarks')
def x3_1():
    """Pass: the printed centres (0.194, 0.208, 0.224) and penalties (2.12, 1.20, 0.80) for
    r = 1, 2, inf, and each centre equals its closed form (median of the two middle entries in the
    geometric sense for even n, geometric mean, geometric midrange) to 1e-12."""
    lp = np.log(PHAT); s = np.sort(PHAT)
    closed = {1: np.sqrt(s[1] * s[2]), 2: np.exp(lp.mean()), np.inf: np.sqrt(PHAT.max() * PHAT.min())}
    cen = {r: float(np.exp(centre(lp, r))) for r in MEMBERS}
    val = {r: float(D(lp, r)) for r in MEMBERS}
    ok = ([round(cen[r], 3) for r in MEMBERS] == [0.194, 0.208, 0.224]
          and [round(val[r], 2) for r in MEMBERS] == [2.12, 1.20, 0.80]
          and all(abs(cen[r] - closed[r]) < 1e-12 for r in MEMBERS))
    return Result(passed=ok,
                  summary='centres ' + ', '.join(f'{cen[r]:.4f}' for r in MEMBERS)
                          + '; penalties ' + ', '.join(f'{val[r]:.4f}' for r in MEMBERS),
                  metrics=dict(centre=cen, penalty=val))


@check('X3.2', 'chapter 3: the robust prediction on the running example, and its fusions (Table 3.3)',
       'tab:moves')
def x3_2():
    """Pass: the printed saturation radii, and the predictions at 0.1 and 0.5 of saturation to within
    half a unit of their last printed digit; at 0.5 the box fuses dog, fox and wolf and the l1 ball fuses fox and wolf (ties to
    solver precision), while the Euclidean member's smallest gap stays above TIE_MARGIN."""
    table = {1: (0.25, [.475, .225, .175, .125], [.375, .208, .208, .208]),
             2: (0.31, [.477, .246, .159, .118], [.377, .244, .199, .179]),
             np.inf: (0.50, [.475, .250, .150, .125], [.375, .250, .1875, .1875])}
    # within half a unit of the last printed digit (0.1875 is printed to 4 decimals because it is exact)
    near = lambda x, t: all(abs(a - b) <= 0.5 * 10.0 ** -len(f'{b}'.split('.')[1]) + 1e-12 for a, b in zip(x, t))
    details, ok = [], True
    xs_half = {}
    for r in MEMBERS:
        sat = saturation_radius(PHAT, r)
        x1, x5 = solve(PHAT, 0.1 * sat, r), solve(PHAT, 0.5 * sat, r)
        xs_half[r] = x5
        row_ok = round(sat, 2) == table[r][0] and near(x1, table[r][1]) and near(x5, table[r][2])
        ok &= row_ok
        details.append(f'r={r}: sat {sat:.4f}; 0.1 {np.round(x1, 4)}; 0.5 {np.round(x5, 4)}; table ok={row_ok}')
    fuse_box = np.ptp(xs_half[1][1:]) < SOLVER_TOL
    fuse_l1 = abs(xs_half[np.inf][2] - xs_half[np.inf][3]) < SOLVER_TOL
    gaps2 = np.diff(np.sort(xs_half[2])).min()
    ok &= fuse_box and fuse_l1 and gaps2 > TIE_MARGIN
    return Result(passed=bool(ok),
                  summary=f'table reproduced; fusions box={fuse_box}, l1={fuse_l1}; Euclidean min gap {gaps2:.3f}',
                  details=details)


@check('X5.1', 'chapter 5: every CIFAR-10H number quoted, against the committed summary', 'sec:shr-real')
def x5_1():
    """Reads cifar10h/summary.json (written by cifar10h/analyze.py from the pre-registered run) and
    checks each number chapter 5 prints, at its printed precision: the confidence-radius excess at
    N = 64 and 256, the family-over-shrinkage ranges, the pre-registered (16-256) and post-hoc (16-128)
    slopes, the l1-vs-add-one-half gain at N = 8, the Hausser-Strimmer infinite shares, and the box's P5
    failure at N = 64 and 128."""
    import json
    from ..paths import CODE
    S = json.load(open(CODE / 'cifar10h' / 'summary.json'))
    D, U = S['D'], S['U']
    names = ['r=1', 'r=2', 'r=inf']
    i = lambda N: [8, 16, 32, 64, 128, 256].index(N)
    ex64 = [round(100 * D[m]['excess_at_cert'][i(64)]) for m in names]
    ex256 = [round(100 * D[m]['excess_at_cert'][i(256)]) for m in names]
    ratio = {m: [D[m]['risk_star'][k] / D['shrink']['risk_star'][k] for k in range(6)] for m in names}
    rng = [(round(min(ratio[m]), 3), round(max(ratio[m]), 3)) for m in names]
    pre = [round(D[m]['slope_eps_star'], 2) for m in names]
    post = [round(float(np.polyfit(np.log([16, 32, 64, 128]), np.log(D[m]['eps_star'][1:5]), 1)[0]), 2) for m in names]
    kt8 = [r for r in D['P4']['r=inf vs kt'] if r['N'] == 8][0]['mean_diff']
    hs_inf = [round(100 * D['hs']['share_infinite'][k]) for k in (0, 1)]
    box_fail = [(round(1e3 * U['r=1']['eps_star'][i(N)], 2), round(1e3 * D['r=1']['eps_star'][i(N)], 2)) for N in (64, 128)]
    ok = (ex64 == [293, 147, 90] and ex256 == [1194, 608, 411]
          and rng == [(1.015, 1.082), (1.002, 1.022), (0.999, 1.026)]
          and pre == [-1.79, -2.0, -2.1] and post == [-1.65, -1.54, -1.48]
          and round(kt8, 2) == -0.12 and hs_inf == [18, 5]
          and box_fail == [(2.0, 1.84), (0.48, 0.45)])
    return Result(passed=bool(ok),
                  summary=f'excess {ex64} / {ex256} %; ratios {rng}; slopes {pre} ({post}); l1-KT at 8 {kt8:.3f}; '
                          f'HS infinite {hs_inf} %; box P5 {box_fail}')



@check('X5.2', 'chapter 5: the CIFAR-10H sensitivity numbers, against the committed sensitivity.json',
       'sec:shr-real')
def x5_2():
    """Reads cifar10h/sensitivity.json (written by cifar10h/sensitivity.py; exploratory, not
    pre-registered) and checks each number chapter 5 prints from it, at its printed precision: the
    extended-grid slopes and N = 256 excess for the vote truth, the Euclidean P5 failure at N = 256,
    the coverage excess range at N = 64 over all truths, the confusion-tail ratio range and slopes, and
    the flat-tail gains and slope range."""
    import json
    from ..paths import CODE
    S = json.load(open(CODE / 'cifar10h' / 'sensitivity.json'))
    names = ['r=1', 'r=2', 'r=inf']
    truths = ['votes', 'a=0.1', 'a=0.5', 'conf']
    V, Cf = S['votes'], S['conf']
    slopes_v = [round(V['D'][m]['slope_16_256'], 2) for m in names]
    ex256 = [round(100 * V['D'][m]['excess_at_cert'][5]) for m in names[:2]]
    p5 = (round(1e5 * V['U']['r=2']['eps_star'][5], 1), round(1e5 * V['D']['r=2']['eps_star'][5], 1))
    ex64 = [100 * S[t]['D'][m]['excess_at_cert'][3] for t in truths for m in names]
    conf_rng = (round(min(min(Cf['D'][m]['ratio_to_shrink']) for m in names), 3),
                round(max(max(Cf['D'][m]['ratio_to_shrink']) for m in names), 3))
    conf_sl = [round(Cf['D'][m]['slope_16_256'], 2) for m in names]
    flat = ['a=0.1', 'a=0.5']
    gain = {st: round(100 * (1 - min(min(S[t][st][m]['ratio_to_shrink']) for t in flat for m in names)))
            for st in ('D', 'U')}
    fsl = [S[t]['D'][m]['slope_16_256'] for t in flat for m in names]
    ok = (slopes_v == [-2.22, -2.16, -2.1] and ex256 == [1226, 610] and p5 == (6.6, 5.6)
          and (round(min(ex64)), round(max(ex64))) == (50, 293) and conf_rng == (1.004, 1.085)
          and conf_sl == [-1.32, -1.23, -1.19] and gain == dict(D=28, U=64)
          and (round(min(fsl), 2), round(max(fsl), 2)) == (-0.83, -0.56))
    return Result(passed=bool(ok),
                  summary=f'votes slopes {slopes_v}, excess@256 {ex256} %, P5 r=2 {p5}; coverage excess at 64 '
                          f'{min(ex64):.0f}-{max(ex64):.0f} %; conf ratios {conf_rng}, slopes {conf_sl}; flat-tail '
                          f'gains {gain} %, slopes {min(fsl):.2f} to {max(fsl):.2f}')


@check('X5.3', 'chapter 5: the oracle comparison on a finer grid, recomputed', 'sec:shr-oracle', slow=True)
def x5_3():
    """Reruns lrd.fine_grid (about a minute on 8 processes) and checks the numbers chapter 5 prints:
    no setting below 0.98, the ratio range 1.004 to 1.113, no optimum on a grid edge.  Also compares
    every per-setting ratio with the committed results/v6_10_fine.json, to 1e-6 (the Euclidean member
    goes through a numerical solver, so bit equality across machines is not expected)."""
    import json
    from ..fine_grid import run
    from ..paths import CODE
    F = run()
    stored = json.load(open(CODE / 'results' / 'v6_10_fine.json'))
    drift = max(abs(a['ratio'] - b['ratio']) for a, b in zip(F['cells'], stored['cells']))
    rng = (round(F['ratio_min'], 3), round(F['ratio_max'], 3))
    ok = (F['wins_over_2pct'] == 0 and rng == (1.004, 1.113) and not F['any_edge'] and len(F['cells']) == 18
          and drift < 1e-6)
    return Result(passed=bool(ok), summary=f"finer grid, recomputed: wins over 2% {F['wins_over_2pct']}/18, "
                                           f"ratio in {rng}, edge minima {F['any_edge']}; "
                                           f"max drift from stored {drift:.1e}")


@check('X5.4', 'chapter 5: held-out CIFAR-10H votes favor a confusion tail over a flat one, recomputed',
       'sec:shr-real')
def x5_4():
    """Reruns lrd.cifar_tail (20 random half-splits of each image's votes, a few seconds) and checks the
    numbers chapter 5 prints: on the held-out votes that land on classes without a vote in the other
    half, the confusion tail gives 1.41 [1.34, 1.49] (disagreement images) and 1.67 [1.62, 1.72]
    (near-unanimous) times the probability per vote of the flat tail (95% bootstrap over images), the
    best tail mass is about 0.9 votes on the disagreement images, and with the mass tuned for each
    shape the confusion tail wins in 20 of 20 splits in both groups."""
    import numpy as np
    from ..cifar_tail import run
    from ..paths import CODE
    T = run(np.load(CODE / 'data' / 'cifar10h-counts.npy'))
    got = {g: (round(T[g]['shape_ratio'], 2), [round(x, 2) for x in T[g]['shape_ratio_ci95']]) for g in ('D', 'U')}
    wins = {g: (T[g]['shape_conf_wins'], T[g]['loss_conf_wins']) for g in ('D', 'U')}
    ok = (got == dict(D=(1.41, [1.34, 1.49]), U=(1.67, [1.62, 1.72])) and round(T['D']['mass_conf'], 1) == 0.9
          and all(w == (20, 20) for w in wins.values()))
    return Result(passed=bool(ok), summary=f'per-vote probability ratio confusion/flat {got}; tuned mass (D) '
                                           f'{T["D"]["mass_conf"]:.2f}; confusion wins {wins} of 20 splits')


@check('X5.5', 'chapter 5: the family under the tail estimated from held-out votes, against tail_main.json',
       'sec:shr-real')
def x5_5():
    """Reads cifar10h/tail_main.json and cifar10h/sensitivity.json (exploratory runs) and checks the numbers
    chapter 5 prints for the truth with 0.9 pseudo-votes on the unvoted classes: the Euclidean member is
    the best member at every N on the disagreement images, its ratio to oracle shrinkage is 1.011 at
    N = 8, 0.976 [0.972, 0.980] at 32 and 0.959 [0.956, 0.963] at 256, below 0.98 from 32 on; the
    bootstrap coverage radius loses to add-one-half and Hausser-Strimmer; the tail share is
    1.7% against a Good-Turing 1.9% (1.1% near-unanimous); the upper scenario (1.8) peaks at 6.1%; the
    near-unanimous gain reaches 9.8% (best member); the slopes are -0.94, -0.78, -0.80."""
    import json
    from ..paths import CODE
    S = json.load(open(CODE / 'cifar10h' / 'tail_main.json'))
    V = json.load(open(CODE / 'cifar10h' / 'sensitivity.json'))
    T, T2 = S['m=0.9'], S['m=1.8']
    D, U = T['D'], T['U']
    names = ['r=1', 'r=2', 'r=inf']
    best_is_euclid = all(min(names, key=lambda m: D[m]['ratio'][i]) == 'r=2' for i in range(6))
    e = D['r=2']
    nums = (round(e['ratio'][0], 3), round(e['ratio'][2], 3), [round(x, 3) for x in e['ci90'][2]],
            round(e['ratio'][5], 3), [round(x, 3) for x in e['ci90'][5]])
    below = all(r < 0.98 for r in e['ratio'][2:])
    boot_loses = all(r['mean_diff'] > 0 for k in ('kt', 'hs') for r in D['bootstrap_radius'][f'r=2 at bootstrap radius - {k}'])
    shares = (round(100 * T['tail_share']['D'], 1), round(100 * T['good_turing']['D'], 1), round(100 * T['good_turing']['U'], 1))
    upper = round(100 * (1 - min(T2['D']['r=2']['ratio'])), 1)
    unanim = round(100 * (1 - min(min(U[m]['ratio']) for m in names)), 1)
    slopes = [round(V['conftail=0.9']['D'][m]['slope_16_256'], 2) for m in names]
    ok = (best_is_euclid and nums == (1.011, 0.976, [0.972, 0.98], 0.959, [0.956, 0.963]) and below
          and boot_loses and shares == (1.7, 1.9, 1.1) and upper == 6.1 and unanim == 9.8
          and slopes == [-0.94, -0.78, -0.8])
    return Result(passed=bool(ok), summary=f'Euclidean best at every N {best_is_euclid}; ratios {nums}; '
                                           f'bootstrap radius loses {boot_loses}; shares {shares} %; upper '
                                           f'{upper} %; near-unanimous {unanim} %; slopes {slopes}')


@check('X5.6', 'chapter 5: a radius chosen from held-out votes, against practical.json', 'sec:shr-real')
def x5_6():
    """Reads cifar10h/practical.json (cifar10h/practical.py: one radius or weight per dataset and N,
    chosen by the log-loss on held-out votes within each image, two folds) and checks the numbers
    chapter 5 prints for the disagreement images: under the estimated tail the Euclidean member gains
    4.7% (64 votes) and 3.8% (128) over shrinkage chosen the same way and is 2.5% to 14.5% worse up to 32
    votes; on the vote shares it is worse at four of the six N; shrinkage chosen this way beats
    add-one-half by 33% to 55% on the vote shares and by 6% to 41% up to 128 votes under the tail."""
    import json
    from ..paths import CODE
    S = json.load(open(CODE / 'cifar10h' / 'practical.json'))
    T, V = S['conftail=0.9']['D'], S['votes']['D']
    e = T['r=2 / shrink']['ratio']
    gains = (round(100 * (1 - e[3]), 1), round(100 * (1 - e[4]), 1))
    worse = (round(100 * (min(e[:3]) - 1), 1), round(100 * (max(e[:3]) - 1), 1))
    votes_worse = sum(x > 1 for x in V['r=2 / shrink']['ratio'])
    kt_v = (round(100 * (1 - max(V['shrink / kt']['ratio']))), round(100 * (1 - min(V['shrink / kt']['ratio']))))
    kt_t = (round(100 * (1 - max(T['shrink / kt']['ratio'][:5]))), round(100 * (1 - min(T['shrink / kt']['ratio'][:5]))))
    ok = gains == (4.7, 3.8) and worse == (2.5, 14.5) and votes_worse == 4 and kt_v == (33, 55) and kt_t == (6, 41)
    return Result(passed=bool(ok), summary=f'tail: Euclidean gains {gains} % at 64/128, worse {worse} % up to 32; votes: '
                                           f'worse at {votes_worse}/6 N; shrinkage beats add-one-half by {kt_v} % '
                                           f'(votes) and {kt_t} % (tail, N <= 128)')


@check('X7.1', 'chapter 7: the guarantee on the running example (Table 7.1) and the one-hot illustration',
       'tab:guarantee')
def x7_1():
    """At a tenth of each member's saturation radius: the average and exact worst-case log-loss of
    predicting p_hat and of the robust prediction, to the printed 3 decimals; the worst case equals the
    bound (tight) for both, equals H(x*) for x*, and x* has the smaller worst case.  One-hot (cat label,
    l1 ball, eps = 0.2): cat-first prediction tight at 0.712, dog-first exact 1.314 < bound 1.354."""
    from ..core import D
    table = {1: (0.025, 1.261, 1.215, 1.254), 2: (0.031, 1.245, 1.210, 1.243), np.inf: (0.050, 1.248, 1.211, 1.245)}
    ok = True; details = []
    nominal = float(PHAT @ -np.log(PHAT))
    for r in MEMBERS:
        eps = 0.1 * saturation_radius(PHAT, r); rs = dual(r)
        xs = solve(PHAT, eps, r)
        w_p = worst_case(PHAT, -np.log(PHAT), eps, rs); b_p = nominal + eps * D(-np.log(PHAT), r)
        w_x = worst_case(PHAT, -np.log(xs), eps, rs); b_x = float(PHAT @ -np.log(xs)) + eps * D(-np.log(xs), r)
        avg_x = float(PHAT @ -np.log(xs))
        row = (round(eps, 3), round(w_p, 3), round(avg_x, 3), round(w_x, 3))
        rok = (row == table[r] and abs(w_p - b_p) < SOLVER_TOL and abs(w_x - b_x) < SOLVER_TOL
               and abs(w_x - entropy(xs)) < SOLVER_TOL and w_x < w_p and round(nominal, 3) == 1.208)
        ok &= rok
        details.append(f'r={r}: eps {eps:.5f}; p_hat avg {nominal:.5f} worst {w_p:.5f}; x* avg {avg_x:.5f} '
                       f'worst {w_x:.5f}; ok={rok}')
    e = np.eye(4)[0]
    cat = np.array([.6, .2, .12, .08]); dog = np.array([.3, .45, .15, .10])
    wc, bc = worst_case(e, -np.log(cat), 0.2, 1), -np.log(cat[0]) + 0.2 * D(-np.log(cat), np.inf)
    wd, bd = worst_case(e, -np.log(dog), 0.2, 1), -np.log(dog[0]) + 0.2 * D(-np.log(dog), np.inf)
    oh = (round(-np.log(cat[0]), 3) == 0.511 and round(wc, 3) == 0.712 and abs(wc - bc) < SOLVER_TOL
          and round(-np.log(dog[0]), 3) == 1.204 and round(wd, 3) == 1.314 and round(bd, 3) == 1.354)
    ok &= oh
    details.append(f'one-hot: cat-first exact {wc:.4f} bound {bc:.4f}; dog-first exact {wd:.4f} bound {bd:.4f}; ok={oh}')
    return Result(passed=bool(ok), summary='Table 7.1 and the one-hot illustration reproduced' if ok else 'mismatch',
                  details=details)
