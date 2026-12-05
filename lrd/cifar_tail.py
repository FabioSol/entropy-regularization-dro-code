"""Which tail do CIFAR-10H votes support for classes nobody voted for: flat, or following confusions?

A held-out test that does not use any estimator.  Each image's votes are split at random into two
halves (A and B).  The classes with no vote in A form its unseen set.  Two tails spread extra
probability over the unseen classes:
  * flat: equally;
  * confusion: in proportion to the mean vote profile, computed from the A halves only, of all
    images with the same most common answer in A.
Scores, averaged over splits:
  * shape: the mean log-probability of the B votes that land on A-unseen classes, under each tail
    renormalised to the unseen set (the shape alone, no mass to tune);
  * tail-only truth: the held-out log-loss of all B votes under (c_A + m w) / (|A| + m), with w the
    tail and the mass m tuned per tail on a grid (so neither tail is favored by its mass).
  * an interval for the shape score: per-image log-probabilities summed over the splits, then a 95%
    bootstrap over images (the splits reuse the same images, so they show stability, not independent
    replications).
Used by cifar10h/tail_check.py (writes cifar10h/tail_check.json) and by check X5.4 (C5.7).
"""
import numpy as np

N_CLASSES = 10
MASSES = np.geomspace(0.01, 20, 60)


def run(counts, splits=20, seed=1, boot=2000):
    C = np.asarray(counts)
    D = (C / C.sum(1, keepdims=True)).max(1) < 0.9
    rng = np.random.default_rng(seed)
    acc = {g: dict(shape_flat=[], shape_conf=[], loss_flat=[], loss_conf=[], mass_flat=[], mass_conf=[])
           for g in ('D', 'U')}
    per_img = dict(flat=np.zeros(len(C)), conf=np.zeros(len(C)), votes=np.zeros(len(C)))
    for _ in range(splits):
        A = np.array([rng.multivariate_hypergeometric(c, c.sum() // 2) for c in C]); B = C - A
        PA = A / A.sum(1, keepdims=True); k = PA.argmax(1)
        Q = np.array([PA[k == j].mean(0) for j in range(N_CLASSES)])[k]
        un = A == 0
        wf = un / un.sum(1, keepdims=True).clip(1)
        wc = np.where(un, Q, 0.0); s = wc.sum(1, keepdims=True)
        wc = np.where(s > 0, wc / np.where(s > 0, s, 1), wf)
        Bu = np.where(un, B, 0)
        per_img['votes'] += Bu.sum(1)
        for name, w in (('flat', wf), ('conf', wc)):
            per_img[name] += (Bu * np.log(np.where(un, np.maximum(w, 1e-300), 1.0))).sum(1)
        for g, m in (('D', D), ('U', ~D)):
            nv = Bu[m].sum()
            for name, w in (('flat', wf), ('conf', wc)):
                lp = np.log(np.where(un[m], np.maximum(w[m], 1e-300), 1.0))
                acc[g][f'shape_{name}'].append(float((Bu[m] * lp).sum() / nv))
                a, b = A[m], B[m]
                loss, mass = min((float(-(b * np.log(np.maximum((a + t * w[m]) / (a.sum(1, keepdims=True) + t),
                                                               1e-300))).sum() / b.sum()), float(t)) for t in MASSES)
                acc[g][f'loss_{name}'].append(loss); acc[g][f'mass_{name}'].append(mass)
    out = dict(splits=splits, seed=seed)
    brng = np.random.default_rng(seed + 1)
    for g, d in acc.items():
        out[g] = dict(shape_flat=float(np.mean(d['shape_flat'])), shape_conf=float(np.mean(d['shape_conf'])),
                      shape_conf_wins=int(np.sum(np.array(d['shape_conf']) > np.array(d['shape_flat']))),
                      loss_flat=float(np.mean(d['loss_flat'])), loss_conf=float(np.mean(d['loss_conf'])),
                      loss_conf_wins=int(np.sum(np.array(d['loss_conf']) < np.array(d['loss_flat']))),
                      mass_flat=float(np.median(d['mass_flat'])), mass_conf=float(np.median(d['mass_conf'])))
        idx = np.flatnonzero(D if g == 'D' else ~D)
        f, c, v = per_img['flat'][idx], per_img['conf'][idx], per_img['votes'][idx]
        bs = []
        for _ in range(boot):
            b = brng.integers(0, len(idx), len(idx))
            bs.append(np.exp((c[b].sum() - f[b].sum()) / v[b].sum()))
        out[g]['shape_ratio'] = float(np.exp((c.sum() - f.sum()) / v.sum()))
        out[g]['shape_ratio_ci95'] = [float(q) for q in np.quantile(bs, [.025, .975])]
    return out
