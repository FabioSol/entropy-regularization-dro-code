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
Used by cifar10h/tail_check.py (writes cifar10h/tail_check.json) and by check X5.4 (C5.7).
"""
import numpy as np

N_CLASSES = 10
MASSES = np.geomspace(0.01, 20, 60)


def run(counts, splits=20, seed=1):
    C = np.asarray(counts)
    D = (C / C.sum(1, keepdims=True)).max(1) < 0.9
    rng = np.random.default_rng(seed)
    acc = {g: dict(shape_flat=[], shape_conf=[], loss_flat=[], loss_conf=[], mass_flat=[], mass_conf=[])
           for g in ('D', 'U')}
    for _ in range(splits):
        A = np.array([rng.multivariate_hypergeometric(c, c.sum() // 2) for c in C]); B = C - A
        PA = A / A.sum(1, keepdims=True); k = PA.argmax(1)
        Q = np.array([PA[k == j].mean(0) for j in range(N_CLASSES)])[k]
        un = A == 0
        wf = un / un.sum(1, keepdims=True).clip(1)
        wc = np.where(un, Q, 0.0); s = wc.sum(1, keepdims=True)
        wc = np.where(s > 0, wc / np.where(s > 0, s, 1), wf)
        Bu = np.where(un, B, 0)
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
    for g, d in acc.items():
        out[g] = dict(shape_flat=float(np.mean(d['shape_flat'])), shape_conf=float(np.mean(d['shape_conf'])),
                      shape_conf_wins=int(np.sum(np.array(d['shape_conf']) > np.array(d['shape_flat']))),
                      loss_flat=float(np.mean(d['loss_flat'])), loss_conf=float(np.mean(d['loss_conf'])),
                      loss_conf_wins=int(np.sum(np.array(d['loss_conf']) < np.array(d['loss_flat']))),
                      mass_flat=float(np.median(d['mass_flat'])), mass_conf=float(np.median(d['mass_conf'])))
    return out
