# CIFAR-10H: results against the pre-registration

Run 2026-11-24. `run.py` took 16 min on 8 processes and wrote `results.npz` (22 MB, not committed;
rerun to regenerate). `analyze.py` produced `summary.json`. The pre-registration is commit a4081f9;
the gate and the generator clarification are commit 81a7e96. Both came before the main run.

Stratum D has 1211 images (top-class share below 0.9). Errors are KL(p ‖ x) in nats. The best
radius ε* is one radius per stratum.

## Verdicts

| | prediction | verdict |
|---|---|---|
| P1 | in D, the best radius falls faster than 1/√N; the confidence radius falls like 1/√N | **supported**, all members |
| P2 | the confidence radius costs ≥ 10% extra error at N = 64, more at 256 than at 16 | **supported**, all members |
| P3 | no member beats oracle uniform shrinkage by more than 2% | **supported** |
| P4 | exploratory: members at the practical confidence radius against KT and Hausser–Strimmer | see below |
| P5 | near-unanimous images (U) need a smaller best radius than D at every N | **not supported** for r = 1 and r = 2; supported for r = ∞ |

### P1. Scaling

**Slopes of log ε* against log N, over N = 16 to 256, with 90% bootstrap intervals:**

| member | best radius slope | interval | confidence radius slope |
|---|---|---|---|
| r = 1 | −1.79 | [−1.81, −1.77] | −0.503 |
| r = 2 | −2.00 | [−2.02, −1.98] | −0.501 |
| r = ∞ | −2.10 | [−2.24, −2.00] | −0.504 |

**Censoring.** At N = 256 the best radius for r = 1 and r = 2 sits at the bottom of the grid,
1e-4.
- The true best radius is therefore at most 1e-4, so the true slope is at least as steep as the one
  reported. That makes the verdict safe: the censoring runs in P1's favour.
- The magnitude of the slope is not reliable.
- **Post hoc (not pre-registered):** over the uncensored N = 16 to 128 the slopes are −1.65, −1.54
  and −1.48 for r = 1, 2, ∞. These are still steeper than −1.

**Why the slope is steeper than the theory's −1.** Real truths have zero classes, and the theorem
does not cover them. Moving probability onto a class nobody votes for costs error at first order
in ε, while the benefit is only of order ε/N. So the best radius collapses toward zero faster than
1/N.

### P2. Cost of the confidence radius

In D, the extra error of each image's exact confidence radius over the best single radius:

| N | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| r = 1 | +63% | +106% | +178% | **+293%** | +532% | +1194% |
| r = 2 | +34% | +54% | +89% | **+147%** | +267% | +608% |
| r = ∞ | +14% | +26% | +49% | **+90%** | +176% | +411% |

The cost is larger than on the synthetic four-class example (+39% to +72% at r = 2), and it grows
with N in every member.

**In U the picture differs at small N.** For near-unanimous images, each image's own confidence
radius beats the single best radius, by up to 14% at N ≤ 32. The per-image rule adapts: a
unanimous image gets a tiny radius. That advantage is gone by N = 64 (+26% for r = 2) and reverses
strongly by N = 256 (+337%).

### P3. Against tuned shrinkage

The ratio of the member's error at its best radius to oracle shrinkage's error at its best β, in D:
- r = 2: 1.022 to 1.002
- r = ∞: 1.026 to 0.999
- r = 1: 1.082 to 1.015

No member beats shrinkage by more than 2%. The members are slightly worse at almost every N; the
one exception, r = ∞ at N = 256, is ahead by 0.1%.

### P4. Practical radius (exploratory)

Paired differences in D, at the bootstrap confidence radius (c = 1). Positive means the member is
worse.
- **Against Hausser–Strimmer:** every member is worse at every N. All 90% intervals lie above zero,
  with differences of +0.006 to +0.16 nats. This is computed on the draws where Hausser–Strimmer is
  finite; it is infinite on 18% of draws at N = 8, 5% at N = 16, and none from N = 32 on.
- **Against add-one-half (KT):**
  - r = 1 and r = 2 are worse at every N.
  - r = ∞ is better at N ≤ 32 (−0.12 nats at N = 8). Add-one-half spends probability on ten classes
    when most truths use two or three. From N = 64 on, r = ∞ is worse.

### P5. Strata (not supported)

At N = 8, 16 and 32 the near-unanimous stratum needs a smaller radius, as predicted, in every
member. From N = 64 on, the two strata's best radii are about equal for r = 1 and r = 2, with U
slightly larger at N = 64 and 128, and both strata sit at the grid edge at N = 256. Only r = ∞ keeps
the predicted order at every N.

**Reading.** In both strata the best radius collapses toward zero once N is large, for the reason
given under P1. So the difference between strata matters only at small N.

## What this adds to the thesis

On real human label distributions, both estimation answers hold, and more strongly than on
synthetic sources:
- **Q1.** The confidence radius is too large, and it costs 90% to 290% extra error at 64 labels.
  The best radius falls faster than 1/N.
- **Q2.** The family ties tuned shrinkage at best, and loses to Hausser–Strimmer at a practical
  radius.

Two findings were not predicted, and the thesis should state both:
1. The best radius falls faster than 1/N, because real truths have zero classes. This is outside
   the theorem.
2. P5 failed beyond small samples.

**Placement.** A section "On real labels" in chapter 5, or at the end of chapter 4, with one figure:
risk curves in D at three sample sizes, in the style of Fig 1.2. For any panel where the best radius
is censored, the caption must say so.

## Erratum (2026-11-24, after an adversarial review)

- **P5 for r = 2 was misdescribed above.** "U slightly larger at N = 64 and 128" holds for r = 1 only.
  For r = 2, ε*_U < ε*_D at every N where the best radius is not censored (64: 0.0030 vs 0.0048;
  128: 0.00079 vs 0.00122). The only "failure" is the tie at N = 256, where both strata sit at the
  grid floor. The verdict stands: P5 is not supported as stated ("every N, every member"). But it
  genuinely fails only for r = 1 at N = 64 and 128; for r = 2 it fails only through censoring.
- **The thesis reports both slope ranges for P1:** the pre-registered N = 16 to 256 (−1.79, −2.00,
  −2.10) and the post-hoc N = 16 to 128 (−1.65, −1.54, −1.48). It also states that the
  pre-registered expectation (−1.3 to −0.8) was missed.
- **Two caveats the thesis now states:**
  - The design is semi-synthetic: the truths are real, the sampling is simulated, and N = 256
    exceeds the ~51 actual votes.
  - Zero-vote classes are zeros of the truth *as defined*, not necessarily true zeros. So the
    faster-than-1/N finding partly reflects the definition of the truth.

## Sensitivity analysis (2026-12-04, exploratory, not pre-registered)

Asked for by an external review: the vote-share truth has zero classes, which Proposition 4.1
excludes, and the best radius at N = 256 was censored at the grid floor. `sensitivity.py` reruns the
study on the same images with the radius and shrinkage grids extended to 1e-7 (43 points) and four
truths. The vote-share truth reuses the pre-registered draws exactly; the others are drawn the same
way. The bootstrap radius (P4) is not recomputed. Output: `sensitivity.json`. About 11 min per truth
on 8 processes.

| truth | definition |
|---|---|
| votes | vote shares, as pre-registered |
| a=0.1, a=0.5 | (c + a) / (votes + 10 a): a flat tail of equal small probabilities on classes without votes |
| conf | (c + 5 m_k) / (votes + 5), m_k the mean vote profile of all images whose top class is k: the tail follows annotator confusions |

**Stratum D (1211 images), box / Euclidean / l1 (code r = 1, 2, inf):**

| truth | slope of ε*, N = 16-256 | coverage excess at N = 64 | best member / oracle shrinkage, range over N |
|---|---|---|---|
| votes | −2.22, −2.16, −2.10 | +293%, +147%, +90% | 1.001-1.082, 1.000-1.022, 0.999-1.026 |
| a=0.1 | −0.83, −0.70, −0.69 | +271%, +116%, +80% | 0.890-1.068, 0.922-1.013, 0.878-1.037 |
| a=0.5 | −0.61, −0.56, −0.61 | +185%, +50%, +54% | 0.765-1.026, 0.820-0.975, 0.719-1.074 |
| conf | −1.32, −1.23, −1.19 | +283%, +137%, +85% | 1.022-1.085, 1.004-1.021, 1.004-1.031 |

In stratum U the flat tails favor the members more (ratio down to 0.363 for the box at a=0.5); with
the confusion tail U's ratios lie in 0.977-1.050.

**Readings.**
- Extended grid, vote truth: no censoring remains. At N = 256 the coverage excess is +1226% (box)
  and +610% (Euclidean), against the censored +1194% and +608%. For P5, the Euclidean member at
  N = 256 now fails too (U 6.57e-5 vs D 5.62e-5); the tie reported in the erratum was censoring.
- P2 (coverage radius too large) holds under every truth: +50% to +293% at N = 64 in D.
- P1's faster-than-1/N slope is a property of the zero-class truth. With positive tails the slope is
  −1.2 to −1.3 (confusion tail) or −0.6 to −0.8 (flat tail; N ≤ 256 is far from the asymptotic
  regime N ≫ 1/min p).
- P3 holds for the vote and confusion truths and fails for flat tails, where the members beat tuned
  shrinkage by up to 28% in D and 64% in U. A flat tail matches the box and l1 estimators, which
  raise every unseen class to a common floor and take mass from the largest classes.

## Held-out test of the tail (2026-12-05, exploratory)

The sensitivity analysis made the answer to P3 depend on the tail, and the judgment that the
confusion tail is the more plausible truth came after those results. To test it on evidence that
involves no estimator, `tail_check.py` (lrd.cifar_tail) splits each image's votes at random into two
halves, 20 times, and asks which tail built from half A better predicts the half-B votes that land on
classes with no vote in A. Output: `tail_check.json`; check X5.4 (C5.7) recomputes it.

| group | log-prob per unseen-class vote, flat / confusion | ratio | tuned tail-only held-out log-loss, flat / confusion | confusion better |
|---|---|---|---|---|
| D | −1.917 / −1.572 | 1.4× | 0.8098 / 0.7984 | 20/20 splits (both scores) |
| U | −2.149 / −1.637 | 1.7× | 0.1316 / 0.1248 | 20/20 splits (both scores) |

The tuned tail mass is about 0.9 votes (D) and 0.3 (U) out of ~25. The votes favor a tail that
follows the confusions, under which P3 holds on D. They do not validate the exact confusion truth of
`sensitivity.py`, which also spreads its pseudo-votes over the voted classes.

## The family under the estimated tail (2026-12-05, exploratory)

A review noticed that the `conf` truth of the sensitivity analysis carries a tail of about 0.2% of the
probability, a tenth of the mass that best predicts held-out votes (`tail_check.py`: about 0.9
pseudo-votes; 1.7% of the probability on the disagreement images, against a Good-Turing estimate of
1.9%). The flat-versus-confusion contrast above was therefore mainly a contrast in mass.
`sensitivity.py` adds `conftail=0.9` (central, fixed by the held-out votes before any comparison of DRO
with shrinkage) and `conftail=1.8` (upper scenario), m pseudo-votes on the unvoted classes only, in the
confusion shape. `tail_main.py` reruns both with per-image results kept, for 90% intervals over images
and a practical comparison. Output: `tail_main.json`; check X5.5 (C5.8).

Stratum D, m = 0.9, Euclidean member (best member at every N) over oracle shrinkage:

| N | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| ratio | 1.011 | 0.992 | 0.976 | 0.965 | 0.963 | 0.959 |
| 90% interval | [1.006, 1.016] | [0.987, 0.998] | [0.972, 0.980] | [0.961, 0.968] | [0.959, 0.967] | [0.956, 0.963] |

- **P3 fails under this truth** from N = 32 on (Euclidean ~4% better; up to 6.1% at m = 1.8). In U the
  best member gains up to 9.8%, but Good-Turing supports a lighter tail there (1.1% vs the assumed 1.7%).
- **Practical:** with radius and weight cross-fitted over images (chosen on one half, scored on the
  other, 50 halvings), the Euclidean member still beats shrinkage (0.958 at N = 256), and both beat
  add-one-half (ratio 0.60-0.92) and Hausser-Strimmer (0.72-0.85). Each image's bootstrap coverage
  radius still loses to both.
- **Slopes** of ε* are −0.94, −0.78, −0.80 (box, Euclidean, l1), inside the expected range; this does
  not turn the pre-registered miss into a hit.
- Results at N = 128 and 256 exceed the ~51 votes behind each truth and rest most on the tail assumption.

## A radius chosen from held-out votes (2026-12-06, exploratory)

A review pointed out that the cross-fitted comparison of `tail_main.py` chooses the radius by excess
risk against the truth, an oracle at the dataset level. `practical.py` chooses one radius (members) or
weight (shrinkage) per group and N by the log-loss on held-out votes within each image (two folds),
then scores the full-sample fit against the truth; 90% intervals over images re-choose both. Output:
`practical.json`; check X5.6 (C5.9).

Stratum D, Euclidean member over shrinkage chosen the same way:

| truth | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| vote shares | 1.027 | 1.056 | 1.069 | 0.995 | 1.018 | 0.948 [0.944, 1.027] |
| estimated tail (0.9) | 1.145 | 1.025 | 1.042 | 0.953 | 0.962 | 0.991 |

- The oracle gain of the Euclidean member (2-4% from 32 votes) survives only at 64 and 128 votes under
  the estimated tail and not on the vote shares.
- Shrinkage with one weight chosen this way beats add-one-half by 33-55% (vote shares) and by 6-41% up
  to 128 votes under the tail (add-one-half is 3.7% better at 256). Against Hausser-Strimmer it is mixed
  on the vote shares (0.95-1.08) and 10-19% better under the tail.
- Two folds tune on half-size samples, which favors larger radii and weights for both methods alike.
