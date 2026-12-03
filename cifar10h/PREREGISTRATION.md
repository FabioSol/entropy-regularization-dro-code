# CIFAR-10H: the radius on real label distributions (pre-registration)

Written and committed **before any estimator, radius or baseline was run on these data**,
2026-11-24. The only things looked at beforehand are listed in "What we looked at" below. Every
prediction is reported in the thesis whatever its outcome. Changes after this commit go in
"Deviations" with a reason and a date.

## Question

The thesis answers two estimation questions on synthetic sources (chapters 4 and 5):
- **Q1.** Is the confidence radius right for estimation? Answer: no; the best radius shrinks like
  1/N, not 1/√N.
- **Q2.** At its best radius, does the family beat tuned shrinkage toward uniform? Answer: no.

Here we ask whether the same answers hold when the true label distributions are real ones: the
distributions of human votes on CIFAR-10 test images.

**This is not a test of the rate theorem (Prop 6.4 in v2).** The theorem needs a true
distribution with every class positive. Only 3 of the 10,000 CIFAR-10H rows have all ten classes
voted. So this experiment asks whether the qualitative conclusions carry over to real
distributions with zeros, where the theorem does not apply. The constant c_r(p) is undefined there
(it divides by p_i), so we make no constant comparison.

## Data

- **Source.** Peterson, Battleday, Griffiths and Russakovsky, "Human uncertainty makes
  classification more robust", ICCV 2019. The file is `cifar10h-counts.npy` from
  github.com/jcpeterson/cifar-10h (CC BY-NC-SA 4.0), stored in `code/data/` with its licence.
  - sha256: `9b36b4550349af56c79083356312eb4af856cc5fd3caf1f669d40b9d0bbb69ff`
  - contents: a 10,000 × 10 matrix of vote counts, 47 to 63 votes per image (median 51)
- **Truth.** For image j, the truth is p_j = counts_j / total_j, the distribution of its annotator
  population.
- **Sampling.** Training labels are N votes drawn **with replacement** from p_j, so p̂ is
  multinomial, exactly the setting of the theory. We score with the exact error KL(p_j ‖ x).
- **Why not held-out votes.** We considered training on N of the image's own votes and scoring on
  the rest, and rejected it. That is sampling without replacement from about 51 votes, so the
  held-out votes are shifted away from the training votes, and the score favours shrinkage.

## What we looked at

Only the shape of the data, to fix the design:
- votes per image: min 47, median 51, max 63
- top-class share of p_j: quantiles 0.868, 0.96, 0.981, 1, 1 at 10%, 25%, 50%, 75%, 90%
- number of images with top-class share below 0.9, 0.8, 0.7 and 0.6: 1211, 603, 327, 172
- number of voted classes per image: 4393 images with one class, 3322 with two, 1334 with three,
  570 with four, and 381 with five or more

We also timed the solvers on synthetic sparse nominals. No estimator was evaluated on CIFAR-10H.

## Design

**Strata,** by the top-class share of p_j:
- **D (disagreement):** top share < 0.9. All 1211 images. Inside D we also report **D+** (top share
  < 0.7, 327 images) as a sub-group, with no separate predictions.
- **U (near-unanimous):** top share ≥ 0.9. 500 images drawn uniformly, `default_rng(0)`.

**Sample sizes:** N ∈ {8, 16, 32, 64, 128, 256}, with 4 draws per image per N. One generator,
`default_rng(2026)`, iterated in the order image, then N, then draw. All arms are scored on the
same draws (common random numbers).

**Arms:**
- **The three members**, r ∈ {1, 2, ∞}, on the radius grid ε ∈ geomspace(1e-4, 1, 25).
  - r = ∞ uses the Ho–Yeung closed form (`lrd.checks.path.ho_yeung`).
  - r = 1 uses the box-clip closed form (`lrd.checks.path.box_clip`).
  - r = 2 uses `lrd.solver.solve`.
- **Uniform shrinkage** (1−β)p̂ + βu, on β ∈ {0} ∪ geomspace(1e-4, 1, 25).
- **Add-one-half (KT):** (counts + 1/2) / (N + 5).
- **Hausser–Strimmer** (`lrd.checks.calibration.hausser_strimmer`).
- **Plug-in p̂.** Reported as the share of draws with infinite error.

**Risk.** R_S(arm, N) is the mean of KL(p_j ‖ x), in nats, over images in stratum S and over
draws.

**Best radius.** ε*_S(N) is the minimiser of R_S over the grid, refined by a parabola in log ε as
in V6.6. There is one radius per stratum, as a practitioner would use one setting for a dataset.
A minimiser on the grid edge is reported as censored. Oracle shrinkage β*_S(N) is defined the
same way.

**Confidence radius, two versions:**
1. **Exact (for Q1):** ε_cert,j(N) = E‖p̂ − p_j‖_{r*}, by Monte Carlo with 2000 draws from the known
   p_j. Each image uses its own radius.
2. **Practical (for P4):** a parametric bootstrap from p̂ with 200 resamples, multiplier c = 1, as
   in the v2 coding experiment.

**Uncertainty.** We bootstrap over images (B = 1000, `default_rng(7)`) and give 90% intervals.
Comparisons are paired over the same images and draws.

## Gate (before the main run)

**G0.** The closed forms must match `lrd.solver.solve` on CIFAR-10H nominals: 100 images from D,
p̂ drawn at N ∈ {8, 64, 256}, and ε ∈ {1e-3, 1e-2, 0.1, 0.5}. The maximum absolute difference
must be below 1e-7 for each endpoint member. If either fails, that member uses the general solver.

## Predictions

Each prediction is reported as supported or not supported.

**P1 (Q1, scaling).** In D, for every member:
- the slope of log ε*_D(N) against log N over N ∈ {16, …, 256} is steeper than −1/2, meaning the
  upper end of its 90% bootstrap interval is below −0.5; and
- the slope of the mean exact confidence radius is within 0.05 of −1/2.

We expect a best-radius slope between −1.3 and −0.8.

**P2 (Q1, cost).** In D, for every member:
- using each image's exact confidence radius raises R by at least 10% over R at ε*_D, at N = 64;
  and
- that excess is larger at N = 256 than at N = 16.

**P3 (Q2).** In D, at every N, no member at its best radius beats oracle uniform shrinkage by more
than 2%. That is, R_member(ε*) ≥ 0.98 · R_shrink(β*).

**P4 (Q2, practical; exploratory, no direction predicted).** In D, compare each member at its
practical confidence radius with KT and with Hausser–Strimmer, using paired 90% intervals per N.
We state no direction. With many zero classes, add-one-half spends a lot of probability on classes
nobody voted for, so v2's synthetic result (the members lose to KT) may not transfer.

**P5 (strata).** At every N and in every member, ε*_U(N) < ε*_D(N). The near-unanimous truth sits
near a corner of the simplex, where pulling toward uniform costs more.

## Reporting

- Every P, with its numbers and intervals.
- One figure: the risk curve against ε at three N for D, in the style of Fig 1.2.
- One table per stratum.
- The thesis text states which predictions held. A prediction that fails is reported as a finding.

## Compute estimate

r = 2 dominates: (1211 + 500) images × 6 N × 4 draws × 25 radii ≈ 1.0 M solves, at about 3.4 ms
each on 8 processes, or about 8 minutes. Everything else takes seconds.

## Deviations

- **2026-11-24, before the main run: generators (a clarification, not a change).** The training
  draws follow the design exactly: one `default_rng(2026)`, iterated image, then N, then draw.
  They are drawn up front and passed to the parallel workers. The design did not fix the generators
  for the exact confidence radius (Monte Carlo) or for the practical one (bootstrap). Each image
  uses its own child of `SeedSequence(2027)` for both.
- **2026-11-24, before the main run: gate G0 passed.** The largest difference between solver and
  closed form was 4.1e-8 at r = 1 and 7.4e-9 at r = ∞, over 1200 cases each (`cifar10h/gate.py`).
