"""Thesis-facing check IDs (v3, Appendix D) mapped to the registry IDs used in code.

The registry keeps its historical IDs (V*, X*), so stored results and test names stay stable. The thesis
cites the v3 IDs below, numbered by the chapter whose claim each check backs: C<chapter>.<k>, with
CA/CB/CC for Appendices A-C. Each entry is (thesis_id, registry_id, label of the claim in the thesis).

Checks not listed back content cut from v2 (V3.3 non-monotone center, V4.8 gap decay, V4.9 near-endpoint
gap), content cut from v3 in the scope pass of 2026-12-05 (V7.9 anisotropic classes and the prototype
rule, V3.10 Aitchison identity, V4.4 first breakpoints, V4.5 three-class path, V7.8 the margin-based label smoothing arm; formerly C6.8, C6.9, CB.2, CB.7, CB.8, CB.10), or are internal consistency tests (VB.2); they stay in
the code and the test suite.

    from lrd.checks.ids import run
    run('C4.3')          # runs registry check V6.2
"""
from . import REGISTRY

THESIS_IDS = [
    # Chapter 1
    ('C1.1', 'X1.1', 'sec:intro-literal'),
    ('C1.2', 'X1.2', 'fig:intro-rate'),
    # Chapter 3
    ('C3.1', 'X3.1', 'tab:landmarks'),
    ('C3.2', 'V3.2', 'eq:closedform'),
    ('C3.3', 'VB.1', 'cor:subgrad'),
    ('C3.4', 'V3.4', 'prop:wellposed'),
    ('C3.5', 'V3.6', 'prop:pathrelation'),
    ('C3.6', 'X3.2', 'tab:moves'),
    ('C3.7', 'V4.7', 'prop:nofusion'),
    ('C3.8', 'V3.7', 'prop:selfcert'),
    ('C3.9', 'V3.8', 'fig:paths'),
    ('C3.10', 'X3.3', 'tab:names'),
    # Chapter 4
    ('C4.1', 'V6.1', 'tab:kt'),
    ('C4.2', 'V6.1b', 'sec:rate-coding'),
    ('C4.3', 'V6.2', 'prop:rate'),
    ('C4.4', 'V6.3', 'prop:rate'),
    ('C4.5', 'V6.4', 'prop:rate'),
    ('C4.6', 'V6.7', 'fig:rateconst'),
    ('C4.7', 'V6.5', 'sec:rate-coverage'),
    ('C4.8', 'V6.12', 'sec:rate-coverage'),
    ('C4.9', 'V6.9', 'rem:local'),
    # Chapter 5
    ('C5.1', 'V6.10', 'fig:geom'),
    ('C5.2', 'V6.13', 'sec:shr-plugin'),
    ('C5.3', 'V6.8', 'sec:shr-where'),
    ('C5.4', 'X5.1', 'sec:shr-real'),
    ('C5.5', 'X5.2', 'sec:shr-real'),
    ('C5.6', 'X5.3', 'sec:shr-oracle'),
    ('C5.7', 'X5.4', 'sec:shr-real'),
    ('C5.8', 'X5.5', 'sec:shr-real'),
    ('C5.9', 'X5.6', 'sec:shr-real'),
    # Chapter 6
    ('C6.1', 'V7.1', 'eq:noise'),
    ('C6.2', 'V7.2', 'cor:noise'),
    ('C6.3', 'V7.3', 'sec:lab-path'),
    ('C6.4', 'V7.4', 'sec:lab-sweep'),
    ('C6.5', 'V7.5', 'tab:sweep'),
    ('C6.6', 'V7.6', 'sec:lab-sweep'),
    ('C6.7', 'V7.7', 'tab:strengths'),
    ('C6.10', 'V7.10', 'fig:sweep'),
    # Chapter 7
    ('C7.1', 'V5.1', 'sec:guar-valid'),
    ('C7.2', 'V5.3', 'prop:tightness'),
    ('C7.3', 'V5.5', 'prop:tightness'),
    ('C7.4', 'V5.4', 'prop:tightness'),
    ('C7.5', 'X7.1', 'tab:guarantee'),
    ('C7.6', 'V5.6', 'prop:onehot'),
    ('C7.7', 'V5.2', 'sec:guar-tight'),
    # Appendix A
    ('CA.1', 'V6.11', 'lem:hessian'),
    ('CA.2', 'V6.14', 'lem:remainder'),
    ('CA.3', 'V6.6', 'sec:rate-onset'),
    # Appendix B
    ('CB.1', 'V3.1', 'cor:centre'),
    ('CB.3', 'V3.5', 'obs:nonconvex'),
    ('CB.4', 'V4.1', 'lem:barrier'),
    ('CB.5', 'V4.2', 'sec:anat-endpoints'),
    ('CB.6', 'V4.3', 'sec:anat-endpoints'),
    ('CB.9', 'V4.6', 'sec:anat-endpoints'),
    ('CB.11', 'V3.9', 'prop:generalG'),
    ('CB.12', 'V5.7', 'prop:generalG'),
    # Appendix C
    ('CC.1', 'VA.1', 'app:kkt'),
]

TO_REGISTRY = {t: r for t, r, _ in THESIS_IDS}
TO_THESIS = {r: t for t, r, _ in THESIS_IDS}


def run(thesis_id, **kwargs):
    """Run the check behind a thesis ID (e.g. 'C4.3')."""
    return REGISTRY[TO_REGISTRY[thesis_id]](**kwargs)
