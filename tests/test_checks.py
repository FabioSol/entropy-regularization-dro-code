"""Every check in Appendix C passes.  This is the one command that confirms every
number quoted in the thesis still reproduces:

    pytest tests/test_checks.py --runslow
"""
import pytest

from lrd.checks import REGISTRY

CASES = [pytest.param(c, id=cid, marks=[pytest.mark.slow] if c.slow else [])
         for cid, c in REGISTRY.items()]


@pytest.mark.parametrize('chk', CASES)
def test_check_passes(chk):
    res = chk()
    assert res.passed, '\n' + res.report()


def test_registry_covers_appendix_c():
    expected = ({f'V3.{i}' for i in range(1, 11)} | {f'V4.{i}' for i in range(1, 10)}
                | {f'V5.{i}' for i in range(1, 8)} | {f'V6.{i}' for i in range(1, 15)} | {'V6.1b'}
                | {f'V7.{i}' for i in range(1, 11)} | {'VA.1', 'VB.1', 'VB.2'}
                | {'X1.1', 'X1.2', 'X3.1', 'X3.2', 'X3.3', 'X5.1', 'X5.2', 'X5.3', 'X5.4', 'X5.5', 'X5.6', 'X7.1'})   # v3 running-example checks
    assert set(REGISTRY) == expected


def test_result_report_names_the_check():
    res = REGISTRY['V3.3']()
    assert res.id == 'V3.3' and res.report().startswith('PASS  V3.3')


def test_thesis_ids_map_to_registry():
    """Every v3 thesis ID (Appendix D) points to a registered check, each check at most once."""
    from lrd.checks.ids import THESIS_IDS
    tids = [t for t, _, _ in THESIS_IDS]; rids = [r for _, r, _ in THESIS_IDS]
    assert len(set(tids)) == len(tids) and len(set(rids)) == len(rids)
    assert set(rids) <= set(REGISTRY)
