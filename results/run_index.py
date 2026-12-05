"""Run every check the thesis cites (lrd.checks.ids) and write the Appendix D verification index.

Run from the repository root:  PYTHONPATH=. python results/run_index.py   (about 90 min; slow checks included)
Writes results/index.json (ids, pass flag, one-line summary, seconds); results/make_index_tex.py
then turns it into the Appendix D table.
"""
import json, time, re
from lrd.checks.ids import THESIS_IDS
from lrd.checks import REGISTRY


def tex_escape(s):
    s = s.replace('\\', '/').replace('_', r'\_').replace('%', r'\%').replace('&', r'\&').replace('#', r'\#')
    s = s.replace('~', r'\textasciitilde{}').replace('^', r'\textasciicircum{}')
    return s


if __name__ == '__main__':
    rows = []
    for tid, rid, label in THESIS_IDS:
        t0 = time.time()
        try:
            res = REGISTRY[rid]()
            ok, summ = bool(res.passed), res.summary
        except Exception as e:  # recorded, not hidden
            ok, summ = False, f'ERROR {type(e).__name__}: {e}'
        rows.append(dict(thesis_id=tid, registry_id=rid, label=label, title=REGISTRY[rid].title,
                         passed=ok, summary=summ, seconds=round(time.time() - t0, 1)))
        print(f"{tid:6s} {rid:6s} {'PASS' if ok else 'FAIL'} {rows[-1]['seconds']:7.1f}s  {summ[:110]}", flush=True)
        json.dump(rows, open('results/index.json', 'w'), indent=1)
    print('ALL PASS' if all(r['passed'] for r in rows) else 'SOME FAILED', flush=True)
