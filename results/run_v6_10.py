"""Run check V6.10 once and cache its per-setting ratios for chapter 5's Fig 5.1 (lrd.figures.fig_geom)."""
import json
from lrd.checks.calibration import v6_10

if __name__ == '__main__':
    res = v6_10()
    cells = [dict(n=n, alpha=a, N=N) for n in (4, 8) for a in (0.3, 1.0, 3.0) for N in (8, 32, 128)]
    for c, rt, hs in zip(cells, res.metrics['ratios'], res.metrics['hs_ratios']):
        c.update(ratio=float(rt), hs_ratio=float(hs))
    json.dump(dict(passed=bool(res.passed), summary=res.summary, cells=cells, details=res.details),
              open('results/v6_10.json', 'w'), indent=1)
    print(res.report())
