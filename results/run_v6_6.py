"""Run check V6.6 once and cache its data for the figures (fig_rate, fig_ratio)."""
import json
import numpy as np
from lrd.checks.calibration import v6_6

if __name__ == '__main__':
    res = v6_6(B=200)
    key = lambda r: 'inf' if r == np.inf else str(r)
    d = res.data
    out = dict(passed=bool(res.passed), summary=res.summary, Ns=d['Ns'],
               cert={key(r): v for r, v in d['cert'].items()},
               star={key(r): v for r, v in d['star'].items()},
               star_band={key(r): v for r, v in d['star_band'].items()})
    json.dump(out, open('results/v6_6.json', 'w'), indent=1)
    print(res.summary, res.passed)
