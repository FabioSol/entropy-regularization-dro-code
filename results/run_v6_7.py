"""Run check V6.7 once and cache its data for chapter 4's convergence figure (lrd.figures.fig_rate_constant)."""
import json
import numpy as np
from lrd.checks.calibration import v6_7

if __name__ == '__main__':
    res = v6_7()
    key = lambda r: 'inf' if r == np.inf else str(r)
    curves = {f'{si}|{key(r)}': {k: (np.asarray(v).tolist() if hasattr(v, '__len__') else v) for k, v in d.items()}
              for (si, r), d in res.data['curves'].items()}
    json.dump(dict(passed=bool(res.passed), summary=res.summary, Ns=list(res.data['Ns']),
                   sources=res.data['sources'], curves=curves), open('results/v6_7.json', 'w'), indent=1)
    print(res.report())
