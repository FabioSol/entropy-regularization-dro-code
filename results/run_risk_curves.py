"""Fig 1.2's data (risk curves on the running example, r = 2), from the same function as check X1.2.

Run from the repository root:  PYTHONPATH=. python results/run_risk_curves.py   -> results/risk_curves.json
"""
import json

from lrd.checks.running_example import risk_curves

if __name__ == '__main__':
    d = risk_curves()
    out = dict(p=[.5, .25, .15, .10], r=d['r'], Ns=d['Ns'], draws=1000, grid=d['grid'],
               risk={str(N): v for N, v in d['risk'].items()}, cert={str(N): v for N, v in d['cert'].items()})
    json.dump(out, open('results/risk_curves.json', 'w'), indent=1)
