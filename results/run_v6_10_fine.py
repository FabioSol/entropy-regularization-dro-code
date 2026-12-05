"""Run the oracle comparison on a finer grid (lrd.fine_grid) and cache it for check X5.3 (C5.6).

Run from the repository root:  PYTHONPATH=. python results/run_v6_10_fine.py      (writes results/v6_10_fine.json)
"""
import json
import time

from lrd.fine_grid import run

if __name__ == '__main__':
    t = time.time()
    out = run()
    out = dict(minutes=(time.time() - t) / 60, **out)
    json.dump(out, open('results/v6_10_fine.json', 'w'), indent=1)
    print(f"{out['minutes']:.1f} min; wins > 2%: {out['wins_over_2pct']}/18; "
          f"ratio in [{out['ratio_min']:.3f}, {out['ratio_max']:.3f}]; edge minima: {out['any_edge']}")
