"""Held-out test of the tail of CIFAR-10H truths (lrd.cifar_tail; exploratory, 2026-12-05).

Run from the repository root:  PYTHONPATH=. python cifar10h/tail_check.py      (writes cifar10h/tail_check.json)
"""
import json
import time

import numpy as np

from lrd.cifar_tail import run

if __name__ == '__main__':
    t = time.time()
    out = run(np.load('data/cifar10h-counts.npy'))
    out['seconds'] = time.time() - t
    json.dump(out, open('cifar10h/tail_check.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
