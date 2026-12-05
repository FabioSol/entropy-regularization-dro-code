# Entropy regularization as distributionally robust log-loss: code

Code accompanying the MSc thesis *Revisiting Entropy Regularization Through a Distributionally Robust
Reading* (ITESO, MSc in Data Science). Every computed number in the thesis is reproduced by a check in
`lrd/checks/`; Appendix D of the thesis lists them.

## Setup

Python 3.12.

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements-lock.txt

## Running

From the root of the repository (`pytest` finds the package through `pytest.ini`; scripts need
`PYTHONPATH=.`):

    pytest              # unit tests and fast checks, about two minutes
    pytest --runslow    # every check, about five hours on a laptop

A single check by its thesis identifier:

    from lrd.checks.ids import run
    run('C4.3')

The full verification index (Appendix D, Table D.1):

    PYTHONPATH=. python results/run_index.py        # writes results/index.json
    PYTHONPATH=. python results/make_index_tex.py   # writes results/appD_index.tex (or $LRD_INDEX_TEX)

Figures are written to `figures/`, or to the directory in `$LRD_FIGURES`.

## Layout

- `lrd/`: the package. Regularizer and center (`core.py`), DRO estimator (`solver.py`), exact worst
  case of nature's subproblem (`worst_case.py`), label-noise sweep (`noise_sweep.py`), figures
  (`figures.py`). The code indexes members by the exponent of the regularizer, q*, where the thesis
  uses the norm of the ball, q.
- `lrd/checks/`: the checks; `ids.py` maps thesis identifiers (C1.1, ...) to registry identifiers.
- `tests/`: unit tests and one test per check.
- `cifar10h/`: the preregistered CIFAR-10H study (preregistration, scripts, results, deviations).
- `results/`: scripts that cache the data of the slower figures and build the verification index.
- `data/`: CIFAR-10H vote counts (CC BY-NC-SA 4.0, see `data/README.md`).
- `noise_sweep.json`: the stored label-noise sweep (several hours to regenerate; check C6.10 confirms it).

## License

The code is released under the MIT License (`LICENSE`). The CIFAR-10H vote counts in `data/` are not
covered by it: they are distributed under CC BY-NC-SA 4.0 by their authors (`data/LICENSE.txt`).
