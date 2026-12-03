"""Filesystem locations, resolved from this file so nothing depends on the cwd.

Figures are written to ./figures by default. Set LRD_FIGURES to write them elsewhere, for example
into the figures folder of the thesis LaTeX project.
"""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
FIGURES = Path(os.environ.get('LRD_FIGURES', CODE / 'figures'))
NOISE_SWEEP_JSON = CODE / 'noise_sweep.json'


def figure(name):
    """Path of a figure, creating the figures directory if needed."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES / name
