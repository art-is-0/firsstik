"""
Caching, grid-search selection, and heatmap annotation helpers.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def cachedArrays(cachePath, computeFn, rerun=False):
    """
    Load a dict of NumPy arrays from .npz, or compute and save them if missing.
    Ported from Project 2's cached_arrays helper.
    """
    cachePath = Path(cachePath)
    if rerun or not cachePath.exists():
        cachePath.parent.mkdir(parents=True, exist_ok=True)
        arrays = computeFn()
        np.savez_compressed(cachePath, **arrays)
        return arrays
    with np.load(cachePath, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def bestCell(values, smallest=False, **axes):
    """
    Return the best value, index tuple, and axis values in a grid search array.
    Ported from Project 2's best_cell helper (defaulting to maximizing F1)
    
    No modifications yet; need to verify on grid search outputs.
    """
    worst = np.inf if smallest else -np.inf
    masked = np.where(np.isfinite(values), values, worst)
    index = np.unravel_index(
        np.argmin(masked) if smallest else np.argmax(masked), values.shape
    )
    best = {"value": float(values[index]), "index": index}
    for dim, (name, axisValues) in zip(index, axes.items()):
        best[name] = axisValues[dim]
    return best
    

def heatmapMarks(ax, withinOneSe, bestIndex=None):
    """
    Highlight cells within 1 SE (dotted) and the best cell (cyan) on a heatmap.
    Ported from Project 2's heatmap_marks.
    
    No modifications yet; need to verify alignment with imshow cell boundaries
    """
    for row, col in zip(*np.where(withinOneSe)):
        ax.add_patch(
            Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, ec="0.25",
                          ls=":", lw=0.9)
        )
    if bestIndex is not None:
        ax.add_patch(
            Rectangle((bestIndex[1] - 0.5, bestIndex[0] - 0.5), 1, 1,
                      fill=False, ec="cyan", lw=1.6)
        )