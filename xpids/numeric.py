"""Small numpy helpers shared by the learned models."""

from __future__ import annotations

import numpy as np


def scatter_add(target: np.ndarray, index: np.ndarray, values: np.ndarray) -> None:
    """Add row ``values[k]`` to ``target[index[k]]`` in place, accumulating repeated indices.

    Equivalent to ``np.add.at(target, index, values)`` for 2-D arrays, but
    sums rows that share an index with one sort and ``np.add.reduceat``,
    which is much faster than ``np.add.at`` for many rows.
    """
    if len(index) == 0:
        return
    order = np.argsort(index, kind="stable")
    unique, starts = np.unique(index[order], return_index=True)
    target[unique] += np.add.reduceat(values[order], starts, axis=0)
