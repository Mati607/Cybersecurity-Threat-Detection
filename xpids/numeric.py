"""Small numpy helpers shared by the learned models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScatterPlan:
    """The sort that groups equal entries of one index array, kept so that repeated scatters can reuse it."""

    order: np.ndarray
    unique: np.ndarray
    starts: np.ndarray

    @classmethod
    def build(cls, index: np.ndarray) -> "ScatterPlan":
        """Group the positions of ``index`` by value, in their original order within a group."""
        order = np.argsort(index, kind="stable")
        unique, starts = np.unique(index[order], return_index=True)
        return cls(order, unique, starts)

    def add(self, target: np.ndarray, values: np.ndarray) -> None:
        """Add row ``values[k]`` to ``target[index[k]]`` in place, accumulating repeated indices."""
        if len(self.order):
            target[self.unique] += np.add.reduceat(values[self.order], self.starts, axis=0)


def scatter_add(target: np.ndarray, index: np.ndarray, values: np.ndarray) -> None:
    """Add row ``values[k]`` to ``target[index[k]]`` in place, accumulating repeated indices.

    Equivalent to ``np.add.at(target, index, values)`` for 2-D arrays, but
    sums rows that share an index with one sort and ``np.add.reduceat``,
    which is much faster than ``np.add.at`` for many rows.
    """
    ScatterPlan.build(index).add(target, values)
