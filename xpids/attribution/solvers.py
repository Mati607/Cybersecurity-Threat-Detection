"""Linear solvers for inverse-Hessian-vector products.

Influence functions need ``(H + damping * I)^{-1} b`` for a symmetric
Hessian ``H``. Three solvers are provided behind one interface so that their
answers and costs can be compared on the same system:

* :attr:`Solver.DIRECT` factorises the dense matrix, which is exact and is
  affordable for the final layer of the classifier (a few hundred
  parameters);
* :attr:`Solver.CG` is the conjugate-gradient method, which needs only
  Hessian-vector products and converges in at most ``n`` steps on a
  positive-definite system of size ``n``;
* :attr:`Solver.LISSA` is the truncated Neumann series used by LiSSA
  (Agarwal et al., 2017) and by Koh and Liang (2017) for influence
  functions: with ``A = H + damping * I`` scaled so that its eigenvalues lie
  in ``(0, 1]``, ``A^{-1} b = sum_{j >= 0} (I - A)^j b``. The original
  method estimates the Hessian-vector products on random mini-batches; this
  implementation uses exact products, so it is deterministic and its only
  error is the truncation of the series.

CG and the Neumann series require ``H + damping * I`` to be positive
definite; :func:`solve` checks nothing about the spectrum, and callers
choose ``damping`` from :func:`extreme_eigenvalues`.

Not responsible for: building Hessians or gradients (see
:mod:`xpids.attribution.influence`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Tuple

import numpy as np

MatVec = Callable[[np.ndarray], np.ndarray]


class Solver(Enum):
    """How an inverse-Hessian-vector product is computed."""

    DIRECT = "direct"
    CG = "cg"
    LISSA = "lissa"


@dataclass(frozen=True)
class SolverConfig:
    """Solver choice and its iteration limits.

    ``tolerance`` is CG's relative residual at which it stops;
    ``max_iterations`` bounds CG steps (``0`` means the system size) and is
    the number of Neumann-series terms for LiSSA.
    """

    solver: Solver = Solver.DIRECT
    tolerance: float = 1e-10
    max_iterations: int = 0

    def __post_init__(self) -> None:
        if self.tolerance <= 0 or self.max_iterations < 0:
            raise ValueError("tolerance must be positive and max_iterations non-negative")


def damped(hessian: np.ndarray, damping: float) -> np.ndarray:
    """``hessian + damping * I``."""
    return hessian + damping * np.eye(len(hessian))


def extreme_eigenvalues(hessian: np.ndarray) -> Tuple[float, float]:
    """Smallest and largest eigenvalue of a symmetric matrix."""
    values = np.linalg.eigvalsh(hessian)
    return float(values[0]), float(values[-1])


def conjugate_gradient(matvec: MatVec, b: np.ndarray, tolerance: float = 1e-10, max_iterations: int = 0) -> np.ndarray:
    """Solve ``A x = b`` for symmetric positive-definite ``A`` given ``matvec(v) = A v``.

    Starts from zero and stops when the residual norm falls below
    ``tolerance`` times ``|b|`` or after ``max_iterations`` steps (the system
    size when ``0``).
    """
    x = np.zeros_like(b, dtype=float)
    residual = b.astype(float).copy()
    direction = residual.copy()
    squared = float(residual @ residual)
    limit = (tolerance * np.linalg.norm(b)) ** 2
    for _ in range(max_iterations or len(b)):
        if squared <= limit:
            break
        product = matvec(direction)
        step = squared / float(direction @ product)
        x += step * direction
        residual -= step * product
        updated = float(residual @ residual)
        direction = residual + (updated / squared) * direction
        squared = updated
    return x


def neumann_series(matvec: MatVec, b: np.ndarray, scale: float, terms: int) -> np.ndarray:
    """``terms`` terms of the Neumann series for ``A^{-1} b``, with ``A`` divided by ``scale``.

    The recursion ``x_0 = b``, ``x_{j+1} = b + x_j - A x_j / scale`` converges
    to ``scale * A^{-1} b`` when the eigenvalues of ``A`` lie in
    ``(0, scale]``; the result is divided by ``scale``. After ``terms``
    recursion steps the error in the eigen-direction with eigenvalue ``l`` is
    the factor ``(1 - l / scale) ** (terms + 1)`` of the exact answer.
    """
    x = b.astype(float).copy()
    for _ in range(terms):
        x = b + x - matvec(x) / scale
    return x / scale


def solve(hessian: np.ndarray, rhs: np.ndarray, damping: float, config: SolverConfig = SolverConfig()) -> np.ndarray:
    """``(hessian + damping * I)^{-1} rhs`` for a vector or for every column of a matrix ``rhs``."""
    matrix = damped(hessian, damping)
    if config.solver is Solver.DIRECT:
        return np.linalg.solve(matrix, rhs)
    columns = rhs.reshape(len(matrix), -1)
    if config.solver is Solver.CG:
        solved = [
            conjugate_gradient(matrix.__matmul__, column, config.tolerance, config.max_iterations)
            for column in columns.T
        ]
    else:
        scale = extreme_eigenvalues(matrix)[1]
        solved = [neumann_series(matrix.__matmul__, column, scale, config.max_iterations) for column in columns.T]
    return np.stack(solved, axis=1).reshape(rhs.shape)
