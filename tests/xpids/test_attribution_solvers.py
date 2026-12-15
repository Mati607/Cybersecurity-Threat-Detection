"""Tests for the inverse-Hessian-vector-product solvers, with hand-computed systems."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.solvers import (  # noqa: E402
    Solver,
    SolverConfig,
    conjugate_gradient,
    damped,
    extreme_eigenvalues,
    neumann_series,
    solve,
)

# A = [[4, 1], [1, 3]], b = [1, 2]: det 11, A^{-1} b = [1/11, 7/11].
A = np.array([[4.0, 1.0], [1.0, 3.0]])
B = np.array([1.0, 2.0])
X = [1 / 11, 7 / 11]


def test_damped_adds_to_the_diagonal_only():
    assert damped(A, 0.5).tolist() == [[4.5, 1.0], [1.0, 3.5]]


def test_extreme_eigenvalues_by_hand():
    # [[2, 1], [1, 2]] has eigenvalues 1 and 3.
    assert extreme_eigenvalues(np.array([[2.0, 1.0], [1.0, 2.0]])) == pytest.approx((1.0, 3.0))


def test_conjugate_gradient_solves_a_two_by_two_system_in_two_steps():
    calls = []

    def matvec(v):
        calls.append(1)
        return A @ v

    assert conjugate_gradient(matvec, B) == pytest.approx(X, abs=1e-12)
    assert len(calls) == 2


def test_conjugate_gradient_first_step_by_hand():
    # x1 = (r.r / r.Ar) r with r = b: r.r = 5, Ab = [6, 7], r.Ar = 20, so x1 = b / 4.
    assert conjugate_gradient(A.__matmul__, B, max_iterations=1) == pytest.approx([0.25, 0.5])


def test_conjugate_gradient_returns_zero_for_a_zero_right_hand_side():
    assert conjugate_gradient(A.__matmul__, np.zeros(2)).tolist() == [0.0, 0.0]


def test_neumann_series_terms_by_hand_for_a_scalar():
    # A = 2, b = 1, scale = 4: x_j = sum_{i<=j} (1/2)^i, so 1, 1.5, 1.75, and the result is x_j / 4.
    two = lambda v: 2.0 * v  # noqa: E731
    one = np.array([1.0])
    assert neumann_series(two, one, 4.0, 0) == pytest.approx([0.25])
    assert neumann_series(two, one, 4.0, 1) == pytest.approx([0.375])
    assert neumann_series(two, one, 4.0, 2) == pytest.approx([0.4375])
    # The exact answer is 1/2 and the remaining error is (1 - 2/4)^(terms + 1) of it.
    assert 0.5 - neumann_series(two, one, 4.0, 9)[0] == pytest.approx(0.5 * 0.5**10)


def test_neumann_series_converges_to_the_solution():
    scale = extreme_eigenvalues(A)[1]
    assert neumann_series(A.__matmul__, B, scale, 400) == pytest.approx(X, abs=1e-10)


@pytest.mark.parametrize(
    "config",
    [SolverConfig(Solver.DIRECT), SolverConfig(Solver.CG), SolverConfig(Solver.LISSA, max_iterations=400)],
)
def test_solve_agrees_across_solvers_with_damping_and_matrix_right_hand_sides(config):
    # (A + I) = [[5, 1], [1, 4]], det 19: columns b and [1, 0] solve to [2/19, 9/19] and [4/19, -1/19].
    rhs = np.array([[1.0, 1.0], [2.0, 0.0]])
    solved = solve(A, rhs, 1.0, config)
    assert solved.shape == (2, 2)
    assert solved[:, 0] == pytest.approx([2 / 19, 9 / 19], abs=1e-9)
    assert solved[:, 1] == pytest.approx([4 / 19, -1 / 19], abs=1e-9)
    assert solve(A, B, 1.0, config) == pytest.approx([2 / 19, 9 / 19], abs=1e-9)


def test_solvers_agree_on_a_random_positive_definite_system():
    rng = np.random.default_rng(0)
    root = rng.normal(size=(12, 12))
    hessian = root @ root.T / 12
    rhs = rng.normal(size=(12, 3))
    exact = solve(hessian, rhs, 0.1)
    assert np.allclose(damped(hessian, 0.1) @ exact, rhs, atol=1e-10)
    assert np.allclose(solve(hessian, rhs, 0.1, SolverConfig(Solver.CG)), exact, atol=1e-8)
    truncated = solve(hessian, rhs, 0.1, SolverConfig(Solver.LISSA, max_iterations=20))
    longer = solve(hessian, rhs, 0.1, SolverConfig(Solver.LISSA, max_iterations=2000))
    assert np.linalg.norm(longer - exact) < 1e-6 < np.linalg.norm(truncated - exact)


def test_solver_config_rejects_invalid_limits():
    with pytest.raises(ValueError):
        SolverConfig(tolerance=0.0)
    with pytest.raises(ValueError):
        SolverConfig(max_iterations=-1)
