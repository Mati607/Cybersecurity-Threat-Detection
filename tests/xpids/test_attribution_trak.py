"""Tests for TRAK-style attribution: projections, the kernel, ensembles, unit sums and score conversion."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.trak import (  # noqa: E402
    GramWeighting,
    ModelFeatures,
    TrakConfig,
    example_scores,
    gaussian_projection,
    gram_matrix,
    kernel,
    projected,
    score_deltas,
    solve_symmetric,
    unit_sums,
)


def features(train, targets, train_p, target_p):
    return ModelFeatures(
        np.asarray(train, dtype=float),
        np.asarray(targets, dtype=float),
        np.asarray(train_p, dtype=float),
        np.asarray(target_p, dtype=float),
    )


EXACT = TrakConfig(damping=0.0)
FIRST = features([[1, 0], [0, 2]], [[1, 1]], [0.5, 0.75], [0.6])
SECOND = features([[1, 0], [0, 2]], [[3, -1]], [0.5, 0.25], [0.6])


# Configuration


def test_config_names_record_every_non_default_choice():
    assert TrakConfig(projection_dim=64, models=5).name() == "trak_k64_m5"
    assert TrakConfig().name() == "trak_full_m1"
    named = TrakConfig(gram=GramWeighting.FISHER, reweight=False, damping=1e-2).name()
    assert named == "trak_full_m1_fisher_noq_d0.01"
    assert TrakConfig(damping=0.5, relative_damping=False).name() == "trak_full_m1_d0.5abs"
    assert TrakConfig(gram="fisher").gram is GramWeighting.FISHER


@pytest.mark.parametrize("kwargs", [{"projection_dim": -1}, {"models": 0}, {"damping": -1.0}])
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        TrakConfig(**kwargs)


def test_model_features_reject_mismatched_shapes():
    with pytest.raises(ValueError):
        features([[1, 0]], [[1, 1]], [0.5, 0.5], [0.5])
    with pytest.raises(ValueError):
        features([[1, 0]], [[1, 1, 1]], [0.5], [0.5])


# Kernel and scores by hand


def test_kernel_by_hand():
    # Phi^T Phi = diag(1, 4); psi^T diag(1, 1/4) Phi^T = [1, 2/4].
    assert kernel(FIRST, EXACT).tolist() == [[1.0, 0.5]]
    assert kernel(SECOND, EXACT).tolist() == [[3.0, -0.5]]


def test_scores_multiply_the_kernel_by_one_minus_p():
    assert example_scores([FIRST], EXACT).tolist() == [[0.5, 0.125]]
    no_q = TrakConfig(damping=0.0, reweight=False)
    assert example_scores([FIRST], no_q).tolist() == [[1.0, 0.5]]


def test_ensemble_averages_the_kernel_and_q_separately():
    two = TrakConfig(damping=0.0, models=2)
    # mean kernel [2, 0] times mean q [0.5, 0.5]; the mean of the products would be [1, -0.125].
    assert example_scores([FIRST, SECOND], two).tolist() == [[1.0, 0.0]]
    assert example_scores([FIRST, SECOND, SECOND], two).tolist() == [[1.0, 0.0]]
    with pytest.raises(ValueError):
        example_scores([FIRST], two)


def test_fisher_weighting_and_absolute_damping_by_hand():
    config = TrakConfig(gram=GramWeighting.FISHER, damping=0.75, relative_damping=False, reweight=False)
    # W = diag(0.25, 0.1875); Phi^T W Phi + 0.75 I = diag(1.0, 1.5); kernel = [1, 2/1.5 * 1].
    assert kernel(FIRST, config)[0].tolist() == pytest.approx([1.0, 4.0 / 3.0])


def test_relative_damping_scales_with_the_mean_diagonal_entry():
    phi = np.array([[1.0, 0.0], [0.0, 3.0]])
    got = gram_matrix(phi, np.ones(2), 0.1, relative=True)
    assert np.allclose(got, np.diag([1.0 + 0.5, 9.0 + 0.5]))
    assert np.allclose(gram_matrix(phi, np.ones(2), 0.1, relative=False), np.diag([1.1, 9.1]))


def test_solve_symmetric_falls_back_to_least_squares_for_singular_matrices():
    singular = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert solve_symmetric(singular, np.array([[2.0], [0.0]])).ravel().tolist() == pytest.approx([2.0, 0.0])
    spd = np.array([[2.0, 1.0], [1.0, 2.0]])
    assert solve_symmetric(spd, np.array([[3.0], [3.0]])).ravel().tolist() == pytest.approx([1.0, 1.0])


# Projections


def test_square_projection_gives_the_unprojected_scores_without_damping():
    rng = np.random.default_rng(0)
    model = features(rng.normal(size=(7, 4)), rng.normal(size=(3, 4)), rng.uniform(size=7), rng.uniform(size=3))
    full = example_scores([model], EXACT)
    square = example_scores([model], TrakConfig(projection_dim=4, damping=0.0, seed=5))
    assert np.allclose(full, square, atol=1e-9)


def test_projection_is_seeded_and_preserves_norms_on_average():
    a, b = gaussian_projection(50, 400, 3), gaussian_projection(50, 400, 3)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, gaussian_projection(50, 400, 4))
    x = np.random.default_rng(1).normal(size=50)
    assert np.linalg.norm(x @ a) ** 2 == pytest.approx(np.linalg.norm(x) ** 2, rel=0.2)


def test_projected_keeps_probabilities_and_zero_means_no_projection():
    assert projected(FIRST, 0, 1) is FIRST
    reduced = projected(FIRST, 3, 1)
    assert reduced.train.shape == (2, 3) and reduced.targets.shape == (1, 3)
    assert reduced.train_probability.tolist() == [0.5, 0.75]


def test_ensemble_members_use_different_projections():
    rng = np.random.default_rng(2)
    model = features(rng.normal(size=(6, 5)), rng.normal(size=(2, 5)), rng.uniform(size=6), rng.uniform(size=2))
    config = TrakConfig(projection_dim=2)
    assert not np.allclose(kernel(model, config, 0), kernel(model, config, 1))


# Units and anomaly scores


def test_unit_sums_add_their_examples_columns():
    scores = np.array([[1.0, 2.0, 4.0], [0.5, 0.0, -1.0]])
    got = unit_sums(scores, [np.array([0, 2]), np.array([1]), np.array([], dtype=np.int64)])
    assert got.tolist() == [[5.0, -0.5], [2.0, 0.0], [0.0, 0.0]]


def test_score_deltas_scale_by_p_one_minus_p():
    got = score_deltas(np.array([[2.0, 1.0]]), np.array([0.5, 0.9]))
    assert np.allclose(got, [[0.5, 0.09]])


# Logistic regression: the Fisher-weighted score is the influence-function leave-one-out estimate


def logistic_fit(x, signs, ridge, drop=None):
    """Newton's method on sum_i log(1 + exp(-s_i theta.x_i)) + ridge/2 |theta|^2, optionally without row ``drop``."""
    keep = np.ones(len(x), dtype=bool)
    if drop is not None:
        keep[drop] = False
    z = (signs[:, None] * x)[keep]
    theta = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-(z @ theta)))
        gradient = -z.T @ (1.0 - p) + ridge * theta
        hessian = z.T @ ((p * (1.0 - p))[:, None] * z) + ridge * np.eye(len(theta))
        theta = theta - np.linalg.solve(hessian, gradient)
    return theta


def logistic_errors(n, ridge=0.5, seed=4):
    """Correlation and largest error relative to the largest effect, Fisher TRAK against exact leave-one-out."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    signs = np.where(x @ np.array([1.0, -0.5, 0.2]) + rng.normal(scale=1.0, size=n) > 0, 1.0, -1.0)
    test_x, test_signs = rng.normal(size=(5, 3)), np.array([1.0, -1.0, 1.0, 1.0, -1.0])
    theta = logistic_fit(x, signs, ridge)
    grads, target_grads = signs[:, None] * x, test_signs[:, None] * test_x
    model = features(grads, target_grads, 1 / (1 + np.exp(-(grads @ theta))), 1 / (1 + np.exp(-(target_grads @ theta))))
    config = TrakConfig(gram=GramWeighting.FISHER, damping=ridge, relative_damping=False)
    predicted = -example_scores([model], config)
    exact = np.stack([target_grads @ (logistic_fit(x, signs, ridge, drop=i) - theta) for i in range(n)], axis=1)
    correlation = np.corrcoef(predicted.ravel(), exact.ravel())[0, 1]
    return correlation, np.max(np.abs(predicted - exact)) / np.max(np.abs(exact))


def test_fisher_trak_approaches_exact_leave_one_out_of_a_logistic_regression():
    small_corr, small_error = logistic_errors(60)
    large_corr, large_error = logistic_errors(200)
    assert small_corr > 0.99 and large_corr > 0.999
    # A first-order estimate: the error shrinks as each removed example's share of the objective does.
    assert large_error < 0.1
    assert large_error < small_error / 2
