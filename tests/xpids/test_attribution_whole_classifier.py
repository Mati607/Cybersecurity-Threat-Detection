"""Tests for whole-classifier influence, curvature matrices and the exact whole-classifier reference."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.reoptimise import NewtonConfig  # noqa: E402
from xpids.attribution.tracin import GraphInputs, flatten  # noqa: E402
from xpids.attribution.whole_classifier import (  # noqa: E402
    ClassifierObjective,
    FixedMetric,
    diagnose,
    fixed_metric_minimise,
    mean_weights,
    unflatten,
)
from xpids.detectors import FlashConfig, FlashDetector  # noqa: E402
from xpids.embeddings import SkipGramConfig  # noqa: E402
from xpids.sage import SageConfig  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402

EMBEDDING = SkipGramConfig(vector_size=6, epochs=1)
CONVEX = FlashConfig(
    EMBEDDING, SageConfig(hidden=3, epochs=8, dropout=0.0, normalize_output=False, double_softmax=False)
)
SMOOTH = FlashConfig(
    EMBEDDING,
    SageConfig(
        hidden=3,
        epochs=30,
        dropout=0.0,
        weight_decay=0.05,
        normalize_output=False,
        double_softmax=False,
        normalize_hidden=False,
        activation="softplus",
    ),
)


@pytest.fixture(scope="module")
def bench():
    return generate_benchmark(BenchmarkConfig(seed=3, train_sessions=10, test_sessions=5, test_attacks=1))


@pytest.fixture(scope="module")
def labels(bench):
    return bench.observed_train_labels()


@pytest.fixture(scope="module")
def convex(bench, labels):
    detector = FlashDetector(CONVEX).fit(bench.train, labels)
    return detector, GraphInputs.of(detector, bench.train, labels)


class Quadratic:
    """``x^T A x / 2 - b^T x`` with ``A = diag(2, 4)`` and ``b = (2, 4)``: minimiser (1, 1)."""

    a = np.diag([2.0, 4.0])
    b = np.array([2.0, 4.0])

    def value_and_gradient(self, x):
        return 0.5 * x @ self.a @ x - self.b @ x, self.a @ x - self.b


def numeric_gradient(objective, theta, indices, step=1e-6):
    out = []
    for i in indices:
        e = np.zeros_like(theta)
        e[i] = step
        out.append(
            (objective.value_and_gradient(theta + e)[0] - objective.value_and_gradient(theta - e)[0]) / (2 * step)
        )
    return np.array(out)


# Parameter vectors and weights


def test_unflatten_inverts_flatten_and_checks_the_length(convex):
    detector, _ = convex
    params = detector.classifier.params
    restored = unflatten(flatten(params), params)
    assert sorted(restored) == sorted(params)
    for name in params:
        assert restored[name].shape == params[name].shape
        assert restored[name].tolist() == params[name].tolist()
    with pytest.raises(ValueError):
        unflatten(np.zeros(3), params)


def test_mean_weights_by_hand():
    assert mean_weights(4, np.array([1])).tolist() == pytest.approx([1 / 3, 0.0, 1 / 3, 1 / 3])
    assert mean_weights(2, np.array([], dtype=np.int64)).tolist() == [0.5, 0.5]
    with pytest.raises(ValueError):
        mean_weights(2, np.array([0, 1]))


# The objective and its curvature


@pytest.mark.parametrize("config", [CONVEX, SMOOTH], ids=["convex", "smooth"])
def test_objective_gradient_matches_finite_differences(bench, labels, config):
    detector = FlashDetector(config).fit(bench.train, labels)
    objective = ClassifierObjective.mean(detector.classifier, GraphInputs.of(detector, bench.train, labels))
    theta = flatten(detector.classifier.params)
    indices = list(range(0, len(theta), 5))
    gradient = objective.value_and_gradient(theta)[1]
    assert gradient[indices] == pytest.approx(numeric_gradient(objective, theta, indices), rel=1e-4, abs=1e-8)


def test_objective_is_the_training_loss_plus_weight_decay(convex):
    detector, inputs = convex
    classifier = detector.classifier
    theta = flatten(classifier.params)
    value, gradient = ClassifierObjective.mean(classifier, inputs).value_and_gradient(theta)
    loss, grads = classifier.loss_and_gradients(inputs.features, inputs.structure, inputs.labels)
    decay = classifier.config.weight_decay
    assert value == pytest.approx(loss + 0.5 * decay * float(theta @ theta), rel=1e-12)
    assert gradient == pytest.approx(flatten(grads) + decay * theta, rel=1e-10, abs=1e-14)


def test_hessian_matches_second_differences_of_the_value(bench, labels):
    detector = FlashDetector(SMOOTH).fit(bench.train, labels)
    objective = ClassifierObjective.mean(detector.classifier, GraphInputs.of(detector, bench.train, labels))
    theta = flatten(detector.classifier.params)
    hessian = objective.hessian(theta)
    assert np.allclose(hessian, hessian.T)
    step = 1e-4
    for i, j in [(0, 0), (2, 7), (40, 41), (len(theta) - 1, 5)]:
        ei, ej = np.zeros_like(theta), np.zeros_like(theta)
        ei[i], ej[j] = step, step
        f = lambda d: objective.value_and_gradient(theta + d)[0]  # noqa: E731
        second = (f(ei + ej) - f(ei - ej) - f(ej - ei) + f(-ei - ej)) / (4 * step * step)
        assert hessian[i, j] == pytest.approx(second, rel=1e-3, abs=1e-6), (i, j)


def test_gauss_newton_is_positive_definite_and_exact_on_the_final_layer(convex):
    detector, inputs = convex
    classifier = detector.classifier
    objective = ClassifierObjective.mean(classifier, inputs)
    theta = flatten(classifier.params)
    gauss_newton = objective.gauss_newton(theta)
    assert np.linalg.eigvalsh(gauss_newton)[0] >= classifier.config.weight_decay - 1e-10
    # Without output normalisation the pre-softmax output is linear in the final layer's
    # parameters, so the Hessian and the Gauss-Newton matrix agree on that block.
    sizes = {name: classifier.params[name].size for name in sorted(classifier.params)}
    offsets = np.cumsum([0] + list(sizes.values()))
    last = np.concatenate([np.arange(offsets[k], offsets[k + 1]) for k, name in enumerate(sizes) if name.endswith("2")])
    hessian = objective.hessian(theta)
    assert gauss_newton[np.ix_(last, last)] == pytest.approx(hessian[np.ix_(last, last)], abs=1e-6)


def test_output_hessians_of_a_single_softmax_by_hand(convex):
    detector, inputs = convex
    objective = ClassifierObjective.mean(detector.classifier, inputs)
    theta = flatten(detector.classifier.params)
    rows = np.array([0, 3])
    hessians = objective.output_hessians(theta, rows)
    probabilities = detector.classifier.forward(inputs.features, inputs.structure).probabilities[rows]
    for n in range(len(rows)):
        p = probabilities[n]
        assert hessians[n] == pytest.approx(np.diag(p) - np.outer(p, p), abs=1e-8)


def test_diagnose_by_hand():
    diagnostics = diagnose(np.diag([-1.0, 2.0, 3.0]), np.array([0.0, 3.0, 4.0]), np.array([10.0, 0.0, 0.0]), 0.5)
    assert diagnostics.parameters == 3
    assert diagnostics.min_eigenvalue == pytest.approx(-1.0)
    assert diagnostics.max_eigenvalue == pytest.approx(3.0)
    assert diagnostics.negative_eigenvalues == 1
    assert diagnostics.gradient_norm == pytest.approx(5.0)
    assert diagnostics.stationarity_gap == pytest.approx(1.0)


# The fixed-metric optimiser


def test_fixed_metric_direction_raises_small_eigenvalues():
    metric = FixedMetric.of(np.diag([2.0, -1.0]), 0.5)
    assert sorted(metric.eigenvalues.tolist()) == [0.5, 2.0]
    assert metric.direction(np.array([2.0, 1.0])) == pytest.approx([-1.0, -2.0])


def test_fixed_metric_with_the_exact_hessian_solves_a_quadratic_in_one_step():
    objective = Quadratic()
    theta, trace = fixed_metric_minimise(objective, np.zeros(2), FixedMetric.of(objective.a, 1e-6))
    assert theta == pytest.approx([1.0, 1.0])
    assert trace.converged and trace.iterations == 1


def test_fixed_metric_converges_with_a_wrong_metric_and_reports_running_out():
    objective = Quadratic()
    metric = FixedMetric.of(np.eye(2) * 3.0, 1e-6)
    theta, trace = fixed_metric_minimise(objective, np.zeros(2), metric, NewtonConfig(max_iterations=200))
    assert trace.converged and theta == pytest.approx([1.0, 1.0], abs=1e-9)
    _, short = fixed_metric_minimise(objective, np.zeros(2), metric, NewtonConfig(max_iterations=2))
    assert not short.converged and short.iterations == 2
