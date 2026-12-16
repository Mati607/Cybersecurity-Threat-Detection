"""Tests for final-layer re-optimisation, the stationary final layer and its scale invariance."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.influence import (  # noqa: E402
    InfluenceConfig,
    InfluenceVariant,
    LastLayerView,
    last_layer_influence,
    last_layer_parameters,
)
from xpids.attribution.reoptimise import (  # noqa: E402
    FinalLayerObjective,
    NewtonConfig,
    OptimisationTrace,
    ReoptimisedAttribution,
    final_layer_leave_group_out,
    newton_direction,
    newton_minimise,
    output_norm_ratio,
    scale_diagnostics,
    stationary_classifier,
    stationary_detector,
    with_last_layer,
)
from xpids.attribution.loo import AttributionMatrix  # noqa: E402
from xpids.attribution.tracin import GraphInputs, unit_rows  # noqa: E402
from xpids.attribution.units import UnitKind, training_units  # noqa: E402
from xpids.detectors import FlashConfig, FlashDetector  # noqa: E402
from xpids.embeddings import SkipGramConfig  # noqa: E402
from xpids.sage import SageConfig  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402
from xpids.truth import Split  # noqa: E402

NORMALISED = FlashConfig(SkipGramConfig(vector_size=8, epochs=1), SageConfig(hidden=6, epochs=8, dropout=0.0))
CONVEX = FlashConfig(
    SkipGramConfig(vector_size=8, epochs=1),
    SageConfig(hidden=6, epochs=8, dropout=0.0, normalize_output=False, double_softmax=False),
)


@pytest.fixture(scope="module")
def bench():
    return generate_benchmark(BenchmarkConfig(seed=3, train_sessions=10, test_sessions=5, test_attacks=1))


@pytest.fixture(scope="module")
def labels(bench):
    return bench.observed_train_labels()


@pytest.fixture(scope="module", params=["normalised", "convex"])
def fitted(request, bench, labels):
    config = NORMALISED if request.param == "normalised" else CONVEX
    detector = FlashDetector(config).fit(bench.train, labels)
    return detector, GraphInputs.of(detector, bench.train, labels)


@pytest.fixture(scope="module")
def convex(bench, labels):
    detector = FlashDetector(CONVEX).fit(bench.train, labels)
    stationary, trace = stationary_detector(detector, bench.train, labels)
    return detector, stationary, trace


@pytest.fixture(scope="module")
def setting(bench):
    return training_units(bench.train, UnitKind.PROCESS), sorted(bench.truth.malicious_processes(Split.TEST))


class Quadratic:
    """``x^T A x / 2 - b^T x`` with ``A = diag(2, 4)`` and ``b = (2, 4)``: minimiser (1, 1), minimum -3."""

    a = np.diag([2.0, 4.0])
    b = np.array([2.0, 4.0])

    def value_and_gradient(self, x):
        return 0.5 * x @ self.a @ x - self.b @ x, self.a @ x - self.b

    def hessian(self, x):
        return self.a

    def retract(self, x):
        return x


class Banana:
    """``(1 - x)^2 + 10 (y - x^2)^2``: non-convex, minimiser (1, 1)."""

    def value_and_gradient(self, p):
        x, y = p
        value = (1 - x) ** 2 + 10 * (y - x**2) ** 2
        return value, np.array([-2 * (1 - x) - 40 * x * (y - x**2), 20 * (y - x**2)])

    def hessian(self, p):
        x, y = p
        return np.array([[2 - 40 * y + 120 * x**2, -40 * x], [-40 * x, 20.0]])

    def retract(self, p):
        return p


def numeric_gradient(objective, theta, step=1e-6):
    out = np.zeros_like(theta)
    for i in range(len(theta)):
        e = np.zeros_like(theta)
        e[i] = step
        out[i] = (objective.value_and_gradient(theta + e)[0] - objective.value_and_gradient(theta - e)[0]) / (2 * step)
    return out


# The optimiser on functions whose minimisers are known


def test_newton_reaches_a_quadratic_minimum_in_one_step():
    theta, trace = newton_minimise(Quadratic(), np.array([5.0, -3.0]))
    assert theta.tolist() == pytest.approx([1.0, 1.0], abs=1e-12)
    assert trace.iterations == 1 and trace.converged and trace.objective == pytest.approx(-3.0)
    assert trace.to_dict() == {
        "iterations": 1,
        "objective": trace.objective,
        "gradient_norm": trace.gradient_norm,
        "converged": True,
    }


def test_newton_reaches_the_minimum_of_a_non_convex_function():
    theta, trace = newton_minimise(Banana(), np.array([-1.0, 1.0]))
    assert trace.converged and trace.iterations < 50
    assert theta.tolist() == pytest.approx([1.0, 1.0], abs=1e-8)


def test_newton_reports_non_convergence_when_out_of_iterations():
    theta, trace = newton_minimise(Banana(), np.array([-1.0, 1.0]), NewtonConfig(max_iterations=2))
    assert not trace.converged and trace.iterations == 2
    assert trace.gradient_norm == pytest.approx(float(np.linalg.norm(Banana().value_and_gradient(theta)[1])))


def test_newton_direction_shifts_an_indefinite_hessian():
    # Eigenvalues -1 and 2, minimum curvature 0.5: shift 1.5 gives diag(0.5, 3.5).
    direction = newton_direction(np.diag([-1.0, 2.0]), np.array([1.0, 1.0]), 0.5)
    assert direction.tolist() == pytest.approx([-2.0, -1.0 / 3.5])
    # A positive definite Hessian above the minimum curvature is not shifted.
    assert newton_direction(np.diag([2.0, 4.0]), np.array([2.0, 4.0]), 0.5).tolist() == pytest.approx([-1.0, -1.0])


def test_config_validation():
    for bad in ({"max_iterations": -1}, {"gradient_tolerance": 0.0}, {"armijo": 1.0}, {"backtrack": 0.0}):
        with pytest.raises(ValueError):
            NewtonConfig(**bad)


# The final layer's objective


def test_objective_gradient_and_hessian_match_finite_differences(fitted):
    detector, inputs = fitted
    classifier = detector.classifier
    view = LastLayerView.of(classifier, inputs)
    rng = np.random.default_rng(0)
    weights = rng.random(len(view.labels)) / len(view.labels)
    objective = FinalLayerObjective(classifier, view, weights, weight_decay=0.01)
    theta = last_layer_parameters(classifier)
    value, gradient = objective.value_and_gradient(theta)
    assert gradient == pytest.approx(numeric_gradient(objective, theta), rel=1e-5, abs=1e-8)
    step, direction = 1e-5, rng.normal(size=len(theta))
    plus = objective.value_and_gradient(theta + step * direction)[1]
    minus = objective.value_and_gradient(theta - step * direction)[1]
    assert objective.hessian(theta) @ direction == pytest.approx((plus - minus) / (2 * step), rel=1e-4, abs=1e-7)


def test_objective_matches_the_classifier_training_gradient(fitted):
    detector, inputs = fitted
    classifier = detector.classifier
    view = LastLayerView.of(classifier, inputs)
    total = len(view.labels)
    objective = FinalLayerObjective(classifier, view, np.full(total, 1.0 / total), classifier.config.weight_decay)
    _, gradient = objective.value_and_gradient(last_layer_parameters(classifier))
    _, grads = classifier.loss_and_gradients(inputs.features, inputs.structure, inputs.labels)
    decay = classifier.config.weight_decay
    expected = np.vstack(
        [grads[n] + decay * classifier.params[n] for n in ("W_l2", "W_r2")]
        + [(grads["b_l2"] + decay * classifier.params["b_l2"])[None, :]]
    ).ravel()
    assert gradient == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_removal_weights_are_a_mean_over_the_remaining_nodes(fitted):
    detector, inputs = fitted
    classifier = detector.classifier
    view = LastLayerView.of(classifier, inputs)
    theta = last_layer_parameters(classifier)
    objective = FinalLayerObjective.for_removal(classifier, view, np.array([0, 2, 5]), theta)
    total = len(view.labels)
    assert objective.weights[[0, 2, 5]].tolist() == [0.0, 0.0, 0.0]
    assert objective.weights.sum() == pytest.approx(1.0) and objective.weights[1] == pytest.approx(1 / (total - 3))
    if classifier.config.normalize_output:
        assert objective.weight_decay == 0.0 and objective.norm == pytest.approx(float(np.linalg.norm(theta)))
        assert np.linalg.norm(objective.retract(3 * theta)) == pytest.approx(objective.norm)
    else:
        assert objective.weight_decay == classifier.config.weight_decay and objective.norm is None
        assert objective.retract(theta) is theta
    with pytest.raises(ValueError):
        FinalLayerObjective(classifier, view, objective.weights, weight_decay=0.1, norm=1.0)


def test_with_last_layer_inverts_last_layer_parameters(fitted):
    classifier = fitted[0].classifier
    theta = np.arange(len(last_layer_parameters(classifier)), dtype=float)
    twin = with_last_layer(classifier, theta)
    assert last_layer_parameters(twin).tolist() == theta.tolist()
    assert np.array_equal(twin.params["W_l1"], classifier.params["W_l1"])
    assert twin.params["W_l1"] is not classifier.params["W_l1"]
    assert twin.params["b_l2"].tolist() == theta[-3:].tolist()


# Scale invariance of the normalised final layer


def test_normalised_loss_is_scale_invariant(bench, labels):
    detector = FlashDetector(NORMALISED).fit(bench.train, labels)
    inputs = GraphInputs.of(detector, bench.train, labels)
    classifier = detector.classifier
    view = LastLayerView.of(classifier, inputs)
    total = len(view.labels)
    objective = FinalLayerObjective(classifier, view, np.full(total, 1.0 / total))
    theta = last_layer_parameters(classifier)
    value, gradient = objective.value_and_gradient(theta)
    assert objective.value_and_gradient(2.5 * theta)[0] == pytest.approx(value, rel=1e-12)
    # grad l(c theta) = grad l(theta) / c, grad l . theta = 0 and H theta = -grad l.
    assert objective.value_and_gradient(2.5 * theta)[1] == pytest.approx(gradient / 2.5, rel=1e-9, abs=1e-14)
    assert abs(gradient @ theta) < 1e-9 * np.linalg.norm(gradient) * np.linalg.norm(theta)
    assert objective.hessian(theta) @ theta == pytest.approx(-gradient, rel=1e-4, abs=1e-7)
    diagnostics = scale_diagnostics(classifier, inputs)
    assert abs(diagnostics.cosine) < 1e-9 and diagnostics.stationarity_gap >= 1.0
    decay = classifier.config.weight_decay
    ratio = diagnostics.loss_gradient_norm / (decay * diagnostics.theta_norm)
    assert diagnostics.stationarity_gap == pytest.approx(np.sqrt(1 + ratio**2), rel=1e-9)
    assert diagnostics.scaled_gradient == pytest.approx(diagnostics.loss_gradient_norm * diagnostics.theta_norm)
    assert 0.0 < output_norm_ratio(classifier, inputs) <= 1.0


def test_normalised_descent_approaches_the_output_singularity(bench, labels):
    detector = FlashDetector(NORMALISED).fit(bench.train, labels)
    inputs = GraphInputs.of(detector, bench.train, labels)
    before = output_norm_ratio(detector.classifier, inputs)
    descended, trace = stationary_classifier(detector.classifier, inputs, NewtonConfig(max_iterations=20))
    assert not trace.converged
    assert np.linalg.norm(last_layer_parameters(descended)) == pytest.approx(
        np.linalg.norm(last_layer_parameters(detector.classifier))
    )
    assert output_norm_ratio(descended, inputs) < before / 10


# The convex ablation: a stationary point and the exact reference


def test_convex_final_layer_reaches_a_stationary_minimum(bench, labels, convex):
    detector, stationary, trace = convex
    inputs = GraphInputs.of(detector, bench.train, labels)
    assert trace.converged and trace.iterations <= 20
    before, after = scale_diagnostics(detector.classifier, inputs), scale_diagnostics(stationary.classifier, inputs)
    assert before.stationarity_gap > 1.0 and after.stationarity_gap < 1e-6
    assert after.cosine == pytest.approx(-1.0, abs=1e-6)
    view = LastLayerView.of(stationary.classifier, inputs)
    total = len(view.labels)
    decay = CONVEX.classifier.weight_decay
    objective = FinalLayerObjective(stationary.classifier, view, np.full(total, 1.0 / total), decay)
    assert trace.objective == pytest.approx(
        objective.value_and_gradient(last_layer_parameters(stationary.classifier))[0]
    )
    assert np.linalg.eigvalsh(objective.hessian(last_layer_parameters(stationary.classifier)))[0] >= decay * (1 - 1e-6)
    assert stationary.classifier is not detector.classifier and stationary.embedding is detector.embedding
    assert np.array_equal(stationary.classifier.params["W_l1"], detector.classifier.params["W_l1"])


def test_exact_reference_matches_independent_refits(bench, labels, convex, setting):
    _, stationary, _ = convex
    units, targets = setting
    result = final_layer_leave_group_out(stationary, bench.train, labels, bench.test, targets, units[:3])
    assert result.summary()["converged_fraction"] == 1.0
    matrix = result.matrix
    full = stationary.score_by_node(bench.test)
    assert matrix.baseline.tolist() == pytest.approx([full[t] for t in targets], abs=1e-12)
    view = LastLayerView.of(stationary.classifier, GraphInputs.of(stationary, bench.train, labels))
    theta = last_layer_parameters(stationary.classifier)
    for row, unit in enumerate(units[:3]):
        objective = FinalLayerObjective.for_removal(stationary.classifier, view, unit_rows(bench.train, unit), theta)
        reduced, _ = newton_minimise(objective, theta)
        twin = FlashDetector(CONVEX)
        twin.embedding, twin.classifier = stationary.embedding, with_last_layer(stationary.classifier, reduced)
        scores = twin.score_by_node(bench.test)
        assert matrix.deltas[row].tolist() == pytest.approx([scores[t] - full[t] for t in targets], abs=1e-10)
    assert len(matrix.refit_seconds) == 3 and min(matrix.refit_seconds) > 0


def test_influence_approximates_the_exact_reference_at_a_stationary_minimum(bench, labels, convex, setting):
    _, stationary, _ = convex
    units, targets = setting
    exact = final_layer_leave_group_out(stationary, bench.train, labels, bench.test, targets, units).matrix.deltas
    result = last_layer_influence(stationary, bench.train, labels, bench.test, targets, units, InfluenceConfig(0.0))
    assert result.diagnostics.shift == 0.0 and result.diagnostics.stationarity_gap < 1e-6
    for variant in (InfluenceVariant.INFLUENCE, InfluenceVariant.NEWTON):
        estimate = result.matrices[variant].deltas
        assert np.corrcoef(estimate.ravel(), exact.ravel())[0, 1] > 0.9, variant


def test_summary_by_hand():
    matrix = AttributionMatrix(("a", "b"), ("t",), np.zeros(1), np.zeros((2, 1)), (0.1, 0.2))
    traces = [OptimisationTrace(3, 0.5, 1e-10, True), OptimisationTrace(50, 0.4, 2e-3, False)]
    summary = ReoptimisedAttribution(matrix, traces).summary()
    assert summary == {
        "converged_fraction": 0.5,
        "mean_iterations": 26.5,
        "max_iterations": 50,
        "max_gradient_norm": 2e-3,
    }
    assert ReoptimisedAttribution(matrix, []).summary()["converged_fraction"] == 1.0
