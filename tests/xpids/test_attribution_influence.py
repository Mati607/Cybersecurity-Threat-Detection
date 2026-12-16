"""Tests for final-layer influence functions and representer points."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.influence import (  # noqa: E402
    HessianDiagnostics,
    InfluenceConfig,
    InfluenceVariant,
    LastLayerView,
    build_system,
    diagnose,
    influence_scores,
    last_layer_influence,
    last_layer_parameters,
    loss_hessian,
    newton_scores,
    output_hessians,
    output_loss_gradients,
    output_score_gradients,
    representer_scores,
)
from xpids.attribution.solvers import Solver, SolverConfig  # noqa: E402
from xpids.attribution.tracin import GraphInputs, flatten, score_gradients, unit_rows  # noqa: E402
from xpids.attribution.units import UnitKind, training_units  # noqa: E402
from xpids.detectors import FlashConfig, FlashDetector  # noqa: E402
from xpids.embeddings import SkipGramConfig  # noqa: E402
from xpids.sage import SageConfig, l2_normalize, softmax  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402
from xpids.truth import Split  # noqa: E402

SMALL = FlashConfig(SkipGramConfig(vector_size=8, epochs=1), SageConfig(hidden=6, epochs=8, dropout=0.0))
LAST = ("W_l2", "W_r2", "b_l2")


@pytest.fixture(scope="module")
def bench():
    return generate_benchmark(BenchmarkConfig(seed=3, train_sessions=10, test_sessions=5, test_attacks=1))


@pytest.fixture(scope="module")
def detector(bench):
    return FlashDetector(SMALL).fit(bench.train, bench.observed_train_labels())


@pytest.fixture(scope="module")
def train_inputs(bench, detector):
    return GraphInputs.of(detector, bench.train, bench.observed_train_labels())


@pytest.fixture(scope="module")
def view(detector, train_inputs):
    return LastLayerView.of(detector.classifier, train_inputs)


def last_layer_slice(classifier, flat):
    """Final-layer entries of a gradient flattened by ``tracin.flatten``, in ``Theta`` order."""
    names = sorted(classifier.params)
    offsets = dict(zip(names, np.cumsum([0] + [classifier.params[n].size for n in names])))
    parts = {}
    for name in LAST:
        value = classifier.params[name]
        parts[name] = flat[offsets[name] : offsets[name] + value.size].reshape(value.shape)
    return np.vstack([parts["W_l2"], parts["W_r2"], parts["b_l2"][None, :]]).ravel()


def with_theta(classifier, theta):
    """A classifier whose final layer is replaced by flattened ``theta``."""
    hidden, classes = classifier.params["W_l2"].shape
    matrix = theta.reshape(2 * hidden + 1, classes)
    params = dict(classifier.params)
    params["W_l2"], params["W_r2"], params["b_l2"] = matrix[:hidden], matrix[hidden : 2 * hidden], matrix[-1]
    return classifier.at(params)


# Generic estimates on quadratic objectives, where the answers are known exactly


def test_influence_and_newton_by_hand_for_one_parameter():
    # Losses (x theta - y)^2 / 2 with x = [1, 2], y = [1, 1], mean over N = 2, no regularisation.
    # H = (1 + 4) / 2 = 2.5 and theta* = (1 + 2) / 5 = 0.6.
    # g_1 = 1 * (0.6 - 1) / 2 = -0.2 and g_2 = 2 * (1.2 - 1) / 2 = 0.2; the target is theta itself.
    g = np.array([[-0.2], [0.2]])
    target = np.array([[1.0]])
    hessian = np.array([[2.5]])
    assert influence_scores(g, target, hessian, 0.0).ravel() == pytest.approx([-0.08, 0.08])
    # Refits: without row 1 theta = 1/2 (change -0.1); without row 2 theta = 1 (change +0.4).
    own = [np.array([[0.5]]), np.array([[2.0]])]
    assert newton_scores(g, target, hessian, own, 0.0).ravel() == pytest.approx([-0.1, 0.4])
    # Damping 2.5 doubles the curvature and halves the first-order estimate.
    assert influence_scores(g, target, hessian, 2.5).ravel() == pytest.approx([-0.04, 0.04])


def ridge(x, y, total, decay):
    return np.linalg.solve(x.T @ x / total + decay * np.eye(x.shape[1]), x.T @ y / total)


def test_newton_step_equals_exact_ridge_regression_refits():
    rng = np.random.default_rng(1)
    x, y, decay = rng.normal(size=(30, 4)), rng.normal(size=30), 0.1
    theta = ridge(x, y, 30, decay)
    groups = [np.arange(start, start + 3) for start in range(0, 30, 3)]
    residual = x @ theta - y
    unit_gradients = np.array([x[g].T @ residual[g] / 30 for g in groups])
    hessian = x.T @ x / 30 + decay * np.eye(4)
    own = [x[g].T @ x[g] / 30 for g in groups]
    targets = rng.normal(size=(5, 4))
    exact = np.array([targets @ (ridge(np.delete(x, g, 0), np.delete(y, g), 30, decay) - theta) for g in groups])
    assert np.allclose(newton_scores(unit_gradients, targets, hessian, own, 0.0), exact, atol=1e-12)
    first_order = influence_scores(unit_gradients, targets, hessian, 0.0)
    # The first-order estimate ignores the unit's own curvature: close to, but not equal to, the refit.
    assert not np.allclose(first_order, exact, atol=1e-6)
    assert np.corrcoef(first_order.ravel(), exact.ravel())[0, 1] > 0.95


def test_newton_shifts_an_indefinite_reduced_hessian():
    # H - H_u = -1: shifted by 1 + damping 0.5 the system is 0.5 x = g.
    out = newton_scores(np.array([[1.0]]), np.array([[1.0]]), np.array([[1.0]]), [np.array([[2.0]])], 0.5)
    assert out.ravel() == pytest.approx([2.0])


def test_representer_is_the_gradient_inner_product_over_weight_decay():
    g = np.array([[1.0, 2.0], [0.0, -1.0]])
    s = np.array([[3.0, 1.0]])
    assert representer_scores(g, s, 0.5).ravel() == pytest.approx([10.0, -2.0])
    with pytest.raises(ValueError):
        representer_scores(g, s, 0.0)


def test_influence_tends_to_the_gradient_inner_product_under_heavy_damping():
    rng = np.random.default_rng(2)
    root = rng.normal(size=(5, 5))
    g, s = rng.normal(size=(4, 5)), rng.normal(size=(3, 5))
    heavy = influence_scores(g, s, root @ root.T, 1e9)
    assert np.allclose(heavy * 1e9, g @ s.T, rtol=1e-6)
    assert influence_scores(g, s[:0], root @ root.T, 1.0).shape == (4, 0)


def test_diagnose_by_hand():
    # Eigenvalues -1 and 3; gradient + decay * theta = [0.5, 0] + [0.5, 1] = [1, 1]; |decay term| = sqrt(1.25).
    result = diagnose(np.array([[1.0, 2.0], [2.0, 1.0]]), np.array([0.5, 0.0]), np.array([1.0, 2.0]), 0.5, 0.01)
    assert isinstance(result, HessianDiagnostics)
    assert (result.parameters, result.damping, result.weight_decay) == (2, 0.01, 0.5)
    assert (result.min_eigenvalue, result.max_eigenvalue, result.shift) == pytest.approx((-1.0, 3.0, 1.0))
    assert result.stationarity_gap == pytest.approx(np.sqrt(2.0 / 1.25))
    assert result.to_dict()["stationarity_gap"] == result.stationarity_gap and len(result.to_dict()) == 7
    assert diagnose(np.eye(2), np.zeros(2), np.zeros(2), 0.5, 0.0).stationarity_gap == float("inf")


# The classifier's final layer as a linear model


def test_view_reproduces_the_classifier_output(detector, train_inputs, view):
    hidden = SMALL.classifier.hidden
    assert view.features.shape == (len(train_inputs.labels), 2 * hidden + 1)
    assert np.all(view.features[:, -1] == 1.0) and view.classes == 3
    probabilities = detector.classifier.forward(train_inputs.features, train_inputs.structure).probabilities
    assert np.allclose(softmax(l2_normalize(view.outputs)[0]), probabilities, atol=1e-12)
    theta = last_layer_parameters(detector.classifier)
    assert theta.shape == ((2 * hidden + 1) * 3,)
    # Row-major Theta: entry (feature f, class c) sits at f * classes + c.
    assert theta[1 * 3 + 2] == detector.classifier.params["W_l2"][1, 2]
    assert theta[(hidden + 4) * 3 + 0] == detector.classifier.params["W_r2"][4, 0]
    assert theta[-3:].tolist() == detector.classifier.params["b_l2"].tolist()


def test_node_gradients_sum_to_the_classifier_loss_gradient(detector, train_inputs, view):
    per_node = view.parameter_gradients(output_loss_gradients(detector.classifier, view.outputs, view.labels))
    _, full = detector.classifier.loss_and_gradients(train_inputs.features, train_inputs.structure, train_inputs.labels)
    assert np.allclose(per_node.mean(axis=0), last_layer_slice(detector.classifier, flatten(full)), atol=1e-12)


def test_score_gradients_match_the_final_layer_part_of_tracin_gradients(bench, detector):
    inputs = GraphInputs.of(detector, bench.test, bench.test.class_labels())
    test_view = LastLayerView.of(detector.classifier, inputs)
    ours = test_view.parameter_gradients(output_score_gradients(detector.classifier, test_view.outputs, test_view.labels))
    rows = [0, 3, len(inputs.labels) - 1]
    for row, full in zip(rows, score_gradients(detector.classifier, inputs, rows)):
        assert np.allclose(ours[row], last_layer_slice(detector.classifier, full), atol=1e-12)


def test_output_hessians_are_symmetric_and_annihilate_scale(detector, view):
    gradients = output_loss_gradients(detector.classifier, view.outputs, view.labels)
    hessians = output_hessians(detector.classifier, view.outputs, view.labels)
    assert hessians.shape == (len(view.labels), 3, 3)
    assert np.allclose(hessians, hessians.transpose(0, 2, 1))
    # The loss depends on z only through z / |z|: g . z = 0 and, differentiating, A z = -g.
    assert np.allclose(np.sum(gradients * view.outputs, axis=1), 0.0, atol=1e-12)
    assert np.allclose(np.einsum("ncd,nd->nc", hessians, view.outputs), -gradients, atol=1e-6)


def test_loss_hessian_matches_finite_differences_of_the_loss_gradient(detector, train_inputs, view):
    classifier = detector.classifier
    total = len(view.labels)
    hessians = output_hessians(classifier, view.outputs, view.labels)
    hessian = loss_hessian(view.features, hessians, np.arange(total), total)
    assert np.allclose(hessian, hessian.T, atol=1e-12)
    theta = last_layer_parameters(classifier)

    def gradient(at):
        twin = with_theta(classifier, at)
        _, grads = twin.loss_and_gradients(train_inputs.features, train_inputs.structure, train_inputs.labels)
        return last_layer_slice(twin, flatten(grads))

    for column in np.random.default_rng(0).choice(len(theta), size=6, replace=False):
        offset = np.zeros(len(theta))
        offset[column] = 1e-5
        numeric = (gradient(theta + offset) - gradient(theta - offset)) / 2e-5
        assert np.allclose(hessian[:, column], numeric, atol=1e-6)


def test_loss_hessian_of_a_partition_sums_to_the_whole(view, detector):
    total = len(view.labels)
    hessians = output_hessians(detector.classifier, view.outputs, view.labels)
    first, second = np.arange(0, total // 2), np.arange(total // 2, total)
    whole = loss_hessian(view.features, hessians, np.arange(total), total)
    parts = loss_hessian(view.features, hessians, first, total) + loss_hessian(view.features, hessians, second, total)
    assert np.allclose(parts, whole, atol=1e-12)
    assert np.all(loss_hessian(view.features, hessians, first[:0], total) == 0.0)


def test_loss_hessian_by_hand_for_one_node():
    # phi = [1, 2], A = [[1, 0], [0, 3]]: phi phi^T (x) A with entry (f c, g d) = phi_f phi_g A_cd.
    out = loss_hessian(np.array([[1.0, 2.0]]), np.array([[[1.0, 0.0], [0.0, 3.0]]]), np.array([0]), 2)
    expected = np.array([[1, 0, 2, 0], [0, 3, 0, 6], [2, 0, 4, 0], [0, 6, 0, 12]]) / 2
    assert out.tolist() == expected.tolist()


# End to end on the FLASH-style detector


@pytest.fixture(scope="module")
def setting(bench):
    units = training_units(bench.train, UnitKind.PROCESS_TREE)
    return units, sorted(bench.truth.malicious_processes(Split.TEST))


def test_system_unit_gradients_are_shares_of_the_mean_loss_gradient(bench, detector, train_inputs, setting):
    units, targets = setting
    test = GraphInputs.of(detector, bench.test, bench.test.class_labels())
    total = len(train_inputs.labels)
    rows = [np.arange(0, total // 3), np.arange(total // 3, total)]
    system = build_system(detector.classifier, train_inputs, test, rows, np.array([0, 1]))
    assert np.allclose(system.unit_gradients.sum(axis=0), system.mean_gradient, atol=1e-14)
    own = system.unit_hessians()
    decay = SMALL.classifier.weight_decay * np.eye(len(system.hessian))
    assert np.allclose(own[0] + own[1] + decay, system.hessian, atol=1e-12)
    assert system.target_gradients.shape == (2, len(system.hessian))


def test_last_layer_influence_shapes_baseline_and_diagnostics(bench, detector, setting):
    units, targets = setting
    result = last_layer_influence(detector, bench.train, bench.observed_train_labels(), bench.test, targets, units)
    assert set(result.matrices) == set(InfluenceVariant)
    scores = detector.score_by_node(bench.test)
    for matrix in result.matrices.values():
        assert matrix.units == tuple(u.unit_id for u in units) and matrix.targets == tuple(targets)
        assert matrix.deltas.shape == (len(units), len(targets)) and np.all(np.isfinite(matrix.deltas))
        assert matrix.baseline.tolist() == [scores[t] for t in targets]
        assert len(matrix.refit_seconds) == len(units) and matrix.refit_seconds[0] > 0
    d = result.diagnostics
    assert d.parameters == (2 * SMALL.classifier.hidden + 1) * 3
    assert d.shift == max(0.0, -d.min_eigenvalue) and d.min_eigenvalue <= d.max_eigenvalue
    assert d.damping == 1e-3 and d.weight_decay == 5e-4 and d.stationarity_gap > 0


def test_representer_matrix_equals_its_kernel_form(bench, detector, train_inputs, setting):
    units, targets = setting
    result = last_layer_influence(detector, bench.train, bench.observed_train_labels(), bench.test, targets, units)
    classifier = detector.classifier
    view = LastLayerView.of(classifier, train_inputs)
    test_view = LastLayerView.of(classifier, GraphInputs.of(detector, bench.test, bench.test.class_labels()))
    decay, total = SMALL.classifier.weight_decay, len(view.labels)
    alpha = -output_loss_gradients(classifier, view.outputs, view.labels) / (decay * total)
    score_out = output_score_gradients(detector.classifier, test_view.outputs, test_view.labels)
    index = bench.test.node_index()
    unit, target = units[2], targets[0]
    t = index[target]
    rows = unit_rows(bench.train, unit)
    # The unit's contribution to the target's output, sum_i alpha_i (phi_i . phi_t), removed and
    # followed along the score's gradient in z_t.
    contribution = (alpha[rows] * (view.features[rows] @ test_view.features[t])[:, None]).sum(axis=0)
    expected = -contribution @ score_out[t]
    assert result.matrices[InfluenceVariant.REPRESENTER].deltas[2, 0] == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_iterative_solvers_reproduce_the_direct_influence(bench, detector, setting):
    units, targets = setting
    labels = bench.observed_train_labels()
    direct = last_layer_influence(detector, bench.train, labels, bench.test, targets, units, InfluenceConfig(0.01))
    reference = direct.matrices[InfluenceVariant.INFLUENCE].deltas
    cg = InfluenceConfig(0.01, solver=SolverConfig(Solver.CG, tolerance=1e-12))
    by_cg = last_layer_influence(detector, bench.train, labels, bench.test, targets, units, cg)
    assert np.allclose(by_cg.matrices[InfluenceVariant.INFLUENCE].deltas, reference, rtol=1e-6, atol=1e-9)
    # Solver choice affects only the first-order variant.
    newton = InfluenceVariant.NEWTON
    assert np.array_equal(by_cg.matrices[newton].deltas, direct.matrices[newton].deltas)


def test_more_damping_shrinks_the_influence_estimates(bench, detector, setting):
    units, targets = setting
    labels = bench.observed_train_labels()
    norms = []
    for damping in (1e-3, 1e-1, 10.0):
        config = InfluenceConfig(damping)
        result = last_layer_influence(detector, bench.train, labels, bench.test, targets, units, config)
        norms.append(np.linalg.norm(result.matrices[InfluenceVariant.INFLUENCE].deltas))
    assert norms[0] > norms[1] > norms[2]


def test_no_units_or_targets_give_empty_matrices(bench, detector, setting):
    units, targets = setting
    labels = bench.observed_train_labels()
    empty = last_layer_influence(detector, bench.train, labels, bench.test, [], units)
    assert empty.matrices[InfluenceVariant.NEWTON].deltas.shape == (len(units), 0)
    none = last_layer_influence(detector, bench.train, labels, bench.test, targets, [])
    assert none.matrices[InfluenceVariant.INFLUENCE].deltas.shape == (0, len(targets))


def test_config_validation():
    with pytest.raises(ValueError):
        InfluenceConfig(damping=-1.0)
    with pytest.raises(ValueError):
        InfluenceConfig(hessian_step=0.0)
