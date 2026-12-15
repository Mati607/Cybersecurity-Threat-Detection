"""Tests for final-layer influence functions and representer points."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.influence import (  # noqa: E402
    LastLayerView,
    last_layer_parameters,
    loss_hessian,
    output_hessians,
    output_loss_gradients,
    output_score_gradients,
)
from xpids.attribution.tracin import GraphInputs, flatten, score_gradients  # noqa: E402
from xpids.detectors import FlashConfig, FlashDetector  # noqa: E402
from xpids.embeddings import SkipGramConfig  # noqa: E402
from xpids.sage import SageConfig, l2_normalize, softmax  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402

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
    ours = test_view.parameter_gradients(output_score_gradients(test_view.outputs, test_view.labels))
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
