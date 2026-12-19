"""Tests for correct-class margins and their per-node parameter gradients."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.margins import (  # noqa: E402
    label_probabilities,
    margin_output_gradient,
    margins,
    node_margin_gradients,
    score_per_margin,
)
from xpids.attribution.tracin import GraphInputs, flatten  # noqa: E402
from xpids.attribution.whole_classifier import unflatten  # noqa: E402
from xpids.detectors import FlashConfig, FlashDetector  # noqa: E402
from xpids.embeddings import SkipGramConfig  # noqa: E402
from xpids.sage import SageConfig, softmax  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402

PROBS = np.array([[0.5, 0.25, 0.25], [0.1, 0.6, 0.3]])
LABELS = [0, 2]


def test_label_probabilities_and_margins_by_hand():
    assert label_probabilities(PROBS, LABELS).tolist() == [0.5, 0.3]
    got = margins(PROBS, LABELS)
    assert got[0] == pytest.approx(0.0)
    assert got[1] == pytest.approx(math.log(0.3 / 0.7))


def test_margin_output_gradient_by_hand():
    grad = margin_output_gradient(PROBS, LABELS)
    assert grad[0].tolist() == pytest.approx([1.0, -0.5, -0.5])
    assert grad[1].tolist() == pytest.approx([-0.1 / 0.7, -0.6 / 0.7, 1.0])


def test_margin_output_gradient_matches_finite_differences_of_softmax_margins():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(4, 3))
    labels = [0, 1, 2, 1]
    grad = margin_output_gradient(softmax(logits), labels)
    h = 1e-6
    for i in range(4):
        for c in range(3):
            up, down = logits.copy(), logits.copy()
            up[i, c] += h
            down[i, c] -= h
            numeric = (margins(softmax(up), labels)[i] - margins(softmax(down), labels)[i]) / (2 * h)
            assert grad[i, c] == pytest.approx(numeric, abs=1e-6)


def test_single_softmax_loss_gradient_is_minus_one_minus_p_times_margin_gradient():
    p = softmax(np.array([[0.3, -1.0, 2.0]]))
    loss_grad = p - np.eye(3)[[1]]
    q = 1.0 - p[0, 1]
    assert np.allclose(loss_grad, -q * margin_output_gradient(p, [1]))


def test_score_per_margin_is_the_derivative_of_one_minus_sigmoid():
    assert score_per_margin(PROBS, LABELS).tolist() == pytest.approx([-0.25, -0.21])
    f = 0.4
    h = 1e-6
    numeric = ((1 - 1 / (1 + math.exp(-(f + h)))) - (1 - 1 / (1 + math.exp(-(f - h))))) / (2 * h)
    p = 1 / (1 + math.exp(-f))
    assert numeric == pytest.approx(-p * (1 - p), rel=1e-6)


def test_margin_is_capped_when_the_label_probability_is_one():
    got = margins(np.array([[1.0, 0.0]]), [0])
    assert math.isfinite(got[0])
    assert np.all(np.isfinite(margin_output_gradient(np.array([[1.0, 0.0]]), [0])))


@pytest.fixture(scope="module")
def fitted():
    bench = generate_benchmark(BenchmarkConfig(seed=2, train_sessions=6, test_sessions=3, test_attacks=1))
    config = FlashConfig(
        SkipGramConfig(vector_size=6, epochs=1),
        SageConfig(hidden=5, epochs=4, dropout=0.0, double_softmax=False, normalize_output=False),
    )
    detector = FlashDetector(config).fit(bench.train, bench.observed_train_labels())
    return detector, GraphInputs.of(detector, bench.train, bench.observed_train_labels())


def test_node_margin_gradients_match_finite_differences(fitted):
    detector, inputs = fitted
    classifier = detector.classifier
    rows = [0, 3, len(inputs.labels) - 1]
    grads = node_margin_gradients(classifier, inputs, rows)
    theta = flatten(classifier.params)
    assert grads.shape == (3, theta.size)
    rng = np.random.default_rng(1)
    direction = rng.normal(size=theta.size)
    h = 1e-6

    def node_margins(vector):
        cache = classifier.at(unflatten(vector, classifier.params)).forward(inputs.features, inputs.structure)
        return margins(cache.probabilities[rows], inputs.labels[rows])

    numeric = (node_margins(theta + h * direction) - node_margins(theta - h * direction)) / (2 * h)
    assert grads @ direction == pytest.approx(numeric, rel=1e-5, abs=1e-7)


def test_node_margin_gradients_of_no_rows_is_empty(fitted):
    detector, inputs = fitted
    assert node_margin_gradients(detector.classifier, inputs, []).shape[0] == 0
