"""Tests for withheld messages, node-level message dropout and losses restricted to some nodes."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.sage import GraphSageClassifier, GraphStructure, SageConfig, WithheldMessages, init_params  # noqa: E402

SOURCES, TARGETS = [0, 0, 1, 2, 3, 3, 5], [1, 2, 4, 4, 5, 6, 6]
LABELS = [0, 1, 1, 0, 2, 1, 2]


def features(seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(7, 4))


def test_withheld_nodes_receive_zeros_and_still_send():
    graph = WithheldMessages(GraphStructure.build(3, [0, 1, 1], [1, 2, 0]), np.array([1.0, 0.0, 1.0]))
    # Edges 0->1 (withheld), 1->2, 1->0.
    assert graph.mean_neighbours(np.array([[2.0], [3.0], [5.0]])).ravel().tolist() == [3.0, 0.0, 3.0]


def test_withheld_backward_is_the_adjoint():
    rng = np.random.default_rng(0)
    base = GraphStructure.build(6, rng.integers(0, 6, 15), rng.integers(0, 6, 15))
    graph = WithheldMessages(base, np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0]))
    h, g = rng.normal(size=(6, 4)), rng.normal(size=(6, 4))
    assert np.sum(graph.mean_neighbours(h) * g) == pytest.approx(np.sum(h * graph.mean_neighbours_backward(g)))


def test_withholding_equals_removing_the_incoming_edges():
    model = GraphSageClassifier(SageConfig(hidden=5))
    model.params = init_params(4, model.config, np.random.default_rng(1))
    x, withheld = features(), {4, 6}
    receives = np.array([0.0 if i in withheld else 1.0 for i in range(7)])
    masked = model.forward(x, WithheldMessages(model.structure(7, SOURCES, TARGETS), receives)).probabilities
    kept = [(s, t) for s, t in zip(SOURCES, TARGETS) if t not in withheld]
    removed = model.predict_proba(x, [s for s, _ in kept], [t for _, t in kept])
    assert np.allclose(masked, removed, atol=1e-14)


def test_gradients_with_withheld_messages_match_finite_differences():
    config = SageConfig(hidden=5)
    model = GraphSageClassifier(config)
    model.params = init_params(4, config, np.random.default_rng(3))
    x = features()
    graph = WithheldMessages(model.structure(7, SOURCES, TARGETS), np.array([1, 1, 0, 1, 1, 0, 1.0]))
    _, grads = model.loss_and_gradients(x, graph, LABELS)
    step = 1e-6
    for name, value in model.params.items():
        for index in list(np.ndindex(value.shape))[::3]:
            original = value[index]
            value[index] = original + step
            plus, _ = model.loss_and_gradients(x, graph, LABELS)
            value[index] = original - step
            minus, _ = model.loss_and_gradients(x, graph, LABELS)
            value[index] = original
            assert grads[name][index] == pytest.approx((plus - minus) / (2 * step), rel=1e-4, abs=1e-8), (name, index)


def test_message_dropout_changes_training_deterministically():
    def params(rate: float):
        config = SageConfig(hidden=5, epochs=5, message_dropout=rate)
        return GraphSageClassifier(config).fit(features(), SOURCES, TARGETS, LABELS).params["W_l1"]

    assert np.array_equal(params(0.5), params(0.5))
    assert not np.allclose(params(0.5), params(0.0))


def test_message_dropout_has_no_effect_without_edges_once_its_draws_are_discounted():
    # Without feature dropout, epochs draw nothing that matters except the withheld nodes; with no edges those
    # change nothing either.
    def params(rate: float):
        config = SageConfig(hidden=5, epochs=5, dropout=0.0, message_dropout=rate)
        return GraphSageClassifier(config).fit(features(), [], [], LABELS).params

    plain, dropped = params(0.0), params(0.5)
    assert all(np.array_equal(plain[name], dropped[name]) for name in plain)


@pytest.mark.parametrize("rate", [-0.1, 1.0])
def test_invalid_rate_is_rejected(rate):
    with pytest.raises(ValueError, match="message_dropout"):
        SageConfig(message_dropout=rate)


def test_labels_outside_the_loss_nodes_are_ignored():
    def params(last_label: int, nodes):
        labels = [*LABELS[:-1], last_label]
        config = SageConfig(hidden=5, epochs=5)
        return GraphSageClassifier(config).fit(features(), SOURCES, TARGETS, labels, nodes).params["W_r2"]

    assert np.array_equal(params(0, range(6)), params(2, range(6)))
    assert not np.array_equal(params(0, None), params(2, None))
    assert np.array_equal(params(2, range(7)), params(2, None))
