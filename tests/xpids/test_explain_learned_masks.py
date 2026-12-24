"""Tests for the learned masks."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import SMALL, fitted, fork_chain  # noqa: E402
from xpids.explain.learned_masks import MaskConfig, event_mask_scores, gnn_explainer, penalty, sigmoid  # noqa: E402
from xpids.explain.local_model import LocalEventModel  # noqa: E402


@pytest.fixture(scope="module")
def model():
    graph = fork_chain()
    return LocalEventModel(fitted(SMALL, graph), graph, "c")


def test_penalty_of_a_half_mask_by_hand():
    mask, active = np.full((1, 4), 0.5), np.array([[True, True, False, False]])
    value, gradient = penalty(mask, active, size=0.1, entropy=2.0, mean_size=False)
    assert value == pytest.approx(0.1 * 1.0 + 2.0 * math.log(2))
    assert gradient == pytest.approx(np.array([[0.1, 0.1, 0.0, 0.0]]))
    mean_value, mean_gradient = penalty(mask, active, size=0.1, entropy=0.0, mean_size=True)
    assert mean_value == pytest.approx(0.05)
    assert mean_gradient == pytest.approx(np.array([[0.05, 0.05, 0.0, 0.0]]))


def test_penalty_gradient_matches_finite_differences():
    mask, active = np.array([[0.2, 0.7, 0.9]]), np.ones((1, 3), dtype=bool)
    _, gradient = penalty(mask, active, 0.3, 0.8, True)
    for i in range(3):
        up, down = mask.copy(), mask.copy()
        up[0, i] += 1e-6
        down[0, i] -= 1e-6
        numeric = (penalty(up, active, 0.3, 0.8, True)[0] - penalty(down, active, 0.3, 0.8, True)[0]) / 2e-6
        assert gradient[0, i] == pytest.approx(numeric, abs=1e-6)


def test_penalty_without_active_entries_is_zero():
    value, gradient = penalty(np.full((1, 2), 0.5), np.zeros((1, 2), dtype=bool), 1.0, 1.0, False)
    assert value == 0.0 and not gradient.any()


@pytest.mark.parametrize("epochs", [1, 60])
def test_positive_messages_are_the_receptive_field_whatever_the_training(model, epochs):
    result = gnn_explainer(model, MaskConfig(epochs=epochs), np.random.default_rng(0), graph_nodes=6)
    assert result.positive_messages == {0, 2}
    assert set(np.flatnonzero(result.message_scores)) == {0, 2}
    assert result.feature_mask.shape == (3, 8)


def test_process_without_parent_gets_an_empty_edge_explanation():
    graph = fork_chain()
    root = LocalEventModel(fitted(SMALL, graph), graph, "a")
    result = gnn_explainer(root, MaskConfig(epochs=3), np.random.default_rng(0), graph_nodes=6)
    assert not result.message_scores.any() and result.positive_messages == frozenset()


def test_event_mask_reduces_its_objective(model):
    config = MaskConfig(epochs=100, edge_entropy=0.0, edge_size=0.0)
    learned = event_mask_scores(model, config, np.random.default_rng(0))[None]
    start = sigmoid(np.random.default_rng(0).normal(0.0, 0.1, (1, model.events)))
    before, after = (model.anomaly(model.forward(m))[0] for m in (start, learned))
    assert after > before
    assert np.all((learned > 0) & (learned < 1))


def test_learned_masks_are_reproducible(model):
    config = MaskConfig(epochs=5)
    runs = [event_mask_scores(model, config, np.random.default_rng(2)) for _ in range(2)]
    assert np.array_equal(*runs)


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        MaskConfig(epochs=0)
