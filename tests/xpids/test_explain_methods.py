"""Tests for the event-scoring methods: definitions, completeness and reproducibility."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import SMALL, fitted, fork_chain  # noqa: E402
from xpids.detectors import TokenRarityDetector  # noqa: E402
from xpids.explain.local_model import LocalEventModel, MaskMode  # noqa: E402
from xpids.explain.methods import (  # noqa: E402
    gradient_scores,
    integrated_gradient_scores,
    occlusion_scores,
    random_scores,
    rarity_scores,
    shapley_scores,
)


@pytest.fixture(scope="module")
def model():
    graph = fork_chain()
    return LocalEventModel(fitted(SMALL, graph), graph, "c")


def test_occlusion_is_the_fall_after_removing_one_event(model):
    scores = occlusion_scores(model)
    full = model.scores_without_masking([range(6)])[0]
    without_third = model.scores_without_masking([[0, 1, 2, 4, 5]])[0]
    assert scores.shape == (6,)
    assert scores[3] == pytest.approx(full - without_third, abs=1e-12)


def test_shapley_scores_sum_to_the_total_effect(model):
    full, empty = model.scores_without_masking([range(6), []])
    for orders in (1, 5):
        scores = shapley_scores(model, orders, np.random.default_rng(0))
        assert scores.sum() == pytest.approx(full - empty, abs=1e-12)


def test_integrated_gradients_are_complete(model):
    full = model.anomaly(model.forward(model.full_mask(), mode=MaskMode.ZERO_BASELINE))[0]
    zero = model.anomaly(model.forward(np.zeros((1, 6)), mode=MaskMode.ZERO_BASELINE))[0]
    assert integrated_gradient_scores(model, 4000).sum() == pytest.approx(full - zero, abs=1e-4)


def test_deletion_gradient_sums_to_zero_because_weights_are_scale_free(model):
    scores = gradient_scores(model)
    assert np.abs(scores).max() > 1e-6
    assert scores.sum() == pytest.approx(0.0, abs=1e-12)


def test_rarity_scores_use_the_rarest_token_among_training_processes(model):
    graph = model.graph
    reference = TokenRarityDetector().fit(graph, graph.class_labels())
    scores = rarity_scores(model, reference)
    # Four training processes. Event 0 is (exec-a, fork, exec-b), found on 2, 3 and 3 of them.
    assert scores[0] == pytest.approx(-math.log((2 + 1) / (4 + 2)))
    # Event 3 is (exec-b, write, /g), found on 3, 1 and 2 of them.
    assert scores[3] == pytest.approx(-math.log((1 + 1) / (4 + 2)))


def test_random_scores_follow_the_generator(model):
    first, second = (random_scores(model, np.random.default_rng(4)) for _ in range(2))
    assert np.array_equal(first, second) and first.shape == (6,)


def test_invalid_sample_sizes_are_rejected(model):
    with pytest.raises(ValueError):
        shapley_scores(model, 0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        integrated_gradient_scores(model, 0)
