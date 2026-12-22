"""Tests for the skip-gram embeddings, positional encoding and node features."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from xpids.embeddings import (  # noqa: E402
    SkipGramConfig,
    SkipGramModel,
    context_pairs,
    node_feature,
    node_features,
    positional_encoding,
    sample_noise,
)
from xpids.numeric import ScatterPlan, scatter_add  # noqa: E402


def test_positional_encoding_by_hand():
    pe = positional_encoding(3, 4)
    # w_0 = 1, w_1 = 10000 ** (-2 / 4) = 0.01
    assert pe[0].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert pe[1] == pytest.approx([math.sin(1), math.cos(1), math.sin(0.01), math.cos(0.01)])
    assert pe[2] == pytest.approx([math.sin(2), math.cos(2), math.sin(0.02), math.cos(0.02)])


def test_positional_encoding_rejects_odd_dimension():
    with pytest.raises(ValueError):
        positional_encoding(2, 3)


def test_context_pairs_by_hand():
    pairs = context_pairs([[0, 1, 2], [3]], window=1)
    assert pairs.tolist() == [[0, 1], [1, 0], [1, 2], [2, 1]]
    assert context_pairs([[0, 1, 2]], window=5).shape == (6, 2)
    assert context_pairs([], window=2).shape == (0, 2)


def test_sample_noise_follows_distribution():
    rng = np.random.default_rng(0)
    assert set(sample_noise(np.array([0.0, 1.0, 0.0]), (50, 3), rng).ravel()) == {1}
    draws = sample_noise(np.array([0.25, 0.75]), (4000, 1), rng)
    assert abs(draws.mean() - 0.75) < 0.03


def test_scatter_add_matches_add_at():
    rng = np.random.default_rng(1)
    index = rng.integers(0, 5, size=40)
    values = rng.normal(size=(40, 3))
    expected = np.zeros((6, 3))
    np.add.at(expected, index, values)
    result = np.zeros((6, 3))
    scatter_add(result, index, values)
    assert np.allclose(result, expected)
    scatter_add(result, np.array([], dtype=int), np.zeros((0, 3)))
    assert np.allclose(result, expected)


def hand_model():
    model = SkipGramModel(SkipGramConfig(vector_size=2))
    model.index = {"a": 0, "b": 1}
    model.vectors = np.array([[1.0, 2.0], [3.0, 4.0]])
    return model


def test_node_feature_drops_unknown_tokens_before_positions():
    model = hand_model()
    pe = positional_encoding(4, 2)
    # known tokens a, b take positions 0 and 1: ([1, 2] + [0, 1] + [3, 4] + [sin 1, cos 1]) / 2
    expected = [(1 + 0 + 3 + math.sin(1)) / 2, (2 + 1 + 4 + math.cos(1)) / 2]
    assert node_feature(["a", "zz", "b"], model, pe) == pytest.approx(expected)
    assert node_feature(["zz"], model, pe).tolist() == [0.0, 0.0]


def test_node_feature_skips_encoding_beyond_encoder_length():
    model = hand_model()
    assert node_feature(["a", "b"], model, positional_encoding(1, 2)) == pytest.approx([2.0, 3.0])


def test_node_features_stacks_rows():
    features = node_features([["a"], [], ["b", "a"]], hand_model())
    assert features.shape == (3, 2)
    assert features[0] == pytest.approx([1.0, 3.0])
    assert features[1].tolist() == [0.0, 0.0]


def corpus():
    return [["a", "b"]] * 30 + [["c", "d"]] * 30


def test_skip_gram_is_deterministic_per_seed():
    config = SkipGramConfig(vector_size=4, window=1, epochs=3, batch_size=8, seed=3)
    first = SkipGramModel(config).fit(corpus())
    second = SkipGramModel(config).fit(corpus())
    other = SkipGramModel(SkipGramConfig(vector_size=4, window=1, epochs=3, batch_size=8, seed=4)).fit(corpus())
    assert np.array_equal(first.vectors, second.vectors)
    assert not np.array_equal(first.vectors, other.vectors)
    assert sorted(first.index) == ["a", "b", "c", "d"]


def test_skip_gram_learns_co_occurrence():
    config = SkipGramConfig(vector_size=8, window=1, epochs=40, batch_size=8, learning_rate=0.05, seed=0)
    model = SkipGramModel(config).fit(corpus())
    assert model.loss_history[-1] < model.loss_history[0]
    # input vectors of words that share contexts become similar: a and c both
    # never co-occur, while a's context b is the opposite of c's context d
    assert model.output[model.index["b"]] @ model.vector("a") > model.output[model.index["d"]] @ model.vector("a")
    assert model.output[model.index["d"]] @ model.vector("c") > model.output[model.index["b"]] @ model.vector("c")


def test_skip_gram_handles_empty_and_single_token_corpora():
    assert SkipGramModel().fit([]).vectors.shape == (0, 30)
    model = SkipGramModel(SkipGramConfig(vector_size=4)).fit([["only"]])
    assert model.has("only") and not model.has("other")
    assert model.loss_history == []


def test_config_validation():
    with pytest.raises(ValueError):
        SkipGramConfig(window=0)
    with pytest.raises(ValueError):
        SkipGramConfig(epochs=0)


def test_scatter_plan_is_reusable_and_equals_add_at():
    index = np.array([2, 0, 2, 3, 0])
    plan = ScatterPlan.build(index)
    assert (plan.order.tolist(), plan.unique.tolist(), plan.starts.tolist()) == ([1, 4, 0, 2, 3], [0, 2, 3], [0, 2, 4])
    for scale in (1.0, -2.0):
        values = scale * np.arange(10.0).reshape(5, 2)
        got, expected = np.ones((4, 2)), np.ones((4, 2))
        plan.add(got, values)
        np.add.at(expected, index, values)
        assert np.array_equal(got, expected)
