"""Tests for the numpy GraphSAGE classifier: aggregation, gradients, training."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.sage import (  # noqa: E402
    Activation,
    AdamState,
    GraphSageClassifier,
    GraphStructure,
    SageConfig,
    init_params,
    l2_normalize,
)


def test_mean_neighbours_by_hand_counts_each_edge():
    graph = GraphStructure.build(3, [0, 1, 1], [2, 2, 2])
    h = np.array([[1.0, 0.0], [0.0, 3.0], [5.0, 5.0]])
    out = graph.mean_neighbours(h)
    assert out[2].tolist() == pytest.approx([1 / 3, 2.0])
    assert out[0].tolist() == [0.0, 0.0] and out[1].tolist() == [0.0, 0.0]
    assert graph.in_degree.tolist() == [0.0, 0.0, 3.0]


def test_symmetric_structure_adds_reverse_edges():
    graph = GraphStructure.build(3, [0, 1], [2, 2], symmetric=True)
    h = np.array([[1.0], [3.0], [10.0]])
    assert graph.mean_neighbours(h).ravel().tolist() == [10.0, 10.0, 2.0]


def test_mean_neighbours_backward_is_the_adjoint():
    rng = np.random.default_rng(0)
    graph = GraphStructure.build(6, rng.integers(0, 6, 15), rng.integers(0, 6, 15))
    h, g = rng.normal(size=(6, 4)), rng.normal(size=(6, 4))
    assert np.sum(graph.mean_neighbours(h) * g) == pytest.approx(np.sum(h * graph.mean_neighbours_backward(g)))


def test_l2_normalize_by_hand_and_zero_rows():
    y, norms = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert y[0].tolist() == pytest.approx([0.6, 0.8])
    assert y[1].tolist() == [0.0, 0.0]
    assert norms.ravel()[0] == pytest.approx(5.0)


def numeric_gradient(model, x, graph, labels, nodes, mask, name, index, step=1e-6):
    original = model.params[name][index]
    model.params[name][index] = original + step
    plus, _ = model.loss_and_gradients(x, graph, labels, nodes, mask)
    model.params[name][index] = original - step
    minus, _ = model.loss_and_gradients(x, graph, labels, nodes, mask)
    model.params[name][index] = original
    return (plus - minus) / (2 * step)


@pytest.mark.parametrize("double_softmax", [True, False])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("normalize_output", [True, False])
def test_gradients_match_finite_differences(double_softmax, symmetric, normalize_output):
    rng = np.random.default_rng(7)
    config = SageConfig(hidden=5, double_softmax=double_softmax, symmetric=symmetric, normalize_output=normalize_output)
    model = GraphSageClassifier(config)
    model.params = init_params(4, config, rng)
    x = rng.normal(size=(7, 4))
    graph = model.structure(7, [0, 0, 1, 2, 3, 3, 5], [1, 2, 4, 4, 5, 6, 6])
    labels = [0, 1, 1, 0, 2, 1, 2]
    nodes = [1, 3, 4, 6]
    mask = (rng.random((7, 5)) < 0.7) / 0.7
    _, grads = model.loss_and_gradients(x, graph, labels, nodes, mask)
    for name, value in model.params.items():
        for index in [tuple(i) for i in np.ndindex(value.shape)][::3]:
            expected = numeric_gradient(model, x, graph, labels, nodes, mask, name, index)
            assert grads[name][index] == pytest.approx(expected, rel=1e-4, abs=1e-8), (name, index)


def test_adam_first_step_moves_by_learning_rate():
    params = {"w": np.array([1.0, -2.0])}
    state = AdamState.zeros_like(params)
    state.step(params, {"w": np.array([0.5, -4.0])}, learning_rate=0.1)
    assert params["w"].tolist() == pytest.approx([0.9, -1.9], abs=1e-6)


def toy_graph(rng, nodes=60):
    labels = np.arange(nodes) % 3
    x = np.eye(3)[labels] + 0.1 * rng.normal(size=(nodes, 3))
    sources = [i for i in range(nodes) if labels[i] == 0]
    targets = [(i + 1) % nodes for i in sources]
    return x, sources, targets, labels


def test_fit_is_deterministic_and_learns_a_separable_toy():
    x, sources, targets, labels = toy_graph(np.random.default_rng(0))
    config = SageConfig(hidden=8, epochs=60, seed=2)
    first = GraphSageClassifier(config).fit(x, sources, targets, labels)
    second = GraphSageClassifier(config).fit(x, sources, targets, labels)
    assert all(np.array_equal(first.params[k], second.params[k]) for k in first.params)
    assert first.loss_history[-1] < first.loss_history[0]
    probabilities = first.predict_proba(x, sources, targets)
    assert probabilities.shape == (60, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities.argmax(axis=1) == labels).mean() == 1.0


def test_double_softmax_output_is_compressed():
    x, sources, targets, labels = toy_graph(np.random.default_rng(1))
    model = GraphSageClassifier(SageConfig(hidden=8, epochs=60)).fit(x, sources, targets, labels)
    # the output layer is L2-normalised, so no logit exceeds 1 in magnitude and
    # the largest class probability is at most e / (e + 2 e^-1)
    bound = np.e / (np.e + 2 / np.e)
    assert model.predict_proba(x, sources, targets).max() <= bound + 1e-9


def test_config_validation():
    with pytest.raises(ValueError):
        SageConfig(dropout=1.0)
    with pytest.raises(ValueError):
        SageConfig(classes=1)


def test_unnormalised_output_passes_logits_through_unchanged():
    model = GraphSageClassifier(SageConfig(normalize_output=False))
    z = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    y, norms = model.normalize_output(z)
    assert y is z and norms.tolist() == [[1.0], [1.0]]
    grad = np.array([[1.0, -2.0, 0.5], [0.0, 1.0, 0.0]])
    assert model.normalize_output_backward(y, norms, grad) is grad
    normalised = GraphSageClassifier(SageConfig())
    assert normalised.normalize_output(z)[0][0].tolist() == pytest.approx([0.6, 0.8, 0.0])


@pytest.mark.parametrize("activation", ["relu", "softplus"])
def test_gradients_match_finite_differences_without_hidden_normalisation(activation):
    rng = np.random.default_rng(11)
    config = SageConfig(hidden=4, double_softmax=False, normalize_output=False, normalize_hidden=False, activation=activation)
    model = GraphSageClassifier(config)
    model.params = init_params(3, config, rng)
    x = rng.normal(size=(6, 3))
    graph = model.structure(6, [0, 1, 1, 2, 4], [1, 2, 3, 5, 5])
    labels = [0, 1, 2, 0, 1, 2]
    mask = (rng.random((6, 4)) < 0.8) / 0.8
    _, grads = model.loss_and_gradients(x, graph, labels, None, mask)
    for name, value in model.params.items():
        for index in [tuple(i) for i in np.ndindex(value.shape)][::2]:
            expected = numeric_gradient(model, x, graph, labels, None, mask, name, index)
            assert grads[name][index] == pytest.approx(expected, rel=1e-4, abs=1e-8), (name, index)


def test_unnormalised_hidden_layer_passes_activations_through():
    config = SageConfig(hidden=2, classes=2, normalize_hidden=False, normalize_output=False, double_softmax=False)
    model = GraphSageClassifier(config)
    model.params = {
        "W_l1": np.zeros((1, 2)),
        "b_l1": np.array([0.0, 0.0]),
        "W_r1": np.array([[2.0, -3.0]]),
        "W_l2": np.zeros((2, 2)),
        "b_l2": np.zeros(2),
        "W_r2": np.eye(2),
    }
    cache = model.forward(np.array([[1.5]]), model.structure(1, [], []))
    assert cache.h1.tolist() == [[3.0, 0.0]]
    assert cache.y2.tolist() == [[3.0, 0.0]]


def test_softplus_and_its_derivative():
    y = np.array([-30.0, -1.0, 0.0, 2.0, 40.0])
    assert Activation.SOFTPLUS.apply(y) == pytest.approx(np.log1p(np.exp(y)))
    step = 1e-6
    numeric = (Activation.SOFTPLUS.apply(y + step) - Activation.SOFTPLUS.apply(y - step)) / (2 * step)
    assert Activation.SOFTPLUS.derivative(y) == pytest.approx(numeric, abs=1e-8)
    assert Activation.RELU.derivative(y).tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert SageConfig(activation="softplus").activation is Activation.SOFTPLUS


def test_given_neighbour_means_change_nothing():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 3))
    model = GraphSageClassifier(SageConfig(hidden=4, epochs=2)).fit(x, [0, 1, 2, 2], [1, 2, 3, 4], [0, 1, 2, 0, 1])
    graph = model.structure(5, [0, 1, 2, 2], [1, 2, 3, 4])
    loss, grads = model.loss_and_gradients(x, graph, [0, 1, 2, 0, 1])
    again, reused = model.loss_and_gradients(x, graph, [0, 1, 2, 0, 1], neighbours=graph.mean_neighbours(x))
    assert again == loss
    assert all(np.array_equal(grads[name], reused[name]) for name in grads)
