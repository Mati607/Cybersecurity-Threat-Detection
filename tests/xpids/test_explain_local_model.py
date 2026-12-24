"""Tests for the local event-masked model against the full detector and finite differences."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import SMALL, SMALL_SYMMETRIC, fitted, fork_chain  # noqa: E402
from xpids.detectors import FlashDetector  # noqa: E402
from xpids.explain.local_model import LocalEventModel, MaskMode  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402
from xpids.truth import Split  # noqa: E402

CONFIGS = pytest.mark.parametrize("config", [SMALL, SMALL_SYMMETRIC], ids=["directed", "symmetric"])


@CONFIGS
@pytest.mark.parametrize("target", ["a", "b", "c", "f"])
def test_unmasked_score_equals_the_detectors(config, target):
    graph = fork_chain()
    detector = fitted(config, graph)
    model = LocalEventModel(detector, graph, target)
    expected = detector.score_by_node(graph)[target]
    for mode in MaskMode:
        assert model.anomaly(model.forward(model.full_mask(), mode=mode))[0] == pytest.approx(expected, abs=1e-12)
    assert model.scores_without_masking([range(model.events)])[0] == pytest.approx(expected, abs=1e-12)


@CONFIGS
def test_true_removal_equals_rescoring_the_filtered_graph(config):
    graph = fork_chain()
    detector = fitted(config, graph)
    model = LocalEventModel(detector, graph, "c")
    for dropped in ({0}, {2}, {4}, {0, 5}, {1, 2, 3}):
        columns = [i for i, e in enumerate(model.scope.events) if e not in dropped]
        removed = [graph.events[i] for i in dropped]
        smaller = graph.filter_events(lambda e: e not in removed)
        expected = detector.score_by_node(smaller)["c"]
        assert model.scores_without_masking([columns])[0] == pytest.approx(expected, abs=1e-12)


def test_true_removal_on_a_generated_benchmark():
    bench = generate_benchmark(BenchmarkConfig(seed=3, train_sessions=20, test_sessions=10, test_attacks=4))
    detector = FlashDetector(SMALL).fit(bench.train, bench.observed_train_labels())
    whole = detector.score_by_node(bench.test)
    rng = np.random.default_rng(0)
    for target in sorted(bench.truth.malicious_processes(Split.TEST)):
        model = LocalEventModel(detector, bench.test, target)
        kept = sorted(rng.choice(model.events, model.events // 2 + 1, replace=False).tolist())
        dropped = {id(bench.test.events[e]) for i, e in enumerate(model.scope.events) if i not in kept}
        smaller = detector.score_by_node(bench.test.filter_events(lambda e: id(e) not in dropped))
        full, part = model.scores_without_masking([range(model.events), kept])
        assert full == pytest.approx(whole[target], abs=1e-12)
        if target in smaller:
            assert part == pytest.approx(smaller[target], abs=1e-12)


def test_deletion_weights_are_scale_free_and_zero_baseline_weights_are_not():
    graph = fork_chain()
    model = LocalEventModel(fitted(SMALL, graph), graph, "c")
    mask = np.array([[0.9, 0.2, 0.7, 0.4, 0.6, 0.3]])
    deletion = [model.anomaly(model.forward(m))[0] for m in (mask, 0.1 * mask)]
    baseline = [model.anomaly(model.forward(m, mode=MaskMode.ZERO_BASELINE))[0] for m in (mask, 0.1 * mask)]
    assert deletion[0] == pytest.approx(deletion[1], abs=1e-12)
    assert abs(baseline[0] - baseline[1]) > 1e-6


@CONFIGS
@pytest.mark.parametrize("mode", list(MaskMode))
def test_gradients_match_finite_differences(config, mode):
    graph = fork_chain()
    model = LocalEventModel(fitted(config, graph), graph, "c")
    rng = np.random.default_rng(1)
    tokens, messages = rng.uniform(0.3, 0.9, (2, 2, model.events))
    features = rng.uniform(0.3, 0.9, (2, len(model.scope.nodes), 8))
    masks = [tokens, messages, features]
    gradients = model.anomaly_gradient(model.forward(*masks, mode=mode))
    step = 1e-6
    for position, analytic in enumerate((gradients.tokens, gradients.messages, gradients.features)):
        for index in list(np.ndindex(analytic.shape))[:: max(1, analytic.size // 25)]:
            values = []
            for sign in (1, -1):
                moved = [m.copy() for m in masks]
                moved[position][index] += sign * step
                values.append(model.anomaly(model.forward(*moved, mode=mode))[index[0]])
            assert analytic[index] == pytest.approx((values[0] - values[1]) / (2 * step), abs=1e-6)


def test_empty_scope_is_the_score_of_a_node_without_features_or_messages():
    graph = fork_chain()
    detector = fitted(SMALL, graph)
    model = LocalEventModel(detector, graph, "c")
    probabilities = detector.classifier.predict_proba(np.zeros((1, 8)), [], [])
    expected = 1.0 - probabilities[0, 0]
    assert model.scores_without_masking([[]])[0] == pytest.approx(expected, abs=1e-12)
    zero = model.forward(np.zeros((1, model.events)), mode=MaskMode.ZERO_BASELINE)
    assert model.anomaly(zero)[0] == pytest.approx(expected, abs=1e-12)
