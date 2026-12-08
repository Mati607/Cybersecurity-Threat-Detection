"""Tests for the token baseline detectors, with hand-computed scores."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")

from xpids.detectors import NaiveBayesTypeDetector, TokenRarityDetector, VocabularyDetector  # noqa: E402
from xpids.graph import (  # noqa: E402
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402


def graph(events):
    """Build a graph from ``(actor, exec, action, object, object_type, path)`` tuples."""
    g = ProvenanceGraph()
    for i, (actor, exec_name, action, obj, obj_type, path) in enumerate(events):
        g.add_node(ProvenanceNode(actor, NodeType.PROCESS, exec_name))
        g.add_node(ProvenanceNode(obj, obj_type, path))
        g.add_event(ProvenanceEvent(actor, obj, action, i, exec_name, ObjectProperties(path=path)))
    return g


F = NodeType.FILE
TRAIN = graph([
    ("p1", "bash", EventType.READ, "f1", F, "/etc/a"),
    ("p2", "bash", EventType.READ, "f1", F, "/etc/a"),
])
TEST = graph([("p3", "bash", EventType.WRITE, "f2", F, "/tmp/x")])


def fitted(detector):
    return detector.fit(TRAIN, TRAIN.class_labels())


def test_hand_graph_layout():
    assert TRAIN.node_order() == ["p1", "f1", "p2"]
    assert TRAIN.class_labels() == [0, 1, 0]


def test_vocabulary_scores_fraction_of_unseen_distinct_tokens():
    detector = fitted(VocabularyDetector())
    assert detector.score(TEST) == [pytest.approx(2 / 3), pytest.approx(2 / 3)]
    assert detector.score(TRAIN) == [0.0, 0.0, 0.0]


def test_token_rarity_mean_surprisal_by_hand():
    detector = fitted(TokenRarityDetector(alpha=1.0))
    # process class: 2 training nodes, each containing bash, EVENT_READ and /etc/a
    expected_process = (math.log(4 / 3) + 2 * math.log(4)) / 3
    # file class: 1 training node
    expected_file = (math.log(3 / 2) + 2 * math.log(3)) / 3
    assert detector.score(TEST) == [pytest.approx(expected_process), pytest.approx(expected_file)]
    assert detector.score_by_node(TRAIN)["p1"] == pytest.approx(math.log(4 / 3))


def test_naive_bayes_falls_back_to_the_prior_for_unseen_tokens():
    detector = fitted(NaiveBayesTypeDetector(alpha=1.0))
    # priors with alpha 1 over counts (2 processes, 1 file, 0 flows): 3/6, 2/6, 1/6
    assert detector.log_prior.tolist() == pytest.approx([math.log(1 / 2), math.log(1 / 3), math.log(1 / 6)])
    only_unseen = graph([("p9", "zsh", EventType.WRITE, "f9", F, "/new")])
    # "zsh", EVENT_WRITE and "/new" are all unseen, so the posterior equals the prior
    assert detector.score(only_unseen) == [pytest.approx(1 / 2), pytest.approx(2 / 3)]


def test_naive_bayes_posterior_by_hand():
    detector = fitted(NaiveBayesTypeDetector(alpha=1.0))
    # Token counts per class: processes 2 of each token, file 2 of each, flows none.
    # With alpha 1 every class likelihood is 1/3 per token, so the posterior equals the prior.
    posterior = detector.class_posteriors(TRAIN)
    assert posterior[0].tolist() == pytest.approx([1 / 2, 1 / 3, 1 / 6])
    assert posterior.sum(axis=1).tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_naive_bayes_label_noise_moves_the_prior():
    train = graph([("p1", "bash", EventType.READ, "f1", F, "/etc/a")])
    # identical token counts per class, so only the priors differ:
    # labels (process, file) give prior 2/5 for processes; (file, file) give 1/5
    assert NaiveBayesTypeDetector().fit(train, [0, 1]).score(train)[0] == pytest.approx(1 - 2 / 5)
    assert NaiveBayesTypeDetector().fit(train, [1, 1]).score(train)[0] == pytest.approx(1 - 1 / 5)


def test_naive_bayes_likelihoods_by_hand():
    train = graph([
        ("p1", "bash", EventType.READ, "f1", F, "/a"),
        ("p1", "bash", EventType.CONNECT, "n1", NodeType.NETFLOW, "192.0.2.4"),
    ])
    detector = NaiveBayesTypeDetector(alpha=1.0).fit(train, [0, 1, 2])
    # vocabulary of 5 tokens; smoothed counts for n1's tokens (bash, EVENT_CONNECT, 192.0.2.4):
    # process class 3, 2, 2 of 11; file class 2, 1, 1 of 8; flow class 2, 2, 2 of 8; equal priors
    joint = [(3 * 2 * 2) / 11 ** 3, (2 * 1 * 1) / 8 ** 3, (2 * 2 * 2) / 8 ** 3]
    assert detector.score_by_node(train)["n1"] == pytest.approx(1 - joint[2] / sum(joint))


def test_detectors_reject_misaligned_labels():
    for detector in (VocabularyDetector(), TokenRarityDetector(), NaiveBayesTypeDetector()):
        with pytest.raises(ValueError):
            detector.fit(TRAIN, [0, 1])


def test_alpha_must_be_positive():
    with pytest.raises(ValueError):
        TokenRarityDetector(alpha=0)
    with pytest.raises(ValueError):
        NaiveBayesTypeDetector(alpha=-1)


@pytest.mark.parametrize("factory", [VocabularyDetector, TokenRarityDetector, NaiveBayesTypeDetector])
def test_detectors_score_every_benchmark_node_deterministically(factory):
    bench = generate_benchmark(BenchmarkConfig(seed=1, train_sessions=30, test_sessions=15, test_attacks=2))
    first = factory().fit(bench.train, bench.observed_train_labels()).score(bench.test)
    second = factory().fit(bench.train, bench.observed_train_labels()).score(bench.test)
    assert first == second and len(first) == len(bench.test.node_order())
    assert all(math.isfinite(s) and s >= 0 for s in first)
