"""Tests for benchmark statistics, on a hand-built benchmark."""

from __future__ import annotations

import pytest

from xpids.graph import EventType, NodeType, ObjectProperties, ProvenanceEvent, ProvenanceGraph, ProvenanceNode
from xpids.stats import benchmark_stats, corruption_stats, difficulty_stats, split_stats
from xpids.synth import BenchmarkConfig, generate_benchmark
from xpids.synth.generator import Benchmark
from xpids.truth import AttackChain, GroundTruth, PoisonedSample, Split


def graph_of(rows) -> ProvenanceGraph:
    graph = ProvenanceGraph()
    for actor, exec_name, obj, path in rows:
        graph.add_node(ProvenanceNode(actor, NodeType.PROCESS, exec_name))
        graph.add_node(ProvenanceNode(obj, NodeType.FILE, path))
        graph.add_event(ProvenanceEvent(actor, obj, EventType.READ, len(graph), exec_name, ObjectProperties(path=path)))
    return graph


@pytest.fixture
def tiny() -> Benchmark:
    train = graph_of([("a", "cat", "f1", "/etc/hosts"), ("b", "ls", "f2", "/etc/ld.so.cache")])
    test = graph_of([
        ("x", "cat", "f1", "/etc/hosts"),       # benign, nothing unseen
        ("y", "ls", "f3", "/tmp/new"),          # benign, unseen path
        ("m", "evil", "f4", "/etc/hosts"),      # malicious, unseen exec
        ("n", "cat", "f1", "/etc/hosts"),       # malicious, nothing unseen
    ])
    truth = GroundTruth(
        chains=[AttackChain("t", "tmpl", Split.TEST, (2, 3), frozenset({"m", "n", "f4"}),
                            frozenset({"m", "n"}), "m"),
                AttackChain("c", "tmpl", Split.TRAIN, (1,), frozenset({"b"}), frozenset({"b"}), "b")],
        poisoned=[PoisonedSample("a", frozenset({"a"}), "tmpl")],
        flipped_train_labels={"f1": 2},
    )
    truth.noise_events[Split.TEST] = {1}
    return Benchmark(BenchmarkConfig(), train, test, truth)


def test_difficulty_fractions_by_hand(tiny):
    stats = difficulty_stats(tiny)
    assert stats.malicious_unseen_token_fraction == 0.5
    assert stats.benign_unseen_token_fraction == 0.5
    assert stats.malicious_unseen_exec_fraction == 0.5
    assert stats.benign_unseen_exec_fraction == 0.0


def test_corruption_fractions_by_hand(tiny):
    stats = corruption_stats(tiny)
    assert (stats.contaminated_processes, stats.poisoned_processes, stats.flipped_labels) == (1, 1, 1)
    assert stats.contamination_fraction == 0.5 and stats.poison_fraction == 0.5
    assert stats.label_flip_fraction == 0.25


def test_split_sizes_by_hand(tiny):
    stats = split_stats(tiny, Split.TEST)
    assert (stats.events, stats.nodes, stats.processes, stats.files, stats.netflows) == (4, 7, 4, 3, 0)
    assert (stats.malicious_nodes, stats.malicious_processes, stats.attack_chains) == (3, 2, 1)
    assert (stats.attack_step_events, stats.noise_events) == (2, 1)
    assert stats.vocabulary == 6  # cat, ls, evil, EVENT_READ, /etc/hosts, /tmp/new
    assert stats.mean_tokens_per_node == pytest.approx(24 / 7)


def test_stats_of_generated_benchmark_are_consistent():
    bench = generate_benchmark(BenchmarkConfig(seed=5, train_sessions=30, test_sessions=15))
    stats = benchmark_stats(bench).to_dict()
    assert stats["test"]["nodes"] == stats["test"]["processes"] + stats["test"]["files"] + stats["test"]["netflows"]
    assert stats["corruption"]["contaminated_processes"] == 0
    assert 0.0 <= stats["difficulty"]["malicious_unseen_token_fraction"] <= 1.0
