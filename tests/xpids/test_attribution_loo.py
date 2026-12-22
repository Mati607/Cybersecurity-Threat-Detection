"""Tests for leave-group-out attribution, with hand-computed deltas."""

from __future__ import annotations

import math
from functools import partial

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.loo import (  # noqa: E402
    Aggregate,
    AttributionMatrix,
    fraction_above,
    labels_from,
    leave_group_out,
    retraining_noise,
)
from xpids.attribution.units import UnitKind, training_units  # noqa: E402
from xpids.detectors import FlashConfig, FlashDetector, TokenRarityDetector, VocabularyDetector  # noqa: E402
from xpids.embeddings import SkipGramConfig  # noqa: E402
from xpids.graph import (  # noqa: E402
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)
from xpids.sage import SageConfig  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402
from xpids.truth import Split  # noqa: E402

F = NodeType.FILE


def graph(events):
    """Build a graph from ``(actor, exec, action, object, path)`` tuples with file objects."""
    g = ProvenanceGraph()
    for i, (actor, exec_name, action, obj, path) in enumerate(events):
        g.add_node(ProvenanceNode(actor, NodeType.PROCESS, exec_name))
        g.add_node(ProvenanceNode(obj, F, path))
        g.add_event(ProvenanceEvent(actor, obj, action, i, exec_name, ObjectProperties(path=path)))
    return g


TRAIN = graph(
    [
        ("p1", "bash", EventType.READ, "f1", "/etc/a"),
        ("p2", "bash", EventType.READ, "f1", "/etc/a"),
        ("p3", "curl", EventType.WRITE, "f2", "/tmp/x"),
    ]
)
TEST = graph([("t1", "curl", EventType.WRITE, "f3", "/tmp/x")])
LABELS = labels_from(dict(zip(TRAIN.node_order(), TRAIN.class_labels())))


def attribute(factory, kind, targets=("t1", "f3")):
    return leave_group_out(factory, TRAIN, LABELS, TEST, list(targets), training_units(TRAIN, kind))


def column(matrix, target):
    j = matrix.targets.index(target)
    return dict(zip(matrix.units, matrix.deltas[:, j].tolist()))


def test_vocabulary_deltas_by_hand():
    # Every test token is seen in training; only p3 carries curl, EVENT_WRITE and /tmp/x.
    matrix = attribute(VocabularyDetector, UnitKind.PROCESS)
    assert matrix.baseline.tolist() == [0.0, 0.0]
    assert column(matrix, "t1") == {"p1": 0.0, "p2": 0.0, "p3": 1.0}
    assert column(matrix, "f3") == {"p1": 0.0, "p2": 0.0, "p3": 1.0}


def test_token_rarity_process_deltas_by_hand():
    matrix = attribute(TokenRarityDetector, UnitKind.PROCESS)
    # t1 against 3 training processes, each test token in 1 of them: surprisal log(5/2).
    # Without p1 (or p2): 1 of 2, log 2. Without p3: 0 of 2, log 4.
    assert matrix.baseline[0] == pytest.approx(math.log(5 / 2))
    t1 = column(matrix, "t1")
    assert t1["p1"] == pytest.approx(math.log(4 / 5))
    assert t1["p2"] == pytest.approx(math.log(4 / 5))
    assert t1["p3"] == pytest.approx(math.log(8 / 5))
    # f3 against files f1 and f2 (log 2). Removing p1 keeps f1 (p2 still reads it): no change.
    # Removing p3 drops f2, leaving one file with none of the tokens: log 3.
    f3 = column(matrix, "f3")
    assert f3["p1"] == pytest.approx(0.0)
    assert f3["p3"] == pytest.approx(math.log(3 / 2))


def test_token_rarity_executable_deltas_by_hand():
    matrix = attribute(TokenRarityDetector, UnitKind.EXECUTABLE)
    assert matrix.units == ("bash", "curl")
    # Without bash, p3 is the only process and f2 the only file, each with every token: log(3/2).
    bash = column(matrix, "t1")["bash"], column(matrix, "f3")["bash"]
    assert bash == (pytest.approx(math.log(3 / 5)), pytest.approx(math.log(3 / 4)))


def test_top_units_rank_by_largest_increase_with_stable_ties():
    matrix = attribute(TokenRarityDetector, UnitKind.PROCESS)
    top = matrix.top_units("t1", 3)
    assert [unit for unit, _ in top] == ["p3", "p1", "p2"]
    assert top[0][1] == pytest.approx(math.log(8 / 5))


def test_aggregates():
    matrix = AttributionMatrix(("a", "b"), ("x", "y"), np.zeros(2), np.array([[1.0, -3.0], [0.5, 0.5]]))
    assert matrix.unit_scores(Aggregate.MEAN) == {"a": -1.0, "b": 0.5}
    assert matrix.unit_scores(Aggregate.MAX) == {"a": 1.0, "b": 0.5}
    assert matrix.unit_scores(Aggregate.SUM_POSITIVE) == {"a": 1.0, "b": 1.0}
    empty = AttributionMatrix(("a",), (), np.zeros(0), np.zeros((1, 0)))
    assert empty.unit_scores() == {"a": 0.0}


def test_matrix_rejects_misaligned_shapes():
    with pytest.raises(ValueError):
        AttributionMatrix(("a",), ("x",), np.zeros(1), np.zeros((2, 1)))
    with pytest.raises(ValueError):
        AttributionMatrix(("a",), ("x",), np.zeros(2), np.zeros((1, 1)))


def test_unknown_target_is_rejected():
    with pytest.raises(KeyError):
        attribute(VocabularyDetector, UnitKind.PROCESS, targets=("nope",))


def test_to_dict_round_trips_values():
    values = attribute(VocabularyDetector, UnitKind.PROCESS).to_dict()
    assert values["units"] == ["p1", "p2", "p3"] and values["deltas"][2] == [1.0, 1.0]
    assert len(values["refit_seconds"]) == 3


def small_benchmark():
    return generate_benchmark(
        BenchmarkConfig(
            seed=3, train_sessions=20, test_sessions=10, test_attacks=2, contamination_rate=0.1, poison_rate=0.1
        )
    )


def bench_labels(bench):
    return labels_from(dict(zip(bench.train.node_order(), bench.observed_train_labels())))


def test_vocabulary_removal_never_lowers_a_score_on_the_benchmark():
    # Removing training data can only shrink the vocabulary, so every delta is non-negative.
    bench = small_benchmark()
    targets = sorted(bench.truth.malicious_processes(Split.TEST))
    matrix = leave_group_out(
        VocabularyDetector,
        bench.train,
        bench_labels(bench),
        bench.test,
        targets,
        training_units(bench.train, UnitKind.PROCESS),
    )
    assert matrix.deltas.shape == (len(matrix.units), len(targets))
    assert (matrix.deltas >= 0).all()


def tiny_flash(seed):
    return partial(
        FlashDetector,
        FlashConfig(SkipGramConfig(vector_size=8, epochs=1, seed=seed), SageConfig(hidden=8, epochs=5, seed=seed)),
    )


def test_learned_detector_refits_are_deterministic_for_a_fixed_seed():
    bench = small_benchmark()
    targets = sorted(bench.truth.malicious_processes(Split.TEST))
    units = training_units(bench.train, UnitKind.EXECUTABLE)[:3]
    first = leave_group_out(tiny_flash(0), bench.train, bench_labels(bench), bench.test, targets, units)
    second = leave_group_out(tiny_flash(0), bench.train, bench_labels(bench), bench.test, targets, units)
    assert np.array_equal(first.deltas, second.deltas)


def test_retraining_noise_is_zero_for_deterministic_detectors_and_positive_for_seeded_ones():
    bench = small_benchmark()
    targets = sorted(bench.truth.malicious_processes(Split.TEST))
    labels = bench_labels(bench)
    flat = retraining_noise(lambda s: TokenRarityDetector, bench.train, labels, bench.test, targets, [0, 1, 2])
    assert flat.mean_score_std == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(flat.per_target_std, 0.0, atol=1e-12)
    noisy = retraining_noise(tiny_flash, bench.train, labels, bench.test, targets, [0, 1, 2])
    assert noisy.mean_score_std > 0 and noisy.to_dict()["seeds"] == [0, 1, 2]
    with pytest.raises(ValueError):
        retraining_noise(tiny_flash, bench.train, labels, bench.test, targets, [0])


def test_fraction_above():
    assert fraction_above([0.1, -0.5, 0.2, 0.0], 0.15) == 0.5
    assert fraction_above([], 1.0) == 0.0


def test_attributions_restricted_to_targets_keep_units_and_reorder_columns():
    matrix = AttributionMatrix(
        ("u", "v"), ("a", "b", "c"), np.array([1.0, 2.0, 3.0]), np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), (0.1, 0.2)
    )
    got = matrix.for_targets(["c", "a"])
    assert got.targets == ("c", "a") and got.units == matrix.units and got.refit_seconds == (0.1, 0.2)
    assert got.baseline.tolist() == [3.0, 1.0]
    assert got.deltas.tolist() == [[3.0, 1.0], [6.0, 4.0]]
    assert got.unit_scores() == {"u": 2.0, "v": 5.0}
    with pytest.raises(ValueError):
        matrix.for_targets(["missing"])
