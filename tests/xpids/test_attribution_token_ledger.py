"""Tests for count-based token-rarity attribution: by hand, and against refits."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.loo import labels_from, leave_group_out  # noqa: E402
from xpids.attribution.token_ledger import TokenLedger  # noqa: E402
from xpids.attribution.units import UnitKind, training_units  # noqa: E402
from xpids.detectors import TokenRarityDetector  # noqa: E402
from xpids.graph import (  # noqa: E402
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402

PROCESS, FILE = NodeType.PROCESS.class_index, NodeType.FILE.class_index


def window(actions):
    """One read per ``(process, file, path)``; equal file names are one shared node."""
    graph = ProvenanceGraph()
    for clock, (actor, file, path) in enumerate(actions):
        graph.add_node(ProvenanceNode(actor, NodeType.PROCESS, "sh"))
        graph.add_node(ProvenanceNode(file, NodeType.FILE, path))
        graph.add_event(ProvenanceEvent(actor, file, EventType.READ, clock, "sh", ObjectProperties(path=path)))
    return graph


# x and y both read the shared file s, and z reads its own file t.
TRAIN = window([("x", "s", "/s"), ("y", "s", "/s"), ("z", "t", "/t")])


def ledger(graph=TRAIN, kind=UnitKind.PROCESS, units=None):
    chosen = training_units(graph, kind) if units is None else units
    return TokenLedger(graph, graph.class_labels(), chosen)


def test_process_counts_fall_by_the_units_own_nodes():
    # Processes: 3, two of them hold /s. Without x: 2 processes, one holds /s.
    deltas = ledger().token_deltas(["/s", "/t"], PROCESS)
    before, without_x = -math.log(3 / 5), -math.log(2 / 4)
    assert deltas[0, 0] == pytest.approx(without_x - before)
    assert deltas[0, 1] == pytest.approx(-math.log(2 / 4) + math.log(2 / 5))
    # Without z no process holds /t and 2 are left.
    assert deltas[2, 1] == pytest.approx(-math.log(1 / 4) + math.log(2 / 5))


def test_a_shared_file_stays_until_every_unit_that_touches_it_is_gone():
    deltas = ledger().token_deltas(["/s"], FILE)
    assert deltas[0, 0] == deltas[1, 0] == 0.0
    # Without z the file t disappears: 1 file left, which holds /s.
    assert deltas[2, 0] == pytest.approx(-math.log(2 / 3) + math.log(2 / 4))


def test_an_actor_outside_every_unit_keeps_what_it_touches():
    only_x = [u for u in training_units(TRAIN, UnitKind.PROCESS) if u.unit_id == "x"]
    partial = ledger(units=only_x)
    assert partial.token_deltas(["/s"], FILE).tolist() == [[0.0]]
    assert partial.token_deltas(["/s"], PROCESS).shape == (1, 1)


def test_holders_name_the_units_behind_a_token():
    assert ledger().holders("/s", PROCESS) == {"x": 1, "y": 1}
    assert ledger().holders("/s", FILE) == {}
    assert ledger().holders("/never", PROCESS) == {}


def test_a_document_counts_each_token_once_and_an_empty_one_changes_nothing():
    counted = ledger()
    once = counted.document_deltas(["/s", "/t"], PROCESS)
    assert counted.document_deltas(["/s", "/t", "/s"], PROCESS) == pytest.approx(once)
    assert once == pytest.approx(counted.token_deltas(["/s", "/t"], PROCESS).mean(axis=1))
    assert counted.document_deltas([], PROCESS).tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("kind", [UnitKind.PROCESS, UnitKind.PROCESS_TREE])
@pytest.mark.parametrize("seed", [0, 1])
def test_attribution_equals_refitting_without_each_unit(kind, seed):
    config = BenchmarkConfig(
        seed=seed, train_sessions=15, test_sessions=8, test_attacks=3, contamination_rate=0.2, label_noise_rate=0.1
    )
    bench = generate_benchmark(config)
    observed = bench.observed_train_labels()
    units, targets = training_units(bench.train, kind), bench.test.node_order()
    labels = labels_from(dict(zip(bench.train.node_order(), observed)))
    refitted = leave_group_out(TokenRarityDetector, bench.train, labels, bench.test, targets, units)
    counted = TokenLedger(bench.train, observed, units).attribution(bench.test, targets)
    assert (counted.units, counted.targets) == (refitted.units, refitted.targets)
    assert counted.baseline == pytest.approx(refitted.baseline)
    assert np.abs(counted.deltas - refitted.deltas).max() < 1e-12


def test_executable_and_overlapping_units_are_rejected():
    with pytest.raises(ValueError, match="executable"):
        ledger(kind=UnitKind.EXECUTABLE)
    units = training_units(TRAIN, UnitKind.PROCESS)
    with pytest.raises(ValueError, match="two units"):
        ledger(units=[*units, type(units[0])("again", UnitKind.PROCESS_TREE, frozenset("xy"))])


def test_targets_must_take_part_in_an_event():
    with pytest.raises(KeyError, match="no event"):
        ledger().attribution(TRAIN, ["nobody"])
    assert ledger().attribution(TRAIN, []).deltas.shape == (3, 0)
