"""Tests for subset retraining, the linear datamodeling score and linear datamodels."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.datamodels import (  # noqa: E402
    SubsetDesign,
    kept_count,
    remove_units,
    sample_subsets,
)
from xpids.attribution.units import UnitKind, training_units  # noqa: E402
from xpids.graph import EventType, NodeType, ObjectProperties, ProvenanceEvent, ProvenanceGraph, ProvenanceNode  # noqa: E402


def graph(events):
    """Build a graph from ``(actor, exec, object)`` tuples, every event a read of a file."""
    g = ProvenanceGraph()
    for i, (actor, exec_name, obj) in enumerate(events):
        g.add_node(ProvenanceNode(actor, NodeType.PROCESS, exec_name))
        g.add_node(ProvenanceNode(obj, NodeType.FILE, f"/f/{obj}"))
        g.add_event(ProvenanceEvent(actor, obj, EventType.READ, i, exec_name, ObjectProperties(path=f"/f/{obj}")))
    return g


TRAIN = graph([("p1", "a", "f1"), ("p2", "a", "f2"), ("p3", "b", "f3"), ("p4", "c", "f4")])
TEST = graph([("t1", "a", "g1"), ("t2", "b", "g2")])
UNITS = training_units(TRAIN, UnitKind.PROCESS)
UNIT_IDS = tuple(u.unit_id for u in UNITS)


def test_kept_count_rounds_half_up_and_stays_proper():
    assert kept_count(10, 0.5) == 5
    assert kept_count(3, 0.5) == 2
    assert kept_count(2, 0.1) == 1
    assert kept_count(2, 0.9) == 1
    assert kept_count(5, 0.9) == 4
    with pytest.raises(ValueError):
        kept_count(5, 1.0)
    with pytest.raises(ValueError):
        kept_count(1, 0.5)


def test_sample_subsets_keeps_fixed_count_and_is_seeded():
    design = sample_subsets(list("abcdefghij"), 0.3, 25, seed=4)
    assert design.masks.shape == (25, 10)
    assert design.kept == 3
    assert (design.masks.sum(axis=1) == 3).all()
    again = sample_subsets(list("abcdefghij"), 0.3, 25, seed=4)
    assert (again.masks == design.masks).all()
    other = sample_subsets(list("abcdefghij"), 0.3, 25, seed=5)
    assert not (other.masks == design.masks).all()
    assert design.removed(0) == np.flatnonzero(~design.masks[0]).tolist()
    assert design.rows([2, 0]).masks.tolist() == design.masks[[2, 0]].tolist()


def test_design_rejects_mismatched_masks():
    with pytest.raises(ValueError):
        SubsetDesign(("a", "b"), np.ones((3, 3), dtype=bool), 0.5, 0)


def test_remove_units_drops_every_listed_actor():
    by_id = {u.unit_id: u for u in UNITS}
    reduced = remove_units(TRAIN, [by_id["p1"], by_id["p3"]])
    assert sorted({e.actor_id for e in reduced.events}) == ["p2", "p4"]
    assert "f1" not in reduced.nodes and "f3" not in reduced.nodes
    executables = training_units(TRAIN, UnitKind.EXECUTABLE)
    assert sorted({e.actor_id for e in remove_units(TRAIN, executables[:2]).events}) == ["p4"]
