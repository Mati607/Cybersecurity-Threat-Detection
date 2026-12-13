"""Tests for attribution training units, on a hand-built fork tree."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from xpids.attribution.units import (  # noqa: E402
    TrainingUnit,
    UnitKind,
    actor_processes,
    fork_children,
    remove_unit,
    training_units,
    units_containing,
)
from xpids.graph import (  # noqa: E402
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)

P, F = NodeType.PROCESS, NodeType.FILE


def build():
    """sshd(p1) forks bash(p2), which forks curl(p3); cron(p4) runs alone; p5 is forked but idle.

    p2 also acts under ``sh`` after an exec, so the ``sh`` executable unit
    removes only that one event.
    """
    g = ProvenanceGraph()
    for uuid, name in (("p1", "sshd"), ("p2", "bash"), ("p3", "curl"), ("p4", "cron"), ("p5", "idle")):
        g.add_node(ProvenanceNode(uuid, P, name))
    for uuid, path in (("f1", "/etc/passwd"), ("f2", "/tmp/x"), ("f3", "/var/log/cron")):
        g.add_node(ProvenanceNode(uuid, F, path))
    events = [
        ("p1", "p2", EventType.FORK, "sshd", ""),
        ("p2", "f1", EventType.READ, "bash", "/etc/passwd"),
        ("p2", "p3", EventType.FORK, "bash", ""),
        ("p3", "f2", EventType.WRITE, "curl", "/tmp/x"),
        ("p4", "f3", EventType.WRITE, "cron", "/var/log/cron"),
        ("p2", "f2", EventType.READ, "sh", "/tmp/x"),
        ("p1", "p5", EventType.CLONE, "sshd", ""),
    ]
    for i, (actor, obj, action, exec_name, path) in enumerate(events):
        g.add_event(ProvenanceEvent(actor, obj, action, i, exec_name, ObjectProperties(path=path)))
    return g


def unit_map(kind):
    return {u.unit_id: set(u.processes) for u in training_units(build(), kind)}


def test_actor_processes_excludes_idle_processes_and_keeps_node_order():
    assert actor_processes(build()) == ["p1", "p2", "p3", "p4"]


def test_fork_children_follow_fork_and_clone_events():
    assert fork_children(build()) == {"p1": ["p2", "p5"], "p2": ["p3"]}


def test_executable_units_match_notebook_groups():
    assert unit_map(UnitKind.EXECUTABLE) == {
        "bash": {"p2"},
        "cron": {"p4"},
        "curl": {"p3"},
        "sh": {"p2"},
        "sshd": {"p1"},
    }


def test_process_units_one_per_actor():
    assert unit_map(UnitKind.PROCESS) == {"p1": {"p1"}, "p2": {"p2"}, "p3": {"p3"}, "p4": {"p4"}}


def test_process_tree_units_hold_all_acting_descendants():
    assert unit_map(UnitKind.PROCESS_TREE) == {"p1": {"p1", "p2", "p3"}, "p4": {"p4"}}


def test_executable_removal_drops_only_events_logged_under_that_name():
    g = build()
    sh = next(u for u in training_units(g, UnitKind.EXECUTABLE) if u.unit_id == "sh")
    reduced = remove_unit(g, sh)
    assert len(reduced) == len(g) - 1
    assert "p2" in reduced.nodes and "f2" in reduced.nodes


def test_process_removal_drops_every_event_of_the_process_and_orphaned_objects():
    g = build()
    p2 = next(u for u in training_units(g, UnitKind.PROCESS) if u.unit_id == "p2")
    reduced = remove_unit(g, p2)
    assert [e.timestamp_ns for e in reduced.events] == [0, 3, 4, 6]
    assert "f1" not in reduced.nodes
    assert "p2" in reduced.nodes  # still the object of p1's fork


def test_process_tree_removal_leaves_only_unrelated_activity():
    g = build()
    tree = next(u for u in training_units(g, UnitKind.PROCESS_TREE) if u.unit_id == "p1")
    reduced = remove_unit(g, tree)
    assert reduced.node_order() == ["p4", "f3"]


def test_units_containing_finds_overlaps():
    units = training_units(build(), UnitKind.EXECUTABLE)
    assert units_containing(units, {"p2"}) == {"bash", "sh"}
    assert units_containing(units, {"missing"}) == set()


def test_unit_needs_processes():
    with pytest.raises(ValueError):
        TrainingUnit("u", UnitKind.PROCESS, frozenset())
