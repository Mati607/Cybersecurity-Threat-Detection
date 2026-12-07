"""Tests for the provenance data model, on graphs small enough to check by hand."""

from __future__ import annotations

import pytest

from xpids.graph import (
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)

BASH = ProvenanceNode("P1", NodeType.PROCESS, "bash")
CAT = ProvenanceNode("P2", NodeType.PROCESS, "cat")
BIN = ProvenanceNode("F1", NodeType.FILE, "/bin/bash")
HOSTS = ProvenanceNode("F2", NodeType.FILE, "/etc/hosts")
FLOW = ProvenanceNode("N1", NodeType.NETFLOW, "10.0.0.1:80")


def small_graph() -> ProvenanceGraph:
    """bash executes /bin/bash, forks cat, connects out; cat reads /etc/hosts."""
    graph = ProvenanceGraph()
    for node in (BASH, CAT, BIN, HOSTS, FLOW):
        graph.add_node(node)
    graph.add_event(ProvenanceEvent("P1", "F1", EventType.EXECUTE, 10, "bash",
                                    ObjectProperties(path="/bin/bash"), "bash -l"))
    graph.add_event(ProvenanceEvent("P1", "P2", EventType.FORK, 20, "bash", ObjectProperties(path="cat")))
    graph.add_event(ProvenanceEvent("P2", "F2", EventType.READ, 30, "cat", ObjectProperties(path="/etc/hosts")))
    graph.add_event(ProvenanceEvent("P1", "N1", EventType.CONNECT, 40, "bash",
                                    ObjectProperties(remote_address="10.0.0.1", remote_port="80")))
    return graph


def test_node_type_class_indices_follow_notebook_mapping():
    assert [t.class_index for t in (NodeType.PROCESS, NodeType.FILE, NodeType.NETFLOW)] == [0, 1, 2]
    assert NodeType.from_class_index(2) is NodeType.NETFLOW
    with pytest.raises(ValueError):
        NodeType.from_class_index(3)


def test_event_type_parse_returns_none_for_unmodelled_types():
    assert EventType.parse("EVENT_READ") is EventType.READ
    assert EventType.parse("EVENT_LSEEK") is None


def test_object_property_tokens_and_display_name():
    flow = ObjectProperties(remote_address="192.0.2.1", remote_port="443")
    assert flow.tokens() == ["192.0.2.1", "443"]
    assert flow.display_name() == "192.0.2.1:443"
    assert ObjectProperties(path="/etc/passwd").tokens() == ["/etc/passwd"]
    assert ObjectProperties().tokens() == []


def test_event_tokens_exclude_cmdline():
    event = small_graph().events[0]
    assert event.tokens() == ["bash", "EVENT_EXECUTE", "/bin/bash"]
    assert event.cmdline == "bash -l"


def test_node_order_is_first_appearance_actor_then_object():
    assert small_graph().node_order() == ["P1", "F1", "P2", "F2", "N1"]


def test_node_tokens_append_each_event_group_to_both_endpoints():
    tokens = small_graph().node_tokens()
    assert tokens["P1"] == ["bash", "EVENT_EXECUTE", "/bin/bash", "bash", "EVENT_FORK", "cat",
                            "bash", "EVENT_CONNECT", "10.0.0.1", "80"]
    assert tokens["P2"] == ["bash", "EVENT_FORK", "cat", "cat", "EVENT_READ", "/etc/hosts"]
    assert tokens["F2"] == ["cat", "EVENT_READ", "/etc/hosts"]
    assert tokens["N1"] == ["bash", "EVENT_CONNECT", "10.0.0.1", "80"]


def test_edge_index_and_class_labels():
    graph = small_graph()
    assert graph.edge_index() == ([0, 0, 2, 0], [1, 2, 3, 4])
    assert graph.class_labels() == [0, 1, 0, 1, 2]
    assert graph.count_by_type() == {NodeType.PROCESS: 2, NodeType.FILE: 2, NodeType.NETFLOW: 1}


def test_add_event_rejects_unknown_nodes_and_non_process_actors():
    graph = small_graph()
    with pytest.raises(KeyError):
        graph.add_event(ProvenanceEvent("P1", "missing", EventType.READ, 50, "bash"))
    with pytest.raises(ValueError):
        graph.add_event(ProvenanceEvent("F1", "F2", EventType.READ, 50, "bash"))


def test_add_node_rejects_conflicting_redefinition():
    graph = small_graph()
    graph.add_node(BASH)
    with pytest.raises(ValueError):
        graph.add_node(ProvenanceNode("P1", NodeType.FILE, "bash"))


def test_without_exec_drops_that_programs_events_and_orphaned_nodes():
    trimmed = small_graph().without_exec("cat")
    assert [e.timestamp_ns for e in trimmed.events] == [10, 20, 40]
    assert trimmed.node_order() == ["P1", "F1", "P2", "N1"]
    assert "F2" not in trimmed.nodes


def test_without_actors_and_time_window():
    graph = small_graph()
    assert [e.timestamp_ns for e in graph.without_actors(["P1"]).events] == [30]
    assert [e.timestamp_ns for e in graph.time_window(20, 40).events] == [20, 30]


def test_processes_by_exec_groups_actor_uuids():
    assert small_graph().processes_by_exec() == {"bash": ["P1"], "cat": ["P2"]}


def test_k_hop_distances_are_undirected():
    graph = small_graph()
    assert graph.k_hop("F2", 1) == {"F2": 0, "P2": 1}
    assert graph.k_hop("F2", 3) == {"F2": 0, "P2": 1, "P1": 2, "F1": 3, "N1": 3}
    with pytest.raises(KeyError):
        graph.k_hop("nope", 1)


def test_subgraph_keeps_only_internal_events():
    sub = small_graph().subgraph(["P1", "P2", "F2"])
    assert [(e.actor_id, e.object_id) for e in sub.events] == [("P1", "P2"), ("P2", "F2")]


def test_merge_sorts_events_by_time_and_unions_nodes():
    graph = small_graph()
    late = graph.time_window(30, 50)
    early = graph.time_window(0, 30)
    merged = ProvenanceGraph.merge([late, early])
    assert [e.timestamp_ns for e in merged.events] == [10, 20, 30, 40]
    assert set(merged.nodes) == {"P1", "P2", "F1", "F2", "N1"}


def test_iter_events_of_returns_both_roles():
    assert [e.timestamp_ns for e in small_graph().iter_events_of("P2")] == [20, 30]
