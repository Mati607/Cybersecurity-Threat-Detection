"""Tests for the DARPA TC CDM loader on hand-made schema fixtures."""

from __future__ import annotations

from pathlib import Path

from xpids.graph import EventType, NodeType
from xpids.loaders import CdmVersion, dump_cdm_lines, load_cdm_file, parse_cdm_lines
from xpids.synth import BenchmarkConfig, generate_benchmark

FIXTURES = Path(__file__).parent / "fixtures"
P1, P2 = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"
F_SH, F_HOSTS = "00000000-0000-0000-0000-000000000010", "00000000-0000-0000-0000-000000000011"
FLOW = "00000000-0000-0000-0000-000000000020"


def test_cdm18_fixture_keeps_only_resolvable_modelled_events():
    graph = load_cdm_file(FIXTURES / "cdm18_mini.json", CdmVersion.E3)
    assert [(e.actor_id, e.object_id, e.action) for e in graph.events] == [
        (P1, F_SH, EventType.EXECUTE),
        (P1, P2, EventType.FORK),
        (P2, F_HOSTS, EventType.READ),
        (P1, FLOW, EventType.CONNECT),
    ]
    assert graph.node_order() == [P1, F_SH, P2, F_HOSTS, FLOW]
    assert graph.class_labels() == [0, 1, 0, 1, 2]


def test_cdm18_fixture_fields_are_stitched_like_the_notebook():
    graph = load_cdm_file(FIXTURES / "cdm18_mini.json", CdmVersion.E3)
    execute, fork, read, connect = graph.events
    assert execute.cmdline == "sh -c job" and execute.properties.path == "/bin/sh"
    assert fork.properties.path == "cat"
    assert read.exec_name == "cat" and read.timestamp_ns == 3000
    assert (connect.properties.remote_address, connect.properties.remote_port) == ("192.0.2.7", "443")
    assert graph.nodes[FLOW].name == "192.0.2.7:443"
    assert graph.nodes[P2].name == "cat"


def test_cdm18_fixture_tokens():
    tokens = load_cdm_file(FIXTURES / "cdm18_mini.json").node_tokens()
    assert tokens[P2] == ["sh", "EVENT_FORK", "cat", "cat", "EVENT_READ", "/etc/hosts"]
    assert tokens[FLOW] == ["sh", "EVENT_CONNECT", "192.0.2.7", "443"]


def test_cdm20_fixture_ignores_records_of_other_versions():
    graph = load_cdm_file(FIXTURES / "cdm20_mini.json", CdmVersion.E5)
    assert [e.action for e in graph.events] == [EventType.WRITE, EventType.SENDTO]
    assert graph.count_by_type() == {NodeType.PROCESS: 1, NodeType.FILE: 1, NodeType.NETFLOW: 1}
    assert len(load_cdm_file(FIXTURES / "cdm20_mini.json", CdmVersion.E3)) == 0


def test_lines_without_relevant_records_are_ignored():
    assert len(parse_cdm_lines(["", "{}", '{"datum": {}}'])) == 0


def test_synthetic_benchmark_round_trips_through_cdm():
    bench = generate_benchmark(BenchmarkConfig(seed=1, train_sessions=30, test_sessions=10, test_attacks=2,
                                               contamination_rate=0.1, poison_rate=0.05))
    for version in CdmVersion:
        for graph in (bench.train, bench.test):
            loaded = parse_cdm_lines(dump_cdm_lines(graph, version), version)
            assert loaded.events == graph.events
            assert loaded.nodes == graph.nodes
            assert loaded.node_tokens() == graph.node_tokens()


def test_dump_writes_one_line_per_node_and_event():
    bench = generate_benchmark(BenchmarkConfig(seed=2, train_sessions=5, test_sessions=5, test_attacks=1))
    lines = dump_cdm_lines(bench.test)
    assert len(lines) == len(bench.test.nodes) + len(bench.test.events)
    assert all("com.bbn.tc.schema.avro.cdm18." in line for line in lines)
