"""Tests for joint reports on a hand-made training window."""

from __future__ import annotations

import json

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.token_ledger import TokenLedger  # noqa: E402
from xpids.attribution.units import UnitKind, training_units  # noqa: E402
from xpids.explain.combined import EventEvidence  # noqa: E402
from xpids.graph import (  # noqa: E402
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)
from xpids.report import ReportBuilder, describe, evidence_attribution  # noqa: E402


def window(rows):
    """One event per ``(actor, program, action, path)``, each on a file of its own."""
    graph = ProvenanceGraph()
    for clock, (actor, program, action, path) in enumerate(rows):
        graph.add_node(ProvenanceNode(actor, NodeType.PROCESS, program))
        graph.add_node(ProvenanceNode(f"{actor}-{clock}", NodeType.FILE, path))
        graph.add_event(
            ProvenanceEvent(actor, f"{actor}-{clock}", action, clock, program, ObjectProperties(path=path))
        )
    return graph


READ, WRITE = EventType.READ, EventType.WRITE
# "bad" is the only training process that touched /etc/shadow; /etc/hosts is common.
TRAIN = window(
    [("bad", "sh", READ, "/etc/shadow"), ("bad", "sh", READ, "/etc/hosts")]
    + [(f"ok{i}", "cat", READ, "/etc/hosts") for i in range(4)]
)
TEST = window([("p", "sh", READ, "/etc/hosts"), ("p", "sh", READ, "/etc/shadow"), ("p", "sh", WRITE, "/a|b")])


@pytest.fixture()
def ledger():
    return TokenLedger(TRAIN, TRAIN.class_labels(), training_units(TRAIN, UnitKind.PROCESS_TREE))


def evidence(effects):
    parts = {"rarity": np.array(effects) / 2}
    return EventEvidence("p", 4.0, (0, 1, 2), np.array(effects), parts, (True, True, True))


def test_evidence_and_its_precedents(ledger):
    report = ReportBuilder(TRAIN, TEST, ledger, threshold=3.0).build(evidence([0.1, 0.9, 0.0]), events=3)
    assert [line.description for line in report.evidence] == ["sh READ /etc/shadow", "sh READ /etc/hosts"]
    first = report.evidence[0]
    assert (first.effect, first.by_component) == (0.9, {"rarity": 0.45})
    assert (first.rarest_token, first.training_count) in {("/etc/shadow", 1), ("sh", 1)}
    assert first.precedents == ("bad",)
    assert report.flagged and report.program == "sh"


def test_the_unit_behind_the_evidence_is_named_with_the_tokens_it_shares(ledger):
    report = ReportBuilder(TRAIN, TEST, ledger, threshold=3.0).build(evidence([0.0, 0.9, 0.0]))
    assert [(u.unit_id, u.programs) for u in report.masking] == [("bad", ("sh",))]
    assert set(report.masking[0].shared_tokens[:2]) == {"/etc/shadow", "sh"}


def test_attributing_the_evidence_differs_from_attributing_the_process(ledger):
    shadow = evidence_attribution(ledger, [TEST.events[1]])
    whole = evidence_attribution(ledger, TEST.events)
    process = ledger.attribution(TEST, ["p"]).unit_scores()
    assert whole == pytest.approx(process)
    assert shadow["bad"] > whole["bad"] > 0.0
    assert max(shadow[f"ok{i}"] for i in range(4)) < shadow["bad"]


def test_units_with_a_negligible_effect_are_listed_only_on_request(ledger):
    builder = ReportBuilder(TRAIN, TEST, ledger, threshold=5.0)
    chosen = evidence([0.9, 0.0, 0.0])
    strict = builder.build(chosen, units=5, minimum_effect=10.0)
    assert strict.masking == ()
    assert "None." in strict.to_markdown() and "not flagged" in strict.to_markdown()
    assert all(u.effect >= 0.0 for u in builder.build(chosen, units=5, minimum_effect=0.0).masking)


def test_no_evidence_gives_an_empty_report(ledger):
    report = ReportBuilder(TRAIN, TEST, ledger, threshold=3.0).build(evidence([0.0, -0.5, 0.0]))
    assert report.evidence == () and report.masking == ()


def test_rendering_escapes_table_separators_and_serialises(ledger):
    report = ReportBuilder(TRAIN, TEST, ledger, threshold=3.0).build(evidence([0.0, 0.2, 0.9]))
    text = report.to_markdown()
    assert "sh WRITE /a\\|b" in text and "`bad`" in text
    rows = [line for line in text.splitlines() if line.startswith("| sh")]
    assert len(rows) == 2
    restored = json.loads(json.dumps(report.to_dict()))
    assert restored["flagged"] is True and restored["process"] == "p"


def test_describe_names_flows_and_bare_events():
    flow = ObjectProperties(remote_address="10.0.0.1", remote_port="443")
    assert describe(ProvenanceEvent("p", "q", EventType.CONNECT, 0, "curl", flow)) == "curl CONNECT 10.0.0.1:443"
    assert describe(ProvenanceEvent("p", "q", EventType.FORK, 0, "sh")) == "sh FORK"
