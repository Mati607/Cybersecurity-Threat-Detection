"""Tests for attribution from confirmed training units, with hand-computed token rarity."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")

from xpids.attribution.loo import Aggregate, labels_from  # noqa: E402
from xpids.attribution.masking import masking_scores  # noqa: E402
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


def window(actions):
    """One root process per ``(uuid, path)``, each named after itself and reading one file."""
    graph = ProvenanceGraph()
    for i, (actor, path) in enumerate(actions):
        graph.add_node(ProvenanceNode(actor, NodeType.PROCESS, "sh"))
        graph.add_node(ProvenanceNode(f"file{i}", NodeType.FILE, path))
        graph.add_event(ProvenanceEvent(actor, f"file{i}", EventType.READ, i, "sh", ObjectProperties(path=path)))
    return graph


TRAIN = window([("x", "/etc/shadow"), ("y", "/etc/shadow"), ("p", "/tmp/a"), ("q", "/tmp/a")])
UNITS = training_units(TRAIN, UnitKind.PROCESS)
LABELS = labels_from({u: n.node_type.class_index for u, n in TRAIN.nodes.items()})


def scores(confirmed, **options):
    return masking_scores(TokenRarityDetector, TRAIN, LABELS, UNITS, confirmed, **options)


def surprisal(seen, processes):
    return -math.log((seen + 1) / (processes + 2))


def test_the_unit_that_shares_the_rare_token_comes_first():
    result = scores({"x"})
    assert set(result) == {"y", "p", "q"}
    assert max(result, key=result.__getitem__) == "y"
    assert result["p"] == result["q"] < 0.0 < result["y"]


def test_scores_equal_the_change_in_token_rarity_computed_by_hand():
    tokens = TRAIN.node_tokens()["x"]
    distinct = set(tokens)
    common = distinct & set(TRAIN.node_tokens()["p"])
    rare = distinct - common
    assert rare and common

    def mean(rare_seen, common_seen, processes):
        total = len(rare) * surprisal(rare_seen, processes) + len(common) * surprisal(common_seen, processes)
        return total / len(distinct)

    before = mean(1, 3, 3)
    result = scores({"x"})
    assert result["y"] == pytest.approx(mean(0, 2, 2) - before)
    assert result["p"] == pytest.approx(mean(1, 2, 2) - before)


def test_two_confirmed_units_are_averaged_and_neither_masks_the_other():
    both = scores({"x", "y"})
    assert set(both) == {"p", "q"}
    assert both["p"] == pytest.approx(both["q"])
    assert scores({"x", "p"}, aggregate=Aggregate.MAX)["y"] > scores({"x", "p"})["y"]


@pytest.mark.parametrize("confirmed", [set(), {"unknown"}, {"x", "unknown"}])
def test_confirmed_units_must_be_training_units(confirmed):
    with pytest.raises(ValueError, match="confirmed"):
        scores(confirmed)
