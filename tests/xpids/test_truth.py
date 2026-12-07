"""Tests for ground-truth bookkeeping."""

from __future__ import annotations

import pytest

from xpids.truth import AttackChain, GroundTruth, NodeLabel, PoisonedSample, Split


def chain(chain_id: str, split: Split, nodes, processes, entry, steps=(0, 1)) -> AttackChain:
    return AttackChain(chain_id, "tmpl", split, tuple(steps), frozenset(nodes), frozenset(processes), entry)


def test_chain_validates_process_subset_and_entry():
    with pytest.raises(ValueError):
        chain("c", Split.TEST, {"a"}, {"a", "b"}, "a")
    with pytest.raises(ValueError):
        chain("c", Split.TEST, {"a", "b"}, {"a"}, "b")


def test_labels_and_sets_are_split_specific():
    truth = GroundTruth(
        chains=[
            chain("t1", Split.TEST, {"p1", "f1"}, {"p1"}, "p1", steps=(3, 5)),
            chain("t2", Split.TEST, {"p2", "n1"}, {"p2"}, "p2", steps=(5, 9)),
            chain("c1", Split.TRAIN, {"p9"}, {"p9"}, "p9"),
        ],
        poisoned=[PoisonedSample("p7", frozenset({"p7", "f7"}), "tmpl")],
    )
    assert truth.malicious_nodes(Split.TEST) == {"p1", "f1", "p2", "n1"}
    assert truth.malicious_processes(Split.TEST) == {"p1", "p2"}
    assert truth.label(Split.TEST, "f1") is NodeLabel.MALICIOUS
    assert truth.label(Split.TRAIN, "f1") is NodeLabel.BENIGN
    assert truth.attack_step_edges(Split.TEST) == {3, 5, 9}
    assert truth.contaminated_train_processes() == {"p9"}
    assert truth.poisoned_train_processes() == {"p7"}
    assert truth.suspect_train_processes() == {"p9", "p7"}
    assert truth.binary_labels(Split.TEST, ["x", "p2", "f1", "p9"]) == [0, 1, 1, 0]
    assert [c.chain_id for c in truth.chains_in(Split.TRAIN)] == ["c1"]


def test_empty_truth_has_no_noise_or_flips():
    truth = GroundTruth()
    assert truth.noise_events == {Split.TRAIN: set(), Split.TEST: set()}
    assert truth.flipped_train_labels == {}
    assert truth.malicious_nodes(Split.TEST) == set()
