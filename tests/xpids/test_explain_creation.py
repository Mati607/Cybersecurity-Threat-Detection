"""Tests for creation-event effects, the score floor and stratified detection quality."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import SMALL, SMALL_SYMMETRIC, fitted, fork_chain  # noqa: E402
from xpids.explain.creation import (  # noqa: E402
    StratifiedAuc,
    creation_effect,
    forked_processes,
    score_floor,
    stratum_means,
)
from xpids.explain.local_model import LocalEventModel  # noqa: E402
from xpids.sage import l2_normalize, softmax  # noqa: E402


@pytest.fixture(scope="module")
def model():
    graph = fork_chain()
    return LocalEventModel(fitted(SMALL, graph), graph, "c")


def test_forked_processes_are_event_objects():
    assert forked_processes(fork_chain()) == {"b", "c"}


def test_creation_effect_matches_explicit_masks(model):
    # c's scope columns equal the event indices 0..5; event 2 created it, 4 and 5 are its reads.
    effect = creation_effect(model, steps={0, 2, 4})
    ones = np.ones((1, 6))
    no_creation, no_step, only = ones.copy(), ones.copy(), np.zeros((1, 6))
    no_creation[0, 2], no_step[0, 4], only[0, 2] = 0.0, 0.0, 1.0

    def fall(tokens, messages):
        return effect.score - model.anomaly(model.forward(tokens, messages))[0]

    assert effect.event == pytest.approx(fall(no_creation, no_creation))
    assert effect.message == pytest.approx(fall(ones, no_creation))
    assert effect.tokens == pytest.approx(fall(no_creation, ones))
    assert effect.other_steps == pytest.approx(fall(no_step, no_step))
    assert effect.all_but_creation == pytest.approx(fall(only, only))
    assert effect.other_step_count == 1


def test_root_process_has_no_creation_effect():
    graph = fork_chain()
    effect = creation_effect(LocalEventModel(fitted(SMALL, graph), graph, "a"), steps=set())
    assert (effect.event, effect.message, effect.tokens, effect.other_steps) == (0.0, 0.0, 0.0, 0.0)


def test_symmetric_detectors_are_rejected():
    graph = fork_chain()
    with pytest.raises(ValueError):
        creation_effect(LocalEventModel(fitted(SMALL_SYMMETRIC, graph), graph, "c"), set())


@pytest.mark.parametrize("classes", [2, 3, 5])
def test_score_floor_is_attained_and_never_undercut(classes):
    best = np.full((1, classes), -1.0 / classes)
    best[0, 0] += 1.0
    assert 1.0 - softmax(l2_normalize(best)[0])[0, 0] == pytest.approx(score_floor(classes), abs=1e-12)
    random = np.random.default_rng(0).normal(size=(20000, classes))
    assert (1.0 - softmax(l2_normalize(random)[0])[:, 0]).min() >= score_floor(classes) - 1e-12


def test_stratified_auc_by_hand():
    scores = {"m1": 0.9, "b1": 0.5, "m2": 0.1, "b2": 0.2}
    result = StratifiedAuc.of(scores, malicious={"m1", "m2"}, forked={"m1", "b1"})
    assert result.within_forked == 1.0 and result.within_root == 0.0
    assert result.overall == pytest.approx(2 / 4)
    assert result.forked_indicator == pytest.approx(0.5)
    assert math.isnan(StratifiedAuc.of(scores, {"m1"}, {"m1", "b1"}).within_root)


def test_stratum_means_by_hand():
    means = stratum_means({"a": 1.0, "b": 3.0, "c": 5.0}, malicious={"a"}, forked={"a", "b", "c"})
    assert means["malicious_forked"] == {"mean": 1.0, "count": 1}
    assert means["benign_forked"] == {"mean": 4.0, "count": 2}
    assert math.isnan(means["benign_root"]["mean"]) and means["benign_root"]["count"] == 0
