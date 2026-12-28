"""Tests for the rules that read a cleaning budget off unit scores, with hand-computed values."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")

from xpids.attribution.units import TrainingUnit, UnitKind  # noqa: E402
from xpids.robust import MAD_TO_STD  # noqa: E402
from xpids.stopping import (  # noqa: E402
    DevelopmentWindow,
    StoppingKind,
    StoppingRule,
    candidate_rules,
    removal_quality,
    robust_z_scores,
    select_rule,
    widest_gap,
)


def named(*values):
    return {f"u{i}": v for i, v in enumerate(values)}


def units_for(scores):
    return [TrainingUnit(u, UnitKind.PROCESS, frozenset([u])) for u in scores]


def outlier(cut, max_budget=5):
    return StoppingRule(StoppingKind.OUTLIER, max_budget, cut)


def test_robust_z_scores_by_hand():
    # median 3; absolute deviations 2, 1, 0, 1, 7 have median 1
    got = robust_z_scores(named(1.0, 2.0, 3.0, 4.0, 10.0))
    assert list(got.values()) == pytest.approx([v / MAD_TO_STD for v in (-2, -1, 0, 1, 7)])


def test_robust_z_scores_ignore_shift_and_positive_scale():
    base = named(0.1, 0.4, 0.2, 0.9, 0.3)
    moved = {u: 5 * s - 2 for u, s in base.items()}
    assert robust_z_scores(moved) == pytest.approx(robust_z_scores(base))


def test_zero_deviation_makes_every_other_score_infinitely_far():
    assert robust_z_scores(named(1.0, 1.0, 1.0, 2.0, 0.0)) == named(0.0, 0.0, 0.0, math.inf, -math.inf)


@pytest.mark.parametrize("scores", [{}, {"a": math.nan}, {"a": 1.0, "b": -math.inf}])
def test_robust_z_scores_reject_empty_and_non_finite_input(scores):
    with pytest.raises(ValueError):
        robust_z_scores(scores)


def test_widest_gap_counts_the_units_above_it():
    scores = named(1.0, 9.0, 8.0, 1.5, 0.0)  # descending 9, 8, 1.5, 1, 0: gaps 1, 6.5, 0.5, 1
    assert widest_gap(scores, 4) == 2
    assert widest_gap(scores, 1) == 1  # only the first gap may be used
    assert widest_gap(named(3.0, 2.0, 1.0), 2) == 1  # equal gaps: the first
    assert widest_gap(named(3.0), 2) == 0


def test_outlier_rule_counts_scores_above_the_cut_up_to_its_limit():
    scores = named(1.0, 2.0, 3.0, 4.0, 10.0, 9.0, 3.0)  # median 3; deviations 2, 1, 0, 1, 7, 6, 0 have median 1
    assert outlier(4.0).budget(scores) == 2  # z = 4.72 and 4.05
    assert outlier(4.5).budget(scores) == 1
    assert outlier(5.0).budget(scores) == 0
    assert outlier(0.5).budget(scores) == 3
    assert outlier(0.5, max_budget=2).budget(scores) == 2
    assert outlier(4.0).plan("m", scores, units_for(scores)).removed == ("u4", "u5")


def test_rules_validate_their_parameters_and_have_names():
    assert outlier(3.5).name == "outlier@3.5"
    assert StoppingRule(StoppingKind.GAP, 3).name == "gap"
    with pytest.raises(ValueError):
        StoppingRule(StoppingKind.OUTLIER, 3)
    with pytest.raises(ValueError):
        StoppingRule(StoppingKind.GAP, 3, 1.0)
    with pytest.raises(ValueError):
        StoppingRule(StoppingKind.GAP, 0)


def test_removal_quality_by_hand():
    got = removal_quality({"a", "b", "c"}, {"b", "d"})
    assert (got.removed, got.precision, got.recall) == (3, pytest.approx(1 / 3), 0.5)
    assert got.f1 == pytest.approx(0.4)  # 2 * 1 / (3 + 2)


def test_removal_quality_of_a_clean_window():
    assert removal_quality(set(), set()).to_dict() == {"removed": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert removal_quality({"a"}, set()).f1 == 0.0
    assert removal_quality(set(), {"a"}).f1 == 0.0


def test_selection_prefers_the_rule_that_recovers_the_planted_units():
    corrupted = named(1.0, 2.0, 3.0, 4.0, 10.0, 9.0, 3.0)
    clean = named(1.0, 2.0, 3.0, 4.0, 6.0)  # highest z = 3 / 1.4826 = 2.02
    windows = [
        DevelopmentWindow(corrupted, units_for(corrupted), {"u4", "u5"}),
        DevelopmentWindow(clean, units_for(clean), set()),
    ]
    got = select_rule(windows, candidate_rules([1.0, 4.5, 3.0], 5))
    # 4.5 finds one of two (F1 2/3) and leaves the clean window alone; 3.0 is right on both;
    # 1.0 removes u4 and u5 only, but also u4 of the clean window; the gap rule does the same
    assert [name for name, _ in got.mean_f1] == ["outlier@4.5", "outlier@3", "outlier@1", "gap"]
    assert [value for _, value in got.mean_f1] == pytest.approx([(2 / 3 + 1) / 2, 1.0, 0.5, 0.5])
    assert got.rule == outlier(3.0)
    assert got.to_dict()["rule"] == "outlier@3"


def test_selection_ties_go_to_the_stricter_cut():
    scores = named(1.0, 2.0, 3.0, 4.0, 10.0)
    window = DevelopmentWindow(scores, units_for(scores), {"u4"})
    assert select_rule([window], candidate_rules([2.0, 4.0, 3.0], 5)).rule == outlier(4.0)
    with pytest.raises(ValueError):
        select_rule([], candidate_rules([2.0], 5))
