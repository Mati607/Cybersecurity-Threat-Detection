"""Tests for excluded processes, flagging scores and the make-up of calibration samples, by hand."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.test_routed_reference import forest, table  # noqa: E402
from xpids.detectors import (  # noqa: E402
    KEEP_ALL,
    ReferenceKind,
    ReferenceRule,
    RoutedDetector,
    Stratum,
    TailModel,
    TailScale,
    reference_composition,
)

ROOTS = [0.0, 1.0, 2.0, 3.0, 4.0]
CHILDREN = [1.0, 2.0, 3.0, 4.0, 90.0, 2.5]
PLANTED = {"c3", "c4"}


def calibrated(rule: ReferenceRule = KEEP_ALL, excluded=frozenset()) -> RoutedDetector:
    routes = {stratum: ["t"] for stratum in Stratum}
    detector = RoutedDetector({}, routes, TailModel.EMPIRICAL, rule=rule)
    return detector.calibrate({"t": table(ROOTS, CHILDREN)}, forest(5, 6), excluded)


def test_flagging_score_of_an_empirical_scale_by_hand():
    scale = TailScale.fit([1.0, 2.0, 3.0], TailModel.EMPIRICAL)
    # p is 4/4 up to 1, 3/4 up to 2, 2/4 up to 3 and 1/4 above.
    assert scale.flagging_score(0.0) == 1.0
    assert scale.flagging_score(-math.log(0.6)) == 2.0
    assert scale.flagging_score(-math.log(0.4)) == 3.0
    assert scale.flagging_score(-math.log(0.2)) == math.inf
    with pytest.raises(ValueError, match="negative"):
        scale.flagging_score(-0.1)


def test_flagging_score_in_the_exponential_tail_by_hand():
    # The tail starts at 3 with p = 4/6 and mean excess 1.5.
    scale = TailScale.fit([1.0, 2.0, 3.0, 4.0, 5.0], TailModel.EXPONENTIAL, tail_fraction=0.4)
    assert scale.flagging_score(-math.log(4 / 6) + 2.0) == pytest.approx(6.0)
    assert scale.flagging_score(-math.log(5 / 6)) == 2.0


@pytest.mark.parametrize("model", TailModel)
def test_scores_are_flagged_exactly_above_the_flagging_score(model):
    rng = np.random.default_rng(6)
    for _ in range(30):
        scale = TailScale.fit(rng.exponential(size=rng.integers(1, 30)).round(1).tolist(), model)
        level = float(rng.uniform(0.0, 4.0))
        limit = scale.flagging_score(level)
        for score in np.linspace(-0.55, 12.0, 90):
            if abs(score - limit) > 1e-9:
                assert (scale.surprisal(score) > level) == (score > limit)


def test_excluded_processes_enter_no_scale_but_are_still_scored():
    detector = calibrated(excluded=PLANTED)
    assert detector.references[Stratum.FORKED] == ("c0", "c1", "c2", "c5")
    assert detector.scales[Stratum.FORKED].final.reference == (1.0, 2.0, 2.5, 3.0)
    assert detector.references[Stratum.ROOT] == tuple(f"r{i}" for i in range(5))
    # Above all four remaining scores, p = 1/5.
    assert detector.score_by_node(forest(5, 6))["c4"] == pytest.approx(math.log(5))


def test_composition_of_an_untouched_sample():
    parts = reference_composition(calibrated(), forest(5, 6), PLANTED, math.log(2))
    forked, root = parts[Stratum.FORKED], parts[Stratum.ROOT]
    assert (forked.candidates, forked.planted_share, forked.remaining_share) == (6, 2 / 6, 2 / 6)
    assert (forked.dropped_contaminated, forked.dropped_benign) == (0.0, 0.0)
    assert (root.candidates, root.planted_share) == (5, 0.0)
    assert math.isnan(root.dropped_contaminated)
    # Sorted: 1, 2, 2.5, 3, 4, 90. p is 5/7 at 2.5 and 4/7 at 3, still above 1/2, and 3/7 above 3.
    assert forked.flagging_score == 3.0


def test_composition_counts_what_a_rule_dropped():
    # Median 2.75 and deviations 1.75, .75, .25, 1.25, 87.25, .25 (median 1): only 90 lies beyond a cut of 3.
    parts = reference_composition(
        calibrated(ReferenceRule(ReferenceKind.OUTLIER, 3.0)), forest(5, 6), PLANTED, math.log(2)
    )
    forked = parts[Stratum.FORKED]
    assert (forked.dropped_contaminated, forked.dropped_benign) == (1 / 2, 0.0)
    assert forked.remaining_share == 1 / 5
    assert set(forked.to_dict()) == {
        "candidates", "planted_share", "remaining_share", "dropped_contaminated", "dropped_benign", "flagging_score",
    }


def test_trimming_a_clean_stratum_costs_benign_references():
    parts = reference_composition(
        calibrated(ReferenceRule(ReferenceKind.TRIM, 0.2)), forest(5, 6), PLANTED, math.log(2)
    )
    assert parts[Stratum.ROOT].dropped_benign == 1 / 5
