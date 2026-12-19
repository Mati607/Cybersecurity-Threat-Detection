"""Tests for removal-and-retrain curves, with hand-computed shifts."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from tests.xpids.test_attribution_datamodels import (  # noqa: E402
    LABELS,
    TARGETS,
    TEST,
    TRAIN,
    UNITS,
    AdditiveDetector,
    MaxDetector,
    seeded,
)
from xpids.attribution.loo import leave_group_out  # noqa: E402
from xpids.attribution.removal import full_scores, planted_first, ranked_units, removal_curve  # noqa: E402


def curve(detector_class, ranking, ks, seeds=(0,), offsets=None, with_matrix=True):
    factory = seeded(detector_class, offsets)
    full = full_scores(factory, seeds, TRAIN, LABELS, TEST, TARGETS)
    matrix = leave_group_out(detector_class, TRAIN, LABELS, TEST, TARGETS, UNITS) if with_matrix else None
    return removal_curve(factory, seeds, TRAIN, LABELS, TEST, TARGETS, UNITS, ranking, ks, full, matrix)


def test_ranked_units_breaks_ties_by_unit_order():
    assert ranked_units({"p1": 0.0, "p2": 1.0, "p3": 1.0, "p4": -1.0}, UNITS) == ["p2", "p3", "p1", "p4"]


def test_planted_first_puts_positives_first_and_is_seeded():
    order = planted_first({"p2", "p4"}, UNITS, seed=0)
    assert set(order[:2]) == {"p2", "p4"}
    assert sorted(order) == ["p1", "p2", "p3", "p4"]
    assert order == planted_first({"p2", "p4"}, UNITS, seed=0)


def test_full_scores_are_target_means_per_seed():
    # t1 = 1+2+4+8 = 15, t2 = 1+4+16+64 = 85, mean 50; seed 1 adds 2 to both.
    full = full_scores(seeded(AdditiveDetector, {1: 2.0}), [0, 1], TRAIN, LABELS, TEST, TARGETS)
    assert full.tolist() == [50.0, 52.0]


def test_additive_curve_by_hand_and_equal_to_prediction():
    result = curve(AdditiveDetector, ["p4", "p3", "p2", "p1"], [1, 2, 3])
    # Without p4: t1 -8, t2 -64, mean -36. Also without p3: -12 and -80, mean -46. Also without p2: -14 and -84, mean -49.
    assert result.shifts.tolist() == [-36.0, -46.0, -49.0]
    assert result.predicted.tolist() == [-36.0, -46.0, -49.0]
    assert result.removed == ("p4", "p3", "p2")
    assert result.area() == pytest.approx((-36.0 - 46.0 - 49.0) / 3)


def test_seed_offsets_cancel_against_their_own_full_fit():
    result = curve(AdditiveDetector, ["p1", "p2", "p3", "p4"], [1, 2], seeds=(0, 1), offsets={1: 5.0})
    # Without p1: t1 -1, t2 -1. Also without p2: -3 and -5, mean -4. The offset of seed 1 cancels.
    assert result.seed_shifts.tolist() == [[-1.0, -4.0], [-1.0, -4.0]]
    assert result.shifts.tolist() == [-1.0, -4.0]


def test_max_detector_departs_from_additivity():
    result = curve(MaxDetector, ["p4", "p3", "p2", "p1"], [1, 2])
    # Without p4 the max is 4 (shift -4); without p4 and p3 it is 2 (shift -6). Leave-one-out gives p3 no delta.
    assert result.shifts.tolist() == [-4.0, -6.0]
    assert result.predicted.tolist() == [-4.0, -4.0]


def test_curve_without_matrix_has_nan_predictions():
    result = curve(AdditiveDetector, ["p1", "p2", "p3", "p4"], [1], with_matrix=False)
    assert np.isnan(result.predicted).all()
    assert result.to_dict()["ks"] == [1]


def test_curve_rejects_bad_k_and_full_length():
    factory = seeded(AdditiveDetector)
    with pytest.raises(ValueError):
        removal_curve(factory, [0], TRAIN, LABELS, TEST, TARGETS, UNITS, ["p1"], [2], np.zeros(1))
    with pytest.raises(ValueError):
        removal_curve(factory, [0, 1], TRAIN, LABELS, TEST, TARGETS, UNITS, ["p1"], [1], np.zeros(1))
