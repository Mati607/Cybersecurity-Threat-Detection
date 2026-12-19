"""Tests for subset retraining, the linear datamodeling score and linear datamodels."""

from __future__ import annotations

import math
from typing import List, Sequence

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.datamodels import (  # noqa: E402
    LinearDatamodelingScore,
    RidgeFit,
    SubsetDesign,
    additive_predictions,
    datamodel_matrix,
    fit_ridge,
    kept_count,
    linear_datamodel,
    linear_datamodeling_score,
    matrix_lds,
    remove_units,
    ridge_leave_one_out,
    sample_subsets,
    subset_outputs,
)
from xpids.attribution.loo import AttributionMatrix, labels_from, leave_group_out  # noqa: E402
from xpids.attribution.units import UnitKind, training_units  # noqa: E402
from xpids.detectors.base import NodeDetector  # noqa: E402
from xpids.graph import EventType, NodeType, ObjectProperties, ProvenanceEvent, ProvenanceGraph, ProvenanceNode  # noqa: E402


def graph(events):
    """Build a graph from ``(actor, exec, object)`` tuples, every event a read of a file."""
    g = ProvenanceGraph()
    for i, (actor, exec_name, obj) in enumerate(events):
        g.add_node(ProvenanceNode(actor, NodeType.PROCESS, exec_name))
        g.add_node(ProvenanceNode(obj, NodeType.FILE, f"/f/{obj}"))
        g.add_event(ProvenanceEvent(actor, obj, EventType.READ, i, exec_name, ObjectProperties(path=f"/f/{obj}")))
    return g


TRAIN = graph([("p1", "a", "f1"), ("p2", "a", "f2"), ("p3", "b", "f3"), ("p4", "c", "f4")])
TEST = graph([("t1", "a", "g1"), ("t2", "b", "g2")])
UNITS = training_units(TRAIN, UnitKind.PROCESS)
UNIT_IDS = tuple(u.unit_id for u in UNITS)


def test_kept_count_rounds_half_up_and_stays_proper():
    assert kept_count(10, 0.5) == 5
    assert kept_count(3, 0.5) == 2
    assert kept_count(2, 0.1) == 1
    assert kept_count(2, 0.9) == 1
    assert kept_count(5, 0.9) == 4
    with pytest.raises(ValueError):
        kept_count(5, 1.0)
    with pytest.raises(ValueError):
        kept_count(1, 0.5)


def test_sample_subsets_keeps_fixed_count_and_is_seeded():
    design = sample_subsets(list("abcdefghij"), 0.3, 25, seed=4)
    assert design.masks.shape == (25, 10)
    assert design.kept == 3
    assert (design.masks.sum(axis=1) == 3).all()
    again = sample_subsets(list("abcdefghij"), 0.3, 25, seed=4)
    assert (again.masks == design.masks).all()
    other = sample_subsets(list("abcdefghij"), 0.3, 25, seed=5)
    assert not (other.masks == design.masks).all()
    assert design.removed(0) == np.flatnonzero(~design.masks[0]).tolist()
    assert design.rows([2, 0]).masks.tolist() == design.masks[[2, 0]].tolist()


def test_design_rejects_mismatched_masks():
    with pytest.raises(ValueError):
        SubsetDesign(("a", "b"), np.ones((3, 3), dtype=bool), 0.5, 0)


def test_remove_units_drops_every_listed_actor():
    by_id = {u.unit_id: u for u in UNITS}
    reduced = remove_units(TRAIN, [by_id["p1"], by_id["p3"]])
    assert sorted({e.actor_id for e in reduced.events}) == ["p2", "p4"]
    assert "f1" not in reduced.nodes and "f3" not in reduced.nodes
    executables = training_units(TRAIN, UnitKind.EXECUTABLE)
    assert sorted({e.actor_id for e in remove_units(TRAIN, executables[:2]).events}) == ["p4"]


def test_lds_by_hand():
    predicted = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    actual = np.array([[1.0, 0.0], [3.0, 1.0], [2.0, 2.0]])
    lds = linear_datamodeling_score(predicted, actual)
    # Ranks 1,2,3 against 1,3,2: d^2 sums to 2, Spearman 1 - 6*2/(3*8) = 0.5. Target 2's prediction is constant.
    assert lds.mean == pytest.approx(0.5)
    assert lds.finite_targets == 1
    assert lds.subsets == 3 and lds.targets == 2
    # Mean over targets: predicted 3, 3.5, 4; actual 0.5, 2, 2 (tied ranks 2.5): Pearson of ranks.
    assert lds.aggregate == pytest.approx(np.corrcoef([1, 2, 3], [1, 2.5, 2.5])[0, 1])


def test_lds_average_ignores_nan():
    a = LinearDatamodelingScore(10, 2, 2, 0.4, math.nan)
    b = LinearDatamodelingScore(10, 2, 1, 0.8, 0.6)
    mean = LinearDatamodelingScore.average([a, b])
    assert mean.mean == pytest.approx(0.6)
    assert mean.aggregate == pytest.approx(0.6)
    assert mean.finite_targets == 1


LABELS = labels_from(dict(zip(TRAIN.node_order(), TRAIN.class_labels())))
WEIGHTS = {"p1": 1.0, "p2": 2.0, "p3": 4.0, "p4": 8.0}


class AdditiveDetector(NodeDetector):
    """Scores every test node by a weighted count of the training processes it was fitted with.

    Target ``t1`` gets ``sum w(p)`` and ``t2`` gets ``sum w(p)^2`` over the
    acting training processes, plus ``offset``; both are additive in the
    units, so leave-one-out deltas predict every subset exactly.
    """

    def __init__(self, offset: float = 0.0) -> None:
        self.offset = offset
        self.present: List[str] = []

    def fit(self, graph: ProvenanceGraph, labels: Sequence[int]) -> "AdditiveDetector":
        self.present = sorted({e.actor_id for e in graph.events})
        return self

    def score(self, graph: ProvenanceGraph) -> List[float]:
        linear = sum(WEIGHTS[p] for p in self.present) + self.offset
        square = sum(WEIGHTS[p] ** 2 for p in self.present) + self.offset
        return [linear if uuid == "t1" else square if uuid == "t2" else 0.0 for uuid in graph.node_order()]


class MaxDetector(AdditiveDetector):
    """Scores ``t1`` and ``t2`` by the largest weight present: not additive."""

    def score(self, graph: ProvenanceGraph) -> List[float]:
        top = max(WEIGHTS[p] for p in self.present)
        return [top if uuid in ("t1", "t2") else 0.0 for uuid in graph.node_order()]


def seeded(detector_class, offsets=None):
    return lambda seed: (lambda: detector_class((offsets or {}).get(seed, 0.0)))

TARGETS = ["t1", "t2"]
def test_subset_outputs_of_additive_detector_by_hand():
    design = SubsetDesign(UNIT_IDS, np.array([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=bool), 0.5, 0)
    outputs = subset_outputs(seeded(AdditiveDetector, {1: 0.5}), [0, 1], TRAIN, LABELS, TEST, TARGETS, UNITS, design)
    assert outputs.scores[0].tolist() == [[3.0, 5.0], [14.0, 84.0]]
    assert outputs.scores[1].tolist() == [[3.5, 5.5], [14.5, 84.5]]
    assert outputs.mean().tolist() == [[3.25, 5.25], [14.25, 84.25]]
    assert outputs.rows([1]).scores.tolist() == [[[14.0, 84.0]], [[14.5, 84.5]]]


def test_subset_outputs_rejects_unit_order_mismatch():
    design = SubsetDesign(tuple(reversed(UNIT_IDS)), np.ones((1, 4), dtype=bool), 0.5, 0)
    with pytest.raises(ValueError):
        subset_outputs(seeded(AdditiveDetector), [0], TRAIN, LABELS, TEST, TARGETS, UNITS, design)


def test_leave_one_out_predicts_an_additive_detector_exactly():
    matrix = leave_group_out(AdditiveDetector, TRAIN, LABELS, TEST, TARGETS, UNITS)
    assert matrix.deltas[:, 0].tolist() == [-1.0, -2.0, -4.0, -8.0]
    design = sample_subsets(UNIT_IDS, 0.5, 12, seed=0)
    outputs = subset_outputs(seeded(AdditiveDetector), [0], TRAIN, LABELS, TEST, TARGETS, UNITS, design)
    assert np.allclose(additive_predictions(matrix, design), outputs.mean())
    lds = matrix_lds(matrix, outputs)
    assert lds.mean == pytest.approx(1.0)
    assert lds.aggregate == pytest.approx(1.0)


def test_negated_attribution_has_lds_minus_one():
    matrix = leave_group_out(AdditiveDetector, TRAIN, LABELS, TEST, TARGETS, UNITS)
    flipped = AttributionMatrix(matrix.units, matrix.targets, matrix.baseline, -matrix.deltas)
    # All six two-of-four subsets: distinct sums, so the ranks reverse exactly.
    masks = np.array([[i in pair for i in range(4)] for pair in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]])
    design = SubsetDesign(UNIT_IDS, masks, 0.5, 0)
    outputs = subset_outputs(seeded(AdditiveDetector), [0], TRAIN, LABELS, TEST, TARGETS, UNITS, design)
    assert matrix_lds(flipped, outputs).mean == pytest.approx(-1.0)


def test_leave_one_out_is_not_additive_for_a_max_detector():
    # Removing any single unit except p4 leaves the max at 8, so only p4 has a delta (-4).
    matrix = leave_group_out(MaxDetector, TRAIN, LABELS, TEST, TARGETS, UNITS)
    assert matrix.deltas[:, 0].tolist() == [0.0, 0.0, 0.0, -4.0]
    masks = np.array([[True, True, False, False], [True, False, True, False], [False, False, True, True]])
    design = SubsetDesign(UNIT_IDS, masks, 0.5, 0)
    outputs = subset_outputs(seeded(MaxDetector), [0], TRAIN, LABELS, TEST, TARGETS, UNITS, design)
    assert outputs.mean()[:, 0].tolist() == [2.0, 4.0, 8.0]
    assert additive_predictions(matrix, design)[:, 0].tolist() == [4.0, 4.0, 8.0]


def test_seed_lds_is_one_when_seeds_only_shift_scores():
    design = sample_subsets(UNIT_IDS, 0.5, 6, seed=1)
    outputs = subset_outputs(
        seeded(AdditiveDetector, {1: 3.0, 2: -1.0}), [0, 1, 2], TRAIN, LABELS, TEST, TARGETS, UNITS, design
    )
    assert outputs.seed_lds().mean == pytest.approx(1.0)


def brute_force_loo(masks, y, ridge):
    errors = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        w, b, _ = ridge_leave_one_out(masks[keep], y[keep], ridge)
        errors.append((y[i] - masks[i].astype(float) @ w - b) ** 2)
    return float(np.mean(errors))


@pytest.mark.parametrize("ridge", [0.1, 1.0, 10.0])
def test_ridge_leave_one_out_matches_refits(ridge):
    rng = np.random.default_rng(3)
    masks = rng.random((14, 5)) < 0.5
    y = masks.astype(float) @ np.array([1.0, -2.0, 0.5, 0.0, 3.0]) + rng.normal(0, 0.3, 14)
    assert ridge_leave_one_out(masks, y, ridge)[2] == pytest.approx(brute_force_loo(masks, y, ridge), rel=1e-9)


def test_ridge_intercept_is_mean_when_weights_vanish():
    masks = np.array([[True, False], [False, True], [True, True]])
    y = np.array([1.0, 2.0, 6.0])
    w, b, _ = ridge_leave_one_out(masks, y, 1e9)
    assert np.allclose(w, 0.0, atol=1e-6)
    assert b == pytest.approx(3.0)


def test_fit_ridge_recovers_additive_weights_up_to_a_common_shift():
    # Fixed-size subsets make the masks' row sums constant, so weights are identified only up to a shared shift.
    design = sample_subsets(UNIT_IDS, 0.5, 40, seed=2)
    outputs = subset_outputs(seeded(AdditiveDetector), [0], TRAIN, LABELS, TEST, TARGETS, UNITS, design)
    fit = fit_ridge(design.masks, outputs.mean(), [1e-8, 1.0])
    true = np.array([1.0, 2.0, 4.0, 8.0])
    assert np.allclose(fit.weights[:, 0] - fit.weights[:, 0].mean(), true - true.mean(), atol=1e-5)
    assert fit.ridge.tolist() == [1e-8, 1e-8]


def test_fit_ridge_recovers_weights_exactly_with_varying_subset_sizes():
    masks = np.array([[(row >> i) & 1 for i in range(4)] for row in range(1, 15)], dtype=bool)
    y = masks.astype(float) @ np.array([1.0, 2.0, 4.0, 8.0]) + 0.5
    fit = fit_ridge(masks, y[:, None], [1e-9])
    assert np.allclose(fit.weights[:, 0], [1.0, 2.0, 4.0, 8.0], atol=1e-6)
    assert fit.intercepts[0] == pytest.approx(0.5, abs=1e-6)


def test_datamodel_matrix_signs_and_baseline():
    fit = RidgeFit(np.array([[1.0], [3.0]]), np.array([0.5]), np.array([1.0]))
    matrix = datamodel_matrix(fit, ("u", "v"), ("t",), seconds=4.0)
    assert matrix.deltas.tolist() == [[-1.0], [-3.0]]
    assert matrix.baseline.tolist() == [4.5]
    assert matrix.refit_seconds == (2.0, 2.0)


def test_linear_datamodel_on_additive_detector_has_lds_one():
    fit_design = sample_subsets(UNIT_IDS, 0.5, 30, seed=5)
    eval_design = SubsetDesign(
        UNIT_IDS, np.array([[i in pair for i in range(4)] for pair in [(0, 1), (0, 3), (1, 2), (2, 3)]]), 0.5, 0
    )
    factory = seeded(AdditiveDetector)
    fitted = subset_outputs(factory, [0], TRAIN, LABELS, TEST, TARGETS, UNITS, fit_design)
    held = subset_outputs(factory, [0], TRAIN, LABELS, TEST, TARGETS, UNITS, eval_design)
    matrix, _ = linear_datamodel(fitted, [1e-8])
    assert matrix.units == UNIT_IDS
    assert matrix_lds(matrix, held).mean == pytest.approx(1.0)
