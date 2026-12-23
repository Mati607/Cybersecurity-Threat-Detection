"""Tests for the contamination-signal follow-up: hand-computed bounds and a tiny end-to-end run."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.cleaning_budget import RANKINGS  # noqa: E402
from experiments.contamination_signal import (  # noqa: E402
    WindowSignal,
    abstaining_gap_budget,
    best_cut,
    outlier_budget,
    run,
    summary_for,
)
from tests.xpids.test_cleaning_budget_experiment import CONFIG  # noqa: E402

# contaminated: the two highest units; clean: a benign unit scores higher than either of them
DIRTY = WindowSignal(0, 0.1, (9.0, 8.0, 2.0, 1.0, 0.0), (True, True, False, False, False), 3)
CLEAN = WindowSignal(0, 0.0, (10.0, 3.0, 2.0, 1.0, 0.0), (False,) * 5, 3)
QUIET = WindowSignal(1, 0.0, (4.0, 3.0, 2.0, 1.0, 0.0), (False,) * 5, 3)


def test_signal_ranks_units_by_z_score():
    scores = {"a": 1.0, "b": 10.0, "c": 3.0, "d": 4.0, "e": 2.0}  # median 3, deviations 2, 7, 0, 1, 1: median 1
    got = WindowSignal.of(3, 0.05, scores, frozenset({"b", "e"}), 2)
    assert got.contaminated == (True, False, False, True, False)
    assert got.z == pytest.approx([v / 1.4826 for v in (7, 1, 0, -1, -2)])
    assert got.statistics() == pytest.approx({"top_z": 7 / 1.4826, "widest_gap": 6 / 1.4826})


def test_budgets_of_both_rule_families():
    assert (DIRTY.gap_budget, CLEAN.gap_budget, QUIET.gap_budget) == (2, 1, 1)
    assert [outlier_budget(DIRTY, c) for c in (9.0, 8.5, 5.0, -1.0)] == [0, 1, 2, 3]
    assert [abstaining_gap_budget(DIRTY, c) for c in (9.0, 8.5, 0.0)] == [0, 2, 2]


def test_best_cut_is_perfect_when_the_windows_separate():
    # any cut in [4, 8) removes exactly the contaminated units and nothing from the quiet window
    assert best_cut([DIRTY, QUIET], outlier_budget) == {"cut": 4.0, "mean_f1": 1.0}
    # the gap rule only needs the cut to lie in [4, 9): 8 is the largest observed value there
    assert best_cut([DIRTY, QUIET], abstaining_gap_budget) == {"cut": 8.0, "mean_f1": 1.0}


def test_best_cut_when_a_clean_window_scores_higher():
    # nothing removed: (0 + 1) / 2; cut 3 removes both contaminated units and one clean one: (1 + 0) / 2
    got = best_cut([DIRTY, CLEAN], outlier_budget)
    assert got == {"cut": 10.0, "mean_f1": 0.5}


def test_summary_separates_windows_by_their_statistics():
    got = summary_for([DIRTY, CLEAN, QUIET])
    # top z 9 against 10 and 4; widest gap 6 against 7 and 1
    assert got["separation_roc_auc"] == {"top_z": 0.5, "widest_gap": 0.5}
    assert got["range_by_rate"]["0"] == {"top_z": [4.0, 10.0], "widest_gap": [1.0, 7.0]}
    assert got["gap_rule_mean_f1"] == pytest.approx(1 / 3)


def test_run_covers_the_development_windows(tmp_path):
    source = tmp_path / "source.toml"
    source.write_text(CONFIG.format(root=tmp_path, development=0), encoding="utf-8")
    config = tmp_path / "config.toml"
    config.write_text(f'output_root = "{tmp_path}"\nslug = "s"\nsource_config = "{source}"\n', encoding="utf-8")
    metrics = json.loads((run(config) / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["windows"]) == set(metrics["summary"]) == set(RANKINGS)
    for ranking, windows in metrics["windows"].items():
        assert [(w["seed"], w["rate"]) for w in windows] == [(0, 0.0), (0, 0.1)]
        assert [w["contaminated_units"] > 0 for w in windows] == [False, True]
        summary = metrics["summary"][ranking]
        # both cut families include the rule without abstention or a cut that removes nothing
        assert summary["best_abstaining_gap_in_sample"]["mean_f1"] >= summary["gap_rule_mean_f1"]
        assert summary["best_outlier_cut_in_sample"]["mean_f1"] >= 0.5
