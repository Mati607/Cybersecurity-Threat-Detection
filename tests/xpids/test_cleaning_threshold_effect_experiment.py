"""End-to-end test of the threshold follow-up on top of a tiny cleaning run."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.cleaning_threshold_effect import (  # noqa: E402
    CLEANED,
    FIELDS,
    ORIGINAL,
    check_reproduced,
    combination_name,
    run,
)
from experiments.training_window_cleaning import HELD_OUT, NONE, PLANTED_CONTAMINATION, SELF_ANOMALY  # noqa: E402
from experiments.training_window_cleaning import run as cleaning_run  # noqa: E402
from tests.xpids.test_training_window_cleaning_experiment import CONFIG  # noqa: E402

METHODS = [PLANTED_CONTAMINATION, SELF_ANOMALY]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    first = root / "cleaning.toml"
    first.write_text(CONFIG.format(root=root, budgets="[2]"), encoding="utf-8")
    source = cleaning_run(first)
    second = root / "effect.toml"
    second.write_text(
        f'output_root = "{root}"\nslug = "e"\nsource = "{source}"\nmethods = {json.dumps(METHODS)}\n', encoding="utf-8"
    )
    return [json.loads((d / "metrics.json").read_text(encoding="utf-8")) for d in (source, run(second))]


def test_matched_combinations_reproduce_the_source_run(runs):
    source, effect = runs
    for before, after in zip(source["per_seed"], effect["per_seed"]):
        fixed = before["grid"]["fixed"]
        cells = after["methods"][PLANTED_CONTAMINATION]
        for field in FIELDS[1:]:
            assert cells[combination_name(CLEANED, CLEANED)][field] == fixed[PLANTED_CONTAMINATION][HELD_OUT][field]
            assert cells[combination_name(ORIGINAL, ORIGINAL)][field] == fixed[NONE][HELD_OUT][field]


def test_thresholds_depend_only_on_the_threshold_window(runs):
    for row in runs[1]["per_seed"]:
        for cells in row["methods"].values():
            for window in (ORIGINAL, CLEANED):
                values = {cells[combination_name(d, window)]["threshold"] for d in (ORIGINAL, CLEANED)}
                assert len(values) == 1


def test_summary_covers_every_combination_and_has_no_gain_over_itself(runs):
    summary = runs[1]["summary"]
    assert set(summary) == set(METHODS)
    for cells in summary.values():
        assert len(cells) == 4
        assert cells[combination_name(ORIGINAL, ORIGINAL)]["chain_gain"]["mean_difference"] == 0.0


def test_a_value_that_is_not_reproduced_stops_the_run():
    check_reproduced({"process_recall": 0.5, "threshold": 1.0}, {"process_recall": 0.5, "process_roc_auc": 0.7})
    with pytest.raises(ValueError):
        check_reproduced({"process_recall": 0.5}, {"process_recall": 0.51})
