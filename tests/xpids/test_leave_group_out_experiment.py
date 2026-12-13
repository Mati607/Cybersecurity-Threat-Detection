"""Tests for the leave-group-out attribution experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.leave_group_out import GroundTruthSets, judge, run  # noqa: E402
from xpids.attribution import TrainingUnit, UnitKind  # noqa: E402

CONFIG = """seeds = [0, 1]
output_root = "{root}"
slug = "t"
[base]
train_sessions = 15
test_sessions = 8
test_attacks = 2
camouflage = "full"
contamination_rate = 0.1
poison_rate = 0.1
[attribution]
unit_kinds = ["process_tree", "executable"]
folds = 2
noise_seeds = [5, 6]
[detectors.flash]
kind = "flash"
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 5 }}
[detectors.token_rarity]
kind = "token_rarity"
"""


def unit(uid, *processes):
    return TrainingUnit(uid, UnitKind.PROCESS, frozenset(processes))


def test_judge_leaves_the_other_corruption_kind_out_of_each_ranking():
    units = [unit("c", "c"), unit("p", "p"), unit("x", "x"), unit("y", "y")]
    truth = GroundTruthSets(contaminated={"c"}, poisoned={"p"})
    scores = {"c": 3.0, "p": 2.0, "x": 1.0, "y": 0.0}
    result = judge({"m": scores}, units, truth)
    assert result["suspect"]["m"]["units"] == 4 and result["suspect"]["m"]["precision_at_k"] == 1.0
    assert result["contaminated"]["m"]["units"] == 3 and result["contaminated"]["m"]["positives"] == 1
    assert result["poisoned"]["m"]["units"] == 3 and result["poisoned"]["m"]["best_positive_rank"] == 1


def test_run_records_quality_cost_and_noise(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(root=tmp_path))
    out = run(config)
    metrics = json.loads((out / "metrics.json").read_text())
    assert [r["seed"] for r in metrics["per_seed"]] == [0, 1]
    seed0 = metrics["per_seed"][0]["detectors"]
    assert seed0["token_rarity"]["noise"]["mean_score_std"] == pytest.approx(0.0, abs=1e-12)
    flash_tree = seed0["flash"]["kinds"]["process_tree"]
    assert set(flash_tree["quality"]) == {"suspect", "contaminated", "poisoned"}
    assert set(flash_tree["quality"]["suspect"]) == {"lgo_mean", "lgo_sum_positive", "self_anomaly", "random"}
    assert len(flash_tree["top_units"]) <= 5 and flash_tree["seconds"] > 0
    summary = metrics["summary"]["flash"]["executable"]
    assert summary["suspect"]["lgo_mean"]["roc_auc"]["n"] <= 2 and "cost" in summary
    rows = (out / "summary.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 * 2 * 3 * 4
