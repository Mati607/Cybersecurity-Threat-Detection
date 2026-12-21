"""Tests for the hyper-parameter selection experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
np = pytest.importorskip("numpy")

from experiments.datamodeling_score import REFERENCE  # noqa: E402
from experiments.hyperparameter_selection import families, run, trak_grid  # noqa: E402
from experiments.trak_attribution import run as trak_run  # noqa: E402
from xpids.attribution.datamodels import kept_count  # noqa: E402

CONFIG = """seeds = [0, 1]
output_root = "{root}"
slug = "t"
[base]
train_sessions = 12
test_sessions = 6
test_attacks = 2
camouflage = "full"
contamination_rate = 0.1
poison_rate = 0.1
[attribution]
unit_kind = "process_tree"
dampings = [0.0]
checkpoint_every = 2
top_k = 3
reference_seed_offsets = [0, 7]
subset_seed_offsets = [11, 13]
curve_seed_offsets = [17]
trak_seed_offsets = [19, 23]
fractions = [0.5, 0.9]
subsets = {{ fit = 5, evaluate = 4 }}
ridges = [0.1, 1.0]
curve_ks = [1]
projection_dims = [8, 0]
models = [1, 3]
primary = {{ projection_dim = 8, models = 3 }}
ablation_dampings = [1e-2]
trak_grid = {{ projection_dims = [8], models = [1, 3], dampings = [1e-3, 1e-1] }}
influence_dampings = [0.0, 1e-2]
criterion = "mean"
bootstrap = {{ resamples = 10, seed_offset = 29 }}
previous = {{ trak = "trak_k8_m3", whole_gauss_newton = "whole_gauss_newton@0.01", whole_hessian = "whole_hessian@0", final_layer_influence = "final_layer_influence@0" }}
[detector]
name = "convex"
kind = "flash"
embedding = {{ vector_size = 6, epochs = 1 }}
classifier = {{ hidden = 4, epochs = 4, normalize_output = false, double_softmax = false }}
"""

SETTINGS = {
    "trak_grid": {"projection_dims": [16, 64], "models": [1, 5], "dampings": [1e-3, 1e-1]},
    "influence_dampings": [0.0, 1e-2],
}


def test_grid_lists_fewer_models_then_smaller_projections_then_weaker_damping():
    names = [c.name() for c in trak_grid(SETTINGS)]
    assert names == [
        "trak_k16_m1",
        "trak_k16_m1_d0.1",
        "trak_k64_m1",
        "trak_k64_m1_d0.1",
        "trak_k16_m5",
        "trak_k16_m5_d0.1",
        "trak_k64_m5",
        "trak_k64_m5_d0.1",
    ]


def test_families_name_every_candidate():
    found = {f.name: f.candidates for f in families(SETTINGS)}
    assert list(found) == ["trak", "whole_gauss_newton", "whole_hessian", "final_layer_influence"]
    assert found["whole_gauss_newton"] == ("whole_gauss_newton@0", "whole_gauss_newton@0.01")
    assert found["whole_hessian"] == ("whole_hessian@0", "whole_hessian@0.01")
    assert found["final_layer_influence"] == ("final_layer_influence@0", "final_layer_influence@0.01")


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("selection")
    config = root / "c.toml"
    config.write_text(CONFIG.format(root=root))
    return run(config)


@pytest.fixture(scope="module")
def metrics(output):
    return json.loads((output / "metrics.json").read_text())


def test_writes_every_record(output, metrics):
    for name in ("config.toml", "metrics.json", "env.json", "selection.csv", "grid.csv", "comparators.csv"):
        assert (output / name).exists(), name
    assert metrics["note"] == "synthetic benchmark; no real data"


def test_every_seed_selects_on_fit_rows_and_scores_on_held_out_rows(metrics):
    for row in metrics["per_seed"]:
        for fraction in ("0.5", "0.9"):
            part = row["fractions"][fraction]
            assert part["kept"] == kept_count(row["units"], float(fraction))
            for name, record in part["selection"].items():
                assert record["chosen"] in record["fit"]
                assert record["fit"][record["chosen"]] == max(record["fit"].values())
                assert record["held_out"][record["oracle"]] == max(record["held_out"].values())
                assert record["regret"] >= 0
                frequencies = part["stability"][name]["frequencies"]
                assert sum(frequencies.values()) == pytest.approx(1.0)
            assert set(part["comparators"]) == {REFERENCE, "tracin_adam", "random", f"datamodel@{fraction}"}
            assert all(v["subsets"] == 4 for v in part["comparators"].values())
        assert row["seconds_per_unit"]["trak_k8_m3"] > row["seconds_per_unit"]["trak_k8_m1"]


def test_summary_and_tables(output, metrics):
    families_05 = metrics["summary"]["fractions"]["0.5"]["families"]
    trak_summary = families_05["trak"]
    assert trak_summary["previous"] == "trak_k8_m3"
    assert trak_summary["pooled_choice"] in trak_summary["grid"]
    assert 0 <= trak_summary["chosen_above_previous"] <= 2
    rows = (output / "selection.csv").read_text().strip().splitlines()
    assert rows[0].startswith("fraction,family,rule,settings,held_out_mean")
    assert len(rows) == 1 + 2 * 4 * 3
    grid = (output / "grid.csv").read_text().strip().splitlines()
    assert len(grid) == 1 + 2 * (4 + 2 + 2 + 2)


def test_held_out_values_reproduce_the_trak_run_exactly(tmp_path, metrics):
    config = tmp_path / "d.toml"
    config.write_text(CONFIG.format(root=tmp_path))
    earlier = json.loads((trak_run(config) / "metrics.json").read_text())
    for new, old in zip(metrics["per_seed"], earlier["per_seed"]):
        for fraction in ("0.5", "0.9"):
            part, before = new["fractions"][fraction], old["fractions"][fraction]["lds"]
            assert part["comparators"][REFERENCE] == before[REFERENCE]
            assert part["comparators"]["tracin_adam"] == before["tracin_adam"]
            assert part["selection"]["trak"]["held_out"]["trak_k8_m3"] == before["trak_k8_m3"]["mean"]
            assert (
                part["selection"]["whole_gauss_newton"]["held_out"]["whole_gauss_newton@0"]
                == (before["whole_gauss_newton@0"]["mean"])
            )
