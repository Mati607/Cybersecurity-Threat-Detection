"""Tests for the TRAK attribution experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
np = pytest.importorskip("numpy")

from experiments.datamodeling_score import REFERENCE  # noqa: E402
from experiments.datamodeling_score import run as datamodeling_run  # noqa: E402
from experiments.trak_attribution import primary_config, run, trak_configs  # noqa: E402
from xpids.attribution.datamodels import kept_count  # noqa: E402
from xpids.attribution.trak import GramWeighting  # noqa: E402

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
subsets = {{ fit = 3, evaluate = 4 }}
curve_ks = [1, 2]
projection_dims = [8, 0]
models = [1, 3]
primary = {{ projection_dim = 8, models = 3 }}
ablation_dampings = [1e-2]
[detector]
name = "convex"
kind = "flash"
embedding = {{ vector_size = 6, epochs = 1 }}
classifier = {{ hidden = 4, epochs = 4, normalize_output = false, double_softmax = false }}
"""

SETTINGS = {
    "projection_dims": [16, 0],
    "models": [1, 5],
    "primary": {"projection_dim": 16, "models": 5},
    "ablation_dampings": [1e-6, 1e-3],
}


def test_configs_cover_the_grid_then_the_primary_settings_ablations():
    configs = trak_configs(SETTINGS)
    names = [c.name() for c in configs]
    assert names[:4] == ["trak_k16_m1", "trak_k16_m5", "trak_full_m1", "trak_full_m5"]
    # The damping-1e-3 ablation is the primary setting itself and is not repeated.
    assert names[4:] == ["trak_k16_m5_noq", "trak_k16_m5_fisher", "trak_k16_m5_d1e-06"]
    assert configs[5].gram is GramWeighting.FISHER
    assert primary_config(SETTINGS).name() == "trak_k16_m5"


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("trak")
    config = root / "c.toml"
    config.write_text(CONFIG.format(root=root))
    return run(config)


@pytest.fixture(scope="module")
def metrics(output):
    return json.loads((output / "metrics.json").read_text())


def test_writes_every_record(output):
    for name in ("config.toml", "metrics.json", "env.json", "lds.csv", "trak.csv"):
        assert (output / name).exists(), name


def test_every_seed_scores_trak_next_to_the_earlier_estimates(metrics):
    for row in metrics["per_seed"]:
        assert row["trak_configs"] == [
            "trak_k8_m1",
            "trak_k8_m3",
            "trak_full_m1",
            "trak_full_m3",
            "trak_k8_m3_noq",
            "trak_k8_m3_fisher",
            "trak_k8_m3_d0.01",
        ]
        for fraction in ("0.5", "0.9"):
            part = row["fractions"][fraction]
            assert part["kept"] == kept_count(row["units"], float(fraction))
            assert {REFERENCE, "tracin_adam", "whole_gauss_newton@0", *row["trak_configs"]} <= set(part["lds"])
            assert all(v["subsets"] == 4 for v in part["lds"].values())
        assert set(row["trak_configs"]) <= set(row["agreement"])
        assert set(row["trak_configs"]) <= set(row["quality"]["contaminated"])
        assert row["seconds_per_unit"]["trak_k8_m3"] > row["seconds_per_unit"]["trak_k8_m1"]


def test_earlier_estimates_reproduce_the_datamodeling_runs_lds_exactly(tmp_path, metrics):
    root = tmp_path
    config = root / "d.toml"
    extra = 'ridges = [0.1]\ncurve_methods = ["random"]\n[detector]'
    config.write_text(CONFIG.format(root=root).replace("[detector]", extra, 1))
    earlier = json.loads((datamodeling_run(config) / "metrics.json").read_text())
    for new, old in zip(metrics["per_seed"], earlier["per_seed"]):
        for fraction in ("0.5", "0.9"):
            for name in (REFERENCE, "tracin_adam", "whole_gauss_newton@0"):
                assert new["fractions"][fraction]["lds"][name] == old["fractions"][fraction]["lds"][name]


def test_primary_curve_and_tables(output, metrics):
    for row in metrics["per_seed"]:
        removal = row["removal"]
        assert removal["ranking"] == "trak_k8_m3"
        assert removal["ks"] == [1, 2]
        assert len(removal["full_mean_score"]) == 1
        assert all(0 <= c <= k for c, k in zip(removal["contaminated_removed"], removal["ks"]))
    rows = (output / "trak.csv").read_text().strip().splitlines()
    assert rows[0].startswith("estimate,lds0.5_mean,lds0.5_std,lds0.9_mean")
    assert len(rows) == 1 + 7
    assert metrics["note"] == "synthetic benchmark; no real data"
