"""Tests for the linear datamodeling score experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
np = pytest.importorskip("numpy")

from experiments.datamodeling_score import (  # noqa: E402
    PLANTED,
    RANDOM,
    REFERENCE,
    SINGLE_SEED,
    datamodel_name,
    random_matrix,
    run,
)
from xpids.attribution import AttributionMatrix  # noqa: E402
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
fractions = [0.5]
subsets = {{ fit = 6, evaluate = 4 }}
ridges = [0.1, 10.0]
curve_methods = ["lgo_frozen_avg", "whole_gauss_newton@0", "datamodel@0.5", "random"]
curve_ks = [1, 2]
[detector]
name = "convex"
kind = "flash"
embedding = {{ vector_size = 6, epochs = 1 }}
classifier = {{ hidden = 4, epochs = 4, normalize_output = false, double_softmax = false }}
"""


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("datamodeling")
    config = root / "c.toml"
    config.write_text(CONFIG.format(root=root))
    return run(config)


@pytest.fixture(scope="module")
def metrics(output):
    return json.loads((output / "metrics.json").read_text())


def test_names_and_random_matrix():
    assert datamodel_name(0.5) == "datamodel@0.5"
    assert datamodel_name(0.9) == "datamodel@0.9"
    reference = AttributionMatrix(("a", "b"), ("t",), np.zeros(1), np.zeros((2, 1)))
    first, again = random_matrix(reference, 3), random_matrix(reference, 3)
    assert first.deltas.shape == (2, 1)
    assert (first.deltas == again.deltas).all()
    assert first.units == reference.units


def test_writes_every_record(output):
    for name in ("config.toml", "metrics.json", "env.json", "lds.csv", "removal.csv"):
        assert (output / name).exists(), name
    assert len(json.loads((output / "env.json").read_text())["experiment_script_sha256"]) == 64


def test_every_seed_records_lds_for_every_estimate(metrics):
    assert [r["seed"] for r in metrics["per_seed"]] == [0, 1]
    for row in metrics["per_seed"]:
        part = row["fractions"]["0.5"]
        assert part["kept"] == kept_count(row["units"], 0.5)
        assert {REFERENCE, SINGLE_SEED, RANDOM, "whole_gauss_newton@0", "tracin_adam", datamodel_name(0.5)} <= set(
            part["lds"]
        )
        assert all(v["subsets"] == 4 for v in part["lds"].values())
        assert len(part["datamodel_ridge"]) == row["targets"]
        assert set(part["datamodel_ridge"]) <= {0.1, 10.0}
        assert -1.0 <= part["seed_lds"]["mean"] <= 1.0 or np.isnan(part["seed_lds"]["mean"])
        assert REFERENCE not in row["agreement"]
        assert datamodel_name(0.5) in row["agreement"]
        assert datamodel_name(0.5) in row["quality"]["contaminated"]


def test_removal_curves_share_points_and_count_planted_units(metrics):
    for row in metrics["per_seed"]:
        removal = row["removal"]
        assert set(removal["curves"]) == {REFERENCE, "whole_gauss_newton@0", datamodel_name(0.5), RANDOM, PLANTED}
        planted = removal["curves"][PLANTED]
        expected = [min(k, removal["contaminated_units"]) for k in planted["ks"]]
        assert planted["contaminated_removed"] == expected
        assert all(np.isnan(v) for v in removal["curves"][RANDOM]["predicted"])
        assert len(removal["full_mean_score"]) == 1


def test_summary_and_tables(output, metrics):
    summary = metrics["summary"]
    assert summary["fractions"]["0.5"]["lds"][REFERENCE]["mean"]["n"] <= 2
    rows = (output / "removal.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 5 * 2
    lds_rows = (output / "lds.csv").read_text().strip().splitlines()
    assert lds_rows[1].startswith("0.5,seed_to_seed,")
    assert metrics["note"] == "synthetic benchmark; no real data"
