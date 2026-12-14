"""Tests for the TracIn-against-leave-group-out experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.tracin_attribution import ESTIMATES, REFERENCES, run  # noqa: E402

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
unit_kinds = ["process_tree"]
folds = 2
checkpoint_every = 2
frozen_seed_offsets = [0, 7]
top_k = 3
[detector]
kind = "flash"
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 4 }}
"""


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("tracin")
    config = root / "c.toml"
    config.write_text(CONFIG.format(root=root))
    return run(config)


def test_run_records_agreement_quality_and_cost(output):
    metrics = json.loads((output / "metrics.json").read_text())
    assert [r["seed"] for r in metrics["per_seed"]] == [0, 1]
    tree = metrics["per_seed"][0]["kinds"]["process_tree"]
    assert set(tree["agreement"]) == set(ESTIMATES) | {"lgo_full"}
    assert set(tree["agreement"]["tracin_adam"]) == set(REFERENCES)
    assert set(tree["agreement"]["lgo_full"]) == set(REFERENCES[1:])
    assert tree["agreement"]["tracin_cp"]["lgo_full"]["k"] == 3
    methods = set(tree["quality"]["suspect"])
    assert methods == set(ESTIMATES) | set(REFERENCES) | {"self_anomaly", "random"}
    assert tree["cost"]["lgo_full_seconds"] > 0 and 0.0 <= tree["cost"]["frozen_fraction_resolved"] <= 1.0
    summary = metrics["summary"]["process_tree"]
    assert summary["agreement"]["tracin_cp"]["lgo_frozen_avg"]["spearman"]["n"] <= 2
    assert "frozen_seed_to_seed" in summary and summary["cost"]["units"]["n"] == 2


def test_run_writes_both_tables(output):
    agreement_rows = (output / "agreement.csv").read_text().splitlines()
    # 3 estimates x 3 references, the full-detector reference against 2, and the seed-to-seed ceiling.
    assert len(agreement_rows) == 1 + 3 * 3 + 2 + 1
    quality_rows = (output / "quality.csv").read_text().splitlines()
    assert len(quality_rows) == 1 + 3 * 8
    assert json.loads((output / "env.json").read_text())["experiment_script_sha256"]
