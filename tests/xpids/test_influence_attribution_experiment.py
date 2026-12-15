"""Tests for the influence-against-leave-group-out experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.influence_attribution import REFERENCES, damping_label, run  # noqa: E402
from xpids.attribution import InfluenceVariant  # noqa: E402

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
dampings = [0.01, 1.0]
frozen_seed_offsets = [0, 7]
top_k = 3
solver_damping = 0.01
cg_tolerance = 1e-10
cg_max_iterations = 0
lissa_terms = [5]
[detector]
kind = "flash"
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 4 }}
"""

ESTIMATES = {
    "influence@0.01",
    "influence@1",
    "influence_newton@0.01",
    "influence_newton@1",
    "representer",
    "tracin_adam",
    "grad_dot_final",
}


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("influence")
    config = root / "c.toml"
    config.write_text(CONFIG.format(root=root))
    return run(config)


def test_damping_label():
    assert damping_label(InfluenceVariant.INFLUENCE, 1e-3) == "influence@0.001"
    assert damping_label(InfluenceVariant.NEWTON, 1.0) == "influence_newton@1"


def test_run_records_agreement_quality_diagnostics_and_cost(output):
    metrics = json.loads((output / "metrics.json").read_text())
    assert [r["seed"] for r in metrics["per_seed"]] == [0, 1]
    tree = metrics["per_seed"][0]["kinds"]["process_tree"]
    assert set(tree["agreement"]) == ESTIMATES
    assert set(tree["agreement"]["representer"]) == set(REFERENCES)
    assert tree["agreement"]["influence@1"]["lgo_frozen_avg"]["k"] == 3
    assert set(tree["quality"]["suspect"]) == ESTIMATES | set(REFERENCES) | {"self_anomaly", "random"}
    # hidden = 8: Theta has (2 * 8 + 1) * 3 entries.
    assert tree["diagnostics"]["parameters"] == 51
    assert tree["diagnostics"]["shift"] == max(0.0, -tree["diagnostics"]["min_eigenvalue"])
    assert tree["cost"]["lgo_frozen_seconds"] > 0 and tree["cost"]["influence_seconds"] > 0
    assert set(tree["cost"]) == {
        "units", "influence_seconds", "influence_newton_seconds", "representer_seconds", "tracin_seconds",
        "lgo_frozen_seconds",
    }
    summary = metrics["summary"]["process_tree"]
    assert summary["agreement"]["representer"]["lgo_frozen_avg"]["spearman"]["n"] <= 2
    assert summary["diagnostics"]["stationarity_gap"]["n"] == 2 and "frozen_seed_to_seed" in summary
    assert metrics["note"] == "synthetic benchmark; no real data"


def test_solver_comparison_is_exact_for_direct_and_conjugate_gradient(output):
    metrics = json.loads((output / "metrics.json").read_text())
    solvers = metrics["per_seed"][0]["kinds"]["process_tree"]["solvers"]
    assert set(solvers) == {"direct", "cg", "lissa_5"}
    assert solvers["direct"]["relative_error"] == 0.0
    assert solvers["cg"]["relative_error"] < 1e-6
    # Five Neumann terms cannot resolve the small eigenvalues of the damped Hessian.
    assert solvers["lissa_5"]["relative_error"] > solvers["cg"]["relative_error"]


def test_run_writes_three_tables(output):
    agreement_rows = (output / "agreement.csv").read_text().splitlines()
    # 7 estimates x 2 references, and the seed-to-seed ceiling.
    assert len(agreement_rows) == 1 + 7 * 2 + 1
    quality_rows = (output / "quality.csv").read_text().splitlines()
    # 3 categories x (7 estimates + 2 references + self-anomaly + random).
    assert len(quality_rows) == 1 + 3 * 11
    assert len((output / "solvers.csv").read_text().splitlines()) == 1 + 3
    assert json.loads((output / "env.json").read_text())["experiment_script_sha256"]
