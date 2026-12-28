"""Tests for the contamination-tolerance experiment on hand-made values and a tiny configuration."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.contamination_tolerance import (  # noqa: E402
    FittedWindow,
    Knowledge,
    TolerantCondition,
    condition_rows,
    fit_windows,
    purged,
    run,
    run_seed,
    select_condition,
)
from experiments.routed_detector import Condition  # noqa: E402
from xpids.detectors import KEEP_ALL, ReferenceKind, ScaleScope, Stratum  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402

SUM = {"root": ["rarity", "flash"], "forked": ["rarity", "flash"]}
SPEC = {
    "classifier_seeds": [0, 1],
    "folds": 2,
    "quantile": 0.9,
    "base": {"train_sessions": 30, "test_sessions": 12, "test_attacks": 4},
    "detector": {"embedding": {"vector_size": 8, "epochs": 1}, "classifier": {"hidden": 8, "epochs": 5}},
}
CONFIG = """seeds = [0, 1]
classifier_seeds = [0]
output_root = "{root}"
slug = "t"
folds = 2
quantile = 0.9
[base]
train_sessions = 30
test_sessions = 12
test_attacks = 4
[settings.clean]
[settings.contaminated]
contamination_rate = 0.1
[detector]
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 5 }}
[conditions.rarity]
raw = "rarity"
[conditions.robust]
root = ["rarity"]
forked = ["rarity", "flash"]
rule = {{ kind = "outlier", amount = 2.0 }}
[conditions.shared]
root = ["rarity"]
forked = ["rarity"]
scope = "window"
[conditions.purged]
root = ["rarity"]
forked = ["rarity", "flash"]
knowledge = "window"
[primary.gain]
setting = "contaminated"
first = "robust.quality.average_precision"
second = "rarity.quality.average_precision"
[selection]
settings = ["clean", "contaminated"]
field = "quality.average_precision"
candidates = ["robust", "shared"]
"""


@pytest.fixture(scope="module")
def dirty():
    return generate_benchmark(BenchmarkConfig(seed=0, contamination_rate=0.1, **SPEC["base"]))


@pytest.fixture(scope="module")
def window(dirty) -> FittedWindow:
    return fit_windows(dirty, 0, SPEC)[0]


def test_condition_tables_carry_rule_scope_and_knowledge():
    plain = TolerantCondition.from_table("a", SUM)
    assert (plain.rule, plain.scope, plain.knowledge) == (KEEP_ALL, ScaleScope.STRATUM, Knowledge.NONE)
    full = TolerantCondition.from_table(
        "b", {**SUM, "rule": {"kind": "trim", "amount": 0.1}, "scope": "window", "knowledge": "scale"}
    )
    assert (full.rule.kind, full.scope, full.knowledge) == (ReferenceKind.TRIM, ScaleScope.WINDOW, Knowledge.SCALE)
    assert TolerantCondition.from_table("c", {"raw": "rarity", "knowledge": "window"}).knowledge is Knowledge.WINDOW


@pytest.mark.parametrize("extra", [{"scope": "window"}, {"rule": {"kind": "all"}}, {"knowledge": "scale"}])
def test_raw_conditions_have_no_scale_to_change(extra):
    with pytest.raises(ValueError, match="no scale"):
        TolerantCondition.from_table("a", {"raw": "rarity", **extra})


def test_purging_removes_attack_actions_and_nothing_else(dirty):
    contaminated = dirty.truth.contaminated_train_processes()
    assert contaminated
    clean = purged(dirty)
    assert {e.actor_id for e in dirty.train.events} - {e.actor_id for e in clean.train.events} == contaminated
    assert len(clean.observed_train_labels()) == len(clean.train.node_order())
    assert clean.test is dirty.test


def test_token_rarity_is_fitted_once_for_all_classifier_seeds(dirty):
    first, second = fit_windows(dirty, 0, SPEC)
    assert first.fitted["rarity"] is second.fitted["rarity"]
    assert first.fitted["flash"].training_scores != second.fitted["flash"].training_scores


def test_without_extras_a_condition_scores_as_in_the_routed_experiment(window):
    tolerant, plain = (kind.from_table("sum", SUM) for kind in (TolerantCondition, Condition))
    expected, _ = plain.score(window.fitted, window.bench, 0.9)
    assert tolerant.calibrated(window).score_by_node(window.bench.test) == expected


def test_knowledge_of_the_scale_drops_exactly_the_contamination(window):
    condition = TolerantCondition.from_table("o", {**SUM, "knowledge": "scale"})
    references = condition.calibrated(window).references
    kept = set(references[Stratum.ROOT]) | set(references[Stratum.FORKED])
    everyone = {u for u in window.bench.train.node_order() if window.bench.train.nodes[u].is_process()}
    assert everyone - kept == window.contaminated
    row = condition_rows(condition, window, 0.9)["reference"]
    assert row["remaining_share_forked"] == row["remaining_share_root"] == 0.0
    assert row["dropped_benign_forked"] == 0.0


def test_a_clean_window_is_its_own_purged_window():
    conditions = [
        TolerantCondition.from_table(k, {**SUM, "knowledge": k}) for k in ("none", "scale", "window")
    ]
    rows = run_seed(3, {}, SPEC, conditions)["conditions"]
    for part in ("quality", "detection"):
        assert rows["none"][part] == pytest.approx(rows["window"][part], nan_ok=True)
        assert rows["none"][part] == pytest.approx(rows["scale"][part], nan_ok=True)


def test_selection_averages_over_settings():
    def means(clean: float, dirty: float) -> dict:
        return {"clean": {"q": {"v": {"mean": clean}}}, "dirty": {"q": {"v": {"mean": dirty}}}}

    table = {"steady": means(0.7, 0.6), "brittle": means(0.8, 0.4), "tie": means(0.6, 0.7)}
    summary = {s: {c: table[c][s] for c in table} for s in ("clean", "dirty")}
    rule = {"settings": ["clean", "dirty"], "field": "q.v", "candidates": ["brittle", "steady", "tie"]}
    chosen = select_condition(summary, rule)
    assert chosen["means"] == pytest.approx({"brittle": 0.6, "steady": 0.65, "tie": 0.65})
    assert chosen["selected"] == "steady"
    assert select_condition(summary, {**rule, "settings": ["clean"]})["selected"] == "brittle"


def test_run_records_every_setting_and_condition(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(root=tmp_path))
    out = run(config)
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["summary"]) == {"clean", "contaminated"}
    dirty = metrics["per_seed"]["contaminated"][0]["conditions"]
    assert set(dirty) == {"rarity", "robust", "shared", "purged"}
    assert "reference" not in dirty["rarity"]
    # One component on one scale ranks processes as its raw scores do, up to ties below the tail.
    assert dirty["shared"]["quality"]["overall"] == pytest.approx(dirty["rarity"]["quality"]["overall"], abs=0.1)
    assert metrics["primary"]["gain"]["pairs"] == 2
    assert metrics["selection"]["selected"] in {"robust", "shared"}
    assert (out / "summary.csv").read_text().startswith("setting,condition,part,field")
