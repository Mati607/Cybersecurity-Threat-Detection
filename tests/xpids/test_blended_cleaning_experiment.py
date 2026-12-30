"""Tests for the blended-cleaning experiment on a tiny benchmark."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.blended_cleaning import (  # noqa: E402
    BlendCondition,
    break_even,
    condition_rows,
    run,
    templates_by_split,
    window_configs,
)
from experiments.combination_cleaning import CleaningStudy, Ranking  # noqa: E402
from experiments.training_window_cleaning import held_out_window  # noqa: E402
from tests.xpids.test_combination_cleaning_experiment import BASE, SPEC  # noqa: E402
from xpids.blending import ThresholdReference  # noqa: E402
from xpids.synth import generate_benchmark  # noqa: E402

FIRST, LAST = ["webshell_exfil", "phishing_dropper"], ["privesc_tamper", "credential_harvest"]
SETTINGS = {
    "clean": {},
    "contaminated": {"contamination_rate": 0.1},
    "unseen": {"contamination_rate": 0.1, "templates": FIRST, "held_out": {"templates": LAST}},
}
STUDY_SPEC = {**SPEC, "base": BASE, "settings": SETTINGS}
CONFIG = """seeds = [0, 1]
classifier_seeds = [0]
output_root = "{root}"
slug = "t"
folds = 2
quantile = 0.9
held_out = {{ seed_offset = 1000, overrides = {{ test_sessions = 8 }} }}
[base]
train_sessions = 20
test_sessions = 10
test_attacks = 4
[settings.clean]
[settings.contaminated]
contamination_rate = 0.1
[detector]
embedding = {{ vector_size = 6, epochs = 1 }}
classifier = {{ hidden = 6, epochs = 5 }}
[conditions.none]
ranking = "own"
weight = 0.0
[conditions.half]
ranking = "own"
budget = 2
weight = 0.5
[conditions.planted]
ranking = "planted"
weight = 1.0
settings = ["contaminated"]
[primary.gain]
setting = "contaminated"
first = "half.quality.average_precision"
second = "none.quality.average_precision"
[harm.cost]
setting = "clean"
first = "half.quality.average_precision"
second = "none.quality.average_precision"
[break_even.half]
contaminated = "contaminated"
clean = "clean"
first = "half.quality.average_precision"
second = "none.quality.average_precision"
[selection]
settings = ["clean", "contaminated"]
field = "quality.average_precision"
candidates = ["none", "half"]
"""


def make_study(setting: str) -> CleaningStudy:
    config, held_out = window_configs(0, setting, STUDY_SPEC)
    return CleaningStudy(generate_benchmark(config), held_out_window(config, held_out), STUDY_SPEC)


@pytest.fixture(scope="module")
def study() -> CleaningStudy:
    return make_study("contaminated")


def condition(**table) -> BlendCondition:
    return BlendCondition.from_table("c", table)


def test_condition_tables_are_parsed():
    parsed = condition(ranking="own", budget=3, weight=0.5, threshold="kept")
    assert (parsed.removal.ranking, parsed.removal.budget, parsed.weight) == (Ranking.OWN, 3, 0.5)
    assert parsed.reference is ThresholdReference.KEPT
    assert condition(ranking="own", weight=0.0).reference is ThresholdReference.WINDOW


def test_weight_zero_gives_the_uncleaned_detector_whatever_was_removed(study):
    nothing = condition_rows(study, condition(ranking="own", weight=0.0))
    ignored = condition_rows(study, condition(ranking="own", budget=2, weight=0.0))
    for part in ("quality", "detection"):
        assert ignored[part] == pytest.approx(nothing[part], nan_ok=True)
    assert (nothing["removal"]["removed"], ignored["removal"]["removed"]) == (0.0, 2.0)


def test_weight_one_ranks_like_the_cleaning_experiment(study):
    blended = condition_rows(study, condition(ranking="own", budget=2, weight=1.0))
    plan = study.plan(condition(ranking="own", budget=2, weight=1.0).removal)
    cleaned = study.evaluate(plan)["c/combination"]
    assert blended["quality"] == pytest.approx(cleaned["quality"], nan_ok=True)
    assert blended["templates"] == pytest.approx(cleaned["templates"], nan_ok=True)


def test_a_setting_can_hold_out_templates_the_contamination_lacks():
    config, held_out = window_configs(0, "unseen", STUDY_SPEC)
    assert held_out == {"seed_offset": 1000, "overrides": {"test_sessions": 8, "templates": LAST}}
    assert SETTINGS["unseen"]["held_out"] == {"templates": LAST}
    found = templates_by_split(make_study("unseen"))
    assert set(found["training"]) <= set(FIRST)
    assert found["training"] and found["held_out"] == sorted(LAST)


def test_break_even_uses_the_change_in_both_settings():
    def seeds(first, second):
        return [{"conditions": {"a": {"q": {"v": x}}, "b": {"q": {"v": y}}}} for x, y in zip(first, second)]

    settings = {"dirty": seeds([0.8, 0.8], [0.5, 0.5]), "tidy": seeds([0.6, 0.6], [0.7, 0.7])}
    table = {"contaminated": "dirty", "clean": "tidy", "first": "a.q.v", "second": "b.q.v"}
    result = break_even(settings, table)
    assert result["prior"] == pytest.approx(0.25)
    assert result["first"] == "a.q.v"


def test_run_records_conditions_tests_and_break_even(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(root=tmp_path))
    metrics = json.loads((run(config) / "metrics.json").read_text())
    clean, dirty = (metrics["per_seed"][s][0] for s in ("clean", "contaminated"))
    assert set(clean["conditions"]) == {"none", "half"}
    assert set(dirty["conditions"]) == {"none", "half", "planted"}
    assert clean["templates"]["training"] == []
    assert dirty["conditions"]["planted"]["removal"]["f1"] == 1.0
    assert metrics["primary"]["gain"]["pairs"] == metrics["harm"]["cost"]["pairs"] == 2
    prior = metrics["break_even"]["half"]["prior"]
    assert prior is None or 0.0 <= prior <= 1.0
    assert metrics["selection"]["selected"] in {"none", "half"}
