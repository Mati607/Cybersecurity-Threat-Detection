"""Tests for the combination-cleaning experiment on a tiny benchmark."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
np = pytest.importorskip("numpy")

from experiments.combination_cleaning import (  # noqa: E402
    ATTRIBUTION_RANKINGS,
    COMBINATION,
    CleaningStudy,
    Ranking,
    Removal,
    classifier_attribution,
    held_out_rows,
    process_scores,
    run,
)
from experiments.contamination_tolerance import condition_rows  # noqa: E402
from experiments.training_window_cleaning import held_out_window  # noqa: E402
from xpids.attribution import Curvature, whole_classifier_influence  # noqa: E402
from xpids.attribution.tracin import GraphInputs  # noqa: E402
from xpids.attribution.whole_classifier import curvature_system  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402
from xpids.truth import Split  # noqa: E402

BASE = {"train_sessions": 20, "test_sessions": 10, "test_attacks": 4}
SPEC = {
    "classifier_seeds": [0],
    "folds": 2,
    "quantile": 0.9,
    "gauss_newton_damping": 0.01,
    "held_out": {"seed_offset": 1000, "overrides": {"test_sessions": 8}},
    "detector": {"embedding": {"vector_size": 6, "epochs": 1}, "classifier": {"hidden": 6, "epochs": 5}},
}
CONFIG = """seeds = [0, 1]
classifier_seeds = [0]
output_root = "{root}"
slug = "t"
folds = 2
quantile = 0.9
gauss_newton_damping = 1e-2
compare_rankings = true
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
[removals.none]
ranking = "own"
[removals.own]
ranking = "own"
budget = 2
[removals.traced]
ranking = "attribution"
budget = 2
settings = ["contaminated"]
[removals.planted]
ranking = "planted"
settings = ["contaminated"]
[primary.gain]
setting = "contaminated"
first = "own/combination.quality.average_precision"
second = "none/combination.quality.average_precision"
[selection]
settings = ["clean", "contaminated"]
field = "quality.average_precision"
candidates = ["none/combination", "own/combination"]
"""


@pytest.fixture(scope="module")
def study() -> CleaningStudy:
    config = BenchmarkConfig(seed=0, contamination_rate=0.1, **BASE)
    return CleaningStudy(generate_benchmark(config), held_out_window(config, SPEC["held_out"]), SPEC)


def test_removal_tables_are_parsed_and_limited_to_settings():
    everywhere = Removal.from_table("a", {"ranking": "own", "budget": 4, "per_round": 2})
    assert (everywhere.ranking, everywhere.budget, everywhere.per_round) == (Ranking.OWN, 4, 2)
    assert everywhere.applies_to("clean")
    limited = Removal.from_table("b", {"ranking": "planted", "settings": ["contaminated"]})
    assert limited.applies_to("contaminated") and not limited.applies_to("clean")


@pytest.mark.parametrize("ranking", ["attribution", "random", "planted"])
def test_only_own_scores_are_recomputed_in_rounds(ranking):
    with pytest.raises(ValueError, match="rounds"):
        Removal.from_table("a", {"ranking": ranking, "budget": 4, "per_round": 2})


def test_planted_removal_takes_every_contaminated_tree_and_nothing_else(study):
    plan = study.plan(Removal("p", Ranking.PLANTED))
    assert set(plan.removed) == study.contaminated != set()
    row = study.evaluate(plan)["p/combination"]["removal"]
    assert (row["f1"], row["clean"]) == (1.0, 0.0)
    left = study.windows(frozenset(plan.removed))[0].bench
    assert not left.truth.contaminated_train_processes() & {e.actor_id for e in left.train.events}


def test_an_empty_removal_scores_the_uncleaned_window(study):
    plan = study.plan(Removal("n", Ranking.OWN))
    assert plan.removed == ()
    expected = held_out_rows(COMBINATION, study.windows()[0], study.held_out, 0.9)
    assert study.evaluate(plan)["n/combination"]["quality"] == pytest.approx(expected["quality"], nan_ok=True)


def test_scoring_a_windows_own_test_graph_matches_the_tolerance_experiment(study):
    window = study.windows()[0]
    expected = condition_rows(COMBINATION, window, 0.9)
    actual = held_out_rows(COMBINATION, window, study.bench, 0.9)
    for part in ("quality", "detection"):
        assert actual[part] == pytest.approx(expected[part], nan_ok=True)


def test_own_scores_take_each_trees_most_surprising_process(study):
    scores = process_scores(Ranking.OWN, study.windows()[0])
    trees = study.self_scores(Ranking.OWN)
    for unit in study.units:
        assert trees[unit.unit_id] == max(scores[p] for p in unit.processes)


def test_removing_in_rounds_rescores_without_the_first_round(study):
    first = study.plan(Removal("one", Ranking.OWN, budget=1)).removed
    both = study.plan(Removal("two", Ranking.OWN, budget=2, per_round=1)).removed
    assert both[0] == first[0]
    rest = study.self_scores(Ranking.OWN, frozenset(first))
    assert first[0] not in rest
    assert rest[both[1]] == max(rest.values())


def test_attribution_rankings_cover_every_tree(study):
    ids = {u.unit_id for u in study.units}
    assert set(study.attributions) == set(ATTRIBUTION_RANKINGS)
    assert all(set(scores) == ids for scores in study.attributions.values())


def test_influence_without_the_hessian_matches_the_full_system(study):
    window = study.windows()[0]
    detector, bench = window.fitted["flash"].detector, window.bench
    observed, targets = bench.observed_train_labels(), sorted(bench.truth.malicious_processes(Split.TEST))
    system = curvature_system(detector.classifier, GraphInputs.of(detector, bench.train, observed))
    explained = (bench.train, observed, bench.test, targets, study.units)
    full = whole_classifier_influence(detector, *explained, system, [0.01])
    assert set(full) == {(c, 0.01) for c in Curvature}
    alone = classifier_attribution(window, targets, study.units, 0.01)
    assert np.array_equal(alone.deltas, full[(Curvature.GAUSS_NEWTON, 0.01)].deltas)


def test_run_records_conditions_rankings_and_tests(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(root=tmp_path))
    out = run(config)
    metrics = json.loads((out / "metrics.json").read_text())
    clean, dirty = (metrics["per_seed"][s][0] for s in ("clean", "contaminated"))
    assert set(clean["conditions"]) == {f"{r}/{d}" for r in ("none", "own") for d in ("combination", "rarity")}
    assert set(dirty["removed"]) == {"none", "own", "traced", "planted"}
    assert "rankings" not in clean
    assert set(dirty["rankings"]) == {r.value for r in Ranking} - {"random", "planted"}
    assert clean["conditions"]["none/combination"]["removal"]["f1"] == 1.0
    assert clean["conditions"]["own/combination"]["removal"]["f1"] == 0.0
    assert metrics["primary"]["gain"]["pairs"] == 2
    assert metrics["selection"]["selected"] in {"none/combination", "own/combination"}
    assert "ranking:own" in metrics["summary"]["contaminated"]
