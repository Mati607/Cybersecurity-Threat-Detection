"""Tests for the reviewed-cleaning experiment on a tiny benchmark."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.combination_cleaning import Ranking, Removal  # noqa: E402
from experiments.reviewed_cleaning import (  # noqa: E402
    Review,
    ReviewOrder,
    ReviewStudy,
    condition_rows,
    parse_condition,
    run,
)
from experiments.training_window_cleaning import held_out_window  # noqa: E402
from tests.xpids.test_combination_cleaning_experiment import BASE, SPEC  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402

CONFIG = """seeds = [0, 1]
classifier_seeds = [0]
output_root = "{root}"
slug = "t"
folds = 2
quantile = 0.9
{extra}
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
[conditions.cleaned]
ranking = "own"
budget = 2
[conditions.reviewed]
order = "masking"
inspections = 4
[selection]
settings = ["contaminated"]
field = "{field}"
candidates = {candidates}
"""


def make_study(rate: float) -> ReviewStudy:
    config = BenchmarkConfig(seed=0, contamination_rate=rate, **BASE)
    return ReviewStudy(generate_benchmark(config), held_out_window(config, SPEC["held_out"]), SPEC)


@pytest.fixture(scope="module")
def study() -> ReviewStudy:
    return make_study(0.1)


def everything(order: str, **table) -> Review:
    return Review.from_table("r", {"order": order, "inspections": 5, **table})


def test_tables_with_an_order_are_reviews_and_others_removals():
    parsed = parse_condition("r", {"order": "own", "inspections": 3, "miss_rate": 0.2, "settings": ["clean"]})
    assert parsed == Review("r", ReviewOrder.OWN, 3, 0.2, 0.0, ("clean",))
    assert parsed.applies_to("clean") and not parsed.applies_to("contaminated")
    assert parse_condition("c", {"ranking": "own", "budget": 2}) == Removal("c", Ranking.OWN, 2)


@pytest.mark.parametrize("order", [o.value for o in ReviewOrder])
def test_every_order_starts_with_the_most_unusual_tree_and_removes_only_attacks(study, order):
    log = study.review(everything(order))
    own = study.self_scores(Ranking.OWN)
    assert log.inspected[0] == max(own, key=own.__getitem__)
    assert len(set(log.inspected)) == 5
    assert set(log.confirmed) == set(log.inspected) & study.contaminated


def test_the_own_order_inspects_what_cleaning_without_review_removes(study):
    unreviewed = study.plan(Removal("c", Ranking.OWN, 5))
    assert study.review(everything("own")).inspected == unreviewed.removed


def test_masking_scores_leave_out_the_confirmed_trees(study):
    confirmed = frozenset(sorted(study.contaminated)[:1])
    scores = study.masking(confirmed)
    assert set(scores) == {u.unit_id for u in study.units} - confirmed
    assert study.next_scores(ReviewOrder.MASKING, confirmed) is scores


def test_a_perfect_analyst_leaves_a_clean_window_as_it_was():
    clean = make_study(0.0)
    reviewed, found = condition_rows(clean, everything("masking"), review_only=False)
    untouched, _ = condition_rows(clean, Removal("n", Ranking.OWN), review_only=False)
    assert reviewed["quality"] == pytest.approx(untouched["quality"], nan_ok=True)
    assert reviewed["detection"] == pytest.approx(untouched["detection"], nan_ok=True)
    assert reviewed["review"]["confirmed"] == 0.0 and found == [0] * 5


def test_an_analyst_who_confirms_everything_repeats_cleaning_without_review(study):
    gullible, _ = condition_rows(study, everything("own", false_confirm_rate=1.0), review_only=False)
    cleaned, _ = condition_rows(study, Removal("c", Ranking.OWN, 5), review_only=False)
    assert gullible["quality"] == pytest.approx(cleaned["quality"], nan_ok=True)
    assert gullible["removal"] == cleaned["removal"]


def test_run_records_reviews_and_held_out_quality(tmp_path):
    config = tmp_path / "c.toml"
    text = CONFIG.format(root=tmp_path, extra="", field="quality.average_precision", candidates='["none", "reviewed"]')
    config.write_text(text)
    metrics = json.loads((run(config) / "metrics.json").read_text())
    first = metrics["per_seed"]["contaminated"][0]
    assert set(first["conditions"]) == {"none", "cleaned", "reviewed"}
    assert set(first["found_after"]) == {"reviewed"}
    row = first["conditions"]["reviewed"]
    assert first["found_after"]["reviewed"][-1] == row["review"]["found"] == row["removal"]["removed"]
    assert metrics["selection"]["selected"] in {"none", "reviewed"}


def test_review_only_runs_skip_the_held_out_window(tmp_path):
    config = tmp_path / "c.toml"
    text = CONFIG.format(root=tmp_path, extra="review_only = true", field="removal.recall", candidates='["reviewed"]')
    config.write_text(text)
    metrics = json.loads((run(config) / "metrics.json").read_text())
    rows = metrics["per_seed"]["contaminated"][0]["conditions"]
    assert set(rows["reviewed"]) == {"review", "removal"}
    assert set(rows["none"]) == {"removal"}
