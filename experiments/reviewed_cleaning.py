"""Does asking an analyst about a few training trees make cleaning safe and more useful?

``experiments.combination_cleaning`` and ``experiments.blended_cleaning``
removed the eight training process trees that the detector itself finds most
unusual. About half of them were benign, and on windows without
contamination all of them are. Here the same number of trees is *inspected*
by a simulated analyst (:mod:`xpids.review`) and only the confirmed ones are
removed.

An order of inspection (``order`` of a ``[conditions.*]`` table) says what
the next tree is, given the confirmed ones:

* ``own``: the detector's own scores, whatever has been confirmed;
* ``refitted``: the same scores after refitting without the confirmed trees;
* ``masking``: the detector's own scores until the first confirmation, then
  the trees that make the confirmed ones look normal to token rarity
  (:mod:`xpids.attribution.masking`);
* ``interleaved``: alternately from ``masking`` and ``own``.

Its other keys are ``inspections``, the analyst's ``miss_rate`` and
``false_confirm_rate`` (both 0 by default), and ``settings``. A condition
without ``order`` is a removal without review, as in
``experiments.combination_cleaning``.

With ``review_only = true`` nothing is refitted for the held-out window and
only the reviews are measured, which is much cheaper.

Values are averaged over classifier seeds first; summaries and tests are over
benchmark seeds. All results are on the synthetic benchmark.

Run: ``python -m experiments.reviewed_cleaning --config configs/reviewed_cleaning.toml``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import tomllib
from enum import Enum
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

from experiments.blended_cleaning import break_even, templates_by_split, window_configs
from experiments.combination_cleaning import CleaningStudy, Ranking, Removal, UnitScores
from experiments.contamination_tolerance import select_condition
from experiments.event_explanations import json_ready
from experiments.root_processes import Rows, summarise_parts
from experiments.routed_detector import run_tests, write_table
from experiments.training_window_cleaning import held_out_window
from xpids.attribution import labels_from
from xpids.attribution.masking import masking_scores
from xpids.cleaning import CleaningPlan
from xpids.detectors import TokenRarityDetector
from xpids.results import RunRecorder
from xpids.review import ReviewLog, SimulatedAnalyst, interleaved, review
from xpids.stopping import removal_quality
from xpids.synth import generate_benchmark


class ReviewOrder(Enum):
    """Which tree is inspected next, given the confirmed ones."""

    OWN = "own"
    REFITTED = "refitted"
    MASKING = "masking"
    INTERLEAVED = "interleaved"


@dataclasses.dataclass(frozen=True)
class Review:
    """One way of spending an analyst's inspections, from a ``[conditions.*]`` table with ``order``."""

    name: str
    order: ReviewOrder
    inspections: int
    miss_rate: float = 0.0
    false_confirm_rate: float = 0.0
    settings: Optional[Tuple[str, ...]] = None

    @classmethod
    def from_table(cls, name: str, table: Mapping) -> "Review":
        """Parse a TOML table."""
        return cls(
            name,
            ReviewOrder(table["order"]),
            table["inspections"],
            table.get("miss_rate", 0.0),
            table.get("false_confirm_rate", 0.0),
            tuple(table["settings"]) if "settings" in table else None,
        )

    def applies_to(self, setting: str) -> bool:
        """Whether the review is carried out in ``setting``."""
        return self.settings is None or setting in self.settings


ReviewedCondition = Union[Review, Removal]


def parse_condition(name: str, table: Mapping) -> ReviewedCondition:
    """A review if the table names an ``order``, otherwise a removal without review."""
    return Review.from_table(name, table) if "order" in table else Removal.from_table(name, table)


class ReviewStudy(CleaningStudy):
    """A cleaning study whose removals can be reviewed first.

    Masking scores are kept by the set of confirmed trees, because reviews
    that differ in order or in the analyst often confirm the same ones.
    """

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self._masking: Dict[FrozenSet[str], UnitScores] = {}

    def masking(self, confirmed: FrozenSet[str]) -> UnitScores:
        """How much each other tree makes the ``confirmed`` ones look normal to token rarity."""
        if confirmed not in self._masking:
            observed = dict(zip(self.bench.train.node_order(), self.bench.observed_train_labels()))
            self._masking[confirmed] = masking_scores(
                TokenRarityDetector, self.bench.train, labels_from(observed), self.units, confirmed
            )
        return self._masking[confirmed]

    def next_scores(self, order: ReviewOrder, confirmed: FrozenSet[str]) -> UnitScores:
        """Scores that decide which tree is inspected next under ``order``."""
        own = self.self_scores(Ranking.OWN)
        if not confirmed:
            return own
        match order:
            case ReviewOrder.OWN:
                return own
            case ReviewOrder.REFITTED:
                return self.self_scores(Ranking.OWN, confirmed)
            case ReviewOrder.MASKING:
                return self.masking(confirmed)
            case ReviewOrder.INTERLEAVED:
                others = [u for u in self.units if u.unit_id not in confirmed]
                return interleaved(self.masking(confirmed), own, others)

    def review(self, condition: Review) -> ReviewLog:
        """Carry out one review with the analyst that ``condition`` describes."""
        analyst = SimulatedAnalyst(condition.miss_rate, condition.false_confirm_rate, self.seed)
        return review(
            self.units,
            lambda confirmed: self.next_scores(condition.order, confirmed),
            analyst.confirmed_units(self.units, self.contaminated),
            condition.inspections,
        )


def condition_rows(study: ReviewStudy, condition: ReviewedCondition, review_only: bool) -> Tuple[Rows, List[int]]:
    """Measures of one condition on one benchmark, and the contaminated trees found after each inspection."""
    rows: Rows = {}
    found: List[int] = []
    if isinstance(condition, Review):
        log = study.review(condition)
        rows["review"] = log.to_row(study.contaminated)
        found = log.found_after(study.contaminated)
        plan: CleaningPlan = log.plan(condition.name)
    else:
        plan = study.plan(condition)
    quality = removal_quality(set(plan.removed), study.contaminated).to_dict()
    rows["removal"] = {k: float(v) for k, v in quality.items()}
    if not review_only:
        rows = {**study.evaluate(plan)[f"{condition.name}/combination"], **rows}
    return rows, found


def run_seed(seed: int, setting: str, spec: Dict, conditions: Sequence[ReviewedCondition]) -> Dict:
    """Every condition that applies to ``setting`` on one benchmark."""
    config, held_out = window_configs(seed, setting, spec)
    study = ReviewStudy(generate_benchmark(config), held_out_window(config, held_out), spec)
    results = {
        c.name: condition_rows(study, c, spec.get("review_only", False))
        for c in conditions
        if c.applies_to(setting)
    }
    return {
        "seed": seed,
        "units": len(study.units),
        "contaminated_units": len(study.contaminated),
        "templates": templates_by_split(study),
        "conditions": {name: rows for name, (rows, _) in results.items()},
        "found_after": {name: found for name, (_, found) in results.items() if found},
    }


def run(config_path: Path) -> Path:
    """Run every setting and seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    conditions = [parse_condition(name, table) for name, table in spec["conditions"].items()]
    settings = {
        name: [run_seed(seed, name, spec, conditions) for seed in spec["seeds"]] for name in spec["settings"]
    }
    summary = {
        name: {c: summarise_parts([s["conditions"][c] for s in per_seed]) for c in per_seed[0]["conditions"]}
        for name, per_seed in settings.items()
    }
    metrics = {"per_seed": settings, "summary": summary, "note": "synthetic benchmark; no real data"}
    for family in ("primary", "harm", "secondary"):
        if family in spec:
            metrics[family] = run_tests(settings, spec[family])
    if "break_even" in spec:
        metrics["break_even"] = {name: break_even(settings, table) for name, table in spec["break_even"].items()}
    if "selection" in spec:
        metrics["selection"] = select_condition(summary, spec["selection"])
    script = Path(__file__).read_bytes()
    out = recorder.write(text, json_ready(metrics), {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/reviewed_cleaning.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
