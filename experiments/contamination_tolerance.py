"""Why does a calibrated combination fail on contaminated training windows, and does a robust scale repair it?

``experiments.routed_detector`` combined token rarity with the FLASH-style
classifier on a surprisal scale. The combination was better than either part
on clean training windows and worse than token rarity alone once the window
held attack activity. Attack processes in the training window can do harm in
two places: the detectors are fitted on them, and their scores enter the
scale. This experiment separates the two and tests label-free remedies for
the second.

Conditions are those of ``experiments.routed_detector`` with three more keys:

* ``rule``: which training scores a scale keeps
  (:class:`xpids.detectors.ReferenceRule`);
* ``scope``: whether each stratum has its own scale or all training processes
  share one (:class:`xpids.detectors.ScaleScope`);
* ``knowledge``: what the condition is told about the planted contamination.
  ``scale`` leaves it out of the scales only, ``window`` also refits the token
  embedding and every detector without it. Both use the ground truth, so they
  are references and not methods.

For calibrated conditions the ``reference`` part of the results says what the
scales rest on (:class:`xpids.detectors.ReferenceComposition`).

Values are averaged over classifier seeds first; summaries and tests are over
benchmark seeds. All results are on the synthetic benchmark.

Run: ``python -m experiments.contamination_tolerance --config configs/contamination_tolerance.toml``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import tomllib
from enum import Enum
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

from experiments.event_explanations import json_ready, mean_rows
from experiments.root_processes import Row, Rows, ranking_rows, summarise_parts
from experiments.routed_detector import Condition, component_factories, detection_row, run_tests, write_table
from xpids.detectors import (
    KEEP_ALL,
    CrossFitted,
    FlashConfig,
    FlashDetector,
    ReferenceRule,
    RoutedDetector,
    ScaleScope,
    Stratum,
    process_strata,
    reference_composition,
)
from xpids.evaluation import upper_quantile
from xpids.graph import ProvenanceGraph
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark


class Knowledge(Enum):
    """What a condition is told about the planted contamination."""

    NONE = "none"
    SCALE = "scale"
    WINDOW = "window"


@dataclasses.dataclass(frozen=True)
class TolerantCondition(Condition):
    """A :class:`Condition` with a reference rule, a scale scope and knowledge of the contamination."""

    rule: ReferenceRule = KEEP_ALL
    scope: ScaleScope = ScaleScope.STRATUM
    knowledge: Knowledge = Knowledge.NONE

    @classmethod
    def from_table(cls, name: str, table: Mapping) -> "TolerantCondition":
        """Parse a TOML table; a raw condition has no scale and so takes neither rule nor scope."""
        plain = Condition.from_table(name, table)
        condition = cls(
            **{f.name: getattr(plain, f.name) for f in dataclasses.fields(Condition)},
            rule=ReferenceRule.from_table(table["rule"]) if "rule" in table else KEEP_ALL,
            scope=ScaleScope(table.get("scope", ScaleScope.STRATUM.value)),
            knowledge=Knowledge(table.get("knowledge", Knowledge.NONE.value)),
        )
        if condition.raw is not None and ({"rule", "scope"} & set(table) or condition.knowledge is Knowledge.SCALE):
            raise ValueError(f"raw condition {name!r} has no scale to change")
        return condition

    def calibrated(self, window: "FittedWindow") -> RoutedDetector:
        """The detector of a routed condition on one fitted window."""
        routes = {Stratum.ROOT: self.root, Stratum.FORKED: self.forked}
        detector = RoutedDetector({}, routes, self.tail, rule=self.rule, scope=self.scope)
        excluded = window.contaminated if self.knowledge is Knowledge.SCALE else frozenset()
        return detector.calibrate(window.fitted, window.bench.train, excluded)

    def score_graph(self, window: "FittedWindow", graph: ProvenanceGraph, quantile: float) -> Tuple[Dict, float]:
        """Scores of ``graph``'s nodes after training on ``window``, and the decision threshold."""
        if self.raw is not None:
            part = window.fitted[self.raw]
            return part.detector.score_by_node(graph), upper_quantile(list(part.training_scores.values()), quantile)
        return self.calibrated(window).score_by_node(graph), -math.log(1.0 - quantile)


@dataclasses.dataclass(frozen=True)
class FittedWindow:
    """A benchmark whose training window every component has been cross-fitted on."""

    bench: Benchmark
    fitted: Dict[str, CrossFitted]

    @property
    def contaminated(self) -> frozenset:
        """Planted attack processes of the original training window."""
        return frozenset(self.bench.truth.contaminated_train_processes())


def purged(bench: Benchmark) -> Benchmark:
    """``bench`` without the events that planted attack processes performed in its training window."""
    return dataclasses.replace(bench, train=bench.train.without_actors(bench.truth.contaminated_train_processes()))


def fit_windows(bench: Benchmark, seed: int, spec: Dict) -> List[FittedWindow]:
    """The components fitted on ``bench``, once per classifier seed; token rarity has no seed and is fitted once."""
    labels = bench.observed_train_labels()
    config = FlashConfig.from_dict(spec["detector"])
    config = dataclasses.replace(config, embedding=dataclasses.replace(config.embedding, seed=seed))
    embedding = FlashDetector(config).embedding.fit(list(bench.train.node_tokens().values()))
    windows: List[FittedWindow] = []
    for offset in spec["classifier_seeds"]:
        factories = component_factories(config, embedding, 1000 * offset + seed, neighbours=1)
        flash = CrossFitted.fit(factories["flash"], bench.train, labels, spec["folds"])
        rarity = (
            windows[0].fitted["rarity"]
            if windows
            else CrossFitted.fit(factories["rarity"], bench.train, labels, spec["folds"])
        )
        windows.append(FittedWindow(bench, {"flash": flash, "rarity": rarity}))
    return windows


def reference_row(detector: RoutedDetector, window: FittedWindow, threshold: float) -> Row:
    """Make-up of each stratum's reference, as ``<measure>_<stratum>``; NaN for a flagging score that is not finite."""
    parts = reference_composition(detector, window.bench.train, window.contaminated, threshold)
    values = {f"{k}_{stratum.value}": float(v) for stratum, part in parts.items() for k, v in part.to_dict().items()}
    return {k: v if math.isfinite(v) else math.nan for k, v in values.items()}


def condition_rows(condition: TolerantCondition, window: FittedWindow, quantile: float) -> Rows:
    """Ranking, detection and, for calibrated conditions, reference measures of one condition."""
    bench, reference = window.bench, {}
    by_node, threshold = condition.score_graph(window, bench.test, quantile)
    if condition.raw is None:
        reference = {"reference": reference_row(condition.calibrated(window), window, threshold)}
    forked = {u for u, s in process_strata(bench.test).items() if s is Stratum.FORKED}
    return {**ranking_rows(bench, by_node, forked), **detection_row(bench, by_node, threshold), **reference}


def run_seed(seed: int, overrides: Dict, spec: Dict, conditions: Sequence[TolerantCondition]) -> Dict:
    """Every condition on one benchmark, averaged over classifier seeds."""
    bench = generate_benchmark(BenchmarkConfig(seed=seed, **{**spec["base"], **overrides}))
    given = fit_windows(bench, seed, spec)
    without = given
    if bench.truth.contaminated_train_processes() and any(c.knowledge is Knowledge.WINDOW for c in conditions):
        without = fit_windows(purged(bench), seed, spec)
    averaged = {}
    for condition in conditions:
        windows = without if condition.knowledge is Knowledge.WINDOW else given
        rows = [condition_rows(condition, w, spec["quantile"]) for w in windows]
        averaged[condition.name] = {part: mean_rows([r[part] for r in rows]) for part in rows[0]}
    return {"seed": seed, "conditions": averaged}


def select_condition(summary: Dict, rule: Dict) -> Dict:
    """The candidate with the highest mean of ``rule["field"]``, averaged over ``rule["settings"]``; first on ties."""
    part, name = rule["field"].split(".")
    by_setting: Dict[str, Tuple[float, ...]] = {
        c: tuple(summary[s][c][part][name]["mean"] for s in rule["settings"]) for c in rule["candidates"]
    }
    means = {c: math.fsum(values) / len(values) for c, values in by_setting.items()}
    return {**rule, "means": means, "selected": max(means, key=means.__getitem__)}


def run(config_path: Path) -> Path:
    """Run every setting and seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    conditions = [TolerantCondition.from_table(name, table) for name, table in spec["conditions"].items()]
    settings = {
        name: [run_seed(seed, overrides, spec, conditions) for seed in spec["seeds"]]
        for name, overrides in spec["settings"].items()
    }
    summary = {
        name: {c.name: summarise_parts([s["conditions"][c.name] for s in per_seed]) for c in conditions}
        for name, per_seed in settings.items()
    }
    metrics = {"per_seed": settings, "summary": summary, "note": "synthetic benchmark; no real data"}
    for family in ("primary", "secondary"):
        if family in spec:
            metrics[family] = run_tests(settings, spec[family])
    if "selection" in spec:
        metrics["selection"] = select_condition(summary, spec["selection"])
    script = Path(__file__).read_bytes()
    out = recorder.write(text, json_ready(metrics), {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/contamination_tolerance.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
