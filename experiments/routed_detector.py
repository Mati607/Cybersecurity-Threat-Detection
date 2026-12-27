"""Does scoring processes without a recorded parent by unusualness repair the detector?

``experiments.root_processes`` found that the FLASH-style detector ranks
processes without a recorded parent (*roots*) at chance, and that training
against the responsible shortcut does not help. This experiment changes the
question asked about them instead. Three component scores are fitted once per
benchmark and classifier seed:

* ``flash``: ``1 - P(process)`` from the node-type classifier;
* ``distance``: distance to the nearest training processes in the same node
  features (:class:`xpids.detectors.NeighbourDistanceDetector`);
* ``rarity``: token rarity among training processes.

A condition with a ``raw`` component ranks processes by that component alone.
A condition with ``root`` and ``forked`` component lists is a
:class:`xpids.detectors.RoutedDetector`: each stratum is scored by its own
components, on a common surprisal scale. Raw scores are thresholded at the
out-of-fold training quantile of the evaluation harness; routed scores at
``-log(1 - quantile)``, which needs no further fits.

Values are averaged over classifier seeds first; summaries and tests are over
benchmark seeds. All results are on the synthetic benchmark.

Run: ``python -m experiments.routed_detector --config configs/routed_detector.toml``
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import math
import tomllib
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from experiments.creation_event import difference, window_processes
from experiments.event_explanations import json_ready, mean_rows
from experiments.root_processes import DETECTION_FIELDS, Rows, ranking_rows, summarise_parts
from xpids.detectors import (
    CrossFitted,
    DetectorFactory,
    FlashConfig,
    FlashDetector,
    FrozenEmbeddingFlash,
    NeighbourDistanceDetector,
    RoutedDetector,
    Stratum,
    TailModel,
    TokenRarityDetector,
    process_strata,
)
from xpids.embeddings import SkipGramModel
from xpids.evaluation import evaluate_scores, upper_quantile
from xpids.paired import holm_adjusted
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split


@dataclasses.dataclass(frozen=True)
class Condition:
    """One way of scoring processes, from a ``[conditions.*]`` table: ``raw``, or ``root`` with ``forked``."""

    name: str
    raw: Optional[str] = None
    root: Tuple[str, ...] = ()
    forked: Tuple[str, ...] = ()
    tail: TailModel = TailModel.EXPONENTIAL

    @classmethod
    def from_table(cls, name: str, table: Mapping) -> "Condition":
        """Parse a TOML table, rejecting one that mixes or omits the two forms."""
        condition = cls(
            name, table.get("raw"), tuple(table.get("root", ())), tuple(table.get("forked", ())),
            TailModel(table.get("tail", TailModel.EXPONENTIAL.value)),
        )
        routed = bool(condition.root) and bool(condition.forked)
        if (condition.raw is None) != routed:
            raise ValueError(f"condition {name!r} needs either raw, or both root and forked")
        return condition

    def score(self, fitted: Mapping[str, CrossFitted], bench: Benchmark, quantile: float) -> Tuple[Dict, float]:
        """Test-node scores and the decision threshold."""
        if self.raw is not None:
            part = fitted[self.raw]
            threshold = upper_quantile(list(part.training_scores.values()), quantile)
            return part.detector.score_by_node(bench.test), threshold
        routes = {Stratum.ROOT: self.root, Stratum.FORKED: self.forked}
        detector = RoutedDetector({}, routes, self.tail).calibrate(fitted, bench.train)
        return detector.score_by_node(bench.test), -math.log(1.0 - quantile)


def component_factories(
    config: FlashConfig, embedding: SkipGramModel, classifier_seed: int, neighbours: int
) -> Dict[str, DetectorFactory]:
    """The three component detectors, sharing one fitted token embedding."""
    classifier = dataclasses.replace(config.classifier, seed=classifier_seed)
    flash = dataclasses.replace(config, classifier=classifier)
    return {
        "flash": lambda: FrozenEmbeddingFlash(flash, embedding),
        "distance": lambda: NeighbourDistanceDetector(embedding, neighbours),
        "rarity": TokenRarityDetector,
    }


def detection_row(bench: Benchmark, by_node: Dict[str, float], threshold: float) -> Rows:
    """Decisions at ``threshold``, per template, and the false-alarm rate of each stratum."""
    report = evaluate_scores("", bench, by_node, threshold)
    values = report.to_dict()
    row = {f: values[f] for f in DETECTION_FIELDS}
    malicious, strata = bench.truth.malicious_processes(Split.TEST), process_strata(bench.test)
    for stratum in Stratum:
        benign = [u for u in window_processes(bench) if u not in malicious and strata[u] is stratum]
        flagged = sum(by_node[u] > threshold for u in benign)
        row[f"false_alarm_rate_{stratum.value}"] = flagged / len(benign) if benign else math.nan
    return {"detection": row, "detected_templates": report.detected_by_template}


def run_seed(seed: int, overrides: Dict, spec: Dict, conditions: Sequence[Condition]) -> Dict:
    """Every condition on one benchmark, averaged over classifier seeds."""
    bench = generate_benchmark(BenchmarkConfig(seed=seed, **spec["base"], **overrides))
    labels, quantile = bench.observed_train_labels(), spec["quantile"]
    forked = {u for u, s in process_strata(bench.test).items() if s is Stratum.FORKED}
    config = FlashConfig.from_dict(spec["detector"])
    config = dataclasses.replace(config, embedding=dataclasses.replace(config.embedding, seed=seed))
    embedding = FlashDetector(config).embedding.fit(list(bench.train.node_tokens().values()))
    fitted: Dict[str, CrossFitted] = {}
    rows: Dict[str, List[Rows]] = {c.name: [] for c in conditions}
    for offset in spec["classifier_seeds"]:
        factories = component_factories(config, embedding, 1000 * offset + seed, spec["neighbours"])
        for name, factory in factories.items():
            if name == "flash" or name not in fitted:
                fitted[name] = CrossFitted.fit(factory, bench.train, labels, spec["folds"])
        for condition in conditions:
            by_node, threshold = condition.score(fitted, bench, quantile)
            row = ranking_rows(bench, by_node, forked)
            row.update(detection_row(bench, by_node, threshold))
            rows[condition.name].append(row)
    averaged = {name: {part: mean_rows([r[part] for r in group]) for part in group[0]} for name, group in rows.items()}
    return {"seed": seed, "conditions": averaged}


def value(seed_result: Dict, ref: str) -> float:
    """The per-seed value named ``"condition.part.field"``."""
    condition, part, name = ref.split(".")
    return seed_result["conditions"][condition][part][name]


def run_tests(settings: Dict[str, Sequence[Dict]], tests: Dict[str, Dict]) -> Dict[str, Dict]:
    """The declared paired comparisons ``first - second``, Holm-adjusted over the family."""
    results = {
        name: difference(
            settings[test["setting"]],
            lambda s, ref=test["first"]: value(s, ref),
            lambda s, ref=test["second"]: value(s, ref),
        )
        for name, test in tests.items()
    }
    adjusted = holm_adjusted({name: r["p_value"] for name, r in results.items()})
    return {name: {**tests[name], **r, "holm_p_value": adjusted[name]} for name, r in results.items()}


def select_condition(summary: Dict, rule: Dict) -> Dict:
    """The candidate with the highest mean of ``rule["field"]`` (``"part.field"``); the first one on ties."""
    part, name = rule["field"].split(".")
    means = {c: summary[rule["setting"]][c][part][name]["mean"] for c in rule["candidates"]}
    return {**rule, "means": means, "selected": max(means, key=means.__getitem__)}


def write_table(path: Path, summary: Dict) -> None:
    """One line per setting, condition and measure."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "condition", "part", "field", "mean", "std", "n"])
        for setting, conditions in summary.items():
            for condition, parts in conditions.items():
                for part, fields in parts.items():
                    for name, v in fields.items():
                        if v["n"]:
                            stats = [f"{v['mean']:.4f}", f"{v['std']:.4f}", v["n"]]
                            writer.writerow([setting, condition, part, name, *stats])


def run(config_path: Path) -> Path:
    """Run every setting and seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    conditions = [Condition.from_table(name, table) for name, table in spec["conditions"].items()]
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
    parser.add_argument("--config", type=Path, default=Path("configs/routed_detector.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
