"""Can the FLASH-style detector rank processes whose parent was not recorded?

``experiments.creation_event`` found that processes without a recorded parent
(*roots* of the window) are ranked at chance. In the notebooks' directed graph
every file and flow receives a message, so "receives nothing" identifies a
process and the classifier has no need to read a root's tokens. For two
output layers (the notebooks' and the convex one used by the cleaning
experiments) and any number of training conditions, this experiment records

* how often files and flows are classified as processes once their messages
  are withheld, which measures that shortcut directly;
* process ROC AUC overall, within forked and within root processes, average
  precision overall and within roots, and ROC AUC per attack template;
* for the conditions listed under ``calibrated``, detection at a threshold
  calibrated on the training window.

A token-rarity ranking, which uses no classifier, shows how much the tokens
alone reveal about each stratum. The conditions change the messages or the
training: symmetric messages, an artificial average parent for roots
(:class:`xpids.detectors.ImputedParentFlash`), and message dropout
(:mod:`xpids.sage`). Token embeddings are fitted once per benchmark seed on
the whole training window and shared by every condition and calibration fold.

Values are averaged over classifier seeds first; summaries and tests are over
benchmark seeds. All results are on the synthetic benchmark.

Run: ``python -m experiments.root_processes --config configs/root_processes.toml``
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import tomllib
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Set

from experiments.creation_event import difference, window_processes
from experiments.event_explanations import json_ready, mean_rows, summarise
from xpids.detectors import FlashConfig, FlashDetector, FrozenEmbeddingFlash, ImputedParentFlash, TokenRarityDetector
from xpids.embeddings import SkipGramModel
from xpids.evaluation import average_precision, calibrate_threshold, evaluate_scores, template_roc_auc
from xpids.explain import MessageShortcut, StratifiedAuc, forked_processes
from xpids.paired import holm_adjusted
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

Row = Dict[str, float]
Rows = Dict[str, Row]
DETECTION_FIELDS = ("process_precision", "process_recall", "false_alarm_rate", "chain_detection_rate")
RARITY = "token_rarity"


@dataclasses.dataclass(frozen=True)
class Condition:
    """One way of training and applying the detector, from a ``[conditions.*]`` table."""

    name: str
    imputed_parent: bool = False
    symmetric: bool = False
    message_dropout: float = 0.0

    def build(self, config: FlashConfig, output: Dict, seed: int, embedding: SkipGramModel) -> FlashDetector:
        """An unfitted detector with the ``output`` layer's settings and classifier seed ``seed``."""
        classifier = dataclasses.replace(
            config.classifier, **output, seed=seed, symmetric=self.symmetric, message_dropout=self.message_dropout
        )
        kind = ImputedParentFlash if self.imputed_parent else FrozenEmbeddingFlash
        return kind(dataclasses.replace(config, classifier=classifier), embedding, self.name)


def ranking_rows(bench: Benchmark, by_node: Dict[str, float], forked: Set[str]) -> Rows:
    """Threshold-free quality of one score per test node, by stratum and by attack template."""
    malicious = bench.truth.malicious_processes(Split.TEST)
    scores = {u: by_node[u] for u in window_processes(bench)}
    quality = StratifiedAuc.of(scores, malicious, forked).to_dict()

    def precision(members: Sequence[str]) -> float:
        return average_precision([scores[u] for u in members], [int(u in malicious) for u in members])

    quality["average_precision"] = precision(list(scores))
    quality["average_precision_root"] = precision([u for u in scores if u not in forked])
    return {"quality": quality, "templates": template_roc_auc(bench, by_node)}


def detection_row(factory: Callable[[], FlashDetector], bench: Benchmark, by_node: Dict[str, float],
                  calibration: Dict) -> Rows:
    """Detection at the calibrated threshold, overall and per template."""
    threshold = calibrate_threshold(factory, bench, calibration["folds"], calibration["quantile"])
    report = evaluate_scores("", bench, by_node, threshold)
    values = report.to_dict()
    return {"detection": {f: values[f] for f in DETECTION_FIELDS}, "detected_templates": report.detected_by_template}


def run_seed(seed: int, spec: Dict, conditions: Sequence[Condition]) -> Dict:
    """Every output layer, condition and classifier seed on one benchmark, averaged over classifier seeds."""
    bench = generate_benchmark(BenchmarkConfig(seed=seed, **spec["base"]))
    labels, forked = bench.observed_train_labels(), forked_processes(bench.test)
    config = FlashConfig.from_dict(spec["detector"])
    config = dataclasses.replace(config, embedding=dataclasses.replace(config.embedding, seed=seed))
    embedding = FlashDetector(config).embedding.fit(list(bench.train.node_tokens().values()))
    calibration, result = spec["calibration"], {}
    for output, overrides in spec["outputs"].items():
        for condition in conditions:
            rows: List[Rows] = []
            for offset in spec["classifier_seeds"]:
                factory = partial(condition.build, config, overrides, 1000 * offset + seed, embedding)
                detector = factory().fit(bench.train, labels)
                by_node = detector.score_by_node(bench.test)
                row = ranking_rows(bench, by_node, forked)
                row["shortcut"] = MessageShortcut.of(detector, bench.test).to_dict()
                if condition.name in calibration["conditions"]:
                    row.update(detection_row(factory, bench, by_node, calibration))
                rows.append(row)
            result.setdefault(output, {})[condition.name] = {p: mean_rows([r[p] for r in rows]) for p in rows[0]}
    rarity = TokenRarityDetector().fit(bench.train, labels).score_by_node(bench.test)
    return {"seed": seed, "outputs": result, RARITY: ranking_rows(bench, rarity, forked)}


def summarise_parts(rows: Sequence[Rows]) -> Dict[str, Dict]:
    """Mean and spread over seeds of every field of every part."""
    return {part: summarise([r[part] for r in rows]) for part in rows[0]}


def summarise_run(per_seed: Sequence[Dict]) -> Dict:
    """:func:`summarise_parts` for every output layer and condition, and for token rarity."""
    outputs = per_seed[0]["outputs"]
    return {
        "outputs": {
            o: {c: summarise_parts([s["outputs"][o][c] for s in per_seed]) for c in conditions}
            for o, conditions in outputs.items()
        },
        RARITY: summarise_parts([s[RARITY] for s in per_seed]),
    }


def value(seed_result: Dict, output: str, ref: str) -> float:
    """The per-seed value named ``"condition.part.field"`` for one output layer."""
    condition, part, name = ref.split(".")
    source = seed_result if condition == RARITY else seed_result["outputs"][output]
    return source[condition][part][name]


def run_tests(per_seed: Sequence[Dict], tests: Dict[str, Dict]) -> Dict[str, Dict]:
    """The declared paired comparisons, each ``first - second``, with Holm-adjusted p-values over the family."""
    results = {
        name: difference(
            per_seed,
            lambda s, t=test: value(s, t["output"], t["first"]),
            lambda s, t=test: value(s, t["output"], t["second"]),
        )
        for name, test in tests.items()
    }
    adjusted = holm_adjusted({name: r["p_value"] for name, r in results.items()})
    return {name: {**tests[name], **r, "holm_p_value": adjusted[name]} for name, r in results.items()}


def against_reference(per_seed: Sequence[Dict], reference: str) -> Dict[str, Dict[str, Dict[str, Dict]]]:
    """Uncorrected comparisons of every other condition's ranking quality with ``reference``."""
    fields = ("overall", "within_forked", "within_root", "average_precision", "average_precision_root")
    return {
        output: {
            c: {
                f: difference(
                    per_seed,
                    lambda s, o=output, c=c, f=f: value(s, o, f"{c}.quality.{f}"),
                    lambda s, o=output, f=f: value(s, o, f"{reference}.quality.{f}"),
                )
                for f in fields
            }
            for c in conditions if c != reference
        }
        for output, conditions in per_seed[0]["outputs"].items()
    }


def select_condition(summary: Dict, rule: Dict) -> Dict:
    """The candidate with the highest mean of ``rule["field"]`` (``"part.field"``) for ``rule["output"]``."""
    part, name = rule["field"].split(".")
    means = {c: summary["outputs"][rule["output"]][c][part][name]["mean"] for c in rule["candidates"]}
    return {**rule, "means": means, "selected": max(means, key=means.__getitem__)}


def write_table(path: Path, summary: Dict) -> None:
    """One line per output layer, condition and measure."""
    rows = [(o, c, parts) for o, conditions in summary["outputs"].items() for c, parts in conditions.items()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["output", "condition", "part", "field", "mean", "std", "n"])
        for output, condition, parts in [*rows, ("", RARITY, summary[RARITY])]:
            for part, fields in parts.items():
                for name, v in fields.items():
                    if v["n"]:
                        writer.writerow([output, condition, part, name, f"{v['mean']:.4f}", f"{v['std']:.4f}", v["n"]])


def run(config_path: Path) -> Path:
    """Run every seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    conditions = [Condition(name, **table) for name, table in spec["conditions"].items()]
    per_seed = [run_seed(seed, spec, conditions) for seed in spec["seeds"]]
    summary = summarise_run(per_seed)
    metrics = {
        "per_seed": per_seed,
        "summary": summary,
        "secondary_against_reference": against_reference(per_seed, spec["reference"]),
        "note": "synthetic benchmark; no real data",
    }
    if "primary" in spec:
        metrics["primary"] = run_tests(per_seed, spec["primary"])
    if "secondary" in spec:
        metrics["secondary"] = run_tests(per_seed, spec["secondary"])
    if "selection" in spec:
        metrics["selection"] = select_condition(summary, spec["selection"])
    script = Path(__file__).read_bytes()
    out = recorder.write(text, json_ready(metrics), {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/root_processes.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
