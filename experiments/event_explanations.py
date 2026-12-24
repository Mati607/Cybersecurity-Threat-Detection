"""Which events explain a FLASH-style detection, and are they the attack's?

For every malicious test process, each method scores the events that can
influence the process's classification. Plausibility is measured against the
planted attack steps, fidelity by truly removing or keeping the top events and
rescoring, and stability by the overlap of the top events between classifiers
trained with different seeds on the same embedding. ``planted_steps`` is not
a method: it scores the true attack steps 1 and all other events 0, so its
fidelity says how much the detector relies on them.

The experiment also records how many of a process's attack steps an
edge-masking explainer can represent in the notebooks' directed graph and in
the symmetric variant, and the precision and recall of the notebooks' rule
that an edge is explained when its mask is above zero.

Values are averaged over a seed's targets, then over its classifier seeds;
summaries and tests are over benchmark seeds. All results are on the synthetic
benchmark.

Run: ``python -m experiments.event_explanations --config configs/event_explanations.toml``
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import math
import time
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Iterable, List, Sequence, Set

import numpy as np

from xpids.detectors import FlashConfig, FlashDetector, FrozenEmbeddingFlash, TokenRarityDetector
from xpids.explain import (
    EventScope,
    GnnExplanation,
    LocalEventModel,
    MaskConfig,
    MessageCoverage,
    StepRecovery,
    event_mask_scores,
    fidelity,
    gnn_explainer,
    gradient_scores,
    integrated_gradient_scores,
    mean_pairwise_jaccard,
    occlusion_scores,
    random_scores,
    rarity_scores,
    set_precision_recall,
    shapley_scores,
    top_events,
)
from xpids.paired import holm_adjusted, paired_comparison
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

METHODS = (
    "random", "token_rarity", "gnn_explainer", "event_mask", "gradient", "integrated_gradients", "occlusion",
    "shapley",
)
ORACLE = "planted_steps"
SAMPLED = "random"
Row = Dict[str, float]


@dataclass(frozen=True)
class ExplanationSettings:
    """The ``[explanations]`` table."""

    sizes: Sequence[int]
    overlap_size: int
    shapley_orders: int
    integration_steps: int
    random_draws: int
    masks: MaskConfig

    @classmethod
    def parse(cls, table: Dict) -> "ExplanationSettings":
        """Read the table, with ``masks`` as a :class:`MaskConfig`."""
        return cls(**{**table, "masks": MaskConfig(**table["masks"])})


def nan_mean(values: Iterable[float]) -> float:
    """Mean of the defined values; NaN if there is none."""
    defined = [v for v in values if not math.isnan(v)]
    return math.fsum(defined) / len(defined) if defined else math.nan


def mean_rows(rows: Sequence[Row]) -> Row:
    """Field-wise :func:`nan_mean` of rows with equal fields."""
    return {key: nan_mean(r[key] for r in rows) for key in rows[0]} if rows else {}


@dataclass
class TargetExplainer:
    """All methods applied to one target of one fitted detector.

    ``edges`` holds the GNNExplainer result once :meth:`scores` has run.
    """

    model: LocalEventModel
    reference: TokenRarityDetector
    settings: ExplanationSettings
    rng: np.random.Generator
    seconds: Dict[str, float] = field(default_factory=dict)
    edges: GnnExplanation | None = None

    def scores(self) -> Dict[str, np.ndarray]:
        """Event scores per method, timing each."""
        settings, model, rng = self.settings, self.model, self.rng
        methods: Dict[str, Callable[[], np.ndarray]] = {
            "token_rarity": lambda: rarity_scores(model, self.reference),
            "gnn_explainer": self._edge_scores,
            "event_mask": lambda: event_mask_scores(model, settings.masks, rng),
            "gradient": lambda: gradient_scores(model),
            "integrated_gradients": lambda: integrated_gradient_scores(model, settings.integration_steps),
            "occlusion": lambda: occlusion_scores(model),
            "shapley": lambda: shapley_scores(model, settings.shapley_orders, rng),
        }
        out = {}
        for name, method in methods.items():
            started = time.perf_counter()
            out[name] = method()
            self.seconds[name] = time.perf_counter() - started
        return out

    def _edge_scores(self) -> np.ndarray:
        self.edges = gnn_explainer(self.model, self.settings.masks, self.rng, len(self.model.graph.node_order()))
        return self.edges.message_scores

    def judge(self, scores: np.ndarray, steps: Sequence[bool]) -> Row:
        """Plausibility and fidelity of one score vector."""
        recovery = StepRecovery.of(scores, steps)
        row = {"average_precision": recovery.average_precision, "roc_auc": recovery.roc_auc}
        for k, value in fidelity(self.model, scores, self.settings.sizes, self.rng).items():
            row[f"necessity@{k}"], row[f"sufficiency_gap@{k}"] = value.necessity, value.sufficiency_gap
        return row


@dataclass
class ClassifierRun:
    """One fitted classifier's explanations of every target: per-method rows and top events."""

    rows: Dict[str, Dict[str, Row]] = field(default_factory=lambda: defaultdict(dict))
    tops: Dict[str, Dict[str, FrozenSet[int]]] = field(default_factory=lambda: defaultdict(dict))
    seconds: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    context: Dict[str, Row] = field(default_factory=dict)


def explain_all(detector: FlashDetector, bench: Benchmark, targets: Sequence[str], reference: TokenRarityDetector,
                settings: ExplanationSettings, rng: np.random.Generator) -> ClassifierRun:
    """Explain ``targets`` with every method."""
    run = ClassifierRun()
    steps = bench.truth.attack_step_edges(Split.TEST)
    flags = dict(zip(bench.test.node_order(), detector.disagrees(bench.test)))
    for target in targets:
        model = LocalEventModel(detector, bench.test, target)
        explainer = TargetExplainer(model, reference, settings, rng)
        labels = [index in steps for index in model.scope.events]
        scored = explainer.scores()
        scored[ORACLE] = np.array(labels, dtype=float)
        for name, scores in scored.items():
            run.rows[name][target] = explainer.judge(scores, labels)
            run.tops[name][target] = top_events(scores, settings.overlap_size, rng)
        draws = [random_scores(model, rng) for _ in range(settings.random_draws)]
        run.rows[SAMPLED][target] = mean_rows([explainer.judge(d, labels) for d in draws])
        run.tops[SAMPLED][target] = top_events(draws[0], settings.overlap_size, rng)
        for name, value in explainer.seconds.items():
            run.seconds[name].append(value)
        run.context[target] = context_row(model, explainer.edges, labels, flags[target])
    return run


def context_row(model: LocalEventModel, edges: GnnExplanation, labels: Sequence[bool], flagged: bool) -> Row:
    """Facts about the target that do not depend on the ranking methods."""
    positives = {i for i, step in enumerate(labels) if step}
    precision, recall = set_precision_recall(edges.positive_messages, positives)
    full, empty = model.scores_without_masking([range(model.events), []])
    return {
        "scope_events": model.events,
        "step_fraction": len(positives) / model.events,
        "anomaly_score": float(full),
        "empty_scope_score": float(empty),
        "flagged_by_type_rule": float(flagged),
        "positive_edges": len(edges.positive_messages),
        "positive_edge_precision": precision,
        "positive_edge_recall": recall,
    }


def coverage(bench: Benchmark, targets: Sequence[str], symmetric: bool) -> Row:
    """Own attack steps of all targets, and those that an edge mask can represent."""
    steps = bench.truth.attack_step_edges(Split.TEST)
    counts = [MessageCoverage.of(bench.test, EventScope.of(bench.test, t, symmetric), steps) for t in targets]
    own, messages = sum(c.own_steps for c in counts), sum(c.as_messages for c in counts)
    return {
        "own_steps": own,
        "as_messages": messages,
        "fraction": messages / own,
        "targets_without_any": sum(c.as_messages == 0 for c in counts) / len(counts),
    }


def run_seed(seed: int, overrides: Dict, spec: Dict, settings: ExplanationSettings) -> Dict:
    """Every classifier seed on one benchmark, averaged into one row per method."""
    bench = generate_benchmark(BenchmarkConfig(seed=seed, **spec["base"], **overrides))
    targets = [u for u in bench.test.node_order() if u in bench.truth.malicious_processes(Split.TEST)]
    labels = bench.observed_train_labels()
    config = FlashConfig.from_dict(spec["detector"])
    config = dataclasses.replace(config, embedding=dataclasses.replace(config.embedding, seed=seed))
    embedding = FlashDetector(config).embedding.fit(list(bench.train.node_tokens().values()))
    reference = TokenRarityDetector().fit(bench.train, labels)
    runs = []
    for offset in spec["classifier_seeds"]:
        classifier = dataclasses.replace(config.classifier, seed=1000 * offset + seed)
        detector = FrozenEmbeddingFlash(dataclasses.replace(config, classifier=classifier), embedding)
        rng = np.random.default_rng([seed, offset])
        runs.append(explain_all(detector.fit(bench.train, labels), bench, targets, reference, settings, rng))
    return {
        "seed": seed,
        "targets": len(targets),
        "context": mean_rows([mean_rows(list(r.context.values())) for r in runs]),
        "coverage": {"directed": coverage(bench, targets, False), "symmetric": coverage(bench, targets, True)},
        "methods": {m: method_row(m, runs, targets, restrict=None) for m in (*METHODS, ORACLE)},
        "flagged_methods": {m: method_row(m, runs, targets, restrict=1.0) for m in (*METHODS, ORACLE)},
    }


def method_row(method: str, runs: Sequence[ClassifierRun], targets: Sequence[str], restrict: float | None) -> Row:
    """One method's mean row; ``restrict`` keeps only targets whose type-rule flag has that value."""
    per_run = []
    for run in runs:
        chosen = [t for t in targets if restrict is None or run.context[t]["flagged_by_type_rule"] == restrict]
        if chosen:
            per_run.append(mean_rows([run.rows[method][t] for t in chosen]))
    row = mean_rows(per_run)
    if restrict is None:
        row["top_event_overlap"] = nan_mean(mean_pairwise_jaccard([r.tops[method][t] for r in runs]) for t in targets)
        row["seconds_per_target"] = nan_mean(s for r in runs for s in r.seconds.get(method, []))
    return row


def spread(values: Sequence[float]) -> Dict[str, float | int | None]:
    """Mean and sample standard deviation over the seeds with a defined value."""
    defined = [v for v in values if not math.isnan(v)]
    if not defined:
        return {"mean": None, "std": None, "n": 0}
    std = float(np.std(defined, ddof=1)) if len(defined) > 1 else 0.0
    return {"mean": float(np.mean(defined)), "std": std, "n": len(defined)}


def summarise(rows: Sequence[Row]) -> Dict[str, Dict]:
    """:func:`spread` of every field, over rows that may be empty."""
    fields = dict.fromkeys(key for row in rows for key in row)
    return {key: spread([row.get(key, math.nan) for row in rows]) for key in fields}


def summarise_setting(per_seed: Sequence[Dict]) -> Dict:
    """Summaries over seeds of everything :func:`run_seed` returns."""
    names = (*METHODS, ORACLE)
    return {
        "context": summarise([s["context"] for s in per_seed]),
        "coverage": {g: summarise([s["coverage"][g] for s in per_seed]) for g in ("directed", "symmetric")},
        "methods": {m: summarise([s["methods"][m] for s in per_seed]) for m in names},
        "flagged_methods": {m: summarise([s["flagged_methods"][m] for s in per_seed]) for m in names},
    }


def compare(per_seed: Sequence[Dict], pairs: Sequence[Sequence[str]], metric: str) -> Dict[str, Dict]:
    """Paired comparisons of ``metric`` for each pair of methods, with Holm-adjusted p-values over the pairs."""
    results = {}
    for first, second in pairs:
        a, b = ([s["methods"][m][metric] for s in per_seed] for m in (first, second))
        results[f"{first} - {second}"] = paired_comparison(a, b).to_dict()
    adjusted = holm_adjusted({name: r["p_value"] for name, r in results.items()})
    return {name: {**r, "holm_p_value": adjusted[name]} for name, r in results.items()}


def against(per_seed: Sequence[Dict], reference: str, metrics: Iterable[str]) -> Dict[str, Dict]:
    """Uncorrected secondary comparisons of every other method with ``reference``."""
    others: Set[str] = set(METHODS) - {reference}
    return {
        metric: {
            m: paired_comparison(*([s["methods"][n][metric] for s in per_seed] for n in (m, reference))).to_dict()
            for m in METHODS if m in others
        }
        for metric in metrics
    }


def json_ready(value):
    """``value`` with NaN replaced by ``None``, which JSON can represent."""
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    return None if isinstance(value, float) and math.isnan(value) else value


def write_table(path: Path, settings: Dict[str, Dict]) -> None:
    """One line per setting, method and metric."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "method", "metric", "mean", "std", "n"])
        for name, setting in settings.items():
            for method, fields in setting["summary"]["methods"].items():
                for metric, value in fields.items():
                    if value["n"]:
                        writer.writerow([name, method, metric, f"{value['mean']:.4f}", f"{value['std']:.4f}",
                                         value["n"]])


def run(config_path: Path) -> Path:
    """Run every setting and seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    explanations, primary = ExplanationSettings.parse(spec["explanations"]), spec["primary"]
    size = explanations.overlap_size
    settings = {}
    for name, overrides in spec["settings"].items():
        per_seed = [run_seed(seed, overrides, spec, explanations) for seed in spec["seeds"]]
        settings[name] = {
            "per_seed": per_seed,
            "summary": summarise_setting(per_seed),
            "secondary_against_random": against(
                per_seed, SAMPLED, ("average_precision", f"necessity@{size}", f"sufficiency_gap@{size}")
            ),
        }
    metrics = {
        "settings": settings,
        "primary": {**primary, "results": compare(
            settings[primary["setting"]]["per_seed"], primary["comparisons"], primary["metric"]
        )},
        "note": "synthetic benchmark; no real data",
    }
    script = Path(__file__).read_bytes()
    out = recorder.write(text, json_ready(metrics), {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", settings)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/event_explanations.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
