"""Leave-group-out attribution of planted test attacks to training units.

For every seed this generates one benchmark whose training window holds
planted contamination (complete attack chains) and poisoning (benign-labelled
imitations of attack steps), fits each configured detector, and attributes
the scores of the planted malicious test processes to training units by
exact retraining (:func:`xpids.attribution.loo.leave_group_out`): one refit
per unit, for executables (the notebooks' unit), single processes and
process trees. It then asks whether ranking units by their attribution puts
the corrupted ones first, and compares that ranking with two references that
use no attribution: the units' own held-out anomaly scores (out-of-fold
scores of their processes, the detector asked "does this training process
look like an attack?") and a seeded random ranking. For seeded detectors it
also measures the retraining-noise floor: how far the mean target score
moves when only the training seed changes.

A unit is a positive for ``suspect`` when it contains any contaminated or
poisoned process, for ``contaminated`` when it contains a contaminated
process (units holding only poison are left out of that ranking), and for
``poisoned`` likewise. All results are on the synthetic benchmark.

Run: ``python -m experiments.leave_group_out --config configs/leave_group_out.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Set

from experiments.baseline_detectors import summarise
from experiments.flash_detector import DetectorSpec
from xpids.attribution import (
    Aggregate,
    AttributionMatrix,
    TrainingUnit,
    UnitKind,
    fraction_above,
    labels_from,
    leave_group_out,
    random_scores,
    ranking_quality,
    retraining_noise,
    training_units,
    units_containing,
    units_from_process_scores,
)
from xpids.evaluation import out_of_fold_scores
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

CATEGORIES = ("suspect", "contaminated", "poisoned")
QUALITY_FIELDS = ("roc_auc", "average_precision", "precision_at_k", "prevalence", "best_positive_rank")
TOP_K = 5


@dataclass(frozen=True)
class GroundTruthSets:
    """Corrupted training processes of one benchmark, by category."""

    contaminated: Set[str]
    poisoned: Set[str]

    @classmethod
    def of(cls, bench: Benchmark) -> "GroundTruthSets":
        return cls(bench.truth.contaminated_train_processes(), bench.truth.poisoned_train_processes())

    def positives(self, category: str) -> Set[str]:
        """Processes that make a unit positive for ``category``."""
        match category:
            case "suspect":
                return self.contaminated | self.poisoned
            case "contaminated":
                return self.contaminated
            case "poisoned":
                return self.poisoned
        raise ValueError(category)

    def excluded(self, category: str) -> Set[str]:
        """Processes whose units are left out of ``category``'s ranking (the other corruption kind)."""
        match category:
            case "suspect":
                return set()
            case "contaminated":
                return self.poisoned - self.contaminated
            case "poisoned":
                return self.contaminated - self.poisoned
        raise ValueError(category)


def rank_methods(
    matrix: AttributionMatrix, units: Sequence[TrainingUnit], held_out: Dict[str, float], seed: int
) -> Dict[str, Dict[str, float]]:
    """Unit scores of every ranking method compared in this experiment."""
    return {
        "lgo_mean": matrix.unit_scores(Aggregate.MEAN),
        "lgo_sum_positive": matrix.unit_scores(Aggregate.SUM_POSITIVE),
        "self_anomaly": units_from_process_scores(units, held_out),
        "random": random_scores(units, seed),
    }


def judge(methods: Dict[str, Dict[str, float]], units: Sequence[TrainingUnit], truth: GroundTruthSets) -> Dict:
    """Ranking quality of every method for every corruption category."""
    results: Dict[str, Dict] = {}
    for category in CATEGORIES:
        excluded = units_containing(units, truth.excluded(category))
        positive = units_containing(units, truth.positives(category))
        order = [u.unit_id for u in units if u.unit_id not in excluded or u.unit_id in positive]
        results[category] = {
            name: ranking_quality({u: scores[u] for u in order}, positive, order).to_dict()
            for name, scores in methods.items()
        }
    return results


def top_units(matrix: AttributionMatrix, positives: Set[str]) -> List[Dict]:
    """The ``TOP_K`` units by mean attribution, marked with whether they hold a corrupted process."""
    scores = matrix.unit_scores(Aggregate.MEAN)
    ranked = sorted(matrix.units, key=lambda u: (-scores[u], matrix.units.index(u)))[:TOP_K]
    return [{"unit": u, "mean_delta": scores[u], "corrupted": u in positives} for u in ranked]


def attribute_kind(
    factory: Callable,
    bench: Benchmark,
    kind: UnitKind,
    targets: List[str],
    held_out: Dict[str, float],
    noise_std: float,
) -> Dict:
    """Attribution, its cost and its ranking quality for one unit kind."""
    units = training_units(bench.train, kind)
    labels = labels_from(dict(zip(bench.train.node_order(), bench.observed_train_labels())))
    started = time.perf_counter()
    matrix = leave_group_out(factory, bench.train, labels, bench.test, targets, units)
    seconds = time.perf_counter() - started
    truth = GroundTruthSets.of(bench)
    mean_scores = list(matrix.unit_scores(Aggregate.MEAN).values())
    return {
        "units": len(units),
        "corrupted_units": len(units_containing(units, truth.positives("suspect"))),
        "seconds": round(seconds, 4),
        "seconds_per_refit": round(seconds / (len(units) + 1), 4),
        "fraction_above_noise": fraction_above(mean_scores, 2 * noise_std),
        "quality": judge(rank_methods(matrix, units, held_out, bench.config.seed), units, truth),
        "top_units": top_units(matrix, units_containing(units, truth.positives("suspect"))),
    }


def run_detector(
    spec: DetectorSpec, bench: Benchmark, kinds: List[UnitKind], folds: int, noise_seeds: List[int]
) -> Dict:
    """Every unit kind for one detector on one benchmark, plus its noise floor."""
    factory = spec.factory(bench.config.seed)
    targets = sorted(bench.truth.malicious_processes(Split.TEST))
    labels = labels_from(dict(zip(bench.train.node_order(), bench.observed_train_labels())))
    noise = retraining_noise(spec.factory, bench.train, labels, bench.test, targets, noise_seeds)
    held_out = out_of_fold_scores(factory, bench, folds, bench.config.seed)
    return {
        "targets": len(targets),
        "noise": noise.to_dict(),
        "kinds": {k.value: attribute_kind(factory, bench, k, targets, held_out, noise.mean_score_std) for k in kinds},
    }


def summary_rows(per_seed: List[Dict], detector: str, kind: str) -> Dict:
    """Mean and spread over seeds of every quality field, method and category."""
    out: Dict = {}
    first = per_seed[0]["detectors"][detector]["kinds"][kind]["quality"]
    for category, methods in first.items():
        out[category] = {}
        for method in methods:
            rows = [r["detectors"][detector]["kinds"][kind]["quality"][category][method] for r in per_seed]
            out[category][method] = summarise(rows, QUALITY_FIELDS)
    cost_rows = [r["detectors"][detector]["kinds"][kind] for r in per_seed]
    out["cost"] = summarise(
        cost_rows, ("units", "corrupted_units", "seconds", "seconds_per_refit", "fraction_above_noise")
    )
    return out


def write_table(path: Path, summary: Dict) -> None:
    """CSV of mean and standard deviation per detector, unit kind, category and method."""
    lines = ["detector,unit_kind,category,method," + ",".join(f"{f}_mean,{f}_std" for f in QUALITY_FIELDS)]
    for detector, kinds in summary.items():
        for kind, categories in kinds.items():
            for category, methods in categories.items():
                if category == "cost":
                    continue
                for method, fields in methods.items():
                    cells = ",".join(f"{fields[f]['mean']:.6f},{fields[f]['std']:.6f}" for f in QUALITY_FIELDS)
                    lines.append(f"{detector},{kind},{category},{method},{cells}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path) -> Path:
    """Run every seed and detector in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    detectors = [DetectorSpec.parse(name, table) for name, table in spec["detectors"].items()]
    kinds = [UnitKind(k) for k in spec["attribution"]["unit_kinds"]]
    folds, noise_seeds = spec["attribution"]["folds"], spec["attribution"]["noise_seeds"]
    per_seed = []
    for seed in spec["seeds"]:
        bench = generate_benchmark(BenchmarkConfig(seed=seed, **spec["base"]))
        truth = GroundTruthSets.of(bench)
        per_seed.append(
            {
                "seed": seed,
                "contaminated_processes": len(truth.contaminated),
                "poisoned_processes": len(truth.poisoned),
                "detectors": {d.name: run_detector(d, bench, kinds, folds, noise_seeds) for d in detectors},
            }
        )
    summary = {d.name: {k.value: summary_rows(per_seed, d.name, k.value) for k in kinds} for d in detectors}
    metrics = {"per_seed": per_seed, "summary": summary, "note": "synthetic benchmark; no real data"}
    script = Path(__file__).read_bytes()
    out = recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/leave_group_out.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
