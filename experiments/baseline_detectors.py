"""Evaluate the token baseline detectors on tagged and camouflaged benchmarks.

For every setting in the config (a benchmark variant: camouflage level and
training-window corruption) and every seed, this generates a benchmark,
records its vocabulary-lookup difficulty statistics, and evaluates each
detector with :func:`xpids.evaluation.evaluate_detector`: a threshold
calibrated on out-of-fold training-process scores, a fit on the full training
window, and ranking and decision metrics on the test window. All results are
on the synthetic benchmark.

Run: ``python -m experiments.baseline_detectors --config configs/baseline_detectors.toml``
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import statistics
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from xpids.detectors import NaiveBayesTypeDetector, TokenRarityDetector, VocabularyDetector
from xpids.evaluation import DetectorFactory, evaluate_detector
from xpids.results import RunRecorder
from xpids.stats import difficulty_stats
from xpids.synth import BenchmarkConfig, generate_benchmark

DETECTORS: Dict[str, DetectorFactory] = {
    VocabularyDetector.name: VocabularyDetector,
    TokenRarityDetector.name: TokenRarityDetector,
    NaiveBayesTypeDetector.name: NaiveBayesTypeDetector,
}
SUMMARY_FIELDS = ("process_roc_auc", "process_average_precision", "process_precision", "process_recall",
                  "process_f1", "false_alarms", "chain_detection_rate", "node_roc_auc",
                  "node_average_precision")


@dataclass(frozen=True)
class EvaluationSpec:
    """Calibration settings shared by every detector."""

    folds: int
    quantile: float


def summarise(rows: List[Dict[str, float]], fields) -> Dict[str, Dict[str, float]]:
    """Mean, sample standard deviation, min and max over seeds of each field, ignoring NaN."""
    summary = {}
    for name in fields:
        values = [row[name] for row in rows if not math.isnan(row[name])]
        summary[name] = {
            "mean": statistics.fmean(values) if values else math.nan,
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values) if values else math.nan,
            "max": max(values) if values else math.nan,
            "n": len(values),
        }
    return summary


def run_seed(config: BenchmarkConfig, detectors: List[str], spec: EvaluationSpec) -> Dict:
    """Difficulty statistics and one report per detector for one benchmark."""
    bench = generate_benchmark(config)
    result: Dict = {"seed": config.seed, "difficulty": difficulty_stats(bench).__dict__, "detectors": {}}
    for name in detectors:
        started = time.perf_counter()
        report = evaluate_detector(DETECTORS[name], bench, spec.folds, spec.quantile, seed=config.seed)
        values = report.to_dict()
        values["seconds"] = round(time.perf_counter() - started, 4)
        result["detectors"][name] = values
    return result


def run_setting(base: Dict, overrides: Dict, seeds: List[int], detectors: List[str],
                spec: EvaluationSpec) -> Dict:
    """All seeds of one setting, with per-detector summaries."""
    per_seed = [run_seed(BenchmarkConfig(seed=seed, **base, **overrides), detectors, spec) for seed in seeds]
    difficulty = summarise([r["difficulty"] for r in per_seed], per_seed[0]["difficulty"].keys())
    summary = {name: summarise([r["detectors"][name] for r in per_seed], SUMMARY_FIELDS) for name in detectors}
    return {"overrides": overrides, "per_seed": per_seed, "difficulty": difficulty, "summary": summary}


def write_table(path: Path, settings: Dict[str, Dict]) -> None:
    """One CSV row per (setting, detector) with mean and std of each summary field."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "detector"] + [f"{f}_{s}" for f in SUMMARY_FIELDS for s in ("mean", "std")])
        for setting, result in settings.items():
            for detector, summary in result["summary"].items():
                cells = [f"{summary[f][s]:.4f}" for f in SUMMARY_FIELDS for s in ("mean", "std")]
                writer.writerow([setting, detector] + cells)


def run(config_path: Path) -> Path:
    """Run every setting, seed and detector in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    evaluation = EvaluationSpec(spec["evaluation"]["folds"], spec["evaluation"]["quantile"])
    unknown = [name for name in spec["detectors"] if name not in DETECTORS]
    if unknown:
        raise ValueError(f"unknown detectors: {unknown}")
    settings = {name: run_setting(spec["base"], overrides, spec["seeds"], spec["detectors"], evaluation)
                for name, overrides in spec["settings"].items()}
    metrics = {"settings": settings, "note": "synthetic benchmark; no real data"}
    script = Path(__file__).read_bytes()
    out = recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", settings)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_detectors.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
