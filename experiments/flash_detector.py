"""Evaluate the FLASH-style graph detector against the token baselines.

For every setting (camouflage level and training-window corruption) and
every seed, this generates a benchmark and evaluates each configured
detector with the same protocol as ``experiments.baseline_detectors``: a
threshold calibrated on out-of-fold training-process scores, a fit on the
full training window, and ranking and decision metrics on the test window.
For detectors with a threshold-free decision rule (FLASH's type
disagreement), it also reports that rule's process-level recall, false-alarm
rate and chain detection on the test window, and the type accuracy of the
fitted classifier on the benign test nodes. Learned detectors are seeded
with the benchmark seed. All results are on the synthetic benchmark.

Run: ``python -m experiments.flash_detector --config configs/flash_detector.toml``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import time
import tomllib
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

from experiments.baseline_detectors import SUMMARY_FIELDS, summarise, write_table
from xpids.detectors import FlashConfig, FlashDetector, NaiveBayesTypeDetector, TokenRarityDetector, VocabularyDetector
from xpids.detectors.base import NodeDetector
from xpids.evaluation import DetectorFactory, calibrate_threshold, evaluate_scores
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

RULE_FIELDS = ("rule_recall", "rule_false_alarm_rate", "rule_chain_detection", "benign_type_accuracy")


class DetectorKind(Enum):
    """Detector families an experiment config can name."""

    VOCABULARY = "vocabulary"
    TOKEN_RARITY = "token_rarity"
    NAIVE_BAYES_TYPE = "naive_bayes_type"
    FLASH = "flash"


@dataclass(frozen=True)
class DetectorSpec:
    """A named detector configuration from the experiment config."""

    name: str
    kind: DetectorKind
    options: Dict

    @classmethod
    def parse(cls, name: str, table: Dict) -> "DetectorSpec":
        """Read ``[detectors.<name>]``: a ``kind`` plus ``embedding``/``classifier`` tables for FLASH."""
        options = {k: v for k, v in table.items() if k != "kind"}
        return cls(name, DetectorKind(table["kind"]), options)

    def factory(self, seed: int) -> DetectorFactory:
        """Zero-argument constructor; learned detectors are seeded with ``seed``."""
        match self.kind:
            case DetectorKind.VOCABULARY:
                return VocabularyDetector
            case DetectorKind.TOKEN_RARITY:
                return TokenRarityDetector
            case DetectorKind.NAIVE_BAYES_TYPE:
                return NaiveBayesTypeDetector
            case DetectorKind.FLASH:
                return partial(FlashDetector, self.flash_config(seed), self.name)

    def flash_config(self, seed: int) -> FlashConfig:
        """The FLASH configuration with both model seeds set to ``seed``."""
        config = FlashConfig.from_dict(self.options)
        return FlashConfig(
            dataclasses.replace(config.embedding, seed=seed), dataclasses.replace(config.classifier, seed=seed)
        )


def rule_metrics(detector: NodeDetector, bench: Benchmark) -> Optional[Dict[str, float]]:
    """Test-window metrics of the detector's threshold-free rule, or ``None`` if it has none."""
    flags = detector.rule_flags(bench.test)
    if flags is None:
        return None
    flagged = dict(zip(bench.test.node_order(), flags))
    processes = [u for u in bench.test.node_order() if bench.test.nodes[u].is_process()]
    malicious = bench.truth.malicious_processes(Split.TEST)
    benign_processes = [u for u in processes if u not in malicious]
    malicious_nodes = bench.truth.malicious_nodes(Split.TEST)
    benign_nodes = [u for u in bench.test.node_order() if u not in malicious_nodes]
    chains = bench.truth.chains_in(Split.TEST)
    return {
        "rule_recall": sum(flagged[u] for u in malicious) / max(len(malicious), 1),
        "rule_false_alarm_rate": sum(flagged[u] for u in benign_processes) / max(len(benign_processes), 1),
        "rule_chain_detection": sum(any(flagged[u] for u in c.processes) for c in chains) / max(len(chains), 1),
        "benign_type_accuracy": 1.0 - sum(flagged[u] for u in benign_nodes) / max(len(benign_nodes), 1),
    }


def evaluate(spec: DetectorSpec, bench: Benchmark, folds: int, quantile: float) -> Dict:
    """Calibrated report plus rule metrics of one detector on one benchmark."""
    started = time.perf_counter()
    factory = spec.factory(bench.config.seed)
    threshold = calibrate_threshold(factory, bench, folds, quantile, bench.config.seed)
    detector = factory().fit(bench.train, bench.observed_train_labels())
    values = evaluate_scores(spec.name, bench, detector.score_by_node(bench.test), threshold).to_dict()
    rules = rule_metrics(detector, bench)
    if rules is not None:
        values.update(rules)
    values["seconds"] = round(time.perf_counter() - started, 4)
    return values


def run_setting(
    base: Dict, overrides: Dict, seeds: List[int], specs: List[DetectorSpec], folds: int, quantile: float
) -> Dict:
    """All seeds of one setting, with per-detector summaries."""
    per_seed = []
    for seed in seeds:
        bench = generate_benchmark(BenchmarkConfig(seed=seed, **base, **overrides))
        per_seed.append({"seed": seed, "detectors": {s.name: evaluate(s, bench, folds, quantile) for s in specs}})
    summary = {}
    for spec in specs:
        rows = [r["detectors"][spec.name] for r in per_seed]
        fields = SUMMARY_FIELDS + tuple(f for f in RULE_FIELDS + ("seconds",) if f in rows[0])
        summary[spec.name] = summarise(rows, fields)
    return {"overrides": overrides, "per_seed": per_seed, "summary": summary}


def run(config_path: Path) -> Path:
    """Run every setting, seed and detector in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    detectors = [DetectorSpec.parse(name, table) for name, table in spec["detectors"].items()]
    folds, quantile = spec["evaluation"]["folds"], spec["evaluation"]["quantile"]
    settings = {
        name: run_setting(spec["base"], overrides, spec["seeds"], detectors, folds, quantile)
        for name, overrides in spec["settings"].items()
    }
    metrics = {"settings": settings, "note": "synthetic benchmark; no real data"}
    script = Path(__file__).read_bytes()
    out = recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", settings)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/flash_detector.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
