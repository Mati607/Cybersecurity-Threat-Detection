"""TracIn against exact leave-group-out retraining for the FLASH-style detector.

For every seed this generates the corrupted benchmark of
``configs/leave_group_out.toml`` (full camouflage, 5% contaminated and 5%
poisoned training processes), fits the FLASH-style detector once with
classifier checkpoints, and attributes the scores of the planted malicious
test processes to training units in three ways:

* TracIn from the checkpoints (:func:`xpids.attribution.tracin.tracin`):
  plain inner products over all checkpoints, Adam-scaled inner products, and
  the last checkpoint alone;
* exact leave-group-out retraining of the whole detector, embedding
  included, with the detector's seed (the 2026-12-12 protocol);
* exact leave-group-out retraining of the classifier alone, with the token
  embedding of the full window held fixed
  (:class:`~xpids.detectors.flash.FrozenEmbeddingFlash`), once per
  classifier seed and averaged over seeds. The first classifier seed is the
  one TracIn's checkpoints come from.

It then measures how closely each TracIn variant reproduces each exact
reference (:func:`xpids.attribution.agreement.agreement`), how closely the
references agree with each other, and how well every ranking puts the
planted contaminated and poisoned units first. All results are on the
synthetic benchmark.

Run: ``python -m experiments.tracin_attribution --config configs/tracin_attribution.toml``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import time
import tomllib
from pathlib import Path
from typing import Dict, List, Sequence

from experiments.baseline_detectors import summarise
from experiments.flash_detector import DetectorSpec
from experiments.leave_group_out import QUALITY_FIELDS, GroundTruthSets, judge
from xpids.attribution import (
    Aggregate,
    AttributionMatrix,
    UnitKind,
    agreement,
    labels_from,
    leave_group_out,
    random_scores,
    seed_averaged_leave_group_out,
    tracin,
    training_units,
    units_from_process_scores,
)
from xpids.detectors import FlashConfig, FlashDetector, FrozenEmbeddingFlash
from xpids.evaluation import out_of_fold_scores
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

AGREEMENT_FIELDS = ("pearson", "spearman", "per_target_spearman", "top_k_overlap", "sign_agreement")
ESTIMATES = ("tracin_cp", "tracin_adam", "grad_dot_final")
REFERENCES = ("lgo_full", "lgo_frozen_seed0", "lgo_frozen_avg")
COST_FIELDS = ("units", "tracin_seconds", "lgo_full_seconds", "lgo_frozen_seconds", "frozen_fraction_resolved")


def frozen_factory(config: FlashConfig, embedding):
    """Seeded factory of classifier-only refits that share ``embedding``."""

    def seeded(seed: int):
        classifier = dataclasses.replace(config.classifier, seed=seed)
        return lambda: FrozenEmbeddingFlash(FlashConfig(config.embedding, classifier), embedding)

    return seeded


def pairwise_seed_agreement(per_seed: Sequence[AttributionMatrix], k: int) -> Dict[str, float]:
    """Mean agreement between every pair of single-seed reference matrices: the reference's own ceiling."""
    pairs = [agreement(a, b, k).to_dict() for a, b in itertools.combinations(per_seed, 2)]
    return {f: sum(p[f] for p in pairs) / len(pairs) for f in AGREEMENT_FIELDS}


def compare(estimates: Dict[str, AttributionMatrix], references: Dict[str, AttributionMatrix], k: int) -> Dict:
    """Agreement of every estimate, and of the full-detector reference, with every reference."""
    out: Dict[str, Dict] = {}
    for name, matrix in estimates.items():
        out[name] = {ref: agreement(matrix, references[ref], k).to_dict() for ref in REFERENCES}
    out["lgo_full"] = {ref: agreement(references["lgo_full"], references[ref], k).to_dict() for ref in REFERENCES[1:]}
    return out


def attribute_kind(spec: DetectorSpec, bench: Benchmark, kind: UnitKind, settings: Dict, held_out: Dict) -> Dict:
    """Every attribution, its cost, agreement and ranking quality for one unit kind on one benchmark."""
    seed = bench.config.seed
    units = training_units(bench.train, kind)
    targets = sorted(bench.truth.malicious_processes(Split.TEST))
    observed = bench.observed_train_labels()
    labels = labels_from(dict(zip(bench.train.node_order(), observed)))
    config = spec.flash_config(seed)
    started = time.perf_counter()
    detector = FlashDetector(config, spec.name, settings["checkpoint_every"]).fit(bench.train, observed)
    estimates = {v.value: m for v, m in tracin(detector, bench.train, observed, bench.test, targets, units).items()}
    tracin_seconds = time.perf_counter() - started
    started = time.perf_counter()
    full = leave_group_out(spec.factory(seed), bench.train, labels, bench.test, targets, units)
    full_seconds = time.perf_counter() - started
    started = time.perf_counter()
    frozen_seeds = [seed + offset for offset in settings["frozen_seed_offsets"]]
    frozen = seed_averaged_leave_group_out(
        frozen_factory(config, detector.embedding), frozen_seeds, bench.train, labels, bench.test, targets, units
    )
    frozen_seconds = time.perf_counter() - started
    references = {"lgo_full": full, "lgo_frozen_seed0": frozen.per_seed[0], "lgo_frozen_avg": frozen.mean}
    k = settings["top_k"]
    methods = {name: m.unit_scores(Aggregate.MEAN) for name, m in {**estimates, **references}.items()}
    methods["self_anomaly"] = units_from_process_scores(units, held_out)
    methods["random"] = random_scores(units, seed)
    return {
        "units": len(units),
        "targets": len(targets),
        "cost": {
            "units": len(units),
            "tracin_seconds": round(tracin_seconds, 4),
            "lgo_full_seconds": round(full_seconds, 4),
            "lgo_frozen_seconds": round(frozen_seconds, 4),
            "frozen_fraction_resolved": frozen.fraction_resolved(2.0),
        },
        "agreement": compare(estimates, references, k),
        "frozen_seed_to_seed": pairwise_seed_agreement(frozen.per_seed, k),
        "quality": judge(methods, units, GroundTruthSets.of(bench)),
    }


def run_seed(spec: DetectorSpec, bench: Benchmark, kinds: List[UnitKind], settings: Dict) -> Dict:
    """All unit kinds on one benchmark."""
    held_out = out_of_fold_scores(spec.factory(bench.config.seed), bench, settings["folds"], bench.config.seed)
    truth = GroundTruthSets.of(bench)
    return {
        "seed": bench.config.seed,
        "contaminated_processes": len(truth.contaminated),
        "poisoned_processes": len(truth.poisoned),
        "kinds": {k.value: attribute_kind(spec, bench, k, settings, held_out) for k in kinds},
    }


def summary_for(per_seed: List[Dict], kind: str) -> Dict:
    """Mean and spread over seeds of agreement, seed-to-seed ceiling, quality and cost for one unit kind."""
    rows = [r["kinds"][kind] for r in per_seed]
    first = rows[0]
    out: Dict = {"agreement": {}, "quality": {}}
    for estimate, refs in first["agreement"].items():
        out["agreement"][estimate] = {
            ref: summarise([r["agreement"][estimate][ref] for r in rows], AGREEMENT_FIELDS) for ref in refs
        }
    out["frozen_seed_to_seed"] = summarise([r["frozen_seed_to_seed"] for r in rows], AGREEMENT_FIELDS)
    for category, methods in first["quality"].items():
        out["quality"][category] = {
            m: summarise([r["quality"][category][m] for r in rows], QUALITY_FIELDS) for m in methods
        }
    out["cost"] = summarise([r["cost"] for r in rows], COST_FIELDS)
    return out


def write_tables(directory: Path, summary: Dict) -> None:
    """``agreement.csv`` and ``quality.csv``: mean and standard deviation over seeds."""
    head = ",".join(f"{f}_mean,{f}_std" for f in AGREEMENT_FIELDS)
    lines = [f"unit_kind,estimate,reference,{head}"]
    for kind, parts in summary.items():
        for estimate, refs in parts["agreement"].items():
            for ref, fields in refs.items():
                cells = ",".join(f"{fields[f]['mean']:.6f},{fields[f]['std']:.6f}" for f in AGREEMENT_FIELDS)
                lines.append(f"{kind},{estimate},{ref},{cells}")
        ceiling = parts["frozen_seed_to_seed"]
        cells = ",".join(f"{ceiling[f]['mean']:.6f},{ceiling[f]['std']:.6f}" for f in AGREEMENT_FIELDS)
        lines.append(f"{kind},lgo_frozen_single_seed,lgo_frozen_other_seed,{cells}")
    (directory / "agreement.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    head = ",".join(f"{f}_mean,{f}_std" for f in QUALITY_FIELDS)
    lines = [f"unit_kind,category,method,{head}"]
    for kind, parts in summary.items():
        for category, methods in parts["quality"].items():
            for method, fields in methods.items():
                cells = ",".join(f"{fields[f]['mean']:.6f},{fields[f]['std']:.6f}" for f in QUALITY_FIELDS)
                lines.append(f"{kind},{category},{method},{cells}")
    (directory / "quality.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path) -> Path:
    """Run every seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    detector = DetectorSpec.parse("flash", spec["detector"])
    settings = spec["attribution"]
    kinds = [UnitKind(k) for k in settings["unit_kinds"]]
    per_seed = [
        run_seed(detector, generate_benchmark(BenchmarkConfig(seed=seed, **spec["base"])), kinds, settings)
        for seed in spec["seeds"]
    ]
    summary = {k.value: summary_for(per_seed, k.value) for k in kinds}
    metrics = {"per_seed": per_seed, "summary": summary, "note": "synthetic benchmark; no real data"}
    script = Path(__file__).read_bytes()
    out = recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_tables(out, summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/tracin_attribution.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
