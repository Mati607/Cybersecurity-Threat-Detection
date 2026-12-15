"""Final-layer influence functions and representer points against exact leave-group-out retraining.

For every seed this generates the corrupted benchmark of
``configs/leave_group_out.toml`` (full camouflage, 5% contaminated and 5%
poisoned training processes), fits the FLASH-style detector once with
classifier checkpoints, and attributes the scores of the planted malicious
test processes to training units with

* influence functions on the classifier's final layer
  (:func:`xpids.attribution.influence.last_layer_influence`), first-order and
  with one Newton step per unit, at every damping value of the config;
* representer points on the same layer;
* TracIn from the checkpoints, as the gradient method already measured on
  2026-12-14;
* the exact reference: leave-group-out retraining of the classifier with the
  token embedding of the full window held fixed, for one classifier seed and
  averaged over several. The first classifier seed is the one whose fitted
  model the estimates are computed from.

It records how closely each estimate reproduces the reference
(:func:`xpids.attribution.agreement.agreement`), how well each ranking puts
the planted contaminated and poisoned units first, the conditions the
estimates were computed under (Hessian spectrum, distance from
stationarity), the time each method takes, and how closely conjugate
gradient and the truncated Neumann series reproduce the direct solve. All
results are on the synthetic benchmark.

Run: ``python -m experiments.influence_attribution --config configs/influence_attribution.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import time
import tomllib
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from experiments.baseline_detectors import summarise
from experiments.flash_detector import DetectorSpec
from experiments.leave_group_out import QUALITY_FIELDS, GroundTruthSets, judge
from experiments.tracin_attribution import AGREEMENT_FIELDS, frozen_factory, pairwise_seed_agreement
from xpids.attribution import (
    Aggregate,
    AttributionMatrix,
    InfluenceConfig,
    InfluenceVariant,
    Solver,
    SolverConfig,
    TracInVariant,
    TrainingUnit,
    UnitKind,
    agreement,
    labels_from,
    last_layer_influence,
    random_scores,
    seed_averaged_leave_group_out,
    tracin,
    training_units,
    units_from_process_scores,
)
from xpids.detectors import FlashDetector
from xpids.evaluation import out_of_fold_scores
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

REFERENCES = ("lgo_frozen_seed0", "lgo_frozen_avg")
DIAGNOSTIC_FIELDS = ("parameters", "min_eigenvalue", "max_eigenvalue", "shift", "stationarity_gap")
SOLVER_FIELDS = ("relative_error", "seconds")
TRACIN_KEPT = (TracInVariant.ADAM, TracInVariant.FINAL)


def damping_label(variant: InfluenceVariant, damping: float) -> str:
    """Name of an influence estimate at one damping value, for example ``influence@0.001``."""
    return f"{variant.value}@{damping:g}"


def influence_estimates(
    detector: FlashDetector,
    bench: Benchmark,
    labels: Sequence[int],
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    dampings: Sequence[float],
) -> Dict:
    """Influence and Newton estimates per damping, the representer estimate, diagnostics and seconds."""
    matrices: Dict[str, AttributionMatrix] = {}
    seconds: Dict[str, float] = {}
    diagnostics: Dict = {}
    for damping in dampings:
        config = InfluenceConfig(damping)
        result = last_layer_influence(detector, bench.train, labels, bench.test, targets, units, config)
        diagnostics = result.diagnostics.to_dict()
        for variant in (InfluenceVariant.INFLUENCE, InfluenceVariant.NEWTON):
            matrices[damping_label(variant, damping)] = result.matrices[variant]
        for variant, matrix in result.matrices.items():
            seconds.setdefault(variant.value, sum(matrix.refit_seconds))
        matrices[InfluenceVariant.REPRESENTER.value] = result.matrices[InfluenceVariant.REPRESENTER]
    return {"matrices": matrices, "seconds": seconds, "diagnostics": {f: diagnostics[f] for f in DIAGNOSTIC_FIELDS}}


def solver_comparison(
    detector: FlashDetector,
    bench: Benchmark,
    labels: Sequence[int],
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    settings: Dict,
) -> Dict[str, Dict[str, float]]:
    """Relative error against the direct solve, and seconds, of each iterative solver's influence estimate."""
    damping = settings["solver_damping"]
    configs = {
        "direct": SolverConfig(Solver.DIRECT),
        "cg": SolverConfig(Solver.CG, settings["cg_tolerance"], settings["cg_max_iterations"]),
    }
    for terms in settings["lissa_terms"]:
        configs[f"lissa_{terms}"] = SolverConfig(Solver.LISSA, max_iterations=terms)
    out: Dict[str, Dict[str, float]] = {}
    exact = None
    for name, solver in configs.items():
        config = InfluenceConfig(damping, solver=solver)
        result = last_layer_influence(detector, bench.train, labels, bench.test, targets, units, config)
        matrix = result.matrices[InfluenceVariant.INFLUENCE]
        exact = matrix.deltas if exact is None else exact
        error = float(np.linalg.norm(matrix.deltas - exact) / max(np.linalg.norm(exact), 1e-300))
        out[name] = {"relative_error": error, "seconds": round(sum(matrix.refit_seconds), 4)}
    return out


def attribute_kind(spec: DetectorSpec, bench: Benchmark, kind: UnitKind, settings: Dict, held_out: Dict) -> Dict:
    """Every estimate, the reference, their agreement, ranking quality and cost for one unit kind."""
    seed = bench.config.seed
    units = training_units(bench.train, kind)
    targets = sorted(bench.truth.malicious_processes(Split.TEST))
    observed = bench.observed_train_labels()
    config = spec.flash_config(seed)
    detector = FlashDetector(config, spec.name, settings["checkpoint_every"]).fit(bench.train, observed)
    influence = influence_estimates(detector, bench, observed, targets, units, settings["dampings"])
    estimates = dict(influence["matrices"])
    started = time.perf_counter()
    replayed = tracin(detector, bench.train, observed, bench.test, targets, units)
    tracin_seconds = time.perf_counter() - started
    estimates.update({variant.value: replayed[variant] for variant in TRACIN_KEPT})
    started = time.perf_counter()
    frozen_seeds = [seed + offset for offset in settings["frozen_seed_offsets"]]
    labels = labels_from(dict(zip(bench.train.node_order(), observed)))
    frozen = seed_averaged_leave_group_out(
        frozen_factory(config, detector.embedding), frozen_seeds, bench.train, labels, bench.test, targets, units
    )
    frozen_seconds = time.perf_counter() - started
    references = {"lgo_frozen_seed0": frozen.per_seed[0], "lgo_frozen_avg": frozen.mean}
    k = settings["top_k"]
    methods = {name: m.unit_scores(Aggregate.MEAN) for name, m in {**estimates, **references}.items()}
    methods["self_anomaly"] = units_from_process_scores(units, held_out)
    methods["random"] = random_scores(units, seed)
    cost = {f"{name}_seconds": round(value, 4) for name, value in influence["seconds"].items()}
    cost.update(units=len(units), tracin_seconds=round(tracin_seconds, 4), lgo_frozen_seconds=round(frozen_seconds, 4))
    return {
        "units": len(units),
        "targets": len(targets),
        "diagnostics": influence["diagnostics"],
        "cost": cost,
        "solvers": solver_comparison(detector, bench, observed, targets, units, settings),
        "agreement": {
            name: {ref: agreement(matrix, references[ref], k).to_dict() for ref in REFERENCES}
            for name, matrix in estimates.items()
        },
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
    """Mean and spread over seeds of every recorded quantity for one unit kind."""
    rows = [r["kinds"][kind] for r in per_seed]
    first = rows[0]
    out: Dict = {"agreement": {}, "quality": {}, "solvers": {}}
    for estimate, refs in first["agreement"].items():
        out["agreement"][estimate] = {
            ref: summarise([r["agreement"][estimate][ref] for r in rows], AGREEMENT_FIELDS) for ref in refs
        }
    out["frozen_seed_to_seed"] = summarise([r["frozen_seed_to_seed"] for r in rows], AGREEMENT_FIELDS)
    for category, methods in first["quality"].items():
        out["quality"][category] = {
            m: summarise([r["quality"][category][m] for r in rows], QUALITY_FIELDS) for m in methods
        }
    for solver in first["solvers"]:
        out["solvers"][solver] = summarise([r["solvers"][solver] for r in rows], SOLVER_FIELDS)
    out["diagnostics"] = summarise([r["diagnostics"] for r in rows], DIAGNOSTIC_FIELDS)
    out["cost"] = summarise([r["cost"] for r in rows], tuple(first["cost"]))
    return out


def csv_cells(fields_summary: Dict, fields: Sequence[str]) -> str:
    """``mean,std`` pairs of ``fields`` in order, six decimals."""
    return ",".join(f"{fields_summary[f]['mean']:.6f},{fields_summary[f]['std']:.6f}" for f in fields)


def write_tables(directory: Path, summary: Dict) -> None:
    """``agreement.csv``, ``quality.csv`` and ``solvers.csv``: mean and standard deviation over seeds."""
    head = ",".join(f"{f}_mean,{f}_std" for f in AGREEMENT_FIELDS)
    lines = [f"unit_kind,estimate,reference,{head}"]
    for kind, parts in summary.items():
        for estimate, refs in parts["agreement"].items():
            for ref, fields in refs.items():
                lines.append(f"{kind},{estimate},{ref},{csv_cells(fields, AGREEMENT_FIELDS)}")
        ceiling = csv_cells(parts["frozen_seed_to_seed"], AGREEMENT_FIELDS)
        lines.append(f"{kind},lgo_frozen_single_seed,lgo_frozen_other_seed,{ceiling}")
    (directory / "agreement.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    head = ",".join(f"{f}_mean,{f}_std" for f in QUALITY_FIELDS)
    lines = [f"unit_kind,category,method,{head}"]
    for kind, parts in summary.items():
        for category, methods in parts["quality"].items():
            lines.extend(f"{kind},{category},{m},{csv_cells(fields, QUALITY_FIELDS)}" for m, fields in methods.items())
    (directory / "quality.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    head = ",".join(f"{f}_mean,{f}_std" for f in SOLVER_FIELDS)
    lines = [f"unit_kind,solver,{head}"]
    for kind, parts in summary.items():
        lines.extend(f"{kind},{name},{csv_cells(fields, SOLVER_FIELDS)}" for name, fields in parts["solvers"].items())
    (directory / "solvers.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    parser.add_argument("--config", type=Path, default=Path("configs/influence_attribution.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
