"""Stationary final layers and an exact final-layer reference for influence functions.

The 2026-12-15 experiment found final-layer influence functions far from
leave-group-out retraining, with the classifier far from a stationary point.
For every seed this experiment generates the corrupted benchmark of
``configs/influence_attribution.toml`` and fits two FLASH-style detectors
that differ only in the final layer:

* ``normalised``: the notebooks' layer (L2-normalised output, two
  softmaxes). The experiment measures its scale invariance
  (:func:`xpids.attribution.reoptimise.scale_diagnostics`) and runs the
  Newton descent of :func:`~xpids.attribution.reoptimise.stationary_classifier`
  to see whether the unregularised loss has a stationary direction, recording
  how close the node outputs come to the normalisation singularity.
* ``convex``: the ablation ``normalize_output=False, double_softmax=False``,
  whose final layer is multinomial logistic regression with weight decay. Its
  final layer is re-optimised to the unique stationary point, and the
  experiment compares influence functions, the Newton step and representer
  points, computed both at the Adam-trained parameters and at the stationary
  point, with two references: the exact final-layer reference
  (:func:`~xpids.attribution.reoptimise.final_layer_leave_group_out`), and
  leave-group-out retraining of the whole classifier with the token
  embedding fixed, averaged over three classifier seeds, as on 2026-12-14
  and 2026-12-15.

Detection quality (process ROC AUC and average precision on the test window)
is recorded for every model, so that the ablation's cost in detection is
visible. All results are on the synthetic benchmark.

Run: ``python -m experiments.final_layer_reference --config configs/final_layer_reference.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import time
import tomllib
from pathlib import Path
from typing import Dict, List, Sequence

from experiments.baseline_detectors import summarise
from experiments.flash_detector import DetectorSpec
from experiments.influence_attribution import csv_cells, damping_label
from experiments.leave_group_out import QUALITY_FIELDS, GroundTruthSets, judge
from experiments.tracin_attribution import AGREEMENT_FIELDS, frozen_factory
from xpids.attribution import (
    Aggregate,
    AttributionMatrix,
    InfluenceConfig,
    InfluenceVariant,
    TrainingUnit,
    UnitKind,
    agreement,
    labels_from,
    last_layer_influence,
    random_scores,
    seed_averaged_leave_group_out,
    training_units,
)
from xpids.attribution.reoptimise import (
    NewtonConfig,
    final_layer_leave_group_out,
    output_norm_ratio,
    scale_diagnostics,
    stationary_detector,
)
from xpids.attribution.tracin import GraphInputs
from xpids.detectors import FlashDetector
from xpids.evaluation import evaluate_scores
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

REFERENCES = ("final_layer_exact", "lgo_frozen_avg")
DETECTION_FIELDS = ("process_roc_auc", "process_average_precision")
SCALE_FIELDS = ("theta_norm", "loss_gradient_norm", "scaled_gradient", "cosine", "stationarity_gap")
TRACE_FIELDS = ("iterations", "objective", "gradient_norm", "converged")
POINTS = ("trained", "stationary")


def detection(detector: FlashDetector, bench: Benchmark) -> Dict[str, float]:
    """Threshold-free process-level detection quality on the test window."""
    report = evaluate_scores(detector.name, bench, detector.score_by_node(bench.test), 0.5).to_dict()
    return {field: report[field] for field in DETECTION_FIELDS}


def newton_config(settings: Dict) -> NewtonConfig:
    """The optimiser settings of the config's ``[newton]`` table."""
    return NewtonConfig(**settings["newton"])


def normalised_model(spec: DetectorSpec, bench: Benchmark, settings: Dict) -> Dict:
    """Scale invariance of the notebooks' final layer and the outcome of descending its unregularised loss."""
    observed = bench.observed_train_labels()
    detector = FlashDetector(spec.flash_config(bench.config.seed), spec.name).fit(bench.train, observed)
    inputs = GraphInputs.of(detector, bench.train, observed)
    started = time.perf_counter()
    descended, trace = stationary_detector(detector, bench.train, observed, newton_config(settings))
    return {
        "detection": {"trained": detection(detector, bench), "descended": detection(descended, bench)},
        "scale": {
            "trained": scale_diagnostics(detector.classifier, inputs).to_dict(),
            "descended": scale_diagnostics(descended.classifier, inputs).to_dict(),
        },
        "output_norm_ratio": {
            "trained": output_norm_ratio(detector.classifier, inputs),
            "descended": output_norm_ratio(descended.classifier, inputs),
        },
        "descent": {**trace.to_dict(), "seconds": round(time.perf_counter() - started, 4)},
    }


def influence_at(
    detector: FlashDetector,
    bench: Benchmark,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    dampings: Sequence[float],
    point: str,
) -> Dict:
    """Influence, Newton and representer matrices of one fitted detector, keyed ``<point>:<estimate>``."""
    observed = bench.observed_train_labels()
    matrices: Dict[str, AttributionMatrix] = {}
    diagnostics: Dict = {}
    for damping in dampings:
        result = last_layer_influence(
            detector, bench.train, observed, bench.test, targets, units, InfluenceConfig(damping)
        )
        diagnostics = {k: v for k, v in result.diagnostics.to_dict().items() if k != "damping"}
        for variant in (InfluenceVariant.INFLUENCE, InfluenceVariant.NEWTON):
            matrices[f"{point}:{damping_label(variant, damping)}"] = result.matrices[variant]
        matrices[f"{point}:{InfluenceVariant.REPRESENTER.value}"] = result.matrices[InfluenceVariant.REPRESENTER]
    return {"matrices": matrices, "diagnostics": diagnostics}


def convex_kind(detectors: Dict[str, FlashDetector], bench: Benchmark, kind: UnitKind, settings: Dict, config) -> Dict:
    """Estimates at both points, both references, their agreement, ranking quality and cost for one unit kind."""
    seed = bench.config.seed
    units = training_units(bench.train, kind)
    targets = sorted(bench.truth.malicious_processes(Split.TEST))
    observed = bench.observed_train_labels()
    estimates: Dict[str, AttributionMatrix] = {}
    diagnostics: Dict = {}
    for point in POINTS:
        part = influence_at(detectors[point], bench, targets, units, settings["dampings"], point)
        estimates.update(part["matrices"])
        diagnostics[point] = part["diagnostics"]
    started = time.perf_counter()
    exact = final_layer_leave_group_out(
        detectors["stationary"], bench.train, observed, bench.test, targets, units, newton_config(settings)
    )
    exact_seconds = time.perf_counter() - started
    started = time.perf_counter()
    labels = labels_from(dict(zip(bench.train.node_order(), observed)))
    frozen = seed_averaged_leave_group_out(
        frozen_factory(config, detectors["trained"].embedding),
        [seed + offset for offset in settings["frozen_seed_offsets"]],
        bench.train,
        labels,
        bench.test,
        targets,
        units,
    )
    frozen_seconds = time.perf_counter() - started
    references = {"final_layer_exact": exact.matrix, "lgo_frozen_avg": frozen.mean}
    k = settings["top_k"]
    compared = {**estimates, "final_layer_exact": exact.matrix}
    methods = {name: m.unit_scores(Aggregate.MEAN) for name, m in {**estimates, **references}.items()}
    methods["random"] = random_scores(units, seed)
    return {
        "units": len(units),
        "targets": len(targets),
        "diagnostics": diagnostics,
        "exact_reference": exact.summary(),
        "cost": {
            "final_layer_exact_seconds": round(exact_seconds, 4),
            "lgo_frozen_seconds": round(frozen_seconds, 4),
        },
        "agreement": {
            name: {ref: agreement(matrix, references[ref], k).to_dict() for ref in REFERENCES if ref != name}
            for name, matrix in compared.items()
        },
        "quality": judge(methods, units, GroundTruthSets.of(bench)),
    }


def convex_model(spec: DetectorSpec, bench: Benchmark, kinds: List[UnitKind], settings: Dict) -> Dict:
    """The convex ablation on one benchmark: stationary point, detection and every unit kind."""
    observed = bench.observed_train_labels()
    config = spec.flash_config(bench.config.seed)
    trained = FlashDetector(config, spec.name).fit(bench.train, observed)
    stationary, trace = stationary_detector(trained, bench.train, observed, newton_config(settings))
    inputs = GraphInputs.of(trained, bench.train, observed)
    detectors = {"trained": trained, "stationary": stationary}
    return {
        "detection": {point: detection(d, bench) for point, d in detectors.items()},
        "scale": {point: scale_diagnostics(d.classifier, inputs).to_dict() for point, d in detectors.items()},
        "stationary_trace": trace.to_dict(),
        "kinds": {k.value: convex_kind(detectors, bench, k, settings, config) for k in kinds},
    }


def run_seed(specs: Dict[str, DetectorSpec], bench: Benchmark, kinds: List[UnitKind], settings: Dict) -> Dict:
    """Both final layers on one benchmark."""
    return {
        "seed": bench.config.seed,
        "normalised": normalised_model(specs["normalised"], bench, settings),
        "convex": convex_model(specs["convex"], bench, kinds, settings),
    }


def summarise_nested(rows: List[Dict], fields: Sequence[str]) -> Dict:
    """:func:`summarise` with booleans counted as 0 or 1."""
    return summarise([{f: float(r[f]) for f in fields} for r in rows], fields)


def summary_for(per_seed: List[Dict], kinds: Sequence[str]) -> Dict:
    """Mean and spread over seeds of every recorded quantity."""
    norm = [r["normalised"] for r in per_seed]
    conv = [r["convex"] for r in per_seed]
    out: Dict = {
        "normalised": {
            "detection": {
                p: summarise([r["detection"][p] for r in norm], DETECTION_FIELDS) for p in ("trained", "descended")
            },
            "scale": {
                p: summarise_nested([r["scale"][p] for r in norm], SCALE_FIELDS) for p in ("trained", "descended")
            },
            "output_norm_ratio": {
                p: summarise([{"ratio": r["output_norm_ratio"][p]} for r in norm], ("ratio",))["ratio"]
                for p in ("trained", "descended")
            },
            "descent": summarise_nested([r["descent"] for r in norm], (*TRACE_FIELDS, "seconds")),
        },
        "convex": {
            "detection": {p: summarise([r["detection"][p] for r in conv], DETECTION_FIELDS) for p in POINTS},
            "scale": {p: summarise_nested([r["scale"][p] for r in conv], SCALE_FIELDS) for p in POINTS},
            "stationary_trace": summarise_nested([r["stationary_trace"] for r in conv], TRACE_FIELDS),
            "kinds": {},
        },
    }
    for kind in kinds:
        rows = [r["kinds"][kind] for r in conv]
        first = rows[0]
        part: Dict = {"agreement": {}, "quality": {}}
        for estimate, refs in first["agreement"].items():
            part["agreement"][estimate] = {
                ref: summarise([r["agreement"][estimate][ref] for r in rows], AGREEMENT_FIELDS) for ref in refs
            }
        for category, methods in first["quality"].items():
            part["quality"][category] = {
                m: summarise([r["quality"][category][m] for r in rows], QUALITY_FIELDS) for m in methods
            }
        part["diagnostics"] = {
            p: summarise([r["diagnostics"][p] for r in rows], tuple(first["diagnostics"][p])) for p in POINTS
        }
        part["exact_reference"] = summarise([r["exact_reference"] for r in rows], tuple(first["exact_reference"]))
        part["cost"] = summarise([r["cost"] for r in rows], tuple(first["cost"]))
        out["convex"]["kinds"][kind] = part
    return out


def write_tables(directory: Path, summary: Dict) -> None:
    """``agreement.csv`` and ``quality.csv`` of the convex ablation: mean and standard deviation over seeds."""
    head = ",".join(f"{f}_mean,{f}_std" for f in AGREEMENT_FIELDS)
    lines = [f"unit_kind,estimate,reference,{head}"]
    for kind, parts in summary["convex"]["kinds"].items():
        for estimate, refs in parts["agreement"].items():
            lines.extend(f"{kind},{estimate},{ref},{csv_cells(f, AGREEMENT_FIELDS)}" for ref, f in refs.items())
    (directory / "agreement.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    head = ",".join(f"{f}_mean,{f}_std" for f in QUALITY_FIELDS)
    lines = [f"unit_kind,category,method,{head}"]
    for kind, parts in summary["convex"]["kinds"].items():
        for category, methods in parts["quality"].items():
            lines.extend(f"{kind},{category},{m},{csv_cells(f, QUALITY_FIELDS)}" for m, f in methods.items())
    (directory / "quality.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path) -> Path:
    """Run every seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    specs = {name: DetectorSpec.parse(name, table) for name, table in spec["detectors"].items()}
    settings = spec["attribution"]
    kinds = [UnitKind(k) for k in settings["unit_kinds"]]
    per_seed = [
        run_seed(specs, generate_benchmark(BenchmarkConfig(seed=seed, **spec["base"])), kinds, settings)
        for seed in spec["seeds"]
    ]
    summary = summary_for(per_seed, [k.value for k in kinds])
    metrics = {"per_seed": per_seed, "summary": summary, "note": "synthetic benchmark; no real data"}
    script = Path(__file__).read_bytes()
    out = recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_tables(out, summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/final_layer_reference.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
