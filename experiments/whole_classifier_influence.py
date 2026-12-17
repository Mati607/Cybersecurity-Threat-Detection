"""Influence functions over every classifier parameter, against leave-group-out retraining.

On 2026-12-16 influence functions on the classifier's final layer reproduced
an exact re-optimisation of that layer almost perfectly, but that
re-optimisation agreed with leave-group-out retraining of the whole
classifier only at about 0.48 (process trees): the restriction to the final
layer was the bottleneck. This experiment lifts it. For every seed it
generates the corrupted benchmark of ``configs/final_layer_reference.toml``,
fits the convex final-layer ablation with TracIn checkpoints, and compares
estimates that all see the whole classifier with the token embedding fixed:

* whole-classifier influence (:mod:`xpids.attribution.whole_classifier`)
  with the central-difference Hessian (shifted to be positive
  semi-definite) or the Gauss-Newton matrix, at several dampings, with unit
  gradients corrected for re-weighting the remaining loss terms to a mean,
  and at damping 0 also without that correction;
* final-layer influence at damping 0 (:mod:`xpids.attribution.influence`),
  the best final-layer estimate on 2026-12-16, for a same-run comparison;
* TracIn (:mod:`xpids.attribution.tracin`), which had not been run on this
  ablation;

against the same reference: leave-group-out retraining of the classifier
with the embedding fixed, averaged over three classifier seeds. Every
estimate is taken at the Adam-trained parameters. The experiment also
records the curvature spectra, the distance from a stationary point, and the
first layer's scale diagnostics, which show why there is no stationary point
to take the estimates at (see the lab notebook, 2026-12-17). All results are
on the synthetic benchmark.

Run: ``python -m experiments.whole_classifier_influence --config configs/whole_classifier_influence.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import time
import tomllib
from pathlib import Path
from typing import Dict, List, Sequence

from experiments.baseline_detectors import summarise
from experiments.final_layer_reference import detection, summarise_nested
from experiments.flash_detector import DetectorSpec
from experiments.influence_attribution import csv_cells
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
    tracin,
    training_units,
)
from xpids.attribution.tracin import GraphInputs
from xpids.attribution.whole_classifier import (
    Curvature,
    CurvatureSystem,
    curvature_system,
    layer_scale,
    whole_classifier_influence,
)
from xpids.detectors import FlashDetector
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

REFERENCE = "lgo_frozen_avg"
SCALE_FIELDS = ("parameter_norm", "gradient_norm", "cosine", "stationarity_gap")
CURVATURE_FIELDS = (
    "min_eigenvalue",
    "max_eigenvalue",
    "negative_eigenvalues",
    "gradient_norm",
    "stationarity_gap",
)


def estimate_name(curvature: Curvature, damping: float, renormalised: bool) -> str:
    """Name of a whole-classifier estimate, for example ``whole_hessian@0.001`` or ``whole_gauss_newton_plain@0``."""
    suffix = "" if renormalised else "_plain"
    return f"whole_{curvature.value}{suffix}@{damping:g}"


def whole_estimates(
    detector: FlashDetector,
    bench: Benchmark,
    targets: Sequence[str],
    units: Sequence[TrainingUnit],
    system: CurvatureSystem,
    dampings: Sequence[float],
) -> Dict[str, AttributionMatrix]:
    """Every whole-classifier influence matrix: renormalised at every damping, plain at damping 0."""
    observed = bench.observed_train_labels()
    out: Dict[str, AttributionMatrix] = {}
    for renormalised, grid in ((True, dampings), (False, [0.0])):
        matrices = whole_classifier_influence(
            detector, bench.train, observed, bench.test, targets, units, system, grid, renormalised
        )
        out.update({estimate_name(c, d, renormalised): m for (c, d), m in matrices.items()})
    return out


def comparison_estimates(
    detector: FlashDetector, bench: Benchmark, targets: Sequence[str], units: Sequence[TrainingUnit]
) -> Dict[str, AttributionMatrix]:
    """Final-layer influence at damping 0 and the three TracIn variants."""
    observed = bench.observed_train_labels()
    final = last_layer_influence(detector, bench.train, observed, bench.test, targets, units, InfluenceConfig(0.0))
    out = {"final_layer_influence@0": final.matrices[InfluenceVariant.INFLUENCE]}
    traced = tracin(detector, bench.train, observed, bench.test, targets, units)
    out.update({variant.value: matrix for variant, matrix in traced.items()})
    return out


def per_unit_seconds(matrix: AttributionMatrix) -> float:
    """Mean time per unit recorded in ``matrix``."""
    return sum(matrix.refit_seconds) / max(len(matrix.refit_seconds), 1)


def run_kind(
    detector: FlashDetector, bench: Benchmark, kind: UnitKind, system: CurvatureSystem, settings: Dict, config
) -> Dict:
    """Every estimate for one unit kind, the reference, their agreement, ranking quality and cost."""
    seed = bench.config.seed
    units = training_units(bench.train, kind)
    targets = sorted(bench.truth.malicious_processes(Split.TEST))
    estimates = whole_estimates(detector, bench, targets, units, system, settings["dampings"])
    estimates.update(comparison_estimates(detector, bench, targets, units))
    started = time.perf_counter()
    labels = labels_from(dict(zip(bench.train.node_order(), bench.observed_train_labels())))
    frozen = seed_averaged_leave_group_out(
        frozen_factory(config, detector.embedding),
        [seed + offset for offset in settings["frozen_seed_offsets"]],
        bench.train,
        labels,
        bench.test,
        targets,
        units,
    )
    reference_seconds = time.perf_counter() - started
    k = settings["top_k"]
    methods = {name: m.unit_scores(Aggregate.MEAN) for name, m in estimates.items()}
    methods[REFERENCE] = frozen.mean.unit_scores(Aggregate.MEAN)
    methods["random"] = random_scores(units, seed)
    cost = {name: round(per_unit_seconds(m), 6) for name, m in estimates.items()}
    cost[REFERENCE] = round(reference_seconds / max(len(units), 1), 6)
    return {
        "units": len(units),
        "targets": len(targets),
        "agreement": {name: agreement(m, frozen.mean, k).to_dict() for name, m in estimates.items()},
        "quality": judge(methods, units, GroundTruthSets.of(bench)),
        "seconds_per_unit": cost,
        "reference_fraction_resolved": frozen.fraction_resolved(),
    }


def run_seed(spec: DetectorSpec, bench: Benchmark, kinds: List[UnitKind], settings: Dict) -> Dict:
    """One benchmark: fit, diagnose the curvature and the first layer, then every unit kind."""
    observed = bench.observed_train_labels()
    config = spec.flash_config(bench.config.seed)
    detector = FlashDetector(config, spec.name, settings["checkpoint_every"]).fit(bench.train, observed)
    inputs = GraphInputs.of(detector, bench.train, observed)
    system = curvature_system(detector.classifier, inputs)
    return {
        "seed": bench.config.seed,
        "detection": detection(detector, bench),
        "first_layer_scale": layer_scale(detector.classifier, inputs).to_dict(),
        "curvature": {c.value: system.diagnostics[c].to_dict() for c in Curvature},
        "curvature_seconds": {c.value: round(system.seconds[c], 4) for c in Curvature},
        "kinds": {k.value: run_kind(detector, bench, k, system, settings, config) for k in kinds},
    }


def summary_for(per_seed: List[Dict], kinds: Sequence[str]) -> Dict:
    """Mean and spread over seeds of every recorded quantity."""
    out: Dict = {
        "detection": summarise([r["detection"] for r in per_seed], tuple(per_seed[0]["detection"])),
        "first_layer_scale": summarise_nested([r["first_layer_scale"] for r in per_seed], SCALE_FIELDS),
        "curvature": {
            c.value: summarise_nested([r["curvature"][c.value] for r in per_seed], CURVATURE_FIELDS) for c in Curvature
        },
        "curvature_seconds": summarise([r["curvature_seconds"] for r in per_seed], tuple(c.value for c in Curvature)),
        "kinds": {},
    }
    for kind in kinds:
        rows = [r["kinds"][kind] for r in per_seed]
        first = rows[0]
        out["kinds"][kind] = {
            "agreement": {
                name: summarise([r["agreement"][name] for r in rows], AGREEMENT_FIELDS) for name in first["agreement"]
            },
            "quality": {
                category: {m: summarise([r["quality"][category][m] for r in rows], QUALITY_FIELDS) for m in methods}
                for category, methods in first["quality"].items()
            },
            "seconds_per_unit": summarise([r["seconds_per_unit"] for r in rows], tuple(first["seconds_per_unit"])),
            "reference_fraction_resolved": summarise(
                [{"fraction": r["reference_fraction_resolved"]} for r in rows], ("fraction",)
            )["fraction"],
        }
    return out


def write_tables(directory: Path, summary: Dict) -> None:
    """``agreement.csv`` and ``quality.csv``: mean and standard deviation over seeds."""
    head = ",".join(f"{f}_mean,{f}_std" for f in AGREEMENT_FIELDS)
    lines = [f"unit_kind,estimate,reference,{head}"]
    for kind, parts in summary["kinds"].items():
        lines.extend(
            f"{kind},{name},{REFERENCE},{csv_cells(f, AGREEMENT_FIELDS)}" for name, f in parts["agreement"].items()
        )
    (directory / "agreement.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    head = ",".join(f"{f}_mean,{f}_std" for f in QUALITY_FIELDS)
    lines = [f"unit_kind,category,method,{head}"]
    for kind, parts in summary["kinds"].items():
        for category, methods in parts["quality"].items():
            lines.extend(f"{kind},{category},{m},{csv_cells(f, QUALITY_FIELDS)}" for m, f in methods.items())
    (directory / "quality.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path) -> Path:
    """Run every seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    detector = DetectorSpec.parse(spec["detector"]["name"], {k: v for k, v in spec["detector"].items() if k != "name"})
    settings = spec["attribution"]
    kinds = [UnitKind(k) for k in settings["unit_kinds"]]
    per_seed = [
        run_seed(detector, generate_benchmark(BenchmarkConfig(seed=seed, **spec["base"])), kinds, settings)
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
    parser.add_argument("--config", type=Path, default=Path("configs/whole_classifier_influence.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
