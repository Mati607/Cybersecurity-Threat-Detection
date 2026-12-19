"""Linear datamodeling score and removal-and-retrain curves for the attribution estimates.

Until 2026-12-17, milestone M4 judged every estimate by its agreement with
leave-group-out retraining, one unit at a time, against a reference whose
deltas are mostly within retraining noise. This experiment asks two
different questions of the same estimates, on the corrupted benchmark and
the convex final-layer detector of ``configs/whole_classifier_influence.toml``:

* Do they predict the effect of removing many units at once? For random
  subsets of the process trees that keep a fixed fraction of them, the
  classifier is refitted (embedding fixed) with three seeds and each
  estimate's additive prediction is compared with the retrained scores by
  the linear datamodeling score (:mod:`xpids.attribution.datamodels`). The
  first subsets also fit a linear datamodel, evaluated on the rest. The
  seed-to-seed LDS of the retrained scores says how much of the ordering is
  reproducible at all.
* Does removing a ranking's top units move the malicious targets' scores?
  Removal-and-retrain curves (:mod:`xpids.attribution.removal`) for each
  estimate, a random ranking, and the planted contamination listed first.

Every comparison uses classifier seeds that none of the compared estimates
was computed with: the leave-group-out reference, the subset refits and the
removal curves each have their own seed offsets. All results are on the
synthetic benchmark.

Run: ``python -m experiments.datamodeling_score --config configs/datamodeling_score.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import tomllib
from pathlib import Path
from typing import Dict, List

import numpy as np

from experiments.baseline_detectors import summarise
from experiments.final_layer_reference import detection
from experiments.flash_detector import DetectorSpec
from experiments.influence_attribution import csv_cells
from experiments.leave_group_out import QUALITY_FIELDS, GroundTruthSets, judge
from experiments.tracin_attribution import AGREEMENT_FIELDS, frozen_factory
from experiments.whole_classifier_influence import comparison_estimates, whole_estimates
from xpids.attribution import (
    Aggregate,
    AttributionMatrix,
    TrainingUnit,
    UnitKind,
    agreement,
    labels_from,
    seed_averaged_leave_group_out,
    training_units,
    units_containing,
)
from xpids.attribution.datamodels import linear_datamodel, matrix_lds, sample_subsets, subset_outputs
from xpids.attribution.removal import full_scores, planted_first, ranked_units, removal_curve
from xpids.attribution.tracin import GraphInputs
from xpids.attribution.whole_classifier import curvature_system
from xpids.detectors import FlashDetector
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

REFERENCE = "lgo_frozen_avg"
SINGLE_SEED = "lgo_frozen_single"
RANDOM = "random"
PLANTED = "planted_first"
LDS_FIELDS = ("mean", "aggregate")


def datamodel_name(fraction: float) -> str:
    """Name of the linear datamodel fitted on subsets that keep ``fraction`` of the units."""
    return f"datamodel@{fraction:g}"


def random_matrix(reference: AttributionMatrix, seed: int) -> AttributionMatrix:
    """Standard normal deltas over the reference's units and targets: the chance-level estimate."""
    rng = np.random.default_rng(seed)
    return AttributionMatrix(
        reference.units, reference.targets, reference.baseline, rng.normal(size=reference.deltas.shape)
    )


class SeedContext:
    """Everything one benchmark seed's comparisons share: the fitted detector, units, targets and refit factory.

    Not responsible for: computing estimates or scoring them.
    """

    def __init__(self, spec: DetectorSpec, bench: Benchmark, settings: Dict) -> None:
        self.bench = bench
        self.settings = settings
        self.seed = bench.config.seed
        self.config = spec.flash_config(self.seed)
        observed = bench.observed_train_labels()
        self.detector = FlashDetector(self.config, spec.name, settings["checkpoint_every"]).fit(bench.train, observed)
        self.labels = labels_from(dict(zip(bench.train.node_order(), observed)))
        self.units: List[TrainingUnit] = training_units(bench.train, UnitKind(settings["unit_kind"]))
        self.targets = sorted(bench.truth.malicious_processes(Split.TEST))
        self.factory = frozen_factory(self.config, self.detector.embedding)

    def seeds(self, key: str) -> List[int]:
        """Classifier seeds for one purpose: the benchmark seed plus that purpose's offsets."""
        return [self.seed + offset for offset in self.settings[key]]


def estimates_for(ctx: SeedContext) -> Dict[str, AttributionMatrix]:
    """Every attribution estimate compared today, including the retraining references and a random one."""
    system = curvature_system(
        ctx.detector.classifier, GraphInputs.of(ctx.detector, ctx.bench.train, ctx.bench.observed_train_labels())
    )
    out = whole_estimates(ctx.detector, ctx.bench, ctx.targets, ctx.units, system, ctx.settings["dampings"])
    out.update(comparison_estimates(ctx.detector, ctx.bench, ctx.targets, ctx.units))
    reference = seed_averaged_leave_group_out(
        ctx.factory,
        ctx.seeds("reference_seed_offsets"),
        ctx.bench.train,
        ctx.labels,
        ctx.bench.test,
        ctx.targets,
        ctx.units,
    )
    out[REFERENCE] = reference.mean
    out[SINGLE_SEED] = reference.per_seed[0]
    out[RANDOM] = random_matrix(reference.mean, ctx.seed)
    return out


def lds_for_fraction(ctx: SeedContext, fraction: float, estimates: Dict[str, AttributionMatrix]) -> Dict:
    """Subset refits for one kept fraction: a fitted datamodel and every estimate's LDS on the held-out subsets."""
    counts = ctx.settings["subsets"]
    ids = tuple(u.unit_id for u in ctx.units)
    design = sample_subsets(ids, fraction, counts["fit"] + counts["evaluate"], seed=ctx.seed)
    outputs = subset_outputs(
        ctx.factory,
        ctx.seeds("subset_seed_offsets"),
        ctx.bench.train,
        ctx.labels,
        ctx.bench.test,
        ctx.targets,
        ctx.units,
        design,
    )
    fitted = outputs.rows(range(counts["fit"]))
    held_out = outputs.rows(range(counts["fit"], len(design)))
    datamodel, fit = linear_datamodel(fitted, ctx.settings["ridges"])
    scored = dict(estimates, **{datamodel_name(fraction): datamodel})
    return {
        "kept": design.kept,
        "subset_seconds": round(outputs.seconds, 3),
        "seed_lds": held_out.seed_lds().to_dict(),
        "lds": {name: matrix_lds(m, held_out).to_dict() for name, m in scored.items()},
        "datamodel_ridge": fit.ridge.tolist(),
        "datamodel": datamodel,
    }


def curves_for(ctx: SeedContext, estimates: Dict[str, AttributionMatrix]) -> Dict:
    """Removal-and-retrain curves for the configured rankings, a random ranking and the planted contamination."""
    seeds = ctx.seeds("curve_seed_offsets")
    bench, ks = ctx.bench, ctx.settings["curve_ks"]
    full = full_scores(ctx.factory, seeds, bench.train, ctx.labels, bench.test, ctx.targets)
    contaminated = units_containing(ctx.units, GroundTruthSets.of(bench).contaminated)
    rankings = {
        name: ranked_units(estimates[name].unit_scores(Aggregate.MEAN), ctx.units)
        for name in ctx.settings["curve_methods"]
    }
    rankings[PLANTED] = planted_first(contaminated, ctx.units, ctx.seed)
    curves = {}
    for name, ranking in rankings.items():
        matrix = estimates.get(name) if name != RANDOM else None
        curve = removal_curve(
            ctx.factory, seeds, bench.train, ctx.labels, bench.test, ctx.targets, ctx.units, ranking, ks, full, matrix
        )
        curves[name] = dict(
            curve.to_dict(), contaminated_removed=[sum(u in contaminated for u in ranking[:k]) for k in ks]
        )
    return {"full_mean_score": full.tolist(), "contaminated_units": len(contaminated), "curves": curves}


def run_seed(spec: DetectorSpec, bench: Benchmark, settings: Dict) -> Dict:
    """One benchmark: estimates, LDS per kept fraction, agreement and quality of the datamodels, removal curves."""
    ctx = SeedContext(spec, bench, settings)
    estimates = estimates_for(ctx)
    fractions = {f"{f:g}": lds_for_fraction(ctx, f, estimates) for f in settings["fractions"]}
    for fraction, part in fractions.items():
        estimates[datamodel_name(float(fraction))] = part.pop("datamodel")
    reference = estimates[REFERENCE]
    k = settings["top_k"]
    methods = {name: m.unit_scores(Aggregate.MEAN) for name, m in estimates.items()}
    return {
        "seed": ctx.seed,
        "units": len(ctx.units),
        "targets": len(ctx.targets),
        "detection": detection(ctx.detector, bench),
        "fractions": fractions,
        "agreement": {n: agreement(m, reference, k).to_dict() for n, m in estimates.items() if n != REFERENCE},
        "quality": judge(methods, ctx.units, GroundTruthSets.of(bench)),
        "removal": curves_for(ctx, estimates),
    }


def summary_for(per_seed: List[Dict]) -> Dict:
    """Mean and spread over seeds of the LDS, agreement, quality and removal-curve points."""
    first = per_seed[0]
    out: Dict = {"detection": summarise([r["detection"] for r in per_seed], tuple(first["detection"])), "fractions": {}}
    for fraction, part in first["fractions"].items():
        rows = [r["fractions"][fraction] for r in per_seed]
        out["fractions"][fraction] = {
            "kept": part["kept"],
            "seed_lds": summarise([r["seed_lds"] for r in rows], LDS_FIELDS),
            "lds": {name: summarise([r["lds"][name] for r in rows], LDS_FIELDS) for name in part["lds"]},
        }
    out["agreement"] = {
        n: summarise([r["agreement"][n] for r in per_seed], AGREEMENT_FIELDS) for n in first["agreement"]
    }
    out["quality"] = {
        c: {m: summarise([r["quality"][c][m] for r in per_seed], QUALITY_FIELDS) for m in ms}
        for c, ms in first["quality"].items()
    }
    ks = first["removal"]["curves"][PLANTED]["ks"]
    out["removal"] = {
        name: {
            field: summarise(
                [dict(zip(map(str, ks), r["removal"]["curves"][name][field])) for r in per_seed], tuple(map(str, ks))
            )
            for field in ("shifts", "predicted", "contaminated_removed")
        }
        for name in first["removal"]["curves"]
    }
    return out


def write_tables(directory: Path, summary: Dict) -> None:
    """``lds.csv`` and ``removal.csv``: mean and standard deviation over seeds."""
    lines = ["fraction,estimate,lds_mean,lds_std,lds_aggregate_mean,lds_aggregate_std"]
    for fraction, part in summary["fractions"].items():
        lines.append(f"{fraction},seed_to_seed,{csv_cells(part['seed_lds'], LDS_FIELDS)}")
        lines.extend(f"{fraction},{name},{csv_cells(f, LDS_FIELDS)}" for name, f in part["lds"].items())
    (directory / "lds.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = ["ranking,k,shift_mean,shift_std,predicted_mean,predicted_std,contaminated_removed_mean"]
    for name, fields in summary["removal"].items():
        for k in fields["shifts"]:
            s, p, c = fields["shifts"][k], fields["predicted"][k], fields["contaminated_removed"][k]
            lines.append(f"{name},{k},{s['mean']:.6f},{s['std']:.6f},{p['mean']:.6f},{p['std']:.6f},{c['mean']:.3f}")
    (directory / "removal.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path) -> Path:
    """Run every seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    detector = DetectorSpec.parse(spec["detector"]["name"], {k: v for k, v in spec["detector"].items() if k != "name"})
    settings = spec["attribution"]
    per_seed = [
        run_seed(detector, generate_benchmark(BenchmarkConfig(seed=seed, **spec["base"])), settings)
        for seed in spec["seeds"]
    ]
    summary = summary_for(per_seed)
    metrics = {"per_seed": per_seed, "summary": summary, "note": "synthetic benchmark; no real data"}
    script = Path(__file__).read_bytes()
    out = recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_tables(out, summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/datamodeling_score.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
