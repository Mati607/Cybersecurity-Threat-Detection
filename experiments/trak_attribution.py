"""TRAK-style random-projection attribution, judged by the linear datamodeling score.

Milestone M3's last gradient-based method. On the corrupted benchmark and
the convex final-layer detector of ``configs/datamodeling_score.toml``, TRAK
estimates (:mod:`xpids.attribution.trak`) are computed for a grid of
projection dimensions and ensemble sizes, plus ablations of a primary
setting fixed in the configuration before the run: without TRAK's ``1 - p``
re-weighting, with the logistic regression's curvature in place of TRAK's
uniform Gram matrix, and at other dampings. The ensemble is the explained
detector plus classifier-only refits that share its token embedding, with
classifier seeds that no other part of the comparison uses.

Every estimate, including those of 2026-12-18, is then judged on the same
held-out subsets as on 2026-12-18: the same subset design (same seed), the
same evaluation rows and the same refit seeds, so the earlier estimates'
LDS values are reproduced exactly and TRAK is placed among them. Also
recorded: agreement with the 3-seed leave-group-out reference, ranking
quality against the planted contamination and poisoning, cost per unit, and
a removal-and-retrain curve for the primary setting. The linear datamodel of
2026-12-18 is not refitted (it needs the 60 fitting subsets).

All results are on the synthetic benchmark.

Run: ``python -m experiments.trak_attribution --config configs/trak_attribution.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import time
import tomllib
from pathlib import Path
from typing import Dict, List, Sequence

from experiments.baseline_detectors import summarise
from experiments.datamodeling_score import LDS_FIELDS, REFERENCE, SeedContext, estimates_for
from experiments.final_layer_reference import detection
from experiments.flash_detector import DetectorSpec
from experiments.influence_attribution import csv_cells
from experiments.leave_group_out import QUALITY_FIELDS, GroundTruthSets, judge
from experiments.tracin_attribution import AGREEMENT_FIELDS
from xpids.attribution import Aggregate, AttributionMatrix, agreement, units_containing
from xpids.attribution.datamodels import matrix_lds, sample_subsets, subset_outputs
from xpids.attribution.removal import full_scores, ranked_units, removal_curve
from xpids.attribution.trak import GramWeighting, TrakConfig, TrakEnsemble, trak
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark


def trak_configs(settings: Dict) -> List[TrakConfig]:
    """The grid of projection dimensions and ensemble sizes, then the primary setting's ablations."""
    grid = [TrakConfig(projection_dim=k, models=m) for k in settings["projection_dims"] for m in settings["models"]]
    primary = primary_config(settings)
    ablations = [TrakConfig(primary.projection_dim, primary.models, reweight=False)]
    ablations.append(TrakConfig(primary.projection_dim, primary.models, gram=GramWeighting.FISHER))
    ablations.extend(
        TrakConfig(primary.projection_dim, primary.models, damping=d) for d in settings["ablation_dampings"]
    )
    names = {c.name() for c in grid}
    return grid + [c for c in ablations if c.name() not in names]


def primary_config(settings: Dict) -> TrakConfig:
    """The setting chosen before the run for the removal curve and the headline comparison."""
    primary = settings["primary"]
    return TrakConfig(projection_dim=primary["projection_dim"], models=primary["models"])


def fit_ensemble(ctx: SeedContext, size: int) -> TrakEnsemble:
    """The explained detector plus ``size - 1`` classifier-only refits with the TRAK seed offsets, timed."""
    detectors, seconds = [ctx.detector], [0.0]
    labels = ctx.bench.observed_train_labels()
    for seed in ctx.seeds("trak_seed_offsets")[: size - 1]:
        started = time.perf_counter()
        detectors.append(ctx.factory(seed)().fit(ctx.bench.train, labels))
        seconds.append(time.perf_counter() - started)
    if len(detectors) < size:
        raise ValueError(f"need {size - 1} TRAK seed offsets, got {len(detectors) - 1}")
    return TrakEnsemble(tuple(detectors), tuple(seconds))


def trak_estimates(ctx: SeedContext, configs: Sequence[TrakConfig]) -> Dict[str, AttributionMatrix]:
    """Every configured TRAK estimate for the context's detector, units and targets."""
    ensemble = fit_ensemble(ctx, max(c.models for c in configs))
    bench = ctx.bench
    observed = bench.observed_train_labels()
    return trak(ensemble, bench.train, observed, bench.test, ctx.targets, ctx.units, configs)


def held_out_lds(ctx: SeedContext, fraction: float, estimates: Dict[str, AttributionMatrix]) -> Dict:
    """LDS of every estimate on the 2026-12-18 evaluation subsets for one kept fraction."""
    counts = ctx.settings["subsets"]
    ids = tuple(u.unit_id for u in ctx.units)
    design = sample_subsets(ids, fraction, counts["fit"] + counts["evaluate"], seed=ctx.seed)
    held = design.rows(range(counts["fit"], len(design)))
    bench = ctx.bench
    outputs = subset_outputs(
        ctx.factory, ctx.seeds("subset_seed_offsets"), bench.train, ctx.labels, bench.test, ctx.targets, ctx.units, held
    )
    return {
        "kept": held.kept,
        "subset_seconds": round(outputs.seconds, 3),
        "seed_lds": outputs.seed_lds().to_dict(),
        "lds": {name: matrix_lds(m, outputs).to_dict() for name, m in estimates.items()},
    }


def primary_curve(ctx: SeedContext, name: str, matrix: AttributionMatrix) -> Dict:
    """Removal-and-retrain curve of the primary TRAK ranking, with the 2026-12-18 curve seeds."""
    seeds = ctx.seeds("curve_seed_offsets")
    bench, ks = ctx.bench, ctx.settings["curve_ks"]
    full = full_scores(ctx.factory, seeds, bench.train, ctx.labels, bench.test, ctx.targets)
    ranking = ranked_units(matrix.unit_scores(Aggregate.MEAN), ctx.units)
    curve = removal_curve(
        ctx.factory, seeds, bench.train, ctx.labels, bench.test, ctx.targets, ctx.units, ranking, ks, full, matrix
    )
    contaminated = units_containing(ctx.units, GroundTruthSets.of(bench).contaminated)
    removed = [sum(u in contaminated for u in ranking[:k]) for k in ks]
    return {"ranking": name, "full_mean_score": full.tolist(), **curve.to_dict(), "contaminated_removed": removed}


def seconds_per_unit(matrix: AttributionMatrix) -> float:
    """Mean time per unit recorded in ``matrix``."""
    return sum(matrix.refit_seconds) / max(len(matrix.refit_seconds), 1)


def run_seed(spec: DetectorSpec, bench: Benchmark, settings: Dict) -> Dict:
    """One benchmark: every estimate, TRAK's grid, held-out LDS, agreement, quality, cost and the primary curve."""
    ctx = SeedContext(spec, bench, settings)
    estimates = estimates_for(ctx)
    configs = trak_configs(settings)
    estimates.update(trak_estimates(ctx, configs))
    reference = estimates[REFERENCE]
    k = settings["top_k"]
    methods = {name: m.unit_scores(Aggregate.MEAN) for name, m in estimates.items()}
    primary = primary_config(settings).name()
    return {
        "seed": ctx.seed,
        "units": len(ctx.units),
        "targets": len(ctx.targets),
        "detection": detection(ctx.detector, bench),
        "trak_configs": [c.name() for c in configs],
        "fractions": {f"{f:g}": held_out_lds(ctx, f, estimates) for f in settings["fractions"]},
        "agreement": {n: agreement(m, reference, k).to_dict() for n, m in estimates.items() if n != REFERENCE},
        "quality": judge(methods, ctx.units, GroundTruthSets.of(bench)),
        "seconds_per_unit": {n: seconds_per_unit(m) for n, m in estimates.items()},
        "removal": primary_curve(ctx, primary, estimates[primary]),
    }


def summary_for(per_seed: List[Dict]) -> Dict:
    """Mean and spread over seeds of the LDS, agreement, quality, cost and removal-curve points."""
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
    out["seconds_per_unit"] = summarise([r["seconds_per_unit"] for r in per_seed], tuple(first["seconds_per_unit"]))
    ks = tuple(map(str, first["removal"]["ks"]))
    out["removal"] = {
        field: summarise([dict(zip(ks, r["removal"][field])) for r in per_seed], ks)
        for field in ("shifts", "predicted", "contaminated_removed")
    }
    return out


def write_tables(directory: Path, summary: Dict, trak_names: Sequence[str]) -> None:
    """``lds.csv`` for every estimate and ``trak.csv`` with each TRAK setting's LDS, agreement, quality and cost."""
    lines = ["fraction,estimate,lds_mean,lds_std,lds_aggregate_mean,lds_aggregate_std"]
    for fraction, part in summary["fractions"].items():
        lines.append(f"{fraction},seed_to_seed,{csv_cells(part['seed_lds'], LDS_FIELDS)}")
        lines.extend(f"{fraction},{name},{csv_cells(f, LDS_FIELDS)}" for name, f in part["lds"].items())
    (directory / "lds.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fractions = list(summary["fractions"])
    columns = [f"lds{f}_{stat}" for f in fractions for stat in ("mean", "std")]
    columns += ["pearson_mean", "pearson_std", "contaminated_ap_mean", "contaminated_ap_std", "seconds_per_unit_mean"]
    lines = ["estimate," + ",".join(columns)]
    for name in trak_names:
        values = [summary["fractions"][f]["lds"][name]["mean"][stat] for f in fractions for stat in ("mean", "std")]
        pearson = summary["agreement"][name]["pearson"]
        ap = summary["quality"]["contaminated"][name]["average_precision"]
        values += [pearson["mean"], pearson["std"], ap["mean"], ap["std"], summary["seconds_per_unit"][name]["mean"]]
        lines.append(name + "," + ",".join(f"{v:.6f}" for v in values))
    (directory / "trak.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    write_tables(out, summary, per_seed[0]["trak_configs"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/trak_attribution.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
