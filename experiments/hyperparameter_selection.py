"""Hyper-parameters of the cheap attribution estimates, chosen on fitting subsets and scored on held-out ones.

On 2026-12-19 TRAK's damping and projection dimension, and earlier the
dampings of influence functions, were compared on the same held-out subsets
their linear datamodeling score (LDS) was reported on, so the best values of
those grids were not fair results. This experiment separates the two roles,
on the benchmark, detector, units, subset design and refit seeds of
``configs/datamodeling_score.toml``:

* the first ``fit`` subsets of each kept fraction (the subsets the
  2026-12-18 linear datamodel was fitted on) are refitted and every setting
  of each estimate family is scored on them; :mod:`xpids.attribution.selection`
  picks one setting per family and benchmark seed, and one setting pooled
  over the seeds;
* the chosen settings are then scored on the last ``evaluate`` subsets, the
  same held-out subsets as on 2026-12-18 and 2026-12-19, next to the
  settings those runs reported and the estimates without hyper-parameters
  (the 3-seed leave-group-out reference, Adam-scaled TracIn, and the linear
  datamodel, whose ridge penalty is chosen by leave-one-out error on the
  fitting subsets alone).

The families are TRAK (projection dimension by ensemble size by damping),
whole-classifier influence with Gauss-Newton or Hessian curvature, and
final-layer influence (damping each). The selection criterion, the grids and
their tie-breaking order are fixed in the configuration before the run. The
best held-out setting is recorded only to measure the regret of the
selection. Bootstrap resamples of the fitting subsets show how stable each
choice is. All results are on the synthetic benchmark.

Run: ``python -m experiments.hyperparameter_selection --config configs/hyperparameter_selection.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import tomllib
from pathlib import Path
from typing import Dict, List, Sequence

from experiments.baseline_detectors import summarise
from experiments.datamodeling_score import (
    LDS_FIELDS,
    RANDOM,
    REFERENCE,
    SeedContext,
    datamodel_name,
    random_matrix,
)
from experiments.final_layer_reference import detection
from experiments.flash_detector import DetectorSpec
from experiments.leave_group_out import QUALITY_FIELDS, GroundTruthSets, judge
from experiments.trak_attribution import fit_ensemble, seconds_per_unit
from experiments.whole_classifier_influence import estimate_name
from xpids.attribution import (
    Aggregate,
    AttributionMatrix,
    CandidateFamily,
    Criterion,
    Curvature,
    InfluenceConfig,
    InfluenceVariant,
    TrakConfig,
    bootstrap_choice_frequency,
    last_layer_influence,
    linear_datamodel,
    matrix_lds,
    pooled_choice,
    sample_subsets,
    seed_averaged_leave_group_out,
    selection_outcome,
    subset_outputs,
    tracin,
    trak,
    whole_classifier_influence,
)
from xpids.attribution.tracin import GraphInputs
from xpids.attribution.whole_classifier import curvature_system
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark

TRACIN = "tracin_adam"
FIXED = (REFERENCE, TRACIN, RANDOM)
FINAL_LAYER = "final_layer_influence"


def final_layer_name(damping: float) -> str:
    """Name of a final-layer influence estimate, for example ``final_layer_influence@0.01``."""
    return f"{FINAL_LAYER}@{damping:g}"


def trak_grid(settings: Dict) -> List[TrakConfig]:
    """TRAK settings in tie-breaking order: fewer models first, then smaller projections, then weaker damping."""
    grid = settings["trak_grid"]
    return [
        TrakConfig(projection_dim=k, models=m, damping=d)
        for m in grid["models"]
        for k in grid["projection_dims"]
        for d in grid["dampings"]
    ]


def families(settings: Dict) -> List[CandidateFamily]:
    """Every estimate family with its candidate names, weakest damping first."""
    dampings = settings["influence_dampings"]
    return [
        CandidateFamily("trak", tuple(c.name() for c in trak_grid(settings))),
        CandidateFamily("whole_gauss_newton", tuple(estimate_name(Curvature.GAUSS_NEWTON, d, True) for d in dampings)),
        CandidateFamily("whole_hessian", tuple(estimate_name(Curvature.HESSIAN, d, True) for d in dampings)),
        CandidateFamily(FINAL_LAYER, tuple(final_layer_name(d) for d in dampings)),
    ]


def influence_estimates(ctx: SeedContext, dampings: Sequence[float]) -> Dict[str, AttributionMatrix]:
    """Whole-classifier influence (both curvatures, renormalised) and final-layer influence at every damping."""
    bench, observed = ctx.bench, ctx.bench.observed_train_labels()
    system = curvature_system(ctx.detector.classifier, GraphInputs.of(ctx.detector, bench.train, observed))
    whole = whole_classifier_influence(
        ctx.detector, bench.train, observed, bench.test, ctx.targets, ctx.units, system, dampings, True
    )
    out = {estimate_name(c, d, True): m for (c, d), m in whole.items()}
    for damping in dampings:
        result = last_layer_influence(
            ctx.detector, bench.train, observed, bench.test, ctx.targets, ctx.units, InfluenceConfig(damping)
        )
        out[final_layer_name(damping)] = result.matrices[InfluenceVariant.INFLUENCE]
    return out


def fixed_estimates(ctx: SeedContext) -> Dict[str, AttributionMatrix]:
    """Estimates without hyper-parameters to choose: the 3-seed reference, Adam-scaled TracIn and random."""
    bench = ctx.bench
    traced = tracin(ctx.detector, bench.train, bench.observed_train_labels(), bench.test, ctx.targets, ctx.units)
    reference = seed_averaged_leave_group_out(
        ctx.factory, ctx.seeds("reference_seed_offsets"), bench.train, ctx.labels, bench.test, ctx.targets, ctx.units
    ).mean
    out = {variant.value: matrix for variant, matrix in traced.items() if variant.value == TRACIN}
    out[REFERENCE] = reference
    out[RANDOM] = random_matrix(reference, ctx.seed)
    return out


def all_estimates(ctx: SeedContext) -> Dict[str, AttributionMatrix]:
    """Every candidate of every family and the fixed comparators."""
    settings = ctx.settings
    configs = trak_grid(settings)
    ensemble = fit_ensemble(ctx, max(c.models for c in configs))
    bench = ctx.bench
    out = trak(ensemble, bench.train, bench.observed_train_labels(), bench.test, ctx.targets, ctx.units, configs)
    out.update(influence_estimates(ctx, settings["influence_dampings"]))
    out.update(fixed_estimates(ctx))
    return out


def fraction_part(ctx: SeedContext, fraction: float, estimates: Dict[str, AttributionMatrix]) -> Dict:
    """Refit every subset of one kept fraction, select on the fitting rows and score on the held-out rows."""
    settings, bench = ctx.settings, ctx.bench
    counts = settings["subsets"]
    ids = tuple(u.unit_id for u in ctx.units)
    design = sample_subsets(ids, fraction, counts["fit"] + counts["evaluate"], seed=ctx.seed)
    outputs = subset_outputs(
        ctx.factory,
        ctx.seeds("subset_seed_offsets"),
        bench.train,
        ctx.labels,
        bench.test,
        ctx.targets,
        ctx.units,
        design,
    )
    fit = outputs.rows(range(counts["fit"]))
    held = outputs.rows(range(counts["fit"], len(design)))
    datamodel, ridge = linear_datamodel(fit, settings["ridges"])
    criterion = Criterion(settings["criterion"])
    boot = settings["bootstrap"]
    selections, stability = {}, {}
    for family in families(settings):
        selections[family.name] = selection_outcome(family, estimates, fit, held, criterion)
        stability[family.name] = bootstrap_choice_frequency(
            family, estimates, fit, boot["resamples"], ctx.seed + boot["seed_offset"], criterion
        )
    comparators = dict({name: estimates[name] for name in FIXED}, **{datamodel_name(fraction): datamodel})
    return {
        "kept": design.kept,
        "subset_seconds": round(outputs.seconds, 3),
        "seed_lds": held.seed_lds().to_dict(),
        "datamodel_ridge": ridge.ridge.tolist(),
        "comparators": {name: matrix_lds(m, held).to_dict() for name, m in comparators.items()},
        "selection": {name: outcome.to_dict() for name, outcome in selections.items()},
        "stability": {name: choice.to_dict() for name, choice in stability.items()},
    }


def chosen_quality(ctx: SeedContext, estimates: Dict[str, AttributionMatrix], names: Sequence[str]) -> Dict:
    """Ranking quality against the planted corruption of the named estimates."""
    methods = {name: estimates[name].unit_scores(Aggregate.MEAN) for name in dict.fromkeys(names)}
    return judge(methods, ctx.units, GroundTruthSets.of(ctx.bench))


def run_seed(spec: DetectorSpec, bench: Benchmark, settings: Dict) -> Dict:
    """One benchmark: every estimate, per-fraction selection and scoring, quality and cost of the chosen settings."""
    ctx = SeedContext(spec, bench, settings)
    estimates = all_estimates(ctx)
    fractions = {f"{f:g}": fraction_part(ctx, f, estimates) for f in settings["fractions"]}
    chosen = [s["chosen"] for p in fractions.values() for s in p["selection"].values()]
    previous = list(settings["previous"].values())
    return {
        "seed": ctx.seed,
        "units": len(ctx.units),
        "targets": len(ctx.targets),
        "detection": detection(ctx.detector, bench),
        "fractions": fractions,
        "quality": chosen_quality(ctx, estimates, [*chosen, *previous, *FIXED]),
        "seconds_per_unit": {name: seconds_per_unit(m) for name, m in estimates.items()},
    }


def family_summary(rows: List[Dict], stability: List[Dict], previous: str) -> Dict:
    """Per-seed choices, pooled choice and the previous setting of one family, scored on the held-out subsets."""
    order = list(rows[0]["fit"])
    pooled = pooled_choice([r["fit"] for r in rows], order)
    stat_fields = ("chosen_held_out", "chosen_fit", "optimism", "regret", "rank_agreement")
    return {
        "per_seed_choice": [r["chosen"] for r in rows],
        "per_seed_oracle": [r["oracle"] for r in rows],
        "per_seed": summarise(rows, stat_fields),
        "bootstrap_frequency_of_choice": [s["frequencies"][r["chosen"]] for r, s in zip(rows, stability)],
        "pooled_choice": pooled,
        "pooled_held_out": summarise([{"lds": r["held_out"][pooled]} for r in rows], ("lds",))["lds"],
        "previous": previous,
        "previous_held_out": summarise([{"lds": r["held_out"][previous]} for r in rows], ("lds",))["lds"],
        "chosen_above_previous": sum(r["chosen_held_out"] > r["held_out"][previous] for r in rows),
        "grid": {
            name: {
                "fit": summarise([{"v": r["fit"][name]} for r in rows], ("v",))["v"],
                "held_out": summarise([{"v": r["held_out"][name]} for r in rows], ("v",))["v"],
            }
            for name in order
        },
    }


def summary_for(per_seed: List[Dict], settings: Dict) -> Dict:
    """Mean and spread over seeds of the selections, comparators, quality and cost."""
    first = per_seed[0]
    out: Dict = {"detection": summarise([r["detection"] for r in per_seed], tuple(first["detection"])), "fractions": {}}
    for fraction, part in first["fractions"].items():
        parts = [r["fractions"][fraction] for r in per_seed]
        out["fractions"][fraction] = {
            "kept": part["kept"],
            "seed_lds": summarise([p["seed_lds"] for p in parts], LDS_FIELDS),
            "comparators": {
                n: summarise([p["comparators"][n] for p in parts], LDS_FIELDS) for n in part["comparators"]
            },
            "families": {
                fam: family_summary(
                    [p["selection"][fam] for p in parts],
                    [p["stability"][fam] for p in parts],
                    settings["previous"][fam],
                )
                for fam in part["selection"]
            },
        }
    names = set.intersection(*(set(r["quality"]["contaminated"]) for r in per_seed))
    out["quality"] = {
        c: {m: summarise([r["quality"][c][m] for r in per_seed], QUALITY_FIELDS) for m in sorted(names)}
        for c in first["quality"]
    }
    out["seconds_per_unit"] = summarise([r["seconds_per_unit"] for r in per_seed], tuple(first["seconds_per_unit"]))
    return out


def write_tables(directory: Path, summary: Dict) -> None:
    """``selection.csv`` (one row per family and rule), ``comparators.csv`` and ``grid.csv``."""
    lines = ["fraction,family,rule,settings,held_out_mean,held_out_std,fit_mean,optimism_mean,regret_mean"]
    grid = ["fraction,family,candidate,fit_mean,fit_std,held_out_mean,held_out_std"]
    for fraction, part in summary["fractions"].items():
        for fam, s in part["families"].items():
            per = s["per_seed"]
            cells = (per["chosen_held_out"], per["chosen_fit"], per["optimism"], per["regret"])
            lines.append(
                f"{fraction},{fam},per_seed,{'|'.join(s['per_seed_choice'])},"
                f"{cells[0]['mean']:.6f},{cells[0]['std']:.6f},{cells[1]['mean']:.6f},"
                f"{cells[2]['mean']:.6f},{cells[3]['mean']:.6f}"
            )
            for rule in ("pooled", "previous"):
                value = s[f"{rule}_held_out"]
                setting = s["pooled_choice"] if rule == "pooled" else s["previous"]
                fit = s["grid"][setting]["fit"]["mean"]
                lines.append(f"{fraction},{fam},{rule},{setting},{value['mean']:.6f},{value['std']:.6f},{fit:.6f},,")
            for name, g in s["grid"].items():
                f, h = g["fit"], g["held_out"]
                grid.append(f"{fraction},{fam},{name},{f['mean']:.6f},{f['std']:.6f},{h['mean']:.6f},{h['std']:.6f}")
    (directory / "selection.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / "grid.csv").write_text("\n".join(grid) + "\n", encoding="utf-8")
    lines = ["fraction,estimate,lds_mean,lds_std,lds_aggregate_mean,lds_aggregate_std"]
    for fraction, part in summary["fractions"].items():
        seed = part["seed_lds"]
        lines.append(f"{fraction},seed_to_seed,{cells_of(seed)}")
        lines.extend(f"{fraction},{name},{cells_of(f)}" for name, f in part["comparators"].items())
    (directory / "comparators.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cells_of(fields: Dict) -> str:
    """``mean,std`` of the LDS fields in order, six decimals."""
    return ",".join(f"{fields[f]['mean']:.6f},{fields[f]['std']:.6f}" for f in LDS_FIELDS)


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
    summary = summary_for(per_seed, settings)
    metrics = {"per_seed": per_seed, "summary": summary, "note": "synthetic benchmark; no real data"}
    script = Path(__file__).read_bytes()
    out = recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_tables(out, summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/hyperparameter_selection.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
