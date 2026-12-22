"""Clean a corrupted training window with attribution rankings and measure detection on held-out attacks.

The first experiment of milestone M6. Earlier experiments judged rankings
of training units by how well they predict retraining, or by whether they
put the planted contamination first. Here the ranking is used: its top
units are removed, the detector is refitted and its threshold recalibrated
on the cleaned window, and detection is measured on a *held-out* window of
other benign sessions and other attacks, generated from a different seed,
that no ranking saw.

* Attribution rankings explain the attacks of the *incident* window (the
  benchmark's own test window): seed-averaged leave-group-out retraining,
  whole-classifier Gauss-Newton influence, TRAK and Adam-scaled TracIn. The
  hyper-parameters were chosen on 2026-12-21 on benchmark seeds that this
  experiment does not use.
* Rankings that need no incident: each unit's own held-out anomaly score,
  and random removal (averaged over several draws).
* References that need the ground truth: removing the planted contamination,
  and the planted contamination and poison.

Four questions: does cleaning raise detection of held-out attacks and at
which false-alarm cost (main grid); is a method better than no cleaning,
random removal and self-anomaly (paired per-seed comparisons at the primary
budget); does cleaning from known attacks help against an attack template
absent from the incident (rankings recomputed without that template's
targets); and does the result survive refitting the token embedding on the
cleaned window too (the main grid keeps it fixed, as the attributions do).
All results are on the synthetic benchmark.

Run: ``python -m experiments.training_window_cleaning --config configs/training_window_cleaning.toml``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import time
import tomllib
from functools import partial
from pathlib import Path
from typing import Dict, List, Sequence

from experiments.baseline_detectors import summarise
from experiments.datamodeling_score import REFERENCE, SeedContext
from experiments.flash_detector import DetectorSpec
from experiments.leave_group_out import QUALITY_FIELDS, GroundTruthSets, judge
from experiments.trak_attribution import fit_ensemble
from experiments.whole_classifier_influence import estimate_name
from xpids.attribution import (
    Aggregate,
    AttributionMatrix,
    Curvature,
    TrakConfig,
    seed_averaged_leave_group_out,
    tracin,
    trak,
    units_containing,
    units_from_process_scores,
    whole_classifier_influence,
)
from xpids.attribution.tracin import GraphInputs, TracInVariant
from xpids.attribution.whole_classifier import curvature_system
from xpids.cleaning import (
    RANKING_FIELDS,
    CleaningEvaluator,
    CleaningPlan,
    plan_from_scores,
    random_plans,
    removal_composition,
)
from xpids.detectors import FlashConfig, FlashDetector
from xpids.evaluation import out_of_fold_scores
from xpids.paired import paired_comparison
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

INCIDENT, HELD_OUT = "incident", "held_out"
NONE, RANDOM, SELF_ANOMALY = "none", "random", "self_anomaly"
PLANTED_CONTAMINATION, PLANTED_ALL = "planted_contamination", "planted_all"
DETECTION_FIELDS = (*RANKING_FIELDS, "process_recall", "process_precision", "false_alarm_rate", "chain_detection_rate")
COMPOSITION_FIELDS = ("contaminated", "poisoned", "clean", "event_fraction")


def held_out_window(config: BenchmarkConfig, settings: Dict) -> Benchmark:
    """A benchmark from another seed whose test window serves as the held-out window; its training window is unused."""
    return generate_benchmark(
        config.with_overrides(seed=config.seed + settings["seed_offset"], **settings["overrides"])
    )


def full_factory(config: FlashConfig, name: str):
    """Seeded factory of complete refits: the token embedding and the classifier."""

    def seeded(seed: int):
        classifier = dataclasses.replace(config.classifier, seed=seed)
        return partial(FlashDetector, FlashConfig(config.embedding, classifier), name)

    return seeded


def attribution_matrices(ctx: SeedContext) -> Dict[str, AttributionMatrix]:
    """Every attribution of the incident's malicious processes to the training units."""
    bench, observed, settings = ctx.bench, ctx.bench.observed_train_labels(), ctx.settings
    config, damping = TrakConfig(**settings["trak"]), settings["gauss_newton_damping"]
    explained = (bench.train, observed, bench.test, ctx.targets, ctx.units)
    system = curvature_system(ctx.detector.classifier, GraphInputs.of(ctx.detector, bench.train, observed))
    whole = whole_classifier_influence(ctx.detector, *explained, system, [damping], True)
    reference = seed_averaged_leave_group_out(
        ctx.factory, ctx.seeds("reference_seed_offsets"), bench.train, ctx.labels, bench.test, ctx.targets, ctx.units
    )
    out = {
        REFERENCE: reference.mean,
        estimate_name(Curvature.GAUSS_NEWTON, damping, True): whole[(Curvature.GAUSS_NEWTON, damping)],
        TracInVariant.ADAM.value: tracin(ctx.detector, *explained)[TracInVariant.ADAM],
    }
    out.update(trak(fit_ensemble(ctx, config.models), *explained, [config]))
    return out


def self_anomaly(ctx: SeedContext) -> Dict[str, float]:
    """Each unit's highest process score from detectors that did not train on that process."""
    held_out = out_of_fold_scores(ctx.factory(ctx.seed), ctx.bench, ctx.settings["folds"], ctx.seed)
    return units_from_process_scores(ctx.units, held_out)


def planted_plans(ctx: SeedContext) -> List[CleaningPlan]:
    """No cleaning and the two removals that use the ground truth."""
    truth = GroundTruthSets.of(ctx.bench)
    contaminated = units_containing(ctx.units, truth.positives("contaminated"))
    suspect = units_containing(ctx.units, truth.positives("suspect"))
    return [
        CleaningPlan(NONE, ()),
        CleaningPlan(PLANTED_CONTAMINATION, tuple(sorted(contaminated))),
        CleaningPlan(PLANTED_ALL, tuple(sorted(suspect))),
    ]


def average(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Field-wise mean of dictionaries with the same keys."""
    return {k: math.fsum(r[k] for r in rows) / len(rows) for k in rows[0]}


def outcome(ctx: SeedContext, evaluator: CleaningEvaluator, plans: Sequence[CleaningPlan]) -> Dict:
    """Detection and removal composition of one method at one budget, averaged over ``plans`` (several for random)."""
    evaluations = [evaluator.evaluate(p) for p in plans]
    return {
        "removed": [list(p.removed) for p in plans],
        "composition": average([removal_composition(ctx.bench, ctx.units, p).to_dict() for p in plans]),
        "by_template": average([evaluator.by_template(p, HELD_OUT) for p in plans]),
        **{w: average([e.mean(w, DETECTION_FIELDS) for e in evaluations]) for w in (INCIDENT, HELD_OUT)},
    }


def main_grid(ctx: SeedContext, evaluator: CleaningEvaluator, rankings: Dict[str, Dict[str, float]]) -> Dict:
    """Outcome of every ranking at every budget, of random removal, and of the fixed plans."""
    settings = ctx.settings
    random = settings["random"]
    grid: Dict[str, Dict] = {
        name: {str(k): outcome(ctx, evaluator, [plan_from_scores(name, scores, ctx.units, k)]) for k in settings["budgets"]}
        for name, scores in rankings.items()
    }
    grid[RANDOM] = {
        str(k): outcome(
            ctx, evaluator, random_plans(RANDOM, ctx.units, k, random["draws"], ctx.seed + random["seed_offset"] + k)
        )
        for k in settings["budgets"]
    }
    fixed = {p.method: outcome(ctx, evaluator, [p]) for p in planted_plans(ctx)}
    return {"ranked": grid, "fixed": fixed}


def template_transfer(
    ctx: SeedContext, evaluator: CleaningEvaluator, matrices: Dict[str, AttributionMatrix], held: Dict[str, Dict]
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Held-out ROC AUC of each template after cleaning with rankings that did and did not see that template.

    ``none`` is the uncleaned detector, ``all`` the ranking from every
    incident target, and ``unseen`` the ranking recomputed without the
    template's incident targets. Only templates that occur in the incident
    are reported, so that all three columns cover the same ones.
    """
    k = ctx.settings["primary_budget"]
    chains = ctx.bench.truth.chains_in(Split.TEST)
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, matrix in matrices.items():
        unseen = {}
        for template in sorted({c.template for c in chains}):
            own = {p for c in chains if c.template == template for p in c.processes}
            scores = matrix.for_targets([t for t in ctx.targets if t not in own]).unit_scores(Aggregate.MEAN)
            plan = plan_from_scores(name, scores, ctx.units, k)
            unseen[template] = evaluator.by_template(plan, HELD_OUT)[template]
        cells = {"none": held["fixed"][NONE], "all": held["ranked"][name][str(k)]}
        out[name] = {column: {t: cell["by_template"][t] for t in unseen} for column, cell in cells.items()}
        out[name]["unseen"] = unseen
    return out


def full_refit(ctx: SeedContext, windows: Dict[str, Benchmark], grid: Dict) -> Dict[str, Dict[str, float]]:
    """Threshold-free held-out quality when the token embedding is refitted on the cleaned window as well."""
    settings = ctx.settings
    seeds = ctx.seeds("evaluation_seed_offsets")
    evaluator = CleaningEvaluator(full_factory(ctx.config, "full"), seeds, ctx.bench, ctx.units, windows)
    k = str(settings["primary_budget"])
    removals = {name: cells[k]["removed"] for name, cells in grid["ranked"].items()}
    removals.update({name: cell["removed"] for name, cell in grid["fixed"].items()})
    return {
        name: average([evaluator.ranking(CleaningPlan(name, tuple(r)), HELD_OUT) for r in removed])
        for name, removed in removals.items()
    }


def run_seed(spec: DetectorSpec, config: BenchmarkConfig, settings: Dict) -> Dict:
    """One benchmark: rankings from its incident window, cleaning, and evaluation on both windows."""
    ctx = SeedContext(spec, generate_benchmark(config), settings)
    windows = {INCIDENT: ctx.bench, HELD_OUT: held_out_window(config, settings["held_out"])}
    clock = [time.perf_counter()]
    matrices = attribution_matrices(ctx)
    rankings = {name: m.unit_scores(Aggregate.MEAN) for name, m in matrices.items()}
    rankings[SELF_ANOMALY] = self_anomaly(ctx)
    clock.append(time.perf_counter())
    evaluator = CleaningEvaluator(
        ctx.factory,
        ctx.seeds("evaluation_seed_offsets"),
        ctx.bench,
        ctx.units,
        windows,
        settings["folds"],
        settings["quantile"],
        ctx.seed,
    )
    grid = main_grid(ctx, evaluator, rankings)
    clock.append(time.perf_counter())
    transfer = template_transfer(ctx, evaluator, matrices, grid)
    clock.append(time.perf_counter())
    refit = full_refit(ctx, windows, grid)
    clock.append(time.perf_counter())
    phases = ("attribution", "grid", "transfer", "full_refit")
    return {
        "seed": ctx.seed,
        "units": len(ctx.units),
        "incident_targets": len(ctx.targets),
        "held_out_malicious": len(windows[HELD_OUT].truth.malicious_processes(Split.TEST)),
        "contaminated_templates": sorted(c.template for c in ctx.bench.truth.chains_in(Split.TRAIN)),
        "quality": judge(rankings, ctx.units, GroundTruthSets.of(ctx.bench)),
        "grid": grid,
        "transfer": transfer,
        "full_refit": refit,
        "classifier_fits": evaluator.fits,
        "seconds": {p: round(b - a, 3) for p, a, b in zip(phases, clock, clock[1:])},
    }


def cell_of(row: Dict, method: str, budget: int) -> Dict:
    """A seed's outcome for ``method``: its budget's cell, or the single cell of a fixed plan."""
    grid = row["grid"]
    return grid["fixed"][method] if method in grid["fixed"] else grid["ranked"][method][str(budget)]


def comparisons(per_seed: List[Dict], settings: Dict) -> Dict:
    """Paired held-out differences at the primary budget: every method against no cleaning, random and self-anomaly."""
    k = settings["primary_budget"]
    first = per_seed[0]["grid"]
    methods = [*first["ranked"], *(m for m in first["fixed"] if m != NONE)]
    out: Dict[str, Dict] = {}
    for baseline in (NONE, RANDOM, SELF_ANOMALY):
        out[baseline] = {
            method: {
                f: paired_comparison(
                    [cell_of(r, method, k)[HELD_OUT][f] for r in per_seed],
                    [cell_of(r, baseline, k)[HELD_OUT][f] for r in per_seed],
                ).to_dict()
                for f in DETECTION_FIELDS
            }
            for method in methods
            if method != baseline
        }
    return out


def transfer_summary(per_seed: List[Dict]) -> Dict:
    """Template-averaged held-out ROC AUC per seed, its spread, and the paired gain of each ranking over no cleaning."""
    out = {}
    for name in per_seed[0]["transfer"]:
        rows = [{c: math.fsum(v.values()) / len(v) for c, v in r["transfer"][name].items()} for r in per_seed]
        columns = {c: [row[c] for row in rows] for c in rows[0]}
        out[name] = {
            "mean_over_templates": summarise(rows, tuple(columns)),
            "unseen_minus_none": paired_comparison(columns["unseen"], columns["none"]).to_dict(),
            "unseen_minus_all": paired_comparison(columns["unseen"], columns["all"]).to_dict(),
        }
    return out


def cell_summary(cells: List[Dict]) -> Dict:
    """Mean and spread over seeds of one method's outcome at one budget."""
    return {
        "composition": summarise([c["composition"] for c in cells], COMPOSITION_FIELDS),
        "by_template": summarise([c["by_template"] for c in cells], tuple(cells[0]["by_template"])),
        **{w: summarise([c[w] for c in cells], DETECTION_FIELDS) for w in (INCIDENT, HELD_OUT)},
    }


def summary_for(per_seed: List[Dict], settings: Dict) -> Dict:
    """Everything the tables and text report, averaged over benchmark seeds."""
    first = per_seed[0]
    refits = {m: [r["full_refit"][m] for r in per_seed] for m in first["full_refit"]}
    return {
        "ranked": {
            m: {k: cell_summary([r["grid"]["ranked"][m][k] for r in per_seed]) for k in cells}
            for m, cells in first["grid"]["ranked"].items()
        },
        "fixed": {m: cell_summary([r["grid"]["fixed"][m] for r in per_seed]) for m in first["grid"]["fixed"]},
        "comparisons": comparisons(per_seed, settings),
        "transfer": transfer_summary(per_seed),
        "full_refit": {
            m: {
                **summarise(rows, RANKING_FIELDS),
                "minus_none": paired_comparison(
                    [r["process_roc_auc"] for r in rows], [r["process_roc_auc"] for r in refits[NONE]]
                ).to_dict(),
            }
            for m, rows in refits.items()
        },
        "quality": {
            c: {m: summarise([r["quality"][c][m] for r in per_seed], QUALITY_FIELDS) for m in methods}
            for c, methods in first["quality"].items()
        },
    }


def csv_row(method: str, budget: str, window: str, cell: Dict) -> str:
    """One line of ``detection.csv``."""
    values = [f"{cell[window][f][s]:.6f}" for f in DETECTION_FIELDS for s in ("mean", "std")]
    removed = [f"{cell['composition'][f]['mean']:.4f}" for f in COMPOSITION_FIELDS]
    return ",".join([method, budget, window, *values, *removed])


def write_tables(directory: Path, summary: Dict) -> None:
    """``detection.csv`` (every method, budget and window) and ``comparisons.csv`` (paired differences)."""
    head = [f"{f}_{s}" for f in DETECTION_FIELDS for s in ("mean", "std")]
    lines = [",".join(["method", "budget", "window", *head, *(f"removed_{f}" for f in COMPOSITION_FIELDS)])]
    for window in (INCIDENT, HELD_OUT):
        lines.extend(csv_row(m, "planted", window, cell) for m, cell in summary["fixed"].items())
        lines.extend(csv_row(m, k, window, c) for m, cells in summary["ranked"].items() for k, c in cells.items())
    (directory / "detection.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = ["baseline,method,metric,mean_difference,std_difference,wins,losses,pairs,p_value"]
    for baseline, methods in summary["comparisons"].items():
        for method, fields in methods.items():
            lines.extend(
                f"{baseline},{method},{f},{c['mean_difference']:.6f},{c['std_difference']:.6f},"
                f"{c['wins']},{c['losses']},{c['pairs']},{c['p_value']:.6f}"
                for f, c in fields.items()
            )
    (directory / "comparisons.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path) -> Path:
    """Run every seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    detector = DetectorSpec.parse(spec["detector"]["name"], {k: v for k, v in spec["detector"].items() if k != "name"})
    settings = spec["attribution"]
    if settings["primary_budget"] not in settings["budgets"]:
        raise ValueError("primary_budget must be one of budgets")
    per_seed = []
    for seed in spec["seeds"]:
        per_seed.append(run_seed(detector, BenchmarkConfig(seed=seed, **spec["base"]), settings))
        print(f"seed {seed}: {per_seed[-1]['seconds']}", flush=True)
    summary = summary_for(per_seed, settings)
    metrics = {"per_seed": per_seed, "summary": summary, "note": "synthetic benchmark; no real data"}
    script = Path(__file__).read_bytes()
    out = recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_tables(out, summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/training_window_cleaning.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
