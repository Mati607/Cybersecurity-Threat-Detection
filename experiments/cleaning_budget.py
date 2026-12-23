"""How much to clean: a confirmatory small-budget comparison and a stopping rule for the budget.

The 2026-12-22 cleaning experiment ended with an observation and a gap. The
observation: with two process trees removed, Gauss-Newton influence removed
exactly the planted contamination while the detector's own held-out anomaly
scores did not, but two trees was not the budget declared as primary. The
gap: every budget was fixed by hand. This experiment addresses both on
benchmark seeds no earlier experiment used, with everything declared in the
configuration beforehand.

* **Confirmation.** Gauss-Newton influence against self-anomaly with two
  trees removed at the 5% contamination rate, on two primary metrics of the
  held-out window (average precision and chain detection), with Holm's
  adjustment over the two tests. Every other comparison is secondary.
* **Stopping rule.** Each ranking's budget is read off its own scores
  (:mod:`xpids.stopping`). The rule is chosen per ranking on *development*
  windows, by how well it recovers the planted contamination, and applied
  unchanged to the confirmation windows at three contamination rates,
  including none at all, where the right budget is zero.
* **Transfer.** The Gauss-Newton ranking is recomputed from only those
  incident attacks whose templates do not occur in the contamination.

The incident window, held-out window, detector and refits are those of
``experiments.training_window_cleaning``. All results are on the synthetic
benchmark.

Run: ``python -m experiments.cleaning_budget --config configs/cleaning_budget.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
import tomllib
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Set, Tuple

from experiments.baseline_detectors import summarise
from experiments.datamodeling_score import SeedContext
from experiments.flash_detector import DetectorSpec
from experiments.leave_group_out import GroundTruthSets
from experiments.training_window_cleaning import (
    HELD_OUT,
    NONE,
    PLANTED_CONTAMINATION,
    RANDOM,
    SELF_ANOMALY,
    average,
    held_out_window,
    self_anomaly,
)
from experiments.trak_attribution import fit_ensemble
from xpids.attribution import (
    Aggregate,
    AttributionMatrix,
    Curvature,
    TrakConfig,
    trak,
    units_containing,
    whole_classifier_influence,
)
from xpids.attribution.tracin import GraphInputs
from xpids.attribution.whole_classifier import curvature_system
from xpids.cleaning import CleaningEvaluator, CleaningPlan, plan_from_scores, random_plans
from xpids.paired import holm_adjusted, paired_comparison
from xpids.results import RunRecorder
from xpids.stopping import DevelopmentWindow, StoppingRule, candidate_rules, removal_quality, select_rule
from xpids.synth import BenchmarkConfig, generate_benchmark
from xpids.truth import Split

GAUSS_NEWTON, TRAK = "gauss_newton", "trak"
RANKINGS = (GAUSS_NEWTON, TRAK, SELF_ANOMALY)
FIXED, STOPPED, ABSENT = "fixed", "stopped", "absent_templates"
DETECTION_FIELDS = (
    "process_average_precision",
    "chain_detection_rate",
    "process_roc_auc",
    "process_recall",
    "false_alarm_rate",
)
REMOVAL_FIELDS = ("removed", "precision", "recall", "f1")
FIELDS = (*DETECTION_FIELDS, *REMOVAL_FIELDS)
Scores = Dict[str, float]


def variant(ranking: str, budget: str) -> str:
    """Name of one ranking with one way of setting its budget, for example ``gauss_newton/stopped``."""
    return f"{ranking}/{budget}"


COMPARISONS: Tuple[Tuple[str, str], ...] = (
    (variant(GAUSS_NEWTON, FIXED), variant(SELF_ANOMALY, FIXED)),
    (variant(TRAK, FIXED), variant(SELF_ANOMALY, FIXED)),
    (variant(GAUSS_NEWTON, FIXED), NONE),
    (variant(TRAK, FIXED), NONE),
    (variant(SELF_ANOMALY, FIXED), NONE),
    (RANDOM, NONE),
    (PLANTED_CONTAMINATION, NONE),
    *((variant(r, STOPPED), NONE) for r in RANKINGS),
    *((variant(r, STOPPED), variant(r, FIXED)) for r in RANKINGS),
    (variant(GAUSS_NEWTON, STOPPED), variant(SELF_ANOMALY, STOPPED)),
    (variant(GAUSS_NEWTON, ABSENT), NONE),
    (variant(GAUSS_NEWTON, ABSENT), variant(GAUSS_NEWTON, FIXED)),
)


def rate_key(rate: float) -> str:
    """JSON key of one contamination rate."""
    return f"{rate:g}"


def gauss_newton_matrix(ctx: SeedContext) -> AttributionMatrix:
    """Whole-classifier Gauss-Newton influence of every unit on the incident's malicious processes."""
    observed, damping = ctx.bench.observed_train_labels(), ctx.settings["gauss_newton_damping"]
    system = curvature_system(ctx.detector.classifier, GraphInputs.of(ctx.detector, ctx.bench.train, observed))
    influence = whole_classifier_influence(
        ctx.detector, ctx.bench.train, observed, ctx.bench.test, ctx.targets, ctx.units, system, [damping], True
    )
    return influence[(Curvature.GAUSS_NEWTON, damping)]


def trak_matrix(ctx: SeedContext) -> AttributionMatrix:
    """TRAK attribution at the configured setting."""
    config = TrakConfig(**ctx.settings["trak"])
    observed = ctx.bench.observed_train_labels()
    ensemble = fit_ensemble(ctx, config.models)
    (matrix,) = trak(
        ensemble, ctx.bench.train, observed, ctx.bench.test, ctx.targets, ctx.units, [config]
    ).values()
    return matrix


class RankedWindow:
    """One corrupted benchmark with every ranking's unit scores and its truly contaminated units.

    Not responsible for: choosing budgets or evaluating detectors.
    """

    def __init__(self, ctx: SeedContext) -> None:
        self.ctx = ctx
        self.influence = gauss_newton_matrix(ctx)
        self.scores: Dict[str, Scores] = {
            GAUSS_NEWTON: self.influence.unit_scores(Aggregate.MEAN),
            TRAK: trak_matrix(ctx).unit_scores(Aggregate.MEAN),
            SELF_ANOMALY: self_anomaly(ctx),
        }
        self.contaminated: Set[str] = set(
            units_containing(ctx.units, GroundTruthSets.of(ctx.bench).positives("contaminated"))
        )

    def development(self, ranking: str) -> DevelopmentWindow:
        """This window as a development case for ``ranking``'s stopping rule."""
        return DevelopmentWindow(self.scores[ranking], self.ctx.units, self.contaminated)

    def absent_template_scores(self) -> Scores:
        """Gauss-Newton unit scores from the incident attacks whose templates the contamination does not hold.

        Empty when the window has no contamination or no such attack.
        """
        truth = self.ctx.bench.truth
        present = {c.template for c in truth.chains_in(Split.TRAIN)}
        absent = {p for c in truth.chains_in(Split.TEST) if c.template not in present for p in c.processes}
        if not present or not absent:
            return {}
        return self.influence.for_targets([t for t in self.ctx.targets if t in absent]).unit_scores(Aggregate.MEAN)


def ranked_window(spec: DetectorSpec, base: Dict, settings: Dict, seed: int, rate: float) -> RankedWindow:
    """Generate one benchmark at one contamination rate, fit the detector and compute every ranking."""
    config = BenchmarkConfig(seed=seed, contamination_rate=rate, **base)
    return RankedWindow(SeedContext(spec, generate_benchmark(config), settings))


def choose_rules(spec: DetectorSpec, base: Dict, settings: Dict) -> Tuple[Dict[str, StoppingRule], Dict]:
    """The stopping rule of every ranking, chosen on the development windows, and the record of that choice."""
    development = settings["development"]
    windows = [
        ranked_window(spec, base, settings, seed, rate)
        for rate in development["rates"]
        for seed in development["seeds"]
    ]
    stopping = settings["stopping"]
    candidates = candidate_rules(stopping["cuts"], stopping["max_budget"])
    chosen = {r: select_rule([w.development(r) for w in windows], candidates) for r in RANKINGS}
    return {r: s.rule for r, s in chosen.items()}, {r: s.to_dict() for r, s in chosen.items()}


def plans_for(window: RankedWindow, rules: Mapping[str, StoppingRule]) -> Dict[str, List[CleaningPlan]]:
    """Every method's removals on one confirmation window (several draws for random removal)."""
    ctx, budget = window.ctx, window.ctx.settings["fixed_budget"]
    random = ctx.settings["random"]
    out = {
        NONE: [CleaningPlan(NONE, ())],
        PLANTED_CONTAMINATION: [CleaningPlan(PLANTED_CONTAMINATION, tuple(sorted(window.contaminated)))],
        RANDOM: random_plans(RANDOM, ctx.units, budget, random["draws"], ctx.seed + random["seed_offset"]),
    }
    for ranking, scores in window.scores.items():
        fixed, stopped = variant(ranking, FIXED), variant(ranking, STOPPED)
        out[fixed] = [plan_from_scores(fixed, scores, ctx.units, budget)]
        out[stopped] = [rules[ranking].plan(stopped, scores, ctx.units)]
    absent = window.absent_template_scores()
    if absent:
        name = variant(GAUSS_NEWTON, ABSENT)
        out[name] = [plan_from_scores(name, absent, ctx.units, budget)]
    return out


def outcome(window: RankedWindow, evaluator: CleaningEvaluator, plans: Sequence[CleaningPlan]) -> Dict:
    """Held-out detection, per-template detection and removal quality of one method, averaged over its plans."""
    evaluations = [evaluator.evaluate(p) for p in plans]
    return {
        "units": [list(p.removed) for p in plans],
        "metrics": {
            **average([e.mean(HELD_OUT, DETECTION_FIELDS) for e in evaluations]),
            **average([removal_quality(set(p.removed), window.contaminated).to_dict() for p in plans]),
        },
        "template_detection": average([e.template_detection(HELD_OUT) for e in evaluations]),
    }


def run_window(
    spec: DetectorSpec, base: Dict, settings: Dict, seed: int, rate: float, rules: Mapping[str, StoppingRule]
) -> Dict:
    """One confirmation window: rankings, removals, and detection on the held-out window."""
    started = time.perf_counter()
    window = ranked_window(spec, base, settings, seed, rate)
    ctx = window.ctx
    evaluator = CleaningEvaluator(
        ctx.factory,
        ctx.seeds("evaluation_seed_offsets"),
        ctx.bench,
        ctx.units,
        {HELD_OUT: held_out_window(ctx.bench.config, settings["held_out"])},
        settings["folds"],
        settings["quantile"],
        ctx.seed,
    )
    methods = {name: outcome(window, evaluator, plans) for name, plans in plans_for(window, rules).items()}
    return {
        "seed": seed,
        "rate": rate,
        "units": len(ctx.units),
        "contaminated_units": len(window.contaminated),
        "contaminated_templates": sorted(c.template for c in ctx.bench.truth.chains_in(Split.TRAIN)),
        "methods": methods,
        "classifier_fits": evaluator.fits,
        "seconds": round(time.perf_counter() - started, 3),
    }


def summary_for(rows: List[Dict]) -> Dict:
    """Mean and spread of every method at one contamination rate, and the paired comparisons available there."""
    shared = [m for m in rows[0]["methods"] if all(m in r["methods"] for r in rows)]
    cells = {m: [r["methods"][m] for r in rows] for m in shared}
    metrics = {m: [c["metrics"] for c in values] for m, values in cells.items()}
    templates = tuple(cells[NONE][0]["template_detection"])
    return {
        "windows": len(rows),
        "contaminated_units": math.fsum(r["contaminated_units"] for r in rows) / len(rows),
        "methods": {
            m: {
                **summarise(metrics[m], FIELDS),
                "template_detection": summarise([c["template_detection"] for c in cells[m]], templates),
            }
            for m in shared
        },
        "comparisons": {
            f"{a} - {b}": {
                f: paired_comparison([x[f] for x in metrics[a]], [x[f] for x in metrics[b]]).to_dict() for f in FIELDS
            }
            for a, b in COMPARISONS
            if a in metrics and b in metrics
        },
    }


def primary_tests(summary: Dict, primary: Dict) -> Dict:
    """The declared tests at the primary contamination rate with their Holm-adjusted p-values."""
    a, b = primary["methods"]
    fields = summary[rate_key(primary["rate"])]["comparisons"][f"{a} - {b}"]
    adjusted = holm_adjusted({m: fields[m]["p_value"] for m in primary["metrics"]})
    return {m: {**fields[m], "holm_p_value": adjusted[m]} for m in primary["metrics"]}


def write_tables(directory: Path, summary: Dict) -> None:
    """``detection.csv`` (every method at every rate) and ``comparisons.csv`` (paired differences)."""
    head = [f"{f}_{s}" for f in FIELDS for s in ("mean", "std")]
    lines = [",".join(["rate", "method", *head])]
    for rate, block in summary.items():
        for method, cell in block["methods"].items():
            values = [f"{cell[f][s]:.6f}" for f in FIELDS for s in ("mean", "std")]
            lines.append(",".join([rate, method, *values]))
    (directory / "detection.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = ["rate,a,b,metric,mean_difference,std_difference,wins,losses,pairs,p_value"]
    for rate, block in summary.items():
        for pair, fields in block["comparisons"].items():
            lines.extend(
                f"{rate},{pair.replace(' - ', ',')},{f},{c['mean_difference']:.6f},{c['std_difference']:.6f},"
                f"{c['wins']},{c['losses']},{c['pairs']},{c['p_value']:.6f}"
                for f, c in fields.items()
            )
    (directory / "comparisons.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_seeds(settings: Dict) -> None:
    """Raise if a development window is also a confirmation window."""
    used = {s for seeds in settings["confirmation"].values() for s in seeds}
    shared = used & set(settings["development"]["seeds"])
    if shared:
        raise ValueError(f"seeds used for both development and confirmation: {sorted(shared)}")


def run(config_path: Path) -> Path:
    """Choose the stopping rules, evaluate every confirmation window, and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    settings, base = spec["cleaning"], spec["base"]
    check_seeds(settings)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    detector = DetectorSpec.parse(spec["detector"]["name"], {k: v for k, v in spec["detector"].items() if k != "name"})
    started = time.perf_counter()
    rules, selection = choose_rules(detector, base, settings)
    development_seconds = round(time.perf_counter() - started, 3)
    print(f"development {development_seconds} s: { {r: rule.name for r, rule in rules.items()} }", flush=True)
    per_window: Dict[str, List[Dict]] = {}
    for rate, seeds in settings["confirmation"].items():
        per_window[rate_key(float(rate))] = rows = []
        for seed in seeds:
            rows.append(run_window(detector, base, settings, seed, float(rate), rules))
            print(f"rate {rate} seed {seed}: {rows[-1]['seconds']} s", flush=True)
    summary = {rate: summary_for(rows) for rate, rows in per_window.items()}
    metrics = {
        "selection": selection,
        "development_seconds": development_seconds,
        "primary": primary_tests(summary, settings["primary"]),
        "summary": summary,
        "per_window": per_window,
        "note": "synthetic benchmark; no real data",
    }
    script = Path(__file__).read_bytes()
    out = recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_tables(out, summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/cleaning_budget.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
