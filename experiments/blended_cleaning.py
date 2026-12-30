"""Does keeping the detector from before a removal make self-cleaning safer on clean windows?

``experiments.combination_cleaning`` found that removing the eight training
process trees a detector finds most unusual helps when the window holds
attack activity and costs about as much when it does not. This experiment
hedges that decision: the detector fitted before the removal and the one
fitted after it are both kept, and their surprisals are averaged with a
weight (:mod:`xpids.blending`).

A condition (``[conditions.*]`` table) names a ``ranking`` and ``budget`` as
in ``experiments.combination_cleaning``, the ``weight`` of the detector
fitted after the removal (1 is ordinary cleaning), and the ``threshold``
reference: all training processes, or only those that were kept.

Averaging two fitted detectors can help by itself, whatever was removed. The
``random`` ranking with the same weight measures that.

A ``[settings.*]`` table may hold ``held_out``, which changes the held-out
window for that setting only, for example to attack templates that the
training contamination does not have.

``[break_even.*]`` tables combine the change of one condition against another
on contaminated and on clean windows into the probability of contamination at
which they cancel (:mod:`xpids.tradeoff`).

Values are averaged over classifier seeds first; summaries and tests are over
benchmark seeds. All results are on the synthetic benchmark.

Run: ``python -m experiments.blended_cleaning --config configs/blended_cleaning.toml``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import tomllib
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

from experiments.combination_cleaning import COMBINATION, CleaningStudy, Ranking, Removal
from experiments.contamination_tolerance import FittedWindow, select_condition
from experiments.event_explanations import json_ready, mean_rows
from experiments.root_processes import Rows, ranking_rows, summarise_parts
from experiments.routed_detector import detection_row, run_tests, value, write_table
from experiments.training_window_cleaning import held_out_window
from xpids.blending import BlendedDetector, ThresholdReference
from xpids.detectors import Stratum, process_strata
from xpids.results import RunRecorder
from xpids.stopping import removal_quality
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.tradeoff import bootstrap_break_even
from xpids.truth import Split


@dataclasses.dataclass(frozen=True)
class BlendCondition:
    """What to remove, how much the detector fitted afterwards counts, and what the threshold rests on."""

    name: str
    removal: Removal
    weight: float
    reference: ThresholdReference

    @classmethod
    def from_table(cls, name: str, table: Mapping) -> "BlendCondition":
        """Parse a TOML table; ``weight`` and ``threshold`` are its own keys, the rest describes the removal."""
        reference = ThresholdReference(table.get("threshold", ThresholdReference.WINDOW.value))
        return cls(name, Removal.from_table(name, table), table["weight"], reference)


def window_configs(seed: int, setting: str, spec: Dict) -> Tuple[BenchmarkConfig, Dict]:
    """The benchmark of one seed and setting, and the settings of its held-out window."""
    table = dict(spec["settings"][setting])
    own = table.pop("held_out", {})
    held_out = {**spec["held_out"], "overrides": {**spec["held_out"]["overrides"], **own}}
    return BenchmarkConfig(seed=seed, **{**spec["base"], **table}), held_out


def blended_rows(
    condition: BlendCondition,
    windows: Tuple[FittedWindow, FittedWindow],
    removed: Sequence[str],
    held_out: Benchmark,
    quantile: float,
) -> Rows:
    """Ranking and detection on ``held_out`` for one classifier seed's windows before and after the removal."""
    before, after = (COMBINATION.calibrated(w) for w in windows)
    blended = BlendedDetector(before, after, windows[0].bench.train, frozenset(removed), condition.weight)
    by_node = blended.score_by_node(held_out.test)
    forked = {u for u, s in process_strata(held_out.test).items() if s is Stratum.FORKED}
    threshold = blended.threshold(quantile, condition.reference)
    return {**ranking_rows(held_out, by_node, forked), **detection_row(held_out, by_node, threshold)}


def condition_rows(study: CleaningStudy, condition: BlendCondition) -> Rows:
    """One condition on one benchmark, averaged over classifier seeds, and how well its removal hit."""
    plan = study.plan(condition.removal)
    chosen = frozenset(plan.removed)
    processes = [p for u in study.units if u.unit_id in chosen for p in u.processes]
    rows = [
        blended_rows(condition, pair, processes, study.held_out, study.spec["quantile"])
        for pair in zip(study.windows(), study.windows(chosen))
    ]
    quality = removal_quality(chosen, study.contaminated).to_dict()
    return {
        **{part: mean_rows([r[part] for r in rows]) for part in rows[0]},
        "removal": {k: float(v) for k, v in quality.items()},
    }


def templates_by_split(study: CleaningStudy) -> Dict[str, List[str]]:
    """Attack templates planted in the training window and in the held-out one."""
    return {
        "training": sorted({c.template for c in study.bench.truth.chains_in(Split.TRAIN)}),
        "held_out": sorted({c.template for c in study.held_out.truth.chains_in(Split.TEST)}),
    }


def run_seed(seed: int, setting: str, spec: Dict, conditions: Sequence[BlendCondition]) -> Dict:
    """Every condition that applies to ``setting`` on one benchmark."""
    config, held_out = window_configs(seed, setting, spec)
    study = CleaningStudy(generate_benchmark(config), held_out_window(config, held_out), spec)
    rows = {c.name: condition_rows(study, c) for c in conditions if c.removal.applies_to(setting)}
    return {"seed": seed, "units": len(study.units), "templates": templates_by_split(study), "conditions": rows}


def break_even(settings: Dict[str, Sequence[Dict]], table: Mapping) -> Dict:
    """Break-even prior of ``first - second`` between the ``contaminated`` and ``clean`` settings named in ``table``."""
    changes = {
        kind: [value(s, table["first"]) - value(s, table["second"]) for s in settings[table[kind]]]
        for kind in ("contaminated", "clean")
    }
    return {**table, **bootstrap_break_even(changes["contaminated"], changes["clean"]).to_dict()}


def run(config_path: Path) -> Path:
    """Run every setting and seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    conditions = [BlendCondition.from_table(name, table) for name, table in spec["conditions"].items()]
    settings = {
        name: [run_seed(seed, name, spec, conditions) for seed in spec["seeds"]] for name in spec["settings"]
    }
    summary = {
        name: {c: summarise_parts([s["conditions"][c] for s in per_seed]) for c in per_seed[0]["conditions"]}
        for name, per_seed in settings.items()
    }
    metrics = {"per_seed": settings, "summary": summary, "note": "synthetic benchmark; no real data"}
    for family in ("primary", "harm", "secondary"):
        if family in spec:
            metrics[family] = run_tests(settings, spec[family])
    if "break_even" in spec:
        metrics["break_even"] = {name: break_even(settings, table) for name, table in spec["break_even"].items()}
    if "selection" in spec:
        metrics["selection"] = select_condition(summary, spec["selection"])
    script = Path(__file__).read_bytes()
    out = recorder.write(text, json_ready(metrics), {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})
    write_table(out / "summary.csv", summary)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/blended_cleaning.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
