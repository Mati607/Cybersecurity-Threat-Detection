"""Does cleaning improve the detector or only its decision threshold?

``experiments.training_window_cleaning`` refits the detector *and*
recalibrates its threshold on each cleaned window. The threshold is a high
quantile of out-of-fold training scores, so contaminated training processes
that score high can raise it above the attacks even when the detector ranks
those attacks well. This follow-up separates the two effects by crossing
them: the detector fitted on the original or on the cleaned window, with the
threshold calibrated on the original or on the cleaned window.

It reads the removals recorded by a finished run of that experiment and
repeats no attribution. The two matched combinations repeat measurements of
that run, and the script stops if they are not reproduced. All results are
on the synthetic benchmark.

Run: ``python -m experiments.cleaning_threshold_effect --config configs/cleaning_threshold_effect.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tomllib
from pathlib import Path
from typing import Dict, List

from experiments.baseline_detectors import summarise
from experiments.datamodeling_score import SeedContext
from experiments.flash_detector import DetectorSpec
from experiments.training_window_cleaning import HELD_OUT, NONE, average, cell_of, held_out_window
from xpids.cleaning import CleaningEvaluator, CleaningPlan
from xpids.evaluation import evaluate_scores
from xpids.paired import paired_comparison
from xpids.results import RunRecorder
from xpids.synth import BenchmarkConfig, generate_benchmark

FIELDS = ("threshold", "process_recall", "process_precision", "false_alarm_rate", "chain_detection_rate")
ORIGINAL, CLEANED = "original", "cleaned"
COMBINATIONS = tuple((d, t) for d in (ORIGINAL, CLEANED) for t in (ORIGINAL, CLEANED))


def combination_name(detector: str, threshold: str) -> str:
    """Key of one combination, for example ``detector_original/threshold_cleaned``."""
    return f"detector_{detector}/threshold_{threshold}"


def crossed(evaluator: CleaningEvaluator, plan: CleaningPlan) -> Dict[str, Dict[str, float]]:
    """Held-out detection of every detector and threshold combination, averaged over classifier seeds."""
    window = evaluator.windows[HELD_OUT]
    plans = {ORIGINAL: CleaningPlan(NONE, ()), CLEANED: plan}
    out = {}
    for detector, threshold in COMBINATIONS:
        pairs = zip(evaluator.scores(plans[detector])[HELD_OUT], evaluator.thresholds(plans[threshold]))
        rows = [evaluate_scores(plan.method, window, scores, value).to_dict() for scores, value in pairs]
        out[combination_name(detector, threshold)] = average([{f: r[f] for f in FIELDS} for r in rows])
    return out


def check_reproduced(got: Dict[str, float], recorded: Dict[str, float]) -> None:
    """Raise unless every field both runs report has the same value."""
    for field in set(got) & set(recorded):
        if not math.isclose(got[field], recorded[field], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"{field}: {got[field]} does not reproduce the recorded {recorded[field]}")


def run_seed(source: Dict, recorded: Dict, methods: List[str]) -> Dict:
    """One benchmark seed of the source run: every method's removal at the primary budget, crossed."""
    settings = source["attribution"]
    table = source["detector"]
    spec = DetectorSpec.parse(table["name"], {k: v for k, v in table.items() if k != "name"})
    config = BenchmarkConfig(seed=recorded["seed"], **source["base"])
    ctx = SeedContext(spec, generate_benchmark(config), settings)
    evaluator = CleaningEvaluator(
        ctx.factory,
        ctx.seeds("evaluation_seed_offsets"),
        ctx.bench,
        ctx.units,
        {HELD_OUT: held_out_window(config, settings["held_out"])},
        settings["folds"],
        settings["quantile"],
        ctx.seed,
    )
    out = {}
    for method in methods:
        cell = cell_of(recorded, method, settings["primary_budget"])
        out[method] = crossed(evaluator, CleaningPlan(method, tuple(cell["removed"][0])))
        check_reproduced(out[method][combination_name(CLEANED, CLEANED)], cell[HELD_OUT])
        check_reproduced(
            out[method][combination_name(ORIGINAL, ORIGINAL)], recorded["grid"]["fixed"][NONE][HELD_OUT]
        )
    return {"seed": recorded["seed"], "methods": out}


def summary_for(per_seed: List[Dict]) -> Dict:
    """Per method and combination, mean and spread over seeds and the paired chain-detection gain over the original."""
    base = combination_name(ORIGINAL, ORIGINAL)
    out: Dict[str, Dict] = {}
    for method in per_seed[0]["methods"]:
        cells = {c: [r["methods"][method][c] for r in per_seed] for c in per_seed[0]["methods"][method]}
        chains = {c: [row["chain_detection_rate"] for row in rows] for c, rows in cells.items()}
        out[method] = {
            c: {**summarise(rows, FIELDS), "chain_gain": paired_comparison(chains[c], chains[base]).to_dict()}
            for c, rows in cells.items()
        }
    return out


def run(config_path: Path) -> Path:
    """Cross detectors and thresholds for every seed of the source run and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    directory = Path(spec["source"])
    source = tomllib.loads((directory / "config.toml").read_text(encoding="utf-8"))
    recorded = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    per_seed = [run_seed(source, row, spec["methods"]) for row in recorded["per_seed"]]
    metrics = {
        "per_seed": per_seed,
        "summary": summary_for(per_seed),
        "source": spec["source"],
        "note": "synthetic benchmark; no real data",
    }
    script = Path(__file__).read_bytes()
    return recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/cleaning_threshold_effect.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
