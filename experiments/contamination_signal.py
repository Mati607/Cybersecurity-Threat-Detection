"""Can unit scores tell a contaminated training window from a clean one?

``experiments.cleaning_budget`` selected the gap rule for every ranking, a
rule that always removes something, because no outlier cut on its grid did
better; for Gauss-Newton influence the best outlier cut was the strictest on
the grid. This follow-up, written after seeing that result, asks whether the
grid was too short or the signal is missing. On the same *development*
windows (the confirmation windows are not touched) it records, for every
ranking,

* the largest robust z-score and the widest gap (in the same units), and how
  well each separates contaminated from clean windows (ROC AUC over windows);
* the best mean F1 that any single outlier cut could reach on these windows,
  and the best for the gap rule when it may abstain below a cut on the
  largest z-score. Both cuts are fitted to the windows they are scored on,
  so these values are upper bounds for this family of rules on these
  windows, not estimates of performance.

All results are on the synthetic benchmark.

Run: ``python -m experiments.contamination_signal --config configs/contamination_signal.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Mapping, Sequence, Tuple

from experiments.cleaning_budget import RANKINGS, ranked_window, rate_key
from experiments.flash_detector import DetectorSpec
from xpids.evaluation import roc_auc
from xpids.results import RunRecorder
from xpids.stopping import removal_quality, robust_z_scores, widest_gap

TOP_Z, WIDEST_GAP = "top_z", "widest_gap"
BudgetRule = Callable[["WindowSignal", float], int]


@dataclass(frozen=True)
class WindowSignal:
    """One ranking's robust z-scores on one window, in descending order, and which of those units are contaminated."""

    seed: int
    rate: float
    z: Tuple[float, ...]
    contaminated: Tuple[bool, ...]
    max_budget: int

    @classmethod
    def of(
        cls, seed: int, rate: float, scores: Mapping[str, float], positives: FrozenSet[str], max_budget: int
    ) -> "WindowSignal":
        """Rank ``scores`` (ties by unit order) and keep each unit's z-score and ground truth."""
        z = robust_z_scores(scores)
        order = sorted(z, key=lambda u: -z[u])
        return cls(seed, rate, tuple(z[u] for u in order), tuple(u in positives for u in order), max_budget)

    @property
    def gap_budget(self) -> int:
        """Units above the widest gap."""
        return widest_gap({str(i): v for i, v in enumerate(self.z)}, self.max_budget)

    def statistics(self) -> Dict[str, float]:
        """The two window-level statistics."""
        k = self.gap_budget
        return {TOP_Z: self.z[0], WIDEST_GAP: self.z[k - 1] - self.z[k]}

    def f1(self, budget: int) -> float:
        """F1 of removing the ``budget`` highest units."""
        positives = {i for i, hit in enumerate(self.contaminated) if hit}
        return removal_quality(set(range(budget)), positives).f1


def outlier_budget(window: WindowSignal, cut: float) -> int:
    """Units above ``cut``, up to the window's limit."""
    return min(window.max_budget, sum(v > cut for v in window.z))


def abstaining_gap_budget(window: WindowSignal, cut: float) -> int:
    """The gap rule's budget, or nothing when no unit scores above ``cut``."""
    return window.gap_budget if window.z[0] > cut else 0


def best_cut(windows: Sequence[WindowSignal], rule: BudgetRule) -> Dict[str, float]:
    """The cut with the highest mean F1 on ``windows`` and that F1; the largest such cut wins ties.

    A rule's budgets change only at an observed z-score, so trying each
    observed value and one value below all of them covers every cut.
    """
    values = sorted({v for w in windows for v in w.z[: w.max_budget + 1]}, reverse=True)
    candidates = [*values, values[-1] - 1.0]
    means = [math.fsum(w.f1(rule(w, c)) for w in windows) / len(windows) for c in candidates]
    best = max(means)
    return {"cut": candidates[means.index(best)], "mean_f1": best}


def summary_for(windows: Sequence[WindowSignal]) -> Dict:
    """Separation of clean from contaminated windows and the in-sample bounds of both rule families."""
    labels = [int(any(w.contaminated)) for w in windows]
    statistics = [w.statistics() for w in windows]
    rates = sorted({w.rate for w in windows})
    return {
        "separation_roc_auc": {name: roc_auc([s[name] for s in statistics], labels) for name in (TOP_Z, WIDEST_GAP)},
        "range_by_rate": {
            rate_key(rate): {
                name: [f([s[name] for s, w in zip(statistics, windows) if w.rate == rate]) for f in (min, max)]
                for name in (TOP_Z, WIDEST_GAP)
            }
            for rate in rates
        },
        "gap_rule_mean_f1": math.fsum(w.f1(w.gap_budget) for w in windows) / len(windows),
        "best_outlier_cut_in_sample": best_cut(windows, outlier_budget),
        "best_abstaining_gap_in_sample": best_cut(windows, abstaining_gap_budget),
    }


def collect(source: Dict) -> Dict[str, List[WindowSignal]]:
    """Every ranking's signal on every development window of the source configuration."""
    table, settings = source["detector"], source["cleaning"]
    spec = DetectorSpec.parse(table["name"], {k: v for k, v in table.items() if k != "name"})
    out: Dict[str, List[WindowSignal]] = {r: [] for r in RANKINGS}
    for rate in settings["development"]["rates"]:
        for seed in settings["development"]["seeds"]:
            window = ranked_window(spec, source["base"], settings, seed, rate)
            positives = frozenset(window.contaminated)
            for ranking, scores in window.scores.items():
                out[ranking].append(
                    WindowSignal.of(seed, rate, scores, positives, settings["stopping"]["max_budget"])
                )
    return out


def run(config_path: Path) -> Path:
    """Recompute the development rankings of the source configuration and record their signal."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    signals = collect(tomllib.loads(Path(spec["source_config"]).read_text(encoding="utf-8")))
    metrics = {
        "summary": {r: summary_for(windows) for r, windows in signals.items()},
        "windows": {
            r: [
                {
                    "seed": w.seed,
                    "rate": w.rate,
                    "top_z_scores": list(w.z[: w.max_budget + 1]),
                    "contaminated": list(w.contaminated[: w.max_budget + 1]),
                    "contaminated_units": sum(w.contaminated),
                    **w.statistics(),
                }
                for w in windows
            ]
            for r, windows in signals.items()
        },
        "source_config": spec["source_config"],
        "note": "synthetic benchmark; no real data",
    }
    script = Path(__file__).read_bytes()
    return recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/contamination_signal.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
