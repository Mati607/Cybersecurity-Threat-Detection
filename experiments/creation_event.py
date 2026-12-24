"""Does the event that created a process decide its anomaly score?

A trial of ``experiments.event_explanations`` on seeds 0 and 1 suggested
that removing a single event undoes most of what raises a malicious process's
anomaly score. This experiment tests on other seeds whether that event is the
fork that created the process, which in the notebooks' directed graph is the
only event that delivers a message to it. It records

* the fall in the anomaly score of every forked test process without its
  creation event, without only the event's message or tokens, without all of
  the process's other attack steps, and with nothing but the creation event;
* mean scores, the fraction of scores at the architecture's floor (see
  :func:`xpids.explain.creation.score_floor`) and type-rule flags of malicious and benign processes, split
  into forked processes and roots of the window;
* process ROC AUC overall and within each of the two strata, next to the ROC
  AUC of merely having been forked;
* the same detection measures for detectors trained and applied without the
  messages that reach processes, or without any message, and the ROC AUC of
  each attack template.

Values are averaged over classifier seeds first; summaries and tests are over
benchmark seeds. All results are on the synthetic benchmark.

Run: ``python -m experiments.creation_event --config configs/creation_event.toml``
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import tomllib
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Set

from experiments.event_explanations import json_ready, mean_rows, summarise
from xpids.detectors import DroppedMessages, FlashConfig, FlashDetector, MessageAblatedFlash
from xpids.evaluation import average_precision, template_roc_auc
from xpids.explain import LocalEventModel, StratifiedAuc, creation_effect, forked_processes, score_floor, stratum_means
from xpids.paired import holm_adjusted, paired_comparison
from xpids.results import RunRecorder
from xpids.synth import Benchmark, BenchmarkConfig, generate_benchmark
from xpids.truth import Split

Row = Dict[str, float]


def window_processes(bench: Benchmark) -> List[str]:
    """Process UUIDs of the test window in node order."""
    return [u for u in bench.test.node_order() if bench.test.nodes[u].is_process()]


def detection_rows(
    detector: FlashDetector, bench: Benchmark, forked: Set[str], tolerance: float
) -> Dict[str, Row]:
    """Detection quality by stratum and by template, and score statistics of each stratum."""
    processes = window_processes(bench)
    malicious = bench.truth.malicious_processes(Split.TEST)
    by_node = detector.score_by_node(bench.test)
    scores = {u: by_node[u] for u in processes}
    flags = dict(zip(bench.test.node_order(), detector.disagrees(bench.test)))
    quality = StratifiedAuc.of(scores, malicious, forked).to_dict()
    quality["average_precision"] = average_precision(list(scores.values()), [int(u in malicious) for u in processes])
    limit = score_floor(detector.config.classifier.classes) + tolerance

    def means(values: Row) -> Row:
        return {k: v["mean"] for k, v in stratum_means(values, malicious, forked).items()}

    return {
        "quality": quality,
        "templates": template_roc_auc(bench, by_node),
        "mean_score": means(scores),
        "at_floor": means({u: float(s <= limit) for u, s in scores.items()}),
        "flag_rate": means({u: float(flags[u]) for u in processes}),
    }


def effect_rows(detector: FlashDetector, bench: Benchmark, forked: Set[str]) -> Dict[str, Row]:
    """Mean creation effects of forked malicious and forked benign processes."""
    steps = bench.truth.attack_step_edges(Split.TEST)
    malicious = bench.truth.malicious_processes(Split.TEST)
    rows: Dict[str, List[Row]] = {"malicious": [], "benign": []}
    for target in sorted(forked):
        effect = creation_effect(LocalEventModel(detector, bench.test, target), steps)
        rows["malicious" if target in malicious else "benign"].append(effect.to_dict())
    return {name: mean_rows(group) for name, group in rows.items()}


def run_seed(seed: int, overrides: Dict, spec: Dict) -> Dict:
    """All classifier seeds and message ablations on one benchmark, averaged over classifier seeds."""
    bench = generate_benchmark(BenchmarkConfig(seed=seed, **spec["base"], **overrides))
    labels, forked = bench.observed_train_labels(), forked_processes(bench.test)
    config = FlashConfig.from_dict(spec["detector"])
    config = dataclasses.replace(config, embedding=dataclasses.replace(config.embedding, seed=seed))
    embedding = FlashDetector(config).embedding.fit(list(bench.train.node_tokens().values()))
    detection: Dict[str, List[Dict[str, Row]]] = {d.value: [] for d in DroppedMessages}
    effects = []
    for offset in spec["classifier_seeds"]:
        classifier = dataclasses.replace(config.classifier, seed=1000 * offset + seed)
        for dropped in DroppedMessages:
            detector = MessageAblatedFlash(dataclasses.replace(config, classifier=classifier), embedding, dropped)
            detector.fit(bench.train, labels)
            detection[dropped.value].append(detection_rows(detector, bench, forked, spec["floor_tolerance"]))
            if dropped is DroppedMessages.NONE:
                effects.append(effect_rows(detector, bench, forked))
    malicious = bench.truth.malicious_processes(Split.TEST)
    counts = stratum_means(dict.fromkeys(window_processes(bench), 0.0), malicious, forked)
    return {
        "seed": seed,
        "counts": {k: v["count"] for k, v in counts.items()},
        "effects": {g: mean_rows([e[g] for e in effects]) for g in ("malicious", "benign")},
        "detection": {
            name: {part: mean_rows([r[part] for r in rows]) for part in rows[0]} for name, rows in detection.items()
        },
    }


def summarise_setting(per_seed: Sequence[Dict]) -> Dict:
    """Mean and spread over seeds of every recorded value."""
    return {
        "counts": summarise([s["counts"] for s in per_seed]),
        "effects": {g: summarise([s["effects"][g] for s in per_seed]) for g in ("malicious", "benign")},
        "detection": {
            name: {part: summarise([s["detection"][name][part] for s in per_seed]) for part in parts}
            for name, parts in per_seed[0]["detection"].items()
        },
    }


def difference(per_seed: Sequence[Dict], first: Callable[[Dict], float], second: Callable[[Dict], float]) -> Dict:
    """Paired comparison of two per-seed values over the seeds where both are defined."""
    pairs = [(first(s), second(s)) for s in per_seed]
    defined = [p for p in pairs if not any(math.isnan(v) for v in p)]
    return paired_comparison([a for a, _ in defined], [b for _, b in defined]).to_dict()


def primary_tests(per_seed: Sequence[Dict]) -> Dict[str, Dict]:
    """The two declared tests with Holm-adjusted p-values."""
    tests = {
        "creation_vs_other_steps": difference(
            per_seed, lambda s: s["effects"]["malicious"]["event"], lambda s: s["effects"]["malicious"]["other_steps"]
        ),
        "within_forked_vs_within_root": difference(
            per_seed,
            lambda s: s["detection"]["none"]["quality"]["within_forked"],
            lambda s: s["detection"]["none"]["quality"]["within_root"],
        ),
    }
    adjusted = holm_adjusted({name: t["p_value"] for name, t in tests.items()})
    return {name: {**t, "holm_p_value": adjusted[name]} for name, t in tests.items()}


def ablation_tests(per_seed: Sequence[Dict]) -> Dict[str, Dict[str, Dict]]:
    """Uncorrected comparisons of both message ablations with the full detector."""
    fields = ("overall", "within_forked", "within_root", "average_precision")
    return {
        name: {
            f: difference(
                per_seed,
                lambda s, n=name, f=f: s["detection"][n]["quality"][f],
                lambda s, f=f: s["detection"]["none"]["quality"][f],
            )
            for f in fields
        }
        for name in (DroppedMessages.TO_PROCESSES.value, DroppedMessages.ALL.value)
    }


def run(config_path: Path) -> Path:
    """Run every setting and seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    settings = {}
    for name, overrides in spec["settings"].items():
        per_seed = [run_seed(seed, overrides, spec) for seed in spec["seeds"]]
        settings[name] = {
            "per_seed": per_seed,
            "summary": summarise_setting(per_seed),
            "secondary_ablations": ablation_tests(per_seed),
        }
    metrics = {
        "settings": settings,
        "primary": {
            "setting": spec["primary_setting"],
            "results": primary_tests(settings[spec["primary_setting"]]["per_seed"]),
        },
        "note": "synthetic benchmark; no real data",
    }
    script = Path(__file__).read_bytes()
    return recorder.write(
        text, json_ready(metrics), {"experiment_script_sha256": hashlib.sha256(script).hexdigest()}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/creation_event.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
