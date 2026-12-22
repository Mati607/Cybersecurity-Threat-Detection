"""Evaluation harness for node-level provenance detectors.

Scores are evaluated against the benchmark's exact ground truth in two ways:

* threshold-free ranking quality (ROC AUC and average precision) over all
  test nodes and over test processes;
* decisions at a threshold calibrated on the training window only, by
  out-of-fold scoring of training processes (:func:`calibrate_threshold`), so
  that no test label or test score influences the threshold. At that
  threshold the harness reports process-level precision, recall, F1, the
  false-alarm count and rate, and which planted attack chains were detected
  (a chain counts as detected when any of its processes is flagged).

Not responsible for: training detectors beyond calling ``fit`` or choosing
what to compare.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Sequence

from xpids.detectors.base import NodeDetector
from xpids.synth.generator import Benchmark
from xpids.truth import Split

DetectorFactory = Callable[[], NodeDetector]


@dataclass(frozen=True)
class BinaryCounts:
    """Confusion counts of binary decisions; undefined ratios are reported as 0."""

    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int

    @classmethod
    def from_decisions(cls, flagged: Sequence[bool], labels: Sequence[int]) -> "BinaryCounts":
        """Count decisions ``flagged`` against binary ``labels``."""
        pairs = list(zip(flagged, labels))
        return cls(
            true_positives=sum(1 for f, y in pairs if f and y),
            false_positives=sum(1 for f, y in pairs if f and not y),
            false_negatives=sum(1 for f, y in pairs if not f and y),
            true_negatives=sum(1 for f, y in pairs if not f and not y),
        )

    @property
    def precision(self) -> float:
        flagged = self.true_positives + self.false_positives
        return self.true_positives / flagged if flagged else 0.0

    @property
    def recall(self) -> float:
        positives = self.true_positives + self.false_negatives
        return self.true_positives / positives if positives else 0.0

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0

    @property
    def false_positive_rate(self) -> float:
        negatives = self.false_positives + self.true_negatives
        return self.false_positives / negatives if negatives else 0.0


def average_ranks(values: Sequence[float]) -> List[float]:
    """1-based ranks of ``values`` in ascending order, ties sharing their mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve (Mann–Whitney form, ties count one half); NaN without both classes."""
    positives = sum(1 for y in labels if y)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return math.nan
    ranks = average_ranks(scores)
    rank_sum = sum(r for r, y in zip(ranks, labels) if y)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def average_precision(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Step-wise average precision over distinct score thresholds; NaN without positives.

    Tied scores enter together, so the value does not depend on the order of
    tied items.
    """
    positives = sum(1 for y in labels if y)
    if positives == 0:
        return math.nan
    by_score: Dict[float, List[int]] = {}
    for score, label in zip(scores, labels):
        by_score.setdefault(score, []).append(1 if label else 0)
    hits = flagged = 0
    total = 0.0
    for score in sorted(by_score, reverse=True):
        group = by_score[score]
        new_hits = sum(group)
        hits += new_hits
        flagged += len(group)
        total += (new_hits / positives) * (hits / flagged)
    return total


def upper_quantile(values: Sequence[float], quantile: float) -> float:
    """The ``ceil(quantile * n)``-th smallest value (the 'higher' empirical quantile)."""
    if not values:
        raise ValueError("no values")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must be in (0, 1]")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(quantile * len(ordered))) - 1]


def training_processes(bench: Benchmark) -> List[str]:
    """Process UUIDs of the training window in node order."""
    return [u for u in bench.train.node_order() if bench.train.nodes[u].is_process()]


def out_of_fold_scores(factory: DetectorFactory, bench: Benchmark, folds: int, seed: int) -> Dict[str, float]:
    """Score every training process with a detector fitted without that process's fold.

    Processes are shuffled with ``seed`` and dealt into ``folds`` folds. For
    each fold, the detector is fitted on the training graph without the
    events the fold's processes performed, using the observed (possibly
    noisy) labels, and scores the fold's processes in the full training graph.
    """
    if folds < 2:
        raise ValueError("need at least two folds")
    processes = training_processes(bench)
    random.Random(seed).shuffle(processes)
    observed = dict(zip(bench.train.node_order(), bench.observed_train_labels()))
    held_out_scores: Dict[str, float] = {}
    for fold in range(folds):
        held_out = processes[fold::folds]
        fit_graph = bench.train.without_actors(held_out)
        labels = [observed[u] for u in fit_graph.node_order()]
        scores = factory().fit(fit_graph, labels).score_by_node(bench.train)
        held_out_scores.update({u: scores[u] for u in held_out})
    return held_out_scores


def calibrate_threshold(factory: DetectorFactory, bench: Benchmark, folds: int = 5,
                        quantile: float = 0.95, seed: int = 0) -> float:
    """Decision threshold from the training window alone.

    The threshold is the upper ``quantile`` of out-of-fold training-process
    scores; a test process is flagged when its score is strictly above it, so
    at most about ``1 - quantile`` of benign training processes would be
    flagged.
    """
    return upper_quantile(list(out_of_fold_scores(factory, bench, folds, seed).values()), quantile)


@dataclass(frozen=True)
class DetectionReport:
    """Evaluation of one detector's test scores on one benchmark."""

    detector: str
    threshold: float
    node_roc_auc: float
    node_average_precision: float
    process_roc_auc: float
    process_average_precision: float
    process_precision: float
    process_recall: float
    process_f1: float
    false_alarms: int
    false_alarm_rate: float
    chains_detected: int
    chains_total: int
    detected_by_template: Dict[str, float] = field(default_factory=dict)

    @property
    def chain_detection_rate(self) -> float:
        return self.chains_detected / self.chains_total if self.chains_total else 0.0

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output, including the chain detection rate."""
        values = asdict(self)
        values["chain_detection_rate"] = self.chain_detection_rate
        return values


def evaluate_scores(detector: str, bench: Benchmark, scores: Dict[str, float], threshold: float) -> DetectionReport:
    """Evaluate test-node ``scores`` (keyed by UUID) against the benchmark's ground truth."""
    order = bench.test.node_order()
    node_labels = bench.truth.binary_labels(Split.TEST, order)
    node_scores = [scores[u] for u in order]
    process_ids = [u for u in order if bench.test.nodes[u].is_process()]
    malicious = bench.truth.malicious_processes(Split.TEST)
    process_labels = [1 if u in malicious else 0 for u in process_ids]
    process_scores = [scores[u] for u in process_ids]
    counts = BinaryCounts.from_decisions([s > threshold for s in process_scores], process_labels)
    flagged = {u for u in process_ids if scores[u] > threshold}
    chains = bench.truth.chains_in(Split.TEST)
    detected = [c for c in chains if c.processes & flagged]
    return DetectionReport(
        detector=detector,
        threshold=threshold,
        node_roc_auc=roc_auc(node_scores, node_labels),
        node_average_precision=average_precision(node_scores, node_labels),
        process_roc_auc=roc_auc(process_scores, process_labels),
        process_average_precision=average_precision(process_scores, process_labels),
        process_precision=counts.precision,
        process_recall=counts.recall,
        process_f1=counts.f1,
        false_alarms=counts.false_positives,
        false_alarm_rate=counts.false_positive_rate,
        chains_detected=len(detected),
        chains_total=len(chains),
        detected_by_template=_template_detection(chains, detected),
    )


def _template_detection(chains, detected) -> Dict[str, float]:
    found = {c.chain_id for c in detected}
    result: Dict[str, float] = {}
    for template in sorted({c.template for c in chains}):
        members = [c for c in chains if c.template == template]
        result[template] = sum(1 for c in members if c.chain_id in found) / len(members)
    return result


def template_roc_auc(bench: Benchmark, scores: Dict[str, float]) -> Dict[str, float]:
    """Process ROC AUC of each attack template's test processes against all benign test processes.

    Malicious processes of the other templates are left out, so a value says
    how well that template alone is separated from benign activity.
    """
    processes = [u for u in bench.test.node_order() if bench.test.nodes[u].is_process()]
    malicious = bench.truth.malicious_processes(Split.TEST)
    benign = [scores[u] for u in processes if u not in malicious]
    members: Dict[str, set] = {}
    for chain in bench.truth.chains_in(Split.TEST):
        members.setdefault(chain.template, set()).update(chain.processes)
    result = {}
    for template in sorted(members):
        own = [scores[u] for u in processes if u in members[template]]
        result[template] = roc_auc(own + benign, [1] * len(own) + [0] * len(benign))
    return result


def evaluate_detector(factory: DetectorFactory, bench: Benchmark, folds: int = 5,
                      quantile: float = 0.95, seed: int = 0) -> DetectionReport:
    """Calibrate on training, fit on the full training window, and evaluate on test."""
    threshold = calibrate_threshold(factory, bench, folds, quantile, seed)
    detector = factory().fit(bench.train, bench.observed_train_labels())
    return evaluate_scores(detector.name, bench, detector.score_by_node(bench.test), threshold)
