"""Scores of training processes from detectors that were not fitted on them."""

from __future__ import annotations

import random
from typing import Callable, Dict, Sequence

from xpids.detectors.base import NodeDetector, check_labels
from xpids.graph import ProvenanceGraph

DetectorFactory = Callable[[], NodeDetector]


def cross_fitted_scores(
    factory: DetectorFactory, graph: ProvenanceGraph, labels: Sequence[int], folds: int, seed: int
) -> Dict[str, float]:
    """Score every process of ``graph`` with a detector fitted without that process's fold.

    Processes are shuffled with ``seed`` and dealt into ``folds`` folds. For
    each fold, the detector is fitted on ``graph`` without the events the
    fold's processes performed, using ``labels`` (the observed, possibly
    noisy node labels), and scores the fold's processes in the full graph.
    """
    if folds < 2:
        raise ValueError("need at least two folds")
    check_labels(graph, labels)
    order = graph.node_order()
    processes = [u for u in order if graph.nodes[u].is_process()]
    random.Random(seed).shuffle(processes)
    observed = dict(zip(order, labels))
    held_out_scores: Dict[str, float] = {}
    for fold in range(folds):
        held_out = processes[fold::folds]
        fit_graph = graph.without_actors(held_out)
        fit_labels = [observed[u] for u in fit_graph.node_order()]
        scores = factory().fit(fit_graph, fit_labels).score_by_node(graph)
        held_out_scores.update({u: scores[u] for u in held_out})
    return held_out_scores
