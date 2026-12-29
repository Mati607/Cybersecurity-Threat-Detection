"""Attributing a calibrated combination of detectors to training units.

:class:`~xpids.detectors.routed.RoutedDetector` adds the surprisals of several
component detectors. Attribution methods work on one component at a time: a
token detector is cheap enough to refit without each training unit, and the
graph classifier has influence functions. This module carries the components'
attributions through the scales, so that they add up in the units of the
combined score instead of in two units that cannot be compared.

For a target with component scores ``s_c`` and a unit whose removal changes
them by ``d_c``, the attribution is ``S(s + d) - S(s)``, where ``S`` is the
calibrated map from component scores to surprisal. The map itself is held
fixed: removing a unit also removes its scores from the scales, and that
effect is not included. Below the tail the map is a step function, so a small
change that crosses no training score is attributed nothing.

Not responsible for: computing the components' attributions (see
:mod:`xpids.attribution.loo` and :mod:`xpids.attribution.whole_classifier`).
"""

from __future__ import annotations

from typing import Mapping, Tuple

import numpy as np

from xpids.attribution.loo import AttributionMatrix
from xpids.detectors.routed import RoutedDetector, process_strata
from xpids.graph import ProvenanceGraph


def calibrated_attribution(
    detector: RoutedDetector, test: ProvenanceGraph, components: Mapping[str, AttributionMatrix]
) -> AttributionMatrix:
    """Attributions of ``detector``'s surprisals from those of its components.

    ``components`` needs one matrix per component that ``detector`` uses, all
    with the same units and targets; the targets are processes of ``test``.
    """
    units, targets = _shared_axes(components)
    missing = set(detector.used_components()) - set(components)
    if missing:
        raise KeyError(f"no attribution for components {sorted(missing)}")
    strata = process_strata(test)
    baseline = np.zeros(len(targets))
    deltas = np.zeros((len(units), len(targets)))
    for column, target in enumerate(targets):
        names = detector.routes[strata[target]]
        scale = detector.scales[strata[target]]
        scores = {name: float(components[name].baseline[column]) for name in names}
        baseline[column] = scale.surprisal(scores)
        for row in range(len(units)):
            changed = {name: scores[name] + float(components[name].deltas[row, column]) for name in names}
            deltas[row, column] = scale.surprisal(changed) - baseline[column]
    return AttributionMatrix(units, targets, baseline, deltas)


def _shared_axes(components: Mapping[str, AttributionMatrix]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    axes = {(m.units, m.targets) for m in components.values()}
    if len(axes) != 1:
        raise ValueError("component attributions must cover the same units and targets, in the same order")
    return axes.pop()
