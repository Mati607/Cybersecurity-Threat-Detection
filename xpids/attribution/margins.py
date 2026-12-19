"""Correct-class margins of the GraphSAGE classifier and their per-node parameter gradients.

TRAK (:mod:`xpids.attribution.trak`) describes every training example and
every target by the gradient of one scalar model output with respect to the
parameters. For a softmax classifier the output it uses is the correct-class
margin

    ``f_i = log p_i[y_i] - log(1 - p_i[y_i])``,

the log-odds of the node's label, where ``p_i`` is the network output of
node ``i`` (:attr:`~xpids.sage.ForwardCache.probabilities`). Its gradient
with respect to the pre-softmax output ``y2`` has the closed form

    ``d f_i / d y2_i = (e_{y_i} - p_i) / (1 - p_i[y_i])``,

which is 1 in the label's coordinate and ``-p_i[c] / (1 - p_i[y_i])`` in
every other coordinate ``c``. Under a single softmax with cross-entropy
(``SageConfig.double_softmax=False``) the loss gradient of node ``i`` is
``-(1 - p_i[y_i])`` times the margin gradient, which is the identity TRAK's
re-weighting relies on. Under the notebooks' double softmax the loss is
taken on a second softmax of ``p_i``, so that identity holds only
approximately.

The anomaly score of :class:`~xpids.detectors.flash.FlashDetector` is
``s = 1 - p[y]``, a monotone decreasing function of the margin with
``d s / d f = -p[y] (1 - p[y])`` (:func:`score_per_margin`).

Gradients are taken in evaluation mode (no dropout) and for a whole graph:
a node's margin depends on its neighbours' features through the two
neighbourhood averages, and its gradient covers every parameter of both
layers, flattened in the order of :func:`~xpids.attribution.tracin.flatten`.

Not responsible for: training the classifier or attributing anything (see
:mod:`xpids.attribution.trak`).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from xpids.attribution.tracin import GraphInputs, flatten
from xpids.sage import GraphSageClassifier

MARGIN_EPS = 1e-12


def label_probabilities(probabilities: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    """``p_i[y_i]`` for every row ``i``."""
    labels = np.asarray(labels, dtype=np.int64)
    return probabilities[np.arange(len(labels)), labels]


def margins(probabilities: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    """Correct-class margins ``log p[y] - log(1 - p[y])``, with ``1 - p[y]`` floored at ``MARGIN_EPS``."""
    p = label_probabilities(probabilities, labels)
    return np.log(np.maximum(p, MARGIN_EPS)) - np.log(np.maximum(1.0 - p, MARGIN_EPS))


def margin_output_gradient(probabilities: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    """``d f_i / d y2_i = (e_{y_i} - p_i) / (1 - p_i[y_i])`` for every row, shape ``(n, classes)``."""
    labels = np.asarray(labels, dtype=np.int64)
    onehot = np.eye(probabilities.shape[1])[labels]
    rest = np.maximum(1.0 - label_probabilities(probabilities, labels), MARGIN_EPS)
    return (onehot - probabilities) / rest[:, None]


def score_per_margin(probabilities: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    """``d s / d f = -p[y] (1 - p[y])`` for the anomaly score ``s = 1 - p[y]``, per row."""
    p = label_probabilities(probabilities, labels)
    return -p * (1.0 - p)


def node_margin_gradients(classifier: GraphSageClassifier, inputs: GraphInputs, rows: Sequence[int]) -> np.ndarray:
    """Gradient of each listed node's margin with respect to every parameter, one flattened row per node.

    One forward pass is shared; each row needs one backward pass through the
    whole graph, because a node's margin depends on its neighbourhood.
    """
    cache = classifier.forward(inputs.features, inputs.structure)
    rows = np.asarray(rows, dtype=np.int64)
    out_grad = margin_output_gradient(cache.probabilities[rows], inputs.labels[rows])
    size = sum(value.size for value in classifier.params.values())
    gradients = np.zeros((len(rows), size))
    for k, row in enumerate(rows):
        grad_y2 = np.zeros_like(cache.probabilities)
        grad_y2[row] = out_grad[k]
        gradients[k] = flatten(classifier.backward(cache, inputs.structure, grad_y2))
    return gradients
