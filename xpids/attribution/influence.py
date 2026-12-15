"""Influence functions and representer points on the classifier's final layer.

Exact leave-group-out retraining (:mod:`xpids.attribution.loo`) refits the
detector once per training unit. Influence functions (Koh and Liang, 2017)
replace the refit by a second-order approximation around the fitted
parameters, and representer points (Yeh et al., 2018) by a decomposition of
the final layer; both need one fitted model and no checkpoints.

**The final layer as a linear model.** The second ``SAGEConv`` layer of
:class:`~xpids.sage.GraphSageClassifier` computes, for node ``i``,
``z_i = Theta^T phi_i`` with ``phi_i = [mean of in-neighbours' h1, h1_i, 1]``
and ``Theta`` the stacked ``W_l2``, ``W_r2`` and ``b_l2``. Holding the first
layer fixed, ``phi_i`` does not depend on ``Theta``, so every node's loss is
a function ``l_i(z_i)`` of a linear map of ``Theta``. Its gradient is the
outer product ``phi_i (dl_i/dz_i)^T`` and its Hessian the Kronecker product
``phi_i phi_i^T (x) A_i`` with ``A_i`` the ``classes x classes`` Hessian of
``l_i`` in ``z_i``. The whole final-layer Hessian is therefore built from
one forward pass, with no autograd framework.

**Objective.** :meth:`~xpids.sage.GraphSageClassifier.fit` adds
``weight_decay * theta`` to the gradient, so it descends
``L(theta) = (1/N) sum_i l_i + (weight_decay / 2) |theta|^2``, whose
final-layer Hessian is ``H = (1/N) sum_i phi_i phi_i^T (x) A_i +
weight_decay * I``.

**Estimates.** With ``g_u`` the gradient of unit ``u``'s share
``(1/N) sum_{i in u} l_i`` of the loss and ``grad s_t`` the gradient of
target ``t``'s anomaly score ``1 - P(true type)``, each estimate of
``delta[u, t] = s_without_u(t) - s(t)`` (the sign convention of
:mod:`xpids.attribution.loo`) is ``g_u^T P grad s_t``:

* :attr:`InfluenceVariant.INFLUENCE`: ``P = (H + damping * I)^{-1}``. At a
  minimiser of ``L``, removing ``u`` moves the parameters by about
  ``H^{-1} g_u``.
* :attr:`InfluenceVariant.NEWTON`: ``P = (H - H_u + damping * I)^{-1}`` with
  ``H_u`` the unit's own share of the Hessian, one Newton step on the
  objective without ``u``. For a quadratic objective this is the exact
  change in the minimiser, which the tests check against ridge regression
  refits.
* :attr:`InfluenceVariant.REPRESENTER`: ``P = I / weight_decay``. At a
  stationary point of ``L`` in ``Theta``, ``Theta = sum_i phi_i alpha_i^T``
  with ``alpha_i = -(dl_i/dz_i) / (weight_decay * N)``, so a target's output
  is ``sum_i alpha_i (phi_i . phi_t)`` and unit ``u`` contributes
  ``sum_{i in u} alpha_i (phi_i . phi_t)``. Taking that contribution away
  and following the score's gradient in ``z_t`` gives
  ``(1 / weight_decay) g_u . grad s_t``: the representer estimate ranks
  units exactly as a final-layer gradient inner product does.

**Caveats.** The per-node Hessians ``A_i`` are not positive semi-definite
(the output is L2-normalised and, by default, passed through two softmaxes),
so ``H`` can be indefinite; the spectrum is shifted to be non-negative before
``damping`` is added, and the shift is reported. The classifier is trained
for a fixed number of Adam epochs with dropout, so it is not at a stationary
point; :class:`HessianDiagnostics` reports how far it is. As with TracIn,
the estimates see only the classifier (here only its final layer): changes
to the token embedding, to the first layer and to the neighbourhood averages
of remaining nodes are ignored, and the loss keeps its ``1/N`` weights where
a refit renormalises over the remaining nodes.

Not responsible for: fitting the detector, or judging attributions (see
:mod:`xpids.attribution.agreement` and :mod:`xpids.attribution.quality`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xpids.attribution.tracin import GraphInputs
from xpids.sage import GraphSageClassifier, l2_normalize, l2_normalize_backward, softmax, softmax_backward


@dataclass(frozen=True)
class LastLayerView:
    """The final layer of a fitted classifier on one graph, as a linear model.

    ``features[i]`` is ``phi_i`` (in-neighbour mean of the hidden layer, the
    node's own hidden vector, and a constant 1); ``outputs[i]`` is ``z_i``
    before L2 normalisation.
    """

    features: np.ndarray
    outputs: np.ndarray
    labels: np.ndarray

    @classmethod
    def of(cls, classifier: GraphSageClassifier, inputs: GraphInputs) -> "LastLayerView":
        """View of ``classifier``'s final layer on ``inputs`` (evaluation mode)."""
        cache = classifier.forward(inputs.features, inputs.structure)
        features = np.hstack([cache.agg2, cache.h1, np.ones((len(cache.h1), 1))])
        theta = last_layer_parameters(classifier).reshape(features.shape[1], -1)
        return cls(features, features @ theta, inputs.labels)

    @property
    def classes(self) -> int:
        """Number of output classes."""
        return self.outputs.shape[1]

    def parameter_gradients(self, output_gradients: np.ndarray) -> np.ndarray:
        """Per-node final-layer gradients ``phi_i (x) d_i``, one flattened row per node."""
        return (self.features[:, :, None] * output_gradients[:, None, :]).reshape(len(self.features), -1)


def last_layer_parameters(classifier: GraphSageClassifier) -> np.ndarray:
    """``W_l2``, ``W_r2`` and ``b_l2`` stacked as ``Theta`` and flattened row by row."""
    p = classifier.params
    return np.vstack([p["W_l2"], p["W_r2"], p["b_l2"][None, :]]).ravel()


def output_loss_gradients(classifier: GraphSageClassifier, outputs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Gradient of every node's own loss term with respect to its pre-normalisation output ``z_i``."""
    y, norms = l2_normalize(outputs)
    _, grad_y = classifier.output_loss_gradient(softmax(y), labels, np.ones(len(labels)))
    return l2_normalize_backward(y, norms, grad_y)


def output_score_gradients(outputs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Gradient of every node's anomaly score ``1 - P(true type)`` with respect to ``z_i``."""
    y, norms = l2_normalize(outputs)
    probabilities = softmax(y)
    grad_p = np.zeros_like(probabilities)
    grad_p[np.arange(len(labels)), labels] = -1.0
    return l2_normalize_backward(y, norms, softmax_backward(probabilities, grad_p))


def output_hessians(
    classifier: GraphSageClassifier, outputs: np.ndarray, labels: np.ndarray, step: float = 1e-5
) -> np.ndarray:
    """Hessian ``A_i`` of every node's loss term in ``z_i``, shape ``(nodes, classes, classes)``.

    Central differences of the analytic gradient, symmetrised. Because the
    loss depends on ``z_i`` only through ``z_i / |z_i|``, each ``A_i``
    satisfies ``A_i z_i = -dl_i/dz_i``.
    """
    classes = outputs.shape[1]
    hessians = np.zeros((len(outputs), classes, classes))
    for c in range(classes):
        offset = np.zeros(classes)
        offset[c] = step
        plus = output_loss_gradients(classifier, outputs + offset, labels)
        minus = output_loss_gradients(classifier, outputs - offset, labels)
        hessians[:, :, c] = (plus - minus) / (2 * step)
    return (hessians + hessians.transpose(0, 2, 1)) / 2


def loss_hessian(features: np.ndarray, hessians: np.ndarray, rows: np.ndarray, total: int) -> np.ndarray:
    """``(1 / total) sum_{i in rows} phi_i phi_i^T (x) A_i`` as a square matrix over flattened ``Theta``."""
    size = features.shape[1] * hessians.shape[1]
    phi = features[rows]
    blocks = np.einsum("nf,ncd,ng->fcgd", phi, hessians[rows], phi, optimize=True)
    return blocks.reshape(size, size) / total
