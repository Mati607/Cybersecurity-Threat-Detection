"""Two-layer GraphSAGE node-type classifier in numpy, with explicit gradients.

This ports the ``GCN`` module of the FLASH notebooks
(``system/Training_data_attribution_methods/E3_Cadets_attri.ipynb``): two
``SAGEConv`` layers with mean aggregation and ``normalize=True`` (32 hidden
units), ReLU and dropout 0.5 between them, and a softmax over the three node
types. As in the notebook, the training loss applies ``CrossEntropyLoss`` to
the softmax output, so the softmax is applied twice in the loss; this is
kept by default (``double_softmax``) and can be switched off for ablations,
as can the final layer's L2 normalisation (``normalize_output``), the first
layer's L2 normalisation (``normalize_hidden``), and the ReLU, which
``activation`` can replace by the smooth softplus ``log(1 + e^x)``.
Training uses full-batch Adam (learning rate 0.01, weight decay 5e-4 added to
the gradient as in ``torch.optim.Adam``) for 100 epochs.

A ``SAGEConv`` layer with mean aggregation computes, for node ``i``,
``z_i = W_l . mean_{j -> i} h_j + b_l + W_r . h_i`` over the incoming
edges ``j -> i`` (PyTorch Geometric's default source-to-target flow, one
message per edge, zero when a node has no incoming edge), and
``normalize=True`` divides ``z_i`` by its L2 norm. Event edges point from the
acting process to its object, so in the notebooks' directed graph an object
aggregates its actors and a process aggregates only the process that forked
it. ``symmetric=True`` adds every reverse edge as an ablation.

Gradients are computed by hand so that later attribution methods (TracIn,
influence functions) can use per-node loss gradients without an autograd
framework; ``tests/xpids/test_sage.py`` checks them against finite
differences. With ``checkpoint_every`` set, :meth:`GraphSageClassifier.fit`
also keeps the parameters, learning rate and Adam second-moment estimate of
every ``checkpoint_every``-th epoch, which TracIn
(:mod:`xpids.attribution.tracin`) replays.

``message_dropout`` is an addition to the notebooks' training. In their
directed graph every file and flow receives a message and only processes can
receive none, so "no incoming message" identifies a process whatever its
features say. With a positive rate, every training epoch withholds all
incoming messages of randomly chosen nodes of any type, which removes that
shortcut. It drops messages per receiving node, unlike DropEdge (Rong et al.,
arXiv:1907.10903), which drops single edges; evaluation uses every message.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from xpids.numeric import ScatterPlan

NORM_EPS = 1e-12
Params = Dict[str, np.ndarray]


class Activation(Enum):
    """The non-linearity between the two layers."""

    RELU = "relu"
    SOFTPLUS = "softplus"

    def apply(self, y: np.ndarray) -> np.ndarray:
        """The activation of every entry of ``y``."""
        match self:
            case Activation.RELU:
                return np.maximum(y, 0.0)
            case Activation.SOFTPLUS:
                return np.logaddexp(0.0, y)

    def derivative(self, y: np.ndarray) -> np.ndarray:
        """The activation's derivative at every entry of ``y`` (zero at the ReLU's kink)."""
        match self:
            case Activation.RELU:
                return (y > 0).astype(float)
            case Activation.SOFTPLUS:
                return 0.5 * (1.0 + np.tanh(0.5 * y))


@dataclass(frozen=True)
class SageConfig:
    """Hyper-parameters of :class:`GraphSageClassifier` (defaults follow the notebooks).

    ``normalize_output=False`` drops the final layer's L2 normalisation, an
    ablation under which the final layer with a single softmax is ordinary
    multinomial logistic regression on the layer's inputs.
    ``normalize_hidden=False`` drops the first layer's L2 normalisation, so
    that the loss is no longer invariant to rescaling the first layer's
    parameters; ``activation`` may be given as an :class:`Activation` or its
    value (``"relu"``, ``"softplus"``). ``message_dropout`` is the per-epoch
    probability that a node receives no message in either layer during
    training (0, the notebooks' setting, leaves training unchanged).
    """

    hidden: int = 32
    classes: int = 3
    dropout: float = 0.5
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    epochs: int = 100
    double_softmax: bool = True
    symmetric: bool = False
    normalize_output: bool = True
    normalize_hidden: bool = True
    activation: Activation = Activation.RELU
    message_dropout: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "activation", Activation(self.activation))
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.message_dropout < 1.0:
            raise ValueError("message_dropout must be in [0, 1)")
        if self.hidden < 1 or self.classes < 2 or self.epochs < 0:
            raise ValueError("invalid layer sizes or epochs")


@dataclass(frozen=True)
class GraphStructure:
    """Directed message edges ``source -> target`` over ``nodes`` nodes, with in-degrees."""

    nodes: int
    sources: np.ndarray
    targets: np.ndarray
    in_degree: np.ndarray

    @classmethod
    def build(
        cls, nodes: int, sources: Sequence[int], targets: Sequence[int], symmetric: bool = False
    ) -> "GraphStructure":
        """Edges from parallel index lists; ``symmetric`` appends each reverse edge."""
        src = np.asarray(sources, dtype=np.int64)
        dst = np.asarray(targets, dtype=np.int64)
        if symmetric:
            src, dst = np.concatenate([src, dst]), np.concatenate([dst, src])
        degree = np.bincount(dst, minlength=nodes).astype(float)
        return cls(nodes, src, dst, degree)

    @cached_property
    def by_target(self) -> ScatterPlan:
        """Edges grouped by target node."""
        return ScatterPlan.build(self.targets)

    @cached_property
    def by_source(self) -> ScatterPlan:
        """Edges grouped by source node."""
        return ScatterPlan.build(self.sources)

    def mean_neighbours(self, h: np.ndarray) -> np.ndarray:
        """Mean of incoming neighbours' rows of ``h`` (zero rows for in-degree 0)."""
        total = np.zeros((self.nodes, h.shape[1]))
        self.by_target.add(total, h[self.sources])
        return total / np.maximum(self.in_degree, 1.0)[:, None]

    def mean_neighbours_backward(self, grad: np.ndarray) -> np.ndarray:
        """Gradient with respect to ``h`` of :meth:`mean_neighbours` given its output gradient."""
        scaled = grad / np.maximum(self.in_degree, 1.0)[:, None]
        result = np.zeros_like(grad)
        self.by_source.add(result, scaled[self.targets])
        return result


@dataclass(frozen=True)
class WithheldMessages:
    """A graph structure some of whose nodes receive no message.

    ``receives`` holds one entry per node, 1 to receive the usual mean over
    incoming neighbours and 0 to receive zeros, as a node without incoming
    edges does. Withheld nodes still send messages.
    """

    base: GraphStructure
    receives: np.ndarray

    def mean_neighbours(self, h: np.ndarray) -> np.ndarray:
        """:meth:`GraphStructure.mean_neighbours` with zero rows for withheld nodes."""
        return self.base.mean_neighbours(h) * self.receives[:, None]

    def mean_neighbours_backward(self, grad: np.ndarray) -> np.ndarray:
        """Gradient with respect to ``h`` of :meth:`mean_neighbours` given its output gradient."""
        return self.base.mean_neighbours_backward(grad * self.receives[:, None])


Structure = Union[GraphStructure, WithheldMessages]


def softmax(x: np.ndarray) -> np.ndarray:
    """Row-wise softmax."""
    shifted = np.exp(x - x.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def softmax_backward(probabilities: np.ndarray, grad: np.ndarray) -> np.ndarray:
    """Gradient through a row-wise softmax with output ``probabilities``."""
    return probabilities * (grad - np.sum(grad * probabilities, axis=1, keepdims=True))


def l2_normalize(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rows of ``z`` divided by their norms (clamped at ``NORM_EPS``), and the norms."""
    norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), NORM_EPS)
    return z / norms, norms


def l2_normalize_backward(y: np.ndarray, norms: np.ndarray, grad: np.ndarray) -> np.ndarray:
    """Gradient through :func:`l2_normalize` with output ``y``."""
    return (grad - y * np.sum(y * grad, axis=1, keepdims=True)) / norms


def init_params(in_dim: int, config: SageConfig, rng: np.random.Generator) -> Params:
    """Uniform initialisation with bound ``1 / sqrt(fan_in)``, as PyTorch Geometric's ``Linear``."""
    params: Params = {}
    for layer, (fan_in, fan_out) in enumerate([(in_dim, config.hidden), (config.hidden, config.classes)], 1):
        bound = 1.0 / np.sqrt(fan_in)
        params[f"W_l{layer}"] = rng.uniform(-bound, bound, (fan_in, fan_out))
        params[f"b_l{layer}"] = rng.uniform(-bound, bound, fan_out)
        params[f"W_r{layer}"] = rng.uniform(-bound, bound, (fan_in, fan_out))
    return params


@dataclass
class ForwardCache:
    """Intermediate values of one forward pass, kept for the backward pass."""

    x: np.ndarray
    agg1: np.ndarray
    y1: np.ndarray
    norm1: np.ndarray
    mask: np.ndarray
    h1: np.ndarray
    agg2: np.ndarray
    y2: np.ndarray
    norm2: np.ndarray
    probabilities: np.ndarray


@dataclass(frozen=True)
class Checkpoint:
    """Parameters after one training epoch, with the optimiser state that applied there.

    ``second_moment`` is Adam's bias-corrected second-moment estimate after
    the epoch's update, the per-parameter scale by which Adam divided the
    gradient.
    """

    epoch: int
    params: Params
    learning_rate: float
    second_moment: Params
    eps: float

    def preconditioner(self) -> Params:
        """Adam's per-parameter step scale ``1 / (sqrt(v_hat) + eps)`` at this checkpoint."""
        return {name: 1.0 / (np.sqrt(value) + self.eps) for name, value in self.second_moment.items()}


class GraphSageClassifier:
    """FLASH's two-layer GraphSAGE node classifier, trained full-batch with Adam.

    ``predict_proba`` returns the network output (softmax over node types);
    ``loss_and_gradients`` returns the training loss and its gradient with
    respect to every parameter, optionally restricted to a subset of nodes.
    With ``checkpoint_every > 0``, :meth:`fit` records a :class:`Checkpoint`
    after every ``checkpoint_every``-th epoch in ``checkpoints``.

    Not responsible for: node features (see :mod:`xpids.embeddings`) or
    turning predictions into anomaly scores (see
    :class:`xpids.detectors.flash.FlashDetector`).
    """

    def __init__(self, config: SageConfig = SageConfig(), checkpoint_every: int = 0) -> None:
        if checkpoint_every < 0:
            raise ValueError("checkpoint_every must be non-negative")
        self.config = config
        self.checkpoint_every = checkpoint_every
        self.params: Params = {}
        self.loss_history: List[float] = []
        self.checkpoints: List[Checkpoint] = []

    def at(self, params: Params) -> "GraphSageClassifier":
        """A classifier with the same configuration and the given parameters (not copied)."""
        twin = GraphSageClassifier(self.config)
        twin.params = params
        return twin

    def structure(self, nodes: int, sources: Sequence[int], targets: Sequence[int]) -> GraphStructure:
        """Message edges for a graph, honouring ``config.symmetric``."""
        return GraphStructure.build(nodes, sources, targets, self.config.symmetric)

    def forward(
        self,
        x: np.ndarray,
        graph: Structure,
        mask: Optional[np.ndarray] = None,
        neighbours: Optional[np.ndarray] = None,
    ) -> ForwardCache:
        """Forward pass; ``mask`` is the dropout multiplier (all ones in evaluation).

        ``neighbours`` is ``graph.mean_neighbours(x)`` when the caller
        already has it; it does not depend on the parameters.
        """
        p = self.params
        agg1 = graph.mean_neighbours(x) if neighbours is None else neighbours
        y1, norm1 = self.normalize_hidden(agg1 @ p["W_l1"] + p["b_l1"] + x @ p["W_r1"])
        if mask is None:
            mask = np.ones_like(y1)
        h1 = self.config.activation.apply(y1) * mask
        agg2 = graph.mean_neighbours(h1)
        y2, norm2 = self.normalize_output(agg2 @ p["W_l2"] + p["b_l2"] + h1 @ p["W_r2"])
        return ForwardCache(x, agg1, y1, norm1, mask, h1, agg2, y2, norm2, softmax(y2))

    def normalize_hidden(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The first layer's output transform: :func:`l2_normalize`, or the identity with unit norms."""
        if self.config.normalize_hidden:
            return l2_normalize(z)
        return z, np.ones((len(z), 1))

    def normalize_output(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The final layer's output transform: :func:`l2_normalize`, or the identity with unit norms."""
        if self.config.normalize_output:
            return l2_normalize(z)
        return z, np.ones((len(z), 1))

    def normalize_output_backward(self, y: np.ndarray, norms: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """Gradient through :meth:`normalize_output` with output ``y``."""
        if self.config.normalize_output:
            return l2_normalize_backward(y, norms, grad)
        return grad

    def output_loss_gradient(
        self, probabilities: np.ndarray, labels: np.ndarray, weights: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """Weighted cross-entropy loss and its gradient with respect to the pre-softmax output ``y2``."""
        onehot = np.eye(self.config.classes)[labels]
        if self.config.double_softmax:
            q = softmax(probabilities)
            loss = -np.sum(weights * np.log(q[np.arange(len(labels)), labels]))
            grad_out = softmax_backward(probabilities, weights[:, None] * (q - onehot))
        else:
            loss = -np.sum(weights * np.log(probabilities[np.arange(len(labels)), labels] + NORM_EPS))
            grad_out = weights[:, None] * (probabilities - onehot)
        return float(loss), grad_out

    def backward(self, cache: ForwardCache, graph: Structure, grad_y2: np.ndarray) -> Params:
        """Parameter gradients given the gradient at the normalised second-layer output."""
        p = self.params
        grads: Params = {}
        dz2 = self.normalize_output_backward(cache.y2, cache.norm2, grad_y2)
        grads["W_l2"], grads["b_l2"], grads["W_r2"] = cache.agg2.T @ dz2, dz2.sum(axis=0), cache.h1.T @ dz2
        dh1 = dz2 @ p["W_r2"].T + graph.mean_neighbours_backward(dz2 @ p["W_l2"].T)
        dy1 = dh1 * cache.mask * self.config.activation.derivative(cache.y1)
        dz1 = l2_normalize_backward(cache.y1, cache.norm1, dy1) if self.config.normalize_hidden else dy1
        grads["W_l1"], grads["b_l1"], grads["W_r1"] = cache.agg1.T @ dz1, dz1.sum(axis=0), cache.x.T @ dz1
        return grads

    def loss_and_gradients(
        self,
        x: np.ndarray,
        graph: Structure,
        labels: Sequence[int],
        nodes: Optional[Sequence[int]] = None,
        mask: Optional[np.ndarray] = None,
        neighbours: Optional[np.ndarray] = None,
    ) -> Tuple[float, Params]:
        """Mean cross-entropy over ``nodes`` (all nodes by default) and its parameter gradients.

        Weight decay is not included; :meth:`fit` adds it. ``neighbours`` is
        passed on to :meth:`forward`.
        """
        label_array = np.asarray(labels, dtype=np.int64)
        weights = np.zeros(len(label_array))
        selected = np.arange(len(label_array)) if nodes is None else np.asarray(nodes, dtype=np.int64)
        weights[selected] = 1.0 / max(len(selected), 1)
        cache = self.forward(x, graph, mask, neighbours)
        loss, grad_y2 = self.output_loss_gradient(cache.probabilities, label_array, weights)
        return loss, self.backward(cache, graph, grad_y2)

    def fit(
        self,
        x: np.ndarray,
        sources: Sequence[int],
        targets: Sequence[int],
        labels: Sequence[int],
        nodes: Optional[Sequence[int]] = None,
    ) -> "GraphSageClassifier":
        """Train on one graph with node features ``x`` and node labels; returns ``self``.

        ``nodes`` restricts the training loss to some nodes (all by default);
        the others still send messages and their labels are ignored.
        """
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        self.params = init_params(x.shape[1], cfg, rng)
        graph = self.structure(len(x), sources, targets)
        adam = AdamState.zeros_like(self.params)
        self.loss_history = []
        self.checkpoints = []
        keep = 1.0 - cfg.dropout
        neighbours = graph.mean_neighbours(x)
        for epoch in range(1, cfg.epochs + 1):
            mask = (rng.random((len(x), cfg.hidden)) < keep) / keep
            messages, received = graph, neighbours
            if cfg.message_dropout > 0:
                receives = (rng.random(len(x)) >= cfg.message_dropout).astype(float)
                messages, received = WithheldMessages(graph, receives), neighbours * receives[:, None]
            loss, grads = self.loss_and_gradients(x, messages, labels, nodes, mask, received)
            for name, value in self.params.items():
                grads[name] = grads[name] + cfg.weight_decay * value
            adam.step(self.params, grads, cfg.learning_rate)
            self.loss_history.append(loss)
            if self.checkpoint_every and epoch % self.checkpoint_every == 0:
                self.checkpoints.append(self._checkpoint(epoch, adam))
        return self

    def _checkpoint(self, epoch: int, adam: "AdamState") -> Checkpoint:
        params = {name: value.copy() for name, value in self.params.items()}
        return Checkpoint(epoch, params, self.config.learning_rate, adam.second_moment_hat(), adam.eps)

    def predict_proba(self, x: np.ndarray, sources: Sequence[int], targets: Sequence[int]) -> np.ndarray:
        """Evaluation-mode network output (softmax over classes), shape ``(nodes, classes)``."""
        return self.forward(x, self.structure(len(x), sources, targets)).probabilities


@dataclass
class AdamState:
    """First and second moment estimates of Adam (``torch.optim.Adam`` defaults)."""

    first: Params
    second: Params
    steps: int = 0
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    @classmethod
    def zeros_like(cls, params: Params) -> "AdamState":
        """Zero moments shaped like ``params``."""
        return cls({k: np.zeros_like(v) for k, v in params.items()}, {k: np.zeros_like(v) for k, v in params.items()})

    def second_moment_hat(self) -> Params:
        """Bias-corrected second-moment estimates (copies); zeros before the first step."""
        if self.steps == 0:
            return {name: np.zeros_like(value) for name, value in self.second.items()}
        correction = 1 - self.beta2**self.steps
        return {name: value / correction for name, value in self.second.items()}

    def step(self, params: Params, grads: Params, learning_rate: float) -> None:
        """Update ``params`` in place with bias-corrected Adam."""
        self.steps += 1
        for name in params:
            self.first[name] = self.beta1 * self.first[name] + (1 - self.beta1) * grads[name]
            self.second[name] = self.beta2 * self.second[name] + (1 - self.beta2) * grads[name] ** 2
            first_hat = self.first[name] / (1 - self.beta1**self.steps)
            second_hat = self.second[name] / (1 - self.beta2**self.steps)
            params[name] -= learning_rate * first_hat / (np.sqrt(second_hat) + self.eps)
