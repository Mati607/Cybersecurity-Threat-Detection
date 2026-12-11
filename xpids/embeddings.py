"""Token embeddings for FLASH-style node features.

FLASH (``system/Training_data_attribution_methods/E3_Cadets_attri.ipynb``,
the ``Word2Vec`` and ``PositionalEncoder``/``infer`` cells) embeds every
node in three steps: a Word2Vec model is trained on the token lists of the
training nodes (``vector_size=30, window=5, min_count=1``); a node's tokens
are looked up, tokens without a vector are dropped, and a sinusoidal
positional encoding of each remaining token's position is added; the node
feature is the mean of those vectors (zeros when no token has a vector).

This module reimplements those steps in numpy so that they are deterministic
for a fixed seed and run on one CPU thread. :class:`SkipGramModel` trains a
skip-gram model with negative sampling (the Word2Vec default) with
mini-batch updates instead of gensim's per-pair Hogwild updates, so its
vectors are not identical to gensim's.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from xpids.numeric import scatter_add


@dataclass(frozen=True)
class SkipGramConfig:
    """Hyper-parameters of :class:`SkipGramModel`.

    ``vector_size`` and ``window`` follow the notebooks; ``epochs`` is far
    below the notebooks' 300 to fit the compute budget of the synthetic
    experiments. ``negatives`` noise words are drawn per pair from the
    unigram distribution raised to ``noise_power``. The learning rate decays
    linearly from ``learning_rate`` to ``min_learning_rate`` over training.
    """

    vector_size: int = 30
    window: int = 5
    negatives: int = 5
    epochs: int = 5
    learning_rate: float = 0.025
    min_learning_rate: float = 0.0001
    noise_power: float = 0.75
    batch_size: int = 256
    seed: int = 0

    def __post_init__(self) -> None:
        if self.vector_size < 1 or self.window < 1 or self.negatives < 1:
            raise ValueError("vector_size, window and negatives must be positive")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")


def context_pairs(sentences: Sequence[Sequence[int]], window: int) -> np.ndarray:
    """All (centre, context) index pairs within ``window`` positions, shape ``(pairs, 2)``.

    The window is fixed rather than sampled per centre word as in gensim, so
    the pairs are a deterministic function of the sentences.
    """
    pairs: List[Tuple[int, int]] = []
    for sentence in sentences:
        for i, centre in enumerate(sentence):
            low, high = max(0, i - window), min(len(sentence), i + window + 1)
            pairs.extend((centre, sentence[j]) for j in range(low, high) if j != i)
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def sample_noise(distribution: np.ndarray, shape: Tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Indices drawn independently from ``distribution`` by inverting its cumulative sum."""
    cumulative = np.cumsum(distribution)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, rng.random(shape), side="right")


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class SkipGramModel:
    """Skip-gram Word2Vec with negative sampling, trained with numpy.

    For a pair (centre ``c``, context ``o``) with noise words ``n_k`` the loss
    is ``-log s(u_o . v_c) - sum_k log s(-u_{n_k} . v_c)``, where ``v`` are the
    input vectors (the embeddings returned by :meth:`vector`) and ``u`` the
    output vectors. Each mini-batch applies the summed gradients of its pairs.

    Not responsible for: positional encoding or node features (see
    :func:`node_features`).
    """

    def __init__(self, config: SkipGramConfig = SkipGramConfig()) -> None:
        self.config = config
        self.index: Dict[str, int] = {}
        self.vectors = np.zeros((0, config.vector_size))
        self.output = np.zeros((0, config.vector_size))
        self.loss_history: List[float] = []

    def has(self, token: str) -> bool:
        """Whether ``token`` has a vector."""
        return token in self.index

    def vector(self, token: str) -> np.ndarray:
        """Input vector of ``token``; raises ``KeyError`` if it was not in training."""
        return self.vectors[self.index[token]]

    def fit(self, sentences: Sequence[Sequence[str]]) -> "SkipGramModel":
        """Train on ``sentences`` (lists of tokens); returns ``self``."""
        counts = Counter(token for sentence in sentences for token in sentence)
        self.index = {token: i for i, token in enumerate(sorted(counts))}
        rng = np.random.default_rng(self.config.seed)
        size, dim = len(self.index), self.config.vector_size
        self.vectors = (rng.random((size, dim)) - 0.5) / dim
        self.output = np.zeros((size, dim))
        encoded = [[self.index[t] for t in sentence] for sentence in sentences]
        pairs = context_pairs(encoded, self.config.window)
        if size == 0 or len(pairs) == 0:
            return self
        frequency = np.array([counts[t] for t in sorted(counts)], dtype=float) ** self.config.noise_power
        self._train(pairs, frequency / frequency.sum(), rng)
        return self

    def _train(self, pairs: np.ndarray, noise: np.ndarray, rng: np.random.Generator) -> None:
        cfg = self.config
        batches_per_epoch = math.ceil(len(pairs) / cfg.batch_size)
        total = cfg.epochs * batches_per_epoch
        step = 0
        self.loss_history = []
        for _ in range(cfg.epochs):
            order = rng.permutation(len(pairs))
            noise_words = sample_noise(noise, (len(pairs), cfg.negatives), rng)
            epoch_loss = 0.0
            for start in range(0, len(pairs), cfg.batch_size):
                rows = order[start : start + cfg.batch_size]
                rate = cfg.learning_rate - (cfg.learning_rate - cfg.min_learning_rate) * step / total
                epoch_loss += self._update(pairs[rows, 0], pairs[rows, 1], noise_words[rows], rate)
                step += 1
            self.loss_history.append(epoch_loss / len(pairs))

    def _update(self, centres: np.ndarray, contexts: np.ndarray, negatives: np.ndarray, rate: float) -> float:
        """One mini-batch gradient step; returns the summed loss before the step."""
        v = self.vectors[centres]
        targets = np.concatenate([contexts[:, None], negatives], axis=1)
        u = self.output[targets]
        labels = np.zeros(targets.shape)
        labels[:, 0] = 1.0
        scores = np.einsum("bd,bkd->bk", v, u)
        probabilities = sigmoid(scores)
        loss = -np.sum(labels * np.log(probabilities + 1e-12) + (1 - labels) * np.log(1 - probabilities + 1e-12))
        error = probabilities - labels
        grad_v = np.einsum("bk,bkd->bd", error, u)
        grad_u = error[:, :, None] * v[:, None, :]
        scatter_add(self.output, targets.reshape(-1), -rate * grad_u.reshape(-1, v.shape[1]))
        scatter_add(self.vectors, centres, -rate * grad_v)
        return float(loss)

    def similarity(self, first: str, second: str) -> float:
        """Cosine similarity of two tokens' input vectors."""
        a, b = self.vector(first), self.vector(second)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def positional_encoding(length: int, dim: int) -> np.ndarray:
    """Sinusoidal encoding as ``PositionalEncoder`` builds it, shape ``(length, dim)``.

    ``pe[p, 2i] = sin(p * w_i)`` and ``pe[p, 2i + 1] = cos(p * w_i)`` with
    ``w_i = exp(-2i * log(10000) / dim)``. ``dim`` must be even, as in the
    notebook, whose encoder fails for odd sizes.
    """
    if dim % 2:
        raise ValueError("positional encoding needs an even dimension")
    position = np.arange(length, dtype=float)[:, None]
    frequency = np.exp(np.arange(0, dim, 2, dtype=float) * (-math.log(10000.0) / dim))
    encoding = np.zeros((length, dim))
    encoding[:, 0::2] = np.sin(position * frequency)
    encoding[:, 1::2] = np.cos(position * frequency)
    return encoding


def node_feature(tokens: Sequence[str], model: SkipGramModel, encoding: np.ndarray) -> np.ndarray:
    """Mean of positionally encoded vectors of the tokens ``model`` knows, as ``infer`` does.

    Unknown tokens are dropped before positions are assigned. Positions
    beyond ``encoding``'s length get no encoding (the notebook skips the
    encoding for documents of 100,000 tokens or more).
    """
    known = [model.vector(t) for t in tokens if model.has(t)]
    if not known:
        return np.zeros(model.config.vector_size)
    stacked = np.vstack(known)
    if len(stacked) <= len(encoding):
        stacked = stacked + encoding[: len(stacked)]
    return stacked.mean(axis=0)


def node_features(
    token_lists: Sequence[Sequence[str]], model: SkipGramModel, max_positions: int = 100_000
) -> np.ndarray:
    """:func:`node_feature` for every token list, shape ``(nodes, vector_size)``."""
    longest = max((len(tokens) for tokens in token_lists), default=0)
    encoding = positional_encoding(min(longest, max_positions), model.config.vector_size)
    features = [node_feature(tokens, model, encoding) for tokens in token_lists]
    return np.vstack(features) if features else np.zeros((0, model.config.vector_size))
