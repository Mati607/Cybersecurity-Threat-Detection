"""Tests for the FLASH-style detector and the detectors' threshold-free rules."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from xpids.detectors import (  # noqa: E402
    FlashConfig,
    FlashDetector,
    NaiveBayesTypeDetector,
    TokenRarityDetector,
    VocabularyDetector,
)
from xpids.embeddings import SkipGramConfig  # noqa: E402
from xpids.sage import SageConfig  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402

SMALL = FlashConfig(SkipGramConfig(vector_size=8, epochs=1), SageConfig(hidden=8, epochs=20))


@pytest.fixture(scope="module")
def bench():
    return generate_benchmark(BenchmarkConfig(seed=0, train_sessions=20, test_sessions=10, test_attacks=2))


def test_config_from_dict():
    config = FlashConfig.from_dict({"embedding": {"epochs": 2}, "classifier": {"symmetric": True}})
    assert config.embedding.epochs == 2 and config.embedding.vector_size == 30
    assert config.classifier.symmetric and config.classifier.hidden == 32
    assert FlashConfig.from_dict({}) == FlashConfig()


def test_scores_align_with_node_order_and_are_probabilities(bench):
    detector = FlashDetector(SMALL).fit(bench.train, bench.observed_train_labels())
    scores = detector.score(bench.test)
    assert len(scores) == len(bench.test.node_order())
    assert all(0.0 <= s <= 1.0 for s in scores)
    probabilities = detector.type_probabilities(bench.test)
    true_class = bench.test.class_labels()
    assert scores == pytest.approx([1 - probabilities[i, c] for i, c in enumerate(true_class)])


def test_rule_flags_are_argmax_disagreement(bench):
    detector = FlashDetector(SMALL).fit(bench.train, bench.observed_train_labels())
    predicted = detector.type_probabilities(bench.test).argmax(axis=1)
    expected = [bool(p != t) for p, t in zip(predicted, bench.test.class_labels())]
    assert detector.rule_flags(bench.test) == expected == detector.disagrees(bench.test)


def test_fit_is_deterministic_per_seed(bench):
    first = FlashDetector(SMALL).fit(bench.train, bench.observed_train_labels()).score(bench.test)
    second = FlashDetector(SMALL).fit(bench.train, bench.observed_train_labels()).score(bench.test)
    assert first == second


def test_name_is_configurable():
    assert FlashDetector(SMALL).name == "flash"
    assert FlashDetector(SMALL, name="flash_symmetric").name == "flash_symmetric"


def test_fit_rejects_misaligned_labels(bench):
    with pytest.raises(ValueError):
        FlashDetector(SMALL).fit(bench.train, [0, 1])


def test_token_baselines_have_no_rule(bench):
    for detector in (VocabularyDetector(), TokenRarityDetector()):
        assert detector.fit(bench.train, bench.observed_train_labels()).rule_flags(bench.test) is None


def test_naive_bayes_rule_is_posterior_argmax_disagreement(bench):
    detector = NaiveBayesTypeDetector().fit(bench.train, bench.observed_train_labels())
    predicted = detector.class_posteriors(bench.test).argmax(axis=1)
    assert detector.rule_flags(bench.test) == [bool(p != t) for p, t in zip(predicted, bench.test.class_labels())]
