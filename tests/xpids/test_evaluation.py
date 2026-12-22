"""Tests for the evaluation harness, with hand-checked metric values."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")

from xpids.detectors import VocabularyDetector  # noqa: E402
from xpids.evaluation import (  # noqa: E402
    BinaryCounts,
    average_precision,
    average_ranks,
    calibrate_threshold,
    evaluate_detector,
    evaluate_scores,
    out_of_fold_scores,
    roc_auc,
    template_roc_auc,
    training_processes,
    upper_quantile,
)
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402
from xpids.truth import Split  # noqa: E402

CONFIG = BenchmarkConfig(seed=2, train_sessions=40, test_sessions=20, test_attacks=4)


@pytest.fixture(scope="module")
def bench():
    return generate_benchmark(CONFIG)


def test_binary_counts_by_hand():
    counts = BinaryCounts.from_decisions([True, True, False, False, True], [1, 0, 1, 0, 0])
    assert (counts.true_positives, counts.false_positives, counts.false_negatives, counts.true_negatives) == (1, 2, 1, 1)
    assert counts.precision == pytest.approx(1 / 3)
    assert counts.recall == pytest.approx(1 / 2)
    assert counts.f1 == pytest.approx(0.4)
    assert counts.false_positive_rate == pytest.approx(2 / 3)


def test_binary_counts_undefined_ratios_are_zero():
    counts = BinaryCounts.from_decisions([False, False], [0, 0])
    assert (counts.precision, counts.recall, counts.f1) == (0.0, 0.0, 0.0)


def test_average_ranks_share_ties():
    assert average_ranks([3, 1, 3, 2]) == [3.5, 1.0, 3.5, 2.0]


def test_roc_auc_by_hand_with_a_tie():
    # positive/negative pairs: 0.9>0.1, 0.9>0.8, 0.8>0.1, 0.8=0.8 (half) -> 3.5 / 4
    assert roc_auc([0.9, 0.8, 0.1, 0.8], [1, 1, 0, 0]) == pytest.approx(0.875)
    assert roc_auc([1, 2, 3], [0, 0, 0]) != roc_auc([1, 2, 3], [0, 0, 0])  # NaN


def test_roc_auc_extremes():
    assert roc_auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert roc_auc([1, 2, 3, 4], [1, 1, 0, 0]) == 0.0
    assert roc_auc([5, 5, 5, 5], [1, 0, 1, 0]) == 0.5


def test_average_precision_by_hand_with_tied_group():
    # 0.9: 1/1 precision at recall 1/2; tie at 0.8 adds the second hit at precision 2/3
    assert average_precision([0.9, 0.8, 0.8, 0.1], [1, 0, 1, 0]) == pytest.approx(0.5 + 1 / 3)
    assert average_precision([0.8, 0.9, 0.1, 0.8], [1, 1, 0, 0]) == pytest.approx(0.5 * 1 + 0.5 * (2 / 3))
    assert math.isnan(average_precision([1, 2], [0, 0]))


def test_upper_quantile_by_hand():
    values = [5, 1, 4, 2, 3]
    assert upper_quantile(values, 0.8) == 4
    assert upper_quantile(values, 0.95) == 5
    assert upper_quantile(values, 0.1) == 1
    with pytest.raises(ValueError):
        upper_quantile(values, 0.0)
    with pytest.raises(ValueError):
        upper_quantile([], 0.5)


def test_oracle_scores_are_perfect(bench):
    malicious = bench.truth.malicious_nodes(Split.TEST)
    scores = {u: 1.0 if u in malicious else 0.0 for u in bench.test.node_order()}
    report = evaluate_scores("oracle", bench, scores, threshold=0.5)
    assert report.node_roc_auc == 1.0 and report.process_average_precision == 1.0
    assert (report.process_precision, report.process_recall, report.process_f1) == (1.0, 1.0, 1.0)
    assert report.false_alarms == 0 and report.chains_detected == report.chains_total == 4
    assert set(report.detected_by_template.values()) == {1.0}
    assert report.to_dict()["chain_detection_rate"] == 1.0


def test_constant_scores_rank_at_chance_and_flag_nothing(bench):
    scores = {u: 0.0 for u in bench.test.node_order()}
    report = evaluate_scores("constant", bench, scores, threshold=0.0)
    assert report.process_roc_auc == 0.5 and report.process_recall == 0.0
    assert report.chains_detected == 0 and report.chain_detection_rate == 0.0


def test_entry_process_alone_detects_its_chain(bench):
    chain = bench.truth.chains_in(Split.TEST)[0]
    scores = {u: 0.0 for u in bench.test.node_order()}
    scores[chain.entry_process] = 1.0
    report = evaluate_scores("one", bench, scores, threshold=0.5)
    assert report.chains_detected == 1
    assert report.detected_by_template[chain.template] == 1.0
    assert report.process_precision == 1.0
    assert report.process_recall == pytest.approx(1 / len(bench.truth.malicious_processes(Split.TEST)))


def test_out_of_fold_scores_cover_every_training_process_deterministically(bench):
    first = out_of_fold_scores(VocabularyDetector, bench, folds=4, seed=0)
    assert sorted(first) == sorted(training_processes(bench))
    assert first == out_of_fold_scores(VocabularyDetector, bench, folds=4, seed=0)
    assert any(score > 0 for score in first.values())
    with pytest.raises(ValueError):
        out_of_fold_scores(VocabularyDetector, bench, folds=1, seed=0)


def test_calibrated_threshold_flags_at_most_the_quantile_tail(bench):
    oof = out_of_fold_scores(VocabularyDetector, bench, folds=4, seed=0)
    threshold = calibrate_threshold(VocabularyDetector, bench, folds=4, quantile=0.9, seed=0)
    flagged = sum(1 for s in oof.values() if s > threshold)
    assert flagged <= 0.1 * len(oof)


def test_evaluate_detector_end_to_end(bench):
    report = evaluate_detector(VocabularyDetector, bench, folds=4, quantile=0.95, seed=0)
    assert report.detector == "vocabulary" and report.chains_total == 4
    assert 0.0 <= report.process_precision <= 1.0 and 0.0 <= report.process_roc_auc <= 1.0


def test_template_auc_compares_each_template_with_benign_processes_only(bench):
    benign = 1.0
    chains = bench.truth.chains_in(Split.TEST)
    level = {c.template: i for i, c in enumerate(chains)}  # one chain per template: scores 0, 1, 2, 3
    scores = {u: benign for u in bench.test.node_order()}
    for chain in chains:
        scores.update({u: float(level[chain.template]) for u in chain.processes})
    # below, equal to and above every benign score, whatever the other templates score
    expected = {t: (0.0 if i == 0 else 0.5 if i == 1 else 1.0) for t, i in level.items()}
    assert template_roc_auc(bench, scores) == expected
