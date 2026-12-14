"""Tests for TracIn attribution, checkpoint recording, seed averaging and agreement metrics."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from xpids.attribution.agreement import agreement, average_ranks, pearson, spearman  # noqa: E402
from xpids.attribution.loo import (  # noqa: E402
    AttributionMatrix,
    labels_from,
    leave_group_out,
    seed_averaged_leave_group_out,
)
from xpids.attribution.tracin import (  # noqa: E402
    GraphInputs,
    TracInVariant,
    checkpoint_weights,
    flatten,
    score_gradients,
    tracin,
    unit_loss_gradients,
    unit_rows,
)
from xpids.attribution.units import UnitKind, training_units  # noqa: E402
from xpids.detectors import FlashConfig, FlashDetector, FrozenEmbeddingFlash, TokenRarityDetector  # noqa: E402
from xpids.embeddings import SkipGramConfig  # noqa: E402
from xpids.graph import (  # noqa: E402
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)
from xpids.sage import AdamState, Checkpoint, GraphSageClassifier, SageConfig  # noqa: E402
from xpids.synth import BenchmarkConfig, generate_benchmark  # noqa: E402
from xpids.truth import Split  # noqa: E402

SMALL = FlashConfig(SkipGramConfig(vector_size=8, epochs=1), SageConfig(hidden=8, epochs=6, dropout=0.0))


def graph(events):
    """Graph from ``(actor, exec, action, object, path)`` tuples with file objects."""
    g = ProvenanceGraph()
    for i, (actor, exec_name, action, obj, path) in enumerate(events):
        g.add_node(ProvenanceNode(actor, NodeType.PROCESS, exec_name))
        g.add_node(ProvenanceNode(obj, NodeType.FILE, path))
        g.add_event(ProvenanceEvent(actor, obj, action, i, exec_name, ObjectProperties(path=path)))
    return g


TRAIN = graph(
    [
        ("p1", "bash", EventType.READ, "f1", "/etc/a"),
        ("p2", "bash", EventType.READ, "f1", "/etc/a"),
        ("p3", "curl", EventType.WRITE, "f2", "/tmp/x"),
    ]
)


@pytest.fixture(scope="module")
def bench():
    return generate_benchmark(BenchmarkConfig(seed=3, train_sessions=10, test_sessions=5, test_attacks=1))


def fitted(bench, config=SMALL, checkpoint_every=2):
    return FlashDetector(config, checkpoint_every=checkpoint_every).fit(bench.train, bench.observed_train_labels())


# Checkpoints and Adam state


def test_checkpoints_are_recorded_every_k_epochs_and_match_shorter_fits(bench):
    detector = fitted(bench)
    epochs = [c.epoch for c in detector.classifier.checkpoints]
    assert epochs == [2, 4, 6]
    final = detector.classifier.checkpoints[-1]
    for name, value in detector.classifier.params.items():
        assert np.array_equal(final.params[name], value) and final.params[name] is not value
    shorter = FlashDetector(FlashConfig(SMALL.embedding, SageConfig(hidden=8, epochs=4, dropout=0.0)))
    shorter.fit(bench.train, bench.observed_train_labels())
    for name, value in shorter.classifier.params.items():
        assert np.allclose(detector.classifier.checkpoints[1].params[name], value, atol=0, rtol=0)


def test_no_checkpoints_by_default_and_negative_interval_rejected(bench):
    assert fitted(bench, checkpoint_every=0).classifier.checkpoints == []
    with pytest.raises(ValueError):
        GraphSageClassifier(SageConfig(), checkpoint_every=-1)


def test_second_moment_hat_by_hand():
    params = {"w": np.array([1.0, 2.0])}
    adam = AdamState.zeros_like(params)
    assert adam.second_moment_hat()["w"].tolist() == [0.0, 0.0]
    adam.step(params, {"w": np.array([3.0, -2.0])}, 0.1)
    # v = (1 - 0.999) g^2, bias-corrected by 1 - 0.999: exactly g^2.
    assert adam.second_moment_hat()["w"] == pytest.approx([9.0, 4.0])


def test_preconditioner_and_checkpoint_weights_by_hand():
    checkpoint = Checkpoint(5, {}, 0.01, {"w": np.array([4.0, 0.25])}, 0.0)
    assert checkpoint.preconditioner()["w"].tolist() == [0.5, 2.0]
    later = Checkpoint(6, {}, 0.01, {}, 0.0)
    assert checkpoint_weights([checkpoint, later]) == pytest.approx([0.05, 0.01])


# Gradient pieces


def test_unit_rows_by_hand():
    units = {u.unit_id: u for u in training_units(TRAIN, UnitKind.PROCESS)}
    # Node order p1, f1, p2, p3, f2; f1 is still read by p2 when p1 is removed.
    assert unit_rows(TRAIN, units["p1"]).tolist() == [0]
    assert unit_rows(TRAIN, units["p3"]).tolist() == [3, 4]


def test_unit_gradients_of_a_partition_sum_to_the_full_loss_gradient(bench):
    detector = fitted(bench)
    inputs = GraphInputs.of(detector, bench.train, bench.observed_train_labels())
    n = len(inputs.labels)
    rows = [np.arange(0, n // 3), np.arange(n // 3, n)]
    total = unit_loss_gradients(detector.classifier, inputs, rows).sum(axis=0)
    _, full = detector.classifier.loss_and_gradients(inputs.features, inputs.structure, inputs.labels)
    assert np.allclose(total, flatten(full), atol=1e-12)


def test_score_gradient_matches_finite_differences(bench):
    detector = fitted(bench)
    inputs = GraphInputs.of(detector, bench.test, bench.test.class_labels())
    row = bench.test.node_index()[sorted(bench.truth.malicious_processes(Split.TEST))[0]]
    gradient = score_gradients(detector.classifier, inputs, [row])[0]

    def score(params):
        p = detector.classifier.at(params).forward(inputs.features, inputs.structure).probabilities
        return 1.0 - p[row, inputs.labels[row]]

    names = sorted(detector.classifier.params)
    offsets = np.cumsum([0] + [detector.classifier.params[n].size for n in names])
    rng = np.random.default_rng(0)
    for name, start in zip(names, offsets):
        for flat in rng.choice(detector.classifier.params[name].size, size=2, replace=False):
            plus = {k: v.copy() for k, v in detector.classifier.params.items()}
            minus = {k: v.copy() for k, v in detector.classifier.params.items()}
            plus[name].flat[flat] += 1e-6
            minus[name].flat[flat] -= 1e-6
            assert (score(plus) - score(minus)) / 2e-6 == pytest.approx(gradient[start + flat], abs=1e-7)


def test_one_small_step_on_a_unit_moves_the_score_by_the_first_order_estimate(bench):
    detector = fitted(bench)
    train = GraphInputs.of(detector, bench.train, bench.observed_train_labels())
    test = GraphInputs.of(detector, bench.test, bench.test.class_labels())
    units = training_units(bench.train, UnitKind.PROCESS_TREE)
    rows = [unit_rows(bench.train, units[0])]
    target = bench.test.node_index()[sorted(bench.truth.malicious_processes(Split.TEST))[0]]
    g_unit = unit_loss_gradients(detector.classifier, train, rows)[0]
    g_score = score_gradients(detector.classifier, test, [target])[0]
    names = sorted(detector.classifier.params)
    eta, start, stepped = 1e-3, 0, {}
    for name in names:
        value = detector.classifier.params[name]
        stepped[name] = value - eta * g_unit[start : start + value.size].reshape(value.shape)
        start += value.size

    def score(params):
        p = detector.classifier.at(params).forward(test.features, test.structure).probabilities
        return 1.0 - p[target, test.labels[target]]

    # Training on the unit lowers the score by about eta * g_unit . g_score; removing it adds that back.
    removed_minus_kept = score(detector.classifier.params) - score(stepped)
    assert removed_minus_kept == pytest.approx(eta * g_unit @ g_score, rel=1e-3, abs=1e-12)


# TracIn end to end


def test_tracin_variants_and_their_exact_relations(bench):
    detector = fitted(bench, checkpoint_every=2)
    units = training_units(bench.train, UnitKind.PROCESS_TREE)
    targets = sorted(bench.truth.malicious_processes(Split.TEST))
    result = tracin(detector, bench.train, bench.observed_train_labels(), bench.test, targets, units)
    assert set(result) == set(TracInVariant)
    for matrix in result.values():
        assert matrix.deltas.shape == (len(units), len(targets))
        assert np.all(np.isfinite(matrix.deltas))
    scores = detector.score_by_node(bench.test)
    assert result[TracInVariant.ADAM].baseline.tolist() == [scores[t] for t in targets]
    # One checkpoint at the last epoch standing for all six epochs: CP equals six times FINAL.
    single = fitted(bench, checkpoint_every=6)
    one = tracin(single, bench.train, bench.observed_train_labels(), bench.test, targets, units)
    assert np.allclose(one[TracInVariant.CHECKPOINTS].deltas, 6 * one[TracInVariant.FINAL].deltas)
    assert np.allclose(one[TracInVariant.FINAL].deltas, result[TracInVariant.FINAL].deltas)


def test_tracin_requires_checkpoints(bench):
    detector = fitted(bench, checkpoint_every=0)
    with pytest.raises(ValueError):
        tracin(detector, bench.train, bench.observed_train_labels(), bench.test, [], [])


# Frozen-embedding refits and seed averaging


def test_frozen_embedding_detector_reproduces_the_full_fit_and_keeps_the_embedding(bench):
    full = fitted(bench, checkpoint_every=0)
    frozen = FrozenEmbeddingFlash(SMALL, full.embedding).fit(bench.train, bench.observed_train_labels())
    assert frozen.embedding is full.embedding
    assert frozen.score(bench.test) == full.score(bench.test)
    vectors = full.embedding.vectors.copy()
    reduced = bench.train.without_actors(sorted(bench.truth.malicious_processes(Split.TRAIN))[:1] or ["none"])
    labels = labels_from(dict(zip(bench.train.node_order(), bench.observed_train_labels())))
    FrozenEmbeddingFlash(SMALL, full.embedding).fit(reduced, labels(reduced))
    assert np.array_equal(full.embedding.vectors, vectors)


def test_seed_averaging_a_deterministic_detector_changes_nothing():
    labels = labels_from(dict(zip(TRAIN.node_order(), TRAIN.class_labels())))
    test = graph([("t1", "curl", EventType.WRITE, "f3", "/tmp/x")])
    units = training_units(TRAIN, UnitKind.PROCESS)
    single = leave_group_out(TokenRarityDetector, TRAIN, labels, test, ["t1"], units)
    averaged = seed_averaged_leave_group_out(
        lambda s: TokenRarityDetector, [1, 2, 3], TRAIN, labels, test, ["t1"], units
    )
    assert np.allclose(averaged.mean.deltas, single.deltas, rtol=0, atol=1e-15)
    assert max(averaged.unit_standard_errors().values()) < 1e-15
    # Every unit's delta is non-zero (log 2 - log 5/2 for p1 and p2, log 4 - log 5/2 for p3).
    assert averaged.fraction_resolved() == 1.0
    with pytest.raises(ValueError):
        seed_averaged_leave_group_out(lambda s: TokenRarityDetector, [1], TRAIN, labels, test, ["t1"], units)


def test_seed_averaging_a_learned_detector_is_the_mean_of_its_seeds(bench):
    labels = labels_from(dict(zip(bench.train.node_order(), bench.observed_train_labels())))
    units = training_units(bench.train, UnitKind.PROCESS_TREE)[:3]
    targets = sorted(bench.truth.malicious_processes(Split.TEST))

    def seeded(seed):
        cfg = FlashConfig(SMALL.embedding, SageConfig(hidden=8, epochs=3, seed=seed))
        return lambda: FlashDetector(cfg)

    averaged = seed_averaged_leave_group_out(seeded, [0, 1], bench.train, labels, bench.test, targets, units)
    expected = (averaged.per_seed[0].deltas + averaged.per_seed[1].deltas) / 2
    assert np.allclose(averaged.mean.deltas, expected)
    errors = averaged.unit_standard_errors()
    first = list(averaged.per_seed[0].unit_scores().values())
    second = list(averaged.per_seed[1].unit_scores().values())
    # With two seeds the standard error is |a - b| / 2.
    assert list(errors.values()) == pytest.approx([abs(a - b) / 2 for a, b in zip(first, second)])


# Agreement metrics


def matrix(deltas, units=("a", "b", "c", "d")):
    deltas = np.asarray(deltas, dtype=float)
    targets = tuple(f"t{j}" for j in range(deltas.shape[1]))
    return AttributionMatrix(tuple(units), targets, np.zeros(len(targets)), deltas)


def test_average_ranks_and_correlations_by_hand():
    assert average_ranks([3.0, 1.0, 3.0, 2.0]).tolist() == [3.5, 1.0, 3.5, 2.0]
    assert spearman([1, 2, 3, 4], [10, 20, 30, 1000]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(pearson([1, 1, 1], [1, 2, 3]))
    # Ranks 1..4 against 1, 3, 2, 4: d^2 sums to 2, so rho = 1 - 6 * 2 / (4 * 15) = 0.8.
    assert spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)


def test_agreement_by_hand():
    reference = matrix([[4.0, 4.0], [3.0, 3.0], [-1.0, -1.0], [0.0, 0.0]])
    estimate = matrix([[1.0, 1.0], [2.0, 2.0], [0.5, 0.5], [-3.0, -3.0]])
    result = agreement(estimate, reference, k=2)
    # Means: reference 4, 3, -1, 0; estimate 1, 2, 0.5, -3. Top-2 is {a, b} for both.
    assert result.top_k_overlap == 1.0
    # Signs agree for a and b only.
    assert result.sign_agreement == 0.5
    # Reference ranks 4, 3, 1, 2; estimate ranks 3, 4, 2, 1: d^2 = 1 + 1 + 1 + 1, rho = 1 - 24/60.
    assert result.spearman == pytest.approx(0.6)
    assert result.per_target_spearman == pytest.approx(0.6)
    assert result.units == 4 and result.k == 2


def test_agreement_rejects_mismatched_units():
    with pytest.raises(ValueError):
        agreement(matrix([[1.0]] * 4), matrix([[1.0]] * 4, units=("a", "b", "c", "e")))
