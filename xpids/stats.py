"""Descriptive statistics and difficulty diagnostics for a benchmark.

The diagnostics answer one design question before any detector exists: can a
trivial rule solve the benchmark? ``unseen_token`` fractions compare how
often malicious and benign test processes carry at least one token that never
occurs in the training window; a benchmark where only malicious processes do
would be solved by a vocabulary lookup.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Set

from xpids.graph import NodeType, ProvenanceGraph
from xpids.synth.generator import Benchmark
from xpids.truth import Split


@dataclass(frozen=True)
class SplitStats:
    """Size of one split's graph."""

    events: int
    nodes: int
    processes: int
    files: int
    netflows: int
    malicious_nodes: int
    malicious_processes: int
    attack_chains: int
    attack_step_events: int
    noise_events: int
    vocabulary: int
    mean_tokens_per_node: float


@dataclass(frozen=True)
class CorruptionStats:
    """Achieved corruption of the training window."""

    contamination_fraction: float
    poison_fraction: float
    label_flip_fraction: float
    contaminated_processes: int
    poisoned_processes: int
    flipped_labels: int


@dataclass(frozen=True)
class DifficultyStats:
    """How separable test processes are by a training-vocabulary lookup."""

    malicious_unseen_token_fraction: float
    benign_unseen_token_fraction: float
    malicious_unseen_exec_fraction: float
    benign_unseen_exec_fraction: float


@dataclass(frozen=True)
class BenchmarkStats:
    """All statistics of one benchmark."""

    train: SplitStats
    test: SplitStats
    corruption: CorruptionStats
    difficulty: DifficultyStats

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        """Nested plain-dict form for JSON output."""
        return asdict(self)


def _vocabulary(graph: ProvenanceGraph) -> Set[str]:
    words: Set[str] = set()
    for tokens in graph.node_tokens().values():
        words.update(tokens)
    return words


def split_stats(benchmark: Benchmark, split: Split) -> SplitStats:
    """Sizes of ``split``'s graph and its planted content."""
    graph = benchmark.train if split is Split.TRAIN else benchmark.test
    counts = graph.count_by_type()
    tokens = graph.node_tokens()
    truth = benchmark.truth
    return SplitStats(
        events=len(graph),
        nodes=len(tokens),
        processes=counts[NodeType.PROCESS],
        files=counts[NodeType.FILE],
        netflows=counts[NodeType.NETFLOW],
        malicious_nodes=len(truth.malicious_nodes(split)),
        malicious_processes=len(truth.malicious_processes(split)),
        attack_chains=len(truth.chains_in(split)),
        attack_step_events=len(truth.attack_step_edges(split)),
        noise_events=len(truth.noise_events[split]),
        vocabulary=len(_vocabulary(graph)),
        mean_tokens_per_node=_mean([len(t) for t in tokens.values()]),
    )


def corruption_stats(benchmark: Benchmark) -> CorruptionStats:
    """Achieved contamination, poisoning and label-noise levels of the training window."""
    truth = benchmark.truth
    processes = benchmark.train.count_by_type()[NodeType.PROCESS]
    nodes = len(benchmark.train.node_order())
    contaminated = len(truth.contaminated_train_processes())
    poisoned = len(truth.poisoned_train_processes())
    flipped = len(truth.flipped_train_labels)
    return CorruptionStats(
        contamination_fraction=contaminated / processes,
        poison_fraction=poisoned / processes,
        label_flip_fraction=flipped / nodes,
        contaminated_processes=contaminated,
        poisoned_processes=poisoned,
        flipped_labels=flipped,
    )


def difficulty_stats(benchmark: Benchmark) -> DifficultyStats:
    """Fractions of malicious and benign test processes a vocabulary lookup would flag."""
    train_vocab = _vocabulary(benchmark.train)
    train_execs = set(benchmark.train.processes_by_exec())
    tokens = benchmark.test.node_tokens()
    malicious = benchmark.truth.malicious_processes(Split.TEST)
    groups: Dict[bool, List[str]] = {True: [], False: []}
    for uuid in tokens:
        if benchmark.test.nodes[uuid].is_process():
            groups[uuid in malicious].append(uuid)

    def unseen_token(uuids: List[str]) -> float:
        return _mean([1.0 if set(tokens[u]) - train_vocab else 0.0 for u in uuids])

    def unseen_exec(uuids: List[str]) -> float:
        return _mean([0.0 if benchmark.test.nodes[u].name in train_execs else 1.0 for u in uuids])

    return DifficultyStats(
        malicious_unseen_token_fraction=unseen_token(groups[True]),
        benign_unseen_token_fraction=unseen_token(groups[False]),
        malicious_unseen_exec_fraction=unseen_exec(groups[True]),
        benign_unseen_exec_fraction=unseen_exec(groups[False]),
    )


def benchmark_stats(benchmark: Benchmark) -> BenchmarkStats:
    """Compute every statistic of ``benchmark``."""
    return BenchmarkStats(
        train=split_stats(benchmark, Split.TRAIN),
        test=split_stats(benchmark, Split.TEST),
        corruption=corruption_stats(benchmark),
        difficulty=difficulty_stats(benchmark),
    )


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0
