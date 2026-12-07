"""Ground-truth labels for provenance benchmarks.

Real provenance datasets ship coarse, partly manual malicious-node lists and
no record of what in the training window is contaminated. The synthetic
benchmark knows all of it exactly; this module holds that knowledge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Sequence, Set, Tuple


class NodeLabel(Enum):
    """Whether a node belongs to attack activity."""

    BENIGN = "benign"
    MALICIOUS = "malicious"


class Split(Enum):
    """Which part of a benchmark a planted item lives in."""

    TRAIN = "train"
    TEST = "test"


@dataclass(frozen=True)
class AttackChain:
    """One planted multi-step attack.

    ``step_events`` are indices into the event list of the split's graph, in
    the order the attack performs them; ``nodes`` are every node the attack
    created or hijacked, and ``processes`` the subset that are processes.
    """

    chain_id: str
    template: str
    split: Split
    step_events: Tuple[int, ...]
    nodes: FrozenSet[str]
    processes: FrozenSet[str]
    entry_process: str

    def __post_init__(self) -> None:
        if not self.processes <= self.nodes:
            raise ValueError("attack processes must be a subset of its nodes")
        if self.entry_process not in self.processes:
            raise ValueError("entry process must be one of the attack's processes")


@dataclass(frozen=True)
class PoisonedSample:
    """A benign-labelled training process crafted to imitate an attack template."""

    process: str
    nodes: FrozenSet[str]
    target_template: str


@dataclass
class GroundTruth:
    """Exact labels for a benchmark's train and test graphs.

    Not responsible for: storing the graphs themselves or scoring detectors.
    """

    chains: List[AttackChain] = field(default_factory=list)
    poisoned: List[PoisonedSample] = field(default_factory=list)
    noise_events: Dict[Split, Set[int]] = field(
        default_factory=lambda: {Split.TRAIN: set(), Split.TEST: set()}
    )
    flipped_train_labels: Dict[str, int] = field(default_factory=dict)

    def chains_in(self, split: Split) -> List[AttackChain]:
        """Attack chains planted in ``split``."""
        return [chain for chain in self.chains if chain.split is split]

    def malicious_nodes(self, split: Split) -> Set[str]:
        """Every node that belongs to an attack chain in ``split``."""
        nodes: Set[str] = set()
        for chain in self.chains_in(split):
            nodes |= chain.nodes
        return nodes

    def malicious_processes(self, split: Split) -> Set[str]:
        """Process nodes that belong to an attack chain in ``split``."""
        processes: Set[str] = set()
        for chain in self.chains_in(split):
            processes |= chain.processes
        return processes

    def label(self, split: Split, uuid: str) -> NodeLabel:
        """Ground-truth label of ``uuid`` within ``split``."""
        if uuid in self.malicious_nodes(split):
            return NodeLabel.MALICIOUS
        return NodeLabel.BENIGN

    def contaminated_train_processes(self) -> Set[str]:
        """Training processes that are attack activity despite the benign window."""
        return self.malicious_processes(Split.TRAIN)

    def poisoned_train_processes(self) -> Set[str]:
        """Training processes planted as poison."""
        return {sample.process for sample in self.poisoned}

    def suspect_train_processes(self) -> Set[str]:
        """Union of contaminated and poisoned training processes."""
        return self.contaminated_train_processes() | self.poisoned_train_processes()

    def attack_step_edges(self, split: Split) -> Set[int]:
        """Event indices that are steps of some attack chain in ``split``."""
        steps: Set[int] = set()
        for chain in self.chains_in(split):
            steps.update(chain.step_events)
        return steps

    def binary_labels(self, split: Split, node_order: Sequence[str]) -> List[int]:
        """1 for malicious and 0 for benign, aligned with ``node_order``."""
        malicious = self.malicious_nodes(split)
        return [1 if uuid in malicious else 0 for uuid in node_order]
