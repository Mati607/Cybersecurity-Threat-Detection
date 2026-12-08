"""Synthetic provenance benchmark with planted attacks and exact ground truth.

The generator builds a training window of benign activity and a test window
of benign activity plus planted multi-step attacks. Four kinds of
corruption can be planted with controllable rates, each recorded exactly in
:class:`xpids.truth.GroundTruth`:

* benign noise: rare but harmless events (a source of false alarms);
* contamination: complete attack chains inside the training window, which a
  detector trained on that window treats as benign;
* poisoning: benign-labelled training processes whose behaviour imitates one
  attack template's malicious process, so that a detector learns it as normal;
* label noise: training nodes whose node-type class label is flipped.

:class:`~xpids.synth.catalog.Camouflage` controls whether planted attacks
(test chains, contamination and poison alike) keep their tagged, attack-only
names and addresses or wear their templates' benign-looking disguises.

Everything is driven by one :class:`random.Random` seeded from the config, so
the same config always yields the same benchmark (see
:meth:`Benchmark.fingerprint`).
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Set, Tuple

from xpids.graph import (
    EventType,
    NodeType,
    ObjectProperties,
    ProvenanceEvent,
    ProvenanceGraph,
    ProvenanceNode,
)
from xpids.synth.catalog import (
    ACTIVITY_WEIGHTS,
    ATTACK_TEMPLATES,
    BENIGN_PROGRAMS,
    PROGRAMS_BY_EXEC,
    TEMPLATES_BY_NAME,
    Activity,
    AttackTemplate,
    Camouflage,
    Peer,
    ProgramProfile,
    TargetKind,
)
from xpids.truth import AttackChain, GroundTruth, PoisonedSample, Split

SECOND_NS = 1_000_000_000
EPOCH_NS = 1_700_000_000 * SECOND_NS
NOISE_PATHS: Tuple[str, ...] = (
    "/opt/vendor/agent/cache.bin",
    "/var/tmp/systemd-private/state",
    "/usr/share/fonts/cache/fonts.conf",
    "/etc/machine-id",
    "/var/lib/dpkg/status",
)
NOISE_PEERS: Tuple[Peer, ...] = (Peer("10.0.0.123", "123"), Peer("192.0.2.200", "443"))


@dataclass(frozen=True)
class BenchmarkConfig:
    """Size, corruption rates and seed of one synthetic benchmark.

    ``train_sessions``/``test_sessions`` count top-level benign process
    instances per window (each may fork children). ``test_attacks`` chains are
    planted in the test window, cycling through ``templates``.
    ``contamination_rate`` and ``poison_rate`` are target fractions of the
    training window's processes; ``label_noise_rate`` is the fraction of
    training nodes whose class label is flipped; ``benign_noise_rate`` is the
    per-process probability of one rare benign event. ``camouflage`` sets how
    far planted attacks disguise their names and addresses (a
    :class:`Camouflage` or its string value, as read from a TOML config).
    """

    seed: int = 0
    train_sessions: int = 150
    test_sessions: int = 60
    test_attacks: int = 4
    templates: Tuple[str, ...] = tuple(t.name for t in ATTACK_TEMPLATES)
    benign_noise_rate: float = 0.05
    contamination_rate: float = 0.0
    poison_rate: float = 0.0
    label_noise_rate: float = 0.0
    max_fork_depth: int = 2
    window_seconds: int = 3600
    camouflage: Camouflage = Camouflage.NONE

    def __post_init__(self) -> None:
        object.__setattr__(self, "camouflage", Camouflage(self.camouflage))
        for name in ("benign_noise_rate", "contamination_rate", "poison_rate", "label_noise_rate"):
            value = getattr(self, name)
            if not 0.0 <= value < 0.5:
                raise ValueError(f"{name} must be in [0, 0.5), got {value}")
        if self.train_sessions < 1 or self.test_sessions < 1 or self.test_attacks < 0:
            raise ValueError("session counts must be positive and test_attacks non-negative")
        unknown = [name for name in self.templates if name not in TEMPLATES_BY_NAME]
        if unknown or not self.templates:
            raise ValueError(f"unknown or empty attack templates: {unknown}")
        plain = [name for name in self.templates if not TEMPLATES_BY_NAME[name].has_disguise()]
        if self.camouflage is not Camouflage.NONE and plain:
            raise ValueError(f"templates without a disguise cannot be camouflaged: {plain}")

    def with_overrides(self, **changes) -> "BenchmarkConfig":
        """Copy with the given fields replaced."""
        return replace(self, **changes)


@dataclass
class Benchmark:
    """A generated benchmark: train and test graphs plus their ground truth."""

    config: BenchmarkConfig
    train: ProvenanceGraph
    test: ProvenanceGraph
    truth: GroundTruth

    def observed_train_labels(self) -> List[int]:
        """Training class labels as a detector sees them, with label noise applied."""
        labels = self.train.class_labels()
        for i, uuid in enumerate(self.train.node_order()):
            labels[i] = self.truth.flipped_train_labels.get(uuid, labels[i])
        return labels

    def fingerprint(self) -> str:
        """SHA-256 over a canonical serialisation of both graphs and the labels."""
        digest = hashlib.sha256()
        for graph in (self.train, self.test):
            for event in graph.events:
                digest.update(repr(event).encode())
            digest.update(b"|")
        digest.update(repr(sorted(self.truth.malicious_nodes(Split.TEST))).encode())
        digest.update(repr(sorted(self.truth.suspect_train_processes())).encode())
        digest.update(repr(sorted(self.truth.flipped_train_labels.items())).encode())
        return digest.hexdigest()


@dataclass
class _PendingEvent:
    timestamp_ns: int
    sequence: int
    event: ProvenanceEvent
    chain_id: Optional[str] = None
    is_noise: bool = False


@dataclass
class _WindowBuilder:
    """Accumulates events for one window and resolves indices after sorting."""

    split: Split
    start_ns: int
    end_ns: int
    nodes: Dict[str, ProvenanceNode] = field(default_factory=dict)
    pending: List[_PendingEvent] = field(default_factory=list)
    files_by_path: Dict[str, str] = field(default_factory=dict)

    def emit(self, timestamp_ns: int, event: ProvenanceEvent, chain_id: Optional[str] = None,
             is_noise: bool = False) -> None:
        self.pending.append(_PendingEvent(timestamp_ns, len(self.pending), event, chain_id, is_noise))

    def build(self) -> Tuple[ProvenanceGraph, Dict[str, List[int]], Set[int]]:
        """Sorted graph, chain id -> event indices, and noise event indices."""
        ordered = sorted(self.pending, key=lambda p: (p.timestamp_ns, p.sequence))
        graph = ProvenanceGraph()
        chain_steps: Dict[str, List[int]] = {}
        noise: Set[int] = set()
        for index, item in enumerate(ordered):
            graph.add_node(self.nodes[item.event.actor_id])
            graph.add_node(self.nodes[item.event.object_id])
            graph.add_event(item.event)
            if item.chain_id is not None:
                chain_steps.setdefault(item.chain_id, []).append(index)
            if item.is_noise:
                noise.add(index)
        return graph, chain_steps, noise


@dataclass
class _ChainState:
    """Nodes created while planting one attack chain."""

    chain_id: str
    tag: str
    role_nodes: Dict[str, str] = field(default_factory=dict)
    role_exec: Dict[str, str] = field(default_factory=dict)
    flow_nodes: Dict[str, str] = field(default_factory=dict)
    malicious: Set[str] = field(default_factory=set)
    names: Dict[str, str] = field(default_factory=dict)


class BenchmarkGenerator:
    """Generates a :class:`Benchmark` from a :class:`BenchmarkConfig`.

    Not responsible for: featurisation, training or evaluation.
    """

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.rng = random.Random(config.seed)
        self._counter = 0
        self._chain_count = 0

    def generate(self) -> Benchmark:
        """Build the train and test windows and their ground truth."""
        window_ns = self.config.window_seconds * SECOND_NS
        train = _WindowBuilder(Split.TRAIN, EPOCH_NS, EPOCH_NS + window_ns)
        test = _WindowBuilder(Split.TEST, EPOCH_NS + 2 * window_ns, EPOCH_NS + 3 * window_ns)
        truth = GroundTruth()
        chain_meta: List[Tuple[_WindowBuilder, AttackTemplate, _ChainState]] = []

        benign_train = self._benign_sessions(train, self.config.train_sessions, truth)
        self._benign_sessions(test, self.config.test_sessions, truth)
        chain_meta += self._contaminate(train, benign_train)
        self._poison(train, benign_train, truth)
        for i in range(self.config.test_attacks):
            template = TEMPLATES_BY_NAME[self.config.templates[i % len(self.config.templates)]]
            chain_meta.append((test, template, self._plant_chain(test, template)))

        graphs: Dict[Split, ProvenanceGraph] = {}
        steps: Dict[str, List[int]] = {}
        for builder in (train, test):
            graph, chain_steps, noise = builder.build()
            graphs[builder.split] = graph
            steps.update(chain_steps)
            truth.noise_events[builder.split] = noise
        for builder, template, state in chain_meta:
            truth.chains.append(self._chain_record(builder, template, state, steps[state.chain_id]))
        self._flip_labels(graphs[Split.TRAIN], truth)
        return Benchmark(self.config, graphs[Split.TRAIN], graphs[Split.TEST], truth)

    # ----------------------------------------------------------------- nodes

    def _uuid(self) -> str:
        value = f"{self.rng.getrandbits(128):032X}"
        return f"{value[:8]}-{value[8:12]}-{value[12:16]}-{value[16:20]}-{value[20:]}"

    def _fresh(self, template: str) -> str:
        self._counter += 1
        return template.replace("{n}", str(self._counter))

    def _process(self, builder: _WindowBuilder, exec_name: str) -> str:
        node = ProvenanceNode(self._uuid(), NodeType.PROCESS, exec_name)
        builder.nodes[node.uuid] = node
        return node.uuid

    def _file(self, builder: _WindowBuilder, path: str) -> str:
        uuid = builder.files_by_path.get(path)
        if uuid is None:
            uuid = self._uuid()
            builder.files_by_path[path] = uuid
            builder.nodes[uuid] = ProvenanceNode(uuid, NodeType.FILE, path)
        return uuid

    def _flow(self, builder: _WindowBuilder, peer: Peer) -> str:
        node = ProvenanceNode(self._uuid(), NodeType.NETFLOW, f"{peer.address}:{peer.port}")
        builder.nodes[node.uuid] = node
        return node.uuid

    def _name(self, template: AttackTemplate, state: _ChainState, raw: str) -> str:
        """Concrete name of an attack path or executable template within one chain.

        Without camouflage the per-chain tag is substituted. Under camouflage a
        disguised name is resolved once per chain (a fresh ``{n}``), so every
        step of the chain that refers to the same artefact sees the same name.
        """
        if not self.config.camouflage.disguises_names() or raw not in template.disguises:
            return raw.replace("{tag}", state.tag)
        if raw not in state.names:
            state.names[raw] = self._fresh(template.disguises[raw])
        return state.names[raw]

    def _peer(self, template: AttackTemplate, flow: str) -> Peer:
        """Peer of ``flow``, swapped for its benign disguise under full camouflage."""
        if self.config.camouflage.disguises_flows():
            return template.disguised_flows[flow]
        return template.flows[flow]

    def _gap(self) -> int:
        return self.rng.randint(1, 500) * 1_000_000

    # ---------------------------------------------------------------- benign

    def _benign_sessions(self, builder: _WindowBuilder, count: int, truth: GroundTruth) -> List[str]:
        weights = [p.weight for p in BENIGN_PROGRAMS]
        processes: List[str] = []
        for _ in range(count):
            program = self.rng.choices(BENIGN_PROGRAMS, weights=weights)[0]
            start = self.rng.randint(builder.start_ns, builder.end_ns - 120 * SECOND_NS)
            self._run_benign(builder, program, start, 0, None, processes)
        return processes

    def _run_benign(self, builder: _WindowBuilder, program: ProgramProfile, start_ns: int,
                    depth: int, parent: Optional[Tuple[str, str]], processes: List[str]) -> int:
        uuid, clock = self._start_process(builder, program.exec_name, program.binary,
                                          self.rng.choice(program.cmdlines), start_ns, parent)
        processes.append(uuid)
        clock = self._benign_activity(builder, program, uuid, clock, depth, processes)
        if self.rng.random() < self.config.benign_noise_rate:
            clock = self._noise_event(builder, program.exec_name, uuid, clock)
        return clock

    def _start_process(self, builder: _WindowBuilder, exec_name: str, binary: str, cmdline: str,
                       start_ns: int, parent: Optional[Tuple[str, str]],
                       chain_id: Optional[str] = None) -> Tuple[str, int]:
        """Create a process, emit its fork (if it has a parent) and its execute event."""
        uuid = self._process(builder, exec_name)
        clock = start_ns
        if parent is not None:
            parent_uuid, parent_exec = parent
            builder.emit(clock, ProvenanceEvent(parent_uuid, uuid, EventType.FORK, clock, parent_exec,
                                                ObjectProperties(path=exec_name)), chain_id)
            clock += self._gap()
        binary_uuid = self._file(builder, binary)
        builder.emit(clock, ProvenanceEvent(uuid, binary_uuid, EventType.EXECUTE, clock, exec_name,
                                            ObjectProperties(path=binary), cmdline), chain_id)
        return uuid, clock + self._gap()

    def _benign_activity(self, builder: _WindowBuilder, program: ProgramProfile, uuid: str,
                         clock: int, depth: int, processes: List[str]) -> int:
        kinds = [k for k in program.activity_kinds()
                 if k is not Activity.SPAWN or depth < self.config.max_fork_depth]
        if not kinds:
            return clock
        weights = [ACTIVITY_WEIGHTS[k] for k in kinds]
        for _ in range(self.rng.randint(*program.events)):
            kind = self.rng.choices(kinds, weights=weights)[0]
            if kind is Activity.SPAWN:
                child = PROGRAMS_BY_EXEC[self.rng.choice(program.children)]
                self._run_benign(builder, child, clock, depth + 1, (uuid, program.exec_name), processes)
            elif kind is Activity.NETWORK:
                clock = self._network(builder, program.exec_name, uuid, self.rng.choice(program.peers), clock)
            else:
                paths = program.reads if kind is Activity.READ else program.writes
                action = EventType.READ if kind is Activity.READ else EventType.WRITE
                clock = self._file_event(builder, program.exec_name, uuid, action,
                                         self._fresh(self.rng.choice(paths)), clock)
            clock += self._gap()
        return clock

    def _file_event(self, builder: _WindowBuilder, exec_name: str, uuid: str, action: EventType,
                    path: str, clock: int, chain_id: Optional[str] = None, is_noise: bool = False) -> int:
        file_uuid = self._file(builder, path)
        builder.emit(clock, ProvenanceEvent(uuid, file_uuid, action, clock, exec_name,
                                            ObjectProperties(path=path)), chain_id, is_noise)
        return clock

    def _network(self, builder: _WindowBuilder, exec_name: str, uuid: str, peer: Peer, clock: int,
                 is_noise: bool = False) -> int:
        flow = self._flow(builder, peer)
        props = ObjectProperties(remote_address=peer.address, remote_port=peer.port)
        follow = EventType.RECVFROM if peer.opener is EventType.ACCEPT else EventType.SENDTO
        for action in (peer.opener, follow):
            builder.emit(clock, ProvenanceEvent(uuid, flow, action, clock, exec_name, props),
                         is_noise=is_noise)
            clock += self._gap()
        return clock

    def _noise_event(self, builder: _WindowBuilder, exec_name: str, uuid: str, clock: int) -> int:
        if self.rng.random() < 0.7:
            path = self.rng.choice(NOISE_PATHS)
            action = self.rng.choice((EventType.READ, EventType.WRITE))
            return self._file_event(builder, exec_name, uuid, action, path, clock, is_noise=True)
        return self._network(builder, exec_name, uuid, self.rng.choice(NOISE_PEERS), clock, True)

    # --------------------------------------------------------------- attacks

    def _contaminate(self, builder: _WindowBuilder, benign: List[str]
                     ) -> List[Tuple[_WindowBuilder, AttackTemplate, _ChainState]]:
        planted: List[Tuple[_WindowBuilder, AttackTemplate, _ChainState]] = []
        attack_processes = 0
        while self.config.contamination_rate > 0 and (
                attack_processes / max(1, len(benign) + attack_processes) < self.config.contamination_rate):
            name = self.config.templates[len(planted) % len(self.config.templates)]
            state = self._plant_chain(builder, TEMPLATES_BY_NAME[name])
            attack_processes += len(state.role_nodes)
            planted.append((builder, TEMPLATES_BY_NAME[name], state))
        return planted

    def _plant_chain(self, builder: _WindowBuilder, template: AttackTemplate) -> _ChainState:
        """Plant one instance of ``template`` at a random time inside ``builder``'s window."""
        self._chain_count += 1
        state = _ChainState(f"{builder.split.value}-{self._chain_count}-{template.name}",
                            f"{self.rng.getrandbits(24):06x}")
        start = self.rng.randint(builder.start_ns, builder.end_ns - 300 * SECOND_NS)
        entry_program = PROGRAMS_BY_EXEC[template.roles[template.entry]]
        clock = self._spawn_role(builder, template, state, template.entry, start, None)
        clock = self._benign_activity(builder, entry_program, state.role_nodes[template.entry],
                                      clock, self.config.max_fork_depth, [])
        for step in template.steps:
            clock = self._attack_step(builder, template, state, step.actor, step.action,
                                      step.kind, step.target, clock) + self._gap()
        return state

    def _spawn_role(self, builder: _WindowBuilder, template: AttackTemplate, state: _ChainState,
                    role: str, clock: int, parent_role: Optional[str]) -> int:
        exec_name = self._name(template, state, template.roles[role])
        binary = self._name(template, state, self._role_binary(template, role, exec_name))
        parent = None
        if parent_role is not None:
            parent = (state.role_nodes[parent_role], state.role_exec[parent_role])
        uuid, clock = self._start_process(builder, exec_name, binary, exec_name, clock, parent,
                                          state.chain_id)
        state.role_nodes[role] = uuid
        state.role_exec[role] = exec_name
        state.malicious.add(uuid)
        if "{tag}" in self._role_binary(template, role, exec_name):
            state.malicious.add(builder.files_by_path[binary])
        return clock

    @staticmethod
    def _role_binary(template: AttackTemplate, role: str, exec_name: str) -> str:
        if role in template.binaries:
            return template.binaries[role]
        program = PROGRAMS_BY_EXEC.get(template.roles[role])
        return program.binary if program else f"/usr/bin/{exec_name}"

    def _attack_step(self, builder: _WindowBuilder, template: AttackTemplate, state: _ChainState,
                     actor: str, action: EventType, kind: TargetKind, target: str, clock: int) -> int:
        if kind is TargetKind.PROCESS:
            return self._spawn_role(builder, template, state, target, clock, actor)
        actor_uuid, exec_name = state.role_nodes[actor], state.role_exec[actor]
        if kind is TargetKind.FILE:
            path = self._name(template, state, target)
            self._file_event(builder, exec_name, actor_uuid, action, path, clock, state.chain_id)
            if "{tag}" in target:
                state.malicious.add(builder.files_by_path[path])
            return clock
        peer = self._peer(template, target)
        if target not in state.flow_nodes:
            state.flow_nodes[target] = self._flow(builder, peer)
            state.malicious.add(state.flow_nodes[target])
        props = ObjectProperties(remote_address=peer.address, remote_port=peer.port)
        builder.emit(clock, ProvenanceEvent(actor_uuid, state.flow_nodes[target], action, clock,
                                            exec_name, props), state.chain_id)
        return clock

    def _chain_record(self, builder: _WindowBuilder, template: AttackTemplate, state: _ChainState,
                      steps: List[int]) -> AttackChain:
        processes = frozenset(state.role_nodes.values())
        return AttackChain(state.chain_id, template.name, builder.split, tuple(steps),
                           frozenset(state.malicious), processes, state.role_nodes[template.entry])

    # ------------------------------------------------------------- poisoning

    def _poison(self, builder: _WindowBuilder, benign: List[str], truth: GroundTruth) -> None:
        if self.config.poison_rate <= 0:
            return
        total = len(benign) + sum(len(c.processes) for c in truth.chains)
        while len(truth.poisoned) / max(1, total + len(truth.poisoned)) < self.config.poison_rate:
            name = self.config.templates[len(truth.poisoned) % len(self.config.templates)]
            truth.poisoned.append(self._poison_sample(builder, TEMPLATES_BY_NAME[name]))

    def _poison_sample(self, builder: _WindowBuilder, template: AttackTemplate) -> PoisonedSample:
        """A lone process that repeats the poison role's steps under a fresh tag."""
        state = _ChainState(f"poison-{self._chain_count}", f"{self.rng.getrandbits(24):06x}")
        self._chain_count += 1
        role = template.poison_role
        clock = self.rng.randint(builder.start_ns, builder.end_ns - 300 * SECOND_NS)
        clock = self._spawn_role(builder, template, state, role, clock, None)
        for step in template.steps_of(role):
            if step.kind is not TargetKind.PROCESS:
                clock = self._attack_step(builder, template, state, role, step.action,
                                          step.kind, step.target, clock) + self._gap()
        for pending in builder.pending:
            if pending.chain_id == state.chain_id:
                pending.chain_id = None
        return PoisonedSample(state.role_nodes[role], frozenset(state.malicious), template.name)

    # ----------------------------------------------------------- label noise

    def _flip_labels(self, train: ProvenanceGraph, truth: GroundTruth) -> None:
        if self.config.label_noise_rate <= 0:
            return
        order = train.node_order()
        count = round(self.config.label_noise_rate * len(order))
        for uuid in sorted(self.rng.sample(order, count)):
            true_class = train.nodes[uuid].node_type.class_index
            truth.flipped_train_labels[uuid] = self.rng.choice([c for c in range(3) if c != true_class])


def generate_benchmark(config: Optional[BenchmarkConfig] = None) -> Benchmark:
    """Generate a benchmark from ``config`` (defaults if omitted)."""
    return BenchmarkGenerator(config or BenchmarkConfig()).generate()
