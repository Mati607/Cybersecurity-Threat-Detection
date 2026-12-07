"""Provenance graph data model.

A provenance graph records system events as directed edges from an acting
process (the *subject*) to the entity it acts on (the *object*: another
process, a file or a network flow). The model mirrors the event table that
the FLASH notebooks build from DARPA TC CDM records
(``system/Training_data_attribution_methods/E3_Cadets_attri.ipynb``, the
``query_json``/``stitch``/``prepare_graph`` cells): every event carries the
actor UUID, the object UUID, the CDM event type, a timestamp, the actor's
executable name and the object's properties (path, remote address, port).

Node features follow ``prepare_graph`` in that notebook: each node collects
a list of string tokens, and every event appends the same token group
``[exec, action, objectpath?, remoteAddress?, remotePort?]`` to
both its actor and its object. Node class labels are the node types with the
notebook's index mapping (process 0, file 1, netflow 2).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple


class NodeType(Enum):
    """Entity type of a provenance node, valued by its DARPA TC CDM type."""

    PROCESS = "SUBJECT_PROCESS"
    FILE = "FILE_OBJECT_FILE"
    NETFLOW = "NetFlowObject"

    @property
    def class_index(self) -> int:
        """Class index used by the FLASH node classifier (``dummies`` in the notebooks)."""
        return _CLASS_INDEX[self]

    @classmethod
    def from_class_index(cls, index: int) -> "NodeType":
        """Inverse of :attr:`class_index`."""
        for node_type, value in _CLASS_INDEX.items():
            if value == index:
                return node_type
        raise ValueError(f"no node type has class index {index}")


_CLASS_INDEX: Dict[NodeType, int] = {
    NodeType.PROCESS: 0,
    NodeType.FILE: 1,
    NodeType.NETFLOW: 2,
}


class EventType(Enum):
    """System-call level event types, valued by their CDM names."""

    EXECUTE = "EVENT_EXECUTE"
    FORK = "EVENT_FORK"
    CLONE = "EVENT_CLONE"
    OPEN = "EVENT_OPEN"
    READ = "EVENT_READ"
    WRITE = "EVENT_WRITE"
    CLOSE = "EVENT_CLOSE"
    MMAP = "EVENT_MMAP"
    UNLINK = "EVENT_UNLINK"
    RENAME = "EVENT_RENAME"
    MODIFY_FILE_ATTRIBUTES = "EVENT_MODIFY_FILE_ATTRIBUTES"
    CONNECT = "EVENT_CONNECT"
    ACCEPT = "EVENT_ACCEPT"
    SENDTO = "EVENT_SENDTO"
    RECVFROM = "EVENT_RECVFROM"

    @classmethod
    def parse(cls, value: str) -> Optional["EventType"]:
        """Return the event type named ``value`` or ``None`` if it is not modelled."""
        try:
            return cls(value)
        except ValueError:
            return None


@dataclass(frozen=True)
class ObjectProperties:
    """Descriptive properties of an event's object, as the notebooks keep them.

    ``path`` is the file path (or executable name when the object is a
    process, as ``fill_missing_paths_for_subject_process`` fills it);
    ``remote_address``/``remote_port`` describe a network flow.
    """

    path: Optional[str] = None
    remote_address: Optional[str] = None
    remote_port: Optional[str] = None

    def tokens(self) -> List[str]:
        """Property tokens in the order ``prepare_graph`` appends them."""
        ordered = (self.path, self.remote_address, self.remote_port)
        return [value for value in ordered if value]

    def display_name(self) -> str:
        """Short human-readable name for the object."""
        if self.path:
            return self.path
        if self.remote_address:
            return f"{self.remote_address}:{self.remote_port or ''}".rstrip(":")
        return ""


@dataclass(frozen=True)
class ProvenanceNode:
    """A process, file or network-flow entity identified by a CDM-style UUID."""

    uuid: str
    node_type: NodeType
    name: str = ""

    def is_process(self) -> bool:
        """Whether this node is a process (the only valid event actor)."""
        return self.node_type is NodeType.PROCESS


@dataclass(frozen=True)
class ProvenanceEvent:
    """One directed, timestamped interaction from an actor process to an object."""

    actor_id: str
    object_id: str
    action: EventType
    timestamp_ns: int
    exec_name: str
    properties: ObjectProperties = field(default_factory=ObjectProperties)
    cmdline: Optional[str] = None

    def tokens(self) -> List[str]:
        """Token group this event contributes to both of its endpoints.

        The command line is kept as a separate column, as in the notebooks'
        event table, and is therefore not a token.
        """
        return [self.exec_name, self.action.value] + self.properties.tokens()


class ProvenanceGraph:
    """An ordered collection of provenance nodes and events.

    Nodes keep insertion order, and the node index used by :meth:`edge_index`
    is the order in which a node first appears in an event (as actor, then
    object), matching how ``prepare_graph`` assigns row indices. Nodes that
    never take part in an event are kept in :attr:`nodes` but have no index.

    Not responsible for: featurisation beyond string tokens, model training,
    or deciding which nodes are malicious (see :class:`xpids.truth.GroundTruth`).
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, ProvenanceNode] = {}
        self.events: List[ProvenanceEvent] = []

    def add_node(self, node: ProvenanceNode) -> ProvenanceNode:
        """Insert ``node``; re-adding an identical node is a no-op."""
        existing = self.nodes.get(node.uuid)
        if existing is not None and existing != node:
            raise ValueError(f"conflicting definitions for node {node.uuid}")
        self.nodes[node.uuid] = node
        return node

    def add_event(self, event: ProvenanceEvent) -> ProvenanceEvent:
        """Append ``event`` after checking both endpoints exist and the actor is a process."""
        actor = self.nodes.get(event.actor_id)
        if actor is None or event.object_id not in self.nodes:
            raise KeyError(f"event references unknown node: {event.actor_id} -> {event.object_id}")
        if not actor.is_process():
            raise ValueError(f"event actor {event.actor_id} is a {actor.node_type.value}, not a process")
        self.events.append(event)
        return event

    def __len__(self) -> int:
        return len(self.events)

    def node_order(self) -> List[str]:
        """Node UUIDs in first-appearance order over the event list."""
        seen: Dict[str, None] = {}
        for event in self.events:
            seen.setdefault(event.actor_id, None)
            seen.setdefault(event.object_id, None)
        return list(seen)

    def node_index(self) -> Dict[str, int]:
        """Map from node UUID to its row index (see :meth:`node_order`)."""
        return {uuid: i for i, uuid in enumerate(self.node_order())}

    def node_tokens(self) -> Dict[str, List[str]]:
        """Token list per node, in node order, built as in ``prepare_graph``."""
        tokens: Dict[str, List[str]] = {uuid: [] for uuid in self.node_order()}
        for event in self.events:
            group = event.tokens()
            tokens[event.actor_id].extend(group)
            tokens[event.object_id].extend(group)
        return tokens

    def edge_index(self) -> Tuple[List[int], List[int]]:
        """Source and destination row indices, one pair per event."""
        index = self.node_index()
        sources = [index[event.actor_id] for event in self.events]
        targets = [index[event.object_id] for event in self.events]
        return sources, targets

    def class_labels(self) -> List[int]:
        """Node-type class index per node, in node order."""
        return [self.nodes[uuid].node_type.class_index for uuid in self.node_order()]

    def count_by_type(self) -> Dict[NodeType, int]:
        """Number of event-participating nodes of each type."""
        counts = {node_type: 0 for node_type in NodeType}
        for uuid in self.node_order():
            counts[self.nodes[uuid].node_type] += 1
        return counts

    def processes_by_exec(self) -> Dict[str, List[str]]:
        """Process UUIDs grouped by the executable name they acted under."""
        groups: Dict[str, List[str]] = {}
        for event in self.events:
            members = groups.setdefault(event.exec_name, [])
            if event.actor_id not in members:
                members.append(event.actor_id)
        return groups

    def time_window(self, start_ns: int, end_ns: int) -> "ProvenanceGraph":
        """Snapshot of the events with ``start_ns <= timestamp < end_ns``."""
        return self.filter_events(lambda e: start_ns <= e.timestamp_ns < end_ns)

    def without_exec(self, exec_name: str) -> "ProvenanceGraph":
        """Copy without the events whose actor ran ``exec_name``.

        This is the removal unit of the notebooks' leave-one-out attribution
        loop, which retrains on ``train_df[train_df["exec"] != target]``.
        """
        return self.filter_events(lambda e: e.exec_name != exec_name)

    def without_actors(self, actor_ids: Iterable[str]) -> "ProvenanceGraph":
        """Copy without the events performed by any of ``actor_ids``."""
        removed = set(actor_ids)
        return self.filter_events(lambda e: e.actor_id not in removed)

    def filter_events(self, keep) -> "ProvenanceGraph":
        """Copy holding only the events for which ``keep(event)`` is true, and their nodes."""
        graph = ProvenanceGraph()
        for event in self.events:
            if keep(event):
                graph.add_node(self.nodes[event.actor_id])
                graph.add_node(self.nodes[event.object_id])
                graph.events.append(event)
        return graph

    def neighbours(self) -> Dict[str, Set[str]]:
        """Undirected adjacency over event-participating nodes."""
        adjacency: Dict[str, Set[str]] = {uuid: set() for uuid in self.node_order()}
        for event in self.events:
            if event.actor_id != event.object_id:
                adjacency[event.actor_id].add(event.object_id)
                adjacency[event.object_id].add(event.actor_id)
        return adjacency

    def k_hop(self, centre: str, hops: int) -> Dict[str, int]:
        """Undirected hop distance from ``centre`` to every node within ``hops``."""
        adjacency = self.neighbours()
        if centre not in adjacency:
            raise KeyError(centre)
        distances = {centre: 0}
        queue = deque([centre])
        while queue:
            current = queue.popleft()
            if distances[current] == hops:
                continue
            for neighbour in sorted(adjacency[current]):
                if neighbour not in distances:
                    distances[neighbour] = distances[current] + 1
                    queue.append(neighbour)
        return distances

    def subgraph(self, node_ids: Iterable[str]) -> "ProvenanceGraph":
        """Copy holding only the events whose endpoints are both in ``node_ids``."""
        members = set(node_ids)
        return self.filter_events(lambda e: e.actor_id in members and e.object_id in members)

    def iter_events_of(self, uuid: str) -> Iterator[ProvenanceEvent]:
        """Events in which ``uuid`` is the actor or the object."""
        return (e for e in self.events if uuid in (e.actor_id, e.object_id))

    @staticmethod
    def merge(graphs: Sequence["ProvenanceGraph"]) -> "ProvenanceGraph":
        """Union of ``graphs`` with events sorted stably by timestamp."""
        merged = ProvenanceGraph()
        events: List[ProvenanceEvent] = []
        for graph in graphs:
            for node in graph.nodes.values():
                merged.add_node(node)
            events.extend(graph.events)
        merged.events = sorted(events, key=lambda e: e.timestamp_ns)
        return merged
