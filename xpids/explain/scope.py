"""Which events can influence a node's classification, and which of them travel as messages.

A two-layer GraphSAGE classifier sees a node's own features, those of its
incoming neighbours and those of their incoming neighbours. In FLASH's
featurisation an event reaches the classifier by two routes:

* as *tokens*: the event's token group is appended to the documents of both
  of its endpoints, and a node's feature vector is the mean over its document;
* as a *message*: the event is an edge along which the actor's features are
  aggregated into the object.

The notebooks' graphs are directed from actor to object, so the only events
that deliver a message to a process are the forks that created it. Everything
the process did itself reaches its classification as tokens only. An
explainer that masks edges, as the notebooks in
``system/Posthoc-explaination_methosd`` do, therefore cannot assign any
importance to a process's own reads, writes and connections;
:class:`EventScope` makes this limit measurable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Iterable, List, Tuple

from xpids.graph import ProvenanceGraph


@dataclass(frozen=True)
class EventScope:
    """The events that can change one node's classification.

    ``nodes`` lists the nodes whose features reach the target, the target
    first; the first ``receivers`` of them are those whose incoming messages
    reach it (the target and its direct in-neighbours). ``events`` are
    indices into the graph's event list, in graph order, of every event with
    an endpoint among ``nodes``; ``message_events`` is the subset that
    delivers a message to a receiver.

    Not responsible for: evaluating the classifier (see
    :class:`xpids.explain.local_model.LocalEventModel`).
    """

    target: str
    nodes: Tuple[str, ...]
    receivers: int
    events: Tuple[int, ...]
    message_events: FrozenSet[int]
    symmetric: bool = False

    @classmethod
    def of(cls, graph: ProvenanceGraph, target: str, symmetric: bool = False) -> "EventScope":
        """Scope of ``target`` under two message-passing layers; ``symmetric`` adds object-to-actor messages."""
        receivers = _unique([target, *_senders(graph, [target], symmetric)])
        nodes = _unique([*receivers, *_senders(graph, receivers, symmetric)])
        members, receiving = set(nodes), set(receivers)
        events, messages = [], set()
        for index, event in enumerate(graph.events):
            if event.actor_id in members or event.object_id in members:
                events.append(index)
            if event.object_id in receiving or (symmetric and event.actor_id in receiving):
                messages.add(index)
        if not events:
            raise KeyError(f"{target} takes part in no event")
        return cls(target, tuple(nodes), len(receivers), tuple(events), frozenset(messages), symmetric)

    def own_events(self, graph: ProvenanceGraph) -> Tuple[int, ...]:
        """The scope's events that have the target as an endpoint."""
        return tuple(i for i in self.events if self.target in (graph.events[i].actor_id, graph.events[i].object_id))


def _senders(graph: ProvenanceGraph, receivers: Iterable[str], symmetric: bool) -> List[str]:
    """Nodes that send a message to any of ``receivers``, in event order."""
    wanted = set(receivers)
    senders = []
    for event in graph.events:
        if event.object_id in wanted:
            senders.append(event.actor_id)
        if symmetric and event.actor_id in wanted:
            senders.append(event.object_id)
    return _unique(senders)


def _unique(items: Iterable[str]) -> List[str]:
    return list(dict.fromkeys(items))
