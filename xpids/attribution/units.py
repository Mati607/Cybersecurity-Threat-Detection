"""Training units: the pieces of a training window that attribution removes and scores.

The notebooks' leave-one-out loop
(``system/Training_data_attribution_methods/E3_Cadets_attri.ipynb``) removes
every training event whose actor ran one executable
(``train_df[train_df["exec"] != target]``), retrains, and compares the
malicious processes' scores with those of the model trained on everything.
Attribution to a whole executable is coarse: one executable name covers many
process instances, and in the synthetic benchmark a contaminated or poisoned
process usually shares its executable name with benign processes. This module
therefore describes a removal unit as a set of actor processes, so that the
same retraining code can remove one executable (the notebooks' unit), one
process, or one process together with the processes it forked.

A unit removes the events its processes performed as actors. Nodes that only
those events touched disappear from the training graph with them, which is
what the notebooks' dataframe filter does as well.

Not responsible for: retraining or scoring (see :mod:`xpids.attribution.loo`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, Iterable, List, Set

from xpids.graph import EventType, ProvenanceGraph


class UnitKind(Enum):
    """How a training window is partitioned into removal units."""

    EXECUTABLE = "executable"
    PROCESS = "process"
    PROCESS_TREE = "process_tree"


@dataclass(frozen=True)
class TrainingUnit:
    """A named set of training processes removed together.

    ``unit_id`` is the executable name for :attr:`UnitKind.EXECUTABLE` units
    and the root process UUID otherwise; ``processes`` are the actor UUIDs
    whose events the unit removes.
    """

    unit_id: str
    kind: UnitKind
    processes: FrozenSet[str]

    def __post_init__(self) -> None:
        if not self.processes:
            raise ValueError(f"unit {self.unit_id} has no processes")

    def remove_from(self, graph: ProvenanceGraph) -> ProvenanceGraph:
        """Copy of ``graph`` without the events this unit's processes performed."""
        return graph.without_actors(self.processes)

    def overlaps(self, processes: Set[str]) -> bool:
        """Whether any of this unit's processes is in ``processes``."""
        return not self.processes.isdisjoint(processes)


def actor_processes(graph: ProvenanceGraph) -> List[str]:
    """Processes that perform at least one event, in node order."""
    actors = {event.actor_id for event in graph.events}
    return [uuid for uuid in graph.node_order() if uuid in actors]


def executable_units(graph: ProvenanceGraph) -> List[TrainingUnit]:
    """One unit per executable name, as in the notebooks' loop, sorted by name.

    A process that acted under several executable names (for example after
    an ``execve``) belongs to each of those units, because each name's
    removal in the notebooks drops only the events logged under it. To keep
    that behaviour exact, an executable unit removes events by name, not by
    actor; see :func:`remove_unit`.
    """
    groups = graph.processes_by_exec()
    return [TrainingUnit(name, UnitKind.EXECUTABLE, frozenset(groups[name])) for name in sorted(groups)]


def process_units(graph: ProvenanceGraph) -> List[TrainingUnit]:
    """One unit per acting process, in node order."""
    return [TrainingUnit(uuid, UnitKind.PROCESS, frozenset([uuid])) for uuid in actor_processes(graph)]


def fork_children(graph: ProvenanceGraph) -> Dict[str, List[str]]:
    """Processes each process created with a ``FORK`` or ``CLONE`` event, in event order."""
    children: Dict[str, List[str]] = {}
    for event in graph.events:
        if event.action in (EventType.FORK, EventType.CLONE) and graph.nodes[event.object_id].is_process():
            members = children.setdefault(event.actor_id, [])
            if event.object_id not in members and event.object_id != event.actor_id:
                members.append(event.object_id)
    return children


def process_tree_units(graph: ProvenanceGraph) -> List[TrainingUnit]:
    """One unit per root process with every process it forked, directly or not.

    A root is an acting process that no other process forked. Cycles in the
    fork relation (which a well-formed trace cannot contain) are broken by
    visiting each process once. Forked processes that perform no event are
    not included, since removing them changes nothing.
    """
    children = fork_children(graph)
    forked = {child for members in children.values() for child in members}
    actors = actor_processes(graph)
    acting = set(actors)
    units = []
    for root in actors:
        if root in forked:
            continue
        tree = _descendants(root, children) & acting
        units.append(TrainingUnit(root, UnitKind.PROCESS_TREE, frozenset(tree)))
    return units


def _descendants(root: str, children: Dict[str, List[str]]) -> Set[str]:
    seen = {root}
    stack = [root]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen


def training_units(graph: ProvenanceGraph, kind: UnitKind) -> List[TrainingUnit]:
    """Partition ``graph``'s acting processes into units of ``kind``."""
    match kind:
        case UnitKind.EXECUTABLE:
            return executable_units(graph)
        case UnitKind.PROCESS:
            return process_units(graph)
        case UnitKind.PROCESS_TREE:
            return process_tree_units(graph)


def remove_unit(graph: ProvenanceGraph, unit: TrainingUnit) -> ProvenanceGraph:
    """Training graph without ``unit``.

    Executable units drop the events logged under that executable name,
    exactly as the notebooks' filter does; process and process-tree units
    drop every event their processes performed.
    """
    if unit.kind is UnitKind.EXECUTABLE:
        return graph.without_exec(unit.unit_id)
    return unit.remove_from(graph)


def units_containing(units: Iterable[TrainingUnit], processes: Set[str]) -> Set[str]:
    """IDs of the units that hold at least one of ``processes``."""
    return {unit.unit_id for unit in units if unit.overlaps(processes)}
