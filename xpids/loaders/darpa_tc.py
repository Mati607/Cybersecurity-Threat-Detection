"""Loader for DARPA Transparent Computing CDM JSON records.

Ported from the parsing cells of
``system/Training_data_attribution_methods/E3_Cadets_attri.ipynb``
(``json_file_iterator``, ``prepare_id_files``, ``query_json``, ``stitch`` and
``fill_missing_paths_for_subject_process``). The notebook's behaviour is kept:

* only ``Subject``, ``FileObject``, ``NetFlowObject`` and ``Event`` records are
  read, and records mentioning ``FILE_OBJECT_UNIX_SOCKET`` or
  ``FILE_OBJECT_DIR`` are skipped;
* an event's actor is ``subject``, its object ``predicateObject``, its action
  ``type``, its executable ``properties.map.exec``, its object path
  ``predicateObjectPath.string`` and its command line ``properties.map.cmdLine``;
* events whose actor or object type is unknown are dropped (the notebook's
  ``dropna`` after ``stitch``);
* a network-flow object's properties are replaced by its remote address and
  port; a process object with no path takes the executable name that process
  acted under.

Unlike the notebook, actors must be processes and only the node types in
:class:`xpids.graph.NodeType` are kept, because the notebook's class mapping
(``dummies``) has no index for other types. The module has been exercised only
on hand-made fixtures that follow the CDM field layout above, not on DARPA data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from xpids.graph import EventType, NodeType, ObjectProperties, ProvenanceEvent, ProvenanceGraph, ProvenanceNode

SKIPPED_FILE_TYPES = ("FILE_OBJECT_UNIX_SOCKET", "FILE_OBJECT_DIR")
NODE_TYPE_BY_CDM: Dict[str, NodeType] = {t.value: t for t in NodeType}


class CdmVersion(Enum):
    """CDM schema version: 18 for DARPA TC Engagement 3, 20 for Engagement 5."""

    E3 = "18"
    E5 = "20"

    def record_key(self, record: str) -> str:
        """Fully qualified Avro name of ``record`` (for example ``Event``)."""
        return f"com.bbn.tc.schema.avro.cdm{self.value}.{record}"


@dataclass
class _NetflowInfo:
    remote_address: Optional[str]
    remote_port: Optional[str]


@dataclass
class _RawEvent:
    actor_id: str
    object_id: str
    action: EventType
    timestamp_ns: int
    exec_name: str
    path: Optional[str]
    cmdline: Optional[str]


@dataclass
class _ParseState:
    types: Dict[str, NodeType] = field(default_factory=dict)
    netflows: Dict[str, _NetflowInfo] = field(default_factory=dict)
    events: List[_RawEvent] = field(default_factory=list)
    skipped_events: int = 0


def _is_relevant(line: str, version: CdmVersion) -> bool:
    records = ("FileObject", "Event", "Subject", "NetFlowObject")
    if not any(f"cdm{version.value}.{record}" in line for record in records):
        return False
    return not any(skipped in line for skipped in SKIPPED_FILE_TYPES)


def _uuid_of(value, version: CdmVersion) -> Optional[str]:
    if isinstance(value, dict):
        return value.get(version.record_key("UUID"))
    return None


def _string_of(value) -> Optional[str]:
    if isinstance(value, dict):
        return value.get("string")
    return value if isinstance(value, str) else None


def _read_entity(datum: Dict, version: CdmVersion, state: _ParseState) -> None:
    subject = datum.get(version.record_key("Subject"))
    if subject is not None and subject.get("type") in NODE_TYPE_BY_CDM:
        state.types[subject["uuid"]] = NODE_TYPE_BY_CDM[subject["type"]]
    file_object = datum.get(version.record_key("FileObject"))
    if file_object is not None and file_object.get("type") in NODE_TYPE_BY_CDM:
        state.types[file_object["uuid"]] = NODE_TYPE_BY_CDM[file_object["type"]]
    netflow = datum.get(version.record_key("NetFlowObject"))
    if netflow is not None and "uuid" in netflow:
        state.types[netflow["uuid"]] = NodeType.NETFLOW
        port = netflow.get("remotePort")
        state.netflows[netflow["uuid"]] = _NetflowInfo(
            netflow.get("remoteAddress"), None if port is None else str(port))


def _read_event(datum: Dict, version: CdmVersion, state: _ParseState) -> None:
    record = datum.get(version.record_key("Event"))
    if record is None:
        return
    actor = _uuid_of(record.get("subject"), version)
    obj = _uuid_of(record.get("predicateObject"), version)
    action = EventType.parse(record.get("type", ""))
    if actor is None or obj is None or action is None:
        state.skipped_events += 1
        return
    props = (record.get("properties") or {}).get("map") or {}
    state.events.append(_RawEvent(
        actor, obj, action, int(record.get("timestampNanos", 0)), props.get("exec", ""),
        _string_of(record.get("predicateObjectPath")), props.get("cmdLine")))


def _stitch(state: _ParseState) -> ProvenanceGraph:
    exec_by_actor: Dict[str, str] = {}
    for raw in state.events:
        if raw.exec_name:
            exec_by_actor.setdefault(raw.actor_id, raw.exec_name)
    graph = ProvenanceGraph()
    for raw in state.events:
        actor_type, object_type = state.types.get(raw.actor_id), state.types.get(raw.object_id)
        if actor_type is not NodeType.PROCESS or object_type is None:
            state.skipped_events += 1
            continue
        props = _object_properties(raw, object_type, state, exec_by_actor)
        graph.add_node(graph.nodes.get(raw.actor_id) or ProvenanceNode(
            raw.actor_id, NodeType.PROCESS, exec_by_actor.get(raw.actor_id, "")))
        graph.add_node(graph.nodes.get(raw.object_id) or ProvenanceNode(
            raw.object_id, object_type, props.display_name()))
        graph.add_event(ProvenanceEvent(raw.actor_id, raw.object_id, raw.action, raw.timestamp_ns,
                                        raw.exec_name, props, raw.cmdline))
    return graph


def _object_properties(raw: _RawEvent, object_type: NodeType, state: _ParseState,
                       exec_by_actor: Dict[str, str]) -> ObjectProperties:
    if object_type is NodeType.NETFLOW:
        info = state.netflows.get(raw.object_id, _NetflowInfo(None, None))
        return ObjectProperties(remote_address=info.remote_address, remote_port=info.remote_port)
    if object_type is NodeType.PROCESS and not raw.path:
        return ObjectProperties(path=exec_by_actor.get(raw.object_id))
    return ObjectProperties(path=raw.path)


def parse_cdm_lines(lines: Iterable[str], version: CdmVersion = CdmVersion.E3) -> ProvenanceGraph:
    """Parse CDM JSON lines into a graph, keeping the input's event order."""
    state = _ParseState()
    for line in lines:
        if not _is_relevant(line, version):
            continue
        datum = json.loads(line).get("datum", {})
        _read_entity(datum, version, state)
        _read_event(datum, version, state)
    return _stitch(state)


def load_cdm_file(path: Path, version: CdmVersion = CdmVersion.E3) -> ProvenanceGraph:
    """Parse one CDM JSON-lines file."""
    with open(path, "r", encoding="utf-8") as handle:
        return parse_cdm_lines(handle, version)


def _wrap(version: CdmVersion, record: str, body: Dict) -> str:
    return json.dumps({"datum": {version.record_key(record): body}}, sort_keys=True)


def _entity_lines(graph: ProvenanceGraph, version: CdmVersion) -> Iterator[str]:
    flow_props: Dict[str, ObjectProperties] = {}
    for event in graph.events:
        flow_props.setdefault(event.object_id, event.properties)
    for node in graph.nodes.values():
        if node.node_type is NodeType.PROCESS:
            yield _wrap(version, "Subject", {"uuid": node.uuid, "type": node.node_type.value})
        elif node.node_type is NodeType.FILE:
            yield _wrap(version, "FileObject", {"uuid": node.uuid, "type": node.node_type.value})
        else:
            props = flow_props.get(node.uuid, ObjectProperties())
            port = int(props.remote_port) if props.remote_port else None
            yield _wrap(version, "NetFlowObject", {
                "uuid": node.uuid, "remoteAddress": props.remote_address, "remotePort": port})


def _event_line(event: ProvenanceEvent, version: CdmVersion) -> str:
    props_map = {"exec": event.exec_name}
    if event.cmdline is not None:
        props_map["cmdLine"] = event.cmdline
    body = {
        "type": event.action.value,
        "timestampNanos": event.timestamp_ns,
        "subject": {version.record_key("UUID"): event.actor_id},
        "predicateObject": {version.record_key("UUID"): event.object_id},
        "properties": {"map": props_map},
    }
    if event.properties.path is not None:
        body["predicateObjectPath"] = {"string": event.properties.path}
    return _wrap(version, "Event", body)


def dump_cdm_lines(graph: ProvenanceGraph, version: CdmVersion = CdmVersion.E3) -> List[str]:
    """Serialise ``graph`` as CDM JSON lines that :func:`parse_cdm_lines` reads back.

    Used to push the synthetic benchmark through the same loader as real data.
    """
    lines = list(_entity_lines(graph, version))
    lines.extend(_event_line(event, version) for event in graph.events)
    return lines
