"""Joint explanation reports: the events behind a detection and the training data behind those events.

An event explanation tells an analyst what the detector reacted to, and a
training-data attribution tells which part of the training window shaped the
score. Shown separately, they leave open how the two are connected. A
:class:`JointReport` connects them: for every evidence event it names the
*precedents*, training units in which the event's rarest token also occurs,
and it ranks training units by their effect on the evidence and not on the
whole process (:func:`evidence_attribution`).

A unit with a positive effect *masks* the evidence: without it the same
events would be more surprising. If such a unit is itself attack activity,
it is a candidate for removal; if it is benign, it is the reason the
detector's alarm is weaker than it could be.

The evidence covers both components of the combination, but precedents and
the evidence attribution describe token rarity only, where they are exact.

Not responsible for: deciding whether the process or a training unit is
malicious.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from xpids.attribution.token_ledger import TokenLedger
from xpids.explain.combined import EventEvidence
from xpids.graph import NodeType, ProvenanceEvent, ProvenanceGraph


@dataclass(frozen=True)
class EvidenceLine:
    """One evidence event: what happened, its effect on the surprisal, and where training has seen it."""

    description: str
    effect: float
    by_component: Dict[str, float]
    rarest_token: str
    training_count: int
    precedents: Tuple[str, ...]


@dataclass(frozen=True)
class MaskingUnit:
    """A training unit and how much more surprising the evidence would be without it."""

    unit_id: str
    programs: Tuple[str, ...]
    effect: float
    shared_tokens: Tuple[str, ...]


@dataclass(frozen=True)
class JointReport:
    """The explanation of one process's score; see the module docstring."""

    process: str
    program: str
    surprisal: float
    threshold: float
    evidence: Tuple[EvidenceLine, ...]
    masking: Tuple[MaskingUnit, ...]

    @property
    def flagged(self) -> bool:
        """Whether the surprisal exceeds the decision threshold."""
        return self.surprisal > self.threshold

    def to_dict(self) -> Dict:
        """Plain-dict form for JSON output."""
        return {**asdict(self), "flagged": self.flagged}

    def to_markdown(self) -> str:
        """The report as Markdown, one table per half."""
        verdict = "flagged" if self.flagged else "not flagged"
        lines = [
            f"# Process `{self.process}` ({self.program})",
            "",
            f"Surprisal {self.surprisal:.2f}, threshold {self.threshold:.2f}: {verdict}.",
            "",
            "## Evidence",
            "",
            "| Event | Effect | Rarest token | Training processes with it | In training units |",
            "|---|---|---|---|---|",
        ]
        for line in self.evidence:
            units = ", ".join(f"`{u}`" for u in line.precedents) or "none"
            lines.append(
                f"| {_cell(line.description)} | {line.effect:.2f} | `{_cell(line.rarest_token)}` "
                f"| {line.training_count} | {units} |"
            )
        lines += ["", "## Training units that make the evidence look normal", ""]
        if not self.masking:
            return "\n".join([*lines, "None.", ""])
        lines += ["| Unit | Programs | Effect | Shared tokens |", "|---|---|---|---|"]
        for unit in self.masking:
            tokens = ", ".join(f"`{_cell(t)}`" for t in unit.shared_tokens)
            lines.append(f"| `{unit.unit_id}` | {', '.join(unit.programs)} | {unit.effect:.3f} | {tokens} |")
        return "\n".join([*lines, ""])


class ReportBuilder:
    """Builds reports on processes of ``test`` from a ledger of the training window ``train``."""

    def __init__(
        self, train: ProvenanceGraph, test: ProvenanceGraph, ledger: TokenLedger, threshold: float
    ) -> None:
        self.test = test
        self.ledger = ledger
        self.threshold = threshold
        programs = train.processes_by_exec()
        self._programs = {
            u.unit_id: tuple(sorted(name for name, members in programs.items() if u.overlaps(set(members))))
            for u in ledger.units
        }

    def build(
        self, evidence: EventEvidence, events: int = 3, units: int = 3, tokens: int = 3, minimum_effect: float = 0.01
    ) -> JointReport:
        """Report with up to ``events`` evidence events, ``units`` masking units and ``tokens`` shared tokens each.

        Every unit that holds no evidence token still has a tiny effect,
        because its removal changes the number of training processes; units
        below ``minimum_effect`` are not listed.
        """
        columns = evidence.top(events, own_only=True)
        chosen = [self.test.events[evidence.events[c]] for c in columns]
        program = next(
            (e.exec_name for e in self.test.events if e.actor_id == evidence.target),
            self.test.nodes[evidence.target].name,
        )
        return JointReport(
            process=evidence.target,
            program=program,
            surprisal=evidence.surprisal,
            threshold=self.threshold,
            evidence=tuple(self._line(evidence, c, e) for c, e in zip(columns, chosen)),
            masking=tuple(self._masking(chosen, units, tokens, minimum_effect)),
        )

    def _line(self, evidence: EventEvidence, column: int, event: ProvenanceEvent) -> EvidenceLine:
        process = NodeType.PROCESS.class_index
        detector = self.ledger.detector
        rarest = max(event.tokens(), key=lambda t: detector.surprisal(t, process))
        return EvidenceLine(
            describe(event),
            float(evidence.effects[column]),
            {name: float(values[column]) for name, values in evidence.by_component.items()},
            rarest,
            detector.document_frequency[process][rarest],
            tuple(self.ledger.holders(rarest, process)),
        )

    def _masking(
        self, events: Sequence[ProvenanceEvent], units: int, tokens: int, minimum_effect: float
    ) -> List[MaskingUnit]:
        effects = evidence_attribution(self.ledger, events)
        ranked = sorted(effects, key=lambda u: -effects[u])[:units]
        distinct = sorted({t for e in events for t in e.tokens()})
        if not distinct:
            return []
        deltas = self.ledger.token_deltas(distinct, NodeType.PROCESS.class_index)
        rows = {u.unit_id: row for row, u in enumerate(self.ledger.units)}
        found = []
        for unit_id in (u for u in ranked if effects[u] >= minimum_effect):
            order = np.argsort(-deltas[rows[unit_id]], kind="stable")[:tokens]
            shared = tuple(distinct[i] for i in order if deltas[rows[unit_id], i] > 0)
            found.append(MaskingUnit(unit_id, self._programs[unit_id], effects[unit_id], shared))
        return found


def evidence_attribution(ledger: TokenLedger, events: Sequence[ProvenanceEvent]) -> Dict[str, float]:
    """Each unit's effect on the rarity score of a process that had performed only ``events``.

    On the synthetic benchmark this finds the training units with the same
    attack less well than :meth:`TokenLedger.attribution` of the whole
    process (``research/results/2027-01-01-joint-reports``).
    """
    tokens = {t for event in events for t in event.tokens()}
    deltas = ledger.document_deltas(tokens, NodeType.PROCESS.class_index)
    return {u.unit_id: float(d) for u, d in zip(ledger.units, deltas)}


def describe(event: ProvenanceEvent) -> str:
    """An event in words, for example ``sh WRITE /etc/shadow``."""
    action = event.action.value.removeprefix("EVENT_")
    return f"{event.exec_name} {action} {event.properties.display_name()}".rstrip()


def _cell(text: str) -> str:
    """``text`` with the Markdown table separator escaped."""
    return text.replace("|", "\\|")
