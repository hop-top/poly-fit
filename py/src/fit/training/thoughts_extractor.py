"""Extract chain-of-thought patterns from Gemini session thoughts."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .tracer import TraceRecord
from .usp_spec import UspSession

_EXPLORATORY = frozenset({
    "investigating", "inspecting", "exploring", "considering",
    "contemplating", "evaluating", "looking",
})
_CONCLUSIVE = frozenset({
    "defining", "deciding", "implementing", "finalizing",
    "committing", "resolving", "selecting",
})
_ANALYTICAL = frozenset({
    "analyzing", "comparing", "measuring", "benchmarking",
    "profiling", "evaluating", "assessing",
})


@dataclass
class ThoughtChain:
    """A grouped chain of thoughts across consecutive turns."""

    subjects: list[str] = field(default_factory=list)
    descriptions: list[str] = field(default_factory=list)
    evolution: str = "exploratory"
    final_action: str = ""
    context: str = ""


def extract_thought_chains(session: UspSession) -> list[ThoughtChain]:
    """Find turns with thoughts and group consecutive ones into chains."""
    tbt: dict[int, list[dict[str, str]]] = session.metadata.get(
        "thoughts_by_turn", {},
    )
    if not tbt:
        return []

    sorted_indices = sorted(tbt.keys())
    chains: list[ThoughtChain] = []
    current_group: list[int] = []

    for idx in sorted_indices:
        if current_group and idx != current_group[-1] + 1:
            chains.append(
                _build_chain(current_group, tbt, session),
            )
            current_group = []
        current_group.append(idx)

    if current_group:
        chains.append(_build_chain(current_group, tbt, session))

    return chains


def _build_chain(
    indices: list[int],
    tbt: dict[int, list[dict[str, str]]],
    session: UspSession,
) -> ThoughtChain:
    subjects: list[str] = []
    descriptions: list[str] = []

    for idx in indices:
        for thought in tbt.get(idx, []):
            subjects.append(thought.get("subject", ""))
            descriptions.append(thought.get("description", ""))

    last_idx = indices[-1]
    final_action = ""
    if last_idx < len(session.turns):
        final_action = session.turns[last_idx].content

    context = ""
    for k in range(indices[0] - 1, -1, -1):
        if session.turns[k].role == "user":
            context = session.turns[k].content
            break

    evolution = _classify_evolution(subjects)

    return ThoughtChain(
        subjects=subjects,
        descriptions=descriptions,
        evolution=evolution,
        final_action=final_action,
        context=context,
    )


def _classify_evolution(subjects: list[str]) -> str:
    """Classify thought chain stage from subject keywords."""
    if not subjects:
        return "exploratory"

    last_subject = subjects[-1].lower()
    first_word = last_subject.split()[0] if last_subject.split() else ""

    if first_word in _CONCLUSIVE:
        return "conclusive"

    all_words = {
        w.lower()
        for s in subjects
        for w in s.split()
    }
    if all_words & _ANALYTICAL:
        return "analytical"

    return "exploratory"


def to_trace_record(chain: ThoughtChain) -> TraceRecord:
    """Convert a ThoughtChain to a TraceRecord."""
    return TraceRecord(
        id=str(uuid.uuid4()),
        session_id="gemini-thoughts",
        timestamp=datetime.now(UTC).isoformat(),
        prompt=chain.context[:500],
        context={"thought_chain": True},
        advice_text="\n".join(chain.descriptions),
        advice_domain="reasoning",
        advice_confidence=0.85,
        frontier_output=chain.final_action[:200],
        frontier_model="gemini",
        reward_score=0.85,
        reward_breakdown={"reasoning": 1.0},
        metadata={
            "source": "gemini-thoughts",
            "evolution": chain.evolution,
            "subjects": chain.subjects,
        },
    )
