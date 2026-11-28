"""Extract plan→execution fidelity patterns from USP sessions."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from .tracer import TraceRecord
from .usp_spec import UspSession

# Numbered list: "1. do X", "2. do Y"
_NUMBERED_RE = re.compile(r"^\s*\d+\.\s+(.+)", re.MULTILINE)

# Step keyword: "Step 1: do X"
_STEP_RE = re.compile(r"(?i)step\s+\d+[:\s]+(.+)")

# Dash list after "let me:" style: "- do X"
_DASH_RE = re.compile(r"^\s*-\s+(.+)", re.MULTILINE)

# "first...then...finally" pattern
_SEQ_RE = re.compile(
    r"(?i)(?:first,?\s+)(.+?)(?:\.\s+then,?\s+)(.+?)"
    r"(?:\.\s+finally,?\s+)(.+?)(?:\.|$)",
)


@dataclass
class PlanExecution:
    """A detected plan announcement and its actual execution."""

    plan_text: str
    planned_steps: list[str]
    actual_steps: list[str]
    fidelity_score: float
    context: str


def _extract_steps(text: str) -> list[str]:
    """Extract planned steps from assistant text."""
    # Try numbered list first
    steps = _NUMBERED_RE.findall(text)
    if steps:
        return [s.strip() for s in steps]

    # Try step keyword
    steps = _STEP_RE.findall(text)
    if steps:
        return [s.strip() for s in steps]

    # Try first/then/finally
    m = _SEQ_RE.search(text)
    if m:
        return [g.strip() for g in m.groups()]

    # Try dash list
    steps = _DASH_RE.findall(text)
    if steps:
        return [s.strip() for s in steps]

    return []


def _is_plan(text: str) -> bool:
    return len(_extract_steps(text)) >= 2


def extract_plan_executions(session: UspSession) -> list[PlanExecution]:
    """Find plan announcements and measure execution fidelity."""
    plans: list[PlanExecution] = []
    turns = session.turns

    for i, turn in enumerate(turns):
        if turn.role != "assistant":
            continue

        text = turn.content.strip()
        if not text or not _is_plan(text):
            continue

        planned = _extract_steps(text)

        # Collect tool calls until next user turn
        actual: list[str] = []
        for j in range(i + 1, len(turns)):
            if turns[j].role == "user":
                break
            for tc in turns[j].tool_calls:
                actual.append(tc.name)

        fidelity = len(actual) / max(len(planned), 1)
        fidelity = min(fidelity, 1.0)

        ctx = _find_context(turns, i)
        plans.append(PlanExecution(
            plan_text=text,
            planned_steps=planned,
            actual_steps=actual,
            fidelity_score=round(fidelity, 2),
            context=ctx,
        ))

    return plans


def _find_context(turns: list, idx: int) -> str:
    for k in range(idx - 1, max(idx - 5, -1), -1):
        if turns[k].role == "user" and turns[k].content.strip():
            return turns[k].content[:500]
    return ""


def to_trace_record(plan: PlanExecution) -> TraceRecord:
    """Convert a PlanExecution to a TraceRecord."""
    return TraceRecord(
        id=str(uuid.uuid4()),
        session_id="planning",
        timestamp=datetime.now(UTC).isoformat(),
        prompt=plan.context[:500],
        context={"planning": True},
        advice_text=plan.plan_text,
        advice_domain="planning",
        advice_confidence=0.7,
        frontier_output=", ".join(plan.actual_steps[:10]),
        frontier_model="session",
        reward_score=plan.fidelity_score,
        reward_breakdown={"fidelity": plan.fidelity_score},
        metadata={
            "planned_steps": len(plan.planned_steps),
            "actual_steps": len(plan.actual_steps),
            "fidelity": plan.fidelity_score,
        },
    )
