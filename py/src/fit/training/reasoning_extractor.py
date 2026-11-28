"""Extract reasoning→action chains from USP sessions."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from .tracer import TraceRecord
from .usp_spec import UspSession

_REASONING_RE = re.compile(
    r"let me|I'll|I will|because|since|the reason|first I need"
    r"|looking at this|looking at the",
    re.IGNORECASE,
)

_ERROR_RE = re.compile(
    r"error|ENOENT|not found|failed|permission denied|traceback"
    r"|Exception|Exit code [1-9]|command not found",
    re.IGNORECASE,
)


@dataclass
class ReasoningChain:
    """A detected reasoning-text → tool-action sequence."""

    reasoning_text: str
    action_tool: str
    action_input: str
    action_succeeded: bool
    context: str


def _is_error(output: str) -> bool:
    if not output or len(output) < 5:
        return False
    return bool(_ERROR_RE.search(output))


def _has_reasoning(text: str) -> bool:
    return bool(_REASONING_RE.search(text))


def extract_reasoning_chains(session: UspSession) -> list[ReasoningChain]:
    """Find assistant turns with reasoning text followed by tool calls."""
    chains: list[ReasoningChain] = []
    turns = session.turns

    for i, turn in enumerate(turns):
        if turn.role != "assistant":
            continue

        text = turn.content.strip()
        if not text or not _has_reasoning(text):
            continue

        # Case 1: same turn has both text and tool_calls
        if turn.tool_calls:
            tc = turn.tool_calls[0]
            ctx = _find_context(turns, i)
            chains.append(ReasoningChain(
                reasoning_text=text,
                action_tool=tc.name,
                action_input=str(tc.input)[:500],
                action_succeeded=not _is_error(str(tc.output)),
                context=ctx,
            ))
            continue

        # Case 2: next turn(s) have tool_calls
        for j in range(i + 1, min(i + 3, len(turns))):
            nxt = turns[j]
            if nxt.role == "user":
                break
            if nxt.tool_calls:
                tc = nxt.tool_calls[0]
                ctx = _find_context(turns, i)
                chains.append(ReasoningChain(
                    reasoning_text=text,
                    action_tool=tc.name,
                    action_input=str(tc.input)[:500],
                    action_succeeded=not _is_error(str(tc.output)),
                    context=ctx,
                ))
                break

    return chains


def _find_context(turns: list, idx: int) -> str:
    """Walk backwards to find the nearest user turn content."""
    for k in range(idx - 1, max(idx - 5, -1), -1):
        if turns[k].role == "user" and turns[k].content.strip():
            return turns[k].content[:500]
    return ""


def to_trace_record(chain: ReasoningChain) -> TraceRecord:
    """Convert a ReasoningChain to a TraceRecord."""
    return TraceRecord(
        id=str(uuid.uuid4()),
        session_id="reasoning",
        timestamp=datetime.now(UTC).isoformat(),
        prompt=chain.context[:500],
        context={"reasoning": True},
        advice_text=chain.reasoning_text,
        advice_domain="reasoning",
        advice_confidence=0.7,
        frontier_output=f"{chain.action_tool}({chain.action_input[:100]})",
        frontier_model="session",
        reward_score=0.85 if chain.action_succeeded else 0.3,
        reward_breakdown={"reasoning": 1.0 if chain.action_succeeded else 0.3},
        metadata={
            "action_tool": chain.action_tool,
            "action_succeeded": chain.action_succeeded,
        },
    )
