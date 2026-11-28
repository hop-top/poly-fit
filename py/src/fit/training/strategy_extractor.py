"""Extract strategy switch patterns from session conversations."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from .tracer import TraceRecord
from .usp_spec import UspSession

_PIVOT_RE = re.compile(
    r"\b("
    r"instead|actually|different approach|that didn'?t work|"
    r"not working|let me try|another way"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class StrategyPattern:
    """A detected strategy pivot in an assistant turn."""

    abandoned_approach: str
    pivot_reason: str
    new_approach: str
    context: str


def extract_strategy_switches(
    session: UspSession,
) -> list[StrategyPattern]:
    """Scan assistant turns for pivot keywords and extract patterns."""
    patterns: list[StrategyPattern] = []
    turns = session.turns

    for i, turn in enumerate(turns):
        if turn.role != "assistant" or not turn.content.strip():
            continue

        match = _PIVOT_RE.search(turn.content)
        if not match:
            continue

        keyword = match.group(0)
        text = turn.content
        pos = match.start()

        abandoned = text[:pos].strip()
        new_approach = text[match.end():].strip()

        # Find preceding user turn for context
        ctx = ""
        for k in range(i - 1, max(i - 5, -1), -1):
            if turns[k].role == "user" and turns[k].content.strip():
                ctx = turns[k].content[:500]
                break

        patterns.append(StrategyPattern(
            abandoned_approach=abandoned[:500],
            pivot_reason=keyword,
            new_approach=new_approach[:500],
            context=ctx,
        ))

    return patterns


class StrategyLabeler:
    """Converts strategy patterns to TraceRecords."""

    def label(self, pattern: StrategyPattern) -> StrategyPattern:
        return pattern

    def to_trace_record(self, pattern: StrategyPattern) -> TraceRecord:
        advice = (
            f"Instead of: {pattern.abandoned_approach[:200]}. "
            f"Use: {pattern.new_approach[:200]}"
        )
        return TraceRecord(
            id=str(uuid.uuid4()),
            session_id="strategy",
            timestamp=datetime.now(UTC).isoformat(),
            prompt=pattern.context[:500],
            context={"strategy_switch": True},
            advice_text=advice,
            advice_domain="strategy",
            advice_confidence=0.8,
            frontier_output=pattern.new_approach[:200],
            frontier_model="session",
            reward_score=0.90,
            reward_breakdown={"strategy": 1.0},
            metadata={
                "abandoned_approach": pattern.abandoned_approach,
                "new_approach": pattern.new_approach,
                "pivot_reason": pattern.pivot_reason,
            },
        )
