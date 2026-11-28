"""Extract turns where the agent demonstrates deep domain expertise."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from .tracer import TraceRecord
from .usp_spec import UspSession

_CAUSAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE) for p in (
        r"\broot cause\b",
        r"\bbecause\b",
        r"\bthis happens because\b",
        r"\bunderlying\b",
        r"\bthe reason is\b",
        r"\bfundamentally\b",
        r"\barchitecture\b",
        r"\bdesign decision\b",
        r"\btrade-?off\b",
        r"\bthe issue is\b",
        r"\bthe problem is\b",
        r"\bspecifically\b",
        r"\bin particular\b",
        r"\bthe key insight\b",
    )
]

_MIN_WORDS = 50


@dataclass
class ExpertiseDemo:
    """A detected expertise demonstration from an assistant turn."""

    text: str
    domain_signals: list[str]
    depth_score: float
    context: str
    topic: str


def _find_signals(text: str) -> list[str]:
    """Return deduplicated causal/mechanistic keywords found in text."""
    seen: set[str] = set()
    signals: list[str] = []
    for pat in _CAUSAL_PATTERNS:
        m = pat.search(text)
        if m:
            kw = m.group(0).lower()
            if kw not in seen:
                seen.add(kw)
                signals.append(kw)
    return signals


def _score_depth(signal_count: int) -> float:
    if signal_count >= 4:
        return 0.9
    if signal_count >= 2:
        return 0.7
    return 0.5


def _extract_topic(context: str, text: str) -> str:
    """Derive a rough topic from the user context or assistant text."""
    source = context if context else text
    # Take first meaningful noun-phrase chunk (heuristic)
    words = source.split()[:10]
    return " ".join(words)


def extract_expertise_demos(
    session: UspSession,
) -> list[ExpertiseDemo]:
    """Find assistant turns with causal/mechanistic language."""
    demos: list[ExpertiseDemo] = []
    turns = session.turns

    for i, turn in enumerate(turns):
        if turn.role != "assistant" or not turn.content.strip():
            continue

        words = turn.content.split()
        if len(words) < _MIN_WORDS:
            continue

        signals = _find_signals(turn.content)
        if not signals:
            continue

        # Preceding user turn = context
        ctx = ""
        for k in range(i - 1, max(i - 5, -1), -1):
            if turns[k].role == "user" and turns[k].content.strip():
                ctx = turns[k].content[:500]
                break

        demos.append(ExpertiseDemo(
            text=turn.content,
            domain_signals=signals,
            depth_score=_score_depth(len(signals)),
            context=ctx,
            topic=_extract_topic(ctx, turn.content),
        ))

    return demos


def to_trace_record(demo: ExpertiseDemo) -> TraceRecord:
    """Convert an expertise demo to a TraceRecord."""
    return TraceRecord(
        id=str(uuid.uuid4()),
        session_id="expertise",
        timestamp=datetime.now(UTC).isoformat(),
        prompt=demo.context[:500],
        context={"expertise": True},
        advice_text=demo.text[:500],
        advice_domain="expertise",
        advice_confidence=demo.depth_score,
        frontier_output=demo.text[:200],
        frontier_model="session",
        reward_score=demo.depth_score,
        reward_breakdown={"expertise": demo.depth_score},
        metadata={
            "domain_signals": demo.domain_signals,
            "topic": demo.topic,
        },
    )
