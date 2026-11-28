"""Extract user feedback signals from session conversations."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from .tracer import TraceRecord
from .usp_spec import UspSession

_POSITIVE_RE = re.compile(
    r"\b(yes|perfect|exactly|great|good|correct|that'?s right)\b",
    re.IGNORECASE,
)

_NEGATIVE_RE = re.compile(
    r"\b(no|not that|don'?t|stop|wrong|wait|undo)\b",
    re.IGNORECASE,
)

_MAX_FEEDBACK_WORDS = 30


@dataclass
class FeedbackSignal:
    """A detected user feedback signal."""

    user_text: str
    polarity: str  # "positive" | "negative"
    agent_action_before: str
    agent_action_after: str


def extract_feedback_signals(
    session: UspSession,
) -> list[FeedbackSignal]:
    """Detect short user turns with sentiment and extract signals."""
    signals: list[FeedbackSignal] = []
    turns = session.turns

    for i, turn in enumerate(turns):
        if turn.role != "user" or not turn.content.strip():
            continue

        words = turn.content.split()
        if len(words) > _MAX_FEEDBACK_WORDS:
            continue

        text = turn.content

        # Detect polarity (negative checked first — "no" is more specific)
        polarity = None
        if _NEGATIVE_RE.search(text):
            polarity = "negative"
        elif _POSITIVE_RE.search(text):
            polarity = "positive"

        if polarity is None:
            continue

        # Preceding assistant turn = agent_action_before
        action_before = ""
        for k in range(i - 1, -1, -1):
            if turns[k].role == "assistant" and turns[k].content.strip():
                action_before = turns[k].content[:500]
                break

        if not action_before:
            continue

        # Following assistant turn = agent_action_after (for negatives)
        action_after = ""
        if polarity == "negative":
            for k in range(i + 1, len(turns)):
                if turns[k].role == "assistant" and turns[k].content.strip():
                    action_after = turns[k].content[:500]
                    break

        signals.append(FeedbackSignal(
            user_text=text,
            polarity=polarity,
            agent_action_before=action_before,
            agent_action_after=action_after,
        ))

    return signals


def to_trace_record(signal: FeedbackSignal) -> TraceRecord:
    """Convert a feedback signal to a TraceRecord."""
    if signal.polarity == "positive":
        score = 1.0
        advice = signal.agent_action_before
    else:
        score = 0.0
        advice = signal.agent_action_after

    return TraceRecord(
        id=str(uuid.uuid4()),
        session_id="feedback",
        timestamp=datetime.now(UTC).isoformat(),
        prompt=signal.user_text[:500],
        context={"feedback": True, "polarity": signal.polarity},
        advice_text=advice,
        advice_domain="feedback",
        advice_confidence=0.7,
        frontier_output=signal.agent_action_before[:200],
        frontier_model="session",
        reward_score=score,
        reward_breakdown={"feedback": 1.0 if score == 1.0 else 0.0},
        metadata={
            "user_text": signal.user_text,
            "polarity": signal.polarity,
        },
    )
