"""Heuristic reward functions derived from USP session data."""
from __future__ import annotations

import json
import re

from .reward_fn import RewardFn

_DIFF_PATTERN = re.compile(r"^[+-]{3}\s+[ab]/|\@\@\s+[-+]", re.MULTILINE)
_EDIT_PATTERN = re.compile(r'Edit\(|old_string|new_string|"old"|"new"', re.IGNORECASE)
_SYNTAX_ERR = re.compile(
    r"SyntaxError|IndentationError|unexpected indent|invalid syntax",
    re.IGNORECASE,
)
_RETRY_PATTERN = re.compile(
    r"try again|retry|let me try|one more attempt|didn't work|failed.{0,20}retry",
    re.IGNORECASE,
)
_REASK_PATTERN = re.compile(
    r"could you clarify|can you rephrase|not sure what you mean|"
    r"what do you mean|please clarify|could you explain",
    re.IGNORECASE,
)
_POSITIVE_SIGNAL = re.compile(
    r"thanks|thank you|glad|welcome|great|perfect|awesome|works|solved|fixed",
    re.IGNORECASE,
)
_ABANDON_SIGNAL = re.compile(
    r"stop here|give up|incomplete|abandon|can't figure|I'll skip|"
    r"not working|moving on",
    re.IGNORECASE,
)


class ToolSuccessReward(RewardFn):
    """Score from tool call pass/fail patterns in context."""

    def __call__(self, context: str, advice: str, output: str) -> float:
        try:
            ctx = json.loads(context)
        except (json.JSONDecodeError, TypeError):
            return 0.5

        results = ctx.get("tool_results")
        if not results or not isinstance(results, list):
            return 0.5

        total = len(results)
        ok_count = sum(1 for r in results if r.get("ok"))
        ratio = ok_count / total
        # all ok => 0.9, proportional otherwise
        return 0.1 + ratio * 0.8


class EditQualityReward(RewardFn):
    """Score from code edit patterns in output."""

    def __call__(self, context: str, advice: str, output: str) -> float:
        if not output:
            return 0.3

        score = 0.5
        if _DIFF_PATTERN.search(output):
            score += 0.25
        if _EDIT_PATTERN.search(output):
            score += 0.15
        if _SYNTAX_ERR.search(output):
            score -= 0.3
        return max(0.0, min(1.0, score))


class ConversationFlowReward(RewardFn):
    """Score from turn coherence — retries and re-asks penalized."""

    def __call__(self, context: str, advice: str, output: str) -> float:
        if not output:
            return 0.3

        score = 0.8
        retries = len(_RETRY_PATTERN.findall(output))
        reasks = len(_REASK_PATTERN.findall(output))
        score -= retries * 0.15
        score -= reasks * 0.15
        return max(0.1, min(1.0, score))


class SessionOutcomeReward(RewardFn):
    """Score from session end state signals."""

    def __call__(self, context: str, advice: str, output: str) -> float:
        if not output:
            return 0.3

        score = 0.5
        positives = len(_POSITIVE_SIGNAL.findall(output))
        negatives = len(_ABANDON_SIGNAL.findall(output))
        score += min(positives * 0.1, 0.4)
        score -= min(negatives * 0.15, 0.4)
        return max(0.1, min(1.0, score))


class CompositeSessionReward(RewardFn):
    """Weighted combination of session reward functions."""

    def __init__(self, fns: list[tuple[RewardFn, float]]) -> None:
        if not fns:
            raise ValueError("CompositeSessionReward requires at least one (fn, weight)")
        total = sum(w for _, w in fns)
        if total <= 0:
            raise ValueError("Total weight must be positive")
        self._fns = fns
        self._total_weight = total

    def __call__(self, context: str, advice: str, output: str) -> float:
        weighted_sum = sum(fn(context, advice, output) * w for fn, w in self._fns)
        return weighted_sum / self._total_weight
