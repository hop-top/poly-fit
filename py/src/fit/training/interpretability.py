"""Trace-based iteration interpretability for the auto-optimization loop."""
from __future__ import annotations

from dataclasses import dataclass

from .auto_loop import IterationResult
from .library_advisor import AdviceEntry, LibraryAdvisor


@dataclass(frozen=True)
class IterationDiff:
    """Delta between two optimization iterations."""

    gained_hits: list[str]
    lost_hits: list[str]
    new_entries: list[str]
    removed_entries: list[str]
    quality_changes: dict[str, float]


def explain_iteration(
    prev: IterationResult,
    curr: IterationResult,
    prev_library: list[AdviceEntry],
    curr_library: list[AdviceEntry],
    queries: list[str],
) -> IterationDiff:
    """Diff two iterations: which queries flipped, which entries changed."""
    prev_lib = LibraryAdvisor(prev_library)
    curr_lib = LibraryAdvisor(curr_library)

    gained: list[str] = []
    lost: list[str] = []
    for q in queries:
        ctx = {"prompt": q}
        prev_hit = prev_lib.generate_advice(ctx).confidence > 0
        curr_hit = curr_lib.generate_advice(ctx).confidence > 0
        if curr_hit and not prev_hit:
            gained.append(q)
        elif prev_hit and not curr_hit:
            lost.append(q)

    prev_intents = {e.intent for e in prev_library}
    curr_intents = {e.intent for e in curr_library}
    new_entries = sorted(curr_intents - prev_intents)
    removed_entries = sorted(prev_intents - curr_intents)

    prev_scores = {e.intent: e.score for e in prev_library}
    curr_scores = {e.intent: e.score for e in curr_library}
    quality_changes: dict[str, float] = {}
    for intent in prev_intents & curr_intents:
        delta = curr_scores[intent] - prev_scores[intent]
        if abs(delta) > 1e-9:
            quality_changes[intent] = delta

    return IterationDiff(
        gained_hits=gained,
        lost_hits=lost,
        new_entries=new_entries,
        removed_entries=removed_entries,
        quality_changes=quality_changes,
    )


def format_explanation(diff: IterationDiff) -> str:
    """Human-readable summary of what changed and why."""
    lines: list[str] = []

    if diff.gained_hits:
        lines.append(
            f"Started hitting: {', '.join(diff.gained_hits)}"
        )
    if diff.lost_hits:
        lines.append(
            f"Stopped hitting: {', '.join(diff.lost_hits)}"
        )
    if diff.new_entries:
        lines.append(
            f"Added entries: {', '.join(diff.new_entries)}"
        )
    if diff.removed_entries:
        lines.append(
            f"Removed entries: {', '.join(diff.removed_entries)}"
        )
    if diff.quality_changes:
        for intent, delta in sorted(diff.quality_changes.items()):
            direction = "improved" if delta > 0 else "degraded"
            lines.append(
                f"  {intent}: {direction} by {abs(delta):.3f}"
            )

    if not lines:
        return "No changes between iterations."

    return "\n".join(lines)
