"""Ingest coding subset of openbmb/UltraFeedback into TraceRecords."""
from __future__ import annotations

import re
import uuid
from typing import Any

from fit.training.tracer import TraceRecord

_CODING_RE = re.compile(
    r"\b("
    r"code|function|implement|debug|fix|test|program|"
    r"algorithm|class|api"
    r")\b",
    re.IGNORECASE,
)

_MAX_SCORE = 10.0


# Pinned dataset commit: loads exactly this revision, never a moving head.
_DATASET_REVISION = "40b436560ca83a8dba36114c22ab3c66e43f6d5e"


def _load_hf_dataset(cache_dir: str) -> Any:
    """Lazy-import datasets and load UltraFeedback."""
    from datasets import load_dataset  # type: ignore[import-untyped]

    return load_dataset(
        "openbmb/UltraFeedback",
        split="train",
        cache_dir=cache_dir,
        revision=_DATASET_REVISION,
    )


def _is_coding(instruction: str) -> bool:
    return _CODING_RE.search(instruction) is not None


def _best_completion(completions: list[dict]) -> dict | None:
    """Return completion with highest overall_score, or None."""
    best: dict | None = None
    best_score: float = -1.0
    for c in completions:
        score = c.get("overall_score")
        if score is None:
            continue
        try:
            s = float(score)
        except (TypeError, ValueError):
            continue
        if s > best_score:
            best_score = s
            best = c
    return best


class UltraFeedbackAdapter:
    """Ingests coding subset of openbmb/UltraFeedback."""

    def load(
        self, cache_dir: str = "~/.cache/fit/datasets"
    ) -> list[TraceRecord]:
        """Load and parse UltraFeedback coding subset."""
        ds = _load_hf_dataset(cache_dir)
        records: list[TraceRecord] = []

        for row in ds:
            instruction = row.get("instruction", "")
            if not _is_coding(instruction):
                continue

            completions = row.get("completions", [])
            if not completions:
                continue

            best = _best_completion(completions)
            if best is None:
                continue

            score = float(best["overall_score"])
            normalized = max(0.0, min(1.0, score / _MAX_SCORE))

            records.append(
                TraceRecord(
                    id=str(uuid.uuid4()),
                    session_id="",
                    timestamp="",
                    prompt=instruction,
                    context={},
                    advice_text=best.get("critique", ""),
                    advice_domain="critique",
                    advice_confidence=normalized,
                    frontier_output=best.get("response", ""),
                    frontier_model=best.get("model", ""),
                    reward_score=normalized,
                    reward_breakdown={"overall": score},
                    metadata={"source": "openbmb/UltraFeedback"},
                )
            )

        return records
