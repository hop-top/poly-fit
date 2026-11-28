"""Ingests NJU-LINK/CodeTraceBench (4.3K agent trajectories) into TraceRecords."""
from __future__ import annotations

import hashlib
from typing import Any

from fit.training.tracer import TraceRecord

_DATASET_ID = "NJU-LINK/CodeTraceBench"
# Pinned dataset commit: loads exactly this revision, never a moving head.
_DATASET_REVISION = "aa213b84ffb6690fc37ca15766d6ca174ec36d4d"

_EXPECTED_STAGES = ("search", "read", "edit")

_STAGE_ADVICE: dict[str, str] = {
    "search": (
        "Broaden search strategy — use multiple queries and inspect"
        " results before narrowing down."
    ),
    "read": (
        "Always read relevant files before editing — skipping the read"
        " phase leads to blind edits."
    ),
    "edit": (
        "Verify edits against the original problem — failed edits often"
        " stem from incomplete understanding."
    ),
}

_PASS_ADVICE = (
    "Agent followed a complete search-read-edit workflow and"
    " resolved the issue successfully."
)


def _load_hf_dataset(cache_dir: str) -> Any:
    """Lazy-import datasets and load CodeTraceBench."""
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "pip install datasets — required for CodeTraceBench ingestion"
        ) from exc

    return load_dataset(
        _DATASET_ID, split="test", cache_dir=cache_dir, revision=_DATASET_REVISION
    )


def _derive_advice(stages: list[dict[str, Any]], resolved: bool) -> str:
    """Derive steering advice from trajectory stage outcomes."""
    if resolved:
        return _PASS_ADVICE

    stage_names = {s.get("action") for s in stages}

    # Skipped stage detection: if read is missing but edit exists
    if "read" not in stage_names and "edit" in stage_names:
        return _STAGE_ADVICE["read"]

    # First failed stage
    for stage in stages:
        action = stage.get("action", "")
        if not stage.get("success", True) and action in _STAGE_ADVICE:
            return _STAGE_ADVICE[action]

    # Fallback: unresolved with no clear failure point
    return _STAGE_ADVICE["edit"]


def _row_to_record(row: dict[str, Any], idx: int) -> TraceRecord:
    """Convert a single HF dataset row to a TraceRecord."""
    instance_id = row.get("instance_id", f"row-{idx}")
    problem = row.get("problem_statement", "")
    stages = row.get("trajectory", [])
    if not isinstance(stages, list):
        stages = []
    resolved = bool(row.get("resolved", False))

    advice = _derive_advice(stages, resolved)
    reward = 1.0 if resolved else 0.0

    record_id = hashlib.sha256(
        f"{_DATASET_ID}:{instance_id}".encode()
    ).hexdigest()[:16]

    stage_labels = [
        {"action": s.get("action"), "success": s.get("success")}
        for s in stages
    ]

    return TraceRecord(
        id=record_id,
        session_id=instance_id,
        timestamp="",
        prompt=problem,
        context={"source": _DATASET_ID, "instance_id": instance_id},
        advice_text=advice,
        advice_domain="agent-trajectory",
        advice_confidence=0.8 if resolved else 0.6,
        frontier_output="",
        frontier_model="",
        reward_score=reward,
        reward_breakdown={"resolved": reward},
        metadata={"stages": stage_labels, "resolved": resolved},
    )


class CodeTraceBenchAdapter:
    """Ingests NJU-LINK/CodeTraceBench dataset."""

    def load(
        self, cache_dir: str = "~/.cache/fit/datasets"
    ) -> list[TraceRecord]:
        """Load and parse CodeTraceBench data."""
        ds = _load_hf_dataset(cache_dir=cache_dir)
        return [_row_to_record(row, idx) for idx, row in enumerate(ds)]
