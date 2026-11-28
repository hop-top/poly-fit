"""Ingests Microsoft CodeReviewer dataset into fit TraceRecords."""
from __future__ import annotations

from ..tracer import TraceRecord


def load_dataset(name: str, **kwargs):
    from datasets import load_dataset as _load_dataset  # type: ignore[import-untyped]

    return _load_dataset(name, **kwargs)


class CodeReviewerAdapter:
    """Ingests Microsoft CodeReviewer dataset.

    Source: github.com/microsoft/CodeBERT/tree/master/CodeReviewer
    HuggingFace: microsoft/CodeReviewer

    Mapping:
        diff   -> TraceRecord.prompt
        msg    -> TraceRecord.advice_text
        label  -> TraceRecord.reward_score (1 => 1.0, 0 => 0.5)
    """

    HF_DATASET = "microsoft/CodeReviewer"

    def load(
        self,
        cache_dir: str = "~/.cache/fit/datasets",
        split: str = "train",
    ) -> list[TraceRecord]:
        """Download/cache and parse CodeReviewer into TraceRecords."""
        ds_dict = load_dataset(
            self.HF_DATASET,
            cache_dir=cache_dir,
        )
        ds = ds_dict[split]

        records: list[TraceRecord] = []
        for idx, row in enumerate(ds):
            label = row.get("label", 0) if isinstance(row, dict) else 0
            records.append(
                TraceRecord(
                    id=f"code-reviewer-{idx}",
                    session_id=f"code-reviewer-{idx}",
                    timestamp="",
                    prompt=row["diff"],
                    context={},
                    advice_text=row["msg"],
                    advice_domain="code-review",
                    advice_confidence=1.0,
                    frontier_output="",
                    frontier_model="",
                    reward_score=1.0 if label == 1 else 0.5,
                    reward_breakdown={},
                )
            )
        return records
