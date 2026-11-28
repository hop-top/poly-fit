"""Ingest m-a-p/Code-Feedback (68K multi-turn conversations) into TraceRecords."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from fit.training.tracer import TraceRecord

_CODE_BLOCK_RE = re.compile(r"```[\w]*\n(.*?)```", re.DOTALL)
_EXEC_RESULT_RE = re.compile(r"execution result:\s*(.+)", re.DOTALL | re.IGNORECASE)
_ERROR_KEYWORDS = ("error", "traceback", "exception", "syntaxerror", "nameerror")

_DATASET_ID = "m-a-p/Code-Feedback"
# Pinned dataset commit: loads exactly this revision, never a moving head.
_DATASET_REVISION = "f411b16a97c910ac9acf8b0d0948e340aa77cc34"


def _load_hf_dataset(dataset_id: str, cache_dir: str | None = None) -> Any:
    """Lazy-import datasets and load. Separated for easy mocking."""
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "Install 'datasets' package: pip install datasets"
        ) from exc
    kwargs: dict[str, Any] = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if dataset_id == _DATASET_ID:
        kwargs["revision"] = _DATASET_REVISION
    return load_dataset(dataset_id, **kwargs)


def _has_code(text: str) -> bool:
    """Return True if text contains a code block or looks like code."""
    if _CODE_BLOCK_RE.search(text):
        return True
    code_markers = ("def ", "class ", "import ", "print(", "for ", "while ", "if ", "return ")
    return any(m in text for m in code_markers)


def _execution_succeeded(text: str) -> bool | None:
    """Parse execution result turn; None if not an execution result."""
    m = _EXEC_RESULT_RE.search(text)
    if not m:
        return None
    result = m.group(1).strip().lower()
    return not any(kw in result for kw in _ERROR_KEYWORDS)


def _is_coding_conversation(messages: list[dict]) -> bool:
    """Filter out pure math / general conversations."""
    return any(_has_code(msg.get("content", "")) for msg in messages)


def _make_id(conv_idx: int, pair_idx: int) -> str:
    """Deterministic ID from conversation + pair index."""
    raw = f"code-feedback:{conv_idx}:{pair_idx}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class CodeFeedbackAdapter:
    """Ingests m-a-p/Code-Feedback dataset."""

    def load(self, cache_dir: str = "~/.cache/fit/datasets") -> list[TraceRecord]:
        """Load and parse Code-Feedback into TraceRecords."""
        ds_dict = _load_hf_dataset(_DATASET_ID, cache_dir=cache_dir)
        records: list[TraceRecord] = []

        for split in ds_dict.keys():  # noqa: SIM118
            for conv_idx, row in enumerate(ds_dict[split]):
                messages = row.get("messages", [])
                if not _is_coding_conversation(messages):
                    continue
                records.extend(self._parse_conversation(conv_idx, messages))

        return records

    def _parse_conversation(
        self, conv_idx: int, messages: list[dict],
    ) -> list[TraceRecord]:
        """Extract error→correction pairs from a multi-turn conversation."""
        pairs: list[TraceRecord] = []
        pair_idx = 0
        i = 0

        while i < len(messages):
            msg = messages[i]
            role = msg.get("role", "")
            content = msg.get("content", "")

            # user turn with code followed by an assistant correction
            if (
                role == "user"
                and _has_code(content)
                and i + 1 < len(messages)
                and messages[i + 1].get("role") == "assistant"
            ):
                assistant_content = messages[i + 1].get("content", "")

                # determine reward from execution result (if present)
                reward = 0.9  # default: assume success
                if i + 2 < len(messages):
                    exec_result = _execution_succeeded(
                        messages[i + 2].get("content", ""),
                    )
                    if exec_result is not None:
                        reward = 0.9 if exec_result else 0.3

                pairs.append(TraceRecord(
                    id=_make_id(conv_idx, pair_idx),
                    session_id=f"code-feedback-{conv_idx}",
                    timestamp="",
                    prompt=content,
                    context={},
                    advice_text=assistant_content,
                    advice_domain="code-feedback",
                    advice_confidence=0.8,
                    frontier_output="",
                    frontier_model="",
                    reward_score=reward,
                    reward_breakdown={},
                    metadata={"source": _DATASET_ID, "conv_idx": conv_idx},
                ))
                pair_idx += 1
                # skip past assistant + optional exec result
                i += 2
                if i < len(messages) and _execution_succeeded(
                    messages[i].get("content", ""),
                ) is not None:
                    i += 1
                continue

            i += 1

        return pairs
