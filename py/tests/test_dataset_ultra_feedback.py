"""Tests for UltraFeedback coding subset adapter."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from fit.training.datasets.ultra_feedback import UltraFeedbackAdapter
from fit.training.tracer import TraceRecord


def _make_row(
    instruction: str,
    completions: list[dict],
) -> dict:
    """Build a single UltraFeedback dataset row."""
    return {
        "instruction": instruction,
        "completions": completions,
    }


def _completion(
    model: str = "gpt-4",
    response: str = "done",
    overall_score: float = 8.0,
    critique: str = "Clear and correct.",
) -> dict:
    return {
        "model": model,
        "response": response,
        "annotations": {
            "helpfulness": {
                "Rating": str(int(overall_score)),
                "Rationale": critique,
            },
            "instruction_following": {
                "Rating": str(int(overall_score)),
                "Rationale": critique,
            },
        },
        "overall_score": overall_score,
        "critique": critique,
    }


# -- fixtures --

CODING_ROW = _make_row(
    "Implement a binary search function in Python",
    [
        _completion("gpt-4", "def bs()...", 9.0, "Efficient implementation"),
        _completion("llama", "def search()...", 5.0, "Missing edge cases"),
    ],
)

NON_CODING_ROW = _make_row(
    "What is the capital of France?",
    [_completion("gpt-4", "Paris", 8.0, "Correct answer")],
)

CODING_ROW_DEBUG = _make_row(
    "Debug this segfault in my C program",
    [_completion("gpt-4", "Check null ptr", 7.0, "Good debugging advice")],
)


def _mock_dataset(rows: list[dict]) -> MagicMock:
    """Return a mock HF dataset object."""
    ds = MagicMock()
    ds.__iter__ = lambda self: iter(rows)
    ds.__len__ = lambda self: len(rows)
    return ds


class TestUltraFeedbackAdapter:
    def test_returns_trace_records(self) -> None:
        rows = [CODING_ROW]
        with patch(
            "fit.training.datasets.ultra_feedback._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            adapter = UltraFeedbackAdapter()
            records = adapter.load()
        assert len(records) == 1
        assert isinstance(records[0], TraceRecord)

    def test_filters_coding_only(self) -> None:
        rows = [CODING_ROW, NON_CODING_ROW, CODING_ROW_DEBUG]
        with patch(
            "fit.training.datasets.ultra_feedback._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = UltraFeedbackAdapter().load()
        assert len(records) == 2
        prompts = {r.prompt for r in records}
        assert "What is the capital of France?" not in prompts

    def test_uses_best_critique(self) -> None:
        rows = [CODING_ROW]
        with patch(
            "fit.training.datasets.ultra_feedback._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = UltraFeedbackAdapter().load()
        assert records[0].advice_text == "Efficient implementation"

    def test_reward_normalized_0_1(self) -> None:
        rows = [CODING_ROW, CODING_ROW_DEBUG]
        with patch(
            "fit.training.datasets.ultra_feedback._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = UltraFeedbackAdapter().load()
        for r in records:
            assert 0.0 <= r.reward_score <= 1.0

    def test_domain_is_critique(self) -> None:
        rows = [CODING_ROW]
        with patch(
            "fit.training.datasets.ultra_feedback._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = UltraFeedbackAdapter().load()
        assert records[0].advice_domain == "critique"

    def test_prompt_matches_instruction(self) -> None:
        rows = [CODING_ROW]
        with patch(
            "fit.training.datasets.ultra_feedback._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = UltraFeedbackAdapter().load()
        assert records[0].prompt == CODING_ROW["instruction"]

    def test_empty_completions_skipped(self) -> None:
        row = _make_row("Implement a sorting algorithm", [])
        with patch(
            "fit.training.datasets.ultra_feedback._load_hf_dataset",
            return_value=_mock_dataset([row]),
        ):
            records = UltraFeedbackAdapter().load()
        assert len(records) == 0

    def test_missing_score_skipped(self) -> None:
        row = _make_row(
            "Write a function to reverse a linked list",
            [
                {
                    "model": "gpt-4",
                    "response": "def rev()...",
                    "annotations": {},
                    "overall_score": None,
                    "critique": "Some critique",
                },
            ],
        )
        with patch(
            "fit.training.datasets.ultra_feedback._load_hf_dataset",
            return_value=_mock_dataset([row]),
        ):
            records = UltraFeedbackAdapter().load()
        assert len(records) == 0
