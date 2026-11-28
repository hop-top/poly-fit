"""Tests for Code-Feedback dataset ingestion adapter."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from fit.training.datasets.code_feedback import CodeFeedbackAdapter
from fit.training.tracer import TraceRecord

# -- fixtures: synthetic multi-turn conversations --

def _make_row(messages: list[dict], lang_tag: str = "Python") -> dict:
    """Build a synthetic HF dataset row."""
    return {"messages": messages, "lang_tag": lang_tag}


CONV_ERROR_THEN_FIX = _make_row([
    {"role": "user", "content": "Write a function to reverse a list.\n```python\ndef rev(lst):\n    return lst.revers()\n```"},
    {"role": "assistant", "content": "There's a typo — `revers()` should be `reverse()`. Also, `reverse()` is in-place and returns None.\n```python\ndef rev(lst):\n    return lst[::-1]\n```"},
    {"role": "user", "content": "execution result: [3, 2, 1]"},
])

CONV_ERROR_STILL_FAILS = _make_row([
    {"role": "user", "content": "Sort this dict by value.\n```python\nd = {1: 'b', 2: 'a'}\nsorted(d)\n```"},
    {"role": "assistant", "content": "Use `sorted(d.items(), key=lambda x: x[1])`.\n```python\nsorted(d.items(), key=lambda x: x[1])\n```"},
    {"role": "user", "content": "execution result: Error: name 'd' is not defined"},
])

CONV_MATH_ONLY = _make_row([
    {"role": "user", "content": "What is the integral of x^2?"},
    {"role": "assistant", "content": "The integral of x^2 is x^3/3 + C."},
], lang_tag="Math")

CONV_NO_CODE = _make_row([
    {"role": "user", "content": "Explain what recursion is."},
    {"role": "assistant", "content": "Recursion is when a function calls itself."},
])

CONV_MULTI_CORRECTION = _make_row([
    {"role": "user", "content": "Fix this:\n```python\nprint('hello)\n```"},
    {"role": "assistant", "content": "Missing closing quote.\n```python\nprint('hello')\n```"},
    {"role": "user", "content": "execution result: hello"},
    {"role": "user", "content": "Now make it uppercase.\n```python\nprint('hello'.uper())\n```"},
    {"role": "assistant", "content": "Typo: `uper()` → `upper()`.\n```python\nprint('hello'.upper())\n```"},
    {"role": "user", "content": "execution result: HELLO"},
])


def _mock_dataset(rows: list[dict]) -> MagicMock:
    """Return a mock that behaves like a HF Dataset split."""
    ds = MagicMock()
    ds.__iter__ = MagicMock(return_value=iter(rows))
    ds.__len__ = MagicMock(return_value=len(rows))
    return ds


def _mock_load(rows: list[dict]):
    """Patch datasets.load_dataset to return a mock DatasetDict."""
    dd = MagicMock()
    dd.__getitem__ = MagicMock(side_effect=lambda k: _mock_dataset(rows))
    # .keys() for split discovery
    dd.keys = MagicMock(return_value=["train"])
    return dd


class TestCodeFeedbackAdapter:
    """Unit tests for CodeFeedbackAdapter.load()."""

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_returns_list_of_trace_records(self, mock_load_fn):
        mock_load_fn.return_value = _mock_load([CONV_ERROR_THEN_FIX])
        adapter = CodeFeedbackAdapter()
        records = adapter.load()
        assert isinstance(records, list)
        assert len(records) > 0
        assert all(isinstance(r, TraceRecord) for r in records)

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_prompt_from_user_code_turn(self, mock_load_fn):
        mock_load_fn.return_value = _mock_load([CONV_ERROR_THEN_FIX])
        records = CodeFeedbackAdapter().load()
        assert "revers()" in records[0].prompt

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_advice_text_from_correction(self, mock_load_fn):
        mock_load_fn.return_value = _mock_load([CONV_ERROR_THEN_FIX])
        records = CodeFeedbackAdapter().load()
        assert "reverse()" in records[0].advice_text

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_reward_score_success(self, mock_load_fn):
        """Execution succeeds after correction → reward 0.9."""
        mock_load_fn.return_value = _mock_load([CONV_ERROR_THEN_FIX])
        records = CodeFeedbackAdapter().load()
        assert records[0].reward_score == 0.9

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_reward_score_failure(self, mock_load_fn):
        """Execution fails after correction → reward 0.3."""
        mock_load_fn.return_value = _mock_load([CONV_ERROR_STILL_FAILS])
        records = CodeFeedbackAdapter().load()
        assert records[0].reward_score == 0.3

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_domain_is_code_feedback(self, mock_load_fn):
        mock_load_fn.return_value = _mock_load([CONV_ERROR_THEN_FIX])
        records = CodeFeedbackAdapter().load()
        assert records[0].advice_domain == "code-feedback"

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_filters_non_coding_turns(self, mock_load_fn):
        """Pure math / non-code conversations are skipped."""
        mock_load_fn.return_value = _mock_load([CONV_MATH_ONLY, CONV_NO_CODE])
        records = CodeFeedbackAdapter().load()
        assert len(records) == 0

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_multi_correction_yields_multiple_records(self, mock_load_fn):
        """Multiple error→correction pairs in one conversation."""
        mock_load_fn.return_value = _mock_load([CONV_MULTI_CORRECTION])
        records = CodeFeedbackAdapter().load()
        assert len(records) == 2
        assert records[0].reward_score == 0.9
        assert records[1].reward_score == 0.9

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_each_record_has_unique_id(self, mock_load_fn):
        mock_load_fn.return_value = _mock_load([
            CONV_ERROR_THEN_FIX, CONV_ERROR_STILL_FAILS,
        ])
        records = CodeFeedbackAdapter().load()
        ids = [r.id for r in records]
        assert len(ids) == len(set(ids))

    @patch("fit.training.datasets.code_feedback._load_hf_dataset")
    def test_empty_dataset(self, mock_load_fn):
        mock_load_fn.return_value = _mock_load([])
        records = CodeFeedbackAdapter().load()
        assert records == []
