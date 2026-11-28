"""Tests for CodeReviewer dataset ingestion adapter."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from fit.training.datasets.code_reviewer import CodeReviewerAdapter
from fit.training.tracer import TraceRecord

# -- fixtures --

SYNTHETIC_EXAMPLES = [
    {
        "diff": "- old_line\n+ new_line",
        "msg": "Consider renaming variable for clarity.",
        "label": 1,
    },
    {
        "diff": "@@ -10,3 +10,4 @@\n+ import os",
        "msg": "Unused import.",
        "label": 1,
    },
    {
        "diff": "- x = 1\n+ x = 2",
        "msg": "Magic number.",
        "label": 0,
    },
    {
        "diff": "- pass\n+ return None",
        "msg": "Explicit return unnecessary.",
        "label": 1,
    },
    {
        "diff": "+ # TODO: fix later",
        "msg": "Avoid TODO comments in production.",
        "label": 0,
    },
    {
        "diff": "- for i in range(len(lst)):\n+ for item in lst:",
        "msg": "Good pythonic iteration.",
        "label": 1,
    },
    {
        "diff": "@@ -1,5 +1,6 @@\n+ logging.debug('entry')",
        "msg": "Debug logging should be removed before merge.",
        "label": 1,
    },
    {
        "diff": "- assert x == 1\n+ assert x == 2",
        "msg": "Update test expectation without justification.",
        "label": 0,
    },
]


def _mock_dataset():
    """Build a mock HuggingFace Dataset from synthetic examples."""
    ds = MagicMock()
    ds.__len__ = lambda self: len(SYNTHETIC_EXAMPLES)
    ds.__iter__ = lambda self: iter(SYNTHETIC_EXAMPLES)
    ds.__getitem__ = lambda self, idx: SYNTHETIC_EXAMPLES[idx]
    return ds


def _mock_load_dataset(name, **kwargs):
    """Mock datasets.load_dataset returning train split."""
    ds_dict = MagicMock()
    ds_dict.__getitem__ = lambda self, key: _mock_dataset()
    ds_dict.__contains__ = lambda self, key: key == "train"
    return ds_dict


# -- protocol conformance --

class TestProtocolConformance:
    def test_implements_dataset_adapter(self):
        adapter = CodeReviewerAdapter()
        assert hasattr(adapter, "load")


# -- load returns correct types --

class TestCodeReviewerLoad:
    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_returns_list_of_trace_records(self, mock_ld):
        adapter = CodeReviewerAdapter()
        records = adapter.load()
        assert isinstance(records, list)
        assert len(records) == len(SYNTHETIC_EXAMPLES)
        for rec in records:
            assert isinstance(rec, TraceRecord)

    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_prompt_is_diff(self, mock_ld):
        records = CodeReviewerAdapter().load()
        for rec, ex in zip(records, SYNTHETIC_EXAMPLES):
            assert rec.prompt == ex["diff"]

    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_advice_text_is_msg(self, mock_ld):
        records = CodeReviewerAdapter().load()
        for rec, ex in zip(records, SYNTHETIC_EXAMPLES):
            assert rec.advice_text == ex["msg"]

    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_reward_score_from_label(self, mock_ld):
        records = CodeReviewerAdapter().load()
        for rec, ex in zip(records, SYNTHETIC_EXAMPLES):
            expected = 1.0 if ex["label"] == 1 else 0.5
            assert rec.reward_score == expected

    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_domain_is_code_review(self, mock_ld):
        records = CodeReviewerAdapter().load()
        for rec in records:
            assert rec.advice_domain == "code-review"

    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_session_id_format(self, mock_ld):
        records = CodeReviewerAdapter().load()
        for i, rec in enumerate(records):
            assert rec.session_id == f"code-reviewer-{i}"

    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_reward_score_in_range(self, mock_ld):
        records = CodeReviewerAdapter().load()
        for rec in records:
            assert 0.0 <= rec.reward_score <= 1.0

    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_compatible_with_dataset_builder(self, mock_ld):
        from fit.training.dataset import DatasetBuilder

        records = CodeReviewerAdapter().load()
        ds = DatasetBuilder(records).build()
        assert len(ds) == len(SYNTHETIC_EXAMPLES)

    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_custom_cache_dir(self, mock_ld):
        CodeReviewerAdapter().load(cache_dir="/tmp/test-cache")
        mock_ld.assert_called_once()
        _, kwargs = mock_ld.call_args
        assert kwargs.get("cache_dir") == "/tmp/test-cache"

    @patch(
        "fit.training.datasets.code_reviewer.load_dataset",
        side_effect=_mock_load_dataset,
    )
    def test_split_param(self, mock_ld):
        records = CodeReviewerAdapter().load(split="test")
        assert len(records) == len(SYNTHETIC_EXAMPLES)
