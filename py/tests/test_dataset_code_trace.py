"""Tests for CodeTraceBench ingestion adapter."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from fit.training.datasets.code_trace import CodeTraceBenchAdapter
from fit.training.tracer import TraceRecord


def _make_trajectory(
    *,
    instance_id: str = "repo__issue__1",
    problem_statement: str = "Fix the bug in parser",
    stages: list[dict] | None = None,
    resolved: bool = True,
) -> dict:
    """Build a synthetic CodeTraceBench trajectory."""
    if stages is None:
        stages = [
            {"action": "search", "success": True},
            {"action": "read", "success": True},
            {"action": "edit", "success": True},
        ]
    return {
        "instance_id": instance_id,
        "problem_statement": problem_statement,
        "trajectory": stages,
        "resolved": resolved,
    }


def _mock_dataset(rows: list[dict]) -> MagicMock:
    """Wrap rows as a HuggingFace Dataset-like object."""
    ds = MagicMock()
    ds.__iter__ = lambda self: iter(rows)
    ds.__len__ = lambda self: len(rows)
    return ds


class TestCodeTraceBenchAdapter:
    """CodeTraceBenchAdapter unit tests."""

    def test_load_returns_trace_records(self):
        rows = [_make_trajectory()]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            adapter = CodeTraceBenchAdapter()
            records = adapter.load()

        assert len(records) == 1
        assert isinstance(records[0], TraceRecord)

    def test_prompt_from_problem_statement(self):
        stmt = "Implement caching for the API layer"
        rows = [_make_trajectory(problem_statement=stmt)]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert records[0].prompt == stmt

    def test_reward_pass(self):
        rows = [_make_trajectory(resolved=True)]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert records[0].reward_score == 1.0

    def test_reward_fail(self):
        rows = [_make_trajectory(resolved=False)]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert records[0].reward_score == 0.0

    def test_advice_from_failed_search(self):
        stages = [{"action": "search", "success": False}]
        rows = [_make_trajectory(stages=stages, resolved=False)]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert "search" in records[0].advice_text.lower()

    def test_advice_from_skipped_read(self):
        stages = [
            {"action": "search", "success": True},
            {"action": "edit", "success": False},
        ]
        rows = [_make_trajectory(stages=stages, resolved=False)]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert "read" in records[0].advice_text.lower()

    def test_advice_from_failed_edit(self):
        stages = [
            {"action": "search", "success": True},
            {"action": "read", "success": True},
            {"action": "edit", "success": False},
        ]
        rows = [_make_trajectory(stages=stages, resolved=False)]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert "edit" in records[0].advice_text.lower()

    def test_passing_trajectory_gets_positive_advice(self):
        rows = [_make_trajectory(resolved=True)]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert records[0].advice_text != ""

    def test_domain_is_agent_trajectory(self):
        rows = [_make_trajectory()]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert records[0].advice_domain == "agent-trajectory"

    def test_metadata_contains_stages(self):
        stages = [
            {"action": "search", "success": True},
            {"action": "read", "success": True},
        ]
        rows = [_make_trajectory(stages=stages)]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert "stages" in records[0].metadata

    def test_multiple_trajectories(self):
        rows = [
            _make_trajectory(instance_id="a__1", resolved=True),
            _make_trajectory(instance_id="b__2", resolved=False),
        ]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ):
            records = CodeTraceBenchAdapter().load()

        assert len(records) == 2
        assert records[0].reward_score == 1.0
        assert records[1].reward_score == 0.0

    def test_cache_dir_forwarded(self):
        rows = [_make_trajectory()]
        with patch(
            "fit.training.datasets.code_trace._load_hf_dataset",
            return_value=_mock_dataset(rows),
        ) as mock_load:
            CodeTraceBenchAdapter().load(cache_dir="/tmp/test-cache")
            mock_load.assert_called_once_with(
                cache_dir="/tmp/test-cache",
            )
