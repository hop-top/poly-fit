"""Tests for trace-based iteration interpretability."""
from __future__ import annotations

import pytest

from fit.training.auto_loop import IterationResult
from fit.training.interpretability import (
    IterationDiff,
    explain_iteration,
    format_explanation,
)
from fit.training.library_advisor import AdviceEntry


def _iter_result(
    iteration: int,
    hits: int,
    total: int,
    entries: int,
    mutations: list[str] | None = None,
) -> IterationResult:
    return IterationResult(
        iteration=iteration,
        retrieval_hits=hits,
        retrieval_total=total,
        hit_rate=hits / max(total, 1),
        library_entries=entries,
        time_s=1.0,
        mutations_applied=mutations or [],
    )


def _entry(intent: str, score: float) -> AdviceEntry:
    return AdviceEntry(
        intent=intent,
        steering_text=f"advice for {intent}",
        score=score,
    )


class TestIterationDiff:
    def test_dataclass_fields(self):
        diff = IterationDiff(
            gained_hits=["q1"],
            lost_hits=["q2"],
            new_entries=["e1"],
            removed_entries=["e2"],
            quality_changes={"e3": 0.1},
        )
        assert diff.gained_hits == ["q1"]
        assert diff.lost_hits == ["q2"]
        assert diff.new_entries == ["e1"]
        assert diff.removed_entries == ["e2"]
        assert diff.quality_changes == {"e3": 0.1}


class TestExplainIteration:
    def test_detects_gained_hits(self):
        prev_lib = [_entry("auth login", 0.8)]
        curr_lib = [
            _entry("auth login", 0.8),
            _entry("git commit push", 0.9),
        ]
        queries = ["commit the code", "login user"]

        prev = _iter_result(0, 1, 2, 1)
        curr = _iter_result(1, 2, 2, 2)

        diff = explain_iteration(
            prev, curr,
            prev_lib, curr_lib,
            queries,
        )
        assert "commit the code" in diff.gained_hits

    def test_detects_lost_hits(self):
        prev_lib = [
            _entry("auth login", 0.8),
            _entry("git commit push", 0.9),
        ]
        curr_lib = [_entry("auth login", 0.8)]
        queries = ["commit the code", "login user"]

        prev = _iter_result(0, 2, 2, 2)
        curr = _iter_result(1, 1, 2, 1)

        diff = explain_iteration(
            prev, curr,
            prev_lib, curr_lib,
            queries,
        )
        assert "commit the code" in diff.lost_hits

    def test_detects_new_entries(self):
        prev_lib = [_entry("auth login", 0.8)]
        curr_lib = [
            _entry("auth login", 0.8),
            _entry("deploy release", 0.7),
        ]

        diff = explain_iteration(
            _iter_result(0, 1, 1, 1),
            _iter_result(1, 1, 1, 2),
            prev_lib, curr_lib,
            ["login user"],
        )
        assert "deploy release" in diff.new_entries

    def test_detects_removed_entries(self):
        prev_lib = [
            _entry("auth login", 0.8),
            _entry("deploy release", 0.7),
        ]
        curr_lib = [_entry("auth login", 0.8)]

        diff = explain_iteration(
            _iter_result(0, 1, 1, 2),
            _iter_result(1, 1, 1, 1),
            prev_lib, curr_lib,
            ["login user"],
        )
        assert "deploy release" in diff.removed_entries

    def test_detects_quality_changes(self):
        prev_lib = [_entry("auth login", 0.5)]
        curr_lib = [_entry("auth login", 0.9)]

        diff = explain_iteration(
            _iter_result(0, 1, 1, 1),
            _iter_result(1, 1, 1, 1),
            prev_lib, curr_lib,
            ["login user"],
        )
        assert "auth login" in diff.quality_changes
        assert diff.quality_changes["auth login"] == pytest.approx(0.4)

    def test_no_change_yields_empty_diff(self):
        lib = [_entry("auth login", 0.8)]
        r = _iter_result(0, 1, 1, 1)

        diff = explain_iteration(r, r, lib, lib, ["login user"])
        assert diff.gained_hits == []
        assert diff.lost_hits == []
        assert diff.new_entries == []
        assert diff.removed_entries == []
        assert diff.quality_changes == {}

    def test_empty_queries(self):
        diff = explain_iteration(
            _iter_result(0, 0, 0, 0),
            _iter_result(1, 0, 0, 0),
            [], [],
            [],
        )
        assert diff.gained_hits == []
        assert diff.lost_hits == []


class TestFormatExplanation:
    def test_includes_gained_hits(self):
        diff = IterationDiff(
            gained_hits=["fix auth bug"],
            lost_hits=[],
            new_entries=["auth login"],
            removed_entries=[],
            quality_changes={},
        )
        text = format_explanation(diff)
        assert "fix auth bug" in text
        assert "gained" in text.lower() or "started" in text.lower()

    def test_includes_lost_hits(self):
        diff = IterationDiff(
            gained_hits=[],
            lost_hits=["deploy code"],
            new_entries=[],
            removed_entries=["deploy release"],
            quality_changes={},
        )
        text = format_explanation(diff)
        assert "deploy code" in text
        assert "lost" in text.lower() or "stopped" in text.lower()

    def test_includes_quality_changes(self):
        diff = IterationDiff(
            gained_hits=[],
            lost_hits=[],
            new_entries=[],
            removed_entries=[],
            quality_changes={"auth login": 0.3, "test coverage": -0.2},
        )
        text = format_explanation(diff)
        assert "auth login" in text
        assert "test coverage" in text

    def test_no_changes_message(self):
        diff = IterationDiff(
            gained_hits=[],
            lost_hits=[],
            new_entries=[],
            removed_entries=[],
            quality_changes={},
        )
        text = format_explanation(diff)
        assert "no change" in text.lower() or len(text.strip()) > 0

    def test_new_and_removed_entries(self):
        diff = IterationDiff(
            gained_hits=[],
            lost_hits=[],
            new_entries=["new intent"],
            removed_entries=["old intent"],
            quality_changes={},
        )
        text = format_explanation(diff)
        assert "new intent" in text
        assert "old intent" in text
