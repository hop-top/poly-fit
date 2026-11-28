"""Tests for StrategyExtractor — pivot pattern mining."""
from __future__ import annotations

from fit.training.strategy_extractor import (
    StrategyLabeler,
    StrategyPattern,
    extract_strategy_switches,
)
from fit.training.usp_spec import UspSession, UspTurn


def _turn(role: str, content: str = "", tool_calls: list | None = None):
    return UspTurn(
        role=role,
        content=content,
        timestamp="2026-01-01T00:00:00Z",
        tool_calls=tool_calls or [],
    )


def _session(turns: list[UspTurn]) -> UspSession:
    return UspSession(
        id="test-session",
        cli="claude",
        project_cwd="/test",
        started_at="2026-01-01T00:00:00Z",
        turns=turns,
    )


class TestStrategyPattern:
    def test_fields(self):
        p = StrategyPattern(
            abandoned_approach="tried grep",
            pivot_reason="not working",
            new_approach="use xray instead",
            context="find the function",
        )
        assert p.abandoned_approach == "tried grep"
        assert p.pivot_reason == "not working"
        assert p.new_approach == "use xray instead"
        assert p.context == "find the function"


class TestExtractStrategySwitches:
    def test_detects_instead_pivot(self):
        turns = [
            _turn("user", "find the config file"),
            _turn("assistant", "I tried searching with grep but instead "
                  "I will use xray to locate it"),
        ]
        patterns = extract_strategy_switches(_session(turns))
        assert len(patterns) >= 1
        assert patterns[0].context == "find the config file"

    def test_detects_let_me_try_pivot(self):
        turns = [
            _turn("user", "install the package"),
            _turn("assistant", "pip install failed. let me try using uv"),
        ]
        patterns = extract_strategy_switches(_session(turns))
        assert len(patterns) >= 1

    def test_detects_different_approach(self):
        turns = [
            _turn("user", "fix the build"),
            _turn("assistant", "The makefile approach is not working. "
                  "Taking a different approach with cmake"),
        ]
        patterns = extract_strategy_switches(_session(turns))
        assert len(patterns) >= 1

    def test_detects_that_didnt_work(self):
        turns = [
            _turn("user", "debug the test"),
            _turn("assistant", "that didn't work so I will add more "
                  "logging to the test runner"),
        ]
        patterns = extract_strategy_switches(_session(turns))
        assert len(patterns) >= 1

    def test_detects_actually_pivot(self):
        turns = [
            _turn("user", "check the logs"),
            _turn("assistant", "I was going to grep the logs but actually "
                  "I should use the structured log viewer"),
        ]
        patterns = extract_strategy_switches(_session(turns))
        assert len(patterns) >= 1

    def test_ignores_no_pivot(self):
        turns = [
            _turn("user", "read the file"),
            _turn("assistant", "Here is the file content"),
        ]
        patterns = extract_strategy_switches(_session(turns))
        assert len(patterns) == 0

    def test_captures_context_from_preceding_user_turn(self):
        turns = [
            _turn("user", "deploy to staging"),
            _turn("assistant", "something unrelated"),
            _turn("assistant", "The docker push is not working. "
                  "Let me try a different approach with buildx"),
        ]
        patterns = extract_strategy_switches(_session(turns))
        assert len(patterns) >= 1
        assert "deploy" in patterns[0].context.lower()

    def test_multiple_pivots_in_session(self):
        turns = [
            _turn("user", "fix tests"),
            _turn("assistant", "that didn't work so switching to pytest"),
            _turn("user", "now fix lint"),
            _turn("assistant", "eslint is not working. let me try "
                  "biome instead"),
        ]
        patterns = extract_strategy_switches(_session(turns))
        assert len(patterns) >= 2

    def test_abandoned_and_new_populated(self):
        turns = [
            _turn("user", "search for the bug"),
            _turn("assistant", "I tried using grep to find the issue "
                  "but instead I will use xray explore"),
        ]
        patterns = extract_strategy_switches(_session(turns))
        assert len(patterns) >= 1
        p = patterns[0]
        assert p.abandoned_approach.strip()
        assert p.new_approach.strip()


class TestStrategyLabeler:
    def test_to_trace_record(self):
        labeler = StrategyLabeler()
        pattern = StrategyPattern(
            abandoned_approach="grep search",
            pivot_reason="not working",
            new_approach="xray explore",
            context="find the function",
        )
        record = labeler.to_trace_record(pattern)
        assert record.reward_score == 0.90
        assert record.advice_domain == "strategy"
        assert record.prompt == "find the function"
        assert "xray" in record.advice_text.lower() or record.advice_text

    def test_to_trace_record_has_metadata(self):
        labeler = StrategyLabeler()
        pattern = StrategyPattern(
            abandoned_approach="pip install",
            pivot_reason="failed",
            new_approach="uv pip install",
            context="install dep",
        )
        record = labeler.to_trace_record(pattern)
        assert record.metadata["abandoned_approach"] == "pip install"
        assert record.metadata["new_approach"] == "uv pip install"
