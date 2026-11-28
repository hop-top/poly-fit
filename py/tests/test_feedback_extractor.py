"""Tests for FeedbackExtractor — user feedback signal mining."""
from __future__ import annotations

from fit.training.feedback_extractor import (
    FeedbackSignal,
    extract_feedback_signals,
    to_trace_record,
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


class TestFeedbackSignal:
    def test_fields(self):
        s = FeedbackSignal(
            user_text="perfect",
            polarity="positive",
            agent_action_before="created the file",
            agent_action_after="",
        )
        assert s.polarity == "positive"
        assert s.agent_action_before == "created the file"


class TestExtractFeedbackSignals:
    def test_detects_positive_yes(self):
        turns = [
            _turn("assistant", "I created the config file"),
            _turn("user", "yes"),
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) >= 1
        assert signals[0].polarity == "positive"
        assert "config" in signals[0].agent_action_before.lower()

    def test_detects_positive_perfect(self):
        turns = [
            _turn("assistant", "Here is the updated component"),
            _turn("user", "perfect, exactly what I needed"),
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) >= 1
        assert signals[0].polarity == "positive"

    def test_detects_positive_great(self):
        turns = [
            _turn("assistant", "Fixed the test"),
            _turn("user", "great"),
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) >= 1
        assert signals[0].polarity == "positive"

    def test_detects_negative_no(self):
        turns = [
            _turn("assistant", "I deleted the old file"),
            _turn("user", "no, not that file"),
            _turn("assistant", "Sorry, I restored it and deleted the correct one"),
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) >= 1
        assert signals[0].polarity == "negative"
        assert "deleted" in signals[0].agent_action_before.lower()
        assert "restored" in signals[0].agent_action_after.lower()

    def test_detects_negative_wrong(self):
        turns = [
            _turn("assistant", "Added the import to utils.py"),
            _turn("user", "wrong file"),
            _turn("assistant", "Moved the import to main.py instead"),
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) >= 1
        assert signals[0].polarity == "negative"

    def test_detects_negative_stop(self):
        turns = [
            _turn("assistant", "Running the full test suite"),
            _turn("user", "stop"),
            _turn("assistant", "Stopped. Running only the relevant tests"),
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) >= 1
        assert signals[0].polarity == "negative"

    def test_ignores_long_user_turns(self):
        turns = [
            _turn("assistant", "done"),
            _turn("user", " ".join(["word"] * 35)),  # > 30 words
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) == 0

    def test_ignores_non_sentiment_short_turns(self):
        turns = [
            _turn("assistant", "done"),
            _turn("user", "now do the other thing"),
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) == 0

    def test_negative_without_following_assistant(self):
        """Negative with no follow-up still captured; agent_action_after empty."""
        turns = [
            _turn("assistant", "Deleted everything"),
            _turn("user", "no"),
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) >= 1
        assert signals[0].polarity == "negative"
        assert signals[0].agent_action_after == ""

    def test_multiple_signals(self):
        turns = [
            _turn("assistant", "Created file A"),
            _turn("user", "perfect"),
            _turn("assistant", "Now creating file B"),
            _turn("user", "wrong"),
            _turn("assistant", "Fixed, creating file C instead"),
        ]
        signals = extract_feedback_signals(_session(turns))
        assert len(signals) >= 2
        assert signals[0].polarity == "positive"
        assert signals[1].polarity == "negative"


class TestToTraceRecord:
    def test_positive_signal(self):
        signal = FeedbackSignal(
            user_text="perfect",
            polarity="positive",
            agent_action_before="created the config",
            agent_action_after="",
        )
        record = to_trace_record(signal)
        assert record.reward_score == 1.0
        assert record.advice_domain == "feedback"
        assert record.advice_text == "created the config"

    def test_negative_signal(self):
        signal = FeedbackSignal(
            user_text="no",
            polarity="negative",
            agent_action_before="deleted the file",
            agent_action_after="restored and fixed",
        )
        record = to_trace_record(signal)
        assert record.reward_score == 0.0
        assert record.advice_domain == "feedback"
        assert record.advice_text == "restored and fixed"

    def test_negative_no_after(self):
        signal = FeedbackSignal(
            user_text="wrong",
            polarity="negative",
            agent_action_before="broke it",
            agent_action_after="",
        )
        record = to_trace_record(signal)
        assert record.reward_score == 0.0
        assert record.advice_text == ""
