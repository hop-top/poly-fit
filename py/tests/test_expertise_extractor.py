"""Tests for expertise demonstration extractor."""
from __future__ import annotations

from fit.training.expertise_extractor import (
    ExpertiseDemo,
    extract_expertise_demos,
    to_trace_record,
)
from fit.training.usp_spec import UspSession, UspTurn


def _turn(role: str, content: str = ""):
    return UspTurn(
        role=role,
        content=content,
        timestamp="2026-01-01T00:00:00Z",
    )


def _session(turns: list[UspTurn]) -> UspSession:
    return UspSession(
        id="test-session",
        cli="claude",
        project_cwd="/test",
        started_at="2026-01-01T00:00:00Z",
        turns=turns,
    )


class TestExpertiseDemo:
    def test_fields(self):
        d = ExpertiseDemo(
            text="The root cause is a race condition",
            domain_signals=["root cause"],
            depth_score=0.5,
            context="why does this crash?",
            topic="concurrency",
        )
        assert d.text == "The root cause is a race condition"
        assert d.domain_signals == ["root cause"]
        assert d.depth_score == 0.5
        assert d.context == "why does this crash?"
        assert d.topic == "concurrency"


class TestExtractExpertiseDemos:
    def test_detects_single_causal_keyword(self):
        turns = [
            _turn("user", "why does this fail?"),
            _turn(
                "assistant",
                "The root cause is that the connection pool exhausts "
                "under high concurrency, leading to timeouts on every "
                "subsequent request that tries to acquire a connection "
                "from the pool. " + "word " * 40,
            ),
        ]
        demos = extract_expertise_demos(_session(turns))
        assert len(demos) == 1
        assert demos[0].depth_score == 0.5
        assert "root cause" in demos[0].domain_signals

    def test_depth_score_medium(self):
        turns = [
            _turn("user", "explain the failure"),
            _turn(
                "assistant",
                "The root cause is that the connection pool "
                "exhausts. This happens because the pool size "
                "is set too low for the workload. "
                + "word " * 40,
            ),
        ]
        demos = extract_expertise_demos(_session(turns))
        assert len(demos) == 1
        assert demos[0].depth_score == 0.7

    def test_depth_score_high(self):
        turns = [
            _turn("user", "why is this slow?"),
            _turn(
                "assistant",
                "The root cause is fundamentally an architecture "
                "design decision. The trade-off here is between "
                "throughput and latency. Specifically the key insight "
                "is that batching amortizes overhead. " + "word " * 40,
            ),
        ]
        demos = extract_expertise_demos(_session(turns))
        assert len(demos) == 1
        assert demos[0].depth_score == 0.9

    def test_ignores_short_turns(self):
        turns = [
            _turn("user", "why?"),
            _turn("assistant", "Because the config is wrong."),
        ]
        demos = extract_expertise_demos(_session(turns))
        assert demos == []

    def test_captures_context_from_user_turn(self):
        turns = [
            _turn("user", "explain the caching layer"),
            _turn(
                "assistant",
                "This happens because the cache invalidation "
                "strategy uses time-based expiry rather than "
                "event-driven invalidation, which means stale "
                "reads are possible within the TTL window. "
                + "word " * 40,
            ),
        ]
        demos = extract_expertise_demos(_session(turns))
        assert len(demos) == 1
        assert "caching" in demos[0].context.lower()

    def test_empty_session(self):
        assert extract_expertise_demos(_session([])) == []

    def test_user_only_turns(self):
        turns = [
            _turn("user", "hello"),
            _turn("user", "anyone?"),
        ]
        assert extract_expertise_demos(_session(turns)) == []

    def test_no_causal_language(self):
        turns = [
            _turn("user", "list the files"),
            _turn(
                "assistant",
                "Here are the files in the project directory. "
                + "word " * 50,
            ),
        ]
        assert extract_expertise_demos(_session(turns)) == []

    def test_topic_extraction(self):
        turns = [
            _turn("user", "explain database indexing"),
            _turn(
                "assistant",
                "The underlying issue with database indexing is "
                "that B-tree traversal costs grow logarithmically "
                "but the constant factor depends on page size. "
                + "word " * 40,
            ),
        ]
        demos = extract_expertise_demos(_session(turns))
        assert len(demos) == 1
        assert demos[0].topic  # non-empty

    def test_multiple_demos_in_session(self):
        turns = [
            _turn("user", "why is auth slow?"),
            _turn(
                "assistant",
                "The root cause is that token validation makes "
                "a round-trip to the auth server on every request "
                "instead of verifying locally with a cached key. "
                + "word " * 40,
            ),
            _turn("user", "what about the database?"),
            _turn(
                "assistant",
                "The problem is fundamentally about lock "
                "contention — row-level locks escalate to page "
                "locks under high write concurrency. " + "word " * 40,
            ),
        ]
        demos = extract_expertise_demos(_session(turns))
        assert len(demos) == 2


class TestToTraceRecord:
    def test_basic_conversion(self):
        demo = ExpertiseDemo(
            text="The root cause is X " + "word " * 50,
            domain_signals=["root cause"],
            depth_score=0.7,
            context="why?",
            topic="networking",
        )
        rec = to_trace_record(demo)
        assert rec.advice_domain == "expertise"
        assert rec.reward_score == 0.7
        assert len(rec.advice_text) <= 500
        assert rec.metadata["domain_signals"] == ["root cause"]
        assert rec.metadata["topic"] == "networking"

    def test_trace_record_fields(self):
        demo = ExpertiseDemo(
            text="Because the architecture requires it " + "w " * 50,
            domain_signals=["because", "architecture"],
            depth_score=0.9,
            context="explain this",
            topic="systems",
        )
        rec = to_trace_record(demo)
        assert rec.session_id == "expertise"
        assert rec.id  # non-empty UUID
        assert rec.timestamp  # non-empty
        assert rec.frontier_model == "session"

    def test_long_text_truncated(self):
        demo = ExpertiseDemo(
            text="word " * 200,
            domain_signals=["because"],
            depth_score=0.5,
            context="ctx",
            topic="t",
        )
        rec = to_trace_record(demo)
        assert len(rec.advice_text) <= 500
