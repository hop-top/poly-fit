"""Tests for LibraryAdvisor — advice library built from session data."""
from __future__ import annotations

from pathlib import Path

import pytest

from fit.advisor import Advisor
from fit.training.library_advisor import (
    AdviceEntry,
    LibraryAdvisor,
    build_library_from_sessions,
)
from fit.training.tracer import TraceRecord


def _record(prompt: str, advice: str, reward: float) -> TraceRecord:
    return TraceRecord(
        id="r1",
        session_id="s1",
        timestamp="2026-01-01T00:00:00Z",
        prompt=prompt,
        context={},
        advice_text=advice,
        advice_domain="coding",
        advice_confidence=0.9,
        frontier_output="output",
        frontier_model="test",
        reward_score=reward,
        reward_breakdown={},
    )


class TestAdviceEntry:
    def test_frozen(self):
        e = AdviceEntry(
            intent="test intent",
            steering_text="do X",
            score=0.8,
            domain="coding",
            variants_count=3,
        )
        assert e.intent == "test intent"
        assert e.score == 0.8

    def test_default_domain(self):
        e = AdviceEntry(intent="x", steering_text="y", score=0.5)
        assert e.domain == "coding"
        assert e.variants_count == 1


class TestLibraryAdvisor:
    def test_implements_advisor(self):
        lib = LibraryAdvisor([])
        assert isinstance(lib, Advisor)

    def test_model_id(self):
        lib = LibraryAdvisor([])
        assert "library" in lib.model_id()

    def test_empty_library_returns_default(self):
        lib = LibraryAdvisor([])
        advice = lib.generate_advice({"prompt": "do something"})
        assert advice.steering_text == ""
        assert advice.confidence == 0.0

    def test_matches_by_keyword_overlap(self):
        entries = [
            AdviceEntry(
                intent="git commit push",
                steering_text="use conventional commits",
                score=0.9,
            ),
            AdviceEntry(
                intent="test coverage pytest",
                steering_text="write failing test first",
                score=0.85,
            ),
        ]
        lib = LibraryAdvisor(entries)
        advice = lib.generate_advice({"prompt": "commit the changes"})
        assert "conventional" in advice.steering_text

    def test_best_match_wins(self):
        entries = [
            AdviceEntry(
                intent="deploy release",
                steering_text="low score advice",
                score=0.3,
            ),
            AdviceEntry(
                intent="deploy release ship",
                steering_text="high score advice",
                score=0.9,
            ),
        ]
        lib = LibraryAdvisor(entries)
        advice = lib.generate_advice({"prompt": "deploy the release"})
        assert "high score" in advice.steering_text

    def test_no_match_returns_default(self):
        entries = [
            AdviceEntry(
                intent="quantum physics",
                steering_text="use schrodinger",
                score=0.9,
            ),
        ]
        lib = LibraryAdvisor(entries)
        advice = lib.generate_advice({"prompt": "fix the CSS bug"})
        assert advice.confidence == 0.0

    def test_confidence_from_score(self):
        entries = [
            AdviceEntry(
                intent="refactor code",
                steering_text="extract method",
                score=0.75,
            ),
        ]
        lib = LibraryAdvisor(entries)
        advice = lib.generate_advice({"prompt": "refactor this code"})
        assert advice.confidence == pytest.approx(0.75, abs=0.1)


class TestSaveLoad:
    def test_round_trip_yaml(self, tmp_path: Path):
        entries = [
            AdviceEntry(
                intent="git push",
                steering_text="squash first",
                score=0.8,
                variants_count=5,
            ),
        ]
        lib = LibraryAdvisor(entries)
        path = tmp_path / "advisor.yaml"
        lib.save(path)

        loaded = LibraryAdvisor.load(path)
        assert len(loaded._entries) == 1
        assert loaded._entries[0].steering_text == "squash first"
        assert loaded._entries[0].score == 0.8

    def test_round_trip_json(self, tmp_path: Path):
        entries = [
            AdviceEntry(intent="test", steering_text="tdd", score=0.7),
        ]
        lib = LibraryAdvisor(entries)
        path = tmp_path / "advisor.json"
        lib.save(path)

        loaded = LibraryAdvisor.load(path)
        assert len(loaded._entries) == 1


class TestBuildFromSessions:
    def test_builds_from_records(self):
        records = [
            _record("fix the bug in auth", "check token expiry", 0.9),
            _record("fix the bug in auth", "rewrite auth module", 0.4),
            _record("add tests for parser", "use pytest parametrize", 0.8),
            _record("add tests for parser", "write unittest", 0.5),
        ]
        lib = build_library_from_sessions(records, min_variants=2)
        assert len(lib._entries) >= 1
        best = lib._entries[0]
        assert best.score >= 0.5

    def test_skips_single_variant_clusters(self):
        records = [
            _record("unique task abc", "unique advice", 0.9),
        ]
        lib = build_library_from_sessions(records, min_variants=2)
        assert len(lib._entries) == 0

    def test_min_variants_one_includes_all(self):
        records = [
            _record("unique task abc", "unique advice", 0.9),
        ]
        lib = build_library_from_sessions(records, min_variants=1)
        assert len(lib._entries) == 1
