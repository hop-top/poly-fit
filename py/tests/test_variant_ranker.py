"""Tests for fit.training.variant_ranker — intent clustering + variant ranking."""
from __future__ import annotations

import pytest

from fit.training.tracer import TraceRecord
from fit.training.variant_ranker import (
    IntentClusterer,
    ScoredVariant,
    VariantRanker,
)


def _rec(
    prompt: str = "help me",
    *,
    id: str = "r1",
    session_id: str = "s1",
    frontier_output: str = "done",
    reward_score: float | None = None,
    metadata: dict | None = None,
) -> TraceRecord:
    return TraceRecord(
        id=id,
        session_id=session_id,
        timestamp="2025-03-15T10:00:00Z",
        prompt=prompt,
        context={},
        advice_text="steer",
        advice_domain="code",
        advice_confidence=0.9,
        frontier_output=frontier_output,
        frontier_model="test",
        reward_score=reward_score,
        reward_breakdown={},
        metadata=metadata or {},
    )


class TestScoredVariant:
    def test_frozen(self) -> None:
        rec = _rec()
        sv = ScoredVariant(record=rec, score=0.8, is_best=True, scores_breakdown={})
        with pytest.raises(AttributeError):
            sv.score = 0.5  # type: ignore[misc]

    def test_fields(self) -> None:
        rec = _rec()
        sv = ScoredVariant(
            record=rec, score=0.7, is_best=False, scores_breakdown={"tool": 0.5}
        )
        assert sv.record is rec
        assert sv.score == 0.7
        assert sv.is_best is False
        assert sv.scores_breakdown == {"tool": 0.5}


class TestIntentClusterer:
    def test_same_prompt_same_cluster(self) -> None:
        c = IntentClusterer()
        recs = [_rec("create a virtualenv", id="r1"), _rec("create a virtualenv", id="r2")]
        clusters = c.cluster(recs)
        assert len(clusters) == 1
        assert len(next(iter(clusters.values()))) == 2

    def test_different_prompts_different_clusters(self) -> None:
        c = IntentClusterer()
        recs = [
            _rec("create a virtualenv", id="r1"),
            _rec("deploy to kubernetes", id="r2"),
        ]
        clusters = c.cluster(recs)
        assert len(clusters) == 2

    def test_similar_prompts_same_cluster(self) -> None:
        """Prompts with same key words should cluster together."""
        c = IntentClusterer()
        recs = [
            _rec("how do I create a python virtualenv?", id="r1"),
            _rec("create python virtualenv please", id="r2"),
        ]
        clusters = c.cluster(recs)
        assert len(clusters) == 1

    def test_tool_names_dont_split_clusters(self) -> None:
        c = IntentClusterer()
        recs = [
            _rec("find files", id="r1", metadata={"tool_names": ["Glob"]}),
            _rec("find files", id="r2", metadata={"tool_names": ["Grep"]}),
        ]
        clusters = c.cluster(recs)
        # same prompt => same cluster regardless of tools used
        assert len(clusters) == 1

    def test_empty_input(self) -> None:
        c = IntentClusterer()
        assert c.cluster([]) == {}

    def test_single_record(self) -> None:
        c = IntentClusterer()
        clusters = c.cluster([_rec("hello")])
        assert len(clusters) == 1
        assert len(next(iter(clusters.values()))) == 1


class TestVariantRanker:
    def test_single_variant_is_best(self) -> None:
        r = VariantRanker()
        ranked = r.rank([_rec()])
        assert len(ranked) == 1
        assert ranked[0].is_best is True

    def test_higher_reward_wins(self) -> None:
        r = VariantRanker()
        recs = [
            _rec(id="low", reward_score=0.2, frontier_output="ok"),
            _rec(id="high", reward_score=0.9, frontier_output="ok"),
        ]
        ranked = r.rank(recs)
        assert ranked[0].record.id == "high"
        assert ranked[0].is_best is True
        assert ranked[1].is_best is False

    def test_sorted_descending(self) -> None:
        r = VariantRanker()
        recs = [
            _rec(id="a", reward_score=0.3),
            _rec(id="b", reward_score=0.7),
            _rec(id="c", reward_score=0.5),
        ]
        ranked = r.rank(recs)
        scores = [sv.score for sv in ranked]
        assert scores == sorted(scores, reverse=True)

    def test_empty_output_penalized(self) -> None:
        r = VariantRanker()
        recs = [
            _rec(id="empty", frontier_output=""),
            _rec(id="full", frontier_output="result here"),
        ]
        ranked = r.rank(recs)
        assert ranked[0].record.id == "full"

    def test_error_in_output_penalized(self) -> None:
        r = VariantRanker()
        recs = [
            _rec(id="err", frontier_output="Error: something broke"),
            _rec(id="ok", frontier_output="completed successfully"),
        ]
        ranked = r.rank(recs)
        assert ranked[0].record.id == "ok"

    def test_fewer_tool_calls_higher_score(self) -> None:
        r = VariantRanker()
        recs = [
            _rec(id="many", metadata={"tool_call_count": 10}),
            _rec(id="few", metadata={"tool_call_count": 2}),
        ]
        ranked = r.rank(recs)
        assert ranked[0].record.id == "few"

    def test_scores_breakdown_populated(self) -> None:
        r = VariantRanker()
        ranked = r.rank([_rec(reward_score=0.5)])
        assert isinstance(ranked[0].scores_breakdown, dict)
        assert len(ranked[0].scores_breakdown) > 0

    def test_all_variants_returned(self) -> None:
        r = VariantRanker()
        recs = [_rec(id=f"r{i}") for i in range(5)]
        ranked = r.rank(recs)
        assert len(ranked) == 5
        assert sum(1 for sv in ranked if sv.is_best) == 1
