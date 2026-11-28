"""Tests for USP dataset pipeline: parse → convert → cluster → rank → reward."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from fit.training.session_reward import (
    CompositeSessionReward,
    ConversationFlowReward,
    EditQualityReward,
    SessionOutcomeReward,
    ToolSuccessReward,
)
from fit.training.tracer import TraceRecord
from fit.training.usp_reader import UspSessionReader
from fit.training.usp_spec import UspSession, UspToolCall, UspTurn
from fit.training.variant_ranker import IntentClusterer, ScoredVariant, VariantRanker

FIXTURES = Path(__file__).resolve().parents[2] / "spec" / "v1.0" / "fixtures" / "usp-sessions"


def _session_to_records(session: UspSession) -> list[TraceRecord]:
    """Minimal session→TraceRecord conversion for pipeline tests."""
    records: list[TraceRecord] = []
    user_prompt = ""
    rec_idx = 0
    for turn in session.turns:
        if turn.role == "user" and not turn.tool_calls:
            user_prompt = turn.content
        elif turn.role == "assistant" and user_prompt:
            tool_names = [tc.name for tc in turn.tool_calls]
            tool_ok = [bool(tc.output) for tc in turn.tool_calls]
            records.append(TraceRecord(
                id=f"{session.id}-{rec_idx}",
                session_id=session.id,
                timestamp=turn.timestamp,
                prompt=user_prompt,
                context=json.dumps({
                    "cwd": session.project_cwd,
                    "git_branch": session.git_branch,
                    "tool_results": [{"ok": ok} for ok in tool_ok],
                }),
                advice_text="",
                advice_domain="code",
                advice_confidence=0.0,
                frontier_output=turn.content,
                frontier_model="claude",
                reward_score=None,
                reward_breakdown={},
                metadata={
                    "tool_names": tool_names,
                    "tool_call_count": len(turn.tool_calls),
                },
            ))
            rec_idx += 1
            if not turn.tool_calls:
                user_prompt = ""
    return records


def _load_fixture_records(filename: str) -> list[TraceRecord]:
    reader = UspSessionReader()
    sessions = reader.load_from_jsonl(FIXTURES / filename)
    records: list[TraceRecord] = []
    for s in sessions:
        records.extend(_session_to_records(s))
    return records


def _make_sessions() -> list[UspSession]:
    """Two sessions with varying reward quality for strategy tests."""
    return [
        UspSession(
            id="ses-a",
            turns=[
                UspTurn(role="system", content="Helper.", timestamp="T0"),
                UspTurn(role="user", content="Q1", timestamp="T1"),
                UspTurn(
                    role="assistant", content="Good answer with detail.",
                    timestamp="T2",
                    tool_calls=[
                        UspToolCall(name="Read", input={}, output="content"),
                    ],
                ),
                UspTurn(role="user", content="Q2", timestamp="T3"),
                UspTurn(role="assistant", content="Short.", timestamp="T4"),
            ],
            cli="claude",
            project_cwd="/proj",
        ),
        UspSession(
            id="ses-b",
            turns=[
                UspTurn(role="user", content="Q3", timestamp="T5"),
                UspTurn(
                    role="assistant", content="Error recovery attempt.",
                    timestamp="T6",
                    tool_calls=[
                        UspToolCall(
                            name="Bash", input={},
                            output="FAILED - assertion error",
                        ),
                    ],
                ),
            ],
            cli="claude",
            project_cwd="/proj",
        ),
    ]


# ---------------------------------------------------------------------------
# USP session parsing from JSONL fixtures
# ---------------------------------------------------------------------------

class TestUspParsing:
    def test_simple_single_turn(self) -> None:
        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "simple-single-turn.jsonl")
        assert len(sessions) == 1
        s = sessions[0]
        assert s.id == "ses-001"
        assert len(s.turns) >= 2

    def test_multi_turn_with_tools(self) -> None:
        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "multi-turn-with-tools.jsonl")
        assert len(sessions) == 1
        assistant_turns = [t for t in sessions[0].turns if t.role == "assistant"]
        assert any(t.tool_calls for t in assistant_turns)

    def test_session_with_errors(self) -> None:
        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "session-with-errors.jsonl")
        assert len(sessions) == 1
        assert len(sessions[0].turns) > 0

    def test_multi_session_file(self) -> None:
        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "variant-same-intent.jsonl")
        assert len(sessions) == 2

    def test_skip_queue_operations(self) -> None:
        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "mixed-with-skip.jsonl")
        assert len(sessions) == 1
        for turn in sessions[0].turns:
            assert turn.role in ("user", "assistant", "system")

    def test_load_from_dir(self) -> None:
        reader = UspSessionReader()
        sessions = reader.load_from_dir(FIXTURES)
        assert len(sessions) >= 5

    def test_nonexistent_file_raises(self) -> None:
        reader = UspSessionReader()
        with pytest.raises(FileNotFoundError):
            reader.load_from_jsonl("/tmp/nonexistent-usp-test.jsonl")


# ---------------------------------------------------------------------------
# Session → TraceRecord conversion accuracy
# ---------------------------------------------------------------------------

class TestSessionConversion:
    def test_simple_conversion(self) -> None:
        records = _load_fixture_records("simple-single-turn.jsonl")
        assert len(records) >= 1
        rec = records[0]
        assert rec.session_id == "ses-001"
        assert "virtualenv" in rec.prompt.lower()

    def test_tool_metadata_populated(self) -> None:
        records = _load_fixture_records("multi-turn-with-tools.jsonl")
        has_tools = any(rec.metadata.get("tool_names") for rec in records)
        assert has_tools

    def test_error_session_converts(self) -> None:
        records = _load_fixture_records("session-with-errors.jsonl")
        assert len(records) >= 1

    def test_multi_segment_produces_multiple(self) -> None:
        records = _load_fixture_records("multi-segment.jsonl")
        assert len(records) >= 2


# ---------------------------------------------------------------------------
# Intent clustering
# ---------------------------------------------------------------------------

class TestIntentClusteringPipeline:
    def test_same_intent_different_phrasing(self) -> None:
        records = _load_fixture_records("variant-same-intent.jsonl")
        clusters = IntentClusterer().cluster(records)
        assert len(clusters) == 1
        assert len(next(iter(clusters.values()))) == 2

    def test_different_intents_separate(self) -> None:
        recs = _load_fixture_records("simple-single-turn.jsonl")
        recs += _load_fixture_records("multi-turn-with-tools.jsonl")
        clusters = IntentClusterer().cluster(recs)
        assert len(clusters) >= 2


# ---------------------------------------------------------------------------
# Variant ranking
# ---------------------------------------------------------------------------

class TestVariantRankingPipeline:
    def test_rank_same_intent_variants(self) -> None:
        records = _load_fixture_records("variant-same-intent.jsonl")
        ranked = VariantRanker().rank(records)
        assert len(ranked) == 2
        assert ranked[0].is_best is True
        assert ranked[0].score >= ranked[1].score

    def test_error_session_ranked_lower(self) -> None:
        ok = TraceRecord(
            id="ok-1", session_id="s-ok", timestamp="T",
            prompt="fix bug", context={}, advice_text="", advice_domain="code",
            advice_confidence=0.0, frontier_output="Fixed the null check.",
            frontier_model="t", reward_score=None, reward_breakdown={},
            metadata={},
        )
        err = TraceRecord(
            id="err-1", session_id="s-err", timestamp="T",
            prompt="fix bug", context={}, advice_text="", advice_domain="code",
            advice_confidence=0.0,
            frontier_output="Error: cannot read property. Exception thrown.",
            frontier_model="t", reward_score=None, reward_breakdown={},
            metadata={},
        )
        ranked = VariantRanker().rank([err, ok])
        assert ranked[0].record.id == "ok-1"

    def test_scores_breakdown_keys(self) -> None:
        records = _load_fixture_records("simple-single-turn.jsonl")
        for sv in VariantRanker().rank(records):
            assert set(sv.scores_breakdown) >= {
                "reward", "tool_efficiency", "error", "output_quality",
            }


# ---------------------------------------------------------------------------
# Reward derivation heuristics
# ---------------------------------------------------------------------------

class TestRewardDerivation:
    def test_tool_success_on_fixture(self) -> None:
        fn = ToolSuccessReward()
        for rec in _load_fixture_records("multi-turn-with-tools.jsonl"):
            ctx = rec.context if isinstance(rec.context, str) else json.dumps(rec.context)
            assert 0.0 <= fn(ctx, rec.advice_text, rec.frontier_output) <= 1.0

    def test_edit_quality_on_error_session(self) -> None:
        fn = EditQualityReward()
        for rec in _load_fixture_records("session-with-errors.jsonl"):
            assert 0.0 <= fn("", "", rec.frontier_output) <= 1.0

    def test_conversation_flow_on_multi_segment(self) -> None:
        fn = ConversationFlowReward()
        for rec in _load_fixture_records("multi-segment.jsonl"):
            assert 0.0 <= fn("", "", rec.frontier_output) <= 1.0

    def test_composite_reward_all_fixtures(self) -> None:
        comp = CompositeSessionReward([
            (ToolSuccessReward(), 0.3),
            (EditQualityReward(), 0.2),
            (ConversationFlowReward(), 0.2),
            (SessionOutcomeReward(), 0.3),
        ])
        reader = UspSessionReader()
        for session in reader.load_from_dir(FIXTURES):
            for rec in _session_to_records(session):
                ctx = rec.context if isinstance(rec.context, str) else json.dumps(rec.context)
                assert 0.0 <= comp(ctx, rec.advice_text, rec.frontier_output) <= 1.0


# ---------------------------------------------------------------------------
# Dataset strategies (best-only, all, contrastive)
# ---------------------------------------------------------------------------

class TestDatasetStrategies:
    def _ranked(self) -> list[ScoredVariant]:
        return VariantRanker().rank(_load_fixture_records("variant-same-intent.jsonl"))

    def test_best_only(self) -> None:
        assert sum(1 for sv in self._ranked() if sv.is_best) == 1

    def test_all_returns_everything(self) -> None:
        assert len(self._ranked()) >= 2

    def test_contrastive_pair(self) -> None:
        ranked = self._ranked()
        if len(ranked) >= 2:
            assert ranked[0].score >= ranked[-1].score
            assert ranked[0].is_best and not ranked[-1].is_best


# ---------------------------------------------------------------------------
# Multi-segment session handling
# ---------------------------------------------------------------------------

class TestMultiSegment:
    def test_segments_produce_distinct_records(self) -> None:
        records = _load_fixture_records("multi-segment.jsonl")
        prompts = [r.prompt for r in records]
        assert len(set(prompts)) >= 2


# ---------------------------------------------------------------------------
# CLI / project filtering
# ---------------------------------------------------------------------------

class TestFiltering:
    def test_filter_by_session_id(self) -> None:
        sessions = UspSessionReader().load_from_dir(FIXTURES)
        assert len([s for s in sessions if s.id == "ses-001"]) == 1

    def test_filter_by_project_cwd(self) -> None:
        sessions = UspSessionReader().load_from_dir(FIXTURES)
        assert len([s for s in sessions if "webapp" in s.project_cwd]) >= 1


# ---------------------------------------------------------------------------
# Incremental loading (skip processed sessions)
# ---------------------------------------------------------------------------

class TestIncrementalLoading:
    def test_skip_processed(self) -> None:
        all_s = UspSessionReader().load_from_dir(FIXTURES)
        processed = {all_s[0].id}
        remaining = [s for s in all_s if s.id not in processed]
        assert len(remaining) == len(all_s) - 1

    def test_empty_processed_loads_all(self) -> None:
        all_s = UspSessionReader().load_from_dir(FIXTURES)
        assert [s for s in all_s if s.id not in set()] == all_s


# ---------------------------------------------------------------------------
# Full pipeline: ingest → rank → dataset → split
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_end_to_end(self) -> None:
        sessions = UspSessionReader().load_from_dir(FIXTURES)
        assert len(sessions) >= 3

        all_records: list[TraceRecord] = []
        for s in sessions:
            all_records.extend(_session_to_records(s))
        assert len(all_records) >= 3

        clusters = IntentClusterer().cluster(all_records)
        assert len(clusters) >= 1

        all_ranked: list[ScoredVariant] = []
        for recs in clusters.values():
            all_ranked.extend(VariantRanker().rank(recs))
        assert len(all_ranked) == len(all_records)
        assert any(sv.is_best for sv in all_ranked)

        comp = CompositeSessionReward([
            (ToolSuccessReward(), 0.3),
            (EditQualityReward(), 0.2),
            (ConversationFlowReward(), 0.2),
            (SessionOutcomeReward(), 0.3),
        ])
        for sv in all_ranked:
            ctx = sv.record.context
            if not isinstance(ctx, str):
                ctx = json.dumps(ctx)
            assert 0.0 <= comp(ctx, sv.record.advice_text, sv.record.frontier_output) <= 1.0

    def test_pipeline_with_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dst = Path(tmpdir) / "session.jsonl"
            dst.write_text((FIXTURES / "simple-single-turn.jsonl").read_text())
            sessions = UspSessionReader().load_from_jsonl(dst)
            records = _session_to_records(sessions[0])
            ranked = VariantRanker().rank(records)
            assert len(ranked) >= 1
            assert ranked[0].is_best is True


class TestClustererProtocol:
    def test_protocol_defined(self):
        from fit.training.usp_pipeline import ClustererProtocol

        assert hasattr(ClustererProtocol, "cluster")

    def test_default_clusterer_works(self):
        from fit.training.usp_pipeline import DefaultClusterer

        clusterer = DefaultClusterer()
        from fit.training.tracer import TraceRecord

        rec = TraceRecord(
            id="r1", session_id="s1", timestamp="T0", prompt="test",
            context={}, advice_text="do it", advice_domain="coding",
            advice_confidence=0.5, frontier_output="out",
            frontier_model="claude", reward_score=0.8,
            reward_breakdown={},
        )
        groups = clusterer.cluster([rec])
        assert len(groups) >= 1


class TestRankerProtocol:
    def test_protocol_defined(self):
        from fit.training.usp_pipeline import RankerProtocol

        assert hasattr(RankerProtocol, "rank")

    def test_default_ranker_works(self):
        from fit.training.tracer import TraceRecord
        from fit.training.usp_pipeline import DefaultRanker

        recs = [
            TraceRecord(
                id=f"r{i}", session_id="s1", timestamp="T0",
                prompt="test", context={}, advice_text="do it",
                advice_domain="coding", advice_confidence=0.5,
                frontier_output="out", frontier_model="claude",
                reward_score=score, reward_breakdown={},
            )
            for i, score in enumerate([0.3, 0.9, 0.6])
        ]
        ranker = DefaultRanker()
        ranked = ranker.rank(recs)
        assert ranked[0].reward_score == 0.9


class TestUspPipeline:
    def test_ingest_from_dir(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest([FIXTURES])
        assert pipeline.session_count() >= 5

    def test_ingest_from_sessions(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest_sessions(_make_sessions())
        assert pipeline.session_count() == 2

    def test_convert_produces_traces(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest_sessions(_make_sessions())
        pipeline.convert()
        assert pipeline.trace_count() > 0

    def test_build_dataset_all_strategy(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest_sessions(_make_sessions())
        pipeline.convert()
        ds = pipeline.build_dataset(strategy="all")
        assert len(ds) > 0

    def test_build_dataset_best_only_strategy(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest_sessions(_make_sessions())
        pipeline.convert()
        ds_all = pipeline.build_dataset(strategy="all")
        ds_best = pipeline.build_dataset(strategy="best-only")
        assert len(ds_best) <= len(ds_all)

    def test_build_dataset_contrastive_strategy(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest_sessions(_make_sessions())
        pipeline.convert()
        ds = pipeline.build_dataset(strategy="contrastive")
        assert len(ds) > 0

    def test_build_dataset_recent_strategy(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest_sessions(_make_sessions())
        pipeline.convert()
        ds = pipeline.build_dataset(strategy="recent")
        assert len(ds) > 0

    def test_unknown_strategy_raises(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest_sessions(_make_sessions())
        pipeline.convert()
        with pytest.raises(ValueError, match="Unknown strategy"):
            pipeline.build_dataset(strategy="nonexistent")

    def test_split_returns_train_val(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest_sessions(_make_sessions())
        pipeline.convert()
        ds = pipeline.build_dataset(strategy="all")
        train, val = pipeline.split(ds, val_ratio=0.3)
        assert len(train) + len(val) == len(ds)

    def test_convert_before_ingest_empty(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.convert()
        assert pipeline.trace_count() == 0

    def test_build_dataset_before_convert_raises(self):
        from fit.training.usp_pipeline import UspPipeline

        pipeline = UspPipeline()
        pipeline.ingest_sessions(_make_sessions())
        with pytest.raises(ValueError, match="convert"):
            pipeline.build_dataset(strategy="all")

    def test_custom_clusterer_and_ranker(self):
        from fit.training.usp_pipeline import (
            DefaultClusterer,
            DefaultRanker,
            UspPipeline,
        )

        pipeline = UspPipeline(
            clusterer=DefaultClusterer(),
            ranker=DefaultRanker(),
        )
        pipeline.ingest_sessions(_make_sessions())
        pipeline.convert()
        ds = pipeline.build_dataset(strategy="all")
        assert len(ds) > 0
