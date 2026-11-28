"""Tests for steering_text mutation strategies."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from fit.training.mutations import (
    CompositeMutator,
    IterationResult,
    JunkFilterMutator,
    LLMGuidedMutator,
    MissGuidedMutator,
    RewardGuidedMutator,
)
from fit.training.tracer import TraceRecord


def _rec(
    id: str = "r1",
    prompt: str = "fix the test",
    advice_text: str = "Write failing tests first.",
    advice_domain: str = "testing",
    reward_score: float | None = 0.8,
    **kw: Any,
) -> TraceRecord:
    defaults = {
        "session_id": "s1",
        "timestamp": "2026-01-01T00:00:00",
        "context": {},
        "advice_confidence": 0.9,
        "frontier_output": "",
        "frontier_model": "test",
        "reward_breakdown": {},
        "metadata": {},
    }
    defaults.update(kw)
    return TraceRecord(
        id=id,
        prompt=prompt,
        advice_text=advice_text,
        advice_domain=advice_domain,
        reward_score=reward_score,
        **defaults,
    )


def _result(
    retrieval: list[dict] | None = None,
    library_entries: int = 80,
    retrieval_hits: int = 10,
    retrieval_total: int = 15,
) -> IterationResult:
    return IterationResult(
        retrieval=retrieval or [],
        library_entries=library_entries,
        retrieval_hits=retrieval_hits,
        retrieval_total=retrieval_total,
    )


# -- IterationResult ---------------------------------------------------------

class TestIterationResult:
    def test_from_dict(self):
        raw = {
            "retrieval": [
                {"query": "auth", "hit": False, "confidence": 0.0,
                 "advice": ""},
            ],
            "library_entries": 42,
            "retrieval_hits": 5,
            "retrieval_total": 10,
        }
        r = IterationResult.from_dict(raw)
        assert r.library_entries == 42
        assert len(r.retrieval) == 1
        assert r.retrieval[0]["hit"] is False

    def test_misses_property(self):
        r = _result(retrieval=[
            {"query": "auth", "hit": False, "confidence": 0.0,
             "advice": ""},
            {"query": "test", "hit": True, "confidence": 0.8,
             "advice": "ok"},
            {"query": "deploy", "hit": False, "confidence": 0.0,
             "advice": ""},
        ])
        misses = r.misses
        assert len(misses) == 2
        assert misses[0]["query"] == "auth"
        assert misses[1]["query"] == "deploy"


# -- RewardGuidedMutator -----------------------------------------------------

class TestRewardGuidedMutator:
    def test_no_low_scores_returns_config_unchanged(self):
        config = {"summarizer_prompt": "original", "min_variants": 3}
        records = [_rec(reward_score=0.9), _rec(id="r2", reward_score=0.85)]
        result = _result()
        m = RewardGuidedMutator(threshold=0.5)
        out = m.mutate(config, result, records)
        assert out["summarizer_prompt"] == "original"

    def test_low_scores_appends_domain_hint(self):
        config = {"summarizer_prompt": "original", "min_variants": 3}
        records = [
            _rec(reward_score=0.2, advice_domain="auth"),
            _rec(id="r2", reward_score=0.1, advice_domain="auth"),
            _rec(id="r3", reward_score=0.9, advice_domain="testing"),
        ]
        result = _result()
        m = RewardGuidedMutator(threshold=0.5)
        out = m.mutate(config, result, records)
        assert "auth" in out["summarizer_prompt"]
        assert out["summarizer_prompt"] != "original"

    def test_custom_threshold(self):
        config = {"summarizer_prompt": "base"}
        records = [_rec(reward_score=0.6, advice_domain="deploy")]
        result = _result()
        m = RewardGuidedMutator(threshold=0.7)
        out = m.mutate(config, result, records)
        assert "deploy" in out["summarizer_prompt"]

    def test_none_reward_scores_skipped(self):
        config = {"summarizer_prompt": "base"}
        records = [_rec(reward_score=None)]
        result = _result()
        m = RewardGuidedMutator(threshold=0.5)
        out = m.mutate(config, result, records)
        assert out["summarizer_prompt"] == "base"


# -- MissGuidedMutator -------------------------------------------------------

class TestMissGuidedMutator:
    def test_no_misses_unchanged(self):
        config = {"summarizer_examples": []}
        result = _result(retrieval=[
            {"query": "test", "hit": True, "confidence": 0.8,
             "advice": "ok"},
        ])
        m = MissGuidedMutator()
        out = m.mutate(config, result, [])
        assert out["summarizer_examples"] == []

    def test_miss_adds_example(self):
        config = {"summarizer_examples": []}
        result = _result(retrieval=[
            {"query": "implement authentication", "hit": False,
             "confidence": 0.0, "advice": ""},
        ])
        m = MissGuidedMutator()
        out = m.mutate(config, result, [])
        examples = out["summarizer_examples"]
        assert len(examples) == 1
        assert "authentication" in examples[0]["bad"].lower()
        assert len(examples[0]["good"]) > 0

    def test_preserves_existing_examples(self):
        existing = [{"bad": "old bad", "good": "old good"}]
        config = {"summarizer_examples": existing[:]}
        result = _result(retrieval=[
            {"query": "deploy to prod", "hit": False,
             "confidence": 0.0, "advice": ""},
        ])
        m = MissGuidedMutator()
        out = m.mutate(config, result, [])
        assert len(out["summarizer_examples"]) == 2
        assert out["summarizer_examples"][0] == existing[0]


# -- JunkFilterMutator -------------------------------------------------------

class TestJunkFilterMutator:
    def test_path_is_junk(self):
        m = JunkFilterMutator()
        rec = _rec(advice_text="/Users/foo/bar/baz.py is the file")  # readiness: synthetic-path
        config: dict[str, Any] = {}
        out = m.mutate(config, _result(), [rec])
        assert "junk_ids" in out
        assert "r1" in out["junk_ids"]

    def test_home_path_is_junk(self):
        m = JunkFilterMutator()
        rec = _rec(advice_text="/home/dev/project/main.go needs fix")
        out = m.mutate({}, _result(), [rec])
        assert "r1" in out["junk_ids"]

    def test_git_sha_is_junk(self):
        m = JunkFilterMutator()
        rec = _rec(advice_text="Commit abc1234def is the culprit")
        out = m.mutate({}, _result(), [rec])
        assert "r1" in out["junk_ids"]

    def test_import_statement_is_junk(self):
        m = JunkFilterMutator()
        rec = _rec(advice_text="import os\nimport sys\ndo stuff")
        out = m.mutate({}, _result(), [rec])
        assert "r1" in out["junk_ids"]

    def test_line_numbered_code_is_junk(self):
        m = JunkFilterMutator()
        rec = _rec(advice_text="1\tdef foo():\n2\t  pass")
        out = m.mutate({}, _result(), [rec])
        assert "r1" in out["junk_ids"]

    def test_too_short_is_junk(self):
        m = JunkFilterMutator()
        rec = _rec(advice_text="ok done")
        out = m.mutate({}, _result(), [rec])
        assert "r1" in out["junk_ids"]

    def test_clean_text_passes(self):
        m = JunkFilterMutator()
        rec = _rec(
            advice_text="Always write failing tests before implementing."
        )
        out = m.mutate({}, _result(), [rec])
        assert out.get("junk_ids", []) == []

    def test_multiple_records_mixed(self):
        m = JunkFilterMutator()
        records = [
            _rec(id="clean", advice_text="Use worktrees for isolation."),
            _rec(id="junk1", advice_text="/Users/x/y.py"),  # readiness: synthetic-path
            _rec(id="junk2", advice_text="short"),
        ]
        out = m.mutate({}, _result(), records)
        assert "clean" not in out.get("junk_ids", [])
        assert "junk1" in out["junk_ids"]
        assert "junk2" in out["junk_ids"]


# -- LLMGuidedMutator --------------------------------------------------------

class TestLLMGuidedMutator:
    def test_calls_llm_and_applies_response(self):
        m = LLMGuidedMutator(endpoint="http://fake:11434")
        config = {"summarizer_prompt": "original", "min_variants": 3}
        result = _result(retrieval=[
            {"query": "auth", "hit": False, "confidence": 0.0,
             "advice": ""},
        ])
        records = [_rec(reward_score=0.3)]

        fake_response = (
            '{"summarizer_prompt": "improved prompt", '
            '"min_variants": 5}'
        )
        with patch.object(m, "_call_llm", return_value=fake_response):
            out = m.mutate(config, result, records)
        assert out["summarizer_prompt"] == "improved prompt"
        assert out["min_variants"] == 5

    def test_llm_error_returns_original(self):
        m = LLMGuidedMutator(endpoint="http://fake:11434")
        config = {"summarizer_prompt": "keep me"}
        with patch.object(m, "_call_llm", return_value="not json"):
            out = m.mutate(config, _result(), [])
        assert out["summarizer_prompt"] == "keep me"

    def test_llm_empty_returns_original(self):
        m = LLMGuidedMutator(endpoint="http://fake:11434")
        config = {"summarizer_prompt": "keep me"}
        with patch.object(m, "_call_llm", return_value=""):
            out = m.mutate(config, _result(), [])
        assert out["summarizer_prompt"] == "keep me"


# -- CompositeMutator --------------------------------------------------------

class TestCompositeMutator:
    def test_chains_in_order(self):
        call_order: list[str] = []

        class MutA:
            def mutate(self, config, results, records):
                call_order.append("A")
                return {**config, "a": True}

        class MutB:
            def mutate(self, config, results, records):
                call_order.append("B")
                assert config.get("a") is True
                return {**config, "b": True}

        m = CompositeMutator([MutA(), MutB()])
        out = m.mutate({}, _result(), [])
        assert call_order == ["A", "B"]
        assert out["a"] is True
        assert out["b"] is True

    def test_empty_chain(self):
        m = CompositeMutator([])
        config = {"x": 1}
        out = m.mutate(config, _result(), [])
        assert out == {"x": 1}

    def test_single_mutator(self):
        class Noop:
            def mutate(self, config, results, records):
                return config

        m = CompositeMutator([Noop()])
        out = m.mutate({"y": 2}, _result(), [])
        assert out == {"y": 2}
