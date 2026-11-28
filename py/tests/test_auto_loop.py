"""Tests for auto-optimization loop harness."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from fit.training.auto_loop import (
    AutoLoop,
    AutoLoopConfig,
    AutoLoopResult,
    IterationResult,
    Mutator,
    NoopMutator,
)
from fit.training.tracer import TraceRecord


def _make_record(idx: int, domain: str = "coding") -> TraceRecord:
    return TraceRecord(
        id=f"r-{idx}",
        session_id="sess-1",
        timestamp="2025-01-01T00:00:00",
        prompt=f"fix the failing test number {idx}",
        context={},
        advice_text=f"advice for record {idx} with details",
        advice_domain=domain,
        advice_confidence=0.9,
        frontier_output=f"output {idx} with enough length to score",
        frontier_model="claude",
        reward_score=0.85,
        reward_breakdown={},
    )


def _make_records(n: int = 20) -> list[TraceRecord]:
    domains = ["coding", "strategy", "reasoning", "correction"]
    return [_make_record(i, domains[i % len(domains)]) for i in range(n)]


def _make_config(**overrides) -> AutoLoopConfig:
    defaults = {
        "max_iterations": 3,
        "timeout_s": 60,
        "convergence_threshold": 0.01,
        "convergence_patience": 2,
        "query_set": ["fix test", "add feature", "debug crash"],
        "ollama_endpoint": "http://localhost:11434",
        "ollama_model": "test-model",
    }
    defaults.update(overrides)
    return AutoLoopConfig(**defaults)


# -- Mocking helpers --

def _mock_clusterer_cluster(records):
    """Simple deterministic clustering by domain."""
    clusters: dict[str, list[TraceRecord]] = {}
    for r in records:
        clusters.setdefault(r.advice_domain, []).append(r)
    return clusters


def _mock_summarizer_summarize(records):
    """Return records unchanged."""
    return records


def _patch_loop(loop: AutoLoop) -> AutoLoop:
    """Patch LLM-dependent components so no network calls happen."""
    loop._clusterer.cluster = MagicMock(side_effect=_mock_clusterer_cluster)
    loop._summarizer.summarize_records = MagicMock(
        side_effect=_mock_summarizer_summarize,
    )
    return loop


# -- Tests --


class TestNoopMutator:
    def test_returns_config_unchanged(self):
        m = NoopMutator()
        cfg = {"summarizer_prompt": "foo", "labeler_model": "bar"}
        result = m.mutate(
            cfg,
            IterationResult(
                iteration=0, retrieval_hits=5, retrieval_total=10,
                hit_rate=0.5, library_entries=3, time_s=1.0,
                mutations_applied=[],
            ),
            [],
        )
        assert result == cfg

    def test_does_not_mutate_original(self):
        m = NoopMutator()
        cfg = {"key": "val"}
        result = m.mutate(cfg, MagicMock(), [])
        assert result is not cfg  # new dict, not same reference


class TestAutoLoopConfig:
    def test_defaults(self):
        cfg = AutoLoopConfig(query_set=["q1"])
        assert cfg.max_iterations == 10
        assert cfg.timeout_s == 1800
        assert cfg.convergence_threshold == 0.01
        assert cfg.convergence_patience == 3

    def test_custom_values(self):
        cfg = _make_config(max_iterations=5, timeout_s=120)
        assert cfg.max_iterations == 5
        assert cfg.timeout_s == 120


class TestIterationResult:
    def test_hit_rate_matches(self):
        r = IterationResult(
            iteration=0, retrieval_hits=7, retrieval_total=10,
            hit_rate=0.7, library_entries=5, time_s=2.0,
            mutations_applied=[],
        )
        assert r.hit_rate == pytest.approx(0.7)


class TestAutoLoopResult:
    def test_fields(self):
        r = AutoLoopResult(
            iterations=[], best_iteration=0,
            best_hit_rate=0.8, best_library_path="/tmp/lib.yaml",
            total_time_s=10.0,
        )
        assert r.best_hit_rate == 0.8


class TestAutoLoopRun:
    def test_runs_max_iterations(self, tmp_path):
        cfg = _make_config(max_iterations=3)
        records = _make_records(20)
        loop = AutoLoop(cfg, records, output_dir=str(tmp_path))
        _patch_loop(loop)

        result = loop.run()

        assert len(result.iterations) == 3
        assert result.best_iteration >= 0
        assert result.total_time_s > 0

    def test_tracks_best_iteration(self, tmp_path):
        cfg = _make_config(max_iterations=3)
        records = _make_records(20)
        loop = AutoLoop(cfg, records, output_dir=str(tmp_path))
        _patch_loop(loop)

        result = loop.run()

        best_iter = result.iterations[result.best_iteration]
        assert best_iter.hit_rate == result.best_hit_rate

    def test_saves_artifacts_per_iteration(self, tmp_path):
        cfg = _make_config(max_iterations=2)
        records = _make_records(20)
        loop = AutoLoop(cfg, records, output_dir=str(tmp_path))
        _patch_loop(loop)

        loop.run()

        for i in range(2):
            iter_dir = tmp_path / f"iter-{i:03d}"
            assert iter_dir.exists(), f"iter dir {i} missing"
            assert (iter_dir / "advisor.yaml").exists()
            assert (iter_dir / "results.json").exists()

    def test_saves_best_library(self, tmp_path):
        cfg = _make_config(max_iterations=2)
        records = _make_records(20)
        loop = AutoLoop(cfg, records, output_dir=str(tmp_path))
        _patch_loop(loop)

        result = loop.run()

        assert Path(result.best_library_path).exists()

    def test_convergence_stops_early(self, tmp_path):
        """With NoopMutator, hit rate is constant → converges."""
        cfg = _make_config(
            max_iterations=10,
            convergence_patience=2,
            convergence_threshold=0.01,
        )
        records = _make_records(20)
        loop = AutoLoop(cfg, records, output_dir=str(tmp_path))
        _patch_loop(loop)

        result = loop.run()

        # Should stop before 10 iterations due to convergence
        # patience=2 means: need 2 consecutive unchanged → stop at iter 3
        assert len(result.iterations) <= 4

    def test_timeout_stops_loop(self, tmp_path):
        cfg = _make_config(max_iterations=100, timeout_s=0)
        records = _make_records(20)
        loop = AutoLoop(cfg, records, output_dir=str(tmp_path))
        _patch_loop(loop)

        result = loop.run()

        # With 0s timeout, should stop after first iteration
        assert len(result.iterations) <= 2

    def test_mutation_names_recorded(self, tmp_path):
        """Mutations applied are recorded in IterationResult."""
        cfg = _make_config(max_iterations=2)
        records = _make_records(20)

        class NamedMutator:
            def mutate(self, config, results, records):
                return {**config, "mutated": True}

        loop = AutoLoop(
            cfg, records,
            mutators=[NamedMutator()],
            output_dir=str(tmp_path),
        )
        _patch_loop(loop)

        result = loop.run()

        # First iteration has no mutations; subsequent ones do
        assert result.iterations[0].mutations_applied == []
        if len(result.iterations) > 1:
            assert "NamedMutator" in result.iterations[1].mutations_applied

    def test_empty_records_still_runs(self, tmp_path):
        cfg = _make_config(max_iterations=1)
        loop = AutoLoop(cfg, [], output_dir=str(tmp_path))
        _patch_loop(loop)

        result = loop.run()

        assert len(result.iterations) == 1
        assert result.best_hit_rate == 0.0

    def test_uses_custom_mutators(self, tmp_path):
        call_count = 0

        class CountingMutator:
            def mutate(self, config, results, records):
                nonlocal call_count
                call_count += 1
                return dict(config)

        cfg = _make_config(max_iterations=3)
        records = _make_records(20)
        loop = AutoLoop(
            cfg, records,
            mutators=[CountingMutator()],
            output_dir=str(tmp_path),
        )
        _patch_loop(loop)

        loop.run()

        # Mutators called between iterations (not before first)
        assert call_count == 2


class TestMutatorProtocol:
    def test_noop_satisfies_protocol(self):
        """NoopMutator should be usable where Mutator is expected."""
        m: Mutator = NoopMutator()
        assert hasattr(m, "mutate")
