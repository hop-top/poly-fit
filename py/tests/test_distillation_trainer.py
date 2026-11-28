"""Tests for DistillationTrainer — HttpAdvisor trains LibraryAdvisor."""
from __future__ import annotations

from typing import Any

from fit.adapters.base import Adapter
from fit.training.dataset import FitDataset, TrainingExample
from fit.training.distillation import (
    DistillationConfig,
    DistillationResult,
    DistillationTrainer,
)
from fit.training.library_advisor import LibraryAdvisor
from fit.types import Advice


class CountingAdapter(Adapter):
    """Tracks call count + returns canned advice."""

    def __init__(self):
        self.calls = 0

    def call(self, prompt: str, advice: Advice) -> tuple[str, dict[str, Any]]:
        self.calls += 1
        return f"Use TDD for: {prompt[:30]}", {"provider": "test", "model": "stub"}


def _dataset(n: int = 20) -> FitDataset:
    return FitDataset([
        TrainingExample(
            context=f"fix bug number {i} in auth module",
            advice="",
            reward=0.5,
            session_id=f"s{i}",
        )
        for i in range(n)
    ])


class TestDistillationConfig:
    def test_defaults(self):
        cfg = DistillationConfig()
        assert cfg.candidates_per_context == 3
        assert cfg.min_reward_threshold == 0.3
        assert cfg.output_path == "./distilled-advisor.yaml"

    def test_custom(self):
        cfg = DistillationConfig(candidates_per_context=5)
        assert cfg.candidates_per_context == 5


class TestDistillationTrainer:
    def test_produces_result(self):
        adapter = CountingAdapter()
        trainer = DistillationTrainer(
            adapter=adapter,
            config=DistillationConfig(candidates_per_context=2),
        )
        result = trainer.train(_dataset(5))
        assert isinstance(result, DistillationResult)
        assert result.contexts_processed == 5
        assert result.library is not None

    def test_library_has_entries(self):
        adapter = CountingAdapter()
        trainer = DistillationTrainer(
            adapter=adapter,
            config=DistillationConfig(candidates_per_context=1),
        )
        result = trainer.train(_dataset(10))
        assert len(result.library._entries) > 0

    def test_calls_adapter_n_times_per_context(self):
        adapter = CountingAdapter()
        n_ctx = 5
        n_candidates = 3
        trainer = DistillationTrainer(
            adapter=adapter,
            config=DistillationConfig(candidates_per_context=n_candidates),
        )
        trainer.train(_dataset(n_ctx))
        assert adapter.calls == n_ctx * n_candidates

    def test_saves_library(self, tmp_path):
        adapter = CountingAdapter()
        out = tmp_path / "advisor.yaml"
        trainer = DistillationTrainer(
            adapter=adapter,
            config=DistillationConfig(
                candidates_per_context=1,
                output_path=str(out),
            ),
        )
        trainer.train(_dataset(5))
        assert out.exists()
        loaded = LibraryAdvisor.load(out)
        assert len(loaded._entries) > 0

    def test_min_reward_filters(self):
        adapter = CountingAdapter()
        trainer = DistillationTrainer(
            adapter=adapter,
            config=DistillationConfig(
                candidates_per_context=1,
                min_reward_threshold=0.99,
            ),
        )
        result = trainer.train(_dataset(5))
        # reward is always 0.5, threshold 0.99 → nothing passes
        assert result.entries_added == 0

    def test_result_stats(self):
        adapter = CountingAdapter()
        trainer = DistillationTrainer(
            adapter=adapter,
            config=DistillationConfig(candidates_per_context=2),
        )
        result = trainer.train(_dataset(5))
        assert result.total_candidates == 10
        assert result.contexts_processed == 5
        assert result.avg_reward >= 0.0


class TestFallbackChain:
    def test_library_miss_falls_through_to_http(self):
        """Simulate the cascade: library miss → http advisor."""
        lib = LibraryAdvisor([])  # empty library
        adapter = CountingAdapter()

        from fit.training.http_advisor import HttpAdvisor
        http = HttpAdvisor(adapter)

        ctx = {"prompt": "fix the bug in parser"}

        # Library returns empty
        lib_advice = lib.generate_advice(ctx)
        assert lib_advice.steering_text == ""

        # Fall through to http
        http_advice = http.generate_advice(ctx)
        assert http_advice.steering_text != ""
        assert adapter.calls == 1
