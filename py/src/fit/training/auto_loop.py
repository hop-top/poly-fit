"""Auto-optimization loop harness for advice library tuning."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .advice_summarizer import AdviceSummarizer
from .library_advisor import AdviceEntry, LibraryAdvisor
from .tracer import TraceRecord
from .variant_ranker import IntentClusterer, IntentLabeler, VariantRanker


@dataclass
class AutoLoopConfig:
    """Configuration for the auto-optimization loop."""

    query_set: list[str]
    max_iterations: int = 10
    timeout_s: int = 1800
    convergence_threshold: float = 0.01
    convergence_patience: int = 3
    ollama_endpoint: str = "http://localhost:11434"
    ollama_model: str = "qwen3-coder:latest"


@dataclass(frozen=True)
class IterationResult:
    """Metrics from a single optimization iteration."""

    iteration: int
    retrieval_hits: int
    retrieval_total: int
    hit_rate: float
    library_entries: int
    time_s: float
    mutations_applied: list[str]


@dataclass(frozen=True)
class AutoLoopResult:
    """Final result of the optimization loop."""

    iterations: list[IterationResult]
    best_iteration: int
    best_hit_rate: float
    best_library_path: str
    total_time_s: float


@runtime_checkable
class Mutator(Protocol):
    def mutate(
        self,
        config: dict[str, Any],
        results: IterationResult,
        records: list[TraceRecord],
    ) -> dict[str, Any]:
        """Return mutated config dict."""
        ...


class NoopMutator:
    """Passthrough mutator — returns a copy of config unchanged."""

    def mutate(
        self,
        config: dict[str, Any],
        results: IterationResult,
        records: list[TraceRecord],
    ) -> dict[str, Any]:
        return dict(config)


class AutoLoop:
    """Core optimization loop wrapping cluster→rank→summarize→eval."""

    def __init__(
        self,
        config: AutoLoopConfig,
        records: list[TraceRecord],
        mutators: list[Mutator] | None = None,
        output_dir: str = "auto-loop-results",
    ) -> None:
        self._config = config
        self._records = records
        self._mutators = mutators or [NoopMutator()]
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._labeler = IntentLabeler(
            endpoint=config.ollama_endpoint,
            model=config.ollama_model,
        )
        self._clusterer = IntentClusterer(labeler=self._labeler)
        self._ranker = VariantRanker()
        self._summarizer = AdviceSummarizer(
            endpoint=config.ollama_endpoint,
            model=config.ollama_model,
            batch_size=5,
        )
        self._pipeline_config: dict[str, Any] = {
            "ollama_endpoint": config.ollama_endpoint,
            "ollama_model": config.ollama_model,
        }

    def run(self) -> AutoLoopResult:
        """Execute the optimization loop."""
        t0 = time.monotonic()
        iterations: list[IterationResult] = []
        best_idx = 0
        best_rate = -1.0
        best_lib_path = ""
        patience_counter = 0
        prev_rate: float | None = None

        for i in range(self._config.max_iterations):
            iter_t0 = time.monotonic()
            mutations_applied: list[str] = []

            # Apply mutations (skip first iteration)
            if i > 0 and iterations:
                for mut in self._mutators:
                    self._pipeline_config = mut.mutate(
                        self._pipeline_config,
                        iterations[-1],
                        self._records,
                    )
                    mutations_applied.append(
                        type(mut).__name__
                    )

            # 1. Cluster
            clusters = self._clusterer.cluster(self._records)

            # 2. Rank + pick best per cluster
            best_records: list[TraceRecord] = []
            entries_raw: list[tuple[str, float, TraceRecord, int]] = []
            for key, recs in clusters.items():
                if len(recs) < 2 or key == "__empty__":
                    continue
                variants = self._ranker.rank(recs)
                best = next(
                    (v for v in variants if v.is_best), None,
                )
                if best and best.record.advice_text.strip():
                    best_records.append(best.record)
                    entries_raw.append(
                        (key, best.score, best.record, len(variants))
                    )

            # 3. Summarize
            summarized = self._summarizer.summarize_records(
                best_records,
            )

            # 4. Build library
            entries: list[AdviceEntry] = []
            for (key, score, _, nv), srec in zip(
                entries_raw, summarized,
            ):
                entries.append(AdviceEntry(
                    intent=key,
                    steering_text=srec.advice_text[:300],
                    score=score,
                    domain=srec.advice_domain,
                    variants_count=nv,
                ))
            lib = LibraryAdvisor(entries)

            # 5. Evaluate on query_set
            hits = 0
            total = len(self._config.query_set)
            for q in self._config.query_set:
                a = lib.generate_advice({"prompt": q})
                if a.confidence > 0:
                    hits += 1

            hit_rate = hits / max(total, 1)

            # 6. Save artifacts
            iter_dir = self._output_dir / f"iter-{i:03d}"
            iter_dir.mkdir(parents=True, exist_ok=True)
            lib.save(str(iter_dir / "advisor.yaml"))

            iter_result = IterationResult(
                iteration=i,
                retrieval_hits=hits,
                retrieval_total=total,
                hit_rate=hit_rate,
                library_entries=len(entries),
                time_s=time.monotonic() - iter_t0,
                mutations_applied=mutations_applied,
            )
            (iter_dir / "results.json").write_text(
                json.dumps({
                    "iteration": iter_result.iteration,
                    "retrieval_hits": iter_result.retrieval_hits,
                    "retrieval_total": iter_result.retrieval_total,
                    "hit_rate": iter_result.hit_rate,
                    "library_entries": iter_result.library_entries,
                    "time_s": round(iter_result.time_s, 2),
                    "mutations_applied": iter_result.mutations_applied,
                }, indent=2),
            )

            iterations.append(iter_result)

            # 7. Track best
            if hit_rate > best_rate:
                best_rate = hit_rate
                best_idx = i
                best_lib_path = str(iter_dir / "advisor.yaml")

            # 8. Convergence check
            if prev_rate is not None:
                delta = abs(hit_rate - prev_rate)
                if delta <= self._config.convergence_threshold:
                    patience_counter += 1
                else:
                    patience_counter = 0
            prev_rate = hit_rate

            if patience_counter >= self._config.convergence_patience:
                break

            # 9. Timeout check
            elapsed = time.monotonic() - t0
            if elapsed >= self._config.timeout_s:
                break

        return AutoLoopResult(
            iterations=iterations,
            best_iteration=best_idx,
            best_hit_rate=best_rate if best_rate >= 0 else 0.0,
            best_library_path=best_lib_path,
            total_time_s=time.monotonic() - t0,
        )
