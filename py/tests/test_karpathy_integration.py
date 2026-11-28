"""Integration tests for the full karpathy auto-optimization loop."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from fit.training.audit import AuditLogger
from fit.training.auto_loop import (
    AutoLoop,
    AutoLoopConfig,
    IterationResult,
    NoopMutator,
)
from fit.training.guardrails import OverfitDetector
from fit.training.interpretability import IterationDiff, explain_iteration
from fit.training.library_advisor import AdviceEntry, LibraryAdvisor
from fit.training.mutations import (
    IterationResult as MutIterationResult,
)
from fit.training.mutations import (
    JunkFilterMutator,
    MissGuidedMutator,
)
from fit.training.rollback import CheckpointManager
from fit.training.tracer import TraceRecord

# -- Fixtures ----------------------------------------------------------------

QUERIES = ["fix test", "add feature", "debug crash", "refactor auth"]
DOMAINS = ["coding", "strategy", "reasoning", "correction"]


def _rec(idx: int, domain: str | None = None) -> TraceRecord:
    d = domain or DOMAINS[idx % len(DOMAINS)]
    return TraceRecord(
        id=f"r-{idx}",
        session_id="sess-1",
        timestamp="2025-01-01T00:00:00",
        prompt=f"fix the failing test number {idx}",
        context={},
        advice_text=f"advice for record {idx} with enough detail to pass length checks",
        advice_domain=d,
        advice_confidence=0.9,
        frontier_output=f"output {idx} with enough length to score well",
        frontier_model="claude",
        reward_score=0.85,
        reward_breakdown={},
    )


def _records(n: int = 20) -> list[TraceRecord]:
    return [_rec(i) for i in range(n)]


def _config(**kw) -> AutoLoopConfig:
    defaults = {
        "query_set": list(QUERIES),
        "max_iterations": 3,
        "timeout_s": 60,
        "convergence_threshold": 0.01,
        "convergence_patience": 2,
        "ollama_endpoint": "http://localhost:11434",
        "ollama_model": "test-model",
    }
    defaults.update(kw)
    return AutoLoopConfig(**defaults)


def _patch(loop: AutoLoop) -> AutoLoop:
    """Replace LLM-dependent internals with deterministic stubs."""

    def cluster_fn(records):
        out: dict[str, list[TraceRecord]] = {}
        for r in records:
            out.setdefault(r.advice_domain, []).append(r)
        return out

    loop._clusterer.cluster = MagicMock(side_effect=cluster_fn)
    loop._summarizer.summarize_records = MagicMock(
        side_effect=lambda recs: recs,
    )
    return loop


def _entries(intents: list[str], score: float = 0.8) -> list[AdviceEntry]:
    return [
        AdviceEntry(
            intent=intent,
            steering_text=f"Detailed actionable advice for {intent} domain work",
            score=score,
            domain="coding",
            variants_count=3,
        )
        for intent in intents
    ]


def _iter_result(
    iteration: int,
    hits: int,
    total: int,
    entries: int,
    mutations: list[str] | None = None,
) -> IterationResult:
    return IterationResult(
        iteration=iteration,
        retrieval_hits=hits,
        retrieval_total=total,
        hit_rate=hits / max(total, 1),
        library_entries=entries,
        time_s=1.0,
        mutations_applied=mutations or [],
    )


# -- 1. Full loop with NoopMutator ------------------------------------------

class TestFullLoopNoop:
    def test_loop_completes_all_iterations(self, tmp_path):
        loop = AutoLoop(
            _config(max_iterations=3), _records(),
            mutators=[NoopMutator()],
            output_dir=str(tmp_path),
        )
        _patch(loop)

        result = loop.run()

        assert len(result.iterations) >= 1
        assert result.total_time_s > 0

    def test_hit_rates_stable_or_improving(self, tmp_path):
        loop = AutoLoop(
            _config(max_iterations=3), _records(),
            mutators=[NoopMutator()],
            output_dir=str(tmp_path),
        )
        _patch(loop)

        result = loop.run()

        rates = [it.hit_rate for it in result.iterations]
        # noop => identical rates each iteration
        assert all(r == rates[0] for r in rates)

    def test_best_hit_rate_nonnegative(self, tmp_path):
        loop = AutoLoop(
            _config(max_iterations=3), _records(),
            mutators=[NoopMutator()],
            output_dir=str(tmp_path),
        )
        _patch(loop)

        result = loop.run()

        assert result.best_hit_rate >= 0.0


# -- 2. Loop with MissGuidedMutator -----------------------------------------

class TestMissGuidedMutation:
    def test_adds_examples_on_miss(self):
        mut = MissGuidedMutator()
        cfg: dict = {}
        results = MutIterationResult(
            retrieval=[
                {"query": "deploy to production", "hit": False},
                {"query": "fix test", "hit": True},
            ],
            library_entries=5,
            retrieval_hits=1,
            retrieval_total=2,
        )

        out = mut.mutate(cfg, results, _records(5))

        assert "summarizer_examples" in out
        examples = out["summarizer_examples"]
        assert len(examples) == 1
        assert "deploy" in examples[0]["bad"].lower()

    def test_no_mutation_when_no_misses(self):
        mut = MissGuidedMutator()
        cfg = {"key": "val"}
        results = MutIterationResult(
            retrieval=[{"query": "fix test", "hit": True}],
        )

        out = mut.mutate(cfg, results, [])

        assert out == cfg


# -- 3. JunkFilterMutator ---------------------------------------------------

class TestJunkFilterIntegration:
    def test_flags_junk_records(self):
        mut = JunkFilterMutator()
        junk = TraceRecord(
            id="junk-1",
            session_id="s1",
            timestamp="2025-01-01",
            prompt="x",
            context={},
            advice_text="/home/user/path/to/something",
            advice_domain="coding",
            advice_confidence=0.5,
            frontier_output="out",
            frontier_model="m",
            reward_score=0.3,
            reward_breakdown={},
        )
        clean = _rec(0)
        results = MutIterationResult(retrieval=[], library_entries=2)

        out = mut.mutate({}, results, [junk, clean])

        assert "junk_ids" in out
        assert "junk-1" in out["junk_ids"]

    def test_clean_records_not_flagged(self):
        mut = JunkFilterMutator()
        results = MutIterationResult(retrieval=[], library_entries=2)

        out = mut.mutate({}, results, _records(5))

        assert out.get("junk_ids", []) == []


# -- 4. Guardrail integration -----------------------------------------------

class TestOverfitGuardrail:
    def test_detects_shrinking_library(self):
        detector = OverfitDetector()
        history = [
            _iter_result(0, hits=3, total=10, entries=20),
            _iter_result(1, hits=5, total=10, entries=20),
            _iter_result(2, hits=8, total=10, entries=10),
        ]

        warnings = detector.check(history)

        assert any("shrinking" in w.lower() for w in warnings)

    def test_detects_plateau_with_churn(self):
        detector = OverfitDetector()
        history = [
            _iter_result(0, hits=5, total=10, entries=10),
            _iter_result(1, hits=5, total=10, entries=15),
            _iter_result(2, hits=5, total=10, entries=7),
        ]

        warnings = detector.check(history)

        assert any("plateau" in w.lower() for w in warnings)

    def test_no_warnings_on_healthy_loop(self):
        detector = OverfitDetector()
        history = [
            _iter_result(0, hits=3, total=10, entries=10),
            _iter_result(1, hits=5, total=10, entries=11),
            _iter_result(2, hits=7, total=10, entries=12),
        ]

        warnings = detector.check(history)

        assert len(warnings) == 0


# -- 5. Rollback integration ------------------------------------------------

class TestRollbackIntegration:
    def test_rollback_restores_best(self, tmp_path):
        mgr = CheckpointManager()

        entries_0 = _entries(["debug", "test"], score=0.6)
        entries_2 = _entries(["debug", "test", "deploy"], score=0.95)
        entries_1 = _entries(["debug"], score=0.5)

        cfg = {"model": "test"}

        # iter 0: decent
        mgr.save(0, LibraryAdvisor(entries_0), cfg,
                 _iter_result(0, 5, 10, 2), tmp_path)
        # iter 1: worse
        mgr.save(1, LibraryAdvisor(entries_1), cfg,
                 _iter_result(1, 3, 10, 1), tmp_path)
        # iter 2: best
        mgr.save(2, LibraryAdvisor(entries_2), cfg,
                 _iter_result(2, 9, 10, 3), tmp_path)

        _lib, _restored_cfg = mgr.rollback(tmp_path)

        assert mgr.best(tmp_path) == 2
        assert (tmp_path / "advisor.yaml").exists()

    def test_rollback_mid_run(self, tmp_path):
        """Best iteration is not the last one."""
        mgr = CheckpointManager()
        cfg = {"k": "v"}

        # iter 0: 0.8
        mgr.save(0, LibraryAdvisor(_entries(["a", "b"], score=0.8)), cfg,
                 _iter_result(0, 8, 10, 2), tmp_path)
        # iter 1: 0.9 (best)
        mgr.save(1, LibraryAdvisor(_entries(["a", "b", "c"], score=0.9)), cfg,
                 _iter_result(1, 9, 10, 3), tmp_path)
        # iter 2: 0.7 (regressed)
        mgr.save(2, LibraryAdvisor(_entries(["a"], score=0.7)), cfg,
                 _iter_result(2, 7, 10, 1), tmp_path)

        _lib, _ = mgr.rollback(tmp_path)

        assert mgr.best(tmp_path) == 1


# -- 6. Audit trail ----------------------------------------------------------

class TestAuditTrailIntegration:
    def test_log_and_summarize(self, tmp_path):
        logger = AuditLogger(tmp_path)

        for i in range(3):
            logger.log_iteration(
                iteration=i,
                result=_iter_result(i, hits=i + 3, total=10, entries=5),
                mutations=["NoopMutator"] if i > 0 else [],
                config={"model": "test"},
                library_entries=5,
                timing={"cluster": 0.1, "rank": 0.2},
            )

        logger.log_event("overfit_warning", {"msg": "shrinking library"})

        audit_path = tmp_path / "audit.jsonl"
        assert audit_path.exists()

        lines = audit_path.read_text().strip().splitlines()
        assert len(lines) == 4  # 3 iterations + 1 event

        summary = AuditLogger.summary(tmp_path)
        assert summary["total_iterations"] == 3
        assert summary["best_iteration"] == 2
        assert summary["event_counts"]["overfit_warning"] == 1

    def test_audit_entries_are_valid_json(self, tmp_path):
        logger = AuditLogger(tmp_path)
        logger.log_iteration(
            iteration=0,
            result=_iter_result(0, 5, 10, 3),
            mutations=[],
            config={},
            library_entries=3,
            timing={"total": 1.0},
        )

        line = (tmp_path / "audit.jsonl").read_text().strip()
        rec = json.loads(line)

        assert rec["type"] == "iteration"
        assert rec["iteration"] == 0
        assert "timestamp" in rec


# -- 7. Interpretability diff -----------------------------------------------

class TestInterpretabilityIntegration:
    def test_explain_iteration_shows_diff(self):
        prev_entries = [
            AdviceEntry(intent="test", steering_text="write tests first",
                        score=0.7, domain="coding"),
        ]
        curr_entries = [
            AdviceEntry(intent="test", steering_text="write tests first",
                        score=0.9, domain="coding"),
            AdviceEntry(intent="deploy", steering_text="automate deployments via CI pipeline",
                        score=0.8, domain="ops"),
        ]

        prev_result = _iter_result(0, 2, 4, 1)
        curr_result = _iter_result(1, 3, 4, 2)

        diff = explain_iteration(
            prev=prev_result,
            curr=curr_result,
            prev_library=prev_entries,
            curr_library=curr_entries,
            queries=QUERIES,
        )

        assert isinstance(diff, IterationDiff)
        assert "deploy" in diff.new_entries
        assert "test" in diff.quality_changes
        assert diff.quality_changes["test"] == pytest.approx(0.2)

    def test_no_diff_on_identical_iterations(self):
        entries = _entries(["fix", "test"])
        r = _iter_result(0, 5, 10, 2)

        diff = explain_iteration(
            prev=r, curr=r,
            prev_library=entries, curr_library=entries,
            queries=QUERIES,
        )

        assert diff.gained_hits == []
        assert diff.lost_hits == []
        assert diff.new_entries == []
        assert diff.removed_entries == []
        assert diff.quality_changes == {}
