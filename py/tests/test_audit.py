"""Tests for iteration audit logging."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fit.training.audit import AuditLogger
from fit.training.auto_loop import IterationResult


@pytest.fixture()
def audit_dir(tmp_path: Path) -> Path:
    return tmp_path / "audit"


@pytest.fixture()
def logger(audit_dir: Path) -> AuditLogger:
    return AuditLogger(audit_dir)


def _iter_result(iteration: int = 0, hit_rate: float = 0.5) -> IterationResult:
    return IterationResult(
        iteration=iteration,
        retrieval_hits=5,
        retrieval_total=10,
        hit_rate=hit_rate,
        library_entries=20,
        time_s=1.0,
        mutations_applied=["NoopMutator"],
    )


class TestAuditLoggerInit:
    def test_creates_base_dir(self, audit_dir: Path) -> None:
        AuditLogger(audit_dir)
        assert audit_dir.is_dir()

    def test_idempotent_on_existing_dir(self, audit_dir: Path) -> None:
        audit_dir.mkdir(parents=True)
        AuditLogger(audit_dir)
        assert audit_dir.is_dir()


class TestLogIteration:
    def test_creates_jsonl_file(
        self, logger: AuditLogger, audit_dir: Path
    ) -> None:
        logger.log_iteration(
            iteration=0,
            result=_iter_result(),
            mutations=["NoopMutator"],
            config={"model": "qwen3"},
            library_entries=20,
            timing={"extract_s": 0.1, "cluster_s": 0.5},
        )
        audit_file = audit_dir / "audit.jsonl"
        assert audit_file.exists()

    def test_jsonl_fields(
        self, logger: AuditLogger, audit_dir: Path
    ) -> None:
        logger.log_iteration(
            iteration=3,
            result=_iter_result(3, 0.73),
            mutations=["miss-guided"],
            config={"model": "qwen3"},
            library_entries=52,
            timing={
                "extract_s": 0.4,
                "cluster_s": 142.0,
                "summarize_s": 44.0,
                "total_s": 186.0,
            },
        )
        line = (audit_dir / "audit.jsonl").read_text().strip()
        rec = json.loads(line)
        assert rec["type"] == "iteration"
        assert rec["iteration"] == 3
        assert rec["hit_rate"] == 0.73
        assert rec["library_size"] == 52
        assert rec["mutations"] == ["miss-guided"]
        assert rec["timing"]["cluster_s"] == 142.0
        assert "timestamp" in rec
        assert "config_hash" in rec

    def test_appends_multiple(
        self, logger: AuditLogger, audit_dir: Path
    ) -> None:
        for i in range(3):
            logger.log_iteration(
                iteration=i,
                result=_iter_result(i, 0.5 + i * 0.1),
                mutations=[],
                config={},
                library_entries=10 + i,
                timing={},
            )
        lines = (audit_dir / "audit.jsonl").read_text().strip().split("\n")
        assert len(lines) == 3
        for i, line in enumerate(lines):
            assert json.loads(line)["iteration"] == i

    def test_config_hash_deterministic(
        self, logger: AuditLogger, audit_dir: Path
    ) -> None:
        cfg = {"model": "qwen3", "endpoint": "http://localhost:11434"}
        logger.log_iteration(0, _iter_result(), [], cfg, 10, {})
        logger.log_iteration(1, _iter_result(1), [], cfg, 10, {})
        lines = (audit_dir / "audit.jsonl").read_text().strip().split("\n")
        h0 = json.loads(lines[0])["config_hash"]
        h1 = json.loads(lines[1])["config_hash"]
        assert h0 == h1

    def test_config_hash_changes_with_config(
        self, logger: AuditLogger, audit_dir: Path
    ) -> None:
        logger.log_iteration(0, _iter_result(), [], {"a": 1}, 10, {})
        logger.log_iteration(1, _iter_result(1), [], {"a": 2}, 10, {})
        lines = (audit_dir / "audit.jsonl").read_text().strip().split("\n")
        h0 = json.loads(lines[0])["config_hash"]
        h1 = json.loads(lines[1])["config_hash"]
        assert h0 != h1


class TestLogEvent:
    def test_event_fields(
        self, logger: AuditLogger, audit_dir: Path
    ) -> None:
        logger.log_event(
            "convergence_detected",
            {"patience_count": 3, "delta": 0.005},
        )
        line = (audit_dir / "audit.jsonl").read_text().strip()
        rec = json.loads(line)
        assert rec["type"] == "event"
        assert rec["event"] == "convergence_detected"
        assert rec["data"]["patience_count"] == 3
        assert "timestamp" in rec

    def test_mixed_iteration_and_event(
        self, logger: AuditLogger, audit_dir: Path
    ) -> None:
        logger.log_iteration(0, _iter_result(), [], {}, 10, {})
        logger.log_event("rollback", {"from_iteration": 5, "to_iteration": 3})
        logger.log_iteration(1, _iter_result(1), [], {}, 10, {})
        lines = (audit_dir / "audit.jsonl").read_text().strip().split("\n")
        assert len(lines) == 3
        assert json.loads(lines[0])["type"] == "iteration"
        assert json.loads(lines[1])["type"] == "event"
        assert json.loads(lines[2])["type"] == "iteration"


class TestSummary:
    def test_empty_audit(self, audit_dir: Path) -> None:
        audit_dir.mkdir(parents=True)
        s = AuditLogger.summary(audit_dir)
        assert s["total_iterations"] == 0

    def test_aggregate_stats(self, audit_dir: Path) -> None:
        logger = AuditLogger(audit_dir)
        for i in range(3):
            logger.log_iteration(
                iteration=i,
                result=_iter_result(i, 0.5 + i * 0.1),
                mutations=["m1"] if i > 0 else [],
                config={},
                library_entries=10,
                timing={"extract_s": 1.0, "cluster_s": 2.0},
            )
        logger.log_event("convergence_detected", {"delta": 0.005})

        s = AuditLogger.summary(audit_dir)
        assert s["total_iterations"] == 3
        assert s["best_iteration"] == 2
        assert s["best_hit_rate"] == pytest.approx(0.7)
        assert s["mutation_counts"]["m1"] == 2
        assert s["event_counts"]["convergence_detected"] == 1

    def test_time_breakdown(self, audit_dir: Path) -> None:
        logger = AuditLogger(audit_dir)
        logger.log_iteration(
            0, _iter_result(), [], {}, 10,
            {"extract_s": 1.0, "cluster_s": 3.0, "summarize_s": 2.0},
        )
        logger.log_iteration(
            1, _iter_result(1), [], {}, 10,
            {"extract_s": 2.0, "cluster_s": 4.0, "summarize_s": 1.0},
        )
        s = AuditLogger.summary(audit_dir)
        assert s["time_breakdown"]["extract_s"] == pytest.approx(3.0)
        assert s["time_breakdown"]["cluster_s"] == pytest.approx(7.0)
        assert s["time_breakdown"]["summarize_s"] == pytest.approx(3.0)


class TestFormatSummary:
    def test_returns_string(self) -> None:
        s = {
            "total_iterations": 3,
            "best_iteration": 2,
            "best_hit_rate": 0.7,
            "mutation_counts": {"m1": 2},
            "event_counts": {"convergence_detected": 1},
            "time_breakdown": {"extract_s": 3.0, "cluster_s": 7.0},
        }
        out = AuditLogger.format_summary(s)
        assert isinstance(out, str)
        assert "3" in out
        assert "0.7" in out

    def test_empty_summary(self) -> None:
        s = {
            "total_iterations": 0,
            "best_iteration": -1,
            "best_hit_rate": 0.0,
            "mutation_counts": {},
            "event_counts": {},
            "time_breakdown": {},
        }
        out = AuditLogger.format_summary(s)
        assert "0" in out
