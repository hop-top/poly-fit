"""Iteration audit logging for the auto-optimization loop."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .auto_loop import IterationResult

_AUDIT_FILE = "audit.jsonl"


class AuditLogger:
    """Append-only JSONL audit trail for optimization iterations."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _audit_path(self) -> Path:
        return self._base_dir / _AUDIT_FILE

    def log_iteration(
        self,
        iteration: int,
        result: IterationResult,
        mutations: list[str],
        config: dict[str, Any],
        library_entries: int,
        timing: dict[str, float],
    ) -> None:
        record = {
            "type": "iteration",
            "iteration": iteration,
            "timestamp": datetime.now(UTC).isoformat(),
            "hit_rate": result.hit_rate,
            "library_size": library_entries,
            "mutations": mutations,
            "config_hash": _config_hash(config),
            "timing": timing,
        }
        self._append(record)

    def log_event(self, event_type: str, data: dict[str, Any]) -> None:
        record = {
            "type": "event",
            "event": event_type,
            "timestamp": datetime.now(UTC).isoformat(),
            "data": data,
        }
        self._append(record)

    def _append(self, record: dict[str, Any]) -> None:
        with self._audit_path.open("a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")

    @staticmethod
    def summary(base_dir: Path) -> dict[str, Any]:
        """Aggregate stats from an audit.jsonl file."""
        audit_path = base_dir / _AUDIT_FILE
        if not audit_path.exists():
            return _empty_summary()

        iterations: list[dict[str, Any]] = []
        mutation_counts: Counter[str] = Counter()
        event_counts: Counter[str] = Counter()
        time_breakdown: Counter[str] = Counter()

        for line in audit_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["type"] == "iteration":
                iterations.append(rec)
                for m in rec.get("mutations", []):
                    mutation_counts[m] += 1
                for k, v in rec.get("timing", {}).items():
                    time_breakdown[k] += v
            elif rec["type"] == "event":
                event_counts[rec["event"]] += 1

        if not iterations:
            return _empty_summary()

        best = max(iterations, key=lambda r: r["hit_rate"])
        return {
            "total_iterations": len(iterations),
            "best_iteration": best["iteration"],
            "best_hit_rate": best["hit_rate"],
            "mutation_counts": dict(mutation_counts),
            "event_counts": dict(event_counts),
            "time_breakdown": dict(time_breakdown),
        }

    @staticmethod
    def format_summary(summary: dict[str, Any]) -> str:
        """Human-readable summary table."""
        lines = [
            "Audit Summary",
            "=============",
            f"Iterations:    {summary['total_iterations']}",
            f"Best iteration:{summary['best_iteration']}",
            f"Best hit rate: {summary['best_hit_rate']}",
        ]
        if summary["mutation_counts"]:
            lines.append("Mutations:")
            for m, c in sorted(summary["mutation_counts"].items()):
                lines.append(f"  {m}: {c}")
        if summary["event_counts"]:
            lines.append("Events:")
            for e, c in sorted(summary["event_counts"].items()):
                lines.append(f"  {e}: {c}")
        if summary["time_breakdown"]:
            lines.append("Timing:")
            for k, v in sorted(summary["time_breakdown"].items()):
                lines.append(f"  {k}: {v:.2f}s")
        return "\n".join(lines)


def _config_hash(config: dict[str, Any]) -> str:
    raw = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def _empty_summary() -> dict[str, Any]:
    return {
        "total_iterations": 0,
        "best_iteration": -1,
        "best_hit_rate": 0.0,
        "mutation_counts": {},
        "event_counts": {},
        "time_breakdown": {},
    }
