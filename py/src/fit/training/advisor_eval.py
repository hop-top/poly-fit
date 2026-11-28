"""Compare advisor strategies on a held-out validation set."""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from ..advisor import Advisor
from .dataset import FitDataset


@dataclass(frozen=True)
class AdvisorResult:
    """Evaluation result for one advisor on one example."""

    advisor_id: str
    prompt: str
    steering_text: str
    confidence: float
    latency_ms: float
    original_reward: float


@dataclass
class AdvisorReport:
    """Aggregate evaluation report for one advisor."""

    advisor_id: str
    examples_evaluated: int
    avg_confidence: float
    avg_latency_ms: float
    coverage: float  # fraction that returned non-empty advice
    results: list[AdvisorResult] = field(default_factory=list)


def evaluate_advisor(
    advisor: Advisor,
    val_set: FitDataset,
) -> AdvisorReport:
    """Evaluate a single advisor on a validation dataset."""
    results: list[AdvisorResult] = []

    for ex in val_set:
        t0 = time.monotonic()
        advice = advisor.generate_advice({"prompt": ex.context})
        latency = (time.monotonic() - t0) * 1000

        results.append(AdvisorResult(
            advisor_id=advisor.model_id(),
            prompt=ex.context[:100],
            steering_text=advice.steering_text[:200],
            confidence=advice.confidence,
            latency_ms=latency,
            original_reward=ex.reward,
        ))

    confidences = [r.confidence for r in results]
    latencies = [r.latency_ms for r in results]
    covered = sum(1 for r in results if r.steering_text.strip())

    return AdvisorReport(
        advisor_id=advisor.model_id(),
        examples_evaluated=len(results),
        avg_confidence=(
            statistics.mean(confidences) if confidences else 0.0
        ),
        avg_latency_ms=(
            statistics.mean(latencies) if latencies else 0.0
        ),
        coverage=covered / max(len(results), 1),
        results=results,
    )


def compare_advisors(
    advisors: list[Advisor],
    val_set: FitDataset,
) -> list[AdvisorReport]:
    """Evaluate multiple advisors on the same val set, return sorted by coverage * confidence."""
    reports = [evaluate_advisor(a, val_set) for a in advisors]
    reports.sort(key=lambda r: -(r.coverage * r.avg_confidence))
    return reports


def format_comparison(reports: list[AdvisorReport]) -> str:
    """Format comparison table as text."""
    lines = [
        (
            f"{'Advisor':30s} {'N':>4s} {'Cov%':>5s} "
            f"{'Conf':>5s} {'Lat(ms)':>8s}"
        ),
        "-" * 58,
    ]
    for r in reports:
        lines.append(
            f"{r.advisor_id:30s} {r.examples_evaluated:4d} "
            f"{r.coverage * 100:5.1f} {r.avg_confidence:5.2f} "
            f"{r.avg_latency_ms:8.1f}"
        )
    return "\n".join(lines)
