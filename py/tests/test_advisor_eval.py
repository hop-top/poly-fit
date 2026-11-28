"""Tests for advisor evaluation/comparison harness."""
from __future__ import annotations

from fit.advisor import Advisor
from fit.training.advisor_eval import (
    compare_advisors,
    evaluate_advisor,
    format_comparison,
)
from fit.training.dataset import FitDataset, TrainingExample
from fit.types import Advice


class StubAdvisor(Advisor):
    def __init__(self, text: str, confidence: float = 0.8):
        self._text = text
        self._conf = confidence

    def generate_advice(self, context):
        return Advice(
            domain="test",
            steering_text=self._text,
            confidence=self._conf,
        )

    def model_id(self):
        return f"stub:{self._text[:10]}"


class EmptyAdvisor(Advisor):
    def generate_advice(self, context):
        return Advice(domain="test", steering_text="", confidence=0.0)

    def model_id(self):
        return "stub:empty"


def _val_set(n: int = 5) -> FitDataset:
    return FitDataset([
        TrainingExample(
            context=f"prompt {i}",
            advice=f"advice {i}",
            reward=0.5 + i * 0.1,
            session_id="s1",
        )
        for i in range(n)
    ])


class TestEvaluateAdvisor:
    def test_report_shape(self):
        report = evaluate_advisor(StubAdvisor("do X"), _val_set())
        assert report.examples_evaluated == 5
        assert report.avg_confidence == 0.8
        assert report.coverage == 1.0
        assert len(report.results) == 5

    def test_empty_advisor_zero_coverage(self):
        report = evaluate_advisor(EmptyAdvisor(), _val_set())
        assert report.coverage == 0.0
        assert report.avg_confidence == 0.0

    def test_latency_positive(self):
        report = evaluate_advisor(StubAdvisor("x"), _val_set(1))
        assert report.avg_latency_ms >= 0


class TestCompareAdvisors:
    def test_sorts_by_coverage_times_confidence(self):
        a = StubAdvisor("good", confidence=0.9)
        b = EmptyAdvisor()
        reports = compare_advisors([b, a], _val_set())
        assert reports[0].advisor_id == a.model_id()

    def test_format_output(self):
        reports = compare_advisors(
            [StubAdvisor("x"), EmptyAdvisor()], _val_set()
        )
        text = format_comparison(reports)
        assert "stub:" in text
        assert "Cov%" in text
