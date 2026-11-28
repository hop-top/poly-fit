"""Tests for HttpAdvisor — adapter-backed advisor."""
from __future__ import annotations

from typing import Any

from fit.adapters.base import Adapter
from fit.advisor import Advisor
from fit.training.http_advisor import HttpAdvisor
from fit.types import Advice


class StubAdapter(Adapter):
    def __init__(self, output: str = "Use TDD", metadata: dict | None = None):
        self._output = output
        self._metadata = metadata or {
            "provider": "test",
            "model": "stub-1",
            "usage": {"total_tokens": 10},
        }

    def call(self, prompt: str, advice: Advice) -> tuple[str, dict[str, Any]]:
        return self._output, self._metadata


class TestHttpAdvisor:
    def test_implements_advisor(self):
        assert isinstance(HttpAdvisor(StubAdapter()), Advisor)

    def test_model_id(self):
        adv = HttpAdvisor(StubAdapter())
        assert adv.model_id() == "http:StubAdapter"

    def test_returns_adapter_output_as_steering(self):
        adv = HttpAdvisor(StubAdapter("check edge cases"))
        advice = adv.generate_advice({"prompt": "fix the bug"})
        assert advice.steering_text == "check edge cases"
        assert advice.confidence == 0.8

    def test_passes_metadata_through(self):
        meta = {"provider": "ollama", "model": "gemma4", "usage": {}}
        adv = HttpAdvisor(StubAdapter("x", meta))
        advice = adv.generate_advice({"prompt": "y"})
        assert advice.metadata["provider"] == "ollama"
        assert advice.metadata["model"] == "gemma4"

    def test_custom_system_prompt(self):
        calls = []

        class CaptureAdapter(Adapter):
            def call(self, prompt, advice):
                calls.append(advice.steering_text)
                return "ok", {}

        adv = HttpAdvisor(CaptureAdapter(), system_prompt="be brief")
        adv.generate_advice({"prompt": "x"})
        assert calls[0] == "be brief"

    def test_strips_whitespace(self):
        adv = HttpAdvisor(StubAdapter("  padded output  \n"))
        advice = adv.generate_advice({"prompt": "x"})
        assert advice.steering_text == "padded output"

    def test_domain_from_context(self):
        adv = HttpAdvisor(StubAdapter("x"))
        advice = adv.generate_advice({"prompt": "y", "domain": "security"})
        assert advice.domain == "security"
