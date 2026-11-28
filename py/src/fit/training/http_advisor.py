"""Advisor backed by any frontier LLM via fit's adapter layer."""
from __future__ import annotations

from typing import Any

from ..adapters.base import Adapter
from ..advisor import Advisor
from ..types import Advice

_DEFAULT_SYSTEM = (
    "You are a coding advisor. Given the context, generate "
    "a concise steering instruction (1-3 sentences) that "
    "will help a frontier LLM produce better output. Focus "
    "on approach, constraints, and common pitfalls."
)


class HttpAdvisor(Advisor):
    """Generates steering advice via any fit adapter.

    Works with all providers: Anthropic, OpenAI, Ollama, or any
    adapter implementing the fit Adapter protocol.
    """

    def __init__(
        self,
        adapter: Adapter,
        system_prompt: str = _DEFAULT_SYSTEM,
    ) -> None:
        self._adapter = adapter
        self._system = system_prompt

    def generate_advice(self, context: dict[str, Any]) -> Advice:
        prompt = context.get("prompt", "")
        domain = context.get("domain", "coding")

        steering_request = Advice(
            domain=domain,
            steering_text=self._system,
            confidence=1.0,
        )
        output, metadata = self._adapter.call(prompt, steering_request)

        return Advice(
            domain=domain,
            steering_text=output.strip(),
            confidence=0.8,
            metadata={
                "provider": metadata.get("provider", "unknown"),
                "model": metadata.get("model", "unknown"),
                "usage": metadata.get("usage", {}),
            },
        )

    def model_id(self) -> str:
        cls_name = type(self._adapter).__name__
        return f"http:{cls_name}"
