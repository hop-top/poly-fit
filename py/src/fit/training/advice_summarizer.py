"""Summarize raw extraction output into clean advisor steering text."""
from __future__ import annotations

import json
import re
from urllib.request import Request, urlopen

from .prompt_templates import PromptTemplate, get_template
from .tracer import TraceRecord


class AdviceSummarizer:
    """Converts raw extracted text into concise advisor steering."""

    def __init__(
        self,
        endpoint: str = "http://localhost:11434",
        model: str = "qwen3-coder:latest",
        batch_size: int = 5,
        template: PromptTemplate | None = None,
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._model = model
        self._batch_size = batch_size
        self._template = template or get_template(model)

    def summarize_records(
        self, records: list[TraceRecord],
    ) -> list[TraceRecord]:
        """Rewrite advice_text for all records in batched LLM calls."""
        results: list[TraceRecord] = []
        for i in range(0, len(records), self._batch_size):
            batch = records[i:i + self._batch_size]
            summaries = self._summarize_batch(batch)
            for rec, summary in zip(batch, summaries):
                if summary:
                    results.append(TraceRecord(
                        id=rec.id,
                        session_id=rec.session_id,
                        timestamp=rec.timestamp,
                        prompt=rec.prompt,
                        context=rec.context,
                        advice_text=summary,
                        advice_domain=rec.advice_domain,
                        advice_confidence=rec.advice_confidence,
                        frontier_output=rec.frontier_output,
                        frontier_model=rec.frontier_model,
                        reward_score=rec.reward_score,
                        reward_breakdown=rec.reward_breakdown,
                        metadata=rec.metadata,
                    ))
                else:
                    results.append(rec)
        return results

    def _summarize_batch(
        self, records: list[TraceRecord],
    ) -> list[str]:
        lines = []
        for j, rec in enumerate(records):
            raw = rec.advice_text[:300].replace("\n", " ")
            ctx = rec.prompt[:100].replace("\n", " ")
            lines.append(
                f"{j + 1}. Context: {ctx}\n"
                f"   Raw: {raw}"
            )
        prompt = self._template.summarize_advice.format(
            items="\n".join(lines),
        )
        raw = self._call_llm(prompt, max_tokens=len(records) * 50)
        return self._parse_batch(raw, len(records))

    def _call_llm(self, prompt: str, max_tokens: int) -> str:
        payload = json.dumps({
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": max_tokens},
        }).encode()
        req = Request(
            f"{self._endpoint}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            return data.get("message", {}).get("content", "").strip()
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _parse_batch(raw: str, expected: int) -> list[str]:
        results: dict[int, str] = {}
        current_idx = -1
        current_lines: list[str] = []

        for line in raw.strip().split("\n"):
            match = re.match(r"(\d+)\.\s*(.+)", line.strip())
            if match:
                if current_idx >= 0 and current_lines:
                    text = " ".join(current_lines).strip()
                    if len(text) > 10 and current_idx < expected:
                        results[current_idx] = text
                current_idx = int(match.group(1)) - 1
                current_lines = [match.group(2).strip()]
            elif current_idx >= 0 and line.strip():
                current_lines.append(line.strip())

        if current_idx >= 0 and current_lines:
            text = " ".join(current_lines).strip()
            if len(text) > 10 and current_idx < expected:
                results[current_idx] = text

        return [results.get(i, "") for i in range(expected)]
