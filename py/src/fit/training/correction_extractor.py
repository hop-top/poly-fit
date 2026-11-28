"""Extract self-correction patterns from session tool call sequences."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.request import Request, urlopen

from .tracer import TraceRecord
from .usp_spec import UspSession

_ERROR_RE = re.compile(
    r"error|Error|ENOENT|not found|Not found|failed|Failed|"
    r"No such|permission denied|traceback|Exception|Exit code [1-9]|"
    r"ModuleNotFoundError|ImportError|FileNotFoundError|"
    r"command not found|No matches",
    re.IGNORECASE,
)


@dataclass
class CorrectionPattern:
    """A detected fail→success sequence."""

    failed_calls: list[tuple[str, str, str]]  # (tool, input, error_output)
    successful_call: tuple[str, str, str]  # (tool, input, success_output)
    context_before: str = ""
    intent: str = ""
    lesson: str = ""
    confidence: float = 0.0


def _is_error(output: str) -> bool:
    if not output or len(output) < 5:
        return False
    return bool(_ERROR_RE.search(output))


def _tc_tuple(tc: Any) -> tuple[str, str, str]:
    inp = str(tc.input)[:500] if tc.input else ""
    out = str(tc.output)[:500] if tc.output else ""
    return (tc.name, inp, out)


def extract_patterns_from_session(
    session: UspSession,
    lookahead: int = 4,
) -> list[CorrectionPattern]:
    """Scan session turns for fail→success tool call sequences."""
    patterns: list[CorrectionPattern] = []
    turns = session.turns
    used: set[int] = set()

    for i, turn in enumerate(turns):
        if i in used:
            continue
        for tc in turn.tool_calls:
            out = str(tc.output) if tc.output else ""
            if not _is_error(out):
                continue

            failed: list[tuple[str, str, str]] = [_tc_tuple(tc)]

            # Scan ahead for more failures then a success
            success = None
            for j in range(i + 1, min(i + lookahead + 1, len(turns))):
                for ntc in turns[j].tool_calls:
                    nout = str(ntc.output) if ntc.output else ""
                    if _is_error(nout):
                        failed.append(_tc_tuple(ntc))
                    elif nout.strip():
                        success = _tc_tuple(ntc)
                        used.add(j)
                        break
                if success:
                    break

            if not success:
                continue

            # Find context: last user turn before failure
            ctx = ""
            for k in range(i - 1, max(i - 5, -1), -1):
                if turns[k].role == "user" and turns[k].content.strip():
                    ctx = turns[k].content[:500]
                    break

            patterns.append(CorrectionPattern(
                failed_calls=failed,
                successful_call=success,
                context_before=ctx,
            ))

    return patterns


class CorrectionExtractor:
    """Labels correction patterns via LLM and converts to TraceRecords."""

    def __init__(
        self,
        endpoint: str = "http://localhost:11434",
        model: str = "qwen3-coder:latest",
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._model = model

    def label_pattern(self, pattern: CorrectionPattern) -> CorrectionPattern:
        """Use LLM to extract intent + lesson from a correction pattern."""
        failed_desc = "\n".join(
            f"  {i+1}. {name}({inp[:100]}) → {out[:100]}"
            for i, (name, inp, out) in enumerate(pattern.failed_calls)
        )
        sname, sinp, sout = pattern.successful_call
        prompt = (
            f"A coding agent tried these tool calls:\n"
            f"FAILED:\n{failed_desc}\n"
            f"SUCCEEDED:\n  {sname}({sinp[:100]}) → {sout[:100]}\n\n"
            f"Context: {pattern.context_before[:200]}\n\n"
            f"Reply ONLY with JSON: "
            f'{{\"intent\": \"3-5 word intent\", '
            f'\"lesson\": \"one sentence advice for next time\", '
            f'\"confidence\": 0.0-1.0}}'
        )
        payload = json.dumps({
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 100},
        }).encode()
        req = Request(
            f"{self._endpoint}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
            raw = data.get("message", {}).get("content", "")
            # Extract JSON from response (may have markdown wrapping)
            match = re.search(r"\{[^}]+\}", raw)
            if match:
                parsed = json.loads(match.group())
                pattern.intent = parsed.get("intent", "")
                pattern.lesson = parsed.get("lesson", "")
                pattern.confidence = float(parsed.get("confidence", 0.5))
        except Exception:  # noqa: BLE001, S110
            pass
        return pattern

    def to_trace_record(self, pattern: CorrectionPattern) -> TraceRecord:
        """Convert a labeled pattern to a TraceRecord."""
        if not pattern.intent:
            self.label_pattern(pattern)
        return TraceRecord(
            id=str(uuid.uuid4()),
            session_id="correction",
            timestamp=datetime.now(UTC).isoformat(),
            prompt=pattern.context_before[:500],
            context={"correction": True},
            advice_text=pattern.lesson,
            advice_domain="correction",
            advice_confidence=pattern.confidence,
            frontier_output=pattern.successful_call[2][:200],
            frontier_model="session",
            reward_score=0.95,
            reward_breakdown={"correction": 1.0},
            metadata={
                "failed_tools": [f[0] for f in pattern.failed_calls],
                "successful_tool": pattern.successful_call[0],
                "intent": pattern.intent,
            },
        )
