"""Gemini CLI session reader: parse JSON into UspSession-compatible objects."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .usp_spec import UspSession, UspToolCall, UspTurn

_ROLE_MAP = {"gemini": "assistant", "user": "user"}


@dataclass
class GeminiSession:
    """Parsed Gemini session with thoughts preserved."""

    id: str
    turns: list[UspTurn]
    cli: str = "gemini"
    started_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_usp(self) -> UspSession:
        return UspSession(
            id=self.id,
            turns=self.turns,
            cli=self.cli,
            started_at=self.started_at,
            metadata=dict(self.metadata),
        )


class GeminiSessionReader:
    """Read Gemini CLI session JSON files."""

    def load_from_json(self, path: str | Path) -> list[GeminiSession]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return [self._parse_session(data)]

    def load_from_dir(self, path: str | Path) -> list[GeminiSession]:
        path = Path(path)
        if not path.is_dir():
            raise NotADirectoryError(f"Directory not found: {path}")
        sessions: list[GeminiSession] = []
        for f in sorted(path.glob("session-*.json")):
            try:
                sessions.extend(self.load_from_json(f))
            except (json.JSONDecodeError, KeyError):
                continue
        return sessions

    def _parse_session(self, data: dict[str, Any]) -> GeminiSession:
        sid = data.get("sessionId", "")
        started = data.get("startTime", "")
        messages = data.get("messages", [])

        turns: list[UspTurn] = []
        thoughts_by_turn: dict[int, list[dict[str, str]]] = {}

        for msg in messages:
            msg_type = msg.get("type", "")
            role = _ROLE_MAP.get(msg_type)
            if role is None:
                continue

            content = self._extract_content(msg.get("content", ""))
            tool_calls = self._extract_tool_calls(msg.get("toolCalls", []))

            idx = len(turns)
            turns.append(UspTurn(
                role=role,
                content=content,
                timestamp=msg.get("timestamp", ""),
                tool_calls=tool_calls,
            ))

            raw_thoughts = msg.get("thoughts", [])
            if raw_thoughts:
                thoughts_by_turn[idx] = [
                    {"subject": t.get("subject", ""),
                     "description": t.get("description", "")}
                    for t in raw_thoughts
                ]

        meta: dict[str, Any] = {}
        if thoughts_by_turn:
            meta["thoughts_by_turn"] = thoughts_by_turn

        return GeminiSession(
            id=sid,
            turns=turns,
            started_at=started,
            metadata=meta,
        )

    @staticmethod
    def _extract_content(raw: str | list[Any]) -> str:
        if isinstance(raw, str):
            return raw
        if isinstance(raw, list):
            parts: list[str] = []
            for item in raw:
                if isinstance(item, dict):
                    parts.append(item.get("text", ""))
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(p for p in parts if p)
        return ""

    @staticmethod
    def _extract_tool_calls(
        raw_calls: list[dict[str, Any]],
    ) -> list[UspToolCall]:
        calls: list[UspToolCall] = []
        for tc in raw_calls:
            output = ""
            results = tc.get("result", [])
            if results and isinstance(results, list):
                resp = results[0]
                if isinstance(resp, dict):
                    fn_resp = resp.get("functionResponse", {})
                    inner = fn_resp.get("response", {})
                    output = inner.get("output", "")
            calls.append(UspToolCall(
                name=tc.get("name", ""),
                input=tc.get("args", {}),
                output=output,
            ))
        return calls
