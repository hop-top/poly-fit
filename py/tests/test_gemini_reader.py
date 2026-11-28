"""Tests for Gemini session reader — JSON parser + UspSession mapper."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fit.training.gemini_reader import GeminiSession, GeminiSessionReader

# ── fixtures ──────────────────────────────────────────────────────────

def _gemini_msg(
    type_: str,
    content: str,
    *,
    thoughts: list[dict[str, str]] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    msg_id: str = "msg-1",
    ts: str = "2026-04-12T10:57:52.000Z",
    model: str = "gemini-3-flash-preview",
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "id": msg_id,
        "timestamp": ts,
        "type": type_,
        "content": content,
    }
    if thoughts:
        msg["thoughts"] = thoughts
    if tool_calls:
        msg["toolCalls"] = tool_calls
    if type_ == "gemini":
        msg["model"] = model
    return msg


def _session_json(
    messages: list[dict[str, Any]],
    *,
    session_id: str = "abc-123",
    start_time: str = "2026-04-12T10:00:00.000Z",
) -> dict[str, Any]:
    return {
        "sessionId": session_id,
        "startTime": start_time,
        "lastUpdated": "2026-04-12T11:00:00.000Z",
        "messages": messages,
    }


MINIMAL_SESSION = _session_json([
    _gemini_msg("user", "hello"),
    _gemini_msg("gemini", "hi there", ts="2026-04-12T10:58:00.000Z"),
])

THOUGHTS_SESSION = _session_json([
    _gemini_msg("user", "explain caching"),
    _gemini_msg(
        "gemini", "Here's my take on caching.",
        thoughts=[
            {"subject": "Inspecting cache layer",
             "description": "Looking at the cache config..."},
            {"subject": "Defining strategy",
             "description": "Redis vs memcached comparison."},
        ],
        ts="2026-04-12T10:58:00.000Z",
    ),
])

TOOLCALL_SESSION = _session_json([
    _gemini_msg("user", "list files"),
    _gemini_msg(
        "gemini", "Running ls.",
        tool_calls=[{
            "id": "tc-1",
            "name": "run_shell_command",
            "args": {"command": "ls"},
            "result": [{"functionResponse": {
                "response": {"output": "file1.txt\nfile2.txt"},
            }}],
            "status": "success",
        }],
        ts="2026-04-12T10:58:01.000Z",
    ),
])

INFO_SESSION = _session_json([
    _gemini_msg("info", "Update available!"),
    _gemini_msg("user", "do something"),
    _gemini_msg("gemini", "done", ts="2026-04-12T10:58:02.000Z"),
])

MULTI_THOUGHT_SESSION = _session_json([
    _gemini_msg("user", "build a CLI"),
    _gemini_msg(
        "gemini", "First, scaffolding.",
        thoughts=[{"subject": "Inspecting project",
                   "description": "Checking go.mod..."}],
        ts="2026-04-12T10:58:00.000Z",
    ),
    _gemini_msg("user", "add tests"),
    _gemini_msg(
        "gemini", "Writing tests now.",
        thoughts=[
            {"subject": "Analyzing coverage",
             "description": "Coverage is at 40%"},
            {"subject": "Defining test plan",
             "description": "Table-driven tests for all commands."},
        ],
        ts="2026-04-12T10:59:00.000Z",
    ),
])


def _write_session(tmp_path: Path, data: dict[str, Any],
                   name: str = "session-2026-04-12.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


# ── GeminiSessionReader.load_from_json ────────────────────────────────

class TestLoadFromJson:
    def test_minimal(self, tmp_path: Path) -> None:
        path = _write_session(tmp_path, MINIMAL_SESSION)
        reader = GeminiSessionReader()
        sessions = reader.load_from_json(path)

        assert len(sessions) == 1
        s = sessions[0]
        assert isinstance(s, GeminiSession)
        assert s.id == "abc-123"
        assert s.cli == "gemini"
        assert len(s.turns) == 2
        assert s.turns[0].role == "user"
        assert s.turns[1].role == "assistant"

    def test_thoughts_preserved(self, tmp_path: Path) -> None:
        path = _write_session(tmp_path, THOUGHTS_SESSION)
        sessions = GeminiSessionReader().load_from_json(path)
        s = sessions[0]

        # thoughts stored in session metadata keyed by turn index
        assert "thoughts_by_turn" in s.metadata
        thoughts = s.metadata["thoughts_by_turn"]
        assert 1 in thoughts  # turn index 1 = assistant turn
        assert len(thoughts[1]) == 2
        assert thoughts[1][0]["subject"] == "Inspecting cache layer"

    def test_tool_calls_mapped(self, tmp_path: Path) -> None:
        path = _write_session(tmp_path, TOOLCALL_SESSION)
        sessions = GeminiSessionReader().load_from_json(path)
        assistant_turn = sessions[0].turns[1]

        assert len(assistant_turn.tool_calls) == 1
        tc = assistant_turn.tool_calls[0]
        assert tc.name == "run_shell_command"
        assert tc.input == {"command": "ls"}
        assert "file1.txt" in tc.output

    def test_info_messages_skipped(self, tmp_path: Path) -> None:
        path = _write_session(tmp_path, INFO_SESSION)
        sessions = GeminiSessionReader().load_from_json(path)
        roles = [t.role for t in sessions[0].turns]
        assert "info" not in roles
        assert roles == ["user", "assistant"]

    def test_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            GeminiSessionReader().load_from_json("/nonexistent.json")

    def test_user_content_list(self, tmp_path: Path) -> None:
        """Gemini user content can be list of {text: ...} dicts."""
        data = _session_json([
            _gemini_msg("user", [{"text": "hello world"}]),  # type: ignore[arg-type]
            _gemini_msg("gemini", "ok", ts="2026-04-12T10:58:00.000Z"),
        ])
        path = _write_session(tmp_path, data)
        sessions = GeminiSessionReader().load_from_json(path)
        assert sessions[0].turns[0].content == "hello world"


# ── GeminiSessionReader.load_from_dir ─────────────────────────────────

class TestLoadFromDir:
    def test_scans_session_files(self, tmp_path: Path) -> None:
        _write_session(tmp_path, MINIMAL_SESSION, "session-a.json")
        _write_session(tmp_path, THOUGHTS_SESSION, "session-b.json")
        sessions = GeminiSessionReader().load_from_dir(tmp_path)
        assert len(sessions) == 2

    def test_ignores_non_session_files(self, tmp_path: Path) -> None:
        _write_session(tmp_path, MINIMAL_SESSION, "session-a.json")
        (tmp_path / "other.json").write_text("{}", encoding="utf-8")
        sessions = GeminiSessionReader().load_from_dir(tmp_path)
        assert len(sessions) == 1

    def test_empty_dir(self, tmp_path: Path) -> None:
        sessions = GeminiSessionReader().load_from_dir(tmp_path)
        assert sessions == []

    def test_not_a_dir(self, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("x")
        with pytest.raises(NotADirectoryError):
            GeminiSessionReader().load_from_dir(f)


# ── GeminiSession.to_usp ─────────────────────────────────────────────

class TestToUsp:
    def test_converts_to_usp(self, tmp_path: Path) -> None:
        path = _write_session(tmp_path, THOUGHTS_SESSION)
        gsessions = GeminiSessionReader().load_from_json(path)
        usp = gsessions[0].to_usp()

        assert usp.id == "abc-123"
        assert usp.cli == "gemini"
        assert len(usp.turns) == 2
        assert "thoughts_by_turn" in usp.metadata

    def test_usp_turns_match(self, tmp_path: Path) -> None:
        path = _write_session(tmp_path, MINIMAL_SESSION)
        gsession = GeminiSessionReader().load_from_json(path)[0]
        usp = gsession.to_usp()

        assert usp.turns[0].role == "user"
        assert usp.turns[0].content == "hello"
        assert usp.turns[1].role == "assistant"

    def test_multi_thoughts(self, tmp_path: Path) -> None:
        path = _write_session(tmp_path, MULTI_THOUGHT_SESSION)
        gsession = GeminiSessionReader().load_from_json(path)[0]
        usp = gsession.to_usp()

        tbt = usp.metadata["thoughts_by_turn"]
        assert len(tbt) == 2  # 2 turns with thoughts
