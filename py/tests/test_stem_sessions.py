"""Tests for fit.training.stem_sessions (stem CLI session source)."""
from __future__ import annotations

import json
import subprocess

from fit.training import stem_sessions


def _proc(stdout="", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


ENVELOPE = {
    "id": "abc",
    "source": {"kind": "claude-code", "version": "1"},
    "created_at": "2026-01-01T00:00:00Z",
    "turns": [
        {"role": "user", "created_at": "t1",
         "content": [{"type": "text", "text": "fix it"}]},
        {"role": "assistant", "created_at": "t2",
         "content": [
             {"type": "thinking"},
             {"type": "text", "text": "running"},
             {"type": "tool_call", "call_id": "c1", "name": "Bash",
              "input": {"cmd": "ls"}},
         ]},
        {"role": "tool", "created_at": "t3",
         "content": [{"type": "tool_result", "call_id": "c1", "output": "a.py"}]},
        {"role": "assistant", "created_at": "t4",
         "content": [{"type": "text", "text": "done"}]},
    ],
}


def test_list_filters_and_builds_cmd(monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen["cmd"] = cmd
        return _proc(json.dumps({"sessions": [{"id": "a", "turn_count": 12}]}))

    monkeypatch.setattr(stem_sessions.subprocess, "run", run)
    out = stem_sessions.list_sessions()
    assert out == [{"id": "a", "turn_count": 12}]
    assert seen["cmd"][:3] == ["stem", "sessions", "list"]
    assert "--format" in seen["cmd"] and "json" in seen["cmd"]
    assert "claude-code" in seen["cmd"]


def test_list_missing_binary_is_graceful(monkeypatch):
    def run(*a, **k):
        raise FileNotFoundError("stem")

    monkeypatch.setattr(stem_sessions.subprocess, "run", run)
    logs = []
    assert stem_sessions.list_sessions(log=logs.append) == []
    assert logs


def test_list_nonzero_and_bad_json(monkeypatch):
    monkeypatch.setattr(
        stem_sessions.subprocess, "run", lambda *a, **k: _proc("", 2, "boom")
    )
    assert stem_sessions.list_sessions() == []
    monkeypatch.setattr(
        stem_sessions.subprocess, "run", lambda *a, **k: _proc("nope")
    )
    assert stem_sessions.list_sessions() == []


def test_load_session_maps_envelope(monkeypatch):
    monkeypatch.setattr(
        stem_sessions.subprocess, "run",
        lambda *a, **k: _proc(json.dumps(ENVELOPE)),
    )
    s = stem_sessions.load_session("abc")
    assert s is not None
    assert s.id == "abc" and s.cli == "claude"
    assert [t.role for t in s.turns] == ["user", "assistant", "assistant"]
    assert s.turns[1].content == "running"
    assert s.turns[1].tool_calls[0].name == "Bash"
    assert s.turns[1].tool_calls[0].output == "a.py"
    assert s.started_at == "2026-01-01T00:00:00Z"


def test_load_session_failure_returns_none(monkeypatch):
    monkeypatch.setattr(
        stem_sessions.subprocess, "run", lambda *a, **k: _proc("", 3)
    )
    assert stem_sessions.load_session("zzz") is None


def test_load_sessions_samples_by_turns(monkeypatch):
    listing = {"sessions": [
        {"id": "short", "turn_count": 3},
        {"id": "ok", "turn_count": 20},
        {"id": "huge", "turn_count": 900},
    ]}

    def run(cmd, **kw):
        if cmd[2] == "list":
            return _proc(json.dumps(listing))
        return _proc(json.dumps({**ENVELOPE, "id": cmd[3]}))

    monkeypatch.setattr(stem_sessions.subprocess, "run", run)
    res = stem_sessions.load_sessions(max_count=5, max_turns=500, seed=1)
    assert [(c, s.id) for c, s in res] == [("claude", "ok")]
