"""Load Claude Code sessions through the stem CLI (crtx envelopes)."""
from __future__ import annotations

import json
import random
import subprocess
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .usp_spec import UspSession, UspToolCall, UspTurn

SOURCE_KIND = "claude-code"
_TIMEOUT = 30
_MIN_TURNS = 10


def _run_json(args: list[str], log: Callable[[str], None]) -> Any | None:
    """Run `stem ...`; return parsed JSON or None (stem absent/failing)."""
    try:
        r = subprocess.run(
            ["stem", *args],
            capture_output=True, text=True, timeout=_TIMEOUT, check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        log(f"  stem unavailable: {exc}")
        return None
    if r.returncode != 0:
        log(f"  stem {args[1]} failed: {r.stderr[:200]}")
        return None
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError as exc:
        log(f"  stem {args[1]} bad output: {exc}")
        return None


def list_sessions(
    source: str = SOURCE_KIND,
    log: Callable[[str], None] = lambda _m: None,
) -> list[dict[str, Any]]:
    """Session summaries (id, turn_count, ...) newest first; [] on failure."""
    doc = _run_json(
        ["sessions", "list", "--format", "json",
         "--source", source, "--limit", "0"],
        log,
    )
    if not isinstance(doc, dict):
        return []
    return list(doc.get("sessions", []))


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value)


def _envelope_to_session(env: dict[str, Any]) -> UspSession:
    outputs: dict[str, str] = {}
    for turn in env.get("turns", []):
        for part in turn.get("content", []):
            if part.get("type") == "tool_result":
                outputs[part.get("call_id", "")] = _as_text(part.get("output"))

    turns: list[UspTurn] = []
    for turn in env.get("turns", []):
        role = turn.get("role", "")
        if role not in ("user", "assistant", "system"):
            continue
        parts = turn.get("content", [])
        text = "\n".join(
            p.get("text", "") for p in parts if p.get("type") == "text"
        )
        calls = [
            UspToolCall(
                name=p.get("name", ""),
                input=p.get("input") or {},
                output=outputs.get(p.get("call_id", ""), ""),
            )
            for p in parts if p.get("type") == "tool_call"
        ]
        turns.append(UspTurn(
            role=role,
            content=text,
            timestamp=turn.get("created_at", ""),
            tool_calls=calls,
        ))
    return UspSession(
        id=env["id"],
        cli="claude",
        started_at=env.get("created_at", ""),
        turns=turns,
    )


def load_session(
    session_id: str,
    log: Callable[[str], None] = lambda _m: None,
) -> UspSession | None:
    """Fetch one session by id; None on any failure."""
    env = _run_json(["sessions", "show", session_id, "--format", "json"], log)
    if not isinstance(env, dict) or "id" not in env:
        return None
    return _envelope_to_session(env)


def load_sessions(
    max_count: int,
    max_turns: int,
    seed: int,
    log: Callable[[str], None] = lambda _m: None,
) -> list[tuple[str, UspSession]]:
    """Sample sessions with a useful turn count; [] when stem is absent."""
    good = [
        s for s in list_sessions(log=log)
        if _MIN_TURNS < s.get("turn_count", 0) < max_turns
    ]
    sample = random.Random(seed).sample(good, min(max_count, len(good)))
    result: list[tuple[str, UspSession]] = []
    for meta in sample:
        session = load_session(meta["id"], log)
        if session is not None:
            cwd = meta.get("cwd") or ""
            result.append(("claude", replace(session, project_cwd=cwd)))
    return result
