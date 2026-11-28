"""USP→fit mapping spec: dataclasses for session ingestion."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class UspToolCall:
    """Single tool invocation within an assistant turn."""

    name: str
    input: dict[str, Any] = field(default_factory=dict)
    output: str = ""


@dataclass(frozen=True)
class UspTurn:
    """One turn (user/assistant/system) in a USP session."""

    role: str
    content: str
    timestamp: str
    tool_calls: list[UspToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class UspSession:
    """Parsed USP session ready for conversion to TraceRecords."""

    id: str
    turns: list[UspTurn]
    cli: str = ""
    project_cwd: str = ""
    started_at: str = ""
    git_branch: str = ""
    version: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UspSessionMapping:
    """Documents which USP JSONL fields map to which TraceRecord fields."""

    field_map: dict[str, str] = field(default_factory=lambda: {
        "sessionId": "session_id",
        "timestamp": "timestamp",
        "cwd": "project_cwd",
        "message.content": "content",
        "message.role": "role",
        "gitBranch": "git_branch",
        "version": "version",
    })

    turn_roles: frozenset[str] = frozenset({"user", "assistant", "system"})

    skip_types: frozenset[str] = frozenset({"queue-operation"})
