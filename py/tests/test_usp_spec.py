"""Tests for USP→fit mapping spec dataclasses."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest


def test_usp_tool_call_fields():
    from fit.training.usp_spec import UspToolCall

    tc = UspToolCall(name="Glob", input={"pattern": "*.py"}, output="a.py\nb.py")
    assert tc.name == "Glob"
    assert tc.input == {"pattern": "*.py"}
    assert tc.output == "a.py\nb.py"


def test_usp_tool_call_frozen():
    from fit.training.usp_spec import UspToolCall

    tc = UspToolCall(name="Read", input={}, output="")
    with pytest.raises(FrozenInstanceError):
        tc.name = "Write"


def test_usp_tool_call_defaults():
    from fit.training.usp_spec import UspToolCall

    tc = UspToolCall(name="Bash")
    assert tc.input == {}
    assert tc.output == ""


def test_usp_turn_fields():
    from fit.training.usp_spec import UspTurn

    turn = UspTurn(
        role="user",
        content="Hello",
        timestamp="2025-03-15T10:00:00Z",
    )
    assert turn.role == "user"
    assert turn.content == "Hello"
    assert turn.tool_calls == []


def test_usp_turn_with_tool_calls():
    from fit.training.usp_spec import UspToolCall, UspTurn

    tc = UspToolCall(name="Glob", input={"pattern": "*.py"}, output="a.py")
    turn = UspTurn(
        role="assistant",
        content="Let me search.",
        timestamp="2025-03-15T10:00:05Z",
        tool_calls=[tc],
    )
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "Glob"


def test_usp_turn_frozen():
    from fit.training.usp_spec import UspTurn

    turn = UspTurn(role="user", content="hi", timestamp="now")
    with pytest.raises(FrozenInstanceError):
        turn.role = "assistant"


def test_usp_session_fields():
    from fit.training.usp_spec import UspSession, UspTurn

    t1 = UspTurn(role="user", content="hi", timestamp="2025-03-15T10:00:00Z")
    t2 = UspTurn(role="assistant", content="hello", timestamp="2025-03-15T10:00:01Z")
    session = UspSession(
        id="ses-001",
        cli="claude",
        project_cwd="/home/user/proj",
        started_at="2025-03-15T10:00:00Z",
        turns=[t1, t2],
    )
    assert session.id == "ses-001"
    assert session.cli == "claude"
    assert session.project_cwd == "/home/user/proj"
    assert len(session.turns) == 2


def test_usp_session_defaults():
    from fit.training.usp_spec import UspSession

    session = UspSession(id="ses-x", turns=[])
    assert session.cli == ""
    assert session.project_cwd == ""
    assert session.started_at == ""
    assert session.git_branch == ""
    assert session.version == ""
    assert session.metadata == {}


def test_usp_session_frozen():
    from fit.training.usp_spec import UspSession

    session = UspSession(id="ses-x", turns=[])
    with pytest.raises(FrozenInstanceError):
        session.id = "ses-y"


def test_usp_session_mapping_has_field_map():
    from fit.training.usp_spec import UspSessionMapping

    m = UspSessionMapping()
    assert isinstance(m.field_map, dict)
    assert "sessionId" in m.field_map
    assert m.field_map["sessionId"] == "session_id"


def test_usp_session_mapping_has_turn_roles():
    from fit.training.usp_spec import UspSessionMapping

    m = UspSessionMapping()
    assert "user" in m.turn_roles
    assert "assistant" in m.turn_roles
    assert "system" in m.turn_roles


def test_usp_session_mapping_skip_types():
    from fit.training.usp_spec import UspSessionMapping

    m = UspSessionMapping()
    assert "queue-operation" in m.skip_types
