"""Tests for ReasoningChainExtractor — reasoning→action pattern mining."""
from __future__ import annotations

from fit.training.reasoning_extractor import (
    ReasoningChain,
    extract_reasoning_chains,
    to_trace_record,
)
from fit.training.usp_spec import UspSession, UspToolCall, UspTurn


def _turn(role: str, content: str = "", tool_calls: list | None = None):
    return UspTurn(
        role=role,
        content=content,
        timestamp="2026-01-01T00:00:00Z",
        tool_calls=tool_calls or [],
    )


def _tc(name: str, inp: str, output: str):
    return UspToolCall(name=name, input=inp, output=output)


def _session(turns: list[UspTurn]) -> UspSession:
    return UspSession(
        id="test-session",
        cli="claude",
        project_cwd="/test",
        started_at="2026-01-01T00:00:00Z",
        turns=turns,
    )


class TestReasoningChain:
    def test_fields(self):
        c = ReasoningChain(
            reasoning_text="let me check the config",
            action_tool="Read",
            action_input="/etc/config",
            action_succeeded=True,
            context="user asked about config",
        )
        assert c.reasoning_text == "let me check the config"
        assert c.action_tool == "Read"
        assert c.action_succeeded is True


class TestExtractReasoningChains:
    def test_text_then_tool_call(self):
        turns = [
            _turn("user", "find the config file"),
            _turn("assistant", "Let me check the project root"),
            _turn("assistant", "", [
                _tc("Read", "/project/config.yaml", "key: value"),
            ]),
        ]
        chains = extract_reasoning_chains(_session(turns))
        assert len(chains) >= 1
        assert "let me" in chains[0].reasoning_text.lower()
        assert chains[0].action_tool == "Read"
        assert chains[0].action_succeeded is True

    def test_reasoning_with_failed_tool(self):
        turns = [
            _turn("user", "read the file"),
            _turn("assistant", "I'll try reading the path"),
            _turn("assistant", "", [
                _tc("Read", "/bad/path", "Error: ENOENT not found"),
            ]),
        ]
        chains = extract_reasoning_chains(_session(turns))
        assert len(chains) >= 1
        assert chains[0].action_succeeded is False

    def test_no_reasoning_phrase_skipped(self):
        turns = [
            _turn("user", "do something"),
            _turn("assistant", "Here is the output."),
            _turn("assistant", "", [
                _tc("Bash", "ls", "file.txt"),
            ]),
        ]
        chains = extract_reasoning_chains(_session(turns))
        assert len(chains) == 0

    def test_multiple_reasoning_phrases(self):
        turns = [
            _turn("user", "fix the build"),
            _turn("assistant", "Since the build failed, first I need to check logs"),
            _turn("assistant", "", [
                _tc("Bash", "cat build.log", "error on line 42"),
            ]),
            _turn("assistant", "Because the error is on line 42, I'll fix it"),
            _turn("assistant", "", [
                _tc("Edit", "src/main.py", "fixed"),
            ]),
        ]
        chains = extract_reasoning_chains(_session(turns))
        assert len(chains) == 2
        assert chains[0].action_tool == "Bash"
        assert chains[1].action_tool == "Edit"

    def test_same_turn_text_and_tool(self):
        """Assistant turn with both text content and tool_calls."""
        turns = [
            _turn("user", "check the file"),
            _turn("assistant", "Looking at this, I'll read it", [
                _tc("Read", "/file.txt", "contents"),
            ]),
        ]
        chains = extract_reasoning_chains(_session(turns))
        assert len(chains) >= 1
        assert chains[0].action_tool == "Read"

    def test_captures_context(self):
        turns = [
            _turn("user", "deploy the service"),
            _turn("assistant", "Let me check the deployment config"),
            _turn("assistant", "", [
                _tc("Read", "deploy.yaml", "image: app:latest"),
            ]),
        ]
        chains = extract_reasoning_chains(_session(turns))
        assert len(chains) >= 1
        assert "deploy" in chains[0].context.lower()

    def test_empty_session(self):
        chains = extract_reasoning_chains(_session([]))
        assert chains == []

    def test_user_only_turns(self):
        turns = [
            _turn("user", "hello"),
            _turn("user", "anyone there?"),
        ]
        chains = extract_reasoning_chains(_session(turns))
        assert chains == []


class TestToTraceRecord:
    def test_successful_chain(self):
        chain = ReasoningChain(
            reasoning_text="Let me check the config",
            action_tool="Read",
            action_input="/config.yaml",
            action_succeeded=True,
            context="find config",
        )
        rec = to_trace_record(chain)
        assert rec.advice_text == "Let me check the config"
        assert rec.advice_domain == "reasoning"
        assert rec.reward_score == 0.85

    def test_failed_chain(self):
        chain = ReasoningChain(
            reasoning_text="I'll try this path",
            action_tool="Read",
            action_input="/bad",
            action_succeeded=False,
            context="find file",
        )
        rec = to_trace_record(chain)
        assert rec.reward_score == 0.3

    def test_trace_record_fields(self):
        chain = ReasoningChain(
            reasoning_text="Because the test fails, I need to fix it",
            action_tool="Edit",
            action_input="test.py",
            action_succeeded=True,
            context="fix tests",
        )
        rec = to_trace_record(chain)
        assert rec.session_id == "reasoning"
        assert rec.id  # non-empty UUID
        assert rec.timestamp  # non-empty
