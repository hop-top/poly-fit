"""Tests for session-to-trace converter."""
from __future__ import annotations

from fit.training.usp_spec import UspSession, UspToolCall, UspTurn


def _simple_session() -> UspSession:
    return UspSession(
        id="ses-001",
        turns=[
            UspTurn(role="system", content="You are helpful.", timestamp="T0"),
            UspTurn(role="user", content="How do I test?", timestamp="T1"),
            UspTurn(role="assistant", content="Use pytest.", timestamp="T2"),
        ],
        cli="claude",
        project_cwd="/proj",
        started_at="T0",
        git_branch="main",
    )


def _multi_exchange_session() -> UspSession:
    return UspSession(
        id="ses-002",
        turns=[
            UspTurn(role="system", content="Coding assistant.", timestamp="T0"),
            UspTurn(role="user", content="Find files", timestamp="T1"),
            UspTurn(
                role="assistant", content="Found them.",
                timestamp="T2",
                tool_calls=[
                    UspToolCall(name="Glob", input={"p": "*.py"}, output="a.py"),
                ],
            ),
            UspTurn(role="user", content="Read a.py", timestamp="T3"),
            UspTurn(
                role="assistant", content="Here it is.",
                timestamp="T4",
                tool_calls=[
                    UspToolCall(name="Read", input={"f": "a.py"}, output="code"),
                ],
            ),
        ],
        cli="claude",
        project_cwd="/proj",
    )


def _error_session() -> UspSession:
    """Session where tool call has is_error semantics (output contains error)."""
    return UspSession(
        id="ses-003",
        turns=[
            UspTurn(role="user", content="Run test", timestamp="T0"),
            UspTurn(
                role="assistant", content="Running.",
                timestamp="T1",
                tool_calls=[
                    UspToolCall(
                        name="Bash",
                        input={"command": "pytest"},
                        output="FAILED - TypeError",
                    ),
                ],
            ),
            UspTurn(role="user", content="Fix it", timestamp="T2"),
            UspTurn(role="assistant", content="Added null guard.", timestamp="T3"),
        ],
        cli="claude",
        project_cwd="/proj",
    )


class TestSessionConverter:
    def test_single_exchange_produces_one_trace(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_simple_session())
        assert len(records) == 1

    def test_trace_record_fields(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_simple_session())
        rec = records[0]
        assert rec.session_id == "ses-001"
        assert rec.prompt == "How do I test?"
        assert rec.advice_text == "Use pytest."
        assert rec.id  # non-empty

    def test_multi_exchange_produces_multiple_traces(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_multi_exchange_session())
        assert len(records) == 2

    def test_tool_calls_in_metadata(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_multi_exchange_session())
        rec = records[0]
        assert "tool_calls" in rec.metadata
        assert rec.metadata["tool_calls"][0]["name"] == "Glob"

    def test_context_includes_project_info(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_simple_session())
        rec = records[0]
        assert "project_cwd" in rec.context
        assert rec.context["project_cwd"] == "/proj"

    def test_context_includes_git_branch(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_simple_session())
        rec = records[0]
        assert rec.context.get("git_branch") == "main"

    def test_frontier_output_is_assistant_text(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_simple_session())
        assert records[0].frontier_output == "Use pytest."

    def test_frontier_model_is_cli(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_simple_session())
        assert records[0].frontier_model == "claude"

    def test_derive_reward_positive_for_successful_tools(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_multi_exchange_session())
        assert records[0].reward_score is not None
        assert records[0].reward_score > 0.0

    def test_derive_reward_lower_for_errors(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_error_session())
        # First exchange has error tool output
        first_rec = records[0]
        assert first_rec.reward_score is not None
        assert first_rec.reward_score < 1.0

    def test_empty_session_produces_no_traces(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        empty = UspSession(id="ses-empty", turns=[])
        assert converter.convert(empty) == []

    def test_system_only_session_produces_no_traces(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        sys_only = UspSession(
            id="ses-sys",
            turns=[UspTurn(role="system", content="hi", timestamp="T0")],
        )
        assert converter.convert(sys_only) == []

    def test_advice_domain_defaults_to_coding(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        records = converter.convert(_simple_session())
        assert records[0].advice_domain == "coding"


class TestExtractAdviceCandidate:
    def test_system_turn_as_advice_context(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        session = _simple_session()
        candidate = converter.extract_advice_candidate(session.turns, 1)
        assert "helpful" in candidate.lower()

    def test_no_prior_system_returns_empty(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        turns = [UspTurn(role="user", content="hi", timestamp="T0")]
        candidate = converter.extract_advice_candidate(turns, 0)
        assert candidate == ""


class TestDeriveReward:
    def test_no_tool_calls_baseline(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        score = converter.derive_reward([], "Some output")
        assert 0.0 <= score <= 1.0

    def test_successful_tool_calls_boost(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        tcs = [UspToolCall(name="Read", input={}, output="content here")]
        score = converter.derive_reward(tcs, "Used the content.")
        assert score > 0.5

    def test_error_tool_calls_penalize(self):
        from fit.training.usp_converter import SessionConverter

        converter = SessionConverter()
        tcs = [UspToolCall(name="Bash", input={}, output="FAILED - Error")]
        score = converter.derive_reward(tcs, "It failed.")
        assert score < 0.7
