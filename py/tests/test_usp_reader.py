"""Tests for USP session reader adapter."""
from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parents[2] / "spec" / "v1.0" / "fixtures" / "usp-sessions"


class TestLoadFromJsonl:
    def test_simple_single_turn(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "simple-single-turn.jsonl")
        assert len(sessions) == 1
        s = sessions[0]
        assert s.id == "ses-001"
        assert s.project_cwd == "/home/user/project"
        assert len(s.turns) == 3  # system + user + assistant

    def test_multi_turn_with_tools(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "multi-turn-with-tools.jsonl")
        assert len(sessions) == 1
        s = sessions[0]
        assert s.id == "ses-002"
        assert s.git_branch == "feat/login"

        # Assistant turns with tool_use blocks should have tool_calls populated
        assistant_turns = [t for t in s.turns if t.role == "assistant"]
        tool_turn = assistant_turns[0]
        assert len(tool_turn.tool_calls) == 1
        assert tool_turn.tool_calls[0].name == "Glob"

    def test_tool_call_output_populated_from_tool_result(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "multi-turn-with-tools.jsonl")
        s = sessions[0]
        assistant_turns = [t for t in s.turns if t.role == "assistant"]
        tc = assistant_turns[0].tool_calls[0]
        assert "src/app.py" in tc.output

    def test_session_with_errors(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "session-with-errors.jsonl")
        assert len(sessions) == 1
        s = sessions[0]
        assert s.id == "ses-003"
        assert s.git_branch == "fix/null-ref"

    def test_skips_queue_operations(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "mixed-with-skip.jsonl")
        assert len(sessions) == 1
        s = sessions[0]
        # queue-operation lines should be skipped
        for turn in s.turns:
            assert turn.role in ("user", "assistant", "system")

    def test_multi_segment_concatenation(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "multi-segment.jsonl")
        assert len(sessions) == 1
        s = sessions[0]
        assert len(s.turns) >= 4  # system + 2 user + 2 assistant

    def test_file_not_found(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        with pytest.raises(FileNotFoundError):
            reader.load_from_jsonl(Path("/nonexistent/path.jsonl"))

    def test_session_started_at(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "simple-single-turn.jsonl")
        assert sessions[0].started_at == "2025-03-15T10:00:00Z"

    def test_session_version(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "simple-single-turn.jsonl")
        assert sessions[0].version == "1.2.0"


class TestLoadFromDir:
    def test_loads_all_sessions(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_dir(FIXTURES)
        assert len(sessions) >= 5  # one per fixture file

    def test_dir_not_found(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        with pytest.raises(NotADirectoryError):
            reader.load_from_dir(Path("/nonexistent/dir"))

    def test_session_ids_unique_per_file(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_dir(FIXTURES)
        ids = [s.id for s in sessions]
        assert len(ids) == len(set(ids))


class TestTextExtraction:
    def test_text_content_extracted(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "simple-single-turn.jsonl")
        user_turn = next(t for t in sessions[0].turns if t.role == "user")
        assert "virtualenv" in user_turn.content

    def test_mixed_content_blocks(self):
        from fit.training.usp_reader import UspSessionReader

        reader = UspSessionReader()
        sessions = reader.load_from_jsonl(FIXTURES / "multi-turn-with-tools.jsonl")
        # Second assistant turn has tool_use + text blocks
        assistant_turns = [t for t in sessions[0].turns if t.role == "assistant"]
        last_assistant = assistant_turns[-1]
        assert "Flask" in last_assistant.content or "app.py" in last_assistant.content
