"""Tests for CorrectionExtractor — fail→success pattern mining."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from fit.training.correction_extractor import (
    CorrectionExtractor,
    CorrectionPattern,
    extract_patterns_from_session,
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


class TestCorrectionPattern:
    def test_fields(self):
        p = CorrectionPattern(
            failed_calls=[("Bash", "ls /bad", "not found")],
            successful_call=("Bash", "ls /good", "file.txt"),
            context_before="fix the path",
            intent="",
            lesson="",
        )
        assert len(p.failed_calls) == 1
        assert p.successful_call[0] == "Bash"


class TestExtractPatterns:
    def test_detects_fail_then_success(self):
        turns = [
            _turn("user", "find the config"),
            _turn("assistant", "", [
                _tc("Read", "/bad/path", "Error: ENOENT not found"),
            ]),
            _turn("assistant", "let me try another path", [
                _tc("Read", "/good/path", "config_data = {}"),
            ]),
        ]
        patterns = extract_patterns_from_session(_session(turns))
        assert len(patterns) >= 1
        assert "ENOENT" in patterns[0].failed_calls[0][2]

    def test_ignores_consecutive_successes(self):
        turns = [
            _turn("assistant", "", [
                _tc("Read", "/a", "contents a"),
            ]),
            _turn("assistant", "", [
                _tc("Read", "/b", "contents b"),
            ]),
        ]
        patterns = extract_patterns_from_session(_session(turns))
        assert len(patterns) == 0

    def test_multi_failure_before_success(self):
        turns = [
            _turn("user", "install the dep"),
            _turn("assistant", "", [
                _tc("Bash", "pip install X", "Error: not found"),
            ]),
            _turn("assistant", "", [
                _tc("Bash", "pip3 install X", "Error: permission denied"),
            ]),
            _turn("assistant", "", [
                _tc("Bash", "uv pip install X", "Successfully installed X"),
            ]),
        ]
        patterns = extract_patterns_from_session(_session(turns))
        assert len(patterns) >= 1
        assert len(patterns[0].failed_calls) >= 2

    def test_different_tools_same_intent(self):
        turns = [
            _turn("user", "find the function"),
            _turn("assistant", "", [
                _tc("Grep", "funcName", "No matches found"),
            ]),
            _turn("assistant", "let me try xray", [
                _tc("Bash", "xray explore --search funcName",
                     "Found in src/main.py:42"),
            ]),
        ]
        patterns = extract_patterns_from_session(_session(turns))
        assert len(patterns) >= 1
        p = patterns[0]
        assert p.failed_calls[0][0] == "Grep"
        assert p.successful_call[0] == "Bash"

    def test_captures_context_before(self):
        turns = [
            _turn("user", "check if docker is running"),
            _turn("assistant", "", [
                _tc("Bash", "docker ps", "Error: daemon not running"),
            ]),
            _turn("assistant", "", [
                _tc("Bash", "docker info", "Containers: 5"),
            ]),
        ]
        patterns = extract_patterns_from_session(_session(turns))
        assert len(patterns) >= 1
        assert "docker" in patterns[0].context_before.lower()


class TestLLMLabeling:
    @patch("fit.training.correction_extractor.urlopen")
    def test_labels_pattern_via_llm(self, mock_urlopen):
        import json
        resp = json.dumps({
            "message": {"content": '{"intent": "find config file", '
                        '"lesson": "check current directory first", '
                        '"confidence": 0.9}'},
        }).encode()
        mock_resp = MagicMock()
        mock_resp.read.return_value = resp
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        extractor = CorrectionExtractor(
            endpoint="http://localhost:11434",
            model="test",
        )
        pattern = CorrectionPattern(
            failed_calls=[("Read", "/bad", "not found")],
            successful_call=("Read", "/good", "data"),
            context_before="find the config",
        )
        labeled = extractor.label_pattern(pattern)
        assert labeled.intent == "find config file"
        assert "check current directory" in labeled.lesson

    @patch("fit.training.correction_extractor.urlopen")
    def test_to_trace_record(self, mock_urlopen):
        import json
        resp = json.dumps({
            "message": {"content": '{"intent": "install dep", '
                        '"lesson": "use uv over pip", '
                        '"confidence": 0.85}'},
        }).encode()
        mock_resp = MagicMock()
        mock_resp.read.return_value = resp
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        extractor = CorrectionExtractor(
            endpoint="http://localhost:11434",
            model="test",
        )
        pattern = CorrectionPattern(
            failed_calls=[("Bash", "pip install X", "error")],
            successful_call=("Bash", "uv pip install X", "ok"),
            context_before="install the dep",
        )
        record = extractor.to_trace_record(pattern)
        assert record.advice_text == "use uv over pip"
        assert record.reward_score == 0.95
        assert record.advice_domain == "correction"
