from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from fit.training.preflight import (
    PreflightReport,
    format_report,
    run_preflight,
    save_report,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_response(text: str) -> MagicMock:
    """Build a mock urlopen context-manager returning ``text``."""
    body = json.dumps(
        {"message": {"content": text}}
    ).encode()
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


def _run_with_responses(responses: list[str]) -> PreflightReport:
    """Run preflight with canned LLM responses (one per check)."""
    side_effects = [_mock_response(r) for r in responses]
    with patch(
        "fit.training.preflight.urlopen",
        side_effect=side_effects,
    ):
        return run_preflight(
            endpoint="http://localhost:11434",
            model="test-model",
        )


# ---------------------------------------------------------------------------
# All-pass scenario
# ---------------------------------------------------------------------------

GOOD_RESPONSES = [
    "fix failing auth test",             # label_format
    "Ensure auth tokens are validated before granting access.",  # summary
    "1. fix auth bug\n2. patch login\n3. repair session",       # numbered
    '{"score": 4}',                      # json
    "Auth tokens need validation",       # conciseness (4 words)
]


class TestAllPass:
    def test_all_checks_pass(self):
        report = _run_with_responses(GOOD_RESPONSES)
        assert report.passed == 5
        assert report.total == 5
        assert report.recommendation == "proceed"
        assert all(c.passed for c in report.checks)

    def test_model_and_endpoint_recorded(self):
        report = _run_with_responses(GOOD_RESPONSES)
        assert report.model == "test-model"
        assert report.endpoint == "http://localhost:11434"


# ---------------------------------------------------------------------------
# Individual check failures
# ---------------------------------------------------------------------------

class TestLabelFormat:
    def test_paragraph_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[0] = (
            "The common intent across these prompts is to address "
            "authentication bugs in the login system."
        )
        report = _run_with_responses(bad)
        label_check = report.checks[0]
        assert not label_check.passed
        assert label_check.name == "label_format"

    def test_empty_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[0] = ""
        report = _run_with_responses(bad)
        assert not report.checks[0].passed


class TestSummaryFormat:
    def test_verbatim_path_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[1] = "The file src/auth/login.py needs to validate tokens."
        report = _run_with_responses(bad)
        assert not report.checks[1].passed
        assert report.checks[1].name == "summary_format"

    def test_empty_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[1] = ""
        report = _run_with_responses(bad)
        assert not report.checks[1].passed


class TestNumberedBatch:
    def test_merged_paragraph_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[2] = "Fix auth bug, patch login, and repair session."
        report = _run_with_responses(bad)
        assert not report.checks[2].passed
        assert report.checks[2].name == "numbered_batch"

    def test_wrong_count_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[2] = "1. fix auth bug\n2. patch login"
        report = _run_with_responses(bad)
        assert not report.checks[2].passed


class TestJsonCompliance:
    def test_markdown_wrapped_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[3] = '```json\n{"score": 4}\n```'
        report = _run_with_responses(bad)
        assert not report.checks[3].passed
        assert report.checks[3].name == "json_compliance"

    def test_explanation_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[3] = 'Here is the JSON: {"score": 4}'
        report = _run_with_responses(bad)
        assert not report.checks[3].passed

    def test_invalid_json_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[3] = "{score: 4}"
        report = _run_with_responses(bad)
        assert not report.checks[3].passed


class TestConciseness:
    def test_verbose_fails(self):
        bad = list(GOOD_RESPONSES)
        bad[4] = (
            "The paragraph discusses the importance of validating "
            "authentication tokens before granting any kind of "
            "access to protected resources in the system."
        )
        report = _run_with_responses(bad)
        assert not report.checks[4].passed
        assert report.checks[4].name == "conciseness"


# ---------------------------------------------------------------------------
# Recommendation thresholds
# ---------------------------------------------------------------------------

class TestRecommendation:
    def test_warn_on_4_of_5(self):
        bad = list(GOOD_RESPONSES)
        bad[0] = "This is a long explanation of the common intent."
        report = _run_with_responses(bad)
        assert report.passed == 4
        assert report.recommendation == "warn"

    def test_warn_on_3_of_5(self):
        bad = list(GOOD_RESPONSES)
        bad[0] = (
            "The common intent is to fix authentication issues "
            "in the login system."
        )
        bad[1] = ""
        report = _run_with_responses(bad)
        assert report.passed == 3
        assert report.recommendation == "warn"

    def test_abort_on_2_of_5(self):
        bad = list(GOOD_RESPONSES)
        bad[0] = "This is a long explanation of the common intent."
        bad[1] = ""
        bad[2] = "merged paragraph no numbers"
        report = _run_with_responses(bad)
        assert report.passed == 2
        assert report.recommendation == "abort"

    def test_abort_on_0(self):
        responses = [
            "This is a long explanation of the common intent here.",
            "",
            "merged paragraph no numbers",
            "invalid json {{{",
            " ".join(["word"] * 25),
        ]
        report = _run_with_responses(responses)
        assert report.passed == 0
        assert report.recommendation == "abort"


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

class TestFormatReport:
    def test_contains_model(self):
        report = _run_with_responses(GOOD_RESPONSES)
        text = format_report(report)
        assert "test-model" in text
        assert "proceed" in text.lower()

    def test_failed_check_shown(self):
        bad = list(GOOD_RESPONSES)
        bad[0] = "This is a long explanation of the common intent."
        report = _run_with_responses(bad)
        text = format_report(report)
        assert "FAIL" in text


class TestSaveReport:
    def test_writes_json(self, tmp_path):
        report = _run_with_responses(GOOD_RESPONSES)
        path = tmp_path / "report.json"
        save_report(report, str(path))
        data = json.loads(path.read_text())
        assert data["model"] == "test-model"
        assert data["passed"] == 5
        assert len(data["checks"]) == 5
