"""Tests for PlanningFidelityExtractor — plan→execution pattern mining."""
from __future__ import annotations

from fit.training.planning_extractor import (
    PlanExecution,
    extract_plan_executions,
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


class TestPlanExecution:
    def test_fields(self):
        p = PlanExecution(
            plan_text="1. read file\n2. edit file",
            planned_steps=["read file", "edit file"],
            actual_steps=["Read", "Edit"],
            fidelity_score=1.0,
            context="fix the bug",
        )
        assert len(p.planned_steps) == 2
        assert p.fidelity_score == 1.0


class TestExtractPlanExecutions:
    def test_numbered_list_plan(self):
        turns = [
            _turn("user", "refactor the module"),
            _turn("assistant",
                   "1. Read the current implementation\n"
                   "2. Extract the helper function\n"
                   "3. Update the imports"),
            _turn("assistant", "", [
                _tc("Read", "src/module.py", "def helper(): ..."),
            ]),
            _turn("assistant", "", [
                _tc("Edit", "src/module.py", "extracted"),
            ]),
            _turn("assistant", "", [
                _tc("Edit", "src/__init__.py", "updated imports"),
            ]),
        ]
        plans = extract_plan_executions(_session(turns))
        assert len(plans) >= 1
        assert len(plans[0].planned_steps) == 3
        assert len(plans[0].actual_steps) == 3

    def test_step_keyword_plan(self):
        turns = [
            _turn("user", "set up the project"),
            _turn("assistant",
                   "Step 1: Create the directory structure\n"
                   "Step 2: Initialize git"),
            _turn("assistant", "", [
                _tc("Bash", "mkdir -p src", ""),
            ]),
            _turn("assistant", "", [
                _tc("Bash", "git init", "Initialized"),
            ]),
        ]
        plans = extract_plan_executions(_session(turns))
        assert len(plans) >= 1
        assert len(plans[0].planned_steps) == 2

    def test_first_then_finally_plan(self):
        turns = [
            _turn("user", "deploy the app"),
            _turn("assistant",
                   "First, I'll build the image. "
                   "Then, push to registry. "
                   "Finally, update the deployment."),
            _turn("assistant", "", [
                _tc("Bash", "docker build", "built"),
            ]),
            _turn("assistant", "", [
                _tc("Bash", "docker push", "pushed"),
            ]),
            _turn("assistant", "", [
                _tc("Bash", "kubectl apply", "applied"),
            ]),
        ]
        plans = extract_plan_executions(_session(turns))
        assert len(plans) >= 1
        assert len(plans[0].planned_steps) == 3
        assert plans[0].fidelity_score == 1.0

    def test_partial_execution(self):
        turns = [
            _turn("user", "do three things"),
            _turn("assistant",
                   "1. Read the file\n"
                   "2. Edit the function\n"
                   "3. Run the tests"),
            _turn("assistant", "", [
                _tc("Read", "src/main.py", "contents"),
            ]),
            _turn("user", "actually, stop here"),
        ]
        plans = extract_plan_executions(_session(turns))
        assert len(plans) >= 1
        assert plans[0].fidelity_score < 1.0
        assert len(plans[0].actual_steps) == 1

    def test_dash_list_plan(self):
        turns = [
            _turn("user", "clean up"),
            _turn("assistant",
                   "Let me:\n"
                   "- Remove unused imports\n"
                   "- Fix formatting\n"
                   "- Add docstrings"),
            _turn("assistant", "", [
                _tc("Edit", "main.py", "cleaned imports"),
            ]),
            _turn("assistant", "", [
                _tc("Edit", "main.py", "formatted"),
            ]),
        ]
        plans = extract_plan_executions(_session(turns))
        assert len(plans) >= 1
        assert len(plans[0].planned_steps) == 3
        assert len(plans[0].actual_steps) == 2

    def test_no_plan_no_extraction(self):
        turns = [
            _turn("user", "what time is it"),
            _turn("assistant", "I don't have access to real-time data."),
        ]
        plans = extract_plan_executions(_session(turns))
        assert plans == []

    def test_empty_session(self):
        plans = extract_plan_executions(_session([]))
        assert plans == []

    def test_captures_context(self):
        turns = [
            _turn("user", "migrate the database"),
            _turn("assistant",
                   "1. Back up the current schema\n"
                   "2. Run migrations"),
            _turn("assistant", "", [
                _tc("Bash", "pg_dump", "dump"),
            ]),
        ]
        plans = extract_plan_executions(_session(turns))
        assert len(plans) >= 1
        assert "migrate" in plans[0].context.lower()

    def test_fidelity_score_calculation(self):
        turns = [
            _turn("user", "do it"),
            _turn("assistant", "1. A\n2. B\n3. C\n4. D"),
            _turn("assistant", "", [
                _tc("Bash", "a", "ok"),
            ]),
            _turn("assistant", "", [
                _tc("Bash", "b", "ok"),
            ]),
        ]
        plans = extract_plan_executions(_session(turns))
        assert len(plans) >= 1
        # 2 actual out of 4 planned = 0.5
        assert plans[0].fidelity_score == 0.5


class TestToTraceRecord:
    def test_high_fidelity(self):
        plan = PlanExecution(
            plan_text="1. read\n2. edit",
            planned_steps=["read", "edit"],
            actual_steps=["Read", "Edit"],
            fidelity_score=1.0,
            context="fix bug",
        )
        rec = to_trace_record(plan)
        assert rec.advice_text == plan.plan_text
        assert rec.advice_domain == "planning"
        assert rec.reward_score == 1.0
        assert rec.metadata["planned_steps"] == 2
        assert rec.metadata["actual_steps"] == 2
        assert rec.metadata["fidelity"] == 1.0

    def test_low_fidelity(self):
        plan = PlanExecution(
            plan_text="1. a\n2. b\n3. c",
            planned_steps=["a", "b", "c"],
            actual_steps=["Bash"],
            fidelity_score=0.33,
            context="deploy",
        )
        rec = to_trace_record(plan)
        assert rec.reward_score == 0.33
        assert rec.session_id == "planning"

    def test_trace_record_fields(self):
        plan = PlanExecution(
            plan_text="Step 1: do X",
            planned_steps=["do X"],
            actual_steps=["Bash"],
            fidelity_score=1.0,
            context="task",
        )
        rec = to_trace_record(plan)
        assert rec.id  # non-empty
        assert rec.timestamp  # non-empty
