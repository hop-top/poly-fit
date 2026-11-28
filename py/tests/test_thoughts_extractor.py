"""Tests for Gemini thoughts[] chain-of-thought extractor."""
from __future__ import annotations

from fit.training.thoughts_extractor import (
    ThoughtChain,
    extract_thought_chains,
    to_trace_record,
)
from fit.training.usp_spec import UspSession, UspTurn

# ── fixtures ──────────────────────────────────────────────────────────

def _usp(
    turns: list[UspTurn],
    metadata: dict | None = None,
) -> UspSession:
    return UspSession(
        id="ses-1",
        turns=turns,
        cli="gemini",
        metadata=metadata or {},
    )


def _turn(role: str, content: str, ts: str = "2026-04-12T10:58:00Z"):
    return UspTurn(role=role, content=content, timestamp=ts)


def _session_with_thoughts(
    thoughts_by_turn: dict[int, list[dict[str, str]]],
    turns: list[UspTurn] | None = None,
) -> UspSession:
    if turns is None:
        turns = [
            _turn("user", "do something"),
            _turn("assistant", "doing it", "2026-04-12T10:58:01Z"),
        ]
    return _usp(turns, {"thoughts_by_turn": thoughts_by_turn})


# ── extract_thought_chains ────────────────────────────────────────────

class TestExtractThoughtChains:
    def test_no_thoughts(self) -> None:
        session = _usp([
            _turn("user", "hello"),
            _turn("assistant", "hi"),
        ])
        assert extract_thought_chains(session) == []

    def test_single_thought_turn(self) -> None:
        session = _session_with_thoughts({
            1: [
                {"subject": "Inspecting config",
                 "description": "Looking at config files."},
            ],
        })
        chains = extract_thought_chains(session)
        assert len(chains) == 1
        assert chains[0].subjects == ["Inspecting config"]
        assert chains[0].descriptions == ["Looking at config files."]

    def test_consecutive_thoughts_grouped(self) -> None:
        turns = [
            _turn("user", "build CLI"),
            _turn("assistant", "scaffolding", "2026-04-12T10:58:01Z"),
            _turn("assistant", "adding tests", "2026-04-12T10:58:02Z"),
            _turn("user", "looks good"),
        ]
        session = _session_with_thoughts(
            {
                1: [{"subject": "Inspecting project",
                     "description": "checking structure"}],
                2: [{"subject": "Defining test plan",
                     "description": "table-driven tests"}],
            },
            turns=turns,
        )
        chains = extract_thought_chains(session)
        assert len(chains) == 1
        assert len(chains[0].subjects) == 2

    def test_non_consecutive_separate_chains(self) -> None:
        turns = [
            _turn("user", "task A"),
            _turn("assistant", "doing A", "2026-04-12T10:58:01Z"),
            _turn("user", "task B"),
            _turn("assistant", "doing B", "2026-04-12T10:58:02Z"),
        ]
        session = _session_with_thoughts(
            {
                1: [{"subject": "Inspecting A",
                     "description": "looking at A"}],
                3: [{"subject": "Defining B",
                     "description": "planning B"}],
            },
            turns=turns,
        )
        chains = extract_thought_chains(session)
        assert len(chains) == 2

    def test_evolution_exploratory(self) -> None:
        session = _session_with_thoughts({
            1: [
                {"subject": "Investigating options",
                 "description": "exploring approaches"},
                {"subject": "Considering alternatives",
                 "description": "weighing tradeoffs"},
            ],
        })
        chains = extract_thought_chains(session)
        assert chains[0].evolution == "exploratory"

    def test_evolution_conclusive(self) -> None:
        turns = [
            _turn("user", "decide"),
            _turn("assistant", "step 1", "2026-04-12T10:58:01Z"),
            _turn("assistant", "done", "2026-04-12T10:58:02Z"),
        ]
        session = _session_with_thoughts(
            {
                1: [{"subject": "Investigating options",
                     "description": "exploring"}],
                2: [{"subject": "Defining solution",
                     "description": "decided on approach X"}],
            },
            turns=turns,
        )
        chains = extract_thought_chains(session)
        assert chains[0].evolution == "conclusive"

    def test_evolution_analytical(self) -> None:
        session = _session_with_thoughts({
            1: [
                {"subject": "Evaluating performance",
                 "description": "benchmarking"},
                {"subject": "Comparing results",
                 "description": "analysis complete"},
            ],
        })
        chains = extract_thought_chains(session)
        assert chains[0].evolution == "analytical"

    def test_final_action_from_turn_content(self) -> None:
        session = _session_with_thoughts({
            1: [{"subject": "Planning",
                 "description": "thinking about it"}],
        })
        chains = extract_thought_chains(session)
        assert chains[0].final_action == "doing it"

    def test_context_from_preceding_user_turn(self) -> None:
        session = _session_with_thoughts({
            1: [{"subject": "Planning",
                 "description": "thinking"}],
        })
        chains = extract_thought_chains(session)
        assert chains[0].context == "do something"

    def test_multiple_thoughts_in_single_turn(self) -> None:
        session = _session_with_thoughts({
            1: [
                {"subject": "Step 1", "description": "first"},
                {"subject": "Step 2", "description": "second"},
                {"subject": "Step 3", "description": "third"},
            ],
        })
        chains = extract_thought_chains(session)
        assert len(chains) == 1
        assert len(chains[0].subjects) == 3
        assert len(chains[0].descriptions) == 3


# ── to_trace_record ──────────────────────────────────────────────────

class TestToTraceRecord:
    def test_basic_conversion(self) -> None:
        chain = ThoughtChain(
            subjects=["Inspecting config"],
            descriptions=["Looking at config files."],
            evolution="exploratory",
            final_action="updated config",
            context="fix caching",
        )
        rec = to_trace_record(chain)

        assert rec.advice_domain == "reasoning"
        assert rec.reward_score == 0.85
        assert rec.metadata["source"] == "gemini-thoughts"
        assert rec.metadata["evolution"] == "exploratory"
        assert "Looking at config files." in rec.advice_text

    def test_joined_descriptions(self) -> None:
        chain = ThoughtChain(
            subjects=["A", "B"],
            descriptions=["first step", "second step"],
            evolution="conclusive",
            final_action="shipped",
            context="deploy",
        )
        rec = to_trace_record(chain)
        assert "first step" in rec.advice_text
        assert "second step" in rec.advice_text

    def test_record_has_session_id(self) -> None:
        chain = ThoughtChain(
            subjects=["X"],
            descriptions=["desc"],
            evolution="analytical",
            final_action="analyzed",
            context="review",
        )
        rec = to_trace_record(chain)
        assert rec.session_id == "gemini-thoughts"
        assert rec.id  # non-empty uuid

    def test_high_reward(self) -> None:
        chain = ThoughtChain(
            subjects=["X"],
            descriptions=["desc"],
            evolution="conclusive",
            final_action="done",
            context="task",
        )
        rec = to_trace_record(chain)
        assert rec.reward_score == 0.85
        assert rec.reward_breakdown == {"reasoning": 1.0}
