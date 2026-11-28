"""Tests for reasoning strategies — composable, configurable, optional."""
from __future__ import annotations

from fit.training.strategies import (
    STRATEGIES,
    ChainOfDraft,
    ChainOfThought,
    LeastToMost,
    Reflexion,
    SelfConsistent,
    SelfRefine,
    Standard,
    Strategy,
    TreeOfThought,
    compose,
    get_strategy,
)


def _echo(prompt: str) -> str:
    return f"response to: {prompt[:50]}"


def _counter_llm():
    calls = []
    def fn(prompt):
        calls.append(prompt)
        return f"call-{len(calls)}"
    return fn, calls


def _always_score(val: float):
    return lambda text: val


class TestStandard:
    def test_passthrough(self):
        assert Standard()(_echo, "hello") == "response to: hello"

    def test_ignores_score_fn(self):
        assert Standard()(_echo, "x", _always_score(0.1)) == "response to: x"


class TestChainOfThought:
    def test_prepends_prefix(self):
        result = ChainOfThought()(_echo, "solve this")
        assert "Think step by step" in result

    def test_custom_prefix(self):
        result = ChainOfThought(prefix="Reason carefully.")(_echo, "x")
        assert "Reason carefully" in result


class TestTreeOfThought:
    def test_generates_n_candidates(self):
        llm, calls = _counter_llm()
        TreeOfThought(n=5)(llm, "prompt", _always_score(0.5))
        assert len(calls) == 5

    def test_returns_best_scored(self):
        counter = [0]
        def llm(p):
            counter[0] += 1
            return f"v{counter[0]}"
        def score(t):
            return 1.0 if t == "v3" else 0.1
        result = TreeOfThought(n=5)(llm, "p", score)
        assert result == "v3"

    def test_without_score_fn_returns_first(self):
        llm, _ = _counter_llm()
        result = TreeOfThought(n=3)(llm, "p")
        assert result == "call-1"


class TestSelfRefine:
    def test_refines_once(self):
        llm, calls = _counter_llm()
        SelfRefine(rounds=1)(llm, "initial")
        assert len(calls) == 2  # generate + refine

    def test_refines_multiple_rounds(self):
        llm, calls = _counter_llm()
        SelfRefine(rounds=3)(llm, "initial")
        assert len(calls) == 4  # generate + 3 refines


class TestReflexion:
    def test_returns_immediately_if_score_high(self):
        llm, calls = _counter_llm()
        Reflexion(min_score=0.5)(llm, "p", _always_score(0.9))
        assert len(calls) == 1

    def test_retries_on_low_score(self):
        llm, calls = _counter_llm()
        Reflexion(max_retries=2, min_score=0.99)(
            llm, "p", _always_score(0.1),
        )
        assert len(calls) == 3  # initial + 2 retries

    def test_without_score_fn_single_call(self):
        llm, calls = _counter_llm()
        Reflexion()(llm, "p")
        assert len(calls) == 1


class TestSelfConsistent:
    def test_generates_n(self):
        llm, calls = _counter_llm()
        SelfConsistent(n=4)(llm, "p")
        assert len(calls) == 4

    def test_with_score_fn_picks_best(self):
        counter = [0]
        def llm(p):
            counter[0] += 1
            return f"v{counter[0]}"
        result = SelfConsistent(n=3)(
            llm, "p", lambda t: 1.0 if t == "v2" else 0.0,
        )
        assert result == "v2"


class TestChainOfDraft:
    def test_two_calls(self):
        llm, calls = _counter_llm()
        ChainOfDraft()(llm, "task")
        assert len(calls) == 2  # draft + expand


class TestLeastToMost:
    def test_decomposes_and_combines(self):
        llm, calls = _counter_llm()
        LeastToMost()(llm, "complex task")
        # decompose + (no numbered parts found → fallback single call)
        assert len(calls) >= 2


class TestRegistry:
    def test_all_strategies_registered(self):
        assert len(STRATEGIES) == 8

    def test_get_strategy(self):
        s = get_strategy("tot", n=7)
        assert isinstance(s, TreeOfThought)
        assert s.n == 7

    def test_unknown_raises(self):
        import pytest
        with pytest.raises(ValueError, match="Unknown strategy"):
            get_strategy("nonexistent")


class TestCompose:
    def test_empty_returns_standard(self):
        assert isinstance(compose(), Standard)

    def test_single_returns_itself(self):
        s = ChainOfThought()
        assert compose(s) is s

    def test_composed_chains(self):
        llm, calls = _counter_llm()
        pipeline = compose(Standard(), SelfRefine(rounds=1))
        pipeline(llm, "task")
        assert len(calls) >= 2

    def test_name_joined(self):
        pipeline = compose(TreeOfThought(), SelfRefine())
        assert "+" in pipeline.name

    def test_all_implement_strategy(self):
        for cls in STRATEGIES.values():
            assert issubclass(cls, Strategy)
