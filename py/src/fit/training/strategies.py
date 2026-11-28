"""Reasoning strategies — composable modifiers for any LLM call.

Each strategy wraps a base callable (prompt → response) and modifies
HOW the LLM reasons. Strategies are optional, composable, and
configurable. Inspired by fabric's strategy layer.

Usage:
    base_fn = lambda prompt: ollama_call(prompt)

    # Single strategy
    tot = TreeOfThought(n=5)
    result = tot(base_fn, prompt, score_fn)

    # Composed
    pipeline = compose(TreeOfThought(n=3), SelfRefine(rounds=2))
    result = pipeline(base_fn, prompt, score_fn)

    # No strategy (passthrough)
    result = base_fn(prompt)
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class ScoreFn(Protocol):
    def __call__(self, text: str) -> float: ...


LLMFn = Callable[[str], str]


class Strategy(ABC):
    """Base for all reasoning strategies."""

    @abstractmethod
    def __call__(
        self,
        llm: LLMFn,
        prompt: str,
        score_fn: ScoreFn | None = None,
    ) -> str:
        """Apply strategy to an LLM call."""

    @property
    def name(self) -> str:
        return type(self).__name__


@dataclass
class Standard(Strategy):
    """Direct call, no reasoning modification. Baseline."""

    def __call__(self, llm, prompt, score_fn=None):
        return llm(prompt)


@dataclass
class ChainOfThought(Strategy):
    """Prepend step-by-step reasoning instruction."""

    prefix: str = "Think step by step."

    def __call__(self, llm, prompt, score_fn=None):
        return llm(f"{self.prefix}\n\n{prompt}")


@dataclass
class TreeOfThought(Strategy):
    """Generate N candidates, score each, return best."""

    n: int = 3

    def __call__(self, llm, prompt, score_fn=None):
        candidates = [llm(prompt) for _ in range(self.n)]
        if not score_fn or not candidates:
            return candidates[0] if candidates else ""
        scored = [(c, score_fn(c)) for c in candidates]
        return max(scored, key=lambda x: x[1])[0]


@dataclass
class SelfRefine(Strategy):
    """Generate → critique → refine for N rounds."""

    rounds: int = 1
    critique_prompt: str = (
        "Critique this response. Is it too specific to one case? "
        "Is it actionable? Is it general enough to apply broadly? "
        "Reply with ONLY the improved version."
    )

    def __call__(self, llm, prompt, score_fn=None):
        response = llm(prompt)
        for _ in range(self.rounds):
            refined = llm(
                f"Original:\n{response}\n\n{self.critique_prompt}"
            )
            if refined.strip():
                response = refined
        return response


@dataclass
class Reflexion(Strategy):
    """Generate → evaluate → reflect on failure → retry."""

    max_retries: int = 2
    min_score: float = 0.5

    def __call__(self, llm, prompt, score_fn=None):
        response = llm(prompt)
        if not score_fn:
            return response
        for _ in range(self.max_retries):
            score = score_fn(response)
            if score >= self.min_score:
                return response
            response = llm(
                f"Previous attempt scored {score:.2f}/1.0:\n"
                f"{response}\n\n"
                f"Reflect on why this scored low and produce a "
                f"better version."
            )
        return response


@dataclass
class SelfConsistent(Strategy):
    """Generate N responses, return most common / consensus."""

    n: int = 3

    def __call__(self, llm, prompt, score_fn=None):
        responses = [llm(prompt) for _ in range(self.n)]
        if not responses:
            return ""
        if score_fn:
            scored = [(r, score_fn(r)) for r in responses]
            return max(scored, key=lambda x: x[1])[0]
        # Without score_fn, pick the one most similar to others
        best, best_sim = responses[0], -1.0
        for r in responses:
            sim = sum(
                _jaccard(r, other) for other in responses
            ) / len(responses)
            if sim > best_sim:
                best, best_sim = r, sim
        return best


@dataclass
class ChainOfDraft(Strategy):
    """Generate minimal ~5-word draft, then expand."""

    def __call__(self, llm, prompt, score_fn=None):
        draft = llm(
            f"Reply in ONLY 5 words max:\n{prompt}"
        )
        return llm(
            f"Expand this 5-word draft into 1-2 full sentences:\n"
            f"Draft: {draft}\n"
            f"Original task: {prompt}"
        )


@dataclass
class LeastToMost(Strategy):
    """Decompose into subproblems, solve easy→hard."""

    def __call__(self, llm, prompt, score_fn=None):
        decomposition = llm(
            f"Decompose this into 2-3 subproblems, easiest first. "
            f"Reply with numbered list only:\n{prompt}"
        )
        parts = re.findall(r"\d+\.\s*(.+)", decomposition)
        if not parts:
            return llm(prompt)
        context = ""
        for part in parts:
            answer = llm(
                f"Given what we know so far:\n{context}\n\n"
                f"Solve: {part}" if context else f"Solve: {part}"
            )
            context += f"\n- {part}: {answer}"
        return llm(
            f"Combine these solutions into a single answer:\n"
            f"{context}\n\nOriginal question: {prompt}"
        )


def _jaccard(a: str, b: str) -> float:
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


# Registry for config-driven lookup
STRATEGIES: dict[str, type[Strategy]] = {
    "standard": Standard,
    "cot": ChainOfThought,
    "tot": TreeOfThought,
    "self-refine": SelfRefine,
    "reflexion": Reflexion,
    "self-consistent": SelfConsistent,
    "cod": ChainOfDraft,
    "ltm": LeastToMost,
}


def get_strategy(name: str, **kwargs: Any) -> Strategy:
    """Look up strategy by name with optional config."""
    cls = STRATEGIES.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown strategy: {name}. "
            f"Available: {list(STRATEGIES.keys())}"
        )
    return cls(**kwargs)


def compose(*strategies: Strategy) -> Strategy:
    """Chain multiple strategies. Each wraps the previous."""
    if not strategies:
        return Standard()
    if len(strategies) == 1:
        return strategies[0]
    return _ComposedStrategy(list(strategies))


@dataclass
class _ComposedStrategy(Strategy):
    """Chains strategies: first generates, rest refine."""

    chain: list[Strategy]

    def __call__(self, llm, prompt, score_fn=None):
        result = self.chain[0](llm, prompt, score_fn)
        for strategy in self.chain[1:]:
            # Each subsequent strategy refines the output
            result = strategy(
                llm,
                f"Improve this response:\n{result}\n\n"
                f"Original task: {prompt}",
                score_fn,
            )
        return result

    @property
    def name(self):
        return "+".join(s.name for s in self.chain)
