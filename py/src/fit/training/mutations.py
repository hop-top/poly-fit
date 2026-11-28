"""Steering-text mutation strategies for improving advisor config."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from urllib.request import Request, urlopen

from .tracer import TraceRecord

# -- Data types ---------------------------------------------------------------

@dataclass
class IterationResult:
    """Rich iteration result with retrieval details for mutation analysis.

    Compatible with auto_loop.IterationResult (shares hits/total/entries
    fields) but adds the retrieval list needed by miss-guided mutations.
    """

    retrieval: list[dict[str, Any]]
    library_entries: int = 0
    retrieval_hits: int = 0
    retrieval_total: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> IterationResult:
        return cls(
            retrieval=d.get("retrieval", []),
            library_entries=d.get("library_entries", 0),
            retrieval_hits=d.get("retrieval_hits", 0),
            retrieval_total=d.get("retrieval_total", 0),
        )

    @property
    def misses(self) -> list[dict[str, Any]]:
        return [r for r in self.retrieval if not r.get("hit")]


# -- Protocol -----------------------------------------------------------------

@runtime_checkable
class Mutator(Protocol):
    def mutate(
        self,
        config: dict[str, Any],
        results: Any,
        records: list[TraceRecord],
    ) -> dict[str, Any]:
        """Return mutated config based on iteration results."""
        ...


# -- RewardGuidedMutator ------------------------------------------------------

class RewardGuidedMutator:
    """Target low-scoring clusters for re-summarization."""

    def __init__(self, threshold: float = 0.5) -> None:
        self._threshold = threshold

    def mutate(
        self,
        config: dict[str, Any],
        results: IterationResult,
        records: list[TraceRecord],
    ) -> dict[str, Any]:
        low: dict[str, list[float]] = {}
        for rec in records:
            if rec.reward_score is None:
                continue
            if rec.reward_score < self._threshold:
                low.setdefault(rec.advice_domain, []).append(
                    rec.reward_score,
                )

        if not low:
            return config

        out = {**config}
        domains = sorted(low, key=lambda d: sum(low[d]) / len(low[d]))
        hint = (
            "\n\nFocus on improving advice for these weak domains: "
            + ", ".join(domains)
            + ". Be more specific and actionable for those areas."
        )
        out["summarizer_prompt"] = config.get("summarizer_prompt", "") + hint
        return out


# -- MissGuidedMutator --------------------------------------------------------

_MISS_TEMPLATES: dict[str, str] = {
    "authentication": (
        "When implementing authentication, use the framework's "
        "built-in auth middleware. Verify token expiry, session "
        "handling, and CSRF protection."
    ),
    "deploy": (
        "Automate deployments via CI. Manual deploys are "
        "error-prone and unreproducible."
    ),
    "test": (
        "Write failing tests FIRST that define expected behavior, "
        "then implement until green."
    ),
    "refactor": (
        "Before refactoring, ensure full test coverage of existing "
        "behavior. Refactor in small, verifiable steps."
    ),
}

_DEFAULT_GOOD = (
    "Be specific and actionable. State the general principle, "
    "then the concrete steps a developer should follow."
)


class MissGuidedMutator:
    """Generate BAD->GOOD examples from retrieval misses."""

    def mutate(
        self,
        config: dict[str, Any],
        results: IterationResult,
        records: list[TraceRecord],
    ) -> dict[str, Any]:
        misses = results.misses
        if not misses:
            return config

        out = {**config}
        examples = list(config.get("summarizer_examples", []))

        for miss in misses:
            query = miss.get("query", "")
            bad = f"Attempted: '{query}' but got no relevant advice"
            good = _match_template(query)
            examples.append({"bad": bad, "good": good})

        out["summarizer_examples"] = examples
        return out


def _match_template(query: str) -> str:
    q = query.lower()
    for keyword, template in _MISS_TEMPLATES.items():
        if keyword in q:
            return template
    return _DEFAULT_GOOD


# -- JunkFilterMutator --------------------------------------------------------

_JUNK_PATH = re.compile(r"/(?:Users|home)/\S+")
_JUNK_SHA = re.compile(r"\b[a-f0-9]{7,}\b")
_JUNK_IMPORT = re.compile(r"^import\s+\w+", re.MULTILINE)
_JUNK_NUMBERED = re.compile(r"^\d+\t", re.MULTILINE)
_MIN_LENGTH = 20


class JunkFilterMutator:
    """Detect entries with raw/junk advice_text."""

    def mutate(
        self,
        config: dict[str, Any],
        results: IterationResult,
        records: list[TraceRecord],
    ) -> dict[str, Any]:
        junk_ids: list[str] = []
        for rec in records:
            if self._is_junk(rec.advice_text):
                junk_ids.append(rec.id)

        out = {**config}
        if junk_ids:
            out["junk_ids"] = list(
                set(config.get("junk_ids", []) + junk_ids),
            )
        return out

    @staticmethod
    def _is_junk(text: str) -> bool:
        if len(text) < _MIN_LENGTH:
            return True
        if _JUNK_PATH.search(text):
            return True
        if _JUNK_SHA.search(text):
            return True
        if _JUNK_IMPORT.search(text):
            return True
        return bool(_JUNK_NUMBERED.match(text))


# -- LLMGuidedMutator ---------------------------------------------------------

class LLMGuidedMutator:
    """Send iteration results to LLM for config improvement suggestions."""

    def __init__(
        self,
        endpoint: str = "http://localhost:11434",
        model: str = "qwen3-coder:latest",
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._model = model

    def mutate(
        self,
        config: dict[str, Any],
        results: IterationResult,
        records: list[TraceRecord],
    ) -> dict[str, Any]:
        prompt = self._build_prompt(config, results, records)
        raw = self._call_llm(prompt)
        if not raw:
            return config
        return self._parse_response(config, raw)

    def _build_prompt(
        self,
        config: dict[str, Any],
        results: IterationResult,
        records: list[TraceRecord],
    ) -> str:
        misses = results.misses
        low = [
            r for r in records
            if r.reward_score is not None and r.reward_score < 0.5
        ]
        parts = [
            "You are optimizing an AI advisor's configuration.",
            (
                f"Current retrieval: {results.retrieval_hits}/"
                f"{results.retrieval_total} hits."
            ),
            f"Library size: {results.library_entries} entries.",
        ]
        if misses:
            miss_queries = [m["query"] for m in misses[:5]]
            parts.append(f"Missed queries: {miss_queries}")
        if low:
            samples = [
                {"domain": r.advice_domain, "score": r.reward_score,
                 "text": r.advice_text[:100]}
                for r in low[:5]
            ]
            parts.append(f"Low-scoring entries: {samples}")

        parts.append(
            "\nCurrent config keys: "
            + ", ".join(config.keys()),
        )
        parts.append(
            "\nReturn a JSON object with ONLY the config keys you "
            "want to change and their new values. No explanation.",
        )
        return "\n".join(parts)

    def _call_llm(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 500},
        }).encode()
        req = Request(
            f"{self._endpoint}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            return data.get("message", {}).get("content", "").strip()
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _parse_response(
        config: dict[str, Any], raw: str,
    ) -> dict[str, Any]:
        # extract first JSON object from response
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start < 0 or end <= start:
            return config
        try:
            updates = json.loads(raw[start:end])
        except (json.JSONDecodeError, ValueError):
            return config
        if not isinstance(updates, dict):
            return config
        out = {**config}
        out.update(updates)
        return out


# -- CompositeMutator ---------------------------------------------------------

class CompositeMutator:
    """Chain multiple mutators in order."""

    def __init__(self, mutators: list[Any]) -> None:
        self._mutators = mutators

    def mutate(
        self,
        config: dict[str, Any],
        results: IterationResult,
        records: list[TraceRecord],
    ) -> dict[str, Any]:
        current = config
        for m in self._mutators:
            current = m.mutate(current, results, records)
        return current
