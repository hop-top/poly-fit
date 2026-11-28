"""Advice library advisor — steering from scored session variants."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..advisor import Advisor
from ..types import Advice
from .tracer import TraceRecord
from .variant_ranker import IntentClusterer, VariantRanker, _extract_key_tokens


@dataclass(frozen=True)
class AdviceEntry:
    """One entry in the advice library."""

    intent: str
    steering_text: str
    score: float
    domain: str = "coding"
    variants_count: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


class LibraryAdvisor(Advisor):
    """Advisor backed by a scored advice library.

    Matches user prompt keywords against intent keys and returns
    the best-scoring advice entry. No neural model, no inference
    server — just keyword matching + lookup.
    """

    def __init__(self, entries: list[AdviceEntry]) -> None:
        self._entries = sorted(entries, key=lambda e: -e.score)
        self._index: dict[str, list[AdviceEntry]] = {}
        for entry in self._entries:
            import re
            for token in re.split(r"[|\s]+", entry.intent):
                token = token.strip().lower()
                if token and len(token) > 2:
                    self._index.setdefault(token, []).append(entry)

    def generate_advice(self, context: dict[str, Any]) -> Advice:
        prompt = context.get("prompt", "")
        tokens = _extract_key_tokens(prompt)

        scored: dict[str, float] = {}
        entry_map: dict[str, AdviceEntry] = {}
        for token in tokens:
            for entry in self._index.get(token, []):
                key = id(entry)
                intent_tokens = set(entry.intent.split())
                overlap = len(tokens & intent_tokens)
                if overlap == 0:
                    continue
                relevance = overlap / max(len(intent_tokens), 1)
                combined = relevance * entry.score
                if key not in scored or combined > scored[key]:
                    scored[key] = combined
                    entry_map[key] = entry

        if not scored:
            return Advice(
                domain="coding",
                steering_text="",
                confidence=0.0,
            )

        best_key = max(scored, key=scored.get)
        best = entry_map[best_key]
        return Advice(
            domain=best.domain,
            steering_text=best.steering_text,
            confidence=best.score,
            metadata={"intent": best.intent, "match_score": scored[best_key]},
        )

    def model_id(self) -> str:
        return f"library:{len(self._entries)}-entries"

    def save(self, path: str | Path) -> None:
        path = Path(path)
        data = [
            {
                "intent": e.intent,
                "steering_text": e.steering_text,
                "score": e.score,
                "domain": e.domain,
                "variants_count": e.variants_count,
            }
            for e in self._entries
        ]
        if path.suffix in (".yaml", ".yml"):
            path.write_text(yaml.dump(data, default_flow_style=False))
        else:
            path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> LibraryAdvisor:
        path = Path(path)
        text = path.read_text()
        if path.suffix in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        entries = [
            AdviceEntry(
                intent=d["intent"],
                steering_text=d["steering_text"],
                score=d["score"],
                domain=d.get("domain", "coding"),
                variants_count=d.get("variants_count", 1),
            )
            for d in data
        ]
        return cls(entries)


def build_library_from_sessions(
    records: list[TraceRecord],
    min_variants: int = 2,
) -> LibraryAdvisor:
    """Build an advice library from TraceRecords.

    Clusters records by intent, ranks variants, extracts best
    advice per cluster.
    """
    clusterer = IntentClusterer()
    clusters = clusterer.cluster(records)
    ranker = VariantRanker()

    entries: list[AdviceEntry] = []
    for intent_key, recs in clusters.items():
        if len(recs) < min_variants:
            continue
        variants = ranker.rank(recs)
        best = next((v for v in variants if v.is_best), None)
        if not best or not best.record.advice_text.strip():
            continue
        entries.append(AdviceEntry(
            intent=intent_key,
            steering_text=best.record.advice_text,
            score=best.score,
            domain=best.record.advice_domain or "coding",
            variants_count=len(variants),
        ))

    return LibraryAdvisor(entries)
