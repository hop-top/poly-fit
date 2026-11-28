"""Overfitting and reward gaming detection for auto-loop."""
from __future__ import annotations

from collections import Counter

from .auto_loop import IterationResult
from .library_advisor import AdviceEntry


def _word_set(text: str) -> set[str]:
    return {w.lower() for w in text.split() if len(w) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class OverfitDetector:
    """Detect when auto-loop overfits to query set."""

    def check(self, history: list[IterationResult]) -> list[str]:
        if len(history) < 2:
            return []
        warnings: list[str] = []
        self._check_shrinking(history, warnings)
        self._check_plateau(history, warnings)
        return warnings

    def check_entries(self, entries: list[AdviceEntry]) -> list[str]:
        if not entries:
            return []
        warnings: list[str] = []
        self._check_duplicates(entries, warnings)
        self._check_short(entries, warnings)
        self._check_similar(entries, warnings)
        return warnings

    def _check_shrinking(
        self,
        history: list[IterationResult],
        warnings: list[str],
    ) -> None:
        first, last = history[0], history[-1]
        rate_up = last.hit_rate > first.hit_rate + 0.05
        entries_down = last.library_entries < first.library_entries * 0.8
        if rate_up and entries_down:
            warnings.append(
                f"Hit rate up ({first.hit_rate:.0%}->{last.hit_rate:.0%})"
                f" but library shrinking"
                f" ({first.library_entries}->{last.library_entries})"
            )

    def _check_duplicates(
        self,
        entries: list[AdviceEntry],
        warnings: list[str],
    ) -> None:
        texts = [e.steering_text.strip().lower() for e in entries]
        counts = Counter(texts)
        dupes = {t: c for t, c in counts.items() if c > 1}
        if dupes:
            warnings.append(
                f"Duplicate advice: {len(dupes)} text(s) repeated"
            )

    def _check_short(
        self,
        entries: list[AdviceEntry],
        warnings: list[str],
    ) -> None:
        word_counts = [len(e.steering_text.split()) for e in entries]
        avg = sum(word_counts) / max(len(word_counts), 1)
        if avg < 20:
            warnings.append(
                f"Advice too short: {avg:.1f} words avg (min 20)"
            )

    def _check_similar(
        self,
        entries: list[AdviceEntry],
        warnings: list[str],
    ) -> None:
        pairs_checked = 0
        high_sim = 0
        for i, a in enumerate(entries):
            ws_a = _word_set(a.steering_text)
            for b in entries[i + 1:]:
                pairs_checked += 1
                if _jaccard(ws_a, _word_set(b.steering_text)) > 0.8:
                    high_sim += 1
        if high_sim > 0:
            warnings.append(
                f"Similar advice: {high_sim}/{pairs_checked}"
                " pair(s) with >80% word overlap"
            )

    def _check_plateau(
        self,
        history: list[IterationResult],
        warnings: list[str],
    ) -> None:
        if len(history) < 3:
            return
        rates = [h.hit_rate for h in history]
        entries = [h.library_entries for h in history]
        rate_range = max(rates) - min(rates)
        entry_range = max(entries) - min(entries)
        flat = rate_range <= 0.05
        churning = entry_range >= 3
        if flat and churning:
            warnings.append(
                f"Score plateau ({min(rates):.0%}-{max(rates):.0%})"
                f" with entry churn (range {entry_range})"
            )


class RewardGamingDetector:
    """Detect when auto-loop games metrics without real improvement."""

    def check(
        self,
        history: list[IterationResult],
        libraries: list[list[AdviceEntry]],
        queries: list[str],
    ) -> list[str]:
        if len(history) < 2:
            return []
        warnings: list[str] = []
        self._check_memorization(libraries, queries, warnings)
        self._check_diversity(history, libraries, warnings)
        self._check_bloat(history, warnings)
        return warnings

    def _check_memorization(
        self,
        libraries: list[list[AdviceEntry]],
        queries: list[str],
        warnings: list[str],
    ) -> None:
        if not queries or not libraries:
            return
        latest = libraries[-1] if libraries else []
        query_sets = [_word_set(q) for q in queries]
        matches = 0
        for entry in latest:
            entry_words = _word_set(entry.steering_text)
            for qs in query_sets:
                # >60% of query words appear verbatim in advice
                if qs and len(qs & entry_words) / len(qs) > 0.6:
                    matches += 1
                    break
        if matches > len(latest) * 0.5 and matches > 0:
            warnings.append(
                f"Possible memorization: {matches}/{len(latest)}"
                " entries contain query keywords verbatim"
            )

    def _check_diversity(
        self,
        history: list[IterationResult],
        libraries: list[list[AdviceEntry]],
        warnings: list[str],
    ) -> None:
        if not libraries:
            return
        latest = libraries[-1] if libraries else []
        if len(latest) < 3:
            return
        domains = {e.domain for e in latest}
        last_rate = history[-1].hit_rate if history else 0
        if len(domains) <= 1 and last_rate >= 0.7:
            warnings.append(
                f"Low diversity: all {len(latest)} entries"
                f" in domain '{next(iter(domains))}'"
            )

    def _check_bloat(
        self,
        history: list[IterationResult],
        warnings: list[str],
    ) -> None:
        if len(history) < 2:
            return
        first, last = history[0], history[-1]
        rate_delta = abs(last.hit_rate - first.hit_rate)
        entry_growth = last.library_entries / max(first.library_entries, 1)
        if entry_growth >= 2.0 and rate_delta < 0.05:
            warnings.append(
                f"Library bloat: {entry_growth:.1f}x growth"
                f" ({first.library_entries}->{last.library_entries})"
                f" with <5% metric improvement"
            )
