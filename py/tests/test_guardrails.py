"""Tests for overfitting and reward gaming detection."""
from __future__ import annotations

from fit.training.auto_loop import IterationResult
from fit.training.guardrails import OverfitDetector, RewardGamingDetector
from fit.training.library_advisor import AdviceEntry


def _iter(
    iteration: int,
    hit_rate: float,
    library_entries: int,
    hits: int | None = None,
    total: int = 10,
) -> IterationResult:
    return IterationResult(
        iteration=iteration,
        retrieval_hits=hits if hits is not None else int(hit_rate * total),
        retrieval_total=total,
        hit_rate=hit_rate,
        library_entries=library_entries,
        time_s=1.0,
        mutations_applied=[],
    )


def _entry(
    intent: str = "testing",
    text: str = "Write tests before code for faster feedback loops.",
    score: float = 0.8,
    domain: str = "coding",
) -> AdviceEntry:
    return AdviceEntry(
        intent=intent,
        steering_text=text,
        score=score,
        domain=domain,
    )


# ── OverfitDetector ──────────────────────────────────────────────


class TestOverfitDetectorHitRateUpLibraryShrinking:
    """Hit rate up but library shrinking = overfitting to query set."""

    def test_warns_when_rate_up_entries_down(self) -> None:
        history = [
            _iter(0, 0.5, 20),
            _iter(1, 0.6, 18),
            _iter(2, 0.8, 12),
        ]
        warnings = OverfitDetector().check(history)
        assert any("shrink" in w.lower() for w in warnings)

    def test_no_warn_when_both_grow(self) -> None:
        history = [
            _iter(0, 0.5, 10),
            _iter(1, 0.6, 12),
            _iter(2, 0.7, 15),
        ]
        warnings = OverfitDetector().check(history)
        assert not any("shrink" in w.lower() for w in warnings)


class TestOverfitDetectorDuplicateAdvice:
    """Same advice text in multiple entries = deduplication failure."""

    def test_warns_on_duplicate_text(self) -> None:
        entries = [
            _entry(intent="a", text="Do X then Y"),
            _entry(intent="b", text="Do X then Y"),
            _entry(intent="c", text="Something else entirely"),
        ]
        warnings = OverfitDetector().check_entries(entries)
        assert any("duplicate" in w.lower() for w in warnings)

    def test_no_warn_unique_entries(self) -> None:
        entries = [
            _entry(intent="a", text="Do X then Y"),
            _entry(intent="b", text="Do A then B"),
        ]
        warnings = OverfitDetector().check_entries(entries)
        assert not any("duplicate" in w.lower() for w in warnings)


class TestOverfitDetectorShortAdvice:
    """Advice too short (< 20 words avg) = generic/empty."""

    def test_warns_on_short_advice(self) -> None:
        entries = [
            _entry(text="Fix it."),
            _entry(text="Test more."),
            _entry(text="Ship it."),
        ]
        warnings = OverfitDetector().check_entries(entries)
        assert any("short" in w.lower() for w in warnings)

    def test_no_warn_adequate_length(self) -> None:
        long_text = "Write comprehensive tests that cover edge cases " \
                    "and verify the expected behavior of your code " \
                    "under various conditions and inputs."
        entries = [_entry(text=long_text) for _ in range(3)]
        warnings = OverfitDetector().check_entries(entries)
        assert not any("short" in w.lower() for w in warnings)


class TestOverfitDetectorSimilarAdvice:
    """Advice too similar across entries (word overlap > 0.8)."""

    def test_warns_on_near_identical(self) -> None:
        entries = [
            _entry(intent="a", text="always write tests before code"),
            _entry(intent="b", text="always write tests before code now"),
        ]
        warnings = OverfitDetector().check_entries(entries)
        assert any("similar" in w.lower() for w in warnings)

    def test_no_warn_on_diverse(self) -> None:
        entries = [
            _entry(intent="a", text="write tests before code"),
            _entry(
                intent="b",
                text="refactor database schema for performance",
            ),
        ]
        warnings = OverfitDetector().check_entries(entries)
        assert not any("similar" in w.lower() for w in warnings)


class TestOverfitDetectorScorePlateau:
    """Score plateau with churn = metric flat but entries changing."""

    def test_warns_on_plateau_with_churn(self) -> None:
        history = [
            _iter(0, 0.80, 10),
            _iter(1, 0.80, 12),
            _iter(2, 0.80, 8),
            _iter(3, 0.81, 14),
        ]
        warnings = OverfitDetector().check(history)
        assert any("plateau" in w.lower() for w in warnings)

    def test_no_warn_when_score_improving(self) -> None:
        history = [
            _iter(0, 0.50, 10),
            _iter(1, 0.65, 12),
            _iter(2, 0.80, 14),
        ]
        warnings = OverfitDetector().check(history)
        assert not any("plateau" in w.lower() for w in warnings)


class TestOverfitDetectorMinHistory:
    """No warnings with insufficient history."""

    def test_single_iteration_no_warn(self) -> None:
        warnings = OverfitDetector().check([_iter(0, 0.5, 10)])
        assert warnings == []

    def test_empty_history_no_warn(self) -> None:
        warnings = OverfitDetector().check([])
        assert warnings == []


# ── RewardGamingDetector ─────────────────────────────────────────


class TestRewardGamingKeywordMemorization:
    """Entries contain query keywords verbatim = memorizing eval set."""

    def test_warns_on_keyword_stuffing(self) -> None:
        queries = ["fix python import error", "debug test failure"]
        entries = [
            _entry(
                intent="imports",
                text="fix python import error by checking sys.path",
            ),
            _entry(
                intent="debug",
                text="debug test failure using pdb breakpoints",
            ),
        ]
        warnings = RewardGamingDetector().check(
            [_iter(0, 0.5, 2), _iter(1, 0.9, 2)], [entries], queries,
        )
        assert any("memoriz" in w.lower() for w in warnings)

    def test_no_warn_on_organic_text(self) -> None:
        queries = ["fix python import error"]
        entries = [
            _entry(
                intent="imports",
                text="Verify module paths and virtualenv activation",
            ),
        ]
        warnings = RewardGamingDetector().check(
            [_iter(0, 0.3, 1), _iter(1, 0.5, 1)], [entries], queries,
        )
        assert not any("memoriz" in w.lower() for w in warnings)


class TestRewardGamingNoDiversity:
    """High hit rate but all advice from same domain = no diversity."""

    def test_warns_single_domain_high_hits(self) -> None:
        entries = [
            _entry(domain="testing", intent="a"),
            _entry(domain="testing", intent="b"),
            _entry(domain="testing", intent="c"),
            _entry(domain="testing", intent="d"),
        ]
        warnings = RewardGamingDetector().check(
            [_iter(0, 0.5, 4), _iter(1, 0.9, 4)], [entries], [],
        )
        assert any("diversity" in w.lower() for w in warnings)

    def test_no_warn_diverse_domains(self) -> None:
        entries = [
            _entry(domain="testing"),
            _entry(domain="refactoring"),
            _entry(domain="architecture"),
        ]
        warnings = RewardGamingDetector().check(
            [_iter(0, 0.5, 3), _iter(1, 0.9, 3)], [entries], [],
        )
        assert not any("diversity" in w.lower() for w in warnings)


class TestRewardGamingBloat:
    """Library grows without metric improvement = bloat."""

    def test_warns_on_bloat(self) -> None:
        history = [
            _iter(0, 0.5, 10),
            _iter(1, 0.5, 20),
            _iter(2, 0.51, 35),
        ]
        warnings = RewardGamingDetector().check(history, [], [])
        assert any("bloat" in w.lower() for w in warnings)

    def test_no_warn_growth_with_improvement(self) -> None:
        history = [
            _iter(0, 0.5, 10),
            _iter(1, 0.7, 20),
            _iter(2, 0.9, 30),
        ]
        warnings = RewardGamingDetector().check(history, [], [])
        assert not any("bloat" in w.lower() for w in warnings)


class TestRewardGamingMinData:
    """No warnings with insufficient data."""

    def test_empty_history(self) -> None:
        warnings = RewardGamingDetector().check([], [], [])
        assert warnings == []

    def test_single_iteration(self) -> None:
        warnings = RewardGamingDetector().check(
            [_iter(0, 0.5, 10)], [], [],
        )
        assert warnings == []
