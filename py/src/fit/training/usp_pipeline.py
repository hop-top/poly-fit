"""USP dataset pipeline orchestrator: ingest → convert → build → split."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Protocol, runtime_checkable

from .dataset import DatasetBuilder, FitDataset
from .tracer import TraceRecord
from .usp_converter import SessionConverter
from .usp_reader import UspSessionReader
from .usp_spec import UspSession


@runtime_checkable
class ClustererProtocol(Protocol):
    def cluster(self, records: list[TraceRecord]) -> list[list[TraceRecord]]:
        ...


@runtime_checkable
class RankerProtocol(Protocol):
    def rank(self, records: list[TraceRecord]) -> list[TraceRecord]:
        ...


class DefaultClusterer:
    """Group records by session_id."""

    def cluster(self, records: list[TraceRecord]) -> list[list[TraceRecord]]:
        groups: dict[str, list[TraceRecord]] = defaultdict(list)
        for rec in records:
            groups[rec.session_id].append(rec)
        return list(groups.values())


class DefaultRanker:
    """Rank records by reward_score descending."""

    def rank(self, records: list[TraceRecord]) -> list[TraceRecord]:
        return sorted(
            records,
            key=lambda r: r.reward_score if r.reward_score is not None else 0.0,
            reverse=True,
        )


class UspPipeline:
    """Orchestrate USP session → FitDataset conversion."""

    def __init__(
        self,
        clusterer: ClustererProtocol | None = None,
        ranker: RankerProtocol | None = None,
    ) -> None:
        self._reader = UspSessionReader()
        self._converter = SessionConverter()
        self._clusterer = clusterer or DefaultClusterer()
        self._ranker = ranker or DefaultRanker()
        self._sessions: list[UspSession] = []
        self._records: list[TraceRecord] | None = None

    def ingest(self, sources: list[str | Path]) -> None:
        for src in sources:
            p = Path(src)
            if p.is_dir():
                self._sessions.extend(self._reader.load_from_dir(p))
            elif p.suffix == ".jsonl":
                self._sessions.extend(self._reader.load_from_jsonl(p))

    def ingest_sessions(self, sessions: list[UspSession]) -> None:
        self._sessions.extend(sessions)

    def convert(self) -> None:
        records: list[TraceRecord] = []
        for session in self._sessions:
            records.extend(self._converter.convert(session))
        self._records = records

    def build_dataset(self, strategy: str = "all") -> FitDataset:
        if self._records is None:
            raise ValueError("Must call convert() before build_dataset()")

        records = self._select_by_strategy(strategy)
        builder = DatasetBuilder(records)
        return builder.build(normalize_rewards=True, group_by_session=True)

    def split(
        self, dataset: FitDataset, val_ratio: float = 0.1
    ) -> tuple[FitDataset, FitDataset]:
        return dataset.split(val_ratio=val_ratio)

    def session_count(self) -> int:
        return len(self._sessions)

    def trace_count(self) -> int:
        return len(self._records) if self._records is not None else 0

    def _select_by_strategy(self, strategy: str) -> list[TraceRecord]:
        assert self._records is not None
        records = self._records

        if strategy == "all":
            return list(records)

        if strategy == "best-only":
            ranked = self._ranker.rank(records)
            cutoff = max(1, len(ranked) // 2)
            return ranked[:cutoff]

        if strategy == "contrastive":
            ranked = self._ranker.rank(records)
            if len(ranked) <= 2:
                return list(ranked)
            top_n = max(1, len(ranked) // 3)
            bottom_n = max(1, len(ranked) // 3)
            return ranked[:top_n] + ranked[-bottom_n:]

        if strategy == "recent":
            sorted_by_ts = sorted(
                records, key=lambda r: r.timestamp, reverse=True
            )
            cutoff = max(1, len(sorted_by_ts) * 3 // 4)
            return sorted_by_ts[:cutoff]

        raise ValueError(f"Unknown strategy: {strategy!r}")
