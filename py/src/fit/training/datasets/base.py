"""Protocol for dataset ingestion adapters."""
from __future__ import annotations

from typing import Protocol

from ..tracer import TraceRecord


class DatasetAdapter(Protocol):
    """Common interface for external dataset adapters."""

    def load(self, cache_dir: str = "~/.cache/fit/datasets") -> list[TraceRecord]:
        """Download/cache and parse dataset into TraceRecords."""
        ...
