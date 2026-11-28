"""Dataset ingestion adapters for external training corpora."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..tracer import TraceRecord

REGISTRY: dict[str, str] = {
    "code-reviewer": "code_reviewer.CodeReviewerAdapter",
    "code-feedback": "code_feedback.CodeFeedbackAdapter",
    "code-trace": "code_trace.CodeTraceBenchAdapter",
    "ultra-feedback": "ultra_feedback.UltraFeedbackAdapter",
}


def list_datasets() -> list[str]:
    """Return available dataset names."""
    return list(REGISTRY.keys())


def load_dataset(
    name: str,
    cache_dir: str = "~/.cache/fit/datasets",
) -> list[TraceRecord]:
    """Load a dataset by name. Lazy-imports the adapter."""
    if name not in REGISTRY:
        raise ValueError(
            f"Unknown dataset {name!r}. "
            f"Available: {', '.join(sorted(REGISTRY))}"
        )

    module_name, class_name = REGISTRY[name].rsplit(".", 1)
    mod = importlib.import_module(f".{module_name}", __package__)
    adapter_cls = getattr(mod, class_name)
    return adapter_cls().load(cache_dir=cache_dir)
