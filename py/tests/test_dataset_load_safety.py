"""Hugging Face dataset loads must not run remote code and must pin a revision."""
from __future__ import annotations

import re
import sys
import types
from typing import Any

import pytest

from fit.training.datasets import code_feedback, code_reviewer, code_trace, ultra_feedback

_SHA = re.compile(r"^[0-9a-f]{40}$")


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    recorded: list[tuple[str, dict[str, Any]]] = []

    def fake_load_dataset(name: str, **kwargs: Any) -> dict[str, list[Any]]:
        recorded.append((name, kwargs))
        return {"train": [], "test": []}

    fake = types.ModuleType("datasets")
    fake.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    return recorded


def _load_all() -> None:
    code_trace._load_hf_dataset("/tmp/cache")
    code_feedback._load_hf_dataset(code_feedback._DATASET_ID, "/tmp/cache")
    ultra_feedback._load_hf_dataset("/tmp/cache")
    code_reviewer.CodeReviewerAdapter().load(cache_dir="/tmp/cache")


def test_no_loader_trusts_remote_code(calls: list[tuple[str, dict[str, Any]]]) -> None:
    _load_all()
    assert len(calls) == 4
    for name, kwargs in calls:
        assert not kwargs.get("trust_remote_code"), name


@pytest.mark.parametrize(
    "dataset_id",
    ["NJU-LINK/CodeTraceBench", "m-a-p/Code-Feedback", "openbmb/UltraFeedback"],
)
def test_published_datasets_pin_a_commit(
    calls: list[tuple[str, dict[str, Any]]], dataset_id: str
) -> None:
    _load_all()
    revisions = {name: kwargs.get("revision") for name, kwargs in calls}
    assert _SHA.match(revisions[dataset_id] or ""), revisions[dataset_id]
