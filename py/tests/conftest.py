"""Shared fixtures for fit test suite."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _clean_github_cache():
    """Remove GitHub API cache between tests to prevent cross-pollution."""
    cache_dir = Path("~/.cache/fit/github").expanduser()
    yield
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
