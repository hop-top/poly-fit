"""Tests for fit.training.github — GitHub PR review ingester."""
from __future__ import annotations

import json
import time
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# GitHubSourceConfig
# ---------------------------------------------------------------------------

class TestGitHubSourceConfig:
    def test_frozen(self):
        from fit.training.github import GitHubSourceConfig

        cfg = GitHubSourceConfig(repos=["owner/repo"])
        with pytest.raises(FrozenInstanceError):
            cfg.repos = ["other"]

    def test_defaults(self):
        from fit.training.github import GitHubSourceConfig

        cfg = GitHubSourceConfig(repos=["a/b"])
        assert cfg.repos == ["a/b"]
        assert cfg.domain == "code-review"
        assert cfg.state == "closed"
        assert cfg.since is None
        assert cfg.per_page == 30
        assert cfg.max_pages == 50
        assert cfg.cache_dir == "~/.cache/fit/github"
        assert cfg.min_body_length == 10

    def test_token_stays_empty_when_env_set(self, monkeypatch):
        from fit.training.github import GitHubSourceConfig

        monkeypatch.setenv("GITHUB_TOKEN", "tok-env-123")
        cfg = GitHubSourceConfig(repos=["a/b"])
        assert cfg.token == ""

    def test_token_explicit(self):
        from fit.training.github import GitHubSourceConfig

        cfg = GitHubSourceConfig(repos=["a/b"], token="tok-explicit")
        assert cfg.token == "tok-explicit"

    def test_resolve_token_env_fallback(self, monkeypatch):
        from fit.training.github import GitHubSourceConfig, _resolve_token

        monkeypatch.setenv("GITHUB_TOKEN", "tok-env")
        cfg = GitHubSourceConfig(repos=["a/b"])
        assert _resolve_token(cfg) == "tok-env"

    def test_resolve_token_explicit_wins(self, monkeypatch):
        from fit.training.github import GitHubSourceConfig, _resolve_token

        monkeypatch.setenv("GITHUB_TOKEN", "tok-env")
        cfg = GitHubSourceConfig(repos=["a/b"], token="tok-explicit")
        assert _resolve_token(cfg) == "tok-explicit"

    def test_repos_required(self):
        from fit.training.github import GitHubSourceConfig

        with pytest.raises(TypeError):
            GitHubSourceConfig()


# ---------------------------------------------------------------------------
# GitHubReviewFetcher
# ---------------------------------------------------------------------------

def _mock_response(json_data, status_code=200, headers=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.headers = headers or {
        "X-RateLimit-Remaining": "100",
        "X-RateLimit-Reset": str(int(time.time()) + 3600),
    }
    # No Link header by default (single page)
    if "Link" not in (headers or {}):
        resp.headers.setdefault("Link", "")
    return resp


class TestGitHubReviewFetcher:
    def test_fetch_reviews_returns_list(self, tmp_path):
        from fit.training.github import GitHubReviewFetcher, GitHubSourceConfig

        cfg = GitHubSourceConfig(
            repos=["test/repo"], token="fake-tok",
            cache_dir=str(tmp_path),
        )
        fetcher = GitHubReviewFetcher()

        pr_list = [{"number": 1, "title": "Fix bug", "user": {"login": "dev1"}}]
        reviews = [{"user": {"login": "rev1"}, "state": "APPROVED", "id": 100}]
        comments = [{
            "user": {"login": "rev1"},
            "body": "Looks good to me, nice refactor",
            "diff_hunk": "@@ -1,3 +1,5 @@\n+foo\n+bar",
            "path": "src/main.py",
            "line": 10,
            "created_at": "2025-01-01T00:00:00Z",
            "in_reply_to_id": None,
            "id": 200,
        }]

        with patch.object(fetcher, "_get_paginated") as mock_pag:
            mock_pag.side_effect = [pr_list, reviews, comments]
            result = fetcher.fetch_reviews(cfg)

        assert isinstance(result, list)
        assert len(result) == 1
        rec = result[0]
        assert rec["pr_number"] == 1
        assert rec["pr_title"] == "Fix bug"
        assert rec["reviewer"] == "rev1"
        assert rec["state"] == "APPROVED"
        assert rec["body"] == "Looks good to me, nice refactor"
        assert rec["diff_hunk"] == "@@ -1,3 +1,5 @@\n+foo\n+bar"
        assert rec["path"] == "src/main.py"
        assert rec["is_bot"] is False

    def test_filters_short_bodies(self, tmp_path):
        from fit.training.github import GitHubReviewFetcher, GitHubSourceConfig

        cfg = GitHubSourceConfig(
            repos=["test/repo"], token="fake", min_body_length=10,
            cache_dir=str(tmp_path),
        )
        fetcher = GitHubReviewFetcher()

        pr_list = [{"number": 1, "title": "PR", "user": {"login": "a"}}]
        reviews = [{"user": {"login": "r"}, "state": "APPROVED", "id": 1}]
        comments = [{
            "user": {"login": "r"},
            "body": "ok",  # too short
            "diff_hunk": "@@",
            "path": "f.py",
            "line": 1,
            "created_at": "2025-01-01T00:00:00Z",
            "in_reply_to_id": None,
            "id": 2,
        }]

        with patch.object(fetcher, "_get_paginated") as mock_pag:
            mock_pag.side_effect = [pr_list, reviews, comments]
            result = fetcher.fetch_reviews(cfg)

        assert len(result) == 0

    def test_detects_copilot_bot(self, tmp_path):
        from fit.training.github import GitHubReviewFetcher, GitHubSourceConfig

        cfg = GitHubSourceConfig(
            repos=["t/r"], token="fake", cache_dir=str(tmp_path),
        )
        fetcher = GitHubReviewFetcher()

        pr_list = [{"number": 1, "title": "PR", "user": {"login": "a"}}]
        reviews = [
            {"user": {"login": "github-copilot[bot]"}, "state": "COMMENTED", "id": 1},
        ]
        comments = [{
            "user": {"login": "github-copilot[bot]"},
            "body": "Consider using a context manager here for safety",
            "diff_hunk": "@@ code @@",
            "path": "f.py",
            "line": 5,
            "created_at": "2025-01-01T00:00:00Z",
            "in_reply_to_id": None,
            "id": 2,
        }]

        with patch.object(fetcher, "_get_paginated") as mock_pag:
            mock_pag.side_effect = [pr_list, reviews, comments]
            result = fetcher.fetch_reviews(cfg)

        assert len(result) == 1
        assert result[0]["is_bot"] is True

    def test_cache_hit(self, tmp_path):
        from fit.training.github import GitHubReviewFetcher, GitHubSourceConfig

        cfg = GitHubSourceConfig(
            repos=["t/r"], token="fake", cache_dir=str(tmp_path),
        )
        fetcher = GitHubReviewFetcher()

        # Pre-populate cache
        cache_key = "t_r_pulls"
        cache_file = tmp_path / f"{cache_key}.json"
        cached = [{"number": 99, "title": "Cached", "user": {"login": "x"}}]
        cache_file.write_text(json.dumps(cached))

        reviews = [{"user": {"login": "r"}, "state": "APPROVED", "id": 1}]
        comments = [{
            "user": {"login": "r"},
            "body": "This is a cached review comment body",
            "diff_hunk": "@@",
            "path": "f.py",
            "line": 1,
            "created_at": "2025-01-01T00:00:00Z",
            "in_reply_to_id": None,
            "id": 2,
        }]

        with patch.object(fetcher, "_get_paginated") as mock_pag:
            # First call returns from cache, next two are reviews/comments
            mock_pag.side_effect = [reviews, comments]
            with patch.object(fetcher, "_get_cached") as mock_cache:
                mock_cache.return_value = cached
                result = fetcher.fetch_reviews(cfg)

        assert len(result) == 1
        assert result[0]["pr_number"] == 99


# ---------------------------------------------------------------------------
# _map_review_to_raw
# ---------------------------------------------------------------------------

class TestMapReviewToRaw:
    def test_approved_score(self):
        from fit.training.github import _map_review_to_raw

        raw = _map_review_to_raw({
            "pr_number": 1,
            "pr_title": "Fix",
            "reviewer": "dev",
            "state": "APPROVED",
            "body": "LGTM, nice work",
            "diff_hunk": "@@ code @@",
            "path": "f.py",
            "line": 10,
            "created_at": "2025-01-01T00:00:00Z",
            "is_bot": False,
        }, domain="code-review")

        assert raw["reward"]["score"] == 0.9
        assert raw["input"]["prompt"] == "@@ code @@"
        assert raw["advice"]["steering_text"] == "LGTM, nice work"
        assert raw["advice"]["domain"] == "code-review"

    def test_changes_requested_score(self):
        from fit.training.github import _map_review_to_raw

        raw = _map_review_to_raw({
            "pr_number": 2,
            "pr_title": "Bad PR",
            "reviewer": "rev",
            "state": "CHANGES_REQUESTED",
            "body": "Needs significant refactoring here",
            "diff_hunk": "@@ diff @@",
            "path": "x.py",
            "line": 5,
            "created_at": "2025-01-01T00:00:00Z",
            "is_bot": False,
        }, domain="code-review")

        assert raw["reward"]["score"] == 0.6

    def test_commented_score(self):
        from fit.training.github import _map_review_to_raw

        raw = _map_review_to_raw({
            "pr_number": 3,
            "pr_title": "PR",
            "reviewer": "r",
            "state": "COMMENTED",
            "body": "Consider using a different approach",
            "diff_hunk": "@@",
            "path": "y.py",
            "line": 1,
            "created_at": "2025-01-01T00:00:00Z",
            "is_bot": False,
        }, domain="code-review")

        assert raw["reward"]["score"] == 0.75

    def test_dismissed_score(self):
        from fit.training.github import _map_review_to_raw

        raw = _map_review_to_raw({
            "pr_number": 4,
            "pr_title": "PR",
            "reviewer": "r",
            "state": "DISMISSED",
            "body": "Dismissing this review comment now",
            "diff_hunk": "@@",
            "path": "z.py",
            "line": 1,
            "created_at": "2025-01-01T00:00:00Z",
            "is_bot": False,
        }, domain="code-review")

        assert raw["reward"]["score"] == 0.5

    def test_unknown_state_defaults(self):
        from fit.training.github import _map_review_to_raw

        raw = _map_review_to_raw({
            "pr_number": 5,
            "pr_title": "PR",
            "reviewer": "r",
            "state": "PENDING",
            "body": "Still working on this review comment",
            "diff_hunk": "@@",
            "path": "a.py",
            "line": 1,
            "created_at": "2025-01-01T00:00:00Z",
            "is_bot": False,
        }, domain="code-review")

        assert raw["reward"]["score"] == 0.5

    def test_copilot_tagged_in_metadata(self):
        from fit.training.github import _map_review_to_raw

        raw = _map_review_to_raw({
            "pr_number": 1,
            "pr_title": "PR",
            "reviewer": "copilot[bot]",
            "state": "COMMENTED",
            "body": "Consider using a context manager",
            "diff_hunk": "@@",
            "path": "f.py",
            "line": 1,
            "created_at": "2025-01-01T00:00:00Z",
            "is_bot": True,
        }, domain="code-review")

        assert raw["metadata"]["is_copilot"] is True
        assert raw["metadata"]["is_bot"] is True
        assert raw["metadata"]["reviewer"] == "copilot[bot]"

    def test_output_compatible_with_parse_raw(self):
        """Mapped dict must be parseable by tracer._parse_raw."""
        from fit.training.github import _map_review_to_raw
        from fit.training.tracer import _parse_raw

        raw = _map_review_to_raw({
            "pr_number": 1,
            "pr_title": "Fix",
            "reviewer": "dev",
            "state": "APPROVED",
            "body": "Excellent change, well tested",
            "diff_hunk": "@@ code @@",
            "path": "f.py",
            "line": 10,
            "created_at": "2025-01-01T00:00:00Z",
            "is_bot": False,
        }, domain="code-review")

        rec = _parse_raw(raw)
        assert rec.prompt == "@@ code @@"
        assert rec.advice_text == "Excellent change, well tested"
        assert rec.advice_domain == "code-review"
        assert rec.reward_score == 0.9


# ---------------------------------------------------------------------------
# TraceIngester.load_github_reviews
# ---------------------------------------------------------------------------

class TestTraceIngesterGitHub:
    def test_load_github_reviews_returns_self(self):
        from fit.training.github import GitHubSourceConfig
        from fit.training.tracer import TraceIngester

        cfg = GitHubSourceConfig(repos=["t/r"], token="fake")
        ingester = TraceIngester()

        with patch(
            "fit.training.github.GitHubReviewFetcher"
        ) as MockFetcher:
            instance = MockFetcher.return_value
            instance.fetch_reviews.return_value = [{
                "pr_number": 1,
                "pr_title": "PR",
                "reviewer": "r",
                "state": "APPROVED",
                "body": "Looks good, approved this change",
                "diff_hunk": "@@ code @@",
                "path": "f.py",
                "line": 1,
                "created_at": "2025-01-01T00:00:00Z",
                "is_bot": False,
            }]
            result = ingester.load_github_reviews(cfg)

        assert result is ingester
        assert ingester.count() == 1

    def test_load_github_reviews_with_kwargs(self):
        from fit.training.tracer import TraceIngester

        ingester = TraceIngester()

        with patch(
            "fit.training.github.GitHubReviewFetcher"
        ) as MockFetcher:
            instance = MockFetcher.return_value
            instance.fetch_reviews.return_value = [{
                "pr_number": 1,
                "pr_title": "PR",
                "reviewer": "r",
                "state": "APPROVED",
                "body": "Nice implementation of the feature",
                "diff_hunk": "@@ code @@",
                "path": "f.py",
                "line": 1,
                "created_at": "2025-01-01T00:00:00Z",
                "is_bot": False,
            }]
            result = ingester.load_github_reviews(
                repos=["o/r"], token="tok-123",
            )

        assert result is ingester
        assert ingester.count() == 1


# ---------------------------------------------------------------------------
# __init__.py lazy imports
# ---------------------------------------------------------------------------

class TestInitLazyImports:
    def test_github_source_config_importable(self):
        from fit.training import GitHubSourceConfig

        assert GitHubSourceConfig is not None

    def test_github_review_fetcher_importable(self):
        from fit.training import GitHubReviewFetcher

        assert GitHubReviewFetcher is not None

    def test_in_all(self):
        import fit.training as mod

        assert "GitHubSourceConfig" in mod.__all__
        assert "GitHubReviewFetcher" in mod.__all__


# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------

class TestFixtureData:
    @pytest.fixture()
    def fixture_path(self):
        return (
            Path(__file__).resolve().parent.parent.parent
            / "spec" / "v1.0" / "fixtures" / "github-review-sample.jsonl"
        )

    def test_fixture_exists(self, fixture_path):
        assert fixture_path.exists(), f"Missing fixture: {fixture_path}"

    def test_fixture_has_five_records(self, fixture_path):
        records = []
        with fixture_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        assert len(records) == 5

    def test_fixture_record_types(self, fixture_path):
        records = []
        with fixture_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        # Record 1: human APPROVED
        assert records[0]["state"] == "APPROVED"
        assert records[0]["is_bot"] is False
        assert records[0]["diff_hunk"] != ""

        # Record 2: copilot bot
        assert records[1]["is_bot"] is True
        assert "copilot" in records[1]["reviewer"].lower()

        # Record 3: threaded reply
        assert records[2].get("in_reply_to_id") is not None

        # Record 4: CHANGES_REQUESTED
        assert records[3]["state"] == "CHANGES_REQUESTED"

        # Record 5: DISMISSED
        assert records[4]["state"] == "DISMISSED"
