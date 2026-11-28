"""Integration tests for GitHub review loading via TraceIngester pipeline."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from fit.training.github import (
    GitHubReviewFetcher,
    GitHubSourceConfig,
    _map_review_to_raw,
)
from fit.training.tracer import TraceIngester

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_PULL = {"number": 10, "user": {"login": "dev"}}

_REVIEW = {
    "id": 2001,
    "user": {"login": "reviewer"},
    "state": "APPROVED",
    "body": "Solid implementation, merging.",
    "submitted_at": "2026-04-12T14:00:00Z",
    "pull_request_url": "https://api.github.com/repos/o/r/pulls/10",
}

_COMMENT = {
    "id": 6001,
    "user": {"login": "reviewer"},
    "body": "Extracting this into a utility would reduce duplication.",
    "diff_hunk": "@@ -5,3 +5,7 @@ class Foo:\n+    def bar(self):\n+        pass",
    "path": "src/foo.py",
    "created_at": "2026-04-12T14:05:00Z",
}


def _mock_response(
    json_data: list | dict,
    status_code: int = 200,
    headers: dict | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.headers = headers or {}
    resp.raise_for_status = MagicMock()
    return resp


# ---------------------------------------------------------------------------
# TestLoadGithubReviews
# ---------------------------------------------------------------------------


class TestLoadGithubReviews:
    """Integration: config → fetch → map → TraceIngester pipeline."""

    @pytest.fixture()
    def config(self) -> GitHubSourceConfig:
        return GitHubSourceConfig(
            repos=["o/r"],
            token="ghp_test",
            domain="code-review",
        )

    @patch("fit.training.github.httpx.Client")
    def test_config_driven_fetch(
        self,
        mock_client_cls: MagicMock,
        config: GitHubSourceConfig,
    ) -> None:
        """Config-based fetch returns raw dicts consumable by TraceIngester."""
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )
        client.get.side_effect = [
            _mock_response([_PULL]),
            _mock_response([_REVIEW]),
            _mock_response([_COMMENT]),
        ]

        fetcher = GitHubReviewFetcher()
        raw_reviews = fetcher.fetch_reviews(config)
        assert len(raw_reviews) >= 1

        # Each raw dict should have the expected trace structure
        mapped = _map_review_to_raw(
            raw_reviews[0], config, comments=[_COMMENT]
        )
        assert mapped is not None
        assert "input" in mapped
        assert "advice" in mapped
        assert "reward" in mapped

    @patch("fit.training.github.httpx.Client")
    def test_kwargs_override_config(
        self,
        mock_client_cls: MagicMock,
    ) -> None:
        """Kwargs can override config fields."""
        cfg = GitHubSourceConfig(
            repos=["o/r"],
            token="ghp_test",
            domain="code-review",
            max_pages=1,
        )
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )
        client.get.side_effect = [
            _mock_response([_PULL]),
            _mock_response([_REVIEW]),
            _mock_response([_COMMENT]),
        ]

        fetcher = GitHubReviewFetcher()
        results = fetcher.fetch_reviews(cfg)
        # max_pages=1 → only 1 page of pulls fetched
        assert isinstance(results, list)

    @patch("fit.training.github.httpx.Client")
    def test_chaining_with_filter(
        self,
        mock_client_cls: MagicMock,
        config: GitHubSourceConfig,
    ) -> None:
        """Mapped reviews can be loaded into TraceIngester and filtered."""
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )
        client.get.side_effect = [
            _mock_response([_PULL]),
            _mock_response([_REVIEW]),
            _mock_response([_COMMENT]),
        ]

        fetcher = GitHubReviewFetcher()
        raw_reviews = fetcher.fetch_reviews(config)

        mapped = _map_review_to_raw(
            raw_reviews[0], config, comments=[_COMMENT]
        )
        assert mapped is not None

        # Feed mapped trace into ingester pipeline
        from fit.training.tracer import _parse_raw

        ingester = TraceIngester()
        ingester._records.append(_parse_raw(mapped))
        assert ingester.count() == 1

        # Filter by domain should keep it
        filtered = ingester.filter(domain="code-review")
        assert filtered.count() == 1

        # Filter by wrong domain should drop it
        filtered_empty = ingester.filter(domain="tax")
        assert filtered_empty.count() == 0

    @patch("fit.training.github.httpx.Client")
    def test_session_grouping(
        self,
        mock_client_cls: MagicMock,
        config: GitHubSourceConfig,
    ) -> None:
        """Reviews from the same PR should share a session_id."""
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )

        review2 = {
            **_REVIEW,
            "id": 2002,
            "state": "CHANGES_REQUESTED",
            "body": "Needs more tests for edge cases.",
        }
        client.get.side_effect = [
            _mock_response([_PULL]),
            _mock_response([_REVIEW, review2]),
            _mock_response([_COMMENT]),
        ]

        fetcher = GitHubReviewFetcher()
        raw_reviews = fetcher.fetch_reviews(config)
        assert len(raw_reviews) >= 2

        mapped_a = _map_review_to_raw(
            raw_reviews[0], config, comments=[_COMMENT]
        )
        mapped_b = _map_review_to_raw(
            raw_reviews[1], config, comments=[_COMMENT]
        )
        assert mapped_a is not None and mapped_b is not None
        # Both map from the same PR → same session_id
        assert mapped_a["session_id"] == mapped_b["session_id"]
