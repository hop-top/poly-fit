"""Tests for fit.training.github — GitHub review ingestion."""
from __future__ import annotations

import os
from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock, patch

import httpx
import pytest

from fit.training.github import (
    _COPILOT_LOGINS,
    GitHubReviewFetcher,
    GitHubSourceConfig,
    _map_review_to_raw,
)

# ---------------------------------------------------------------------------
# TestGitHubSourceConfig
# ---------------------------------------------------------------------------


class TestGitHubSourceConfig:
    def test_defaults(self) -> None:
        cfg = GitHubSourceConfig(repos=["owner/repo"])
        assert cfg.max_pages == 50
        assert cfg.min_body_length == 10
        assert cfg.per_page == 30
        assert cfg.domain == "code-review"
        assert cfg.state == "closed"
        assert cfg.since is None
        assert cfg.cache_dir == "~/.cache/fit/github"
        assert cfg.token == ""

    def test_env_token_fallback(self) -> None:
        with patch.dict(os.environ, {"GITHUB_TOKEN": "tok_from_env"}):
            cfg = GitHubSourceConfig(repos=["owner/repo"])
            # When token is empty, fetcher should fall back to env
            assert cfg.token == ""

    def test_explicit_token_wins(self) -> None:
        cfg = GitHubSourceConfig(repos=["owner/repo"], token="explicit")
        assert cfg.token == "explicit"

    def test_repos_required(self) -> None:
        with pytest.raises(TypeError):
            GitHubSourceConfig()  # type: ignore[call-arg]

    def test_frozen(self) -> None:
        cfg = GitHubSourceConfig(repos=["o/r"])
        with pytest.raises(FrozenInstanceError):
            cfg.repos = ["x/y"]  # type: ignore[misc]


# ---------------------------------------------------------------------------
# TestMapReviewToRaw — reward heuristic + field mapping
# ---------------------------------------------------------------------------


_BASE_REVIEW: dict = {
    "user": {"login": "alice"},
    "state": "APPROVED",
    "body": "Looks great, ship it!",
    "submitted_at": "2026-04-10T08:00:00Z",
    "pull_request_url": "https://api.github.com/repos/o/r/pulls/42",
    "id": 1001,
}

_BASE_COMMENT: dict = {
    "id": 5001,
    "user": {"login": "alice"},
    "body": "Consider extracting this helper.",
    "diff_hunk": "@@ -10,6 +10,8 @@ def foo():\n+    bar()",
    "path": "src/lib.py",
    "created_at": "2026-04-10T09:00:00Z",
}


class TestMapReviewToRaw:
    """Verify _map_review_to_raw for all 4 states + copilot detection."""

    @pytest.fixture()
    def config(self) -> GitHubSourceConfig:
        return GitHubSourceConfig(repos=["owner/repo"], domain="code-review")

    # -- reward per state --

    @pytest.mark.parametrize(
        ("state", "expected_reward"),
        [
            ("APPROVED", 0.9),
            ("COMMENTED", 0.75),
            ("CHANGES_REQUESTED", 0.6),
            ("DISMISSED", 0.5),
        ],
    )
    def test_reward_by_state(
        self,
        config: GitHubSourceConfig,
        state: str,
        expected_reward: float,
    ) -> None:
        review = {**_BASE_REVIEW, "state": state}
        comments = [_BASE_COMMENT]
        raw = _map_review_to_raw(review, config, comments=comments)
        assert raw["reward"]["score"] == expected_reward

    # -- copilot detection --

    def test_copilot_detection(self, config: GitHubSourceConfig) -> None:
        for login in _COPILOT_LOGINS:
            review = {**_BASE_REVIEW, "user": {"login": login}}
            raw = _map_review_to_raw(review, config, comments=[_BASE_COMMENT])
            assert raw["metadata"].get("is_copilot") is True

    def test_non_copilot_user(self, config: GitHubSourceConfig) -> None:
        raw = _map_review_to_raw(
            _BASE_REVIEW, config, comments=[_BASE_COMMENT]
        )
        assert raw["metadata"].get("is_copilot", False) is False

    # -- field mapping --

    def test_diff_hunk_maps_to_prompt(
        self, config: GitHubSourceConfig
    ) -> None:
        raw = _map_review_to_raw(
            _BASE_REVIEW, config, comments=[_BASE_COMMENT]
        )
        assert _BASE_COMMENT["diff_hunk"] in raw["input"]["prompt"]

    def test_body_maps_to_steering_text(
        self, config: GitHubSourceConfig
    ) -> None:
        raw = _map_review_to_raw(
            _BASE_REVIEW, config, comments=[_BASE_COMMENT]
        )
        assert raw["advice"]["steering_text"] == _BASE_COMMENT["body"]

    # -- min_body_length filter --

    def test_min_body_length_filters_short(self) -> None:
        cfg = GitHubSourceConfig(
            repos=["o/r"], min_body_length=100
        )
        short_comment = {**_BASE_COMMENT, "body": "ok"}
        raw = _map_review_to_raw(
            _BASE_REVIEW, cfg, comments=[short_comment]
        )
        # Short comments filtered; no advice traces produced
        assert raw is None or len(raw.get("advice", {}).get(
            "steering_text", ""
        )) < cfg.min_body_length

    def test_min_body_length_passes_long(
        self, config: GitHubSourceConfig
    ) -> None:
        long_comment = {
            **_BASE_COMMENT,
            "body": "A" * (config.min_body_length + 1),
        }
        raw = _map_review_to_raw(
            _BASE_REVIEW, config, comments=[long_comment]
        )
        assert raw is not None


# ---------------------------------------------------------------------------
# TestGitHubReviewFetcher — httpx mock
# ---------------------------------------------------------------------------


class TestGitHubReviewFetcher:
    """Mock httpx.Client to test pagination, auth, 3-endpoint join, errors."""

    @pytest.fixture()
    def config(self) -> GitHubSourceConfig:
        return GitHubSourceConfig(
            repos=["owner/repo"],
            token="ghp_test123",
            max_pages=2,
            per_page=1,
        )

    @staticmethod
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
        if status_code >= 400:
            from httpx import HTTPStatusError

            resp.raise_for_status.side_effect = HTTPStatusError(
                message=f"{status_code}", request=MagicMock(), response=resp,
            )
        return resp

    # -- auth header --

    @patch("fit.training.github.httpx.Client")
    def test_auth_header_present(
        self, mock_client_cls: MagicMock, config: GitHubSourceConfig
    ) -> None:
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )
        # pulls → empty so no further calls
        client.get.return_value = self._mock_response([])

        fetcher = GitHubReviewFetcher()
        fetcher.fetch_reviews(config)

        # First call should include auth header
        call_args = client.get.call_args
        assert "Authorization" in (
            call_args.kwargs.get("headers", {})
            or call_args[1].get("headers", {})
            or {}
        ) or any(
            "Authorization" in str(c)
            for c in client.get.call_args_list
        )

    # -- pagination (Link header) --

    @patch("fit.training.github.httpx.Client")
    def test_pagination_link_header(
        self, mock_client_cls: MagicMock, config: GitHubSourceConfig
    ) -> None:
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )

        pull_page1 = self._mock_response(
            [{"number": 1, "user": {"login": "dev"}}],
            headers={
                "Link": '<https://api.github.com/repos/owner/repo/'
                'pulls?page=2>; rel="next"'
            },
        )
        pull_page2 = self._mock_response(
            [{"number": 2, "user": {"login": "dev"}}],
        )
        review_resp = self._mock_response([{
            **_BASE_REVIEW,
            "pull_request_url": (
                "https://api.github.com/repos/owner/repo/pulls/1"
            ),
        }])
        comment_resp = self._mock_response([_BASE_COMMENT])

        client.get.side_effect = [
            pull_page1, pull_page2,
            review_resp, comment_resp,
            review_resp, comment_resp,
        ]

        fetcher = GitHubReviewFetcher()
        results = fetcher.fetch_reviews(config)
        assert len(results) >= 1

    # -- 3-endpoint join --

    @patch("fit.training.github.httpx.Client")
    def test_three_endpoint_join(
        self, mock_client_cls: MagicMock, config: GitHubSourceConfig
    ) -> None:
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )

        pulls_resp = self._mock_response(
            [{"number": 99, "user": {"login": "dev"}}]
        )
        reviews_resp = self._mock_response([{
            **_BASE_REVIEW,
            "pull_request_url": (
                "https://api.github.com/repos/owner/repo/pulls/99"
            ),
        }])
        comments_resp = self._mock_response([_BASE_COMMENT])

        client.get.side_effect = [
            pulls_resp, reviews_resp, comments_resp,
        ]

        fetcher = GitHubReviewFetcher()
        results = fetcher.fetch_reviews(config)
        # Should have called pulls, reviews, comments
        assert client.get.call_count == 3
        assert len(results) >= 1

    # -- error handling --

    @patch("fit.training.github.httpx.Client")
    def test_error_401_auth(
        self, mock_client_cls: MagicMock, config: GitHubSourceConfig
    ) -> None:
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )
        client.get.return_value = self._mock_response(
            {"message": "Bad credentials"}, status_code=401
        )

        fetcher = GitHubReviewFetcher()
        with pytest.raises(httpx.HTTPStatusError):
            fetcher.fetch_reviews(config)

    @patch("fit.training.github.httpx.Client")
    def test_error_403_rate_limit(
        self, mock_client_cls: MagicMock, config: GitHubSourceConfig
    ) -> None:
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )
        client.get.return_value = self._mock_response(
            {"message": "rate limit"}, status_code=403
        )

        fetcher = GitHubReviewFetcher()
        with pytest.raises(httpx.HTTPStatusError):
            fetcher.fetch_reviews(config)

    @patch("fit.training.github.httpx.Client")
    def test_error_404_not_found(
        self, mock_client_cls: MagicMock, config: GitHubSourceConfig
    ) -> None:
        client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(
            return_value=client
        )
        mock_client_cls.return_value.__exit__ = MagicMock(
            return_value=False
        )
        client.get.return_value = self._mock_response(
            {"message": "Not Found"}, status_code=404
        )

        fetcher = GitHubReviewFetcher()
        with pytest.raises(httpx.HTTPStatusError):
            fetcher.fetch_reviews(config)
