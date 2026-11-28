"""GitHub PR review comment ingester for fit training pipeline."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

_COPILOT_LOGINS = frozenset({
    "copilot",
    "github-copilot[bot]",
    "copilot[bot]",
})

_REWARD_BY_STATE: dict[str, float] = {
    "approved": 0.9,
    "commented": 0.75,
    "changes_requested": 0.6,
    "dismissed": 0.5,
}

_CACHE_TTL_SECONDS = 86400  # 24h


@dataclass(frozen=True)
class GitHubSourceConfig:
    """Config for GitHub review ingestion.

    Token resolved from GITHUB_TOKEN env at fetch time when empty.
    """

    repos: list[str]
    token: str = ""
    domain: str = "code-review"
    state: str = "closed"
    since: str | None = None
    per_page: int = 30
    max_pages: int = 50
    cache_dir: str = "~/.cache/fit/github"
    min_body_length: int = 10


def _resolve_token(config: GitHubSourceConfig) -> str:
    """Return explicit token or fall back to GITHUB_TOKEN env."""
    return config.token or os.environ.get("GITHUB_TOKEN", "")


class GitHubReviewFetcher:
    """Sync fetcher for GitHub PR review comments."""

    def fetch_reviews(
        self, config: GitHubSourceConfig,
    ) -> list[dict[str, Any]]:
        """Fetch review comments across configured repos."""
        token = _resolve_token(config)
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        with httpx.Client(timeout=30.0) as client:
            return self._fetch_all(client, config)

    def _fetch_all(
        self,
        client: httpx.Client,
        config: GitHubSourceConfig,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        cache_dir = Path(config.cache_dir).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)

        for repo in config.repos:
            owner, name = repo.split("/", 1)
            base = f"https://api.github.com/repos/{owner}/{name}"

            cache_key = (
                f"{owner}_{name}_pulls_{config.state}_{config.per_page}"
            )
            prs = self._get_cached_or_fetch(
                client, cache_dir,
                cache_key,
                f"{base}/pulls",
                config,
                params={"state": config.state, "per_page": config.per_page},
            )

            for pr in prs:
                pr_num = pr["number"]
                pr_title = pr.get("title", "")

                reviews = self._get_paginated(
                    client, f"{base}/pulls/{pr_num}/reviews", config,
                )
                reviewer_state: dict[str, str] = {}
                for rev in reviews:
                    login = rev["user"]["login"]
                    reviewer_state[login] = rev["state"]

                    # Review-level body (overall review summary)
                    body = rev.get("body") or ""
                    if len(body) >= config.min_body_length:
                        is_bot = login.lower() in _COPILOT_LOGINS
                        results.append({
                            "pr_number": pr_num,
                            "pr_title": pr_title,
                            "reviewer": login,
                            "state": rev["state"],
                            "body": body,
                            "diff_hunk": "",
                            "path": "",
                            "line": None,
                            "created_at": rev.get(
                                "submitted_at", "",
                            ),
                            "is_bot": is_bot,
                            "in_reply_to_id": None,
                        })

                comments = self._get_paginated(
                    client, f"{base}/pulls/{pr_num}/comments", config,
                )

                for c in comments:
                    login = c["user"]["login"]
                    body = c.get("body", "")
                    if len(body) < config.min_body_length:
                        continue

                    state = reviewer_state.get(login, "COMMENTED")
                    is_bot = login.lower() in _COPILOT_LOGINS

                    results.append({
                        "pr_number": pr_num,
                        "pr_title": pr_title,
                        "reviewer": login,
                        "state": state,
                        "body": body,
                        "diff_hunk": c.get("diff_hunk", ""),
                        "path": c.get("path", ""),
                        "line": c.get("line"),
                        "created_at": c.get("created_at", ""),
                        "is_bot": is_bot,
                        "in_reply_to_id": c.get("in_reply_to_id"),
                    })

        return results

    def _get_cached_or_fetch(
        self,
        client: httpx.Client,
        cache_dir: Path,
        key: str,
        url: str,
        config: GitHubSourceConfig,
        params: dict | None = None,
    ) -> list[dict]:
        cached = self._get_cached(cache_dir, key)
        if cached is not None:
            return cached
        data = self._get_paginated(client, url, config, params=params)
        if data:
            self._set_cache(cache_dir, key, data)
        return data

    @staticmethod
    def _get_cached(cache_dir: Path, key: str) -> list[dict] | None:
        path = cache_dir / f"{key}.json"
        if not path.exists():
            return None
        age = time.time() - path.stat().st_mtime
        if age > _CACHE_TTL_SECONDS:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    @staticmethod
    def _set_cache(cache_dir: Path, key: str, data: list[dict]) -> None:
        path = cache_dir / f"{key}.json"
        try:
            path.write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8",
            )
        except OSError:
            pass

    def _get_paginated(
        self,
        client: httpx.Client,
        url: str,
        config: GitHubSourceConfig,
        params: dict | None = None,
    ) -> list[dict]:
        all_items: list[dict] = []
        next_url: str | None = url
        page = 0
        req_params = dict(params or {})

        while next_url and page < config.max_pages:
            resp = client.get(
                next_url, params=req_params, headers=self._headers,
            )
            resp.raise_for_status()

            _check_rate_limit(resp)

            data = resp.json()
            if isinstance(data, list):
                all_items.extend(data)
            else:
                all_items.append(data)

            next_url = _parse_next_link(resp.headers.get("Link", ""))
            req_params = {}
            page += 1

        return all_items


def _parse_next_link(link_header: str) -> str | None:
    if not link_header:
        return None
    for part in link_header.split(","):
        if 'rel="next"' in part:
            return part.split(";")[0].strip().strip("<>")
    return None


def _check_rate_limit(resp: httpx.Response) -> None:
    remaining = resp.headers.get("X-RateLimit-Remaining")
    if remaining is not None and int(remaining) < 10:
        reset_ts = int(resp.headers.get("X-RateLimit-Reset", "0"))
        wait = max(0, reset_ts - int(time.time())) + 1
        time.sleep(min(wait, 60))


def _map_review_to_raw(
    review: dict[str, Any],
    config: GitHubSourceConfig | None = None,
    *,
    comments: list[dict[str, Any]] | None = None,
    domain: str = "code-review",
) -> dict[str, Any] | None:
    """Map a fetched review to trace-format-v1 shape.

    Supports two call styles:
    - Simple: _map_review_to_raw(flat_dict, domain="code-review")
    - Full:   _map_review_to_raw(review, config, comments=[...])

    Returns None when all comments are filtered by min_body_length.
    """
    effective_domain = domain
    min_body = 10

    if config is not None:
        effective_domain = config.domain
        min_body = config.min_body_length

    # Full style: review + comments separate
    if comments is not None:
        eligible = [
            c for c in comments if len(c.get("body", "")) >= min_body
        ]
        if not eligible:
            return None
        comment = eligible[0]
        state = review.get("state", "").lower()
        score = _REWARD_BY_STATE.get(state, 0.5)
        reviewer = review.get("user", {}).get("login", "")
        is_copilot = reviewer.lower() in _COPILOT_LOGINS
        pr_url = review.get("pull_request_url", "")
        pr_num = int(pr_url.rstrip("/").rsplit("/", 1)[-1]) if pr_url else 0

        return {
            "id": hashlib.sha256(
                f"{pr_num}:{reviewer}:{comment.get('created_at', '')}"
                .encode()
            ).hexdigest()[:16],
            "session_id": f"gh-pr-{pr_num}",
            "timestamp": comment.get("created_at", ""),
            "input": {
                "prompt": comment.get("diff_hunk", ""),
                "context": {
                    "path": comment.get("path", ""),
                    "line": comment.get("line"),
                    "pr_number": pr_num,
                },
            },
            "advice": {
                "steering_text": comment.get("body", ""),
                "domain": effective_domain,
                "confidence": score,
            },
            "frontier": {"output": "", "model": "github-review"},
            "reward": {
                "score": score,
                "breakdown": {"review_state": score},
            },
            "metadata": {
                "reviewer": reviewer,
                "is_copilot": is_copilot,
                "source": "github",
                "state": review.get("state", ""),
            },
        }

    # Simple style: pre-joined flat dict
    state = review.get("state", "").lower()
    score = _REWARD_BY_STATE.get(state, 0.5)
    reviewer = review.get("reviewer", "")
    is_bot = review.get("is_bot", False)
    is_copilot = reviewer.lower() in _COPILOT_LOGINS

    return {
        "id": hashlib.sha256(
            f"{review.get('pr_number', '')}:{reviewer}"
            f":{review.get('created_at', '')}".encode()
        ).hexdigest()[:16],
        "session_id": f"gh-pr-{review.get('pr_number', '')}",
        "timestamp": review.get("created_at", ""),
        "input": {
            "prompt": review.get("diff_hunk", ""),
            "context": {
                "path": review.get("path", ""),
                "line": review.get("line"),
                "pr_number": review.get("pr_number"),
                "pr_title": review.get("pr_title", ""),
            },
        },
        "advice": {
            "steering_text": review.get("body", ""),
            "domain": effective_domain,
            "confidence": score,
        },
        "frontier": {"output": "", "model": "github-review"},
        "reward": {
            "score": score,
            "breakdown": {"review_state": score},
        },
        "metadata": {
            "reviewer": reviewer,
            "is_bot": is_bot,
            "is_copilot": is_copilot,
            "source": "github",
            "state": review.get("state", ""),
        },
    }
