"""Ingest GitHub PR reviews into fit trace format.

Usage:
    python -m examples.ingest_github --repo owner/repo --token ghp_xxx
    python -m examples.ingest_github --config reviews.yaml --output traces.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

import yaml

from fit.training.github import (
    GitHubReviewFetcher,
    GitHubSourceConfig,
    _map_review_to_raw,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _expand_env_vars(text: str) -> str:
    """Expand ${VAR} placeholders via os.environ."""
    return _ENV_VAR_RE.sub(
        lambda m: os.environ.get(m.group(1), m.group(0)), text
    )


def _load_yaml_config(path: str) -> dict:
    """Load YAML config with env-var interpolation."""
    raw = Path(path).read_text(encoding="utf-8")
    expanded = _expand_env_vars(raw)
    return yaml.safe_load(expanded) or {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest GitHub PR reviews into fit trace JSONL",
    )
    parser.add_argument(
        "--repo",
        action="append",
        default=[],
        dest="repos",
        help="GitHub repo (owner/repo); repeatable",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="GitHub token (default: $GITHUB_TOKEN)",
    )
    parser.add_argument(
        "--domain",
        default="code-review",
        help="Advice domain tag (default: code-review)",
    )
    parser.add_argument(
        "--since",
        default=None,
        help="ISO date filter for PRs (e.g. 2026-01-01)",
    )
    parser.add_argument(
        "--output",
        default="-",
        help="Output path for JSONL (default: stdout)",
    )
    parser.add_argument(
        "--cache-dir",
        default="~/.cache/fit/github",
        help="HTTP cache directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print config and exit without fetching",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config file (overrides CLI flags where set)",
    )
    return parser.parse_args(argv)


def _build_config(args: argparse.Namespace) -> GitHubSourceConfig:
    """Merge CLI args + YAML config into GitHubSourceConfig."""
    file_cfg: dict = {}
    if args.config:
        file_cfg = _load_yaml_config(args.config)

    repos = args.repos or file_cfg.get("repos", [])
    if not repos:
        logger.error("No repos specified (--repo or config.repos)")
        sys.exit(1)

    token = (
        args.token
        or file_cfg.get("token")
        or os.environ.get("GITHUB_TOKEN", "")
    )

    return GitHubSourceConfig(
        repos=repos,
        token=token,
        domain=args.domain or file_cfg.get("domain", "code-review"),
        since=args.since or file_cfg.get("since"),
        cache_dir=args.cache_dir or file_cfg.get(
            "cache_dir", "~/.cache/fit/github"
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = _build_config(args)

    if args.dry_run:
        logger.info("Dry run — config: %s", config)
        return

    fetcher = GitHubReviewFetcher()
    logger.info(
        "Fetching reviews from %d repo(s): %s",
        len(config.repos),
        ", ".join(config.repos),
    )
    raw_reviews = fetcher.fetch_reviews(config)
    logger.info("Fetched %d raw reviews", len(raw_reviews))

    traces: list[dict] = []
    for review in raw_reviews:
        mapped = _map_review_to_raw(review, config)
        if mapped is not None:
            traces.append(mapped)

    logger.info("Mapped %d traces (after min_body_length filter)", len(traces))

    out = sys.stdout if args.output == "-" else open(
        args.output, "w", encoding="utf-8"
    )
    try:
        for trace in traces:
            out.write(json.dumps(trace, ensure_ascii=False) + "\n")
    finally:
        if out is not sys.stdout:
            out.close()

    if args.output != "-":
        logger.info("Wrote %d traces to %s", len(traces), args.output)


if __name__ == "__main__":
    main()
