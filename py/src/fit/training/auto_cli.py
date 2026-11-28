"""CLI: fit-coach auto-optimize command."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from . import stem_sessions
from .auto_loop import AutoLoop, AutoLoopConfig, AutoLoopResult
from .mutations import (
    JunkFilterMutator,
    LLMGuidedMutator,
    MissGuidedMutator,
)
from .tracer import TraceRecord
from .usp_spec import UspSession

_MUTATOR_MAP: dict[str, type] = {
    "miss-guided": MissGuidedMutator,
    "junk-filter": JunkFilterMutator,
    "llm-guided": LLMGuidedMutator,
}

_DEFAULT_QUERIES = [
    "fix the failing test",
    "commit and push changes",
    "implement authentication",
    "refactor the module",
    "add error handling",
    "create a new track",
    "debug the crash",
    "review the PR comments",
    "run tests in parallel",
    "set up CI pipeline",
    "optimize the query",
    "handle edge cases",
    "write documentation",
    "deploy to staging",
    "resolve merge conflict",
]


def build_auto_parser() -> argparse.ArgumentParser:
    """Build argparse parser for auto-optimize subcommand."""
    parser = argparse.ArgumentParser(
        prog="fit-coach auto-optimize",
        description="Run Karpathy auto-optimization loop.",
    )
    parser.add_argument(
        "--data-dir", required=True,
        help="USP sessions directory",
    )
    parser.add_argument(
        "--output", default="./advisor.yaml",
        help="Output advisor YAML path",
    )
    parser.add_argument(
        "--max-iterations", type=int, default=10,
        help="Max optimization iterations",
    )
    parser.add_argument(
        "--timeout", type=int, default=1800,
        help="Timeout in seconds",
    )
    parser.add_argument(
        "--ollama-endpoint", default="http://localhost:11434",
        help="Ollama API endpoint",
    )
    parser.add_argument(
        "--ollama-model", default="qwen3-coder:latest",
        help="Ollama model name",
    )
    parser.add_argument(
        "--mutators",
        default="miss-guided,junk-filter,llm-guided",
        help="Comma-separated mutator names",
    )
    parser.add_argument(
        "--datasets", default="",
        help="Comma-separated HF dataset names",
    )
    parser.add_argument(
        "--max-dataset-records", type=int, default=500,
        help="Max records per dataset",
    )
    return parser


def create_mutators(
    spec: str,
    *,
    endpoint: str,
    model: str,
) -> list[Any]:
    """Instantiate mutators from comma-separated spec string."""
    if not spec.strip():
        return []
    mutators: list[Any] = []
    for name in spec.split(","):
        name = name.strip()
        if not name:
            continue
        if name not in _MUTATOR_MAP:
            raise ValueError(
                f"Unknown mutator {name!r}. "
                f"Available: {', '.join(sorted(_MUTATOR_MAP))}"
            )
        cls = _MUTATOR_MAP[name]
        if cls is LLMGuidedMutator:
            mutators.append(cls(endpoint=endpoint, model=model))
        else:
            mutators.append(cls())
    return mutators


def run_auto_optimize(
    argv: list[str] | None = None,
) -> AutoLoopResult:
    """Parse args, load data, run auto-loop, print JSON result."""
    parser = build_auto_parser()
    args = parser.parse_args(argv)

    _log(f"Loading records from {args.data_dir}")
    records = _load_records(
        data_dir=args.data_dir,
        datasets=args.datasets,
        max_dataset_records=args.max_dataset_records,
    )
    _log(f"Loaded {len(records)} records")

    if not records:
        raise SystemExit("No records extracted; nothing to optimize")

    mutators = create_mutators(
        args.mutators,
        endpoint=args.ollama_endpoint,
        model=args.ollama_model,
    )

    config = AutoLoopConfig(
        query_set=list(_DEFAULT_QUERIES),
        max_iterations=args.max_iterations,
        timeout_s=args.timeout,
        ollama_endpoint=args.ollama_endpoint,
        ollama_model=args.ollama_model,
    )

    output_dir = str(Path(args.output).parent / "auto-loop-results")
    loop = AutoLoop(
        config=config,
        records=records,
        mutators=mutators or None,
        output_dir=output_dir,
    )

    _log("Starting auto-optimization loop")
    result = loop.run()

    # Copy best advisor.yaml to requested output path
    if result.best_library_path:
        best = Path(result.best_library_path)
        dest = Path(args.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if best.exists():
            dest.write_text(best.read_text())
            _log(f"Best advisor saved to {dest}")

    _log(
        f"Done: {len(result.iterations)} iterations, "
        f"best={result.best_hit_rate:.2%} "
        f"(iter {result.best_iteration}), "
        f"time={result.total_time_s:.1f}s"
    )

    # JSON summary to stdout
    summary = {
        "best_iteration": result.best_iteration,
        "best_hit_rate": result.best_hit_rate,
        "best_library_path": result.best_library_path,
        "total_iterations": len(result.iterations),
        "total_time_s": round(result.total_time_s, 2),
        "iterations": [
            {
                "iteration": ir.iteration,
                "hit_rate": ir.hit_rate,
                "library_entries": ir.library_entries,
                "time_s": round(ir.time_s, 2),
                "mutations_applied": ir.mutations_applied,
            }
            for ir in result.iterations
        ],
    }
    print(json.dumps(summary, indent=2))

    return result


# -- Data loading (reuses bench-run patterns) ---------------------------------

def _load_records(
    *,
    data_dir: str,
    datasets: str,
    max_dataset_records: int,
    seed: int = 42,
    max_sessions: int = 7,
    max_turns: int = 500,
) -> list[TraceRecord]:
    """Load TraceRecords from session data + optional HF datasets."""
    records: list[TraceRecord] = []

    # Local sessions (stem)
    sessions = _load_usp_sessions(
        data_dir, max_sessions, max_turns, seed,
    )
    _log(f"  sessions: {len(sessions)}")
    records.extend(_extract_all(sessions))

    # Public datasets
    ds_names = [
        n.strip() for n in datasets.split(",") if n.strip()
    ]
    if ds_names:
        ds_records = _load_public_datasets(
            ds_names, max_dataset_records, seed,
        )
        records.extend(ds_records)
        _log(f"  +{len(ds_records)} from datasets")

    return records


def _load_usp_sessions(
    data_dir: str,
    max_count: int,
    max_turns: int,
    seed: int,
) -> list[tuple[str, UspSession]]:
    """Load sessions via the stem CLI; empty when stem is absent."""
    return stem_sessions.load_sessions(max_count, max_turns, seed, log=_log)


def _extract_all(
    sessions: list[tuple[str, UspSession]],
) -> list[TraceRecord]:
    """Run all extractors over sessions."""
    from .correction_extractor import extract_patterns_from_session
    from .expertise_extractor import extract_expertise_demos
    from .reasoning_extractor import extract_reasoning_chains
    from .strategy_extractor import extract_strategy_switches

    records: list[TraceRecord] = []
    for cli, session in sessions:
        for p in extract_patterns_from_session(session):
            records.append(TraceRecord(
                id=f"c-{len(records)}",
                session_id=session.id,
                timestamp=session.started_at,
                prompt=p.context_before[:500],
                context={},
                advice_text=p.successful_call[2][:300],
                advice_domain="correction",
                advice_confidence=0.9,
                frontier_output="",
                frontier_model=cli,
                reward_score=0.95,
                reward_breakdown={},
            ))
        for p in extract_strategy_switches(session):
            records.append(TraceRecord(
                id=f"s-{len(records)}",
                session_id=session.id,
                timestamp=session.started_at,
                prompt=p.context[:500],
                context={},
                advice_text=p.new_approach[:300],
                advice_domain="strategy",
                advice_confidence=0.85,
                frontier_output="",
                frontier_model=cli,
                reward_score=0.90,
                reward_breakdown={},
            ))
        for p in extract_reasoning_chains(session):
            records.append(TraceRecord(
                id=f"r-{len(records)}",
                session_id=session.id,
                timestamp=session.started_at,
                prompt=p.context[:500],
                context={},
                advice_text=p.reasoning_text[:300],
                advice_domain="reasoning",
                advice_confidence=0.85,
                frontier_output="",
                frontier_model=cli,
                reward_score=0.85 if p.action_succeeded else 0.3,
                reward_breakdown={},
            ))
        for p in extract_expertise_demos(session):
            records.append(TraceRecord(
                id=f"e-{len(records)}",
                session_id=session.id,
                timestamp=session.started_at,
                prompt=p.context[:500],
                context={},
                advice_text=p.text[:300],
                advice_domain="expertise",
                advice_confidence=p.depth_score,
                frontier_output="",
                frontier_model=cli,
                reward_score=p.depth_score,
                reward_breakdown={},
            ))
    return [r for r in records if r.advice_text.strip()]


def _load_public_datasets(
    names: list[str],
    max_per_dataset: int,
    seed: int,
) -> list[TraceRecord]:
    """Load records from public HF datasets."""
    records: list[TraceRecord] = []
    rng = random.Random(seed)
    try:
        from .datasets import load_dataset
    except ImportError:
        _log("  datasets module unavailable")
        return records

    for name in names:
        try:
            ds_records = load_dataset(name)
            if len(ds_records) > max_per_dataset:
                ds_records = rng.sample(ds_records, max_per_dataset)
            records.extend(ds_records)
            _log(f"  dataset {name}: {len(ds_records)} records")
        except Exception as exc:  # noqa: BLE001
            _log(
                f"  dataset {name}: {type(exc).__name__}: "
                f"{str(exc)[:80]}"
            )
    return records


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main() -> None:
    """Entry point for standalone execution."""
    try:
        run_auto_optimize()
    except SystemExit:
        raise
    except (ValueError, FileNotFoundError) as exc:
        _log(f"Error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
