#!/usr/bin/env python3
"""Karpathy auto-optimization loop on tax-compliance domain.

Proof-of-concept: runs the cluster->rank->summarize->eval loop
on 6 tax-compliance fixture traces with MissGuided + JunkFilter
mutation strategies.

Usage:
    cd py && PYTHONPATH=src python examples/karpathy_tax_compliance.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "spec" / "v1.0" / "fixtures" / "traces-sample.jsonl"
BENCHMARK_DIR = ROOT / "docs" / "benchmarks" / "tax-compliance"

sys.path.insert(0, str(ROOT / "py" / "src"))

from fit.training.auto_loop import AutoLoop, AutoLoopConfig
from fit.training.mutations import JunkFilterMutator, MissGuidedMutator
from fit.training.tracer import TraceIngester

TAX_QUERIES = [
    "standard deduction eligibility",
    "capital gains calculation",
    "EITC qualification",
    "filing status determination",
    "estimated tax payment",
]


def main() -> int:
    if not FIXTURES.exists():
        print(f"ERROR: fixture not found: {FIXTURES}", file=sys.stderr)
        return 1

    # 1. Load traces
    records = TraceIngester().load_jsonl(FIXTURES).to_trace_records()
    print(f"Loaded {len(records)} tax-compliance traces")

    # 2. Configure loop
    config = AutoLoopConfig(
        query_set=TAX_QUERIES,
        max_iterations=5,
        timeout_s=600,
        convergence_threshold=0.01,
        convergence_patience=2,
    )

    mutators = [MissGuidedMutator(), JunkFilterMutator()]

    output_dir = BENCHMARK_DIR / "runs"
    loop = AutoLoop(
        config=config,
        records=records,
        mutators=mutators,
        output_dir=str(output_dir),
    )

    # 3. Run
    print(f"Running {config.max_iterations} iterations "
          f"against {len(TAX_QUERIES)} queries ...\n")
    result = loop.run()

    # 4. Save results
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": str(FIXTURES.relative_to(ROOT)),
        "traces": len(records),
        "queries": TAX_QUERIES,
        "iterations": [
            {
                "iteration": ir.iteration,
                "hit_rate": round(ir.hit_rate, 4),
                "hits": ir.retrieval_hits,
                "total": ir.retrieval_total,
                "library_entries": ir.library_entries,
                "time_s": round(ir.time_s, 2),
                "mutations": ir.mutations_applied,
            }
            for ir in result.iterations
        ],
        "best_iteration": result.best_iteration,
        "best_hit_rate": round(result.best_hit_rate, 4),
        "total_time_s": round(result.total_time_s, 2),
    }
    results_path = BENCHMARK_DIR / "results.json"
    results_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 5. Print summary
    _print_summary(result, records)
    print(f"\nArtifacts saved to {BENCHMARK_DIR.relative_to(ROOT)}/")
    return 0


def _print_summary(result, records) -> None:
    print("=" * 60)
    print("  TAX-COMPLIANCE BENCHMARK RESULTS")
    print("=" * 60)
    print(f"  Traces:          {len(records)}")
    print(f"  Queries:         {len(TAX_QUERIES)}")
    print(f"  Iterations:      {len(result.iterations)}")
    print(f"  Best iteration:  {result.best_iteration}")
    print(f"  Best hit rate:   {result.best_hit_rate:.2%}")
    print(f"  Total time:      {result.total_time_s:.1f}s")
    print()
    for ir in result.iterations:
        muts = ", ".join(ir.mutations_applied) if ir.mutations_applied else "-"
        print(f"  iter {ir.iteration}: "
              f"hits={ir.retrieval_hits}/{ir.retrieval_total} "
              f"({ir.hit_rate:.0%}) "
              f"entries={ir.library_entries} "
              f"mutations=[{muts}] "
              f"({ir.time_s:.1f}s)")
    if result.best_library_path:
        print(f"\n  Best library: {result.best_library_path}")
    print("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
