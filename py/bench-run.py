#!/usr/bin/env python3
"""Bench runner — saves all artifacts per iteration."""
from __future__ import annotations

import json
import glob
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from fit.training import stem_sessions
from fit.training.gemini_reader import GeminiSessionReader
from fit.training.correction_extractor import extract_patterns_from_session
from fit.training.strategy_extractor import extract_strategy_switches
from fit.training.reasoning_extractor import extract_reasoning_chains
from fit.training.expertise_extractor import extract_expertise_demos
from fit.training.thoughts_extractor import extract_thought_chains
from fit.training.variant_ranker import (
    IntentClusterer, IntentLabeler, VariantRanker,
)
from fit.training.library_advisor import AdviceEntry, LibraryAdvisor
from fit.training.advice_summarizer import AdviceSummarizer
from fit.training.tracer import TraceRecord

QUERIES = [
    "fix the failing test", "commit and push changes",
    "implement authentication", "refactor the module",
    "add error handling", "create a new track",
    "debug the crash", "review the PR comments",
    "run tests in parallel", "set up CI pipeline",
    "optimize the query", "handle edge cases",
    "write documentation", "deploy to staging",
    "resolve merge conflict",
]

OLLAMA = os.environ.get("OLLAMA_ENDPOINT", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3-coder:latest")
MAX_TURNS = int(os.environ.get("MAX_TURNS", "500"))
MAX_CLAUDE = int(os.environ.get("MAX_CLAUDE", "7"))
MAX_DATASET_RECORDS = int(os.environ.get("MAX_DATASET_RECORDS", "500"))
DATASETS = os.environ.get("DATASETS", "").split(",") if os.environ.get("DATASETS") else []
SEED = int(os.environ.get("SEED", "42"))


def load_claude_sessions(max_count, max_turns, seed):
    return stem_sessions.load_sessions(max_count, max_turns, seed, log=print)


def load_gemini_session():
    files = sorted(
        glob.glob(os.path.expanduser(
            "~/.gemini/tmp/*/chats/session-*.json"
        )),
        key=os.path.getsize, reverse=True,
    )
    medium = [
        f for f in files
        if 500_000 < os.path.getsize(f) < 5_000_000
    ]
    if not medium:
        return []
    gs = GeminiSessionReader().load_from_json(medium[0])
    return [("gemini", gs[0])] if gs else []


def extract_all(sessions):
    records = []
    for cli, session in sessions:
        for p in extract_patterns_from_session(session):
            records.append(TraceRecord(
                id=f"c-{len(records)}", session_id=session.id,
                timestamp=session.started_at,
                prompt=p.context_before[:500], context={},
                advice_text=p.successful_call[2][:300],
                advice_domain="correction", advice_confidence=0.9,
                frontier_output="", frontier_model=cli,
                reward_score=0.95, reward_breakdown={},
            ))
        for p in extract_strategy_switches(session):
            records.append(TraceRecord(
                id=f"s-{len(records)}", session_id=session.id,
                timestamp=session.started_at,
                prompt=p.context[:500], context={},
                advice_text=p.new_approach[:300],
                advice_domain="strategy", advice_confidence=0.85,
                frontier_output="", frontier_model=cli,
                reward_score=0.90, reward_breakdown={},
            ))
        for p in extract_reasoning_chains(session):
            records.append(TraceRecord(
                id=f"r-{len(records)}", session_id=session.id,
                timestamp=session.started_at,
                prompt=p.context[:500], context={},
                advice_text=p.reasoning_text[:300],
                advice_domain="reasoning", advice_confidence=0.85,
                frontier_output="", frontier_model=cli,
                reward_score=0.85 if p.action_succeeded else 0.3,
                reward_breakdown={},
            ))
        for p in extract_expertise_demos(session):
            records.append(TraceRecord(
                id=f"e-{len(records)}", session_id=session.id,
                timestamp=session.started_at,
                prompt=p.context[:500], context={},
                advice_text=p.text[:300],
                advice_domain="expertise",
                advice_confidence=p.depth_score,
                frontier_output="", frontier_model=cli,
                reward_score=p.depth_score, reward_breakdown={},
            ))
        if cli == "gemini":
            for tc in extract_thought_chains(session):
                records.append(TraceRecord(
                    id=f"t-{len(records)}", session_id=session.id,
                    timestamp=session.started_at,
                    prompt=tc.context[:500], context={},
                    advice_text=" ".join(tc.descriptions)[:300],
                    advice_domain="reasoning",
                    advice_confidence=0.85,
                    frontier_output="", frontier_model="gemini",
                    reward_score=0.85, reward_breakdown={},
                ))
    return [r for r in records if r.advice_text.strip()]


def load_public_datasets(names, max_per_dataset, seed):
    """Load records from public HF datasets."""
    records = []
    rng = random.Random(seed)
    try:
        from fit.training.datasets import load_dataset
    except ImportError:
        return records
    for name in names:
        if not name.strip():
            continue
        try:
            ds_records = load_dataset(name.strip())
            if len(ds_records) > max_per_dataset:
                ds_records = rng.sample(ds_records, max_per_dataset)
            records.extend(ds_records)
            print(
                f"  dataset {name}: {len(ds_records)} records",
                flush=True,
            )
        except Exception as exc:
            print(
                f"  dataset {name}: {type(exc).__name__}: "
                f"{str(exc)[:80]}", flush=True,
            )
    return records


def run_bench(version: str, description: str):
    out_dir = Path(f"bench-results/{version}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # Extract from sessions
    print(f"[{version}] Loading sessions...", flush=True)
    sessions = load_claude_sessions(MAX_CLAUDE, MAX_TURNS, SEED)
    sessions.extend(load_gemini_session())
    print(f"[{version}] Sessions: {len(sessions)}", flush=True)

    records = extract_all(sessions)

    # Mix in public datasets
    if DATASETS:
        print(f"[{version}] Loading datasets: {DATASETS}", flush=True)
        ds_records = load_public_datasets(
            DATASETS, MAX_DATASET_RECORDS, SEED,
        )
        records.extend(ds_records)
        print(
            f"[{version}] +{len(ds_records)} from datasets",
            flush=True,
        )

    by_model = {}
    for r in records:
        by_model[r.frontier_model] = by_model.get(
            r.frontier_model, 0
        ) + 1
    extract_time = time.time() - t0
    print(
        f"[{version}] Extract: {len(records)} ({by_model}) "
        f"in {extract_time:.1f}s", flush=True,
    )

    # Cluster
    t1 = time.time()
    labeler = IntentLabeler(endpoint=OLLAMA, model=MODEL)
    clusters = IntentClusterer(labeler=labeler).cluster(records)
    cluster_time = time.time() - t1
    print(
        f"[{version}] Cluster: {len(clusters)} "
        f"in {cluster_time:.1f}s", flush=True,
    )

    # Rank
    ranker = VariantRanker()
    best_records, entries_raw = [], []
    for key, recs in clusters.items():
        if len(recs) < 2 or key == "__empty__":
            continue
        variants = ranker.rank(recs)
        best = next((v for v in variants if v.is_best), None)
        if best and best.record.advice_text.strip():
            best_records.append(best.record)
            entries_raw.append(
                (key, best.score, best.record, len(variants))
            )

    # Summarize
    t2 = time.time()
    summarizer = AdviceSummarizer(
        endpoint=OLLAMA, model=MODEL, batch_size=5,
    )
    summarized = summarizer.summarize_records(best_records)
    summarize_time = time.time() - t2
    print(
        f"[{version}] Summarize: {len(summarized)} "
        f"in {summarize_time:.1f}s", flush=True,
    )

    # Build library
    entries = []
    for (key, score, _, nv), srec in zip(entries_raw, summarized):
        entries.append(AdviceEntry(
            intent=key,
            steering_text=srec.advice_text[:300],
            score=score, domain=srec.advice_domain,
            variants_count=nv,
        ))
    lib = LibraryAdvisor(entries)
    lib.save(str(out_dir / "advisor.yaml"))

    # Retrieval test
    hits = 0
    retrieval_details = []
    for q in QUERIES:
        a = lib.generate_advice({"prompt": q})
        hit = a.confidence > 0
        hits += int(hit)
        st = a.steering_text[:100].replace("\n", " ") if a.steering_text else "(none)"
        mark = "HIT" if hit else "MISS"
        print(f"  {mark} [{a.confidence:.2f}] \"{q}\" -> {st}", flush=True)
        retrieval_details.append({
            "query": q, "hit": hit,
            "confidence": a.confidence,
            "advice": a.steering_text[:200] if a.steering_text else "",
        })

    total_time = time.time() - t0

    # Save results
    results = {
        "version": version,
        "description": description,
        "timestamp": datetime.utcnow().isoformat(),
        "config": {
            "ollama_endpoint": OLLAMA, "model": MODEL,
            "max_turns": MAX_TURNS, "max_claude": MAX_CLAUDE,
            "seed": SEED,
        },
        "sessions": len(sessions),
        "sources": by_model,
        "records": len(records),
        "clusters": len(clusters),
        "library_entries": len(entries),
        "retrieval_hits": hits,
        "retrieval_total": len(QUERIES),
        "retrieval_pct": round(hits / len(QUERIES) * 100),
        "timing": {
            "extract_s": round(extract_time, 1),
            "cluster_s": round(cluster_time, 1),
            "summarize_s": round(summarize_time, 1),
            "total_s": round(total_time, 1),
        },
        "retrieval": retrieval_details,
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2)
    )

    # Save cluster dump
    cluster_dump = {
        k: len(v) for k, v in clusters.items()
    }
    (out_dir / "clusters.json").write_text(
        json.dumps(cluster_dump, indent=2)
    )

    print(
        f"\n=== {version} ===\n"
        f"Library: {len(entries)} | "
        f"Retrieval: {hits}/{len(QUERIES)} "
        f"({hits/len(QUERIES)*100:.0f}%) | "
        f"Total: {total_time:.0f}s\n"
        f"Saved to: {out_dir}/",
        flush=True,
    )
    return results


if __name__ == "__main__":
    version = sys.argv[1] if len(sys.argv) > 1 else f"v{int(time.time())}"
    desc = sys.argv[2] if len(sys.argv) > 2 else ""
    run_bench(version, desc)
