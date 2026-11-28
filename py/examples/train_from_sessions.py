#!/usr/bin/env python3
"""End-to-end demo: ingest USP sessions → cluster → rank → reward → train.

Uses synthetic fixtures from spec/v1.0/fixtures/usp-sessions/.

Usage:
    cd py && PYTHONPATH=src python examples/train_from_sessions.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "spec" / "v1.0" / "fixtures" / "usp-sessions"

sys.path.insert(0, str(ROOT / "py" / "src"))

from fit.training.tracer import TraceRecord
from fit.training.usp_reader import UspSessionReader
from fit.training.usp_spec import UspSession
from fit.training.variant_ranker import IntentClusterer, ScoredVariant, VariantRanker
from fit.training.session_reward import (
    CompositeSessionReward,
    ConversationFlowReward,
    EditQualityReward,
    SessionOutcomeReward,
    ToolSuccessReward,
)


def session_to_records(session: UspSession) -> list[TraceRecord]:
    """Convert a UspSession into TraceRecords (one per user→assistant exchange)."""
    records: list[TraceRecord] = []
    user_prompt = ""
    idx = 0
    for turn in session.turns:
        if turn.role == "user" and not turn.tool_calls:
            user_prompt = turn.content
        elif turn.role == "assistant" and user_prompt:
            tool_names = [tc.name for tc in turn.tool_calls]
            tool_ok = [bool(tc.output) for tc in turn.tool_calls]
            records.append(TraceRecord(
                id=f"{session.id}-{idx}",
                session_id=session.id,
                timestamp=turn.timestamp,
                prompt=user_prompt,
                context=json.dumps({
                    "cwd": session.project_cwd,
                    "git_branch": session.git_branch,
                    "tool_results": [{"ok": ok} for ok in tool_ok],
                }),
                advice_text="",
                advice_domain="code",
                advice_confidence=0.0,
                frontier_output=turn.content,
                frontier_model="claude",
                reward_score=None,
                reward_breakdown={},
                metadata={
                    "tool_names": tool_names,
                    "tool_call_count": len(turn.tool_calls),
                },
            ))
            idx += 1
            if not turn.tool_calls:
                user_prompt = ""
    return records


def main() -> None:
    # --- Step 1: Ingest ---
    print("=== Step 1: Ingest USP sessions ===")
    reader = UspSessionReader()
    sessions = reader.load_from_dir(FIXTURES)
    print(f"  Loaded {len(sessions)} sessions from {FIXTURES.name}/")
    for s in sessions:
        print(f"    {s.id}: {len(s.turns)} turns, cwd={s.project_cwd}")

    # --- Step 2: Convert to TraceRecords ---
    print("\n=== Step 2: Convert to TraceRecords ===")
    all_records: list[TraceRecord] = []
    for s in sessions:
        recs = session_to_records(s)
        all_records.extend(recs)
    print(f"  Produced {len(all_records)} trace records")

    # --- Step 3: Cluster by intent ---
    print("\n=== Step 3: Intent Clustering ===")
    clusterer = IntentClusterer()
    clusters = clusterer.cluster(all_records)
    print(f"  Found {len(clusters)} intent clusters:")
    for key, recs in clusters.items():
        prompts = {r.prompt[:50] for r in recs}
        print(f"    [{key}] ({len(recs)} variants)")
        for p in prompts:
            print(f"      - {p!r}")

    # --- Step 4: Rank variants ---
    print("\n=== Step 4: Variant Ranking ===")
    ranker = VariantRanker()
    all_ranked: list[ScoredVariant] = []
    for key, recs in clusters.items():
        ranked = ranker.rank(recs)
        all_ranked.extend(ranked)
        print(f"  Cluster [{key}]:")
        for sv in ranked:
            marker = " *BEST*" if sv.is_best else ""
            print(f"    {sv.record.id}: score={sv.score:.3f}{marker}")
            for k, v in sv.scores_breakdown.items():
                print(f"      {k}: {v:.3f}")

    # --- Step 5: Apply session rewards ---
    print("\n=== Step 5: Session Reward Derivation ===")
    reward_fn = CompositeSessionReward([
        (ToolSuccessReward(), 0.3),
        (EditQualityReward(), 0.2),
        (ConversationFlowReward(), 0.2),
        (SessionOutcomeReward(), 0.3),
    ])
    for sv in all_ranked[:5]:
        ctx = sv.record.context
        if not isinstance(ctx, str):
            ctx = json.dumps(ctx)
        reward = reward_fn(ctx, sv.record.advice_text, sv.record.frontier_output)
        print(f"  {sv.record.id}: composite_reward={reward:.3f}")

    # --- Step 6: Strategy selection ---
    print("\n=== Step 6: Dataset Strategy Selection ===")
    best_only = [sv for sv in all_ranked if sv.is_best]
    contrastive = []
    for key, recs in clusters.items():
        ranked = ranker.rank(recs)
        if len(ranked) >= 2:
            contrastive.append((ranked[0], ranked[-1]))
    print(f"  best-only: {len(best_only)} examples")
    print(f"  all:       {len(all_ranked)} examples")
    print(f"  contrastive: {len(contrastive)} pairs")

    print("\n=== Pipeline complete ===")
    print(f"  Total sessions: {len(sessions)}")
    print(f"  Total records:  {len(all_records)}")
    print(f"  Intent clusters: {len(clusters)}")
    print(f"  Ranked variants: {len(all_ranked)}")


if __name__ == "__main__":
    main()
