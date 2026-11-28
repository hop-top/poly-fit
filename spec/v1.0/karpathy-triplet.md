# Karpathy Triplet

Auto-optimization contract for fit's training loop.
Defines what changes, what measures progress, and when to stop.

## Background

Manual bench iterations (v1–v7) proved the pipeline works but
exposed diminishing returns from hand-tuning. The triplet formalizes
the loop so a meta-agent can replace manual iteration.

| Version | Retrieval | Quality | Notes |
|---------|-----------|---------|-------|
| v1 | 93% | junk | raw token bags; high match, useless advice |
| v5 | 73% | good | 20 BAD→GOOD examples; generalized steering |
| v6 | 73% | good | automated baseline; same prompt, same results |
| v7 | 87% | mixed | public datasets added; retrieval up, some raw leaks |

Key insight: retrieval and quality trade off. Broad intents match
more queries but dilute steering. The combined metric captures both.

## 1. Editable Surface

What the meta-agent MAY change between iterations:

| Surface | Location | Mechanism |
|---------|----------|-----------|
| `steering_text` | `AdviceEntry.steering_text` | rewrite content of library entries |
| Summarizer prompt | `AdviceSummarizer._summarize_batch` | modify BAD→GOOD examples, instructions |
| Cluster labels | `IntentLabeler.label` | change labeling prompt, token count |

What is NOT editable:

- Extractors (`correction_extractor`, `strategy_extractor`, etc.)
- Pipeline code (`bench-run.py`, `variant_ranker.py` scoring logic)
- Reward schema (`reward-schema-v1.md`)
- Query set (fixed for comparability)

### Surface constraints

- `steering_text` max 300 chars (enforced by `bench-run.py` L278)
- Summarizer prompt must produce numbered output parseable by
  `_parse_batch`
- Cluster labels must be 3–5 lowercase words (enforced by
  `IntentLabeler._call_llm`)

## 2. Metric

### Primary: retrieval hit rate

```
hit_rate = count(queries where confidence > 0) / len(QUERIES)
```

Measured against fixed 15-query set defined in `bench-run.py:QUERIES`.
A hit means `LibraryAdvisor.generate_advice` returned non-zero
confidence for the query.

### Secondary: advice quality score

LLM-judged generalization score per retrieved entry:

```
quality_score = avg(judge(entry.steering_text) for matched entries)
```

Judge criteria (0.0–1.0 each, averaged):
- **Generality**: applies to any instance of the intent, not one case
- **Actionability**: developer can act on it without extra context
- **Concreteness**: specific enough to change behavior

Entries that leak raw output (tool dumps, code listings) score 0.0
on all three axes.

### Combined metric

```
M = hit_rate × mean(quality_score)
```

Range: [0.0, 1.0]. Rewards both coverage and quality.

Current baselines:

| Version | hit_rate | quality (est.) | M (est.) |
|---------|----------|----------------|----------|
| v1 | 0.93 | ~0.10 | ~0.09 |
| v5 | 0.73 | ~0.70 | ~0.51 |
| v6 | 0.73 | ~0.70 | ~0.51 |
| v7 | 0.87 | ~0.50 | ~0.43 |

## 3. Budget

Three stopping conditions; first one reached halts the loop.

| Condition | Default | Env override |
|-----------|---------|--------------|
| Max iterations | 10 | `MAX_ITERATIONS` |
| Wall-clock timeout | 30 min | `MAX_WALL_CLOCK_S` |
| Convergence | delta < 0.01 for 3 iters | `CONVERGENCE_WINDOW` |

### Convergence

Track `M` across iterations. If the absolute difference between
consecutive `M` values stays below threshold for `CONVERGENCE_WINDOW`
consecutive iterations, declare converged.

```
converged = all(
    abs(M[i] - M[i-1]) < 0.01
    for i in range(-WINDOW, 0)
)
```

### Iteration cost

Each iteration runs the full pipeline: extract → cluster → rank →
summarize → evaluate. Approximate cost from v6/v7 benchmarks:

| Phase | Time (7 sessions) |
|-------|-------------------|
| Extract | ~5–18s |
| Cluster (LLM) | ~56–654s |
| Summarize (LLM) | ~44–321s |
| Evaluate | <1s |
| **Total** | ~2–17 min |

At 10 iterations × ~10 min avg = ~100 min worst case. The 30-min
default timeout caps wall-clock for single-surface edits; full
sweeps across all three surfaces need explicit budget override.

## Loop Contract

```
initialize: load current library + surfaces
for i in 1..MAX_ITERATIONS:
    mutate: pick surface, apply edit
    evaluate: run bench, compute M
    record: store (surface_edit, M, artifacts)
    if converged(M, window=3, threshold=0.01):
        break
    if wall_clock > timeout:
        break
select: best M across all iterations
emit: winning surface values + library
```

The meta-agent MUST NOT modify anything outside the editable
surface. Each iteration MUST produce a `results.json` matching
the existing bench output schema.

## References

- `py/bench-run.py` — evaluation runner
- `py/src/fit/training/advice_summarizer.py` — summarizer prompt
- `py/src/fit/training/variant_ranker.py` — IntentLabeler
- `py/src/fit/training/library_advisor.py` — AdviceEntry, LibraryAdvisor
- `spec/advice-format-v1.md` — advice output schema
- `spec/reward-schema-v1.md` — reward scoring schema
