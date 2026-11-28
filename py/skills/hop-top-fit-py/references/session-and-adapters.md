# Session, adapters, traces, bus

Source: `py/src/fit/`. Wire formats:
[advice](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/advice-format-v1.md),
[reward](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/reward-schema-v1.md),
[trace](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/trace-format-v1.md).

## Types (`fit.types`, frozen dataclasses)

| Type | Fields |
|------|--------|
| `Advice` | `domain`, `steering_text`, `confidence`, `constraints=[]`, `metadata={}`, `version="1.0"` |
| `Reward` | `score: float \| None`, `breakdown: dict[str, float]`, `metadata={}` |
| `Trace` | `id`, `session_id`, `timestamp`, `input`, `advice`, `frontier`, `reward`, `metadata={}` |

## Session

`Session(advisor, adapter, scorer, config=None)`. `run(prompt, context=None)`:

1. `advisor.generate_advice({"prompt": prompt, "context": ctx})`; on any
   exception use `Advice("unknown", "", 0.0)`
2. `adapter.call(prompt, advice)`; the metadata gains `output`. On exception
   the metadata is `{"error": ..., "output": ""}` and scoring is skipped
3. `scorer.score(output, ctx)`; on exception the reward is nil-scored with
   `scorer_failure`
4. build the `Trace` with new UUIDs and a UTC ISO timestamp

`SessionConfig(mode, max_steps, reward_threshold)` exists and is unused.

## Scorers (`fit.reward`)

`CompositeScorer(scorers, weights=None)` takes a weighted mean; equal weights
by default; a length mismatch raises `ValueError`; any child with a `None`
score makes the composite `None` with `metadata["error"] ==
"child_score_is_null"`. `DimensionScorer(name)` always scores 0.5.

## Adapters (`fit.adapters`)

| Class | Defaults | Notes |
|-------|----------|-------|
| `AnthropicAdapter(model, api_key, client)` | `claude-sonnet-4-6` | needs the `anthropic` package or `client=` |
| `OpenAIAdapter(model, api_key, client)` | `gpt-5` | needs the `openai` package or `client=` |
| `OllamaAdapter(model, base_url, http_client)` | `llama3`, `http://localhost:11434` | httpx only |

All three put `[Advisor Guidance]` plus `advice.steering_text` in the system
prompt. Provider failures map to `FitError` with a stable `code`
(`FIT_ADAPTER_AUTH`, `FIT_ADAPTER_RATE`, `FIT_ADAPTER_MODEL`,
`FIT_ADAPTER_TIMEOUT`), a `fix` hint and a `retryable` flag. Pass `client=`
to inject a fake in tests.

## Traces (`fit.trace`)

`TraceWriter(dir).write(trace, step=1)` writes `<dir>/<session_id>/step-001.yaml`
and returns the path. `TraceReader(dir)` has `list_sessions()` and
`read(session_id, step=1)`, which returns a plain dict. `fit.training`
ingests the same layout.

## Bus (`fit.bus`)

An in-process pub/sub with MQTT-style topics (`*` one segment, `#` trailing).
`create_bus()`, `bus.subscribe(pattern, handler)` returns an unsubscribe
function, `bus.publish(create_event(topic, source, payload))`. Topics:
`TOPIC_TRACE_CREATED` (`fit.trace.created`), `TOPIC_TRACE_BATCH`,
`TOPIC_ADVISOR_UPDATED`. `Session` never publishes; publish the trace yourself.

## Tests

`cd py && PYTHONPATH=src python -m pytest tests/ -x -q`. The snippet test is
`tests/test_skill_snippets.py`.
