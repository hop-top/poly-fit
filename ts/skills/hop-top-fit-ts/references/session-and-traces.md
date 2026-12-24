# Session, traces, bus

Source: `ts/src/`. Wire formats:
[advice](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/advice-format-v1.md),
[reward](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/reward-schema-v1.md),
[trace](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/trace-format-v1.md),
[session protocol](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/session-protocol.md).

## Types (interfaces from `@hop-top/fit`)

| Type | Fields |
|------|--------|
| `Advice` | `domain`, `steering_text`, `confidence`, `constraints?`, `metadata?`, `version` (required; use `"1.0"`) |
| `Reward` | `score: number \| null`, `breakdown: Record<string, number>`, `metadata?` |
| `Trace` | `id`, `session_id`, `timestamp`, `input`, `advice`, `frontier`, `reward`, `metadata?` |
| `SessionResult` | `output`, `reward`, `trace`, `state` |

## Session

`new Session(advisor, adapter, scorer, config?)` with `config` a
`Partial<SessionConfig>`: `mode` (`"one-shot"` default, `"multi-turn"`),
`maxSteps` (10), `rewardThreshold` (1.0). Each step runs
`advise, frontier, score, trace` and moves the state machine
(`SessionState.Init`, `Advise`, `Frontier`, `Score`, `Trace`, `Done`); an
illegal move throws. Read `getState()`, `getStep()`, `getTraces()`.

Step order and fallbacks match the other ports: the advisor receives
`{ prompt, context }`; an advisor throw becomes empty `unknown` advice; an
adapter throw gives `output ""`, the metadata `{ error, output }` and a null
reward with `frontier_failure` (the scorer is skipped); a scorer throw gives a
null reward with `scorer_failure`. A one-shot `run` ends in `Done`.
`run` resets step, traces and state, so one `Session` serves many runs.

## Scorers

`CompositeScorer(scorers, weights?)`: weighted mean, equal weights by default,
a length mismatch throws. A null child score makes the composite null with
`metadata.error` `child_score_is_null`. `CompositeScorer.composite(names)` uses
a private dimension scorer that always returns 0.5.

## Adapters

`Adapter.call` returns `{ output, meta }`. Put `advice.steering_text` (and
`constraints`) in the system prompt of your request and return provider
details in `meta`. The shipped `AnthropicAdapter(model?, apiKey?)`,
`OpenAIAdapter(model?, apiKey?)` and `OllamaAdapter(model?, baseUrl?)` accept
those arguments and ignore them: they return a fixed string.

## Traces

`TraceWriter(dir).write(trace, step = 1)` writes
`<dir>/<session_id>/step-001.yaml` and resolves to the path.
`TraceReader(dir)`: `listSessions()` (sorted; `[]` if the directory is
missing) and `read(sessionId, step = 1)`. YAML uses the JSON schema, so values
round-trip as plain JSON types.

## Bus

`createBus(adapter?)` defaults to `MemoryAdapter`. `bus.subscribe(pattern,
handler)` returns an unsubscribe function; patterns use `*` for one segment
and `#` for trailing segments. `bus.publish(createEvent(topic, source,
payload))` throws after `close()`. Topics: `TOPIC_TRACE_CREATED`
(`fit.trace.created`), `TOPIC_TRACE_BATCH`, `TOPIC_ADVISOR_UPDATED`.

## Build and test

`cd ts && pnpm exec tsc` builds to `dist/`; `pnpm exec vitest run` tests; `pnpm exec tsc --noEmit`
lints. The snippet test is `tests/skill-snippets.test.ts`; `vitest.config.ts`
aliases `@hop-top/fit` to `src/index.ts` for it.
