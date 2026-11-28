# Session and types

Source: `go/advisor.go`, `adapter.go`, `reward.go`, `xrr.go`, `session.go`,
`events.go`. Wire formats:
[advice](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/advice-format-v1.md),
[reward](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/reward-schema-v1.md),
[trace](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/trace-format-v1.md).

## Types

| Type | Fields |
|------|--------|
| `Advice` | `Domain`, `SteeringText`, `Confidence` (0 to 1), `Constraints []string`, `Metadata map[string]any`, `Version` |
| `Reward` | `Score *float64` (nil means the step failed), `Breakdown map[string]float64`, `Metadata` |
| `Trace` | `ID`, `SessionID`, `Timestamp` (RFC 3339 UTC), `Input`, `Advice *Advice`, `Frontier map[string]any`, `Reward *Reward`, `Metadata` |
| `SessionResult` | `Output string`, `Reward *Reward`, `Trace *Trace` |

JSON and YAML tags are snake_case (`steering_text`, `session_id`).

## Session

`NewSession(advisor, adapter, scorer)` sets `Config` to one-shot, 10 steps,
threshold 1.0. The fields `Advisor`, `Adapter`, `Scorer`, `Config`, `Tracer`
and `Bus` are exported. `Run(ctx, prompt, contextMap)` does, in order:

1. build `input = {"prompt", "context"}`; a nil context becomes an empty map
2. `Advisor.GenerateAdvice(ctx, input)`; on error use empty `unknown` advice
3. `Adapter.Call(ctx, prompt, advice)`; its metadata map gains `output`
4. `Scorer.Score(output, contextMap)`; on error the reward is nil-scored with
   `scorer_failure`
5. build the `Trace` (new UUIDs for trace and session) and publish it on `Bus`

On a frontier error step 3 yields output `""`, the metadata gains `error`, the
scorer is skipped, and the reward is nil-scored with `frontier_failure`. `Run`
still returns `err == nil`.

## Writing an adapter

The adapter owns the request to the frontier model. Put
`advice.SteeringText` (and `advice.Constraints`) in the system prompt, return
the model's text as output, and return metadata such as `model`, `provider`
and `usage`; keep keys JSON-serialisable because they land in the trace.

## Bus events

`Session.Bus` accepts a kit `bus.Bus` (import `hop.top/kit/go/runtime/bus`). Topics:

| Const | Topic | Published by |
|-------|-------|--------------|
| `TopicTraceCreated` | `fit.trace.created` | `Session.Run`, payload is `*Trace` |
| `TopicTraceBatch` | `fit.trace.batch` | nothing yet |
| `TopicAdvisorUpdated` | `fit.advisor.updated` | nothing yet |

A nil `Bus` publishes nothing. The `fit` command wires one from `--bus`.

## Tests

`cd go && go test ./... -count=1`. `conformance_test.go` round-trips the shared
fixtures in `spec/v1.0/fixtures`.
