---
name: hop-top-fit-go
description: Build with fit's Go port (module hop.top/fit, package fit) and the fit command (serve, eval, trace). Use when Go code imports hop.top/fit, when implementing a Go Advisor, frontier Adapter or RewardScorer, when publishing session traces on an event bus, or when running fit serve, fit eval or fit trace. Not for training an advisor or choosing a language; use the hop-top-fit router.
license: MIT
compatibility: Go 1.26 or newer; go get hop.top/fit
metadata:
  version: "0.1.0-alpha.1" # x-release-please-version
  min_version: "0.1.0"
---

# hop-top-fit-go

Go port of fit: the session loop (advisor, frontier call, scorer, trace) as
three interfaces plus `Session`, and a `fit` command with `serve`, `eval` and
`trace`. Module `hop.top/fit`, package `fit`. The port ships no adapters,
scorers or remote advisor client; you implement the interfaces.

## Use another port when

- The task trains or exports an advisor model, or needs a ready Anthropic,
  OpenAI or Ollama adapter: Python or Rust, see
  [other ports](references/other-ports.md).
- The project is not Go, or the language is still open: load the
  [router skill](https://github.com/hop-top/fit/blob/main/skills/hop-top-fit/SKILL.md).

## Default path

[quickstart](assets/snippets/quickstart/main.go) runs one session with three
small types. The shape, from `go/`:

- `fit.Advisor`: `GenerateAdvice(ctx, input map[string]any) (*fit.Advice, error)`
  and `ModelID() string`.
- `fit.Adapter`: `Call(ctx, prompt string, advice *fit.Advice) (string, map[string]any, error)`.
- `fit.RewardScorer`: `Score(output string, context map[string]any) (*fit.Reward, error)`.
- `fit.NewSession(advisor, adapter, scorer).Run(ctx, prompt, contextMap)`
  returns `*fit.SessionResult{Output, Reward, Trace}`.

`input` to the advisor is `{"prompt": ..., "context": ...}`. The adapter
receives the advice and injects `advice.SteeringText` into the frontier
request; the frontier model is never modified. Details:
[session and types](references/session-and-types.md).

## The fit command

`fit serve`, `fit eval --dataset f.json`, `fit trace list|show`, `fit alias`;
global `--format`, `--bus memory|sqlite`, `--bus-path`. Flags, config keys and
environment variables: [CLI](references/cli.md). Build from source:
`cd go && go build -o fit ./cmd/fit`.

## Traps

- `Run` is one-shot only. `SessionConfig` and the `SessionState` constants
  exist but nothing reads or sets them; there is no multi-turn loop.
- A frontier error does not return an error. `Run` returns a result whose
  `Reward.Score` is nil and whose `Reward.Metadata["error"]` is
  `frontier_failure`. Check `Score != nil` before dereferencing.
- An advisor error is swallowed: the session continues with empty advice,
  domain `unknown`, confidence 0.
- `Reward.Score` is `*float64`; build it with `fit.Float64Ptr`.
- Set `Advice.Version` to `"1.0"` when you construct advice; the zero value is
  empty and fails the spec.
- `TraceWriter` is a type and a constructor and has no write method, and
  `Session.Tracer` is never used. Marshal `result.Trace` yourself
  to `<dir>/<session_id>/step-001.yaml`, the layout `fit trace` reads.
- `Session.Bus` is optional (a kit `bus.Bus`). When set, `Run` publishes
  `fit.trace.created` (`fit.TopicTraceCreated`). `TopicTraceBatch` and
  `TopicAdvisorUpdated` are declared and never published.
- `fit serve` and `fit eval` use built-in stand-ins (a stub advisor, a
  fixed scorer of 0.5, an adapter returning `eval output`). They prove wiring;
  they do not evaluate or serve a trained advisor.

## Versions

Written for 0.1.0-alpha.1. # x-release-please-version
Expects 0.1.0 or newer.

Installed: `go list -m hop.top/fit`; `scripts/detect-port.sh` shows what
go.mod pins. Older than expected: tell the user, upgrade
(`go get hop.top/fit@latest`). Newer than written for: this copy may be stale;
update it, then re-read it. Update by install channel, then restart the
harness: Claude Code plugin `claude plugin marketplace update hop-top`, then
`claude plugin update hop-top-fit-go@hop-top` (marketplace repository
`hop-top/skillset`); gym, `npx skills` or by hand: take
`skills/hop-top-fit-go` again from `hop-top/fit` at `main`.

## Open when

| File | Open when |
|------|-----------|
| `references/session-and-types.md` | writing an Advisor, Adapter or RewardScorer, reading a Trace, or wiring the bus |
| `references/cli.md` | running `fit serve`, `eval` or `trace`, setting config or the bus |
| `references/other-ports.md` | the task needs training, a real LLM adapter, multi-turn or another language |
| `scripts/detect-port.sh` | the project's language or fit dependency is unknown |
| `assets/snippets/quickstart/main.go` | you need a working session to copy |
| `assets/snippets/quickstart/quickstart.expected` | you compare your output with the snippet's |
