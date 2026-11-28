---
name: hop-top-fit-ts
description: Build with fit's TypeScript port (npm @hop-top/fit) to steer a frontier LLM with an advisor, run one-shot or multi-turn sessions, and record traces. Use when code imports @hop-top/fit, when adding fit to a Node project, when implementing an Advisor, Adapter or RewardScorer in TypeScript, or when checking this port covers a capability. Not for training an advisor or choosing a language; use the hop-top-fit router.
license: MIT
compatibility: Node 18 or newer, ESM; pnpm add @hop-top/fit
metadata:
  version: "0.1.0-alpha.1" # x-release-please-version
  min_version: "0.1.0"
---

# hop-top-fit-ts

TypeScript port of fit: the session loop (advisor, frontier call, scorer,
trace) with a state machine and a multi-turn mode, a remote advisor client,
YAML trace read and write, and an in-process event bus. The provider adapters
are stubs. Package `@hop-top/fit`, ESM only.

## Use another port when

- The task trains an advisor, or needs a working Anthropic, OpenAI or Ollama
  adapter: Python or Rust, see [other ports](references/other-ports.md).
- The project is not TypeScript, or the language is still open: load the
  [router skill](https://github.com/hop-top/fit/blob/main/skills/hop-top-fit/SKILL.md).

## Install

`pnpm add @hop-top/fit` (or npm, yarn). One runtime dependency, `js-yaml`.
Entry points: `@hop-top/fit` exports everything; `@hop-top/fit/adapters`
exports the three adapters alone.

## Default path

[quickstart](assets/snippets/quickstart/quickstart.ts) runs one session with an
inline advisor, an echo adapter and a composite scorer. Shape:

- `Advisor`: `generateAdvice(context): Promise<Advice>`, `modelId(): string`.
  `RemoteAdvisor.fromEndpoint(url)` posts to `<url>/advise`.
- `Adapter`: `call(prompt, advice): Promise<{ output, meta }>`. An object, not
  a tuple.
- `RewardScorer`: `score(output, context): Promise<Reward>`.
- `new Session(advisor, adapter, scorer, config?).run(prompt, context?)`.
- `new TraceWriter(dir).write(trace, step?)` saves a trace.

Details: [session and traces](references/session-and-traces.md).

## Traps

- The adapters (`AnthropicAdapter`, `OpenAIAdapter`, `OllamaAdapter`) are
  stubs. They call no API and return `(anthropic stub)`, `(openai stub)` or
  `(ollama stub)`. Implement `Adapter` yourself for a real model.
- `run` returns `SessionResult | SessionResult[]`: one result in `one-shot`
  mode (the default), an array in `multi-turn`. Narrow it or cast.
- Multi-turn repeats the same prompt and context each step; there is no
  observation feedback. It stops at the first score at or above
  `rewardThreshold`, or at `maxSteps`. `maxSteps: 0` returns `[]`.
- Wire types use snake_case (`steering_text`, `session_id`), not camelCase.
- A frontier throw is caught: `output` is `""` and `reward.score` is `null`
  with `metadata.error` `frontier_failure`. A `null` score never meets the
  threshold. An advisor throw becomes empty `unknown` advice.
- `CompositeScorer.composite(names)` builds scorers that always return 0.5.
  A placeholder; implement `RewardScorer` for real scoring.
- `Session` neither writes traces nor publishes on the bus. It keeps them in
  memory (`getTraces()`, reset by each `run`); persist with `TraceWriter` and
  publish with your own `createBus()` if you need either.
- ESM only: `require("@hop-top/fit")` fails; use `import`.

## Versions

Written for 0.1.0-alpha.1. # x-release-please-version
Expects 0.1.0 or newer.

Installed: `npm ls @hop-top/fit` or `pnpm ls @hop-top/fit`;
`scripts/detect-port.sh` shows what package.json pins. Older than expected:
tell the user, upgrade (`pnpm up @hop-top/fit --latest`). Newer than written
for: this copy may be stale; update it, then re-read it. Update by install
channel, then restart the harness: Claude Code plugin
`claude plugin marketplace update hop-top`, then
`claude plugin update hop-top-fit-ts@hop-top` (marketplace repository
`hop-top/skillset`); gym, `npx skills` or by hand: take
`skills/hop-top-fit-ts` again from `hop-top/fit-ts` at `main`.

## Open when

| File | Open when |
|------|-----------|
| `references/session-and-traces.md` | writing an advisor, adapter or scorer, configuring multi-turn, reading or writing traces, using the bus |
| `references/other-ports.md` | the task needs training, a real provider adapter, the `fit` command or another language |
| `scripts/detect-port.sh` | the project's language or fit dependency is unknown |
| `assets/snippets/quickstart/quickstart.ts` | you need a working session to copy |
| `assets/snippets/quickstart/quickstart.expected` | you compare your output with the snippet's |
