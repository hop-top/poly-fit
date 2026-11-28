---
name: poly-fit
description: Steer a black-box frontier LLM with a small trained advisor, using fit (Go, Python, TypeScript, Rust, PHP ports and one shared spec). Use when a task mentions fit, advisor steering, advice, reward scoring or session traces, when choosing between the fit ports, when reading or implementing the wire formats, or when a port skill is not loaded yet. Not for changing this repo; read DEVELOPING.md.
license: MIT
---

# poly-fit

An advisor model gives per-request advice. A session sends the prompt plus
that advice to the frontier model, scores the output, and records a trace.
The frontier model is never modified. Five ports implement one spec; they do
not cover the same ground, so check a port before committing to it.

## Shared concepts

Same names in every port (casing follows the language).

| Concept | Role |
|---|---|
| Advisor | `context` in, advice out; local model or `POST /advise` endpoint |
| Advice | Structured steering for one request ([advice format](spec/v1.0/advice-format-v1.md)) |
| Adapter | Sends prompt + advice to a frontier provider; the caller implements it for any model |
| RewardScorer | Scores the output against the context ([reward schema](spec/v1.0/reward-schema-v1.md)) |
| Session | Runs advise, frontier call, score; yields output, reward, trace ([protocol](spec/v1.0/session-protocol.md)) |
| Trace | Recorded session, xrr-compatible ([trace format](spec/v1.0/trace-format-v1.md)) |

Every port loads the shared [fixtures](spec/v1.0/fixtures); the spec is the
contract, a port's source is the truth about what it ships.

## Where to go

| Task | Open |
|---|---|
| Pick a language, or a port lacks something | [router skill](go/skills/hop-top-fit/SKILL.md) and its [capability matrix](go/skills/hop-top-fit/references/capability-matrix.md) |
| Write Go; run `fit serve`, `fit eval`, `fit trace` | [hop-top-fit-go](go/skills/hop-top-fit-go/SKILL.md) |
| Write Python; train or export an advisor | [hop-top-fit-py](py/skills/hop-top-fit-py/SKILL.md) |
| Write TypeScript | [hop-top-fit-ts](ts/skills/hop-top-fit-ts/SKILL.md) |
| Write Rust | [hop-top-fit-rs](rs/skills/hop-top-fit-rs/SKILL.md) |
| Write PHP | [hop-top-fit-php](php/skills/hop-top-fit-php/SKILL.md) |
| Other language: serve an advisor | implement `POST /advise` returning [advice-format-v1](spec/v1.0/advice-format-v1.md) JSON |
| Validate an implementation | run it against `spec/v1.0/fixtures` |
| Architecture and the training pipeline | [README](README.md), [developer guide](docs/developer-guide.md) |
| Modify this repo | [DEVELOPING.md](DEVELOPING.md) |

## Port coverage

Ports differ on training, multi-turn sessions, real provider adapters and the
`fit` command. The [capability matrix](go/skills/hop-top-fit/references/capability-matrix.md)
holds the per-capability status; read it before choosing.
