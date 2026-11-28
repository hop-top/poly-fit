# Capability matrix

Hand-written from each port's source at this skill's version. The specs under
[spec/](https://github.com/hop-top/poly-fit/tree/next/spec) are the contract;
a port's source is the truth about what it ships.

| Status | Meaning |
|---|---|
| done | In the port's source and exercised by its tests; core types round-trip the shared fixtures in `spec/v1.0/fixtures` |
| partial | A subset ships; Evidence names the gap |
| stub | The symbol exists and returns a fixed string; it calls nothing |
| none | Nothing in the port's source |

## Core pipeline

| Capability | Go | Py | TS | Rust | PHP | Evidence |
|---|---|---|---|---|---|---|
| Advice, Reward, Trace types | done | done | done | done | done | all five run the shared conformance fixtures |
| One-shot session | done | done | done | done | done | `Session.Run` (Go), `Session.run` (Py, TS, Rust, PHP) |
| Multi-turn session | none | none | done | done | none | TS `mode: "multi-turn"`; Rust `run_multi_turn`. Go `SessionConfig`, Py `SessionConfig` and PHP `SessionMode` are declared and never read by `run` |
| Session state machine | partial | none | done | done | none | TS `getState()`, Rust `state()`. Go and PHP declare `SessionState` and never set it |
| Advisor interface | done | done | done | done | done | Go `Advisor`, Py `Advisor` ABC, TS `Advisor`, Rust `Advisor` trait, PHP `AdvisorInterface` |
| Remote advisor client (`POST /advise`) | none | done | done | done | none | Py, TS `RemoteAdvisor` (5000 ms default timeout); Rust `RemoteAdvisor::new(url, timeout_ms)`; Go and PHP write their own |
| Stub advisor for tests | none | none | none | done | none | Rust `StubAdvisor::new(model)` returns generic advice |
| Reward scorer interface | done | done | done | done | done | Go `RewardScorer`, Py ABC, TS interface, Rust trait, PHP `RewardScorerInterface` |
| Composite and dimension scorers | none | done | done | done | done | `DimensionScorer` always scores 0.5: a placeholder, not a judge |
| Exact-match scorer | none | none | none | done | done | Rust `ExactMatchScorer`, PHP `ExactMatchScorer` |

## Frontier adapters

| Capability | Go | Py | TS | Rust | PHP | Evidence |
|---|---|---|---|---|---|---|
| Adapter interface | done | done | done | done | done | the caller implements it to reach any model |
| Anthropic | none | done | stub | done | none | Py needs the `adapters` extra or an injected client; Rust POSTs `/v1/messages` |
| OpenAI | none | done | stub | done | none | Py needs the `adapters` extra or an injected client |
| Ollama | none | done | stub | done | none | Py and Rust default `http://localhost:11434`, local model `llama3` |

## Traces, events, serving

| Capability | Go | Py | TS | Rust | PHP | Evidence |
|---|---|---|---|---|---|---|
| Trace YAML writer (`step-NNN.yaml`) | none | done | done | done | done | Go `TraceWriter` is a type and constructor with no write method |
| Trace reader and session list | partial | done | done | done | none | Go reads through `fit trace list` and `fit trace show`, not a library call |
| Session writes traces itself | none | none | none | done | none | Rust `Session::with_writer`; elsewhere call the writer on the returned trace |
| Trace event on a bus | done | partial | partial | none | none | Go `Session.Bus` publishes `fit.trace.created`; Py and TS ship a `Bus` that `Session` never publishes to |
| `fit` command | done | none | none | none | none | Go `cmd/fit`: `serve`, `eval`, `trace`, `alias` |
| Advisor HTTP server | partial | partial | none | none | none | Go `fit serve` answers with a stub advisor; Py `examples.serve_advisor` is in the source tree only, not the wheel |

## Training

| Capability | Go | Py | TS | Rust | PHP | Evidence |
|---|---|---|---|---|---|---|
| Trace ingest (JSONL, YAML, SQLite) | none | done | none | none | none | `fit.training.TraceIngester` |
| Dataset build and split | none | done | none | none | none | `DatasetBuilder`, `FitDataset` |
| GRPO training | none | done | none | none | none | `GRPOTrainer`; falls back to a simplified loop when trl is absent |
| Training reward functions | none | done | none | none | none | `fit.training.reward_fn` |
| Model export | none | done | none | none | none | safetensors, GGUF, ONNX through `ModelExporter` |

## Failure semantics

A failed frontier call is not uniform. Go, Py, TS and PHP return a normal
result whose trace carries `reward.score` null and `metadata.error`
`frontier_failure`. Rust `run` returns `Err(FitError)` instead. A failed
advisor falls back to empty advice (domain `unknown`) in every port.
