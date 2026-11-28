---
name: hop-top-fit-rs
description: Build with fit's Rust port (crate hop-top-fit, library hop_top_fit) to steer a frontier LLM with an advisor, run one-shot or multi-turn sessions with real Anthropic, OpenAI or Ollama calls, and write traces. Use when Rust code depends on hop-top-fit, when implementing the Advisor, Adapter or RewardScorer traits, or when checking this port covers a capability. Not for training an advisor or choosing a language; use the hop-top-fit router.
license: MIT
compatibility: Rust edition 2021 with tokio; cargo add hop-top-fit
metadata:
  version: "0.1.0-alpha.1" # x-release-please-version
  min_version: "0.1.0"
---

# hop-top-fit-rs

Rust port of fit: a generic `Session` over three traits (advisor, adapter,
scorer) with one-shot and multi-turn runs, a state machine, optional automatic
trace writing, a remote advisor client, and working HTTP adapters for
Anthropic, OpenAI and Ollama. Crate `hop-top-fit`; library `hop_top_fit`.

## Use another port when

- The task trains an advisor: Python, see [other ports](references/other-ports.md).
- The task needs the `fit` command or trace events on a bus: Go.
- The project is not Rust, or the language is still open: load the
  [router skill](https://github.com/hop-top/fit/blob/main/skills/hop-top-fit/SKILL.md).

## Install

`cargo add hop-top-fit`. The public API uses `serde_yaml::Value`, `async_trait`
and async functions, so a project that implements the traits also needs
`serde_yaml = "0.9"`, `async-trait = "0.1"` and a runtime such as `tokio`.

## Default path

[quickstart](assets/snippets/quickstart/quickstart.rs) runs one session with a
`StubAdvisor`, an echo `Adapter` and a composite scorer. Shape:

- `Advisor` (async trait): `generate_advice(context) -> Result<Advice, FitError>`,
  `model_id() -> String`. `RemoteAdvisor::from_endpoint(url)` posts to
  `<url>/advise`; `StubAdvisor::new(model)` returns generic advice.
- `Adapter` (async trait): `call(&self, prompt, &Advice) -> Result<(String,
  BTreeMap<String, serde_yaml::Value>), FitError>`.
- `RewardScorer` (sync trait): `score(&self, output, &context) -> Result<Reward, FitError>`.
- `Session::new(advisor, adapter, scorer)` then `.with_config(..)`,
  `.with_writer(TraceWriter::new(dir))`; `run(prompt, context).await` or
  `run_multi_turn(prompt, context).await`.

Types and behaviour: [session and adapters](references/session-and-adapters.md).

## Traps

- `Session` takes its parts by value and is generic: `Session<A, S, R>`.
  `run` needs `&mut self`.
- `run` is always one-shot, whatever `SessionConfig.mode` says;
  `run_multi_turn` is the multi-turn entry point. It repeats the same prompt and
  puts the 0-based turn number in `context["step"]`. It stops at the first
  score at or above `reward_threshold`, or at `max_steps`.
- Unlike the other ports, a failed frontier call is an `Err`: `run` returns
  `Err(FitError::Http(..))` and records no trace. Advisor and scorer errors are
  swallowed (empty `unknown` advice; a null-scored reward).
- `Reward.score` is `Option<f64>`; `Reward::null(breakdown)` is the failure
  value.
- `AnthropicAdapter::new(api_key)` and `OpenAIAdapter::new(api_key)` take the key
  as an argument and read no environment variable.
- `Ollama` calls `/api/generate` on `http://localhost:11434`; change it with
  `with_base_url`.
- `RemoteAdvisor::new` panics if the HTTP client cannot be built (no TLS
  backend). `timeout_ms` bounds the whole request.
- `BTreeMap` is used throughout, so serialised traces have a stable key order.
- `DimensionScorer` and `CompositeScorer::from_dimensions` score a fixed 0.5:
  placeholders. `ExactMatchScorer::new(expected)` compares trimmed strings.

## Versions

Written for 0.1.0-alpha.1. # x-release-please-version
Expects 0.1.0 or newer.

Installed: `cargo tree -i hop-top-fit` or the `Cargo.lock` entry;
`scripts/detect-port.sh` shows what Cargo.toml pins. Older than expected: tell
the user, upgrade (`cargo update -p hop-top-fit`, or raise the version in
Cargo.toml). Newer than written for: this copy may be stale; update it, then
re-read it. Update by install channel, then restart the harness: Claude Code
plugin `claude plugin marketplace update hop-top`, then
`claude plugin update hop-top-fit-rs@hop-top` (marketplace repository
`hop-top/skillset`); gym, `npx skills` or by hand: take
`skills/hop-top-fit-rs` again from `hop-top/fit-rs` at `main`.

## Open when

| File | Open when |
|------|-----------|
| `references/session-and-adapters.md` | writing an advisor, adapter or scorer, configuring multi-turn, picking a provider adapter, reading or writing traces |
| `references/other-ports.md` | the task needs training, the `fit` command or another language |
| `scripts/detect-port.sh` | the project's language or fit dependency is unknown |
| `assets/snippets/quickstart/quickstart.rs` | you need a working session to copy |
| `assets/snippets/quickstart/quickstart.expected` | you compare your output with the snippet's |
