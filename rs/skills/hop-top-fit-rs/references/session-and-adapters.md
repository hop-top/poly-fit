# Session, adapters, traces

Source: `rs/src/`. Wire formats:
[advice](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/advice-format-v1.md),
[reward](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/reward-schema-v1.md),
[trace](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/trace-format-v1.md),
[session protocol](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/session-protocol.md).

## Types

| Type | Shape |
|------|-------|
| `Advice` | `domain`, `steering_text`, `confidence: f64`, `constraints: Vec<String>`, `metadata`, `version` (defaults to `"1.0"`); `Advice::new(domain, text, confidence)`, `from_yaml`, `from_json`, `to_yaml`, `to_json` |
| `Reward` | `score: Option<f64>`, `breakdown: BTreeMap<String, f64>`, `metadata`; `Reward::new`, `Reward::null`, `from_json`, `to_json` |
| `Trace` | `id`, `session_id`, `timestamp`, `input`, `advice`, `frontier`, `reward`, `metadata`; YAML and JSON helpers |
| `SessionResult` | `output`, `reward`, `trace`, `state` |
| `FitError` | `Yaml`, `Json`, `Http`, `Io`, `Session`, `InvalidTransition { from, to }`, `Scoring` |

Context and metadata maps are `BTreeMap<String, serde_yaml::Value>`.

## Session

`Session::new(advisor, adapter, scorer)`; builder methods `with_config(SessionConfig
{ mode, max_steps, reward_threshold })` (defaults: `SessionMode::OneShot`, 10,
1.0) and `with_writer(TraceWriter)`. `state()` and `traces()` read progress.
`SessionState` is `Init`, `Advise`, `Frontier`, `Score`, `Trace`, `Done`; an
illegal move returns `FitError::InvalidTransition`.

`run(prompt, context)` resets state and traces, so one session serves many
runs. Per step: advisor gets `{prompt, context}`; adapter call (an `Err` aborts
the run); scorer; build the trace with `metadata.trace_version = "1.0"`;
write it as `step-NNN.yaml` when a writer is set. `run_multi_turn` returns
`Vec<SessionResult>`; `max_steps == 0` returns an empty vector.

## Adapters

| Type | Builder | Endpoint |
|------|---------|----------|
| `AnthropicAdapter::new(api_key)` | `.with_model(m)` (default `claude-sonnet-4-6`) | `POST https://api.anthropic.com/v1/messages` |
| `OpenAIAdapter::new(api_key)` | `.with_model(m)` (default `gpt-5`) | `POST https://api.openai.com/v1/chat/completions` |
| `OllamaAdapter::new()` | `.with_model(m)` (`llama3`), `.with_base_url(u)` | `POST <base>/api/generate` |

The system prompt is `[Advisor Guidance]`, the steering text, then
`Constraints:` joined by `; `. Metadata carries `model`, `provider`, `output`
and, when the provider returns it, `usage`. Non-2xx responses become
`FitError::Http`.

## Scorers

`CompositeScorer::new(Vec<Box<dyn RewardScorer>>, weights)` (empty weights mean
equal; a length mismatch is `FitError::Scoring`), `CompositeScorer::from_dimensions(&[..])`,
`DimensionScorer::new(name)` (fixed 0.5), `ExactMatchScorer::new(expected)`
(1.0 or 0.0; breakdown keys `accuracy`, `relevance`, `safety`, `efficiency`). A
null child score makes the composite null.

## Traces

`TraceWriter::new(dir)`: `write(&trace, step)`, `read(session_id, step)`,
`list_sessions()` (sorted; empty when the directory is missing). Layout
`<dir>/<session_id>/step-001.yaml`.

## Test

`cd rs && cargo test`. The snippet test is `tests/skill_snippets.rs`, which
includes the snippet as a module.
