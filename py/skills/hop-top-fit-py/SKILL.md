---
name: hop-top-fit-py
description: Build with fit's Python port (distribution hop-top-fit, import fit) to steer a frontier LLM with an advisor, record traces, and train an advisor with GRPO. Use when Python code imports fit, when the user wants to ingest traces, build a dataset, train or export an advisor model, when wiring the Anthropic, OpenAI or Ollama adapters, or when checking this port covers a capability. Not for choosing a language; use the hop-top-fit router.
license: MIT
compatibility: Python 3.11 or newer; pip install hop-top-fit
metadata:
  version: "0.1.0-alpha.1" # x-release-please-version
  min_version: "0.1.0"
---

# hop-top-fit-py

The most complete fit port: the session loop (advisor, frontier call, scorer,
trace), real Anthropic, OpenAI and Ollama adapters, trace read and write, an
in-process event bus, and the only training pipeline (`fit.training`).
Distribution `hop-top-fit`; the import package is `fit`.

## Use another port when

- The project is not Python, or the language is still open: load the
  [router skill](https://github.com/hop-top/fit/blob/main/skills/hop-top-fit/SKILL.md).
- The task needs multi-turn sessions or the `fit` command: TypeScript or Rust
  for multi-turn, Go for the command; see [other ports](references/other-ports.md).

## Install

`pip install hop-top-fit`; base dependencies are `httpx` and `pyyaml`. Extras:

| Extra | Install when |
|-------|--------------|
| `adapters` | you use `AnthropicAdapter` or `OpenAIAdapter` (pulls `anthropic`, `openai`) |
| `dev` | you run the port's own tests (pytest, ruff, mypy) |

Training needs packages that are not extras: `torch` and `transformers` for the
simplified GRPO loop, `trl` for the TRL path, `safetensors` to export.
`OllamaAdapter` needs only `httpx`.

## Default path

[quickstart](assets/snippets/quickstart/quickstart.py) runs one session with a
static advisor, an echo adapter and a composite scorer. Shape:

- `Advisor` (ABC in `fit.advisor`): `generate_advice(context) -> Advice`,
  `model_id() -> str`. `RemoteAdvisor.from_endpoint(url)` posts to `<url>/advise`.
- `Adapter` (ABC in `fit.adapters.base`): `call(prompt, advice) -> (output, meta)`.
- `RewardScorer` (ABC in `fit.reward`): `score(output, context) -> Reward`.
- `Session(advisor, adapter, scorer).run(prompt, context=None)` returns
  `(output, reward, trace)`; `TraceWriter(dir).write(trace, step=1)` saves it.

Types, adapters, traces and the bus: [session and adapters](references/session-and-adapters.md).
Train from traces: [training](references/training.md).

## Traps

- `Session.run` is one-shot. `SessionConfig` is accepted and never read; there
  is no multi-turn loop, no state machine, and the session does not publish on
  the bus or write traces. Call `TraceWriter.write` yourself.
- A frontier exception does not propagate: you get `output == ""` and a reward
  with `score is None` and `metadata["error"] == "frontier_failure"`. Check
  `reward.score is not None`. An advisor exception is swallowed into empty
  `unknown` advice.
- `CompositeScorer.composite(names)` builds `DimensionScorer`s that always
  return 0.5. It is a placeholder; write a `RewardScorer` for real scoring.
- Importing `fit.adapters` imports httpx; `AnthropicAdapter()` raises
  `ImportError` unless `anthropic` is installed or you pass `client=`.
  Missing keys raise `FitError` (code `FIT_ADAPTER_AUTH`); keys come from
  `api_key=` or `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`.
- `Advice` is a frozen dataclass; build a new one rather than mutating.
- `examples/` ships in the source tree only, not in the wheel. Run
  `python -m examples.train_advisor` from a checkout of `py/`.
- `examples.serve_advisor` serves static advice read from `advisor.json`,
  `config.json`, `config.yaml` or `advisor.yaml`; it does not load trained
  weights.

## Versions

Written for 0.1.0-alpha.1. # x-release-please-version
Expects 0.1.0 or newer.

Installed: `pip show hop-top-fit` or `uv pip show hop-top-fit`; uv prints the
PEP 440 spelling (a, b, rc for -alpha., -beta., -rc.).
`scripts/detect-port.sh` shows what the manifest pins. Older than expected: tell
the user, upgrade (`pip install -U --pre hop-top-fit`). Newer than written for:
this copy may be stale; update it, then re-read it. Update by install channel,
then restart the harness: Claude Code plugin
`claude plugin marketplace update hop-top`, then
`claude plugin update hop-top-fit-py@hop-top` (marketplace repository
`hop-top/skillset`); gym, `npx skills` or by hand: take
`skills/hop-top-fit-py` again from `hop-top/fit-py` at `main`.

## Open when

| File | Open when |
|------|-----------|
| `references/session-and-adapters.md` | writing an advisor, adapter or scorer, wiring a provider, reading or writing traces, using the bus |
| `references/training.md` | ingesting traces, building a dataset, training, exporting, or serving the example advisor |
| `references/other-ports.md` | the task needs multi-turn, the `fit` command or another language |
| `scripts/detect-port.sh` | the project's language or fit dependency is unknown |
| `assets/snippets/quickstart/quickstart.py` | you need a working session to copy |
| `assets/snippets/quickstart/quickstart.expected` | you compare your output with the snippet's |
