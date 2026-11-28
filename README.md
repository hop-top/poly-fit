# fit

Train small advisor models to steer black-box LLMs without fine-tuning.
One spec, ports for Go, Python, TypeScript, Rust and PHP.

[![CI](https://github.com/hop-top/poly-fit/actions/workflows/ci.yml/badge.svg)](https://github.com/hop-top/poly-fit/actions/workflows/ci.yml)
[![Nightly](https://github.com/hop-top/poly-fit/actions/workflows/nightly.yml/badge.svg)](https://github.com/hop-top/poly-fit/actions/workflows/nightly.yml)
[![Go Reference](https://pkg.go.dev/badge/hop.top/fit.svg)](https://pkg.go.dev/hop.top/fit)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> [!WARNING]
> 🚧 Do Not Use — History Will Be Rewritten 🚧
>
> Pre-release (`0.1.0-alpha`, spec `1.0.0-alpha`). APIs, wire formats and
> package names may change without notice. The ports do not cover the same
> ground; see [what each port ships](#features).

**Use:** [SKILL.md](SKILL.md) · **Modify:** [DEVELOPING.md](DEVELOPING.md) ·
**Contribute:** [CONTRIBUTING.md](CONTRIBUTING.md)

An advisor is a small model that writes per-request steering advice. A
session sends the prompt plus that advice to a frontier model, scores the
output, and records a trace. Traces train the next advisor. The frontier
model is never modified.

```
prompt → Advisor → advice → Frontier LLM → output → RewardScorer → Trace
                                                                     ↓
           trained advisor ← GRPO training ← dataset ← trace ingest ←┘
```

Based on *How to Train Your Advisor: Steering Black-Box LLMs with Advisor
Models* ([arXiv:2510.02453](https://arxiv.org/abs/2510.02453)).

## What this is, and is not

**This is:**

- A language-neutral spec ([spec/v1.0](spec/v1.0/)) for advice, rewards,
  traces and the session lifecycle, with shared conformance fixtures every
  port loads.
- Five library ports implementing the session pipeline (advise → frontier
  call → score → trace).
- A Python training pipeline: trace ingest, dataset build, GRPO training,
  model export.
- A Go `fit` command for inspecting traces, plus scaffolding for an advisor
  server and evaluation runs.

**This is not:**

- A fine-tuning tool for the frontier model; it only adds advice to the
  request.
- A hosted service or a ready-to-run advisor server. `fit serve` answers
  with a stub advisor, and nothing yet serves a trained model's own output
  over `POST /advise`.
- Feature-equal across languages. Training is Python-only; real provider
  adapters ship in Python and Rust only.
- A set of built-in reward judges. `DimensionScorer` always returns 0.5;
  bring your own `RewardScorer`.

## Install

No tagged release yet. Python, TypeScript, Rust and PHP are not on their
registries until the first release; build those from source (see
[Development](#development)). Go resolves today from the
[hop-top/fit](https://github.com/hop-top/fit) mirror.

| Language | Package | Install |
|---|---|---|
| Go (library) | `hop.top/fit` | `go get hop.top/fit` |
| Go (`fit` command) | `hop.top/fit/cmd/fit` | `go install hop.top/fit/cmd/fit@latest` |
| Python | `hop-top-fit` | `pip install hop-top-fit` |
| TypeScript | `@hop-top/fit` | `npm install @hop-top/fit` |
| Rust | `hop-top-fit` | `cargo add hop-top-fit` |
| PHP | `hop-top/fit` | `composer require hop-top/fit` |

Python extras:

```bash
pip install 'hop-top-fit[adapters]'   # Anthropic + OpenAI SDKs
pip install torch transformers        # training, simplified GRPO loop
pip install trl                       # training, TRL-backed GRPO
pip install safetensors               # safetensors export
```

Container image (Go `fit` command), built nightly:

```bash
docker pull ghcr.io/hop-top/fit:nightly
```

Agent skills: one per port under `<port>/skills/` (for example
[go/skills/hop-top-fit-go](go/skills/hop-top-fit-go/SKILL.md)), plus a
router skill, [hop-top-fit](go/skills/hop-top-fit/SKILL.md), that picks a
port. Install steps:
[install.md](go/skills/hop-top-fit/references/install.md).

## Quick start

### One session (Python)

```python
from fit.adapters.base import Adapter
from fit.advisor import Advisor
from fit.reward import CompositeScorer
from fit.session import Session
from fit.types import Advice


class StaticAdvisor(Advisor):
    def generate_advice(self, context):
        return Advice(domain="tax", steering_text="Cite sources.", confidence=0.8)

    def model_id(self):
        return "static"


class EchoAdapter(Adapter):
    def call(self, prompt, advice):
        return f"echo: {prompt}", {"model": "echo"}


session = Session(StaticAdvisor(), EchoAdapter(), CompositeScorer.composite(["accuracy"]))
output, reward, trace = session.run("hello")
print(f"output={output} score={reward.score} domain={trace.advice.domain}")
# output=echo: hello score=0.5 domain=tax
```

Swap `EchoAdapter` for `fit.adapters.AnthropicAdapter`, `OpenAIAdapter` or
`OllamaAdapter`, and `StaticAdvisor` for
`fit.advisor.RemoteAdvisor.from_endpoint(url)` to call an advisor over
`POST /advise`. Per-port quick starts: [vs/](vs/).

### Train an advisor (Python)

Run from `py/`:

```bash
# pipeline only, no torch needed
python -m examples.train_advisor --traces ../spec/v1.0/fixtures --dry-run

# real training
python -m examples.train_advisor --traces ./traces \
  --base-model Qwen/Qwen2-0.5B --epochs 3 --output ./advisor-output
```

### Inspect traces (Go `fit` command)

```bash
fit trace list --dir ./traces
fit trace show <session-id> [step]
```

## Features

What each port ships today. Full matrix with evidence:
[capability-matrix.md](go/skills/hop-top-fit/references/capability-matrix.md).

| Capability | Go | Py | TS | Rust | PHP |
|---|---|---|---|---|---|
| Advice, Reward, Trace types (spec fixtures) | yes | yes | yes | yes | yes |
| One-shot session | yes | yes | yes | yes | yes |
| Multi-turn session | — | — | yes | yes | — |
| Remote advisor client (`POST /advise`) | — | yes | yes | yes | — |
| Composite + dimension scorers | — | yes | yes | yes | yes |
| Anthropic / OpenAI / Ollama adapters | — | yes | stub | yes | — |
| Trace YAML writer | — | yes | yes | yes | yes |
| Trace events on a bus | yes | partial | partial | — | — |
| `fit` command (`serve`, `eval`, `trace`) | partial | — | — | — | — |
| Trace ingest (JSONL, YAML, SQLite) | — | yes | — | — | — |
| GRPO training (TRL or simplified loop) | — | yes | — | — | — |
| Export (safetensors, ONNX; GGUF partial) | — | yes | — | — | — |

Gaps worth knowing:

- Go library ships interfaces (`Advisor`, `Adapter`, `RewardScorer`) and the
  session; no concrete advisor, adapter or scorer.
- `fit serve` and `fit eval` run on a stub advisor (and, for `eval`, a stub
  adapter and scorer). `fit trace list|show` reads real traces.
- TypeScript adapters return fixed strings and call nothing.
- Python `examples/serve_advisor.py` serves static advice from a JSON or
  YAML config; it is in the source tree, not the wheel.
- GGUF export does not convert a Hugging Face model; at most it copies an
  existing `.gguf` file from the model directory.

## Documentation

| For | Read |
|---|---|
| Users | [SKILL.md](SKILL.md), [developer guide](docs/developer-guide.md), per-port [migration guides](vs/) |
| Agents | [SKILL.md](SKILL.md), per-port skills in `<port>/skills/` |
| Implementers | [spec/v1.0](spec/v1.0/): [advice](spec/v1.0/advice-format-v1.md), [reward](spec/v1.0/reward-schema-v1.md), [trace](spec/v1.0/trace-format-v1.md), [session](spec/v1.0/session-protocol.md), [fixtures](spec/v1.0/fixtures/) |
| Background | [paper summary](docs/paper.md), [production mapping](docs/mapping.md) |
| Contributors | [DEVELOPING.md](DEVELOPING.md), [CONTRIBUTING.md](CONTRIBUTING.md), [RELEASING.md](RELEASING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) |

## Development

Polyglot monorepo; each port also publishes from a read-only mirror. File
issues and pull requests here.

| Dir | Contents | Mirror |
|---|---|---|
| `go/` | Go module + `fit` command | [hop-top/fit](https://github.com/hop-top/fit) |
| `py/` | Python package + training | `hop-top/fit-py` |
| `ts/` | TypeScript package | `hop-top/fit-ts` |
| `rs/` | Rust crate | `hop-top/fit-rs` |
| `php/` | PHP package | `hop-top/fit-php` |
| `spec/` | Language-neutral spec | `hop-top/spec-fit` |
| `vs/` | Per-port quick starts | — |
| `docs/` | Guide, paper summary | — |

```bash
make setup        # toolchains' deps + git hooks
make check        # lint + typecheck + test, all ports
make test:py      # one port: test:go, test:ts, test:rs, test:php
```

Dev container: `docker compose up -d && docker compose exec dev bash`, or
open in VS Code / Codespaces (`.devcontainer/`). Details:
[DEVELOPING.md](DEVELOPING.md).

## License

MIT. See [LICENSE](LICENSE).

## Citation

```bibtex
@misc{asawa2025trainadvisor,
  title={How to Train Your Advisor: Steering Black-Box
         LLMs with Advisor Models},
  author={Asawa, Parth and Zhu, Alan and Zaharia, Matei
          and Dimakis, Alexandros G.
          and Gonzalez, Joseph E.},
  year={2025},
  eprint={2510.02453},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  doi={10.48550/arXiv.2510.02453},
  url={https://arxiv.org/abs/2510.02453}
}
```
