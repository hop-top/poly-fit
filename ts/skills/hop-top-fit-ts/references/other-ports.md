# Other ports

A snapshot at this skill's version. To choose between ports, use the
[`hop-top-fit` router](https://github.com/hop-top/fit/blob/main/skills/hop-top-fit/SKILL.md);
its [capability matrix](https://github.com/hop-top/fit/blob/main/skills/hop-top-fit/references/capability-matrix.md)
has the per-capability detail.

| Port | Skill | Package | Install |
|---|---|---|---|
| Go | [`hop-top-fit-go`](https://github.com/hop-top/fit/blob/main/skills/hop-top-fit-go/SKILL.md) | `hop.top/fit` | `go get hop.top/fit` |
| Python | [`hop-top-fit-py`](https://github.com/hop-top/fit-py/blob/main/skills/hop-top-fit-py/SKILL.md) | `hop-top-fit` | `pip install hop-top-fit` |
| TypeScript | [`hop-top-fit-ts`](https://github.com/hop-top/fit-ts/blob/main/skills/hop-top-fit-ts/SKILL.md) | `@hop-top/fit` | `pnpm add @hop-top/fit` |
| Rust | [`hop-top-fit-rs`](https://github.com/hop-top/fit-rs/blob/main/skills/hop-top-fit-rs/SKILL.md) | `hop-top-fit` | `cargo add hop-top-fit` |
| PHP | [`hop-top-fit-php`](https://github.com/hop-top/fit-php/blob/main/skills/hop-top-fit-php/SKILL.md) | `hop-top/fit` | `composer require hop-top/fit` |

## What TypeScript lacks

- Training pipeline: Python only.
- Working Anthropic, OpenAI and Ollama adapters: Python and Rust. TypeScript
  ships stubs.
- The `fit` command and a session that publishes on a bus: Go.
- An exact-match scorer: Rust and PHP.
- A session that writes its own traces: Rust.

## What only TypeScript and Rust have

A session state machine with a multi-turn mode.
