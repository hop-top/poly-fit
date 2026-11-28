---
name: hop-top-fit
description: Pick which fit port to build with (Go, Python, TypeScript, Rust or PHP, or the advisor HTTP contract for any other language). Use when choosing a language for advisor-steered LLM calls, when adding fit to an existing project, when asked which port can train an advisor, run multi-turn sessions or call a real LLM provider, or when a port lacks something the task needs. Not for writing code with one port; load that port's skill for that.
license: MIT
metadata:
  version: "0.1.0-alpha.1" # x-release-please-version
  min_version: "0.1.0"
---

# hop-top-fit

fit trains small advisor models that steer a black-box frontier LLM without
fine-tuning it. A session asks an advisor for per-request advice, sends the
prompt plus that advice to the frontier model, scores the output, and records
a trace. Five language ports share one set of specs; they do not cover the
same ground. This skill picks the port. The port's own skill teaches the code.

## Pick a port

Apply in order; stop at the first rule that fits.

1. Existing project: run `scripts/detect-port.sh [dir]`. Stay in the
   project's language when [the matrix](references/capability-matrix.md)
   shows every capability the task needs as `done` there.
2. The task trains or exports an advisor model: Python, skill
   `hop-top-fit-py`. No other port has a training pipeline.
3. The task needs a real frontier call out of the box: Python or Rust.
   TypeScript adapters are stubs; Go and PHP ship interfaces only, so the
   caller writes the adapter.
4. The task needs multi-turn sessions: TypeScript or Rust.
5. The task needs the `fit` command (`serve`, `eval`, `trace`) or trace
   events on a bus: Go.
6. A language with no port, or a port missing a piece: implement the advisor
   HTTP contract. An advisor is one endpoint, `POST /advise`, returning
   advice-format-v1 JSON. Read the
   [advice format](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/advice-format-v1.md)
   and the
   [session protocol](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/session-protocol.md).

`detect-port.sh` prints one line per manifest: `port=` (go, ts, py, rs,
php), `manifest=`, `fit=` (the version, `unpinned`, or `absent`), `skill=`,
`url=`. No lines: no port detected; ask the user which language. Several
lines: a polyglot project; pick the port of the component being built.

## Verify before committing

1. Find the task's capabilities in the matrix by name.
2. Read the chosen port's cell:
   - `done`: safe.
   - `partial`: the Evidence names the gap; stay only if the task avoids it.
   - `stub`: the symbol exists and returns a fixed string; it calls nothing.
   - `none`: absent. Write it, or pick another port.
3. The matrix is a snapshot at this skill's version. The source and the
   [specs](https://github.com/hop-top/poly-fit/tree/next/spec) are current.

## Ports

| Port | Skill | Package | Install | Needs |
|---|---|---|---|---|
| Go | [`hop-top-fit-go`](https://github.com/hop-top/fit/blob/main/skills/hop-top-fit-go/SKILL.md) | `hop.top/fit` | `go get hop.top/fit` | Go 1.26+ |
| Python | [`hop-top-fit-py`](https://github.com/hop-top/fit-py/blob/main/skills/hop-top-fit-py/SKILL.md) | `hop-top-fit` | `pip install hop-top-fit` | Python 3.11+ |
| TypeScript | [`hop-top-fit-ts`](https://github.com/hop-top/fit-ts/blob/main/skills/hop-top-fit-ts/SKILL.md) | `@hop-top/fit` | `pnpm add @hop-top/fit` | Node 18+ |
| Rust | [`hop-top-fit-rs`](https://github.com/hop-top/fit-rs/blob/main/skills/hop-top-fit-rs/SKILL.md) | `hop-top-fit` | `cargo add hop-top-fit` | edition 2021 |
| PHP | [`hop-top-fit-php`](https://github.com/hop-top/fit-php/blob/main/skills/hop-top-fit-php/SKILL.md) | `hop-top/fit` | `composer require hop-top/fit` | PHP 8.3+ |

## Hand over

Once a port is chosen, load its skill by name when the harness lists it.
Otherwise read its `SKILL.md` at the URL in the table; if the user wants it
installed, follow [install](references/install.md).

## Versions

Written for 0.1.0-alpha.1. # x-release-please-version
Expects 0.1.0 or newer.

Port skills carry their own Versions block; update them the same way. Newer
than written for: this copy may be stale; update it, then re-read it. Update by
install channel, then restart the harness: Claude Code plugin
`claude plugin marketplace update hop-top`, then
`claude plugin update hop-top-fit@hop-top` (marketplace repository
`hop-top/skillset`); gym, `npx skills` or by hand: take `skills/hop-top-fit`
again from `hop-top/fit` at `main`.

## Open when

| File | Open when |
|------|-----------|
| `references/capability-matrix.md` | a specific capability must be checked for a port, or a cell needs its Evidence |
| `references/install.md` | the port skill is not installed and the user wants it |
| `scripts/detect-port.sh` | the project's language or fit dependency is unknown |
