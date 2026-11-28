---
name: hop-top-fit-php
description: Build with fit's PHP port (Composer package hop-top/fit, namespace HopTop\Fit) to run a one-shot advisor-steered LLM session, score the output and write a trace. Use when PHP code requires hop-top/fit, when implementing AdvisorInterface, AdapterInterface or RewardScorerInterface, or when asked whether the PHP port can do something. The port ships interfaces, scorers and a trace writer only; it says what is missing and when to switch ports.
license: MIT
compatibility: PHP 8.3 or newer; composer require hop-top/fit
metadata:
  version: "0.1.0-alpha.1" # x-release-please-version
  min_version: "0.1.0"
---

# hop-top-fit-php

The thinnest fit port. It has the session loop (one-shot only), the three
interfaces, composite, dimension and exact-match scorers, and a YAML trace
writer. It ships no advisor, no provider adapter, no trace reader and no bus:
you bring those. Everything lives under `HopTop\Fit`, autoloaded by Composer.

## Switch when

| The task needs | Do this |
|----------------|---------|
| training an advisor | Python |
| a ready Anthropic, OpenAI or Ollama call | Python or Rust, or implement `AdapterInterface` |
| a client for an advisor's `POST /advise` | implement `AdvisorInterface` with your HTTP client, or use another port |
| multi-turn sessions | TypeScript or Rust |
| reading traces back | Python, TypeScript or Rust |
| the `fit` command or a bus | Go |

Details: [other ports](references/other-ports.md). To choose a language, load
the [router skill](https://github.com/hop-top/fit/blob/main/skills/hop-top-fit/SKILL.md).

## Install and first program

`composer require hop-top/fit`; needs PHP 8.3 and `symfony/yaml`, which Composer
pulls in.

[quickstart.php](assets/snippets/quickstart/quickstart.php) implements the
advisor and adapter as anonymous classes and runs one session. Expected output
is in [quickstart.expected](assets/snippets/quickstart/quickstart.expected).
Run it from a project that has fit installed:
`php -d auto_prepend_file=vendor/autoload.php <path to quickstart.php>`.

Shape: `new Session($advisor, $adapter, $scorer)`; `[$output, $reward, $trace] =
$session->run($prompt, $context)`; `(new TraceWriter($dir))->write($trace)`.
Interfaces and types: [session and traces](references/session-and-traces.md).

## Traps

- `AdapterInterface::call` returns a two-element array `[string $output,
  array $meta]`, not an object.
- `Session::run` is one-shot. The `SessionMode` and `SessionState` enums exist
  and nothing uses them; there is no multi-turn loop and no state machine.
- A frontier exception is caught: `$output` is `''`, the trace's `frontier`
  holds the message, and the reward has `score === null` with
  `metadata['error'] === 'frontier_failure'`. Check `$reward->score !== null`.
  An advisor exception becomes empty `unknown` advice.
- The advisor receives `['prompt' => ..., 'context' => ...]`; the scorer receives
  the bare `$context`.
- Wire fields are snake_case in YAML (`steering_text`, `session_id`) and
  camelCase on the objects (`$advice->steeringText`, `$trace->sessionId`).
- `Advice`, `Reward` and `Trace` are `readonly`; build new ones.
- `DimensionScorer` and `CompositeScorer::fromDimensions` score a fixed 0.5:
  placeholders. `ExactMatchScorer` compares trimmed strings.
- `Session` does not write traces. Call `TraceWriter::write`; it creates
  `<dir>/<session_id>/step-001.yaml` and throws `RuntimeException` on a failed
  write. There is no reader class.

## Versions

Written for 0.1.0-alpha.1. # x-release-please-version
Expects 0.1.0 or newer.

Installed: `composer show hop-top/fit`; `scripts/detect-port.sh` shows what the
manifest pins. Older than expected: tell the user, upgrade
(`composer update hop-top/fit`). Newer than written for: this copy may be stale;
update it, then re-read it. Update by install channel, then restart the
harness: Claude Code plugin `claude plugin marketplace update hop-top`, then
`claude plugin update hop-top-fit-php@hop-top` (marketplace repository
`hop-top/skillset`); gym, `npx skills` or by hand: take
`skills/hop-top-fit-php` again from `hop-top/fit-php` at `main`.

## Open when

| File | Open when |
|------|-----------|
| `references/session-and-traces.md` | writing an advisor, adapter or scorer, or reading the trace and reward shapes |
| `references/other-ports.md` | the task needs something this port lacks, or you must choose another port |
| `scripts/detect-port.sh` | the project's language or fit dependency is unknown |
| `assets/snippets/quickstart/quickstart.php` | you need a working session to copy |
| `assets/snippets/quickstart/quickstart.expected` | you compare your output with the snippet's |
