# The fit command

Source: `go/cmd/fit/`. Built on kit's `cli`, `config` and `output` packages,
so it carries kit's global flags, including `--format` (`table`, `json`,
`yaml`).

## Commands

| Command | Does | Flags |
|---------|------|-------|
| `fit serve` | HTTP server; `POST /advise` takes context JSON and returns advice-format-v1 JSON | `-a/--addr` (`:8080`), `-m/--model` (`advisor-v1`), `-t/--timeout` ms (5000) |
| `fit eval` | runs each dataset case through a session and prints scores plus a summary | `-d/--dataset` (required, `.json` only) |
| `fit trace list` | lists session directories with step counts | `-d/--dir` (`./traces`) |
| `fit trace show <session-id> [step]` | prints one step, default step 1 | `-d/--dir`, `-f/--format yaml\|json` |
| `fit alias` | list, add, remove command aliases | stored in `aliases.yaml` in the config dir |

`fit serve` answers with a stub advisor: domain `generic`, confidence 0.5, the
request body echoed in `metadata`. To serve a real advisor, write a Go
program that wraps your `fit.Advisor` in the same handler, or use the Python
example server (see other ports).

`fit eval` dataset: a JSON array of `{"prompt": "...", "context": {...}}`. It
scores with fixed stand-ins, so use it to check wiring and output shape.

Trace files are `<dir>/<session_id>/step-NNN.yaml`.

## Config

Layers, later wins: defaults, `~/.config/fit/config.yaml` (XDG config dir),
`./.fit.yaml`, environment, flags. A failed load logs a warning and keeps
defaults.

| Key | Env | Default |
|-----|-----|---------|
| `addr` | `FIT_ADDR` | `:8080` |
| `traces-dir` | `FIT_TRACES_DIR` | `./traces` |
| `timeout` (ms) | `FIT_TIMEOUT` | `5000` |
| `model` | `FIT_MODEL` | `advisor-v1` |
| `bus` | `FIT_BUS` | `memory`; or `sqlite` |
| `bus-path` | `FIT_BUS_PATH` | `~/.local/share/fit/events.db` |

## Errors

Failures that have a known fix return a corrected error with a stable code
(`DATASET_MISSING`, `DATASET_LOAD_FAILED`, `DATASET_PARSE_FAILED`,
`DATASET_FORMAT_UNSUPPORTED`, `TRACE_READ_FAILED`, `TRACE_PARSE_FAILED`,
`PORT_IN_USE`), each with cause, fix and whether to retry.
