# Developing poly-fit

Maintainer guide: setup, layout, checks, release flow. To use fit, see
[SKILL.md](SKILL.md) and the [README](README.md). Contribution policy
(Conventional Commits, review) is in [CONTRIBUTING.md](CONTRIBUTING.md);
report vulnerabilities per [SECURITY.md](SECURITY.md), not in public issues.

## Layout

One spec, five ports.

| Path | Contents |
|------|----------|
| `spec/` | Wire formats, reward schema, session protocol, fixtures |
| `go/` | Go library + `fit` CLI (`go/cmd/fit`) |
| `py/` | Python package `fit` + training pipeline (`fit.training`) |
| `ts/` | TypeScript package (ESM) |
| `rs/` | Rust crate |
| `php/` | PHP package |
| `vs/` | VS Code extension |
| `docs/` | Developer guide, mapping, paper |

A spec change needs matching updates in every port and the fixtures.
Library docs: [docs/developer-guide.md](docs/developer-guide.md).

## Setup

Fork, clone, branch from `next`. Toolchains: `mise install` pins Go, Node,
pnpm, Python, uv, Rust, ruff, lychee and bats ([mise.toml](mise.toml)). PHP 8.3+
and Composer come from the system. Or open the repo in the devcontainer
(VS Code `Reopen in Container`, Codespaces); `.devcontainer/` runs `make install`.

```sh
mise install
make setup      # install all ports + enable .githooks (pre-push: lint + test)
make install    # deps only
```

Optional commit-time hooks: `pre-commit install` ([.pre-commit-config.yaml](.pre-commit-config.yaml)).

## Build, test, lint

```sh
make build      # ts, rs, go
make test       # all ports
make lint       # ruff, go vet, tsc, clippy, phpstan
make typecheck  # mypy (py)
make format     # ruff, gofmt, prettier, cargo fmt, php-cs-fixer
make clean      # remove build output and caches
make check      # lint + typecheck + test
```

Per port: `make test:go`, `make test:py`, `make test:ts`, `make test:rs`,
`make test:php`; same for `lint:*`, `install:*`, `build:*`.

Other targets:

```sh
make test-e2e-smoke   # py e2e, no slow/gpu
make test-e2e-full    # py e2e, all markers
make test-e2e-gpu     # py e2e, gpu only
make test-workflow    # bats tests for CI shell (.github/tests/)
make parity           # go cross-port parity tests
make links            # lychee link check (skipped if absent)
```

## Code style

- Go: `gofmt`, `go vet`
- TypeScript: strict mode, ESM
- Python: ruff, type annotations
- Rust: clippy, rustfmt
- PHP: phpstan, PSR-12

## Pull requests

- One logical change per PR, against `next`
- All checks pass (`make check`)
- New features need tests
- Spec changes update every port
- PR title is a Conventional Commit; this repo is rebase-merged, so each commit
  on the branch is also checked

## Releases

Maintainers cut releases from CI; do not bump versions or edit changelogs by
hand. Branch model, components, tags and promotion: [RELEASING.md](RELEASING.md).
