GO_DIR   := go
TS_DIR   := ts
PY_DIR   := py
RS_DIR   := rs
PHP_DIR  := php

REPO_URL := https://github.com/hop-top/poly-fit

# Line-coverage floors for `make coverage`, per port. Raise them as coverage
# grows; never lower one to get a change through.
COVERAGE_MIN_GO  ?= 65
COVERAGE_MIN_TS  ?= 85
COVERAGE_MIN_PY  ?= 85
COVERAGE_MIN_RS  ?= 65
COVERAGE_MIN_PHP ?= 80

.PHONY: default check install build test lint clean \
        install\:go install\:ts install\:py install\:rs install\:php \
        build\:go build\:ts build\:rs \
        test\:go test\:ts test\:py test\:rs test\:php \
        test-e2e-smoke test-e2e-full test-e2e-gpu \
        test-workflow \
        lint\:go lint\:ts lint\:py lint\:rs lint\:php \
        format typecheck links setup parity \
        bench-setup \
        quality audit unused pkgcheck coverage dupes lint\:meta \
        audit\:go audit\:ts audit\:py audit\:rs audit\:php \
        unused\:go unused\:ts unused\:py unused\:rs unused\:php \
        pkgcheck\:go pkgcheck\:ts pkgcheck\:py pkgcheck\:rs pkgcheck\:php \
        coverage\:go coverage\:ts coverage\:py coverage\:rs coverage\:php \
        meta\:go meta\:ts meta\:py meta\:rs meta\:php

# --- Aggregates ---

default: install build check

check: lint typecheck test

# --- Install ---

install: install\:go install\:ts install\:py install\:rs install\:php

install\:go:
	cd $(GO_DIR) && go mod download

install\:ts:
	cd $(TS_DIR) && pnpm install --frozen-lockfile \
		|| cd $(TS_DIR) && pnpm install

install\:py:
	@python -c "import fit" 2>/dev/null \
		|| (cd $(PY_DIR) && python -m pip install -e ".[dev]" --quiet \
		    || cd $(PY_DIR) && pip install -e ".[dev]" --quiet)

install\:rs:
	cd $(RS_DIR) && cargo fetch

install\:php:
	cd $(PHP_DIR) && composer install --no-interaction --quiet

# --- Build ---

build: build\:ts build\:rs build\:go

build\:go:
	cd $(GO_DIR) && go build ./...

build\:ts:
	cd $(TS_DIR) && npx tsc

build\:rs:
	cd $(RS_DIR) && cargo build

# --- Test ---

test: test\:py test\:go test\:ts test\:rs test\:php

test\:py:
	cd $(PY_DIR) && PYTHONPATH=src python -m pytest tests/ -x -q

test\:go:
	cd $(GO_DIR) && go test ./... -count=1

test\:ts:
	cd $(TS_DIR) && npx vitest run

test\:rs:
	cd $(RS_DIR) && cargo test

test\:php:
	cd $(PHP_DIR) && vendor/bin/phpunit --no-coverage

# --- Clean ---

clean:
	rm -rf $(TS_DIR)/dist $(RS_DIR)/target $(GO_DIR)/fit \
		$(PY_DIR)/dist $(PY_DIR)/build \
		$(PY_DIR)/.pytest_cache $(PY_DIR)/.mypy_cache $(PY_DIR)/.ruff_cache \
		$(PHP_DIR)/.phpunit.result.cache

# --- E2E ---

test-e2e-smoke:
	cd $(PY_DIR) && PYTHONPATH=src python -m pytest tests/e2e/ -m "not slow and not gpu" -q

test-e2e-full:
	cd $(PY_DIR) && PYTHONPATH=src python -m pytest tests/e2e/ -q

test-e2e-gpu:
	cd $(PY_DIR) && PYTHONPATH=src python -m pytest tests/e2e/ -m gpu -q

# --- Workflow shell tests ---

test-workflow:
	bats .github/tests/

# --- Lint ---

lint: lint\:py lint\:go lint\:ts lint\:rs lint\:php lint\:meta

lint\:py:
	cd $(PY_DIR) && ruff check src/ tests/

lint\:go:
	cd $(GO_DIR) && go vet ./...

lint\:ts:
	cd $(TS_DIR) && npx tsc --noEmit

lint\:rs:
	cd $(RS_DIR) && cargo clippy -- -D warnings

lint\:php:
	cd $(PHP_DIR) && vendor/bin/phpstan analyse src/

# --- Format ---

format:
	cd $(PY_DIR) && ruff format src/ tests/
	cd $(GO_DIR) && gofmt -w .
	cd $(TS_DIR) && npx prettier --write .
	cd $(RS_DIR) && cargo fmt
	cd $(PHP_DIR) && vendor/bin/php-cs-fixer fix src/

# --- Typecheck ---

typecheck:
	cd $(PY_DIR) && mypy src/

# --- Links ---

links:
	@if command -v lychee >/dev/null 2>&1; then \
		lychee --no-progress .; \
	else \
		echo "lychee not installed; skipping link check"; \
	fi

# --- Setup ---

setup: install
	@if [ -d .githooks ]; then git config core.hooksPath .githooks; fi

# --- Bench Setup ---

bench-setup:
	@echo "Setting up benchmark environment..."
	@docker info > /dev/null 2>&1 || (echo "ERROR: Docker not running" && exit 1)
	cd $(PY_DIR) && pip install swebench --quiet 2>/dev/null || true
	@test -d vendor/tau2-bench && cd vendor/tau2-bench && uv pip install -e . --quiet || true
	@test -d vendor/polyglot-benchmark || git clone --depth 1 https://github.com/Aider-AI/polyglot-benchmark.git vendor/polyglot-benchmark 2>/dev/null || true
	pip install aider-chat --quiet 2>/dev/null || true
	@echo "Benchmark setup complete."

# Registry metadata every publish needs. Each registry rejects or degrades a
# release without it, and no pkgcheck tool flags a missing `repository`
# (publint --strict passes; npm then fails provenance with E422 at publish).
lint\:meta: meta\:go meta\:ts meta\:py meta\:rs meta\:php

meta\:go:
	@cd $(GO_DIR) && test "$$(go list -m)" = "hop.top/fit" \
		|| { echo "meta:go: go.mod module must be hop.top/fit" >&2; exit 1; }

meta\:ts:
	@cd $(TS_DIR) && jq -e --arg url "git+$(REPO_URL).git" \
		'.repository.type == "git" and .repository.url == $$url and .repository.directory == "ts" \
		 and (.license|type == "string") and (.homepage|type == "string") \
		 and (.bugs.url|type == "string") and .publishConfig.access == "public"' package.json >/dev/null \
		|| { echo "meta:ts: package.json needs repository{type,url=git+$(REPO_URL).git,directory=ts}, license, homepage, bugs.url, publishConfig.access=public" >&2; exit 1; }

meta\:py:
	@cd $(PY_DIR) && python3 -c 'import sys, tomllib; p = tomllib.load(open("pyproject.toml", "rb"))["project"]; \
		bad = [k for k in ("license", "readme", "description") if not p.get(k)] \
			+ ([] if p.get("urls", {}).get("Repository") == sys.argv[1] else ["urls.Repository"]); \
		bad and sys.exit("meta:py: pyproject.toml missing or wrong: " + ", ".join(bad))' $(REPO_URL)

meta\:rs:
	@cd $(RS_DIR) && cargo metadata --no-deps --format-version 1 --offline 2>/dev/null \
		| jq -e --arg url "$(REPO_URL)" '.packages[0] | .repository == $$url \
		 and (.license|type == "string") and (.readme|type == "string") and (.description|type == "string")' >/dev/null \
		|| { echo "meta:rs: Cargo.toml needs repository=$(REPO_URL), license, readme, description" >&2; exit 1; }

# `version` must stay out: Packagist takes the version from the mirror tag.
meta\:php:
	@cd $(PHP_DIR) && jq -e '(.license|type == "string") and (.support.source|startswith("$(REPO_URL)")) \
		and (.support.issues|startswith("$(REPO_URL)")) and (has("version")|not)' composer.json >/dev/null \
		|| { echo "meta:php: composer.json needs license, support.source and support.issues under $(REPO_URL), and no version field" >&2; exit 1; }

# --- Quality (audit, unused, pkgcheck, coverage, dupes) ---
# Tools are pinned in mise.toml (go, rs, py, jscpd) and in each port's own
# manifest (ts, php). `make quality` is the gate .github/workflows/quality.yml runs.

quality: audit unused pkgcheck coverage dupes

audit: audit\:go audit\:ts audit\:py audit\:rs audit\:php
unused: unused\:go unused\:ts unused\:py unused\:rs unused\:php
pkgcheck: pkgcheck\:go pkgcheck\:ts pkgcheck\:py pkgcheck\:rs pkgcheck\:php
coverage: coverage\:go coverage\:ts coverage\:py coverage\:rs coverage\:php

audit\:go:
	cd $(GO_DIR) && govulncheck ./...

audit\:ts:
	cd $(TS_DIR) && pnpm audit --prod --audit-level=high

audit\:py:
	cd $(PY_DIR) && uv export --frozen --no-emit-project --no-hashes 2>/dev/null \
		| pip-audit --disable-pip --no-deps -r /dev/stdin

audit\:rs:
	cd $(RS_DIR) && cargo deny check advisories

audit\:php:
	cd $(PHP_DIR) && composer audit --locked

unused\:go:
	cd $(GO_DIR) && go mod tidy -diff
	@# Exported funcs are the library's public API: only unexported dead code counts.
	cd $(GO_DIR) && deadcode -test ./... | { ! grep -v 'unreachable func: [A-Z]'; }

unused\:ts:
	cd $(TS_DIR) && pnpm exec knip

unused\:py:
	cd $(PY_DIR) && deptry src && vulture src

unused\:rs:
	cd $(RS_DIR) && cargo machete --skip-target-dir

unused\:php:
	cd $(PHP_DIR) && vendor/bin/composer-dependency-analyser

pkgcheck\:go:
	goreleaser check

pkgcheck\:ts: meta\:ts build\:ts
	cd $(TS_DIR) && pnpm exec publint --strict --pack pnpm

# dist/ is gitignored and removed by `make clean`.
pkgcheck\:py: meta\:py
	cd $(PY_DIR) && uv build --out-dir dist && twine check --strict dist/*

pkgcheck\:rs: meta\:rs
	cd $(RS_DIR) && cargo package --locked

pkgcheck\:php: meta\:php
	cd $(PHP_DIR) && composer validate --strict

coverage\:go:
	cd $(GO_DIR) && go test ./... -count=1 -coverprofile=coverage.out >/dev/null \
		&& go tool cover -func=coverage.out | awk -v min=$(COVERAGE_MIN_GO) \
			'/^total:/ { sub("%", "", $$3); print "go line coverage " $$3 "% (min " min "%)"; exit ($$3 + 0 < min) }'

coverage\:ts:
	cd $(TS_DIR) && pnpm exec vitest run --coverage --coverage.provider=v8 \
		--coverage.include='src/**' --coverage.thresholds.lines=$(COVERAGE_MIN_TS)

coverage\:py:
	cd $(PY_DIR) && PYTHONPATH=src python -m pytest tests/ -q --cov=fit --cov-fail-under=$(COVERAGE_MIN_PY)

coverage\:rs:
	cd $(RS_DIR) && cargo llvm-cov --locked --fail-under-lines $(COVERAGE_MIN_RS)

coverage\:php:
	cd $(PHP_DIR) && XDEBUG_MODE=off vendor/bin/phpunit --coverage-text --coverage-filter src \
		| awk -v min=$(COVERAGE_MIN_PHP) '{ print } /^ *Lines:/ { sub("%", "", $$2); got = $$2 } \
			END { print "php line coverage " got "% (min " min "%)"; exit (got + 0 < min) }'

dupes:
	jscpd --config .jscpd.json

# --- Parity ---

parity:
	cd $(GO_DIR) && go test -tags parity ./cmd/fit/... -v
