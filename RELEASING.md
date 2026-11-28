# Releasing

The branch decides the version (release-please, `versioning: target`).

| Branch | Releases |
|--------|----------|
| `next` | Prereleases: counter on the current line (`0.1.0-alpha.0` to `-alpha.1`), `alpha.0` on a new line |
| `main` | Stable: rc packages cut to their target; stable packages patch-only |
| `release/<major>.<minor>` | Maintenance: patches only |

Feature PRs target `next`. `main` receives promotions from `next`. One
committed config serves every branch; nothing is patched per branch.

## Components

One package per language plus the spec, one standing release PR each, tags
`<component>/v<version>`.

| Dir | Component | Registry | Mirror |
|-----|-----------|----------|--------|
| `go/` | `fit` | Go module proxy | `hop-top/fit` |
| `ts/` | `fit-ts` | npm `@hop-top/fit` | `hop-top/fit-ts` |
| `py/` | `fit-py` | PyPI `hop-top-fit` | `hop-top/fit-py` |
| `rs/` | `fit-rs` | crates.io `hop-top-fit` | `hop-top/fit-rs` |
| `php/` | `fit-php` | Packagist `hop-top/fit` | `hop-top/fit-php` |
| `spec/v1.0/` | `fit-spec` | none | `hop-top/spec-fit` |

The five language components share one linked-version group; `fit-spec` is independent of it.

## Flow

1. Merge to `next` or `main`; release-please opens or updates one release PR per component.
2. Merge a release PR: it writes the manifest and changelog and pushes the tag.
3. `publish.yml` routes the tag: registry publish, then the read-only mirror push.
4. A `fit/v<version>` tag also runs GoReleaser (`.goreleaser.yaml`, via the shared
   `goreleaser-on-tag.yml`: binary archives + `checksums.txt` attached to that release) and
   `docker-publish.yml` (`ghcr.io/hop-top/fit`, `ghcr.io/hop-top/fit-coach`; `latest` only
   for stable versions). Other component tags trigger neither.

Mirrors are read-only; never push to them. Commits use Conventional Commits;
`Release-As: X.Y.Z` in a commit body forces a version.

Channel steps and new lines are promoted with
`.github/scripts/promote-release.sh`; the manifest is written by release PRs
only.

`publish-coach.yml` (`coach-v*` releases) is outside release-please.

## Spec

`spec/<version>/` holds one contract line (`spec/v1.0/`: formats, protocol, fixtures). It is its own
release-please package (`spec/v1.0`, component `fit-spec`, tags `fit-spec/v<version>`), published to
`hop-top/spec-fit` with `spec/` at the mirror root, so a line shows as `v1.0/` there. A new contract
line is a new package `spec/vX.Y` next to the old one, with its own manifest entry and component.
`docs` commits under `spec/` are a visible changelog section (Specification) and cut a spec release.

## Agent skills

Skills sit beside their component (`go/skills/hop-top-fit` router and `go/skills/hop-top-fit-go`,
`<lang>/skills/hop-top-fit-<lang>`), so each mirror carries its `skills/`. A component release stamps
its skills' `SKILL.md` marker lines, `.claude-plugin/plugin.json` and its entries in the root
`skills.json`. The router is versioned with `fit`.
