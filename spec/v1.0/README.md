# fit specification v1.0

**Spec version:** 1.0.0-alpha.0 <!-- x-release-please-version -->

Version 1.0 of the language-neutral specification of fit. The spec version numbers releases of this document; the formats carry their own `version: "1.0"` fields.

| Path | Contents |
|---|---|
| `advice-format-v1.md` | Advisor output format |
| `reward-schema-v1.md` | Reward scoring schema |
| `trace-format-v1.md` | xrr-compatible trace format |
| `session-protocol.md` | Session lifecycle state machine |
| `fixtures/` | Language-neutral conformance fixtures, loaded by every port's tests |

## Where things live

The source of this directory is `spec/v1.0/` in [hop-top/poly-fit](https://github.com/hop-top/poly-fit). The read-only repository [hop-top/spec-fit](https://github.com/hop-top/spec-fit) mirrors `spec/` at its root, so this directory is `v1.0/` there. Open issues and pull requests against `hop-top/poly-fit`, never the mirror.

## License

MIT. See [LICENSE](../LICENSE).
