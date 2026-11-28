# Session, scorers, traces

Source: `php/src/`. Wire formats:
[advice](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/advice-format-v1.md),
[reward](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/reward-schema-v1.md),
[trace](https://github.com/hop-top/poly-fit/blob/next/spec/v1.0/trace-format-v1.md).

## Interfaces

| Interface | Method |
|-----------|--------|
| `AdvisorInterface` | `generateAdvice(array $context): Advice`, `modelId(): string` |
| `AdapterInterface` | `call(string $prompt, Advice $advice): array` returning `[output, meta]` |
| `RewardScorerInterface` | `score(string $output, array $context): Reward` |

An adapter owns the request to the frontier model: put
`$advice->steeringText` (and `$advice->constraints`) in the system prompt and
return provider details in `meta`. Keep `meta` YAML-serialisable; it lands in
the trace.

## Value objects (`readonly`)

| Class | Constructor |
|-------|-------------|
| `Advice` | `(string $domain, string $steeringText, float $confidence, array $constraints = [], array $metadata = [], string $version = '1.0')` |
| `Reward` | `(?float $score, array $breakdown, array $metadata = [])` |
| `Trace` | `(string $id, string $sessionId, string $timestamp, array $input, Advice $advice, array $frontier, Reward $reward, array $metadata = [])` |

Each has `toArray()` with the snake_case wire keys.

## Session

`Session::run(string $prompt, array $context = []): array` returns `[$output,
$reward, $trace]`. Order: advisor (fallback `new Advice('unknown', '', 0.0)`),
adapter (the metadata gains `output`), scorer (skipped after an adapter
failure), trace with UUID v4 ids and a UTC ISO 8601 timestamp.

## Scorers

`CompositeScorer(array $scorers, array $weights = [])`: weighted mean, equal
weights by default, `InvalidArgumentException` on a length mismatch, a null
child score gives a null composite (`child_score_is_null`).
`CompositeScorer::fromDimensions(['accuracy', ...])`. `DimensionScorer($name)`
always 0.5. `ExactMatchScorer($expected)` gives 1.0 or 0.0 with breakdown
`accuracy`, `relevance`, `safety`, `efficiency`.

## Trace writer

`new TraceWriter($dir)`; `write(Trace $trace, int $step = 1): string` returns
the path of `<dir>/<session_id>/step-001.yaml`.

## Test and lint

`cd php && vendor/bin/phpunit --no-coverage`; `vendor/bin/phpstan analyse src/`.
The snippet test is `tests/SkillSnippetsTest.php`.
