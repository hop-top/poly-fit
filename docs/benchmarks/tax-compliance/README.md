# Tax-Compliance Benchmark

Proof-of-concept running the Karpathy auto-optimization loop
on tax-compliance domain data.

## Data

Source: `spec/v1.0/fixtures/traces-sample.jsonl` — 6 traces from
`advisor-tax-v1` covering:

- Standard deduction (single filer)
- Home office deduction (Form 8829)
- Capital gains rates (short/long-term + NIIT)
- Itemize vs standard deduction (SALT cap)
- Earned income tax credit (EITC)
- Freelance income reporting (Schedule C/SE)

All traces scored 0.88-0.97 reward; domain = `tax-compliance`.

## Queries

Eval query set used per iteration:

| # | Query |
|---|-------|
| 1 | standard deduction eligibility |
| 2 | capital gains calculation |
| 3 | EITC qualification |
| 4 | filing status determination |
| 5 | estimated tax payment |

Queries 1, 2, 3 map directly to fixture traces.
Queries 4, 5 test generalization beyond training data.

## Loop Configuration

| Parameter | Value |
|-----------|-------|
| max_iterations | 5 |
| convergence_threshold | 0.01 |
| convergence_patience | 2 |
| mutators | MissGuidedMutator, JunkFilterMutator |
| timeout | 600s |

## Running

```
cd py && PYTHONPATH=src python examples/karpathy_tax_compliance.py
```

Results saved to `docs/benchmarks/tax-compliance/results.json`.
Per-iteration advisor libraries saved under `runs/iter-NNN/`.

## Interpreting Results

- **hit_rate** — fraction of eval queries that retrieved
  advice with confidence > 0 from the built library
- **library_entries** — advice entries after cluster + rank
- **mutations** — which mutators fired that iteration

With only 6 traces, expect low library_entries counts.
The benchmark validates the loop mechanics, not production
quality. Scale traces to improve coverage.
