# Training (`fit.training`)

Source: `py/src/fit/training/`. Submodules import lazily, so `import fit` works
without torch. Pipeline: traces, then dataset, then GRPO, then export.

## Ingest

```python
from fit.training import TraceIngester
ing = TraceIngester().load_batch(["./traces"])   # dirs: YAML, JSONL, NDJSON, JSON
records = ing.filter(domain="tax").to_trace_records()
```

Loaders: `load_jsonl(path)`, `load_yaml_dir(dir)`, `load_sqlite(path,
table="traces")`, `load_batch(paths)`. `filter(domain, tenant, since, until)`
returns a new ingester. `TraceIngestConfig` tunes the YAML glob, the
required keys (any-of) and the SQLite column.

## Dataset

`DatasetBuilder(records).build(normalize_rewards=True, group_by_session=True)`
returns a `FitDataset` of `TrainingExample(context, advice, reward,
session_id)`. Null-scored traces are dropped, so a failed run gives an empty
dataset. `dataset.split(val_ratio=0.1, seed=42)` returns `(train, val)`;
`reward_stats()` returns mean, std, min, max.

## Train

`GRPOTrainer(GRPOConfig(...)).train(dataset)` returns a `TrainingResult`.
`GRPOConfig` defaults: `base_model="Qwen/Qwen2-0.5B"`, `learning_rate=1e-5`,
`epochs=3`, `batch_size=8`, `reward_shaping="linear"` (or `exponential`,
`clipped`), `use_trl=True`, `output_dir="./advisor-output"`. With `use_trl`
and trl missing, the trainer falls back to a simplified loop on raw torch;
without torch it raises `ImportError`. An empty dataset raises `ValueError`.
`trainer.save(path)` writes the weights and `training_config.json`.

Reward functions for training (`RewardFn`, called as `fn(context, advice,
output)`): `ExactMatchReward`, `RubricJudgeReward`, `LLMJudgeReward`,
`UserSignalReward`, `CompositeReward([(fn, weight), ...])`.

## Export

`ModelExporter(model_path)`: `to_safetensors(dir)`, `to_gguf(path)`,
`to_onnx(path)`, `generate_model_card(result)`, `push_to_hub(...)`. Each
needs its own packages (`safetensors` and `torch`; `gguf`; `torch` and
`transformers` for ONNX, `optimum` optional; `huggingface_hub` to push) and
raises `ImportError` naming what is missing.

## Scripts in a source checkout

From `py/`: `python -m examples.train_advisor --traces ../spec/v1.0/fixtures
--dry-run` runs the pipeline without torch (flags: `--output`, `--base-model`,
`--epochs`, `--batch-size`, `--lr`, `--val-ratio`, `--domain`). `python -m
examples.serve_advisor --model-path DIR --port 8080` serves `POST /advise`,
`GET /health`, `GET /model` from a static config file in `DIR`; it does not run
trained weights.
