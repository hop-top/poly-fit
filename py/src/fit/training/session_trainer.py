"""Session trainer: extends GRPOTrainer for USP session-based training."""
from __future__ import annotations

from dataclasses import dataclass

from .grpo import GRPOConfig, GRPOTrainer, TrainingResult
from .usp_pipeline import UspPipeline


@dataclass
class SessionTrainingConfig:
    """Config for session-based training on USP data."""

    usp_data_dir: str = ""
    context_window: int = 4096
    min_reward_threshold: float = 0.0
    cli_filter: str = ""
    project_filter: str = ""
    dataset_strategy: str = "all"
    val_ratio: float = 0.1

    # GRPOConfig passthrough
    base_model: str = "Qwen/Qwen2-0.5B"
    learning_rate: float = 1e-5
    epochs: int = 3
    batch_size: int = 8
    max_seq_length: int = 512
    output_dir: str = "./session-advisor-output"
    use_trl: bool = True
    seed: int = 42


class SessionTrainer:
    """Orchestrate USP session ingestion through GRPO training."""

    def __init__(self, config: SessionTrainingConfig) -> None:
        self._config = config
        self._pipeline = UspPipeline()

    def train_from_sessions(self) -> TrainingResult:
        cfg = self._config

        if cfg.usp_data_dir:
            self._pipeline.ingest([cfg.usp_data_dir])

        self._pipeline.convert()

        if cfg.min_reward_threshold > 0.0:
            self._pipeline._records = [
                r for r in (self._pipeline._records or [])
                if r.reward_score is not None
                and r.reward_score >= cfg.min_reward_threshold
            ]

        if self._pipeline.trace_count() == 0:
            raise ValueError(
                "No traces after ingestion/filtering. "
                "Check usp_data_dir and min_reward_threshold."
            )

        dataset = self._pipeline.build_dataset(strategy=cfg.dataset_strategy)

        if len(dataset) == 0:
            raise ValueError("Empty dataset after building. No valid traces.")

        grpo_config = GRPOConfig(
            base_model=cfg.base_model,
            learning_rate=cfg.learning_rate,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            max_seq_length=cfg.max_seq_length,
            output_dir=cfg.output_dir,
            use_trl=cfg.use_trl,
            seed=cfg.seed,
        )

        trainer = GRPOTrainer(config=grpo_config)
        return trainer.train(dataset)
