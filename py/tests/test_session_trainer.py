"""Tests for session trainer wrapping GRPOTrainer."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

FIXTURES = Path(__file__).resolve().parents[2] / "spec" / "v1.0" / "fixtures" / "usp-sessions"


class TestSessionTrainingConfig:
    def test_defaults(self):
        from fit.training.session_trainer import SessionTrainingConfig

        cfg = SessionTrainingConfig()
        assert cfg.usp_data_dir == ""
        assert cfg.context_window == 4096
        assert cfg.min_reward_threshold == 0.0
        assert cfg.dataset_strategy == "all"
        assert cfg.cli_filter == ""
        assert cfg.project_filter == ""

    def test_custom_values(self):
        from fit.training.session_trainer import SessionTrainingConfig

        cfg = SessionTrainingConfig(
            usp_data_dir="/data",
            context_window=2048,
            min_reward_threshold=0.5,
            dataset_strategy="best-only",
            cli_filter="claude",
            project_filter="/proj",
        )
        assert cfg.usp_data_dir == "/data"
        assert cfg.dataset_strategy == "best-only"

    def test_has_grpo_config_fields(self):
        from fit.training.session_trainer import SessionTrainingConfig

        cfg = SessionTrainingConfig()
        assert hasattr(cfg, "base_model")
        assert hasattr(cfg, "learning_rate")
        assert hasattr(cfg, "epochs")
        assert hasattr(cfg, "batch_size")
        assert hasattr(cfg, "output_dir")


class TestSessionTrainer:
    def test_instantiation(self):
        from fit.training.session_trainer import (
            SessionTrainer,
            SessionTrainingConfig,
        )

        cfg = SessionTrainingConfig(usp_data_dir=str(FIXTURES))
        trainer = SessionTrainer(cfg)
        assert trainer is not None

    def test_train_from_sessions_pipeline(self):
        """Full pipeline: ingest → convert → dataset → mock train."""
        from fit.training.grpo import GRPOTrainer, TrainingResult
        from fit.training.session_trainer import (
            SessionTrainer,
            SessionTrainingConfig,
        )

        cfg = SessionTrainingConfig(
            usp_data_dir=str(FIXTURES),
            dataset_strategy="all",
        )
        trainer = SessionTrainer(cfg)

        mock_result = TrainingResult(
            model_path="/tmp/model",
            epochs_completed=1,
            final_loss=0.1,
            reward_stats={"mean": 0.7},
        )

        with patch.object(GRPOTrainer, "train", return_value=mock_result):
            result = trainer.train_from_sessions()

        assert result.model_path == "/tmp/model"

    def test_train_empty_dir_raises(self, tmp_path):
        from fit.training.session_trainer import (
            SessionTrainer,
            SessionTrainingConfig,
        )

        cfg = SessionTrainingConfig(usp_data_dir=str(tmp_path))
        trainer = SessionTrainer(cfg)
        with pytest.raises(ValueError, match="[Nn]o.*trace|[Ee]mpty"):
            trainer.train_from_sessions()

    def test_min_reward_threshold_filters(self):
        """Records below threshold should be excluded."""
        from fit.training.session_trainer import (
            SessionTrainer,
            SessionTrainingConfig,
        )

        cfg = SessionTrainingConfig(
            usp_data_dir=str(FIXTURES),
            min_reward_threshold=0.99,
        )
        trainer = SessionTrainer(cfg)

        # All records likely below 0.99 threshold → should raise empty
        with pytest.raises(ValueError, match="[Nn]o.*trace|[Ee]mpty"):
            trainer.train_from_sessions()

    def test_strategy_passed_through(self):
        from fit.training.grpo import GRPOTrainer, TrainingResult
        from fit.training.session_trainer import (
            SessionTrainer,
            SessionTrainingConfig,
        )

        cfg = SessionTrainingConfig(
            usp_data_dir=str(FIXTURES),
            dataset_strategy="best-only",
        )
        trainer = SessionTrainer(cfg)

        mock_result = TrainingResult(
            model_path="/tmp/m", epochs_completed=1,
            final_loss=0.1, reward_stats={},
        )
        with patch.object(GRPOTrainer, "train", return_value=mock_result):
            result = trainer.train_from_sessions()
        assert result is not None
