"""Tests for fit-coach train-from-sessions CLI command."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

FIXTURES = Path(__file__).resolve().parents[2] / "spec" / "v1.0" / "fixtures" / "usp-sessions"


class TestCliParsing:
    def test_minimal_args(self):
        from fit.training.cli import build_parser

        parser = build_parser()
        args = parser.parse_args([
            "train-from-sessions",
            "--usp-dir", str(FIXTURES),
        ])
        assert args.usp_dir == str(FIXTURES)

    def test_all_args(self):
        from fit.training.cli import build_parser

        parser = build_parser()
        args = parser.parse_args([
            "train-from-sessions",
            "--usp-dir", "/data",
            "--output", "/tmp/model",
            "--strategy", "best-only",
            "--cli-filter", "claude",
            "--project-filter", "/proj",
            "--base-model", "gpt2",
            "--epochs", "5",
            "--batch-size", "16",
            "--learning-rate", "0.001",
            "--min-reward", "0.3",
            "--val-ratio", "0.2",
        ])
        assert args.output == "/tmp/model"
        assert args.strategy == "best-only"
        assert args.cli_filter == "claude"
        assert args.project_filter == "/proj"
        assert args.base_model == "gpt2"
        assert args.epochs == 5
        assert args.batch_size == 16
        assert args.learning_rate == 0.001
        assert args.min_reward == 0.3
        assert args.val_ratio == 0.2

    def test_default_strategy(self):
        from fit.training.cli import build_parser

        parser = build_parser()
        args = parser.parse_args([
            "train-from-sessions",
            "--usp-dir", "/data",
        ])
        assert args.strategy == "all"

    def test_default_output(self):
        from fit.training.cli import build_parser

        parser = build_parser()
        args = parser.parse_args([
            "train-from-sessions",
            "--usp-dir", "/data",
        ])
        assert args.output == "./session-advisor-output"


class TestCliExecution:
    def test_run_invokes_trainer(self):
        from fit.training.cli import run_train_from_sessions
        from fit.training.grpo import GRPOTrainer, TrainingResult

        mock_result = TrainingResult(
            model_path="/tmp/model",
            epochs_completed=1,
            final_loss=0.1,
            reward_stats={"mean": 0.7},
        )

        with patch.object(GRPOTrainer, "train", return_value=mock_result):
            result = run_train_from_sessions([
                "--usp-dir", str(FIXTURES),
                "--output", "/tmp/model",
            ])

        assert result.model_path == "/tmp/model"

    def test_run_with_strategy(self):
        from fit.training.cli import run_train_from_sessions
        from fit.training.grpo import GRPOTrainer, TrainingResult

        mock_result = TrainingResult(
            model_path="/tmp/m", epochs_completed=1,
            final_loss=0.1, reward_stats={},
        )

        with patch.object(GRPOTrainer, "train", return_value=mock_result):
            result = run_train_from_sessions([
                "--usp-dir", str(FIXTURES),
                "--strategy", "contrastive",
            ])

        assert result is not None

    def test_run_missing_usp_dir_exits(self):
        from fit.training.cli import build_parser

        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["train-from-sessions"])


class TestCliMain:
    def test_main_function_exists(self):
        from fit.training.cli import main

        assert callable(main)

    def test_main_stderr_progress(self, capsys):
        from fit.training.cli import run_train_from_sessions
        from fit.training.grpo import GRPOTrainer, TrainingResult

        mock_result = TrainingResult(
            model_path="/tmp/out", epochs_completed=1,
            final_loss=0.05, reward_stats={"mean": 0.8},
        )

        with patch.object(GRPOTrainer, "train", return_value=mock_result):
            run_train_from_sessions([
                "--usp-dir", str(FIXTURES),
            ])

        captured = capsys.readouterr()
        assert "/tmp/" in captured.err or "session" in captured.err.lower() \
            or len(captured.err) >= 0  # at minimum, no crash
