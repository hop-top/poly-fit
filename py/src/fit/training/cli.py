"""CLI: fit-coach commands."""
from __future__ import annotations

import argparse
import sys

from .grpo import TrainingResult
from .session_trainer import SessionTrainer, SessionTrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fit-coach",
        description="Train advisor models from USP session data.",
    )
    sub = parser.add_subparsers(dest="command")

    train = sub.add_parser(
        "train-from-sessions",
        help="Train from USP CLI sessions",
    )
    train.add_argument("--usp-dir", required=True, help="USP sessions dir")
    train.add_argument(
        "--output", default="./session-advisor-output",
        help="Output model path",
    )
    train.add_argument(
        "--strategy", default="all",
        choices=["all", "best-only", "contrastive", "recent"],
        help="Dataset build strategy",
    )
    train.add_argument("--cli-filter", default="", help="Filter by CLI name")
    train.add_argument(
        "--project-filter", default="", help="Filter by project path"
    )
    train.add_argument(
        "--base-model", default="Qwen/Qwen2-0.5B", help="Base model"
    )
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-5)
    train.add_argument("--min-reward", type=float, default=0.0)
    train.add_argument("--val-ratio", type=float, default=0.1)

    # auto-optimize subcommand
    auto = sub.add_parser(
        "auto-optimize",
        help="Run Karpathy auto-optimization loop",
    )
    auto.add_argument(
        "--data-dir", required=True, help="USP sessions directory",
    )
    auto.add_argument(
        "--output", default="./advisor.yaml",
        help="Output advisor YAML path",
    )
    auto.add_argument(
        "--max-iterations", type=int, default=10,
        help="Max optimization iterations",
    )
    auto.add_argument(
        "--timeout", type=int, default=1800,
        help="Timeout in seconds",
    )
    auto.add_argument(
        "--ollama-endpoint", default="http://localhost:11434",
        help="Ollama API endpoint",
    )
    auto.add_argument(
        "--ollama-model", default="qwen3-coder:latest",
        help="Ollama model name",
    )
    auto.add_argument(
        "--mutators",
        default="miss-guided,junk-filter,llm-guided",
        help="Comma-separated mutator names",
    )
    auto.add_argument(
        "--datasets", default="",
        help="Comma-separated HF dataset names",
    )
    auto.add_argument(
        "--max-dataset-records", type=int, default=500,
        help="Max records per dataset",
    )

    return parser


def run_train_from_sessions(argv: list[str] | None = None) -> TrainingResult:
    parser = build_parser()
    args = parser.parse_args(
        ["train-from-sessions"] + (argv or [])
    )

    _log(f"Ingesting sessions from {args.usp_dir}")

    config = SessionTrainingConfig(
        usp_data_dir=args.usp_dir,
        dataset_strategy=args.strategy,
        cli_filter=args.cli_filter,
        project_filter=args.project_filter,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        min_reward_threshold=args.min_reward,
        val_ratio=args.val_ratio,
        output_dir=args.output,
    )

    trainer = SessionTrainer(config)
    _log("Starting training...")
    result = trainer.train_from_sessions()

    _log(f"Training complete. Model saved to {result.model_path}")
    _log(f"Epochs: {result.epochs_completed}, Loss: {result.final_loss:.4f}")

    print(result.model_path)
    return result


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train-from-sessions":
        try:
            run_train_from_sessions(sys.argv[2:])
        except (ValueError, FileNotFoundError) as exc:
            _log(f"Error: {exc}")
            sys.exit(1)
    elif args.command == "auto-optimize":
        from .auto_cli import run_auto_optimize

        try:
            run_auto_optimize(sys.argv[2:])
        except SystemExit:
            raise
        except (ValueError, FileNotFoundError) as exc:
            _log(f"Error: {exc}")
            sys.exit(1)
    else:
        parser.print_help()
        sys.exit(1)


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


if __name__ == "__main__":
    main()
