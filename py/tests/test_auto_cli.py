"""Tests for fit-coach auto-optimize CLI command."""
from __future__ import annotations

import json
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest

from fit.training.auto_cli import (
    build_auto_parser,
    create_mutators,
    run_auto_optimize,
)

# -- Fixtures -----------------------------------------------------------------

MINIMAL_ARGV = [
    "--data-dir", "/tmp/fake-sessions",
    "--output", "/tmp/out.yaml",
]


@dataclass(frozen=True)
class _FakeIterResult:
    iteration: int = 0
    retrieval_hits: int = 8
    retrieval_total: int = 10
    hit_rate: float = 0.8
    library_entries: int = 5
    time_s: float = 1.2
    mutations_applied: list[str] | None = None

    def __post_init__(self) -> None:
        if self.mutations_applied is None:
            object.__setattr__(self, "mutations_applied", [])


@dataclass(frozen=True)
class _FakeLoopResult:
    iterations: list[_FakeIterResult] | None = None
    best_iteration: int = 0
    best_hit_rate: float = 0.8
    best_library_path: str = "/tmp/out/advisor.yaml"
    total_time_s: float = 5.0

    def __post_init__(self) -> None:
        if self.iterations is None:
            object.__setattr__(
                self, "iterations", [_FakeIterResult()],
            )


# -- Parser tests -------------------------------------------------------------

class TestBuildAutoParser:
    def test_defaults(self) -> None:
        parser = build_auto_parser()
        args = parser.parse_args(MINIMAL_ARGV)
        assert args.data_dir == "/tmp/fake-sessions"
        assert args.output == "/tmp/out.yaml"
        assert args.max_iterations == 10
        assert args.timeout == 1800
        assert args.ollama_endpoint == "http://localhost:11434"
        assert args.ollama_model == "qwen3-coder:latest"
        assert args.mutators == "miss-guided,junk-filter,llm-guided"
        assert args.datasets == ""
        assert args.max_dataset_records == 500

    def test_all_flags(self) -> None:
        parser = build_auto_parser()
        args = parser.parse_args([
            "--data-dir", "/d",
            "--output", "/o.yaml",
            "--max-iterations", "5",
            "--timeout", "600",
            "--ollama-endpoint", "http://host:1234",
            "--ollama-model", "my-model",
            "--mutators", "junk-filter",
            "--datasets", "code-feedback,ultra-feedback",
            "--max-dataset-records", "100",
        ])
        assert args.max_iterations == 5
        assert args.timeout == 600
        assert args.ollama_endpoint == "http://host:1234"
        assert args.ollama_model == "my-model"
        assert args.mutators == "junk-filter"
        assert args.datasets == "code-feedback,ultra-feedback"
        assert args.max_dataset_records == 100

    def test_data_dir_required(self) -> None:
        parser = build_auto_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--output", "/o.yaml"])


# -- Mutator factory tests ----------------------------------------------------

class TestCreateMutators:
    def test_known_mutators(self) -> None:
        muts = create_mutators(
            "miss-guided,junk-filter",
            endpoint="http://localhost:11434",
            model="m",
        )
        assert len(muts) == 2
        names = [type(m).__name__ for m in muts]
        assert "MissGuidedMutator" in names
        assert "JunkFilterMutator" in names

    def test_llm_guided_passes_config(self) -> None:
        muts = create_mutators(
            "llm-guided",
            endpoint="http://h:1",
            model="mod",
        )
        assert len(muts) == 1
        m = muts[0]
        assert m._endpoint == "http://h:1"
        assert m._model == "mod"

    def test_unknown_mutator_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown mutator"):
            create_mutators(
                "miss-guided,bogus",
                endpoint="http://localhost:11434",
                model="m",
            )

    def test_empty_string(self) -> None:
        muts = create_mutators(
            "", endpoint="http://localhost:11434", model="m",
        )
        assert muts == []


# -- run_auto_optimize tests --------------------------------------------------

class TestRunAutoOptimize:
    @patch("fit.training.auto_cli.AutoLoop")
    @patch("fit.training.auto_cli._load_records")
    def test_dispatches_to_autoloop(
        self, mock_load, mock_loop_cls, tmp_path,
    ) -> None:
        fake_result = _FakeLoopResult()
        mock_loop = MagicMock()
        mock_loop.run.return_value = fake_result
        mock_loop_cls.return_value = mock_loop
        mock_load.return_value = [MagicMock()]

        out_path = str(tmp_path / "advisor.yaml")
        result = run_auto_optimize([
            "--data-dir", "/tmp/fake",
            "--output", out_path,
            "--max-iterations", "3",
            "--mutators", "junk-filter",
            "--datasets", "",
        ])

        mock_load.assert_called_once()
        mock_loop_cls.assert_called_once()
        mock_loop.run.assert_called_once()
        assert result is fake_result

    @patch("fit.training.auto_cli.AutoLoop")
    @patch("fit.training.auto_cli._load_records")
    def test_json_output_to_stdout(
        self, mock_load, mock_loop_cls, tmp_path, capsys,
    ) -> None:
        fake_result = _FakeLoopResult()
        mock_loop = MagicMock()
        mock_loop.run.return_value = fake_result
        mock_loop_cls.return_value = mock_loop
        mock_load.return_value = [MagicMock()]

        out_path = str(tmp_path / "advisor.yaml")
        run_auto_optimize([
            "--data-dir", "/tmp/fake",
            "--output", out_path,
            "--mutators", "",
        ])

        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["best_hit_rate"] == 0.8
        assert data["best_iteration"] == 0

    @patch("fit.training.auto_cli.AutoLoop")
    @patch("fit.training.auto_cli._load_records")
    def test_no_records_exits(
        self, mock_load, mock_loop_cls, tmp_path,
    ) -> None:
        mock_load.return_value = []
        out_path = str(tmp_path / "advisor.yaml")

        with pytest.raises(SystemExit, match="No records"):
            run_auto_optimize([
                "--data-dir", "/tmp/fake",
                "--output", out_path,
            ])

    @patch("fit.training.auto_cli.AutoLoop")
    @patch("fit.training.auto_cli._load_records")
    def test_stderr_progress(
        self, mock_load, mock_loop_cls, tmp_path, capsys,
    ) -> None:
        fake_result = _FakeLoopResult()
        mock_loop = MagicMock()
        mock_loop.run.return_value = fake_result
        mock_loop_cls.return_value = mock_loop
        mock_load.return_value = [MagicMock()]

        out_path = str(tmp_path / "advisor.yaml")
        run_auto_optimize([
            "--data-dir", "/tmp/fake",
            "--output", out_path,
            "--mutators", "",
        ])

        captured = capsys.readouterr()
        assert "Loading" in captured.err or "records" in captured.err
