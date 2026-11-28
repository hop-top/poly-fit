"""Tests for CheckpointManager — save/load/best/rollback."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from fit.training.auto_loop import IterationResult
from fit.training.library_advisor import AdviceEntry, LibraryAdvisor
from fit.training.rollback import CheckpointManager


def _entry(intent: str, score: float) -> AdviceEntry:
    return AdviceEntry(
        intent=intent,
        steering_text=f"advice for {intent}",
        score=score,
    )


def _lib(entries: list[AdviceEntry] | None = None) -> LibraryAdvisor:
    return LibraryAdvisor(entries or [_entry("test intent", 0.8)])


def _result(iteration: int, hit_rate: float) -> IterationResult:
    return IterationResult(
        iteration=iteration,
        retrieval_hits=int(hit_rate * 10),
        retrieval_total=10,
        hit_rate=hit_rate,
        library_entries=1,
        time_s=1.0,
        mutations_applied=[],
    )


def _config(**overrides) -> dict:
    base = {"ollama_endpoint": "http://localhost:11434", "ollama_model": "m"}
    base.update(overrides)
    return base


class TestSave:
    def test_creates_checkpoint_dir(self, tmp_path: Path):
        mgr = CheckpointManager()
        path = mgr.save(0, _lib(), _config(), _result(0, 0.5), tmp_path)
        assert path.exists()
        assert path == tmp_path / "iter-000"

    def test_saves_advisor_yaml(self, tmp_path: Path):
        mgr = CheckpointManager()
        mgr.save(0, _lib(), _config(), _result(0, 0.5), tmp_path)
        assert (tmp_path / "iter-000" / "advisor.yaml").exists()

    def test_saves_config_json(self, tmp_path: Path):
        mgr = CheckpointManager()
        cfg = _config(custom_key="val")
        mgr.save(0, _lib(), cfg, _result(0, 0.5), tmp_path)
        saved = json.loads(
            (tmp_path / "iter-000" / "config.json").read_text(),
        )
        assert saved["custom_key"] == "val"

    def test_saves_result_json(self, tmp_path: Path):
        mgr = CheckpointManager()
        mgr.save(2, _lib(), _config(), _result(2, 0.7), tmp_path)
        saved = json.loads(
            (tmp_path / "iter-002" / "result.json").read_text(),
        )
        assert saved["hit_rate"] == pytest.approx(0.7)
        assert saved["iteration"] == 2

    def test_zero_pads_iteration(self, tmp_path: Path):
        mgr = CheckpointManager()
        mgr.save(42, _lib(), _config(), _result(42, 0.5), tmp_path)
        assert (tmp_path / "iter-042").exists()


class TestLoad:
    def test_round_trips_library(self, tmp_path: Path):
        mgr = CheckpointManager()
        entries = [_entry("git push", 0.9), _entry("test coverage", 0.7)]
        lib = _lib(entries)
        mgr.save(1, lib, _config(), _result(1, 0.8), tmp_path)

        loaded_lib, _loaded_cfg, _loaded_result = mgr.load(1, tmp_path)
        assert len(loaded_lib._entries) == 2

    def test_round_trips_config(self, tmp_path: Path):
        mgr = CheckpointManager()
        cfg = _config(extra="value")
        mgr.save(0, _lib(), cfg, _result(0, 0.5), tmp_path)

        _, loaded_cfg, _ = mgr.load(0, tmp_path)
        assert loaded_cfg["extra"] == "value"

    def test_round_trips_result(self, tmp_path: Path):
        mgr = CheckpointManager()
        mgr.save(3, _lib(), _config(), _result(3, 0.65), tmp_path)

        _, _, loaded_result = mgr.load(3, tmp_path)
        assert loaded_result.iteration == 3
        assert loaded_result.hit_rate == pytest.approx(0.65)

    def test_missing_checkpoint_raises(self, tmp_path: Path):
        mgr = CheckpointManager()
        with pytest.raises(FileNotFoundError):
            mgr.load(99, tmp_path)


class TestBest:
    def test_returns_highest_hit_rate(self, tmp_path: Path):
        mgr = CheckpointManager()
        mgr.save(0, _lib(), _config(), _result(0, 0.3), tmp_path)
        mgr.save(1, _lib(), _config(), _result(1, 0.9), tmp_path)
        mgr.save(2, _lib(), _config(), _result(2, 0.6), tmp_path)

        assert mgr.best(tmp_path) == 1

    def test_first_wins_on_tie(self, tmp_path: Path):
        mgr = CheckpointManager()
        mgr.save(0, _lib(), _config(), _result(0, 0.5), tmp_path)
        mgr.save(1, _lib(), _config(), _result(1, 0.5), tmp_path)

        assert mgr.best(tmp_path) == 0

    def test_single_checkpoint(self, tmp_path: Path):
        mgr = CheckpointManager()
        mgr.save(0, _lib(), _config(), _result(0, 0.4), tmp_path)

        assert mgr.best(tmp_path) == 0

    def test_no_checkpoints_raises(self, tmp_path: Path):
        mgr = CheckpointManager()
        with pytest.raises(FileNotFoundError):
            mgr.best(tmp_path)


class TestRollback:
    def test_copies_best_to_output(self, tmp_path: Path):
        mgr = CheckpointManager()
        best_entries = [_entry("deploy", 0.95)]
        mgr.save(0, _lib(), _config(), _result(0, 0.3), tmp_path)
        mgr.save(1, _lib(best_entries), _config(), _result(1, 0.9), tmp_path)
        mgr.save(2, _lib(), _config(), _result(2, 0.5), tmp_path)

        _, _cfg = mgr.rollback(tmp_path)

        # Output file written
        output = tmp_path / "advisor.yaml"
        assert output.exists()

        # Loaded library matches best checkpoint
        loaded = LibraryAdvisor.load(output)
        assert len(loaded._entries) == 1
        assert loaded._entries[0].intent == "deploy"

    def test_returns_best_library_and_config(self, tmp_path: Path):
        mgr = CheckpointManager()
        cfg_best = _config(tuned="yes")
        mgr.save(0, _lib(), _config(), _result(0, 0.2), tmp_path)
        mgr.save(1, _lib(), cfg_best, _result(1, 0.8), tmp_path)

        lib, cfg = mgr.rollback(tmp_path)
        assert isinstance(lib, LibraryAdvisor)
        assert cfg["tuned"] == "yes"
