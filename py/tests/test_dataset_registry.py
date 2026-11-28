"""Tests for dataset registry + unified loader."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from fit.training.datasets import REGISTRY, list_datasets, load_dataset


class TestListDatasets:
    def test_returns_all_four(self):
        names = list_datasets()
        assert sorted(names) == [
            "code-feedback",
            "code-reviewer",
            "code-trace",
            "ultra-feedback",
        ]

    def test_returns_list(self):
        assert isinstance(list_datasets(), list)


class TestRegistry:
    def test_keys_match_list(self):
        assert sorted(REGISTRY.keys()) == sorted(list_datasets())

    def test_values_are_dotted_paths(self):
        for v in REGISTRY.values():
            assert "." in v, f"Expected dotted path, got {v!r}"


class TestLoadDataset:
    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset("nonexistent")

    def test_dispatches_to_adapter(self):
        fake_record = MagicMock()
        fake_adapter = MagicMock()
        fake_adapter.return_value.load.return_value = [fake_record]

        with patch(
            "fit.training.datasets.importlib.import_module"
        ) as mock_import:
            mock_module = MagicMock()
            mock_module.CodeReviewerAdapter = fake_adapter
            mock_import.return_value = mock_module

            result = load_dataset("code-reviewer", cache_dir="/tmp/test")

        assert result == [fake_record]
        fake_adapter.return_value.load.assert_called_once_with(
            cache_dir="/tmp/test",
        )

    def test_default_cache_dir(self):
        fake_adapter = MagicMock()
        fake_adapter.return_value.load.return_value = []

        with patch(
            "fit.training.datasets.importlib.import_module"
        ) as mock_import:
            mock_module = MagicMock()
            mock_module.CodeReviewerAdapter = fake_adapter
            mock_import.return_value = mock_module

            load_dataset("code-reviewer")

        fake_adapter.return_value.load.assert_called_once_with(
            cache_dir="~/.cache/fit/datasets",
        )


class TestCLIList:
    def test_list_command(self, capsys):
        from fit.training.datasets.__main__ import main

        main(["list"])
        out = capsys.readouterr().out
        for name in ["code-feedback", "code-reviewer", "code-trace", "ultra-feedback"]:
            assert name in out


class TestCLILoad:
    def test_load_unknown_raises(self):
        from fit.training.datasets.__main__ import main

        with pytest.raises(ValueError, match="Unknown dataset"):
            main(["load", "nonexistent"])

    def test_load_to_file(self, tmp_path):
        from fit.training.datasets.__main__ import main

        outfile = str(tmp_path / "out.jsonl")
        fake_adapter = MagicMock()
        fake_adapter.return_value.load.return_value = []

        with patch(
            "fit.training.datasets.importlib.import_module"
        ) as mock_import:
            mock_module = MagicMock()
            mock_module.CodeReviewerAdapter = fake_adapter
            mock_import.return_value = mock_module

            main(["load", "code-reviewer", "-o", outfile])

        assert (tmp_path / "out.jsonl").exists()
