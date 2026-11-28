"""Run the agent-skill snippets and compare with their expected output."""

from __future__ import annotations

import runpy
from pathlib import Path

SNIPPETS = Path(__file__).resolve().parents[1] / "skills" / "hop-top-fit-py" / "assets" / "snippets"


def test_quickstart_matches_expected(capsys) -> None:
    runpy.run_path(str(SNIPPETS / "quickstart" / "quickstart.py"), run_name="__main__")
    want = (SNIPPETS / "quickstart" / "quickstart.expected").read_text(encoding="utf-8")
    assert capsys.readouterr().out == want
