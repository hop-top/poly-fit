"""Checkpoint manager with rollback to best iteration."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from .auto_loop import IterationResult
from .library_advisor import LibraryAdvisor


class CheckpointManager:
    """Save, load, compare, and rollback training checkpoints."""

    def save(
        self,
        iteration: int,
        library: LibraryAdvisor,
        config: dict,
        result: IterationResult,
        base_dir: Path,
    ) -> Path:
        cp_dir = base_dir / f"iter-{iteration:03d}"
        cp_dir.mkdir(parents=True, exist_ok=True)

        library.save(str(cp_dir / "advisor.yaml"))
        (cp_dir / "config.json").write_text(json.dumps(config, indent=2))
        (cp_dir / "result.json").write_text(json.dumps({
            "iteration": result.iteration,
            "retrieval_hits": result.retrieval_hits,
            "retrieval_total": result.retrieval_total,
            "hit_rate": result.hit_rate,
            "library_entries": result.library_entries,
            "time_s": round(result.time_s, 2),
            "mutations_applied": list(result.mutations_applied),
        }, indent=2))

        return cp_dir

    def load(
        self,
        iteration: int,
        base_dir: Path,
    ) -> tuple[LibraryAdvisor, dict, IterationResult]:
        cp_dir = base_dir / f"iter-{iteration:03d}"
        if not cp_dir.exists():
            raise FileNotFoundError(f"checkpoint {cp_dir} not found")

        lib = LibraryAdvisor.load(cp_dir / "advisor.yaml")
        config = json.loads((cp_dir / "config.json").read_text())
        raw = json.loads((cp_dir / "result.json").read_text())
        result = IterationResult(
            iteration=raw["iteration"],
            retrieval_hits=raw["retrieval_hits"],
            retrieval_total=raw["retrieval_total"],
            hit_rate=raw["hit_rate"],
            library_entries=raw["library_entries"],
            time_s=raw["time_s"],
            mutations_applied=raw["mutations_applied"],
        )
        return lib, config, result

    def best(self, base_dir: Path) -> int:
        """Return iteration number with highest hit_rate."""
        candidates: list[tuple[int, float]] = []
        for d in sorted(base_dir.iterdir()):
            m = re.match(r"iter-(\d+)", d.name)
            if not m or not d.is_dir():
                continue
            result_path = d / "result.json"
            if not result_path.exists():
                continue
            raw = json.loads(result_path.read_text())
            candidates.append((int(m.group(1)), raw["hit_rate"]))

        if not candidates:
            raise FileNotFoundError(
                f"no checkpoints in {base_dir}",
            )

        # stable: first max wins on tie
        return max(candidates, key=lambda c: c[1])[0]

    def rollback(
        self,
        base_dir: Path,
    ) -> tuple[LibraryAdvisor, dict]:
        best_iter = self.best(base_dir)
        lib, config, _ = self.load(best_iter, base_dir)

        # copy best advisor to output location
        output = base_dir / "advisor.yaml"
        shutil.copy2(
            base_dir / f"iter-{best_iter:03d}" / "advisor.yaml",
            output,
        )
        return lib, config
