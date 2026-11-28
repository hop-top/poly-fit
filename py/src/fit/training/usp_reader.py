"""USP session reader: parse JSONL session files into UspSession objects."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .usp_spec import UspSession, UspToolCall, UspTurn

_SKIP_TYPES = frozenset({
    "queue-operation", "permission-mode", "attachment",
    "file-history-snapshot", "summary", "login",
})


class UspSessionReader:
    """Read and parse USP CLI session JSONL files."""

    def load_from_jsonl(self, path: str | Path) -> list[UspSession]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"JSONL file not found: {path}")

        raw_lines = self._read_lines(path)
        return self._build_sessions(raw_lines)

    def load_from_dir(self, path: str | Path) -> list[UspSession]:
        path = Path(path)
        if not path.is_dir():
            raise NotADirectoryError(f"Directory not found: {path}")

        all_sessions: list[UspSession] = []
        for jsonl_file in sorted(path.rglob("*.jsonl")):
            all_sessions.extend(self.load_from_jsonl(jsonl_file))
        return all_sessions

    def _read_lines(self, path: Path) -> list[dict[str, Any]]:
        lines: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, 1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                lines.append(obj)
        return lines

    def _build_sessions(
        self, lines: list[dict[str, Any]]
    ) -> list[UspSession]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for line in lines:
            line_type = line.get("type", "")
            if line_type in _SKIP_TYPES:
                continue
            sid = line.get("sessionId", "")
            if not sid:
                continue
            grouped[sid].append(line)

        sessions: list[UspSession] = []
        for sid, entries in grouped.items():
            entries.sort(key=lambda e: e.get("timestamp", ""))
            sessions.append(self._entries_to_session(sid, entries))
        return sessions

    def _entries_to_session(
        self, sid: str, entries: list[dict[str, Any]]
    ) -> UspSession:
        turns: list[UspTurn] = []
        cli = ""
        project_cwd = ""
        started_at = ""
        git_branch = ""
        version = ""

        # Collect tool_use ids → their outputs from tool_result blocks
        tool_outputs = self._collect_tool_outputs(entries)

        for entry in entries:
            if not started_at:
                started_at = entry.get("timestamp", "")
            if not project_cwd:
                project_cwd = entry.get("cwd", "")
            if not git_branch:
                git_branch = entry.get("gitBranch", "")
            if not version:
                version = entry.get("version", "")

            msg = entry.get("message", {})
            if not isinstance(msg, dict):
                continue
            role = msg.get("role", entry.get("type", ""))
            if role not in ("user", "assistant", "system"):
                continue

            raw_content = msg.get("content", [])
            if isinstance(raw_content, str):
                content_blocks = [{"type": "text", "text": raw_content}]
            elif isinstance(raw_content, list):
                content_blocks = raw_content
            else:
                content_blocks = []

            text_parts: list[str] = []
            tool_calls: list[UspToolCall] = []

            for block in content_blocks:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type", "")

                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "tool_use":
                    tc_id = block.get("id", "")
                    tc = UspToolCall(
                        name=block.get("name", ""),
                        input=block.get("input", {}),
                        output=tool_outputs.get(tc_id, ""),
                    )
                    tool_calls.append(tc)
                # tool_result blocks are consumed via tool_outputs lookup

            turns.append(UspTurn(
                role=role,
                content="\n".join(text_parts),
                timestamp=entry.get("timestamp", ""),
                tool_calls=tool_calls,
            ))

        return UspSession(
            id=sid,
            turns=turns,
            cli=cli or "claude",
            project_cwd=project_cwd,
            started_at=started_at,
            git_branch=git_branch,
            version=version,
        )

    def _collect_tool_outputs(
        self, entries: list[dict[str, Any]]
    ) -> dict[str, str]:
        """Map tool_use_id → output content from tool_result blocks."""
        outputs: dict[str, str] = {}
        for entry in entries:
            msg = entry.get("message", {})
            if not isinstance(msg, dict):
                continue
            for block in msg.get("content", []):
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    tid = block.get("tool_use_id", "")
                    if tid:
                        outputs[tid] = str(block.get("content", ""))
        return outputs
