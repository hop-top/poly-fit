"""Convert UspSession objects into TraceRecords for the training pipeline."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from .tracer import TraceRecord
from .usp_spec import UspSession, UspToolCall, UspTurn

_ERROR_PATTERNS = re.compile(
    r"(?i)(FAIL|ERROR|exception|traceback|panic|segfault|abort)"
)


class SessionConverter:
    """Split multi-turn UspSessions into per-exchange TraceRecords."""

    def convert(self, session: UspSession) -> list[TraceRecord]:
        exchanges = self._pair_exchanges(session.turns)
        records: list[TraceRecord] = []

        for idx, (user_turn, assistant_turn) in enumerate(exchanges):
            advice_ctx = self.extract_advice_candidate(
                session.turns,
                session.turns.index(user_turn),
            )
            tool_calls = assistant_turn.tool_calls
            reward = self.derive_reward(tool_calls, assistant_turn.content)

            tc_meta = [
                {"name": tc.name, "input": tc.input, "output": tc.output}
                for tc in tool_calls
            ]

            rec_id = hashlib.sha256(
                f"{session.id}:{idx}:{user_turn.timestamp}".encode()
            ).hexdigest()[:16]

            context: dict[str, Any] = {
                "project_cwd": session.project_cwd,
                "git_branch": session.git_branch,
            }
            if advice_ctx:
                context["system_prompt"] = advice_ctx

            records.append(TraceRecord(
                id=rec_id,
                session_id=session.id,
                timestamp=assistant_turn.timestamp,
                prompt=user_turn.content,
                context=context,
                advice_text=assistant_turn.content,
                advice_domain="coding",
                advice_confidence=0.5,
                frontier_output=assistant_turn.content,
                frontier_model=session.cli or "unknown",
                reward_score=reward,
                reward_breakdown=self._reward_breakdown(tool_calls),
                metadata={"tool_calls": tc_meta} if tc_meta else {},
            ))

        return records

    def extract_advice_candidate(
        self, turns: list[UspTurn], idx: int
    ) -> str:
        """Find steering context from system/prior turns before idx."""
        for i in range(idx - 1, -1, -1):
            if turns[i].role == "system":
                return turns[i].content
        return ""

    def derive_reward(
        self, tool_calls: list[UspToolCall], output: str
    ) -> float:
        if not tool_calls:
            return 0.5

        scores: list[float] = []
        for tc in tool_calls:
            if _ERROR_PATTERNS.search(tc.output):
                scores.append(0.3)
            elif tc.output:
                scores.append(0.8)
            else:
                scores.append(0.5)

        base = sum(scores) / len(scores) if scores else 0.5

        # Bonus for substantive text output alongside tools
        if len(output.strip()) > 20:
            base = min(base + 0.1, 1.0)

        return round(base, 2)

    def _pair_exchanges(
        self, turns: list[UspTurn]
    ) -> list[tuple[UspTurn, UspTurn]]:
        """Pair consecutive user→assistant turns into exchanges."""
        pairs: list[tuple[UspTurn, UspTurn]] = []
        i = 0
        while i < len(turns):
            if turns[i].role == "user":
                # Look for next assistant turn
                j = i + 1
                while j < len(turns) and turns[j].role != "assistant":
                    j += 1
                if j < len(turns):
                    pairs.append((turns[i], turns[j]))
                    i = j + 1
                    continue
            i += 1
        return pairs

    def _reward_breakdown(
        self, tool_calls: list[UspToolCall]
    ) -> dict[str, float]:
        if not tool_calls:
            return {}
        breakdown: dict[str, float] = {}
        for idx, tc in enumerate(tool_calls):
            key = f"tool_{idx}_{tc.name}"
            if _ERROR_PATTERNS.search(tc.output):
                breakdown[key] = 0.3
            elif tc.output:
                breakdown[key] = 0.8
            else:
                breakdown[key] = 0.5
        return breakdown
