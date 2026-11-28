"""Distillation trainer — HttpAdvisor generates, LibraryAdvisor stores."""
from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field
from typing import Any

from ..adapters.base import Adapter
from ..types import Advice
from .dataset import FitDataset
from .library_advisor import AdviceEntry, LibraryAdvisor
from .variant_ranker import _extract_key_tokens

logger = logging.getLogger(__name__)


@dataclass
class DistillationConfig:
    candidates_per_context: int = 3
    min_reward_threshold: float = 0.3
    output_path: str = "./distilled-advisor.yaml"
    temperature_spread: float = 0.2
    max_context_chars: int = 2000


@dataclass
class DistillationResult:
    contexts_processed: int
    total_candidates: int
    entries_added: int
    avg_reward: float
    library: LibraryAdvisor
    rewards: list[float] = field(default_factory=list)


class DistillationTrainer:
    """Generates advice via an LLM adapter, scores it, keeps the best.

    The adapter (any fit Adapter — Anthropic, OpenAI, Ollama) acts
    as the teacher. The resulting LibraryAdvisor is the student.
    """

    def __init__(
        self,
        adapter: Adapter,
        config: DistillationConfig | None = None,
    ) -> None:
        self._adapter = adapter
        self._config = config or DistillationConfig()

    def train(self, dataset: FitDataset) -> DistillationResult:
        cfg = self._config
        all_rewards: list[float] = []
        best_per_intent: dict[str, AdviceEntry] = {}

        system = Advice(
            domain="coding",
            steering_text=(
                "You are a coding advisor. Given the context, generate "
                "a concise steering instruction (1-3 sentences) to help "
                "a frontier LLM. Focus on approach, constraints, pitfalls."
            ),
            confidence=1.0,
        )

        for i, example in enumerate(dataset):
            ctx = example.context[:cfg.max_context_chars]
            intent_key = "|".join(sorted(_extract_key_tokens(ctx)))
            if not intent_key:
                intent_key = f"ctx-{i}"

            candidates: list[tuple[str, float]] = []
            for c in range(cfg.candidates_per_context):
                try:
                    output, _meta = self._adapter.call(ctx, system)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"Adapter error on ctx {i}: {exc}")
                    continue
                advice_text = output.strip()
                reward = self._score_advice(advice_text, example)
                candidates.append((advice_text, reward))
                all_rewards.append(reward)
            if not candidates:
                continue

            best_text, best_reward = max(candidates, key=lambda x: x[1])

            if best_reward < cfg.min_reward_threshold:
                continue

            existing = best_per_intent.get(intent_key)
            if existing is None or best_reward > existing.score:
                best_per_intent[intent_key] = AdviceEntry(
                    intent=intent_key,
                    steering_text=best_text,
                    score=best_reward,
                    domain="coding",
                    variants_count=cfg.candidates_per_context,
                )

            if (i + 1) % 50 == 0:
                logger.info(
                    f"Distilled {i + 1}/{len(dataset)}: "
                    f"{len(best_per_intent)} entries"
                )

        library = LibraryAdvisor(list(best_per_intent.values()))
        library.save(cfg.output_path)

        avg = statistics.mean(all_rewards) if all_rewards else 0.0
        result = DistillationResult(
            contexts_processed=len(dataset),
            total_candidates=len(all_rewards),
            entries_added=len(best_per_intent),
            avg_reward=avg,
            library=library,
            rewards=all_rewards,
        )
        logger.info(
            f"Distillation complete: {result.entries_added} entries, "
            f"avg_reward={avg:.3f}"
        )
        return result

    def _score_advice(self, advice: str, example: Any) -> float:
        """Score generated advice against the training example."""
        if not advice:
            return 0.0
        score = 0.5  # base
        # Reward longer, more specific advice
        words = advice.split()
        if len(words) >= 5:
            score += 0.1
        if len(words) >= 15:
            score += 0.1
        # Penalize generic filler
        filler = {"sure", "certainly", "happy", "help", "please"}
        filler_count = sum(1 for w in words if w.lower() in filler)
        if filler_count > 2:
            score -= 0.2
        # Bonus for actionable keywords
        action = {"use", "avoid", "check", "ensure", "split", "test",
                  "validate", "handle", "consider", "implement"}
        action_count = sum(1 for w in words if w.lower() in action)
        score += min(action_count * 0.05, 0.2)
        return max(0.0, min(1.0, score))
