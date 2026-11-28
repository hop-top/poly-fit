"""Intent clustering and variant ranking for USP session traces."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .prompt_templates import PromptTemplate, get_template
from .tracer import TraceRecord

_STOP_WORDS = frozenset(
    ["a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have", "has", "had", "i", "me", "my", "you", "your", "he", "she", "it", "we", "they", "to", "of", "in", "for", "on", "with", "at", "by", "from", "how", "what", "when", "where", "which", "who", "whom", "this", "that", "these", "those", "and", "but", "or", "so", "if", "not", "no", "can", "could", "will", "would", "should", "may", "might", "shall", "just", "about", "up", "out", "into", "then", "than", "very", "too", "also", "over", "after", "before", "between", "each", "all", "both", "few", "more", "most", "some", "such", "only", "same", "please", "help", "need", "want", "like", "here", "there", "let", "lets", "get", "got", "make", "made", "using", "used", "use", "now", "still", "already", "yet", "again", "back", "going", "went", "done", "doing", "thing", "things", "way", "much", "many", "well", "even", "new", "old", "first", "last", "next", "try", "tried", "sure", "okay", "right", "yes", "yeah", "looks", "see", "look", "looking", "check", "run", "running", "file", "files", "code"]
)

# PII patterns: emails, UUIDs, hex hashes, absolute paths, IPs, tokens
_PII_PATTERNS = [
    re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z]{2,}"),
    re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
               re.IGNORECASE),
    re.compile(r"[0-9a-f]{32,}", re.IGNORECASE),
    re.compile(r"/(?:Users|home|tmp|var|private)/\S+"),
    re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
    re.compile(r"(?:sk|hf|ghp|gho|pip|npm)[-_][a-zA-Z0-9]{20,}"),
    re.compile(r"sha256-[a-f0-9]{40,}"),
]

_ERROR_PATTERNS = re.compile(
    r"(?:error|exception|traceback|failed|failure|panic|fatal)",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[a-z][a-z0-9_]+")


_XML_TAG_RE = re.compile(r"<[^>]+>")
_HEX_TOKEN_RE = re.compile(r"\b[0-9a-f]{8,}\b")
_CALL_ID_RE = re.compile(r"\bcall_[a-z0-9]+\b")
_AGENT_ID_RE = re.compile(r"\bagent-[a-z0-9]+\b")


def _strip_noise(text: str) -> str:
    text = _XML_TAG_RE.sub(" ", text)
    for pat in _PII_PATTERNS:
        text = pat.sub(" ", text)
    text = _HEX_TOKEN_RE.sub(" ", text)
    text = _CALL_ID_RE.sub(" ", text)
    text = _AGENT_ID_RE.sub(" ", text)
    return text


def _first_meaningful_line(text: str) -> str:
    """Extract first non-empty, non-XML line from prompt."""
    clean = _strip_noise(text)
    for line in clean.split("\n"):
        line = line.strip()
        if line and len(line) > 5 and not line.startswith(("#", "//", "<!--")):
            return line[:200]
    return clean[:200]


def _extract_key_tokens(prompt: str) -> frozenset[str]:
    clean = _strip_noise(prompt.lower())
    words = _WORD_RE.findall(clean)
    return frozenset(w for w in words if w not in _STOP_WORDS and len(w) > 2)


def _cluster_key(record: TraceRecord) -> str:
    first = _first_meaningful_line(record.prompt)
    tokens = _extract_key_tokens(first)
    parts = sorted(tokens)
    return "|".join(parts) if parts else "__empty__"


@dataclass(frozen=True)
class ScoredVariant:
    record: TraceRecord
    score: float
    is_best: bool
    scores_breakdown: dict[str, float]


class IntentClusterer:
    """Groups TraceRecords by normalized intent key."""

    def __init__(self, labeler: IntentLabeler | None = None) -> None:
        self._labeler = labeler

    def cluster(self, records: list[TraceRecord]) -> dict[str, list[TraceRecord]]:
        clusters: dict[str, list[TraceRecord]] = {}
        for rec in records:
            key = _cluster_key(rec)
            clusters.setdefault(key, []).append(rec)

        if self._labeler is None:
            return clusters

        # Re-key clusters with LLM-generated labels (batched)
        to_label = {k: recs for k, recs in clusters.items()
                    if k != "__empty__"}
        labels = self._labeler.label_batch(to_label)

        labeled: dict[str, list[TraceRecord]] = {}
        if "__empty__" in clusters:
            labeled["__empty__"] = clusters["__empty__"]
        for key, recs in to_label.items():
            lbl = labels.get(key, key)
            labeled.setdefault(lbl, []).extend(recs)
        return labeled


class IntentLabeler:
    """Generates short intent labels from sample prompts via LLM."""

    def __init__(
        self,
        endpoint: str = "http://localhost:11434",
        model: str = "qwen3-coder:latest",
        template: PromptTemplate | None = None,
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._model = model
        self._template = template or get_template(model)

    def label(self, sample_prompts: list[str]) -> str:

        joined = "\n---\n".join(s[:200] for s in sample_prompts)
        prompt = self._template.label_intent.format(prompts=joined)
        overhead = self._template.token_overhead
        return self._call_llm(prompt, max_tokens=20 + overhead)

    def label_batch(
        self,
        clusters: dict[str, list[TraceRecord]],
        batch_size: int = 10,
    ) -> dict[str, str]:
        """Label multiple clusters. Uses single calls for reliability."""
        results: dict[str, str] = {}
        for key, recs in clusters.items():
            samples = [_first_meaningful_line(r.prompt) for r in recs[:3]]
            lbl = self.label(samples)
            results[key] = lbl if lbl else key
        return results

    def _call_llm(self, prompt: str, max_tokens: int = 20) -> str:
        import json
        from urllib.request import Request, urlopen

        payload = json.dumps({
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": max_tokens},
        }).encode()
        req = Request(
            f"{self._endpoint}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
            raw = data.get("message", {}).get("content", "").strip()
            label = re.sub(r"[^a-z0-9 \n]", "", raw.lower()).strip()
            words = label.split()[:5]
            return " ".join(words) if words else ""
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _parse_batch_response(
        raw: str, expected: int,
    ) -> dict[int, str]:
        """Parse numbered label response into index→label dict."""
        results: dict[int, str] = {}
        for line in raw.strip().split("\n"):
            line = line.strip()
            match = re.match(r"(\d+)\.\s*(.+)", line)
            if match:
                idx = int(match.group(1)) - 1
                label = re.sub(r"[^a-z0-9 ]", "",
                               match.group(2).lower()).strip()
                words = label.split()[:5]
                if words and idx < expected:
                    results[idx] = " ".join(words)
        return results


class VariantRanker:
    """Scores and ranks variants within an intent cluster."""

    def __init__(
        self,
        *,
        w_reward: float = 0.4,
        w_tool_eff: float = 0.2,
        w_error: float = 0.2,
        w_output: float = 0.2,
    ) -> None:
        self._weights = {
            "reward": w_reward,
            "tool_efficiency": w_tool_eff,
            "error": w_error,
            "output_quality": w_output,
        }

    def rank(self, cluster: list[TraceRecord]) -> list[ScoredVariant]:
        scored: list[tuple[float, dict[str, float], TraceRecord]] = []
        for rec in cluster:
            breakdown = self._score_record(rec)
            total = sum(
                breakdown[k] * self._weights[k] for k in self._weights
            )
            scored.append((total, breakdown, rec))

        scored.sort(key=lambda t: t[0], reverse=True)

        result: list[ScoredVariant] = []
        for idx, (total, breakdown, rec) in enumerate(scored):
            result.append(
                ScoredVariant(
                    record=rec,
                    score=total,
                    is_best=(idx == 0),
                    scores_breakdown=breakdown,
                )
            )
        return result

    def _score_record(self, rec: TraceRecord) -> dict[str, float]:
        return {
            "reward": self._reward_score(rec),
            "tool_efficiency": self._tool_efficiency(rec),
            "error": self._error_score(rec),
            "output_quality": self._output_quality(rec),
        }

    @staticmethod
    def _reward_score(rec: TraceRecord) -> float:
        if rec.reward_score is not None:
            return max(0.0, min(1.0, rec.reward_score))
        return 0.5

    @staticmethod
    def _tool_efficiency(rec: TraceRecord) -> float:
        count = rec.metadata.get("tool_call_count")
        if count is None:
            return 0.5
        if count <= 0:
            return 0.5
        # fewer calls = higher score; caps at 1 call = 1.0, 20+ = 0.1
        return max(0.1, 1.0 - (count - 1) * 0.05)

    @staticmethod
    def _error_score(rec: TraceRecord) -> float:
        if not rec.frontier_output:
            return 0.3
        matches = _ERROR_PATTERNS.findall(rec.frontier_output)
        if not matches:
            return 1.0
        return max(0.0, 1.0 - len(matches) * 0.25)

    @staticmethod
    def _output_quality(rec: TraceRecord) -> float:
        if not rec.frontier_output:
            return 0.0
        length = len(rec.frontier_output)
        if length < 5:
            return 0.3
        return min(1.0, 0.5 + length / 500)
