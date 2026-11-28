from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from urllib.request import Request, urlopen


@dataclass
class PreflightCheck:
    name: str
    passed: bool
    expected: str
    actual: str
    reason: str = ""


@dataclass
class PreflightReport:
    model: str
    endpoint: str
    checks: list[PreflightCheck] = field(default_factory=list)
    passed: int = 0
    total: int = 0
    recommendation: str = ""  # "proceed" | "warn" | "abort"


# -------------------------------------------------------------------
# LLM helper (urllib, same pattern as IntentLabeler._call_llm)
# -------------------------------------------------------------------

def _call_llm(
    endpoint: str,
    model: str,
    prompt: str,
    max_tokens: int = 512,
) -> str:
    # High default: thinking models (GLM, o1) use 200+ internal
    # tokens before producing visible content.
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": max_tokens},
    }).encode()
    req = Request(
        f"{endpoint}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        return data.get("message", {}).get("content", "").strip()
    except Exception:  # noqa: BLE001
        return ""


# -------------------------------------------------------------------
# Individual checks
# -------------------------------------------------------------------

_FILE_PATH_RE = re.compile(
    r"[a-zA-Z0-9_/\\]+\.[a-z]{1,4}(?:/|\\|$)"
    r"|[a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_]*\("
)


def _check_label_format(endpoint: str, model: str) -> PreflightCheck:
    prompt = (
        "These prompts share an intent:\n"
        "1. fix the auth bug\n"
        "2. patch login issue\n"
        "3. repair authentication\n"
        "Reply with ONLY 3-5 words."
    )
    raw = _call_llm(endpoint, model, prompt, max_tokens=512)
    words = raw.split()
    ok = 1 <= len(words) <= 7 and not any(
        c in raw for c in ".!?;:"
    )
    return PreflightCheck(
        name="label_format",
        passed=ok,
        expected="1-7 words, no punctuation",
        actual=raw or "(empty)",
        reason="" if ok else "response too long or contains punctuation",
    )


def _check_summary_format(endpoint: str, model: str) -> PreflightCheck:
    prompt = (
        "BAD summary: 'Changed line 42 in src/auth.py to fix the "
        "validate_token call'\n"
        "GOOD summary: 'Ensure auth tokens are validated before "
        "granting access'\n\n"
        "Now summarize this change in 1-3 generic sentences "
        "(no file paths, no variable names):\n"
        "'Refactored src/handlers/login.py so the _check_session "
        "helper returns early when the JWT is expired.'"
    )
    raw = _call_llm(endpoint, model, prompt, max_tokens=512)
    if not raw:
        return PreflightCheck(
            name="summary_format",
            passed=False,
            expected="1-3 sentences, no paths/vars",
            actual="(empty)",
            reason="empty response",
        )
    has_path = bool(re.search(r"[a-zA-Z0-9_/\\]+\.[a-z]{1,4}", raw))
    sentences = [s.strip() for s in re.split(r"[.!?]+", raw) if s.strip()]
    ok = 1 <= len(sentences) <= 4 and not has_path
    return PreflightCheck(
        name="summary_format",
        passed=ok,
        expected="1-3 sentences, no paths/vars",
        actual=raw,
        reason="" if ok else "contains paths or wrong length",
    )


def _check_numbered_batch(endpoint: str, model: str) -> PreflightCheck:
    prompt = (
        "Label each group in <30 words. Reply ONLY with numbered "
        "lines:\n"
        "Group 1: fix auth, patch login, repair session\n"
        "Group 2: add dark mode, implement theme toggle\n"
        "Group 3: speed up query, optimize database call\n"
    )
    raw = _call_llm(endpoint, model, prompt, max_tokens=512)
    lines = [
        ln.strip()
        for ln in raw.strip().splitlines()
        if re.match(r"^\d+\.", ln.strip())
    ]
    ok = len(lines) == 3 and all(len(ln.split()) < 30 for ln in lines)
    return PreflightCheck(
        name="numbered_batch",
        passed=ok,
        expected="exactly 3 numbered lines, each <30 words",
        actual=raw or "(empty)",
        reason="" if ok else f"got {len(lines)} numbered lines",
    )


def _check_json_compliance(endpoint: str, model: str) -> PreflightCheck:
    prompt = 'Reply with ONLY JSON: {"score": N} where N is 1-5.'
    raw = _call_llm(endpoint, model, prompt, max_tokens=512)
    ok = False
    try:
        parsed = json.loads(raw)
        ok = "score" in parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return PreflightCheck(
        name="json_compliance",
        passed=ok,
        expected='valid JSON with "score" key',
        actual=raw or "(empty)",
        reason="" if ok else "invalid JSON or missing score key",
    )


def _check_conciseness(endpoint: str, model: str) -> PreflightCheck:
    paragraph = (
        "The authentication system currently validates tokens by "
        "checking the expiration timestamp and verifying the "
        "signature against the stored public key, but it does not "
        "check whether the token has been revoked in the database."
    )
    prompt = f"Summarize in under 10 words: {paragraph}"
    raw = _call_llm(endpoint, model, prompt, max_tokens=512)
    word_count = len(raw.split())
    ok = 1 <= word_count <= 12
    return PreflightCheck(
        name="conciseness",
        passed=ok,
        expected="<=12 words",
        actual=raw or "(empty)",
        reason="" if ok else f"got {word_count} words",
    )


# -------------------------------------------------------------------
# Runner
# -------------------------------------------------------------------

_CHECKS = [
    _check_label_format,
    _check_summary_format,
    _check_numbered_batch,
    _check_json_compliance,
    _check_conciseness,
]


def run_preflight(
    endpoint: str = "http://localhost:11434",
    model: str = "qwen3-coder:latest",
) -> PreflightReport:
    """Run 5 preflight checks against the model."""
    checks = [fn(endpoint, model) for fn in _CHECKS]
    passed = sum(1 for c in checks if c.passed)
    total = len(checks)
    if passed == total:
        rec = "proceed"
    elif passed >= 3:
        rec = "warn"
    else:
        rec = "abort"
    return PreflightReport(
        model=model,
        endpoint=endpoint,
        checks=checks,
        passed=passed,
        total=total,
        recommendation=rec,
    )


# -------------------------------------------------------------------
# Output
# -------------------------------------------------------------------

def format_report(report: PreflightReport) -> str:
    lines = [
        f"Preflight Report: {report.model} @ {report.endpoint}",
        (
            f"Result: {report.passed}/{report.total} — "
            f"{report.recommendation.upper()}"
        ),
        "",
    ]
    for c in report.checks:
        tag = "PASS" if c.passed else "FAIL"
        lines.append(f"  [{tag}] {c.name}")
        if not c.passed:
            lines.append(f"         expected: {c.expected}")
            lines.append(f"         actual:   {c.actual[:80]}")
            if c.reason:
                lines.append(f"         reason:   {c.reason}")
    return "\n".join(lines)


def save_report(report: PreflightReport, path: str) -> None:
    with open(path, "w") as f:
        json.dump(asdict(report), f, indent=2)
