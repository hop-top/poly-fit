"""Model-specific prompt templates for intent labeling and advice summarization."""
from __future__ import annotations

from dataclasses import dataclass

_SUMMARIZE_EXAMPLES = (
    "Examples of BAD → GOOD transformations:\n"
    "BAD: 'Complete the GitHub Review Ingester feature'\n"
    "GOOD: 'Read all PR comments before starting fixes. "
    "Write a failing test for each issue before implementing.'\n\n"
    "BAD: 'Fix the bug in auth.py line 42'\n"
    "GOOD: 'When fixing auth bugs, verify token expiry "
    "and session handling edge cases first.'\n\n"
    "BAD: 'Run npm install in the ts directory'\n"
    "GOOD: 'When dependency resolution fails, delete "
    "node_modules and lockfile, then reinstall fresh.'\n\n"
    "BAD: 'Merge branch feature-x into main'\n"
    "GOOD: 'Before merging, run the full test suite locally. "
    "Never push untested code to iterate via CI.'\n\n"
    "BAD: 'Read the tracer.py file'\n"
    "GOOD: 'Before modifying any module, read its existing "
    "code and tests first. Understand before changing.'\n\n"
    "BAD: 'Use git checkout to switch branches'\n"
    "GOOD: 'Use worktrees for feature isolation instead of "
    "branch switching. Avoids stash/unstash complexity.'\n\n"
    "BAD: 'Added 3 test cases for the parser'\n"
    "GOOD: 'Write failing tests FIRST that define expected "
    "behavior, then implement until green.'\n\n"
    "BAD: 'Called the Anthropic API with the prompt'\n"
    "GOOD: 'When integrating LLM providers, use the adapter "
    "pattern. Never couple business logic to a specific API.'\n\n"
    "BAD: 'Updated the Makefile with new target'\n"
    "GOOD: 'Every new command or feature needs a corresponding "
    "Makefile target. Build should be one command.'\n\n"
    "BAD: 'Deployed to staging via SSH'\n"
    "GOOD: 'Automate deployments via CI. Manual deploys are "
    "error-prone and unreproducible.'\n\n"
    "BAD: 'Reviewed PR #42 comments'\n"
    "GOOD: 'For PR reviews: validate claims by writing a "
    "failing test first. Push back on architectural changes "
    "if confidence is high. Create tracking items for "
    "out-of-scope suggestions.'\n\n"
    "BAD: 'Fixed the timeout by increasing to 60s'\n"
    "GOOD: 'When facing timeouts, investigate root cause "
    "before increasing limits. The timeout is a symptom.'\n\n"
    "BAD: 'Ran pytest on test_tracer.py'\n"
    "GOOD: 'Run specific test files, not blanket test "
    "suites. Faster feedback, clearer signal.'\n\n"
    "BAD: 'Created a new React component'\n"
    "GOOD: 'Check for existing components before creating "
    "new ones. Reuse > reinvent.'\n\n"
    "BAD: 'Refactored the database query'\n"
    "GOOD: 'When optimizing queries, measure before and "
    "after. Profile first, optimize second.'\n\n"
    "BAD: 'Added error handling for null pointer'\n"
    "GOOD: 'Only validate at system boundaries. Trust "
    "internal code and framework guarantees.'\n\n"
    "BAD: 'Split the 800-line file into modules'\n"
    "GOOD: 'Keep files under 500 LOC. When a file grows "
    "beyond that, split by responsibility.'\n\n"
    "BAD: 'Used subprocess to call the CLI tool'\n"
    "GOOD: 'Prefer library imports over subprocess calls. "
    "Subprocess is fragile, untyped, and slow.'\n\n"
    "BAD: 'Committed with message fix: stuff'\n"
    "GOOD: 'Use conventional commits. The message should "
    "explain WHY, not WHAT. The diff shows what changed.'\n\n"
    "BAD: 'Handled the race condition with a sleep'\n"
    "GOOD: 'Never use sleep to fix race conditions. Use "
    "proper synchronization: locks, queues, or event-driven "
    "patterns.'\n"
)


@dataclass(frozen=True)
class PromptTemplate:
    label_intent: str
    summarize_advice: str
    batch_format: str  # "numbered" or "json"
    token_overhead: int = 0  # extra tokens for thinking models (GLM, o1)


TEMPLATES: dict[str, PromptTemplate] = {
    "default": PromptTemplate(
        label_intent=(
            "These prompts share a common coding intent:\n"
            "{prompts}\n\n"
            "What is the common intent? Reply with ONLY 3-5 "
            "lowercase words, no explanation. Example: "
            "'fix failing unit test'"
        ),
        summarize_advice=(
            "For each item below, extract a GENERAL reusable lesson "
            "that applies to ANY similar situation — not the specific "
            "case shown. Write a rule an advisor would give to ANY "
            "developer facing the same TYPE of task. May be multi-line "
            "if the lesson warrants it.\n\n"
            + _SUMMARIZE_EXAMPLES + "\n"
            "Reply with ONLY numbered results matching the input "
            "items.\n\n{items}"
        ),
        batch_format="numbered",
    ),
    "glm": PromptTemplate(
        label_intent=(
            "Task: classify the coding intent of these prompts.\n"
            "Rules:\n"
            "- Output ONLY a label of 3-5 lowercase words\n"
            "- No explanation, no punctuation, no quotes\n\n"
            "{prompts}\n\n"
            "Label:"
        ),
        summarize_advice=(
            "Task: rewrite each item as a general reusable rule.\n"
            "Rules:\n"
            "- Output ONLY numbered lines matching input\n"
            "- Each line: a universal lesson, not the specific case\n"
            "- Keep each line under 200 characters\n\n"
            + _SUMMARIZE_EXAMPLES + "\n"
            "{items}\n\n"
            "Output:"
        ),
        batch_format="numbered",
        token_overhead=300,
    ),
    "llama": PromptTemplate(
        label_intent=(
            "[INST] Classify the common coding intent of these "
            "prompts in exactly 3-5 lowercase words. "
            "No explanation.\n\n"
            "{prompts}\n"
            "[/INST]"
        ),
        summarize_advice=(
            "[INST] For each numbered item, extract a general "
            "reusable lesson. Reply with ONLY numbered results.\n\n"
            + _SUMMARIZE_EXAMPLES + "\n"
            "{items}\n"
            "[/INST]"
        ),
        batch_format="numbered",
    ),
    "gemma": PromptTemplate(
        label_intent=(
            "<start_of_turn>user\n"
            "Classify the common coding intent of these prompts. "
            "Reply with ONLY 3-5 lowercase words.\n\n"
            "{prompts}\n"
            "<end_of_turn>\n"
            "<start_of_turn>model\n"
        ),
        summarize_advice=(
            "<start_of_turn>user\n"
            "For each item, extract a general reusable lesson. "
            "Reply with ONLY numbered results.\n\n"
            + _SUMMARIZE_EXAMPLES + "\n"
            "{items}\n"
            "<end_of_turn>\n"
            "<start_of_turn>model\n"
        ),
        batch_format="numbered",
    ),
}

# Ordered longest-first so "llama" doesn't shadow "llama-guard" etc.
_MATCH_ORDER = sorted(
    (k for k in TEMPLATES if k != "default"),
    key=len,
    reverse=True,
)


def get_template(model_name: str) -> PromptTemplate:
    """Match model name to template. Falls back to default."""
    lower = model_name.lower()
    for key in _MATCH_ORDER:
        if key in lower:
            return TEMPLATES[key]
    return TEMPLATES["default"]
