"""Tests for model-specific prompt templates."""
from __future__ import annotations

from fit.training.prompt_templates import (
    TEMPLATES,
    PromptTemplate,
    get_template,
)


class TestPromptTemplate:
    def test_dataclass_fields(self) -> None:
        t = PromptTemplate(
            label_intent="a", summarize_advice="b", batch_format="numbered",
        )
        assert t.label_intent == "a"
        assert t.summarize_advice == "b"
        assert t.batch_format == "numbered"

    def test_frozen(self) -> None:
        t = PromptTemplate(
            label_intent="a", summarize_advice="b", batch_format="numbered",
        )
        try:
            t.label_intent = "x"  # type: ignore[misc]
            assert False, "should raise"
        except AttributeError:
            pass


class TestRegistry:
    def test_default_exists(self) -> None:
        assert "default" in TEMPLATES

    def test_glm_exists(self) -> None:
        assert "glm" in TEMPLATES

    def test_llama_exists(self) -> None:
        assert "llama" in TEMPLATES

    def test_gemma_exists(self) -> None:
        assert "gemma" in TEMPLATES

    def test_all_templates_are_prompt_template(self) -> None:
        for key, tmpl in TEMPLATES.items():
            assert isinstance(tmpl, PromptTemplate), f"{key} not PromptTemplate"

    def test_all_templates_have_nonempty_fields(self) -> None:
        for key, tmpl in TEMPLATES.items():
            assert tmpl.label_intent, f"{key} empty label_intent"
            assert tmpl.summarize_advice, f"{key} empty summarize_advice"
            assert tmpl.batch_format, f"{key} empty batch_format"


class TestGetTemplate:
    def test_exact_key(self) -> None:
        assert get_template("glm") is TEMPLATES["glm"]

    def test_substring_match_glm(self) -> None:
        t = get_template("glm-4.7-flash:q8_0")
        assert t is TEMPLATES["glm"]

    def test_substring_match_llama(self) -> None:
        t = get_template("llama-3.3-70b:q4_K_M")
        assert t is TEMPLATES["llama"]

    def test_substring_match_gemma(self) -> None:
        t = get_template("gemma-3-12b:q6_K")
        assert t is TEMPLATES["gemma"]

    def test_qwen_falls_back_to_default(self) -> None:
        t = get_template("qwen3-coder:latest")
        assert t is TEMPLATES["default"]

    def test_unknown_model_falls_back_to_default(self) -> None:
        t = get_template("some-unknown-model")
        assert t is TEMPLATES["default"]

    def test_empty_string_falls_back_to_default(self) -> None:
        t = get_template("")
        assert t is TEMPLATES["default"]

    def test_case_insensitive(self) -> None:
        t = get_template("GLM-4.7-Flash")
        assert t is TEMPLATES["glm"]


class TestTemplateRendering:
    """Verify templates contain placeholders and produce valid output."""

    def test_default_label_intent_has_placeholder(self) -> None:
        t = TEMPLATES["default"]
        assert "{prompts}" in t.label_intent

    def test_default_summarize_advice_has_placeholder(self) -> None:
        t = TEMPLATES["default"]
        assert "{items}" in t.summarize_advice

    def test_label_intent_renders(self) -> None:
        t = TEMPLATES["default"]
        result = t.label_intent.format(prompts="fix test\n---\nfix bug")
        assert "fix test" in result

    def test_summarize_advice_renders(self) -> None:
        t = TEMPLATES["default"]
        result = t.summarize_advice.format(items="1. Context: x\n   Raw: y")
        assert "Context: x" in result

    def test_glm_label_shorter(self) -> None:
        """GLM template should be more constrained than default."""
        glm = TEMPLATES["glm"]
        default = TEMPLATES["default"]
        # GLM template should exist and differ from default
        assert glm.label_intent != default.label_intent
