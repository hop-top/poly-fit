"""Tests for fit.training.session_reward — USP-based heuristic rewards."""
from __future__ import annotations

import pytest

from fit.training.session_reward import (
    CompositeSessionReward,
    ConversationFlowReward,
    EditQualityReward,
    SessionOutcomeReward,
    ToolSuccessReward,
)


class TestToolSuccessReward:
    def test_all_tools_succeed(self) -> None:
        fn = ToolSuccessReward()
        output = "tool output: success\ntool output: done"
        ctx = '{"tool_results": [{"ok": true}, {"ok": true}]}'
        assert fn(ctx, "", output) == pytest.approx(0.9)

    def test_some_failures(self) -> None:
        fn = ToolSuccessReward()
        ctx = '{"tool_results": [{"ok": true}, {"ok": false}]}'
        score = fn(ctx, "", "partial")
        assert 0.0 < score < 0.9

    def test_no_tool_calls_neutral(self) -> None:
        fn = ToolSuccessReward()
        score = fn("{}", "", "just text")
        assert score == pytest.approx(0.5)

    def test_all_failures(self) -> None:
        fn = ToolSuccessReward()
        ctx = '{"tool_results": [{"ok": false}, {"ok": false}]}'
        score = fn(ctx, "", "errors")
        assert score < 0.5

    def test_malformed_context_neutral(self) -> None:
        fn = ToolSuccessReward()
        assert fn("not json", "", "output") == pytest.approx(0.5)


class TestEditQualityReward:
    def test_has_diff_pattern(self) -> None:
        fn = EditQualityReward()
        output = "--- a/file.py\n+++ b/file.py\n@@ -1,3 +1,4 @@\n+new line"
        score = fn("", "", output)
        assert score > 0.5

    def test_has_edit_pattern(self) -> None:
        fn = EditQualityReward()
        output = 'Edit(file="src/main.py", old="foo", new="bar")'
        score = fn("", "", output)
        assert score > 0.5

    def test_syntax_error_penalized(self) -> None:
        fn = EditQualityReward()
        output = "SyntaxError: unexpected indent\nFile 'test.py', line 5"
        score = fn("", "", output)
        assert score < 0.5

    def test_no_edit_patterns_neutral(self) -> None:
        fn = EditQualityReward()
        assert fn("", "", "just explaining something") == pytest.approx(0.5)

    def test_empty_output(self) -> None:
        fn = EditQualityReward()
        assert fn("", "", "") == pytest.approx(0.3)


class TestConversationFlowReward:
    def test_direct_answer_high(self) -> None:
        fn = ConversationFlowReward()
        output = "The answer is 42."
        score = fn("", "", output)
        assert score >= 0.5

    def test_retry_loop_low(self) -> None:
        fn = ConversationFlowReward()
        output = (
            "Let me try again. Sorry, that didn't work. "
            "Let me retry. One more attempt."
        )
        score = fn("", "", output)
        assert score < 0.7

    def test_reask_low(self) -> None:
        fn = ConversationFlowReward()
        output = "Could you clarify? I'm not sure what you mean. Can you rephrase?"
        score = fn("", "", output)
        assert score < 0.7

    def test_empty_output_low(self) -> None:
        fn = ConversationFlowReward()
        assert fn("", "", "") < 0.5


class TestSessionOutcomeReward:
    def test_positive_signals(self) -> None:
        fn = SessionOutcomeReward()
        output = "You're welcome! Glad I could help. Thanks for the feedback."
        score = fn("", "", output)
        assert score > 0.7

    def test_abandoned_signals(self) -> None:
        fn = SessionOutcomeReward()
        output = "I'll stop here, the task seems incomplete."
        score = fn("", "", output)
        assert score < 0.7

    def test_neutral_output(self) -> None:
        fn = SessionOutcomeReward()
        score = fn("", "", "Here is the code change.")
        assert 0.3 <= score <= 0.7


class TestCompositeSessionReward:
    def test_weighted_average(self) -> None:
        fn1 = ToolSuccessReward()
        fn2 = EditQualityReward()
        comp = CompositeSessionReward([(fn1, 1.0), (fn2, 1.0)])
        score = comp("{}", "", "just text")
        assert 0.0 <= score <= 1.0

    def test_single_fn(self) -> None:
        fn = ToolSuccessReward()
        comp = CompositeSessionReward([(fn, 1.0)])
        assert comp("{}", "", "text") == pytest.approx(0.5)

    def test_weights_normalized(self) -> None:
        fn1 = ToolSuccessReward()
        fn2 = ToolSuccessReward()
        c1 = CompositeSessionReward([(fn1, 1.0), (fn2, 1.0)])
        c2 = CompositeSessionReward([(fn1, 5.0), (fn2, 5.0)])
        assert c1("{}", "", "text") == pytest.approx(c2("{}", "", "text"))

    def test_empty_fns_raises(self) -> None:
        with pytest.raises(ValueError):
            CompositeSessionReward([])

    def test_is_reward_fn(self) -> None:
        from fit.training.reward_fn import RewardFn
        comp = CompositeSessionReward([(ToolSuccessReward(), 1.0)])
        assert isinstance(comp, RewardFn)
