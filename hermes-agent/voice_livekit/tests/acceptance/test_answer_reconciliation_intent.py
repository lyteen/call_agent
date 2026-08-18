"""FROZEN intent contract — the final-answer reconciliation safety net.

Real-call failure (2026-06-12, turns-sbx-…jsonl): on a post-tool turn the brain
recorded its final answer in the returned message thread but NEVER streamed it to
us via stream_delta_callback — so the brain "thought" it replied while the caller
heard dead air. (Diagnosed as a hermes streaming quirk on the post-tool answer,
NOT LiveKit: the answer simply never reached the one channel we speak from.)

The brain still hands back the WHOLE thread, so the fix is mechanism-independent:
compare what actually reached the TTS against the brain's final answer and speak
the unspoken remainder. This freezes that decision: given (streamed-so-far,
returned messages, barge-in?), what — if anything — must be spoken now. Do NOT
edit this file to make code pass — a failure means the recovery rule changed
(re-confirm with the user).
"""

from __future__ import annotations

import pytest

from harness.bindings import reconcile_answer

pytestmark = [pytest.mark.unit]


def _assistant(content, tool_calls=None):
    m = {"role": "assistant", "content": content}
    if tool_calls:
        m["tool_calls"] = tool_calls
    return m


# A post-tool thread: search → tool result → read → tool result → final answer.
ANSWER = "嗯，我在你的 inbox 里找到了很完整的 Redis 学习资料，你想发哪一篇上微信？"


def _post_tool_thread(final=ANSWER):
    return [
        {"role": "user", "content": "上一个 redis 讨论的内容"},
        _assistant("", tool_calls=[{"id": "c1", "function": {"name": "session_search"}}]),
        {"role": "tool", "tool_call_id": "c1", "content": "{...}"},
        _assistant("", tool_calls=[{"id": "c2", "function": {"name": "read_file"}}]),
        {"role": "tool", "tool_call_id": "c2", "content": "{...}"},
        _assistant(final),
    ]


class TestRecoversTheMissedAnswer:
    def test_nothing_streamed_but_a_final_answer_exists_recovers_it_whole(self):
        """The exact bug — spoken='' while the thread holds the answer → speak the
        whole answer."""
        assert reconcile_answer(streamed="", messages=_post_tool_thread()) == ANSWER

    def test_only_a_prefix_streamed_recovers_just_the_tail(self):
        """If the stream was cut partway, only the unspoken tail is recovered (no
        re-speaking what was already heard)."""
        prefix = ANSWER[:8]
        assert reconcile_answer(streamed=prefix, messages=_post_tool_thread()) == ANSWER[8:]

    def test_the_recovered_text_is_the_last_answer_not_an_earlier_preamble(self):
        """Recovery targets the FINAL assistant answer, not an earlier 'let me
        look…' preamble that was streamed during the tool phase."""
        thread = [
            {"role": "user", "content": "查一下"},
            _assistant("我找找看。", tool_calls=[{"id": "c1", "function": {"name": "search_files"}}]),
            {"role": "tool", "tool_call_id": "c1", "content": "{...}"},
            _assistant(ANSWER),
        ]
        # the preamble was streamed; the final answer was not
        assert reconcile_answer(streamed="我找找看。", messages=thread) == ANSWER


class TestNoOpWhenItShouldStaySilent:
    def test_a_fully_streamed_answer_recovers_nothing(self):
        """Normal turn — the answer already reached the TTS → no double-speak."""
        assert reconcile_answer(streamed=ANSWER, messages=_post_tool_thread()) == ""

    def test_whitespace_or_think_reflow_does_not_trigger_a_double_speak(self):
        """A reflowed/think-stripped stream that still carries the whole answer is
        recognised as delivered (compared whitespace- and <think>-insensitively)."""
        streamed = "<think>reasoning…</think>\n\n" + ANSWER.replace("，", "，\n")
        assert reconcile_answer(streamed=streamed, messages=_post_tool_thread()) == ""

    def test_barge_in_recovers_nothing(self):
        """If the user cut the turn, the unspoken tail is NOT resurrected."""
        assert reconcile_answer(streamed="", messages=_post_tool_thread(), barged_in=True) == ""

    def test_a_turn_with_no_final_assistant_answer_recovers_nothing(self):
        """A turn that ends on a tool (no assistant content) has nothing to speak."""
        thread = [
            {"role": "user", "content": "做点事"},
            _assistant("", tool_calls=[{"id": "c1", "function": {"name": "kanban_create"}}]),
            {"role": "tool", "tool_call_id": "c1", "content": "{...}"},
        ]
        assert reconcile_answer(streamed="", messages=thread) == ""
