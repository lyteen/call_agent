"""FROZEN intent contract — call-level policy.

These four were OPEN probes (P1–P4) until the user locked them on 2026-06-09.
They sit alongside ``test_call_bridge_intent.py`` as signed-off contract; do not
edit them to make code pass.

Locked decisions:
  P1=A  barge-in records only the spoken-so-far prefix
  P2=A  a brain error mid-call speaks a fallback and keeps the call alive
  P3=A  voice turns use the concise voice prompt profile, not the coding one
  P4=A  'latest user turn' = most recent USER message, skipping trailing
        tool/system/assistant messages
"""

from __future__ import annotations

import asyncio

import pytest

from harness.bindings import (
    build_session,
    committed_assistant_text,
    session_turn,
    stream_turn,
    trigger_barge_in,
    voice_call_agent_profile,
)
from harness.fakes import FakeBrain

pytestmark = pytest.mark.unit


async def _collect(agen) -> list[str]:
    return [chunk async for chunk in agen]


class TestBargeInHistory:
    async def test_barge_in_records_only_what_was_spoken(self):
        """P1 — When the user interrupts, the assistant turn hermes keeps holds
        only the text actually spoken so far — not the unspoken tail."""
        brain = FakeBrain(script=["Hello ", "world ", "unspoken tail", None])
        session = build_session(brain)
        agen = stream_turn(session, [("user", "hi")])

        # Two chunks reach the voice pipeline = 'spoken'.
        spoken = [await agen.__anext__(), await agen.__anext__()]
        trigger_barge_in(session)
        async for _ in agen:  # drain whatever the bridge does after the cut
            pass

        committed = committed_assistant_text(session)
        assert committed == "".join(spoken)
        assert "unspoken tail" not in committed

    async def test_spoken_prefix_is_what_the_next_turn_remembers(self):
        """P1 × memory — the spoken-so-far prefix isn't just *recorded*, it is
        what the BRAIN carries into the next turn. After a barge-in, turn 2's
        history holds that prefix as the prior assistant message — not the
        unspoken tail hermes had drafted."""
        brain = FakeBrain(script=["Hello ", "world ", "unspoken tail", None])
        session = build_session(brain)
        agen = stream_turn(session, [("user", "hi")])

        spoken = [await agen.__anext__(), await agen.__anext__()]
        trigger_barge_in(session)
        async for _ in agen:
            pass
        committed_turn1 = committed_assistant_text(session)  # spoken prefix of turn 1

        # Next turn: the brain must be handed only that prefix as the prior
        # assistant message.
        await _collect(stream_turn(session, [("user", "go on")]))
        turn2_history = brain.received_histories[-1]
        assistant_text = " ".join(
            m.get("content", "") for m in turn2_history if m.get("role") == "assistant"
        )
        assert assistant_text == committed_turn1
        assert "unspoken tail" not in assistant_text


class TestErrorRecovery:
    async def test_brain_error_speaks_fallback_and_keeps_the_call_alive(self):
        """P2 — A brain crash mid-call doesn't drop the call: it speaks a short
        fallback line and the next turn works normally."""
        state = {"n": 0}

        def flaky(brain, message, cb):
            state["n"] += 1
            if state["n"] == 1:
                raise RuntimeError("tool crashed")
            cb("recovered")
            cb(None)
            return "recovered"

        brain = FakeBrain(on_chat=flaky)
        session = build_session(brain)

        first = await session_turn(session, [("user", "hi")])
        assert first.spoke_fallback is True
        assert first.session_alive is True

        second = await session_turn(session, [("user", "still there?")])
        assert second.chunks == ["recovered"]  # call survived; normal turn works


class TestVoiceProfile:
    def test_voice_call_builds_the_concise_voice_profile(self):
        """P3 — A voice call configures the brain with the concise, no-markdown
        voice profile, not hermes' full coding-agent profile."""
        assert voice_call_agent_profile() == "voice"


class TestLatestTurnExtraction:
    async def test_most_recent_user_message_is_used_when_last_message_is_not_user(self):
        """P4 — 'Latest user turn' means the most recent USER utterance; trailing
        tool/system/assistant messages in the context are skipped over."""
        brain = FakeBrain(script=["ok", None])
        session = build_session(brain)
        history = [
            ("user", "book a table"),
            ("assistant", "for how many?"),
            ("user", "four people"),
            ("tool", "calendar_check: free"),   # last message is NOT from the user
        ]
        await _collect(stream_turn(session, history))
        assert brain.received_messages[-1] == "four people"


class TestBlankTranscript:
    async def test_blank_transcript_is_dropped_without_calling_the_brain(self):
        """P7 (DEFAULTED, generalized from P4 — veto if wrong) — an empty or
        whitespace-only transcript is skipped entirely: the brain is never
        invoked, so no turn is wasted on silence/hallucination."""
        brain = FakeBrain(script=["ok", None])
        session = build_session(brain)
        await _collect(stream_turn(session, [("user", "   ")]))
        assert brain.received_messages == []
