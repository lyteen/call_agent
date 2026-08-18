"""FROZEN intent contract — the HermesLLM ⇄ AIAgent bridge.

Each test name is a plain-language sentence the user signs off on. The bodies
talk only to the abstract roles in ``harness.bindings`` (``build_session``,
``stream_turn``, ``trigger_barge_in``) and the known-contract double
``harness.fakes.FakeBrain``. No real ``voice_livekit`` symbol appears here, so
these survive renames and data-flow churn — only ``harness/bindings.py`` changes
when the code lands.

Until the bindings are wired these are red/pending by design; their job now is
to be reviewed as the specification of the integration.

Locks these decisions from the proposal doc:
  D1 in-process bridge · D4 hermes owns history (latest turn only, one agent per
  call) · D5 tools run inside hermes · plus the streaming / barge-in / error
  fingerprints that a wrong-but-plausible adapter would fail.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from harness.bindings import (
    build_session,
    inject_filler,
    start_stream,
    stream_content,
    stream_turn,
    streamed_answer_text,
    trigger_barge_in,
)
from harness.fakes import FakeBrain, blocking_brain

pytestmark = pytest.mark.unit


async def _collect(agen) -> list[str]:
    return [chunk async for chunk in agen]


# ── Streaming the brain's deltas to the voice pipeline ──────────────────────

class TestDeltaStreaming:
    async def test_brain_deltas_become_voice_chunks_in_arrival_order(self):
        """Each text delta the brain emits surfaces as a voice chunk, in the
        same order it was produced (voice playback depends on token order)."""
        brain = FakeBrain(script=["Hello", " there", None])
        session = build_session(brain)
        chunks = await _collect(stream_turn(session, [("user", "hi")]))
        assert chunks == ["Hello", " there"]

    async def test_none_delta_marks_end_and_closes_the_stream(self):
        """The brain's ``None`` sentinel ends the turn — nothing is emitted
        after it and the stream closes cleanly."""
        brain = FakeBrain(script=["done", None])
        session = build_session(brain)
        chunks = await _collect(stream_turn(session, [("user", "hi")]))
        assert chunks == ["done"]

    async def test_stream_closes_when_brain_returns_even_without_a_sentinel(self):
        """If the brain returns from ``chat()`` without ever sending ``None``,
        the turn still ends — completion is tied to the call returning, not only
        to the sentinel."""
        brain = FakeBrain(script=["a", "b"])  # no trailing None
        session = build_session(brain)
        chunks = await _collect(stream_turn(session, [("user", "hi")]))
        assert chunks == ["a", "b"]

    async def test_first_chunk_surfaces_before_the_brain_finishes(self):
        """The bridge is streaming, not batch: a delta reaches the voice
        pipeline while the brain is still working — never buffered until the
        whole reply is done. (A batch adapter would deadlock this.)"""
        brain, entered, release = blocking_brain(["first", "rest"])
        session = build_session(brain)
        agen = stream_turn(session, [("user", "hi")])
        try:
            first = await asyncio.wait_for(agen.__anext__(), timeout=1.0)
            assert first == "first"
        finally:
            release.set()
        await _collect(agen)  # drain remainder


# ── History ownership (D4) ──────────────────────────────────────────────────

class TestHistoryOwnership:
    async def test_only_the_latest_user_turn_is_forwarded_as_the_message(self):
        """The adapter hands the brain only the newest user utterance as the
        ``message``. Multi-turn memory rides separately as structured history —
        and that history is hermes' OWN returned thread, never a replay of
        LiveKit's transcript (see proposal §5)."""
        brain = FakeBrain(script=["ok", None])
        session = build_session(brain)
        history = [
            ("system", "you are helpful"),
            ("user", "what's the weather"),
            ("assistant", "sunny"),
            ("user", "and tomorrow?"),
        ]
        await _collect(stream_turn(session, history))
        assert brain.received_messages == ["and tomorrow?"]
        # First turn of the call: LiveKit's earlier transcript is NOT threaded as
        # hermes history. Hermes' own thread is — and on turn 1 it is still empty.
        assert brain.received_histories == [[]]

    async def test_prior_turns_are_not_crammed_into_the_user_message(self):
        """Earlier text is never mushed into the user-message STRING — it rides
        as structured conversation_history, not a concatenated prompt."""
        brain = FakeBrain(script=["ok", None])
        session = build_session(brain)
        await _collect(stream_turn(session, [
            ("user", "remember 7"),
            ("assistant", "noted"),
            ("user", "what did I say"),
        ]))
        sent = brain.received_messages[-1]
        assert "remember 7" not in sent and "noted" not in sent

    async def test_one_brain_instance_serves_every_turn_of_a_call(self):
        """A call binds a single AIAgent OBJECT for its lifetime — the same
        instance handles every turn. This proves object reuse ONLY; the
        cross-turn MEMORY guarantee is the xfail test below (object reuse is
        necessary but not sufficient — history must actually be threaded back)."""
        brain = FakeBrain(script=["ok", None])
        session = build_session(brain)
        await _collect(stream_turn(session, [("user", "first")]))
        await _collect(stream_turn(session, [("user", "second")]))
        assert brain.received_messages == ["first", "second"]

    async def test_turn_2_brain_is_invoked_with_turn_1_as_history(self):
        """THE real multi-turn guarantee: on turn 2 the brain is INVOKED WITH
        turn 1 — both the user utterance and the assistant reply — as its
        conversation history. The adapter threads the brain's own returned
        thread back in (see docs/bugfix-voice-multiturn-memory.md)."""
        brain = FakeBrain(script=["ok", None])
        session = build_session(brain)
        await _collect(stream_turn(session, [("user", "my name is Mo")]))
        await _collect(stream_turn(session, [("user", "what's my name")]))

        turn2_history = brain.received_histories[-1]
        joined = " ".join(m.get("content", "") for m in turn2_history)
        assert "my name is Mo" in joined   # turn-1 user carried forward
        assert "ok" in joined              # turn-1 assistant reply carried forward


# ── Blocking brain must not stall the realtime loop (D1) ─────────────────────

class TestEventLoopLiveness:
    async def test_blocking_brain_does_not_starve_the_event_loop(self):
        """The brain's blocking ``chat()`` runs off the asyncio loop (executor),
        so the realtime pipeline keeps ticking while hermes thinks."""
        brain, entered, release = blocking_brain(["ok"])
        session = build_session(brain)

        ticks = 0

        async def ticker():
            nonlocal ticks
            while not release.is_set():
                ticks += 1
                await asyncio.sleep(0.01)

        t = asyncio.create_task(ticker())
        consume = asyncio.create_task(_collect(stream_turn(session, [("user", "hi")])))
        await asyncio.to_thread(entered.wait, 1.0)  # brain is now blocking in a thread
        await asyncio.sleep(0.05)                    # loop should keep ticking
        release.set()
        await consume
        await t
        assert ticks > 0


# ── Barge-in maps onto hermes' interrupt hooks ──────────────────────────────

class TestBargeIn:
    async def test_user_interruption_signals_the_brain_to_interrupt(self):
        """When LiveKit detects the user talking over the agent, the brain is
        told to abort its current tool loop."""
        brain, entered, release = blocking_brain(["partial"])
        session = build_session(brain)
        consume = asyncio.create_task(_collect(stream_turn(session, [("user", "hi")])))
        await asyncio.to_thread(entered.wait, 1.0)
        trigger_barge_in(session)
        release.set()
        await consume
        assert len(brain.interrupt_calls) >= 1

    async def test_a_new_turn_clears_the_prior_interrupt_first(self):
        """After a barge-in, the next turn starts from a clean state — the stale
        interrupt flag is cleared before the brain runs again."""
        brain, entered, release = blocking_brain(["partial"])
        session = build_session(brain)
        consume = asyncio.create_task(_collect(stream_turn(session, [("user", "hi")])))
        await asyncio.to_thread(entered.wait, 1.0)
        trigger_barge_in(session)
        release.set()
        await consume

        brain2_done = FakeBrain(script=["next", None])
        # Reuse the same session/brain contract: clear must precede the new run.
        before = brain.clear_interrupt_calls
        await _collect(stream_turn(session, [("user", "again")]))
        assert brain.clear_interrupt_calls > before


# ── Error propagation (adapter level; call-level recovery is probe P2) ───────

class TestErrorPropagation:
    async def test_brain_error_is_surfaced_not_silently_swallowed(self):
        """If the brain raises mid-turn the failure propagates out of the stream
        (so LiveKit's retry/error path sees it) — the turn does not just close as
        if it succeeded with empty output."""
        def boom(brain, message, cb):
            raise RuntimeError("tool crashed")

        brain = FakeBrain(on_chat=boom)
        session = build_session(brain)
        with pytest.raises(Exception):
            await _collect(stream_turn(session, [("user", "hi")]))


# ── Tool-narrator filler rides the reply stream (LiveKit playout order) ───────

class TestNarrationRidesTheReply:
    """The tool-narrator filler is INJECTED into the reply's own stream, not spoken
    via a competing session.say(). LiveKit plays one SpeechHandle at a time and the
    reply holds the speech floor for the whole turn, so a separate say() queued
    during the thinking gap would play AFTER the answer (the user-heard 'filler
    after answer' bug). Riding the reply stream makes the order structural: the
    filler is an EARLIER chunk than the answer, and is never counted as the brain's
    answer. See docs/V1.2/bug/bugfix-narration-plays-after-answer-livekit.md."""

    async def test_an_injected_filler_is_spoken_before_the_answer(self):
        # deltas[0]="" = the brain is thinking, nothing said yet; the answer only
        # comes after release (i.e. after the narrator has injected its filler).
        brain, entered, release = blocking_brain(["", "the answer"])
        session = build_session(brain)
        stream = start_stream(session, [("user", "do a few steps")])
        collected = asyncio.create_task(stream_content(stream))
        await asyncio.to_thread(entered.wait, 1.0)   # brain running, no answer yet
        inject_filler(stream, "我先处理一下，稍等…")     # narrator fills the silent gap
        release.set()                                # now the brain produces the answer
        chunks = await collected
        assert chunks[0] == "我先处理一下，稍等…"          # filler spoken FIRST
        assert "the answer" in chunks                # answer follows it
        assert chunks.index("我先处理一下，稍等…") < chunks.index("the answer")

    async def test_an_injected_filler_is_not_counted_as_the_answer(self):
        """The filler rides the stream for playout but is NOT part of the brain's
        answer — reconciliation and the turn log only ever see the real answer, so
        the filler can't pollute history or trigger a double-speak."""
        brain, entered, release = blocking_brain(["", "real answer"])
        session = build_session(brain)
        stream = start_stream(session, [("user", "hi")])
        collected = asyncio.create_task(stream_content(stream))
        await asyncio.to_thread(entered.wait, 1.0)
        inject_filler(stream, "稍等…")
        release.set()
        await collected
        answer = streamed_answer_text(stream)
        assert "real answer" in answer
        assert "稍等" not in answer
