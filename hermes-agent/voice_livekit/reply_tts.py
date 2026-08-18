"""Reply TTS wiring — speak the tool-narrator's filler on the reply's OWN TTS
path, as its own segment, so it's heard DURING the silent gap and before the
answer.

Why this exists (real-call listening, 2026-06-15 — see
docs/V1.2/bug/bugfix-narration-plays-after-answer-livekit.md):

  ① LiveKit plays one ``SpeechHandle`` at a time and the reply holds the floor for
     the whole turn, so a separate ``session.say()`` filler queues BEHIND the reply
     and trails the answer.
  ② The streaming TTS aggregates text into sentences (``SentenceTokenizer``,
     ``min_sentence_len`` ≈ 20): a short filler with no terminal punctuation sits
     buffered until the answer arrives, so both synthesize together at the end —
     the gap we meant to fill collapses into "silence, then filler+answer".

A first attempt pushed the filler into the reply's TTS stream and ``flush()``-ed
it. But this LiveKit's ``tts.SynthesizeStream`` treats a ``flush()`` as the END of
a segment and **drops** any text pushed for a second segment on the same instance
(``tts/tts.py:640`` warns "handling multiple segments in a single instance is
deprecated …" and returns before queueing) — i.e. the answer went silent. The
blessed pattern is **one ``SynthesizeStream`` per segment** (plugins pool the
underlying WS via ``ConnectionPool``).

So Option A, corrected: each filler is synthesized as **its own** short segment
(its own stream) the moment the narrator emits it during the gap, and answer text
is **its own** segment(s). They ride the reply's TTS path (one ``SpeechHandle``
→ ① solved) and the filler is never buffered behind the answer (its own
``end_input`` flushes it → ② solved). The filler never enters the LLM/transcript
stream, so reconciliation, the turn log, and the transcript only see the answer.

③ Segments play in ARRIVAL order, not "all fillers, then the answer" (a third
real-call fix, 2026-06-15). The brain streams a short preamble early (e.g.
"好嘞，我先看看…"), works silently through tools for a long while — emitting the gap
fillers — then delivers the real answer at the very end (often via reconciliation).
A "first answer token ends the filler phase" rule stranded every gap filler behind
that early preamble token (they piled, unspoken, in the queue), so the caller heard
silence then only the answer. Merging by arrival plays the preamble immediately, the
fillers in the gap, and the answer last.

``stream_reply_with_fillers`` is the testable orchestration (frozen contract
``TestNarrationRidesTheReply`` and the ``test_reply_tts`` regression guard drive
it); ``HermesVoiceAgent`` is the live shell that plugs it into LiveKit by making
``synth_segment`` a real per-segment TTS stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any, AsyncIterable, AsyncIterator, Callable

from livekit.agents import Agent, ModelSettings, tokenize, tts, utils

logger = logging.getLogger("voice_livekit.reply_tts")

# Async generator that synthesizes ONE segment from a text source and yields its
# audio frames (or, in tests, stand-in items) in order.
SynthSegment = Callable[[AsyncIterable[str]], AsyncIterator[Any]]

_EOF = object()  # the answer text stream ended (sentinel; avoids StopIteration-in-Task)


async def _anext_or_eof(it: AsyncIterator[str]) -> Any:
    try:
        return await it.__anext__()
    except StopAsyncIteration:
        return _EOF


async def _once(value: str) -> AsyncIterator[str]:
    yield value


async def stream_reply_with_fillers(
    *, text: AsyncIterable[str], narrator: Any, synth_segment: SynthSegment
) -> AsyncIterator[Any]:
    """Yield the whole reply's audio, merging narrator fillers and answer text BY
    ARRIVAL: a filler that lands during a silent gap is synthesized as its own
    segment right then; a contiguous run of answer text is its own segment. The order
    follows the clock, so a filler is heard in the gap it was meant for — never
    stranded behind the answer, never trailing it.

    ``synth_segment(text_source)`` synthesizes one segment (a fresh TTS stream in
    live code) and yields its frames. ``narrator`` is the ``ToolNarratorRuntime``
    whose per-turn sink we point at a filler queue while this runs, so fillers ride
    the reply's TTS path and never touch the LLM/transcript stream.

    Why merge, not "fillers then the answer": the brain often streams a short preamble
    early, works silently through tools for a long while (emitting the gap fillers),
    then delivers the real answer at the very end. A "first answer token ends the
    filler phase" rule stranded every gap filler behind that early preamble token (the
    real-call bug fixed here, 2026-06-15). While the answer is actively streaming the
    narrator is quiet — a real delta ends its silent episode — so an answer run is only
    ever split at a genuine gap, never mid-answer."""
    filler_q: asyncio.Queue[str] = asyncio.Queue()

    def _push_filler(filler: str) -> None:
        if filler:
            filler_q.put_nowait(filler)

    narrator.set_sink(_push_filler)

    text_iter = text.__aiter__()
    pending_answer = asyncio.ensure_future(_anext_or_eof(text_iter))
    pending_filler: asyncio.Future = asyncio.ensure_future(filler_q.get())
    answer_eof = False

    async def _answer_burst(first: str) -> AsyncIterator[str]:
        # One segment = a contiguous run of answer text: ``first`` plus every token
        # that arrives back-to-back, closing the run as soon as a filler is waiting (a
        # gap opened — let it play before more answer) or the stream ends.
        nonlocal pending_answer, answer_eof
        yield first
        while True:
            await asyncio.wait(
                {pending_answer, pending_filler}, return_when=asyncio.FIRST_COMPLETED
            )
            if pending_filler.done():
                return  # filler ready → close this run so it plays between bursts
            token = pending_answer.result()
            pending_answer = asyncio.ensure_future(_anext_or_eof(text_iter))
            if token is _EOF:
                answer_eof = True
                return
            yield token

    try:
        # Once the answer stream is exhausted we stop: any filler still queued by then
        # would only trail the delivered answer (the narrator has ended its episode), so
        # it's dropped rather than spoken after the answer.
        while not answer_eof:
            if not pending_filler.done():
                await asyncio.wait(
                    {pending_answer, pending_filler},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            # Prefer a ready filler so the gap is covered promptly.
            if pending_filler.done():
                filler_text = pending_filler.result()
                pending_filler = asyncio.ensure_future(filler_q.get())
                try:
                    async for frame in synth_segment(_once(filler_text)):
                        yield frame
                except Exception:
                    # A filler must never break the turn — drop it and keep going.
                    logger.exception("narrator filler segment failed")
                continue
            # Otherwise an answer token is ready → synthesize its whole run as a segment.
            first = pending_answer.result()
            pending_answer = asyncio.ensure_future(_anext_or_eof(text_iter))
            if first is _EOF:
                answer_eof = True
                continue
            async for frame in synth_segment(_answer_burst(first)):
                yield frame
    finally:
        narrator.clear_sink()
        for task in (pending_answer, pending_filler):
            task.cancel()
        for task in (pending_answer, pending_filler):
            with contextlib.suppress(BaseException):
                await task


class HermesVoiceAgent(Agent):
    """The LiveKit ``Agent`` for a hermes voice call.

    Identical to a plain ``Agent`` except its ``tts_node`` plays the tool-narrator's
    filler as its own TTS segment during the silent gap (Option A). With no narrator
    attached it behaves exactly like the default node.
    """

    def __init__(self, *, instructions: str, narrator: Any = None, **kwargs: Any) -> None:
        super().__init__(instructions=instructions, **kwargs)
        self._narrator = narrator

    async def tts_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ):  # type: ignore[override]
        narrator = self._narrator
        if narrator is None:
            async for frame in Agent.default.tts_node(self, text, model_settings):
                yield frame
            return

        activity = self._get_activity_or_raise()
        if activity.tts is None:
            raise RuntimeError(
                "`tts_node` called but no TTS node is available. If audio output is "
                "not needed, disable it using `session.output.set_audio_enabled(False)`."
            )

        wrapped_tts = activity.tts
        if not activity.tts.capabilities.streaming:
            wrapped_tts = tts.StreamAdapter(
                tts=wrapped_tts,
                sentence_tokenizer=tokenize.blingfire.SentenceTokenizer(retain_format=True),
            )
        conn_options = activity.session.conn_options.tts_conn_options

        async def synth_segment(text_source: AsyncIterable[str]) -> AsyncIterator[Any]:
            # One fresh SynthesizeStream per segment — the modern contract (plugins
            # pool the WS). Mirrors the default tts_node's push/forward loop.
            async with wrapped_tts.stream(conn_options=conn_options) as stream:
                async def _forward() -> None:
                    try:
                        async for chunk in text_source:
                            stream.push_text(chunk)
                    finally:
                        stream.end_input()

                forward_task = asyncio.create_task(_forward())
                try:
                    async for ev in stream:
                        yield ev.frame
                finally:
                    await utils.aio.cancel_and_wait(forward_task)

        async for frame in stream_reply_with_fillers(
            text=text, narrator=narrator, synth_segment=synth_segment
        ):
            yield frame


__all__ = ["stream_reply_with_fillers", "HermesVoiceAgent"]
