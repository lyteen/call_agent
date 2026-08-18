"""Regression guard for the reply-TTS filler orchestration (Option A, corrected).

NOT a frozen intent contract — this pins the MECHANISM that the frozen
``TestNarrationRidesTheReply`` can't see: the filler and the answer must be
synthesized as SEPARATE TTS segments (separate streams). The first Option A
implementation pushed the filler into the reply stream and ``flush()``-ed it, then
pushed the answer into the SAME stream — but this LiveKit's ``SynthesizeStream``
treats text after a flush as a second segment and silently DROPS it
(``tts/tts.py:640``), so the answer went unspoken. A single ``synth_segment`` call
carrying both would reproduce that; here we assert the orchestration calls
``synth_segment`` once per segment, in order.

It also pins the second real-call fix (2026-06-15): fillers and answer text are
merged BY ARRIVAL. The brain streams a short preamble early, then works silently
(emitting the gap fillers), then answers at the end — so a "first answer token ends
the filler phase" rule stranded every gap filler behind that early preamble token
(the caller heard silence, then only the answer). ``test_early_answer_token_*``
guards that: a gap filler after an early answer token still plays, in order.
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

import pytest

from voice_livekit.reply_tts import stream_reply_with_fillers

pytestmark = pytest.mark.unit


class _Holder:
    """Minimal ToolNarratorRuntime sink stand-in (set_sink/clear_sink + emit)."""

    def __init__(self) -> None:
        self._sink: Any = None

    def set_sink(self, fn: Any) -> None:
        self._sink = fn

    def clear_sink(self) -> None:
        self._sink = None

    def emit(self, text: str) -> None:
        assert self._sink is not None, "no sink registered"
        self._sink(text)


def _recording_synth(segments: list[str]):
    """A synth_segment that records each segment's whole text (one entry per call)
    and 'speaks' it as a single stand-in frame."""

    async def synth_segment(src: AsyncIterator[str]) -> AsyncIterator[str]:
        parts: list[str] = []
        async for chunk in src:
            parts.append(chunk)
        text = "".join(parts)
        segments.append(text)
        yield text

    return synth_segment


async def _collect(agen: AsyncIterator[str]) -> list[str]:
    return [x async for x in agen]


async def _wait_until(predicate, *, ticks: int = 200) -> None:
    for _ in range(ticks):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not reached")


async def test_filler_and_answer_are_separate_segments():
    """The bug guard: a gap filler and the answer are DISTINCT segments, filler
    first. (Merging them into one stream is what dropped the answer.)"""
    holder = _Holder()
    segments: list[str] = []
    gate = asyncio.Event()

    async def answer() -> AsyncIterator[str]:
        await gate.wait()
        yield "the answer"

    task = asyncio.ensure_future(
        _collect(stream_reply_with_fillers(
            text=answer(), narrator=holder, synth_segment=_recording_synth(segments)
        ))
    )
    await asyncio.sleep(0)              # let it register the sink + block on the gap
    holder.emit("我先处理一下，稍等…")     # narrator fills the silent gap
    await _wait_until(lambda: segments == ["我先处理一下，稍等…"])  # filler segment played first
    gate.set()                          # now the answer arrives
    spoken = await task

    assert segments == ["我先处理一下，稍等…", "the answer"]  # two SEPARATE segments, in order
    assert spoken == ["我先处理一下，稍等…", "the answer"]
    assert holder._sink is None         # sink cleared on exit


async def test_early_answer_token_does_not_strand_gap_fillers():
    """THE second bug guard: the brain streams a short preamble EARLY, then works
    silently (gap fillers fire), then answers at the end. The early preamble token
    must NOT end the filler phase — every gap filler still plays, in arrival order:
    preamble, filler, filler, answer. (The old 'first answer token, then the answer
    segment' rule stranded both fillers, so the caller heard preamble+answer with a
    silent gap and no fillers.)"""
    holder = _Holder()
    segments: list[str] = []
    gap = asyncio.Event()    # opens to release the final answer after the silent gap
    opened = asyncio.Event()  # set when the preamble run starts streaming (its 1st chunk)

    async def synth_segment(src: AsyncIterator[str]) -> AsyncIterator[str]:
        parts: list[str] = []
        async for chunk in src:
            opened.set()
            parts.append(chunk)
        text = "".join(parts)
        segments.append(text)
        yield text

    async def answer() -> AsyncIterator[str]:
        yield "好嘞，我先看看。"   # preamble streamed EARLY, before any filler
        await gap.wait()        # long tool/think gap — no answer text
        yield "整理好了，发你了。"  # the real answer, at the very end

    task = asyncio.ensure_future(
        _collect(stream_reply_with_fillers(
            text=answer(), narrator=holder, synth_segment=synth_segment
        ))
    )
    await opened.wait()                          # the preamble run is open and streaming
    holder.emit("我来跑一下，稍等…")               # gap filler #1 → closes the preamble run, then plays
    await _wait_until(lambda: segments == ["好嘞，我先看看。", "我来跑一下，稍等…"])
    holder.emit("还在处理，稍等一下…")              # gap filler #2 — would have been stranded before
    await _wait_until(
        lambda: segments == ["好嘞，我先看看。", "我来跑一下，稍等…", "还在处理，稍等一下…"]
    )
    gap.set()                                    # the answer finally arrives
    spoken = await task

    assert segments == ["好嘞，我先看看。", "我来跑一下，稍等…", "还在处理，稍等一下…", "整理好了，发你了。"]
    assert spoken == segments
    assert holder._sink is None


async def test_no_filler_is_a_single_answer_segment():
    """A snappy turn (no filler) is exactly ONE segment — no extra stream."""
    holder = _Holder()
    segments: list[str] = []

    async def answer() -> AsyncIterator[str]:
        yield "hello"
        yield " world"

    spoken = await _collect(stream_reply_with_fillers(
        text=answer(), narrator=holder, synth_segment=_recording_synth(segments)
    ))

    assert segments == ["hello world"]
    assert spoken == ["hello world"]


async def test_gap_filler_plays_even_when_the_answer_is_empty():
    """A turn that thinks then produces no answer text still gets its gap filler —
    the filler plays as its own segment, and there is no (empty) answer segment."""
    holder = _Holder()
    segments: list[str] = []
    gate = asyncio.Event()

    async def answer() -> AsyncIterator[str]:
        await gate.wait()
        return
        yield  # pragma: no cover  — makes this an (empty) async generator

    task = asyncio.ensure_future(
        _collect(stream_reply_with_fillers(
            text=answer(), narrator=holder, synth_segment=_recording_synth(segments)
        ))
    )
    await asyncio.sleep(0)
    holder.emit("还在处理，稍等一下…")
    await _wait_until(lambda: segments == ["还在处理，稍等一下…"])
    gate.set()
    spoken = await task

    assert segments == ["还在处理，稍等一下…"]   # filler only; no empty answer segment
    assert spoken == ["还在处理，稍等一下…"]
    assert holder._sink is None
