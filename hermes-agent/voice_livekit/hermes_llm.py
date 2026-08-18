"""HermesLLM — wrap a hermes ``AIAgent`` as a LiveKit ``llm.LLM``.

This is the one new seam between the two projects (D1, in-process). LiveKit's
``AgentSession`` drives STT → ``llm`` → TTS; we make ``llm`` a hermes brain:

  * ``HermesLLM.chat()`` forwards the latest user turn as the message (D4, P4)
    and threads the brain's own running history (one growing thread per call)
    back in as ``conversation_history`` — so turn N sees turns 1..N-1. Returns a
    ``HermesLLMStream``.
  * ``HermesLLMStream._run()`` runs the brain's blocking ``run_conversation()``
    in an executor (D1: never block the event loop) and marshals its synchronous
    ``stream_delta_callback`` deltas onto the stream as ``ChatChunk``s — the same
    sync→async bridge shape hermes already ships in ``gateway/stream_consumer.py``.
    On a clean turn it records the returned ``messages`` as the next turn's
    history; on a barge-in it commits only the spoken prefix (P1). See
    ``docs/bugfix-voice-multiturn-memory.md``.
  * ``CallSession`` binds one brain for the lifetime of a call (D4), maps
    barge-in onto ``AIAgent.interrupt()`` (recording only the spoken prefix, P1),
    and provides the call-level error policy (speak fallback, stay alive — P2).

Tools execute inside hermes (D5), so ``tools`` from LiveKit is ignored here.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from livekit.agents import llm, utils
from livekit.agents.llm import ToolChoice
from livekit.agents.llm.chat_context import ChatContext
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)

logger = logging.getLogger("voice_livekit.hermes_llm")

# The concise, no-markdown prompt profile a voice call builds the brain with
# (P3 = A). Distinct from hermes' full coding-agent profile ("default").
VOICE_PROFILE = "voice"

_DONE = object()

# Short, provider-neutral line spoken when a turn crashes (P2 = A). The call
# stays alive and keeps listening.
DEFAULT_FALLBACK_LINE = "Sorry, I hit a problem just now. Could you say that again?"


def voice_call_agent_profile() -> str:
    """The prompt profile the voice entrypoint builds the agent with (P3)."""
    return VOICE_PROFILE


class _Brain(Protocol):
    """The subset of the hermes ``AIAgent`` contract this adapter depends on."""

    stream_delta_callback: Any

    def run_conversation(
        self, message: str, conversation_history: Any = ..., **kwargs: Any
    ) -> dict: ...
    def chat(self, message: str, stream_callback: Any = ...) -> str: ...
    def interrupt(self, message: Optional[str] = ...) -> None: ...
    def clear_interrupt(self) -> None: ...


def _latest_user_text(chat_ctx: ChatContext) -> str:
    """Most recent USER utterance, skipping trailing tool/system/assistant
    items (D4, P4). Empty string when there is no user text."""
    for msg in reversed(chat_ctx.messages()):
        if msg.role == "user":
            text = msg.text_content
            if text:
                return text
    return ""


def _commit_spoken_assistant(messages: list[dict], spoken: str) -> list[dict]:
    """Rewrite the trailing assistant message to the spoken-so-far prefix (P1).

    After a barge-in the brain may have drafted more than the user heard; the
    thread carried forward must reflect only what was actually spoken. Tool
    messages are preserved; if nothing was spoken the trailing assistant turn is
    dropped entirely (so no empty-content message is threaded back)."""
    out = list(messages)
    for i in range(len(out) - 1, -1, -1):
        item = out[i]
        if isinstance(item, dict) and item.get("role") == "assistant":
            if spoken:
                amended = dict(item)
                amended["content"] = spoken
                out[i] = amended
            else:
                out.pop(i)
            break
    return out


# ── Final-answer reconciliation (safety net) ─────────────────────────────────
# The brain runs its whole tool loop inside one run_conversation() and we only
# hear it through stream_delta_callback. On a post-tool turn the brain sometimes
# records its final answer in the message thread but never streams it (a hermes
# streaming quirk — it "thinks" it replied, but the caller hears dead air; see
# docs + turns-*.jsonl analysis 2026-06-12). The brain still returns the WHOLE
# thread, so we reconcile against it: if the final assistant answer wasn't
# actually streamed, we speak the unspoken remainder. Mechanism-independent — it
# guards against any future streaming quirk, and is a no-op when streaming worked.

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "")


def _ws_collapse(text: str) -> str:
    """All whitespace removed — a reformat-insensitive key for 'already spoken?'."""
    return re.sub(r"\s+", "", text or "")


def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _final_assistant_text(messages: Any) -> str:
    """The most recent assistant message that carries visible content — the turn's
    final answer (assistant messages that only hold tool_calls are skipped)."""
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return ""


def reconcile_unspoken_answer(
    streamed: str, messages: Any, *, barged_in: bool = False
) -> str:
    """Return the part of the brain's final answer that was NOT streamed to the
    caller, so it can be spoken now. ``""`` when there's nothing to recover.

    - barge-in → "" (the user cut the turn; don't resurrect the tail)
    - no final assistant content → "" (turn ended on a tool, etc.)
    - answer already streamed (whitespace/think-insensitive) → "" (normal case)
    - answer absent / only a prefix streamed → the missing remainder
    """
    if barged_in:
        return ""
    final = _strip_think(_final_assistant_text(messages)).strip()
    if not final:
        return ""
    spoken = _strip_think(streamed or "")
    # Already delivered? Compare with all whitespace removed so a reflowed stream
    # doesn't trigger a double-speak.
    if _ws_collapse(final) in _ws_collapse(spoken):
        return ""
    # Not delivered — trim any streamed prefix, hand back the rest.
    overlap = _common_prefix_len(spoken, final)
    remainder = final[overlap:].lstrip()
    return remainder or final


def _reconcile_enabled() -> bool:
    return os.environ.get("VOICE_LK_ANSWER_RECONCILE", "1").strip().lower() not in (
        "0", "false", "no", "off"
    )


class HermesLLM(llm.LLM):
    """LiveKit LLM backed by a hermes ``AIAgent`` instance."""

    def __init__(self, agent: _Brain) -> None:
        super().__init__()
        self._agent = agent
        # One growing conversation thread per call (D4). Each turn runs with this
        # as conversation_history and is replaced by the brain's returned
        # messages — this is what gives a call its cross-turn memory.
        self._history: list[dict] = []
        # Barge-in bookkeeping (P1). The spoken prefix is known consumer-side
        # (barge_in time); the raw thread is recorded producer-side (brain
        # finish). Those can happen in either order, so the commit is applied by
        # whichever runs last — _record_turn if the turn is still running,
        # _commit_barge_in if it already recorded.
        self._pending_committed: Optional[str] = None
        self._turn_recorded: bool = False
        # Optional call-scoped collaborators wired by the live entrypoint (None in
        # the unit contract). The narrator speaks short fillers while tools run;
        # the turn log records the brain's per-turn input/output. Both are
        # best-effort — a failure in either must never break a turn.
        self._narrator: Any = None
        self._turn_log: Any = None

    def attach_narrator(self, narrator: Any) -> None:
        """Bind the tool-call narrator (fills tool-execution silence)."""
        self._narrator = narrator

    def attach_turn_log(self, turn_log: Any) -> None:
        """Bind the per-turn I/O transparency log."""
        self._turn_log = turn_log

    @property
    def model(self) -> str:
        return getattr(self._agent, "model", "") or "hermes"

    @property
    def provider(self) -> str:
        return "Hermes"

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        # unused: tool execution lives inside hermes (D5)
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> "HermesLLMStream":
        # Latest user turn becomes the message; prior turns ride as the brain's
        # own threaded conversation_history (read inside the stream). D4/P4.
        return HermesLLMStream(
            self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            user_text=_latest_user_text(chat_ctx),
        )

    def _begin_turn(self) -> None:
        """Reset per-turn barge-in bookkeeping at the start of every turn."""
        self._pending_committed = None
        self._turn_recorded = False

    def _record_turn(self, result: Any, *, fallback_spoken: str) -> None:
        """Carry the brain's returned thread into the next turn's history.

        On a clean turn this is just ``result["messages"]``. If a barge-in
        already arrived for this turn, the trailing assistant is rewritten to the
        spoken prefix (P1) — preferring the playback-side committed text, falling
        back to what was streamed when the call path can't report playback yet
        (live; M4)."""
        if not isinstance(result, dict):
            return
        messages = result.get("messages")
        if not isinstance(messages, list):
            return
        committed = self._pending_committed
        if committed is not None:
            self._pending_committed = None
            messages = _commit_spoken_assistant(messages, committed or fallback_spoken)
        self._history = messages
        self._turn_recorded = True

    def _commit_barge_in(self, spoken: str) -> None:
        """The in-flight turn was cut after ``spoken`` was played (P1). If the
        turn already recorded its raw thread (fast brain finished before the
        user barged in), rewrite it now; otherwise defer to ``_record_turn``."""
        self._pending_committed = spoken
        if self._turn_recorded and spoken:
            self._history = _commit_spoken_assistant(self._history, spoken)


class HermesLLMStream(llm.LLMStream):
    def __init__(
        self,
        llm_: HermesLLM,
        *,
        chat_ctx: ChatContext,
        tools: list[llm.Tool],
        conn_options: APIConnectOptions,
        user_text: str,
    ) -> None:
        super().__init__(llm_, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._user_text = user_text
        self._emitted: list[str] = []  # full assistant text this turn produced

    async def _run(self) -> None:
        user_text = self._user_text
        # P7 (defaulted): blank/whitespace transcript → skip; never call the brain.
        if not user_text or not user_text.strip():
            return

        llm_ = self._llm  # type: ignore[assignment]
        agent = llm_._agent
        # Every turn starts from a clean interrupt + barge-in-commit state.
        agent.clear_interrupt()
        llm_._begin_turn()

        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def on_delta(text: Optional[str]) -> None:
            # Fired from the brain's worker thread; hop back onto the loop.
            loop.call_soon_threadsafe(q.put_nowait, _DONE if text is None else text)

        agent.stream_delta_callback = on_delta
        prior_history = llm_._history

        # Optional call-scoped collaborators (None in the unit contract).
        narrator = llm_._narrator
        turn_log = llm_._turn_log
        if narrator is not None:
            narrator.begin_turn()
            # The filler's OUTLET is the reply's TTS path, owned by the Agent's
            # tts_node (reply_tts.stream_reply_with_fillers synthesizes each filler as
            # its own segment during the gap). This LLM stream only drives the
            # narrator's DECISION logic (begin/end turn, note_speech, the tool /
            # thinking signals below) — it no longer carries the filler text.

            # The brain fires these from its worker thread; the runtime hops them
            # back onto the loop. Wiring them is exactly what turns a silent tool
            # call into a short spoken "稍等…" instead of dead air.
            def on_tool_start(tc_id: Any, name: str, args: Any) -> None:
                narrator.tool_start(name)

            def on_tool_complete(tc_id: Any, name: str, args: Any, result: Any) -> None:
                narrator.tool_complete(name)

            # hermes fires thinking_callback around each LLM inference (quiet_mode):
            # a non-empty message = thinking started, "" = thinking stopped. This is
            # the dominant SILENT gap in a tool chain (inference, not the fast tool
            # execution). Wired so the diagnostic trace can show it; the narrator
            # currently only traces it (see ToolNarrator.note_thinking).
            def on_thinking(message: Any = "") -> None:
                if str(message or "").strip():
                    narrator.thinking_start()
                else:
                    narrator.thinking_stop()

            agent.tool_start_callback = on_tool_start
            agent.tool_complete_callback = on_tool_complete
            agent.thinking_callback = on_thinking

        def run_brain() -> dict:
            try:
                # Thread the running call history so turn N sees turns 1..N-1.
                # Deltas + the None sentinel already flow via the
                # stream_delta_callback attribute, so do NOT also pass
                # stream_callback= here — hermes reads both and would
                # double-fire each delta (run_agent.py:3780).
                return agent.run_conversation(user_text, conversation_history=prior_history)
            finally:
                agent.stream_delta_callback = None
                agent.tool_start_callback = None
                agent.tool_complete_callback = None
                agent.thinking_callback = None

        fut = loop.run_in_executor(None, run_brain)
        # Close the turn when the brain returns even if it never sent the None
        # sentinel.
        fut.add_done_callback(
            lambda f: loop.call_soon_threadsafe(q.put_nowait, _DONE)
        )

        brain_error: Optional[BaseException] = None
        try:
            while True:
                item = await q.get()
                if item is _DONE:
                    break
                self._emitted.append(item)
                # A real assistant delta ends the silent episode — the model is
                # talking on its own, so any pending tool-prelude is suppressed.
                if narrator is not None:
                    narrator.note_speech()
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        id=utils.shortuuid("HM_"),
                        delta=llm.ChoiceDelta(role="assistant", content=item),
                    )
                )
            # Success: surface a brain exception (propagated to the consumer via
            # the base stream's __anext__) and capture the returned thread.
            result = await fut
        except BaseException as exc:  # record the failed turn, then re-raise
            brain_error = exc
            raise
        finally:
            # Ensure the executor turn finished even on consumer cancel/error.
            if not fut.done():
                await fut
            if narrator is not None:
                narrator.end_turn()
            if turn_log is not None and brain_error is not None:
                try:
                    turn_log.record_turn(
                        user=user_text, context_in=prior_history,
                        messages_out=[], spoken="".join(self._emitted),
                        error=brain_error,
                    )
                except Exception:
                    logger.exception("turn log (error path) failed")
        # Reached only on success.
        # ── Final-answer reconciliation (safety net) ─────────────────────────
        # If the brain produced a final answer it never streamed to us, speak the
        # unspoken remainder now so the caller actually hears it. ``streamed_text``
        # is what genuinely reached the TTS this turn (the instrument), captured
        # BEFORE we append any recovered tail.
        streamed_text = "".join(self._emitted)
        recovered = ""
        if _reconcile_enabled():
            recovered = reconcile_unspoken_answer(
                streamed_text,
                result.get("messages") if isinstance(result, dict) else None,
                barged_in=(llm_._pending_committed is not None),
            )
            if recovered:
                # Recovered path streamed no deltas, so a trailing tool prelude is
                # still queued — cut it FIRST so the filler can't play after the
                # answer (the user-reported ordering bug), then deliver the answer.
                if narrator is not None:
                    narrator.cancel_pending()
                self._emitted.append(recovered)
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        id=utils.shortuuid("HM_"),
                        delta=llm.ChoiceDelta(role="assistant", content=recovered),
                    )
                )
                logger.warning(
                    "voice: recovered %d unspoken answer chars the brain produced "
                    "but never streamed (streamed=%d)", len(recovered), len(streamed_text),
                )
        # carry this turn into the call's history.
        llm_._record_turn(result, fallback_spoken="".join(self._emitted))
        if turn_log is not None:
            try:
                turn_log.record_turn(
                    user=user_text, context_in=prior_history,
                    messages_out=result.get("messages") if isinstance(result, dict) else None,
                    spoken="".join(self._emitted),
                    streamed=len(streamed_text),
                    recovered=len(recovered),
                )
            except Exception:
                logger.exception("turn log failed")


@dataclass
class TurnOutcome:
    """Result of a call-level (entrypoint-policy) turn."""

    chunks: list[str] = field(default_factory=list)
    spoke_fallback: bool = False
    session_alive: bool = True


class CallSession:
    """One call ⇄ one hermes brain (D4). Owns the LLM adapter and the
    call-level barge-in / error policy used by the entrypoint."""

    def __init__(self, agent: _Brain, *, profile: str = VOICE_PROFILE,
                 fallback_line: str = DEFAULT_FALLBACK_LINE) -> None:
        self.agent = agent
        self.profile = profile
        self._fallback_line = fallback_line
        self.llm = HermesLLM(agent)
        self._spoken: list[str] = []          # chunks actually played this turn
        self._committed: Optional[str] = None  # frozen at barge-in (P1)

    # -- turn lifecycle ---------------------------------------------------
    def start_turn(self, chat_ctx: ChatContext) -> HermesLLMStream:
        self._spoken = []
        self._committed = None
        return self.llm.chat(chat_ctx=chat_ctx)

    def note_spoken(self, text: str) -> None:
        """Mark text as actually played to the user. In the live entrypoint this
        is driven by LiveKit playback/transcription so barge-in can truncate to
        what was heard (P1)."""
        self._spoken.append(text)

    def barge_in(self) -> None:
        """User talked over the agent: stop the brain's tool loop and record
        only the spoken-so-far prefix as the assistant turn (P1). The prefix is
        handed to the adapter so the in-flight turn threads *that* into the
        call's history, not the unspoken tail."""
        self._committed = "".join(self._spoken)
        self.llm._commit_barge_in(self._committed)
        # Cancel any pending / in-flight tool-prelude so the narrator doesn't
        # speak over the user who just barged in.
        if self.llm._narrator is not None:
            self.llm._narrator.barge_in()
        self.agent.interrupt()

    @property
    def committed_assistant_text(self) -> str:
        return self._committed if self._committed is not None else "".join(self._spoken)

    async def run_turn(self, chat_ctx: ChatContext) -> TurnOutcome:
        """Call-level turn: never raises for a brain error — speaks a fallback
        line and keeps the call alive (P2)."""
        stream = self.start_turn(chat_ctx)
        chunks: list[str] = []
        try:
            async for chunk in stream:
                if chunk.delta and chunk.delta.content:
                    text = chunk.delta.content
                    chunks.append(text)
                    self.note_spoken(text)
            return TurnOutcome(chunks=chunks, spoke_fallback=False, session_alive=True)
        except Exception:
            return TurnOutcome(
                chunks=[self._fallback_line], spoke_fallback=True, session_alive=True
            )
