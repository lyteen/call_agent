"""Tool-call narrator — fills the dead air while the brain runs tools.

Why this exists (real-call complaint, 2026-06-12): the brain's WHOLE agent loop
(LLM → tool → LLM) runs inside one ``run_conversation()``; only assistant *text*
deltas reach the TTS. When the model emits a bare tool_call and then a slow tool
runs (``kanban_create``, ``read_file``), nothing is spoken — the caller hears
dead air and thinks the line dropped (only a barge-in "wakes it"). The brain
already FIRES ``tool_start`` / ``tool_complete`` callbacks we were throwing away;
this turns them into a short spoken line at the moment the gap opens.

Design (proposal 2026-06-12 执行; widened 2026-06-15 to cover thinking — see
docs/V1.2/bug/bugfix-thinking-gap-not-narrated.md):
  * A (primary) — speak a short, tool-aware prelude via the injected ``say``. The
    live wiring uses ``session.say(..., add_to_chat_ctx=False)`` out-of-band, so
    the filler never enters the brain's chat history.
  * Narrate any SILENT WORK, not just tools — a silent "episode" opens on the
    first work signal, which is a ``tool_start`` OR a ``thinking_start`` (LLM
    inference). The real-call trace showed the dominant gap is the THINKING
    between/around tools (the tool itself is fast); gating on a tool being open
    left it dead-air. The prelude fires on ELAPSED SILENCE within the episode, not
    on a tool being momentarily open.
  * Coalesce / quiet grace, don't chatter — the first work signal opens a window;
    work signals within it merge; exactly ONE line is spoken when the silence
    passes the window. The window doubles as a grace period (~1.5s) so a normal
    turn's opening thinking, whose first token streams within ~1s, is ended by
    that real speech before any filler fires (no "稍等…" on snappy turns).
  * Speak only if the model didn't (B beats A) — a real assistant delta ends the
    episode (note_assistant_speech), so if the model narrates itself first, the
    prelude is suppressed. A is the safety net, not a second voice.
  * One prelude per silent episode (dedup); re-arm when real speech resumes — a
    whole tool chain with no spoken answer is ONE episode → ONE prelude.
    NB: ``thinking_stop`` is unreliable (the brain fires it redundantly/orphaned),
    so it is bookkeeping only and NEVER ends the episode.
  * C (fallback) — if an episode drags past ``watchdog_after`` still silent (tool
    OR thinking), speak a brief reassurance (bounded count), so a long wait never
    feels like a dropped call.

Pure + deterministic: every method takes an explicit ``now`` and ``tick(now)`` is
the heartbeat the live pump calls (and tests call directly). The asyncio pump +
the ``session.say`` adapter live in ``start_tool_narrator`` (the floating shell).
Frozen contract: ``tests/acceptance/test_tool_narration_intent.py`` — do not
change behavior here without re-aligning that contract.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger("voice_livekit.tool_narrator")


def _trace_enabled() -> bool:
    """Diagnostic trace of every narrator event (VOICE_LK_NARRATION_TRACE=1). Off
    by default. When on, each event logs at INFO with the narrator's state so a
    single real call shows exactly what fired and when (does thinking_callback
    fire? do tool callbacks arrive in real time or bunched? does a prelude emit
    while _open_tools>0? does cancel actually interrupt a live handle?)."""
    return os.environ.get("VOICE_LK_NARRATION_TRACE", "0").strip().lower() in (
        "1", "true", "yes", "on"
    )

# Tool name (exact or prefix) → a short, voice-friendly Chinese line. Kept tiny
# and category-based; unknown tools fall back to the neutral line. Each is left
# open ("稍等…") so it leads naturally into the answer that follows. (No English
# cue words — they don't trigger MiniMax 语气词 and would be read aloud.)
_PHRASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("read_file", "search_files", "list_files", "grep", "find_files", "glob"),
     "我看一下相关资料，稍等…"),
    (("kanban_", "delegate_task"),
     "好，我来安排一下，稍等…"),
    (("terminal", "execute_code", "run_", "shell", "bash"),
     "我来跑一下，稍等…"),
    (("write_file", "patch", "apply_patch", "edit"),
     "我来改一下，稍等…"),
    (("web_search", "web_fetch", "fetch", "browse", "http"),
     "我上网查一下，稍等…"),
    (("memory",),
     "我翻一下记录，稍等…"),
)
NEUTRAL_PRELUDE = "我先处理一下，稍等…"
DEFAULT_REASSURANCES: tuple[str, ...] = ("还在处理，稍等一下…", "快好了，再等我一会儿…")

# Live-wiring tunables (NOT frozen intent — the contract pins behavior, not these
# numbers). Overridable so a deploy can retune without a code change.
# How long an episode must stay SILENT before the first prelude. Doubles as the
# tool-burst coalesce window AND a "quiet grace": a normal turn's opening thinking
# streams its first token within ~1s, so a 1.5s grace lets that real speech end
# the episode (note_speech) before any filler fires — no "稍等…" on snappy turns;
# a multi-second tool-chain gap still gets covered. (Real-call trace 2026-06-15:
# a simple opening was ~1.3s of thinking; chain gaps were 4–6s.)
DEFAULT_COALESCE_WINDOW = 1.5
DEFAULT_WATCHDOG_AFTER = 6.0    # silence after the prelude → reassure once
DEFAULT_MAX_REASSURANCES = 2
DEFAULT_TICK_INTERVAL = 0.1     # live pump heartbeat


def _phrase_for(name: str) -> str:
    """Map one tool name to its prelude line (prefix match, neutral fallback)."""
    if name:
        for prefixes, line in _PHRASES:
            for p in prefixes:
                if name == p or name.startswith(p):
                    return line
    return NEUTRAL_PRELUDE


class ToolNarrator:
    """Decides WHEN and WHAT short line to speak while the brain runs tools.

    Pure and deterministic — drives off explicit ``now`` timestamps and emits via
    the injected ``say``. The live pump calls ``tick(now)`` ~10×/s; tests call it
    directly. See module docstring for the behavior this guarantees.
    """

    def __init__(
        self,
        *,
        say: Callable[[str], Any],
        coalesce_window: float = DEFAULT_COALESCE_WINDOW,
        watchdog_after: float = DEFAULT_WATCHDOG_AFTER,
        max_reassurances: int = DEFAULT_MAX_REASSURANCES,
        neutral_prelude: str = NEUTRAL_PRELUDE,
        reassurances: Iterable[str] = DEFAULT_REASSURANCES,
        phrase_for: Callable[[str], str] = _phrase_for,
    ) -> None:
        self._say = say
        self._coalesce = coalesce_window
        self._watchdog_after = watchdog_after
        self._max_reassurances = max_reassurances
        self._neutral = neutral_prelude
        self._reassurances = tuple(reassurances) or (neutral_prelude,)
        self._phrase_for = phrase_for
        self._reset()

    def _reset(self) -> None:
        self._turn_active = False
        self._interrupted = False
        # coalesce window: when the FIRST tool of a pending batch arrived (None =
        # no window open), and the distinct tool names collected within it.
        self._window_at: Optional[float] = None
        self._window_tools: set[str] = set()
        # silent-episode bookkeeping
        self._in_episode = False
        self._prelude_done = False      # one prelude per episode (dedup)
        self._silence_ref: Optional[float] = None  # for the watchdog (C)
        self._reassured = 0
        self._open_tools = 0
        # The last prelude still in flight (whatever ``say`` returned — a LiveKit
        # SpeechHandle live). Interrupted the moment the answer arrives so a
        # queued filler can never trail AFTER the answer (esp. the recovered
        # path, where the answer is delivered in one shot at end-of-turn).
        self._last_handle: Any = None

    # -- diagnostic trace -----------------------------------------------------
    def _trace(self, event: str, **extra: Any) -> None:
        if not _trace_enabled():
            return
        window_age = None if self._window_at is None else round(
            (extra.get("now", 0.0) - self._window_at), 3
        )
        logger.info(
            "narration-trace %-14s open_tools=%d in_episode=%s prelude_done=%s "
            "turn_active=%s window_age=%s%s",
            event, self._open_tools, self._in_episode, self._prelude_done,
            self._turn_active, window_age,
            "".join(f" {k}={v!r}" for k, v in extra.items() if k != "now"),
        )

    # -- turn lifecycle -------------------------------------------------------
    def begin_turn(self, *, now: float = 0.0) -> None:
        """Reset all state at the start of a turn (called before the brain runs)."""
        self._reset()
        self._turn_active = True
        self._trace("begin_turn", now=now)

    def end_turn(self) -> None:
        """Turn finished — drop any pending window so a late tick stays silent."""
        self._trace("end_turn")
        self._turn_active = False
        self._window_at = None
        self._window_tools = set()
        self._in_episode = False

    def barge_in(self) -> None:
        """User talked over the agent — cut any prelude in flight, cancel
        everything pending, speak no more."""
        self.cancel_pending()
        self._interrupted = True
        self._window_at = None
        self._window_tools = set()
        self._in_episode = False

    # -- brain events ---------------------------------------------------------
    def note_tool_start(self, name: str, *, now: float = 0.0) -> None:
        """A tool is about to run. Opens / extends the coalesce window unless a
        prelude was already spoken for this silent episode (dedup)."""
        if not self._turn_active or self._interrupted:
            return
        self._open_tools += 1
        if not self._in_episode:
            self._in_episode = True
            self._prelude_done = False
            self._reassured = 0
        if self._prelude_done:
            self._trace("tool_start", name=name, now=now)
            return  # already narrated this episode — don't chatter
        if self._window_at is None:
            self._window_at = now
            self._window_tools = {name}
        else:
            self._window_tools.add(name)
        self._trace("tool_start", name=name, now=now)

    def note_tool_complete(self, name: Optional[str] = None, *, now: float = 0.0) -> None:
        """A tool finished. Silent to the caller (the real answer is its own
        announcement), so it does NOT reset the watchdog — only bookkeeping."""
        if self._open_tools > 0:
            self._open_tools -= 1
        self._trace("tool_complete", name=name, now=now)

    def note_thinking(self, active: bool, *, now: float = 0.0) -> None:
        """Thinking (LLM inference) started/stopped — the brain fires this around
        each API call, and in a tool chain it is the DOMINANT silent gap (the tool
        itself is fast; the wait is the inference — real-call trace 2026-06-15).

        ``thinking_start`` opens / sustains the silent episode exactly like a tool,
        so the gap gets covered. ``thinking_stop`` is bookkeeping/trace ONLY: the
        brain fires it redundantly and orphaned (two stops with no start between),
        so it must NOT end the episode — the episode ends only on a real assistant
        delta (``note_assistant_speech``) or ``end_turn``."""
        if not active:
            self._trace("thinking_stop", now=now)
            return
        if not self._turn_active or self._interrupted:
            self._trace("thinking_start", now=now)
            return
        if not self._in_episode:
            self._in_episode = True
            self._prelude_done = False
            self._reassured = 0
        if not self._prelude_done and self._window_at is None:
            # No tool name → _compose({}) yields the neutral line.
            self._window_at = now
        self._trace("thinking_start", now=now)

    def note_assistant_speech(self, *, now: float = 0.0) -> None:
        """A real assistant delta was produced — the model is talking on its own.
        Cut any still-playing prelude so the answer is what the caller hears next,
        suppress any pending prelude, and END the silent episode (re-arm for the
        next tool wave). This is what makes A defer to B and never double-voice."""
        self._trace("assistant_speech", now=now)
        self.cancel_pending()
        self._window_at = None
        self._window_tools = set()
        self._in_episode = False
        self._prelude_done = False
        self._silence_ref = None
        self._reassured = 0

    # -- heartbeat ------------------------------------------------------------
    def tick(self, *, now: float = 0.0) -> None:
        """Emit one prelude once the episode has been SILENT past the grace window,
        or a watchdog reassurance for an episode that drags on. A real delta ends
        the episode via ``note_assistant_speech`` BEFORE this fires, so reaching the
        emit path means the model stayed silent.

        Both emissions are gated on the EPISODE + elapsed silence — NOT on a tool
        being open. The dominant gap in a tool chain is the thinking (inference)
        between fast tools (``_open_tools == 0`` there); the old active-tool gate
        left it as dead air, while firing early on a slow chain-tail tool that then
        landed on the answer. Firing on episode-silence covers the thinking and,
        because it fires EARLY (grace into the first silence) and dedups, the
        chain-tail prelude is gone too. See
        docs/V1.2/bug/bugfix-thinking-gap-not-narrated.md."""
        if not self._turn_active or self._interrupted:
            return
        if self._window_at is not None and (now - self._window_at) >= self._coalesce:
            # The episode has been SILENT past the grace window → cover it with one
            # prelude. Gated on the episode + elapsed silence, NOT on a tool being
            # momentarily open: the dominant gap is thinking (open_tools=0), and a
            # real delta would already have ended the episode via note_speech. A
            # tool name in the window picks its phrase; a thinking-only window →
            # the neutral line.
            if self._in_episode and not self._prelude_done:
                self._emit(self._compose(self._window_tools), now=now)
                self._prelude_done = True
                self._silence_ref = now
            self._window_at = None
            self._window_tools = set()
            return
        if (
            self._in_episode
            and self._prelude_done
            and self._silence_ref is not None
            and self._reassured < self._max_reassurances
            and (now - self._silence_ref) >= self._watchdog_after
        ):
            idx = min(self._reassured, len(self._reassurances) - 1)
            self._emit(self._reassurances[idx], now=now)
            self._reassured += 1
            self._silence_ref = now

    # -- helpers --------------------------------------------------------------
    def _compose(self, tools: set[str]) -> str:
        """One line for the whole batch: the shared phrase if every tool maps to
        the same one, else the neutral line (mixed work shouldn't list verbs)."""
        cats = {self._phrase_for(t) for t in tools if t}
        if len(cats) == 1:
            return next(iter(cats))
        return self._neutral

    def _emit(self, text: str, *, now: float = 0.0) -> None:
        if not text:
            return
        self._trace("EMIT", text=text, now=now)
        try:
            # ``say`` hands back whatever the live wiring produces (a LiveKit
            # SpeechHandle); keep it so the answer can interrupt a trailing filler.
            self._last_handle = self._say(text)
        except Exception:
            logger.exception("tool narrator say failed")

    def cancel_pending(self) -> None:
        """Interrupt the last prelude still in flight (if any) so a queued filler
        can't play AFTER the answer. Safe to call repeatedly and when nothing is
        pending. Fired when real speech starts, on barge-in, and right before the
        recovered answer is delivered."""
        handle = self._last_handle
        self._last_handle = None
        if handle is None:
            self._trace("cancel_pending", interrupted=False)
            return
        interrupt = getattr(handle, "interrupt", None)
        self._trace("cancel_pending", interrupted=callable(interrupt))
        if callable(interrupt):
            try:
                interrupt()
            except Exception:
                logger.exception("tool narrator interrupt failed")


# ── Live shell (floating; not in the frozen contract) ────────────────────────


class ToolNarratorRuntime:
    """Owns the asyncio heartbeat that drives a ``ToolNarrator`` on the event
    loop, and the thread-safe entry points the brain's callbacks hop onto.

    The brain fires ``tool_start`` / ``tool_complete`` from its worker thread, so
    those wrappers ``call_soon_threadsafe`` back onto the loop (like the existing
    stream-delta bridge). ``begin_turn`` / ``note_speech`` / ``barge_in`` are
    already called from the loop and go straight through.
    """

    def __init__(self, narrator: ToolNarrator, loop: Any, *,
                 tick_interval: float = DEFAULT_TICK_INTERVAL) -> None:
        self._n = narrator
        self._loop = loop
        self._interval = tick_interval
        self._task: Any = None
        self._closed = False
        # Per-turn filler SINK. While a reply is being synthesized the Agent's
        # tts_node registers a "synthesize this filler as its own TTS segment now"
        # function here (reply_tts.stream_reply_with_fillers), so the filler rides the
        # reply's OWN TTS path and is spoken BEFORE the answer — as a separate segment
        # so it isn't held by the sentence-tokenizer buffer and merged with the answer
        # (LiveKit also plays one SpeechHandle at a time, so a separate session.say()
        # would queue behind the reply and trail it — see
        # docs/V1.2/bug/bugfix-narration-plays-after-answer-livekit.md). Between
        # turns this is None and the live say() falls back to session.say().
        self._sink: Optional[Callable[[str], Any]] = None

    @property
    def active_sink(self) -> Optional[Callable[[str], Any]]:
        return self._sink

    def set_sink(self, sink: Callable[[str], Any]) -> None:
        """Route this reply's fillers into its TTS stream (loop-side) — registered
        by the Agent's tts_node for the duration of one reply."""
        self._sink = sink

    def clear_sink(self) -> None:
        self._sink = None

    def start(self) -> None:
        self._task = self._loop.create_task(self._pump())

    async def _pump(self) -> None:
        import asyncio
        while not self._closed:
            await asyncio.sleep(self._interval)
            try:
                self._n.tick(now=self._loop.time())
            except Exception:
                logger.exception("tool narrator tick failed")

    async def aclose(self) -> None:
        import asyncio
        self._closed = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("tool narrator pump raised on close")

    # -- loop-side (called from the stream consumer / event handlers) ---------
    def begin_turn(self) -> None:
        self._n.begin_turn(now=self._loop.time())

    def end_turn(self) -> None:
        self._n.end_turn()

    def note_speech(self) -> None:
        self._n.note_assistant_speech(now=self._loop.time())

    def barge_in(self) -> None:
        self._n.barge_in()

    def cancel_pending(self) -> None:
        """Cut any prelude still in flight — used when the answer is delivered via
        the recovered path (no streamed deltas fired ``note_speech``)."""
        self._n.cancel_pending()

    # -- thread-safe (called from the brain's worker thread) ------------------
    def tool_start(self, name: str) -> None:
        self._loop.call_soon_threadsafe(
            lambda: self._n.note_tool_start(name, now=self._loop.time())
        )

    def tool_complete(self, name: str) -> None:
        self._loop.call_soon_threadsafe(
            lambda: self._n.note_tool_complete(name, now=self._loop.time())
        )

    def thinking_start(self) -> None:
        self._loop.call_soon_threadsafe(
            lambda: self._n.note_thinking(True, now=self._loop.time())
        )

    def thinking_stop(self) -> None:
        self._loop.call_soon_threadsafe(
            lambda: self._n.note_thinking(False, now=self._loop.time())
        )


def _narration_enabled() -> bool:
    return os.environ.get("VOICE_LK_TOOL_NARRATION", "1").strip().lower() not in (
        "0", "false", "no", "off"
    )


def start_tool_narrator(*, session: Any, loop: Any = None) -> Optional[ToolNarratorRuntime]:
    """Build the call-scoped narrator bound to the live session and start its
    pump. ``None`` when disabled (``VOICE_LK_TOOL_NARRATION=0``). Never raises — a
    narrator failure must not break the call.

    PRIMARY path (while a reply is synthesizing): the filler is pushed into the
    reply's own TTS stream and flushed immediately via the per-turn sink the Agent's
    tts_node registers (reply_tts), so it's spoken before the answer and isn't held
    by the sentence buffer. FALLBACK (no active reply, rare): out-of-band
    ``session.say(add_to_chat_ctx=False)``.
    """
    if not _narration_enabled():
        return None
    import asyncio

    loop = loop or asyncio.get_event_loop()

    holder: dict[str, Any] = {}

    def say(text: str) -> Any:
        rt = holder.get("rt")
        sink = rt.active_sink if rt is not None else None
        if sink is not None:
            # Push into the reply's TTS stream + flush → spoken before the answer.
            try:
                return sink(text)
            except Exception:
                logger.exception("narrator inject sink failed")
                return None
        # Fallback: no active turn — speak out-of-band (returns a SpeechHandle the
        # narrator can interrupt; ordering only matters when a reply is in flight).
        try:
            return session.say(text, allow_interruptions=True, add_to_chat_ctx=False)
        except Exception:
            logger.exception("narrator session.say failed")
            return None

    runtime = ToolNarratorRuntime(ToolNarrator(say=say), loop)
    holder["rt"] = runtime
    runtime.start()
    logger.info("tool narrator started (fills tool-call silence)")
    return runtime
