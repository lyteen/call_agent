"""Binding shell — abstract role → real ``voice_livekit`` implementation.

The acceptance tests in ``tests/acceptance/`` are FROZEN and reference only the
conceptual roles below. This file is the single place real code is imported, so
it absorbs all naming / data-flow churn. Do NOT edit the frozen tests to match
code — a frozen failure means the implementation is wrong or intent changed
(re-confirm with the user).

Wired to ``voice_livekit`` (milestone 1). The brain passed in by tests is the
``FakeBrain`` double; the live entrypoint passes a real hermes ``AIAgent``.
"""

from __future__ import annotations

from typing import Any, AsyncIterator

from livekit.agents.llm.chat_context import ChatContext

from voice_livekit.hermes_llm import CallSession, voice_call_agent_profile as _profile

# Roles LiveKit's ChatContext models as messages. Anything else in a test's
# history (e.g. a trailing "tool" result) is a non-user item for our purposes —
# represent it as an assistant message so "latest user turn" must skip it (P4).
_MESSAGE_ROLES = {"system", "user", "assistant", "developer"}


def _to_chat_ctx(history: list[tuple[str, str]]) -> ChatContext:
    ctx = ChatContext.empty()
    for role, text in history:
        ctx.add_message(role=role if role in _MESSAGE_ROLES else "assistant", content=text)
    return ctx


def build_session(brain: Any) -> CallSession:
    """ROLE: start a call session binding one brain + its HermesLLM adapter."""
    return CallSession(brain)


async def stream_turn(session: CallSession, history: list[tuple[str, str]]) -> AsyncIterator[str]:
    """ROLE: run one assistant turn; yield assistant text chunks as they arrive.

    Each yielded chunk is also marked 'spoken' on the session so a subsequent
    barge-in can truncate the recorded turn to what was heard (P1).
    """
    stream = session.start_turn(_to_chat_ctx(history))
    async for chunk in stream:
        if chunk.delta and chunk.delta.content:
            text = chunk.delta.content
            session.note_spoken(text)
            yield text


def trigger_barge_in(session: CallSession) -> None:
    """ROLE: simulate a LiveKit user-interruption during the active turn."""
    session.barge_in()


class _NarratorSinkHolder:
    """Minimal stand-in for the ``ToolNarratorRuntime`` sink contract
    (``set_sink`` / ``clear_sink`` / ``active_sink``) that ``reply_tts`` registers
    against. ``emit`` is what the narrator's say() would call when it decides to
    speak — here a test drives it directly via ``inject_filler``."""

    def __init__(self) -> None:
        self._sink: Any = None

    def set_sink(self, sink: Any) -> None:
        self._sink = sink

    def clear_sink(self) -> None:
        self._sink = None

    @property
    def active_sink(self) -> Any:
        return self._sink

    def emit(self, text: str) -> None:
        if self._sink is not None:
            self._sink(text)


class _ReplyHandle:
    """What ``start_stream`` returns under Option A: the brain's reply stream, the
    narrator sink the Agent's tts_node would own, and the task collecting the
    SPOKEN order (one segment per filler, then the answer) — so a test can inject a
    filler mid-flight and read back what was spoken, in order."""

    def __init__(self, llm_stream: Any, holder: _NarratorSinkHolder) -> None:
        self.llm_stream = llm_stream
        self.holder = holder
        self.collect_task: Any = None


def start_stream(session: CallSession, history: list[tuple[str, str]]) -> Any:
    """ROLE: start one assistant turn and return a handle, so a test can inject a
    narrator filler mid-flight and read back the spoken order.

    Option A wiring: a filler is synthesized as its OWN reply-TTS segment during the
    gap (not via the LLM ChatChunk stream, not via a competing session.say). This
    drives the REAL ``reply_tts.stream_reply_with_fillers`` orchestration with a
    stand-in ``synth_segment`` that records the text spoken per segment — so the
    ordering it guarantees is exercised, not re-implemented here."""
    import asyncio

    from voice_livekit.reply_tts import stream_reply_with_fillers

    llm_stream = session.start_turn(_to_chat_ctx(history))
    holder = _NarratorSinkHolder()
    handle = _ReplyHandle(llm_stream=llm_stream, holder=holder)

    async def _answer_text() -> AsyncIterator[str]:
        async for chunk in llm_stream:
            if chunk.delta and chunk.delta.content:
                yield chunk.delta.content

    async def _synth_segment(src: Any) -> AsyncIterator[str]:
        # Stand-in for a TTS segment: the text it would synthesize, in order. The
        # whole-segment text is "spoken" as one item so a filler and the answer are
        # distinct entries in the collected order.
        parts: list[str] = []
        async for chunk in src:
            parts.append(chunk)
        yield "".join(parts)

    async def _collect() -> list[str]:
        out: list[str] = []
        async for spoken in stream_reply_with_fillers(
            text=_answer_text(), narrator=holder, synth_segment=_synth_segment
        ):
            out.append(spoken)
        return out

    handle.collect_task = asyncio.ensure_future(_collect())
    return handle


def inject_filler(stream: Any, text: str) -> None:
    """ROLE: the tool narrator emits a filler line while the reply is in flight.
    Under Option A this is synthesized as its own reply-TTS segment (the per-turn
    sink the Agent's tts_node registers) — not a competing session.say."""
    stream.holder.emit(text)


async def stream_content(stream: Any) -> list[str]:
    """ROLE: drain a started reply to its ordered SPOKEN text — what reaches the
    TTS, in order (a filler spoken during the gap precedes the answer)."""
    return list(await stream.collect_task)


def streamed_answer_text(stream: Any) -> str:
    """ROLE: the text the bridge counts as the brain's ANSWER (what reconciliation
    and the turn log see). A narrator filler is NOT part of it — it never enters the
    LLM stream, only the reply's TTS path as a separate segment."""
    return "".join(stream.llm_stream._emitted)


# ── Roles for the locked call-policy probes (P1–P3) ──────────────────────────

def committed_assistant_text(session: CallSession) -> str:
    """ROLE (P1): assistant text recorded for the most recent turn — only the
    spoken-so-far prefix after a barge-in."""
    return session.committed_assistant_text


async def session_turn(session: CallSession, history: list[tuple[str, str]]) -> Any:
    """ROLE (P2): call-level turn returning a result with ``.chunks``,
    ``.spoke_fallback``, ``.session_alive``. Never raises for a brain error."""
    return await session.run_turn(_to_chat_ctx(history))


def voice_call_agent_profile() -> str:
    """ROLE (P3): the prompt profile the voice entrypoint builds the agent with."""
    return _profile()


# ── Roles for the NEW providers (proposal §A local STT / §B MiniMax TTS) ──────
# Wired to voice_livekit on 执行 (2026-06-11). Same frozen-core / floating-shell
# rule: do NOT edit the frozen tests — a failure means the impl is wrong.

import contextlib
import os

# Env keys voice_settings() reads; isolated so a test's partial env is exact and
# doesn't leak the process/.env values.
_ISOLATED_ENV = (
    "VOICE_LK_STT", "VOICE_LK_STT_MODEL", "VOICE_LK_STT_LANG",
    "VOICE_LK_STT_MODEL_DIR", "VOICE_LK_STT_THREADS",
    "VOICE_LK_TTS", "VOICE_LK_TTS_MODEL", "VOICE_LK_TTS_VOICE",
    "VOICE_LK_TTS_EMOTION", "VOICE_LK_TTS_LANG_BOOST",
    "MINIMAX_API_KEY", "MINIMAX_BASE_URL", "ELEVEN_API_KEY", "DEEPGRAM_API_KEY",
    # V1.4 speaker gate
    "VOICE_LK_SPEAKER_GATE", "VOICE_LK_SPEAKER_MODEL", "VOICE_LK_SPEAKER_OWNER",
    "VOICE_LK_SPEAKER_THRESHOLD", "VOICE_LK_SPEAKER_MIN_SPEECH_MS",
    "VOICE_LK_SPEAKER_STRICT_SHORT", "VOICE_LK_SPEAKER_DEBUG_AUDIO",
    "VOICE_LK_SPEAKER_THREADS",
)


@contextlib.contextmanager
def _patched_env(env: dict[str, str]):
    saved = {k: os.environ.get(k) for k in _ISOLATED_ENV}
    try:
        for k in _ISOLATED_ENV:
            os.environ.pop(k, None)
        os.environ.update(env)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# -- A. local streaming STT (sherpa-onnx) -------------------------------------

def build_local_stt(recognizer: Any) -> Any:
    """ROLE: a LiveKit streaming STT whose decoding is driven by ``recognizer``."""
    from voice_livekit.sherpa_stt import SherpaSTT

    return SherpaSTT(recognizer=recognizer)


async def transcribe(stt: Any, chunks: list[Any]) -> list[tuple[str, str]]:
    """ROLE: push each audio chunk (int16 PCM samples) into ``stt`` and return the
    ordered transcript events as ``(kind, text)`` where ``kind`` ∈
    {"interim", "final", "eos"}."""
    import numpy as np
    from livekit import rtc
    from livekit.agents import stt as stt_mod

    stream = stt.stream()
    for ch in chunks:
        arr = np.asarray(ch, dtype=np.int16)
        stream.push_frame(
            rtc.AudioFrame(
                data=arr.tobytes(),
                sample_rate=16000,
                num_channels=1,
                samples_per_channel=len(arr),
            )
        )
    stream.end_input()

    kind = {
        stt_mod.SpeechEventType.INTERIM_TRANSCRIPT: "interim",
        stt_mod.SpeechEventType.FINAL_TRANSCRIPT: "final",
        stt_mod.SpeechEventType.END_OF_SPEECH: "eos",
    }
    out: list[tuple[str, str]] = []
    async for ev in stream:
        if ev.type in kind:
            text = ev.alternatives[0].text if ev.alternatives else ""
            out.append((kind[ev.type], text))
    return out


def samples_fed_to(recognizer: Any) -> list[Any]:
    """ROLE: the float sample arrays the recognizer received (normalization
    fingerprint)."""
    return recognizer.samples_seen


def decode_thread_ids(recognizer: Any) -> list[int]:
    """ROLE: the thread id each decode ran on (off-the-event-loop fingerprint)."""
    return recognizer.decode_thread_ids


def select_stt_provider(env: dict[str, str]) -> str:
    """ROLE: the STT provider the worker would build for this env."""
    from voice_livekit.config import voice_settings

    with _patched_env(env):
        return voice_settings().stt_provider


def build_local_stt_missing_model(model_dir: str) -> Any:
    """ROLE: construct the local STT pointed at a missing ``model_dir`` — expected
    to raise a clear error."""
    from voice_livekit.sherpa_stt import SherpaSTT

    return SherpaSTT(model_dir=model_dir)


# -- C. local OFFLINE ASR (sherpa-onnx Qwen3) — V1.3 -------------------------
#
# These bindings back the FROZEN contract in test_offline_asr_intent.py: a
# non-streaming SherpaSTT (offline=True) wrapped at the worker by LiveKit's
# stt.StreamAdapter + the prewarmed Silero VAD. Wired on 执行 (2026-06-15).
# ``offline_stt_supported()`` still gates the contract module so it skips cleanly
# if the offline path is ever removed — but never edit the frozen test.


def offline_stt_supported() -> bool:
    """ROLE: True once the offline (Qwen3) decode path is wired (V1.3 执行). Used
    by the contract module to skip-until-implemented without going red."""
    from .fakes import FakeOfflineRecognizer

    try:
        build_offline_stt(FakeOfflineRecognizer(script=["你好 hello"]))
        return True
    except NotImplementedError:
        return False


def build_offline_stt(recognizer: Any) -> Any:
    """ROLE: a LiveKit NON-streaming STT that decodes a WHOLE utterance via
    ``recognizer`` (offline sherpa Qwen3-ASR). Wired on V1.3 执行 (2026-06-15)."""
    from voice_livekit.sherpa_stt import SherpaSTT

    return SherpaSTT(recognizer=recognizer, offline=True)


def build_offline_stt_missing_model(model_dir: str) -> Any:
    """ROLE: construct the offline STT pointed at a missing ``model_dir`` —
    expected to raise a clear error. Wired on V1.3 执行."""
    from voice_livekit.sherpa_stt import SherpaSTT

    return SherpaSTT(model_dir=model_dir, offline=True)


async def transcribe_utterance(stt: Any, chunks: list[Any]) -> "str | None":
    """ROLE: feed ONE whole utterance (a list of int16 PCM chunks) to the
    non-streaming ``stt`` and return the single final transcript, or ``None`` if
    the utterance produced no usable text (blank/silence).

    Uses only the public LiveKit STT ``recognize()`` API (routes to
    ``_recognize_impl``), so it is real now — it just needs ``build_offline_stt``
    to produce a working offline STT first."""
    import numpy as np
    from livekit import rtc
    from livekit.agents import stt as stt_mod

    frames = []
    for ch in chunks:
        arr = np.asarray(ch, dtype=np.int16)
        frames.append(
            rtc.AudioFrame(
                data=arr.tobytes(),
                sample_rate=16000,
                num_channels=1,
                samples_per_channel=len(arr),
            )
        )
    ev = await stt.recognize(frames)
    assert ev.type == stt_mod.SpeechEventType.FINAL_TRANSCRIPT
    texts = [a.text for a in (ev.alternatives or []) if a.text and a.text.strip()]
    return texts[0] if texts else None


def offline_capabilities(stt: Any) -> tuple[bool, bool]:
    """ROLE: the (streaming, interim_results) capability flags the offline STT
    advertises — offline must declare itself non-streaming, no interim."""
    caps = stt.capabilities
    return bool(caps.streaming), bool(caps.interim_results)


# -- B. MiniMax TTS provider --------------------------------------------------

def built_tts(env: dict[str, str]) -> dict[str, Any]:
    """ROLE: build the TTS the worker would for this env and return a descriptor
    by inspecting the constructed object. Never connects to the provider."""
    import voice_livekit.agent_worker as worker  # triggers _bootstrap_env once
    from voice_livekit.config import voice_settings

    with _patched_env(env):
        s = voice_settings()
        tts = worker._build_tts(s)

    opts = getattr(tts, "_opts", None)
    d: dict[str, Any] = {
        "provider": s.tts_provider,
        "model": getattr(opts, "model", s.tts_model),
        "voice": getattr(opts, "voice_id", s.tts_voice),
        "base_url": getattr(opts, "base_url", ""),
    }
    if getattr(opts, "emotion", None):
        d["emotion"] = opts.emotion
    if getattr(opts, "language_boost", None):
        d["language_boost"] = opts.language_boost
    return d


def default_tts_provider() -> str:
    """ROLE: the TTS provider built when nothing is overridden in the env."""
    from voice_livekit.config import voice_settings

    with _patched_env({}):
        return voice_settings().tts_provider


def voice_prompt_has_inline_speech_cues(provider: str, model: str) -> bool:
    """ROLE: whether the voice prompt (for this provider+model) invites inline
    MiniMax speech cues — true only for MiniMax speech-2.8-*."""
    from voice_livekit.config import MINIMAX_SPEECH_CUE_GUIDANCE, voice_system_prompt

    return MINIMAX_SPEECH_CUE_GUIDANCE in voice_system_prompt(provider, model)


# ── Roles for V1.2 operator-dispatch playbook (issues 1 & 2) ──────────────────
# The brain ITSELF must behave like a 接线员: delegate heavy work to async workers
# instead of grinding through it silently on the call. We can't unit-test live LLM
# behavior, but we CAN freeze that the prompt actually carries that instruction —
# and only when the brain holds the kanban tools (else it'd be told to call a tool
# it lacks). Same seam as the speech-cue prompt above.

def voice_prompt_has_dispatch_playbook(*, dispatch_enabled: bool) -> bool:
    """ROLE: whether the voice prompt carries the operator-dispatch playbook — true
    only when the brain actually has the kanban dispatch tools."""
    from voice_livekit.config import OPERATOR_DISPATCH_PLAYBOOK, voice_system_prompt

    return OPERATOR_DISPATCH_PLAYBOOK in voice_system_prompt(
        "minimax", "speech-2.8-turbo", dispatch_enabled=dispatch_enabled
    )


def voice_prompt_dispatch_traits() -> dict[str, bool]:
    """ROLE: the operator behaviors the prompt encodes when the brain holds the
    kanban tools — each key is an intent the M7 runbook checks live; here we pin
    that the prompt actually instructs it. (Floating shell: if the wording is
    reworded later, update these detectors, NOT the frozen test.)"""
    from voice_livekit.config import voice_system_prompt

    p = voice_system_prompt("minimax", "speech-2.8-turbo", dispatch_enabled=True).lower()
    return {
        # delegates time-consuming work to a background worker, not inline
        "delegates_heavy_work": "kanban_create" in p
        and "background" in p
        and ("do not do it yourself" in p or "not to personally" in p),
        # still answers trivial things directly (doesn't dispatch everything)
        "answers_quick_things_inline": "quick" in p and "right away" in p,
        # discusses scope/outcome/deadline and confirms before creating the task
        "discusses_before_dispatch": "confirm" in p
        and ("deadline" in p or "look like" in p or "exactly" in p),
        # speaks a line BEFORE creating the task so the caller isn't left in silence
        "speaks_before_dispatching": "never call kanban_create in silence" in p
        or "say a short line first" in p,
        # tells the caller the task is on its way
        "announces_dispatch": "派下去" in p or "on its way" in p,
        # answers "how's that task?" with the real status, looked up, not guessed
        "reports_real_status": ("kanban_show" in p or "kanban_list" in p)
        and "status" in p
        and "never guess" in p,
        # caller-dropped files default to ~/.hermes/inbox, and paths are absolute so
        # a dispatched worker (own cwd) can resolve them
        "reads_materials_from_inbox": ".hermes/inbox" in p and "absolute" in p,
    }


# ── Roles for V1.2 接线员×Worker task separation — the announcement bridge ─────
# The task queue itself is hermes' existing Kanban (D1=A reuse), NOT pinned here.
# What WE build is ONE new component: a session-scoped background bridge that
# watches kanban task_events for THIS call's dispatched tasks and announces the
# terminal ones into the live voice session, only in a polite silence window.
#
# These roles lazy-import the (future) ``voice_livekit.task_bridge`` so the module
# imports cleanly while the code is unwritten — the frozen tests are pending_impl
# (skipped), so the bodies below are never called until 执行. On 执行, create
# task_bridge and these go green; do NOT edit the frozen tests to match the code.

def build_announcement_bridge(*, session: Any, events: Any, dispatched: Any) -> Any:
    """ROLE: the session-scoped bridge. ``session``=FakeVoiceSession (speech +
    observable agent/user state), ``events``=FakeKanbanEvents (the task_events
    source), ``dispatched``=task_ids already dispatched on this call."""
    from voice_livekit.task_bridge import AnnouncementBridge

    return AnnouncementBridge(
        session=session, events=events, dispatched_task_ids=set(dispatched)
    )


def register_dispatch(bridge: Any, task_id: str) -> None:
    """ROLE (D6): record a freshly dispatched task_id into the bridge's
    session-scoped watch set — what a successful ``kanban_create`` does."""
    bridge.register_dispatch(task_id)


async def poll_once(bridge: Any) -> None:
    """ROLE: run exactly ONE poll→maybe-announce cycle, deterministically (no real
    sleep/timer — the poll interval is implementation freedom, not frozen intent)."""
    await bridge.poll_once()


def set_call_states(session: Any, *, agent: str | None = None, user: str | None = None) -> None:
    """ROLE: set the observable agent/user conversation state the bridge reads to
    decide whether the window is polite."""
    if agent is not None:
        session.agent_state = agent
    if user is not None:
        session.user_state = user


def end_call(session: Any) -> None:
    """ROLE: the call ends / the session closes (LiveKit job teardown)."""
    session.closed = True


def announcements(session: Any) -> list[dict[str, Any]]:
    """ROLE: the ordered announcements the bridge spoke, each a descriptor
    ``{channel, text, **kwargs}`` (channel ∈ {"say","generate_reply"})."""
    return list(session.spoken)


# ── Roles for D7 — post-hangup fallback (now LOCKED: A = IM/WeChat) ───────────
# The live runner (task_runtime.AnnouncementBridgeRunner) owns the poll loop AND
# the teardown fallback. These roles drive it deterministically over a fake
# session + fake task source so the D7 intent is frozen without sqlite/LiveKit.

def build_bridge_runner(
    *, session: Any, source: Any, fallback_platform: str = "", fallback_chat: str = ""
) -> Any:
    """ROLE: the per-call runner wrapping the bridge + post-hangup fallback.
    ``session``=FakeVoiceSession (speech + state), ``source``=FakeTaskSource."""
    from voice_livekit.task_runtime import AnnouncementBridgeRunner, LiveSessionView

    view = LiveSessionView(session)
    # mirror the fake's observable state onto the view the runner reads
    view.agent_state = session.agent_state
    view.user_state = session.user_state
    return AnnouncementBridgeRunner(
        view=view,
        source=source,
        fallback_platform=fallback_platform,
        fallback_chat=fallback_chat,
    )


async def runner_poll(runner: Any, session: Any) -> None:
    """ROLE: one deterministic discover→announce cycle, syncing the call state the
    test set on ``session`` into the runner's view first."""
    runner.view.agent_state = session.agent_state
    runner.view.user_state = session.user_state
    await runner.poll_once()


async def runner_hangup(runner: Any) -> None:
    """ROLE: the call ends — tear the runner down (cancels the loop, then installs
    the post-hangup IM fallback for tasks the user didn't already hear)."""
    await runner.aclose()


def fallback_subscriptions(source: Any) -> list[tuple[str, str, str]]:
    """ROLE: the (task_id, platform, chat_id) subscriptions the runner created for
    post-hangup delivery."""
    return list(source.subscriptions)


# ── Roles for the tool-call narrator (fills tool-execution silence) ───────────
# The brain runs its whole tool loop inside one run_conversation(); only assistant
# TEXT reaches the TTS, so a bare tool_call + a slow tool = dead air. The narrator
# turns the brain's tool_start/tool_complete callbacks into a short spoken line.
# Pure + deterministic: every event carries an explicit time; tick() is the
# heartbeat the live pump (and these roles) call. ``spoken`` collects the lines so
# tests assert behavior, not the (floating) timer numbers. Do NOT edit the frozen
# tests to match the code — re-confirm with the user on a failure.

class _FakeSpeechHandle:
    """Stand-in for the LiveKit SpeechHandle ``say`` returns — records whether the
    narrator interrupted this prelude (i.e. cut it so it can't trail the answer)."""

    def __init__(self) -> None:
        self.interrupted = False

    def interrupt(self) -> None:
        self.interrupted = True


def build_tool_narrator(**kwargs: Any) -> Any:
    """ROLE: a tool-call narrator whose spoken lines (and the speech handles it
    can interrupt) are collected for assertion."""
    from voice_livekit.tool_narrator import ToolNarrator

    spoken: list[str] = []
    handles: list[_FakeSpeechHandle] = []

    def say(text: str) -> _FakeSpeechHandle:
        spoken.append(text)
        h = _FakeSpeechHandle()
        handles.append(h)
        return h

    narrator = ToolNarrator(say=say, **kwargs)
    narrator.spoken = spoken  # type: ignore[attr-defined]  # reader handle
    narrator.handles = handles  # type: ignore[attr-defined]
    return narrator


def narrator_timings(narrator: Any) -> dict[str, float]:
    """ROLE: the (floating) tunables a test needs to place its event times
    relative to — the coalesce window, the watchdog delay, the reassurance cap."""
    return {
        "coalesce": narrator._coalesce,
        "watchdog": narrator._watchdog_after,
        "max_reassurances": narrator._max_reassurances,
    }


def narrator_begin_turn(narrator: Any, *, at: float = 0.0) -> None:
    """ROLE: a new assistant turn begins (resets the narrator's episode state)."""
    narrator.begin_turn(now=at)


def narrator_tool_start(narrator: Any, name: str, *, at: float = 0.0) -> None:
    """ROLE: the brain is about to run tool ``name`` (fired from its worker loop)."""
    narrator.note_tool_start(name, now=at)


def narrator_tool_complete(narrator: Any, name: str | None = None, *, at: float = 0.0) -> None:
    """ROLE: a running tool finished."""
    narrator.note_tool_complete(name, now=at)


def narrator_thinking_start(narrator: Any, *, at: float = 0.0) -> None:
    """ROLE: the brain started an LLM-inference ('thinking') phase — the dominant
    SILENT gap in a tool chain (the brain fires this around each API call)."""
    narrator.note_thinking(True, now=at)


def narrator_thinking_stop(narrator: Any, *, at: float = 0.0) -> None:
    """ROLE: a thinking phase ended. NOTE: the brain fires this redundantly /
    orphaned (real-call trace 2026-06-15), so it must NOT drive narration — it is
    bookkeeping/trace only and never ends the silent episode."""
    narrator.note_thinking(False, now=at)


def narrator_speech(narrator: Any, *, at: float = 0.0) -> None:
    """ROLE: a real assistant text delta was produced (the model is talking)."""
    narrator.note_assistant_speech(now=at)


def narrator_tick(narrator: Any, *, at: float = 0.0) -> None:
    """ROLE: the heartbeat at wall-clock ``at`` — emits a due prelude/reassurance."""
    narrator.tick(now=at)


def narrator_barge_in(narrator: Any) -> None:
    """ROLE: the user talked over the agent (cancels any pending prelude)."""
    narrator.barge_in()


def narrator_answer_delivered(narrator: Any) -> None:
    """ROLE: the turn's answer is delivered via the recovered path (no streamed
    deltas) — any prelude still in flight must be cut so it can't trail the answer."""
    narrator.cancel_pending()


def narrations(narrator: Any) -> list[str]:
    """ROLE: the ordered lines the narrator actually spoke this run."""
    return list(narrator.spoken)


def prelude_interrupts(narrator: Any) -> list[bool]:
    """ROLE: per spoken prelude, whether it was interrupted (cut) — used to assert
    a trailing filler can't play after the answer."""
    return [h.interrupted for h in narrator.handles]


# ── Roles for the per-turn I/O transparency log ──────────────────────────────
# agent.log shows user input + tool calls but not what the brain fed the model nor
# what it generated. The turn log records, per turn, the user text, the context
# threaded in, and ONLY the messages the turn produced (output beyond the context)
# so the brain's actual input/output stops being opaque. Pure core writes through
# an injected sink so it's testable without a file.

def build_turn_logger(*, system_prompt: str = "") -> Any:
    """ROLE: a turn logger whose records are collected for assertion. ``records``
    holds every row written (a leading ``call_start`` if a system prompt is set)."""
    from voice_livekit.turn_log import TurnLogger

    records: list[dict] = []
    log = TurnLogger(sink=records.append, session_id="t", system_prompt=system_prompt)
    log.records = records  # type: ignore[attr-defined]  # reader handle
    return log


def log_turn(
    log: Any, *, user: str, context_in: Any, messages_out: Any,
    spoken: str = "", error: Any = None,
    streamed: int | None = None, recovered: int | None = None,
) -> dict[str, Any]:
    """ROLE: record one turn — its user text, the context fed in, the messages the
    brain returned, what was spoken, and the answer-delivery instrument
    (``streamed`` = chars that reached the TTS via the brain's stream;
    ``recovered`` = chars the final-answer safety net had to recover)."""
    return log.record_turn(
        user=user, context_in=context_in, messages_out=messages_out,
        spoken=spoken, error=error, streamed=streamed, recovered=recovered,
    )


def logged_records(log: Any) -> list[dict[str, Any]]:
    """ROLE: every row the logger has written, in order."""
    return list(log.records)


# ── Roles for the V1.4 speaker gate (说话人验证 → 挡掉旁人) ────────────────────
# These back the FROZEN contract in test_speaker_gate_intent.py. The gate wraps the
# offline ``SherpaSTT`` as a decorator placed INSIDE LiveKit's StreamAdapter: VAD
# segments a whole utterance, the gate extracts a speaker embedding from it and
# compares to the pre-enrolled owner; only the owner's utterance is delegated to
# ASR (a stranger → empty final → no turn, and no expensive decode). Wired on 执行
# (2026-06-21). Same frozen-core / floating-shell rule — never edit the frozen test.


def speaker_gate_supported() -> bool:
    """ROLE: True once the speaker-gate path is wired (V1.4 执行). Lets the contract
    module skip-until-implemented without going red."""
    try:
        from voice_livekit.speaker_gate import SpeakerGatedSTT  # noqa: F401
        return True
    except Exception:
        return False


def build_owner_profile(embeddings: list[list[float]], *, model: str = "fake") -> Any:
    """ROLE: an enrolled-owner profile holding N reference embeddings (Q2: keep N,
    score is the MAX similarity over them)."""
    from voice_livekit.speaker_gate import OwnerProfile

    return OwnerProfile(embeddings, model=model)


def owner_profile_roundtrip(profile: Any, path: str) -> Any:
    """ROLE: persist the owner profile and load it back (the enroll-once-then-reuse
    store the registration script writes and the worker reads)."""
    from voice_livekit.speaker_gate import OwnerProfile

    profile.save(path)
    return OwnerProfile.load(path)


def owner_profile_embeddings(profile: Any) -> list[list[float]]:
    """ROLE: the reference embeddings the profile holds (round-trip fingerprint)."""
    return [[float(x) for x in e] for e in profile.embeddings]


def build_speaker_gate(
    extractor: Any, *, owner: Any, threshold: float = 0.5,
    min_speech_ms: int = 0, strict_short: bool = False,
) -> Any:
    """ROLE: the gate — extracts an embedding via ``extractor`` and verifies it
    against ``owner``. ``min_speech_ms=0`` here means 'never treat as short' so the
    delegate/threshold tests exercise the real embedding path; the short-policy
    tests pass a high ``min_speech_ms`` with a tiny clip."""
    from voice_livekit.speaker_gate import SpeakerGate

    return SpeakerGate(
        extractor=extractor, owner=owner, threshold=threshold,
        min_speech_ms=min_speech_ms, strict_short=strict_short,
    )


def speaker_verdict(gate: Any, chunks: list[Any]) -> tuple[bool, "float | None", bool]:
    """ROLE: run the gate's verdict on one utterance (list of int16 PCM chunks) and
    return ``(is_owner, score_or_None, is_short)`` — drives the threshold-boundary
    and short-policy assertions directly."""
    import numpy as np

    if chunks:
        samples = np.concatenate(
            [np.asarray(c, dtype=np.int16).astype(np.float32) / 32768.0 for c in chunks]
        )
    else:
        samples = np.zeros(0, dtype=np.float32)
    v = gate.verdict(samples, 16000)
    return (bool(v.is_owner), (None if v.score is None else float(v.score)), bool(v.short))


def build_speaker_gated_stt(inner: Any, gate: Any, *, reject_audio_sink: Any = None) -> Any:
    """ROLE: the STT decorator that plugs the gate in front of the inner offline
    ASR. ``reject_audio_sink(samples, sample_rate, info)`` (optional) is the
    debug-audio hook the live wiring sets only when VOICE_LK_SPEAKER_DEBUG_AUDIO=1."""
    from voice_livekit.speaker_gate import SpeakerGatedSTT

    return SpeakerGatedSTT(inner=inner, gate=gate, reject_audio_sink=reject_audio_sink)


def verdict_thread_ids(extractor: Any) -> list[int]:
    """ROLE: the thread id each embedding compute ran on (off-the-event-loop
    fingerprint for the gate — D1)."""
    return extractor.compute_thread_ids


def speaker_settings(env: dict[str, str]) -> dict[str, Any]:
    """ROLE: the speaker-gate settings the worker would parse for this env (flag,
    paths, threshold, short policy, debug-audio, threads) — defaults off."""
    from voice_livekit.config import voice_settings

    with _patched_env(env):
        s = voice_settings()
    return {
        "gate": s.speaker_gate,
        "model": s.speaker_model,
        "owner": s.speaker_owner,
        "threshold": s.speaker_threshold,
        "min_speech_ms": s.speaker_min_speech_ms,
        "strict_short": s.speaker_strict_short,
        "debug_audio": s.speaker_debug_audio,
        "threads": s.speaker_threads,
    }


def speaker_gate_wraps_inner(env: dict[str, str], *, extractor: Any, owner: Any) -> bool:
    """ROLE: whether the worker wraps the offline STT in the speaker gate for this
    env — true only when VOICE_LK_SPEAKER_GATE is on. Drives §7's 'gate off = inner
    passes through untouched' at the wiring seam, with no real model needed."""
    import voice_livekit.agent_worker as worker  # triggers _bootstrap_env once
    from voice_livekit.config import voice_settings
    from voice_livekit.speaker_gate import SpeakerGatedSTT

    from .fakes import FakeOfflineRecognizer

    inner = build_offline_stt(FakeOfflineRecognizer(script=[""]))  # a real non-streaming STT
    with _patched_env(env):
        s = voice_settings()
        built = worker._maybe_speaker_gate(inner, s, extractor=extractor, owner=owner)
    # gate off → the inner is returned untouched; gate on → wrapped in the decorator
    return isinstance(built, SpeakerGatedSTT)


# ── Roles for the final-answer reconciliation safety net ─────────────────────
# The brain sometimes records a final answer in its returned thread but never
# streams it (a hermes streaming quirk on post-tool turns) — the caller hears
# nothing while the brain "thinks" it replied. The net compares what was streamed
# against the brain's final assistant message and returns the unspoken remainder
# to speak now. Pure + deterministic. Do NOT edit the frozen tests to match code.

def reconcile_answer(*, streamed: str, messages: Any, barged_in: bool = False) -> str:
    """ROLE: the unspoken remainder of the brain's final answer that should be
    spoken now — ``""`` when nothing needs recovering."""
    from voice_livekit.hermes_llm import reconcile_unspoken_answer

    return reconcile_unspoken_answer(streamed, messages, barged_in=barged_in)
