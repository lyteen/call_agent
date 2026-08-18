"""LiveKit Agent worker — the new hermes voice-call entrypoint.

Run it like any LiveKit agent:

    python -m voice_livekit.agent_worker console   # local mic/speaker, no server
    python -m voice_livekit.agent_worker dev       # connect to a LiveKit server
    python -m voice_livekit.agent_worker start      # production

Required env for `dev`/`start` (milestone 2/3, manual):
    LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET   # the LiveKit server
    MINIMAX_API_KEY                                    # TTS (DEFAULT provider)
    DEEPGRAM_API_KEY                                   # STT (default provider)
    plus hermes' own model/provider keys               # the brain

TTS: MiniMax is the default (Chinese-first). Tuning — VOICE_LK_TTS_MODEL
(default speech-2.8-hd; speech-2.8-* unlocks inline 语气词 cues), VOICE_LK_TTS_VOICE
(default English_radiant_girl), MINIMAX_BASE_URL (default international
api-uw.minimax.io; set api.minimaxi.com for a mainland account),
VOICE_LK_TTS_EMOTION / VOICE_LK_TTS_LANG_BOOST. Use ElevenLabs instead with
VOICE_LK_TTS=elevenlabs (+ ELEVEN_API_KEY, VOICE_LK_TTS_VOICE).

STT: Deepgram is the default. For local/offline streaming STT set
VOICE_LK_STT=sherpa and VOICE_LK_STT_MODEL_DIR=<paraformer model dir> (download
once; see docs/proposal-local-stt-and-minimax-tts.md §A).

These are auto-loaded from a ``.env`` at startup (see ``_bootstrap_env``), so
you don't have to ``export`` them each time. Put them in ``~/.hermes/.env``
(alongside your hermes keys) or in ``hermes-agent/.env`` — ONE var per line:

    LIVEKIT_URL=wss://your-project.livekit.cloud
    LIVEKIT_API_KEY=APIxxxxxxxx
    LIVEKIT_API_SECRET=xxxxxxxx
    MINIMAX_API_KEY=xxxxxxxx
    DEEPGRAM_API_KEY=xxxxxxxx

The brain (hermes AIAgent) is wrapped by HermesLLM and dropped into LiveKit's
AgentSession in place of a normal LLM. STT/TTS/VAD are LiveKit streaming plugins.
"""

from __future__ import annotations

import logging
import pathlib

from livekit.agents import (
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
)
from livekit.plugins import silero

# Pre-import plugins on the main thread so their Plugin.register_plugin()
# calls run on the main thread. In console mode, the event loop and job
# entrypoint run on a background thread; lazy-importing plugins in that
# thread causes a "Plugins must be registered on the main thread" RuntimeError.
try:
    from livekit.plugins import deepgram
except ImportError:
    pass

try:
    from livekit.plugins import minimax
except ImportError:
    pass

try:
    from livekit.plugins import elevenlabs
except ImportError:
    pass


from .config import (
    build_hermes_agent,
    dispatch_tools_available,
    streaming_tts_model,
    voice_settings,
    voice_system_prompt,
)
from .hermes_llm import CallSession
from .reply_tts import HermesVoiceAgent
from .task_runtime import start_task_bridge
from .tool_narrator import start_tool_narrator
from .turn_log import start_turn_log

logger = logging.getLogger("voice_livekit")


def _bootstrap_env() -> None:
    """Load LiveKit + provider keys from a ``.env`` so they don't need exporting.

    Reuses hermes' own loader (``load_hermes_dotenv``) for consistency: it reads
    ``~/.hermes/.env`` (the user file where hermes model keys already live) and
    then ``hermes-agent/.env`` as a project fallback, and ASCII-sanitizes
    credential values — important because ``LIVEKIT_API_SECRET`` /
    ``*_API_KEY`` become HTTP header values. Precedence (hermes' rule):
    ``~/.hermes/.env`` is loaded with override and BEATS a stale shell export;
    ``hermes-agent/.env`` only fills vars not already set. Runs at import (also
    in each job subprocess) so the values are present before the CLI reads
    ``LIVEKIT_URL`` and before the STT/TTS plugins read their keys.

    Note: each var must be on its OWN line — ``KEY=a KEY2=b`` on one line is
    parsed by dotenv as ``KEY="a KEY2=b"`` (KEY2 never gets set).
    """
    try:
        from hermes_cli.env_loader import load_hermes_dotenv
    except Exception:  # hermes not importable for some reason — fall back to env
        logger.debug("hermes env loader unavailable; relying on the process env")
        return
    project_env = pathlib.Path(__file__).resolve().parent.parent / ".env"
    try:
        loaded = load_hermes_dotenv(project_env=project_env)
        if loaded:
            logger.info("loaded env from %s", ", ".join(str(p) for p in loaded))
    except Exception:
        logger.exception("failed to load .env (continuing with current environment)")


_bootstrap_env()

server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    # Load the VAD once per worker process (reused across calls).
    proc.userdata["vad"] = silero.VAD.load()
    # If using the local STT, load the (large, CPU) Paraformer recognizer once
    # per worker and share it across calls — same idea as the VAD.
    s = voice_settings()
    if s.stt_provider in ("sherpa", "local"):
        from .sherpa_stt import build_paraformer_recognizer

        proc.userdata["sherpa_recognizer"] = build_paraformer_recognizer(
            s.stt_model_dir, num_threads=s.stt_threads
        )
    elif s.stt_provider == "qwen3":
        # Offline Qwen3-ASR recognizer (large, CPU/LLM): build once per worker.
        from .sherpa_stt import build_qwen3_recognizer

        proc.userdata["qwen3_recognizer"] = build_qwen3_recognizer(
            s.stt_model_dir,
            num_threads=s.stt_threads,
            max_new_tokens=s.stt_max_new_tokens,
            hotwords=s.stt_hotwords,
        )

    # V1.4 speaker gate (opt-in): load the embedding extractor + enrolled owner once
    # per worker, like the VAD/recognizer. Only the offline qwen3 path hosts the gate.
    if s.speaker_gate and s.stt_provider == "qwen3":
        from .speaker_gate import build_speaker_extractor, load_owner_profile

        proc.userdata["speaker_extractor"] = build_speaker_extractor(
            s.speaker_model, num_threads=s.speaker_threads
        )
        proc.userdata["owner_profile"] = load_owner_profile(s.speaker_owner)


server.setup_fnc = prewarm


def _maybe_speaker_gate(inner, s, *, extractor=None, owner=None):
    """V1.4: wrap the offline STT in the speaker gate when VOICE_LK_SPEAKER_GATE is
    on; otherwise return it untouched (gate off = zero change to the old path). The
    gate verifies each VAD-segmented utterance against the enrolled owner so a
    bystander's voice never becomes a turn. ``extractor`` / ``owner`` are the
    prewarmed embedding extractor + loaded owner profile."""
    if not s.speaker_gate:
        return inner
    from .speaker_gate import SpeakerGate, SpeakerGatedSTT, make_wav_reject_sink

    gate = SpeakerGate(
        extractor=extractor,
        owner=owner,
        threshold=s.speaker_threshold,
        min_speech_ms=s.speaker_min_speech_ms,
        strict_short=s.speaker_strict_short,
    )
    reject_sink = None
    if s.speaker_debug_audio:
        # Debug only — dumps rejected audio for threshold tuning; remove for release.
        reject_sink = make_wav_reject_sink(
            pathlib.Path("~/.hermes/voice_logs/speaker_rejects").expanduser()
        )
    return SpeakerGatedSTT(inner=inner, gate=gate, reject_audio_sink=reject_sink)


def _build_stt(
    s, recognizer=None, *, qwen3_recognizer=None, vad=None,
    speaker_extractor=None, owner_profile=None,
):
    if s.stt_provider == "deepgram":
        from livekit.plugins import deepgram

        return deepgram.STT(model=s.stt_model, language=s.stt_language)
    if s.stt_provider in ("sherpa", "local"):
        from .sherpa_stt import SherpaSTT

        # Reuse the prewarmed recognizer if present; else build per call.
        if recognizer is not None:
            return SherpaSTT(recognizer=recognizer, language=_stt_language_tag(s))
        return SherpaSTT(
            model_dir=s.stt_model_dir,
            num_threads=s.stt_threads,
            language=_stt_language_tag(s),
        )
    if s.stt_provider == "qwen3":
        # Offline Qwen3-ASR: a non-streaming SherpaSTT wrapped in StreamAdapter,
        # which uses the VAD to segment utterances and calls recognize() per
        # utterance. Reuse the prewarmed recognizer + the worker's Silero VAD.
        from livekit.agents import stt as stt_mod

        from .sherpa_stt import SherpaSTT

        if qwen3_recognizer is not None:
            offline = SherpaSTT(
                recognizer=qwen3_recognizer, language=_stt_language_tag(s), offline=True
            )
        else:
            offline = SherpaSTT(
                model_dir=s.stt_model_dir,
                num_threads=s.stt_threads,
                language=_stt_language_tag(s),
                offline=True,
                max_new_tokens=s.stt_max_new_tokens,
                hotwords=s.stt_hotwords,
            )
        # V1.4: optionally gate by speaker BEFORE the StreamAdapter — the gate is a
        # non-streaming STT decorator, so it sits where the offline recognizer does
        # and the VAD-segmented utterance reaches it whole.
        gated = _maybe_speaker_gate(
            offline, s, extractor=speaker_extractor, owner=owner_profile
        )
        return stt_mod.StreamAdapter(stt=gated, vad=vad)
    # extensible: add other LiveKit streaming STT providers here
    raise ValueError(f"unsupported VOICE_LK_STT={s.stt_provider!r}")


def _stt_language_tag(s) -> str:
    # The Paraformer model is zh/en bilingual; tag transcripts with the primary
    # language (strip region, e.g. zh-CN → zh).
    return (s.stt_language or "zh").split("-")[0]


def _build_tts(s):
    if s.tts_provider == "minimax":
        from livekit.plugins import minimax

        kwargs = {
            "model": s.tts_model,
            "voice": s.tts_voice,
            "base_url": s.minimax_base_url,
            "audio_format": "pcm",  # Bypass MP3 decoding thread (prevents PyAV crashes/push-after-close race)
        }
        if s.tts_emotion:
            kwargs["emotion"] = s.tts_emotion
        if s.tts_lang_boost:
            kwargs["language_boost"] = s.tts_lang_boost
        # MINIMAX_API_KEY is read from the env by the plugin (loaded from .env).
        return minimax.TTS(**kwargs)
    if s.tts_provider == "elevenlabs":
        from livekit.plugins import elevenlabs

        if s.tts_voice:
            return elevenlabs.TTS(model=s.tts_model, voice_id=s.tts_voice)
        return elevenlabs.TTS(model=s.tts_model)
    # extensible: add other LiveKit streaming TTS providers here
    raise ValueError(f"unsupported VOICE_LK_TTS={s.tts_provider!r}")


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}
    s = voice_settings()

    # ElevenLabs eleven_v3 can't use the realtime streaming endpoint (403
    # handshake), so downgrade it before anything reads it. Use the SAME effective
    # model for the TTS plugin and the prompt so a v3 prompt never pairs with a
    # non-v3 voice (which would speak bracket tags aloud). No-op for MiniMax.
    # See config.streaming_tts_model.
    if s.tts_provider == "elevenlabs":
        requested_tts_model = s.tts_model
        s.tts_model = streaming_tts_model(requested_tts_model)
        if s.tts_model != requested_tts_model:
            logger.warning(
                "ElevenLabs %s isn't available on the realtime streaming endpoint; "
                "using %s. Audio tags need v3 and aren't supported on live calls.",
                requested_tts_model,
                s.tts_model,
            )

    # V1.2 — does this operator brain actually hold the kanban dispatch tools? If
    # so, give it the operator-dispatch playbook (delegate heavy work, discuss
    # first, announce, report real status) so it stops grinding through long jobs
    # on the live call. Detected once here and applied to BOTH the brain's prompt
    # and LiveKit's Agent instructions so they never disagree.
    dispatch_enabled = dispatch_tools_available()

    # One hermes brain bound for the lifetime of this call (D4). The brain
    # produces the words, so expressive-markup guidance (MiniMax speech-2.8 cues /
    # ElevenLabs v3 tags) is selected here by the TTS provider+model.
    agent = build_hermes_agent(
        profile=s.profile,
        tts_provider=s.tts_provider,
        tts_model=s.tts_model,
        dispatch_enabled=dispatch_enabled,
    )
    call = CallSession(agent, profile=s.profile)

    session: AgentSession = AgentSession(
        stt=_build_stt(
            s,
            recognizer=ctx.proc.userdata.get("sherpa_recognizer"),
            qwen3_recognizer=ctx.proc.userdata.get("qwen3_recognizer"),
            vad=ctx.proc.userdata["vad"],
            speaker_extractor=ctx.proc.userdata.get("speaker_extractor"),
            owner_profile=ctx.proc.userdata.get("owner_profile"),
        ),
        llm=call.llm,                 # ← the only new seam: hermes brain as the LLM
        tts=_build_tts(s),
        vad=ctx.proc.userdata["vad"],
        # Use plain VAD-based interruption, not LiveKit's cloud "adaptive"
        # detector. In `dev` mode that detector is auto-enabled and opens a WS to
        # LiveKit's inference endpoint (/bargein); against a self-hosted server or
        # a project without inference access it fails with status 1006 and retries
        # noisily. We already drive barge-in ourselves from `user_state_changed`
        # below, so VAD detection is all we need here.
        turn_handling={"interruption": {"mode": "vad"}},
    )

    # V1.2 — task separation: the operator dispatches work to async Kanban workers
    # and a session-scoped bridge announces completions back into the live call,
    # falling back to an IM channel after hang-up. No-op if the operator never
    # dispatches; never breaks the call if kanban is unavailable. The bridge reads
    # agent/user state below to pick a polite moment to speak.
    bridge = start_task_bridge(session=session, room_name=ctx.room.name)
    if bridge is not None:
        ctx.add_shutdown_callback(bridge.aclose)

    # Fill the dead air while the brain runs tools (read_file / kanban_create /
    # …): the brain's whole agent loop runs inside one run_conversation() and only
    # assistant TEXT reaches the TTS, so a bare tool_call + a slow tool = silence
    # that feels like a dropped call. The narrator wires the brain's tool_start /
    # tool_complete callbacks (which HermesLLMStream sets per turn) into short
    # spoken preludes, coalesced per silent episode and suppressed when the model
    # narrates itself. No-op if disabled (VOICE_LK_TOOL_NARRATION=0).
    import asyncio

    narrator = start_tool_narrator(session=session, loop=asyncio.get_running_loop())
    if narrator is not None:
        call.llm.attach_narrator(narrator)
        ctx.add_shutdown_callback(narrator.aclose)

    # Make the brain's per-turn input/output transparent: one JSON line per turn
    # (user text, the context fed in, the messages generated, what was spoken) so
    # agent.log isn't the only window and the actual generation isn't opaque.
    # No-op if disabled (VOICE_LK_TURN_LOG_ENABLED=0).
    call_prompt = voice_system_prompt(
        s.tts_provider, s.tts_model, dispatch_enabled=dispatch_enabled
    )
    turn_log = start_turn_log(
        room_name=ctx.room.name,
        session_id=ctx.room.name,
        system_prompt=call_prompt,
    )
    if turn_log is not None:
        call.llm.attach_turn_log(turn_log)
        if hasattr(turn_log, "aclose"):
            ctx.add_shutdown_callback(turn_log.aclose)

    # Barge-in (P1): when the user starts speaking while the agent is mid-turn,
    # stop the brain's tool loop and record only what was spoken. LiveKit
    # truncates its own TTS/transcript automatically; we mirror that into hermes.
    agent_speaking = {"on": False}

    @session.on("agent_state_changed")
    def _on_agent_state(ev) -> None:
        new_state = getattr(ev, "new_state", None)
        agent_speaking["on"] = new_state in ("thinking", "speaking")
        if bridge is not None:
            bridge.view.agent_state = new_state or "idle"

    @session.on("user_state_changed")
    def _on_user_state(ev) -> None:
        new_state = getattr(ev, "new_state", None)
        if bridge is not None:
            bridge.view.user_state = new_state or "listening"
        if new_state == "speaking" and agent_speaking["on"]:
            try:
                call.barge_in()
            except Exception:
                logger.exception("barge-in interrupt failed")

    # The narrator's filler rides the reply's own TTS stream (flushed immediately so
    # it speaks during the silent gap, before the answer) — HermesVoiceAgent's
    # tts_node owns that wiring. With no narrator it's a plain Agent.
    await session.start(
        agent=HermesVoiceAgent(instructions=call_prompt, narrator=narrator),
        room=ctx.room,
    )


if __name__ == "__main__":
    cli.run_app(server)
