"""Voice-call configuration — reuse hermes' model/provider resolution and add
the LiveKit STT/TTS selection.

Decisions baked in:
  * D2 — STT/TTS are LiveKit streaming plugins; provider keys/voice come from
    hermes' env.
    - TTS default = MiniMax (SB1=B, 2026-06-11): a Chinese-first vendor, more
      natural for 中文 than ElevenLabs' English voices. Default model
      speech-2.8-turbo (SB2, revised 2026-06-11 hd→turbo for lower first-audio
      latency; still speech-2.8-* so inline 语气词 cues stay on), default voice
      English_radiant_girl (SB4), default region api-uw.minimax.io international
      (SB3=B, override via MINIMAX_BASE_URL). Auth = MINIMAX_API_KEY (Bearer,
      loaded from .env; SB5=A). ElevenLabs is still selectable
      (VOICE_LK_TTS=elevenlabs) with its own gentle premade voice (Sarah,
      EXAVITQu4vr4xnSDxMaL) — note a free-tier ElevenLabs key gets HTTP 402 on
      library/cloned voices, and eleven_v3 can't stream (auto-downgraded, see
      streaming_tts_model). NOT openai (its plugin pins openai>=2.36, conflicts
      with hermes' openai==2.24.0 — milestone 0).
    - STT default = deepgram (cloud). Local streaming STT (sherpa-onnx
      Paraformer) is opt-in via VOICE_LK_STT=sherpa (SA3) — see sherpa_stt.py;
      model dir from VOICE_LK_STT_MODEL_DIR.
  * STT language is LOCKED to a single language (default zh-CN / nova-2-general)
    rather than Deepgram's `multi` mode. `multi` runs per-segment language ID +
    code-switching; with streaming interim_results that detection flip-flops and
    garbles the transcript (mixed scripts/pinyin). Locking the language removes
    the ambiguity. nova-2-general has mature monolingual Mandarin support; nova-3
    is tuned for English + its `multi` set. Override via VOICE_LK_STT_LANG /
    VOICE_LK_STT_MODEL (e.g. en-US, zh-TW for Traditional, or multi to restore).
  * P3 — the brain is built with a concise, no-markdown VOICE system prompt.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .hermes_llm import VOICE_PROFILE

# P3: concise, speech-friendly instruction layered on top of hermes' own prompt.
# Written for an ElevenLabs voice (gentle female by default) — see
# docs/Best practices.md: punctuation drives pacing, and numbers/symbols must be
# spelled out as words or the engine mispronounces them.
VOICE_SYSTEM_PROMPT = (
    "You're on a live voice call with the user. Be warm, friendly, and natural — "
    "like a thoughtful friend chatting on the phone. Keep replies short and "
    "conversational, usually one or two sentences, and respond to what they just "
    "said before moving on. "
    "Everything you say is read aloud by a speech engine, so write for the ear, "
    "not the eye: no markdown, asterisks, bullet points, headings, code blocks, "
    "tables, or emojis. Let natural punctuation carry the rhythm — a comma or an "
    "ellipsis for a gentle pause, a dash for a quick aside — so it never sounds "
    "rushed. "
    "Say things the way a person would speak them: write out numbers, money, "
    "dates, times, units, symbols, and web addresses as words (\"$42.50\" becomes "
    "\"forty-two dollars and fifty cents\"; \"3pm\" becomes \"three p m\"; "
    "\"elevenlabs.io\" becomes \"eleven labs dot io\"), and expand abbreviations. "
    "If you need a tool, use it quietly and then sum up the result in a sentence. "
    "Reply in the same language the user speaks; when that language is Chinese, "
    "always use Simplified Chinese characters (简体中文), never Traditional."
)

# Eleven v3 ONLY. Bracketed audio tags add vocal expression on the v3 model;
# turbo/flash/multilingual would read the brackets ALOUD ("open bracket warmly
# close bracket"), so this block is appended to the prompt only when the TTS
# model is eleven_v3 (see voice_system_prompt). Tags are matched to the gentle
# default voice — soft cues only, never harsh ones (docs/Best practices.md
# §Audio tags: match tags to the voice's character).
#
# Reality check: v3 does not run on the realtime streaming websocket (see
# streaming_tts_model), so on a live LiveKit call this block is never reached.
# It's kept for a non-streaming/offline TTS setup that can use v3.
AUDIO_TAG_GUIDANCE = (
    " To sound more human you may sprinkle in ElevenLabs audio tags — bracketed "
    "cues placed right before the words they color, e.g. \"[warmly] Of course, I "
    "can help with that.\" or \"That's wonderful! [laughs]\". Stick to soft, "
    "gentle tags that suit this calm female voice — [warmly], [softly], [gently], "
    "[reassuringly], [smiling], [laughs], [sighs], [curious] — and never harsh "
    "ones like [shouts] or [angry]. Use them sparingly: at most one per reply, "
    "and only when it genuinely fits. Tags describe how a line sounds, never "
    "physical actions or sound effects."
)


# MiniMax speech-2.8-* ONLY. These models render inline parenthetical speech
# cues — (sighs)/(laughs)/(breath)… — written into the TEXT (MiniMax docs: 语气词
# 标签, only speech-2.8-hd/turbo). Other MiniMax models (2.6/02/01) and other
# providers would read the parentheses aloud, so this is appended only for
# speech-2.8-*. It's MiniMax's answer to the ElevenLabs v3 audio tags we couldn't
# get over realtime streaming.
MINIMAX_SPEECH_CUE_GUIDANCE = (
    " To sound more human you may, sparingly, drop in MiniMax speech cues — short "
    "parenthetical sounds placed inline, e.g. \"当然可以 (chuckle)，我来帮你。\" or "
    "\"嗯 (sighs)，这确实有点麻烦。\". Use gentle ones that fit a warm voice — "
    "(laughs), (chuckle), (sighs), (breath), (humming) — at most one per reply and "
    "only when it genuinely fits. A cue names a sound, never an action."
)


# V1.2 接线员×Worker — appended ONLY when the brain actually holds the kanban
# dispatch tools (D2: global config `toolsets` includes "kanban"; detected by
# dispatch_tools_available). Without those tools this would tell the brain to call
# something it doesn't have, so it's gated off. This is what turns the brain from
# a do-everything assistant into an OPERATOR (接线员): it keeps talking to the
# caller and hands time-consuming work to background workers instead of grinding
# through it on the live call (the "long silence while it works" complaint). The
# earlier "use a tool quietly" line still governs quick lookups; for dispatches
# this block overrides it — speak first, never create a task in silence.
OPERATOR_DISPATCH_PLAYBOOK = (
    " You're the operator on this line (接线员): your job is to talk with the caller, "
    "not to personally grind through long work. Anything quick — a fact, a short "
    "calculation, a one-step lookup — just answer right away. But for work that "
    "takes real time or several steps (digging through files, research, building a "
    "report, running a multi-step job), do NOT do it yourself on the call and fall "
    "silent: hand it to a worker with kanban_create and let it run in the "
    "background. "
    "Before you dispatch, talk the task through with the caller in a sentence or "
    "two — what exactly they want, what the finished thing should look like, any "
    "deadline — and only create the task once they've confirmed. "
    "Never call kanban_create in silence: say a short line FIRST so they hear you "
    "moving, e.g. \"好，这个我来安排\" or \"行，我现在就派下去\", then create the "
    "task, then tell them it's on its way, e.g. \"任务已经派下去了\". "
    "If they ask how a task is doing, look it up with kanban_show or kanban_list "
    "and tell them the real status — running, blocked, or done — never guess. A "
    "worker reports back when it finishes, so you don't have to wait on the line. "
    "When the caller refers to a file or to \"materials\" they left for you, look in "
    "~/.hermes/inbox/ first — that's their default drop folder — browse it with "
    "search_files and read with read_file. Always use ABSOLUTE paths (e.g. "
    "/Users/you/report.md or ~/.hermes/inbox/report.md), never a bare relative name "
    "— and ESPECIALLY when you put a path into a kanban_create task, since the "
    "worker runs in its own directory where a relative path would not resolve."
)


def voice_system_prompt(
    tts_provider: str = "", tts_model: str = "", *, dispatch_enabled: bool = False
) -> str:
    """The voice system prompt, with optional guidance appended only when it applies.

    - ``dispatch_enabled`` → the operator-dispatch playbook (V1.2): added only when
      the brain actually has the kanban tools (``dispatch_tools_available``), so we
      never instruct it to call a tool it lacks.
    - MiniMax speech-2.8-* → inline parenthetical cues ((sighs)/(laughs)).
    - ElevenLabs eleven_v3 → bracketed audio tags ([warmly]/[laughs]).
    Any other provider/model renders no markup, so nothing is appended — otherwise
    the markup is spoken aloud (the trap that bit us with v3 tags on a non-v3
    voice). For ElevenLabs the live path runs through ``streaming_tts_model``
    first, which downgrades ``eleven_v3``, so that branch never fires on a real
    call; it's kept for an offline/non-streaming setup.
    """
    prompt = VOICE_SYSTEM_PROMPT
    if dispatch_enabled:
        prompt += OPERATOR_DISPATCH_PLAYBOOK
    if tts_provider == "minimax" and tts_model.startswith("speech-2.8"):
        return prompt + MINIMAX_SPEECH_CUE_GUIDANCE
    if tts_model == "eleven_v3":
        return prompt + AUDIO_TAG_GUIDANCE
    return prompt


def dispatch_tools_available() -> bool:
    """True when the operator brain actually holds the kanban dispatch tools (D2 —
    global config ``toolsets`` includes ``kanban``). The dispatch playbook is added
    to the prompt only when this holds, so the brain is never told to delegate via
    a tool it doesn't have. Conservative: any import/registry error → False.

    Override with ``VOICE_LK_DISPATCH=1/0`` (force the playbook on/off without
    touching the registry — handy for a console smoke test or to suppress it).
    """
    override = os.getenv("VOICE_LK_DISPATCH", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    try:
        import model_tools

        names = {
            d["function"]["name"]
            for d in model_tools.get_tool_definitions(quiet_mode=True)
        }
    except Exception:
        return False
    return "kanban_create" in names


# ElevenLabs serves only some models over the realtime streaming websocket the
# LiveKit plugin uses (`.../multi-stream-input`). `eleven_v3` is NOT one of them
# — it's HTTP-only / research-preview, so the streaming handshake is rejected
# with HTTP 403 (aiohttp WSServerHandshakeError → APIConnectionError "could not
# connect to ElevenLabs"). We map it to a streaming model so a live call never
# dies on TTS. Consequence: audio tags (v3-only) are not available on live calls.
_NON_STREAMING_TTS_MODELS = frozenset({"eleven_v3"})
STREAMING_TTS_FALLBACK = "eleven_turbo_v2_5"


def streaming_tts_model(model: str) -> str:
    """Map a requested ElevenLabs model onto one the realtime websocket accepts.

    Returns ``model`` unchanged for streaming-capable models; downgrades the
    non-streaming ones (``eleven_v3``) to ``STREAMING_TTS_FALLBACK``. The caller
    should use the returned value for BOTH the TTS plugin and the prompt so they
    never disagree (a v3 prompt + non-v3 voice would speak bracket tags aloud).
    """
    return STREAMING_TTS_FALLBACK if model in _NON_STREAMING_TTS_MODELS else model


# Per-provider model/voice defaults (model/voice are shared env keys, but each
# provider names them differently — so the default depends on which provider is
# selected). Override either with VOICE_LK_TTS_MODEL / VOICE_LK_TTS_VOICE.
_TTS_DEFAULTS = {
    "minimax": {"model": "speech-2.8-turbo", "voice": "English_radiant_girl"},
    "elevenlabs": {"model": "eleven_turbo_v2_5", "voice": "EXAVITQu4vr4xnSDxMaL"},
}
DEFAULT_MINIMAX_BASE_URL = "https://api-uw.minimax.io"  # international (SB3=B)
# Where the local sherpa-onnx Paraformer model lives by default (opt-in STT).
DEFAULT_SHERPA_MODEL_DIR = os.path.expanduser(
    "~/.hermes/models/sherpa-onnx-streaming-paraformer-bilingual-zh-en"
)
# Where the local sherpa-onnx Qwen3-ASR (offline) model lives by default
# (opt-in via VOICE_LK_STT=qwen3; V1.3). Holds conv_frontend/encoder/decoder.onnx
# plus the tokenizer files (vocab.json / merges.txt / tokenizer_config.json).
DEFAULT_QWEN3_MODEL_DIR = os.path.expanduser("~/.hermes/models/sherpa-onnx-qwen3-asr")
# V1.4 speaker gate: where the speaker-embedding model (CAM++ zh-cn, ~28MB) and the
# enrolled owner voiceprint live by default (opt-in via VOICE_LK_SPEAKER_GATE=1).
DEFAULT_SPEAKER_MODEL = os.path.expanduser(
    "~/.hermes/models/speaker/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
DEFAULT_SPEAKER_OWNER = os.path.expanduser("~/.hermes/voiceprints/owner.json")


def _env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean env var: 1/true/yes/on (case-insensitive) → True; empty/unset
    → ``default``; anything else → False."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class VoiceSettings:
    stt_provider: str = "deepgram"
    stt_model: str = "nova-2-general"
    stt_language: str = "zh-CN"
    stt_model_dir: str = DEFAULT_SHERPA_MODEL_DIR  # local STT (sherpa) model dir
    stt_threads: int = 1
    stt_max_new_tokens: int = 128       # offline Qwen3: max tokens generated per utterance
    stt_hotwords: str = ""              # offline Qwen3: comma-separated hotwords
    # V1.4 speaker gate (opt-in; defaults off → old behavior unchanged)
    speaker_gate: bool = False          # VOICE_LK_SPEAKER_GATE — verify speaker before ASR
    speaker_model: str = DEFAULT_SPEAKER_MODEL    # embedding .onnx (CAM++ zh-cn)
    speaker_owner: str = DEFAULT_SPEAKER_OWNER    # enrolled owner voiceprint json
    speaker_threshold: float = 0.5      # cosine accept threshold (M9 calibrates)
    speaker_min_speech_ms: int = 600    # below this an utterance is "short" (Q1)
    speaker_strict_short: bool = False  # short utterance: False=fail-open, True=reject
    speaker_debug_audio: bool = False   # dump rejected audio for tuning (Q6; off for release)
    speaker_threads: int = 1            # embedding extraction threads
    tts_provider: str = "minimax"
    tts_model: str = "speech-2.8-turbo"
    tts_voice: str = "English_radiant_girl"
    tts_emotion: str = ""               # optional MiniMax emotion
    tts_lang_boost: str = ""            # optional MiniMax language_boost
    minimax_base_url: str = DEFAULT_MINIMAX_BASE_URL
    profile: str = VOICE_PROFILE


def voice_settings() -> VoiceSettings:
    """STT/TTS selection from env (reusing hermes' key conventions). Model/voice
    defaults are resolved per the selected TTS provider."""
    tts_provider = os.getenv("VOICE_LK_TTS", "minimax").strip().lower()
    td = _TTS_DEFAULTS.get(tts_provider, {})
    stt_provider = os.getenv("VOICE_LK_STT", "deepgram").strip().lower()
    # Default model dir is provider-aware: offline Qwen3 lives elsewhere than the
    # streaming Paraformer dir (both overridable via VOICE_LK_STT_MODEL_DIR).
    default_model_dir = (
        DEFAULT_QWEN3_MODEL_DIR if stt_provider == "qwen3" else DEFAULT_SHERPA_MODEL_DIR
    )
    return VoiceSettings(
        stt_provider=stt_provider,
        stt_model=os.getenv("VOICE_LK_STT_MODEL", "nova-2-general").strip(),
        stt_language=os.getenv("VOICE_LK_STT_LANG", "zh-CN").strip(),
        stt_model_dir=os.getenv("VOICE_LK_STT_MODEL_DIR", default_model_dir).strip(),
        stt_threads=int(os.getenv("VOICE_LK_STT_THREADS", "1") or "1"),
        stt_max_new_tokens=int(os.getenv("VOICE_LK_STT_MAX_NEW_TOKENS", "128") or "128"),
        stt_hotwords=os.getenv("VOICE_LK_STT_HOTWORDS", "").strip(),
        speaker_gate=_env_bool("VOICE_LK_SPEAKER_GATE", False),
        speaker_model=os.getenv("VOICE_LK_SPEAKER_MODEL", DEFAULT_SPEAKER_MODEL).strip(),
        speaker_owner=os.getenv("VOICE_LK_SPEAKER_OWNER", DEFAULT_SPEAKER_OWNER).strip(),
        speaker_threshold=float(os.getenv("VOICE_LK_SPEAKER_THRESHOLD", "0.5") or "0.5"),
        speaker_min_speech_ms=int(os.getenv("VOICE_LK_SPEAKER_MIN_SPEECH_MS", "600") or "600"),
        speaker_strict_short=_env_bool("VOICE_LK_SPEAKER_STRICT_SHORT", False),
        speaker_debug_audio=_env_bool("VOICE_LK_SPEAKER_DEBUG_AUDIO", False),
        speaker_threads=int(os.getenv("VOICE_LK_SPEAKER_THREADS", "1") or "1"),
        tts_provider=tts_provider,
        tts_model=os.getenv("VOICE_LK_TTS_MODEL", td.get("model", "")).strip(),
        tts_voice=os.getenv("VOICE_LK_TTS_VOICE", td.get("voice", "")).strip(),
        tts_emotion=os.getenv("VOICE_LK_TTS_EMOTION", "").strip(),
        tts_lang_boost=os.getenv("VOICE_LK_TTS_LANG_BOOST", "").strip(),
        minimax_base_url=os.getenv("MINIMAX_BASE_URL", DEFAULT_MINIMAX_BASE_URL).strip(),
    )


def build_hermes_agent(
    profile: str = VOICE_PROFILE,
    *,
    tts_provider: str = "",
    tts_model: str = "",
    dispatch_enabled: bool = False,
):
    """Construct one hermes ``AIAgent`` for a call, with the voice prompt.

    Mirrors the standalone construction path in ``hermes_cli/oneshot.py`` (config
    + runtime-provider resolution) so a voice call honours the user's configured
    model, provider, keys and fallback chain. Called once per call by the
    entrypoint; not exercised by the unit contract (which uses FakeBrain).

    ``tts_provider``/``tts_model`` select the brain's prompt: expressive-markup
    guidance (MiniMax speech-2.8 cues, or ElevenLabs v3 tags) is included only
    when the TTS can render it — the brain produces the words, so the instruction
    must reach hermes, not just LiveKit's Agent. ``dispatch_enabled`` likewise adds
    the operator-dispatch playbook when the brain holds the kanban tools (V1.2).
    """
    from hermes_cli.config import load_config
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent

    cfg = load_config()
    model_cfg = cfg.get("model") or {}
    if isinstance(model_cfg, str):
        cfg_model = model_cfg
    else:
        cfg_model = model_cfg.get("default") or model_cfg.get("model") or ""
    effective_model = os.getenv("HERMES_INFERENCE_MODEL", "").strip() or cfg_model

    runtime = resolve_runtime_provider(
        requested=os.getenv("HERMES_INFERENCE_PROVIDER", "").strip() or None,
        target_model=effective_model or None,
        explicit_base_url=None,
    )

    return AIAgent(
        api_key=runtime.get("api_key"),
        base_url=runtime.get("base_url"),
        provider=runtime.get("provider"),
        api_mode=runtime.get("api_mode"),
        model=effective_model,
        quiet_mode=True,
        platform="voice_livekit",
        ephemeral_system_prompt=voice_system_prompt(
            tts_provider, tts_model, dispatch_enabled=dispatch_enabled
        ),
        credential_pool=runtime.get("credential_pool"),
    )
