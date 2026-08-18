"""FROZEN intent contract — MiniMax as a TTS provider.

Derived from ``docs/proposal-local-stt-and-minimax-tts.md`` §B and the locked
probe answers (2026-06-11): SB1=B MiniMax is the DEFAULT provider, SB3=B default
region is the international endpoint, SB2 default model is speech-2.8-turbo
(revised 2026-06-11 from hd → turbo for lower first-audio latency, user-confirmed;
still a speech-2.8-* model so the inline 语气词 cues stay on). The official
``livekit-plugins-minimax`` does the synthesis; what WE own — and pin here — is
the WIRING: provider selection, defaults, and that model/voice/region/credentials
flow through. Hermetic: asserts what gets BUILT, never connects to MiniMax.

Implemented on 执行 (2026-06-11): the bindings build the real TTS via the worker
and inspect it (no network). Do NOT edit to make code pass.

Still-OPEN (so NOT frozen): the default voice_id (SB4) and the credential source
(SB5) — both now gate whether the MiniMax default actually produces audio. See
``test_probe_pending_stt_tts.py`` + ``docs/intent-probe-local-stt-minimax-tts.md``.
"""

from __future__ import annotations

import pytest

from harness.bindings import (
    built_tts,
    default_tts_provider,
    voice_prompt_has_inline_speech_cues,
)

pytestmark = [pytest.mark.unit]

_CN = "https://api.minimaxi.com"
_INTL = "https://api-uw.minimax.io"


def _minimax_env(**extra: str) -> dict[str, str]:
    """A working MiniMax env (key present, region explicit). Override per test."""
    env = {"VOICE_LK_TTS": "minimax", "MINIMAX_API_KEY": "k", "MINIMAX_BASE_URL": _CN}
    env.update(extra)
    return env


class TestProviderSelection:
    def test_minimax_is_the_default_provider(self):
        """SB1=B — A call with nothing overridden speaks through MiniMax (the
        Chinese-first default), not ElevenLabs."""
        assert default_tts_provider() == "minimax"

    def test_elevenlabs_is_still_selectable_when_requested(self):
        """Making MiniMax the default doesn't remove ElevenLabs — VOICE_LK_TTS=
        elevenlabs still selects it. (ELEVEN_API_KEY is harness setup: building
        any TTS needs its credential, like MINIMAX_API_KEY above.)"""
        env = {"VOICE_LK_TTS": "elevenlabs", "ELEVEN_API_KEY": "k"}
        assert built_tts(env)["provider"].lower() == "elevenlabs"


class TestDefaults:
    def test_default_model_is_speech_2_8_turbo(self):
        """SB2 (revised 2026-06-11, hd → turbo for latency, user-confirmed) — the
        default MiniMax model is speech-2.8-turbo. Still speech-2.8-*, so the inline
        语气词 cues remain available; turbo just trades a little fidelity for faster
        first audio on a live call."""
        assert built_tts({"MINIMAX_API_KEY": "k"})["model"] == "speech-2.8-turbo"

    def test_default_region_is_the_international_endpoint(self):
        """SB3=B — when MINIMAX_BASE_URL is unset, the region defaults to the
        international endpoint api-uw.minimax.io."""
        assert "api-uw.minimax.io" in built_tts({"MINIMAX_API_KEY": "k"})["base_url"]


class TestInlineSpeechCues:
    def test_speech_2_8_enables_inline_cue_guidance(self):
        """SB2=B follow-on — on speech-2.8-* the voice prompt tells the brain it
        may use inline cues like (sighs)/(laughs) (the MiniMax answer to the
        ElevenLabs v3 audio tags we couldn't get over realtime streaming)."""
        assert voice_prompt_has_inline_speech_cues("minimax", "speech-2.8-hd") is True
        assert voice_prompt_has_inline_speech_cues("minimax", "speech-2.8-turbo") is True

    def test_non_2_8_models_get_no_cue_guidance(self):
        """On any non-2.8 model (or non-MiniMax provider) the prompt must NOT
        invite cues — they'd be spoken/echoed literally, the same trap as putting
        [tags] in front of a non-v3 ElevenLabs model."""
        assert voice_prompt_has_inline_speech_cues("minimax", "speech-2.6-hd") is False
        assert voice_prompt_has_inline_speech_cues("elevenlabs", "eleven_turbo_v2_5") is False


class TestConfigPassthrough:
    def test_model_and_voice_flow_into_the_built_tts(self):
        """The configured model and voice reach the MiniMax TTS, so a chosen
        Chinese female voice + model are actually what gets used."""
        d = built_tts(
            _minimax_env(
                VOICE_LK_TTS_MODEL="speech-2.6-hd",
                VOICE_LK_TTS_VOICE="Chinese (Mandarin)_Lyrical_Voice",
            )
        )
        assert d["model"] == "speech-2.6-hd"
        assert d["voice"] == "Chinese (Mandarin)_Lyrical_Voice"

    def test_region_endpoint_is_explicit_not_hardcoded(self):
        """MINIMAX_BASE_URL overrides the region — a mainland account and an
        international account each point at their own endpoint. (Exactly the class
        of bug that bit us with ElevenLabs voice/region access.)"""
        assert "minimaxi.com" in built_tts(_minimax_env(MINIMAX_BASE_URL=_CN))["base_url"]
        assert "minimax.io" in built_tts(_minimax_env(MINIMAX_BASE_URL=_INTL))["base_url"]

    def test_emotion_and_language_boost_pass_through_when_set(self):
        """Optional MiniMax knobs reach the TTS when configured (emotion for
        tone, language_boost to lock Chinese)."""
        d = built_tts(_minimax_env(VOICE_LK_TTS_EMOTION="calm", VOICE_LK_TTS_LANG_BOOST="Chinese"))
        assert d.get("emotion") == "calm"
        assert d.get("language_boost") == "Chinese"


class TestCredentials:
    def test_missing_api_key_fails_loudly(self):
        """No MINIMAX_API_KEY → building the MiniMax TTS raises a clear error; it
        never starts mute or falls back silently (the 402/403 ElevenLabs lesson:
        surface the credential problem, don't swallow it). This matters more now
        that MiniMax is the DEFAULT — a missing key must be obvious at startup."""
        with pytest.raises(Exception):
            built_tts({"VOICE_LK_TTS": "minimax", "MINIMAX_BASE_URL": _CN})
