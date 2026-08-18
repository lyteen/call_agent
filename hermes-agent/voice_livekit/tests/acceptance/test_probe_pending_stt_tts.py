"""Behaviors still OPEN for the two new providers — the probes in
``docs/intent-probe-local-stt-minimax-tts.md``.

These are genuinely undecided (user-choice) forks. Each becomes a frozen test in
``test_local_stt_intent.py`` / ``test_minimax_tts_intent.py`` once you pick.
Skipped (``probe_pending``) until then.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.probe_pending]


class TestLocalSttOpen:
    def test_SA1_input_ends_without_an_endpoint(self):
        """SA1 — The audio stream ends while the recognizer has interim text but
        never reported an endpoint:
            A. emit a FINAL from the pending text (don't lose the last words)
            B. drop it (only sherpa-detected endpoints finalize)   [DEFAULTED]
        Implemented as B: the frozen 'growing speech → interims, no finals'
        contract (test_local_stt_intent.py) favors B, and endpoints fire on
        trailing silence in real calls. Veto to A if you'd rather keep the
        partial — that would relax the interim test (a re-alignment event)."""
        pytest.skip("SA1 defaulted B — veto to A in the probe doc")

    def test_SA2_default_paraformer_model(self):
        """SA2 — Default local model:
            A. bilingual zh-en (Mandarin + English)        [defaulted]
            B. trilingual zh-cantonese-en (adds 粤语)
        Stakes: low-med (swap a directory)."""
        pytest.skip("SA2 defaulted A — veto in the probe doc")


class TestMinimaxTtsOpen:
    # SB1 (default provider=MiniMax), SB2 (default model=speech-2.8-hd) and
    # SB3 (default region=international) were LOCKED 2026-06-11 and promoted to
    # test_minimax_tts_intent.py. What's left now GATES the working default:

    def test_SB4_default_minimax_voice(self):
        """SB4 — Default MiniMax voice_id (a gentle Chinese female), e.g.
        Chinese (Mandarin)_Lyrical_Voice. Overridable via VOICE_LK_TTS_VOICE.
        Stakes: NOW HIGH — with MiniMax as the default (SB1=B), the call has no
        usable voice until this is set."""
        pytest.skip("SB4 open — give a voice_id in the probe doc")

    def test_SB5_credentials_source(self):
        """SB5 — Does TTS use its own MiniMax creds or reuse hermes'?
            A. its own MINIMAX_API_KEY / MINIMAX_BASE_URL (Bearer t2a)   [lean]
            B. reuse whatever hermes' MiniMax LLM provider already uses
        Stakes: NOW HIGH — MiniMax is the default, so a wrong/missing key means
        no audio at all (hermes' MiniMax may be OAuth, not a Bearer t2a key)."""
        pytest.skip("SB5 open — pick A/B in the probe doc")
