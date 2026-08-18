"""FROZEN intent contract — local streaming STT (sherpa-onnx Paraformer).

Derived from ``docs/proposal-local-stt-and-minimax-tts.md`` §A. These sentences
describe what a voice call needs from the LOCAL streaming recognizer, regardless
of how the adapter is wired — the binding shell in ``harness/bindings.py`` maps
the abstract roles to the real ``SherpaSTT`` once it exists.

Implemented on 执行 (2026-06-11): the bindings in ``harness/bindings.py`` are
wired to the real ``SherpaSTT``. Do NOT edit these to make code pass; a failure
means the implementation is wrong or intent changed (re-confirm with the user).

Still-OPEN choices (default model, end-of-input handling, whether local becomes
the default) live in ``test_probe_pending_stt_tts.py`` +
``docs/intent-probe-local-stt-minimax-tts.md`` — NOT frozen here.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from harness.bindings import (
    build_local_stt,
    build_local_stt_missing_model,
    decode_thread_ids,
    samples_fed_to,
    select_stt_provider,
    transcribe,
)
from harness.fakes import FakeRecognizer

pytestmark = [pytest.mark.unit]


def _pcm16(values: list[int]) -> np.ndarray:
    """A tiny 16-bit PCM audio chunk (the sample values are arbitrary — the fake
    recognizer is scripted, so content only matters for the normalization test)."""
    return np.asarray(values, dtype=np.int16)


class TestStreamingTranscript:
    async def test_partial_speech_streams_interim_updates(self):
        """While the user is still talking, the STT emits growing INTERIM
        transcripts (not finals) so the turn logic can react in real time."""
        rec = FakeRecognizer(script=[("你", False), ("你好", False), ("你好世界", False)])
        stt = build_local_stt(rec)
        events = await transcribe(stt, [_pcm16([1]), _pcm16([1]), _pcm16([1])])
        assert [t for (kind, t) in events if kind == "interim"] == ["你", "你好", "你好世界"]
        assert all(kind != "final" for (kind, _) in events)

    async def test_pause_finalizes_the_utterance(self):
        """When the speaker pauses (recognizer endpoint), the current text is
        emitted exactly once as a FINAL transcript, then END_OF_SPEECH."""
        rec = FakeRecognizer(script=[("你好", False), ("你好世界", True)])
        stt = build_local_stt(rec)
        events = await transcribe(stt, [_pcm16([1]), _pcm16([1])])
        assert ("final", "你好世界") in events
        assert sum(1 for (k, _) in events if k == "final") == 1
        kinds = [k for (k, _) in events]
        assert kinds.index("eos") > kinds.index("final")

    async def test_next_utterance_does_not_carry_over_the_last(self):
        """After a final the recognizer is reset, so a second sentence starts
        from empty — utterance 2's transcript never contains utterance 1's words."""
        rec = FakeRecognizer(script=[("早上好", True), ("再见", True)])
        stt = build_local_stt(rec)
        events = await transcribe(stt, [_pcm16([1]), _pcm16([1])])
        finals = [t for (k, t) in events if k == "final"]
        assert finals == ["早上好", "再见"]
        assert "早上好" not in finals[1]

    async def test_blank_endpoint_emits_no_final(self):
        """An endpoint whose text is empty/whitespace (silence, a hallucinated
        blank) produces NO final — consistent with skipping blank transcripts
        (P7) so no empty turn is fired."""
        rec = FakeRecognizer(script=[("", True), ("   ", True)])
        stt = build_local_stt(rec)
        events = await transcribe(stt, [_pcm16([1]), _pcm16([1])])
        assert all(k != "final" for (k, _) in events)

    async def test_unchanged_hypothesis_is_not_re_emitted(self):
        """If decoding yields the same hypothesis again, only one interim is
        emitted for it (no duplicate-interim spam)."""
        rec = FakeRecognizer(script=[("你好", False), ("你好", False), ("你好", False)])
        stt = build_local_stt(rec)
        events = await transcribe(stt, [_pcm16([1]), _pcm16([1]), _pcm16([1])])
        assert [t for (k, t) in events if k == "interim"] == ["你好"]


class TestAudioHandling:
    async def test_pcm16_is_normalized_to_float_before_recognizing(self):
        """16-bit PCM is converted to floating-point samples in [-1, 1] before
        being fed to the recognizer (what sherpa-onnx expects): full-scale int16
        becomes ~±1.0, not a large integer."""
        rec = FakeRecognizer(script=[("x", False)])
        stt = build_local_stt(rec)
        await transcribe(stt, [_pcm16([32767, -32768, 0])])
        seen = samples_fed_to(rec)
        flat = np.concatenate([np.asarray(s, dtype=float).reshape(-1) for s in seen])
        assert flat.max() <= 1.0 + 1e-3 and flat.min() >= -1.0 - 1e-3
        assert abs(flat.max() - 1.0) < 0.05  # full-scale positive maps to ~1.0

    async def test_decoding_runs_off_the_event_loop(self):
        """CPU decoding never runs on the asyncio event-loop thread (D1: the loop
        stays responsive while the recognizer crunches)."""
        rec = FakeRecognizer(script=[("你好", True)])
        stt = build_local_stt(rec)
        await transcribe(stt, [_pcm16([1])])
        loop_thread = threading.get_ident()
        ids = decode_thread_ids(rec)
        assert ids, "decode should have run at least once"
        assert all(tid != loop_thread for tid in ids)


class TestProviderSelection:
    def test_sherpa_is_opt_in_and_deepgram_stays_default(self):
        """Selecting the local recognizer is opt-in: VOICE_LK_STT=sherpa builds
        the local STT; with nothing set, the default STT provider is unchanged
        (deepgram). [defaulted — veto in the probe doc if you want local default]"""
        assert select_stt_provider({"VOICE_LK_STT": "sherpa"}) == "sherpa"
        assert select_stt_provider({}) == "deepgram"

    def test_missing_model_files_fail_loudly(self):
        """Pointing the local STT at a missing model directory raises a clear
        error at construction — it never silently starts with no model."""
        with pytest.raises(Exception):
            build_local_stt_missing_model("/no/such/sherpa/model/dir")
