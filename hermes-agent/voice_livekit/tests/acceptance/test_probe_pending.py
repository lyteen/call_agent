"""Behaviors still OPEN — the remaining probes in
``docs/intent-probe-livekit-hermes.md``.

P1–P4 were locked on 2026-06-09 and promoted to ``test_call_policy_intent.py``.
P7 was defaulted (generalized from P4) and lives, backed, in that same file.
What's left here is genuinely undecided but NOT high-stakes — it does not block
handoff. Skipped (``probe_pending``) until you pick.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.probe_pending]


class TestOpenBehaviors:
    def test_P5_tts_provider_without_a_livekit_plugin_falls_back(self):
        """P5 — Hermes is configured for a TTS provider LiveKit has no streaming
        plugin for (Edge / KittenTTS / Piper / custom shell). The call should:
            A. fall back to a default LiveKit TTS provider         [recommended]
            B. wrap the hermes batch TTS as a LiveKit TTS adapter
            C. refuse to start with a clear config error
        Does not block handoff (med-high stakes, but not high×high)."""
        pytest.skip("P5 open — pick A/B/C in the probe doc")

    def test_P6_agent_greets_on_call_connect(self):
        """P6 — On call connect, the agent:
            A. speaks a greeting first (on_enter → generate_reply)
            B. waits silently for the user to speak first          [recommended]
        Does not block handoff (med stakes)."""
        pytest.skip("P6 open — pick A/B in the probe doc")
