"""MANUAL scenarios — require live infra and/or a human in the loop.

⚠️  These are NOT run by the normal suite. They are skipped unless you select
them explicitly:

        pytest voice_livekit/tests -m manual

Each test is a *runbook*: the docstring is the human procedure and the PASS
criteria. The body only records that the scenario must be verified by a person —
there is nothing to assert automatically because the whole point is real audio,
real credentials, and a real client. Treat a scenario as green only when a human
has walked the runbook and the PASS criteria held.

Index (see also docs/MANUAL_SCENARIOS.md):
    M0  dependency coexistence — one venv imports hermes + livekit
    M1  console mode end-to-end — local mic/speaker, no server
    M2  token + worker registration to a real LiveKit server
    M3  Swift / browser client joins the room — two-way call
    M4  live barge-in over a real call
    M9  speaker gate (V1.4) — only the owner's voice becomes a turn
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.manual

_VERIFY = "Manual scenario — verify by hand per the docstring runbook (pytest -m manual)."


def test_M0_one_venv_imports_both_projects():
    """M0 · Dependency coexistence (milestone 0 — feasibility gate).

    WHY MANUAL: depends on the local environment having BOTH projects installed
    together; in-process integration (D1) lives or dies here.

    RUNBOOK
      1. Create a clean venv.
      2. Install hermes-agent and livekit-agents + the chosen plugins
         (openai/deepgram/silero/elevenlabs) into it.
      3. In one Python process run:
             import run_agent                      # hermes brain
             from livekit.agents import llm        # livekit adapter base
             from livekit.plugins import openai, silero
      4. Note any version conflict (pydantic / openai / aiohttp / httpx).

    PASS: all imports succeed in the same interpreter with no incompatible
          version errors; conflicts (if any) are written down with a pin/
          constraint resolution.
    """
    pytest.skip(_VERIFY)


def test_M1_console_mode_round_trip():
    """M1 · Console mode end-to-end (local mic/speaker, no LiveKit server).

    WHY MANUAL: needs a microphone, speakers, and a human to speak and listen.

    RUNBOOK
      1. Set hermes provider keys (.env) and any STT/TTS keys.
      2. `python -m voice_livekit.agent_worker console`
      3. Speak a short request ("what's two plus two?").
      4. Listen for the spoken reply.

    PASS: spoken input is transcribed, routed through the hermes brain, and the
          reply is spoken back; latency to first audio is tolerable; no feedback
          loop (agent does not transcribe its own voice).
    """
    pytest.skip(_VERIFY)


def test_M2_worker_registers_to_live_server_with_token():
    """M2 · Token loading + worker registration (real LiveKit server).

    WHY MANUAL: needs real LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET and
    network egress to a running LiveKit server (local `livekit-server --dev` or
    LiveKit Cloud). This is the 'token加载跑真实场景' scenario.

    RUNBOOK
      1. Start a LiveKit server (dev) or use a Cloud project.
      2. Export LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET.
      3. `python -m voice_livekit.agent_worker dev`
      4. Watch the worker logs for a successful RegisterWorker handshake.

    PASS: the worker authenticates with the token, registers, and sits idle
          awaiting job assignments with no auth/permission errors.
    """
    pytest.skip(_VERIFY)


def test_M3_swift_or_browser_two_way_call():
    """M3 · Client joins the room — full two-way call (milestone 1 acceptance).

    WHY MANUAL: needs the worker (M2) live PLUS a real client (agent-starter-swift
    or the browser playground) and a human to converse. This is the
    '连服务器 + Swift 连接通话' scenario.

    RUNBOOK
      1. With the worker from M2 running, start a token server.
      2. Launch agent-starter-swift (or browser playground); join with a
         sandbox/token into the same room.
      3. Hold a short spoken conversation (2-3 turns).

    PASS: the client connects; the user is heard and transcribed; the hermes
          brain answers; replies are spoken back over WebRTC; multi-turn context
          is retained within the call (one AIAgent for the call's lifetime).
    """
    pytest.skip(_VERIFY)


def test_M4_live_barge_in_stops_the_agent():
    """M4 · Live barge-in over a real call.

    WHY MANUAL: needs a live call (M3) and a human to talk over the agent.

    RUNBOOK
      1. During M3, ask a question that yields a long-ish reply.
      2. While the agent is speaking, start talking over it.

    PASS: the agent's speech stops promptly; hermes' tool loop is interrupted
          (no wasted work continues); the new utterance is treated as the next
          turn; conversation continues coherently.
    """
    pytest.skip(_VERIFY)


def test_M9_speaker_gate_filters_bystanders():
    """M9 · Speaker gate (V1.4) — only the owner's voice becomes a turn.

    WHY MANUAL: needs the real CAM++ model, an enrolled owner, a real mic and a
    second person in the room — the whole point is real audio and a real threshold.

    SETUP
      1. scripts/fetch_speaker_model.sh           # download CAM++ zh-cn (~28MB)
      2. record 3+ short WAVs of JUST you, then:
         ../.venv/bin/python scripts/enroll_owner.py a.wav b.wav c.wav
         → note the printed "owner self-consistency: min=…".
      3. VOICE_LK_STT=qwen3 VOICE_LK_SPEAKER_GATE=1 \\
             python -m voice_livekit.agent_worker console

    RUNBOOK
      1. You speak → the agent answers (owner admitted).
      2. A bystander speaks (you stay quiet) → agent does NOT answer; agent.log
         shows a redacted "speaker gate: rejected non-owner utterance (score=…)".
      3. You speak a brief "嗯/好" → still admitted (STRICT_SHORT off, default).
      4. Calibrate: set VOICE_LK_SPEAKER_THRESHOLD between the bystander scores
         (step 2 log) and your self-consistency min (setup 2). Optionally set
         VOICE_LK_SPEAKER_DEBUG_AUDIO=1 to dump rejected clips for tuning, then
         turn it OFF.

    PASS: the owner's utterances become turns; the bystander's never do; no false
          rejects of the owner across a few minutes; the answer still streams (the
          gate adds no audible latency on admitted speech). NOTE: simultaneous
          owner+bystander (cross-talk) is a known V1.4 limitation (diarization,
          deferred). barge-in by a bystander is NOT gated yet (second cut).
    """
    pytest.skip(_VERIFY)
