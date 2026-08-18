"""LiveKit-based real-time voice call mode for hermes-agent.

A third voice surface (alongside the CLI loop and the desktop Electron loop) that
plugs the hermes ``AIAgent`` brain into LiveKit's real-time audio transport via a
thin ``HermesLLM`` adapter. See docs/LiveKit-Hermes 通话整合方案.md.
"""

from .hermes_llm import (
    VOICE_PROFILE,
    CallSession,
    HermesLLM,
    HermesLLMStream,
    TurnOutcome,
    reconcile_unspoken_answer,
    voice_call_agent_profile,
)
from .tool_narrator import ToolNarrator, start_tool_narrator
from .turn_log import TurnLogger, start_turn_log

__all__ = [
    "HermesLLM",
    "HermesLLMStream",
    "CallSession",
    "TurnOutcome",
    "VOICE_PROFILE",
    "voice_call_agent_profile",
    "reconcile_unspoken_answer",
    "ToolNarrator",
    "start_tool_narrator",
    "TurnLogger",
    "start_turn_log",
]
