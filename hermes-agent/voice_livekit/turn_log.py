"""Per-turn I/O log — make the brain's actual input + output transparent.

``agent.log`` shows the user's words and the tool calls, but NOT what the brain
actually fed the model (the threaded context) nor what it generated (assistant
text + tool_calls + tool results). So "what did the agent really see / say" is
opaque. This writes ONE JSON line per turn capturing exactly that, so a call can
be replayed and debugged.

Adapter-level (proposal log option #1, agreed 2026-06-12): everything here is
data ``HermesLLM`` already holds per turn — the user text, the prior
conversation thread fed in, and the brain's returned messages — so it needs NO
hermes-core change. Per turn it records:
  * ``user``        — the transcript this turn ran on
  * ``context_in``  — the conversation thread fed to the brain (turns 1..N-1)
  * ``generated``   — ONLY the messages this turn produced (output beyond the
                      context): assistant content, every tool_call, tool results,
                      final answer — i.e. exactly "what the agent generated"
  * ``spoken``      — what actually reached the TTS this turn
The static system prompt is logged once at call start. For per-iteration
``api_messages`` depth, flip on hermes' ``save_trajectories`` instead.

Pure core (``TurnLogger``) writes through an injected ``sink`` so it's frozen-
testable without a file; ``start_turn_log`` is the floating shell that points the
sink at a JSONL file. Frozen contract:
``tests/acceptance/test_turn_log_intent.py``.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger("voice_livekit.turn_log")


def _new_messages(context_in: Sequence[Any] | None, messages_out: Sequence[Any] | None) -> list[Any]:
    """The tail of ``messages_out`` beyond the prior context — what THIS turn
    produced. The brain threads append-only, so the new turn is the slice past
    the context length; if the brain rewrote/compacted earlier history (shorter
    out than in), fall back to the whole returned thread."""
    n = len(context_in or [])
    out = list(messages_out or [])
    return out[n:] if len(out) >= n else out


class TurnLogger:
    """Records one structured row per turn through an injected ``sink``.

    ``sink(record: dict)`` does the actual writing (a file line in production, a
    list append in tests). Best-effort: a sink failure is logged, never raised —
    observability must not break a call.
    """

    def __init__(self, *, sink: Callable[[dict], Any], session_id: str = "",
                 system_prompt: str = "") -> None:
        self._sink = sink
        self._session_id = session_id
        self._turn = 0
        if system_prompt:
            self._write({
                "kind": "call_start",
                "session_id": session_id,
                "system_prompt": system_prompt,
            })

    def record_turn(
        self,
        *,
        user: str,
        context_in: Sequence[Any] | None,
        messages_out: Sequence[Any] | None,
        spoken: str = "",
        error: Optional[Any] = None,
        streamed: Optional[int] = None,
        recovered: Optional[int] = None,
    ) -> dict:
        """Append one turn record and return it. ``generated`` is the new-message
        tail so the reader sees what the brain produced, not the whole growing
        thread re-printed every turn.

        ``streamed`` / ``recovered`` are the answer-delivery instrument: how many
        visible chars actually reached the TTS via the brain's stream this turn,
        vs. how many the final-answer safety net had to recover because the brain
        generated them but never streamed them. ``streamed == 0`` while
        ``generated`` holds a real answer is the exact "agent thinks it replied
        but the caller heard nothing" failure — and ``recovered > 0`` shows the
        net caught it."""
        self._turn += 1
        record: dict[str, Any] = {
            "kind": "turn",
            "session_id": self._session_id,
            "turn": self._turn,
            "user": user,
            "context_in": list(context_in or []),
            "context_in_count": len(context_in or []),
            "generated": _new_messages(context_in, messages_out),
            "messages_out_count": len(messages_out or []),
            "spoken": spoken,
        }
        if streamed is not None:
            record["streamed"] = streamed
        if recovered is not None:
            record["recovered"] = recovered
        if error is not None:
            record["error"] = str(error)
        self._write(record)
        return record

    def _write(self, record: dict) -> None:
        try:
            self._sink(record)
        except Exception:
            logger.exception("turn log sink failed")


# ── Live shell (floating; not in the frozen contract) ────────────────────────


def _turn_log_enabled() -> bool:
    return os.environ.get("VOICE_LK_TURN_LOG_ENABLED", "1").strip().lower() not in (
        "0", "false", "no", "off"
    )


def _resolve_path(room_name: str) -> pathlib.Path:
    override = os.environ.get("VOICE_LK_TURN_LOG", "").strip()
    if override:
        return pathlib.Path(override).expanduser()
    safe = "".join(c if (c.isalnum() or c in "-_.") else "-" for c in room_name) or "call"
    return pathlib.Path("~/.hermes/voice_logs").expanduser() / f"turns-{safe}.jsonl"


class _FileTurnLogger(TurnLogger):
    """A ``TurnLogger`` whose sink is an append-mode JSONL file, with ``aclose``
    to flush+close on call teardown."""

    def __init__(self, *, path: pathlib.Path, session_id: str = "",
                 system_prompt: str = "") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", encoding="utf-8")
        self._path = path

        def sink(record: dict) -> None:
            self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()

        super().__init__(sink=sink, session_id=session_id, system_prompt=system_prompt)

    async def aclose(self) -> None:
        try:
            self._fh.close()
        except Exception:
            logger.exception("turn log close failed")


def start_turn_log(*, room_name: str, session_id: str = "",
                   system_prompt: str = "") -> Optional[TurnLogger]:
    """Open the per-call JSONL turn log, or ``None`` when disabled
    (``VOICE_LK_TURN_LOG_ENABLED=0``). Path: ``VOICE_LK_TURN_LOG`` or
    ``~/.hermes/voice_logs/turns-<room>.jsonl``. Never raises."""
    if not _turn_log_enabled():
        return None
    try:
        path = _resolve_path(room_name)
        log = _FileTurnLogger(
            path=path, session_id=session_id or room_name, system_prompt=system_prompt
        )
        logger.info("voice turn log → %s", path)
        return log
    except Exception:
        logger.exception("could not open voice turn log (continuing without it)")
        return None
