"""V1.2 — 接线员×Worker 任务分离的「语音会话主动播报桥」(announcement bridge).

The single new component of the task-separation design (proposal §3 / §4.4): a
session-scoped background watcher that polls hermes' existing Kanban
``task_events`` for THIS call's dispatched tasks and announces the terminal ones
(``completed`` / ``blocked`` / …) into the live LiveKit voice session — only in a
polite silence window, with ``session.say`` filling in the worker's summary, each
event exactly once, and never another call's tasks.

The task queue itself is hermes' Kanban (dispatch / worker spawn / completion /
dependencies are all its job); this module is purely the voice-side bridge.

Frozen contract:
``voice_livekit/tests/acceptance/test_task_dispatch_bridge_intent.py`` — do not
change behavior here without re-aligning that contract.

Collaborators (injected, so the bridge is hermetic and testable):
  * ``session`` — the speech + observable-state surface. Provides
    ``say(text, *, allow_interruptions, add_to_chat_ctx)`` and the attributes
    ``agent_state`` (idle|listening|thinking|speaking), ``user_state``
    (speaking|listening|away) and ``closed``. The live entrypoint backs this with
    a thin adapter over the LiveKit ``AgentSession`` + the worker's tracked
    agent/user state; tests pass a ``FakeVoiceSession``.
  * ``events`` — the task_events source. Provides
    ``list_events(task_id) -> list[{"id", "kind", "summary"}]`` (already
    normalized). The live entrypoint wraps ``hermes_cli.kanban_db.list_events``;
    tests pass a ``FakeKanbanEvents``.
"""

from __future__ import annotations

import asyncio
from typing import Any, Iterable

# task_events kinds that mean "this task is over" — the user must hear them, the
# same terminal set the gateway's Slack/Telegram/WeChat notifier delivers
# (``gateway/run.py`` ``_kanban_notifier_watcher``).
TERMINAL_KINDS = ("completed", "blocked", "gave_up", "crashed", "timed_out")

# Agent states during which it's polite to inject an announcement: the brain is
# NOT mid-turn (``thinking``) and NOT mid-speech (``speaking``). (D4)
_POLITE_AGENT_STATES = frozenset({"idle", "listening"})

# D11 — voice playback doesn't need sub-second polling; 1s keeps CPU low.
DEFAULT_POLL_INTERVAL = 1.0


class AnnouncementBridge:
    """Watches this call's dispatched tasks and speaks their terminal events."""

    def __init__(
        self,
        *,
        session: Any,
        events: Any,
        dispatched_task_ids: Iterable[str] = (),
    ) -> None:
        self._session = session
        self._events = events
        self._dispatched: set[str] = set(dispatched_task_ids)
        # Highest task_events id already pulled into the pending queue. Advancing
        # on COLLECT (not on speak) de-dups: an event is queued once even if it
        # sits unspoken across many polls while the window is closed. (D6)
        self._cursor = 0
        # Found-but-not-yet-spoken announcements, held in event order. The hold
        # buffer is why a completion found at a bad moment is delivered later,
        # not lost and not duplicated. (D4/R1)
        self._pending: list[dict[str, Any]] = []

    # -- association (D6) -----------------------------------------------------
    def register_dispatch(self, task_id: str) -> None:
        """Start watching ``task_id`` — what a successful ``kanban_create`` on
        this call does. Only tasks registered here are ever announced (R4)."""
        self._dispatched.add(task_id)

    @property
    def pending(self) -> list[dict[str, Any]]:
        """Announcements found but not yet spoken (e.g. window never opened, or
        the call ended first — the post-hangup fallback, D7, reads these)."""
        return list(self._pending)

    # -- polite window (D4) ---------------------------------------------------
    def _window_open(self) -> bool:
        if getattr(self._session, "closed", False):
            return False
        agent = getattr(self._session, "agent_state", "idle")
        user = getattr(self._session, "user_state", "listening")
        return agent in _POLITE_AGENT_STATES and user != "speaking"

    # -- one poll cycle -------------------------------------------------------
    def _collect(self) -> None:
        """Pull new terminal events for the dispatched tasks into the pending
        queue, each once, ordered by their append-only task_events id."""
        fresh: list[dict[str, Any]] = []
        for task_id in self._dispatched:
            for ev in self._events.list_events(task_id):
                if ev["id"] > self._cursor and ev.get("kind") in TERMINAL_KINDS:
                    fresh.append(
                        {
                            "id": ev["id"],
                            "task_id": task_id,
                            "kind": ev["kind"],
                            "summary": ev.get("summary", ""),
                        }
                    )
        if not fresh:
            return
        fresh.sort(key=lambda e: e["id"])
        self._cursor = max(self._cursor, fresh[-1]["id"])
        self._pending.extend(fresh)
        self._pending.sort(key=lambda e: e["id"])

    def _flush(self) -> None:
        """Speak as many pending announcements as the polite window allows. Never
        speaks into a closed session (the post-hangup fallback handles those)."""
        while self._pending and self._window_open():
            ev = self._pending.pop(0)
            self._session.say(
                _render(ev), allow_interruptions=True, add_to_chat_ctx=True
            )

    async def poll_once(self) -> None:
        """One deterministic poll→maybe-announce cycle (no sleep)."""
        self._collect()
        self._flush()

    async def run(self, *, interval: float = DEFAULT_POLL_INTERVAL) -> None:
        """Background loop for the live entrypoint: poll until the call ends.

        Cancelled when the ``AgentSession`` tears down. SQLite reads via the
        injected ``events`` source are quick under WAL; if the live adapter ever
        does heavier work it can hop a thread (D1) without changing this loop.
        """
        while not getattr(self._session, "closed", False):
            await asyncio.sleep(interval)
            await self.poll_once()


def _render(ev: dict[str, Any]) -> str:
    """A spoken template (D5) — the worker summary dropped into natural Chinese.
    No extra LLM round-trip, so it can't wander or mis-call a tool."""
    task_id = ev.get("task_id", "")
    summary = (ev.get("summary") or "").strip()
    if ev.get("kind") == "completed":
        head = f"刚才那个任务（{task_id}）完成了"
        return f"{head}，{summary}。需要我接着帮你处理吗？" if summary else f"{head}。"
    # blocked / gave_up / crashed / timed_out — a stuck task the user must hear.
    head = f"刚才那个任务（{task_id}）卡住了"
    return f"{head}，{summary}。" if summary else f"{head}，可能需要你看一下。"
