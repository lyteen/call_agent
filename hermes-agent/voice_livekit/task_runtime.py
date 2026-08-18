"""Live runtime for the V1.2 announcement bridge (proposal §4) — the floating
shell that backs the frozen ``AnnouncementBridge`` with real collaborators inside
the ``agent_worker`` entrypoint.

Kept separate from ``task_bridge.py`` (the hermetic, frozen-tested core) so every
coupling to hermes' kanban.db / LiveKit / the gateway notifier lives in one
opt-out-able place. Nothing here is in the frozen contract; it may evolve freely
as long as the core's behavior holds.

Wiring map:
  * D6 association — each LiveKit job is its own process, so the entrypoint stamps
    ``HERMES_SESSION_ID = call_session_id(room)``. Every ``kanban_create`` the
    operator makes then records that ``session_id`` (``tools/kanban_tools.py``
    ``_handle_create``), and ``KanbanEventSource.discover_task_ids`` finds this
    call's tasks by it — no tool-callback plumbing, no hermes-core change.
  * D7 post-hangup fallback — on teardown, the tasks the user did NOT already hear
    in-call (held-but-unspoken completions + still-running tasks) are subscribed
    to an IM channel via ``kanban_notify_subs``; the gateway notifier then delivers
    + auto-unsubscribes (verified path: completed → task_events → notifier → WeChat).
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Optional

from .task_bridge import AnnouncementBridge

logger = logging.getLogger("voice_livekit.task_runtime")

# Task statuses past which no further completion is coming — excluded from the
# post-hangup fallback (already done/gone, nothing left to notify about).
_TERMINAL_STATUSES = frozenset({"done", "archived"})


def call_session_id(room_name: str) -> str:
    """The per-call marker stamped onto every ``kanban_create`` (via
    ``HERMES_SESSION_ID``), so this call's tasks are discoverable by session_id."""
    return f"voice-{room_name}"


class KanbanEventSource:
    """Live ``task_events`` source over hermes' kanban.db.

    Discovers THIS call's tasks by ``session_id`` (D6) and normalizes ``Event``
    rows into the ``{id, kind, summary}`` shape the bridge core consumes. All
    sqlite access is confined here.
    """

    def __init__(self, *, session_id: str, board: Optional[str] = None) -> None:
        from hermes_cli import kanban_db as kdb

        self._kdb = kdb
        self._session_id = session_id
        self._board = board

    def discover_task_ids(self) -> list[str]:
        with self._kdb.connect_closing(board=self._board) as conn:
            rows = conn.execute(
                "SELECT id FROM tasks WHERE session_id = ?", (self._session_id,)
            ).fetchall()
            return [r["id"] for r in rows]

    def non_terminal_task_ids(self) -> list[str]:
        with self._kdb.connect_closing(board=self._board) as conn:
            rows = conn.execute(
                "SELECT id, status FROM tasks WHERE session_id = ?", (self._session_id,)
            ).fetchall()
            return [r["id"] for r in rows if r["status"] not in _TERMINAL_STATUSES]

    def list_events(self, task_id: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._kdb.connect_closing(board=self._board) as conn:
            for e in self._kdb.list_events(conn, task_id):
                payload = getattr(e, "payload", None) or {}
                summary = (
                    payload.get("summary")
                    or payload.get("reason")
                    or payload.get("error")
                    or ""
                )
                out.append({"id": e.id, "kind": e.kind, "summary": str(summary)})
        return out

    def subscribe(self, task_id: str, *, platform: str, chat_id: str) -> None:
        with self._kdb.connect_closing(board=self._board) as conn:
            self._kdb.add_notify_sub(
                conn, task_id=task_id, platform=platform, chat_id=chat_id
            )



class LiveSessionView:
    """Adapts the LiveKit ``AgentSession`` into the bridge's session surface.

    ``say`` delegates to the real session; ``agent_state`` / ``user_state`` are
    updated by the entrypoint's state-change handlers; ``closed`` flips on
    teardown so the bridge never speaks into a dead call.
    """

    def __init__(self, session: Any) -> None:
        self._session = session
        self.agent_state = "idle"
        self.user_state = "listening"
        self.closed = False

    def say(self, text: str, **kwargs: Any) -> Any:
        return self._session.say(text, **kwargs)


class AnnouncementBridgeRunner:
    """Owns the background poll loop and the post-hangup fallback for one call."""

    def __init__(
        self,
        *,
        view: LiveSessionView,
        source: KanbanEventSource,
        interval: float = 1.0,
        fallback_platform: str = "",
        fallback_chat: str = "",
    ) -> None:
        self.view = view
        self._source = source
        self._interval = interval
        self._fallback_platform = fallback_platform
        self._fallback_chat = fallback_chat
        self._bridge = AnnouncementBridge(
            session=view, events=source, dispatched_task_ids=()
        )
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="voice_task_bridge")

    async def poll_once(self) -> None:
        """One discover→announce cycle. Re-discovers each call because the operator
        dispatches mid-call, so new task_ids appear over time (register_dispatch is
        idempotent)."""
        for tid in self._source.discover_task_ids():
            self._bridge.register_dispatch(tid)
        await self._bridge.poll_once()

    async def _run(self) -> None:
        while not self.view.closed:
            await asyncio.sleep(self._interval)
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("task bridge poll failed")

    async def aclose(self) -> None:
        self.view.closed = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("task bridge loop raised on close")
        self._install_fallback()

    def _install_fallback(self) -> None:
        """D7 — subscribe to the IM channel the tasks the user did NOT already hear
        in-call: completions held but unspoken (``bridge.pending``) + tasks still
        running that will finish later. The gateway notifier delivers each terminal
        event then auto-unsubscribes. Already-announced completions are in neither
        set, so there is no double-notify."""
        if not (self._fallback_platform and self._fallback_chat):
            return
        task_ids = {ev["task_id"] for ev in self._bridge.pending}
        try:
            task_ids.update(self._source.non_terminal_task_ids())
        except Exception:
            logger.exception("fallback: could not list non-terminal tasks")
        for tid in task_ids:
            try:
                self._source.subscribe(
                    tid, platform=self._fallback_platform, chat_id=self._fallback_chat
                )
            except Exception:
                logger.exception("fallback: subscribe failed for %s", tid)
        if task_ids:
            logger.info(
                "task bridge: handed %d task(s) to %s fallback after hangup",
                len(task_ids),
                self._fallback_platform,
            )


def start_task_bridge(*, session: Any, room_name: str) -> Optional[AnnouncementBridgeRunner]:
    """Stamp the call's session id, wire the bridge, and start its loop.

    Returns the runner (whose ``.view`` the entrypoint updates from LiveKit
    agent/user state events, and whose ``.aclose`` it registers as a shutdown
    callback) — or ``None`` if disabled or kanban is unavailable. Never raises:
    a task-bridge failure must not break the voice call.

    Env knobs (deploy-time, not in the frozen contract):
      * ``VOICE_LK_TASK_BRIDGE`` — "0"/"false" to disable (default on).
      * ``VOICE_LK_TASK_POLL`` — poll interval seconds (default 1.0, D11).
      * ``VOICE_LK_TASK_FALLBACK_PLATFORM`` — IM platform for post-hangup
        completions (default "weixin").
      * ``VOICE_LK_TASK_FALLBACK_CHAT`` — the chat_id to notify (no default; unset
        = no fallback, in-call announce only).
    """
    if os.environ.get("VOICE_LK_TASK_BRIDGE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None

    # D6: stamp the per-call session id so the operator's kanban_create records it.
    os.environ["HERMES_SESSION_ID"] = call_session_id(room_name)

    try:
        source = KanbanEventSource(session_id=call_session_id(room_name))
    except Exception:
        logger.exception("task bridge: kanban unavailable; in-call announce disabled")
        return None

    try:
        interval = float(os.environ.get("VOICE_LK_TASK_POLL", "1.0"))
    except ValueError:
        interval = 1.0

    runner = AnnouncementBridgeRunner(
        view=LiveSessionView(session),
        source=source,
        interval=interval,
        fallback_platform=os.environ.get("VOICE_LK_TASK_FALLBACK_PLATFORM", "weixin"),
        fallback_chat=os.environ.get("VOICE_LK_TASK_FALLBACK_CHAT", ""),
    )
    runner.start()
    return runner
