"""FROZEN intent contract — the V1.2 「语音会话主动播报桥」(announcement bridge).

Derived from
``docs/V1.2-Separate-task/proposal/接线员×Worker 任务分离方案（复用 Kanban）.md``.

The task queue is hermes' EXISTING Kanban (D1=A reuse) — dispatch, worker spawn,
completion, dependencies are all its job and are NOT pinned here. What WE build,
and freeze here, is the one new component (§3 / §4.4): a session-scoped background
bridge that watches kanban ``task_events`` for THIS call's dispatched tasks and
announces the terminal ones (``completed`` / ``blocked``) into the live voice
session — only in a polite silence window (D4), with ``session.say`` filling in
the worker's summary (D5), interruptible (D4), each event once (D6/R4), never
broadcasting another call's tasks (R4).

Hermetic: a FakeVoiceSession + FakeKanbanEvents driven through deterministic
single-step polls. Never sleeps, never opens sqlite, never touches a real session.

pending_impl: intent LOCKED (proposal signed off), code (``voice_livekit.
task_bridge``) UNWRITTEN — skipped until ``执行``, then implemented to green. A
frozen test is the contract; do NOT edit one to make code pass — a failure means
the impl is wrong or intent changed (re-confirm with the user).

Still-OPEN (NOT frozen): D2 operator tool-exposure gate, D7 post-hangup fallback.
See ``test_probe_pending_task_separation.py`` +
``docs/V1.2-Separate-task/intent/intent-probe-task-separation.md``.
"""

from __future__ import annotations

import pytest

from harness.bindings import (
    announcements,
    build_announcement_bridge,
    end_call,
    poll_once,
    register_dispatch,
    set_call_states,
)
from harness.fakes import FakeKanbanEvents, FakeVoiceSession

pytestmark = [pytest.mark.unit]


def _open_session() -> FakeVoiceSession:
    """A session whose polite window is OPEN: brain idle, user not speaking."""
    return FakeVoiceSession(agent_state="idle", user_state="listening")


class TestOnlyThisCallsTasks:
    """D6 / R4 — the bridge watches only the task_ids dispatched on THIS call;
    it never broadcasts the shared kanban.db."""

    async def test_a_completed_dispatched_task_is_announced(self):
        """The happy path: a task this call dispatched reports ``completed`` →
        the bridge speaks it, carrying the worker's summary to the user."""
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t1", "completed", "报告整理好了")
        await poll_once(bridge)

        spoken = announcements(session)
        assert len(spoken) == 1
        assert "报告整理好了" in spoken[0]["text"]

    async def test_a_task_this_call_did_not_dispatch_is_never_announced(self):
        """Another call's (or a stranger's) task completing in the shared DB must
        stay silent here — the user only hears about work THIS call handed out."""
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t2", "completed", "别人的任务")  # not in this call's dispatched set
        await poll_once(bridge)

        assert announcements(session) == []

    async def test_with_nothing_dispatched_the_bridge_stays_silent(self):
        """Empty watch set → the bridge announces nothing no matter what lands in
        the DB (the isolation extreme)."""
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=[])

        events.add("t9", "completed", "无人认领")
        await poll_once(bridge)

        assert announcements(session) == []

    async def test_registering_a_dispatch_starts_watching_that_task(self):
        """D6 — when ``kanban_create`` succeeds mid-call, registering its task_id
        makes the bridge watch it from then on (the dispatch→watch link)."""
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=[])

        register_dispatch(bridge, "t1")
        events.add("t1", "completed", "刚派的活儿干完了")
        await poll_once(bridge)

        assert len(announcements(session)) == 1


class TestDeliveredExactlyOnce:
    """D6 / R4 — each terminal event reaches the user once: the bridge cursors
    past what it already spoke (``list_events`` returns the whole log each poll)."""

    async def test_the_same_completion_is_not_re_announced_on_later_polls(self):
        """One ``completed`` row, three polls → exactly one announcement. (No
        nagging the user every second the worker stays done.)"""
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t1", "completed", "好了")
        await poll_once(bridge)
        await poll_once(bridge)
        await poll_once(bridge)

        assert len(announcements(session)) == 1

    async def test_two_dispatched_tasks_are_each_announced_once_in_order(self):
        """Two tasks finish → two announcements, one per task, in event order
        (the append-only ``id`` ordering of task_events)."""
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1", "t2"])

        events.add("t1", "completed", "甲任务")
        events.add("t2", "completed", "乙任务")
        await poll_once(bridge)

        spoken = announcements(session)
        assert len(spoken) == 2
        assert "甲任务" in spoken[0]["text"]
        assert "乙任务" in spoken[1]["text"]


class TestPoliteWindow:
    """D4 / R1 — speak only when the brain is idle/listening AND the user isn't
    talking. A finished task found at a bad moment is HELD, not dropped, and not
    duplicated when the window finally opens (notifications must not be lost)."""

    async def test_held_while_the_user_is_speaking_then_spoken_when_they_pause(self):
        """User talking when the worker finishes → the bridge waits; once the user
        falls silent the announcement comes through, exactly once."""
        events = FakeKanbanEvents()
        session = FakeVoiceSession(agent_state="listening", user_state="speaking")
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t1", "completed", "完成了")
        await poll_once(bridge)
        assert announcements(session) == []  # held — don't talk over the user

        set_call_states(session, agent="idle", user="listening")
        await poll_once(bridge)
        assert len(announcements(session)) == 1  # delivered, not lost, not doubled

    async def test_held_while_the_agent_is_speaking(self):
        """Don't cut into the agent's own speech — wait until it stops."""
        events = FakeKanbanEvents()
        session = FakeVoiceSession(agent_state="speaking", user_state="listening")
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t1", "completed", "完成了")
        await poll_once(bridge)
        assert announcements(session) == []

        set_call_states(session, agent="idle")
        await poll_once(bridge)
        assert len(announcements(session)) == 1

    async def test_held_while_the_agent_is_thinking_mid_turn(self):
        """``thinking`` = the brain is mid-turn answering the user; injecting an
        announcement then would collide with the in-flight reply. Wait for idle."""
        events = FakeKanbanEvents()
        session = FakeVoiceSession(agent_state="thinking", user_state="listening")
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t1", "completed", "完成了")
        await poll_once(bridge)
        assert announcements(session) == []

        set_call_states(session, agent="listening")
        await poll_once(bridge)
        assert len(announcements(session)) == 1


class TestAnnouncementForm:
    """D5 / D4 — HOW the bridge speaks: a ``session.say`` template (no extra LLM
    round-trip, can't go off-topic), and interruptible so the user can cut in."""

    async def test_uses_a_say_template_not_generate_reply(self):
        """D5=A — default delivery is ``session.say`` with the worker summary
        filled into a template, NOT ``generate_reply`` (which would cost an LLM
        round-trip and could wander or mis-call a tool)."""
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t1", "completed", "结论是 X")
        await poll_once(bridge)

        spoken = announcements(session)
        assert len(spoken) == 1
        assert spoken[0]["channel"] == "say"
        assert all(a["channel"] != "generate_reply" for a in spoken)

    async def test_the_announcement_is_interruptible(self):
        """D4 — the bridge passes ``allow_interruptions=True`` itself, so the user
        can barge in over the announcement (it never steals the floor)."""
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t1", "completed", "好了")
        await poll_once(bridge)

        assert announcements(session)[0].get("allow_interruptions") is True


class TestBlockedIsSurfaced:
    """R8 / D8 — ``blocked`` (circuit-breaker / rate-limit / missing creds) is a
    terminal outcome the user must hear, not a silent dead-end."""

    async def test_a_blocked_task_is_announced_with_its_reason(self):
        """A task that gets stuck is reported (with the reason), the same as a
        completion — the user is never left waiting on something already dead."""
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t1", "blocked", "缺少凭证")
        await poll_once(bridge)

        spoken = announcements(session)
        assert len(spoken) == 1
        assert "缺少凭证" in spoken[0]["text"]


class TestCompletionIsNeverSwallowed:
    """Boundary — a completion with no summary text still gets announced (just
    without details). Completion is never silently dropped for lack of a payload.
    [defaulted lean: announce anyway — veto in the probe doc if you'd rather stay
    quiet when there's nothing to say.]"""

    async def test_completed_with_an_empty_summary_is_still_announced_once(self):
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        events.add("t1", "completed", "")
        await poll_once(bridge)

        assert len(announcements(session)) == 1


class TestNeverSpeaksIntoADeadCall:
    """Lifecycle — once the call ends there is no one to talk to. The bridge must
    not ``say`` into a closed session. (WHERE a post-hangup completion notice
    SHOULD go instead is D7 — still open; see the probe doc.)"""

    async def test_a_completion_after_the_call_ended_is_not_spoken_into_the_session(self):
        events = FakeKanbanEvents()
        session = _open_session()
        bridge = build_announcement_bridge(session=session, events=events, dispatched=["t1"])

        end_call(session)
        events.add("t1", "completed", "电话挂了之后才完成")
        await poll_once(bridge)

        assert announcements(session) == []
