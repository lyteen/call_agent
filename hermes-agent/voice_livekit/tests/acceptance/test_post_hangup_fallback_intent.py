"""FROZEN intent contract — D7 post-hangup fallback (now LOCKED: A = IM/WeChat).

When the user hangs up, the bridge can no longer speak (that 'never speak into a
dead call' rule is frozen in test_task_dispatch_bridge_intent.py). D7 decides where
a completion that the user did NOT already hear goes instead:

  LOCKED A — fall back to an IM channel (verified live: a completed task →
  task_events → the gateway notifier → WeChat). The runner, on teardown, subscribes
  exactly the UN-HEARD tasks to that channel:
    * completions that were HELD (window never opened in-call), and
    * tasks still RUNNING that will finish after the call,
  and NOT tasks already announced in-call (no double-notify).

Hermetic: a FakeVoiceSession + FakeTaskSource (records subscriptions); no sqlite,
no gateway, no real session.

Derived from docs/V1.2-Separate-task/proposal §4.7 / D7 and the live verification
(2026-06-11) that the gateway notifier delivers a kanban completion to WeChat.
"""

from __future__ import annotations

import pytest

from harness.bindings import (
    build_bridge_runner,
    fallback_subscriptions,
    runner_hangup,
    runner_poll,
)
from harness.fakes import FakeTaskSource, FakeVoiceSession

pytestmark = [pytest.mark.unit]

_PLATFORM = "weixin"
_CHAT = "o9cq-demo@im.wechat"


def _open_session() -> FakeVoiceSession:
    return FakeVoiceSession(agent_state="idle", user_state="listening")


class TestUnheardTasksFallBackToIM:
    async def test_a_completion_held_in_call_is_handed_to_the_im_channel(self):
        """A task finishes while the user is talking (window closed) so it's held,
        then the user hangs up before it can be spoken → it must reach them on the
        IM channel, not vanish."""
        source = FakeTaskSource()
        source.add_task("t_held", "running")
        session = _open_session()
        runner = build_bridge_runner(
            session=session, source=source, fallback_platform=_PLATFORM, fallback_chat=_CHAT
        )

        # completes while the user is speaking → held, not spoken
        session.user_state = "speaking"
        source.set_status("t_held", "done")
        source.add_event("t_held", "completed", "报告好了")
        await runner_poll(runner, session)
        assert session.spoken == []  # held in-call

        await runner_hangup(runner)
        subs = fallback_subscriptions(source)
        assert ("t_held", _PLATFORM, _CHAT) in subs

    async def test_a_still_running_task_is_handed_to_the_im_channel(self):
        """A task that hasn't finished when the call ends will finish later — it's
        subscribed so its eventual completion reaches the user on IM."""
        source = FakeTaskSource()
        source.add_task("t_running", "running")
        session = _open_session()
        runner = build_bridge_runner(
            session=session, source=source, fallback_platform=_PLATFORM, fallback_chat=_CHAT
        )

        await runner_poll(runner, session)
        await runner_hangup(runner)

        assert ("t_running", _PLATFORM, _CHAT) in fallback_subscriptions(source)

    async def test_a_task_already_announced_in_call_is_not_re_sent_to_im(self):
        """No double-notify: a completion the user already HEARD in-call must NOT
        also be pushed to IM after hangup."""
        source = FakeTaskSource()
        source.add_task("t_heard", "running")
        session = _open_session()  # window OPEN → it gets announced in-call
        runner = build_bridge_runner(
            session=session, source=source, fallback_platform=_PLATFORM, fallback_chat=_CHAT
        )

        source.set_status("t_heard", "done")
        source.add_event("t_heard", "completed", "当面说过了")
        await runner_poll(runner, session)
        assert len(session.spoken) == 1  # heard in-call

        await runner_hangup(runner)
        assert all(task_id != "t_heard" for task_id, _, _ in fallback_subscriptions(source))


class TestFallbackIsOptional:
    async def test_no_im_channel_configured_means_no_fallback(self):
        """With no fallback chat configured, hangup subscribes nothing — in-call
        announce only, never an accidental push to a stale/empty channel."""
        source = FakeTaskSource()
        source.add_task("t_running", "running")
        session = _open_session()
        runner = build_bridge_runner(
            session=session, source=source, fallback_platform=_PLATFORM, fallback_chat=""
        )

        await runner_poll(runner, session)
        await runner_hangup(runner)

        assert fallback_subscriptions(source) == []
