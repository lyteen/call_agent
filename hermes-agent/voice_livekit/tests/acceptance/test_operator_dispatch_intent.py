"""FROZEN intent contract — the operator (接线员) dispatch behavior.

Two real-call complaints (2026-06-11) drove this:
  1. The brain KNEW kanban existed but still did the work itself instead of
     keeping its operator identity — because the voice prompt had no operator
     persona at all (it even said "use a tool quietly and sum up the result",
     i.e. do it yourself).
  2. When it did act, the call went silent (no "I'm on it" before a tool call),
     and it never discussed the task before committing to it.

Both trace to the SAME gap: the voice prompt carried no dispatch playbook. The
fix layers one on — but only when the brain actually holds the kanban tools (D2),
or it'd be told to call a tool it doesn't have.

We can't unit-test live LLM behavior (that's the M7 manual runbook). What we CAN
freeze, deterministically, is that the prompt actually CARRIES these instructions
and is correctly gated. Same seam as the MiniMax speech-cue prompt test. Do NOT
edit this file to make code pass — a failure means the prompt lost an intent or
the gating broke (re-confirm with the user).
"""

from __future__ import annotations

import pytest

from harness.bindings import (
    voice_prompt_dispatch_traits,
    voice_prompt_has_dispatch_playbook,
)

pytestmark = [pytest.mark.unit]


class TestPlaybookGating:
    def test_playbook_present_when_the_brain_has_dispatch_tools(self):
        """When the operator actually holds the kanban tools, the prompt carries
        the dispatch playbook — so the brain knows to behave like a 接线员."""
        assert voice_prompt_has_dispatch_playbook(dispatch_enabled=True) is True

    def test_playbook_absent_without_dispatch_tools(self):
        """No kanban tools → no playbook. Telling a brain to delegate via a tool it
        doesn't have would just make it apologize or hallucinate the call."""
        assert voice_prompt_has_dispatch_playbook(dispatch_enabled=False) is False


class TestOperatorIntents:
    """Each is a behavior the M7 runbook checks on a live call; here we pin that
    the prompt actually instructs it."""

    def test_delegates_heavy_work_instead_of_grinding_through_it(self):
        """Issue 1 — time-consuming work goes to a background worker, the brain
        does NOT do it itself on the call."""
        assert voice_prompt_dispatch_traits()["delegates_heavy_work"] is True

    def test_still_answers_quick_things_directly(self):
        """Not everything is a task — a fact or a one-step lookup is answered on
        the spot, so the caller isn't told to "wait for a worker" over trivia."""
        assert voice_prompt_dispatch_traits()["answers_quick_things_inline"] is True

    def test_discusses_scope_before_dispatching(self):
        """Issue 2b — the operator talks the task through (what, what it should
        look like, any deadline) and only dispatches once the caller confirms."""
        assert voice_prompt_dispatch_traits()["discusses_before_dispatch"] is True

    def test_speaks_before_creating_the_task_so_there_is_no_silence(self):
        """Issue 2a — it says a short line BEFORE calling kanban_create, so the
        caller hears it moving instead of dead air during the tool call."""
        assert voice_prompt_dispatch_traits()["speaks_before_dispatching"] is True

    def test_announces_the_dispatch_to_the_caller(self):
        """The original ask — after dispatching, it tells the caller the task is on
        its way ("任务已经派下去了")."""
        assert voice_prompt_dispatch_traits()["announces_dispatch"] is True

    def test_reports_real_task_status_on_query(self):
        """When asked how a task is going, it LOOKS IT UP (kanban_show/list) and
        states the real status — never makes one up."""
        assert voice_prompt_dispatch_traits()["reports_real_status"] is True

    def test_reads_caller_materials_from_inbox_with_absolute_paths(self):
        """Materials the caller drops default to ~/.hermes/inbox, and file paths are
        ABSOLUTE — a relative name wouldn't resolve in a dispatched worker's own
        directory (the worker runs under ~/.hermes/kanban/workspaces/<task>)."""
        assert voice_prompt_dispatch_traits()["reads_materials_from_inbox"] is True
