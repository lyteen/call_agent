"""Pytest wiring for the voice_livekit acceptance suite.

Two custom markers segregate tests that cannot run unattended:

  * ``manual``         — requires live infra and/or a human (real LiveKit server,
                         token/credentials, Swift/browser client, a microphone).
                         Skipped unless you explicitly select ``-m manual``.
  * ``probe_pending``  — the behavior is still an open question in the intent
                         probe document; the test is a placeholder until the
                         user locks the answer. Always skipped.

Everything else is a frozen, hermetic intent test that runs against the fakes
once the bindings in ``harness/bindings.py`` are wired.
"""

import asyncio
import inspect
import pathlib
import sys

import pytest

# Make both `harness`/`acceptance` (this tests dir) and the `voice_livekit`
# package (the hermes-agent repo root, two levels up) importable when pytest is
# run from anywhere.
_TESTS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parents[1]
for _p in (str(_TESTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """Run ``async def`` tests without depending on pytest-asyncio.

    Keeps the acceptance suite self-contained: a coroutine test is executed via
    ``asyncio.run`` with its resolved fixtures. Returning True tells pytest the
    call was handled.
    """
    func = pyfuncitem.obj
    if inspect.iscoroutinefunction(func):
        argnames = pyfuncitem._fixtureinfo.argnames
        kwargs = {name: pyfuncitem.funcargs[name] for name in argnames}
        asyncio.run(func(**kwargs))
        return True
    return None


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "manual: requires live LiveKit/Swift/microphone or human verification; "
        "skipped unless run with -m manual",
    )
    config.addinivalue_line(
        "markers",
        "probe_pending: behavior awaiting a user answer in the intent probe doc; "
        "skipped until locked",
    )
    config.addinivalue_line(
        "markers",
        "pending_impl: intent is LOCKED (proposal signed off) but the code isn't "
        "written yet; skipped until `执行`, then implemented to green",
    )


def pytest_collection_modifyitems(config, items):
    markexpr = config.getoption("markexpr") or ""
    manual_selected = "manual" in markexpr

    skip_manual = pytest.mark.skip(
        reason="MANUAL scenario — needs live LiveKit server / token / Swift "
        "client / mic. Run intentionally with `pytest -m manual` and follow the "
        "docstring runbook."
    )
    skip_pending = pytest.mark.skip(
        reason="awaiting probe answer — see docs/intent-probe-livekit-hermes.md "
        "or docs/intent-probe-local-stt-minimax-tts.md"
    )
    skip_pending_impl = pytest.mark.skip(
        reason="intent locked, code not written yet — see "
        "docs/proposal-local-stt-and-minimax-tts.md; wire harness bindings on `执行`"
    )
    for item in items:
        if "manual" in item.keywords and not manual_selected:
            item.add_marker(skip_manual)
        if "probe_pending" in item.keywords:
            item.add_marker(skip_pending)
        if "pending_impl" in item.keywords:
            item.add_marker(skip_pending_impl)
