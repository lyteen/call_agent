# voice_livekit — acceptance tests (intent contract)

These tests were written **before** the `voice_livekit` module exists. They are
the frozen contract for the LiveKit × Hermes integration (see
[`docs/LiveKit-Hermes 通话整合方案.md`](../../docs/LiveKit-Hermes%20通话整合方案.md)).
Their job is to make every remaining disagreement about *what to build* visible
and adjudicated before any production code is written.

## Layout

```
voice_livekit/tests/
  acceptance/
    test_call_bridge_intent.py   FROZEN. The signed-off contract. Never edit to
                                 make code pass — a failure means code is wrong
                                 or intent changed (re-confirm with the user).
    test_probe_pending.py        OPEN questions, one per probe. Skipped until the
                                 user locks an answer, then promoted to frozen.
    test_manual_scenarios.py     MANUAL runbooks (live infra / human). Skipped
                                 unless `-m manual`.
  harness/
    bindings.py                  FLOATING. abstract role → real code. The ONLY
                                 file you edit after implementing the module.
    fakes.py                     FakeBrain — double for hermes' AIAgent contract.
  conftest.py                    registers `manual` / `probe_pending` markers.
```

The frozen tests talk only to abstract roles (`build_session`, `stream_turn`,
`trigger_barge_in`) and `FakeBrain`. No real `voice_livekit` symbol appears in
them, so renames and data-flow changes can't break the contract — only
`harness/bindings.py` changes.

## Running

```bash
# from hermes-agent/
pytest voice_livekit/tests                 # frozen + (skipped) pending; manual skipped
pytest voice_livekit/tests -m manual       # the human runbooks (M0–M4)
```

Before the code exists, the frozen tests are **red/pending by design** (the
bindings raise `NotImplementedError`). That is correct — review them as a
specification, not as passing tests.

## Wiring after the code lands

1. Implement `voice_livekit/` per the proposal.
2. Fill the three roles in `harness/bindings.py` (instructions are in that file).
3. Run `pytest voice_livekit/tests` — drive the frozen contract green.
4. Promote each `test_probe_pending` case as its probe answer is locked.
5. Walk the `-m manual` runbooks by hand for milestone sign-off.

> ⚠️ Special-marked tests: anything tagged `manual` needs **you** — real tokens,
> a live LiveKit server, the Swift/browser client, or a microphone. They never
> run in CI. See `acceptance/test_manual_scenarios.py` and
> [`docs/MANUAL_SCENARIOS.md`](../../docs/MANUAL_SCENARIOS.md).
