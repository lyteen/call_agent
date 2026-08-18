"""Test doubles for the hermes side of the seam.

``FakeBrain`` mirrors the *known, fixed* hermes ``AIAgent`` contract that the
adapter depends on (verified in the proposal doc, section 2):

    * ``stream_delta_callback`` attribute — set by the adapter; called with each
      text delta and finally ``None`` to mark end-of-stream
      (`agent/conversation_loop.py:4014`).
    * ``run_conversation(message, conversation_history=, stream_callback=)`` —
      BLOCKING; the REAL multi-turn entrypoint. Returns
      ``{"final_response", "messages"}`` where ``messages`` is the full thread
      (prior history + this user + assistant) the caller is expected to feed
      back next turn (`run_agent.py:4859`, `conversation_loop.py:1195-1202`).
    * ``chat(message, stream_callback=None) -> str`` — the STATELESS convenience
      wrapper (`run_agent.py:4872`); calls ``run_conversation`` with NO history.
      Using it for a multi-turn call IS the cross-turn-memory bug — see
      ``docs/bugfix-voice-multiturn-memory.md``.
    * ``interrupt(message=None)`` / ``clear_interrupt()`` — barge-in hooks
      (`run_agent.py:2237/2305`).

Because this contract is already fixed in hermes, the double is concrete (it
lives in the harness/shell, not the frozen core). Tests configure it via a
``script`` of deltas or a custom ``on_chat`` callable for timing/threading
fingerprints, and observe what the brain was handed via ``received_messages``
(the user turn) and ``received_histories`` (the conversation history per call).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class TurnResult:
    """Outcome of a call-level (entrypoint-policy) turn — see ``session_turn``.

    Unlike the raw adapter stream, the call-level turn never raises for a brain
    error: it speaks a fallback line and keeps the call alive (probe P2 = A).
    """

    chunks: list[str]
    spoke_fallback: bool
    session_alive: bool


class FakeBrain:
    """Stand-in for a hermes ``AIAgent`` instance (one per call)."""

    def __init__(
        self,
        script: Optional[list] = None,
        on_chat: Optional[Callable[["FakeBrain", str, Optional[Callable]], str]] = None,
    ) -> None:
        # Adapter sets this; the real agent fires it from its worker thread.
        self.stream_delta_callback: Optional[Callable[[Optional[str]], None]] = None

        # Observation surface for assertions.
        self.received_messages: list[str] = []          # the user turn, per call
        self.received_histories: list[list[dict]] = []  # conversation_history, per call
        self.interrupt_calls: list[Optional[str]] = []
        self.clear_interrupt_calls: int = 0

        # ``script``: deltas to emit in order; include ``None`` to emit the
        # end-of-stream sentinel. If absent, ``on_chat`` drives behavior.
        self._script = script
        self._on_chat = on_chat

    # -- the contract the adapter consumes -------------------------------
    def run_conversation(
        self,
        message: str,
        system_message: Optional[str] = None,
        conversation_history: Optional[list] = None,
        task_id: Optional[str] = None,
        stream_callback: Optional[Callable] = None,
        persist_user_message: Optional[str] = None,
        **kwargs: Any,
    ) -> dict:
        """The real multi-turn entrypoint. Records what it was handed, emits the
        scripted deltas, and returns ``{"final_response", "messages"}`` with the
        full thread (prior history + this user + assistant) for the caller to
        carry forward."""
        self.received_messages.append(message)
        self.received_histories.append(list(conversation_history) if conversation_history else [])

        cb = stream_callback or self.stream_delta_callback
        if self._on_chat is not None:
            final = self._on_chat(self, message, cb)
        else:
            emitted: list[str] = []
            for item in self._script or []:
                if cb is not None:
                    cb(item)
                if item is not None:
                    emitted.append(item)
            final = "".join(emitted)

        messages = list(conversation_history) if conversation_history else []
        messages.append({"role": "user", "content": message})
        if final:
            messages.append({"role": "assistant", "content": final})
        return {"final_response": final, "messages": messages}

    def chat(self, message: str, stream_callback: Optional[Callable] = None) -> str:
        """Stateless convenience wrapper — no history threaded. (The bug path.)"""
        return self.run_conversation(message, stream_callback=stream_callback)["final_response"]

    def interrupt(self, message: Optional[str] = None) -> None:
        self.interrupt_calls.append(message)

    def clear_interrupt(self) -> None:
        self.clear_interrupt_calls += 1


class _FakeOnlineStream:
    """The per-utterance stream object a sherpa ``OnlineRecognizer`` hands out.
    Records the float32 sample arrays pushed into it (for the normalization
    fingerprint)."""

    def __init__(self) -> None:
        self.fed: list[Any] = []  # decode queue: (sample_rate, float32 samples)

    def accept_waveform(self, sample_rate: int, samples: Any) -> None:
        self.fed.append((sample_rate, samples))


class FakeRecognizer:
    """Scripted stand-in for sherpa-onnx ``OnlineRecognizer`` (its API is fixed
    and external, like hermes' for ``FakeBrain``, so the double is concrete and
    lives in the shell).

    ``script`` is a list of ``(text, is_endpoint)`` steps; each decoded chunk
    advances one step, exposing ``text`` via ``get_result`` and ``is_endpoint``
    via ``is_endpoint``. The adapter under test is expected to:
    ``create_stream → (per chunk) accept_waveform → while is_ready: decode_stream
    → get_result / is_endpoint → reset on endpoint``.
    """

    def __init__(self, script: Optional[list[tuple[str, bool]]] = None) -> None:
        self._script = list(script or [])
        self._step = 0
        self._cur = ""
        self._endpoint = False
        self.reset_calls = 0
        self.samples_seen: list[Any] = []        # float32 arrays the recognizer decoded
        self.decode_thread_ids: list[int] = []    # thread each decode_stream ran on

    def create_stream(self) -> _FakeOnlineStream:
        return _FakeOnlineStream()

    def is_ready(self, stream: _FakeOnlineStream) -> bool:
        return len(stream.fed) > 0

    def decode_stream(self, stream: _FakeOnlineStream) -> None:
        self.decode_thread_ids.append(threading.get_ident())
        _sr, samples = stream.fed.pop(0)
        self.samples_seen.append(samples)
        if self._step < len(self._script):
            self._cur, self._endpoint = self._script[self._step]
            self._step += 1
        else:
            self._endpoint = False

    def get_result(self, stream: _FakeOnlineStream) -> str:
        return self._cur

    def is_endpoint(self, stream: _FakeOnlineStream) -> bool:
        return self._endpoint

    def reset(self, stream: _FakeOnlineStream) -> None:
        self.reset_calls += 1
        self._cur = ""
        self._endpoint = False


class _FakeOfflineResult:
    """The result object a sherpa ``OfflineStream`` exposes after decode."""

    def __init__(self, text: str) -> None:
        self.text = text


class _FakeOfflineStream:
    """Per-utterance stream from a sherpa ``OfflineRecognizer``: it accepts the
    WHOLE utterance's audio, then exposes ``.result.text`` after one decode pass
    (records the float32 sample arrays for the normalization fingerprint)."""

    def __init__(self) -> None:
        self.fed: list[Any] = []  # (sample_rate, float32 samples) pushed before decode
        self._text = ""

    def accept_waveform(self, sample_rate: int, samples: Any) -> None:
        self.fed.append((sample_rate, samples))

    @property
    def result(self) -> _FakeOfflineResult:
        return _FakeOfflineResult(self._text)


class FakeOfflineRecognizer:
    """Scripted stand-in for sherpa-onnx ``OfflineRecognizer`` (Qwen3-ASR, V1.3).
    Its API is fixed and external (like the online one), so the double is concrete
    and lives in the shell.

    Offline decoding is a SINGLE batch pass over a whole utterance — NOT the
    streaming ``is_ready``/``decode_stream`` loop the online recognizer uses:
    ``st = create_stream(); st.accept_waveform(sr, whole_utterance);
    decode_stream(st); text = st.result.text``.

    ``script`` is one transcript string PER utterance; each ``decode_stream``
    advances to the next (so two utterances yield two independent texts, with no
    carry-over). An out-of-script decode yields ``""`` (a blank result).
    """

    def __init__(self, script: Optional[list[str]] = None) -> None:
        self._script = list(script or [])
        self._utt = 0
        self.samples_seen: list[Any] = []      # float32 arrays decoded (normalization fp)
        self.decode_thread_ids: list[int] = []  # thread each decode ran on (off-loop fp)

    def create_stream(self) -> _FakeOfflineStream:
        return _FakeOfflineStream()

    def decode_stream(self, stream: _FakeOfflineStream) -> None:
        self.decode_thread_ids.append(threading.get_ident())
        for (_sr, samples) in stream.fed:
            self.samples_seen.append(samples)
        text = self._script[self._utt] if self._utt < len(self._script) else ""
        self._utt += 1
        stream._text = text

    def decode_streams(self, streams: Any) -> None:
        # Batch variant of the API; defer to the single-stream path.
        for st in streams:
            self.decode_stream(st)


class _FakeEmbStream:
    """Per-utterance stream from a sherpa ``SpeakerEmbeddingExtractor``: it accepts
    the whole utterance's audio, then the extractor ``compute``s an embedding from
    it. Records the float32 samples and remembers the FIRST sample (the test's
    handle for which preset embedding this utterance maps to)."""

    def __init__(self) -> None:
        self.samples: list[Any] = []   # (sample_rate, float32 samples) pushed before compute
        self.total = 0
        self._first: Optional[float] = None
        self.finished = False

    def accept_waveform(self, sample_rate: int, samples: Any) -> None:
        import numpy as np

        arr = np.asarray(samples, dtype=float).reshape(-1)
        self.samples.append((sample_rate, samples))
        if self._first is None and arr.size:
            self._first = float(arr[0])
        self.total += int(arr.size)

    def input_finished(self) -> None:
        self.finished = True

    @property
    def key(self) -> int:
        """Recover the original int16 value of the FIRST sample (the gate feeds
        float32 = int16/32768), so a test scripts ``_pcm16([k])`` → embedding[k]."""
        return 0 if self._first is None else int(round(self._first * 32768.0))


class FakeSpeakerExtractor:
    """Scripted stand-in for sherpa-onnx ``SpeakerEmbeddingExtractor`` (V1.4). Its
    API is fixed and external (like the recognizers), so the double is concrete and
    lives in the shell.

    The flow the gate drives is: ``stream = create_stream();
    stream.accept_waveform(sr, samples); stream.input_finished();
    is_ready(stream); emb = compute(stream)``.

    ``vectors`` maps an utterance KEY (the int16 value of its first sample, so a
    test picks the embedding via ``_pcm16([k])``) to a fixed embedding vector — that
    lets a test land an exact cosine against a known owner reference (e.g. key→a
    vector at 0.5 cosine to pin the threshold boundary). An out-of-map key yields a
    zero vector (cosine 0 to any unit owner ref → a clear stranger). ``compute``
    records the thread it ran on (the off-the-loop fingerprint)."""

    def __init__(
        self, *, vectors: Optional[dict[int, list[float]]] = None, dim: int = 2,
        min_ready_samples: int = 1,
    ) -> None:
        import numpy as np

        self._vectors = {
            k: np.asarray(v, dtype=np.float32) for k, v in (vectors or {}).items()
        }
        self.dim = dim
        self._min_ready = min_ready_samples
        self.compute_thread_ids: list[int] = []   # thread each compute ran on (off-loop fp)
        self.samples_seen: list[Any] = []          # float32 arrays embedded (normalization fp)

    def create_stream(self) -> _FakeEmbStream:
        return _FakeEmbStream()

    def is_ready(self, stream: _FakeEmbStream) -> bool:
        return stream.total >= self._min_ready

    def compute(self, stream: _FakeEmbStream) -> Any:
        import numpy as np

        self.compute_thread_ids.append(threading.get_ident())
        for (_sr, samples) in stream.samples:
            self.samples_seen.append(samples)
        return self._vectors.get(stream.key, np.zeros(self.dim, dtype=np.float32))


class FakeKanbanEvents:
    """Scripted stand-in for the kanban ``task_events`` source the announcement
    bridge polls (V1.2). Mirrors the FIXED, external shape of
    ``list_events(conn, task_id)`` (``hermes_cli/kanban_db.py#L2676``): append-only
    rows, each with an autoincrement ``id``, a ``kind`` (``completed``/``blocked``/…)
    and a payload (here just ``summary``). Like ``FakeBrain``/``FakeRecognizer`` the
    double is concrete and lives in the shell because the API it mirrors is fixed.

    The real ``list_events`` returns ALL rows for a task — it does NOT cursor — so
    de-duplication (delivering each event once) is the BRIDGE's job. This fake
    therefore returns everything for the task; a test grows the log between polls
    via ``add`` to simulate a worker reporting progress.
    """

    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []
        self._next_id = 1
        self.read_task_ids: list[str] = []  # every task_id the bridge polled for

    def add(self, task_id: str, kind: str, summary: str = "") -> int:
        self._events.append(
            {"id": self._next_id, "task_id": task_id, "kind": kind, "summary": summary}
        )
        self._next_id += 1
        return self._next_id - 1

    def list_events(self, task_id: str) -> list[dict[str, Any]]:
        self.read_task_ids.append(task_id)
        return [dict(e) for e in self._events if e["task_id"] == task_id]


class FakeVoiceSession:
    """Stand-in for the LiveKit ``AgentSession`` the bridge speaks into (V1.2).

    Mirrors the FIXED proactive-speech API — ``say(text, *, allow_interruptions,
    add_to_chat_ctx, …)`` (``voice/agent_session.py#L1136``) and ``generate_reply``
    (``#L1170``) — and exposes the observable conversation state the bridge uses to
    pick a polite window (``UserState``/``AgentState``, ``voice/events.py``). One
    fake plays both the speech surface and the state surface; the live binding may
    back them with two real objects (AgentSession + the worker's tracked state).

    Every announcement is recorded verbatim, including the kwargs the bridge
    passed, so a test can assert the bridge set ``allow_interruptions`` itself
    rather than leaning on a framework default.
    """

    def __init__(self, *, agent_state: str = "idle", user_state: str = "listening") -> None:
        self.agent_state = agent_state          # idle | listening | thinking | speaking
        self.user_state = user_state            # speaking | listening | away
        self.closed = False
        self.spoken: list[dict[str, Any]] = []  # ordered announcements

    def say(self, text: str, **kwargs: Any) -> object:
        self.spoken.append({"channel": "say", "text": text, **kwargs})
        return object()  # a stand-in SpeechHandle

    def generate_reply(self, *, instructions: str = "", **kwargs: Any) -> object:
        self.spoken.append({"channel": "generate_reply", "text": instructions, **kwargs})
        return object()


class FakeTaskSource:
    """Live-source stand-in for the D7 post-hangup fallback test (V1.2): scripted
    task statuses + normalized events, and it RECORDS the subscriptions the runner
    asks for. Mirrors the duck-typed surface ``AnnouncementBridgeRunner`` consumes
    (``discover_task_ids`` / ``non_terminal_task_ids`` / ``list_events`` /
    ``subscribe``) so the fallback intent can be checked without sqlite or a real
    session."""

    _TERMINAL = ("done", "archived")

    def __init__(self) -> None:
        self._status: dict[str, str] = {}              # task_id -> status
        self._events: dict[str, list[dict[str, Any]]] = {}
        self._next_id = 1
        self.subscriptions: list[tuple[str, str, str]] = []  # (task_id, platform, chat_id)

    def add_task(self, task_id: str, status: str = "running") -> None:
        self._status[task_id] = status

    def set_status(self, task_id: str, status: str) -> None:
        self._status[task_id] = status

    def add_event(self, task_id: str, kind: str, summary: str = "") -> None:
        self._events.setdefault(task_id, []).append(
            {"id": self._next_id, "kind": kind, "summary": summary}
        )
        self._next_id += 1

    # -- the surface AnnouncementBridgeRunner consumes ------------------------
    def discover_task_ids(self) -> list[str]:
        return list(self._status)

    def non_terminal_task_ids(self) -> list[str]:
        return [t for t, s in self._status.items() if s not in self._TERMINAL]

    def list_events(self, task_id: str) -> list[dict[str, Any]]:
        return [dict(e) for e in self._events.get(task_id, [])]

    def subscribe(self, task_id: str, *, platform: str, chat_id: str) -> None:
        self.subscriptions.append((task_id, platform, chat_id))


def blocking_brain(deltas: list[str]) -> tuple[FakeBrain, threading.Event, threading.Event]:
    """A brain that emits ``deltas[0]``, then blocks inside the brain call until
    released — used by the streaming / event-loop fingerprints. Works through
    either ``chat()`` or ``run_conversation()`` (the former delegates).

    Returns ``(brain, entered, release)``:
        * ``entered`` is set once the brain call is executing (and has emitted
          the first delta).
        * set ``release`` to let it emit the rest and return.
    """
    entered = threading.Event()
    release = threading.Event()

    def on_chat(brain: FakeBrain, message: str, cb: Optional[Callable]) -> str:
        if cb is not None and deltas:
            cb(deltas[0])
        entered.set()
        release.wait(timeout=3.0)
        for d in deltas[1:]:
            if cb is not None:
                cb(d)
        if cb is not None:
            cb(None)  # end-of-stream sentinel
        return "".join(deltas)

    return FakeBrain(on_chat=on_chat), entered, release
