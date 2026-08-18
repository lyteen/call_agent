"""Speaker gate — verify each VAD-segmented utterance against the PRE-ENROLLED
owner before it reaches the ASR, so a bystander's voice never becomes a turn.

Why this exists (V1.4 — see
docs/V1.4-voiceprint-extraction/proposal/proposal-voiceprint-gate.md):

  In a multi-person room the offline ASR path transcribes EVERY speaker, so a
  bystander's words become a user turn and the brain answers them (and any speech
  also triggers barge-in). This module adds the first cut — a TRANSCRIPTION gate.

Where it sits: the offline Qwen3 path is already ``StreamAdapter(stt, vad)`` — the
VAD segments a whole utterance and hands it to the inner non-streaming STT. We wrap
that inner STT in ``SpeakerGatedSTT``: it extracts a speaker embedding from the
WHOLE utterance (embeddings need a full segment — a single word is unreliable),
compares it to the enrolled owner, and only delegates the owner's utterance to the
ASR. A stranger's utterance returns an empty final (no turn) and is never decoded —
the expensive Qwen3 pass is skipped entirely.

Three pieces, all testable with a fake extractor + fake inner STT (no real model):
  • ``OwnerProfile`` — N reference embeddings (Q2: score is the MAX similarity),
    persisted as JSON by the enrollment script and reloaded per worker.
  • ``SpeakerGate`` — ``verdict(samples)`` → ``Verdict(is_owner, score, short)``.
    The embedding extraction is CPU-bound, so the STT runs it in an executor thread
    (D1). A too-short utterance is decided by policy alone (``strict_short``),
    without even computing an embedding.
  • ``SpeakerGatedSTT`` — the ``stt.STT`` decorator placed inside ``StreamAdapter``.

The gate object is intentionally reusable by the (future) second cut — a fast
barge-in gate — which needs the same samples→verdict step.
"""

from __future__ import annotations

import contextlib
import json
import logging
import pathlib
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
    NotGivenOr,
    stt,
)
from livekit.agents.types import NOT_GIVEN

from .sherpa_stt import _to_float32

logger = logging.getLogger("voice_livekit.speaker_gate")

# A reject-audio sink: called on each rejected utterance ONLY when debug audio is
# enabled (VOICE_LK_SPEAKER_DEBUG_AUDIO=1). ``(float32 samples, sample_rate, info)``.
RejectAudioSink = Callable[[Any, int, dict], None]


@dataclass(frozen=True)
class Verdict:
    """The gate's decision for one utterance.

    ``is_owner`` — whether to admit it (delegate to ASR). ``score`` — the max cosine
    similarity to an owner reference, or ``None`` when no embedding was scored (a
    too-short utterance decided by policy). ``short`` — whether the utterance was
    below ``min_speech_ms`` (unreliable embedding)."""

    is_owner: bool
    score: Optional[float]
    short: bool


def _l2norm(vec: Any) -> Any:
    import numpy as np

    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v if n == 0.0 else v / n


class OwnerProfile:
    """The enrolled owner's reference embeddings. Keeps N samples and scores an
    incoming embedding by the MAX cosine similarity over them (Q2: robust to
    different sentences/pace — a match against any one enrolled sample admits the
    owner). Persisted as JSON so the enrollment script writes it once and every
    worker reloads it."""

    def __init__(self, embeddings: Optional[list] = None, *, model: str = "") -> None:
        import numpy as np

        self._embeddings = [
            np.asarray(e, dtype=np.float32).reshape(-1) for e in (embeddings or [])
        ]
        self.model = model

    @property
    def embeddings(self) -> list:
        return list(self._embeddings)

    @property
    def dim(self) -> int:
        return int(self._embeddings[0].shape[0]) if self._embeddings else 0

    def is_empty(self) -> bool:
        return not self._embeddings

    def add(self, embedding: Any) -> None:
        import numpy as np

        self._embeddings.append(np.asarray(embedding, dtype=np.float32).reshape(-1))

    def max_similarity(self, embedding: Any) -> float:
        """Highest cosine similarity between ``embedding`` and any enrolled
        reference (−1.0 if the profile is empty)."""
        import numpy as np

        if not self._embeddings:
            return -1.0
        e = _l2norm(embedding)
        return max(float(np.dot(e, _l2norm(ref))) for ref in self._embeddings)

    def save(self, path: str) -> None:
        p = pathlib.Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "model": self.model,
            "dim": self.dim,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "embeddings": [[float(x) for x in e] for e in self._embeddings],
        }
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)  # atomic

    @classmethod
    def load(cls, path: str) -> "OwnerProfile":
        p = pathlib.Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(
                f"owner voiceprint not found: {p}. Enroll the owner first — run "
                "scripts/enroll_owner.py (records a few seconds and writes this file)."
            )
        data = json.loads(p.read_text(encoding="utf-8"))
        embeddings = data.get("embeddings") or []
        if not embeddings:
            raise ValueError(f"owner voiceprint {p} holds no embeddings — re-enroll.")
        return cls(embeddings, model=data.get("model", ""))


class SpeakerGate:
    """Verifies an utterance's speaker against the enrolled owner.

    ``verdict(samples, sample_rate)`` extracts a speaker embedding via ``extractor``
    (a sherpa-onnx ``SpeakerEmbeddingExtractor`` or a test double with the same
    create_stream/accept_waveform/input_finished/is_ready/compute API) and compares
    it to ``owner``. A utterance shorter than ``min_speech_ms`` has an unreliable
    embedding, so it is decided by policy WITHOUT extracting one: ``strict_short``
    off ⇒ admit (fail-open, don't drop the owner's brief "好/嗯"); on ⇒ reject.

    ``verdict`` is synchronous (pure compute); the caller runs it in an executor
    thread so the CPU work never blocks the event loop (D1)."""

    def __init__(
        self,
        *,
        extractor: Any,
        owner: OwnerProfile,
        threshold: float,
        min_speech_ms: int = 600,
        strict_short: bool = False,
        sample_rate: int = 16000,
    ) -> None:
        self._extractor = extractor
        self._owner = owner
        self._threshold = float(threshold)
        self._min_speech_ms = int(min_speech_ms)
        self._strict_short = bool(strict_short)
        self._sample_rate = int(sample_rate)

    def _duration_ms(self, samples: Any, sample_rate: int) -> float:
        import numpy as np

        n = int(np.asarray(samples).reshape(-1).size)
        return (n / sample_rate) * 1000.0 if sample_rate else 0.0

    def _embed(self, samples: Any, sample_rate: int):
        import numpy as np

        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate, np.asarray(samples, dtype=np.float32))
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return None
        return self._extractor.compute(stream)

    def verdict(self, samples: Any, sample_rate: Optional[int] = None) -> Verdict:
        sr = int(sample_rate or self._sample_rate)
        if self._duration_ms(samples, sr) < self._min_speech_ms:
            # Too short to trust an embedding — decide on policy alone, don't extract.
            return Verdict(is_owner=not self._strict_short, score=None, short=True)
        emb = self._embed(samples, sr)
        if emb is None:
            # The extractor needs more audio than we have — treat as short.
            return Verdict(is_owner=not self._strict_short, score=None, short=True)
        score = self._owner.max_similarity(emb)
        return Verdict(is_owner=score >= self._threshold, score=score, short=False)


class SpeakerGatedSTT(stt.STT):
    """An ``stt.STT`` decorator that admits only the owner's utterances.

    Placed INSIDE ``stt.StreamAdapter`` (which the VAD drives), so each
    ``_recognize_impl`` call carries one whole VAD-segmented utterance. It extracts
    a speaker embedding (off the event loop, D1), and:
      • owner  → delegates to the inner recognizer (the answer is transcribed);
      • stranger → returns an EMPTY final (no turn) and the inner ASR is never run
        — the expensive decode is skipped. Always logs a REDACTED score+duration;
        when ``reject_audio_sink`` is set (debug only) it also hands over the audio.

    Capabilities are forwarded from the inner STT, so wrapping the offline
    recognizer stays non-streaming / no-interim and the gate is invisible to the
    rest of the pipeline."""

    def __init__(
        self,
        *,
        inner: stt.STT,
        gate: SpeakerGate,
        reject_audio_sink: Optional[RejectAudioSink] = None,
    ) -> None:
        super().__init__(capabilities=inner.capabilities)
        self._inner = inner
        self._gate = gate
        self._reject_audio_sink = reject_audio_sink

    def _empty_final(self) -> stt.SpeechEvent:
        # No usable alternative → the caller fires no (empty) turn — same shape the
        # offline recognizer produces for a blank decode.
        return stt.SpeechEvent(type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[])

    async def _recognize_impl(
        self,
        buffer: Any,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        import asyncio

        import numpy as np

        frames = buffer if isinstance(buffer, list) else [buffer]
        arrays = [_to_float32(f) for f in frames]
        if not arrays or sum(a.size for a in arrays) == 0:
            return self._empty_final()  # nothing in → no turn, nothing to verify
        samples = np.concatenate(arrays)
        sample_rate = frames[0].sample_rate

        loop = asyncio.get_running_loop()
        verdict = await loop.run_in_executor(
            None, self._gate.verdict, samples, sample_rate
        )
        if verdict.is_owner:
            return await self._inner._recognize_impl(
                buffer, language=language, conn_options=conn_options
            )

        dur_ms = int(samples.size / sample_rate * 1000) if sample_rate else 0
        logger.info(
            "speaker gate: rejected non-owner utterance (score=%s, dur_ms=%d, short=%s)",
            f"{verdict.score:.3f}" if verdict.score is not None else "n/a",
            dur_ms,
            verdict.short,
        )
        if self._reject_audio_sink is not None:
            with contextlib.suppress(Exception):
                self._reject_audio_sink(
                    samples, sample_rate, {"score": verdict.score, "short": verdict.short}
                )
        return self._empty_final()

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ):
        # The gate wraps the offline (non-streaming) recognizer; like it, the live
        # path is ``StreamAdapter(stt, vad)``. Delegate so the inner's helpful error
        # is what a misuse surfaces.
        return self._inner.stream(language=language, conn_options=conn_options)


# ── Live builders (need a real model; not exercised by the frozen contract) ──────

# The released sherpa-onnx CAM++ Chinese model file an extractor loads by default.
_SPEAKER_MODEL_HELP = (
    "Download a sherpa-onnx speaker-embedding model (e.g. 3D-Speaker CAM++ "
    "zh-cn-common, ~28MB) from "
    "https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models "
    "— or run scripts/fetch_speaker_model.sh — and set VOICE_LK_SPEAKER_MODEL to "
    "the .onnx path (default ~/.hermes/models/speaker/...)."
)


def build_speaker_extractor(model_path: str, *, num_threads: int = 1, provider: str = "cpu") -> Any:
    """Build a sherpa-onnx ``SpeakerEmbeddingExtractor`` from an ONNX model file.
    Validates the file exists FIRST (clear error, no sherpa import needed) so a
    misconfigured path fails loudly. Built once per worker and shared (prewarm)."""
    p = pathlib.Path(model_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(
            f"speaker-embedding model not found: {p}. {_SPEAKER_MODEL_HELP}"
        )

    import sherpa_onnx  # heavy; imported only when actually building a real extractor

    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(p), num_threads=num_threads, provider=provider
    )
    return sherpa_onnx.SpeakerEmbeddingExtractor(config)


def load_owner_profile(path: str) -> OwnerProfile:
    """Load the enrolled owner profile, raising a clear error if it's missing."""
    return OwnerProfile.load(path)


def make_wav_reject_sink(directory: str) -> RejectAudioSink:
    """A reject-audio sink (debug only) that writes each rejected utterance to a
    timestamped 16-bit PCM WAV under ``directory``, with the score in the filename,
    for offline threshold tuning. Only wired when VOICE_LK_SPEAKER_DEBUG_AUDIO=1;
    remove/degrade before release."""
    base = pathlib.Path(directory).expanduser()

    def _sink(samples: Any, sample_rate: int, info: dict) -> None:
        import wave

        import numpy as np

        base.mkdir(parents=True, exist_ok=True)
        score = info.get("score")
        tag = f"{score:.3f}" if isinstance(score, (int, float)) else "na"
        name = f"reject-{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}-s{tag}.wav"
        pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
        pcm16 = (pcm * 32767.0).astype(np.int16)
        with wave.open(str(base / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(sample_rate))
            w.writeframes(pcm16.tobytes())

    return _sink


__all__ = [
    "Verdict",
    "OwnerProfile",
    "SpeakerGate",
    "SpeakerGatedSTT",
    "build_speaker_extractor",
    "load_owner_profile",
    "make_wav_reject_sink",
]
