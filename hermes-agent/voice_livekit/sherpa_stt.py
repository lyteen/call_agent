"""SherpaSTT — a LiveKit streaming STT backed by a local sherpa-onnx Paraformer.

Runs offline ASR in-process (no cloud STT). sherpa-onnx's ``OnlineRecognizer``
maps cleanly onto LiveKit's ``RecognizeStream``:

  accept_waveform → (while is_ready) decode_stream → get_result (interim) →
  is_endpoint → reset (final)

Decoding is CPU-bound and blocking, so it runs in an executor thread (D1: never
block the event loop). Audio arrives as 16-bit PCM ``rtc.AudioFrame``s and is
converted to float32 in [-1, 1] before being fed to the recognizer. See
``docs/proposal-local-stt-and-minimax-tts.md`` §A.

The recognizer is injected (so it can be prewarmed once per worker and shared,
and faked in tests); ``from_model_dir`` builds the real one and validates the
model files are present, failing loudly otherwise.
"""

from __future__ import annotations

import asyncio
import pathlib
from typing import Any, Optional

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
    NotGivenOr,
    stt,
)
from livekit.agents.types import NOT_GIVEN

# The three files an int8 streaming Paraformer model directory must contain.
_ENCODER = "encoder.int8.onnx"
_DECODER = "decoder.int8.onnx"
_TOKENS = "tokens.txt"

_MODEL_HELP = (
    "Download e.g. sherpa-onnx-streaming-paraformer-bilingual-zh-en from "
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ and set "
    "VOICE_LK_STT_MODEL_DIR to the extracted directory (or place it at the default "
    "~/.hermes/models/... path)."
)

# The files an offline Qwen3-ASR model directory must contain. The released
# package uses int8 graphs (encoder.int8.onnx / decoder.int8.onnx) with a
# non-quantized conv_frontend, and a tokenizer/ SUBDIR; some exports drop the
# int8 suffix / put the tokenizer at the root, so we accept either layout.
_QWEN3_CONV = ("conv_frontend.onnx", "conv_frontend.int8.onnx")
_QWEN3_ENCODER = ("encoder.int8.onnx", "encoder.onnx")
_QWEN3_DECODER = ("decoder.int8.onnx", "decoder.onnx")
_QWEN3_TOKENIZER = ("vocab.json", "merges.txt")

_QWEN3_MODEL_HELP = (
    "Download a sherpa-onnx Qwen3-ASR model (e.g. "
    "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2) from "
    "https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models — or just run "
    "scripts/fetch_qwen3_model.sh — and set VOICE_LK_STT_MODEL_DIR to the "
    "extracted directory (default ~/.hermes/models/sherpa-onnx-qwen3-asr). The dir "
    "holds conv_frontend.onnx / encoder.int8.onnx / decoder.int8.onnx and a "
    "tokenizer/ subdir (vocab.json / merges.txt / tokenizer_config.json)."
)


def _first_existing(d: pathlib.Path, names: tuple[str, ...]) -> Optional[pathlib.Path]:
    """First of ``names`` that exists in ``d`` (lets us accept int8/fp32 variants)."""
    for n in names:
        p = d / n
        if p.is_file():
            return p
    return None


def build_paraformer_recognizer(model_dir: str, *, num_threads: int = 1) -> Any:
    """Build a sherpa-onnx streaming Paraformer ``OnlineRecognizer`` from a model
    directory. Validates the model files exist FIRST (clear error, no sherpa
    import needed) so a misconfigured path fails loudly rather than mysteriously.
    """
    d = pathlib.Path(model_dir).expanduser()
    paths = {name: d / name for name in (_ENCODER, _DECODER, _TOKENS)}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"sherpa-onnx Paraformer model files not found: {missing}. {_MODEL_HELP}"
        )

    import sherpa_onnx  # heavy; imported only when actually building a real model

    return sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=str(paths[_TOKENS]),
        encoder=str(paths[_ENCODER]),
        decoder=str(paths[_DECODER]),
        num_threads=num_threads,
        sample_rate=16000,
        feature_dim=80,
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=1.2,
        rule3_min_utterance_length=300,
    )


def build_qwen3_recognizer(
    model_dir: str,
    *,
    num_threads: int = 1,
    max_new_tokens: int = 128,
    hotwords: str = "",
) -> Any:
    """Build a sherpa-onnx OFFLINE Qwen3-ASR ``OfflineRecognizer`` from a model
    directory (V1.3). Validates the model files exist FIRST (clear error, no
    sherpa import needed) so a misconfigured path fails loudly. Unlike the
    streaming Paraformer recognizer, this decodes a whole utterance in one batch
    pass and has no built-in endpointing — utterance boundaries are supplied by
    an external VAD (see ``stt.StreamAdapter`` wiring in ``agent_worker.py``).
    """
    d = pathlib.Path(model_dir).expanduser()
    conv = _first_existing(d, _QWEN3_CONV)
    encoder = _first_existing(d, _QWEN3_ENCODER)
    decoder = _first_existing(d, _QWEN3_DECODER)
    # Tokenizer lives in a tokenizer/ subdir in the released package; fall back to
    # the model dir root for exports that keep it flat.
    tok_dir = d / "tokenizer" if (d / "tokenizer" / "vocab.json").is_file() else d

    missing: list[str] = []
    if conv is None:
        missing.append(str(d / _QWEN3_CONV[0]))
    if encoder is None:
        missing.append(str(d / _QWEN3_ENCODER[0]))
    if decoder is None:
        missing.append(str(d / _QWEN3_DECODER[0]))
    missing += [str(tok_dir / t) for t in _QWEN3_TOKENIZER if not (tok_dir / t).is_file()]
    if missing:
        raise FileNotFoundError(
            f"sherpa-onnx Qwen3-ASR model files not found: {missing}. {_QWEN3_MODEL_HELP}"
        )

    import sherpa_onnx  # heavy; imported only when actually building a real model

    return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(conv),
        encoder=str(encoder),
        decoder=str(decoder),
        tokenizer=str(tok_dir),
        num_threads=num_threads,
        max_new_tokens=max_new_tokens,
        hotwords=hotwords,
    )


class SherpaSTT(stt.STT):
    """LiveKit streaming STT over a local sherpa-onnx ``OnlineRecognizer``."""

    def __init__(
        self,
        *,
        recognizer: Any = None,
        model_dir: Optional[str] = None,
        language: str = "zh",
        num_threads: int = 1,
        offline: bool = False,
        max_new_tokens: int = 128,
        hotwords: str = "",
    ) -> None:
        # Offline (Qwen3) decodes a whole utterance at once: non-streaming, no
        # interims. It is meant to be wrapped in ``stt.StreamAdapter(stt, vad)``,
        # which segments utterances with a VAD and calls ``_recognize_impl`` per
        # utterance. Streaming (Paraformer) keeps the live ``stream()`` path.
        self._offline = offline
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=not offline, interim_results=not offline
            )
        )
        self._language = language
        if recognizer is not None:
            self._recognizer = recognizer
        elif offline:
            if not model_dir:
                raise ValueError("offline SherpaSTT needs a recognizer or a model_dir")
            self._recognizer = build_qwen3_recognizer(
                model_dir,
                num_threads=num_threads,
                max_new_tokens=max_new_tokens,
                hotwords=hotwords,
            )
        else:
            if not model_dir:
                raise ValueError("SherpaSTT needs a recognizer or a model_dir")
            self._recognizer = build_paraformer_recognizer(model_dir, num_threads=num_threads)

    @property
    def model(self) -> str:
        return "qwen3-asr" if self._offline else "paraformer"

    @property
    def provider(self) -> str:
        return "sherpa-onnx"

    def _final_event(self, text: str) -> stt.SpeechEvent:
        # Verbatim text (mixed zh+en kept intact); only blank/whitespace yields no
        # alternative, so a silent/empty decode never fires an empty turn.
        alts = (
            [stt.SpeechData(language=self._language, text=text)]
            if text and text.strip()
            else []
        )
        return stt.SpeechEvent(type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=alts)

    def _decode_offline(self, sample_rate: int, samples: Any) -> str:
        # Runs in an executor thread: CPU/LLM-bound, must not block the loop (D1).
        rec = self._recognizer
        s = rec.create_stream()
        s.accept_waveform(sample_rate, samples)
        rec.decode_stream(s)  # offline = ONE batch pass (not the is_ready loop)
        return s.result.text

    async def _recognize_impl(
        self,
        buffer: Any,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        if not self._offline:
            # Streaming path uses stream(); batch recognize is not used there.
            raise NotImplementedError("streaming SherpaSTT is streaming-only; use stream()")
        import numpy as np

        frames = buffer if isinstance(buffer, list) else [buffer]
        arrays = [_to_float32(f) for f in frames]
        if not arrays:
            return self._final_event("")  # no audio → no fabricated transcript
        samples = np.concatenate(arrays)
        if samples.size == 0:
            return self._final_event("")
        sample_rate = frames[0].sample_rate
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(
            None, self._decode_offline, sample_rate, samples
        )
        return self._final_event(text or "")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> "SherpaRecognizeStream":
        if self._offline:
            # Offline has no native streaming; wrap it in stt.StreamAdapter(stt, vad).
            raise RuntimeError(
                "offline SherpaSTT (Qwen3) must be wrapped in stt.StreamAdapter(stt, vad)"
            )
        return SherpaRecognizeStream(self, conn_options=conn_options)


def _to_float32(frame: rtc.AudioFrame):
    """16-bit PCM frame → float32 numpy array in [-1, 1] (what sherpa expects)."""
    import numpy as np

    return np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0


class SherpaRecognizeStream(stt.RecognizeStream):
    def __init__(self, stt_: SherpaSTT, *, conn_options: APIConnectOptions) -> None:
        # sample_rate=16000 → the base class resamples any input down to 16 kHz.
        super().__init__(stt=stt_, conn_options=conn_options, sample_rate=16000)
        self._sherpa = stt_

    def _speech_event(self, kind: stt.SpeechEventType, text: str = "") -> stt.SpeechEvent:
        alts = (
            [stt.SpeechData(language=self._sherpa._language, text=text)] if text else []
        )
        return stt.SpeechEvent(type=kind, alternatives=alts)

    async def _run(self) -> None:
        rec = self._sherpa._recognizer
        s = rec.create_stream()
        loop = asyncio.get_running_loop()
        last_interim = ""

        def decode(sample_rate: int, samples) -> tuple[str, bool]:
            # Runs in an executor thread: CPU-bound, must not block the loop (D1).
            s.accept_waveform(sample_rate, samples)
            while rec.is_ready(s):
                rec.decode_stream(s)
            return rec.get_result(s), rec.is_endpoint(s)

        async for data in self._input_ch:
            if isinstance(data, self._FlushSentinel):
                continue
            samples = _to_float32(data)
            text, is_endpoint = await loop.run_in_executor(
                None, decode, data.sample_rate, samples
            )
            if text and text.strip() and text != last_interim:
                last_interim = text
                self._event_ch.send_nowait(
                    self._speech_event(stt.SpeechEventType.INTERIM_TRANSCRIPT, text)
                )
            if is_endpoint:
                if text and text.strip():
                    self._event_ch.send_nowait(
                        self._speech_event(stt.SpeechEventType.FINAL_TRANSCRIPT, text)
                    )
                    self._event_ch.send_nowait(
                        self._speech_event(stt.SpeechEventType.END_OF_SPEECH)
                    )
                rec.reset(s)
                last_interim = ""

        # SA1 = B (defaulted): only a recognizer-detected endpoint finalizes an
        # utterance. If the input stream ends with pending interim text but no
        # endpoint, we do NOT synthesize a final — that matches the streaming
        # contract ("no endpoint → no final"; see test_local_stt_intent.py). In a
        # real call endpoints fire on trailing silence, so this only affects an
        # abrupt teardown mid-word. Veto to A in the probe doc if you'd rather
        # keep the last partial.
