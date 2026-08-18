#!/usr/bin/env python3
"""One-shot self-check for the offline Qwen3-ASR model (V1.3 / M8 step 1).

Builds the recognizer through our OWN ``build_qwen3_recognizer`` — so it exercises
the exact file layout + ``from_qwen3_asr`` args the voice worker uses — then
decodes the bundled ``test_wavs/*.wav`` and prints the transcript. Exit 0 = the
model loads (and, if samples are present, decodes) with the installed sherpa-onnx.

Run it from the hermes-agent/ dir with the project venv, e.g.::

    VOICE_LK_STT_MODEL_DIR=~/.hermes/models/sherpa-onnx-qwen3-asr \\
        ../.venv/bin/python scripts/qwen3_selfcheck.py

(``scripts/fetch_qwen3_model.sh`` calls this for you after downloading.)
"""
from __future__ import annotations

import glob
import os
import sys
import wave

# Make voice_livekit importable no matter the cwd: `python scripts/x.py` puts
# scripts/ on sys.path[0], not the module root — add the module root (its parent).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

model_dir = os.environ.get("VOICE_LK_STT_MODEL_DIR") or os.path.expanduser(
    "~/.hermes/models/sherpa-onnx-qwen3-asr"
)

try:
    from voice_livekit.sherpa_stt import build_qwen3_recognizer
except ModuleNotFoundError:
    sys.exit(
        "cannot import voice_livekit — run this from the hermes-agent/ dir with the "
        "project venv (e.g. ../.venv/bin/python scripts/qwen3_selfcheck.py)."
    )

print(f"[1/3] validating files + building recognizer from {model_dir} …")
try:
    rec = build_qwen3_recognizer(model_dir)  # FileNotFoundError if anything is missing
except FileNotFoundError as e:
    sys.exit(f"FAIL: {e}")
print("      OK — from_qwen3_asr loaded with the installed sherpa-onnx")


def _read_wav(path: str) -> tuple[int, np.ndarray]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if nch > 1:
        pcm = pcm.reshape(-1, nch)[:, 0]  # first channel only
    return sr, pcm.astype(np.float32) / 32768.0


wavs = sorted(glob.glob(os.path.join(model_dir, "test_wavs", "*.wav")))
if not wavs:
    print("[2/3] no test_wavs/*.wav bundled — load OK is enough")
    print("READY: model loads. Start the call with VOICE_LK_STT=qwen3.")
    sys.exit(0)

print(f"[2/3] decoding {min(len(wavs), 3)} sample wav(s) …")
for path in wavs[:3]:
    sr, samples = _read_wav(path)
    s = rec.create_stream()
    s.accept_waveform(sr, samples)
    rec.decode_stream(s)
    print(f"      {os.path.basename(path)} → {s.result.text!r}")

print("[3/3] READY: model loads AND decodes. Start the call with VOICE_LK_STT=qwen3.")
