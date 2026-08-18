#!/usr/bin/env python3
"""Enroll the call owner's voiceprint for the V1.4 speaker gate (run ONCE).

Give it a few short WAV clips of JUST the owner speaking (different sentences,
normal pace, the room/mic you'll actually use). It extracts one speaker embedding
per clip through the SAME ``build_speaker_extractor`` the worker uses, stores them
as the owner profile (Q2: keep N, the gate scores by the MAX similarity), and
prints the clips' pairwise self-consistency so you can pick a threshold BELOW it.

Usage (from hermes-agent/, with the project venv)::

    ../.venv/bin/python scripts/enroll_owner.py owner1.wav owner2.wav owner3.wav
    ../.venv/bin/python scripts/enroll_owner.py *.wav --out ~/.hermes/voiceprints/owner.json

Each WAV should be 16-bit PCM; mono 16 kHz is ideal (stereo is averaged to mono;
the model resamples other rates). Record 3+ clips of ~3–5 s each. Then calibrate
``VOICE_LK_SPEAKER_THRESHOLD`` (default 0.5) on a real call — keep it below the
"min pairwise" printed here, and above what bystanders score (M9).
"""
from __future__ import annotations

import argparse
import itertools
import os
import pathlib
import sys
import wave

import numpy as np

# Make voice_livekit importable no matter the cwd.
_ROOT = pathlib.Path(__file__).resolve().parent.parent  # .../hermes-agent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from voice_livekit.config import DEFAULT_SPEAKER_MODEL, DEFAULT_SPEAKER_OWNER
from voice_livekit.speaker_gate import OwnerProfile, build_speaker_extractor


def _read_wav_mono(path: str) -> tuple[int, np.ndarray]:
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise SystemExit(
                f"{path}: need 16-bit PCM WAV (got sampwidth={w.getsampwidth()}). "
                "Convert e.g.:  ffmpeg -i in.m4a -ar 16000 -ac 1 -c:a pcm_s16le out.wav"
            )
        sr = w.getframerate()
        ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:  # average channels → mono
        samples = samples.reshape(-1, ch).mean(axis=1)
    return sr, samples


def _l2norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n == 0.0 else v / n


def main() -> int:
    ap = argparse.ArgumentParser(description="Enroll the owner's voiceprint (V1.4).")
    ap.add_argument("wavs", nargs="+", help="WAV clips of just the owner speaking")
    ap.add_argument("--out", default=DEFAULT_SPEAKER_OWNER, help="owner profile json path")
    ap.add_argument("--model", default=DEFAULT_SPEAKER_MODEL, help="speaker-embedding .onnx")
    ap.add_argument("--name", default="owner", help="label stored in the profile")
    args = ap.parse_args()

    extractor = build_speaker_extractor(args.model)

    embeddings: list[np.ndarray] = []
    for path in args.wavs:
        sr, samples = _read_wav_mono(path)
        if samples.size / max(sr, 1) < 1.0:
            print(f"  warn: {path} is < 1s — embedding may be unreliable", file=sys.stderr)
        st = extractor.create_stream()
        st.accept_waveform(sr, samples)
        st.input_finished()
        if not extractor.is_ready(st):
            raise SystemExit(f"{path}: extractor not ready (clip too short?)")
        emb = np.asarray(extractor.compute(st), dtype=np.float32)
        embeddings.append(emb)
        print(f"  embedded {path}  (dim={emb.shape[0]}, {samples.size / max(sr,1):.1f}s)")

    # Self-consistency: pairwise cosine among the owner's own clips. A high, tight
    # cluster means good enrollment; a low pair means an inconsistent/noisy clip.
    if len(embeddings) >= 2:
        sims = [
            float(np.dot(_l2norm(a), _l2norm(b)))
            for a, b in itertools.combinations(embeddings, 2)
        ]
        print(
            f"\nowner self-consistency: min={min(sims):.3f} "
            f"mean={sum(sims)/len(sims):.3f} max={max(sims):.3f}"
        )
        print(
            "  → set VOICE_LK_SPEAKER_THRESHOLD a bit BELOW min (and above what "
            "bystanders score). Default 0.5; calibrate on a real call (M9)."
        )

    profile = OwnerProfile(embeddings, model=os.path.basename(args.model))
    profile.save(args.out)
    print(f"\nsaved {len(embeddings)} reference embedding(s) → {args.out}")
    print("Start the call with:")
    print("  VOICE_LK_STT=qwen3 VOICE_LK_SPEAKER_GATE=1 python -m voice_livekit.agent_worker console")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
