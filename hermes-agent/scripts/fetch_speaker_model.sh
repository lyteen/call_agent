#!/usr/bin/env bash
#
# fetch_speaker_model.sh — download the sherpa-onnx speaker-embedding model (3D-Speaker
# CAM++ zh-cn, ~28MB) the V1.4 speaker gate uses, and self-check it loads + produces an
# embedding with the installed sherpa-onnx (V1.4 / M9 step 1). RUN IT YOURSELF.
#
# Usage:
#   scripts/fetch_speaker_model.sh
#   SPEAKER_MODEL_URL=<other .onnx> scripts/fetch_speaker_model.sh        # pin a model
#   VOICE_LK_SPEAKER_MODEL=/path/to/model.onnx scripts/fetch_speaker_model.sh
#   PYTHON=/path/to/.venv/bin/python scripts/fetch_speaker_model.sh
#
# Then enroll the owner (a few WAVs of just you):  scripts/enroll_owner.py a.wav b.wav c.wav
# Then start the call with:
#   VOICE_LK_STT=qwen3 VOICE_LK_SPEAKER_GATE=1 python -m voice_livekit.agent_worker console
#
# Release page (verify the latest filename here — note the tag's spelling "recongition"):
#   https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models
set -euo pipefail

MODEL_URL="${SPEAKER_MODEL_URL:-https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx}"
DEST="${VOICE_LK_SPEAKER_MODEL:-$HOME/.hermes/models/speaker/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_ROOT="$(dirname "$SCRIPT_DIR")"   # .../hermes-agent
REPO_ROOT="$(dirname "$MODULE_ROOT")"    # .../Voice_call
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON="python3"

echo "model url : $MODEL_URL"
echo "dest      : $DEST"
echo "python    : $PYTHON"

if [ -f "$DEST" ]; then
  echo "==> model already present at $DEST — skipping download"
else
  mkdir -p "$(dirname "$DEST")"
  echo "==> downloading (~28MB, one-time)…"
  if command -v curl >/dev/null 2>&1; then
    curl -SL --fail -o "$DEST" "$MODEL_URL"
  else
    wget -O "$DEST" "$MODEL_URL"
  fi
  echo "==> saved to $DEST"
fi

echo "==> self-check (load + extract one embedding)…"
MODULE_ROOT="$MODULE_ROOT" VOICE_LK_SPEAKER_MODEL="$DEST" "$PYTHON" - <<'PY'
import os, sys
sys.path.insert(0, os.environ["MODULE_ROOT"])  # make voice_livekit importable
import numpy as np
from voice_livekit.speaker_gate import build_speaker_extractor
ext = build_speaker_extractor(os.environ["VOICE_LK_SPEAKER_MODEL"])
# 1s of quiet noise is enough to confirm the graph runs and the dim is sane.
samples = (np.random.RandomState(0).randn(16000) * 0.01).astype(np.float32)
st = ext.create_stream(); st.accept_waveform(16000, samples); st.input_finished()
assert ext.is_ready(st), "extractor not ready on 1s of audio"
emb = np.asarray(ext.compute(st), dtype=np.float32)
print(f"OK — embedding dim = {emb.shape[0]} (CAM++ zh-cn is 192)")
PY

echo
echo "Next: enroll the owner —"
echo "  scripts/enroll_owner.py owner1.wav owner2.wav owner3.wav"
echo "Then start the call —"
echo "  VOICE_LK_STT=qwen3 VOICE_LK_SPEAKER_GATE=1 python -m voice_livekit.agent_worker console"
