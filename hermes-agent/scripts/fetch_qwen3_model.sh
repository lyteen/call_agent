#!/usr/bin/env bash
#
# fetch_qwen3_model.sh — download the sherpa-onnx Qwen3-ASR OFFLINE model and
# self-check it loads/decodes with the installed sherpa-onnx + our own
# build_qwen3_recognizer (V1.3 / M8 step 1). RUN IT YOURSELF — the model is
# ~940MB (decoder.int8.onnx alone is 721M), so it is not auto-downloaded.
#
# Usage:
#   scripts/fetch_qwen3_model.sh
#   QWEN3_MODEL_URL=<other .tar.bz2> scripts/fetch_qwen3_model.sh   # pin a version
#   VOICE_LK_STT_MODEL_DIR=/path/to/dir scripts/fetch_qwen3_model.sh
#   PYTHON=/path/to/.venv/bin/python scripts/fetch_qwen3_model.sh
#
# Then run the call with:  VOICE_LK_STT=qwen3 python -m voice_livekit.agent_worker console
#
# Release page (verify the latest filename here):
#   https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
set -euo pipefail

MODEL_URL="${QWEN3_MODEL_URL:-https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2}"
DEST_DIR="${VOICE_LK_STT_MODEL_DIR:-$HOME/.hermes/models/sherpa-onnx-qwen3-asr}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_ROOT="$(dirname "$SCRIPT_DIR")"   # .../hermes-agent
REPO_ROOT="$(dirname "$MODULE_ROOT")"    # .../Voice_call
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON="python3"

echo "model url : $MODEL_URL"
echo "dest dir  : $DEST_DIR"
echo "python    : $PYTHON"

# Skip the download if the model is already in place (idempotent re-runs).
if [ -f "$DEST_DIR/conv_frontend.onnx" ] || [ -f "$DEST_DIR/encoder.int8.onnx" ]; then
  echo "==> model already present in $DEST_DIR — skipping download"
else
  mkdir -p "$DEST_DIR"
  tarball="$(mktemp -t qwen3asr.XXXXXX)"
  tmpdir="$(mktemp -d)"
  trap 'rm -rf "$tarball" "$tmpdir"' EXIT

  echo "==> downloading (~940MB, one-time)…"
  if command -v curl >/dev/null 2>&1; then
    curl -SL --fail -o "$tarball" "$MODEL_URL"
  else
    wget -O "$tarball" "$MODEL_URL"
  fi

  echo "==> extracting…"
  tar xjf "$tarball" -C "$tmpdir"
  inner="$(find "$tmpdir" -mindepth 1 -maxdepth 1 -type d | head -n1)"
  if [ -z "$inner" ]; then
    echo "FAIL: tarball had no top-level directory" >&2
    exit 1
  fi
  shopt -s dotglob
  mv "$inner"/* "$DEST_DIR"/
  shopt -u dotglob
  echo "==> installed into $DEST_DIR"
fi

echo "==> self-check (load + decode a sample wav)…"
cd "$MODULE_ROOT"
VOICE_LK_STT_MODEL_DIR="$DEST_DIR" "$PYTHON" scripts/qwen3_selfcheck.py

echo
echo "Done. Start the call with:  VOICE_LK_STT=qwen3 python -m voice_livekit.agent_worker console"
