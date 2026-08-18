#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
# Copyright FunASR (https://github.com/alibaba-damo-academy/FunASR). All Rights Reserved.
#  MIT License  (https://opensource.org/licenses/MIT)

"""
ASR + Speaker Diarization  ->  Markdown transcript.

Runs Qwen3-ASR-1.7B together with fsmn-vad (voice activity detection) and
cam++ (speaker model) over a single audio file or a whole folder of audio
files, and writes one Markdown transcript per input file.

Each transcript line looks like:

    [Speaker 0] [▶️](relative/path/to/audio.wav#t=1.5): 转写文本

where ``#t=1.5`` is the sentence start time in seconds (a media-fragment
hint), so clicking ▶️ in a Markdown viewer seeks the source audio to that
moment. The audio path is written relative to the Markdown file so the link
keeps working if you move both together.

Usage
-----
    # single file -> outputs/<name>.md
    python scripts/asr_to_markdown.py path/to/audio.wav

    # a folder of audio -> one .md per file, into a custom directory
    python scripts/asr_to_markdown.py path/to/folder -o my_transcripts

See ``--help`` for the full option list (model / device / language / ...).
"""

import argparse
import logging
import os
import sys

# Audio containers we attempt to transcribe when scanning a folder.
AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg",
    ".opus", ".wma", ".mp4", ".mkv", ".mov", ".webm",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("asr_to_markdown")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Transcribe audio with speaker diarization into Markdown.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input",
        help="Audio file, or a folder containing audio files to transcribe.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="outputs",
        help="Directory to write the .md transcripts into.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-ASR-1.7B",
        help="ASR model id.",
    )
    parser.add_argument(
        "--spk-model",
        default="cam++",
        help="Speaker (voiceprint) model for diarization.",
    )
    parser.add_argument(
        "--vad-model",
        default="fsmn-vad",
        help="Voice activity detection model for long-audio segmentation.",
    )
    parser.add_argument(
        "--hub",
        default="ms",
        choices=["ms", "hf"],
        help="Model hub: 'ms' (ModelScope) or 'hf' (HuggingFace).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device, e.g. cuda:0 / mps / cpu. Auto-detected if unset.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="Model dtype (e.g. bf16, fp16, fp32). Defaults to bf16 on CUDA.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Force a language (e.g. Chinese, English). Auto-detect if unset.",
    )
    parser.add_argument(
        "--preset-spk-num",
        type=int,
        default=None,
        help="Fix the number of speakers instead of auto-estimating it.",
    )
    parser.add_argument(
        "--batch-size-s",
        type=int,
        default=300,
        help="Max accumulated audio seconds per inference batch.",
    )
    return parser.parse_args(argv)


def detect_device():
    """Pick cuda -> mps -> cpu, mirroring the FunASR demos."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # torch missing or broken; AutoModel will surface it later
        pass
    return "cpu"


def collect_inputs(input_path):
    """Return a sorted list of audio files for a file or folder input."""
    if os.path.isfile(input_path):
        return [input_path]
    if os.path.isdir(input_path):
        files = []
        for name in sorted(os.listdir(input_path)):
            full = os.path.join(input_path, name)
            if os.path.isfile(full) and os.path.splitext(name)[1].lower() in AUDIO_EXTENSIONS:
                files.append(full)
        return files
    raise FileNotFoundError(f"Input not found: {input_path}")


def unique_md_path(output_dir, stem):
    """outputs/<stem>.md, or <stem>_1.md, <stem>_2.md ... if it already exists."""
    candidate = os.path.join(output_dir, f"{stem}.md")
    index = 1
    while os.path.exists(candidate):
        candidate = os.path.join(output_dir, f"{stem}_{index}.md")
        index += 1
    return candidate


def format_seconds(ms):
    """Milliseconds -> compact seconds string for the #t= media fragment."""
    seconds = (ms or 0) / 1000.0
    # ``g`` drops trailing zeros: 1500 -> "1.5", 12000 -> "12", 0 -> "0".
    return f"{seconds:g}"


def md_link_path(audio_path, md_path):
    """Audio path relative to the .md file, lightly escaped for Markdown links."""
    rel = os.path.relpath(os.path.abspath(audio_path), os.path.dirname(os.path.abspath(md_path)))
    rel = rel.replace(os.sep, "/")
    # Only escape the characters that would actually break a Markdown ``(...)``
    # link; keep Chinese / unicode readable.
    return rel.replace("%", "%25").replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def render_markdown(sentence_info, audio_path, md_path, full_text=""):
    """Build the Markdown body from a FunASR ``sentence_info`` list."""
    link = md_link_path(audio_path, md_path)
    lines = []
    for sent in sentence_info or []:
        # vad_segment mode -> "sentence"; punc_segment mode -> "text".
        text = (sent.get("sentence") or sent.get("text") or "").strip()
        if not text:
            continue
        spk = sent.get("spk", 0)
        t = format_seconds(sent.get("start", 0))
        lines.append(f"[Speaker {spk}] [▶️]({link}#t={t}): {text}")

    if not lines:
        # No per-sentence diarization came back; fall back to the whole text.
        text = (full_text or "").strip()
        if text:
            lines.append(f"[Speaker 0] [▶️]({link}#t=0): {text}")
    return "\n\n".join(lines) + "\n"


def main(argv=None):
    args = parse_args(argv)

    audio_files = collect_inputs(args.input)
    if not audio_files:
        logger.error("No audio files found under: %s", args.input)
        return 1

    os.makedirs(args.output, exist_ok=True)

    device = args.device or detect_device()
    dtype = args.dtype or ("bf16" if device.startswith("cuda") else "fp32")
    logger.info("Device=%s dtype=%s | model=%s vad=%s spk=%s",
                device, dtype, args.model, args.vad_model, args.spk_model)

    # Imported here so ``--help`` works without the heavy dependency installed.
    from funasr import AutoModel

    model = AutoModel(
        model=args.model,
        vad_model=args.vad_model,
        vad_kwargs={"max_single_segment_time": 30000},
        spk_model=args.spk_model,
        hub=args.hub,
        device=device,
        dtype=dtype,
    )

    gen_kwargs = dict(
        batch_size_s=args.batch_size_s,
        merge_vad=True,
        merge_length_s=15,
    )
    if args.language:
        gen_kwargs["language"] = args.language
    if args.preset_spk_num is not None:
        gen_kwargs["preset_spk_num"] = args.preset_spk_num

    failures = 0
    for audio_path in audio_files:
        stem = os.path.splitext(os.path.basename(audio_path))[0]
        md_path = unique_md_path(args.output, stem)
        logger.info("Transcribing %s -> %s", audio_path, md_path)
        try:
            res = model.generate(input=audio_path, cache={}, **gen_kwargs)
            result = res[0] if res else {}
            body = render_markdown(
                result.get("sentence_info"),
                audio_path,
                md_path,
                full_text=result.get("text", ""),
            )
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(body)
        except Exception as exc:  # keep going on the rest of a folder
            failures += 1
            logger.error("Failed on %s: %s", audio_path, exc)

    if failures:
        logger.warning("Done with %d failure(s).", failures)
        return 1
    logger.info("Done. Wrote %d transcript(s) to %s", len(audio_files), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
