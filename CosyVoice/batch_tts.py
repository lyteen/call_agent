# Copyright (c) 2024 Alibaba Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Batch TTS for .txt / .md files using CosyVoice.

Reads a single text file or a folder of text files and synthesizes one .wav per
input file. The output file is named after the source file; on collision a
``_1``, ``_2`` ... suffix is appended.

Default model is ``Fun-CosyVoice3-0.5B-2512_RL``. Input text is expected to be
Chinese/English mixed (handled natively by CosyVoice). By default a built-in
multilingual female reference voice is used. Pass ``--zero-shot`` to instead
clone a voice from an audio file found in a fixed folder (``--voice-dir``).

Examples
--------
    # one file -> outputs/<name>.wav with the default female voice
    python batch_tts.py docs/script.md

    # a whole folder -> outputs/*.wav
    python batch_tts.py texts/

    # custom output folder
    python batch_tts.py texts/ wav_out/

    # zero-shot voice cloning, picking a reference from ./voices
    python batch_tts.py texts/ --zero-shot --voice my_speaker
"""
import argparse
import os
import re
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/third_party/Matcha-TTS'.format(ROOT_DIR))

import torch
import torchaudio

from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.file_utils import logging

# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #
# Local checkout location (see README download step) and the modelscope/hf repo
# id used as a fallback when the model has not been downloaded yet.
DEFAULT_MODEL_LOCAL = 'pretrained_models/Fun-CosyVoice3-0.5B-2512_RL'
DEFAULT_MODEL_REPO = 'FunAudioLLM/Fun-CosyVoice3-0.5B-2512_RL'

# Built-in default voice: the bundled female prompt shipped in ./asset.
# This is a multilingual (Chinese/English capable) female reference.
DEFAULT_PROMPT_WAV = os.path.join(ROOT_DIR, 'asset', 'zero_shot_prompt.wav')
DEFAULT_PROMPT_TEXT = '希望你以后能够做的比我还好呦。'

# Folder scanned for reference audio when --zero-shot is enabled.
DEFAULT_VOICE_DIR = 'voices'

TEXT_EXTS = ('.txt', '.md')
AUDIO_EXTS = ('.wav', '.mp3', '.flac', '.m4a', '.ogg')

# CosyVoice3 expects a system-prompt prefix terminated by <|endofprompt|> in the
# prompt/instruct text.
CV3_SYSTEM_PROMPT = 'You are a helpful assistant.'
ENDOFPROMPT = '<|endofprompt|>'


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def strip_markdown(text):
    """Best-effort conversion of markdown to plain readable text."""
    # fenced code blocks
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    text = re.sub(r'~~~.*?~~~', '', text, flags=re.DOTALL)
    # inline code
    text = re.sub(r'`([^`]*)`', r'\1', text)
    # images ![alt](url) -> drop
    text = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', text)
    # links [text](url) -> text
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)
    # headings / blockquotes / list markers at line start
    text = re.sub(r'^[ \t]*#{1,6}[ \t]*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[ \t]*>[ \t]?', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[ \t]*[-*+][ \t]+', '', text, flags=re.MULTILINE)
    # emphasis markers
    text = re.sub(r'[*_]{1,3}([^*_]+)[*_]{1,3}', r'\1', text)
    # remaining html tags (keep CosyVoice control tags like <|...|> intact)
    text = re.sub(r'<(?!\|)[^>]+>', '', text)
    # horizontal rules / table pipes
    text = re.sub(r'^[ \t]*([-=*]{3,})[ \t]*$', '', text, flags=re.MULTILINE)
    return text


def read_text(path, keep_markdown):
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read()
    if path.lower().endswith('.md') and not keep_markdown:
        raw = strip_markdown(raw)
    # collapse runs of blank lines/whitespace; CosyVoice does its own sentence
    # splitting, so we just want a clean single string.
    lines = [ln.strip() for ln in raw.splitlines()]
    text = ' '.join(ln for ln in lines if ln)
    return text.strip()


def ensure_cv3_prompt(text):
    """Make sure CosyVoice3 prompt/instruct text carries the system prefix."""
    if ENDOFPROMPT in text:
        return text
    return '{}{}{}'.format(CV3_SYSTEM_PROMPT, ENDOFPROMPT, text)


# --------------------------------------------------------------------------- #
# Filesystem helpers
# --------------------------------------------------------------------------- #
def collect_inputs(input_path, recursive):
    if os.path.isfile(input_path):
        if not input_path.lower().endswith(TEXT_EXTS):
            raise ValueError('input file must be one of {}'.format(TEXT_EXTS))
        return [input_path]
    if os.path.isdir(input_path):
        files = []
        if recursive:
            for base, _, names in os.walk(input_path):
                for n in sorted(names):
                    if n.lower().endswith(TEXT_EXTS):
                        files.append(os.path.join(base, n))
        else:
            for n in sorted(os.listdir(input_path)):
                p = os.path.join(input_path, n)
                if os.path.isfile(p) and n.lower().endswith(TEXT_EXTS):
                    files.append(p)
        if not files:
            raise ValueError('no .txt/.md files found under {}'.format(input_path))
        return files
    raise ValueError('input path does not exist: {}'.format(input_path))


def unique_output_path(out_dir, stem):
    """Return out_dir/stem.wav, appending _1, _2 ... if it already exists."""
    candidate = os.path.join(out_dir, '{}.wav'.format(stem))
    if not os.path.exists(candidate):
        return candidate
    i = 1
    while True:
        candidate = os.path.join(out_dir, '{}_{}.wav'.format(stem, i))
        if not os.path.exists(candidate):
            return candidate
        i += 1


def resolve_reference_voice(voice_dir, voice_name):
    """Pick a reference audio (and optional prompt text) from a fixed folder.

    A prompt transcription may be provided in a sidecar file sharing the audio's
    basename (``<name>.txt``). Without it the script falls back to cross-lingual
    cloning (no prompt text needed).
    """
    if not os.path.isdir(voice_dir):
        raise ValueError(
            'zero-shot enabled but voice dir not found: {} '
            '(create it and drop a reference .wav inside)'.format(voice_dir))
    audios = sorted(
        os.path.join(voice_dir, n) for n in os.listdir(voice_dir)
        if n.lower().endswith(AUDIO_EXTS))
    if not audios:
        raise ValueError('no reference audio ({}) found in {}'.format(AUDIO_EXTS, voice_dir))
    if voice_name:
        match = [a for a in audios if os.path.splitext(os.path.basename(a))[0] == voice_name]
        if not match:
            raise ValueError('voice "{}" not found in {}. available: {}'.format(
                voice_name, voice_dir,
                [os.path.splitext(os.path.basename(a))[0] for a in audios]))
        prompt_wav = match[0]
    else:
        prompt_wav = audios[0]
    # look for a sidecar transcription
    sidecar = os.path.splitext(prompt_wav)[0] + '.txt'
    prompt_text = ''
    if os.path.exists(sidecar):
        with open(sidecar, 'r', encoding='utf-8') as f:
            prompt_text = f.read().strip()
    return prompt_wav, prompt_text


# --------------------------------------------------------------------------- #
# Synthesis
# --------------------------------------------------------------------------- #
def synthesize(cosyvoice, text, prompt_wav, prompt_text, instruct_text,
               speed, stream, gap_sec, text_frontend):
    """Run inference and return a single [1, T] waveform tensor for the file."""
    is_cv3 = type(cosyvoice).__name__ == 'CosyVoice3'

    if instruct_text:
        instruct = ensure_cv3_prompt(instruct_text) if is_cv3 else instruct_text
        gen = cosyvoice.inference_instruct2(
            text, instruct, prompt_wav, stream=stream, speed=speed,
            text_frontend=text_frontend)
    elif prompt_text:
        ptext = ensure_cv3_prompt(prompt_text) if is_cv3 else prompt_text
        gen = cosyvoice.inference_zero_shot(
            text, ptext, prompt_wav, stream=stream, speed=speed,
            text_frontend=text_frontend)
    else:
        # no transcription for the reference -> cross-lingual cloning
        gen = cosyvoice.inference_cross_lingual(
            text, prompt_wav, stream=stream, speed=speed,
            text_frontend=text_frontend)

    chunks = []
    gap = None
    if gap_sec > 0:
        gap = torch.zeros(1, int(gap_sec * cosyvoice.sample_rate))
    for out in gen:
        if chunks and gap is not None:
            chunks.append(gap)
        chunks.append(out['tts_speech'])
    if not chunks:
        return None
    return torch.concat(chunks, dim=1)


def main():
    parser = argparse.ArgumentParser(
        description='Batch TTS for .txt/.md files with CosyVoice.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('input', help='.txt/.md file or a folder of them')
    parser.add_argument('output', nargs='?', default='outputs',
                        help='output folder (or a .wav path for a single input)')
    parser.add_argument('--model-dir', default=DEFAULT_MODEL_LOCAL,
                        help='local model path or modelscope/hf repo id')
    parser.add_argument('--zero-shot', action='store_true',
                        help='clone a voice from a reference audio in --voice-dir '
                             'instead of using the default built-in voice')
    parser.add_argument('--voice-dir', default=DEFAULT_VOICE_DIR,
                        help='folder scanned for reference audio when --zero-shot')
    parser.add_argument('--voice', default='',
                        help='reference voice name (audio basename) to use; '
                             'default: first one found')
    parser.add_argument('--prompt-wav', default='',
                        help='explicit reference audio path (overrides --voice/default)')
    parser.add_argument('--prompt-text', default='',
                        help='transcription of the reference audio')
    parser.add_argument('--instruct', default='',
                        help='natural-language instruction, e.g. "用四川话说" '
                             '(uses instruct inference)')
    parser.add_argument('--speed', type=float, default=1.0, help='speech speed')
    parser.add_argument('--gap', type=float, default=0.2,
                        help='silence (seconds) inserted between sentences')
    parser.add_argument('--stream', action='store_true', help='stream inference')
    parser.add_argument('--fp16', action='store_true', help='use fp16 (cuda only)')
    parser.add_argument('--recursive', action='store_true',
                        help='recurse into subfolders when input is a directory')
    parser.add_argument('--keep-markdown', action='store_true',
                        help='do not strip markdown syntax from .md files')
    parser.add_argument('--no-text-frontend', action='store_true',
                        help='disable text normalization (e.g. when text already '
                             'contains <|...|> control tags)')
    parser.add_argument('--seed', type=int, default=None,
                        help='random seed for reproducible synthesis')
    args = parser.parse_args()

    # ---- resolve inputs / output target ---------------------------------- #
    inputs = collect_inputs(args.input, args.recursive)

    single_file_out = None
    if args.output.lower().endswith('.wav'):
        if len(inputs) > 1:
            parser.error('a .wav output path is only valid for a single input file')
        single_file_out = args.output
        out_dir = os.path.dirname(os.path.abspath(single_file_out))
    else:
        out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)

    # ---- resolve voice --------------------------------------------------- #
    prompt_text = args.prompt_text
    if args.prompt_wav:
        prompt_wav = args.prompt_wav
    elif args.zero_shot:
        prompt_wav, found_text = resolve_reference_voice(args.voice_dir, args.voice)
        if not prompt_text:
            prompt_text = found_text
        logging.info('zero-shot reference voice: {}'.format(prompt_wav))
    else:
        prompt_wav = DEFAULT_PROMPT_WAV
        if not prompt_text:
            prompt_text = DEFAULT_PROMPT_TEXT
        logging.info('using default built-in female voice: {}'.format(prompt_wav))
    if not os.path.exists(prompt_wav):
        parser.error('reference audio not found: {}'.format(prompt_wav))

    # ---- load model ------------------------------------------------------ #
    model_dir = args.model_dir
    if model_dir == DEFAULT_MODEL_LOCAL and not os.path.exists(model_dir):
        logging.info('{} not found locally, will download {}'.format(
            model_dir, DEFAULT_MODEL_REPO))
        model_dir = DEFAULT_MODEL_REPO
    logging.info('loading model: {}'.format(model_dir))
    cosyvoice = AutoModel(model_dir=model_dir, fp16=args.fp16)

    if args.seed is not None:
        from cosyvoice.utils.common import set_all_random_seed
        set_all_random_seed(args.seed)

    text_frontend = not args.no_text_frontend

    # ---- run ------------------------------------------------------------- #
    n_ok = 0
    for path in inputs:
        text = read_text(path, args.keep_markdown)
        if not text:
            logging.warning('skip empty file: {}'.format(path))
            continue
        logging.info('synthesizing: {} ({} chars)'.format(path, len(text)))
        wav = synthesize(cosyvoice, text, prompt_wav, prompt_text, args.instruct,
                         args.speed, args.stream, args.gap, text_frontend)
        if wav is None:
            logging.warning('no audio produced for {}'.format(path))
            continue

        if single_file_out is not None:
            out_path = single_file_out
            if os.path.exists(out_path):
                out_path = unique_output_path(
                    out_dir, os.path.splitext(os.path.basename(single_file_out))[0])
        else:
            stem = os.path.splitext(os.path.basename(path))[0]
            out_path = unique_output_path(out_dir, stem)

        torchaudio.save(out_path, wav, cosyvoice.sample_rate)
        logging.info('saved: {} ({:.1f}s)'.format(
            out_path, wav.shape[1] / cosyvoice.sample_rate))
        n_ok += 1

    logging.info('done: {}/{} files synthesized into {}'.format(
        n_ok, len(inputs), out_dir))


if __name__ == '__main__':
    main()
