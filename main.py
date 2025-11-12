#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple, Dict
import torchaudio
import torch
from torch import Tensor
from tqdm import tqdm

# ----------------------------------------------------------------------
# Configuration constants
# ----------------------------------------------------------------------
# Audio extensions we accept *as‑is* (they may still be re‑encoded to wav)
AUDIO_EXTS = {
    ".wav", ".mp3", ".m4a", ".flac", ".ogg",
}
# Video extensions – the script will extract audio from these files.
VIDEO_EXTS = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".wmv", ".flv",
}
SUPPORTED_EXTS = AUDIO_EXTS | VIDEO_EXTS

MODEL_ID = "mlx-community/parakeet-tdt-0.6b-v3"


# ----------------------------------------------------------------------
# 1️⃣ Helper to run a command (raises on error)
# ----------------------------------------------------------------------
def _run_cmd(cmd: List[str], capture_stdout: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture_stdout else None,
        stderr=subprocess.PIPE,
    )

# ----------------------------------------------------------------------
# 2️⃣ Convert any media file to a clean mono‑16kHz wav (ffmpeg)
# ----------------------------------------------------------------------
def _to_waveform(src: Path, tmp_dir: Path) -> Tuple[Path, Tensor, int]:
    if src.suffix.lower() == ".wav":
        return src

    out = tmp_dir / f"{src.stem}_converted.wav"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-i", str(src),
        "-vn",               # drop video streams (harmless for pure audio)
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(out),
    ]
    _run_cmd(cmd, capture_stdout=False)

    # Fix issue where pyannote takes forever
    # https://github.com/pyannote/pyannote-audio/issues/1702
    waveform, sample_rate = torchaudio.load(out)
    return out, waveform, sample_rate

# ----------------------------------------------------------------------
# 3️⃣ Run the diarisation pipeline (pyannote.audio) → list of segments
# ----------------------------------------------------------------------
def _diarise(waveform, sample_rate) -> List[Dict]:
    """
    Returns a list of dicts:
        {"start": float, "end": float, "speaker": str}
    """
    from pyannote.audio import Pipeline

    # Load the pretrained pipeline (requires HF_TOKEN env var)
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=os.getenv("HF_TOKEN"),
    )
    # Speed things up on Apple Silicon
    pipeline.to(torch.device("mps"))
    diarisation = pipeline({"waveform": waveform, "sample_rate": sample_rate})

    segments = []
    for turn, speaker in diarisation.speaker_diarization:
        segments.append(
            {"start": round(turn.start, 3), "end": round(turn.end, 3), "speaker": speaker}
        )

    # Sort by start time (just to be safe)
    return sorted(segments, key=lambda s: s["start"])

# ----------------------------------------------------------------------
# 4️⃣ Get a **timestamped** transcript.
# We use parakeet‑mlx because it already ships with the model you mentioned.
# It can output JSON that contains word‑level timestamps:
#   parakeet-mlx audio.wav --model … --output-format json
# ----------------------------------------------------------------------
def _transcribe_timestamped(out_dir: Path, wav: Path) -> List[Dict]:
    """
    Returns a list of word‑level items:
        {"word": str, "start": float, "end": float}
    The JSON format from parakeet‑mlx looks like:
    {
      "segments": [
          {"text": "...", "words": [{"word":"Hello","start":0.23,"end":0.48}, ...]},
          ...
      ]
    }
    """
    cmd = [
        "parakeet-mlx",
        str(wav),
        "--model", "mlx-community/parakeet-tdt-0.6b-v3",
        "--output-dir", out_dir,
        "--output-format", "json",
    ]

    result = _run_cmd(cmd)               # captures stdout
    expected_file_path = Path(f"{out_dir}/{wav.stem}.json")

    with expected_file_path.open('r') as f:
        try:
            data = json.load(f)
        except Exception as e:
            print(f"Failed to parse json from {expected_file_path}.\nFrom stdout:\n{result.stdout}\nFrom stderr:\n{result.stderr}")
            raise e

    words = []
    for sentence in data.get("sentences", []):
        for t in sentence.get("tokens", []):
            words.append(
                {"word": t["text"], "start": float(t["start"]), "end": float(t["end"])}
            )
    return words

# ----------------------------------------------------------------------
# 5️⃣ Align diarisation segments with word timestamps → speaker‑annotated text
# ----------------------------------------------------------------------
def _align(words: List[Dict], diarisation: List[Dict]) -> str:
    """
    Build a string like:
        [Speaker 1] Hello how are you ?
        [Speaker 2] I am fine, thanks .
    The alignment rule is simple:
        - Find the diarisation segment that contains each word (by start time).
        - When the speaker changes we insert a new label line.
    """
    if not words or not diarisation:
        return ""

    # Helper: which speaker owns a given timestamp?
    def _speaker_at(ts: float) -> str:
        for seg in diarisation:
            if seg["start"] <= ts < seg["end"]:
                return seg["speaker"]
        # fallback – use last known speaker
        return diarisation[-1]["speaker"]

    out_lines = []
    current_speaker = None
    current_words: List[str] = []

    for w in words:
        spk = _speaker_at(w["start"])
        if spk != current_speaker:
            # flush previous utterance
            if current_speaker is not None:
                line = f"[{current_speaker}] " + "".join(current_words)
                out_lines.append(line.strip())
            # start a new block
            current_speaker = spk
            current_words = [w["word"]]
        else:
            current_words.append(w["word"])

    # flush the final block
    if current_speaker is not None and current_words:
        line = f"[{current_speaker}] " + " ".join(current_words)
        out_lines.append(line.strip())

    return "\n".join(out_lines)


# ----------------------------------------------------------------------
# 6️⃣ Public function – one‑liner for a media file
# ----------------------------------------------------------------------
def transcribe_with_speakers(
    src_path: Path,
    output_dir: Path,
    model_id: str = "mlx-community/parakeet-tdt-0.6b-v3",
) -> Tuple[Path, Path]:
    """
    Returns two paths:
        (parakeet‑only transcript, speaker‑annotated transcript)

    The files are written into ``output_dir`` with the same stem as ``src_path``.
    """

    # ----- 1️⃣ Prepare a clean wav -------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wav_path, waveform, sample_rate = _to_waveform(src_path, tmp)

        print(f"Started diarizing {src_path}")
        diarisation = _diarise(waveform, sample_rate)
        print(f"Finished diarizing {src_path}")

        print(f"Started transcribing {src_path}")
        words = _transcribe_timestamped(output_dir, wav_path)
        print(f"Finished transcribing {src_path}")

        print(f"Started aligning words to diarisation {src_path}")
        speaker_text = _align(words, diarisation)
        print(f"Finished aligning words to diarisation {src_path}")

    # ----- Write files ------------------------------------------------------------
    stem = src_path.stem
    parakeet_txt = output_dir / f"{stem}.parakeet.txt"
    speaker_txt = output_dir / f"{stem}.speaker_annotated.txt"

    # plain parakeet transcript (no timestamps) – we can also reuse the JSON if you like.
    # Here we simply join the words without speaker info:
    plain_transcript = " ".join([w["word"] for w in words])
    parakeet_txt.write_text(plain_transcript, encoding="utf-8")
    speaker_txt.write_text(speaker_text, encoding="utf-8")

    return parakeet_txt, speaker_txt


def process_directory(input_dir: Path, output_dir: Path) -> None:
    """
    Scan ``input_dir`` for supported audio/video files and generate two
    transcription files per source in ``output_dir``.
    """
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    # Gather matching files (non‑recursive – change to rglob for recursion)
    media_files = sorted(
        [p for p in input_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS]
    )
    if not media_files:
        raise FileNotFoundError(f"No supported audio/video files found in {input_dir}")

    for src_path in tqdm(media_files, desc="Transcribing", unit="file"):
        transcribe_with_speakers(src_path, out_dir)

# ----------------------------------------------------------------------
# 7️⃣ Demo / CLI (optional)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Transcribe an audio/video file and add speaker labels."
    )
    parser.add_argument("-i", "--input", type=Path, help="Audio or video file")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="Directory to store the two txt files (default: same folder as input)")
    args = parser.parse_args()

    out_dir = args.output_dir or args.input.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    process_directory(args.input, out_dir)
