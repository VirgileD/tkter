"""
transcribe.py — WhisperX transcription pipeline (CPU/int8).

Entrypoint:
  transcribe(mp3_path, config) -> dict
    Returns the raw WhisperX result dict with aligned segments, ready for diarization.

CPU-specific requirements (must not deviate):
  - device="cpu"
  - compute_type="int8"
  - batch_size=1
  - model size should default to "base"; "small" is acceptable but slow

Pipeline steps inside this module:
  1. Convert mp3 → wav (16kHz mono) using ffmpeg subprocess call
  2. Load WhisperX model (cached after first use; slow on first call)
  3. Transcribe audio
  4. Load alignment model for the detected/forced language
  5. Align output to get word-level timestamps
  6. Return aligned result

The wav temp file must be cleaned up after use (use tempfile.NamedTemporaryFile).
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Any


def transcribe(mp3_path: str | Path, config: dict[str, Any]) -> dict:
    """
    Transcribe an MP3 file and return aligned WhisperX segments.

    Args:
        mp3_path: Path to the source MP3 file.
        config:   Loaded config dict (from config.load()).

    Returns:
        WhisperX result dict with keys: "segments", "language".
        Each segment has word-level timestamps and text.
    """
    import whisperx  # imported here to keep startup fast when module is imported elsewhere

    mp3_path = Path(mp3_path)

    # Use a temp file that is automatically deleted when closed
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)

    try:
        # Step 1: convert mp3 → 16kHz mono wav
        _convert_to_wav(mp3_path, tmp_wav)

        # Step 2: load model (cached on disk after first download)
        model = whisperx.load_model(
            config["model"],
            device="cpu",
            compute_type="int8",
        )

        # Step 3: transcribe
        audio = whisperx.load_audio(str(tmp_wav))
        result = model.transcribe(
            audio,
            batch_size=config.get("batch_size", 1),
            language=config.get("language"),  # None = auto-detect
        )

        # Step 4 & 5: load alignment model and align to get word-level timestamps
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device="cpu",
        )
        result = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            device="cpu",
            return_char_alignments=False,
        )

        return result

    finally:
        # Step 6: always clean up the temp wav
        if tmp_wav.exists():
            tmp_wav.unlink()


def _convert_to_wav(mp3_path: Path, wav_path: Path) -> None:
    """Call ffmpeg to convert mp3 to 16kHz mono wav. Raises on failure."""
    cmd = [
        "ffmpeg",
        "-i", str(mp3_path),
        "-ar", "16000",
        "-ac", "1",
        "-f", "wav",
        str(wav_path),
        "-y",
        "-loglevel", "error",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed converting {mp3_path}:\n{result.stderr}"
        )
