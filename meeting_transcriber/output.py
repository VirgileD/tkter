"""
output.py — Write transcript files (.txt, .srt, .json) next to the source MP3.

Entrypoint:
  write_outputs(mp3_path, segments, config) -> list[Path]
    Writes all configured output formats and returns the list of created file paths.

Output file locations:
  /path/to/meeting.mp3  →  /path/to/meeting.txt
                            /path/to/meeting.srt
                            /path/to/meeting.json

File formats:
  .txt  Plain text, one line per segment: "[Speaker Name] text"
  .srt  Standard SubRip subtitle format with speaker names prepended to each cue
  .json Full data: list of segments each with start, end, speaker, text
        NOTE: embeddings are NOT written to the json output (only used at identify time)
"""

import json
from pathlib import Path
from typing import Any


def write_outputs(
    mp3_path: str | Path,
    segments: list[dict],
    config: dict[str, Any],
) -> list[Path]:
    """
    Write transcript files for all formats listed in config["output_formats"].

    Args:
        mp3_path: Path to the original MP3 file (used to derive output paths).
        segments: Identified segment list (speaker_label is already a real name).
        config:   Loaded config dict.

    Returns:
        List of Path objects for every file written.
    """
    base = Path(mp3_path).with_suffix("")  # /path/to/meeting (no extension)
    written: list[Path] = []
    formats: list[str] = config.get("output_formats", ["txt", "srt", "json"])

    for fmt in formats:
        if fmt == "txt":
            out = base.with_suffix(".txt")
            _write_txt(out, segments)
            written.append(out)
        elif fmt == "srt":
            out = base.with_suffix(".srt")
            _write_srt(out, segments)
            written.append(out)
        elif fmt == "json":
            out = base.with_suffix(".json")
            _write_json(out, segments)
            written.append(out)

    return written


def _write_txt(path: Path, segments: list[dict]) -> None:
    """Write plain-text transcript: one line per segment as '[Speaker] text'."""
    lines = []
    for seg in segments:
        speaker = seg.get("speaker_label", "Unknown")
        text = seg.get("text", "").strip()
        if text:
            lines.append(f"[{speaker}] {text}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_srt(path: Path, segments: list[dict]) -> None:
    """
    Write SRT subtitle file.

    SRT format:
      <index>
      HH:MM:SS,mmm --> HH:MM:SS,mmm
      [Speaker] text

    Use _seconds_to_srt_timestamp() for time formatting.
    """
    lines = []
    index = 1
    for seg in segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
        start_ts = _seconds_to_srt_timestamp(seg.get("start", 0.0))
        end_ts = _seconds_to_srt_timestamp(seg.get("end", 0.0))
        speaker = seg.get("speaker_label", "Unknown")
        lines.append(str(index))
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(f"[{speaker}] {text}")
        lines.append("")  # blank line between cues
        index += 1

    path.write_text("\n".join(lines), encoding="utf-8")


def _write_json(path: Path, segments: list[dict]) -> None:
    """
    Write JSON transcript.

    Each segment: {"start": float, "end": float, "speaker": str, "text": str}
    Do NOT include embeddings.
    """
    output = []
    for seg in segments:
        output.append({
            "start": seg.get("start", 0.0),
            "end": seg.get("end", 0.0),
            "speaker": seg.get("speaker_label", "Unknown"),
            "text": seg.get("text", "").strip(),
        })

    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _seconds_to_srt_timestamp(seconds: float) -> str:
    """Convert a float number of seconds to SRT timestamp format HH:MM:SS,mmm."""
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    # Guard against rounding pushing millis to 1000
    if millis >= 1000:
        millis = 999
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
