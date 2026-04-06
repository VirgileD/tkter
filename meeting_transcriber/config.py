"""
config.py — Load and save configuration from ~/.meeting-transcriber/config.json.

Config keys:
  watch_path          str   Path to the folder to watch (e.g. /mnt/c/Users/Name/Meetings)
  hf_token            str   Hugging Face token for pyannote model download
  model               str   Whisper model size: "base" (default) or "small", "medium", etc.
  compute_type        str   "int8" for CPU (required for CPU-only hosts)
  device              str   "cpu" (required; no GPU support)
  batch_size          int   1 (required for CPU; more causes OOM)
  poll_interval       int   Seconds between PollingObserver polls (default: 5)
  settle_seconds      int   Seconds of stable file size before processing (default: 10)
  similarity_threshold float Cosine similarity threshold for auto-matching speakers (default: 0.85)
  output_formats      list  List of output formats: any of ["txt", "srt", "json"]
  language            str|null  Force a language code (e.g. "fr"), or null for auto-detect
"""

import json
import os
from pathlib import Path
from typing import Any

CONFIG_DIR = Path.home() / ".meeting-transcriber"
CONFIG_FILE = CONFIG_DIR / "config.json"

DEFAULTS: dict[str, Any] = {
    "watch_path": "",
    "hf_token": "",
    "model": "base",
    "compute_type": "int8",
    "device": "cpu",
    "batch_size": 1,
    "poll_interval": 5,
    "settle_seconds": 10,
    "similarity_threshold": 0.85,
    "output_formats": ["txt", "srt", "json"],
    "language": None,
}


def load() -> dict[str, Any]:
    """Load config from disk, falling back to defaults for missing keys."""
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Config file not found at {CONFIG_FILE}. "
            "Please run 'bash setup.sh' to set up the tool."
        )

    with CONFIG_FILE.open("r", encoding="utf-8") as f:
        on_disk = json.load(f)

    # Merge: on-disk values override defaults; new keys in DEFAULTS are preserved
    merged: dict[str, Any] = {**DEFAULTS, **on_disk}

    if not merged.get("watch_path"):
        raise ValueError(
            f"'watch_path' is not set in {CONFIG_FILE}. "
            "Re-run 'bash setup.sh' or edit the config file directly."
        )
    if not merged.get("hf_token"):
        raise ValueError(
            f"'hf_token' is not set in {CONFIG_FILE}. "
            "Get a free token at https://huggingface.co/settings/tokens and re-run setup.sh."
        )

    return merged


def save(config: dict[str, Any]) -> None:
    """Write config dict to disk (pretty-printed JSON)."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with CONFIG_FILE.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")


def profiles_dir() -> Path:
    """Return the path to the speaker profiles directory, creating it if needed."""
    p = CONFIG_DIR / "profiles"
    p.mkdir(parents=True, exist_ok=True)
    return p
