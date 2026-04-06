"""
profiles.py — Persist and retrieve speaker voice profiles.

A profile is a JSON file at:
  ~/.meeting-transcriber/profiles/<name>.json

Schema:
  {
    "name": "Alice",
    "embedding": [0.123, -0.456, ...],   # float list, length depends on pyannote model
    "sample_count": 3                     # number of recordings used to build this embedding
  }

The stored embedding is a running mean: each new confirmed match updates it as:
  new_embedding = (old_embedding * sample_count + new_embedding) / (sample_count + 1)
"""

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_all(profiles_dir: Path) -> list[dict[str, Any]]:
    """
    Load all speaker profiles from disk.

    Returns:
        List of profile dicts, each with keys: "name", "embedding" (np.ndarray), "sample_count".
    """
    profiles = []
    for json_file in sorted(profiles_dir.glob("*.json")):
        with json_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        # Convert embedding list → np.ndarray for downstream math
        data["embedding"] = np.array(data["embedding"], dtype=np.float32)
        profiles.append(data)
    return profiles


def save(profile: dict[str, Any], profiles_dir: Path) -> None:
    """
    Save a single speaker profile to disk.

    Args:
        profile:      Dict with keys "name", "embedding" (np.ndarray), "sample_count".
        profiles_dir: Directory where .json files are stored.
    """
    profiles_dir.mkdir(parents=True, exist_ok=True)

    # Sanitise name: lowercase, spaces → underscores, remove non-alphanumeric except _
    safe_name = profile["name"].lower().replace(" ", "_")
    safe_name = "".join(c for c in safe_name if c.isalnum() or c == "_")
    out_path = profiles_dir / f"{safe_name}.json"

    serialisable = {
        "name": profile["name"],
        "embedding": profile["embedding"].tolist()
        if isinstance(profile["embedding"], np.ndarray)
        else list(profile["embedding"]),
        "sample_count": profile["sample_count"],
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(serialisable, f, indent=2)
        f.write("\n")


def update_embedding(profile: dict[str, Any], new_embedding: np.ndarray) -> dict[str, Any]:
    """
    Return a new profile dict with the embedding updated as a running mean.

    Args:
        profile:       Existing profile dict.
        new_embedding: New embedding vector from a fresh recording.

    Returns:
        Updated profile dict (does not write to disk — caller must call save()).
    """
    n = profile["sample_count"]
    old_emb = profile["embedding"]
    updated = (old_emb * n + new_embedding) / (n + 1)
    return {**profile, "embedding": updated, "sample_count": n + 1}
