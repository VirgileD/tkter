"""
identify.py — Match speaker embeddings to known profiles, prompting for unknowns.

Entrypoint:
  identify_speakers(segments, config) -> list[dict]
    Replaces "speaker_label" (e.g. "SPEAKER_00") with a real name in every segment.
    Returns the updated segment list and persists any new/updated profiles to disk.

Matching logic:
  - For each unique speaker label in segments, compute cosine similarity against
    all stored profiles.
  - If the best match exceeds config["similarity_threshold"] (default 0.85),
    auto-assign that name.
  - Otherwise, print a sample quote from the speaker and prompt the user to type
    a name. If the user enters an existing name, the profile embedding is updated
    (running average). If a new name, a new profile file is created.

Main entrypoint for manual re-identification:
  main() — CLI entry point; takes a .json transcript file path as argv[1],
           re-runs identification on it, and rewrites the file.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def identify_speakers(segments: list[dict], config: dict[str, Any]) -> list[dict]:
    """
    Resolve speaker labels to real names for all segments.

    Args:
        segments: Segment list from diarize.diarize(), each with "speaker_label" and "embedding".
        config:   Loaded config dict.

    Returns:
        Same segment list with "speaker_label" replaced by the real person's name,
        and "embedding" key removed (no longer needed after identification).
    """
    from meeting_transcriber import config as cfg, profiles

    p_dir = cfg.profiles_dir()
    known = profiles.load_all(p_dir)
    threshold: float = config.get("similarity_threshold", 0.85)

    # Build a dict: label → mean embedding across all segments for that label
    label_embeddings: dict[str, list[np.ndarray]] = {}
    for seg in segments:
        label = seg["speaker_label"]
        emb = seg.get("embedding")
        if emb is not None:
            label_embeddings.setdefault(label, []).append(
                np.array(emb, dtype=np.float32)
            )

    label_mean: dict[str, np.ndarray] = {
        label: np.mean(np.stack(embs), axis=0)
        for label, embs in label_embeddings.items()
    }

    # Resolve each unique label to a real name
    label_to_name: dict[str, str] = {}
    updated_profiles: dict[str, dict] = {}  # name → profile dict (may be new or updated)

    for label, mean_emb in label_mean.items():
        # Find best-matching known profile
        best_name: str | None = None
        best_score: float = -1.0
        best_profile: dict | None = None

        for profile in known:
            score = _cosine_similarity(mean_emb, profile["embedding"])
            if score > best_score:
                best_score = score
                best_name = profile["name"]
                best_profile = profile

        if best_score >= threshold and best_name is not None and best_profile is not None:
            # Auto-assign
            label_to_name[label] = best_name
            updated = profiles.update_embedding(best_profile, mean_emb)
            updated_profiles[best_name] = updated
            _print_auto_match(label, best_name, best_score)
        else:
            # Need manual input — find a sample quote
            sample_quote = _find_sample_quote(segments, label)
            name = _prompt_for_name(label, sample_quote)

            label_to_name[label] = name

            # Check if this name matches an existing profile
            existing = next((p for p in known if p["name"].lower() == name.lower()), None)
            if existing is not None:
                updated = profiles.update_embedding(existing, mean_emb)
                updated_profiles[name] = updated
            else:
                # Brand-new profile
                updated_profiles[name] = {
                    "name": name,
                    "embedding": mean_emb,
                    "sample_count": 1,
                }

    # Persist updated / new profiles
    for profile in updated_profiles.values():
        profiles.save(profile, p_dir)

    # Rewrite segments: replace speaker_label, drop embedding
    result = []
    for seg in segments:
        resolved_name = label_to_name.get(seg["speaker_label"], seg["speaker_label"])
        clean_seg = {k: v for k, v in seg.items() if k != "embedding"}
        clean_seg["speaker_label"] = resolved_name
        result.append(clean_seg)

    return result


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity between two 1-D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _find_sample_quote(segments: list[dict], label: str) -> str:
    """Return the first non-empty text segment for the given speaker label."""
    for seg in segments:
        if seg.get("speaker_label") == label and seg.get("text", "").strip():
            return seg["text"].strip()
    return "(no sample available)"


def _print_auto_match(label: str, name: str, score: float) -> None:
    """Print a rich-formatted auto-match notice."""
    try:
        from rich import print as rprint
        rprint(
            f"  [green]Auto-matched[/green] {label} → [bold]{name}[/bold] "
            f"(similarity: {score:.2f})"
        )
    except ImportError:
        print(f"  Auto-matched {label} -> {name} (similarity: {score:.2f})")


def _prompt_for_name(speaker_label: str, sample_quote: str) -> str:
    """
    Interactive CLI prompt to get a real name for an unknown speaker.
    Uses rich.prompt.Prompt for a nice UX.
    """
    try:
        from rich import print as rprint
        from rich.prompt import Prompt

        rprint(f"\n[bold yellow]Unknown speaker:[/bold yellow] {speaker_label}")
        rprint(f'  Sample quote: [italic]"{sample_quote}"[/italic]')
        name = Prompt.ask("  Enter speaker name").strip()
    except ImportError:
        print(f"\nUnknown speaker: {speaker_label}")
        print(f'  Sample quote: "{sample_quote}"')
        name = input("  Enter speaker name: ").strip()

    while not name:
        print("  Name cannot be empty. Please try again.")
        try:
            from rich.prompt import Prompt
            name = Prompt.ask("  Enter speaker name").strip()
        except ImportError:
            name = input("  Enter speaker name: ").strip()

    return name


def main() -> None:
    """CLI entry point: re-identify speakers on an existing .json transcript."""
    from meeting_transcriber import config as cfg

    if len(sys.argv) != 2:
        print("Usage: meeting-identify /path/to/meeting.json", file=sys.stderr)
        sys.exit(1)

    json_path = Path(sys.argv[1])
    if not json_path.exists():
        print(f"ERROR: File not found: {json_path}", file=sys.stderr)
        sys.exit(1)

    try:
        loaded_config = cfg.load()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    with json_path.open("r", encoding="utf-8") as f:
        segments = json.load(f)

    # The JSON must have been produced with embeddings included (re-id use-case)
    # Convert embedding lists back to np.ndarray
    for seg in segments:
        if "embedding" in seg and seg["embedding"] is not None:
            seg["embedding"] = np.array(seg["embedding"], dtype=np.float32)

    updated_segments = identify_speakers(segments, loaded_config)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(updated_segments, f, indent=2)
        f.write("\n")

    try:
        from rich import print as rprint
        rprint(f"\n[bold green]Done.[/bold green] Transcript updated: {json_path}")
    except ImportError:
        print(f"\nDone. Transcript updated: {json_path}")


if __name__ == "__main__":
    main()
