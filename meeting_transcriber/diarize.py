"""
diarize.py — Speaker diarization and embedding extraction via pyannote-audio.

Entrypoint:
  diarize(wav_path, config) -> list[dict]
    Returns a list of speaker-annotated segments, each with a speaker embedding.

What this module does:
  1. Run pyannote speaker-diarization-community-1 pipeline on a wav file
  2. For each identified speaker label (SPEAKER_00, SPEAKER_01, ...),
     extract a mean speaker embedding using the pyannote Inference API
  3. Merge diarization output with WhisperX segments (assign speaker label per segment)
  4. Return enriched segment list

The pyannote pipeline requires a Hugging Face token (stored in config["hf_token"]).
The model will be downloaded on first use (~300 MB) and cached in ~/.cache/huggingface/.
"""

from pathlib import Path
from typing import Any

import numpy as np


def diarize(wav_path: str | Path, whisperx_result: dict, config: dict[str, Any]) -> list[dict]:
    """
    Run diarization and merge results with WhisperX transcript segments.

    Args:
        wav_path:        Path to the 16kHz mono wav file.
        whisperx_result: The aligned result dict from transcribe.transcribe().
        config:          Loaded config dict.

    Returns:
        List of segment dicts, each with keys:
          "start", "end", "text", "speaker_label", "embedding" (np.ndarray)
    """
    from pyannote.audio import Pipeline  # imported lazily to keep startup fast

    hf_token = config["hf_token"]
    wav_path = Path(wav_path)

    # Step 1: load and run the diarization pipeline
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        use_auth_token=hf_token,
    )
    diarization = pipeline(str(wav_path))

    # Step 2: extract per-speaker mean embeddings
    embeddings = _get_speaker_embeddings(wav_path, diarization, hf_token)

    # Step 3 & 4: assign speaker labels + embeddings to each WhisperX segment
    segments = whisperx_result.get("segments", [])
    enriched = _assign_speakers_to_segments(segments, diarization, embeddings)

    return enriched


def _get_speaker_embeddings(
    wav_path: Path, diarization: Any, hf_token: str
) -> dict[str, np.ndarray]:
    """
    Extract a mean embedding vector per speaker label.

    Returns:
        Dict mapping speaker label (e.g. "SPEAKER_00") → mean embedding np.ndarray.
    """
    from pyannote.audio import Inference
    from pyannote.core import Segment

    embedding_model = Inference(
        "pyannote/embedding",
        window="whole",
        use_auth_token=hf_token,
    )

    # Collect all turns per speaker
    speaker_turns: dict[str, list[np.ndarray]] = {}
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        emb = embedding_model({"uri": str(wav_path), "audio": str(wav_path)}, excerpt=turn)
        speaker_turns.setdefault(speaker, []).append(np.array(emb))

    # Average the embeddings for each speaker
    return {
        speaker: np.mean(np.stack(embs), axis=0)
        for speaker, embs in speaker_turns.items()
    }


def _assign_speakers_to_segments(
    segments: list[dict],
    diarization: Any,
    embeddings: dict[str, np.ndarray],
) -> list[dict]:
    """
    For each WhisperX segment, find the best-matching diarization speaker by
    maximum time overlap and attach the speaker label and embedding.
    """
    enriched = []
    for seg in segments:
        seg_start: float = seg.get("start", 0.0)
        seg_end: float = seg.get("end", seg_start)
        seg_duration = seg_end - seg_start

        # Find the diarization turn with the most overlap
        best_speaker: str = "SPEAKER_00"
        best_overlap: float = -1.0

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            overlap = min(turn.end, seg_end) - max(turn.start, seg_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker

        enriched.append({
            "start": seg_start,
            "end": seg_end,
            "text": seg.get("text", "").strip(),
            "speaker_label": best_speaker,
            "embedding": embeddings.get(best_speaker, np.zeros(512, dtype=np.float32)),
        })

    return enriched
