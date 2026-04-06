"""Tests for meeting_transcriber.output"""
import json
from pathlib import Path

import pytest

from meeting_transcriber.output import (
    _seconds_to_srt_timestamp,
    _write_json,
    _write_srt,
    _write_txt,
    write_outputs,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

SEGMENTS = [
    {"start": 0.0, "end": 3.5, "speaker_label": "Alice", "text": "Hello everyone."},
    {"start": 3.5, "end": 7.2, "speaker_label": "Bob", "text": "Good morning."},
    {"start": 7.2, "end": 9.0, "speaker_label": "Alice", "text": "Let's get started."},
]

SEGMENTS_WITH_EMBEDDING = [
    {**s, "embedding": [0.1, 0.2]} for s in SEGMENTS
]

SEGMENTS_WITH_EMPTY = [
    {"start": 0.0, "end": 1.0, "speaker_label": "Alice", "text": "  "},
    {"start": 1.0, "end": 3.0, "speaker_label": "Bob", "text": "Hello."},
]

BASE_CONFIG = {"output_formats": ["txt", "srt", "json"]}


# ---------------------------------------------------------------------------
# _seconds_to_srt_timestamp()
# ---------------------------------------------------------------------------

class TestSecondsToSrtTimestamp:
    def test_zero(self):
        assert _seconds_to_srt_timestamp(0.0) == "00:00:00,000"

    def test_basic(self):
        # 1 hour + 1 minute + 1 second + 500 ms
        assert _seconds_to_srt_timestamp(3661.5) == "01:01:01,500"

    def test_minutes_and_seconds_only(self):
        assert _seconds_to_srt_timestamp(90.25) == "00:01:30,250"

    def test_negative_clamped_to_zero(self):
        assert _seconds_to_srt_timestamp(-5.0) == "00:00:00,000"

    def test_rounding_guard(self):
        # A value whose fractional part rounds to exactly 1000 ms must be clamped to 999
        # e.g. 0.9999 → round(999.9) = 1000 → must become 999
        result = _seconds_to_srt_timestamp(0.9999)
        assert not result.endswith(",1000")
        # Format is HH:MM:SS,mmm — extract ms part after the comma
        ms = int(result.split(",")[1])
        assert ms <= 999

    def test_59_seconds_999ms(self):
        assert _seconds_to_srt_timestamp(59.999) == "00:00:59,999"


# ---------------------------------------------------------------------------
# _write_txt()
# ---------------------------------------------------------------------------

class TestWriteTxt:
    def test_content_format(self, tmp_path):
        path = tmp_path / "meeting.txt"
        _write_txt(path, SEGMENTS)
        lines = path.read_text(encoding="utf-8").splitlines()

        assert lines[0] == "[Alice] Hello everyone."
        assert lines[1] == "[Bob] Good morning."
        assert lines[2] == "[Alice] Let's get started."

    def test_skips_empty_text(self, tmp_path):
        path = tmp_path / "meeting.txt"
        _write_txt(path, SEGMENTS_WITH_EMPTY)
        lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l]

        assert len(lines) == 1
        assert lines[0] == "[Bob] Hello."

    def test_file_ends_with_newline(self, tmp_path):
        path = tmp_path / "meeting.txt"
        _write_txt(path, SEGMENTS)
        assert path.read_text(encoding="utf-8").endswith("\n")


# ---------------------------------------------------------------------------
# _write_srt()
# ---------------------------------------------------------------------------

class TestWriteSrt:
    def _parse_srt(self, text):
        """Parse SRT into list of (index, start_ts, end_ts, body) tuples."""
        blocks = [b.strip() for b in text.strip().split("\n\n") if b.strip()]
        result = []
        for block in blocks:
            lines = block.splitlines()
            index = int(lines[0])
            times = lines[1]
            body = "\n".join(lines[2:])
            result.append((index, times, body))
        return result

    def test_srt_index_sequential(self, tmp_path):
        path = tmp_path / "meeting.srt"
        _write_srt(path, SEGMENTS)
        blocks = self._parse_srt(path.read_text(encoding="utf-8"))
        indices = [b[0] for b in blocks]
        assert indices == list(range(1, len(SEGMENTS) + 1))

    def test_srt_timestamp_arrow_format(self, tmp_path):
        path = tmp_path / "meeting.srt"
        _write_srt(path, SEGMENTS)
        blocks = self._parse_srt(path.read_text(encoding="utf-8"))
        for _, times, _ in blocks:
            assert " --> " in times

    def test_srt_speaker_in_body(self, tmp_path):
        path = tmp_path / "meeting.srt"
        _write_srt(path, SEGMENTS)
        blocks = self._parse_srt(path.read_text(encoding="utf-8"))
        assert blocks[0][2] == "[Alice] Hello everyone."
        assert blocks[1][2] == "[Bob] Good morning."

    def test_srt_skips_empty_text(self, tmp_path):
        path = tmp_path / "meeting.srt"
        _write_srt(path, SEGMENTS_WITH_EMPTY)
        blocks = self._parse_srt(path.read_text(encoding="utf-8"))
        assert len(blocks) == 1
        assert "[Bob]" in blocks[0][2]


# ---------------------------------------------------------------------------
# _write_json()
# ---------------------------------------------------------------------------

class TestWriteJson:
    def test_json_keys(self, tmp_path):
        path = tmp_path / "meeting.json"
        _write_json(path, SEGMENTS)
        data = json.loads(path.read_text(encoding="utf-8"))

        assert len(data) == 3
        for record in data:
            assert set(record.keys()) == {"start", "end", "speaker", "text"}

    def test_json_no_embeddings(self, tmp_path):
        path = tmp_path / "meeting.json"
        _write_json(path, SEGMENTS_WITH_EMBEDDING)
        data = json.loads(path.read_text(encoding="utf-8"))

        for record in data:
            assert "embedding" not in record

    def test_json_values(self, tmp_path):
        path = tmp_path / "meeting.json"
        _write_json(path, SEGMENTS)
        data = json.loads(path.read_text(encoding="utf-8"))

        assert data[0]["speaker"] == "Alice"
        assert data[0]["text"] == "Hello everyone."
        assert data[0]["start"] == pytest.approx(0.0)
        assert data[0]["end"] == pytest.approx(3.5)

    def test_json_uses_speaker_label_key(self, tmp_path):
        """The input uses 'speaker_label'; output must map it to 'speaker'."""
        path = tmp_path / "meeting.json"
        _write_json(path, SEGMENTS)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data[1]["speaker"] == "Bob"


# ---------------------------------------------------------------------------
# write_outputs()
# ---------------------------------------------------------------------------

class TestWriteOutputs:
    def test_all_three_formats(self, tmp_path):
        mp3 = tmp_path / "meeting.mp3"
        mp3.touch()
        written = write_outputs(mp3, SEGMENTS, BASE_CONFIG)

        extensions = {p.suffix for p in written}
        assert extensions == {".txt", ".srt", ".json"}
        assert len(written) == 3

    def test_txt_only(self, tmp_path):
        mp3 = tmp_path / "meeting.mp3"
        mp3.touch()
        written = write_outputs(mp3, SEGMENTS, {"output_formats": ["txt"]})

        assert len(written) == 1
        assert written[0].suffix == ".txt"

    def test_output_path_next_to_mp3(self, tmp_path):
        sub = tmp_path / "recordings"
        sub.mkdir()
        mp3 = sub / "standup.mp3"
        mp3.touch()

        written = write_outputs(mp3, SEGMENTS, {"output_formats": ["json"]})

        assert written[0].parent == sub
        assert written[0].stem == "standup"

    def test_files_actually_created(self, tmp_path):
        mp3 = tmp_path / "meeting.mp3"
        mp3.touch()
        written = write_outputs(mp3, SEGMENTS, BASE_CONFIG)

        for p in written:
            assert p.exists(), f"Expected {p} to exist"
