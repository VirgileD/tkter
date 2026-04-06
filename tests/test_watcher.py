"""Tests for meeting_transcriber.watcher (no actual filesystem watching or sleeping)."""
import threading
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from meeting_transcriber.watcher import MP3Handler, _wait_for_settle


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BASE_CONFIG = {
    "settle_seconds": 4,
    "poll_interval": 5,
    "model": "base",
    "device": "cpu",
    "compute_type": "int8",
    "batch_size": 1,
    "output_formats": ["txt", "srt", "json"],
    "language": None,
    "hf_token": "hf_test",
    "similarity_threshold": 0.85,
}


def _make_event(src_path, is_directory=False):
    event = MagicMock()
    event.src_path = src_path
    event.is_directory = is_directory
    return event


# ---------------------------------------------------------------------------
# _wait_for_settle()
# ---------------------------------------------------------------------------

class TestWaitForSettle:
    """Patches os.path.getsize and time.sleep so tests run instantly."""

    def test_stable_from_start(self):
        """If file size never changes, settle after settle_seconds / poll_every polls."""
        sizes = [1000] * 10  # always the same size
        size_iter = iter(sizes)

        with patch("meeting_transcriber.watcher.os.path.getsize", side_effect=lambda _: next(size_iter)):
            with patch("meeting_transcriber.watcher.time.sleep"):
                # settle_seconds=4, poll_every=2.0 → needs 2 stable polls to exit
                _wait_for_settle("/fake/meeting.mp3", settle_seconds=4, poll_every=2.0)
        # If we reach here without StopIteration the function exited correctly

    def test_resets_counter_on_size_change(self):
        """Growing file should reset the counter; exits only after it stabilises."""
        # First 3 polls: sizes change; next 3 polls: stable → exits after 6 total calls
        sizes = [100, 200, 300, 300, 300, 300, 300]
        size_iter = iter(sizes)
        call_count = [0]

        def fake_getsize(_):
            call_count[0] += 1
            return next(size_iter)

        with patch("meeting_transcriber.watcher.os.path.getsize", side_effect=fake_getsize):
            with patch("meeting_transcriber.watcher.time.sleep"):
                _wait_for_settle("/fake/meeting.mp3", settle_seconds=4, poll_every=2.0)

        # Must have polled at least 5 times (3 changing + 2 stable)
        assert call_count[0] >= 5

    def test_oserror_treated_as_size_minus_one(self):
        """OSError (e.g. file briefly missing) should not crash; treated as size -1."""
        call_count = [0]

        def fake_getsize(_):
            call_count[0] += 1
            if call_count[0] <= 2:
                raise OSError("file not found")
            return 500  # stable from here

        with patch("meeting_transcriber.watcher.os.path.getsize", side_effect=fake_getsize):
            with patch("meeting_transcriber.watcher.time.sleep"):
                _wait_for_settle("/fake/meeting.mp3", settle_seconds=4, poll_every=2.0)


# ---------------------------------------------------------------------------
# MP3Handler.on_created()
# ---------------------------------------------------------------------------

class TestMP3HandlerOnCreated:
    """Tests that on_created applies the correct guards before spawning a thread."""

    def _handler(self):
        return MP3Handler(BASE_CONFIG)

    def test_ignores_directory_event(self):
        handler = self._handler()
        event = _make_event("/mnt/c/Meetings/subdir", is_directory=True)

        with patch.object(handler, "_settle_and_process") as mock_proc:
            with patch("meeting_transcriber.watcher.threading.Thread") as mock_thread:
                handler.on_created(event)

        mock_thread.assert_not_called()

    def test_ignores_non_mp3_file(self):
        handler = self._handler()
        for filename in ("notes.txt", "audio.wav", "data.json", "recording.MP4"):
            event = _make_event(f"/mnt/c/Meetings/{filename}")
            with patch("meeting_transcriber.watcher.threading.Thread") as mock_thread:
                handler.on_created(event)
            mock_thread.assert_not_called(), f"Should have ignored {filename}"

    def test_ignores_already_processed_with_json_sidecar(self, tmp_path):
        mp3 = tmp_path / "meeting.mp3"
        mp3.touch()
        sidecar = tmp_path / "meeting.json"
        sidecar.touch()  # simulate already-processed file

        handler = self._handler()
        event = _make_event(str(mp3))

        with patch("meeting_transcriber.watcher.threading.Thread") as mock_thread:
            handler.on_created(event)

        mock_thread.assert_not_called()

    def test_accepts_mp3_file(self, tmp_path):
        mp3 = tmp_path / "meeting.mp3"
        mp3.touch()
        # No .json sidecar → should trigger processing

        handler = self._handler()
        event = _make_event(str(mp3))

        threads_started = []

        def fake_thread(**kwargs):
            t = MagicMock()
            threads_started.append(t)
            return t

        with patch("meeting_transcriber.watcher.threading.Thread", side_effect=fake_thread):
            handler.on_created(event)

        assert len(threads_started) == 1
        threads_started[0].start.assert_called_once()

    def test_ignores_in_progress_duplicate(self, tmp_path):
        mp3 = tmp_path / "meeting.mp3"
        mp3.touch()

        handler = self._handler()
        # Pre-populate _in_progress so the guard fires
        handler._in_progress.add(str(mp3))
        event = _make_event(str(mp3))

        with patch("meeting_transcriber.watcher.threading.Thread") as mock_thread:
            handler.on_created(event)

        mock_thread.assert_not_called()

    def test_mp3_case_insensitive(self, tmp_path):
        """Files ending in .MP3 (uppercase) must also be accepted."""
        mp3 = tmp_path / "meeting.MP3"
        mp3.touch()

        handler = self._handler()
        event = _make_event(str(mp3))
        threads_started = []

        def fake_thread(**kwargs):
            t = MagicMock()
            threads_started.append(t)
            return t

        with patch("meeting_transcriber.watcher.threading.Thread", side_effect=fake_thread):
            handler.on_created(event)

        assert len(threads_started) == 1
