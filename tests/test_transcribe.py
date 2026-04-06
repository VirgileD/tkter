"""Tests for meeting_transcriber.transcribe (subprocess layer only; no ML models)."""
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from meeting_transcriber.transcribe import _convert_to_wav


# ---------------------------------------------------------------------------
# _convert_to_wav()
# ---------------------------------------------------------------------------

class TestConvertToWav:
    """Tests for the ffmpeg wrapper. subprocess.run is mocked throughout."""

    def _run_ok(self, *args, **kwargs):
        """Simulates a successful subprocess.run result."""
        m = MagicMock()
        m.returncode = 0
        m.stderr = ""
        return m

    def _run_fail(self, *args, **kwargs):
        """Simulates a failed subprocess.run result."""
        m = MagicMock()
        m.returncode = 1
        m.stderr = "No such file or directory"
        return m

    def test_calls_ffmpeg(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_ok) as mock_run:
            _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))
        assert mock_run.called
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == "ffmpeg"

    def test_input_path_after_dash_i(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_ok) as mock_run:
            _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))
        cmd = mock_run.call_args[0][0]
        i_index = cmd.index("-i")
        assert cmd[i_index + 1] == "/input/meeting.mp3"

    def test_sample_rate_16000(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_ok) as mock_run:
            _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))
        cmd = mock_run.call_args[0][0]
        ar_index = cmd.index("-ar")
        assert cmd[ar_index + 1] == "16000"

    def test_mono_channel(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_ok) as mock_run:
            _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))
        cmd = mock_run.call_args[0][0]
        ac_index = cmd.index("-ac")
        assert cmd[ac_index + 1] == "1"

    def test_output_format_wav(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_ok) as mock_run:
            _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))
        cmd = mock_run.call_args[0][0]
        f_index = cmd.index("-f")
        assert cmd[f_index + 1] == "wav"

    def test_loglevel_error(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_ok) as mock_run:
            _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))
        cmd = mock_run.call_args[0][0]
        ll_index = cmd.index("-loglevel")
        assert cmd[ll_index + 1] == "error"

    def test_overwrite_flag_present(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_ok) as mock_run:
            _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))
        cmd = mock_run.call_args[0][0]
        assert "-y" in cmd

    def test_output_path_in_args(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_ok) as mock_run:
            _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))
        cmd = mock_run.call_args[0][0]
        assert "/tmp/out.wav" in cmd

    def test_success_does_not_raise(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_ok):
            # should complete without exception
            _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))

    def test_failure_raises_runtime_error(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_fail):
            with pytest.raises(RuntimeError, match="ffmpeg failed"):
                _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))

    def test_failure_message_contains_stderr(self):
        with patch("meeting_transcriber.transcribe.subprocess.run", side_effect=self._run_fail):
            with pytest.raises(RuntimeError, match="No such file or directory"):
                _convert_to_wav(Path("/input/meeting.mp3"), Path("/tmp/out.wav"))
