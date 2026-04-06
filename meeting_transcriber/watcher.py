"""
watcher.py — Directory watcher daemon using PollingObserver.

CRITICAL: Do NOT use watchdog's default Observer (inotify-based).
inotify silently fails on /mnt/c/ (WSL2 DrvFs filesystem).
Always use: from watchdog.observers.polling import PollingObserver

Entrypoint:
  main() — starts the daemon loop; called by `bin/start-watcher.sh` and
            by the `meeting-transcriber` console script installed by pyproject.toml.

File settle debounce:
  When a new .mp3 is detected, don't process it immediately. Windows may still
  be writing the file. Instead, poll the file size every 2 seconds and only
  proceed once the size has been unchanged for config["settle_seconds"] (default 10).

Processing pipeline per file:
  1. transcribe.transcribe(mp3_path, config)        → whisperx_result
  2. diarize.diarize(wav_path, whisperx_result, config) → segments with embeddings
  3. identify.identify_speakers(segments, config)   → segments with real names
  4. output.write_outputs(mp3_path, segments, config) → transcript files
  5. Log result and continue watching

Daemon behaviour:
  - Writes its PID to ~/.meeting-transcriber/watcher.pid on startup
  - Removes PID file on clean shutdown (SIGINT / SIGTERM)
  - Logs to ~/.meeting-transcriber/watcher.log with rotation (10 MB max, 3 backups)
  - Skips files that already have a corresponding .json transcript (already processed)
"""

import logging
import logging.handlers
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers.polling import PollingObserver  # MUST use PollingObserver for /mnt/c/

logger = logging.getLogger(__name__)


def main() -> None:
    """Start the watcher daemon. This is the main entry point."""
    from meeting_transcriber import config as cfg

    # Step 1: load config
    try:
        loaded_config = cfg.load()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    # Step 2: set up rotating file logging
    log_path = cfg.CONFIG_DIR / "watcher.log"
    _setup_logging(log_path)
    logger.info("meeting-transcriber starting up")

    # Step 3: write PID file and register cleanup on signal
    pid_path = cfg.CONFIG_DIR / "watcher.pid"
    pid_path.write_text(str(os.getpid()) + "\n", encoding="utf-8")

    def _shutdown(signum: int, frame: Any) -> None:
        logger.info("Received signal %d — shutting down", signum)
        if pid_path.exists():
            pid_path.unlink()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # Step 4 & 5: create and start PollingObserver
    watch_path = loaded_config["watch_path"]
    Path(watch_path).mkdir(parents=True, exist_ok=True)

    handler = MP3Handler(loaded_config)
    observer = PollingObserver(timeout=loaded_config.get("poll_interval", 5))
    observer.schedule(handler, watch_path, recursive=False)
    observer.start()
    logger.info("Watching %s (poll every %ds)", watch_path, loaded_config.get("poll_interval", 5))

    # Step 6: main loop — keep alive until signal received
    try:
        while True:
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        observer.stop()
        observer.join()
        if pid_path.exists():
            pid_path.unlink()
        logger.info("meeting-transcriber stopped")


class MP3Handler(FileSystemEventHandler):
    """Handles file system events; filters for .mp3 files and processes them."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._in_progress: set[str] = set()  # paths currently being processed
        self._lock = threading.Lock()

    def on_created(self, event: FileSystemEvent) -> None:
        # Ignore directories
        if event.is_directory:
            return

        src_path: str = event.src_path

        # Ignore non-.mp3 files (case-insensitive)
        if not src_path.lower().endswith(".mp3"):
            return

        # Ignore if already processed (a .json sidecar exists)
        json_sidecar = Path(src_path).with_suffix(".json")
        if json_sidecar.exists():
            logger.info("Skipping already-processed file: %s", src_path)
            return

        # Ignore if already being processed
        with self._lock:
            if src_path in self._in_progress:
                return
            self._in_progress.add(src_path)

        # Launch settle-and-process in a background thread so the observer loop is
        # not blocked.
        t = threading.Thread(
            target=self._settle_and_process,
            args=(src_path,),
            daemon=True,
        )
        t.start()

    def _settle_and_process(self, mp3_path: str) -> None:
        """Wait for file to finish writing, then run the full pipeline."""
        from meeting_transcriber import diarize, identify, output, transcribe

        try:
            settle = self.config.get("settle_seconds", 10)
            logger.info("Waiting for file to settle: %s", mp3_path)
            _wait_for_settle(mp3_path, settle)
            logger.info("Processing: %s", mp3_path)

            # Run the full pipeline
            whisperx_result = transcribe.transcribe(mp3_path, self.config)
            logger.info("Transcription complete for %s", mp3_path)

            # diarize needs a wav; transcribe already cleaned it up, so we need
            # to re-convert here for diarize. We create a temp wav for diarize.
            import subprocess
            import tempfile as _tempfile

            with _tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_wav = Path(tmp.name)
            try:
                cmd = [
                    "ffmpeg", "-i", mp3_path,
                    "-ar", "16000", "-ac", "1", "-f", "wav",
                    str(tmp_wav), "-y", "-loglevel", "error",
                ]
                subprocess.run(cmd, check=True, capture_output=True)
                segments = diarize.diarize(str(tmp_wav), whisperx_result, self.config)
            finally:
                if tmp_wav.exists():
                    tmp_wav.unlink()

            logger.info("Diarization complete for %s", mp3_path)

            named_segments = identify.identify_speakers(segments, self.config)
            logger.info("Speaker identification complete for %s", mp3_path)

            written = output.write_outputs(mp3_path, named_segments, self.config)
            logger.info(
                "Output files written for %s: %s",
                mp3_path,
                ", ".join(str(p) for p in written),
            )

        except Exception:
            logger.exception("Error processing %s", mp3_path)
        finally:
            with self._lock:
                self._in_progress.discard(mp3_path)


def _wait_for_settle(path: str, settle_seconds: int, poll_every: float = 2.0) -> None:
    """
    Block until the file at `path` has had a stable (unchanged) size for
    `settle_seconds` seconds, checking every `poll_every` seconds.
    """
    stable_for: float = 0.0
    last_size: int = -1
    while stable_for < settle_seconds:
        try:
            size = os.path.getsize(path)
        except OSError:
            size = -1
        if size == last_size:
            stable_for += poll_every
        else:
            stable_for = 0.0
            last_size = size
        time.sleep(poll_every)


def _setup_logging(log_path: Path) -> None:
    """Configure root logger with a rotating file handler."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=3,
        encoding="utf-8",
    )
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)

    # Also echo to stderr so errors are visible in the terminal during manual runs
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)


if __name__ == "__main__":
    main()
