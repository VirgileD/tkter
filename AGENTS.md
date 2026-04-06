# AGENTS.md

## Project Overview

- **Type**: WSL2 background daemon + Python CLI tool
- **Stack**: Python 3.10+, WhisperX, pyannote-audio, watchdog
- **Purpose**: Auto-transcribe MP3 meeting recordings from a Windows folder (`/mnt/c/...`) with speaker diarization; identify speakers by name; start at WSL2 launch

## Critical WSL2 Gotcha

`inotify` **silently fails** on `/mnt/c/` (DrvFs filesystem). Never use `watchdog`'s default `Observer` or any inotify-based watching for the Windows mount. Always use `watchdog.observers.polling.PollingObserver`. This is the single most important constraint in this codebase.

## Hardware

CPU-only (no NVIDIA GPU). WhisperX must always run with `device="cpu"` and `compute_type="int8"`. Default Whisper model is `base`; user can change to `small` in config for better accuracy at the cost of speed.

## Architecture

```
[Windows folder /mnt/c/.../recordings]
         │
   PollingObserver (watchdog, ~5s poll)
         │
   File settle check (wait for stable size, ~10s debounce)
         │
   ┌─────┴──────────────────────────────┐
   │ 1. ffmpeg: mp3 → wav (16kHz mono)  │
   │ 2. WhisperX: transcribe (CPU/int8) │
   │ 3. pyannote: diarize → embeddings  │
   │ 4. Match embeddings → speaker names│
   │ 5. Output: .txt + .srt + .json     │
   └─────┬──────────────────────────────┘
         │
   [Transcript files saved next to MP3]
```

## Project Layout

```
tkter/
├── AGENTS.md
├── pyproject.toml                  # deps and package metadata
├── setup.sh                        # one-shot installer
├── meeting_transcriber/
│   ├── __init__.py
│   ├── config.py                   # load/save ~/.meeting-transcriber/config.json
│   ├── watcher.py                  # PollingObserver + file settle detection
│   ├── transcribe.py               # WhisperX pipeline (CPU/int8)
│   ├── diarize.py                  # pyannote pipeline + embedding extraction
│   ├── identify.py                 # cosine similarity match + CLI name prompt
│   ├── profiles.py                 # load/save speaker JSON profiles
│   └── output.py                   # write .txt, .srt, .json transcripts
└── bin/
    ├── start-watcher.sh            # PID-guarded daemon launcher
    └── identify-speakers.sh        # manual re-identification helper
```

## Runtime Data (created by setup.sh or first run)

```
~/.meeting-transcriber/
├── config.json         # watch_path, model, poll_interval, hf_token, output_formats
├── watcher.pid         # PID guard (prevents duplicate daemon instances)
├── watcher.log         # daemon log (rotated at 10MB)
└── profiles/
    └── <name>.json     # one file per speaker: {"name": "...", "embedding": [...]}
```

## Setup

```bash
# Full one-shot install (run once)
bash setup.sh

# What setup.sh does:
# 1. apt install ffmpeg python3.10 python3-pip python3-venv
# 2. Creates venv at ~/.meeting-transcriber/venv
# 3. pip install (CPU torch + whisperx + pyannote + watchdog + rich)
# 4. Prompts for watch path → saves to config.json
# 5. Prompts for Hugging Face token → saves to config.json
# 6. Appends auto-start snippet to ~/.bashrc

# Get a free Hugging Face token at https://huggingface.co/settings/tokens
# Accept model agreement at https://huggingface.co/pyannote/speaker-diarization-community-1
```

## Common Commands

```bash
# Start watcher manually (also runs at WSL launch automatically after setup)
bash bin/start-watcher.sh

# Stop the watcher daemon
kill $(cat ~/.meeting-transcriber/watcher.pid)

# View live logs
tail -f ~/.meeting-transcriber/watcher.log

# Re-identify speakers on a past transcript (if auto-match was wrong)
bash bin/identify-speakers.sh /mnt/c/path/to/meeting.mp3.json

# Run transcription manually on a single file (bypasses watcher)
source ~/.meeting-transcriber/venv/bin/activate
python -m meeting_transcriber.transcribe /mnt/c/path/to/meeting.mp3
```

## Speaker Identification Workflow

1. **First recording**: After transcription, diarization produces `SPEAKER_00`, `SPEAKER_01`, etc. The process pauses, prints a sample quote per speaker, then prompts for real names. Profiles are saved to `~/.meeting-transcriber/profiles/`.
2. **Subsequent recordings**: New embeddings are compared via cosine similarity against stored profiles. Threshold is `0.85` (configurable in `config.json`). Matches above threshold are auto-assigned; unknowns trigger manual prompt.
3. **Profile reinforcement**: Each new confirmed match updates the profile's stored embedding as a running average, improving accuracy over time.

## Dependencies

All installed by `setup.sh` into `~/.meeting-transcriber/venv`:

| Package | Purpose |
|---|---|
| `whisperx` | ASR transcription + forced alignment + diarization pipeline |
| `torch` (CPU build) | WhisperX backend; install via CPU wheel URL to avoid multi-GB CUDA download |
| `pyannote.audio` | Speaker diarization and embedding extraction |
| `watchdog` | Filesystem watching; **must use `PollingObserver`** for `/mnt/c/` |
| `numpy` | Embedding math |
| `scikit-learn` | Cosine similarity for speaker matching |
| `rich` | Pretty CLI output and interactive prompts |
| `ffmpeg` (system) | MP3 → WAV conversion; installed via `apt`, not pip |

## Key Implementation Notes

- **File settle debounce** (`watcher.py`): When a new `.mp3` is detected, poll its size every 2s; only process when size has been stable for 10 consecutive seconds. Prevents reading files mid-write from Windows.
- **CPU torch install**: Must explicitly use `pip install torch --index-url https://download.pytorch.org/whl/cpu` — default pip installs a CUDA build that is multiple GB and unused.
- **WhisperX CPU flags**: Always pass `device="cpu"`, `compute_type="int8"`, `batch_size=1` to `whisperx.load_model()`.
- **ffmpeg requirement**: Must be on PATH before venv activation. WhisperX and pyannote both invoke ffmpeg internally. `setup.sh` installs via `apt`.
- **Output files**: Written next to the source MP3. `meeting.mp3` → `meeting.txt`, `meeting.srt`, `meeting.json`. JSON contains full diarized segment list with speaker names, timestamps, and text.
- **Auto-start snippet** (appended to `~/.bashrc` by `setup.sh`):
  ```bash
  # meeting-transcriber auto-start
  if [ -f "$HOME/.meeting-transcriber/venv/bin/activate" ]; then
    bash "$HOME/Projects/tkter/bin/start-watcher.sh" &>/dev/null &
  fi
  ```

## Implementation Status

**Scaffold complete. No logic implemented yet.** All `.py` files exist with module docstrings and `TODO` markers. `setup.sh` and `bin/` scripts are fully written.

### Implement in this order (each depends on the previous):
1. `meeting_transcriber/config.py` — load/save config; no external deps, start here
2. `meeting_transcriber/transcribe.py` — WhisperX pipeline
3. `meeting_transcriber/profiles.py` — speaker embedding storage
4. `meeting_transcriber/diarize.py` — pyannote + embedding extraction
5. `meeting_transcriber/identify.py` — cosine similarity + CLI prompt
6. `meeting_transcriber/output.py` — write .txt/.srt/.json
7. `meeting_transcriber/watcher.py` — PollingObserver + settle debounce; ties everything together
