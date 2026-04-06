# meeting-transcriber

A WSL2 background daemon that automatically transcribes MP3 meeting recordings
placed in a Windows folder. It produces `.txt`, `.srt`, and `.json` transcripts
with speaker names next to each source file — fully hands-free after setup.

**Key features**

- Watches a Windows folder (`/mnt/c/...`) using `PollingObserver` (required for
  WSL2 DrvFs — inotify silently breaks there)
- CPU-only: no GPU needed; uses WhisperX with `int8` quantisation
- Speaker diarization via pyannote-audio; speakers are identified by name on
  first hearing and auto-recognised in subsequent recordings
- Outputs `.txt`, `.srt`, and `.json` next to the original MP3
- Auto-starts when a WSL2 terminal opens (one-line `.bashrc` hook)

---

## Requirements

| Requirement | Notes |
|---|---|
| WSL2 (Ubuntu 20.04 / 22.04) | Other Debian-based distros should also work |
| Python 3.10+ | Usually pre-installed; the script will install it if not |
| Internet access | Required once for model downloads (~1 GB total) |
| Free Hugging Face account | For the pyannote diarization model |

---

## Quick-start (fresh system)

### 1. Clone the repo

```bash
git clone https://github.com/your-user/tkter.git ~/Projects/tkter
cd ~/Projects/tkter
```

### 2. Accept the pyannote model agreement

The speaker diarization model requires a free Hugging Face account and a
one-time agreement click:

1. Sign up / log in at <https://huggingface.co>
2. Accept the terms at
   <https://huggingface.co/pyannote/speaker-diarization-community-1>
3. Create a read token at <https://huggingface.co/settings/tokens>
   (name it anything, e.g. `meeting-transcriber`)

Keep the token handy — `setup.sh` will ask for it.

### 3. Run the installer

```bash
bash setup.sh
```

The script will:

1. `apt install ffmpeg python3 python3-pip python3-venv`
2. Create a virtual environment at `~/.meeting-transcriber/venv`
3. Install PyTorch (CPU build), WhisperX, pyannote, watchdog, rich, etc.
4. Prompt for the **watch path** — the Windows folder to monitor, e.g.
   `/mnt/c/Users/YourName/Meetings`
5. Prompt for your **Hugging Face token**
6. Write `~/.meeting-transcriber/config.json`
7. Append an auto-start snippet to `~/.bashrc`

Total install time: ~5–15 minutes depending on download speed.

### 4. Start the daemon

```bash
bash bin/start-watcher.sh
```

Or simply open a new WSL2 terminal — the daemon starts automatically from that
point on.

---

## How it works

```
Windows folder /mnt/c/.../Meetings
        │
  PollingObserver (polls every 5 s)
        │  new .mp3 detected
  settle check (wait until file size stable for 10 s)
        │
  ffmpeg  →  16 kHz mono WAV  (temp file, deleted after use)
        │
  WhisperX (CPU/int8)  →  word-level transcript + language detection
        │
  pyannote speaker-diarization  →  SPEAKER_00, SPEAKER_01, …
        │
  cosine-similarity match against ~/.meeting-transcriber/profiles/
        │  first time: prompt for speaker names in the terminal
        │  known speakers: auto-assigned if similarity ≥ 0.85
        │
  Write meeting.txt / meeting.srt / meeting.json  next to the .mp3
```

---

## Configuration

Config is stored at `~/.meeting-transcriber/config.json`. Edit it directly or
re-run `setup.sh`.

| Key | Default | Description |
|---|---|---|
| `watch_path` | _(set by setup)_ | Folder to monitor |
| `hf_token` | _(set by setup)_ | Hugging Face token |
| `model` | `"base"` | Whisper model size (`base`, `small`, `medium`) |
| `poll_interval` | `5` | Seconds between directory polls |
| `settle_seconds` | `10` | Seconds of stable file size before processing |
| `similarity_threshold` | `0.85` | Auto-match confidence threshold (0–1) |
| `output_formats` | `["txt","srt","json"]` | Formats to write |
| `language` | `null` | Force language code (`"en"`, `"fr"`, …) or `null` for auto |

**Tip:** Change `"model"` to `"small"` for noticeably better accuracy at
roughly 2× the processing time.

---

## Common operations

```bash
# Check if the daemon is running
cat ~/.meeting-transcriber/watcher.pid

# View live logs
tail -f ~/.meeting-transcriber/watcher.log

# Stop the daemon
kill $(cat ~/.meeting-transcriber/watcher.pid)

# Re-run speaker identification on a past transcript
# (use this if a speaker was labelled incorrectly)
bash bin/identify-speakers.sh /mnt/c/path/to/meeting.json

# Transcribe a single file manually (bypasses the watcher)
source ~/.meeting-transcriber/venv/bin/activate
python -m meeting_transcriber.transcribe /mnt/c/path/to/meeting.mp3
```

---

## Speaker profiles

Speaker embeddings are saved as JSON files in
`~/.meeting-transcriber/profiles/`. Each file is named after the speaker
(e.g. `alice.json`) and contains a running-average voice embedding that
improves with every recording.

- **First recording:** the daemon pauses after diarization and prints a
  sample quote for each unknown speaker, then prompts you to type a name.
- **Later recordings:** speakers whose embeddings are close enough
  (≥ 0.85 cosine similarity) are assigned automatically with no prompt.
- **Wrong match?** Run `bin/identify-speakers.sh` on the `.json` file to
  re-label it interactively and update the stored profiles.

---

## Output files

For a source file `/mnt/c/Meetings/standup-2026-04-06.mp3` the tool writes:

| File | Content |
|---|---|
| `standup-2026-04-06.txt` | `[Alice] We shipped the feature…` |
| `standup-2026-04-06.srt` | Standard subtitles, importable in video editors |
| `standup-2026-04-06.json` | `[{"start":0.5,"end":4.1,"speaker":"Alice","text":"…"}]` |

---

## Running the tests

The test suite covers `config`, `profiles`, `output`, `identify` (pure
functions), `transcribe` (ffmpeg layer), and `watcher` (event filtering and
settle logic). It requires no ML models and runs in under a second.

### 1. Install dev dependencies

```bash
# Inside the project's virtual environment (created by setup.sh):
source ~/.meeting-transcriber/venv/bin/activate
pip install -e ".[dev]"
```

If you have not run `setup.sh` yet and just want to run tests in a standalone
environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### 2. Run the tests

```bash
# All tests, verbose output:
pytest tests/ -v

# A single module:
pytest tests/test_output.py -v

# Stop on first failure:
pytest tests/ -x

# Show a coverage summary (requires pytest-cov):
pip install pytest-cov
pytest tests/ --cov=meeting_transcriber --cov-report=term-missing
```

### What is tested

| File | What is covered |
|---|---|
| `tests/test_config.py` | `load()`, `save()`, `profiles_dir()` — valid config, missing file, missing keys, round-trips, directory creation |
| `tests/test_profiles.py` | `load_all()`, `save()`, `update_embedding()` — serialisation, filename sanitisation, running-mean math, immutability |
| `tests/test_output.py` | `_seconds_to_srt_timestamp()`, `_write_txt/srt/json()`, `write_outputs()` — format correctness, edge cases, embedding stripping |
| `tests/test_identify.py` | `_cosine_similarity()`, `_find_sample_quote()` — identical/orthogonal/zero vectors, fallback behaviour |
| `tests/test_transcribe.py` | `_convert_to_wav()` — correct ffmpeg arguments, error propagation (subprocess mocked) |
| `tests/test_watcher.py` | `_wait_for_settle()`, `MP3Handler.on_created()` — settle counter, guards for dirs/non-mp3/duplicates/in-progress (os + threading mocked) |

---

## Troubleshooting

**Daemon does not detect new files**
Make sure the watch path is on a DrvFs mount (`/mnt/c/…`). The
`PollingObserver` polls every `poll_interval` seconds so there is a short delay.

**`ffmpeg: command not found`**
Re-run `setup.sh` or manually: `sudo apt install ffmpeg`

**`FileNotFoundError: Config file not found`**
Run `bash setup.sh` once to create the config.

**`ValueError: hf_token is not set`**
Edit `~/.meeting-transcriber/config.json` and add your Hugging Face token, or
re-run `setup.sh`.

**Model download fails / 401 Unauthorized**
Check that you accepted the pyannote model agreement at
<https://huggingface.co/pyannote/speaker-diarization-community-1> and that the
token in `config.json` is correct and has at least `read` scope.

**Out of memory on transcription**
The `base` Whisper model needs ~1 GB RAM. Close other applications or switch to
a machine with more RAM. Do **not** change `batch_size` above 1 on CPU.
