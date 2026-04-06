#!/usr/bin/env bash
# setup.sh — One-shot installer for meeting-transcriber
# Run once from the project root: bash setup.sh

set -euo pipefail

INSTALL_DIR="$HOME/.meeting-transcriber"
VENV="$INSTALL_DIR/venv"
CONFIG="$INSTALL_DIR/config.json"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== meeting-transcriber setup ==="
echo ""

# ── 1. System dependencies ────────────────────────────────────────────────────
echo "[1/6] Installing system packages (ffmpeg, python3, python3-venv)..."
sudo apt-get update -qq
sudo apt-get install -y ffmpeg python3 python3-pip python3-venv

# Verify ffmpeg is available
if ! command -v ffmpeg &>/dev/null; then
    echo "ERROR: ffmpeg not found after install. Aborting."
    exit 1
fi
echo "  ffmpeg: $(ffmpeg -version 2>&1 | head -1)"

# ── 2. Create venv ─────────────────────────────────────────────────────────────
echo ""
echo "[2/6] Creating Python virtual environment at $VENV ..."
mkdir -p "$INSTALL_DIR/profiles"
python3 -m venv "$VENV"
source "$VENV/bin/activate"

# ── 3. Install Python packages ─────────────────────────────────────────────────
echo ""
echo "[3/6] Installing Python packages (this may take several minutes)..."

# CPU-only torch MUST be installed before whisperx to avoid the multi-GB CUDA build
pip install --quiet --upgrade pip
echo "  Installing PyTorch (CPU build)..."
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu

echo "  Installing whisperx, pyannote, watchdog, etc..."
pip install --quiet \
    whisperx \
    "pyannote.audio>=3.1" \
    "watchdog>=4.0" \
    "numpy>=1.24" \
    "scikit-learn>=1.3" \
    "rich>=13.0"

echo "  Installing meeting-transcriber package..."
pip install --quiet -e "$PROJECT_DIR"

# ── 4. Prompt for watch path ───────────────────────────────────────────────────
echo ""
echo "[4/6] Configuration"
echo ""
echo "Enter the path to the folder where meeting MP3 files will appear."
echo "This must be a path accessible from WSL2, e.g. /mnt/c/Users/YourName/Meetings"
echo ""
read -rp "Watch path: " WATCH_PATH

# Normalise: strip trailing slash
WATCH_PATH="${WATCH_PATH%/}"

if [ ! -d "$WATCH_PATH" ]; then
    echo "WARNING: Path '$WATCH_PATH' does not exist yet. It will be created when the daemon starts."
fi

# ── 5. Prompt for Hugging Face token ──────────────────────────────────────────
echo ""
echo "A free Hugging Face token is required for the speaker diarization model."
echo "  1. Create one at: https://huggingface.co/settings/tokens"
echo "  2. Accept the model terms at: https://huggingface.co/pyannote/speaker-diarization-community-1"
echo ""
read -rp "Hugging Face token (hf_...): " HF_TOKEN

# ── 6. Write config.json ───────────────────────────────────────────────────────
cat > "$CONFIG" <<EOF
{
  "watch_path": "$WATCH_PATH",
  "hf_token": "$HF_TOKEN",
  "model": "base",
  "compute_type": "int8",
  "device": "cpu",
  "batch_size": 1,
  "poll_interval": 5,
  "settle_seconds": 10,
  "similarity_threshold": 0.85,
  "output_formats": ["txt", "srt", "json"],
  "language": null
}
EOF
echo ""
echo "[5/6] Config written to $CONFIG"

# ── 7. Append auto-start to ~/.bashrc ─────────────────────────────────────────
AUTOSTART_MARKER="# meeting-transcriber auto-start"
if ! grep -qF "$AUTOSTART_MARKER" "$HOME/.bashrc"; then
    cat >> "$HOME/.bashrc" <<BASHRC

$AUTOSTART_MARKER
if [ -f "\$HOME/.meeting-transcriber/venv/bin/activate" ]; then
  bash "$PROJECT_DIR/bin/start-watcher.sh" &>/dev/null &
fi
BASHRC
    echo "[6/6] Auto-start snippet appended to ~/.bashrc"
else
    echo "[6/6] Auto-start already present in ~/.bashrc — skipped"
fi

# ── Done ───────────────────────────────────────────────────────────────────────
echo ""
echo "=== Setup complete! ==="
echo ""
echo "  Watch path : $WATCH_PATH"
echo "  Model      : base  (change to 'small' in $CONFIG for better accuracy)"
echo "  Logs       : $INSTALL_DIR/watcher.log"
echo ""
echo "Start the watcher now with:"
echo "  bash $PROJECT_DIR/bin/start-watcher.sh"
echo ""
echo "Or just open a new WSL2 terminal — it will start automatically."
