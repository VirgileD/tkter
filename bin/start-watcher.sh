#!/usr/bin/env bash
# start-watcher.sh — Launch the meeting-transcriber daemon with PID guard.
#
# Usage:
#   bash bin/start-watcher.sh          # start if not already running
#
# Called automatically at WSL2 launch by the snippet setup.sh adds to ~/.bashrc.
# Safe to call multiple times — exits silently if the daemon is already running.

set -euo pipefail

INSTALL_DIR="$HOME/.meeting-transcriber"
VENV="$INSTALL_DIR/venv"
PID_FILE="$INSTALL_DIR/watcher.pid"
LOG_FILE="$INSTALL_DIR/watcher.log"

# ── Guard: check if already running ───────────────────────────────────────────
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        # Process exists and is alive — do nothing
        exit 0
    else
        # Stale PID file — remove it
        rm -f "$PID_FILE"
    fi
fi

# ── Validate setup ─────────────────────────────────────────────────────────────
if [ ! -f "$VENV/bin/activate" ]; then
    echo "ERROR: venv not found at $VENV" >&2
    echo "       Run 'bash setup.sh' first." >&2
    exit 1
fi

if [ ! -f "$INSTALL_DIR/config.json" ]; then
    echo "ERROR: config.json not found at $INSTALL_DIR" >&2
    echo "       Run 'bash setup.sh' first." >&2
    exit 1
fi

# ── Launch daemon ──────────────────────────────────────────────────────────────
source "$VENV/bin/activate"

nohup python -m meeting_transcriber.watcher \
    >> "$LOG_FILE" 2>&1 &

DAEMON_PID=$!
echo "$DAEMON_PID" > "$PID_FILE"

echo "meeting-transcriber started (PID $DAEMON_PID). Log: $LOG_FILE"
