#!/usr/bin/env bash
# identify-speakers.sh — Manually re-run speaker identification on a transcript.
#
# Usage:
#   bash bin/identify-speakers.sh /mnt/c/path/to/meeting.json
#
# Use this when the automatic speaker matching was wrong, or when you want to
# label speakers from a past recording after adding new profiles.
#
# The .json file must be a transcript produced by this tool (it contains the
# raw speaker embeddings needed for re-identification).

set -euo pipefail

INSTALL_DIR="$HOME/.meeting-transcriber"
VENV="$INSTALL_DIR/venv"

if [ $# -ne 1 ]; then
    echo "Usage: bash bin/identify-speakers.sh /path/to/meeting.json" >&2
    exit 1
fi

JSON_FILE="$1"

if [ ! -f "$JSON_FILE" ]; then
    echo "ERROR: File not found: $JSON_FILE" >&2
    exit 1
fi

if [ ! -f "$VENV/bin/activate" ]; then
    echo "ERROR: venv not found. Run 'bash setup.sh' first." >&2
    exit 1
fi

source "$VENV/bin/activate"
python -m meeting_transcriber.identify "$JSON_FILE"
