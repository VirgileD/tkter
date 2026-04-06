"""
meeting_transcriber — WSL2 background daemon for auto-transcribing MP3 meeting recordings.

Pipeline:
  1. PollingObserver watches a Windows folder (/mnt/c/...) for new .mp3 files
  2. File is settled (size stable for N seconds) before processing
  3. ffmpeg converts mp3 → wav (16kHz mono)
  4. WhisperX transcribes (CPU/int8)
  5. pyannote-audio diarizes and extracts speaker embeddings
  6. Embeddings matched to stored speaker profiles via cosine similarity
  7. Unknown speakers trigger an interactive CLI prompt
  8. Transcripts saved as .txt / .srt / .json next to the source MP3
"""
