#!/bin/bash
# Restore the original sampled public gameplay for local practice, without audio.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/media
ffmpeg -hide_banner -loglevel error -y -framerate 1022/287 -i .cache/frames87/%04d.jpg \
    -an -map_metadata -1 -c:v libx264 -pix_fmt yuv420p -threads 2 -preset fast -crf 16 \
    -g 12 -movflags +faststart .cache/media/practice.mp4
