#!/bin/bash
# Personal research playback. Exclude the deck screen and introductory zoom.
# The filmed replay is at 4x from 6.24 s. Restore approximately real time.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/media
ffmpeg -hide_banner -loglevel error -nostdin -y -threads 2 -ss 6.5 -t 57.75 -i .cache/phone-tv/790.mp4 \
    -an -map_metadata -1 -vf "setpts=4*(PTS-STARTPTS),scale=540:1200:flags=lanczos,fps=16" \
    -filter_threads 1 -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p -g 16 -threads 2 \
    -movflags +faststart .cache/media/bridge.mp4
