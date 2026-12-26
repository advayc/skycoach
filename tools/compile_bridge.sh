#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/bin
tmp=$(mktemp .cache/bin/bridge.XXXXXX)
trap 'rm -f "$tmp"' EXIT
clang -dynamiclib -O3 -fobjc-arc -fblocks -mmacosx-version-min=14.0 -framework Foundation -framework CoreML \
    -o "$tmp" native/CoreMLBridge.m
chmod 755 "$tmp"
mv "$tmp" .cache/bin/libsky.dylib
