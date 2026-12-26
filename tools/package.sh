#!/bin/bash
# Assemble a self-contained, ad-hoc signed Apple silicon application.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
export MACOSX_DEPLOYMENT_TARGET=14.0
if [[ ! -x .cache/package/bin/pyinstaller ]]; then
  ${PYTHON:-python3.11} -m venv .cache/package
  .cache/package/bin/python -m pip install -r requirements.txt pyinstaller==6.22.3
fi
if [[ ! -x .cache/bin/libsky.dylib || native/CoreMLBridge.m -nt .cache/bin/libsky.dylib ]]; then
  bash tools/compile_bridge.sh
fi
out=dist/Skycoach.app
flags=(-O)
if [[ ${1:-} == --diagnostics ]]; then
  out=dist/Diagnostics.app
  flags=(-O -D DIAGNOSTICS)
fi
mkdir -p dist .cache/bundle .cache/pyi .cache/icon.iconset
.cache/package/bin/python -m PyInstaller --noconfirm --onedir --name analyzer \
  --paths . --noupx --specpath .cache/pyi --workpath .cache/pyi/build --distpath .cache/bundle \
  --collect-submodules uvicorn --hidden-import uvicorn.protocols.websockets.websockets_sansio_impl \
  --hidden-import websockets.server --hidden-import websockets.extensions.permessage_deflate \
  --exclude-module tkinter --exclude-module matplotlib --exclude-module pytest --exclude-module IPython native/backend.py
if [[ ! -f .cache/Skycoach.icns || tools/Icon.swift -nt .cache/Skycoach.icns ]]; then
  xcrun swift tools/Icon.swift .cache/icon.iconset
  iconutil --convert icns --output .cache/Skycoach.icns .cache/icon.iconset
fi
stage=$(mktemp -d "$PWD/.cache/staging.XXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/Skycoach.app"
bin="$app/Contents/MacOS"
res="$app/Contents/Resources"
root="$res/analyzer/_internal"
mkdir -p "$bin" "$res"
cp native/Info.plist "$app/Contents/"
cp .cache/Skycoach.icns "$res/"
xcrun swiftc -target arm64-apple-macos14 -swift-version 5 "${flags[@]}" \
  native/Skycoach.swift native/Capture.swift -o "$bin/Skycoach"
ditto .cache/bundle/analyzer "$res/analyzer"
mkdir -p "$root/.cache/bin" "$root/.cache/media" "$root/reports"
cp .cache/bin/libsky.dylib "$root/.cache/bin/"
for d in models web data licenses; do ditto "$d" "$root/$d"; done
cp reports/dashboard.json "$root/reports/"
for name in practice.mp4 practice.jsonl bridge.mp4 bridge.jsonl; do
  if [[ -f ".cache/media/$name" ]]; then cp ".cache/media/$name" "$root/.cache/media/"; fi
done
find "$app" -name .DS_Store -delete
codesign --force --sign - --deep --timestamp=none "$app"
codesign --verify --deep --strict --verbose=1 "$app"
if [[ -e "$out" ]]; then mv "$out" "$stage/old.app"; fi
mv "$app" "$out"
echo "$PWD/$out"
