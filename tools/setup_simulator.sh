#!/usr/bin/env bash
# Prepare everything the headless simulation series need, from a clean checkout.
# Installs a pinned JDK 21, the Python packages in requirements-sim.txt, the pinned
# CRForge and TowerBench sources, the simulator tables and the two policies.
# Needs git, curl and python3.11. No Xcode tools, app packaging or vision models.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESEARCH="$ROOT/.cache/research"
CRFORGE="$RESEARCH/crforge"
TOWERBENCH="$RESEARCH/towerbench-eval"
JDK="$RESEARCH/jdk"
JDK_HOME="$JDK/Contents/Home"
VENV="$ROOT/.venv"
TABLES="$RESEARCH/stats/tables/17.456.261213"
INSTALL="$CRFORGE/env/build/install/env"

CRFORGE_COMMIT="5bcfbf1349887d03c7da6f0b3face06115a0455d"
TOWERBENCH_COMMIT="faae63ffd67e909775046df1395c458d971e086b"
# Digest of the generated table directory, computed by tools/provenance.py.
TABLES_DIGEST="8240c47cc92af1502ac97f36b6915562d9e9f76d4767976d9ff7ac9c8873c25b"
JDK_URL="https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/OpenJDK21U-jdk_aarch64_mac_hotspot_21.0.13.1_2.tar.gz"
JDK_SHA256="48067f2b7c958ed104a9d8a5749be7d25220b0a356b4d2d1bcfaab3e16ad0b14"

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

check_git_commit() {
  local repo="$1"
  local expected="$2"
  [ -d "$repo/.git" ] || fail "missing checkout: $repo"
  local actual
  actual="$(git -C "$repo" rev-parse HEAD 2>/dev/null)" || fail "cannot read checkout: $repo"
  [ "$actual" = "$expected" ] || fail "wrong checkout in $repo: $actual (expected $expected)"
}

check_java() {
  [ -x "$JDK_HOME/bin/java" ] || fail "JDK 21 is missing at $JDK_HOME"
  "$JDK_HOME/bin/java" -version 2>&1 | grep -Eq 'version "(21([."].*)?)' ||
    fail "JDK at $JDK_HOME is not Java 21"
}

check_local() {
  check_git_commit "$CRFORGE" "$CRFORGE_COMMIT"
  check_git_commit "$TOWERBENCH" "$TOWERBENCH_COMMIT"
  check_java

  [ -x "$VENV/bin/python" ] || fail "Python 3.11 venv is missing at $VENV"
  [ -x "$INSTALL/bin/env" ] || fail "CRForge env install is missing at $INSTALL"
  [ -d "$TABLES" ] || fail "CRForge tables are missing at $TABLES"
  for f in models/planc-action.onnx models/planc-place.onnx .cache/kplan-action.onnx .cache/kplan-place.onnx; do
    [ -f "$ROOT/$f" ] || fail "policy file is missing: $f (run .venv/bin/python -m tools.restore --sim-only)"
  done

  (
    cd "$ROOT"
    JAVA_HOME="$JDK_HOME" TABLES="$TABLES" TABLES_DIGEST="$TABLES_DIGEST" "$VENV/bin/python" - <<'PY'
import importlib.metadata as md, os, re, sys
from pathlib import Path
if sys.version_info[:2] != (3, 11):
    raise SystemExit("Python 3.11 is required")
import crforge_env, towerbench  # noqa: F401
from tools.provenance import digest
bad = []
def pins(path):
    for line in Path(path).read_text().splitlines():
        line = line.split('#')[0].strip()
        if line.startswith('-r '):
            yield from pins(Path(path).parent / line[3:].strip())
        elif '==' in line and ';' not in line:
            yield line.split('==')
for name, want in pins('requirements-sim.txt'):
    try:
        have = md.version(name)
    except md.PackageNotFoundError:
        have = None
    if have != want:
        bad.append(f'{name} {have} (expected {want})')
if bad:
    raise SystemExit('Package versions differ from requirements-sim.txt: ' + ', '.join(bad))
found = digest(Path(os.environ['TABLES']))
if found != os.environ['TABLES_DIGEST']:
    raise SystemExit(f'Simulator tables differ from the reference build: {found}')
PY
  ) || fail "the Python environment does not match the reference setup"

  printf 'Simulator setup check passed.\n'
  printf '  crforge: %s\n' "$CRFORGE_COMMIT"
  printf '  towerbench: %s\n' "$TOWERBENCH_COMMIT"
  printf '  tables: 17.456.261213 (%s)\n' "${TABLES_DIGEST:0:12}"
}

clone_pinned() {
  local repo="$1"
  local url="$2"
  local commit="$3"

  if [ -d "$repo/.git" ]; then
    check_git_commit "$repo" "$commit"
    return
  fi

  mkdir -p "$(dirname "$repo")"
  git clone --quiet --filter=blob:none "$url" "$repo"
  git -C "$repo" fetch --quiet --depth 1 origin "$commit"
  git -C "$repo" checkout --quiet --detach "$commit"
}

install_jdk() {
  if [ -x "$JDK_HOME/bin/java" ]; then check_java; return; fi
  local archive="$RESEARCH/jdk.tar.gz"
  mkdir -p "$RESEARCH"
  if [ ! -f "$archive" ] || ! echo "$JDK_SHA256  $archive" | shasum -a 256 -c - >/dev/null 2>&1; then
    curl --proto '=https' --proto-redir '=https' -fSL --retry 3 -o "$archive.download" "$JDK_URL"
    mv "$archive.download" "$archive"
  fi
  echo "$JDK_SHA256  $archive" | shasum -a 256 -c - >/dev/null || fail "unexpected JDK checksum"
  rm -rf "$JDK"
  mkdir -p "$JDK"
  tar -xzf "$archive" -C "$JDK" --strip-components=1
  check_java
}

if [ "${1:-}" = "--check" ]; then
  [ "$#" -eq 1 ] || fail "usage: bash tools/setup_simulator.sh [--check]"
  check_local
  exit 0
fi
[ "$#" -eq 0 ] || fail "usage: bash tools/setup_simulator.sh [--check]"

command -v git >/dev/null || fail "git is required"
command -v curl >/dev/null || fail "curl is required"
command -v python3.11 >/dev/null || fail "python3.11 is required"
[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || fail "the pinned JDK and packages are for Apple silicon macOS"

install_jdk
clone_pinned "$CRFORGE" "https://github.com/voonhous/crforge.git" "$CRFORGE_COMMIT"
clone_pinned "$TOWERBENCH" "https://github.com/ofthevalley/towerbench-eval.git" "$TOWERBENCH_COMMIT"

if [ ! -x "$VENV/bin/python" ]; then
  python3.11 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --disable-pip-version-check -r "$ROOT/requirements-sim.txt"
# Regular installs from the pinned checkouts, as in the reference environment.
"$VENV/bin/python" -m pip install --disable-pip-version-check --no-deps "$CRFORGE/python" "$TOWERBENCH"

mkdir -p "$RESEARCH/gradle" "$RESEARCH/stats"
(
  cd "$CRFORGE"
  JAVA_HOME="$JDK_HOME" \
  GRADLE_USER_HOME="$RESEARCH/gradle" \
  ./gradlew --no-daemon --max-workers=3 \
    :env:installDist :tables:dataVersionTables \
    -Pcrforge.assetSource=cdn \
    "-Pcrforge.cache=$RESEARCH/stats"
)

(cd "$ROOT" && JAVA_HOME="$JDK_HOME" "$VENV/bin/python" -m tools.restore --sim-only)

check_local
