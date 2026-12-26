#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESEARCH="$ROOT/.cache/research"
CRFORGE="$RESEARCH/crforge"
TOWERBENCH="$RESEARCH/towerbench-eval"
JDK_HOME="$RESEARCH/jdk/Contents/Home"
VENV="$ROOT/.venv"
TABLES="$RESEARCH/stats/tables/17.456.261213"
INSTALL="$CRFORGE/env/build/install/env"

CRFORGE_COMMIT="5bcfbf1349887d03c7da6f0b3face06115a0455d"
TOWERBENCH_COMMIT="faae63ffd67e909775046df1395c458d971e086b"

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

check_local() {
  check_git_commit "$CRFORGE" "$CRFORGE_COMMIT"
  check_git_commit "$TOWERBENCH" "$TOWERBENCH_COMMIT"

  [ -x "$JDK_HOME/bin/java" ] || fail "JDK 21 is missing at $JDK_HOME"
  "$JDK_HOME/bin/java" -version 2>&1 | grep -Eq 'version "(21([."].*)?)' ||
    fail "JDK at $JDK_HOME is not Java 21"

  [ -x "$VENV/bin/python" ] || fail "Python 3.11 venv is missing at $VENV"
  "$VENV/bin/python" - <<'PY' || fail "Python venv is not usable"
import sys
if sys.version_info[:2] != (3, 11):
    raise SystemExit("Python 3.11 is required")
PY

  [ -x "$INSTALL/bin/env" ] || fail "CRForge env install is missing at $INSTALL"
  [ -d "$TABLES" ] || fail "CRForge tables are missing at $TABLES"

  (
    cd "$ROOT"
    "$VENV/bin/python" - <<'PY'
import crforge_env
import towerbench
PY
  ) || fail "CRForge Python packages are not installed in $VENV"

  printf 'Simulator setup check passed.\n'
  printf '  crforge: %s\n' "$CRFORGE_COMMIT"
  printf '  towerbench: %s\n' "$TOWERBENCH_COMMIT"
  printf '  tables: 17.456.261213\n'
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

if [ "${1:-}" = "--check" ]; then
  [ "$#" -eq 1 ] || fail "usage: bash tools/setup_simulator.sh [--check]"
  check_local
  exit 0
fi
[ "$#" -eq 0 ] || fail "usage: bash tools/setup_simulator.sh [--check]"

command -v git >/dev/null || fail "git is required"
command -v python3.11 >/dev/null || fail "python3.11 is required"
[ -x "$JDK_HOME/bin/java" ] || fail "Install JDK 21 at $JDK_HOME before running setup"
"$JDK_HOME/bin/java" -version 2>&1 | grep -Eq 'version "(21([."].*)?)' ||
  fail "JDK at $JDK_HOME is not Java 21"

mkdir -p "$RESEARCH"
clone_pinned "$CRFORGE" "https://github.com/voonhous/crforge.git" "$CRFORGE_COMMIT"
clone_pinned "$TOWERBENCH" "https://github.com/ofthevalley/towerbench-eval.git" "$TOWERBENCH_COMMIT"

if [ ! -x "$VENV/bin/python" ]; then
  python3.11 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --disable-pip-version-check \
  -e "$CRFORGE/python" -e "$TOWERBENCH"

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

check_local
