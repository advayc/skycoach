#!/bin/bash
# Run in a clean checkout. Public replay media are optional.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  "${PYTHON:-python3.11}" -m venv .venv
fi
.venv/bin/python -m pip install -r requirements-train.txt \
    'towerbench @ git+https://github.com/ofthevalley/towerbench-eval.git@faae63ffd67e909775046df1395c458d971e086b'
.venv/bin/python -m tools.restore "$@"
bash tools/package.sh

