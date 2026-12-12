#!/usr/bin/env sh
set -eu

PYTHONUTF8=1
export PYTHONUTF8

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
SCRIPT="$SCRIPT_DIR/voltasass_acp.py"

if [ ! -f "$SCRIPT" ]; then
    echo "voltasass-acp: voltasass_acp.py not found: $SCRIPT" >&2
    exit 1
fi

if [ -n "${VOLTASASS_PYTHON:-}" ]; then
    exec "$VOLTASASS_PYTHON" -u "$SCRIPT" "$@"
elif command -v python3 >/dev/null 2>&1; then
    exec python3 -u "$SCRIPT" "$@"
elif command -v python >/dev/null 2>&1; then
    exec python -u "$SCRIPT" "$@"
else
    echo "voltasass-acp: no Python 3 interpreter found. Install Python 3, add it to PATH, or set VOLTASASS_PYTHON to a python3 path." >&2
    exit 1
fi
