#!/usr/bin/env bash
# Starts the shim. Settings come from the environment and, if the file exists, from
# $CLAUDE_SHIM_ENV (default: .env next to this script). CLAUDE_SHIM_KEY is required.
#   tmux new -s shim ./start.sh        stop: tmux kill-session -t shim
set -euo pipefail
cd "$(dirname "$0")"
ENV_FILE="${CLAUDE_SHIM_ENV:-.env}"
if [ -f "$ENV_FILE" ]; then set -a; . "$ENV_FILE"; set +a; fi
: "${CLAUDE_SHIM_KEY:?set CLAUDE_SHIM_KEY in the environment or in $ENV_FILE}"
exec uv run --no-project --python 3.12 --with 'aiohttp==3.12.15' python claude_shim.py
