#!/usr/bin/env bash
# Run mini-SWE-agent on a few SWE-bench tasks against scripts/serve.sh, without
# Docker: each task's repository is fetched at its base commit and the agent's
# commands run in it on this machine.
#
#   scripts/serve.sh Qwen/Qwen3-8B      # terminal 1
#   scripts/run_mini_swe_agent.sh       # terminal 2: 3 tasks of SWE-bench Lite (dev)
#   scripts/run_mini_swe_agent.sh --subset verified --filter django -n 20 -w 4
#
# No sandbox: the commands run as your user. Each task gets its own venv first
# on PATH (pip installs stay in it), HOME in the task directory and no tokens
# or keys from your environment, but nothing stops a command from touching
# other files. Run it as a separate user or inside a container to be safe.
#
# All options: scripts/run_mini_swe_agent.sh --help (kv_compress/mini_swe_local.py).
# The first run installs requirements-agent.txt into .venv-agent; environment:
# PYTHON (default python3) creates it, AGENT_VENV moves it.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
AGENT_VENV="${AGENT_VENV:-$REPO_ROOT/.venv-agent}"
REQUIREMENTS="$REPO_ROOT/requirements-agent.txt"
INSTALLED="$AGENT_VENV/requirements-agent.txt" # copy of what is installed

command -v git >/dev/null || { echo "error: git is required" >&2; exit 2; }

# mini-SWE-agent (litellm, openai, datasets) lives in its own venv so that it
# cannot change the package versions vLLM runs with.
if [[ "$(cat "$REQUIREMENTS")" != "$(cat "$INSTALLED" 2>/dev/null)" ]]; then
  echo "Installing $(basename "$REQUIREMENTS") into $AGENT_VENV ..."
  [[ -x "$AGENT_VENV/bin/python" ]] || "$PYTHON" -m venv "$AGENT_VENV"
  "$AGENT_VENV/bin/python" -m pip install --quiet --requirement "$REQUIREMENTS"
  cp "$REQUIREMENTS" "$INSTALLED"
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MSWEA_SILENT_STARTUP=1
# Imported rather than run with -m, so trajectories name its classes by module.
exec "$AGENT_VENV/bin/python" -c \
  'import sys; from kv_compress.mini_swe_local import main; sys.exit(main())' "$@"
