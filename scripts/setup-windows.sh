#!/usr/bin/env bash
# Backward-compatible Git Bash entry point. Run setup.sh instead for Linux.
set -euo pipefail
cd "$(dirname "$0")/.."
exec powershell.exe -NoProfile -File ./setup.ps1 "$@"
