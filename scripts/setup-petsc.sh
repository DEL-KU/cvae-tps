#!/usr/bin/env bash
# Backward-compatible Linux entry point.
set -euo pipefail
exec bash "$(dirname "$0")/../setup.sh" --petsc "$@"
