#!/usr/bin/env bash
# Run with bash, including from WSL on a Windows-mounted checkout.
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd -P)
if [[ $(uname -s)-$(uname -m) != Linux-x86_64 ]]; then
    echo "Use x86-64 Linux/WSL, or setup.ps1 on Windows." >&2
    exit 1
fi
for arg in "$@"; do
    case "$arg" in
        --clean|--gpu|--petsc) ;;
        -h|--help) echo "Usage: bash setup.sh [--clean] [--gpu] [--petsc]"; exit 0 ;;
        *) echo "Unknown setup option: $arg" >&2; exit 2 ;;
    esac
done
tools="$root/.tools/linux"
cache="$root/.cache/linux"
mkdir -p "$tools" "$cache/tmp"
export TMPDIR="$cache/tmp" UV_CACHE_DIR="$cache/uv" UV_PYTHON_CACHE_DIR="$cache/python"
export UV_PYTHON_INSTALL_DIR="$tools/python" UV_PYTHON_BIN_DIR="$tools/bin"
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH UV_PROJECT UV_WORKING_DIR UV_PYTHON

version=0.12.0
digest=eaf842262aa1c418d8ecc5605f02ee1ebfd369124fa48548e85f9481a47831a9
uv="$tools/uv"
if [[ ! -x "$uv" || $("$uv" --version) != "uv $version"* ]]; then
    archive="$cache/uv-$version.tar.gz"
    if [[ ! -f "$archive" ]] || ! echo "$digest  $archive" | sha256sum -c --status; then
        curl -fsSL --retry 3 "https://github.com/astral-sh/uv/releases/download/$version/uv-x86_64-unknown-linux-gnu.tar.gz" -o "$archive"
        echo "$digest  $archive" | sha256sum -c -
    fi
    tar -xzf "$archive" -C "$tools" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
fi

pin=$(tr -d '[:space:]' < .python-version)
# On /mnt/c a Windows file scanner can prevent uv from renaming the
# extracted Python tree. Verify the same standalone build and unpack in place.
digest=d6254462d5fe066810a472d286861f6a18f66400008bfa9688e202a5672e88cb
base="$tools/python/$pin"
python="$base/bin/python3"
if [[ ! -x "$python" || ! -f "$base/.complete" ]]; then
    archive="$cache/cpython-$pin.tar.gz"
    if [[ ! -f "$archive" ]] || ! echo "$digest  $archive" | sha256sum -c --status; then
        curl -fsSL --retry 3 "https://github.com/astral-sh/python-build-standalone/releases/download/20260728/cpython-$pin%2B20260728-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz" -o "$archive"
        echo "$digest  $archive" | sha256sum -c -
    fi
    mkdir -p "$base"
    tar -xzf "$archive" --no-same-owner -C "$base" --strip-components=1
    touch "$base/.complete"
fi
exec "$python" -I scripts/setup_env.py "$@"
