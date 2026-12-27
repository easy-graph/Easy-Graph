#!/usr/bin/env bash
set -eu

script=$(python -I -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$0")
CDPATH= cd -P -- "${script%/*}/.."
mkdir build || {
    echo "Cannot create build/. Move any previous build/ outside the checkout and retry." >&2
    exit 1
}
exec python -m build --wheel --no-isolation
