#!/usr/bin/env bash
set -eu

script=$(python -I -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$0")
exec bash -- "${script%/*}/build_easygraph_linux.sh"
