#!/bin/sh
set -eu
dest="${1:-.}"
cp "$(dirname "$0")/starter.py" "$dest/starter.py"
