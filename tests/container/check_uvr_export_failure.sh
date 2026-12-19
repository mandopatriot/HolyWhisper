#!/usr/bin/env bash
# Against a built image: audio-separator's real merge running out of space on a tmpfs is retried
# on the next folder, and leaves no file open (tests/container/uvr_export_failure.py).
# Usage: check_uvr_export_failure.sh <image>
set -euo pipefail

image="${1:?usage: check_uvr_export_failure.sh <image>}"
here="$(cd "$(dirname "$0")" && pwd)"
result=$(docker run --rm --user 1000:1000 -w /app --tmpfs /t:size=300k,mode=1777 --tmpfs /w:size=10M,mode=1777 \
	-v "$here/uvr_export_failure.py:/app/uvr_export_failure.py:ro" \
	"$image" python3 -W ignore /app/uvr_export_failure.py 2>/dev/null | grep -E "^(FAIL|UVR export check passed)" || true)
echo "${result:-FAIL: the UVR export check printed no result}"
[[ $result == "UVR export check passed"* ]]
