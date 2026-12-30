#!/bin/bash
# Remove the copies of shared libraries that lie next to the file the loader opens.
#
# A wheel can't hold symbolic links, so onnxruntime-openvino ships libopenvino three times: as
# libopenvino.so, .so.2025.4.1 and .so.2541. Everything links the last one, the name the library
# itself states (its soname). A copy goes only when the file with that name is there and the same.
#
# Usage: drop_library_copies.sh DIR
set -euo pipefail

folder="$1"
dropped=0
for library in "$folder"/*.so*; do
	soname="$(patchelf --print-soname "$library" 2>/dev/null || true)"
	if [[ -n "$soname" && "$soname" != "${library##*/}" && -f "$folder/$soname" ]] && cmp -s "$library" "$folder/$soname"; then
		rm "$library"
		dropped=$((dropped + 1))
	fi
done
echo "drop_library_copies: $dropped copies removed from $folder"
