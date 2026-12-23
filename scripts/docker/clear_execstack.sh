#!/bin/sh
# Clear executable-stack flags on shipped shared libraries, failing loudly rather than
# silently leaving one set. Applies to the libraries of the Python packages and to the ONNX
# Runtime builds. Extracted from the Dockerfile so a target that runs it uses the identical audit
# instead of its own copy.
# Usage: clear_execstack.sh [folder ...]   without one, /opt/venv's packages and /app/libs
set -eu

library_list=/tmp/shared-libraries
# Armed immediately, because every exit below the scan is a failure exit. Those paths left the
# list behind in /tmp, where verify_no_build_artifacts.sh then reports it as a leftover build
# artifact, burying the real error under an unrelated one.
trap 'rm -f "$library_list"' EXIT

# There is no allowlist. Every shipped library must have a clear stack; an exemption would
# be a shipped executable stack, which is the thing this script exists to prevent.
# The python3.* glob is expanded by `set --` rather than by an unquoted variable, so a
# no-match leaves the literal pattern and `find` reports it by name.
test "$#" -gt 0 || set -- /opt/venv/lib/python3.*/ /app/libs/

find "$@" -type f -name "*.so*" -print >"$library_list"

# Allowlisted output, not a denylist of the one bad value: a patchelf that errored, a future
# marker or an empty line must not pass for a cleared library.
is_clear() {
	state="$(patchelf --print-execstack "$1" 2>&1 || true)"
	test "$state" = "execstack: -"
}

# Only a library that needs it is written, because every written file is stored once more in
# the image's layer.
checked=0
cleared=0
while IFS= read -r library; do
	checked=$((checked + 1))
	is_clear "$library" && continue
	patchelf --clear-execstack "$library" || true
	is_clear "$library" || {
		echo "Executable stack not confirmed cleared: $library (patchelf said: $state)" >&2
		exit 1
	}
	cleared=$((cleared + 1))
done <"$library_list"

# The packages moved to /opt/venv once, and this script went on passing with nothing to check.
test "$checked" -gt 0 || {
	echo "No shared library found in: $*" >&2
	exit 1
}
echo "Executable stack: $checked libraries checked, $cleared cleared"
