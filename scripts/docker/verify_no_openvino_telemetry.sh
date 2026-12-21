#!/bin/bash
# OpenVINO must not report usage from the images.
#
# `import openvino` imports openvino.tools.ovc, which sent a Google Analytics event ("ov", "import",
# "general_import") through the openvino-telemetry package on every import, with a client id kept in
# ~/intel/openvino_ga_cid. The deps stages uninstall that package, and ovc then falls back to its own
# no-op stub. This check fails the build if the package is importable again (a dependency update
# re-adding it), or if importing openvino still loads it or writes the id and stats files. It also
# deletes /root/intel, which earlier build steps left behind before the package was removed.
set -euo pipefail
rm -rf /root/intel
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
HOME="$work" TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import importlib
import importlib.util
import os
import sys

if importlib.util.find_spec("openvino_telemetry") is not None:
    sys.exit("openvino-telemetry is installed; OpenVINO would send usage events to Google Analytics")
importlib.import_module("openvino")
if "openvino_telemetry" in sys.modules:
    sys.exit("importing openvino loaded openvino_telemetry")
written = os.path.join(os.environ["HOME"], "intel")
if os.path.exists(written):
    sys.exit(f"importing openvino wrote {sorted(os.listdir(written))} under ~/intel")
PY
