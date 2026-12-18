"""remote_validate.sh quotes each --env setting for the remote shell.

The settings are joined into a command line that the remote shell parses again. Unquoted, a
value with a space ran its second word as a command. The function under test is taken from the
script itself and run by bash, and its output is parsed by a POSIX sh, as on the remote host.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "remote_validate.sh"


def _function() -> str:
    match = re.search(r"^remote_env_prefix\(\) \{\n.*?^\}\n", SCRIPT.read_text(encoding="utf-8"), re.S | re.M)
    assert match, "remote_env_prefix() not found in remote_validate.sh"
    return match.group(0)


def _prefix(*settings: str) -> str:
    script = _function() + 'remote_env_prefix "$@"\n'
    return subprocess.run(["bash", "-c", script, "bash", *settings], capture_output=True, text=True, check=True).stdout


def test_values_reach_the_remote_command_intact_and_run_nothing(tmp_path):
    """Spaces, separators and substitutions stay inside the value; nothing is executed."""
    marker = tmp_path / "ran"
    settings = ["PLAIN=1", "SPACED=a b", f"HOSTILE=x; touch {marker}", "SUBST=$(touch " + str(marker) + ")"]
    prefix = _prefix(*settings)
    shown = subprocess.run(
        ["sh", "-c", prefix + 'env | grep -E "^(PLAIN|SPACED|HOSTILE|SUBST)=" | sort'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert shown == sorted(settings)
    assert not marker.exists(), "a value was executed by the remote shell"


def test_no_settings_make_an_empty_prefix():
    """Without --env the command line is unchanged."""
    assert not _prefix()
