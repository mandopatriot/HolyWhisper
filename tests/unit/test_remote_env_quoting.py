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


def _run(*settings: str) -> subprocess.CompletedProcess:
    script = _function() + 'remote_env_prefix "$@"\n'
    return subprocess.run(["bash", "-c", script, "bash", *settings], capture_output=True, text=True, check=False)


def _prefix(*settings: str) -> str:
    result = _run(*settings)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_values_reach_the_remote_command_intact_and_run_nothing(tmp_path):
    """Spaces, separators and substitutions stay inside the value; nothing is executed."""
    marker = tmp_path / "ran"
    settings = [
        "PLAIN=1",
        "SPACED=a b",
        f"HOSTILE=x; touch {marker}",
        "SUBST=$(touch " + str(marker) + ")",
        'QUOTED=it\'s "fine"',
    ]
    prefix = _prefix(*settings)
    shown = subprocess.run(
        ["sh", "-c", prefix + 'env | grep -E "^(PLAIN|SPACED|HOSTILE|SUBST|QUOTED)=" | sort'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert shown == sorted(settings)
    assert not marker.exists(), "a value was executed by the remote shell"


def test_a_newline_survives_a_posix_shell():
    """dash can't read bash's $'...' quoting, so a value with a newline must still arrive whole."""
    prefix = _prefix("MULTI=line one\nline two")
    # The assignment applies to the command it prefixes, so the value is read by an inner shell.
    shown = subprocess.run(["sh", "-c", prefix + "sh -c 'printf %s \"$MULTI\"'"], capture_output=True, text=True, check=True).stdout
    assert shown == "line one\nline two"


def test_a_name_that_is_not_a_variable_is_refused(tmp_path):
    """The name goes in bare, so anything but a variable name is refused, not sent."""
    marker = tmp_path / "ran"
    result = _run(f"A;touch {marker};B=1")
    assert result.returncode != 0
    assert not result.stdout
    assert not marker.exists()


def test_the_option_parser_refuses_such_a_name_too():
    """--env checks the same rule before anything else runs."""
    result = subprocess.run(["bash", str(SCRIPT), "--env", "A;B=1"], capture_output=True, text=True, check=False, timeout=30)
    assert result.returncode == 2
    assert "variable name" in result.stderr


def test_no_settings_make_an_empty_prefix():
    """Without --env the command line is unchanged."""
    assert not _prefix()
