"""scripts/docker/entrypoint.sh, in its dry-run mode: the plan for each way the container starts.

The container job in CI runs the same cases for real (ownership, groups, capabilities).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "docker" / "entrypoint.sh"
APP_DIRS = ("app/data", "app/model_cache", "app/.cache", "tmp/whisper", "tmp/numba-cache")
ALL_CAPS = "00000000a80425fb"  # Docker's default set: CHOWN, SETGID and SETUID among them
AS_ROOT = os.getuid() == 0
# The folders' owner in these tests: the runner's own ids, or (as root, as in the gate) 4321:4321,
# since an owner of 0 would be refused as PUID.
OWNER = (4321, 4321) if AS_ROOT else (os.getuid(), os.getgid())


def _own(*paths: Path) -> None:
    """Give ``paths`` (recursively) to OWNER when running as root; otherwise they're already the runner's."""
    if not AS_ROOT:
        return
    for path in paths:
        for item in (path, *path.rglob("*")):
            os.lchown(item, *OWNER)


# Outside a dry run the script takes the real root path when it runs as root, so as root (the gate)
# those tests run it as nobody instead: it must never chown the real /app folders here.
AS_NOBODY = {"user": 65534, "group": 65534} if AS_ROOT else {}


def _run(root: Path, uid: int = 0, caps: str = ALL_CAPS, **env) -> subprocess.CompletedProcess:
    """The script's dry run under ``root``, as ``uid``, with ``env`` added."""
    full = {
        "PATH": os.environ["PATH"],
        "HOLYWHISPER_ENTRYPOINT_DRY_RUN": "1",
        "HOLYWHISPER_DRY_RUN_ROOT": str(root),
        "HOLYWHISPER_DRY_RUN_UID": str(uid),
        "HOLYWHISPER_DRY_RUN_CAPEFF": caps,
        **env,
    }
    return subprocess.run(["bash", str(SCRIPT), "python3", "holywhisper.py"], env=full, capture_output=True, text=True, check=False)


@pytest.fixture(name="root")
def _root(tmp_path):
    """A filesystem root with the five app folders, owned by whoever runs the tests."""
    for folder in APP_DIRS:
        (tmp_path / folder).mkdir(parents=True)
    _own(tmp_path / "app", tmp_path / "tmp")
    return tmp_path


def test_started_with_user_it_runs_the_command_as_it_is(root):
    """`user:` (not root): no chown, no groups, just the command."""
    result = _run(root, uid=1234, PUID="1000")
    assert result.returncode == 0
    assert result.stdout == "EXEC python3 holywhisper.py\n"


def test_as_root_without_puid_it_runs_as_nobody(root):
    """No PUID or PGID: 65534, the image's identity before the entrypoint; no groups."""
    result = _run(root)
    assert result.returncode == 0, result.stderr
    assert "SETPRIV --reuid=65534 --regid=65534 --clear-groups -- python3 holywhisper.py" in result.stdout
    assert sorted(line for line in result.stdout.splitlines() if line.startswith("CHOWN")) == sorted(f"CHOWN /{d}" for d in APP_DIRS)


def test_puid_and_pgid_take_the_app_folders_whose_owner_differs(root):
    """Only folders not already owned by PUID:PGID are chowned; a restart costs nothing."""
    uid, gid = map(str, OWNER)
    result = _run(root, PUID=uid, PGID=gid)
    assert result.returncode == 0, result.stderr
    assert "CHOWN" not in result.stdout
    assert f"--reuid={uid} --regid={gid}" in result.stdout
    assert "ownership given to PUID:PGID for: none." in result.stderr


def test_pgid_defaults_to_puid(root):
    """PUID alone gives that user its own group, not nobody's."""
    assert "--reuid=4321 --regid=4321" in _run(root, PUID="4321").stdout


def test_a_symlinked_app_folder_is_skipped(root, tmp_path_factory):
    """/app/data as a link to elsewhere is never chowned (nor anything it points to)."""
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    (root / "app" / "data").rmdir()
    (root / "app" / "data").symlink_to(elsewhere)
    result = _run(root, PUID="4321")
    assert "CHOWN /app/data" not in result.stdout
    assert "Skipping /app/data: it's a symlink." in result.stderr


def test_gpu_and_npu_node_groups_are_added_once(root):
    """renderD*, card* and accel* nodes' groups go in the supplementary groups, without repeats."""
    for node in ("dev/dri/renderD128", "dev/dri/card0", "dev/accel/accel0"):
        (root / node).parent.mkdir(parents=True, exist_ok=True)
        (root / node).write_text("")
    _own(root / "dev")
    result = _run(root, PUID="4322")
    assert f"--groups={OWNER[1]} --" in result.stdout


def test_extra_gids_are_added_after_the_gpu_groups(root):
    """HOLYWHISPER_EXTRA_GIDS adds numeric GIDs (spaces and repeats tolerated)."""
    result = _run(root, PUID="4321", HOLYWHISPER_EXTRA_GIDS="4343, 4444,4343")
    assert "--groups=4343,4444 --" in result.stdout


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"HOLYWHISPER_EXTRA_GIDS": "video"}, "HOLYWHISPER_EXTRA_GIDS must be numeric GIDs"),
        ({"PUID": "abc"}, "PUID and PGID must be numbers"),
        ({"PUID": "1000", "PGID": "-1"}, "PUID and PGID must be numbers"),
        ({"PUID": "0"}, "PUID and PGID can't be 0"),
        ({"PUID": "000"}, "PUID and PGID can't be 0"),
        ({"PUID": "1000", "PGID": "0"}, "PUID and PGID can't be 0"),
        ({"PUID": "18446744073709551616"}, "PUID and PGID must be numbers"),
    ],
)
def test_bad_ids_stop_the_start(root, env, message):
    """A typo fails fast with a clear line instead of starting as someone else."""
    result = _run(root, **env)
    assert result.returncode == 1
    assert message in result.stderr
    assert "SETPRIV" not in result.stdout


def test_the_advice_for_an_id_of_0_works(root):
    """It used to send people to `user: 0:0`, which starts the service as nobody, not as root."""
    message = _run(root, PUID="0").stderr
    assert "0:0" not in message
    assert "a normal user's ID, such as 1000" in message
    assert "SETPRIV --reuid=1000 --regid=1000" in _run(root, PUID="1000").stdout
    assert "leave both out to run as nobody (65534)" in message
    assert "SETPRIV --reuid=65534 --regid=65534" in _run(root).stdout


def test_without_the_needed_capabilities_it_stops_with_the_fix(root):
    """cap_drop: [ALL] can't chown or change identity: say so and exit, rather than half-start."""
    result = _run(root, caps="0000000000000000", PUID="1000")
    assert result.returncode == 1
    assert "PUID/PGID need CAP_CHOWN, CAP_SETUID and CAP_SETGID" in result.stderr


def test_the_overrides_are_ignored_outside_a_dry_run(root):
    """Only a dry run reads the stand-ins; a real start can't be pointed at another root or uid."""
    env = {"PATH": os.environ["PATH"], "HOLYWHISPER_DRY_RUN_UID": "0", "HOLYWHISPER_DRY_RUN_ROOT": str(root)}
    result = subprocess.run(["bash", str(SCRIPT), "echo", "ran"], env=env, capture_output=True, text=True, check=False, **AS_NOBODY)
    assert result.stdout == "ran\n"


def _command_env(env: dict) -> dict:
    """The environment the command is started with, the script run outside a dry run."""
    command = ["bash", str(SCRIPT), "sh", "-c", "env"]
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False, **AS_NOBODY)
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def test_the_command_gets_the_image_s_path_and_caches_outside_home(tmp_path):
    """The entrypoint's fixed PATH is for its own steps; python3 must still resolve to /opt/venv.
    Root's HOME isn't writable after the drop, and caches default to model_cache, not HOME."""
    env = _command_env({"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": "/root"})
    assert env["PATH"] == f"{tmp_path}:/usr/bin:/bin"
    assert env["HOME"] == "/tmp"
    assert env["XDG_CACHE_HOME"] == "/app/model_cache/kernel_cache/xdg"
    assert env["MPLCONFIGDIR"] == "/app/model_cache/kernel_cache/matplotlib"


def test_values_given_to_the_container_win(tmp_path):
    """A HOME, XDG_CACHE_HOME or MPLCONFIGDIR set on the container is left as it is."""
    given = {"HOME": "/home/me", "XDG_CACHE_HOME": "/cache", "MPLCONFIGDIR": "/mpl"}
    env = _command_env({"PATH": "/usr/bin:/bin", **given})
    assert {key: env[key] for key in given} == given


@pytest.mark.skipif(not AS_ROOT, reason="only root can make a file owned by someone else")
def test_a_stray_file_inside_an_owned_folder_still_triggers_the_handover(root):
    """The folder's own owner isn't enough: one file owned by someone else means a chown."""
    uid, gid = map(str, OWNER)
    stray = root / "app" / "data" / "copied-in.json"
    stray.write_text("{}")
    os.lchown(stray, 0, 0)
    result = _run(root, PUID=uid, PGID=gid)
    assert [line for line in result.stdout.splitlines() if line.startswith("CHOWN")] == ["CHOWN /app/data"]


def test_a_folder_its_owner_cant_write_is_handed_over(root):
    """Already PUID:PGID but 0555: still handed over, so the chmod makes it writable."""
    uid, gid = map(str, OWNER)
    (root / "app" / "model_cache").chmod(0o555)
    (root / "app" / "data" / "history.json").write_text("{}")
    (root / "app" / "data" / "history.json").chmod(0o200)
    result = _run(root, PUID=uid, PGID=gid)
    (root / "app" / "model_cache").chmod(0o755)
    assert [line for line in result.stdout.splitlines() if line.startswith("CHOWN")] == ["CHOWN /app/data", "CHOWN /app/model_cache"]
