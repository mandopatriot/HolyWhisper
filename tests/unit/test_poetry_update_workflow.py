"""What the weekly poetry workflow pushes, and what it tells the maintainer.

The last step's script is read from .github/workflows/poetry-update.yml and run by bash in a real
clone of a local repository, with a stand-in gh that says how many commits aren't the workflow's.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "poetry-update.yml"
BRANCH = "deps/weekly-poetry-update"


def _job() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["update"]


def _git(folder: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    return subprocess.run(["git", *identity, *args], cwd=folder, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture(name="clone")
def _clone(tmp_path):
    """A clone whose origin is a folder beside it, with one commit on main."""
    _git(tmp_path, "init", "--quiet", "--bare", "--initial-branch=main", "origin.git")
    _git(tmp_path, "clone", "--quiet", "origin.git", "clone")
    clone = tmp_path / "clone"
    for name in ("pyproject.toml", "poetry.lock"):
        (clone / name).write_text("old\n", encoding="utf-8")
    _git(clone, "add", ".")
    _git(clone, "commit", "--quiet", "-m", "start")
    _git(clone, "push", "--quiet", "origin", "HEAD:main")
    return clone


def _push(clone: Path, others: int = 0) -> str:
    """Run the last step and return the summary it wrote."""
    tools = clone.parent
    (tools / "gh").write_text(f'#!/bin/sh\n[ "$1" = api ] && echo {others}\nexit 0\n', encoding="utf-8")
    (tools / "gh").chmod(0o755)
    (tools / "summary.md").write_text("- requests 1 to 2\n", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{tools}:{os.environ['PATH']}",
        "BRANCH": BRANCH,
        "RUNNER_TEMP": str(tools),
        "GITHUB_STEP_SUMMARY": str(tools / "step.md"),
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_RUN_ID": "42",
    }
    subprocess.run(["bash", "-e", "-c", _job()["steps"][-1]["run"]], cwd=clone, env=env, check=True, capture_output=True)
    return (tools / "step.md").read_text(encoding="utf-8")


def _pushed(clone: Path) -> str:
    return _git(clone, "ls-remote", "origin", f"refs/heads/{BRANCH}")


def test_only_the_push_step_gets_the_token():
    """The checkout stores no token, the job may only write contents, and no other step is handed one."""
    job = _job()
    assert job["permissions"] == {"contents": "write"}
    assert job["steps"][0]["with"]["persist-credentials"] is False
    assert [step["name"] for step in job["steps"] if "github.token" in str(step)] == [job["steps"][-1]["name"]]


def test_an_update_is_pushed(clone):
    """The branch holds the new lock."""
    (clone / "poetry.lock").write_text("new\n", encoding="utf-8")

    _push(clone)

    assert _git(clone, "show", "HEAD:poetry.lock") == "new"
    assert _pushed(clone).startswith(_git(clone, "rev-parse", "HEAD"))


def test_the_summary_says_how_to_open_the_pull_request(clone):
    """It has the changes, then one command to copy."""
    (clone / "poetry.lock").write_text("new\n", encoding="utf-8")

    changes, command = _push(clone).split("gh pr create ")

    assert changes.startswith("- requests 1 to 2\n")
    assert command.startswith(f"--repo owner/repo --base main --head {BRANCH} ")
    assert "https://github.com/owner/repo/actions/runs/42" in command.splitlines()[0]


def test_a_week_without_changes_pushes_nothing(clone):
    """The summary says so, and no branch appears."""
    assert _push(clone) == "Nothing to update this week.\n"
    assert not _pushed(clone)


@pytest.mark.parametrize(("others", "refreshed"), [(0, True), (1, False)], ids=["workflow-only", "maintainer-commit"])
def test_a_branch_with_a_maintainers_commit_is_left_alone(clone, others, refreshed):
    """The weekly push replaces its own older commit, never someone else's."""
    _git(clone, "push", "--quiet", "origin", f"HEAD:refs/heads/{BRANCH}")
    before = _pushed(clone)
    (clone / "poetry.lock").write_text("new\n", encoding="utf-8")

    summary = _push(clone, others)

    assert (_pushed(clone) != before) is refreshed
    assert ("wasn't refreshed" in summary) is not refreshed
