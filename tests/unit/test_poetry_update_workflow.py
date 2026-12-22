"""What the weekly poetry workflow pushes, and what it tells the maintainer.

The second job's scripts are read from .github/workflows/poetry-update.yml and run by bash in a real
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


def _job(name: str) -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][name]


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


@pytest.fixture(name="update")
def _update(clone):
    """The first job's three files, with a new lock, where the second job downloads them to."""
    update = clone.parent / "update"
    update.mkdir()
    for name, text in {"pyproject.toml": "old\n", "poetry.lock": "new\n", "summary.md": "- requests 1 to 2\n"}.items():
        (update / name).write_text(text, encoding="utf-8")
    return update


def _push(clone: Path, others: int = 0) -> str:
    """Run the second job's scripts and return the summary they wrote."""
    tools = clone.parent
    (tools / "gh").write_text(f'#!/bin/sh\n[ "$1" = api ] && echo {others}\nexit 0\n', encoding="utf-8")
    (tools / "gh").chmod(0o755)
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
    for script in [step["run"] for step in _job("push")["steps"] if "run" in step]:
        subprocess.run(["bash", "-e", "-c", script], cwd=clone, env=env, check=True, capture_output=True)
    return (tools / "step.md").read_text(encoding="utf-8")


def _pushed(clone: Path) -> str:
    return _git(clone, "ls-remote", "origin", f"refs/heads/{BRANCH}")


def test_the_job_that_runs_poetry_can_only_read():
    """The other one can write, and all it uses is the checkout, the download and its own two scripts."""
    update, push = _job("update"), _job("push")
    assert (update["permissions"], push["permissions"]) == ({"contents": "read"}, {"contents": "write"})
    assert [job["steps"][0]["with"]["persist-credentials"] for job in (update, push)] == [False, False]
    assert "github.token" not in str(update)
    assert [step.get("uses", "").split("@")[0] for step in push["steps"]] == ["actions/checkout", "actions/download-artifact", "", ""]


def test_an_update_is_pushed(clone, update):
    """The branch holds the new lock."""
    _push(clone)

    assert _git(clone, "show", "HEAD:poetry.lock") == (update / "poetry.lock").read_text(encoding="utf-8").strip()
    assert _pushed(clone).startswith(_git(clone, "rev-parse", "HEAD"))


@pytest.mark.usefixtures("update")
def test_the_summary_says_how_to_open_the_pull_request(clone):
    """One command to copy, then the changes."""
    command, changes = _push(clone).split("gh pr create ")[1].split("## What changed")

    assert command.startswith(f"--repo owner/repo --base main --head {BRANCH} ")
    assert "https://github.com/owner/repo/actions/runs/42" in command.splitlines()[0]
    assert changes.split() == ["-", "requests", "1", "to", "2"]


def test_the_first_jobs_text_is_shown_as_it_is(clone, update):
    """Every line stays an indented code block, and nothing in it runs."""
    (update / "summary.md").write_bytes(b"```\r# Title\n$(touch ran) `touch ran`\n\x1b[31m<img src=x>\n")

    shown = _push(clone).split("## What changed\n\n")[1]

    assert shown == "    ```# Title\n    $(touch ran) `touch ran`\n    [31m<img src=x>\n"
    assert not (clone / "ran").exists()


def _add_a_file(update: Path) -> None:
    (update / "setup.py").write_text("", encoding="utf-8")


def _add_a_folder(update: Path) -> None:
    (update / ".git").mkdir()


def _make_a_link(update: Path) -> None:
    (update / "poetry.lock").unlink()
    (update / "poetry.lock").symlink_to(update / "pyproject.toml")


def _drop_a_file(update: Path) -> None:
    (update / "summary.md").unlink()


@pytest.mark.parametrize("change", [_add_a_file, _add_a_folder, _make_a_link, _drop_a_file])
def test_anything_but_the_three_plain_files_ends_the_run(clone, update, change):
    """Nothing is pushed then."""
    change(update)
    with pytest.raises(subprocess.CalledProcessError):
        _push(clone)
    assert not _pushed(clone)


def test_a_week_without_changes_pushes_nothing(clone, update):
    """The summary says so, and no branch appears."""
    (update / "poetry.lock").write_text("old\n", encoding="utf-8")
    assert _push(clone) == "Nothing to update this week.\n"
    assert not _pushed(clone)


@pytest.mark.usefixtures("update")
@pytest.mark.parametrize(("others", "refreshed"), [(0, True), (1, False)], ids=["workflow-only", "maintainer-commit"])
def test_a_branch_with_a_maintainers_commit_is_left_alone(clone, others, refreshed):
    """The weekly push replaces its own older commit, never someone else's."""
    _git(clone, "push", "--quiet", "origin", f"HEAD:refs/heads/{BRANCH}")
    before = _pushed(clone)

    summary = _push(clone, others)

    assert (_pushed(clone) != before) is refreshed
    assert ("wasn't refreshed" in summary) is not refreshed
