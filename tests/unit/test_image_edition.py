"""The dashboard must distinguish images: same version, very different accelerators.

VERSION stays a bare semver because API clients parse it; the edition rides alongside.
"""

import importlib
import os
from pathlib import Path
from unittest import mock

import pytest
import yaml

from modules.core import config as config_module

# Every test here reloads config with a patched environment. Without the restore fixture
# the last reload's VERSION, IMAGE_EDITION and VERSION_DISPLAY leak into whatever runs
# next, which is how an unrelated test starts asserting against an edition it never set.
pytestmark = pytest.mark.usefixtures("restore_config_after_reload")


def _reload(env):
    with mock.patch.dict(os.environ, env, clear=False):
        if "WHISPER_IMAGE_EDITION" not in env:
            os.environ.pop("WHISPER_IMAGE_EDITION", None)
        importlib.reload(config_module)
        return config_module.VERSION, config_module.IMAGE_EDITION, config_module.VERSION_DISPLAY


def test_edition_is_appended_for_display_only():
    """The edition rides alongside VERSION without contaminating it."""
    version, edition, display = _reload({"WHISPER_IMAGE_EDITION": "intel"})
    assert edition == "intel"
    assert display == f"{version} intel"
    assert version.count(".") == 2, "VERSION must stay a bare semver for API clients"


def test_full_edition_is_reported():
    """The full image reports its edition like any other."""
    _version, edition, display = _reload({"WHISPER_IMAGE_EDITION": "full"})
    assert edition == "full"
    assert display.endswith(" full")


def test_absent_edition_leaves_the_version_unchanged():
    """Running from a checkout rather than a shipped image must not show a stray space."""
    version, edition, display = _reload({})
    assert edition == ""
    assert display == version


def test_whitespace_is_trimmed():
    """A padded value in the environment must not reach the dashboard."""
    _version, edition, _display = _reload({"WHISPER_IMAGE_EDITION": "  amd  "})
    assert edition == "amd"


def _build(env):
    with mock.patch.dict(os.environ, env, clear=False):
        if "WHISPER_BUILD" not in env:
            os.environ.pop("WHISPER_BUILD", None)
        importlib.reload(config_module)
        return config_module.IMAGE_BUILD


def test_the_build_commit_is_read_and_trimmed():
    """WHISPER_BUILD, stamped by the image workflow, tells two builds of the same version apart."""
    assert _build({"WHISPER_BUILD": " 77203ff0123456789abcdef0123456789abcdef0 "}) == "77203ff0123456789abcdef0123456789abcdef0"


def test_no_build_commit_is_an_empty_string():
    """A checkout or an image built without the arg reports "" rather than a stray value."""
    assert _build({}) == ""


def test_every_image_target_takes_the_build_arg():
    """Each final Dockerfile target sets WHISPER_BUILD from its build arg, last, right before its CMD."""
    text = (Path(__file__).resolve().parents[2] / "Dockerfile").read_text(encoding="utf-8")
    stamped = 'ARG WHISPER_BUILD=""\nENV WHISPER_BUILD=${WHISPER_BUILD}\nCMD ["python3", "holywhisper.py"]'
    assert text.count('CMD ["python3", "holywhisper.py"]') == text.count(stamped) > 0


def test_the_published_images_get_the_build_commit():
    """The push step stamps the commit it built, so /status names the build a server runs."""
    workflow = yaml.safe_load((Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    pushes = [step for job in workflow["jobs"].values() for step in job.get("steps", []) if (step.get("with") or {}).get("push") is True]
    assert pushes
    for step in pushes:
        assert "WHISPER_BUILD=${{ github.sha }}" in step["with"]["build-args"].splitlines()


def test_the_plain_tags_follow_releases_only():
    """:intel, :cpu, :latest and the other plain tags advance on a v* tag, never on a main build."""
    workflow = yaml.safe_load((Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    rule = workflow["jobs"]["publish-images"]["env"]["PUBLISH_MOVING_TAG"]
    assert rule == "${{ startsWith(github.ref, 'refs/tags/v') }}"
    steps = workflow["jobs"]["publish-images"]["steps"]
    tags = next(step for step in steps if step.get("id") == "meta")["with"]["tags"].splitlines()
    plain = [tag for tag in tags if tag.startswith("type=raw,")]
    assert plain and all("env.PUBLISH_MOVING_TAG" in tag for tag in plain)
    assert "type=ref,event=branch,suffix=-${{ matrix.target }}" in tags

