"""A release ships the images main already published for its commit (scripts/ci/release_images.sh).

The script runs for real, against a stand-in registry: a directory with one file per tag, holding the
tag's digest and the commit its image was built from.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SHA = "2241fcc7ad9bcadcaef8d5d4f086c270a9bd59c1"
OTHER_SHA = "2241fcc000000000000000000000000000000000"
DOCKER = """#!/bin/bash
# docker buildx imagetools inspect <image>:<tag> --format <f> | create --prefer-index=false --tag=<image>:<tag>... <image>@<digest>
cd "$REGISTRY" || exit 1
if [ "$3" = inspect ]; then
    if [ -e outage ]; then echo "ERROR: unexpected status from HEAD request: 503 Service Unavailable" >&2; exit 1; fi
    if [ ! -e "tag-${4##*:}" ]; then echo "ERROR: $4: not found" >&2; exit 1; fi
    read -r digest revision <"tag-${4##*:}"
    case "$6" in *revision*) echo "$digest $revision" ;; *) echo "$digest" ;; esac
    exit
fi
[ "$4" = --prefer-index=false ] || exit 9
for tag in "${@:5:$#-5}"; do
    if [ "${tag##*:}" = "$(cat broken 2>/dev/null)" ]; then echo "ERROR: 502 Bad Gateway" >&2; exit 1; fi
    echo "${!###*@} moved" >"tag-${tag##*:}"
done
"""
GIT = '#!/bin/sh\nfor tag in $RELEASES; do printf "0000000\\trefs/tags/%s\\n" "$tag"; done\n'


@pytest.fixture(name="registry")
def _registry(tmp_path):
    """Main's images of SHA for two targets, behind stand-ins for docker and git."""
    for name, text in (("docker", DOCKER), ("git", GIT)):
        (tmp_path / name).write_text(text, encoding="utf-8")
        (tmp_path / name).chmod(0o755)
    registry = tmp_path / "registry"
    registry.mkdir()
    for target in ("intel", "full"):
        (registry / f"tag-{target}-2241fcc").write_text(f"sha256:{target} {SHA}\n", encoding="utf-8")
    return registry


def _run(registry, *args, ref="v2.1.0", releases="v2.0.0 v2.0.1 v2.1.0", latest="full", build_missing=""):
    """Run the script as the workflow does, and return its exit code, output and GITHUB_OUTPUT."""
    env = {
        **os.environ,
        "PATH": f"{registry.parent}:{os.environ['PATH']}",
        "REGISTRY": str(registry),
        "RELEASES": releases,
        "IMAGE": "ghcr.io/mandopatriot/holywhisper",
        "LATEST_TARGET": latest,
        "BUILD_MISSING": build_missing,
        "GITHUB_SHA": SHA,
        "GITHUB_REF": "refs/heads/main" if ref == "main" else f"refs/tags/{ref}",
        "GITHUB_REF_NAME": ref,
        "GITHUB_REPOSITORY": "mandopatriot/HolyWhisper",
        "GITHUB_OUTPUT": str(registry.parent / "output"),
        "GITHUB_STEP_SUMMARY": str(registry.parent / "summary"),
    }
    done = subprocess.run([ROOT / "scripts/ci/release_images.sh", *args], env=env, check=False, capture_output=True, text=True)
    output = registry.parent / "output"
    return done.returncode, done.stdout + done.stderr, output.read_text(encoding="utf-8") if output.exists() else ""


def _tags(registry):
    """Every release tag in the registry with the image it points at."""
    tags = {path.name.removeprefix("tag-"): path.read_text(encoding="utf-8").split()[0] for path in registry.glob("tag-*")}
    return {tag: digest.removeprefix("sha256:") for tag, digest in tags.items() if not tag.endswith("-2241fcc")}


def test_a_published_commit_is_not_built_again(registry):
    """The lookup returns the digest, which is what makes the workflow skip the build."""
    assert _run(registry, "find", "intel")[::2] == (0, "digest=sha256:intel\n")


@pytest.mark.parametrize("asked", ["", "false"])
def test_a_release_without_its_image_stops(registry, asked):
    """A tag pushed before main's run is done ships nothing untested: the run fails and says what to wait for."""
    code, text, _ = _run(registry, "find", "cpu", build_missing=asked)
    assert code == 1 and "::error title=cpu-2241fcc isn't published::Wait for main's run on this commit, then re-run." in text


@pytest.mark.parametrize(("ref", "warned"), [("v2.1.0", True), ("main", False)])
def test_a_missing_image_is_built_on_main_or_when_asked_for(registry, ref, warned):
    """Main builds what isn't there. A release does only in a run started with build_missing, and says so."""
    code, text, output = _run(registry, "find", "cpu", ref=ref, build_missing="true" if warned else "")
    assert (code, output, "::warning" in text) == (0, "digest=\n", warned)


def test_another_commits_image_is_not_reused(registry):
    """Two commits can share their first seven characters, so the image's own commit decides."""
    (registry / "tag-intel-2241fcc").write_text(f"sha256:intel {OTHER_SHA}\n", encoding="utf-8")
    assert _run(registry, "find", "intel", ref="main")[::2] == (0, "digest=\n")
    assert _run(registry, "promote", "intel")[0] == 1


def test_a_registry_error_is_not_a_missing_image(registry):
    """An outage fails the run instead of turning into a rebuild."""
    (registry / "outage").touch()
    code, text, output = _run(registry, "find", "intel")
    assert (code, output) == (1, "") and "503" in text


def test_a_release_points_every_tag_at_the_published_digests(registry):
    """The version, minor and plain tags, and the unsuffixed ones for the :latest target."""
    assert _run(registry, "promote", "intel", "full")[0] == 0
    intel = dict.fromkeys(["2.1.0-intel", "2.1-intel", "intel"], "intel")
    assert _tags(registry) == intel | dict.fromkeys(["2.1.0-full", "2.1-full", "full", "2.1.0", "2.1", "latest"], "full")


def test_latest_can_follow_another_image_when_one_is_dropped(registry):
    """Without a full image :latest is the image LATEST_TARGET names, and :full stays on the last release that had one."""
    for tag in ("nvidia-intel-2241fcc", "full", "2.0-full"):
        (registry / f"tag-{tag}").write_text(f"sha256:{'nvidia-intel' if '2241fcc' in tag else 'old'} {SHA}\n", encoding="utf-8")
    assert _run(registry, "promote", "intel", "nvidia-intel", latest="nvidia-intel")[0] == 0
    intel = dict.fromkeys(["2.1.0-intel", "2.1-intel", "intel"], "intel")
    both = dict.fromkeys(["2.1.0-nvidia-intel", "2.1-nvidia-intel", "nvidia-intel", "2.1.0", "2.1", "latest"], "nvidia-intel")
    assert _tags(registry) == intel | both | {"full": "old", "2.0-full": "old"}


def test_nothing_moves_until_every_target_has_its_image(registry):
    """One missing target stops the release before the first tag."""
    code, text, _ = _run(registry, "promote", "intel", "full", "cpu")
    assert (code, _tags(registry)) == (1, {}) and "cpu-2241fcc isn't published" in text


def test_nothing_moves_when_the_list_of_releases_cannot_be_read(registry):
    """Without that list an old release's re-run could look like the newest, so the job fails instead."""
    (registry.parent / "git").write_text("#!/bin/sh\nexit 128\n", encoding="utf-8")
    assert _run(registry, "promote", "intel", "full")[0] == 128
    assert not _tags(registry)


def test_a_half_finished_promotion_is_finished_by_a_re_run(registry):
    """A registry error part-way fails the job, and running it again completes the same tags."""
    (registry / "broken").write_text("full", encoding="utf-8")
    assert _run(registry, "promote", "intel", "full")[0] == 1
    assert "latest" not in _tags(registry)
    (registry / "broken").unlink()
    assert _run(registry, "promote", "intel", "full")[0] == 0
    assert _tags(registry)["latest"] == "full" and len(_tags(registry)) == 9


@pytest.mark.parametrize(
    ("releases", "moved"),
    [
        ("v2.1.0 v2.1.1 v2.10.0", {"2.1.0-full", "2.1.0"}),
        ("v2.0.9 v2.1.0 v2.10.0", {"2.1.0-full", "2.1.0", "2.1-full", "2.1"}),
    ],
)
def test_an_older_release_leaves_a_newer_ones_tags(registry, releases, moved):
    """Re-running an old tag, or a patch to an old line, never takes :latest or :full back."""
    assert _run(registry, "promote", "full", releases=releases)[0] == 0
    assert set(_tags(registry)) == moved


def _workflow():
    return yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))


def test_the_workflow_builds_nothing_for_a_published_commit():
    """The disk cleanup and the build wait for an empty lookup, and the build gives no release tag."""
    steps = _workflow()["jobs"]["publish-images"]["steps"]
    lookup = next(step for step in steps if "release_images.sh find" in step.get("run", ""))
    build = [step for step in steps if step.get("name", "").startswith(("Free Disk", "Finalize & Push"))]
    assert [step.get("if") for step in build] == [f"steps.{lookup['id']}.outputs.digest == ''"] * 2
    assert lookup["env"]["BUILD_MISSING"] == "${{ inputs.build_missing }}"
    rules = next(step for step in steps if step.get("id") == "meta")["with"]["tags"].splitlines()
    assert [rule.split(",")[0] for rule in rules] == ["type=ref", "type=sha", "type=sha"]


def test_the_release_promotes_every_published_target():
    """:intel, :latest and the other release tags move on a v* tag only, for the targets publish-images has."""
    jobs = _workflow()["jobs"]
    promote = next(step for step in jobs["publish"]["steps"] if "release_images.sh promote" in step.get("run", ""))
    targets = promote["run"].split()[2:]
    assert targets == jobs["publish-images"]["strategy"]["matrix"]["target"]
    assert _workflow()["env"]["LATEST_TARGET"] in targets
    assert promote["if"] == "startsWith(github.ref, 'refs/tags/v')" and "publish-images" in jobs["publish"]["needs"]
