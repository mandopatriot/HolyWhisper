"""Every published image is signed by digest, with an SBOM from the Trivy release the security scan pins."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
IMAGE = "ghcr.io/mandopatriot/holywhisper@sha256:abc"


def _jobs(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))["jobs"]


def _signing_step():
    return next(step for step in _jobs("ci.yml")["publish-images"]["steps"] if "cosign sign" in step.get("run", ""))


def _sign(tmp_path, fails):
    """Run the step with stand-ins that record their calls. The call that starts with ``fails`` fails."""
    calls = tmp_path / "calls"
    for name in ("cosign", "docker"):
        tool = tmp_path / name
        script = f'echo "{name} $*" >>"{calls}"\necho "{name} output"\ncase "{name} $*" in "{fails}"*) exit 1 ;; esac\n'
        tool.write_text(f"#!/bin/sh\n{script}", encoding="utf-8")
        tool.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path), "IMAGE": IMAGE, "TRIVY": "trivy"}
    done = subprocess.run(["bash", "-e", "-c", _signing_step()["run"]], env=env, check=False, capture_output=True, text=True)
    return done.returncode, [" ".join(call.split()[:2]) for call in calls.read_text(encoding="utf-8").splitlines()], done.stdout


def test_the_pushed_digest_is_signed_and_so_is_its_sbom(tmp_path):
    """The signature and the SBOM are for the digest the build pushed, never for a tag that can move."""
    code, calls, said = _sign(tmp_path, "nothing")
    assert code == 0 and calls == ["cosign sign", "docker run", "cosign attest"] and "::warning" not in said
    assert all(line.endswith(IMAGE) for line in (tmp_path / "calls").read_text(encoding="utf-8").splitlines())
    assert (tmp_path / "sbom.json").read_text(encoding="utf-8") == "docker output\n"
    digest = "${{ steps.published.outputs.digest || steps.push.outputs.digest }}"
    assert _signing_step()["env"]["IMAGE"] == IMAGE.replace("sha256:abc", digest)


@pytest.mark.parametrize(("fails", "calls"), [("docker", ["docker run"]), ("cosign attest", ["docker run", "cosign attest"])])
def test_without_an_sbom_the_image_is_still_signed(tmp_path, fails, calls):
    """A list that can't be made is never signed, and one the log refuses doesn't stop the release."""
    code, done, said = _sign(tmp_path, fails)
    assert code == 0 and done == ["cosign sign", *calls] and "::warning title=No signed SBOM" in said


def test_a_failed_signature_fails_the_job(tmp_path):
    """No release image goes out unsigned."""
    code, calls, _ = _sign(tmp_path, "cosign sign")
    assert code == 1 and calls == ["cosign sign"]


def test_the_sbom_comes_from_the_pinned_trivy():
    """One Trivy version for the scan and the SBOM, pinned by digest here and by sha256 there."""
    version = _jobs("security-scan.yml")["scan"]["env"]["TRIVY_VERSION"]
    assert re.fullmatch(rf"ghcr\.io/aquasecurity/trivy:{re.escape(version)}@sha256:[0-9a-f]{{64}}", _signing_step()["env"]["TRIVY"])


@pytest.mark.parametrize("name", sorted(path.name for path in WORKFLOWS.glob("*.yml")))
def test_only_the_image_job_can_sign(name):
    """id-token: write, which gets a certificate in this workflow's name, stays with the job that signs."""
    signers = [job for job, spec in _jobs(name).items() if (spec.get("permissions") or {}).get("id-token")]
    assert signers == (["publish-images"] if name == "ci.yml" else [])
