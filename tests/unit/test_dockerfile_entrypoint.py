"""Every published image starts through the privilege-dropping entrypoint.

The final stages end on USER root (hadolint's DL3002 is ignored for that, .config/.hadolint.yaml),
which is safe only because scripts/docker/entrypoint.sh drops to PUID:PGID before Python starts.
So each target CI publishes must end on that ENTRYPOINT, with nothing after it changing the user.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINT = 'ENTRYPOINT ["/usr/local/bin/holywhisper-entrypoint"]'


def _stages() -> dict:
    """Each Dockerfile stage's instructions (comments and blank lines dropped), by stage name."""
    stages, current = {}, None
    for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
        match = re.match(r"FROM \S+ AS (\S+)$", line)
        if match:
            current = stages.setdefault(match.group(1), [])
        elif current is not None and line.strip() and not line.lstrip().startswith("#"):
            current.append(line.strip())
    return stages


def _published_targets() -> list:
    """The targets CI pushes (the publish job's matrix)."""
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    return workflow["jobs"]["publish-images"]["strategy"]["matrix"]["target"]


def test_every_published_target_ends_on_the_entrypoint():
    """The ENTRYPOINT is set in the stage itself, and no USER follows it."""
    stages = _stages()
    targets = _published_targets()
    assert len(targets) == 7, targets
    for target in targets:
        lines = stages[target]
        assert ENTRYPOINT in lines, f"{target} doesn't set the entrypoint"
        after = lines[lines.index(ENTRYPOINT) + 1 :]
        assert not [line for line in after if line.startswith(("USER", "ENTRYPOINT"))], f"{target} changes the user after it"
        users = [line for line in lines[: lines.index(ENTRYPOINT)] if line.startswith("USER")]
        assert users and users[-1] == "USER root", f"{target} must reach the entrypoint as root"


def test_the_base_installs_the_entrypoint_and_checks_setpriv():
    """The script is installed executable, and a missing setpriv fails the build."""
    base = _stages()["base"]
    assert "COPY --chmod=0755 scripts/docker/entrypoint.sh /usr/local/bin/holywhisper-entrypoint" in base
    assert "RUN /usr/bin/setpriv --version" in base


def test_hadolint_ignores_only_dl3002():
    """The one ignored rule is the documented one, so the ignore can't quietly grow."""
    config = yaml.safe_load((ROOT / ".config" / ".hadolint.yaml").read_text(encoding="utf-8"))
    assert config == {"ignored": ["DL3002"]}
