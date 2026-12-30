"""The coverage badge is drawn on the machine itself, so a network hiccup can't fail a run whose tests all passed."""

import re
from pathlib import Path
from unittest import mock

import pytest
import requests
from click.testing import CliRunner
from genbadge.main import genbadge

ROOT = Path(__file__).resolve().parents[2]
COVERAGE = (
    '<coverage lines-valid="1000" lines-covered="972" line-rate="0.972" '
    'branches-valid="0" branches-covered="0" branch-rate="0" complexity="0"></coverage>'
)


@pytest.mark.parametrize(
    "script",
    ["tests/run_suite.sh", "scripts/ci/build-and-test.sh", "scripts/ci/build-and-test.ps1", "scripts/quality/generate_badge.ps1"],
)
def test_the_badge_is_drawn_without_a_network(script, tmp_path):
    """Each script's own genbadge options, run where no site can be reached."""
    options = re.findall(r"genbadge (coverage .*?)-i ", (ROOT / script).read_text(encoding="utf-8"))
    assert len(options) == 1, f"{script} makes the badge once"
    report, badge = tmp_path / "coverage.xml", tmp_path / "coverage.svg"
    report.write_text(COVERAGE, encoding="utf-8")

    with mock.patch("requests.get", side_effect=requests.ConnectionError("no network")):
        result = CliRunner().invoke(genbadge, [*options[0].split(), "-i", str(report), "-o", str(badge)])

    assert result.exit_code == 0, result.exception
    assert "coverage: 97.20%" in badge.read_text(encoding="utf-8")
