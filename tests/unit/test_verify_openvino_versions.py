"""scripts/docker/verify_openvino_versions.py: the build fails when the imported OpenVINO is not the pinned one."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "docker" / "verify_openvino_versions.py"
_SPEC = importlib.util.spec_from_file_location("verify_openvino_versions", _PATH)
verify = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify)


def _check(imported: dict, installed: dict):
    modules = {name: SimpleNamespace(__version__=version, __file__=f"/x/{name}/__init__.py") for name, version in imported.items()}
    return verify.mismatches(import_module=modules.__getitem__, dist_version=installed.__getitem__)


def test_matching_versions_pass():
    """The runtime's build strings start with the wheel versions: no problem."""
    imported = {"openvino": "2026.5.1-23000-abc", "openvino_genai": "2026.5.1.0-3300-def", "openvino_tokenizers": "2026.5.1.0-763-ghi"}
    installed = {"openvino": "2026.5.1", "openvino-genai": "2026.5.1.0", "openvino-tokenizers": "2026.5.1.0"}
    assert not _check(imported, installed)


def test_the_89103ae_shadowing_is_caught():
    """The base's 2026.3.1 shadowing pinned 2026.5.1 wheels fails for openvino and openvino-genai."""
    imported = {
        "openvino": "2026.3.1-22476-759c5a6ab8c",
        "openvino_genai": "2026.3.1.0-3290-56d9685302d",
        "openvino_tokenizers": "2026.5.1.0-763",
    }
    installed = {"openvino": "2026.5.1", "openvino-genai": "2026.5.1.0", "openvino-tokenizers": "2026.5.1.0"}
    problems = _check(imported, installed)
    assert [line.split(":")[0] for line in problems] == ["openvino", "openvino_genai"]
    assert "2026.3.1" in problems[0] and "2026.5.1" in problems[0]


def test_a_module_without_a_version_is_a_mismatch():
    """A package that reports no version cannot be trusted to be the pinned one."""
    problems = _check(
        {"openvino": "", "openvino_genai": "1", "openvino_tokenizers": "1"},
        {"openvino": "1", "openvino-genai": "1", "openvino-tokenizers": "1"},
    )
    assert problems and "no version" in problems[0]


def test_main_returns_nonzero_on_a_mismatch(monkeypatch, capsys):
    """The build step exits 1 and names the problem."""
    monkeypatch.setattr(verify, "mismatches", lambda: ["openvino: imports 2026.3.1 from /x, pip installed 2026.5.1"])
    assert verify.main() == 1
    assert "pip installed 2026.5.1" in capsys.readouterr().err


def test_main_returns_zero_when_everything_matches(monkeypatch, capsys):
    """A clean image passes the build step."""
    monkeypatch.setattr(verify, "mismatches", lambda: [])
    assert verify.main() == 0
    assert "match" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("imported", "installed", "same"),
    [
        ("2026.5.1", "2026.5.1", True),
        ("2026.5.1-23000-abc", "2026.5.1", True),
        ("2026.5.10", "2026.5.1", False),
        ("2026.5.1.1", "2026.5.1", False),
        ("x", "", False),
    ],
)
def test_same_release_needs_an_exact_version_or_a_build_suffix(imported, installed, same):
    """A shared prefix is not enough: 2026.5.10 is not 2026.5.1."""
    assert verify.same_release(imported, installed) is same


def test_installed_version_is_read_from_the_venv_site_packages_only(monkeypatch):
    """The wheel's metadata comes from this interpreter's purelib, not from whatever is first on sys.path."""
    seen = {}

    def distributions(name, path):
        seen.update(name=name, path=path)
        return iter([SimpleNamespace(version="2026.5.1")])

    monkeypatch.setattr(verify.importlib.metadata, "distributions", distributions)
    monkeypatch.setattr(verify.sysconfig, "get_paths", lambda: {"purelib": "/opt/venv/lib/python3.12/site-packages"})
    assert verify.installed_wheel_version("openvino") == "2026.5.1"
    assert seen == {"name": "openvino", "path": ["/opt/venv/lib/python3.12/site-packages"]}


def test_a_wheel_missing_from_the_venv_is_a_mismatch(monkeypatch):
    """No wheel in the venv means nothing to match."""
    monkeypatch.setattr(verify.importlib.metadata, "distributions", lambda name, path: iter([]))
    assert verify.installed_wheel_version("openvino") == ""
    modules = {name: SimpleNamespace(__version__="2026.5.1", __file__="/x") for name, _ in verify.PACKAGES}
    problems = verify.mismatches(import_module=modules.__getitem__)
    assert len(problems) == len(verify.PACKAGES)
    assert all("pip installed " in line for line in problems)
