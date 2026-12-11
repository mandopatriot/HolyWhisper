"""scripts/docker/verify_openvino_versions.py: the build fails when the imported OpenVINO is not the pinned one."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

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
