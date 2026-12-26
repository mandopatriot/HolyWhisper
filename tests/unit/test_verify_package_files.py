"""scripts/docker/verify_package_files.py: every installed package file must be the one its package brought."""

import base64
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("verify_package_files", ROOT / "scripts" / "docker" / "verify_package_files.py")
verify = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = verify  # dataclasses looks its module up there
SPEC.loader.exec_module(verify)

LIBRARY = "nvidia/cu13/lib/libnvrtc.so.13"
OLDER = b"older" * 100
NEWER = b"newer" * 100


def _package(site, name, files):
    """A package's RECORD in ``site`` for ``files`` ({path: content})."""
    info = site / f"{name}.dist-info"
    info.mkdir(parents=True)
    rows = [f"{info.name}/RECORD,,"]
    for path, content in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
        rows.append(f"{path},sha256={digest},{len(content)}")
    (info / "RECORD").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write(site, path, content):
    (site / path).parent.mkdir(parents=True, exist_ok=True)
    (site / path).write_bytes(content)


@pytest.fixture(name="site")
def _site(tmp_path):
    """Two versions of one package that bring the same library. 13.10 is newer than 13.9, though it sorts before it as text."""
    _package(tmp_path, "nvidia_cuda_nvrtc-13.9.1", {LIBRARY: OLDER})
    _package(tmp_path, "nvidia_cuda_nvrtc-13.10.1", {LIBRARY: NEWER})
    return tmp_path


def test_the_newer_of_two_versions_passes(site, capsys):
    """The library of the newer version is the right one."""
    _write(site, LIBRARY, NEWER)
    assert verify.main([str(site)]) == 0
    assert "1 files checked, 1 of them brought in two versions, 0 removed on purpose, 0 wrong" in capsys.readouterr().out


def test_a_mixture_of_two_versions_fails(site, capsys):
    """Half of the one, half of the other: the file that crashed the image."""
    _write(site, LIBRARY, NEWER[:250] + OLDER[250:])
    assert verify.main([str(site)]) == 1
    assert f"{LIBRARY}: matches no package that brings it (nvidia_cuda_nvrtc 13.10.1)" in capsys.readouterr().err


def test_the_older_of_two_versions_fails(site, capsys):
    """An intact library, but of the version that shouldn't have won."""
    _write(site, LIBRARY, OLDER)
    assert verify.main([str(site)]) == 1
    assert f"{LIBRARY}: comes from nvidia_cuda_nvrtc 13.9.1, not from nvidia_cuda_nvrtc 13.10.1" in capsys.readouterr().err


def test_bytes_behind_the_end_of_a_library_fail(site):
    """The newer library with the rest of a longer older one behind it."""
    _write(site, LIBRARY, NEWER + b"rest")
    assert verify.main([str(site)]) == 1


def test_two_packages_with_different_files_of_one_name_fail(tmp_path, capsys):
    """Nobody can say which of two different packages is right, so it's reported even when one of them matches."""
    _package(tmp_path, "opencv_python-5.0", {"cv2/cv2.so": b"with windows"})
    _package(tmp_path, "opencv_python_headless-5.0", {"cv2/cv2.so": b"without"})
    _write(tmp_path, "cv2/cv2.so", b"without")
    assert verify.main([str(tmp_path)]) == 1
    assert "brought with different contents by opencv_python 5.0, opencv_python_headless 5.0" in capsys.readouterr().err


def test_two_packages_with_the_same_file_pass(tmp_path):
    """The same content from two packages is no conflict."""
    for name in ("one-1.0", "two-2.0"):
        _package(tmp_path, name, {"shared/__init__.py": b"# namespace\n"})
    _write(tmp_path, "shared/__init__.py", b"# namespace\n")
    assert verify.main([str(tmp_path)]) == 0


def test_a_missing_file_fails(site, capsys):
    """A file that nothing removes on purpose has to be there."""
    _package(site, "other-1.0", {"other/__init__.py": b"x"})
    _write(site, "other/__init__.py", b"x")
    assert verify.main([str(site)]) == 1
    assert f"{LIBRARY}: missing" in capsys.readouterr().err


@pytest.mark.parametrize(
    "path",
    ["torch/include/ATen/ATen.h", "torch/test/a.py", "numpy/_core/tests/a.py", "joblib/test/a.py", "pip/a.pyc", "numpy/lib/libnpymath.a"],
)
def test_what_the_strip_script_removes_may_be_missing(tmp_path, path):
    """strip_build_artifacts.sh removes these from every package."""
    _package(tmp_path, "some-1.0", {path: b"x", "some.py": b"y"})
    _write(tmp_path, "some.py", b"y")
    assert verify.main([str(tmp_path)]) == 0


def test_a_test_folder_deeper_than_the_strip_script_looks_must_be_there(tmp_path):
    """The strip script goes three folders down and no further."""
    _package(tmp_path, "some-1.0", {"a/b/c/tests/data.py": b"x", "some.py": b"y"})
    _write(tmp_path, "some.py", b"y")
    assert verify.main([str(tmp_path)]) == 1


def test_a_folder_named_as_removed_may_be_missing(site):
    """The CPU build of torch drops the nvidia folder, and says so."""
    _package(site, "some-1.0", {"some.py": b"y"})
    _write(site, "some.py", b"y")
    assert verify.main([str(site)]) == 1
    assert verify.main(["--removed", "nvidia", str(site)]) == 0


def test_a_file_named_as_changed_may_differ_but_not_be_missing(site):
    """Only the exact path that is named."""
    _package(site, "some-1.0", {"some.py": b"y"})
    _write(site, "some.py", b"y")
    assert verify.main(["--changed", LIBRARY, str(site)]) == 1
    _write(site, LIBRARY, b"symbols dropped")
    assert verify.main(["--changed", "nvidia/cu13/lib", str(site)]) == 1
    assert verify.main(["--changed", LIBRARY, str(site)]) == 0


def test_a_script_of_a_target_folder_is_found_in_its_bin(tmp_path):
    """pip install --target puts scripts into DIR/bin and still writes ../../bin into RECORD."""
    _package(tmp_path / "cpu", "onnxruntime-1.27.0", {"../../bin/onnxruntime_test": b"script"})
    _write(tmp_path / "cpu", "bin/onnxruntime_test", b"script")
    assert verify.main([str(tmp_path / "cpu")]) == 0


def test_nothing_to_check_fails(tmp_path):
    """An empty or wrong folder must not look like a clean one."""
    assert verify.main([str(tmp_path)]) == 1


def test_the_default_is_the_environment_and_the_runtimes():
    """Without a folder, the environment's own packages come first."""
    assert verify.default_sites()[0].name in ("site-packages", "dist-packages")


def test_every_target_runs_the_check():
    """Each image that ships runs it after the last step that changes packages."""
    stages = (ROOT / "Dockerfile").read_text(encoding="utf-8").split("\nFROM ")
    shipped = {stage.split("\n", 1)[0].split(" AS ")[-1]: stage for stage in stages if "\nCMD " in stage}
    assert set(shipped) == {"cpu", "intel", "nvidia", "nvidia-intel", "full"}
    for name, stage in shipped.items():
        steps = [line for line in stage.splitlines() if "/usr/local/build/" in line]
        assert "verify_package_files.py" in steps[-1], name


def test_poetry_installs_one_after_the_other():
    """With two workers, two versions of a package write the same file at once."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert text.count("poetry install ") == text.count("POETRY_INSTALLER_MAX_WORKERS=1 ") == 2


def test_a_file_dropped_on_purpose(tmp_path, capsys):
    """--gone names one file. It must be missing, and a package must bring it."""
    plugin = "openvino/libs/libopenvino_intel_gpu_plugin.so"
    _package(tmp_path, "openvino-2026.5.1", {plugin: b"gpu", "openvino/libs/libopenvino.so": b"main"})
    _write(tmp_path, "openvino/libs/libopenvino.so", b"main")
    assert verify.main([str(tmp_path)]) == 1
    assert f"{plugin}: missing" in capsys.readouterr().err
    assert verify.main(["--gone", plugin, str(tmp_path)]) == 0
    assert "1 files checked, 0 of them brought in two versions, 1 removed on purpose, 0 wrong" in capsys.readouterr().out
    assert verify.main(["--gone", plugin, "--gone", "openvino/libs/typo.so", str(tmp_path)]) == 1
    assert "openvino/libs/typo.so: named here, but no package file is missing there" in capsys.readouterr().err
    _write(tmp_path, plugin, b"gpu")
    assert verify.main(["--gone", plugin, str(tmp_path)]) == 1
    assert f"{plugin}: still there, though it should be dropped" in capsys.readouterr().err


def test_a_dropped_copy_needs_the_same_contents_beside_it(tmp_path, capsys):
    """--copies allows a missing file only while another in its folder holds what it held."""
    folder = "onnxruntime/capi"
    files = {f"{folder}/libopenvino.so": b"main", f"{folder}/libopenvino.so.2541": b"main", f"{folder}/other.so": b"other"}
    _package(tmp_path, "onnxruntime_openvino-1.24.0", files)
    _write(tmp_path, f"{folder}/libopenvino.so.2541", b"main")
    _write(tmp_path, f"{folder}/other.so", b"other")
    assert verify.main([str(tmp_path)]) == 1
    capsys.readouterr()
    assert verify.main(["--copies", folder, str(tmp_path)]) == 0
    assert "1 removed on purpose, 0 wrong" in capsys.readouterr().out
    (tmp_path / folder / "other.so").unlink()
    assert verify.main(["--copies", folder, str(tmp_path)]) == 1
    assert f"{folder}/other.so: missing" in capsys.readouterr().err
    (tmp_path / folder / "libopenvino.so.2541").unlink()
    assert verify.main(["--copies", folder, str(tmp_path)]) == 1
    assert f"{folder}/libopenvino.so.2541: missing" in capsys.readouterr().err


def test_torch_programs(tmp_path, capsys):
    """strip_build_artifacts.sh removes torch's programs but one, and that one may not be missing."""
    _package(tmp_path, "torch-2.13.0", {"torch/bin/protoc": b"p", "torch/bin/torch_shm_manager": b"shm", "torch/version.py": b"v"})
    _write(tmp_path, "torch/version.py", b"v")
    assert verify.main([str(tmp_path)]) == 1
    errors = capsys.readouterr().err
    assert "torch/bin/torch_shm_manager: missing" in errors
    assert "protoc" not in errors
