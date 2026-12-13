"""own_gpu_memory_mb: the GPU memory this process's DRM clients hold, from fdinfo."""

from modules.inference.engines import gpu_memory


def _fdinfo(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")


def test_an_i915_client_sums_its_regions(tmp_path):
    text = "pos: 0\ndrm-driver: i915\ndrm-client-id: 12\n"
    text += "drm-total-local0: 3145728 KiB\ndrm-total-system0: 1024 KiB\ndrm-resident-local0: 3000000 KiB\n"
    _fdinfo(tmp_path, "7", text)
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) == 3073.0


def test_a_client_seen_through_two_descriptors_counts_once(tmp_path):
    text = "drm-driver: xe\ndrm-client-id: 4\ndrm-total-vram0: 2048 MiB\ndrm-total-gtt: 512 MiB\n"
    _fdinfo(tmp_path, "5", text)
    _fdinfo(tmp_path, "6", text)
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) == 2560.0


def test_two_clients_add_up(tmp_path):
    _fdinfo(tmp_path, "5", "drm-driver: i915\ndrm-client-id: 1\ndrm-total-local0: 1 GiB\n")
    _fdinfo(tmp_path, "6", "drm-driver: i915\ndrm-client-id: 2\ndrm-total-local0: 1048576 KiB\n")
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) == 2048.0


def test_no_drm_client_reads_as_unknown(tmp_path):
    _fdinfo(tmp_path, "0", "pos: 0\nflags: 02\n")
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) is None


def test_a_missing_directory_reads_as_unknown(tmp_path):
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path / "absent")) is None


def test_unparsable_amounts_count_as_nothing(tmp_path):
    _fdinfo(tmp_path, "5", "drm-driver: i915\ndrm-client-id: 1\ndrm-total-local0: lots\ndrm-total-system0: 1048576 KiB\n")
    assert gpu_memory.own_gpu_memory_mb(str(tmp_path)) == 1024.0
