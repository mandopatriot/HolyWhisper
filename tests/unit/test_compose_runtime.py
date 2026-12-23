"""Regression checks for restart-safe Compose runtime settings."""

from pathlib import Path

import yaml

from modules.core import config_short_first

COMPOSE_PATH = Path(__file__).parents[2] / "docker-compose.yml"


def _service():
    return yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))["services"]["whisper-pro-asr"]


def _env():
    raw = _service()["environment"]
    if isinstance(raw, dict):
        return raw
    out = {}
    for item in raw:
        key, _, value = str(item).partition("=")
        out[key] = value
    return out


def test_tmpfs_mounts_remain_writable_after_compose_restart():
    """Compose must remount transient directories writable by the service user.

    ``mode=1777`` is mandatory: ``size=2G`` alone remounts as root:root 755 after
    ``docker compose restart``, and every Bazarr upload then fails to materialize
    as ``No audio source provided`` (NUC Portainer outage 2026-11-17).
    """
    assert "/tmp/whisper:size=2G,mode=1777" in _service()["tmpfs"]


def test_no_jit_cache_is_left_on_tmpfs():
    """A compiled-kernel cache on a RAM disk is recompiled on every restart.

    /tmp/numba-cache used to be a tmpfs mount, filed under SSD write protection. That
    trade is backwards for a JIT cache: it is written once and read forever, so putting
    it on a RAM disk pays the compile cost again on every restart to avoid a few MB of
    writes.
    """
    for mount in _service()["tmpfs"]:
        assert "cache" not in str(mount).lower(), f"{mount} puts a cache on tmpfs"


def test_every_kernel_cache_lands_in_the_persistent_volume():
    """Kernel/JIT caches must sit under the bind-mounted model_cache, not in the container.

    Anything else is silently rebuilt whenever the container is recreated, with no error
    and no log line -- only a first request that is an order of magnitude slower.
    """
    env = _env()
    cache_vars = [
        "XDG_CACHE_HOME",  # Intel neo_compiler_cache, ze_intel_npu_cache, torch
        "NEO_CACHE_DIR",
        "cl_cache_dir",
        "CUDA_CACHE_PATH",
        "TRITON_CACHE_DIR",
        "NUMBA_CACHE_DIR",
    ]
    for var in cache_vars:
        assert var in env, f"{var} is not set; its cache would land in the container"
        assert env[var].startswith("/app/model_cache/"), f"{var}={env[var]} is not persistent"


def test_build_cache_export_is_not_max():
    """mode=max exports every intermediate layer of every stage.

    On a validation host that reached 95GB and filled the root filesystem to zero bytes,
    after which the build failed with "no space left on device" while still leaving a
    plausible-looking image behind.
    """
    cache_to = " ".join(str(entry) for entry in _service()["build"]["cache_to"])
    assert "mode=max" not in cache_to
    assert "BUILDX_CACHE_MODE:-min" in cache_to


def test_model_settings_reach_the_container_from_the_environment():
    """remote_validate.sh --env ASR_MODEL=... used to be silently ignored: the value was hardcoded."""
    env = _env()
    # Empty, so a CPU host can get the turbo default; any value set is an explicit choice.
    assert env["ASR_MODEL"] == "${ASR_MODEL:-}"
    assert env["ASR_COMPUTE_TYPE"] == "${ASR_COMPUTE_TYPE:-AUTO}"
    assert env["MAX_NPU_UNITS"] == "${MAX_NPU_UNITS:-1}"


def test_the_settings_people_change_most_reach_the_container():
    """README names CENTER_CHANNEL and VAD_SPEECH_PAD_MS, and a value for either in .env used to do nothing."""
    env = _env()
    assert env["CENTER_CHANNEL"] == "${CENTER_CHANNEL:-true}"
    # Empty, so each engine keeps its own default (400 or 500 ms).
    assert env["VAD_SPEECH_PAD_MS"] == "${VAD_SPEECH_PAD_MS:-}"
    assert env["MODEL_IDLE_TIMEOUT"] == "${MODEL_IDLE_TIMEOUT:-300}"


def test_the_new_switches_reach_the_container():
    """A value in .env for one of these does nothing without its line. The defaults are the code's."""
    env = _env()
    # Empty, so the code's default applies: all the rules.
    assert env["SUBTITLE_READABILITY"] == "${SUBTITLE_READABILITY:-}"
    assert env["SHORT_REQUESTS_FIRST"] == f"${{SHORT_REQUESTS_FIRST:-{config_short_first.SHORT_REQUESTS_FIRST}}}"
    assert env["SHORT_REQUEST_MAX_SEC"] == f"${{SHORT_REQUEST_MAX_SEC:-{config_short_first.SHORT_REQUEST_MAX_SEC:.0f}}}"
    assert env["OPEN_PORT_FIRST"] == "${OPEN_PORT_FIRST:-false}"


def test_the_bundled_thread_counts_do_not_warn_at_startup():
    """config.py warns when preprocessing plus FFmpeg threads exceed CPU_CORE_LIMIT by more than 2."""
    env = _env()
    assert int(env["ASR_PREPROCESS_THREADS"]) + int(env["FFMPEG_THREADS"]) <= int(env["CPU_CORE_LIMIT"]) + 2


def test_ffmpeg_decodes_without_a_hardware_target():
    """Only the audio is decoded, and a target the host lacks buys nothing."""
    assert _env()["FFMPEG_HWACCEL"] == "${FFMPEG_HWACCEL:-none}"


def test_nemo_settings_are_forwarded_with_the_code_defaults():
    """Each NEMO_* setting reaches the container, defaulting to what config_nemo defaults to."""
    env = _env()
    assert env["NEMO_MODEL"] == "${NEMO_MODEL:-}"
    assert env["NEMO_QUANTIZATION"] == "${NEMO_QUANTIZATION:-AUTO}"
    assert env["NEMO_MAX_CHUNK_SEC"] == "${NEMO_MAX_CHUNK_SEC:-20}"
    assert env["NEMO_BATCH_SIZE"] == "${NEMO_BATCH_SIZE:-4}"
    assert env["NEMO_COMPANION_DEVICE"] == "${NEMO_COMPANION_DEVICE:-AUTO}"
    assert env["NEMO_GPU_MEM_LIMIT_MB"] == "${NEMO_GPU_MEM_LIMIT_MB:-0}"


def test_the_cpu_target_honours_the_requested_engine():
    """compose/docker-compose.cpu.yml hardcoded AUTO, so --engine PARAKEET never reached a CPU run."""
    override = yaml.safe_load((COMPOSE_PATH.parent / "compose/docker-compose.cpu.yml").read_text(encoding="utf-8"))
    assert "ASR_ENGINE=${ASR_ENGINE:-AUTO}" in override["services"]["whisper-pro-asr"]["environment"]


def test_both_api_key_names_reach_the_container():
    """WHISPER_API_KEY is forwarded too, so the documented fallback works under compose."""
    env = _env()
    assert env["API_KEY"] == "${API_KEY:-}"
    assert env["WHISPER_API_KEY"] == "${WHISPER_API_KEY:-}"
    assert env["ADMIN_API_KEY"] == "${ADMIN_API_KEY:-}"


def test_the_image_defaults_are_not_named_in_compose():
    """Each image sets these four; any compose line naming one replaces the image's value.

    Even a bare ``- ASR_ENGINE`` with nothing set on the host reaches Docker as an unset variable,
    which drops the image's ENV (checked with docker compose v5.8.1). So they stay commented out.
    """
    env = _env()
    for name in ("ASR_ENGINE", "ASR_DEVICE", "INTEL_WORD_TIMESTAMPS", "ENABLE_VOCAL_SEPARATION"):
        assert name not in env, name


def test_compose_keeps_the_images_libva_driver():
    """An empty default replaced the driver the image sets with nothing."""
    image = (COMPOSE_PATH.parent / "docker" / "base.Dockerfile").read_text(encoding="utf-8")
    driver = _env()["LIBVA_DRIVER_NAME"].removeprefix("${LIBVA_DRIVER_NAME:-").removesuffix("}")
    assert driver
    assert f"LIBVA_DRIVER_NAME={driver} " in image


def test_validation_runs_still_get_their_flags():
    """remote_validate.sh layers the validate override right after the base file, so --device,
    --engine and --separation reach the container (the base file leaves them to the image) while
    a target override, layered after it, still wins."""
    root = COMPOSE_PATH.parent
    override = yaml.safe_load((root / "compose" / "docker-compose.validate.yml").read_text(encoding="utf-8"))
    forwarded = {str(item).partition("=")[0] for item in override["services"]["whisper-pro-asr"]["environment"]}
    assert forwarded == {"ASR_ENGINE", "ASR_DEVICE", "INTEL_WORD_TIMESTAMPS", "ENABLE_VOCAL_SEPARATION"}
    script = (root / "scripts" / "remote_validate.sh").read_text(encoding="utf-8")
    assert 'COMPOSE_FILES="-f docker-compose.yml -f compose/docker-compose.validate.yml -f compose/' in script


def test_the_service_runs_as_puid_pgid_not_a_fixed_user():
    """The entrypoint drops to PUID:PGID; a user: line would bypass it (and the GPU groups)."""
    assert "user" not in _service()
    env = _env()
    assert env["PUID"] == "${USER_ID:-1000}"
    assert env["PGID"] == "${GROUP_ID:-1000}"
