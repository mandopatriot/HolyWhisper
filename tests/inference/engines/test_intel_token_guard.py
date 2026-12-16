"""intel_token_guard: the per-chunk cap and the rebuild between chunks, with fake memory readings."""

from types import SimpleNamespace

import pytest

from modules.core import config_intel
from modules.inference.engines import intel_engine, intel_token_guard, intel_tokens


@pytest.fixture(name="readings")
def _readings(monkeypatch):
    """A fake GPU reading sequence and a 5784 MiB discrete card (the A380), guard in ``speed`` mode."""
    values = []
    monkeypatch.setattr(intel_token_guard.gpu_memory, "own_gpu_memory_mb", lambda: values.pop(0) if values else None)
    monkeypatch.setattr(intel_token_guard.gpu_memory, "device_total_mb", lambda device: 5784.0)
    monkeypatch.setattr(intel_token_guard.gpu_memory, "device_is_integrated", lambda device: False)
    monkeypatch.setattr(config_intel, "INTEL_TOKEN_GUARD", "speed")
    monkeypatch.setattr(config_intel, "INTEL_MAX_NEW_TOKENS_EN", None)
    monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_LIMIT_MB", None)
    return values


def _engine():
    rebuilt = []
    engine = SimpleNamespace(device="GPU", model_path="/m", requested_tokens=None, pipeline=object())

    def rebuild():
        """A rebuild that works: a new pipeline."""
        rebuilt.append(True)
        engine.pipeline = object()

    engine.rebuild_pipeline = rebuild
    return engine, rebuilt


@pytest.mark.parametrize(
    "case",
    [  # mode, word timestamps, language, device, INTEL_MAX_NEW_TOKENS_EN, the request's own cap, applies
        ("speed", True, "<|en|>", "GPU", None, None, True),
        ("bounded", True, "en", "GPU.0", None, None, True),
        ("off", True, "<|en|>", "GPU", None, None, False),
        ("speed", False, "<|en|>", "GPU", None, None, False),  # no word timestamps: nothing held
        ("speed", True, "<|fr|>", "GPU", None, None, False),  # other languages keep INTEL_MAX_NEW_TOKENS
        ("speed", True, "<|en|>", "CPU", None, None, False),
        ("speed", True, "<|en|>", "GPU", 300, None, False),  # a set INTEL_MAX_NEW_TOKENS_EN wins
        ("speed", True, "<|en|>", "GPU", None, 300, False),  # so does a request's own value
        ("speed", True, None, "GPU", None, None, False),  # auto-detected: no language at the start
    ],
)
def test_when_the_guard_applies(monkeypatch, case):
    """Only English word-timestamp requests on a GPU whose cap comes from the default."""
    mode, words, language, device, env, requested, applies = case
    monkeypatch.setattr(config_intel, "INTEL_TOKEN_GUARD", mode)
    monkeypatch.setattr(config_intel, "INTEL_MAX_NEW_TOKENS_EN", env)
    engine = SimpleNamespace(device=device, requested_tokens=requested)
    assert intel_token_guard.applies(engine, SimpleNamespace(language=language, word_timestamps=words), words) is applies


def test_word_timestamps_asked_for_but_not_decoded_leave_it_off(readings):
    """INTEL_WORD_TIMESTAMPS=false: the request asks for words, the config doesn't decode them, nothing is held."""
    engine = SimpleNamespace(device="GPU", requested_tokens=None)
    assert intel_token_guard.applies(engine, SimpleNamespace(language="<|en|>", word_timestamps=False), True) is False


@pytest.mark.parametrize(
    ("mode", "card", "reading", "cap"),
    [
        ("speed", 5784, 5600, 448),  # speed: always 448, a rebuild bounds any spill
        ("bounded", 5784, 4200, 224),  # the A380: 1584 MiB free is under the 1600 a loop needs
        ("bounded", 7800, 4300, 448),  # an 8 GB card has room
        ("bounded", None, 4300, 224),  # unknown card: the safe cap
        ("bounded", 7800, None, 224),  # no reading: the safe cap
    ],
)
def test_the_cap_per_chunk(monkeypatch, mode, card, reading, cap):
    """``bounded`` keeps 448 only with room for a looping window."""
    monkeypatch.setattr(config_intel, "INTEL_TOKEN_GUARD", mode)
    assert intel_token_guard.chunk_cap(card, reading) == cap


def test_a_chunk_ending_over_the_limit_rebuilds_before_the_next(readings):
    """5500 MiB is the A380's limit (card 5784 - 284 headroom): over it, the pipeline is rebuilt once."""
    engine, rebuilt = _engine()
    request = intel_token_guard.Guard(engine)
    config = SimpleNamespace(max_new_tokens=224, language="<|en|>")
    readings.extend([4800, 6670, 4300])  # before chunk 1, after it, after the rebuild
    request.before_chunk(config, (1, 3))
    request.after_chunk((1, 3))
    assert config.max_new_tokens == 448 and rebuilt == [True] and request.rebuilds == 1
    assert request.low == 4300


def test_a_worker_already_at_the_limit_is_not_rebuilt_every_chunk(readings):
    """The recycle's growth floor: 5600 after a chunk that started at 5500 is over the limit but not 256 MiB up."""
    engine, rebuilt = _engine()
    request = intel_token_guard.Guard(engine)
    readings.extend([5500, 5600])
    request.before_chunk(SimpleNamespace(max_new_tokens=224), (1, 3))
    request.after_chunk((1, 3))
    assert not rebuilt


def test_with_the_recycle_off_nothing_is_rebuilt(readings, monkeypatch):
    """INTEL_WORKER_GPU_MEM_LIMIT_MB=0 turns the recycle off, and the guard's rebuild with it."""
    monkeypatch.setattr(config_intel, "INTEL_WORKER_GPU_MEM_LIMIT_MB", 0)
    engine, rebuilt = _engine()
    request = intel_token_guard.Guard(engine)
    readings.extend([4300, 6670])
    request.before_chunk(SimpleNamespace(max_new_tokens=224), (1, 3))
    request.after_chunk((1, 3))
    assert request.limit == 0 and not rebuilt


def test_under_the_limit_or_after_the_last_chunk_nothing_is_rebuilt(readings):
    """A reading under the limit, or the last chunk (the request is ending), leaves the pipeline."""
    engine, rebuilt = _engine()
    request = intel_token_guard.Guard(engine)
    readings.extend([5151, 6670])
    request.after_chunk((1, 3))
    request.after_chunk((3, 3))
    assert not rebuilt


def test_each_chunk_logs_gpu_and_host_memory(readings, caplog):
    """The cap, the GPU reading of the card, RSS and the host's available memory and swap."""
    engine, _ = _engine()
    readings.append(4800)
    with caplog.at_level("INFO"):
        intel_token_guard.Guard(engine).before_chunk(SimpleNamespace(max_new_tokens=224), (2, 5))
    line = [r.getMessage() for r in caplog.records if "Token guard" in r.getMessage()][0]
    assert "chunk 2/5: max_new_tokens 448, GPU 4800 MiB of 5784" in line
    assert "RSS " in line and "host available " in line and "swap used " in line


def test_an_inactive_guard_changes_nothing(monkeypatch):
    """Off: the cap intel_tokens set stays, and nothing is rebuilt."""
    monkeypatch.setattr(config_intel, "INTEL_TOKEN_GUARD", "off")
    engine, rebuilt = _engine()
    config = SimpleNamespace(max_new_tokens=224, language="<|en|>")
    inactive = intel_tokens.guard_for(engine, config, True)
    inactive.before_chunk(config, (1, 2))
    inactive.after_chunk((1, 2))
    assert config.max_new_tokens == 224 and not rebuilt


def test_host_memory_reads_proc_files(tmp_path, monkeypatch):
    """VmRSS from the process's status; MemAvailable and swap from meminfo; an unreadable value is logged as ``?``."""
    status, meminfo = tmp_path / "status", tmp_path / "meminfo"
    status.write_text("Name: python\nVmRSS:\t 1572864 kB\n", encoding="ascii")
    meminfo.write_text("MemAvailable:   52428800 kB\nSwapTotal: 8388608 kB\nSwapFree: 2097152 kB\n", encoding="ascii")
    monkeypatch.setattr(intel_token_guard, "STATUS", str(status))
    monkeypatch.setattr(intel_token_guard, "MEMINFO", str(meminfo))
    assert intel_token_guard.host_memory() == "RSS 1536 MiB, host available 51200 MiB, swap used 6144 MiB"
    monkeypatch.setattr(intel_token_guard, "MEMINFO", str(tmp_path / "missing"))
    assert intel_token_guard.host_memory().endswith("host available ? MiB, swap used ? MiB")


def test_the_chunk_loop_calls_the_guard_around_each_chunk(monkeypatch):
    """intel_engine: before each chunk the guard sets its cap, after it the guard may rebuild."""
    calls = []

    class Recorder:
        """Records the guard's calls."""

        def before_chunk(self, gen_config, chunk):
            """Before a chunk."""
            calls.append(("before", chunk))

        def after_chunk(self, chunk):
            """After a chunk."""
            calls.append(("after", chunk))

    monkeypatch.setattr(intel_tokens, "guard_for", lambda engine, gen_config, words: Recorder())
    engine = intel_engine.IntelWhisperEngine.__new__(intel_engine.IntelWhisperEngine)

    def chunk(*args, **kwargs):
        """Decode nothing; note the chunk."""
        calls.append(("decode", args[1][:2]))
        yield from ()

    monkeypatch.setattr(engine, "_transcribe_chunk", chunk, raising=False)
    audio = [0.1] * 32000
    generator = engine._build_segment_generator(
        audio, [0.0, 1.0, 2.0], 2, gen_config=SimpleNamespace(), info=SimpleNamespace(language="en"), language="en", word_timestamps=True
    )
    assert not list(generator)
    first, second = (1, 2), (2, 2)
    assert calls == [("before", first), ("decode", first), ("after", first), ("before", second), ("decode", second), ("after", second)]


def test_a_failed_rebuild_in_the_api_process_raises(readings, monkeypatch):
    """Isolation off: the error is raised (the engine has no pipeline); nothing exits."""
    monkeypatch.setattr(intel_token_guard.config_helpers, "is_worker_context", lambda: False)
    engine, _ = _engine()

    def fail():
        """A GPU out of memory while loading."""
        raise RuntimeError("CL_OUT_OF_RESOURCES")

    engine.rebuild_pipeline = fail
    readings.extend([6670])
    with pytest.raises(RuntimeError, match="could not be rebuilt between chunks: RuntimeError: CL_OUT_OF_RESOURCES"):
        intel_token_guard.Guard(engine).after_chunk((1, 3))


def test_a_load_that_leaves_no_pipeline_in_a_worker_ends_the_worker(readings, monkeypatch, caplog):
    """In a worker the process exits, so its parent restarts it and the request takes the died-worker path."""
    monkeypatch.setattr(intel_token_guard.config_helpers, "is_worker_context", lambda: True)
    exits = []

    def fake_exit(code):
        """Stand in for os._exit."""
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(intel_token_guard.os, "_exit", fake_exit)
    engine, _ = _engine()
    engine.rebuild_pipeline = lambda: None  # a rebuild that returns without installing a pipeline
    readings.extend([6670])
    with caplog.at_level("ERROR"), pytest.raises(SystemExit):
        intel_token_guard.Guard(engine).after_chunk((1, 3))
    assert exits == [intel_token_guard.REBUILD_FAILED_EXIT]
    assert "the load left no pipeline" in caplog.text
