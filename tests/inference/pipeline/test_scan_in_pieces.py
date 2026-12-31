"""The speech scan in pieces gives what faster-whisper's own scan gives in one go, and that one stays for everything else."""

import logging
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.inference.pipeline import scan_in_pieces, vad

_BATCH = 4


class _Session:
    """A detector whose values depend on every sample it gets, their place, and all it heard before."""

    def run(self, _names, given):
        """As ONNX Runtime's: the values, and what it remembers."""
        values, memory = [], float(given["h"][0, 0, 0])
        for window in given["input"]:
            memory = memory * 0.5 + float(window @ np.arange(1, len(window) + 1))
            values.append([memory])
        return np.array(values), np.full_like(given["h"], memory, dtype=np.float64), given["c"] + 1


def _library():
    """faster-whisper's detector: every window hears the end of the one before it, and the film's last samples are silenced."""

    class SileroVADModel:
        """Its class, new for each test, because the product changes it."""

        session = _Session()
        whole = 0

        def __call__(self, audio, at_once=_BATCH):
            type(self).whole += 1
            windows = audio.copy().reshape(-1, 512)
            windows[-1, -64:] = 0
            heard = np.concatenate([np.roll(windows[:, -64:], 1, 0), windows], 1)
            memory, found = np.zeros((1, 1, 128)), []
            for part in np.split(heard, range(at_once, len(heard), at_once)):
                values, memory, _ = self.session.run(None, {"input": part, "h": memory, "c": memory})
                found.append(values)
            return np.concatenate(found)

    model = SileroVADModel()
    return SimpleNamespace(SileroVADModel=SileroVADModel, get_vad_model=lambda: model)


def _reader(sound, block):
    """faster-whisper's reading of a file, which gives blocks of ``block`` samples."""
    parts = np.split(sound, range(block, len(sound), block))
    frames = [SimpleNamespace(to_ndarray=lambda part=part: part[None]) for part in parts]
    container = mock.MagicMock()
    container.__enter__.return_value.decode.return_value = frames
    return SimpleNamespace(
        av=mock.Mock(open=mock.Mock(return_value=container)),
        _ignore_invalid_frames=iter,
        _group_frames=lambda grouped, _samples: grouped,
        _resample_frames=lambda resampled, _resampler: resampled,
    )


@pytest.fixture(autouse=True)
def fixture_short_pieces(monkeypatch):
    """Four windows in a piece, so a short sound has several."""
    monkeypatch.setattr(scan_in_pieces, "_AT_ONCE", _BATCH)


@pytest.mark.parametrize("block", [700, 5000, 100000])
@pytest.mark.parametrize("length", [1, 511, 512, 513, 2047, 2048, 2049, 4096, 9 * 512 + 460, 9 * 512 - 10, 20000])
def test_the_values_are_those_of_the_whole_sound(length, block):
    """Whatever the film's length and the size of the blocks: a piece's edge is nowhere in the values."""
    sound = np.random.default_rng(length).integers(-30000, 30000, length).astype(np.int16)
    library = _library()
    film = scan_in_pieces.hear(library, _reader(sound, block), "/film.wav")
    assert (len(film), library.SileroVADModel.whole) == (length, 0)

    padded = np.pad(sound.astype(np.float32) / 32768.0, (0, 512 - length % 512))
    np.testing.assert_array_equal(film.values, _library().get_vad_model()(padded))


def test_the_librarys_rules_get_the_values_that_are_there():
    """They ask for the length, for a copy with silence behind it, and then the detector for that copy."""
    library = _library()
    film = scan_in_pieces.hear(library, _reader(np.ones(1000, np.int16), 300), "/film.wav")
    copy = np.pad(film, (0, 512 - film.shape[0] % 512))
    assert (len(film), len(copy)) == (1000, 1024)
    assert library.get_vad_model()(copy) is film.values
    with pytest.raises(TypeError):
        np.concatenate([film, film])


def test_a_sound_in_memory_goes_the_old_way():
    """The decode's own scan hands over all samples, and gets the library's own answer. The class is changed only once."""
    library = _library()
    for _ in range(2):
        scan_in_pieces.hear(library, _reader(np.ones(600, np.int16), 600), "/film.wav")
    sound = np.ones(1024, np.float32)
    np.testing.assert_array_equal(library.get_vad_model()(sound, at_once=1), _library().get_vad_model()(sound))
    assert library.SileroVADModel.whole == 1


def _scan(monkeypatch, detector, reader, whole):
    monkeypatch.setattr(vad, "fw_vad", detector)
    monkeypatch.setattr(vad, "fw_audio", reader)
    rules = mock.Mock(return_value=[{"start": 16000, "end": 32000}])
    monkeypatch.setattr(vad, "lazy_import_vad", lambda: (rules, mock.Mock(), whole))
    return rules


def test_the_servers_scan_never_holds_the_film(monkeypatch):
    """The rules get the stand-in, and nothing reads the whole sound."""
    whole = mock.Mock()
    rules = _scan(monkeypatch, _library(), _reader(np.ones(40000, np.int16), 5000), whole)
    assert vad.get_speech_timestamps_from_path("/film.wav") == [{"start": 1.0, "end": 2.0}]
    assert isinstance(rules.call_args.args[0], scan_in_pieces.Film)
    whole.assert_not_called()


@pytest.mark.parametrize("sound", [np.empty(0, np.int16), None])
def test_what_doesnt_work_in_pieces_is_scanned_in_one_go(monkeypatch, caplog, sound):
    """No sound in it, or a faster-whisper that reads its files in another way: the log says so and the scan goes on."""
    whole = mock.Mock(return_value=[0.0])
    rules = _scan(monkeypatch, _library(), SimpleNamespace() if sound is None else _reader(sound, 100), whole)
    with caplog.at_level(logging.WARNING):
        assert vad.get_speech_timestamps_from_path("/film.wav") == [{"start": 1.0, "end": 2.0}]
    assert rules.call_args.args[0] == [0.0]
    whole.assert_called_once_with("/film.wav", sampling_rate=16000)
    assert "didn't work in pieces" in caplog.text


def test_a_broken_film_gives_the_error_it_always_gave(monkeypatch, caplog):
    """The language check tells a broken film from a folder by it."""
    broken = OSError("Invalid data found")
    _scan(monkeypatch, _library(), SimpleNamespace(), mock.Mock(side_effect=broken))
    with pytest.raises(vad.SpeechScanError) as failure:
        vad.get_speech_timestamps_from_path("/film.wav", strict=True)
    assert failure.value.__cause__ is broken
    assert "in pieces" not in caplog.text
