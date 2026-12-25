"""A damaged statistics file costs the damaged day at most, not the pages that show it."""

import json

import pytest

from modules.monitoring import history_manager

_DAY = {name: {"count": 1, "duration": 60.0} for name in ("asr", "detectlang", "audio")} | {"count": 3, "duration": 180.0}


@pytest.mark.parametrize(
    "damage",
    [(b"detectlang", b"detect\xe9ang"), (b"detectlang", b"detect\x01ang"), (b"180.0", b"NaN")],
    ids=["a broken byte", "a control byte", "NaN"],
)
def test_the_pages_open_with_a_damaged_file(client, monkeypatch, tmp_path, damage):
    """They gave a 500, after a restart too, until somebody deleted the file."""
    monkeypatch.setattr(history_manager, "ANALYTICS_CACHE", None)
    text = json.dumps({history_manager.ANALYTICS_SCHEMA_KEY: history_manager.ANALYTICS_SCHEMA_VERSION, "2026-12-01": _DAY})
    (tmp_path / "stats.json").write_bytes(text.encode().replace(*damage))
    monkeypatch.setattr(history_manager, "ANALYTICS_FILE", str(tmp_path / "stats.json"))
    pages = [client.get(page, headers={"Referer": "http://testserver/dashboard"}) for page in ("/status", "/analytics")]
    assert [page.status_code for page in pages] == [200, 200]
    assert "2026-12-01" in pages[1].data.decode() and "NaN" not in pages[1].data.decode()
