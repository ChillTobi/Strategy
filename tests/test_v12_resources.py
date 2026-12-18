"""Map resources option (low / mid / high) in the map generation."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from wasteland.mapgen import GameMap
from wasteland.settings import (MAP_SIZES, RESOURCE_LEVELS, UserSettings)
from wasteland.world import World


def total(m):
    return sum(f.capacity for f in m.oil_fields)


@pytest.mark.parametrize("size", list(MAP_SIZES))
@pytest.mark.parametrize("seed", [3, 11])
def test_low_mid_high_scale_the_oil(size, seed):
    low, mid, high = (GameMap.generate(seed, size, resources=r) for r in RESOURCE_LEVELS)
    assert total(low) < total(mid) < total(high)
    assert len(low.oil_fields) < len(mid.oil_fields) < len(high.oil_fields)
    # every player keeps their two start fields, also on "low"
    assert len(low.oil_fields) >= 2 * 2
    assert all(f.reserve == f.capacity for f in mid.oil_fields)
    assert all(f.capacity == data.OIL_FIELD_RESERVE for f in mid.oil_fields)


def test_mid_is_the_classic_map():
    a = GameMap.generate(7, "medium")
    b = GameMap.generate(7, "medium", resources="mid")
    assert a.to_dict() == b.to_dict()


def test_unknown_level_falls_back_to_mid():
    a = GameMap.generate(7, "small", resources="mid")
    assert GameMap.generate(7, "small", resources="lots").to_dict() == a.to_dict()


def test_world_keeps_and_saves_the_level():
    w = World(5, "small", resources="high")
    assert w.resources == "high"
    w2 = World.from_dict(w.to_dict())
    assert w2.resources == "high" and total(w2.map) == total(w.map)
    d = w.to_dict()
    del d["resources"]                                  # an old save
    assert World.from_dict(d).resources == "mid"


def test_settings_validate_resources(tmp_path, monkeypatch):
    s = UserSettings()
    s.apply({"resources": "high"})
    assert s.resources == "high"
    s.apply({"resources": "huge"})
    assert s.resources == "high"                        # invalid: ignored
    assert UserSettings().resources == "mid"


def test_new_game_screen_offers_the_level(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    from wasteland.app import App
    app = App(["--windowed"])
    app.open_new_game()
    scr = app.top
    assert scr.options()["resources"] == "mid"
    scr._set_resources("low")
    assert scr.options()["resources"] == "low"
    scr.start()
    assert app.settings.resources == "low"             # remembered for the next game
