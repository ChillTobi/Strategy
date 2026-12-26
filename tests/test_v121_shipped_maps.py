"""The hand-made maps that come with the game (docs/ARCHITECTURE.md section 121)."""
import os

import pytest

import install
from editor.mapdoc import MapDocument
from wasteland import custommap as cm
from wasteland import mapfair
from wasteland.app import App
from wasteland.menus import map_type_dropdown, own_maps
from wasteland.settings import SIM_DT
from wasteland.world import World

MAPS = {"Rusty Ford": (64, 2), "Crown Mesa": (96, 4), "Dead City": (128, 4), "Iron Strait": (128, 4)}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    return tmp_path


def shipped(name):
    return next(d for d in cm.shipped() if d["name"] == name)


def test_all_maps_are_there():
    assert {d["name"]: (d["size"], len(d["starts"])) for d in cm.shipped()} == MAPS


@pytest.mark.parametrize("name", MAPS)
def test_map_is_complete_and_fair(name):
    d = shipped(name)
    path = next(p for p in cm.map_files(cm.SHIPPED_DIR) if os.path.basename(p) == name + ".json")
    s = cm.MapSource.load(path)
    before = s.state()
    s.tidy()
    assert s.state() == before                      # nothing in the file is dropped
    m = cm.MapSource.from_dict(d).build()
    assert cm.check(m) == []                        # not even a warning
    assert max(mapfair.report(m)["gaps"].values()) <= 10


def test_iron_strait_lets_ships_through():
    m = cm.MapSource.from_dict(shipped("Iron Strait")).build()
    assert len(m.bridges) == 4 and all(b.high for b in m.bridges)
    assert sum(f.offshore for f in m.oil_fields) == 4


@pytest.mark.parametrize("name", MAPS)
def test_a_game_starts_on_it(name):
    d = shipped(name)
    n = len(d["starts"])
    o = App.new_game_options({"faction": "coalition", "seed": 5, "custom_map": d, "players": [
        {"faction": "coalition"}] + [{"faction": "raiders", "ai": True, "difficulty": "easy"}] * (n - 1)})
    w = World(o["seed"], o["map_size"], _map=cm.MapSource.from_dict(o["custom_map"]).build(),
              players=o["players"], map_players=o["map_players"])
    for _ in range(30):
        w.update(SIM_DT)
    assert len(w.players) == n and all(w.buildings_of(p) for p in range(n))


def test_menu_offers_them_and_an_own_map_replaces_one(home):
    assert {d["name"] for d in own_maps()} == set(MAPS)
    dd = map_type_dropdown((0, 0, 300, 30), "mixed", lambda v: None, own_maps())
    assert dd.option_tips[("own", "Dead City")].startswith("Handmade map: Large")
    s = cm.MapSource.from_dict(shipped("Dead City"))
    s.seed += 1
    s.save(cm.file_for("Dead City"))
    mine = own_maps()
    assert len(mine) == len(MAPS) and mine[-1]["name"] == "Dead City" and mine[-1] == s.to_dict()
    dd = map_type_dropdown((0, 0, 300, 30), "mixed", lambda v: None, mine)
    assert dd.option_tips[("own", "Dead City")].startswith("Your own map")


def test_editor_saves_a_copy(home):
    path = os.path.join(cm.SHIPPED_DIR, "Rusty Ford.json")
    before = open(path, "rb").read()
    doc = MapDocument()
    doc.open(path)
    doc.paint("rock", [(30, 5)])
    doc.end()
    saved = doc.save()
    assert os.path.dirname(saved) == str(home / "maps") and open(path, "rb").read() == before
    assert doc.replaces() is None and not doc.dirty


def test_the_program_packs_them():
    cmd = install.pyinstaller_command("py", "/b", "/d", onefile=True, icon=None, windows=False)
    assert cm.SHIPPED_DIR + os.pathsep + os.path.join("wasteland", "assets", "maps") in cmd
