"""Editor: default and settings files, map size, units and buildings on maps (ARCHITECTURE section 127)."""
import json
import os
import shutil

import pytest

from editor.mapdoc import MapDocument
from editor.model import Document
from wasteland import custommap as cm
from wasteland import data, stats
from wasteland.world import World

TANK = ("units", "coalition", "heavy")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    d = tmp_path / "assets"
    shutil.copytree(stats.STATS_DIR, d)
    monkeypatch.setattr(stats, "STATS_DIR", str(d))
    return tmp_path


@pytest.fixture
def doc(home):
    d = MapDocument()
    d.new("Test", 96)
    d.symmetry = 2
    assert d.stamp("start", 14, 20)
    d.symmetry = 1
    d.paint("water", cm.tiles_of((40, 30, 16, 30)))
    d.end()
    return d


# -- stats --------------------------------------------------------------------

def test_the_default_is_what_the_game_comes_with():
    for n in stats.FILES:       # after a balance change: python -m wasteland.stats
        assert stats.read(n) == stats.read(n, default=True), n


def test_default_of_one_entry_and_of_everything(home):
    d = Document()
    hp, dmg = TANK + ("hp",), ("weapons", "heavy_cannon", "damage")
    old = d.value(hp), d.value(dmg)
    d.set(hp, 5)
    d.set(dmg, 7)
    d.save()
    d = Document()
    assert d.value(hp) == 5 and d.set_default(TANK)
    assert (d.value(hp), d.value(dmg)) == (old[0], 7) and not d.set_default(TANK)
    assert d.set_default() and d.value(dmg) == old[1]
    d.undo()
    d.undo()
    assert (d.value(hp), d.value(dmg)) == (5, 7) and not d.dirty
    d.redo()
    d.redo()
    d.save()
    assert (Document().value(hp), Document().value(dmg)) == old


def test_save_as_and_load(home):
    d, path = Document(), str(home / "mine.json")
    hp = TANK + ("hp",)
    d.set(hp, 123)
    d.save_as(path)
    d.undo()
    assert d.load_from(path) == (True, 0, 0) and d.value(hp) == 123 and d.dirty
    assert d.load_from(path)[0] is False
    f = json.load(open(path))                   # a file of another version
    del f["units"]["raiders"]["heavy"]
    f["units"]["coalition"]["heavy"]["hovers"] = True
    f["weapons"]["laser"] = {"damage": 1}
    json.dump(f, open(path, "w"))
    assert d.load_from(path)[1:] == (1, 2) and d.problem() == ""
    before = d.raw
    f["units"]["coalition"]["heavy"]["hp"] = -1
    for bad in (f, {"format": "x"}, [], {"units": {}}):
        json.dump(bad, open(path, "w"))
        with pytest.raises(stats.StatsError):
            d.load_from(path)
    assert d.raw is before


# -- maps ---------------------------------------------------------------------

def test_the_ground_decides_what_can_stand(doc):
    assert doc.stamp("oil", 24, 14, "deep") and doc.stamp("oil", 48, 40, "sea") and doc.stamp("oil", 70, 40, "rich")
    ok = [("building", 25, 15, "oil_rig"), ("building", 48, 40, "sea_oil_rig"), ("building", 56, 46, "harbor"),
          ("building", 40, 52, "refinery"), ("building", 44, 34, "cannon_tower"), ("building", 24, 28, "airfield"),
          ("unit", 45, 32, "corvette"), ("unit", 30, 40, "heavy"), ("unit", 44, 56, "light_heli")]
    for tool, x, y, role in ok:
        assert doc.stamp(tool, x, y, (role, 0)), (role, doc.message)
    assert len(doc.src.oil) == 3
    n = len(doc.src.buildings), len(doc.src.units)
    for tool, x, y, role, says in (
            ("building", 30, 60, "oil_rig", "oil field"), ("building", 48, 50, "barracks", "water"),
            ("building", 30, 60, "harbor", "shore"), ("building", 14, 20, "barracks", "start"),
            ("building", 71, 41, "barracks", ""), ("unit", 45, 45, "heavy", "stand"),
            ("unit", 30, 60, "u_boat", "water"), ("unit", 30, 60, "heavy", None), ("unit", 24, 28, "soldier", "")):
        owner = 0 if says is not None else 3
        assert not doc.stamp(tool, x, y, (role, owner)) and (says or "") in doc.message and doc.message
    assert (len(doc.src.buildings), len(doc.src.units), len(doc.src.oil)) == (*n, 3)
    doc.paint("sand", cm.tiles_of((40, 30, 16, 30)))        # no water: no ships, docks or sea oil
    doc.end()
    assert {b[2] for b in doc.src.buildings} == {"oil_rig", "refinery", "cannon_tower", "airfield"}
    assert {u[2] for u in doc.src.units} == {"heavy", "light_heli"}


def test_owners_follow_their_starts(doc):
    doc.symmetry = 2
    assert doc.stamp("unit", 20, 30, ("heavy", 0)) and doc.stamp("building", 26, 30, ("refinery", 1))
    assert sorted(u[3] for u in doc.src.units) == [0, 1] == sorted(b[3] for b in doc.src.buildings)
    doc.symmetry = 1
    x, y = doc.src.starts[0]
    assert doc.move("starts", (x, y), 1, 1) and sorted(u[3] for u in doc.src.units) == [0, 1]
    mine = [u for u in doc.src.units if u[3] == 1][0]
    doc.paint("erase", [doc.src.starts[0]])
    assert doc.end() and doc.src.units == [(*mine[:3], 0)] and len(doc.src.buildings) == 1
    assert doc.undo() and len(doc.src.units) == 2


def test_walls_are_drawn_in_one_step(doc):
    assert doc.wall("concrete_wall", 0, [(x, 40) for x in range(20, 45)])
    assert len(doc.src.buildings) == 20 and doc.undo() and not doc.src.buildings
    assert not doc.wall("sea_wall", 0, [(20, 40), (21, 40)]) and doc.message


def test_size(doc):
    doc.stamp("oil", 24, 40, "normal")
    doc.stamp("unit", 30, 40, ("heavy", 0))
    doc.rail([(x, 70) for x in range(2, 40)])
    before = doc.src.state()
    assert doc.resize(128) == 0
    s = doc.src
    assert s.size == 128 and s.units[0][:2] == (46, 56) and s.starts[0] == (29, 35)
    assert s.ground[(40 + 16) * 128 + 45 + 16] == cm.WATER and s.build().width == 128
    assert doc.resize(96) == 0 and s.state() == before
    assert doc.resize(64) > 0 and cm.MapSource.from_dict(s.to_dict()).state() == s.state()
    assert doc.undo() and doc.src.state() == before


def test_files_without_them_stay_as_they_were(doc):
    d = doc.src.to_dict()
    assert d["format"] == 1 and "units" not in d and "buildings" not in d
    doc.stamp("unit", 30, 40, ("heavy", 0))
    d = doc.src.to_dict()
    assert d["format"] == 2 and cm.MapSource.from_dict(d).state() == doc.src.state()
    for bad in ([30, 40, "nobody", 0], [30, 40, "heavy", -1], [30, 40, "heavy"], [30, 40, ["heavy"], 0],
                [300, 4, "heavy", 0]):
        with pytest.raises(cm.MapError):
            cm.MapSource.from_dict({**d, "units": [bad]})
    assert all(data.building_def(a, r).footprint == cm.footprint(r) and
               data.building_def(a, r).water_mode == data.building_def("coalition", r).water_mode
               for r in cm.BUILDING_ROLES for a in data.FACTION_IDS)


def game(doc, players, **kw):
    m = cm.MapSource.from_dict(doc.src.to_dict()).build()
    return World(1, m.width, _map=m, players=players, **kw)


def have(w, pid):
    return sorted(e.role for e in w.entities.values() if e.owner == pid)


def test_the_game_starts_with_them(doc):
    empty = {p: have(game(doc, [{"faction": "raiders"}, {"faction": "coalition", "ai": True}]), p) for p in (0, 1)}
    for tool, x, y, what in (("building", 24, 30, ("airfield", 0)), ("building", 30, 14, ("refinery", 0)),
                             ("unit", 30, 40, ("gunship", 0)), ("unit", 31, 40, ("harvester", 0)),
                             ("unit", 45, 40, ("speed_boat", 0)), ("unit", 32, 40, ("ifv", 0)),
                             ("unit", 60, 60, ("ifv", 1)), ("building", 64, 64, ("light_tower", 1))):
        assert doc.stamp(tool, x, y, what), doc.message
    assert any("one faction" in t for _k, t, _p in cm.check(doc.build()))
    w = game(doc, [{"faction": "raiders"}, {"faction": "coalition", "ai": True}])
    assert have(w, 0) == sorted(empty[0] + ["airfield", "refinery", "gunship", "harvester", "speed_boat"])
    assert have(w, 1) == sorted(empty[1] + ["ifv", "light_tower"])
    plane = next(e for e in w.entities.values() if e.role == "gunship")
    field = next(e for e in w.entities.values() if e.role == "airfield")
    assert plane.gs_home == field.id and all(b.complete for b in w.entities.values() if b.kind == "building")
    n = len(w.entities)
    again = World.from_dict(w.to_dict())                   # (a loaded game does not get them twice)
    assert len(again.entities) == n
    for _ in range(300):
        w.update(1 / 30)
    # the players sit the other way round: things stay with their start
    w = game(doc, [{"faction": "coalition", "start": 1}, {"faction": "raiders", "ai": True, "start": 0}])
    assert "ifv" in have(w, 0) and "gunship" in have(w, 1)


# -- window ---------------------------------------------------------------------

@pytest.fixture
def win(home, monkeypatch):
    pytest.importorskip("PySide6.QtWidgets")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from editor.window import EditorWindow
    w = EditorWindow()
    w.show()
    app.processEvents()
    yield w
    w.hide()
    w.deleteLater()
    app.processEvents()


def test_two_parts_and_their_buttons(win):
    win.show_kind("weapons")
    assert win.sections.isVisible() and win.default_b.isVisible() and win.as_b.isVisible() and not win.new_b.isVisible()
    win.show_part("maps")
    assert not win.sections.isVisible() and win.new_b.isVisible() and win.load_b.isVisible() \
        and not win.default_b.isVisible()
    win.show_part("stats")
    assert win.kind == "weapons"


def test_default_and_load_in_the_window(win, home):
    win.select(TANK)
    win.change(TANK + ("hp",), 5)
    win.doc.save_as(str(home / "a.json"))
    win.to_default(TANK)
    assert win.doc.value(TANK + ("hp",)) != 5 and "default" in win.status.text()
    win.load_settings(str(home / "a.json"))
    assert win.doc.value(TANK + ("hp",)) == 5 and win.save_b.isEnabled()
    win.undo()
    win.undo()
    win.undo()
    assert not win.doc.dirty
    (home / "b.json").write_text("{}")
    win.load_settings(str(home / "b.json"))
    assert "cannot be used" in win.status.text()


def test_placing_in_the_window(win):
    win.show_part("maps")
    m = win.maps

    def click(tool, x, y, to=None):
        m.choose(tool)
        m._press(x, y)
        if to:
            m._drag(*to)
        m._mouse = to or (x, y)
        m._release()
        win.refresh()
    click("start", 14, 20)
    click("start", 80, 70)
    assert m.owner == 1
    m._set_owner(0)
    for t in ("oil", "oil_deep", "oil_rich"):
        click(t, 24, 14 + 6 * len(m.doc.src.oil))
    m.doc.paint("water", cm.tiles_of((40, 40, 10, 10)))
    m._done(m.doc.end())
    click("oil_sea", 44, 44)
    assert [(o[2], o[3]) for o in m.doc.src.oil] == [("normal", 0), ("normal", 1), ("rich", 0), ("sea", 0)]
    m._set_role("unit", "heavy")
    click("unit", 30, 40)
    m._set_role("building", "concrete_wall")
    click("building", 20, 50, (25, 50))
    assert m.doc.src.units == [(30, 40, "heavy", 0)] and len(m.doc.src.buildings) == 6
    m._resize(64)
    assert m.doc.src.size == 64 == m.view.map.width == m.size_c.currentData() and "UNDO" in win.status.text()
    win.undo()
    assert m.doc.src.size == 96 == m.view.map.width and len(m.doc.src.units) == 1
