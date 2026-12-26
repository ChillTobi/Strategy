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
    assert win.sections.isVisible() and win.default_b.isEnabled() and not win.new_b.isEnabled() \
        and not win.try_b.isEnabled()
    win.show_part("maps")
    assert not win.sections.isVisible() and win.new_b.isEnabled() and win.try_b.isEnabled() \
        and not win.default_b.isEnabled()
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


def test_the_menu_is_above_everything(win):
    from PySide6.QtCore import QPoint
    row = (win.new_b, win.load_b, win.save_b, win.as_b, win.default_b, win.undo_b, win.redo_b, win.try_b)
    for part in ("stats", "maps"):
        win.show_part(part)
        win.maps._hover(-99, -99)
        win.grab()
        at = [b.mapTo(win, QPoint(0, 0)) for b in row]
        assert all(b.isVisible() for b in row) and [p.x() for p in at] == sorted(p.x() for p in at)
        assert max(p.y() for p in at) + row[0].height() < win.part_group.buttons()[0].mapTo(win, QPoint(0, 0)).y()
        assert win.minimumSizeHint().width() <= 1200 and win.minimumSizeHint().height() <= 700, part


def test_the_tabs_beside_the_map(win):
    win.show_part("maps")
    m = win.maps
    assert m.tool == "sand" and m.list["unit"].currentItem() is None and m.list["unit"].count() == len(cm.UNIT_ROLES)
    m.list["unit"].setCurrentRow(3)                             # a click in the list chooses the tool
    assert m.tool == "unit" and m._opt() == (cm.UNIT_ROLES[3], 0) and not m.tool_b["sand"].isChecked()
    m._set_owner(1)
    assert m._opt() == (cm.UNIT_ROLES[3], 1) and m.list["unit"].currentRow() == 3
    m.tab_group.buttons()[0].click()                            # the map's own card; the tool stays
    assert m.mini.isVisible() and not m.lists.isVisible() and m.tool == "unit"
    m.tab_group.buttons()[3].click()
    assert m.tool == "landmark" and m.turn_b.isVisible() and not m.owner_box.isVisible()
    m.list["landmark"].setCurrentRow(3)
    m._turn()
    m._press(40, 40)
    assert [tuple(it)[0] for it in m.doc.src.landmarks] == ["station"]
    m.choose("water")
    assert m.list["landmark"].isVisible() and m.list["landmark"].currentItem() is None and m.tool_b["water"].isChecked()


def test_right_click_and_escape_cancel(win):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    win.show_part("maps")
    m, v = win.maps, win.maps.view
    m.doc.stamp("ruin", 60, 60, (3, 3))
    m._done(True)
    before = m.doc.src.state()
    left, right = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton

    def at(x, y):
        return QPoint(round(((x + 0.5) * 32 - v.x) * v.zoom), round(((y + 0.5) * 32 - v.y) * v.zoom))
    m._set_role("building", "concrete_wall")
    for tool in ("water", "erase", "rail", "building", "move"):
        for how in ("right", "esc", None):
            m.choose(tool)
            a, b = (at(60, 60), at(70, 60)) if tool in ("move", "erase") else (at(30, 30), at(40, 30))
            QTest.mousePress(v, left, pos=a)
            QTest.mouseMove(v, b)
            if how == "right":
                QTest.mouseClick(v, right, pos=b)
            elif how == "esc":
                QTest.keyClick(v, Qt.Key.Key_Escape)
            QTest.mouseMove(v, at(35, 35) if how else b)
            QTest.mouseRelease(v, left, pos=b)
            for _ in range(3):
                QApplication.processEvents()
            if how:
                assert m.doc.src.state() == before and not v.wet and "Cancelled" in win.status.text(), (tool, how)
            elif tool != "building":            # (that player has no start)
                assert m.doc.src.state() != before, tool
                win.undo()
            assert m.doc.src.state() == before
    x = v.x
    v.set_zoom(1.0)
    v.centre(48, 48)
    x = v.x
    QTest.mousePress(v, right, pos=QPoint(200, 200))            # otherwise the right button moves the map
    QTest.mouseMove(v, QPoint(150, 200))
    QTest.mouseRelease(v, right, pos=QPoint(150, 200))
    assert v.x == x + 50


def test_a_map_is_saved_under_another_name(win, monkeypatch):
    win.show_part("maps")
    m = win.maps
    m.doc.stamp("start", 14, 20)
    m.choose("unit")
    assert not m.save() and m.name.isVisible()                  # (it needs a name first)
    assert m.save_as("One") and m.save_as("Two")
    assert sorted(os.path.basename(p) for p in map(cm.file_for, ("One", "Two")) if os.path.exists(p)) == [
        "One.json", "Two.json"] and m.doc.src.name == "Two" and not m.doc.dirty
    monkeypatch.setattr(win, "ask", lambda *a: False)
    assert not m.save_as("One") and m.doc.src.name == "Two" and not m.doc.dirty and not m.save_as("  ")


def test_high_and_low_bridges(win):
    win.show_part("maps")
    m = win.maps
    m.doc.paint("water", cm.tiles_of((0, 40, 96, 3)))
    m._done(m.doc.end())
    for tool, x in (("bridge_high", 20), ("bridge_low", 50)):
        m.choose(tool)
        m._press(x, 41)
        m._release()
    assert sorted((b[0] // 10, b[5]) for b in m.doc.src.bridges) == [(2, 1), (5, 0)]
    g = m.doc.src.build()
    assert [g.ship_blocked(x, 41) for x in (20, 50)] == [False, True]
    m._press(20, 41)
    m._release()                                                # the other kind takes its place
    assert sorted((b[0] // 10, b[5]) for b in m.doc.src.bridges) == [(2, 0), (5, 0)]
    assert cm.MapSource.from_dict(m.doc.src.to_dict()).bridges == m.doc.src.bridges


def test_drag_a_bridge_at_an_angle(win):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    win.show()
    win.show_part("maps")
    m, v = win.maps, win.maps.view
    m.doc.paint("water", cm.tiles_of((0, 40, 96, 6)))
    m._done(m.doc.end())
    m.choose("bridge_high")
    v.set_zoom(0.5)
    v.centre(40, 43)

    def at(x, y):
        return QPoint(round(((x + 0.5) * 32 - v.x) * v.zoom), round(((y + 0.5) * 32 - v.y) * v.zoom))
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(v, left, pos=at(35, 38))
    QTest.mouseMove(v, at(45, 47))
    assert not m.doc.src.bridges and any(isinstance(r, list) and len(r) == 4 for r, _main in v.outline)
    assert "new bridge" in m.where.text()
    QTest.keyClick(v, Qt.Key.Key_Escape)
    QTest.mouseRelease(v, left, pos=at(45, 47))
    assert not m.doc.src.bridges
    # too long: the text says what it needs, and LONGEST lets it through
    m._set_longest(6)
    for ok in (False, True):
        QTest.mousePress(v, left, pos=at(35, 38))
        QTest.mouseMove(v, at(45, 47))
        QTest.mouseRelease(v, left, pos=at(45, 47))
        assert bool(m.doc.src.bridges) == ok
        if not ok:
            assert "LONGEST is set to 6" in win.status.text()
            m._set_longest(20)
            assert m.long_b.text() == "20"
    b = m.doc.src.bridges[0]
    assert b[4] == 2 and b[5] == 1 and m.doc.src.at(b[0], b[1]) == []
    # by its middle it can be taken, moved and erased; copies turn with the map
    x, y = b[0] + b[2] // 2, b[1] + b[3] // 2
    assert m.doc.grab(x, y) == ("bridges", b)
    assert m.doc.move("bridges", b, 3, 0) and m.doc.src.bridges[0][0] == b[0] + 3
    m.doc.paint("erase", [(x + 3, y)])
    assert m.doc.end() and not m.doc.src.bridges
    m.doc.symmetry = 2
    assert m.doc.stamp("bridge", 35, 38, (2, False, 20), (45, 47))


def test_roads_and_tracks_are_dragged_straight(win):
    win.show_part("maps")
    m = win.maps

    def drag(tool, *way):
        m.choose(tool)
        m._press(*way[0])
        for p in way[1:]:
            m._drag(*p)
            m._hover(*p)
        m._release()
    m._set_size(2) if hasattr(m, "_set_size") else setattr(m, "size_", 2)
    drag("road", (20, 40), (30, 60), (38, 60))              # (only where it ends counts)
    assert m.doc.src.streets == [(20, 40, 39, 59, 2)]
    m.choose("road")
    m._press(60, 60)
    m._drag(70, 70)
    m.cancel()
    m._release()
    assert len(m.doc.src.streets) == 1
    drag("rail", (20, 60), (31, 69))
    drag("rail", (50, 70), (30, 70))                        # goes on where the first one ends
    runs = m.doc.src.rails
    assert len(runs) == 1 and {tuple(runs[0][0]), tuple(runs[0][-1])} == {(20, 60), (50, 70)}
    m.doc.paint("erase", [(20, 40)])
    assert m.doc.end() and not m.doc.src.streets and m.doc.undo() and m.doc.src.streets
    m._press(70, 30)                                        # a click: a patch
    m._release()
    assert m.doc.src.rails
    m.doc.symmetry = 2
    assert m.doc.street((20, 44), (30, 46), 1) and m.doc.src.streets[-1] == (75, 51, 65, 51, 1)
