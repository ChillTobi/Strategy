"""The map page of the editor (docs/ARCHITECTURE.md section 120)."""
import os

import pytest

from editor.mapdoc import BRUSHES, MapDocument, brush, line, turned
from wasteland import custommap as cm
from wasteland.mapgen import SAND, WATER


@pytest.fixture
def doc(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    d = MapDocument()
    d.new("Test", 96)
    return d


def test_brush_and_line():
    assert [len(brush(5, 5, s)) for s in (1, 2, 3)] == [1, 4, 9]
    assert len(brush(9, 9, 5)) == 21 and (9, 9) in brush(9, 9, 12)
    for b in ((9, 4), (0, 7), (3, 3), (12, 0)):
        way = line((3, 3), b)
        assert way[0] == (3, 3) and way[-1] == b
        assert all(abs(x - u) + abs(y - v) == 1 for (x, y), (u, v) in zip(way, way[1:]))
    assert turned((1, 2, 3, 4), 64, 4) == (1, 2, 3, 4) == turned(turned((1, 2, 3, 4), 64, 1), 64, 3)


@pytest.mark.parametrize("tool", BRUSHES)
def test_every_brush_is_one_undo_step(doc, tool):
    for t, r in (("water", (10, 10, 5, 5)), ("plateau", (30, 30, 8, 8)), ("dunes", (50, 50, 4, 4))):
        doc.paint(t, cm.tiles_of(r))
    doc.end()
    before = doc.src.state()
    doc.paint(tool, cm.tiles_of((12, 12, 30, 30)))
    doc.paint(tool, cm.tiles_of((40, 40, 12, 12)))
    assert doc.end() and doc.undo() and doc.src.state() == before
    assert doc.redo() and doc.src.state() != before and not doc.end()


@pytest.mark.parametrize("sym", [1, 2, 4])
def test_symmetry_gives_even_starts(doc, sym):
    doc.symmetry = sym
    assert doc.stamp("start", 14, 20) and doc.stamp("oil", 24, 20, "rich") and doc.stamp("oil", 14, 30, "deep")
    assert doc.stamp("ruin", 34, 20, (3, 2)) and doc.stamp("barrel", 30, 30, 500)
    assert doc.stamp("landmark", 32, 48, ("station", 0))
    doc.paint("plateau", cm.tiles_of((30, 5, 10, 8)))
    doc.paint("mountain", cm.tiles_of((40, 25, 4, 6)))
    assert doc.end() and doc.stamp("ramp", 35, 13)
    s = doc.src
    assert [len(getattr(s, k)) for k in ("starts", "oil", "ruins", "barrels", "landmarks")] == [
        sym, 2 * sym, sym, sym, sym]
    assert sum(map(bool, s.ramps)) == 2 * sym
    n = s.size
    q = 4 // sym
    for x in range(n):
        for y in range(n):
            i, j, _w, _h = turned((x, y, 1, 1), n, q)
            if sym > 1:
                assert s.levels[y * n + x] == s.levels[j * n + i]
    m = doc.build()
    if sym > 1:
        assert not [t for k, t, _p in cm.check(m) if k == "error" or "even" in t or "far" in t]


def test_objects_keep_out_of_each_others_way(doc):
    assert doc.stamp("landmark", 48, 48, ("nuclear", 0)) and doc.stamp("start", 12, 12)
    assert not doc.stamp("oil", 48, 48, "normal") and "landmark is in the way" in doc.message
    assert not doc.stamp("start", 14, 12) and "start" in doc.message
    assert not doc.stamp("barrel", 60, 96, 500) and not doc.stamp("oil", -3, 5, "normal")
    assert not doc.stamp("start", 2, 50) and "border" in doc.message
    assert not doc.stamp("oil", 70, 70, "sea") and "open water" in doc.message
    assert not doc.stamp("bridge", 70, 70, 2) and "water" in doc.message
    assert not doc.stamp("ramp", 70, 70) and "plateau" in doc.message
    assert doc.stamp("ruin", 70, 70, (2, 2)) and doc.stamp("oil", 70, 70, "normal")
    assert not doc.src.ruins and len(doc.src.oil) == 1
    for i in range(1, 6):                       # (medium: four starts)
        doc.stamp("start", 12 + 14 * i, 80)
    assert len(doc.src.starts) == 4 and "4 starts at most" in doc.message


def test_move_erase_and_bridge(doc):
    doc.stamp("start", 12, 12)
    doc.stamp("start", 80, 80)
    kind, it = doc.grab(12, 12)
    assert kind == "starts" and doc.move(kind, it, 5, 0) and doc.src.starts[0] == (16, 11)
    assert not doc.move("starts", (16, 11), 63, 68) and doc.src.starts == [(16, 11), (79, 79)]
    doc.paint("water", cm.tiles_of((40, 0, 5, 96)))
    doc.end()
    assert doc.stamp("bridge", 42, 40, 2) and doc.build().bridges
    assert not [t for k, t, _p in cm.check(doc.build()) if "No way" in t]
    assert doc.rail(line((5, 60), (30, 60))) and not doc.rail([(3, 3)])
    doc.paint("erase", [(42, 40), (10, 60)])
    assert doc.end() and not doc.src.bridges and [len(r) for r in doc.src.rails] == [5, 20]
    assert doc.src.ground[40 * 96 + 42] == WATER    # (the ground stays)


def test_fill(doc):
    doc.paint("water", cm.tiles_of((0, 40, 96, 3)))
    doc.end()
    assert len(doc.area("dirt", 5, 5)) == 96 * 40 and len(doc.area("sand", 5, 41)) == 96 * 3
    assert doc.area("sand", -1, 5) == []


def test_files(doc, tmp_path):
    assert not doc.dirty
    doc.stamp("start", 12, 12)
    assert doc.dirty
    path = doc.save()
    assert os.path.dirname(path) == str(tmp_path / "maps") and not doc.dirty
    doc.set_info(name="Other")
    assert doc.dirty and doc.save() != path and len(cm.map_files()) == 2
    doc.set_info(name="Test")
    assert doc.replaces() == path               # (would overwrite the first one)
    d2 = MapDocument()
    d2.open(path)
    assert d2.src.starts == [(11, 11)] and not d2.dirty and d2.replaces() is None
    d2.undo()
    d2.generate("Random", 64, 2, "open", "normal", 3)
    assert d2.dirty and len(d2.src.starts) == 2 and d2.src.name == "Random"
    assert not [p for p in cm.check(d2.build()) if p[0] == "error"]


# -- the window (needs PySide6) ------------------------------------------------------

@pytest.fixture
def win(doc, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from editor.window import EditorWindow
    w = EditorWindow()
    w.app = app
    w.resize(1300, 800)
    w.show()
    w.show_kind("maps")
    finish(w)
    yield w
    w.maps.doc._saved = w.maps.doc._now
    w.close()


def finish(w):
    for _ in range(2000):
        w.app.processEvents()
        if not w.maps.view.busy:
            return
    raise AssertionError("the map is never drawn")


def drag(w, *tiles):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    v = w.maps.view
    L, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier

    def ev(kind, t, button):
        p = QPointF(((t[0] + .5) * 32 - v.x) * v.zoom, ((t[1] + .5) * 32 - v.y) * v.zoom)
        return QMouseEvent(kind, p, v.mapToGlobal(p), button, L, none)
    v.mouseMoveEvent(ev(QEvent.Type.MouseMove, tiles[0], Qt.MouseButton.NoButton))
    v.mousePressEvent(ev(QEvent.Type.MouseButtonPress, tiles[0], L))
    for t in tiles[1:]:
        v.mouseMoveEvent(ev(QEvent.Type.MouseMove, t, Qt.MouseButton.NoButton))
    v.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, tiles[-1], L))
    finish(w)


def test_painting_in_the_window(win):
    m = win.maps
    assert win.page() is m and not win.faction_box.isVisible() and not win.list_b.isVisible()
    m.choose("water")
    m._set_size(5)
    drag(win, (20, 20), (40, 30))
    assert m.doc.src.ground[25 * 96 + 30] == WATER == m.view.map.tiles[25 * 96 + 30]
    assert win.undo_b.isEnabled() and win.save_b.isEnabled() and not m.view.wet
    win.undo()
    assert set(m.doc.src.ground) == {SAND}
    m.choose("start")
    drag(win, (12, 12))
    drag(win, (80, 80))
    m.choose("move")
    drag(win, (12, 12), (15, 15))
    assert m.doc.src.starts == [(14, 14), (79, 79)]
    m._show_problems()
    assert any("oil" in t for _k, t, _p in m.problems)
    m.name.setText("By Hand")
    m._renamed()
    assert win.save() and [d["name"] for d in cm.available()] == ["By Hand"] and not m.dirty
    for t in m.tool_b:                          # every tool can be chosen and hovered
        m.choose(t)
        m._hover(40, 40)
        win.app.processEvents()
    win.show_kind("units")
    assert win.page() is win and win.list_b.isVisible() and not win.save_b.isEnabled()


def test_only_changed_pieces_are_drawn_again(win):
    from editor.mapview import changed_chunks
    from wasteland.terrain import TerrainRenderer
    m = win.maps
    m.choose("mountain")
    m._set_size(5)
    drag(win, (60, 40), (66, 44))
    a = m.view.map
    m.choose("plateau")
    drag(win, (30, 40), (34, 40))
    b = m.view.map
    dirty = changed_chunks(a, b)
    assert 0 < len(dirty) < 12
    fresh = TerrainRenderer(b)                  # the kept pieces are what the game draws
    for k, s in m.view.terrain._chunks.items():
        assert s.get_buffer().raw == fresh._chunk(*k).get_buffer().raw, (k, k in dirty)


def test_try_it(win, monkeypatch):
    import subprocess
    from editor import mappage
    started = []

    class Game:
        def __init__(self, args, **kw):
            started.append((args, kw))

        def poll(self):
            return None
    monkeypatch.setattr(subprocess, "Popen", Game)
    m = win.maps
    m.try_it()
    assert not started and "two starts" in win.status.text()
    m.doc.stamp("start", 12, 12)
    m.doc.stamp("start", 80, 80)
    m.try_it()
    args, kw = started[0]
    assert not any(k.startswith("SDL_") for k in kw["env"]) and args[1] == os.path.join(mappage.ROOT, "main.py")
    from wasteland.app import parse_args
    o = parse_args(args[2:])
    assert len(cm.MapSource.load(o.map).starts) == 2 == o.players and o.quickstart == "coalition"
    m.try_it()
    assert len(started) == 1 and "still running" in win.status.text()


def test_dialogs_and_leaving(win, monkeypatch):
    from editor.mappage import NewMapDialog, OpenMapDialog
    m = win.maps
    d = NewMapDialog(win)
    d.size_c.setCurrentIndex(0)
    assert d.players.count() == 1
    d.kind.setCurrentIndex(1)
    assert not d.seed.isEnabled()
    m.doc.stamp("start", 12, 12)
    m.refresh()
    assert not win.save() and "name" in win.status.text()
    m.name.setText("A")
    assert win.save()
    (o := OpenMapDialog(win))._take()
    assert "not playable yet" in o.list.item(0).text() and o.path.endswith("A.json")
    m.doc.stamp("start", 40, 12)
    monkeypatch.setattr(win, "ask", lambda *a, **k: False)
    m.open(o.path)
    assert len(m.doc.src.starts) == 2           # (kept)
    monkeypatch.setattr(win, "ask", lambda *a, **k: True)
    m.open(o.path)
    assert len(m.doc.src.starts) == 1 and not m.dirty
