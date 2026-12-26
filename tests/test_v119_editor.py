"""The unit editor (docs/ARCHITECTURE.md section 119)."""
import copy
import os
import shutil

import pytest

from editor import model
from editor.model import MISSING, Conflict, Document, parse_number
from wasteland import data, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TANK = ("units", "coalition", "heavy")


@pytest.fixture
def doc(tmp_path, monkeypatch):
    """A document on a copy of the stats files."""
    d = tmp_path / "stats"
    shutil.copytree(stats.STATS_DIR, d)
    monkeypatch.setattr(stats, "STATS_DIR", str(d))
    return Document()


# -- the shared check ---------------------------------------------------------

def test_load_stats_makes_the_tables_of_the_game():
    raw = {n: stats.read(n) for n in stats.FILES}
    before = copy.deepcopy(raw)
    assert data.load_stats(raw) == (data.WEAPONS, data.UNITS, data.BUILDINGS, data.UPGRADES)
    assert raw == before


@pytest.mark.parametrize("path, value, says", [
    (TANK + ("hp",), 0, "coalition.heavy.hp: must be more than 0"),
    (TANK + ("cost",), -5, "coalition.heavy.cost: must not be negative"),
    (TANK + ("armor",), "hevy", "there is no 'hevy'"),
    (TANK + ("weapons",), ["nothing"], "there is no 'nothing'"),
    (TANK + ("description",), "Needs {nowhere}", "bad placeholder"),
    (TANK + ("fortify", "range_mult"), -1, "fortify.range_mult: must not be negative"),
    (("units", "raiders", "bomber", "bomber", "gun"), "nothing", "bomber.gun: there is no 'nothing'"),
    (("weapons", "heavy_cannon", "damage"), "much", "heavy_cannon.damage"),
])
def test_problems_are_named(doc, path, value, says):
    assert doc.problem() == ""
    doc.set(path, value)
    assert says in doc.problem()
    with pytest.raises(stats.StatsError):
        doc.save()
    assert doc.undo() == path and doc.problem() == "" and not doc.dirty


def test_energy_may_be_negative(doc):
    doc.set(("buildings", "coalition", "barracks", "power"), -10)
    assert doc.problem() == ""


# -- document -------------------------------------------------------------------

def test_change_undo_redo(doc):
    p = TANK + ("cost",)
    old = doc.value(p)
    assert doc.set(p, old + 200) and not doc.set(p, old + 200)
    assert doc.is_changed(p) and doc.changes() == [(p, old, old + 200)]
    assert doc.undo() == p and doc.value(p) == old and not doc.dirty and doc.undo() is None
    assert doc.redo() == p and doc.value(p) == old + 200


def test_defaults_stay_out_of_the_file(doc):
    p = TANK + ("ammo",)
    assert doc.get(p) is MISSING
    doc.set(p, 5)
    order = [f for f in model.fields_of(data.UnitDef) if f in doc.raw["units"]["coalition"]["heavy"]]
    assert list(doc.raw["units"]["coalition"]["heavy"]) == order
    doc.set(p, doc.field(p).default)
    assert doc.get(p) is MISSING and not doc.dirty


def test_ability_can_be_switched_off_and_on(doc):
    p = TANK + ("fortify",)
    doc.set(p, None)
    assert doc.value(p) is None and doc.problem() == ""
    doc.set(p, model.new_part(data.FortifyDef))
    assert doc.problem() == ""
    doc.undo(), doc.undo()
    assert not doc.dirty


def test_save_writes_only_what_changed(doc):
    texts = {n: open(stats.path_of(n), encoding="utf-8").read() for n in stats.FILES}
    doc.set(TANK + ("cost",), 1234)
    assert doc.save() == ["units"] and not doc.dirty
    for n in stats.FILES:
        assert (open(stats.path_of(n), encoding="utf-8").read() == texts[n]) == (n != "units")
    assert sorted(os.listdir(stats.STATS_DIR)) == sorted([n + ".json" for n in stats.FILES] + ["default"])
    assert Document().value(TANK + ("cost",)) == 1234
    doc.undo()                                  # undo works past a save ...
    doc.save()                                  # ... and gives the very same file
    assert open(stats.path_of("units"), encoding="utf-8").read() == texts["units"]


def test_save_does_not_overwrite_others(doc):
    other = Document()
    other.set(TANK + ("hp",), 999)
    other.save()
    doc.set(TANK + ("cost",), 1234)
    with pytest.raises(Conflict):
        doc.save()
    assert Document().value(TANK + ("hp",)) == 999
    doc.save(overwrite=True)
    assert Document().value(TANK + ("cost",)) == 1234


def test_links_and_hints(doc):
    assert TANK in doc.carriers("heavy_cannon")
    assert ("units", "raiders", "bomber") in doc.carriers("bomber_barrel")
    assert "heavy_cannon" in doc.choices(TANK + ("weapons",))
    assert doc.choices(TANK + ("name",)) is None
    doc.set(TANK + ("cost",), 1234)
    assert not doc.sale_gap(TANK)
    doc.set(TANK + ("produced_at",), doc.value(TANK + ("produced_at",)) + ["barracks"])
    assert "Barracks does not sell" in doc.sale_gap(TANK)
    p = ("buildings", "coalition", "barracks", "produces")
    doc.set(p, doc.value(p) + ["heavy"])
    assert not doc.sale_gap(TANK) and doc.problem() == ""


def test_every_field_can_be_shown(doc):
    from editor import texts
    for name, cls in model.CLASSES.items():
        known = model.fields_of(cls)
        for _title, names in texts.GROUPS[name]:
            assert {n.rstrip("*") for n in names} <= set(known)
        assert {c for c in texts.COLUMNS[name] if c[0] != "@"} <= set(known)
        for f in known.values():
            for g in [f] + (list(model.fields_of(f.part).values()) if f.part else []):
                assert g.kind in ("bool", "int", "float", "str", "names", "part", "pairs", "fixed")
                texts.help_for(g)


@pytest.mark.parametrize("text, old, whole, new", [
    ("120", 100, False, 120), ("7,5", 1.0, False, 7.5), ("+10%", 100, False, 110), ("-5 %", 200, True, 190),
    ("*1.2", 5, True, 6), ("/2", 9.0, False, 4.5), ("-30", 10, True, -30), ("+10%", 8.45, False, 9.295)])
def test_typed_numbers(text, old, whole, new):
    v = parse_number(text, old, whole)
    assert v == new and (isinstance(v, int) or not whole)


@pytest.mark.parametrize("text, whole", [("", False), ("abc", False), ("1.5", True), ("/0", False), ("nan", False),
                                         ("1e5", False)])
def test_wrong_numbers(text, whole):
    with pytest.raises(ValueError):
        parse_number(text, 10, whole)


def test_start_scripts():
    with open(os.path.join(ROOT, "editor", "start.bat"), "rb") as fh:
        bat = fh.read()
    assert bat.count(b"\n") == bat.count(b"\r\n") and b"-m editor" in bat
    assert "-m editor" in open(os.path.join(ROOT, "editor", "start.sh")).read()
    if os.name != "nt":
        assert os.access(os.path.join(ROOT, "editor", "start.sh"), os.X_OK)


# -- window -----------------------------------------------------------------------

@pytest.fixture
def win(doc, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from editor.window import EditorWindow
    w = EditorWindow(doc)
    w.show()
    app.processEvents()
    w.app = app
    yield w
    doc.reload()                                # (nothing unsaved: no question)
    w.close()


def test_window_shows_every_entry(win):
    win.all_fields = True
    for name in stats.FILES:
        for place in win.doc.entries(name):
            win.go_to(place)
            assert win.place == place and win._rows
    win.app.processEvents()
    assert not win.doc.dirty


def test_window_edits_in_list_and_form(win):
    win.go_to(TANK)
    old = win.doc.value(TANK + ("cost",))
    row = win.table.places.index(TANK)
    assert win.table.setData(win.table.index(row, 1), "+10%")
    assert win.doc.value(TANK + ("cost",)) == round(old * 1.1)
    ed = win._rows[TANK + ("cost",)][1]
    assert ed.text() == str(round(old * 1.1)) and win.save_b.isEnabled()
    ed.setText("0")
    ed._finish()
    assert win.doc.value(TANK + ("cost",)) == 0
    hp = win._rows[TANK + ("hp",)][1]
    hp.setText("0")
    hp._finish()
    assert not win.save_b.isEnabled() and "hp" in win.status.text()
    win.undo()
    win.undo()
    assert win.save_b.isEnabled() and win.save() and not win.doc.dirty
    assert Document().value(TANK + ("cost",)) == round(old * 1.1)


def test_columns_fill_the_list(win):
    h = win.view.horizontalHeader()
    assert abs(h.length() - win.view.viewport().width()) <= 2 and h.sectionSize(0) >= 200


def test_text_being_typed_is_not_lost(win):
    win.go_to(TANK)
    win._rows[TANK + ("description",)][1].setPlainText("New text")
    win.show_kind("weapons")
    assert win.doc.value(TANK + ("description",)) == "New text"
