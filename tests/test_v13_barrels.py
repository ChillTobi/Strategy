"""Loose oil barrels: placement, harvester pick-up, explosions, saves."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from wasteland.mapgen import GameMap
from wasteland.settings import MAP_SIZES, TILE
from wasteland.world import World


def world(seed=11, size="small", fog=False):
    # generator 7: the tests move barrels to fixed offsets on the ground of this seed's map
    return World(seed, size, fog_of_war=fog, generator=7)


def run(w, seconds):
    for _ in range(int(round(seconds * 30))):
        w.update(1 / 30)


@pytest.mark.parametrize("size", list(MAP_SIZES))
def test_barrels_are_scattered_fairly(size):
    m = GameMap.generate(7, size)
    n = m.width
    assert len(m.barrels) >= 4 and len(m.barrels) % 2 == 0
    lo, hi = data.BARREL_OIL
    for tx, ty, oil in m.barrels:
        assert lo <= oil <= hi and oil % 10 == 0
        assert m.ground_passable(tx, ty) and m.field_at(tx, ty) is None
        for sx, sy in m.start_positions[:2]:
            assert ((tx - sx - 1.5) ** 2 + (ty - sy - 1.5) ** 2) ** 0.5 >= data.BARREL_KEEP_CLEAR
    # point-mirrored pairs with the same amount
    spots = {(tx, ty): oil for tx, ty, oil in m.barrels}
    for (tx, ty), oil in spots.items():
        assert spots.get((n - 1 - tx, n - 1 - ty)) == oil


def test_barrels_do_not_change_the_rest_of_the_map():
    a = GameMap.generate(7, "medium")
    d = a.to_dict()
    assert len(d["reserves"]) == len(a.oil_fields)
    assert GameMap.generate(7, "medium").barrels == a.barrels      # deterministic


def _tanker(w, x, y, pid=0):
    t = w.spawn_unit(pid, "bulldozer", x, y)
    w.apply_tanker(t, True)
    return t


def test_a_tanker_loads_a_barrel_and_must_bring_the_oil_to_the_refinery():
    w = world()
    b = w.barrels[0]
    oil_before = b["oil"]
    t = _tanker(w, b["x"] - 5 * TILE, b["y"])
    w.players[0].oil = 100.0
    oil0 = w.players[0].oil
    assert w.smart_action([t.id], b["x"], b["y"]) == "harvest"
    w.cmd_smart([t.id], b["x"], b["y"])
    for _ in range(30 * 25):
        w.update(1 / 30)
        if t.cargo > 0:
            break
    take = min(oil_before, data.TANKER_CAPACITY)
    assert t.cargo > 0 and t.cargo <= data.TANKER_CAPACITY
    assert w.players[0].oil == oil0                    # not banked yet: it is in the tank
    if oil_before > take:
        assert b in w.barrels and abs(b["oil"] - (oil_before - take)) < 1e-6
    else:
        assert b not in w.barrels
    ev = [e for e in w.drain_events() if e["type"] == "barrel_collected"]
    assert len(ev) == 1 and abs(ev[0]["oil"] - take) < 1e-6 and ev[0]["pid"] == 0


def test_a_full_tanker_waits_the_barrel_out():
    w = world()
    b = w.barrels[0]
    t = _tanker(w, b["x"], b["y"])
    t.cargo = float(t.defn.cargo_capacity)                 # full: it cannot load more
    w.players[0].oil = 100.0
    run(w, 1)
    assert b in w.barrels and b["oil"] > 0


@pytest.mark.parametrize("oil", [300.0, 900.0])
def test_a_harvester_sent_to_a_barrel_loads_it_and_brings_the_oil_home(oil):
    w = world()
    hq = next(x for x in w.buildings_of(0) if x.role == "main_building")
    ref = w.spawn_building(0, "refinery", int(hq.x // TILE) + 4, int(hq.y // TILE) + 2)
    b = w.barrels[0]
    b["x"], b["y"], b["oil"] = ref.dock[0] + 4 * TILE, ref.dock[1] + 6 * TILE, oil
    h = w.spawn_unit(0, "harvester", b["x"] - 4 * TILE, b["y"])
    cap = h.defn.cargo_capacity
    w.players[0].oil = 100.0
    assert w.smart_action([h.id], b["x"], b["y"]) == "harvest"
    w.cmd_smart([h.id], b["x"], b["y"])
    for _ in range(30 * 20):
        w.update(1 / 30)
        if h.cargo > 0:
            break
    assert h.cargo == min(oil, cap) and w.players[0].oil == 100.0
    assert (b in w.barrels) == (oil > cap) and (oil <= cap or b["oil"] == oil - cap)
    for _ in range(30 * 40):                              # it is not left standing there
        w.update(1 / 30)
        if w.players[0].oil >= 100.0 + min(oil, cap) - 1:
            break
    assert w.players[0].oil >= 100.0 + min(oil, cap) - 1


def test_a_harvester_driving_past_loads_the_barrel_and_keeps_its_order():
    w = world()
    b = w.barrels[0]
    b["oil"] = 200.0
    h = w.spawn_unit(0, "harvester", b["x"] - 3 * TILE, b["y"])
    w.cmd_move([h.id], b["x"] + 4 * TILE, b["y"])
    for _ in range(30 * 20):
        w.update(1 / 30)
        if h.cargo > 0:
            break
    assert h.cargo == 200.0 and b not in w.barrels and h.order == "move"


def test_only_oil_vehicles_pick_up_and_the_fog_hides_unseen_barrels():
    w = world(fog=True)
    b = w.barrels[0]
    s = w.spawn_unit(0, "soldier", b["x"], b["y"])
    run(w, 2)
    assert b in w.barrels                                 # a soldier does not take it
    w.kill(s)
    far = next(x for x in w.barrels if not w.barrel_seen(x, 0))
    t = _tanker(w, far["x"] - 5 * TILE, far["y"])
    assert w.barrel_at(far["x"], far["y"], 0) is None     # unexplored: no right-click target
    assert w.smart_action([t.id], far["x"], far["y"]) == "move"


def test_a_tanker_delivers_barrel_oil_at_the_refinery():
    w = world()
    hq = next(x for x in w.buildings_of(0) if x.role == "main_building")
    ref = w.spawn_building(0, "refinery", int(hq.x // TILE) + 4, int(hq.y // TILE) + 2)
    ref.complete = True
    b = w.barrels[0]
    b["x"], b["y"] = ref.dock[0] + 4 * TILE, ref.dock[1] + 6 * TILE
    t = _tanker(w, b["x"] - 2 * TILE, b["y"])
    w.players[0].oil = 100.0
    oil0 = w.players[0].oil
    w.cmd_smart([t.id], b["x"], b["y"])
    for _ in range(30 * 40):
        w.update(1 / 30)
        if w.players[0].oil > oil0 + 10:
            break
    assert w.players[0].oil > oil0 + 10 and t.cargo < data.TANKER_CAPACITY


def test_a_shell_sets_off_the_barrel_and_the_chain_reaction():
    w = world()
    b = w.barrels[0]
    b2 = {"id": 99, "x": b["x"] + 30, "y": b["y"], "oil": 800.0, "hp": data.BARREL_HP,
          "burn": 0.0}
    w.barrels.append(b2)
    near = w.spawn_unit(1, "soldier", b["x"] + 12, b["y"] + 10)
    tank = w.spawn_unit(0, "heavy", b["x"] - 5 * TILE, b["y"])
    w.cmd_attack_ground([tank.id], b["x"], b["y"])
    run(w, 8)
    assert b not in w.barrels and b2 not in w.barrels      # the second went off too
    assert not near.alive
    ev = [e["type"] for e in w.drain_events()]
    assert ev.count("barrel_explode") == 2


def test_bigger_barrels_blow_harder():
    w = world()
    w.barrels.clear()
    for i, oil in enumerate((200.0, 1000.0)):
        x = (20 + 30 * i) * TILE
        w.barrels.append({"id": i + 1, "x": x, "y": 20 * TILE, "oil": oil,
                          "hp": 0.0, "burn": 0.0, "fuse": 0.0})
    w.update(1 / 30)
    ev = {e["oil"]: e["radius"] for e in w.drain_events() if e["type"] == "barrel_explode"}
    assert ev[1000.0] > ev[200.0] > 0


def test_fire_sets_a_barrel_off_after_a_moment():
    w = world()
    b = w.barrels[0]
    w.add_fire(0, b["x"], b["y"], data.FireDef(kind="patch", radius=1.5, duration=10.0,
                                               intensity=1.0))
    run(w, data.BARREL_FIRE_FUSE + 1.0)
    assert b not in w.barrels


def test_harvester_wreck_blast_sets_off_a_barrel():
    w = world()
    b = w.barrels[0]
    h = w.spawn_unit(1, "harvester", b["x"] + 20, b["y"])
    h.cargo = h.defn.cargo_capacity
    w.kill(h)
    run(w, 2)
    assert b not in w.barrels


def test_barrels_are_saved_and_old_saves_have_none():
    w = world()
    w.barrels.pop(0)
    w2 = World.from_dict(w.to_dict())
    assert [b["id"] for b in w2.barrels] == [b["id"] for b in w.barrels]
    assert w2.next_barrel_id == w.next_barrel_id
    d = w.to_dict()
    del d["barrels"], d["next_barrel_id"]
    assert World.from_dict(d).barrels == []


# ---------------------------------------------------------------------------
# UI: the oil-drop cursor, the hover plate and the right-click collect
# ---------------------------------------------------------------------------
import sys

import pygame
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_content_ui import bank, click, motion  # noqa: E402,F401
from test_v7_front import make_app  # noqa: E402,F401
from wasteland.input import CURSORS, _make_cursor  # noqa: E402


def barrel_scene(app):
    g = app.top
    w = g.world
    b = w.barrels[0]
    m = w.map
    p = w.players[0]
    tx, ty = int(b["x"] // TILE), int(b["y"] // TILE)
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            if m.in_bounds(tx + dx, ty + dy):
                p.explored[(ty + dy) * m.width + tx + dx] = True
    h = w.spawn_unit(0, "bulldozer", b["x"] + 4 * TILE, b["y"])
    w.apply_tanker(h, True)                            # barrels are loaded by tankers
    motion(app, (500, 360))
    g.camera.center_on(b["x"], b["y"])
    app.step(1 / 60)
    g.input.select_ids([h.id])
    app.step(1 / 60)
    return g, w, b, h


def screen_at(g, b, dx=0):
    cam = g.camera
    return (int(b["x"] - cam.x + cam.view_rect.x) + dx, int(b["y"] - cam.y + cam.view_rect.y))


def test_collect_cursor_is_drawn_and_listed():
    assert "collect" in CURSORS
    surf, hot = _make_cursor("collect")
    assert surf.get_width() >= 16 and 0 <= hot[0] < surf.get_width()


def test_hover_shows_the_oil_drop_cursor_and_right_click_fetches_the_barrel(make_app):
    app = make_app()
    g, w, b, h = barrel_scene(app)
    oil_id = b["id"]
    for dx in (0, 10, 25):                         # a generous hit area
        pos = screen_at(g, b, dx)
        motion(app, pos)
        assert g.input.cursor_kind(pos) == "collect"
    far = screen_at(g, b, 80)
    motion(app, far)
    assert g.input.cursor_kind(far) == "move"
    pos = screen_at(g, b, 6)
    motion(app, pos)
    w.players[0].oil = 100.0                    # room in the storage (limit 2500)
    oil0 = w.players[0].oil
    click(app, pos, 3)
    assert h.order == "move"
    for _ in range(900):
        w.update(1 / 30)
        if not any(x["id"] == oil_id for x in w.barrels):
            break
    assert h.cargo >= min(100, 1) or w.players[0].oil > oil0       # loaded (or even delivered)


def test_no_oil_drop_cursor_for_units_that_cannot_collect_or_unseen_barrels(make_app):
    app = make_app()
    g, w, b, h = barrel_scene(app)
    soldier = w.spawn_unit(0, "soldier", b["x"] + 3 * TILE, b["y"])
    g.input.select_ids([soldier.id])
    pos = screen_at(g, b)
    motion(app, pos)
    assert g.input.cursor_kind(pos) != "collect"
    g.input.select_ids([h.id])
    w.players[0].explored[:] = bytearray(len(w.players[0].explored)) \
        if isinstance(w.players[0].explored, bytearray) else [False] * len(w.players[0].explored)
    if w.fog_of_war:
        motion(app, pos)
        assert g.input.cursor_kind(pos) != "collect"


def test_hover_plate_names_the_barrel_and_its_oil(make_app, monkeypatch):
    app = make_app()
    g, w, b, h = barrel_scene(app)
    pos = screen_at(g, b)
    motion(app, pos)
    seen = []
    monkeypatch.setattr(g.input, "_plate", lambda surf, p, lines, below=18: seen.extend(
        t for t, *_ in lines))
    assert g.input._draw_barrel_label(pygame.display.get_surface())
    assert any(f"+{int(b['oil'])}" in t for t in seen)
