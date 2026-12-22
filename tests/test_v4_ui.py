"""UI tests for the faction update (docs/ARCHITECTURE.md section 11): the
asymmetric build / train / research menus (Raiders: Torcher, Barrel Slinger,
Napalm, no sniper; Coalition: cruise missile launcher), the launcher panel
(BUY MISSILE, load progress, LAUNCH with a visible-only target, lock and
confirm, minimap targeting), missile notifications for both sides, the
ignite cursor on oil rigs, the catapult's minimum range hint, fire info in
the selection panel, the new sounds and the New Game cards.

The real App is driven headlessly with posted pygame events, like a player
(see tests/test_integration.py and tests/test_content_ui.py).
"""
import dataclasses
import math
import re

import pygame
import pytest

from test_content_ui import (bank, click, fast_forward, hq_tile, key, look_at,  # noqa: F401
                             motion, own, place, run_until, screen_of)
from wasteland import data, models
from wasteland.app import App, GameScene
from wasteland.hud import (ABILITY_KEY_NAMES, ABILITY_KEYS, ABILITY_ORDER, BUILDING_ABILITIES,
                           BUTTON_KEYS, _fire_traits, _label_fit, _short_name, weapon_text)
from wasteland.input import (CURSORS, MINIMAP_TARGET_MODES, TARGET_CURSORS, TARGET_MODES,
                             _make_cursor)
from wasteland.settings import TILE, UserSettings

NEW_UNITS = ("flamethrower", "catapult_truck")
NEW_BUILDINGS = ("missile_launcher",)
# models that stand in for roles whose models are not there yet (only used
# while data.PENDING_MODEL_ROLES still lists them and models.py lacks them)
_STAND_INS = {"flamethrower": "soldier", "catapult_truck": "rocket_truck",
              "missile_launcher": "power_plant"}


# ---------------------------------------------------------------------------
# fixtures and helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def faction_roles(monkeypatch):
    """Make the faction update's roles visible in the menus.

    While the graphics owner has not cleared ``data.PENDING_MODEL_ROLES`` the
    roles are kept out of the menus (and out of ``BuildingDef.produces``);
    the UI must handle them all the same, so this fixture shows them, with a
    stand-in model where models.py has none yet.  Everything is restored
    afterwards.
    """
    added = []
    for role, sub in _STAND_INS.items():
        table = models._BUILDING_BUILDERS if role in NEW_BUILDINGS else models._UNIT_BUILDERS
        if role not in table:
            monkeypatch.setitem(table, role, table[sub])
            added.append(role)
    if data.PENDING_MODEL_ROLES:
        monkeypatch.setattr(data, "PENDING_MODEL_ROLES", ())
        monkeypatch.setattr(data, "UNIT_ROLES", data.ALL_UNIT_ROLES)
        monkeypatch.setattr(data, "BUILDING_ROLES", data.ALL_BUILDING_ROLES)
        monkeypatch.setattr(data, "CONSTRUCTION_MENU", data._CONSTRUCTION_ORDER)
        for k, d in data._build_buildings().items():
            monkeypatch.setitem(data.BUILDINGS, k, d)
    for (fid, brole), d in list(data.BUILDINGS.items()):
        extra = tuple(r for r in NEW_UNITS
                      if data.unit_available(fid, r) and r not in d.produces
                      and brole in data.unit_def(fid, r).produced_at)
        if extra:
            monkeypatch.setitem(data.BUILDINGS, (fid, brole),
                                dataclasses.replace(d, produces=d.produces + extra))
    yield
    for role in added:                  # no stand-in model may outlive the test
        for cache in (models._unit_cache, models._building_cache):
            for k in [k for k in cache if role in k]:
                cache.pop(k, None)


@pytest.fixture()
def make_app(bank, tmp_path, monkeypatch):  # noqa: F811
    """``make_app(faction)`` -> a headless App in a quick-started game."""
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))

    def make(faction="coalition"):
        pygame.event.clear()
        a = App(["--quickstart", faction, "--seed", "11", "--map-size", "small", "--no-sound",
                 "--windowed"], settings=UserSettings(), sprites=bank)
        a.force_mouse_focus = False
        for _ in range(400):
            if isinstance(a.top, GameScene):
                break
            a.step(1 / 30)
        assert isinstance(a.top, GameScene)
        return a
    yield make
    pygame.event.clear()


def select(app, ents):
    g = app.top
    g.input.select_ids([e.id for e in ents])
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    app.step(1 / 60)


def abil(g, role):
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    return next((b for b in g.hud.ability_buttons if b.role == role), None)


def roles(g):
    return [b.role for b in g.hud.ability_buttons]


def button(g, role):
    g.hud._refresh_buttons()
    return next((b for b in g.hud.buttons if b.role == role), None)


def info(g, e):
    return [t for t, _ in g.hud._ability_lines(e) if t != "bar"]


def blines(g, b):
    return [t for t, _ in g.hud._building_lines(b) if t != "bar"]


def notes(g):
    return g.hud.notifications.texts()


def press(app, k, mod=0):
    key(app, k, mod)
    app.top.hud.update(0.0)


def powered(w, n=3):
    c = hq_tile(w)
    for i in range(n):
        place(w, "power_plant", (c[0] - 8 + 8 * i, c[1] + 8))


def launcher(app, ready=False):
    """A powered coalition base with a science center and a selected,
    completed missile launcher (optionally with a loaded missile)."""
    g = app.top
    w = g.world
    c = hq_tile(w)
    powered(w)
    place(w, "science_center", (c[0] - 7, c[1] + 4))
    ml = place(w, "missile_launcher", (c[0] + 7, c[1] + 4))
    if ready:
        ml.missile_state = "ready"
        ml.missile_progress = 1.0
    fast_forward(app, 0.3)
    select(app, [ml])
    return ml


def visible_enemy(app, role="power_plant"):
    """An enemy building close to the player's base (inside its vision)."""
    w = app.top.world
    c = hq_tile(w)
    fw, fh = data.building_def(w.players[1].faction, role).footprint

    def seen(tx, ty):
        # the footprint and a one-tile margin are visible to player 0, so a
        # minimap pixel (which rounds the point) still lands in vision
        return all(w.can_target_missile(0, (x + 0.5) * TILE, (y + 0.5) * TILE)
                   for x in range(tx - 1, tx + fw + 1) for y in range(ty - 1, ty + fh + 1))

    e = None
    cx, cy = c[0] + 4, c[1] - 9
    for r in range(0, 12):
        for ty in range(cy - r, cy + r + 1):
            for tx in range(cx - r, cx + r + 1):
                if e is None and max(abs(tx - cx), abs(ty - cy)) == r and seen(tx, ty) \
                        and w.can_place(1, role, tx, ty) \
                        and all(w.ground_passable(x, y) for x in range(tx - 1, tx + fw + 1)
                                for y in range(ty - 1, ty + fh + 1) if w.map.in_bounds(x, y)):
                    e = w.spawn_building(1, role, tx, ty)
    if e is None:                    # no fully visible spot: the old behaviour
        e = place(w, role, (cx, cy), pid=1)
    fast_forward(app, 0.3)
    assert w.can_target_missile(0, e.x, e.y)
    return e


def fogged_point(w, pid=0):
    """A map point far from the player's base that is not visible now."""
    W, H = w.map.width * TILE, w.map.height * TILE
    for x, y in ((W - 200, 300), (300, H - 300), (W - 300, H - 300), (300, 300)):
        if not w.can_target_missile(pid, x, y):
            return x, y
    raise AssertionError("no fogged point")


def minimap_point(g, x, y):
    hud = g.hud
    mm = hud.minimap_rect
    return (mm.x + int(hud.mm_off[0] + x * hud.mm_scale),
            mm.y + int(hud.mm_off[1] + y * hud.mm_scale))


def capture_plates(monkeypatch, g):
    """Record the text lines of every overlay plate the input layer draws."""
    seen = []
    orig = g.input._plate

    def rec(surf, pos, lines, *a, **k):
        seen.append([ln[0] for ln in lines])
        return orig(surf, pos, lines, *a, **k)
    monkeypatch.setattr(g.input, "_plate", rec)
    return seen


def enemy_rig(w, pid=1):
    """A completed oil rig of ``pid`` on the oil field nearest to player 0."""
    c = hq_tile(w)
    fields = sorted(w.map.oil_fields, key=lambda f: (f.tiles[0][0] - c[0]) ** 2
                    + (f.tiles[0][1] - c[1]) ** 2)
    for f in fields:
        for tx, ty in f.tiles:
            if w.can_place(pid, "oil_rig", tx, ty):
                return w.spawn_building(pid, "oil_rig", tx, ty)
    raise AssertionError("no oil field free")


# ---------------------------------------------------------------------------
# static checks
# ---------------------------------------------------------------------------

def test_missile_abilities_have_keys_glyph_cursors():
    assert {"buy_missile", "launch"} <= set(ABILITY_ORDER)
    assert set(ABILITY_ORDER) == set(ABILITY_KEYS) == set(ABILITY_KEY_NAMES)
    assert ABILITY_KEYS["buy_missile"] == pygame.K_b and ABILITY_KEY_NAMES["buy_missile"] == "B"
    assert ABILITY_KEYS["launch"] == pygame.K_n and ABILITY_KEY_NAMES["launch"] == "N"
    assert {"buy_missile", "launch"} <= set(BUILDING_ABILITIES)
    assert "launch" in TARGET_MODES and "launch" in MINIMAP_TARGET_MODES
    assert TARGET_CURSORS["launch"] == "missile"
    for kind in ("missile", "missile_off", "ignite"):
        assert kind in CURSORS
        surf, hot = _make_cursor(kind)
        assert surf.get_width() > 8 and 0 <= hot[0] < surf.get_width()
    # the 14th build menu entry has a key, and the positional keys are unique
    assert len(BUTTON_KEYS) >= 14 and len(set(BUTTON_KEYS)) == len(BUTTON_KEYS)
    for fid in data.FACTION_IDS:
        # the 17th entry (the harbor) is click-only: it has no positional key
        assert len(data.construction_menu(fid)) <= len(BUTTON_KEYS) + 1


def test_texts_for_lobbed_and_fire_weapons():
    cat = data.unit_def("raiders", "catapult_truck")
    assert "(min 3 tiles)" in weapon_text(cat)
    assert "(ground only)" in weapon_text(cat)
    assert "min" not in weapon_text(data.unit_def("raiders", "soldier"))
    traits = _fire_traits(cat.weapons)
    assert any("burning ground" in t for t in traits)
    assert any("oil rigs on fire" in t for t in _fire_traits(("flamethrower",)))
    assert _fire_traits(("rifle",)) == []
    # long names lose leading words, but keep at least two
    assert _short_name("Cruise Missile Launcher", 70) == "Missile Launcher"
    assert _short_name("Cannon Truck", 10) == "Cannon Truck"
    assert _short_name("Factory", 10) == "Factory"


# ---------------------------------------------------------------------------
# faction-specific menus
# ---------------------------------------------------------------------------

def test_coalition_menus_have_the_launcher_and_the_sniper(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    c = hq_tile(w)
    powered(w)
    bar = place(w, "barracks", (c[0] - 7, c[1] - 4))
    fac = place(w, "vehicle_factory", (c[0] + 7, c[1] - 4))
    w.players[0].oil = 9000
    select(app, own(w, "bulldozer"))
    b = button(g, "missile_launcher")
    assert b is not None and not b.enabled
    assert b.reason == "Requires Science Center"
    sc = place(w, "science_center", (c[0] - 7, c[1] + 4))
    fast_forward(app, 0.2)
    select(app, own(w, "bulldozer"))
    assert button(g, "missile_launcher").enabled
    app.draw()
    select(app, [bar])
    trains = [x.role for x in g.hud.buttons if x.kind == "train"]
    assert "sniper" in trains and "flamethrower" not in trains
    select(app, [fac])
    assert "catapult_truck" not in [x.role for x in g.hud.buttons]
    select(app, [sc])
    research = [x.role for x in g.hud.buttons if x.kind == "research"]
    assert "napalm" not in research and "cannon_150mm" in research


def test_raiders_menus_have_torcher_slinger_napalm(make_app, monkeypatch):
    app = make_app("raiders")
    g = app.top
    w = g.world
    c = hq_tile(w)
    powered(w)
    bar = place(w, "barracks", (c[0] - 7, c[1] - 4))
    fac = place(w, "vehicle_factory", (c[0] + 7, c[1] - 4))
    sc = place(w, "science_center", (c[0] - 7, c[1] + 4))
    w.players[0].oil = 9000
    fast_forward(app, 0.2)
    select(app, own(w, "bulldozer"))
    assert "missile_launcher" not in [x.role for x in g.hud.buttons]
    select(app, [bar])
    trains = [x.role for x in g.hud.buttons if x.kind == "train"]
    assert "flamethrower" in trains and "sniper" not in trains
    fb = button(g, "flamethrower")
    assert fb.enabled and fb.name == "Torcher"
    click(app, fb.rect.center)
    assert w.players[0].oil == 9000 - data.unit_def("raiders", "flamethrower").cost
    select(app, [fac])
    cb = button(g, "catapult_truck")
    assert cb is not None and cb.enabled and cb.name == "Barrel Slinger"
    motion(app, cb.rect.center)
    g.hud.update(0.0)
    app.draw()                                   # tooltip with "(min 3 tiles)"
    select(app, [sc])
    nb = button(g, "napalm")
    assert nb is not None and nb.kind == "research" and nb.enabled
    click(app, nb.rect.center)
    g.hud.update(0.0)
    assert button(g, "napalm").state == "active"
    app.draw()


def test_legacy_raider_sniper_still_works_in_the_ui(make_app):
    """Old saves may contain Raiders snipers: they select, draw and mark."""
    app = make_app("raiders")
    g = app.top
    w = g.world
    h = own(w, "main_building")[0]
    sn = w.spawn_unit(0, "sniper", h.x + 80, h.y + 80)
    select(app, [sn])
    look_at(app, sn)
    assert "mark" in roles(g)
    app.draw()


# ---------------------------------------------------------------------------
# cruise missile launcher panel
# ---------------------------------------------------------------------------

def test_launcher_panel_buy_cancel_load_and_ready(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    p = w.players[0]
    ml = launcher(app)
    assert roles(g) == ["buy_missile", "launch", "power", "sell"]
    p.oil = 1000
    b = abil(g, "buy_missile")
    assert not b.enabled and b.reason == "Not enough oil (3500 needed)"
    assert b.status == "3500 OIL"
    lb = abil(g, "launch")
    assert not lb.enabled and lb.status == "NO MISSILE" and lb.reason == "Buy a missile first"
    press(app, pygame.K_n)                       # nothing to launch: no target mode
    assert g.input.target_mode is None
    p.oil = 8000
    press(app, pygame.K_b)
    assert p.oil == 4500 and ml.missile_state == "loading"
    fast_forward(app, 3.0)
    assert any(t.startswith("Missile bought - loading (05:00)") for t in notes(g))
    b = abil(g, "buy_missile")
    assert not b.enabled and b.reason.startswith("A missile is loading (")
    assert b.status.startswith("LOAD ") and b.progress is not None
    lb = abil(g, "launch")
    assert not lb.enabled and re.fullmatch(r"\d\d:\d\d", lb.status)
    assert any(t.startswith("Loading missile") and "left" in t for t in blines(g, ml))
    app.draw()
    # right-click on BUY MISSILE cancels the loading missile with a full refund
    click(app, abil(g, "buy_missile").rect.center, button=3)
    assert ml.missile_state == "" and p.oil == 8000
    fast_forward(app, 0.2)
    assert any(t.startswith("Missile cancelled: +3500") for t in notes(g))
    # buy again and let it finish
    click(app, abil(g, "buy_missile").rect.center)
    assert ml.missile_state == "loading"
    ml.missile_progress = 0.999
    fast_forward(app, 1.0)
    assert ml.missile_state == "ready"
    assert "Missile ready" in notes(g)
    lb = abil(g, "launch")
    assert lb.enabled and lb.status == "READY"
    b = abil(g, "buy_missile")
    assert not b.enabled and b.status == "LOADED"
    assert b.reason == "A missile is already loaded - launch it first"
    assert "MISSILE READY - launch it (N)" in blines(g, ml)
    app.draw()


def test_loading_halts_while_disabled(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    ml = launcher(app)
    w.players[0].oil = 8000
    press(app, pygame.K_b)
    press(app, pygame.K_o)                       # DISABLE
    assert not ml.enabled
    prog = ml.missile_progress
    fast_forward(app, 2.0)
    assert ml.missile_progress == prog
    b = abil(g, "buy_missile")
    assert b.status == "HALTED"
    assert any(t.startswith("Loading halted") for t in blines(g, ml))
    ml.missile_state = "ready"
    press(app, pygame.K_n)                       # a disabled launcher cannot fire
    assert g.input.target_mode is None
    assert abil(g, "launch").reason == "Disabled"


# ---------------------------------------------------------------------------
# missile targeting
# ---------------------------------------------------------------------------

def test_launch_locks_a_visible_target_and_fires_on_the_second_click(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    ml = launcher(app, ready=True)
    enemy = visible_enemy(app)
    press(app, pygame.K_n)
    assert g.input.target_mode == "launch"
    assert abil(g, "launch").active
    g.camera.center_on(enemy.x, enemy.y + 80)
    app.step(1 / 60)
    pe = screen_of(g, enemy)
    motion(app, pe)
    assert g.cursor_kind(pe) == "missile"
    prev = g.input.missile_preview(enemy.x, enemy.y)
    assert enemy.defn.name in prev["destroys"]
    app.draw()                                   # the blast preview
    click(app, pe)                               # 1st click: lock
    assert g.input.missile_lock is not None
    assert g.input.target_mode == "launch" and ml.missile_state == "ready"
    app.draw()
    click(app, pe)                               # 2nd click: fire
    assert g.input.target_mode is None and g.input.missile_lock is None
    assert ml.missile_state == ""
    assert w.missiles_in_flight(0)
    assert abil(g, "launch").status == "IN FLIGHT"
    app.draw()                                   # missile on the minimap / map
    fast_forward(app, 0.3)
    assert "Missile launched" in notes(g)
    assert run_until(app, lambda: not enemy.alive, 8.0)
    fast_forward(app, 0.3)
    assert f"Enemy {enemy.defn.name} destroyed by missile" in notes(g)


def test_launch_refuses_fogged_targets(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    ml = launcher(app, ready=True)
    fx, fy = fogged_point(w)
    press(app, pygame.K_n)
    g.camera.center_on(fx, fy)
    app.step(1 / 60)
    pf = g.camera.world_to_screen(fx, fy)
    motion(app, pf)
    assert g.cursor_kind(pf) == "missile_off"
    app.draw()                                   # red preview + "Target must be visible"
    click(app, pf)
    assert g.input.missile_lock is None and ml.missile_state == "ready"
    assert g.input.target_mode == "launch"       # the player may pick another spot
    assert "Target must be visible" in notes(g)
    # Esc leaves the mode
    press(app, pygame.K_ESCAPE)
    assert g.input.target_mode is None


def test_enter_confirms_and_esc_drops_the_lock(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    ml = launcher(app, ready=True)
    enemy = visible_enemy(app)
    press(app, pygame.K_n)
    g.camera.center_on(enemy.x, enemy.y + 80)
    app.step(1 / 60)
    pe = screen_of(g, enemy)
    click(app, pe)
    assert g.input.missile_lock is not None
    press(app, pygame.K_ESCAPE)                  # cancel: no launch, missile kept
    assert g.input.target_mode is None and g.input.missile_lock is None
    assert ml.missile_state == "ready"
    press(app, pygame.K_n)
    click(app, pe)
    # the lock expires when no confirmation comes
    g.input.update(10.0)
    assert g.input.missile_lock is None and ml.missile_state == "ready"
    click(app, pe)
    press(app, pygame.K_RETURN)
    assert ml.missile_state == "" and w.missiles_in_flight(0)
    assert g.input.target_mode is None


def test_launch_from_the_minimap(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    c = hq_tile(w)
    ml = launcher(app, ready=True)
    place(w, "com_station", (c[0] - 3, c[1] + 12))
    enemy = visible_enemy(app)
    select(app, [ml])
    assert g.hud.radar_online()
    press(app, pygame.K_n)
    mp = minimap_point(g, enemy.x, enemy.y)
    motion(app, mp)
    assert g.cursor_kind(mp) == "missile"
    app.draw()
    click(app, mp)
    assert g.input.missile_lock is not None and ml.missile_state == "ready"
    app.draw()                                   # lock reticle on the minimap
    click(app, mp)
    assert ml.missile_state == "" and w.missiles_in_flight(0)
    # a fogged minimap spot shows the red cursor
    ml.missile_state = "ready"
    press(app, pygame.K_n)
    fx, fy = fogged_point(w)
    assert g.cursor_kind(minimap_point(g, fx, fy)) == "missile_off"


def test_enemy_launch_warns_with_a_banner(make_app, monkeypatch):
    app = make_app("raiders")
    g = app.top
    w = g.world
    c = hq_tile(w)
    h = own(w, "main_building")[0]
    ml = place(w, "missile_launcher", (c[0] + 12, c[1] - 14), pid=1)
    ml.missile_state = "ready"
    monkeypatch.setattr(w, "can_target_missile", lambda pid, x, y: True)
    assert w.cmd_launch_missile(ml.id, h.x + 3 * TILE, h.y + 3 * TILE)
    fast_forward(app, 0.2)
    assert "Missile launch detected!" in notes(g)
    assert "Missile launched" not in notes(g)
    assert g.hud.missile_alert_until > g.hud.time
    select(app, [h])
    look_at(app, h)
    app.draw()                                   # flashing banner
    assert run_until(app, lambda: not w.missiles_in_flight(), 8.0)


# ---------------------------------------------------------------------------
# fire: ignite cursor, rig messages, selection info, labels
# ---------------------------------------------------------------------------

def test_torchers_ignite_an_enemy_rig(make_app):
    app = make_app("raiders")
    g = app.top
    w = g.world
    rig = enemy_rig(w)
    fl = [w.spawn_unit(0, "flamethrower", rig.x - 130 + 20 * i, rig.y + 90) for i in range(3)]
    fast_forward(app, 0.3)
    select(app, fl)
    g.camera.center_on(rig.x, rig.y + 60)
    app.step(1 / 60)
    pr = screen_of(g, rig)
    motion(app, pr)
    assert g.cursor_kind(pr) == "ignite"
    # the ATTACK mode shows the same cursor
    press(app, pygame.K_a)
    assert g.input.target_mode == "attack" and g.cursor_kind(pr) == "ignite"
    press(app, pygame.K_ESCAPE)
    click(app, pr, button=3)
    assert run_until(app, lambda: rig.alive and rig.burning, 20.0)
    fast_forward(app, 0.3)
    assert any(t.startswith("Enemy ") and t.endswith(" set on fire") for t in notes(g))
    assert g.cursor_kind(pr) != "ignite"         # already burning
    select(app, [rig])
    assert any(t.startswith("ON FIRE: ") for t in blines(g, rig))
    app.draw()


def test_own_rig_on_fire_is_reported(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    rig = enemy_rig(w, pid=0)
    fast_forward(app, 0.2)
    assert w.ignite_rig(rig, 1)
    fast_forward(app, 0.2)
    assert f"{rig.defn.name} on fire!" in notes(g)


def test_heavy_in_fire_info_and_fire_label(make_app, monkeypatch):
    app = make_app("coalition")
    g = app.top
    w = g.world
    h = own(w, "main_building")[0]
    hv = w.spawn_unit(0, "heavy", h.x + 200, h.y + 260)
    sol = w.spawn_unit(0, "soldier", h.x - 200, h.y + 260)
    fast_forward(app, 0.1)
    w.add_fire(1, hv.x, hv.y, data.BARREL_FIRE)
    w.add_fire(1, sol.x, sol.y, data.BARREL_FIRE)
    fast_forward(app, 0.2)
    hv.order = "attack"
    assert hv.in_fire(w)
    select(app, [hv])
    lines = info(g, hv)
    assert any(t.startswith("IN FIRE") and "slowed to 50%" in t for t in lines), lines
    if sol.alive and sol.in_fire(w):
        assert any(t.startswith("IN FIRE") and "slowed" not in t for t in info(g, sol))
    # the resting mouse over the fire shows a label with the time left
    seen = capture_plates(monkeypatch, g)
    g.camera.center_on(hv.x, hv.y)
    app.step(1 / 60)
    pos = g.camera.world_to_screen(hv.x + 30, hv.y + 40)
    motion(app, pos)
    g.input._hover_still = 1.0
    g.input.hover_id = None
    app.draw()
    assert any(ln[0] == "Burning ground" and "s left" in ln[1] for ln in seen), seen
    # fire is voiced by the throttled crackle: the game collects visible fires
    assert g.visible_fires()


def test_catapult_minimum_range_hint(make_app, monkeypatch):
    app = make_app("raiders")
    g = app.top
    w = g.world
    h = own(w, "main_building")[0]
    cats = [w.spawn_unit(0, "catapult_truck", h.x - 300 + 40 * i, h.y + 260) for i in range(2)]
    foe = w.spawn_unit(1, "buggy", cats[0].x + 50, cats[0].y + 20)
    assert run_until(app, lambda: w.is_visible_to(foe, 0), 2.0)
    select(app, cats)
    g.camera.center_on(cats[0].x, cats[0].y)
    app.step(1 / 60)
    seen = capture_plates(monkeypatch, g)
    pf = screen_of(g, foe)
    motion(app, pf)
    app.draw()
    assert any(ln[0] == "TOO CLOSE" for ln in seen), seen
    # an aircraft cannot be hit at all
    seen.clear()
    w.kill(foe)
    heli = w.spawn_unit(1, "light_heli", cats[0].x + 150, cats[0].y)
    run_until(app, lambda: w.is_visible_to(heli, 0), 2.0)
    ph = screen_of(g, heli)
    motion(app, ph)
    app.draw()
    if g.input._target_entity(*g.camera.screen_to_world(*ph)) is heli:
        assert any(ln[0] == "GROUND TARGETS ONLY" for ln in seen), seen
    # far enough away: no hint
    seen.clear()
    w.kill(heli)
    far = w.spawn_unit(1, "buggy", cats[0].x + 6 * TILE, cats[0].y)
    run_until(app, lambda: w.is_visible_to(far, 0), 2.0)
    motion(app, screen_of(g, far))
    app.draw()
    assert not any(ln[0] in ("TOO CLOSE", "GROUND TARGETS ONLY") for ln in seen), seen


# ---------------------------------------------------------------------------
# layout at several resolutions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("res", [(1280, 720), (1920, 1080), (1024, 600)])
def test_faction_panels_fit(make_app, res):
    for faction in ("coalition", "raiders"):
        app = make_app(faction)
        app.settings.resolution = res
        app.apply_display_settings()
        try:
            g = app.top
            w = g.world
            c = hq_tile(w)
            powered(w)
            bar = place(w, "barracks", (c[0] - 7, c[1] - 4))
            fac = place(w, "vehicle_factory", (c[0] + 7, c[1] - 4))
            sc = place(w, "science_center", (c[0] - 7, c[1] + 4))
            sel = [own(w, "bulldozer")[:1], [bar], [fac], [sc]]
            if faction == "coalition":
                sel.append([place(w, "missile_launcher", (c[0] + 7, c[1] + 4))])
            else:
                h = own(w, "main_building")[0]
                sel.append([w.spawn_unit(0, r, h.x + 40 * i, h.y + 140)
                            for i, r in enumerate(("flamethrower", "catapult_truck"))])
            fast_forward(app, 0.2)
            for ents in sel:
                select(app, ents)
                app.draw()
                hud = g.hud
                allb = hud.buttons + hud.ability_buttons
                for b in allb:
                    assert hud.ctx_rect.contains(b.rect), (faction, ents[0].role, b.role)
                    assert not any(b.rect.colliderect(o.rect) for o in allb if o is not b), \
                        (b.role, [(o.role, o.rect) for o in allb])
                if res[1] >= 720:
                    for b in hud.buttons:
                        if b.kind in ("build", "train"):
                            assert _label_fit(b.name, b.rect.w - 8) is not None, b.name
                    for b in hud.ability_buttons:
                        assert _label_fit(b.name, b.rect.w - 8) is not None, b.name
        finally:
            app.settings.resolution = (1280, 720)
            app.apply_display_settings()


# ---------------------------------------------------------------------------
# sounds and menus
# ---------------------------------------------------------------------------

def test_sound_voices_the_faction_update():
    from wasteland.sound import SoundManager
    t = [0.0]
    sm = SoundManager(0.5, clock=lambda: t[0])
    if not sm.enabled:
        pytest.skip("mixer unavailable")
    new = {"flame", "barrel_throw", "barrel_impact", "ignite", "crackle", "missile_launch",
           "missile_incoming", "missile_blast", "missile_alarm", "missile_ready", "lock"}
    assert new <= set(sm.sounds)
    played = []
    sm.play = lambda name, *a, **k: played.append(name) or True
    sm.human_pid = 0
    cases = [
        ({"type": "shot", "weapon": "flamethrower", "x": 0, "y": 0}, ["flame"]),
        ({"type": "shot", "weapon": "fire_barrel", "x": 0, "y": 0}, ["barrel_throw"]),
        ({"type": "barrel_impact", "pid": 1, "x": 0, "y": 0}, ["barrel_impact"]),
        ({"type": "ignite", "pid": 1, "x": 0, "y": 0}, ["crackle"]),
        ({"type": "rig_burning", "pid": 1, "by": 0, "x": 0, "y": 0}, ["ignite"]),
        ({"type": "rig_burning", "pid": 0, "by": 1, "x": 0, "y": 0}, ["ignite", "alert"]),
        ({"type": "missile_impact", "pid": 1, "x": 0, "y": 0, "radius": 80}, ["missile_blast"]),
        ({"type": "missile_warning", "pid": 0, "eta": 3.0}, ["missile_alarm"]),
        ({"type": "missile_warning", "pid": 1, "eta": 3.0}, []),
        ({"type": "missile_ready", "pid": 0}, ["missile_ready"]),
        ({"type": "missile_ready", "pid": 1}, []),
        ({"type": "missile_bought", "pid": 0}, ["hydraulic"]),
        ({"type": "missile_cancelled", "pid": 0}, ["click"]),
    ]
    for ev, names in cases:
        played.clear()
        sm.handle(ev)
        assert played == names, ev
    # the launch roars now, the incoming howl is scheduled for just before the hit
    played.clear()
    sm.handle({"type": "missile_launched", "pid": 0, "x": 0, "y": 0, "tx": 900.0,
               "ty": 900.0, "eta": 3.0})
    assert played == ["missile_launch"]
    sm.update()
    assert played == ["missile_launch"]
    t[0] = 2.5
    sm.update()
    assert played == ["missile_launch", "missile_incoming"]
    sm.update()
    assert played.count("missile_incoming") == 1
    # fire ambience: nothing without fires, the crackle with them
    played.clear()
    assert not sm.fire_ambience([])
    assert sm.fire_ambience([(100.0, 100.0), (140.0, 90.0)])
    assert played == ["crackle"]
    sm.schedule(1.0, "lock")
    sm.stop_all()
    t[0] = 10.0
    played.clear()
    sm.update()
    assert played == []


def test_crackle_is_throttled():
    from wasteland.sound import SoundManager
    t = [0.0]
    sm = SoundManager(0.5, clock=lambda: t[0])
    if not sm.enabled:
        pytest.skip("mixer unavailable")
    assert sm.fire_ambience([(10.0, 10.0)])
    assert not sm.fire_ambience([(10.0, 10.0)])   # too soon
    t[0] = 5.0
    assert sm.fire_ambience([(10.0, 10.0)])


def test_new_game_cards_list_the_faction_specials(make_app):
    from wasteland.menus import NewGameScene, faction_specials
    raid = dict(faction_specials("raiders"))
    coal = dict(faction_specials("coalition"))
    assert raid.get("Torcher") == "infantry"
    assert raid.get("Barrel Slinger") == "vehicle"
    assert raid.get("Napalm") == "upgrade"
    assert "Sniper" not in raid and "Deadeye" not in raid
    assert coal.get("Sniper") == "infantry"
    assert coal.get("Cruise Missile Launcher") == "building"
    assert not set(raid) & set(coal)
    app = make_app("coalition")
    app.push(NewGameScene(app))
    app.step(1 / 60)
    app.draw()


def test_napalm_icon_and_math():
    from wasteland.hud import upgrade_icon
    pygame.display.init()
    img = upgrade_icon("napalm", "raiders", (60, 40))
    assert img.get_size() == (60, 40)
    up = data.upgrade_def("raiders", "napalm")
    assert math.isclose(up.fire_damage_mult, 1.4) and math.isclose(up.fire_duration_mult, 1.5)
