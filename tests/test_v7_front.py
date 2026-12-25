"""UI / graphics / sound / AI tests for the artillery & transport update
(docs/ARCHITECTURE.md section 13): the Artillery name and its Com Station
prereq, the heavy tank's Science Center prereq, FIRE AT MARK / CLEAR MARK,
the mark range rings and the dead zone, ATTACK as a force attack (own,
neutral and ground targets, bombard and ram cursors), the Atlas transport
UI (board, load, unload, passengers, mode switch on the pad with bombs),
the exploding harvester's fireball, the bulldozer ram and the Raiders'
Scrap Plating, and the AI's use of all of it.

The real App is driven headlessly with posted pygame events, like a player
(see tests/test_integration.py and tests/test_content_ui.py).
"""
import json
import math

import pygame
import pytest

from test_content_ui import (bank, click, fast_forward, hq_tile, key, motion, own,  # noqa: F401
                             place, run_until, screen_of)
from wasteland import ai as ai_mod
from wasteland import data
from wasteland.ai import ABILITY_ORDERS, AIController
from wasteland.app import App, GameScene
from wasteland.effects import Effects
from wasteland.hud import ABILITY_KEY_NAMES, ABILITY_KEYS, ABILITY_ORDER, WIDE_ABILITIES
from wasteland.input import ATTACK_CURSORS, CURSORS, SMART_CURSORS, _make_cursor
from wasteland.settings import SIM_DT, TILE, UserSettings

from test_world import T, arena


# ---------------------------------------------------------------------------
# fixtures and helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def make_app(bank, tmp_path, monkeypatch):  # noqa: F811
    """``make_app(faction)`` -> a headless App in a quick-started game.

    The map is the one of map generator 7: the scenes here and in the files that import this
    fixture place units at fixed offsets from the base of player 0 in its south-east corner
    (north of it room for a mark; generator 8 starts it in the north, next to oil)."""
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    monkeypatch.setattr("wasteland.preview.GENERATOR_VERSION", 7)     # (LoadingScene's map)
    monkeypatch.setattr("wasteland.world.GENERATOR_VERSION", 7)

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
        assert a.top.world.map.generator == 7
        a.top.world.players[0].oil = 50000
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


def button(g, role):
    g.hud._refresh_buttons()
    return next((b for b in g.hud.buttons if b.role == role), None)


def info(g, e):
    return [t for t, _ in g.hud._ability_lines(e) if t != "bar"]


def at(g, x, y):
    return g.camera.world_to_screen(x, y)


def view(app, x, y):
    app.top.camera.center_on(x, y)
    app.step(1 / 60)


def artillery_scene(app):
    """A sniper with a mark full of enemy soldiers north of the base, two
    fortified artillery between the mark's rings and a mobile one."""
    g = app.top
    w = g.world
    hx, hy = hq_tile(w)
    mx, my = T(hx + 8), T(hy - 12)
    sn = w.spawn_unit(0, "sniper", T(hx + 4), T(hy - 4))
    assert w.cmd_mark(sn.id, mx, my)
    foes = [w.spawn_unit(1, "soldier", mx + (i - 1) * 20, my + 10) for i in range(3)]
    arts = [w.spawn_unit(0, "cannon_truck", T(hx + 8 + dx), T(hy + dy))
            for dx, dy in ((-6, 2), (6, 3))]
    w.cmd_fortify([u.id for u in arts], True)
    fast_forward(app, 3.5)
    assert all(u.fortified for u in arts)
    mobile = w.spawn_unit(0, "cannon_truck", T(hx - 3), T(hy + 3))
    view(app, mx, (my + arts[0].y) / 2)
    return sn, w.mark_of(sn.id), arts, mobile, foes


def transport_scene(app, n=8):
    """A transport Atlas next to the base and ``n`` own infantry."""
    w = app.top.world
    hx, hy = hq_tile(w)
    atlas = w.spawn_unit(0, "heavy_heli", T(hx + 3), T(hy - 4))
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    kinds = ["soldier"] * max(0, n - 2) + ["medic", "sniper"]
    troops = [w.spawn_unit(0, kinds[i], T(hx - 4) + (i % 4) * 14, T(hy + 5) + (i // 4) * 14)
              for i in range(n)]
    view(app, T(hx), T(hy + 2))
    return atlas, troops


# ---------------------------------------------------------------------------
# registry: hotkeys, cursors, names
# ---------------------------------------------------------------------------

def test_new_ability_buttons_have_conflict_free_hotkeys():
    for role in ("fire_mark", "clear_mark"):
        assert role in ABILITY_ORDER and role in ABILITY_KEYS
    assert ABILITY_KEYS["fire_mark"] == pygame.K_t and ABILITY_KEY_NAMES["fire_mark"] == "T"
    assert ABILITY_KEYS["clear_mark"] == pygame.K_x and ABILITY_KEY_NAMES["clear_mark"] == "X"
    keys = [ABILITY_KEYS[r] for r in ABILITY_ORDER if r in ABILITY_KEYS]
    # (abilities that share a key never appear on the same unit: FORTIFY /
    # SALVO, REARM / RECON, the building pair SELL / SELL unit, and POWER / PATROL)
    # (DETECTOR is a main-building command, TANKER shares G with the helicopter's MODE,
    # DELIVER URANIUM shares H with DETONATE: no bulldozer plants charges - section 46)
    shared = {pygame.K_f, pygame.K_r, pygame.K_DELETE, pygame.K_o, pygame.K_c, pygame.K_g,
              pygame.K_h,
              pygame.K_b, pygame.K_v, pygame.K_p,   # section 89: BARRELS, GUN RUN, PARADROP
              pygame.K_n}   # section 118: SMOKE (tank) / LAUNCH (building)
    for k in set(keys) - shared:
        assert keys.count(k) == 1, pygame.key.name(k)
    assert "fire_mark" in WIDE_ABILITIES


def test_force_attack_cursors_are_drawn():
    for kind in ("force_attack", "attack_ground", "bombard", "ram"):
        assert kind in CURSORS
        surf, hot = _make_cursor(kind)
        assert isinstance(surf, pygame.Surface) and surf.get_width() >= 16
        assert 0 <= hot[0] < surf.get_width() and 0 <= hot[1] < surf.get_height()
    assert {"bombard", "ram"} <= set(SMART_CURSORS)
    assert set(ATTACK_CURSORS) == {"attack", "force_attack", "attack_ground", "bomb", "ram",
                                   "bombard"}


def test_artillery_name_and_prerequisites_in_the_factory_menu(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    c = hq_tile(w)
    for i in range(3):
        place(w, "power_plant", (c[0] - 8 + 8 * i, c[1] + 8))
    place(w, "barracks", (c[0] - 7, c[1] - 4))
    fac = place(w, "vehicle_factory", (c[0] + 7, c[1] - 4))
    fast_forward(app, 0.3)
    assert data.unit_def("coalition", "cannon_truck").name == "Artillery"
    select(app, [fac])
    b = button(g, "cannon_truck")
    assert b is not None and not b.enabled and b.reason == "Requires Com Station"
    h = button(g, "heavy")
    assert h is not None and not h.enabled and h.reason == "Requires Science Center"
    app.draw()
    place(w, "com_station", (c[0] - 7, c[1] + 4))
    place(w, "science_center", (c[0] + 7, c[1] + 4))
    fast_forward(app, 0.3)
    select(app, [fac])
    assert button(g, "cannon_truck").enabled and button(g, "heavy").enabled
    motion(app, button(g, "cannon_truck").rect.center)
    fast_forward(app, 1.0)
    app.draw()                                   # the train button's tooltip


# ---------------------------------------------------------------------------
# artillery: FIRE AT MARK, rings, dead zone, CLEAR MARK
# ---------------------------------------------------------------------------

def test_fire_at_mark_button_enabled_between_the_rings_and_bombards(make_app):
    app = make_app()
    g = app.top
    w = g.world
    sn, mark, arts, mobile, foes = artillery_scene(app)
    rings = w.mark_rings(mark)
    for u in arts:
        assert rings["inner"] <= math.hypot(u.x - mark["x"], u.y - mark["y"]) <= rings["outer"]
    select(app, arts)
    b = abil(g, "fire_mark")
    assert b is not None and b.enabled and b.status == "READY" and b.name == "FIRE AT MARK"
    motion(app, b.rect.center)
    app.draw()                                   # tooltip + rings + dead zones
    key(app, pygame.K_t)
    assert [u.order for u in arts] == ["bombard", "bombard"]
    assert abil(g, "fire_mark").status == "FIRING"
    assert any(t.startswith("Bombarding") for t in info(g, arts[0]))
    hp0 = sum(f.hp for f in foes)
    assert run_until(app, lambda: sum(f.hp for f in foes if f.alive) < hp0, 10)
    app.draw()                                   # shells landing inside the mark


def test_fire_at_mark_disabled_with_a_reason(make_app):
    app = make_app()
    g = app.top
    w = g.world
    sn, mark, arts, mobile, foes = artillery_scene(app)
    select(app, [mobile])
    b = abil(g, "fire_mark")
    assert b is not None and not b.enabled and b.reason == "Fortify first"
    assert b.status == "FORTIFY"
    # fortified, but inside the mark's inner ring: out of range
    close = w.spawn_unit(0, "cannon_truck", mark["x"] + 2.5 * TILE, mark["y"] + 0.5 * TILE)
    w.cmd_fortify([close.id], True)
    fast_forward(app, 3.5)
    assert close.fortified
    select(app, [close])
    b = abil(g, "fire_mark")
    assert not b.enabled and b.reason.startswith("Out of range")
    key(app, pygame.K_t)
    assert close.order != "bombard"
    app.draw()
    # no mark at all: no button
    w.cmd_clear_mark(sn.id)
    assert abil(g, "fire_mark") is None


def test_clear_mark_button_and_marks_have_no_countdown(make_app):
    app = make_app()
    g = app.top
    w = g.world
    sn, mark, arts, mobile, foes = artillery_scene(app)
    select(app, [sn])
    m = abil(g, "mark")
    assert m.status == "MARKED"
    assert not any("s left" in t for t in info(g, sn))
    fast_forward(app, 40.0)                      # marks stay (no 30 s expiry)
    assert w.mark_of(sn.id) is not None
    b = abil(g, "clear_mark")
    assert b is not None and b.enabled
    key(app, pygame.K_x)
    assert w.mark_of(sn.id) is None and abil(g, "clear_mark") is None


def test_attack_on_a_mark_and_right_click_on_a_mark_bombard(make_app):
    app = make_app()
    g = app.top
    w = g.world
    sn, mark, arts, mobile, foes = artillery_scene(app)
    p = at(g, mark["x"] + 12, mark["y"] - 30)
    select(app, arts)
    key(app, pygame.K_a)
    motion(app, p)
    assert g.input.cursor_kind(p) == "bombard"
    app.draw()                                   # BOMBARD MARK preview
    click(app, p)
    assert [u.order for u in arts] == ["bombard", "bombard"]
    key(app, pygame.K_s)
    assert all(u.order != "bombard" for u in arts)
    select(app, arts)
    motion(app, p)
    assert g.input.cursor_kind(p) == "bombard"
    click(app, p, 3)
    assert [u.order for u in arts] == ["bombard", "bombard"]


def test_rings_and_dead_zone_are_drawn(make_app):
    app = make_app()
    g = app.top
    w = g.world
    sn, mark, arts, mobile, foes = artillery_scene(app)
    r = g.renderer
    rings = w.mark_rings(mark)
    assert r._mark_focus([u.id for u in arts], 0) and r._mark_focus([sn.id], 0)
    assert not r._mark_focus([own(w, "patrol_jeep")[0].id], 0)
    # the rings: pixels along the inner ring change when the mark is cleared
    select(app, arts)
    vr = g.camera.view_rect
    pts = [g.camera.world_to_screen(mark["x"] + rings["inner"] * math.cos(a / 64.0),
                                    mark["y"] + rings["inner"] * math.sin(a / 64.0))
           for a in range(403)]
    pts = [p for p in pts if vr.collidepoint(p)]
    assert len(pts) > 10
    motion(app, g.camera.world_to_screen(mark["x"], mark["y"]))
    app.draw()                                   # hovered: labelled rings
    with_mark = app.screen.copy()
    w.cmd_clear_mark(sn.id)
    app.draw()
    diff = sum(1 for p in pts for dx in (-1, 0, 1)
               if with_mark.get_at((p[0] + dx, p[1])) != app.screen.get_at((p[0] + dx, p[1])))
    assert diff > 5
    # selected fortified artillery: the dead zone (red hatched disc)
    u = arts[0]
    view(app, u.x, u.y)
    select(app, [u])
    app.draw()
    sx, sy = g.camera.world_to_screen(u.x, u.y)
    reds = 0
    for dx in range(-90, 91, 6):
        px = app.screen.get_at((int(sx + dx), int(sy + 40)))
        if px.r > px.g + 30 and px.r > px.b + 30:
            reds += 1
    assert reds > 0
    assert any(t.startswith("Dead zone") for t in info(g, u))


# ---------------------------------------------------------------------------
# ATTACK = force attack (J1)
# ---------------------------------------------------------------------------

def test_force_attack_on_own_units_and_the_ground(make_app):
    app = make_app()
    g = app.top
    w = g.world
    buggy = own(w, "patrol_jeep")[0]
    dozer = own(w, "bulldozer")[0]
    view(app, dozer.x, dozer.y)
    select(app, [buggy])
    key(app, pygame.K_a)
    p = screen_of(g, dozer)
    motion(app, p)
    assert g.input.cursor_kind(p) == "force_attack"
    app.draw()
    click(app, p)
    assert buggy.order == "attack" and buggy.target_id == dozer.id
    key(app, pygame.K_s)
    select(app, [buggy])
    key(app, pygame.K_a)
    hx, hy = hq_tile(w)
    gx, gy = T(hx - 5), T(hy + 6)
    q = at(g, gx, gy)
    motion(app, q)
    assert g.input.cursor_kind(q) == "attack_ground"
    app.draw()
    click(app, q)
    assert buggy.order == "attack_ground"
    fast_forward(app, 4.0)
    key(app, pygame.K_s)
    assert buggy.order == "idle"
    # the tooltip explains the force attack
    select(app, [buggy])
    lines = []
    title = g.hud._ability_tooltip(abil(g, "attack"), lines)
    txt = " ".join([title] + [t for t, _ in lines]).lower()
    assert "force" in txt and "own" in txt and "ground" in txt


# ---------------------------------------------------------------------------
# Atlas transport (H1 / H2)
# ---------------------------------------------------------------------------

def test_infantry_board_a_landed_atlas_and_unload(make_app):
    app = make_app()
    g = app.top
    w = g.world
    atlas, troops = transport_scene(app)
    select(app, troops)
    pa = screen_of(g, atlas)
    motion(app, pa)
    assert g.input.cursor_kind(pa) == "pickup"
    app.draw()                                   # BOARD plate
    click(app, pa, 3)
    assert run_until(app, lambda: atlas.touchdown, 30, step=0.05)
    app.draw()                                   # landed, rotor slowing, troops walking
    assert any(t.startswith("Landed") for t in info(g, atlas))
    assert run_until(app, lambda: len(atlas.passengers) == 8, 60)
    select(app, [atlas])
    lines = info(g, atlas)
    assert "Passengers 8/10" in lines
    app.draw()                                   # passenger badge
    u = abil(g, "unload")
    assert u is not None and u.enabled
    # a right-click on open ground only moves it; UNLOAD lands and unloads
    spot = at(g, atlas.x + 150, atlas.y + 60)
    motion(app, spot)
    assert g.input.cursor_kind(spot) != "unload"
    click(app, spot, 3)
    assert atlas.order == "move" and len(atlas.passengers) == 8
    assert run_until(app, lambda: atlas.order != "move", 30)
    click(app, u.rect.center)                    # the UNLOAD button
    assert run_until(app, lambda: not atlas.passengers, 90)
    out = [t for t in troops if t.alive and t.carried_by is None]
    assert len(out) == 8
    assert any("disembarked" in t for t in g.hud.notifications.texts())


def test_atlas_loads_a_vehicle_by_right_click(make_app):
    app = make_app()
    g = app.top
    w = g.world
    atlas, _troops = transport_scene(app, n=2)
    buggy = own(w, "patrol_jeep")[0]
    select(app, [atlas])
    view(app, buggy.x, buggy.y)
    p = screen_of(g, buggy)
    motion(app, p)
    assert g.input.cursor_kind(p) == "pickup"
    app.draw()
    click(app, p, 3)
    assert run_until(app, lambda: atlas.carried is buggy, 60)
    select(app, [atlas])
    assert any(t.startswith("Carrying") for t in info(g, atlas))
    assert abil(g, "mode").reason == "Unload the vehicle first"


def test_atlas_switches_mode_on_the_pad_with_bombs_loaded(make_app):
    app = make_app()
    g = app.top
    w = g.world
    hx, hy = hq_tile(w)
    pad = place(w, "heliport", (hx + 7, hy + 1))
    a = w.spawn_unit(0, "heavy_heli", pad.x + 6 * TILE, pad.y - 4 * TILE)
    a.heli_mode = "bomber"
    a.bombs = a.bombs_max
    fast_forward(app, 1.0)
    assert not w.can_set_heli_mode(a.id, "transport")[0]
    select(app, [a])
    b = abil(g, "mode")
    assert not b.enabled and b.reason == "Land on a Heliport to switch mode"
    w.cmd_land([a.id], pad.id)
    assert run_until(app, lambda: w.can_set_heli_mode(a.id, "transport")[0], 40)
    assert a.bombs == a.bombs_max
    view(app, pad.x, pad.y)
    select(app, [a])
    b = abil(g, "mode")
    assert b.enabled
    assert any("mode switch possible" in t for t in info(g, a))
    app.draw()
    key(app, pygame.K_g)
    assert a.heli_mode == "transport"


# ---------------------------------------------------------------------------
# bulldozer ram (I2) and Scrap Plating (K3)
# ---------------------------------------------------------------------------

def test_bulldozer_attack_button_ram_cursor_and_order(make_app):
    app = make_app()
    g = app.top
    w = g.world
    dozer = own(w, "bulldozer")[0]
    hx, hy = hq_tile(w)
    wall = w.spawn_building(1, "concrete_wall", hx + 1, hy + 5) if w.can_place(
        1, "concrete_wall", hx + 1, hy + 5) else place(w, "concrete_wall", (hx + 1, hy + 5), pid=1)
    view(app, wall.x, wall.y)
    select(app, [dozer])
    b = abil(g, "attack")
    assert b is not None and b.status == "RAM"
    p = screen_of(g, wall)
    motion(app, p)
    assert g.input.cursor_kind(p) == "ram"
    app.draw()
    click(app, p, 3)
    assert dozer.order == "ram" and dozer.target_id == wall.id
    hp0 = wall.hp
    assert run_until(app, lambda: wall.hp < hp0, 20)
    app.draw()
    select(app, [dozer])
    assert any(t.startswith("Ramming") for t in info(g, dozer))
    # ATTACK mode on the ground: a bulldozer only rams buildings
    key(app, pygame.K_a)
    q = at(g, wall.x - 3 * TILE, wall.y + 3 * TILE)
    motion(app, q)
    assert g.input.cursor_kind(q) not in ("attack_ground", "ram")


def test_scrap_plating_in_the_raiders_lab_and_plated_model(make_app):
    app = make_app("raiders")
    g = app.top
    w = g.world
    hx, hy = hq_tile(w)
    for i in range(3):
        place(w, "power_plant", (hx - 8 + 8 * i, hy + 8))
    sc = place(w, "science_center", (hx + 7, hy - 4))
    fast_forward(app, 0.3)
    select(app, [sc])
    b = next((b for b in g.hud.buttons if b.role == "heavy_armor"), None)
    assert b is not None and b.enabled
    app.draw()
    dozer = own(w, "bulldozer")[0]
    assert not dozer.plated
    assert w.cmd_research(sc.id, "heavy_armor")
    w.complete_research(0, "heavy_armor", sc)
    assert dozer.plated
    view(app, dozer.x, dozer.y)
    select(app, [dozer])
    assert any("plating" in t.lower() for t in info(g, dozer))
    app.draw()
    assert "plates" in g.renderer._body_variant(dozer)
    # plated: the ram cursor also on an enemy buggy
    foe = w.spawn_unit(1, "buggy", dozer.x + 3 * TILE, dozer.y)
    fast_forward(app, 0.2)
    p = screen_of(g, foe)
    select(app, [dozer])
    motion(app, p)
    assert g.input.cursor_kind(p) == "ram"


def test_coalition_never_sees_scrap_plating(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    hx, hy = hq_tile(w)
    sc = place(w, "science_center", (hx + 7, hy - 4))
    fast_forward(app, 0.3)
    select(app, [sc])
    assert not any(b.role == "heavy_armor" for b in g.hud.buttons)


# ---------------------------------------------------------------------------
# effects and sounds
# ---------------------------------------------------------------------------

def test_effects_for_the_new_events():
    fx = Effects(seed=3)
    n0 = len(fx.particles)
    fx.handle({"type": "explosion", "x": 300.0, "y": 300.0, "size": "large", "blast": True,
               "radius": 80.0})
    assert len(fx.particles) > n0 + 40            # the oil fireball
    assert fx.shakes
    n1 = len(fx.particles)
    fx.handle({"type": "impact", "x": 100.0, "y": 100.0, "z": 4.0, "warhead": "ram",
               "splash": 0.0, "ram": True, "pid": 0, "id": 1, "target": 2})
    assert len(fx.particles) > n1
    n2 = len(fx.particles)
    fx.handle({"type": "pickup", "x": 50.0, "y": 50.0, "infantry": True, "count": 3, "pid": 0})
    fx.handle({"type": "unload", "x": 50.0, "y": 50.0, "infantry": True, "count": 3, "pid": 0})
    fx.handle({"type": "landed", "x": 80.0, "y": 80.0, "field": True, "pid": 0, "id": 5})
    assert len(fx.particles) > n2
    for _ in range(90):
        fx.update(1 / 30)
    surf = pygame.Surface((400, 400))
    fx.draw_decals(surf, 0.0, 0.0, surf.get_rect())
    fx.draw(surf, 0.0, 0.0, surf.get_rect())


def test_sound_voices_rams_blasts_boarding_and_bombardment():
    from wasteland.sound import SoundManager
    t = [0.0]
    sm = SoundManager(0.5, clock=lambda: t[0])
    if not sm.enabled:
        pytest.skip("mixer unavailable")
    played = []
    sm.play = lambda name, *a, **k: played.append(name) or True
    sm.human_pid = 0
    cases = [
        ({"type": "impact", "warhead": "ram", "ram": True, "x": 0, "y": 0}, ["crumble"]),
        ({"type": "explosion", "size": "large", "blast": True, "x": 0, "y": 0},
         ["explosion_large", "bomb", "ignite"]),
        ({"type": "pickup", "infantry": True, "count": 2, "x": 0, "y": 0}, ["clunk"]),
        ({"type": "unload", "infantry": True, "count": 2, "x": 0, "y": 0}, ["clunk"]),
        ({"type": "pickup", "x": 0, "y": 0}, ["winch"]),
    ]
    for ev, names in cases:
        played.clear()
        sm.handle(ev)
        assert played == names, ev


# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------

def _ai_arena(faction="coalition"):
    """Empty arena; the AI plays player 1 with ``faction``."""
    w = arena()
    w.players[1].faction = faction
    ai = AIController(w, 1, "hard")
    w.spawn_building(1, "main_building", 8, 29)
    w.spawn_building(0, "main_building", 54, 29)
    return w, ai


def _run(w, ais, seconds):
    for _ in range(int(seconds / SIM_DT)):
        for a in ais:
            a.update(SIM_DT)
        w.update(SIM_DT)
        w.drain_events()


def test_ai_ability_orders_cover_the_new_orders():
    assert {"bombard", "board", "attack_ground", "ram"} <= ABILITY_ORDERS


def test_ai_bombards_a_worthwhile_mark_and_stops_on_an_empty_one():
    w, ai = _ai_arena()
    t = w.spawn_unit(1, "cannon_truck", T(20), T(30))
    s = w.spawn_unit(1, "sniper", T(24), T(30))
    w.cmd_fortify([t.id], True)
    _run(w, [], 3.5)
    assert t.fortified
    foe = w.spawn_unit(0, "soldier", T(30), T(30))
    assert w.cmd_mark(s.id, foe.x, foe.y)
    assert ai._bombard_marks([t]) == 1 and t.order == "bombard"
    foe.alive = False
    w.entities.pop(foe.id, None)
    ai._bombard_marks([t])
    assert t.order != "bombard"
    # own units inside the mark: no bombardment
    w.spawn_unit(0, "soldier", T(30), T(30))
    w.spawn_unit(1, "soldier", T(30), T(31))
    assert ai._bombard_marks([t]) == 0


def test_ai_mark_point_is_centred_when_the_sniper_sees_the_target():
    w, ai = _ai_arena()
    tgt = w.spawn_building(0, "light_tower", 40, 30)
    s = w.spawn_unit(1, "sniper", T(30), T(30))
    mx, my = ai._siege_mark_point(tgt, s)
    assert math.hypot(mx - tgt.x, my - tgt.y) < 1.0
    # out of sight: the point next to the target that still covers its edge
    far = w.spawn_unit(1, "sniper", T(20), T(30))
    mx, my = ai._siege_mark_point(tgt, far)
    assert 0.0 < math.hypot(mx - tgt.x, my - tgt.y) <= TILE / 2 + far.defn.mark.radius_px
    assert math.hypot(mx - far.x, my - far.y) < math.hypot(tgt.x - far.x, tgt.y - far.y)


def test_ai_rams_an_undefended_wall_and_raiders_research_plating():
    w, ai = _ai_arena("raiders")
    d1 = w.spawn_unit(1, "bulldozer", T(12), T(33))
    w.spawn_unit(1, "bulldozer", T(12), T(34))
    wall = w.spawn_building(0, "concrete_wall", 16, 34)
    ai._think_intel()
    assert ai._ram_building(d1)
    assert d1.order == "ram" and ai.rams == 1
    assert "heavy_armor" in ai._wanted_upgrades()
    # saved with the other counters
    d = json.loads(json.dumps(ai.to_dict()))
    assert AIController.from_dict(w, d).rams == 1
    old = dict(d, counters={k: v for k, v in d["counters"].items() if k != "rams"})
    assert AIController.from_dict(w, old).rams == 0
    _run(w, [], 30.0)
    assert wall.hp < wall.max_hp or not wall.alive


def test_coalition_ai_never_wants_scrap_plating():
    w, ai = _ai_arena("coalition")
    ai.rams = 5
    assert "heavy_armor" not in ai._wanted_upgrades()
    assert ai_mod.RAM_TILES > 0
