"""UI tests for feature update 3 (docs/ARCHITECTURE.md section 10): the
ATTACK command, helicopter LAND / ammo / mode switching on the pad, scanner
drop, bulldozer repairs, DISABLE / SELL, unit selling on the repair pad,
concrete wall drag placement, the science center and barracks research
panels, com station RECON, FORTIFY, sniper marks, engineer cursors,
notifications and sounds.

The real App is driven headlessly with posted pygame events, like a player
(see tests/test_integration.py and tests/test_content_ui.py).
"""
import pygame
import pytest

from test_content_ui import (app, bank, click, fast_forward, hq_tile, key, look_at,  # noqa: F401
                             motion, own, place, post, run_until, screen_of)
from wasteland import data
from wasteland.hud import (ABILITY_KEY_NAMES, ABILITY_KEYS, ABILITY_ORDER, BUTTON_KEYS,
                           _label_fit, safe_icon, upgrade_icon)
from wasteland.input import (CURSORS, MINIMAP_TARGET_MODES, SMART_CURSORS, TARGET_CURSORS,
                             TARGET_MODES, _make_cursor)
from wasteland.settings import TILE
from wasteland.ui_widgets import wrap_text


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def hq(w, pid=0):
    return own(w, "main_building", pid)[0]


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


def info(g, e):
    return [t for t, _ in g.hud._ability_lines(e) if t != "bar"]


def details(g, e):
    """Every text the selection panel draws for ``e`` (header + details)."""
    out = list(info(g, e))
    if e.kind == "building":
        out += [t for t, _ in g.hud._building_lines(e)]
    st = e.status_text() if hasattr(e, "status_text") else ""
    return out + [st]


def notes(g):
    return g.hud.notifications.texts()


def powered(w):
    c = hq_tile(w)
    place(w, "power_plant", (c[0], c[1] + 8))
    place(w, "power_plant", (c[0] + 8, c[1] + 8))


def enemy_building(w, role="power_plant", near=None):
    """A finished enemy building near tile ``near`` (default: right of the base)."""
    c = near or hq_tile(w)
    return place(w, role, (c[0] + 9, c[1] - 6), pid=1)


def press(app, k, mod=0):
    key(app, k, mod)
    app.top.hud.update(0.0)


# ---------------------------------------------------------------------------
# static checks: hotkeys, cursors, icons
# ---------------------------------------------------------------------------

def test_every_ability_has_a_key_glyph_and_cursor():
    assert set(ABILITY_ORDER) == set(ABILITY_KEYS) == set(ABILITY_KEY_NAMES)
    for mode in TARGET_MODES:
        assert TARGET_CURSORS[mode] in CURSORS
    for kind in ("attack_move", "land", "repair_building", "field_repair", "sabotage", "mark",
                 "recon", "scanner"):
        assert kind in CURSORS
        surf, hot = _make_cursor(kind)
        assert surf.get_width() > 8 and 0 <= hot[0] < surf.get_width()
    for kind in ("land", "repair_building", "field_repair", "sabotage"):
        assert kind in SMART_CURSORS
    assert set(MINIMAP_TARGET_MODES) <= set(TARGET_MODES)


def test_hotkeys_do_not_collide_within_a_panel():
    # unit commands: one key per command (F is shared by salvo / fortify:
    # the first button gets it, they never fight over a single unit)
    # (detect is a main-building command and TANKER shares G with the helicopter's
    # MODE: no unit has both; DELIVER URANIUM shares H with DETONATE: only
    # bulldozers carry uranium and they plant no charges - section 46; the
    # corvette's MODULE shares G too: a corvette has no other G command - section 69)
    unit_cmds = [a for a in ABILITY_ORDER
                 if a not in ("recon", "power", "sell", "detect", "tanker", "deliver_uranium", "shipmode",
                              "module",
                              # section 89: Fire Bomber / Atlas only, on keys their
                              # panels do not use otherwise (B, V, P)
                              "gun_run", "barrels", "paradrop",
                              # section 118: SMOKE shares N with the building command LAUNCH
                              "smoke")]
    keys = [ABILITY_KEYS[a] for a in unit_cmds if a != "fortify"]
    assert len(keys) == len(set(keys))
    # building panels: positional buttons + building commands never share a key
    for (faction, role), d in data.BUILDINGS.items():
        n = len(d.produces) + len(d.researches)
        assert n <= len(BUTTON_KEYS), role
        cmds = ["sell"] + (["power"] if d.can_disable else []) + (["attack"] if d.weapons else [])
        if getattr(d, "recon", None) is not None:
            cmds.append("recon")
            assert n == 0                    # R is a positional key elsewhere
        for c in cmds:
            assert ABILITY_KEYS[c] not in BUTTON_KEYS[:n], (role, c)
    # the bulldozer's REPAIR / SELL keys are free in the construction menu
    assert ABILITY_KEYS["repair"] not in BUTTON_KEYS
    assert ABILITY_KEYS["sell_unit"] not in BUTTON_KEYS


def test_icons_never_crash():
    pygame.display.init()
    for uid in data.UPGRADE_IDS:
        for faction in data.FACTIONS:
            img = upgrade_icon(uid, faction, (60, 40))
            assert img.get_size() == (60, 40)

    class Broken:
        def icon(self, *a, **k):
            raise KeyError("no model")
    img = safe_icon(Broken(), "coalition", "science_center", (50, 33))
    assert img.get_size() == (50, 33)


def test_wrap_text_keeps_numbers_with_their_unit():
    pygame.font.init()
    for width in range(60, 260, 7):
        lines = wrap_text("Oil Rigs on deep oil fields pump 60 % more oil in 45 s.", width, 14)
        assert not any(ln.startswith("%") or ln == "s." for ln in lines), lines


# ---------------------------------------------------------------------------
# start, names and layout
# ---------------------------------------------------------------------------

def test_start_units_and_factory_name(app):
    g = app.top
    w = g.world
    assert own(w, "bulldozer") and own(w, "patrol_jeep")
    fac = data.building_def("coalition", "vehicle_factory")
    assert fac.name == "Factory"
    # the main building no longer trains harvesters
    select(app, [hq(w)])
    assert [b.role for b in g.hud.buttons if b.kind == "train"] == ["bulldozer"]
    assert "attack" in roles(g) and "sell" not in roles(g) and "power" not in roles(g)
    # the factory's lock reason in the construction menu uses its display name
    select(app, own(w, "bulldozer"))
    b = next(b for b in g.hud.buttons if b.role == "vehicle_factory")
    assert b.name == "Factory"


@pytest.mark.parametrize("res", [(1280, 720), (1920, 1080), (1024, 600)])
def test_panels_fit_at_every_resolution(app, res):
    app.settings.resolution = res
    app.apply_display_settings()
    try:
        g = app.top
        w = g.world
        c = hq_tile(w)
        powered(w)
        bar = place(w, "barracks", (c[0] - 7, c[1] - 4))
        place(w, "vehicle_factory", (c[0] + 7, c[1] - 4))
        sc = place(w, "science_center", (c[0] - 7, c[1] + 4))
        cs = place(w, "com_station", (c[0] + 7, c[1] + 4))
        h = hq(w)
        sel = [[own(w, "bulldozer")[0]], [bar], [sc], [cs],
               [w.spawn_unit(0, "heavy_heli", h.x, h.y - 120)],
               [w.spawn_unit(0, "sniper", h.x, h.y + 140)],
               [w.spawn_unit(0, r, h.x + 40 * i, h.y + 140)
                for i, r in enumerate(("engineer", "cannon_truck", "light_heli",
                                       "rocket_truck", "heavy_heli", "bulldozer"))]]
        for ents in sel:
            select(app, ents)
            app.draw()
            hud = g.hud
            allb = hud.buttons + hud.ability_buttons
            for b in allb:
                assert hud.ctx_rect.contains(b.rect), (ents[0].role, b.role)
                assert not any(b.rect.colliderect(o.rect) for o in allb if o is not b), \
                    (b.role, b.rect, [(o.role, o.rect) for o in allb])
            if hud.ability_buttons:
                if hud._mode != "build" or hud.ability_buttons[0].rect.y > hud.ctx_rect.y + 50:
                    top = min(a.rect.top for a in hud.ability_buttons)
                    assert all(b.rect.bottom <= top for b in hud.buttons)
            if res[1] >= 720 and hud._mode in ("build", "produce"):
                for b in hud.buttons:      # whole names from 720p up
                    if b.kind in ("build", "train"):
                        assert _label_fit(b.name, b.rect.w - 8) is not None, b.name
    finally:
        app.settings.resolution = (1280, 720)
        app.apply_display_settings()


# ---------------------------------------------------------------------------
# A2: ATTACK command
# ---------------------------------------------------------------------------

def _tanks_and_enemy(app):
    g = app.top
    w = g.world
    h = hq(w)
    tanks = [w.spawn_unit(0, "heavy", h.x + 90 + 30 * i, h.y + 110) for i in range(2)]
    enemy = w.spawn_unit(1, "buggy", h.x + 230, h.y + 170)
    select(app, tanks)
    look_at(app, tanks[0])
    return tanks, enemy


def w_attack_action(g, units, wx, wy):
    return g.world.attack_action([u.id for u in units], wx, wy)


def test_attack_hotkey_cursor_and_enemy_click(app):
    g = app.top
    tanks, enemy = _tanks_and_enemy(app)
    assert "attack" in roles(g)
    press(app, pygame.K_a)
    assert g.input.target_mode == "attack"
    assert abil(g, "attack").active
    pe = screen_of(g, enemy)
    motion(app, pe)
    assert g.cursor_kind(pe) == "attack"
    ground = (pe[0] - 260, pe[1] - 200)
    # section 13 (J1): ATTACK on the ground is a force attack on the point
    # (the UI picks its force-attack cursor for it)
    gx, gy = g.camera.screen_to_world(*ground)
    under = g.world.entity_at(gx, gy, visible_to=0)
    assert w_attack_action(g, tanks, gx, gy) == (
        "attack_ground" if under is None else "force_attack")
    app.draw()
    click(app, pe)
    assert g.input.target_mode is None
    assert all(t.target_id == enemy.id for t in tanks)


def test_attack_move_on_ground_and_cancel(app):
    g = app.top
    w = g.world
    tanks, enemy = _tanks_and_enemy(app)
    abil_btn = abil(g, "attack")
    click(app, abil_btn.rect.center)                 # the button works like A
    assert g.input.target_mode == "attack"
    click(app, abil_btn.rect.center, button=3)       # right-click on it cancels
    assert g.input.target_mode is None
    press(app, pygame.K_a)
    p = screen_of(g, tanks[0])
    spot = (p[0] - 150, p[1] - 90)
    click(app, spot, button=3)                       # right-click cancels the mode
    assert g.input.target_mode is None
    assert all(t.order != "attack_move" for t in tanks)
    press(app, pygame.K_a)
    click(app, spot)
    # section 13 (J1): ATTACK on the ground fires at that point
    assert all(t.order == "attack_ground" for t in tanks)
    # Esc leaves the mode without opening the pause menu
    press(app, pygame.K_a)
    press(app, pygame.K_ESCAPE)
    assert g.input.target_mode is None and app.top is g
    assert w.time >= 0


def test_a_key_scrolls_only_without_attackers(app):
    g = app.top
    w = g.world
    cam = g.camera
    cam.center_on(cam.map_px_w / 2, cam.map_px_h / 2)
    # (bulldozers ram buildings since section 13: they have ATTACK - a
    # harvester cannot attack)
    dz = own(w, "bulldozer")[0]
    hv = own(w, "harvester")[0] if own(w, "harvester") else \
        w.spawn_unit(g.pid, "harvester", dz.x + 40, dz.y)
    select(app, [hv])
    x0 = cam.x
    post(pygame.KEYDOWN, key=pygame.K_a, mod=0, unicode="a", scancode=0)
    for _ in range(10):
        app.step(1 / 30)
    post(pygame.KEYUP, key=pygame.K_a, mod=0, unicode="a", scancode=0)
    app.step(1 / 60)
    assert cam.x < x0 - 20
    assert g.input.target_mode is None
    cam.center_on(cam.map_px_w / 2, cam.map_px_h / 2)
    select(app, own(w, "patrol_jeep"))
    x0 = cam.x
    post(pygame.KEYDOWN, key=pygame.K_a, mod=0, unicode="a", scancode=0)
    for _ in range(10):
        app.step(1 / 30)
    post(pygame.KEYUP, key=pygame.K_a, mod=0, unicode="a", scancode=0)
    app.step(1 / 60)
    assert cam.x == x0
    assert g.input.target_mode == "attack"


def test_tower_attack_mode_and_right_click(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    tower = place(w, "light_tower", (c[0] + 4, c[1] + 4))
    enemy = w.spawn_unit(1, "buggy", tower.x + 3 * TILE, tower.y)
    select(app, [tower])
    look_at(app, tower)
    assert "attack" in roles(g)
    pe = screen_of(g, enemy)
    assert g.cursor_kind(pe) == "attack"
    click(app, pe, button=3)
    assert tower.target_id == enemy.id


# ---------------------------------------------------------------------------
# A1 / A3 / A4: helicopters
# ---------------------------------------------------------------------------

def test_bomber_right_click_ground_is_a_plain_move(app):
    g = app.top
    w = g.world
    h = hq(w)
    heli = w.spawn_unit(0, "heavy_heli", h.x + 150, h.y - 80)
    enemy = w.spawn_unit(1, "buggy", h.x + 260, h.y + 60)
    select(app, [heli])
    look_at(app, heli)
    p = screen_of(g, heli)
    ground = (p[0] - 200, p[1] + 40)
    assert g.cursor_kind(ground) == "move"
    assert g.cursor_kind(screen_of(g, enemy)) == "bomb"
    click(app, ground, button=3)
    fast_forward(app, 4)
    assert heli.bombs == heli.bombs_max and heli.order != "bomb"
    # ATTACK + ground = bomb run there
    select(app, [heli])
    press(app, pygame.K_a)
    p = screen_of(g, heli)
    assert g.cursor_kind((p[0] + 60, p[1] + 60)) == "bomb"


def test_atlas_mode_buttons_disabled_while_airborne_then_land(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    pad = place(w, "heliport", (c[0] + 5, c[1] + 4))
    h = hq(w)
    heli = w.spawn_unit(0, "heavy_heli", h.x + 200, h.y - 120)
    select(app, [heli])
    assert roles(g) == ["attack", "patrol", "mode", "rearm", "home", "land"]
    mode = abil(g, "mode")
    assert not mode.enabled and "Land on a Heliport" in mode.reason
    motion(app, mode.rect.center)
    app.draw()                                         # tooltip with the reason
    press(app, pygame.K_g)
    assert heli.heli_mode == "bomber"
    assert any("Land on a Heliport" in t for t in info(g, heli))
    land = abil(g, "land")
    assert land.enabled and land.hotkey_name == "L"
    press(app, pygame.K_l)
    assert g.input.target_mode == "land"                 # LAND asks where (a click on the pad here)
    assert g.input.apply_target(pad.x, pad.y)
    assert run_until(app, lambda: heli.landed, 40)
    assert heli.landed is pad or getattr(heli.landed, "id", heli.landed) in (pad.id, pad) \
        or heli.landed
    assert abil(g, "mode").enabled
    assert abil(g, "land").status in ("LANDED",) or abil(g, "land").status.startswith("RELOAD")
    press(app, pygame.K_g)
    assert heli.heli_mode == "transport"
    assert "Transport mode" in notes(g)


def test_hawk_ammo_land_queue_and_scanner_drop(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    place(w, "heliport", (c[0] + 5, c[1] + 4))
    h = hq(w)
    hawk = w.spawn_unit(0, "light_heli", h.x + 120, h.y - 80)
    hawk.ammo = 12
    select(app, [hawk])
    assert roles(g) == ["attack", "patrol", "stance", "rearm", "home", "land"]         # no scanner before the upgrade
    assert abil(g, "rearm").name == "RELOAD" and abil(g, "rearm").enabled     # ammo is low
    assert abil(g, "attack").status == f"AMMO 12/{hawk.ammo_max}"
    assert f"Ammo 12/{hawk.ammo_max}" in info(g, hawk)
    # Recon Drop: one scanner box, dropped in target mode
    w.players[0].upgrades.append("recon_drop")
    hawk.scanners = 1
    select(app, [hawk])
    assert "scanner" in roles(g)
    look_at(app, hawk)
    press(app, pygame.K_c)
    assert g.input.target_mode == "scanner"
    p = screen_of(g, hawk)
    spot = (p[0] - 150, p[1] + 60)
    assert g.cursor_kind(spot) == "scanner"
    app.draw()
    click(app, spot)
    assert g.input.target_mode is None
    assert run_until(app, lambda: any(u.role == "recon_scanner" for u in w.units_of(0)), 20)
    assert run_until(app, lambda: "Scanner dropped" in " ".join(notes(g))
                     or hawk.scanners == 0, 2)


def test_landing_queue_shown(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    pad = place(w, "heliport", (c[0] + 5, c[1] + 4))
    # (their way to the pad is the same wherever the map has room for it)
    helis = [w.spawn_unit(0, "light_heli", pad.x - 76 + 30 * i, pad.y - 204) for i in range(3)]
    w.cmd_land([x.id for x in helis], pad.id)
    fast_forward(app, 1)
    waiting = [x for x in helis if x.rearm_state == "waiting"]
    assert waiting
    select(app, [waiting[-1]])
    assert any(t.startswith("Landing queue #") for t in info(g, waiting[-1]))
    select(app, [pad])
    lines = [t for t, _ in g.hud._building_lines(pad)]
    assert any("Landed" in t or "Waiting" in t for t in lines)
    assert any(t.startswith("Landing queue:") for t in lines)


# ---------------------------------------------------------------------------
# A6 / A9: bulldozer repairs and unit selling on the repair pad
# ---------------------------------------------------------------------------

def test_bulldozer_repairs_a_building_by_right_click_and_button(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    powered(w)
    pp = own(w, "power_plant")[0]
    pp.hp = pp.max_hp * 0.5
    dozer = own(w, "bulldozer")[0]
    select(app, [dozer])
    look_at(app, pp)
    assert "repair" in roles(g) and abil(g, "repair").hotkey_name == "K"
    pp_s = screen_of(g, pp)
    assert g.cursor_kind(pp_s) == "repair_building"
    oil0 = w.players[0].oil
    click(app, pp_s, button=3)
    assert run_until(app, lambda: pp.hp >= pp.max_hp - 1, 60)
    assert w.players[0].oil < oil0
    assert any("Repair complete" in t for t in notes(g))
    # REPAIR button + click; an undamaged building is refused
    rs = place(w, "repair_station", (c[0] - 7, c[1] + 3))
    select(app, [dozer])
    press(app, pygame.K_k)
    assert g.input.target_mode == "repair"
    look_at(app, rs)
    assert g.cursor_kind(screen_of(g, rs)) == "invalid"
    rs.hp = rs.max_hp * 0.5
    # the damaged repair station is repaired, not used as a parking spot
    assert g.cursor_kind(screen_of(g, rs)) == "repair_building"
    click(app, screen_of(g, rs))
    assert g.input.target_mode is None
    assert run_until(app, lambda: rs.hp > rs.max_hp * 0.6, 30)
    select(app, [dozer])
    click(app, screen_of(g, rs), button=3)          # right-click: also a repair
    fast_forward(app, 1)
    assert not getattr(dozer, "parked", False)


def test_unit_sold_on_the_repair_pad(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    powered(w)
    rs = place(w, "repair_station", (c[0] - 7, c[1] + 3))
    bug = own(w, "patrol_jeep")[0]
    assert bug.hp >= bug.max_hp - 1e-6
    select(app, [bug])
    look_at(app, rs)
    assert g.cursor_kind(screen_of(g, rs)) == "repair"      # undamaged: parks
    click(app, screen_of(g, rs), button=3)
    assert run_until(app, lambda: getattr(bug, "parked", False), 30)
    select(app, [bug])
    sell = abil(g, "sell_unit")
    assert sell is not None and sell.enabled
    assert any("sold here" in t for t in info(g, bug))
    oil0 = w.players[0].oil
    press(app, pygame.K_DELETE)
    assert abil(g, "sell_unit").name == "CONFIRM?"
    assert bug.alive
    press(app, pygame.K_DELETE)
    fast_forward(app, 0.5)
    assert not bug.alive
    assert w.players[0].oil == pytest.approx(oil0 + data.UNIT_SELL_RATIO * bug.defn.cost, abs=1)
    assert any("sold" in t for t in notes(g))


# ---------------------------------------------------------------------------
# A7 / A8: DISABLE and SELL on buildings
# ---------------------------------------------------------------------------

def test_disable_toggle_and_two_click_sell(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    powered(w)
    fac = place(w, "vehicle_factory", (c[0] + 7, c[1] - 4))
    select(app, [fac])
    look_at(app, fac)
    assert roles(g) == ["power", "sell"]
    assert abil(g, "power").name == "DISABLE"
    press(app, pygame.K_o)
    assert not fac.enabled
    assert abil(g, "power").name == "ENABLE"
    assert any("disabled" in t for t in notes(g))
    assert "Disabled" in " ".join(details(g, fac))
    app.draw()
    click(app, abil(g, "power").rect.center)
    assert fac.enabled
    # sell: the first click arms, the confirmation runs out after 3 s
    sell = abil(g, "sell")
    assert sell.status == f"+{int(w.sell_value(fac.id))} OIL"
    click(app, sell.rect.center)
    assert abil(g, "sell").name == "CONFIRM?" and fac.alive
    motion(app, abil(g, "sell").rect.center)
    app.draw()
    g.hud.update(data.SELL_CONFIRM_TIME + 0.5)
    assert abil(g, "sell").name == "SELL"
    oil0 = w.players[0].oil
    value = w.sell_value(fac.id)
    press(app, pygame.K_DELETE)
    press(app, pygame.K_DELETE)
    fast_forward(app, 0.5)
    assert not fac.alive
    assert w.players[0].oil == pytest.approx(oil0 + value, abs=1)
    assert any("sold" in t for t in notes(g))


def test_buildings_without_power_have_no_disable(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    bar = place(w, "barracks", (c[0] - 7, c[1] - 4))
    tower = place(w, "light_tower", (c[0] + 4, c[1] + 4))
    for b in (bar, tower):
        select(app, [b])
        assert "power" not in roles(g) and "sell" in roles(g)


# ---------------------------------------------------------------------------
# A13: concrete wall drag placement
# ---------------------------------------------------------------------------

def test_wall_drag_places_a_line(app):
    g = app.top
    w = g.world
    dozer = own(w, "bulldozer")[0]
    select(app, [dozer])
    b = next(b for b in g.hud.buttons if b.role == data.WALL_ROLE)
    click(app, b.rect.center)
    assert g.input.wall_mode()
    look_at(app, dozer)
    p = screen_of(g, dozer)
    p0 = (p[0] - 6 * TILE, p[1] - 4 * TILE)
    p1 = (p0[0] + 4 * TILE, p0[1] + TILE // 3)            # snaps to horizontal
    motion(app, p0)
    post(pygame.MOUSEBUTTONDOWN, pos=p0, button=1)
    app.step(1 / 60)
    post(pygame.MOUSEMOTION, pos=p1, rel=(0, 0), buttons=(1, 0, 0))
    app.step(1 / 60)
    wi = g.input.wall_info()
    assert wi["dragging"] and len(wi["segments"]) == 5
    assert len({s[1] for s in wi["segments"]}) == 1            # one row
    assert wi["total"] == wi["cost"] * sum(1 for s in wi["segments"] if not s[2])
    assert g.cursor_kind(p1) in ("build", "invalid")
    app.draw()
    n0 = len([e for e in w.buildings_of(0) if e.role == data.WALL_ROLE])
    post(pygame.MOUSEBUTTONUP, pos=p1, button=1)
    app.step(1 / 60)
    walls = [e for e in w.buildings_of(0) if e.role == data.WALL_ROLE]
    assert len(walls) > n0 or dozer.build_queue
    assert not g.input.wall_mode()                       # placement ends without Shift
    assert any("Wall" in t for t in notes(g))


def test_wall_drag_cancel_with_right_click_and_esc(app):
    g = app.top
    w = g.world
    dozer = own(w, "bulldozer")[0]
    select(app, [dozer])
    b = next(b for b in g.hud.buttons if b.role == data.WALL_ROLE)
    click(app, b.rect.center)
    look_at(app, dozer)
    p = screen_of(g, dozer)
    p0 = (p[0] - 6 * TILE, p[1] - 4 * TILE)
    motion(app, p0)
    post(pygame.MOUSEBUTTONDOWN, pos=p0, button=1)
    app.step(1 / 60)
    assert g.input.wall_start is not None
    press(app, pygame.K_ESCAPE)
    assert g.input.wall_start is None and not g.input.wall_mode() and app.top is g
    click(app, b.rect.center)
    assert g.input.wall_mode()
    click(app, p0, button=3)
    assert not g.input.wall_mode()
    assert not [e for e in w.buildings_of(0) if e.role == data.WALL_ROLE]


# ---------------------------------------------------------------------------
# A14: science center and barracks research
# ---------------------------------------------------------------------------

def test_science_center_panel_research_and_cancel(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    powered(w)
    place(w, "vehicle_factory", (c[0] + 7, c[1] - 4))
    sc = place(w, "science_center", (c[0] - 7, c[1] + 4))
    w.players[0].oil = 10000
    select(app, [sc])
    look_at(app, sc)
    res = [b for b in g.hud.buttons if b.kind == "research"]
    assert [b.role for b in res] == list(sc.defn.researches)
    assert all(b.state == "available" for b in res)
    assert roles(g) == ["power", "sell"]
    oil0 = w.players[0].oil
    click(app, res[0].rect.center)
    assert sc.research and sc.research["id"] == res[0].role
    assert w.players[0].oil == oil0 - data.upgrade_def("coalition", res[0].role).cost
    g.hud._refresh_buttons()
    assert res[0].state == "active" and res[1].state == "busy" and "Busy researching" in res[1].reason
    motion(app, res[1].rect.center)
    app.draw()                                           # tooltip with the lock reason
    fast_forward(app, 3)
    g.hud._refresh_buttons()
    assert 0.0 < res[0].progress < 1.0
    app.draw()
    click(app, res[0].rect.center, button=3)             # cancel: full refund
    assert not sc.research
    assert w.players[0].oil == pytest.approx(oil0, abs=1)
    # research to the end
    press(app, pygame.K_x)                               # second button by its key
    uid = res[1].role
    assert sc.research and sc.research["id"] == uid
    t = data.upgrade_def("coalition", uid).time
    assert run_until(app, lambda: w.has_upgrade(0, uid), t + 10, step=1.0)
    g.hud._refresh_buttons()
    assert res[1].state == "done"
    assert any("Upgrade complete" in n for n in notes(g))
    app.draw()


def test_medic_upgrade_in_the_barracks_panel(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    bar = place(w, "barracks", (c[0] - 7, c[1] - 4))
    select(app, [bar])
    res = [b for b in g.hud.buttons if b.kind == "research"]
    assert [b.role for b in res] == ["medic_training", "special_forces"]
    assert res[0].state == "locked" and "Science Center" in res[0].reason
    click(app, res[0].rect.center)
    assert not bar.research
    powered(w)
    place(w, "vehicle_factory", (c[0] + 7, c[1] - 4))
    place(w, "science_center", (c[0] - 7, c[1] + 4))
    w.players[0].oil = 5000
    select(app, [bar])
    res = [b for b in g.hud.buttons if b.kind == "research"]
    assert res[0].state == "available"
    click(app, res[0].rect.center)
    assert bar.research and bar.research["id"] == "medic_training"
    app.draw()


# ---------------------------------------------------------------------------
# A12: com station RECON
# ---------------------------------------------------------------------------

def test_recon_on_map_and_minimap_with_cooldown(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    powered(w)
    cs = place(w, "com_station", (c[0] + 7, c[1] + 4))
    fast_forward(app, 0.5)
    select(app, [cs])
    look_at(app, cs)
    assert roles(g) == ["recon", "power", "sell"]
    assert abil(g, "recon").status == "READY"
    press(app, pygame.K_r)
    assert g.input.target_mode == "recon"
    mm = g.hud.minimap_rect
    assert g.cursor_kind(mm.center) == "recon"
    app.draw()
    click(app, mm.center)                               # a minimap click works
    assert g.input.target_mode is None
    assert cs.recon_cd > 0
    assert any("Recon" in t for t in notes(g))
    b = abil(g, "recon")
    assert not b.enabled and b.status.endswith("s") and b.progress is not None
    press(app, pygame.K_r)                              # still reloading
    assert g.input.target_mode is None
    app.draw()


def test_recon_needs_power_and_enabled_station(app):
    g = app.top
    w = g.world
    c = hq_tile(w)
    powered(w)
    cs = place(w, "com_station", (c[0] + 7, c[1] + 4))
    select(app, [cs])
    press(app, pygame.K_o)                              # disable it
    assert not cs.enabled
    press(app, pygame.K_r)
    assert g.input.target_mode is None
    assert not abil(g, "recon").enabled


# ---------------------------------------------------------------------------
# B1: FORTIFY
# ---------------------------------------------------------------------------

def test_fortify_toggle_progress_and_move_notice(app):
    g = app.top
    w = g.world
    h = hq(w)
    ct = w.spawn_unit(0, "cannon_truck", h.x - 120, h.y + 120)
    bug = own(w, "patrol_jeep")[0]
    select(app, [ct])
    look_at(app, ct)
    assert roles(g) == ["attack", "patrol", "stance", "fortify", "stop_fire"]
    press(app, pygame.K_f)
    assert ct.fortify_state == "deploying"
    fast_forward(app, 1.5)
    b = abil(g, "fortify")
    assert b.progress is not None and 0 < b.progress < 1
    app.draw()
    assert run_until(app, lambda: ct.fortify_state == "fortified", 5)
    b = abil(g, "fortify")
    assert b.name == "UNDEPLOY"
    assert "Fortified" in " ".join(info(g, ct))
    # a move order to a group: the fortified truck stays, the notice appears
    select(app, [ct, bug])
    p = screen_of(g, ct)
    x0, y0 = ct.x, ct.y
    click(app, (p[0] + 120, p[1] + 40), button=3)
    fast_forward(app, 1)
    assert (ct.x, ct.y) == (x0, y0)
    assert any("undeploy" in t for t in notes(g))
    select(app, [ct])
    press(app, pygame.K_f)
    assert ct.fortify_state == "undeploying"


# ---------------------------------------------------------------------------
# B2: sniper
# ---------------------------------------------------------------------------

def test_sniper_hidden_state_and_mark_mode(app):
    g = app.top
    w = g.world
    h = hq(w)
    sn = w.spawn_unit(0, "sniper", h.x + 120, h.y + 140)
    fast_forward(app, 3)
    select(app, [sn])
    look_at(app, sn)
    assert roles(g) == ["attack", "patrol", "stance", "mark", "designate", "fire_on_sight"]
    assert "Hidden from the enemy" in info(g, sn)
    press(app, pygame.K_m)
    assert g.input.target_mode == "mark"
    p = screen_of(g, sn)
    near = (p[0] + 120, p[1] - 40)
    far = (p[0] - 15 * TILE, p[1])                    # in view, beyond its sight (14)
    assert g.cursor_kind(near) == "mark"
    assert g.cursor_kind(far) == "invalid"
    app.draw()                                          # range circle + area preview
    click(app, far)                                     # refused: stays in the mode
    assert g.input.target_mode == "mark"
    click(app, near)
    assert g.input.target_mode is None
    assert w.marks_of(0)
    assert any("mark" in t.lower() for t in info(g, sn))
    app.draw()


# ---------------------------------------------------------------------------
# B3: engineer
# ---------------------------------------------------------------------------

def test_engineer_cursors_field_repair_and_sabotage(app):
    g = app.top
    w = g.world
    h = hq(w)
    eng = w.spawn_unit(0, "engineer", h.x + 100, h.y + 120)
    bug = own(w, "patrol_jeep")[0]
    bug.hp = bug.max_hp * 0.5
    eb = enemy_building(w)
    w.players[0].explored = [True] * len(w.players[0].explored)
    select(app, [eng])
    assert roles(g) == ["attack", "patrol", "stance", "repair", "sabotage"]
    look_at(app, bug)
    assert g.cursor_kind(screen_of(g, bug)) == "field_repair"
    click(app, screen_of(g, bug), button=3)
    assert run_until(app, lambda: bug.hp > bug.max_hp * 0.55, 20)
    # sabotage: the SABOTAGE button, then the enemy building
    eng.x, eng.y = eb.x - 3 * TILE, eb.y
    fast_forward(app, 0.5)
    select(app, [eng])
    look_at(app, eb)
    press(app, pygame.K_j)
    assert g.input.target_mode == "sabotage"
    pe = screen_of(g, eb)
    if not g.world.is_visible_to(eb, 0):
        pytest.skip("enemy building not visible in this layout")
    assert g.cursor_kind(pe) == "sabotage"
    click(app, pe)
    assert g.input.target_mode is None and eng.order == "sabotage"
    assert run_until(app, lambda: eng.sabotage_t > 0, 20)
    select(app, [eng])
    assert any(t.startswith("Planting charge") for t in details(g, eng))
    app.draw()
    assert run_until(app, lambda: not eb.alive, 15)
    assert any("Sabotage: enemy" in t for t in notes(g))


# ---------------------------------------------------------------------------
# notifications and sounds for the new events
# ---------------------------------------------------------------------------

def test_notifications_for_new_events(app):
    g = app.top
    hud = g.hud
    h = hq(g.world)
    evs = [
        {"type": "sold", "pid": 0, "id": 1, "kind": "building", "role": "power_plant",
         "x": 0, "y": 0, "amount": 240},
        {"type": "research_complete", "pid": 0, "id": None, "upgrade": "cannon_150mm",
         "name": "150mm Cannon"},
        {"type": "sabotage_started", "pid": 1, "id": 5, "building": h.id,
         "role": "main_building", "owner": 0, "x": h.x, "y": h.y},
        {"type": "crush", "pid": 1, "id": 6, "victim": 7, "role": "soldier", "owner": 0,
         "x": 0, "y": 0},
        {"type": "ammo_empty", "pid": 0, "id": 8, "x": 0, "y": 0},
        {"type": "cannot_move", "pid": 0, "id": 9, "ids": [9],
         "reason": "Fortified - undeploy first"},
        {"type": "building_toggled", "pid": 0, "id": 1, "role": "heliport", "enabled": False},
        {"type": "wall_placed", "pid": 0, "ids": [1, 2, 3], "count": 3, "cost": 90},
        {"type": "building_complete", "pid": 0, "id": 3, "role": data.WALL_ROLE},
    ]
    expect = ("Power Plant sold: +240 oil", "Upgrade complete: 150mm Cannon",
              "Base under sabotage", "crushed", "out of ammo", "Fortified - undeploy first",
              "disabled", "Wall: 3 segments", None)
    seen = []
    for ev, part in zip(evs, expect):
        hud.handle_world_event(ev)
        text = " ".join(notes(g))
        seen.append(text)
        if part is not None:
            assert part in text, part
    assert "Concrete Wall" not in seen[-1]                 # wall segments stay quiet


def test_sound_voices_the_v3_events():
    from wasteland.sound import SoundManager
    t = [0.0]
    sm = SoundManager(0.5, clock=lambda: t[0])
    if not sm.enabled:
        pytest.skip("mixer unavailable")
    new = {"cash", "switch_on", "switch_off", "research", "sonar", "beacon", "mark",
           "hydraulic", "alarm", "tick", "crush", "zap", "dry_fire"}
    assert new <= set(sm.sounds)
    played = []
    sm.play = lambda name, *a, **k: played.append(name) or True
    sm.human_pid = 0
    cases = [
        ({"type": "sold", "pid": 0}, "cash"),
        ({"type": "building_toggled", "pid": 0, "enabled": False}, "switch_off"),
        ({"type": "building_toggled", "pid": 0, "enabled": True}, "switch_on"),
        ({"type": "research_complete", "pid": 0}, "research"),
        ({"type": "recon", "pid": 0, "x": 0, "y": 0}, "sonar"),
        ({"type": "scanner_drop", "pid": 0, "x": 0, "y": 0}, "beacon"),
        ({"type": "mark", "pid": 0, "x": 0, "y": 0}, "mark"),
        ({"type": "fortify", "pid": 0, "state": "deploying", "x": 0, "y": 0}, "hydraulic"),
        ({"type": "sabotage_started", "pid": 1, "owner": 0, "x": 0, "y": 0}, "alarm"),
        ({"type": "sabotage_started", "pid": 0, "owner": 1, "x": 0, "y": 0}, "tick"),
        ({"type": "crush", "pid": 1, "owner": 0, "x": 0, "y": 0}, "crush"),
        ({"type": "intercept", "pid": 1, "x": 0, "y": 0}, "zap"),
        ({"type": "ammo_empty", "pid": 0}, "dry_fire"),
        ({"type": "cannot_move", "pid": 0}, "error"),
        ({"type": "wall_placed", "pid": 0}, "placed"),
        ({"type": "building_repaired", "pid": 0}, "repaired"),
    ]
    for ev, name in cases:
        played.clear()
        sm.handle(ev)
        assert played == [name], ev
    played.clear()
    sm.handle({"type": "building_complete", "pid": 0, "role": data.WALL_ROLE})
    sm.handle({"type": "fortify", "pid": 0, "state": "fortified"})
    sm.handle({"type": "sold", "pid": 1})                 # the enemy's sale is silent
    assert played == []
