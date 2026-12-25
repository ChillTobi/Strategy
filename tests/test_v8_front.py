"""UI, sound and AI side of the balance tweaks (docs/ARCHITECTURE.md section 14).

* STOP FIRING toggle (W) on artillery / heavy tanks: active look, selection
  info, W does not scroll the camera while such a unit is selected.
* The main building in the bulldozer's build menu (4000 oil, 15 entries,
  two columns at 720p, the 15th hotkey U).
* Sniper DESIGNATE (D): target mode, cursor, LASER OFF toggle, the red laser
  dot (drawn for both owners), notifications, homing missiles from LAUNCH
  and the launcher's TARGET DESIGNATED (E).
* Harvesters on shallow oil fields: cursor, field label, status lines.
* The helicopter rotor: a ~2 s burst after a move order, no continuous bed.
* AI: the Raiders fortify heavies instead of artillery, never research the
  Trophy System, never hold fire, designation is an ability order.

The real App is driven headlessly with posted pygame events.
"""
import pygame
import pytest

from test_content_ui import (app, bank, click, fast_forward, hq_tile, key, look_at,  # noqa: F401
                             motion, own, place, screen_of)
from test_v6_sound import FakeWorld, mixer, sbank, unit  # noqa: F401
from wasteland import data, sound
from wasteland.ai import ABILITY_ORDERS, AIController
from wasteland.hud import (ABILITY_KEY_NAMES, ABILITY_KEYS, ABILITY_ORDER, BUTTON_KEY_NAMES,
                           BUTTON_KEYS, _label_fit)
from wasteland.input import CURSORS, TARGET_CURSORS, TARGET_MODES, _make_cursor
from wasteland.settings import TILE


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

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


def press(app, k):
    key(app, k)
    app.top.hud.update(0.0)


def info(g, e):
    return [t for t, _ in g.hud._ability_lines(e) if t != "bar"]


def notes(g):
    return g.hud.notifications.texts()


def near_hq(w, dx, dy, pid=0):
    h = own(w, "main_building", pid)[0]
    return h.x + dx * TILE, h.y + dy * TILE


def sniper_and_target(app, dist=8):
    """An own sniper and an enemy heavy tank ``dist`` tiles east of it."""
    g = app.top
    w = g.world
    x, y = near_hq(w, 0, 6)
    sn = w.spawn_unit(0, "sniper", x, y)
    foe = w.spawn_unit(1, "heavy", x + dist * TILE, y)
    look_at(app, sn)
    fast_forward(app, 0.4)                      # vision update
    return sn, foe


# ---------------------------------------------------------------------------
# static: keys, cursors
# ---------------------------------------------------------------------------

def test_new_commands_have_keys_cursors_and_free_grid_keys():
    assert set(ABILITY_ORDER) == set(ABILITY_KEYS) == set(ABILITY_KEY_NAMES)
    assert ABILITY_KEYS["stop_fire"] == pygame.K_w and ABILITY_KEY_NAMES["stop_fire"] == "W"
    assert ABILITY_KEYS["designate"] == pygame.K_d and ABILITY_KEY_NAMES["designate"] == "D"
    assert ABILITY_KEY_NAMES["launch_designated"] == "E"
    # every construction menu has a grid key per entry; the bulldozer's own
    # commands (REPAIR, RAM / ATTACK, SELL) do not collide with them
    assert len(set(BUTTON_KEYS)) == len(BUTTON_KEYS) == len(BUTTON_KEY_NAMES)
    for fid in data.FACTION_IDS:
        n = len(data.construction_menu(fid))
        assert n <= len(BUTTON_KEYS) + 1          # the 17th entry (harbor) has no key
        n = min(n, len(BUTTON_KEYS))
        for c in ("repair", "attack", "sell_unit"):
            assert ABILITY_KEYS[c] not in BUTTON_KEYS[:n]
    assert "main_building" in data.construction_menu("coalition")
    assert "designate" in TARGET_MODES and TARGET_CURSORS["designate"] in CURSORS
    surf, hot = _make_cursor("designate")
    assert surf.get_width() > 8 and 0 <= hot[0] < surf.get_width()


def test_no_unit_has_two_commands_on_one_key(app):  # noqa: F811
    """Commands may share a key (GUN RUN and FIRE ON SIGHT: V), but never on the
    same unit: the key would only reach the first of the two buttons."""
    g = app.top
    x, y = near_hq(g.world, 5, 6)
    for (faction, role) in data.UNITS:
        if not data.unit_available(faction, role):
            continue
        u = g.world.spawn_unit(0, role, x, y)
        u.faction = faction
        cmds = g.hud._abilities("unit", u)
        keys = [ABILITY_KEYS[c] for c in cmds]
        assert len(keys) == len(set(keys)), (faction, role, cmds)
        g.world.kill(u)


# ---------------------------------------------------------------------------
# R9: the main building in the build menu
# ---------------------------------------------------------------------------

def test_build_menu_offers_the_main_building_for_4000(app):
    g = app.top
    w = g.world
    dozer = own(w, "bulldozer")[0]
    select(app, [dozer])
    by_role = {b.role: b for b in g.hud.buttons}
    assert set(by_role) == set(data.construction_menu("coalition"))
    mb = by_role["main_building"]
    assert mb.cost == 4000 and mb.enabled, mb.reason
    rects = [b.rect for b in g.hud.buttons]
    assert len({r.x for r in rects}) == 2                         # two columns at 720p
    assert max(r.bottom for r in rects) <= g.hud.ctx_rect.bottom
    for b in g.hud.buttons:
        assert _label_fit(b.name, b.rect.w - 8) is not None, b.name
    # the 16th entry (oil reservoir joined the menu) has the hotkey L
    last = next(b for b in g.hud.buttons if b.index == 15)
    assert last.hotkey_name == "L"
    harbor = max(g.hud.buttons, key=lambda b: b.index)
    assert harbor.role == "harbor" and harbor.hotkey_name == ""   # the 17th entry: click only
    press(app, pygame.K_l)
    assert g.input.placement_role == last.role
    g.input.cancel_placement()
    press(app, BUTTON_KEYS[mb.index])           # 3500 start oil: not enough
    assert g.input.placement_role is None and "Insufficient oil" in notes(g)
    w.players[0].oil = 10000
    press(app, BUTTON_KEYS[mb.index])
    assert g.input.placement_role == "main_building"
    # the tooltip draws
    g.hud.hover_button = mb
    g.hud.draw_tooltip(app.screen)
    g.input.cancel_placement()
    # the home key still works with two main buildings
    c = hq_tile(w)
    second = place(w, "main_building", (c[0] + 10, c[1] + 6))
    assert len(own(w, "main_building")) == 2 and second.complete
    first = min(own(w, "main_building"), key=lambda b: b.id)
    seen = []
    for _ in range(3):                          # H cycles through the main buildings
        press(app, pygame.K_h)
        seen.append(g.input._home_last[0])
    assert set(seen) == {first.id, second.id}
    app.draw()


# ---------------------------------------------------------------------------
# R3: STOP FIRING
# ---------------------------------------------------------------------------

def test_stop_firing_toggle_on_artillery(app):
    g = app.top
    w = g.world
    x, y = near_hq(w, 3, 5)
    arty = w.spawn_unit(0, "cannon_truck", x, y)
    select(app, [arty])
    b = abil(g, "stop_fire")
    assert b is not None and b.name == "STOP FIRING" and b.hotkey_name == "W"
    assert not b.active and b.status == "FIRING"
    # W toggles it on: lit button, "Holding fire" in the selection info
    press(app, pygame.K_w)
    assert arty.hold_fire
    b = abil(g, "stop_fire")
    assert b.active and b.status == "HOLDING"
    assert any("Holding fire" in t for t in info(g, arty))
    assert "Holding fire" in arty.status_text()
    assert "Holding fire" in notes(g)
    # W does not scroll the camera while the artillery is selected
    app.keys_down.add(pygame.K_w)
    try:
        assert pygame.K_w not in g._scroll_keys()
        cam = (g.camera.x, g.camera.y)
        app.step(0.2)
        assert (g.camera.x, g.camera.y) == cam
    finally:
        app.keys_down.discard(pygame.K_w)
    g.hud.hover_button = b
    g.hud.draw_tooltip(app.screen)
    app.draw()
    # a click on the button switches it off again
    click(app, b.rect.center)
    assert not arty.hold_fire
    assert abil(g, "stop_fire").status == "FIRING"
    # units that cannot hold fire have no button; W scrolls again for them
    buggy = own(w, "patrol_jeep")[0]
    select(app, [buggy])
    assert abil(g, "stop_fire") is None
    app.keys_down.add(pygame.K_w)
    try:
        assert pygame.K_w in g._scroll_keys()
    finally:
        app.keys_down.discard(pygame.K_w)


def test_stop_firing_mixed_selection_and_heavy(app):
    g = app.top
    w = g.world
    x, y = near_hq(w, 3, 5)
    a = w.spawn_unit(0, "cannon_truck", x, y)
    h = w.spawn_unit(0, "heavy", x + TILE, y)
    w.cmd_hold_fire([a.id], True)
    select(app, [a, h])
    b = abil(g, "stop_fire")
    assert not b.active and b.status == "1/2 HOLD"
    press(app, pygame.K_w)                     # not all on: switches all on
    assert a.hold_fire and h.hold_fire
    press(app, pygame.K_w)
    assert not a.hold_fire and not h.hold_fire


# ---------------------------------------------------------------------------
# R12: DESIGNATE
# ---------------------------------------------------------------------------

def _red_dot_near(surf, pos, r=24):
    x0, y0 = int(pos[0]), int(pos[1])
    for yy in range(y0 - r, y0 + r):
        for xx in range(x0 - r, x0 + r):
            if 0 <= xx < surf.get_width() and 0 <= yy < surf.get_height():
                c = surf.get_at((xx, yy))
                if c.r >= 235 and c.g <= 60 and c.b <= 60:
                    return True
    return False


def test_designate_target_mode_laser_dot_and_clear(app):
    g = app.top
    w = g.world
    sn, foe = sniper_and_target(app)
    select(app, [sn])
    b = abil(g, "designate")
    assert b is not None and b.name == "DESIGNATE" and b.hotkey_name == "D"
    g.hud.hover_button = b
    g.hud.draw_tooltip(app.screen)
    press(app, pygame.K_d)
    assert g.input.target_mode == "designate"
    fx, fy = foe.x, foe.y
    assert g.input.target_cursor(fx, fy) == "designate"
    assert g.input.target_cursor(sn.x, sn.y) == "invalid"         # own unit
    app.draw()                                                     # the preview
    click(app, screen_of(g, foe))
    assert g.input.target_mode is None
    assert w.designation_of(sn.id) is not None and sn.order == "designate"
    g.process_world_events()
    assert "Target designated" in notes(g)
    b = abil(g, "designate")
    assert b.name == "LASER OFF" and b.active
    assert any(t.startswith("Designating") for t in info(g, sn))
    # the red laser dot on the target
    app.draw()
    assert _red_dot_near(app.screen, screen_of(g, foe))
    # D again: the laser goes off
    press(app, pygame.K_d)
    assert w.designation_of(sn.id) is None and g.input.target_mode is None
    assert abil(g, "designate").name == "DESIGNATE"


def test_designate_refusal_and_right_click_clear(app):
    g = app.top
    w = g.world
    sn, foe = sniper_and_target(app, dist=8)
    select(app, [sn])
    press(app, pygame.K_d)
    # a click on empty ground: refused with a notice, the mode stays
    click(app, (screen_of(g, sn)[0], screen_of(g, sn)[1] - 4 * TILE))
    assert w.designation_of(sn.id) is None
    assert g.input.target_mode == "designate"
    click(app, screen_of(g, foe))
    assert w.designation_of(sn.id) is not None
    # the button now reads LASER OFF: a left click clears the designation
    b = abil(g, "designate")
    assert b.name == "LASER OFF"
    click(app, b.rect.center)
    assert w.designation_of(sn.id) is None


def test_right_click_on_designate_toggles_auto_designate(app):
    g = app.top
    w = g.world
    sn, foe = sniper_and_target(app, dist=8)
    select(app, [sn])
    b = abil(g, "designate")
    assert b.status == "READY" and not sn.auto_designate
    click(app, b.rect.center, button=3)
    assert sn.auto_designate
    assert abil(g, "designate").status == "AUTO READY"
    for _ in range(60):
        app.step(1 / 60)
    assert w.designation_of(sn.id) is not None            # it picked the enemy by itself
    assert abil(g, "designate").status.startswith("AUTO ")
    click(app, abil(g, "designate").rect.center, button=3)
    assert not sn.auto_designate
    assert w.designation_of(sn.id) is None                # its own designation ends with it


def test_enemy_designation_warns_the_target_owner(app):
    g = app.top
    w = g.world
    x, y = near_hq(w, 0, 6)
    mine = w.spawn_unit(0, "heavy", x, y)
    enemy = w.spawn_unit(1, "sniper", x + 8 * TILE, y)
    fast_forward(app, 0.3)
    assert w.cmd_designate(enemy.id, mine.id)
    g.process_world_events()
    assert "You are being targeted!" in notes(g)
    assert any(d["target"] == mine.id for d in w.designations_seen_by(0))
    look_at(app, mine)
    app.draw()
    assert _red_dot_near(app.screen, screen_of(g, mine))


def test_launcher_targets_the_designated_unit_with_a_homing_missile(app):
    g = app.top
    w = g.world
    sn, foe = sniper_and_target(app)
    c = hq_tile(w)
    lau = place(w, "missile_launcher", (c[0] - 6, c[1] + 3))
    lau.missile_state = "ready"
    select(app, [lau])
    assert abil(g, "launch_designated") is None          # no designation yet
    assert w.cmd_designate(sn.id, foe.id)
    b = abil(g, "launch_designated")
    assert b is not None and b.enabled and b.status == "DESIGNATED"
    g.hud.hover_button = b
    g.hud.draw_tooltip(app.screen)
    app.draw()
    press(app, pygame.K_e)
    ms = [p for p in w.projectiles if p.kind == "missile"]
    assert len(ms) == 1 and ms[0].track_id == foe.id
    g.process_world_events()
    assert "Homing missile launched" in notes(g)


def test_launch_mode_locks_onto_a_designated_unit(app):
    g = app.top
    w = g.world
    sn, foe = sniper_and_target(app)
    c = hq_tile(w)
    lau = place(w, "missile_launcher", (c[0] - 6, c[1] + 3))
    lau.missile_state = "ready"
    assert w.cmd_designate(sn.id, foe.id)
    select(app, [lau])
    press(app, pygame.K_n)
    assert g.input.target_mode == "launch"
    look_at(app, foe)
    assert g.input.target_cursor(foe.x, foe.y) == "missile"
    click(app, screen_of(g, foe))
    assert g.input.missile_lock is not None and g.input.missile_lock_target == foe.id
    app.draw()
    # the lock follows the unit
    foe.x += TILE
    g.input.update(0.0)
    assert g.input.missile_lock[0] == pytest.approx(foe.x)
    click(app, screen_of(g, foe))
    ms = [p for p in w.projectiles if p.kind == "missile"]
    assert len(ms) == 1 and ms[0].track_id == foe.id


# ---------------------------------------------------------------------------
# R5 / R11: harvesters on shallow fields
# ---------------------------------------------------------------------------

def _free_shallow_field(w):
    for f in w.map.oil_fields:
        if not f.deep and w.field_scoopable(f.id):
            return f
    pytest.skip("no free shallow field on this map")


def test_harvester_right_click_on_a_shallow_field(app):
    g = app.top
    w = g.world
    f = _free_shallow_field(w)
    w.fog_of_war = False
    fx, fy = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
    h = w.spawn_unit(0, "harvester", fx - 4 * TILE, fy)
    select(app, [h])
    g.camera.center_on(fx, fy)
    app.step(1 / 60)
    pos = g.camera.world_to_screen(fx, fy)
    motion(app, pos)
    assert g.cursor_kind(pos) == "harvest"
    click(app, pos, button=3)
    assert h.field_id == f.id
    # the field label (hover plate) and the harvester's lines
    plates = []
    g.input._plate = lambda surf, p, lines, **kw: plates.append([ln[0] for ln in lines])
    g.input._draw_field_label(app.screen)
    del g.input._plate
    assert plates and plates[0][0] == "Shallow field"
    assert w.oil_field_note(f.id) in plates[0]
    fast_forward(app, 0.5)
    app.draw()                                  # the harvester's selection info
    # surface oil used up: the label says so
    f.reserve = f.surface_floor
    plates.clear()
    g.input._plate = lambda surf, p, lines, **kw: plates.append([ln[0] for ln in lines])
    g.input._draw_field_label(app.screen)
    del g.input._plate
    assert "Surface oil depleted - build an oil rig" in plates[0]


def test_deep_field_label(app):
    g = app.top
    w = g.world
    deep = next((f for f in w.map.oil_fields if f.deep), None)
    if deep is None:
        pytest.skip("no deep field")
    w.fog_of_war = False
    fx, fy = (deep.cx + 0.5) * TILE, (deep.cy + 0.5) * TILE
    g.camera.center_on(fx, fy)
    app.step(1 / 60)
    pos = g.camera.world_to_screen(fx, fy)
    motion(app, pos)
    w.players[0].explored[deep.cy * w.map.width + deep.cx] = 1
    plates = []
    g.input._plate = lambda surf, p, lines, **kw: plates.append([ln[0] for ln in lines])
    g.input._draw_field_label(app.screen)
    del g.input._plate
    assert plates[0][0] == "Deep field" and "Deep field - needs an oil rig" in plates[0]


# ---------------------------------------------------------------------------
# R6: helicopter rotor burst
# ---------------------------------------------------------------------------

def _run(sm, clock, w, seconds):
    for _ in range(int(seconds * 30)):
        clock.t += 1 / 30
        sm.update_world(w, 0, 1 / 30)


def test_rotor_is_a_short_burst_after_a_move_order(mixer):
    sm, clock, chans = mixer
    a = unit(1, "light_heli", 800, 450, z=48.0, order="idle", goal=None)
    b = unit(2, "light_heli", 840, 450, z=48.0, order="idle", goal=None)
    w = FakeWorld(a, b)
    _run(sm, clock, w, 2.0)
    assert sm.loop_volume("rotor_light") == 0.0          # hovering: no rotor bed
    # a group move order: one burst
    for u in (a, b):
        u.order, u.goal, u.moving = "move", (1300.0, 300.0), True
    _run(sm, clock, w, 0.6)
    assert sm.loop_volume("rotor_light") > 0.15
    bursts = [r for r in sm.trace if r[0] == "rotor_burst"]
    assert len(bursts) == 1
    _run(sm, clock, w, 1.0)
    assert 0.0 < sm.rotor_burst_left("rotor_light") < 1.0
    _run(sm, clock, w, 1.5)                              # still flying, the burst is over
    assert sm.loop_volume("rotor_light") == 0.0
    assert not any(c.loops == -1 and c.get_busy() for c in chans)
    # the same destination again: no new burst; a new position: a new one
    _run(sm, clock, w, 0.5)
    assert len([r for r in sm.trace if r[0] == "rotor_burst"]) == 1
    a.goal = (400.0, 700.0)
    _run(sm, clock, w, 0.3)
    assert len([r for r in sm.trace if r[0] == "rotor_burst"]) == 2
    assert sm.loop_volume("rotor_light") > 0.0


def test_designation_beeps(mixer):
    sm, clock, _ = mixer
    clock.t += 1.0
    sm.handle({"type": "mark", "pid": 0, "id": 1, "designate": True, "target": 5,
                     "target_pid": 1, "x": 800, "y": 450})
    clock.t += 1.0
    sm.handle({"type": "mark", "pid": 1, "id": 7, "designate": True, "target": 3,
                     "target_pid": 0, "x": 800, "y": 450})
    names = [r[3] for r in sm.trace if r[0] == "start"]
    assert names.count("lock") == 2


# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------

def test_ai_designation_is_an_ability_order_and_raiders_rules(app):
    g = app.top
    w = g.world
    assert "designate" in ABILITY_ORDERS
    pid = 1
    w.players[pid].faction = "raiders"
    ai = AIController(w, pid, "normal")
    x, y = near_hq(w, 0, 0, pid=pid)
    heavy = w.spawn_unit(pid, "heavy", x, y + 3 * TILE)
    cat = w.spawn_unit(pid, "catapult_truck", x, y + 4 * TILE)
    # the Scrap Crawler cannot fortify, so the Raiders have no home gun
    assert not ai._home_gun(heavy) and not ai._home_gun(cat)
    # the Coalition keeps its artillery as the home gun, not its heavies
    w.players[0].faction = "coalition"
    ai0 = AIController(w, 0, "normal")
    tank = w.spawn_unit(0, "heavy", *near_hq(w, 3, 3))
    truck = w.spawn_unit(0, "cannon_truck", *near_hq(w, 4, 3))
    assert ai0._home_gun(truck) and not ai0._home_gun(tank)
    # the Raiders never want the Trophy System
    for i in range(3):
        w.spawn_unit(pid, "heavy", x + i * TILE, y + 5 * TILE)
    ai.artillery = {heavy.id: [x, y]}
    assert "trophy_system" not in ai._wanted_upgrades()
    # an AI unit never stays on hold fire
    heavy.hold_fire = True
    ai._think_military()
    assert not heavy.hold_fire
