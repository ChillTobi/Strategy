"""UI tests for the content update: radar-gated minimap, the new build menus,
ability buttons (rocket salvo, heavy helicopter modes / unload / rearm),
context cursors for pickup / unload / bomb / repair and the new sounds.

The real App is driven headlessly with posted pygame events, like a player
(see tests/test_integration.py).
"""
import pygame
import pytest

from salvo_helpers import spawn_screamer
from wasteland import data
from wasteland.app import App, GameScene
from wasteland.hud import ABILITY_KEYS, _fit_status, _label_fit, sidebar_metrics
from wasteland.input import CURSORS, SMART_CURSORS
from wasteland.settings import TILE, UserSettings
from wasteland.world import SIM_DT


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def post(t, **kw):
    pygame.event.post(pygame.event.Event(t, **kw))


def motion(app, pos):
    post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
    app.step(1 / 60)


def click(app, pos, button=1):
    post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
    post(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)
    post(pygame.MOUSEBUTTONUP, pos=pos, button=button)
    app.step(1 / 60)


def key(app, k, mod=0):
    post(pygame.KEYDOWN, key=k, mod=mod, unicode="", scancode=0)
    post(pygame.KEYUP, key=k, mod=mod, unicode="", scancode=0)
    app.step(1 / 60)


def own(world, role, pid=0):
    return [e for e in world.entities.values() if e.owner == pid and e.role == role]


def fast_forward(app, seconds):
    g = app.top
    for i in range(int(seconds / SIM_DT)):
        g.sim_tick()
        if i % 15 == 14:
            g.process_world_events()
            g.hud.update(0.5)
            g.input.update(0.5)
            app.step(0.0)
    g.process_world_events()


def run_until(app, cond, seconds, step=0.25):
    for _ in range(int(seconds / step)):
        if cond():
            return True
        fast_forward(app, step)
    return cond()


def place(world, role, near, pid=0):
    """Spawn a finished building on a free, passable spot near tile ``near``."""
    fw, fh = data.building_def(world.players[pid].faction, role).footprint
    cx, cy = near
    for r in range(0, 30):
        for ty in range(cy - r, cy + r + 1):
            for tx in range(cx - r, cx + r + 1):
                if max(abs(tx - cx), abs(ty - cy)) != r or not world.can_place(pid, role, tx, ty):
                    continue
                if all(world.ground_passable(x, y) for x in range(tx - 1, tx + fw + 1)
                       for y in range(ty - 1, ty + fh + 1) if world.map.in_bounds(x, y)):
                    return world.spawn_building(pid, role, tx, ty)
    raise AssertionError(f"no spot for {role}")


def hq_tile(world, pid=0):
    h = own(world, "main_building", pid)[0]
    return int(h.x // TILE), int(h.y // TILE)


def base(world, *roles):
    c = hq_tile(world)
    out = {}
    for i, role in enumerate(roles):
        out[role] = place(world, role, (c[0] + (6 if i % 2 else -6), c[1] + 3))
    return out


def screen_of(g, e):
    return g.camera.world_to_screen(e.x, e.y, getattr(e, "z", 0.0))


def look_at(app, e):
    app.top.camera.center_on(e.x, e.y)
    app.step(1 / 60)


def ability(g, role):
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    return next((b for b in g.hud.ability_buttons if b.role == role), None)


def lines_of(g, e):
    return [t for t, _ in g.hud._ability_lines(e) if t != "bar"]


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


@pytest.fixture()
def app(bank, tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    a = App(["--quickstart", "coalition", "--seed", "11", "--map-size", "small", "--no-sound",
             "--windowed"], settings=UserSettings(), sprites=bank)
    a.force_mouse_focus = False
    for _ in range(400):
        if isinstance(a.top, GameScene):
            break
        a.step(1 / 30)
    assert isinstance(a.top, GameScene)
    yield a
    pygame.event.clear()


# ---------------------------------------------------------------------------
# radar: the minimap needs a powered com station
# ---------------------------------------------------------------------------

def test_minimap_needs_a_powered_com_station(app):
    g = app.top
    w, hud, cam = g.world, g.hud, g.camera
    assert w.fog_of_war and not w.has_radar(0)
    assert not hud.radar_online()
    assert "Com Station" in hud.radar_hint()
    app.draw()                                       # "NO SIGNAL" static placeholder
    assert hud._static
    # clicks on the dead minimap do nothing
    before = (cam.x, cam.y)
    click(app, hud.minimap_rect.move(10, 10).topleft)
    assert (cam.x, cam.y) == before
    assert g.cursor_kind(hud.minimap_rect.center) != "move"
    # hovering explains why
    motion(app, hud.minimap_rect.center)
    assert hud.hover_area == "minimap"
    app.draw()

    base(w, "power_plant")
    cs = place(w, "com_station", hq_tile(w))
    fast_forward(app, 0.5)
    assert w.has_radar(0) and hud.radar_online()
    assert "Radar online" in hud.notifications.texts()
    click(app, hud.minimap_rect.move(10, 10).topleft)
    assert (cam.x, cam.y) != before                  # the minimap works now
    app.draw()

    # selection info of the station
    g.input.select_ids([cs.id])
    hud.update(0.0)
    assert any("Radar online" in t for t, _ in hud._building_lines(cs))

    w.kill(cs)
    fast_forward(app, 0.5)
    assert not hud.radar_online()
    assert any(t.startswith("Radar offline") for t in hud.notifications.texts())
    app.draw()


def test_radar_hint_under_construction_and_unpowered(app):
    g = app.top
    w = g.world
    cs = place(w, "com_station", hq_tile(w))
    cs.complete = False
    assert "under construction" in g.hud.radar_hint()
    cs.complete = True
    p = w.players[0]
    p.power_consumed = p.power_produced + 10         # low power
    assert not w.has_radar(0)
    assert "needs power" in g.hud.radar_hint()


def test_minimap_needs_radar_without_fog(app):
    g = app.top
    g.world.fog_of_war = False
    assert not g.hud.radar_online()             # the rule holds in open-map games too


def test_raiders_names_in_radar_hint(bank, tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    a = App(["--quickstart", "raiders", "--seed", "4", "--map-size", "small", "--no-sound",
             "--windowed"], settings=UserSettings(), sprites=bank)
    a.force_mouse_focus = False
    for _ in range(400):
        if isinstance(a.top, GameScene):
            break
        a.step(1 / 30)
    name = data.building_def("raiders", "com_station").name
    assert a.top.hud.radar_hint() == f"Build a {name}"
    pygame.event.clear()


# ---------------------------------------------------------------------------
# build menus
# ---------------------------------------------------------------------------

def test_construction_menu_lists_new_buildings_with_lock_reasons(app):
    g = app.top
    w = g.world
    dozer = own(w, "bulldozer")[0]
    g.input.select_ids([dozer.id])
    g.hud.update(0.0)
    by_role = {b.role: b for b in g.hud.buttons}
    assert set(by_role) == set(data.CONSTRUCTION_MENU) - {"sea_oil_rig", "sea_wall", "airfield"}   # the support ship builds those; the airfield is Raiders only
    for role in ("com_station", "repair_station", "cannon_tower", "flak_tower"):
        assert role in by_role
        b = by_role[role]
        assert not b.enabled and b.reason, role             # locked at the start
        assert _label_fit(b.name, b.rect.w - 8) is not None, b.name
    # two columns, every name whole, nothing overlaps the panel bottom (720p)
    rects = [b.rect for b in g.hud.buttons]
    assert len({r.x for r in rects}) == 2
    assert max(r.bottom for r in rects) <= g.hud.ctx_rect.bottom
    assert not any(a.colliderect(b) for i, a in enumerate(rects) for b in rects[i + 1:])
    app.draw()

    base(w, "power_plant", "power_plant", "barracks", "vehicle_factory")
    fast_forward(app, 0.2)
    g.hud.update(0.0)
    by_role = {b.role: b for b in g.hud.buttons}
    assert by_role["com_station"].enabled
    assert by_role["repair_station"].enabled
    assert by_role["cannon_tower"].enabled
    assert not by_role["flak_tower"].enabled                 # needs the com station
    place(w, "com_station", hq_tile(w))
    fast_forward(app, 0.2)
    g.hud.update(0.0)
    assert {b.role: b for b in g.hud.buttons}["flak_tower"].enabled
    # the hotkeys reach the new buttons (Q E R T)
    key(app, pygame.K_t)
    assert g.input.placement_role == "flak_tower"
    key(app, pygame.K_ESCAPE)
    assert g.input.placement_role is None and isinstance(app.top, GameScene)


def test_production_menus_offer_rocket_truck_and_heavy_heli(app):
    g = app.top
    w = g.world
    bs = base(w, "power_plant", "power_plant", "barracks", "vehicle_factory", "heliport")
    vf, hp = bs["vehicle_factory"], bs["heliport"]
    g.input.select_ids([vf.id])
    g.hud.update(0.0)
    rt = next(b for b in g.hud.buttons if b.role == "rocket_truck")
    assert not rt.enabled and rt.reason                      # needs a com station
    place(w, "com_station", hq_tile(w))
    fast_forward(app, 0.2)
    g.hud.update(0.0)
    rt = next(b for b in g.hud.buttons if b.role == "rocket_truck")
    assert rt.enabled
    app.draw()
    g.input.select_ids([hp.id])
    g.hud.update(0.0)
    # (the heliport also researches the tank destroyer kit: its button follows)
    assert [b.role for b in g.hud.buttons][:len(hp.defn.produces)] == list(hp.defn.produces)
    assert "heavy_heli" in hp.defn.produces
    app.draw()


# ---------------------------------------------------------------------------
# rocket truck salvo
# ---------------------------------------------------------------------------

def _trucks(app, n=2):
    g = app.top
    w = g.world
    h = own(w, "main_building")[0]
    trucks = [spawn_screamer(w, 0, h.x - TILE + i * TILE, h.y + 3 * TILE)
              for i in range(n)]
    g.camera.center_on(h.x, h.y)
    g.input.select_ids([t.id for t in trucks])
    g.hud.update(0.0)
    return trucks


def test_salvo_button_hotkey_cursor_and_cancel(app):
    g = app.top
    trucks = _trucks(app)
    b = ability(g, "salvo")
    assert b is not None and b.enabled and b.status == "READY"
    assert ABILITY_KEYS["salvo"] == pygame.K_f
    assert any(t == "Salvo ready" for t in lines_of(g, trucks[0]))
    view = g.camera.view_rect
    spot = (view.centerx, view.y + 80)
    # F -> targeting; the cursor and the preview follow the mouse
    key(app, pygame.K_f)
    assert g.input.target_mode == "salvo"
    motion(app, spot)
    assert g.cursor_kind(spot) == "salvo" and "salvo" in CURSORS
    app.draw()
    # right click cancels without firing
    click(app, spot, button=3)
    assert g.input.target_mode is None
    assert all(t.order != "salvo" for t in trucks)
    # Esc cancels (and does not open the pause menu)
    key(app, pygame.K_f)
    assert g.input.target_mode == "salvo"
    key(app, pygame.K_ESCAPE)
    assert g.input.target_mode is None and isinstance(app.top, GameScene)
    # clicking the sidebar button enters targeting as well; clicking it again leaves
    b = ability(g, "salvo")
    click(app, b.rect.center)
    assert g.input.target_mode == "salvo"
    b = ability(g, "salvo")
    assert b.active
    click(app, b.rect.center)
    assert g.input.target_mode is None


def test_salvo_fires_then_reloads(app):
    g = app.top
    w = g.world
    trucks = _trucks(app)
    h = own(w, "main_building")[0]
    enemy = w.spawn_unit(1, "cannon_truck", h.x, h.y - 6 * TILE)
    look_at(app, enemy)
    key(app, pygame.K_f)
    click(app, screen_of(g, enemy))
    assert g.input.target_mode is None
    assert all(t.order == "salvo" for t in trucks)
    assert any(m[2] == "salvo" for m in g.input.markers)
    assert run_until(app, lambda: all(not t.salvo_ready for t in trucks)
                     and all(t.order != "salvo" for t in trucks), 20)
    b = ability(g, "salvo")
    assert not b.enabled or b.status.startswith(("RELOAD", "FIRING"))
    assert b.status.startswith("RELOAD") and b.progress is not None
    assert any(t.startswith("Salvo reloading") for t in lines_of(g, trucks[0]))
    app.draw()
    # not ready: F refuses with a message instead of entering targeting
    key(app, pygame.K_f)
    assert g.input.target_mode is None
    assert any("reloading" in t.lower() for t in g.hud.notifications.texts())
    # after the reload the salvo is back
    assert run_until(app, lambda: all(t.salvo_ready for t in trucks),
                     trucks[0].defn.salvo.reload + 2, step=1.0)
    assert ability(g, "salvo").status == "READY"


def test_shift_click_keeps_salvo_mode_for_remaining_trucks(app):
    g = app.top
    trucks = _trucks(app, 1)
    view = g.camera.view_rect
    key(app, pygame.K_f)
    post(pygame.KEYDOWN, key=pygame.K_LSHIFT, mod=pygame.KMOD_LSHIFT, unicode="", scancode=0)
    click(app, (view.centerx, view.y + 100))
    post(pygame.KEYUP, key=pygame.K_LSHIFT, mod=0, unicode="", scancode=0)
    app.step(1 / 60)
    assert trucks[0].order == "salvo"
    assert g.input.target_mode is None                       # nobody left to fire


# ---------------------------------------------------------------------------
# heavy helicopter: modes, pickup / unload, bombing, rearm
# ---------------------------------------------------------------------------

def _heli_and_truck(app):
    g = app.top
    w = g.world
    h = own(w, "main_building")[0]
    heli = w.spawn_unit(0, "heavy_heli", h.x - 3 * TILE, h.y + 3 * TILE)
    truck = w.spawn_unit(0, "cannon_truck", h.x + 3 * TILE, h.y + 4 * TILE)
    fast_forward(app, 0.2)
    look_at(app, h)
    g.input.select_ids([heli.id])
    g.hud.update(0.0)
    return heli, truck


def _land(app, heli):
    """Land the helicopter on a heliport: the mode is switched there only
    (feature update 3, section 10.1)."""
    w = app.top.world
    pad = place(w, "heliport", hq_tile(w))
    assert w.cmd_land([heli.id], pad.id) == 1
    assert run_until(app, lambda: heli.landed, 20)
    app.top.hud.update(0.0)
    return pad


def test_heavy_heli_mode_toggle_pickup_and_unload(app):
    g = app.top
    w = g.world
    heli, truck = _heli_and_truck(app)
    assert heli.heli_mode == "bomber"
    # feature update 3: bombers attack (A) and every helicopter can LAND (L)
    assert [b.role for b in g.hud.ability_buttons] == ["attack", "patrol", "mode", "rearm", "home", "land"]
    mode = ability(g, "mode")
    assert mode.name == "BOMBER" and mode.pips == (heli.bombs_max, heli.bombs_max)
    assert f"Bombs: {heli.bombs_max}/{heli.bombs_max}" in lines_of(g, heli)
    assert not ability(g, "rearm").enabled                   # bombs are full
    # over an own vehicle a bomber shows no pickup cursor
    assert g.cursor_kind(screen_of(g, truck)) != "pickup"

    _land(app, heli)
    key(app, pygame.K_g)
    assert heli.heli_mode == "transport"
    assert "Transport mode" in g.hud.notifications.texts()
    assert [b.role for b in g.hud.ability_buttons] == ["patrol", "mode", "unload", "home", "land"]
    assert not ability(g, "unload").enabled
    assert "Mode: Transport" in lines_of(g, heli)
    # pickup through a right click (context cursor first)
    motion(app, screen_of(g, truck))
    assert g.cursor_kind(screen_of(g, truck)) == "pickup"
    key(app, pygame.K_1, pygame.KMOD_LCTRL)                  # group 1: heli
    g.input.groups[2] = [truck.id]
    click(app, screen_of(g, truck), button=3)
    assert run_until(app, lambda: heli.carried is truck, 20)
    assert truck.id not in w.entities and w.carrier_of(truck.id) is heli
    g.input.prune()
    assert g.input.groups[2] == [truck.id]                   # a carried vehicle stays grouped
    name = truck.defn.name
    assert any(t.startswith(f"Carrying: {name}") for t in lines_of(g, heli))
    assert ability(g, "mode").status == name and ability(g, "unload").enabled
    app.draw()
    # cannot switch to bomber while carrying
    key(app, pygame.K_g)
    assert heli.heli_mode == "transport"
    assert "Unload the vehicle first" in g.hud.notifications.texts()
    # right click on open ground is a plain move; U sets it down where the heli is
    spot = (g.camera.view_rect.x + 200, g.camera.view_rect.centery)
    motion(app, spot)
    assert g.cursor_kind(spot) != "unload"
    key(app, pygame.K_u)
    assert run_until(app, lambda: heli.carried is None and truck.id in w.entities, 20)
    assert truck.alive and w.carrier_of(truck.id) is None


def test_loaded_heavy_heli_right_click_moves_then_unload_button(app):
    g = app.top
    w = g.world
    heli, truck = _heli_and_truck(app)
    _land(app, heli)
    key(app, pygame.K_g)
    w.cmd_pickup([heli.id], truck.id)
    assert run_until(app, lambda: heli.carried is truck, 20)
    look_at(app, heli)
    spot = (g.camera.view_rect.centerx - 5 * TILE, g.camera.view_rect.centery)
    wx, wy = g.camera.screen_to_world(*spot)
    assert g.cursor_kind(spot) != "unload"
    click(app, spot, button=3)
    assert heli.order == "move" and heli.carried is truck   # flies there loaded
    assert run_until(app, lambda: heli.order != "move", 25)
    assert heli.carried is truck and abs(heli.x - wx) < 2 * TILE
    key(app, pygame.K_u)                                    # UNLOAD: land right here
    assert heli.order == "unload"
    assert run_until(app, lambda: truck.id in w.entities, 25)
    assert abs(truck.x - wx) < 4 * TILE and abs(truck.y - wy) < 4 * TILE


def test_bomber_cursor_bomb_run_and_rearm(app):
    g = app.top
    w = g.world
    heli, _ = _heli_and_truck(app)
    hp = place(w, "heliport", hq_tile(w))
    h = own(w, "main_building")[0]
    enemy = w.spawn_building(1, "power_plant", int(h.x // TILE) + 2, int(h.y // TILE) - 9)
    look_at(app, enemy)
    assert g.cursor_kind(screen_of(g, enemy)) == "bomb" and "bomb" in SMART_CURSORS
    click(app, screen_of(g, enemy), button=3)
    assert heli.order == "bomb"
    assert run_until(app, lambda: heli.bombs == 0, 40)
    assert enemy.hp < enemy.max_hp
    assert ability(g, "mode").pips == (0, heli.bombs_max)
    assert f"Bombs: 0/{heli.bombs_max}" in lines_of(g, heli)
    # flies home and reloads on the pad
    assert run_until(app, lambda: heli.rearm_state == "reloading", 60)
    assert any(t.startswith("Reloading") for t in lines_of(g, heli))
    assert ability(g, "rearm").status.startswith("LOAD")
    g.input.select_ids([hp.id])
    g.hud.update(0.0)
    app.draw()
    assert run_until(app, lambda: heli.bombs == heli.bombs_max, 60, step=1.0)
    assert "Bombs reloaded" in g.hud.notifications.texts()


def test_rearm_button_sends_a_partly_empty_bomber_home(app):
    g = app.top
    w = g.world
    heli, _ = _heli_and_truck(app)
    place(w, "heliport", hq_tile(w))
    heli.bombs = 2
    b = ability(g, "rearm")
    assert b.enabled and b.status == "TO HELIPORT"
    key(app, pygame.K_r)
    assert heli.order == "rearm"
    b = ability(g, "rearm")
    assert not b.enabled and b.status in ("RETURNING", "LOAD 0%")


def test_ctrl_right_click_is_a_plain_move(app):
    g = app.top
    w = g.world
    heli, _ = _heli_and_truck(app)
    h = own(w, "main_building")[0]
    enemy = w.spawn_unit(1, "cannon_truck", h.x, h.y - 6 * TILE)
    look_at(app, enemy)
    post(pygame.KEYDOWN, key=pygame.K_LCTRL, mod=pygame.KMOD_LCTRL, unicode="", scancode=0)
    app.step(1 / 60)
    assert g.cursor_kind(screen_of(g, enemy)) == "move"
    click(app, screen_of(g, enemy), button=3)
    post(pygame.KEYUP, key=pygame.K_LCTRL, mod=0, unicode="", scancode=0)
    app.step(1 / 60)
    assert heli.order == "move" and heli.bombs == heli.bombs_max


# ---------------------------------------------------------------------------
# repair station
# ---------------------------------------------------------------------------

def test_repair_cursor_order_and_progress(app):
    g = app.top
    w = g.world
    base(w, "power_plant", "barracks", "vehicle_factory")
    rs = place(w, "repair_station", hq_tile(w))
    h = own(w, "main_building")[0]
    truck = w.spawn_unit(0, "cannon_truck", h.x + 2 * TILE, h.y + 4 * TILE)
    heli = w.spawn_unit(0, "light_heli", h.x - 2 * TILE, h.y + 4 * TILE)
    truck.hp = truck.max_hp * 0.4
    heli.hp = heli.max_hp * 0.5
    fast_forward(app, 0.2)
    look_at(app, rs)
    g.input.select_ids([truck.id, heli.id])
    assert g.cursor_kind(screen_of(g, rs)) == "repair"
    # healthy vehicles or infantry get no repair cursor
    inf = w.spawn_unit(0, "soldier", h.x, h.y + 5 * TILE)
    g.input.select_ids([inf.id])
    assert g.cursor_kind(screen_of(g, rs)) != "repair"
    g.input.select_ids([truck.id, heli.id])
    click(app, screen_of(g, rs), button=3)
    assert truck.order == "repair" and heli.order == "repair"
    assert any(m[2] == "repair" for m in g.input.markers)
    assert any(t == "Heading to repair" for t in lines_of(g, truck))
    oil = w.players[0].oil
    assert run_until(app, lambda: truck.repair_state == "repairing"
                     or heli.repair_state == "repairing", 30)
    fast_forward(app, 1.0)
    rep = truck if truck.repair_state == "repairing" else heli
    assert any(t.startswith("Repairing:") for t in lines_of(g, rep))
    g.input.select_ids([rs.id])
    g.hud.update(0.0)
    assert any(t.startswith("Repairing:") for t, _ in g.hud._building_lines(rs))
    app.draw()
    assert run_until(app, lambda: truck.hp >= truck.max_hp and heli.hp >= heli.max_hp, 90,
                     step=1.0)
    assert w.players[0].oil < oil                            # repairs cost a little oil
    assert truck.order != "repair" and heli.order != "repair"   # released when done


# ---------------------------------------------------------------------------
# drawing at other window sizes, sounds
# ---------------------------------------------------------------------------

def test_ability_row_draws_in_every_state(app):
    g = app.top
    w = g.world
    h = own(w, "main_building")[0]
    heli, truck = _heli_and_truck(app)
    rt = spawn_screamer(w, 0, h.x, h.y + 3 * TILE)
    g.input.select_ids([heli.id, rt.id])
    g.hud.update(0.0)
    assert [b.role for b in g.hud.ability_buttons] == ["attack", "patrol", "stance", "salvo", "mode", "rearm",
                                                       "land"]
    for b in g.hud.ability_buttons:
        motion(app, b.rect.center)                           # tooltips
        app.draw()
    bottom = g.hud.ability_buttons[0].rect.y
    assert all(b.rect.bottom <= bottom for b in g.hud.buttons)
    rt.salvo_cooldown = 10.0
    heli.bombs = 0
    g.hud.update(0.0)
    app.draw()
    assert ability(g, "salvo").status.startswith("RELOAD")


def test_sidebar_new_content_at_1080p(app):
    w_, _ = sidebar_metrics(1080)
    app.settings.resolution = (1920, 1080)
    app.apply_display_settings()
    g = app.top
    w = g.world
    dozer = own(w, "bulldozer")[0]
    g.input.select_ids([dozer.id])
    g.hud.update(0.0)
    assert len(g.hud.buttons) == len(data.construction_menu("coalition"))
    assert g.hud._header_h("build") in (40, 78)             # 17 entries: compact header at 1080p
    for b in g.hud.buttons:
        assert _label_fit(b.name, b.rect.w - 8) is not None, b.name
    app.draw()
    assert g.hud.rect.w == w_
    app.settings.resolution = (1280, 720)
    app.apply_display_settings()


def test_sound_voices_the_new_events():
    from wasteland.sound import SoundManager
    t = [0.0]
    sm = SoundManager(0.5, clock=lambda: t[0])
    if not sm.enabled:
        pytest.skip("mixer unavailable")
    new = {"salvo", "bomb_whistle", "bomb", "winch", "clunk", "repair", "repaired",
           "reloaded", "radar_on", "radar_off"}
    assert new <= set(sm.sounds)
    sm.human_pid = 0
    played = []
    sm.play = lambda name, *a, **k: played.append(name) or True
    for ev in ({"type": "salvo", "pid": 1, "x": 1, "y": 1},
               {"type": "bomb_drop", "pid": 1, "x": 1, "y": 1},
               {"type": "bomb_explode", "pid": 1, "x": 1, "y": 1},
               {"type": "pickup", "pid": 0, "x": 1, "y": 1},
               {"type": "unload", "pid": 0, "x": 1, "y": 1},
               {"type": "repair_started", "pid": 0, "x": 1, "y": 1},
               {"type": "repair_finished", "pid": 0},
               {"type": "reloaded", "pid": 0, "ability": "salvo"},
               {"type": "radar", "pid": 0, "online": True},
               {"type": "radar", "pid": 0, "online": False},
               {"type": "radar", "pid": 1, "online": True},          # not ours: silent
               {"type": "repair_finished", "pid": 1}):
        sm.handle(ev)
    assert played == ["salvo", "bomb_whistle", "bomb", "winch", "clunk", "repair", "repaired",
                      "reloaded", "radar_on", "radar_off"]


def test_ability_state_line_fits_without_ellipsis(bank):
    """Long state lines shrink, then lose trailing words, before being cut."""
    from wasteland.ui_widgets import text
    width = 72                                   # a 1280x720 ability button
    for s in ("TO HELIPORT", "RELOAD 28 s", "BOMBS 12/12"):
        out, size = _fit_status(s, width)
        assert out == s and text(out, size, (0, 0, 0), True).get_width() <= width
    for faction in data.FACTION_IDS:
        for role in ("cannon_truck", "heavy", "rocket_truck", "harvester"):
            name = data.unit_def(faction, role).name
            out, size = _fit_status(name, width)
            assert "..." not in out and name.startswith(out), name
            assert text(out, size, (0, 0, 0), True).get_width() <= width
    assert _fit_status("Supercalifragilisticexpialidocious", 40)[0].endswith("...")
