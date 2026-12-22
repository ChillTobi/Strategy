"""Tests for the app loop, camera, input controller and sound manager.

The real :class:`wasteland.app.App` is driven headlessly: synthetic pygame
events are posted and ``app.step(dt)`` runs single frames.
"""
import math

import pygame
import pytest

from wasteland import data
from wasteland.app import MAX_SIM_STEPS, App, GameScene, LoadingScene, parse_args
from wasteland.camera import Camera
from wasteland.menus import PauseScene
from wasteland.settings import SIDEBAR_W, SIM_DT, TILE, UserSettings


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def post(t, **kw):
    pygame.event.post(pygame.event.Event(t, **kw))


def motion(app, pos, buttons=(0, 0, 0)):
    post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=buttons)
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


def run_until_game(app, limit=400):
    for _ in range(limit):
        if isinstance(app.top, GameScene):
            return app.top
        app.step(1 / 30)
    raise AssertionError("game did not load")


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True      # render lazily instead of a full warm-up
    return b


@pytest.fixture()
def app(bank, tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    a = App(["--quickstart", "coalition", "--seed", "11", "--map-size", "small", "--no-sound",
             "--windowed"], settings=UserSettings(), sprites=bank)
    a.force_mouse_focus = False
    run_until_game(a)
    yield a
    pygame.event.clear()


def own(world, role, pid=0):
    return [e for e in world.entities.values() if e.owner == pid and e.role == role]


def spawn(world, role, x, y, pid=0):
    return world.spawn_unit(pid, role, x, y)


# ---------------------------------------------------------------------------
# camera
# ---------------------------------------------------------------------------

def test_camera_conversion_and_clamp():
    cam = Camera(0, 0, pygame.Rect(0, 0, 800, 600), 4000, 3000)
    cam.center_on(2000, 1500)
    assert cam.center == (2000, 1500)
    sx, sy = cam.world_to_screen(2000, 1500)
    assert (sx, sy) == (400, 300)
    assert cam.screen_to_world(400, 300) == (2000, 1500)
    cam.center_on(-500, -500)
    assert (cam.x, cam.y) == (0, 0)
    cam.center_on(1e9, 1e9)
    assert cam.x == 4000 - 800 and cam.y == 3000 - 600
    # map smaller than the view: centred
    small = Camera(0, 0, pygame.Rect(0, 0, 800, 600), 400, 300)
    assert small.x == -200 and small.y == -150
    # height projection
    assert cam.world_to_screen(cam.x, cam.y + 100, z=40)[1] == 100 - 30


def test_camera_edge_keys_and_drag():
    s = UserSettings()
    s.scroll_speed = 1000
    cam = Camera(1000, 1000, pygame.Rect(0, 0, 800, 600), 4000, 4000)
    # edge scrolling only with focus
    cam.update(0.1, s, (2, 300), (1060, 600), focused=False)
    assert cam.x == 1000
    edge = cam.update(0.1, s, (2, 300), (1060, 600), focused=True)
    assert edge == (-1, 0) and cam.x == pytest.approx(900)
    s.edge_scroll = False
    cam.update(0.1, s, (2, 300), (1060, 600), focused=True)
    assert cam.x == pytest.approx(900)
    # keys: arrows always, S only when allowed
    cam.update(0.1, s, keys={pygame.K_RIGHT})
    assert cam.x == pytest.approx(1000)
    y0 = cam.y
    cam.update(0.1, s, keys={pygame.K_s}, s_scrolls=False)
    assert cam.y == y0
    cam.update(0.1, s, keys={pygame.K_s}, s_scrolls=True)
    assert cam.y == pytest.approx(y0 + 100)
    # middle-mouse grab and pan: the map follows the mouse
    x0, y0 = cam.x, cam.y
    cam.start_drag((400, 300))
    cam.drag_to((300, 250))
    assert (cam.x, cam.y) == (x0 + 100, y0 + 50)
    cam.end_drag()
    assert not cam.dragging


# ---------------------------------------------------------------------------
# app / loop
# ---------------------------------------------------------------------------

def test_parse_args():
    a = parse_args(["--fullscreen", "--seed", "5", "--quickstart", "raiders"])
    assert a.fullscreen and a.seed == 5 and a.quickstart == "raiders"
    with pytest.raises(SystemExit):
        parse_args(["--windowed", "--fullscreen"])


def test_quickstart_layout(app):
    g = app.top
    W, H = app.screen.get_size()
    assert g.camera.view_rect == pygame.Rect(0, 0, W - SIDEBAR_W, H)
    assert g.hud.rect == pygame.Rect(W - SIDEBAR_W, 0, SIDEBAR_W, H)
    assert g.world.players[0].faction == "coalition"
    assert g.world.map.width == 64
    assert len(g.ais) == 1
    # the camera starts on the main building
    mb = own(g.world, "main_building")[0]
    cx, cy = g.camera.center
    assert abs(cx - mb.x) < W and abs(cy - mb.y) < H


def test_fixed_step_accumulator(app):
    g = app.top
    t0 = g.world.tick
    app.step(SIM_DT * 3 + 1e-6)
    assert g.world.tick - t0 == 3
    t0 = g.world.tick
    app.step(0.25)          # long frame: capped
    assert g.world.tick - t0 == MAX_SIM_STEPS
    t0 = g.world.tick
    app.step(SIM_DT / 2)
    app.step(SIM_DT / 2)
    assert g.world.tick - t0 == 1


def test_pause_stops_simulation(app):
    g = app.top
    key(app, pygame.K_ESCAPE)
    assert isinstance(app.top, PauseScene)
    t0 = g.world.tick
    for _ in range(10):
        app.step(1 / 30)
    assert g.world.tick == t0
    key(app, pygame.K_ESCAPE)
    assert app.top is g
    app.step(1 / 30)
    assert g.world.tick > t0


def test_world_events_drive_hud_and_effects(app):
    g = app.top
    g.world.emit("insufficient_oil", pid=0)
    g.world.emit("explosion", x=100.0, y=100.0, size="large", air=False)
    app.step(1 / 60)
    assert "Insufficient oil" in g.hud.notifications.texts()
    assert g.effects.particles


# ---------------------------------------------------------------------------
# selection / commands
# ---------------------------------------------------------------------------

def test_click_select_and_building_individual(app):
    g = app.top
    w = g.world
    dozer = own(w, "bulldozer")[0]
    mb = own(w, "main_building")[0]
    g.camera.center_on(dozer.x, dozer.y)
    click(app, g.camera.world_to_screen(dozer.x, dozer.y))
    assert g.input.selection == {dozer.id}
    # clicking a building always selects it alone, even with shift
    app.keys_down.add(pygame.K_LSHIFT)
    click(app, g.camera.world_to_screen(mb.x, mb.y))
    app.keys_down.discard(pygame.K_LSHIFT)
    assert g.input.selection == {mb.id}
    # empty ground clears
    click(app, g.camera.world_to_screen(mb.x + 6 * TILE, mb.y - 6 * TILE))
    assert g.input.selection == set()


def test_drag_box_selects_own_units_only(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    g.camera.center_on(mb.x, mb.y)
    s1 = spawn(w, "soldier", mb.x - 40, mb.y + 70)
    s2 = spawn(w, "soldier", mb.x + 40, mb.y + 70)
    enemy = spawn(w, "soldier", mb.x, mb.y + 80, pid=1)
    cam = g.camera
    a = cam.world_to_screen(mb.x - 3 * TILE, mb.y - 3 * TILE)
    b = cam.world_to_screen(mb.x + 3 * TILE, mb.y + 4 * TILE)
    post(pygame.MOUSEMOTION, pos=a, rel=(0, 0), buttons=(0, 0, 0))
    post(pygame.MOUSEBUTTONDOWN, pos=a, button=1)
    post(pygame.MOUSEMOTION, pos=b, rel=(0, 0), buttons=(1, 0, 0))
    app.step(1 / 60)
    assert g.input.drag_rect is not None and g.input.drag_rect.w > 50
    post(pygame.MOUSEBUTTONUP, pos=b, button=1)
    app.step(1 / 60)
    sel = g.input.selection
    assert s1.id in sel and s2.id in sel
    assert enemy.id not in sel and mb.id not in sel
    assert all(w.get(i).kind == "unit" and w.get(i).owner == 0 for i in sel)
    # shift-click toggles a unit out of the selection
    app.keys_down.add(pygame.K_LSHIFT)
    click(app, cam.world_to_screen(s1.x, s1.y))
    app.keys_down.discard(pygame.K_LSHIFT)
    assert s1.id not in g.input.selection and s2.id in g.input.selection


def test_double_click_selects_type_on_screen(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    g.camera.center_on(mb.x, mb.y)
    units = [spawn(w, "buggy", mb.x - 60 + i * 40, mb.y + 90) for i in range(3)]
    other = spawn(w, "soldier", mb.x + 80, mb.y + 120)
    pos = g.camera.world_to_screen(units[0].x, units[0].y)
    click(app, pos)
    click(app, pos)
    sel = g.input.selection
    assert {u.id for u in units} <= sel and other.id not in sel


def test_right_click_move_attack_and_rally(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    g.camera.center_on(mb.x, mb.y)
    s = spawn(w, "soldier", mb.x, mb.y + 80)
    g.input.select_ids([s.id])
    target = (mb.x + 4 * TILE, mb.y + 4 * TILE)
    click(app, g.camera.world_to_screen(*target), button=3)
    assert s.order == "move"
    assert g.input.markers and g.input.markers[-1][2] == "move"
    enemy = spawn(w, "soldier", mb.x + 3 * TILE, mb.y + 2 * TILE, pid=1)
    w.fog_of_war = False
    w.update(SIM_DT)
    assert g.input.cursor_kind(g.camera.world_to_screen(enemy.x, enemy.y)) in ("attack", "select")
    click(app, g.camera.world_to_screen(enemy.x, enemy.y), button=3)
    assert s.order == "attack" and s.target_id == enemy.id
    # rally point for a selected producing building
    g.input.select_ids([mb.id])
    rp = (mb.x - 5 * TILE, mb.y + 5 * TILE)
    click(app, g.camera.world_to_screen(*rp), button=3)
    assert mb.rally is not None and math.hypot(mb.rally[0] - rp[0], mb.rally[1] - rp[1]) < 2


def test_stop_home_and_groups(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    s = spawn(w, "soldier", mb.x, mb.y + 80)
    g.input.select_ids([s.id])
    w.cmd_move([s.id], s.x + 300, s.y)
    key(app, pygame.K_s)
    assert s.order == "idle"
    # S did not scroll the camera while units were selected
    g.camera.center_on(10, 10)
    key(app, pygame.K_h)
    assert abs(g.camera.center[0] - mb.x) < g.camera.view_rect.w
    key(app, pygame.K_3, mod=pygame.KMOD_LCTRL)
    assert g.input.groups[3] == [s.id]
    g.input.clear_selection()
    key(app, pygame.K_3)
    assert g.input.selection == {s.id}


def test_selection_drops_dead(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    s = spawn(w, "soldier", mb.x, mb.y + 80)
    g.input.select_ids([s.id])
    w.kill(s)
    app.step(1 / 60)
    assert s.id not in g.input.selection


def test_placement_mode_and_build(app):
    g = app.top
    w = g.world
    dozer = own(w, "bulldozer")[0]
    mb = own(w, "main_building")[0]
    g.input.select_ids([dozer.id])
    app.step(1 / 60)
    assert g.hud._mode == "build"
    btn = next(b for b in g.hud.buttons if b.role == "power_plant")
    click(app, btn.rect.center)
    assert g.input.placement_role == "power_plant"
    # find a valid spot near the main building
    spot = None
    for r in range(4, 12):
        for dx in range(-r, r + 1):
            for dy in (-r, r):
                if spot is None and w.can_place(0, "power_plant", mb.tx + dx, mb.ty + dy):
                    spot = (mb.tx + dx, mb.ty + dy)
    assert spot is not None
    g.camera.center_on((spot[0] + 1) * TILE, (spot[1] + 1) * TILE)
    pos = g.camera.world_to_screen((spot[0] + 1) * TILE, (spot[1] + 1) * TILE)
    motion(app, pos)
    info = g.input.placement_info()
    assert (info["tx"], info["ty"]) == spot and info["valid"]
    assert g.input.cursor_kind(pos) == "build"
    oil0 = w.players[0].oil
    click(app, pos)
    assert g.input.placement_role is None
    site = [b for b in own(w, "power_plant") if not b.complete]
    assert site and w.players[0].oil == oil0 - site[0].defn.cost
    # right click cancels placement
    click(app, btn.rect.center)
    assert g.input.placement_role == "power_plant"
    click(app, pos, button=3)
    assert g.input.placement_role is None


def test_cursor_shapes():
    from wasteland.input import CURSORS, cursor_image, draw_cursor
    surf = pygame.Surface((64, 64), pygame.SRCALPHA)
    for k in CURSORS:
        img, hot = cursor_image(k)
        assert img.get_width() > 10 and 0 <= hot[0] < img.get_width()
        draw_cursor(surf, k, (32, 32), 0.3)


# ---------------------------------------------------------------------------
# sound
# ---------------------------------------------------------------------------

def test_sound_manager_throttle_and_events():
    from wasteland.sound import SoundManager
    t = [0.0]
    sm = SoundManager(0.5, clock=lambda: t[0])
    if not sm.enabled:
        pytest.skip("mixer unavailable")
    assert set(sm.sounds) >= {"mg", "cannon", "rocket", "explosion_large", "click",
                              "unit_ready", "complete"}
    assert sm.play("mg")
    assert not sm.play("mg")            # same instant: throttled
    t[0] += 1.0
    assert sm.play("mg")
    sm.listener = pygame.Rect(0, 0, 800, 600)
    t[0] += 1.0
    assert not sm.play("cannon", x=100000, y=100000)    # far away: silent
    sm.set_volume(0.0)
    t[0] += 1.0
    assert not sm.play("cannon")
    sm.set_volume(2.0)
    assert sm.volume == 1.0
    for ev in ({"type": "shot", "weapon": "truck_cannon", "x": 1, "y": 1},
               {"type": "explosion", "size": "small", "x": 1, "y": 1},
               {"type": "unit_ready", "pid": 0}, {"type": "bogus"}, {"type": "shot"}):
        sm.handle(ev)


def test_sound_manager_silent_without_mixer(monkeypatch):
    from wasteland import sound

    def boom(*a, **k):
        raise pygame.error("no audio device")
    monkeypatch.setattr(sound.pygame.mixer, "get_init", lambda: None)
    monkeypatch.setattr(sound.pygame.mixer, "init", boom)
    sm = sound.SoundManager(0.7)
    assert not sm.enabled
    assert sm.play("mg") is False
    sm.handle({"type": "shot", "weapon": "rifle", "x": 0, "y": 0})
    sm.set_volume(0.3)
    sm.stop_all()


def test_synth_pcm():
    from wasteland.sound import to_pcm16
    pcm = to_pcm16([0.0, 1.0, -1.0], channels=2)
    assert len(pcm) == 3 * 2 * 2


def test_shift_double_click_adds_same_type_to_the_selection(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    g.camera.center_on(mb.x, mb.y)
    buggies = [spawn(w, "buggy", mb.x - 60 + i * 40, mb.y + 90) for i in range(3)]
    soldiers = [spawn(w, "soldier", mb.x - 60 + i * 40, mb.y + 140) for i in range(2)]
    g.input.select_ids([soldiers[0].id])
    pos = g.camera.world_to_screen(buggies[0].x, buggies[0].y)
    app.keys_down.add(pygame.K_LSHIFT)
    click(app, pos)
    click(app, pos)
    app.keys_down.discard(pygame.K_LSHIFT)
    sel = g.input.selection
    assert {u.id for u in buggies} <= sel and soldiers[0].id in sel
    assert soldiers[1].id not in sel
    # without Shift the double click still replaces the selection
    click(app, pos)
    click(app, pos)
    assert g.input.selection == {u.id for u in buggies}


def test_a_unit_is_only_ever_in_one_group(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    a, b, c = (spawn(w, "soldier", mb.x + 40 * i, mb.y + 90) for i in range(3))
    g.input.select_ids([a.id, b.id])
    g.input.store_group(1)
    g.input.select_ids([b.id, c.id])
    g.input.store_group(2)                       # b leaves group 1
    assert g.input.groups == {1: [a.id], 2: [b.id, c.id]}
    g.input.select_ids([c.id])
    g.input.store_group(1, add=True)             # Ctrl+Shift+n moves c over
    assert g.input.groups == {1: [a.id, c.id], 2: [b.id]}
    assert g.input.group_labels() == {c.id: "1"}
    g.input.select_ids([a.id, b.id, c.id])
    g.input.store_group(3)                       # emptied groups disappear
    assert g.input.groups == {3: [a.id, b.id, c.id]}
