"""Regression tests for review findings in the app layer (input, HUD, menus,
save / load and settings robustness).

The real App is driven headlessly with posted pygame events, like a player.
"""
import gzip
import json
import os

import pygame
import pytest

from wasteland import saveload
from wasteland.app import App, GameScene, LoadingScene
from wasteland.hud import _label_fit, sidebar_metrics
from wasteland.input import CURSORS, SCROLL_CURSORS
from wasteland.menus import (ConfirmScene, GameOverScene, MainMenuScene, NewGameScene, PauseScene,
                             SaveLoadScene)
from wasteland.settings import TILE, UserSettings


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


def button(scene, label):
    for w in scene.ui.widgets:
        if getattr(w, "label", None) == label:
            return w
    raise AssertionError(f"no button {label!r} in {[getattr(w, 'label', '') for w in scene.ui.widgets]}")


def run_until(app, cls, limit=400, dt=1 / 30):
    for _ in range(limit):
        if isinstance(app.top, cls):
            return app.top
        app.step(dt)
    raise AssertionError(f"{cls.__name__} did not appear (top={type(app.top).__name__})")


def own(world, role, pid=0):
    return [e for e in world.entities.values() if e.owner == pid and e.role == role]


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
    run_until(a, GameScene)
    yield a
    pygame.event.clear()


def screen_of(g, e):
    return g.camera.world_to_screen(e.x, e.y)


# ---------------------------------------------------------------------------
# REQ-1 / ROB-1: Shift+group recall must never mix a building into a selection
# ---------------------------------------------------------------------------

def test_shift_recall_unit_group_while_building_selected(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    dozer = own(w, "bulldozer")[0]
    g.camera.center_on(mb.x, mb.y)
    click(app, screen_of(g, dozer))
    assert g.input.selection == {dozer.id}
    key(app, pygame.K_2, pygame.KMOD_LCTRL)
    click(app, screen_of(g, mb))
    assert g.input.selection == {mb.id}
    key(app, pygame.K_2, pygame.KMOD_LSHIFT)      # used to crash the HUD (KeyError)
    app.step(1 / 60)
    assert g.input.selection == {dozer.id}
    assert g.hud._mode == "build"


def test_shift_recall_building_group_while_unit_selected(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    dozer = own(w, "bulldozer")[0]
    g.camera.center_on(mb.x, mb.y)
    click(app, screen_of(g, mb))
    key(app, pygame.K_1, pygame.KMOD_LCTRL)
    assert g.input.groups[1] == [mb.id]
    click(app, screen_of(g, dozer))
    key(app, pygame.K_1, pygame.KMOD_LSHIFT)
    app.step(1 / 60)
    assert g.input.selection == {mb.id}
    assert g.hud._mode == "produce"
    # shift-recalling a unit group adds to an own-unit selection as before
    s = w.spawn_unit(0, "soldier", mb.x + 60, mb.y + 90)
    g.input.select_ids([s.id])
    key(app, pygame.K_3, pygame.KMOD_LCTRL)
    g.input.select_ids([dozer.id])
    key(app, pygame.K_3, pygame.KMOD_LSHIFT)
    assert g.input.selection == {dozer.id, s.id}


def test_shift_recall_does_not_mix_in_enemy(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    dozer = own(w, "bulldozer")[0]
    enemy = w.spawn_unit(1, "buggy", mb.x + 3 * TILE, mb.y + 3 * TILE)
    w.players[0].visible[int(enemy.y // TILE) * w.map.width + int(enemy.x // TILE)] = 1
    g.camera.center_on(mb.x, mb.y)
    g.input.select_ids([dozer.id])
    key(app, pygame.K_2, pygame.KMOD_LCTRL)
    g.input.click_select(enemy, False)
    assert g.input.selection == {enemy.id}
    key(app, pygame.K_2, pygame.KMOD_LSHIFT)
    assert g.input.selection == {dozer.id}


def test_hud_survives_a_mixed_selection(app):
    """Safety net: even a forced mixed selection never crashes the sidebar."""
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    dozer = own(w, "bulldozer")[0]
    s = w.spawn_unit(0, "soldier", mb.x + 60, mb.y + 90)
    g.input.selection = {mb.id, dozer.id, s.id}
    g.hud.update(0.0)                              # before input.update runs
    assert g.hud._mode in ("build", "multi")
    assert all(b.role != "main_building" for b in g.hud.buttons)
    app.draw()
    app.step(1 / 60)                               # input enforces the rule
    assert g.input.selection == {dozer.id, s.id}


# ---------------------------------------------------------------------------
# UI-2: drags do not survive the pause menu / focus loss
# ---------------------------------------------------------------------------

def test_middle_drag_does_not_survive_pause(app):
    g = app.top
    cam = g.camera
    vr = cam.view_rect
    p = (vr.centerx, vr.centery)
    motion(app, p)
    post(pygame.MOUSEBUTTONDOWN, pos=p, button=2)
    app.step(1 / 60)
    assert cam.dragging
    key(app, pygame.K_ESCAPE)
    assert isinstance(app.top, PauseScene)
    assert not cam.dragging
    post(pygame.MOUSEBUTTONUP, pos=p, button=2)    # released while paused
    app.step(1 / 60)
    click(app, button(app.top, "RESUME").rect.center)
    assert app.top is g
    x0, y0 = cam.x, cam.y
    motion(app, (p[0] - 300, p[1] - 100))
    assert (cam.x, cam.y) == (x0, y0)


def test_esc_cancels_box_drag_and_menu_button_works_after_pause(app):
    g = app.top
    vr = g.camera.view_rect
    a = (vr.centerx, vr.centery)
    motion(app, a)
    post(pygame.MOUSEBUTTONDOWN, pos=a, button=1)
    post(pygame.MOUSEMOTION, pos=(a[0] + 80, a[1] + 60), rel=(0, 0), buttons=(1, 0, 0))
    app.step(1 / 60)
    assert g.input.drag_rect is not None
    key(app, pygame.K_ESCAPE)                      # cancels the drag, no menu
    assert app.top is g
    assert g.input._press is None and g.input.drag_rect is None
    post(pygame.MOUSEBUTTONUP, pos=(a[0] + 80, a[1] + 60), button=1)
    app.step(1 / 60)
    # a left press, then P (pause) - the release goes to the pause menu
    post(pygame.MOUSEBUTTONDOWN, pos=a, button=1)
    app.step(1 / 60)
    key(app, pygame.K_p)
    assert isinstance(app.top, PauseScene)
    assert g.input._press is None
    post(pygame.MOUSEBUTTONUP, pos=a, button=1)
    app.step(1 / 60)
    click(app, button(app.top, "RESUME").rect.center)
    assert app.top is g
    # the very next click on MENU opens the pause menu again
    click(app, g.hud.menu_button.rect.center)
    assert isinstance(app.top, PauseScene)


def test_focus_loss_resets_pointer_state(app):
    g = app.top
    vr = g.camera.view_rect
    p = (vr.centerx, vr.centery)
    post(pygame.MOUSEBUTTONDOWN, pos=p, button=2)
    app.step(1 / 60)
    assert g.camera.dragging
    if hasattr(pygame, "WINDOWFOCUSLOST"):
        post(pygame.WINDOWFOCUSLOST)
        app.step(1 / 60)
    else:                                          # pragma: no cover - pygame 1.x
        g.reset_pointer_state()
    assert not g.camera.dragging and g.input._press is None


# ---------------------------------------------------------------------------
# UI-3: the box-select anchor stays in the world while the camera scrolls
# ---------------------------------------------------------------------------

def test_box_anchor_survives_edge_scrolling(app):
    g = app.top
    w = g.world
    cam = g.camera
    mb = own(w, "main_building")[0]
    s = w.spawn_unit(0, "soldier", mb.x + 2 * TILE, mb.y + 3 * TILE)
    app.step(1 / 60)
    cam.center_on(s.x - 200, s.y)
    start = screen_of(g, s)
    motion(app, start)
    post(pygame.MOUSEBUTTONDOWN, pos=start, button=1)
    app.step(1 / 60)
    app.force_mouse_focus = True
    edge = (2, start[1] + 20)
    x0 = cam.x
    post(pygame.MOUSEMOTION, pos=edge, rel=(0, 0), buttons=(1, 0, 0))
    for _ in range(15):
        app.step(1 / 30)
    app.force_mouse_focus = False
    assert cam.x < x0 - 100                        # the camera really scrolled
    # the drawn box still starts at the soldier
    sx, _ = cam.world_to_screen(s.x, s.y)
    assert g.input.drag_rect.right in range(sx - 2, sx + 3) or sx >= cam.view_rect.right
    post(pygame.MOUSEBUTTONUP, pos=edge, button=1)
    app.step(1 / 60)
    assert s.id in g.input.selection


# ---------------------------------------------------------------------------
# UI-6: the oil-rig ghost snaps to a valid spot of the hovered oil field
# ---------------------------------------------------------------------------

def test_oil_rig_ghost_snaps_to_field(app):
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    dozer = own(w, "bulldozer")[0]
    field = min(w.map.oil_fields, key=lambda f: (f.cx * TILE - mb.x) ** 2 + (f.cy * TILE - mb.y) ** 2)
    for (tx, ty) in field.tiles:
        w.players[0].explored[ty * w.map.width + tx] = 1
    g.input.select_ids([dozer.id])
    w.players[0].oil = 10000
    assert g.input.begin_placement("oil_rig")
    g.camera.center_on(field.cx * TILE, field.cy * TILE)
    valid = 0
    total = 0
    for (tx, ty) in field.tiles:
        for ox in (4, 16, 28):
            for oy in (4, 16, 28):
                pos = g.camera.world_to_screen(tx * TILE + ox, ty * TILE + oy)
                g.input._update_placement_tile(pos)
                info = g.input.placement_info()
                total += 1
                valid += bool(info["valid"])
    assert valid == total                       # every point on the field gives a green ghost
    # far away from any field: free placement (red on plain ground)
    g.input._update_placement_tile(screen_of(g, mb))
    assert not g.input.placement_info()["valid"]


# ---------------------------------------------------------------------------
# UI-7: directional cursor while edge scrolling
# ---------------------------------------------------------------------------

def test_edge_scroll_cursor(app):
    g = app.top
    assert set(SCROLL_CURSORS.values()) <= set(CURSORS)
    g.camera.center_on(g.camera.map_px_w / 2, g.camera.map_px_h / 2)
    app.force_mouse_focus = True
    W, H = app.screen.get_size()
    for pos, kind in (((1, H // 2), "scroll_w"), ((W - 1, H // 2), "scroll_e"),
                      ((W // 3, 0), "scroll_n"), ((1, H - 1), "scroll_sw")):
        motion(app, pos)
        assert g.cursor_kind(pos) == kind
    app.force_mouse_focus = False
    motion(app, (W // 3, H // 2))
    assert not g.cursor_kind((W // 3, H // 2)).startswith("scroll")


# ---------------------------------------------------------------------------
# UI-4 / UI-5: sidebar size, labels, energy bar
# ---------------------------------------------------------------------------

def test_sidebar_scales_and_names_fit(app):
    assert sidebar_metrics(720) == (260, 236)
    assert sidebar_metrics(600) == (260, 236)
    assert sidebar_metrics(1080) == (340, 316)
    assert sidebar_metrics(2160) == (340, 316)
    g = app.top
    w = g.world
    dozer = own(w, "bulldozer")[0]
    g.input.select_ids([dozer.id])
    g.hud.update(0.0)
    assert g.hud.buttons
    for b in g.hud.buttons:                      # whole names at 720p
        assert _label_fit(b.name, b.rect.w - 8) is not None, b.name
    app.draw()


def test_energy_bar_reads_full_with_spare_power(app):
    g = app.top
    p = g.world.players[0]
    p.power_produced, p.power_consumed = 40, 0
    surf = app.screen
    surf.fill((0, 0, 0))
    g.hud._draw_energy(surf)
    r = g.hud.energy_rect
    c = surf.get_at((r.x + 40 + (r.w - 50) // 2, r.y + 19 + 8))
    assert c.g > 150                              # bright green, not a dark track


# ---------------------------------------------------------------------------
# REQ-3 / UI-10: menus
# ---------------------------------------------------------------------------

def test_pause_menu_has_new_game(app):
    key(app, pygame.K_ESCAPE)
    pause = app.top
    assert isinstance(pause, PauseScene)
    labels = [w.label for w in pause.ui.widgets]
    for need in ("NEW GAME", "SAVE GAME", "LOAD GAME", "SETTINGS", "EXIT TO DESKTOP"):
        assert need in labels
    click(app, button(pause, "NEW GAME").rect.center)
    assert isinstance(app.top, ConfirmScene)
    click(app, button(app.top, "YES").rect.center)
    assert isinstance(app.top, NewGameScene)
    assert app.game is None


def test_game_over_offers_load_and_quickload(app):
    g = app.top
    key(app, pygame.K_F5)
    assert os.path.exists(saveload.slot_path(saveload.QUICKSAVE))
    w = g.world
    for e in list(w.entities.values()):
        if e.owner == 0:
            w.kill(e)
    go = run_until(app, GameOverScene, limit=200)
    assert not go.victory
    # F5 during / after the end of the battle is refused
    ok, msg = app.save_current_game(3)
    assert not ok and "over" in msg
    click(app, button(go, "LOAD GAME").rect.center)
    assert isinstance(app.top, SaveLoadScene) and app.top.mode == "load"
    key(app, pygame.K_ESCAPE)
    assert app.top is go
    key(app, pygame.K_F9)
    assert isinstance(app.top, LoadingScene)
    g2 = run_until(app, GameScene)
    assert g2.world.winner is None


# ---------------------------------------------------------------------------
# ROB-7: a save of a decided battle shows the result screen
# ---------------------------------------------------------------------------

def test_loading_a_finished_battle_shows_game_over(app):
    g = app.top
    g.world.winner = 0
    saveload.save_game(4, g.world, g.ais, g.save_meta())
    assert app.load_saved_game(4)
    run_until(app, GameScene)
    go = run_until(app, GameOverScene, limit=10)
    assert go.victory



def test_a_drawn_battle_is_shown_as_a_draw_and_cannot_be_saved(app):
    """SIM-6: mutual annihilation sets world.game_over with winner None."""
    g = app.top
    w = g.world
    for _ in range(30):
        g.sim_tick()
    for e in list(w.entities.values()):
        if e.kind in ("unit", "building"):
            w.kill(e, None, None)
    for _ in range(30):
        g.sim_tick()
    assert w.game_over and w.winner is None
    ok, msg = app.save_current_game(3)
    assert not ok and "over" in msg
    go = run_until(app, GameOverScene, limit=400)
    assert not go.victory and go.is_draw and go.title == "Draw"
    app.step(0.5)                    # draws without errors


# ---------------------------------------------------------------------------
# ROB-3: malformed save files
# ---------------------------------------------------------------------------

def _rewrite(path, mutate):
    with gzip.open(path, "rb") as fh:
        doc = json.loads(fh.read().decode("utf-8"))
    mutate(doc)
    with gzip.open(path, "wb") as fh:
        fh.write(json.dumps(doc).encode("utf-8"))


def _set(path, *keys_and_value):
    *keys, value = keys_and_value

    def m(doc):
        d = doc
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = value
    return m


@pytest.mark.parametrize("name,mutate,loadable", [
    ("meta_list", lambda d: d.__setitem__("meta", [1, 2]), True),
    ("game_time_str", lambda d: d["meta"].__setitem__("game_time", "12:30"), True),
    ("faction_list", lambda d: d["meta"].__setitem__("human_faction", ["x"]), True),
    ("name_num", lambda d: d["meta"].__setitem__("name", 5), True),
    ("date_str", lambda d: d["meta"].__setitem__("date", "yesterday"), True),
    ("world_list", lambda d: d.__setitem__("world", []), False),
    ("ai_string", lambda d: d.__setitem__("ai", ["oops"]), False),
    ("ai_not_list", lambda d: d.__setitem__("ai", "oops"), False),
    ("human_pid_7", lambda d: d["meta"].__setitem__("human_pid", 7), False),
    ("human_pid_str", lambda d: d["meta"].__setitem__("human_pid", "x"), False),
    ("one_player", lambda d: d["world"].__setitem__("players", d["world"]["players"][:1]), False),
    ("owner_5", lambda d: d["world"]["entities"][0].__setitem__("owner", 5), False),
    ("hp_str", lambda d: d["world"]["entities"][0].__setitem__("hp", "x"), False),
    ("role_bad", lambda d: d["world"]["entities"][0].__setitem__("role", "death_star"), False),
])
def test_malformed_saves_never_crash(app, name, mutate, loadable):
    g = app.top
    path = saveload.save_game(5, g.world, g.ais, g.save_meta())
    _rewrite(path, mutate)
    entries = saveload.saves_by_slot()           # the list never raises
    e = entries[5]
    assert isinstance(e["name"], str) and isinstance(e["game_time"], float)
    assert isinstance(e["faction"], str) and isinstance(e["date"], float)
    if loadable:
        world, ais, meta = saveload.load_game(5)
        assert len(world.players) == 2
    else:
        with pytest.raises(saveload.SaveError):
            saveload.load_game(5)
    # the load menu and the main menu can be shown with this file present
    key(app, pygame.K_ESCAPE)
    click(app, button(app.top, "LOAD GAME").rect.center)
    assert isinstance(app.top, SaveLoadScene)
    app.draw()
    app.go_main_menu()
    app.step(1 / 60)
    assert isinstance(app.top, MainMenuScene)


def test_app_starts_with_a_bad_save_present(bank, tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    os.makedirs(tmp_path / "saves")
    doc = {"format": "wasteland-save", "version": 1, "meta": {"game_time": "12:30"},
           "world": {}, "ai": []}
    with gzip.open(tmp_path / "saves" / "slot_01.sav", "wb") as fh:
        fh.write(json.dumps(doc).encode())
    a = App(["--no-sound", "--windowed"], settings=UserSettings(), sprites=bank)
    a.step(1 / 60)
    assert isinstance(a.top, MainMenuScene)


# ---------------------------------------------------------------------------
# ROB-4: invalid settings.json / unwritable data folder
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("content", [
    "[]", "null", '"hello"', "42",
    '{"resolution": "1920x1080"}', '{"resolution": [800]}', '{"resolution": null}',
    '{"resolution": [100000, 100000]}', '{"sfx_volume": "loud"}', '{"scroll_speed": "fast"}',
    '{"edge_margin": "x"}', '{"show_fps": "no", "fullscreen": "yes"}',
    '{"difficulty": ["hard"], "map_size": {"a": 1}}', '{"scroll_speed": NaN}',
])
def test_bad_settings_file_falls_back_to_defaults(tmp_path, monkeypatch, content):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    (tmp_path / "settings.json").write_text(content)
    s = UserSettings.load()
    d = UserSettings()
    assert isinstance(s.resolution, list) and len(s.resolution) == 2
    assert 1024 <= s.resolution[0] <= 7680 and 600 <= s.resolution[1] <= 4320
    assert isinstance(s.scroll_speed, int) and 300 <= s.scroll_speed <= 2400
    assert isinstance(s.edge_margin, int) and 0 <= s.edge_margin <= 64
    assert isinstance(s.sfx_volume, float) and 0.0 <= s.sfx_volume <= 1.0
    assert s.show_fps is d.show_fps and s.fullscreen is d.fullscreen
    assert s.difficulty == d.difficulty and s.map_size == d.map_size


def test_valid_settings_are_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    (tmp_path / "settings.json").write_text(json.dumps(
        {"resolution": [1366, 768], "fullscreen": True, "scroll_speed": 5000, "edge_margin": 20,
         "sfx_volume": 0.25, "show_fps": True, "difficulty": "hard", "map_size": "large",
         "fog_of_war": False, "unknown": 1}))
    s = UserSettings.load()
    assert s.resolution == [1366, 768] and s.fullscreen is True and s.scroll_speed == 2400
    assert s.edge_margin == 20 and s.sfx_volume == 0.25 and s.show_fps is True
    assert s.difficulty == "hard" and s.map_size == "large" and s.fog_of_war is False


def test_app_starts_with_unwritable_home(bank, tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("WASTELAND_HOME", str(blocker / "home"))   # cannot be created
    s = UserSettings.load()
    a = App(["--no-sound", "--windowed"], settings=s, sprites=bank)
    a.step(1 / 60)
    assert isinstance(a.top, MainMenuScene)
    assert saveload.list_saves() == []
    s.save()                                     # silently does nothing


def test_sanitize_meta_rejects_bad_values(app):
    from wasteland.app import sanitize_meta
    w = app.top.world
    m = sanitize_meta({"human_pid": 7, "camera": ["a", "b"], "game_time": "12:30"}, w)
    assert m["human_pid"] == 0 and m["camera"] is None and isinstance(m["game_time"], float)
    m = sanitize_meta({"human_pid": True, "camera": [1, float("nan")]}, w)
    assert m["human_pid"] == 0 and m["camera"] is None
    m = sanitize_meta({"human_pid": 1, "camera": [100, 200]}, w)
    assert m["human_pid"] == 1 and m["camera"] == (100.0, 200.0)
    assert sanitize_meta([1, 2], w)["human_pid"] == 0


def test_failed_loading_returns_to_menu_with_message(app, monkeypatch):
    from wasteland import app as app_mod
    from wasteland.menus import MessageScene
    g = app.top
    saveload.save_game(6, g.world, g.ais, g.save_meta())

    def boom(*a, **k):
        raise ValueError("broken")
    monkeypatch.setattr(app_mod, "GameScene", boom)
    assert app.load_saved_game(6)
    msg = run_until(app, MessageScene, limit=200)
    assert "Cannot load" in msg.title
    key(app, pygame.K_RETURN)
    assert isinstance(app.top, MainMenuScene)
