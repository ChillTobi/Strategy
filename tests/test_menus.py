"""Menu flow tests: title -> new game -> loading -> game -> pause -> save/load,
settings, confirm dialogs and the game-over screen, all driven by mouse
events through the real App."""
import os

import pygame
import pytest

from wasteland import saveload
from wasteland.app import App, GameScene, LoadingScene
from wasteland.hud import sidebar_metrics
from wasteland.menus import (Backdrop, ConfirmScene, GameOverScene, MainMenuScene, MessageScene,
                             NewGameScene, PauseScene, SaveLoadScene, SettingsScene, title_image)
from wasteland.settings import UserSettings
from wasteland.ui_widgets import (Button, Dropdown, Segmented, Slider, TextInput, Toggle,
                                  WidgetGroup)


def post(t, **kw):
    pygame.event.post(pygame.event.Event(t, **kw))


def click(app, pos, button=1):
    post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
    post(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)
    post(pygame.MOUSEBUTTONUP, pos=pos, button=button)
    app.step(1 / 60)


def key(app, k, uni=""):
    post(pygame.KEYDOWN, key=k, mod=0, unicode=uni, scancode=0)
    post(pygame.KEYUP, key=k, mod=0, unicode=uni, scancode=0)
    app.step(1 / 60)


def button(scene, label):
    return next(w for w in scene.ui.widgets if isinstance(w, Button) and w.label == label)


def widget(scene, cls, label=None):
    return next(w for w in scene.ui.widgets if isinstance(w, cls)
                and (label is None or getattr(w, "label", None) == label))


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
    a = App(["--windowed", "--no-sound"], settings=UserSettings(), sprites=bank)
    a.force_mouse_focus = False
    a.step(1 / 60)
    yield a
    pygame.event.clear()


def start_small_game(app):
    click(app, button(app.top, "NEW GAME").rect.center)
    ng = app.top
    assert isinstance(ng, NewGameScene)
    size = widget(ng, Segmented, "Map size")
    cell = size._cells()[0]
    click(app, cell.center)
    assert ng.map_size == "small"
    click(app, button(ng, "START").rect.center)
    assert isinstance(app.top, LoadingScene)
    for _ in range(300):
        if isinstance(app.top, GameScene):
            return app.top
        app.step(1 / 30)
    raise AssertionError("game did not start")


def test_main_menu_buttons(app):
    mm = app.top
    assert isinstance(mm, MainMenuScene)
    labels = [w.label for w in mm.ui.widgets]
    assert labels == ["NEW GAME", "MULTIPLAYER", "LOAD GAME", "SETTINGS", "EXIT"]
    assert not button(mm, "LOAD GAME").enabled      # no saves yet
    click(app, button(mm, "SETTINGS").rect.center)
    assert isinstance(app.top, SettingsScene)
    key(app, pygame.K_ESCAPE)
    assert app.top is mm
    click(app, button(mm, "EXIT").rect.center)
    assert app.running is False


def test_new_game_screen_options(app):
    click(app, button(app.top, "NEW GAME").rect.center)
    ng = app.top
    dd = ng.faction_dds[0]                 # the human's faction (slot 0)
    click(app, dd.box.center)
    assert dd.open
    lr = dd._list_rect()
    click(app, (lr.x + 10, lr.y + 2 + Dropdown.ROW_H + 5))     # second entry: Rust Raiders
    assert ng.faction == "raiders" and not dd.open
    diff = ng.diff_segs[1]                 # the AI opponent's difficulty
    click(app, diff._cells()[2].center)
    assert ng.difficulty == "hard"
    fog = widget(ng, Toggle)
    click(app, fog.rect.center)
    assert ng.fog is False
    seed = widget(ng, TextInput)
    click(app, seed.rect.center)
    assert seed.focused
    for _ in range(12):
        key(app, pygame.K_BACKSPACE)
    for ch in "12a3":
        key(app, ord(ch), uni=ch)
    key(app, pygame.K_RETURN)
    assert ng.seed_text == "123"           # numeric only
    old = ng.seed_text
    click(app, button(ng, "RANDOMISE").rect.center)
    assert ng.seed_text != old or ng.seed_text.isdigit()
    o = ng.options()
    assert o["faction"] == "raiders" and o["difficulty"] == "hard" and o["fog_of_war"] is False
    click(app, button(ng, "BACK").rect.center)
    assert isinstance(app.top, MainMenuScene)


def test_full_flow_new_game_pause_save_load(app, tmp_path):
    g = start_small_game(app)
    assert g.world.map.width == 64
    for _ in range(30):
        app.step(1 / 30)
    # Esc -> pause -> save
    key(app, pygame.K_ESCAPE)
    pause = app.top
    assert isinstance(pause, PauseScene)
    click(app, button(pause, "SAVE GAME").rect.center)
    sl = app.top
    assert isinstance(sl, SaveLoadScene) and sl.mode == "save"
    assert sl.selected == 1
    click(app, sl.action.rect.center)
    assert "saved" in sl.status.lower()
    assert os.path.exists(saveload.slot_path(1))
    saved_time = g.world.time
    # overwrite asks for confirmation
    click(app, sl.action.rect.center)
    assert isinstance(app.top, ConfirmScene)
    key(app, pygame.K_ESCAPE)
    assert app.top is sl
    key(app, pygame.K_ESCAPE)
    assert app.top is pause
    # resume and play on
    click(app, button(pause, "RESUME").rect.center)
    assert app.top is g
    for _ in range(30):
        app.step(1 / 30)
    assert g.world.time > saved_time
    # pause -> load slot 1 (double click on the row)
    key(app, pygame.K_ESCAPE)
    click(app, button(app.top, "LOAD GAME").rect.center)
    ld = app.top
    assert isinstance(ld, SaveLoadScene) and ld.mode == "load"
    row = ld.rows.index(1)
    lr = ld.list_rect()
    pos = (lr.x + 100, lr.y + 2 + row * ld.ROW_H + ld.ROW_H // 2)
    click(app, pos)
    assert ld.selected == 1 and ld.action.enabled
    click(app, ld.action.rect.center)
    assert isinstance(app.top, LoadingScene)
    for _ in range(300):
        if isinstance(app.top, GameScene):
            break
        app.step(1 / 30)
    g2 = app.top
    assert isinstance(g2, GameScene) and g2 is not g
    assert g2.world.time == pytest.approx(saved_time, abs=0.05)
    assert len(g2.ais) == 1
    # quicksave / quickload
    key(app, pygame.K_F5)
    assert os.path.exists(saveload.slot_path(saveload.QUICKSAVE))
    key(app, pygame.K_F9)
    assert isinstance(app.top, LoadingScene)


def test_load_error_shows_message(app):
    path = saveload.slot_path(2)
    with open(path, "wb") as fh:
        fh.write(b"not a save")
    assert app.load_saved_game(2) is False
    assert isinstance(app.top, MessageScene)
    key(app, pygame.K_RETURN)
    assert isinstance(app.top, MainMenuScene)


def test_settings_apply_and_persist(app):
    click(app, button(app.top, "SETTINGS").rect.center)
    st = app.top
    vol = widget(st, Slider, "Effects volume")
    t = vol.track
    click(app, (t.x + 1, t.centery))
    assert app.settings.sfx_volume == pytest.approx(0.0, abs=0.06)
    fps = widget(st, Toggle, "Show FPS")
    click(app, fps.rect.center)
    assert app.settings.show_fps is True
    edge = widget(st, Toggle, "Edge scrolling")
    click(app, edge.rect.center)
    assert app.settings.edge_scroll is False
    res = widget(st, Dropdown)
    click(app, res.box.center)
    assert res.open
    lr = res._list_rect()
    # choose 1366x768
    idx = [v for v, _ in res.options].index((1366, 768))
    click(app, (lr.x + 20, lr.y + 2 + idx * res.ROW_H + res.ROW_H // 2))
    assert app.screen.get_size() == (1366, 768)
    assert tuple(app.settings.resolution) == (1366, 768)
    loaded = UserSettings.load()
    assert loaded.show_fps is True and loaded.edge_scroll is False
    assert tuple(loaded.resolution) == (1366, 768)
    # layouts follow the new size
    app.draw()
    key(app, pygame.K_ESCAPE)
    assert isinstance(app.top, MainMenuScene)


def test_resize_in_game_relayouts(app):
    g = start_small_game(app)
    app.settings.resolution = [1600, 900]
    app.apply_display_settings()
    # the sidebar grows with the window height (260 px at 720p, 340 at 1080p)
    sw, mm = sidebar_metrics(900)
    assert sw == 300 and mm == 276
    assert g.camera.view_rect.size == (1600 - sw, 900)
    assert g.hud.rect.x == 1600 - sw and g.hud.minimap_rect.size == (mm, mm)
    app.step(1 / 30)
    app.settings.resolution = [1920, 1080]
    app.apply_display_settings()
    assert g.hud.rect.w == 340 and g.hud.minimap_rect.w == 316
    assert g.hud.ctx_rect.bottom < g.hud.clock_rect.top
    app.step(1 / 30)


def test_game_over_screen(app):
    g = start_small_game(app)
    w = g.world
    for e in list(w.entities.values()):
        if e.owner == 1:
            w.kill(e)
    for _ in range(int(30 * 3.5)):
        app.step(1 / 30)
        if isinstance(app.top, GameOverScene):
            break
    go = app.top
    assert isinstance(go, GameOverScene) and go.victory
    app.draw()
    click(app, button(go, "MAIN MENU").rect.center)
    assert isinstance(app.top, MainMenuScene)


def test_exit_to_menu_needs_confirmation(app):
    start_small_game(app)
    key(app, pygame.K_ESCAPE)
    click(app, button(app.top, "EXIT TO MAIN MENU").rect.center)
    conf = app.top
    assert isinstance(conf, ConfirmScene)
    click(app, button(conf, "YES").rect.center)
    assert isinstance(app.top, MainMenuScene) and len(app.scenes) == 1


def test_backdrop_and_title_render():
    surf = pygame.Surface((800, 500))
    b = Backdrop()
    for _ in range(20):
        b.update(0.1, (800, 500))
    b.draw(surf)
    assert surf.get_at((400, 10)) != surf.get_at((400, 480))
    img = title_image(60)
    assert img.get_width() > 200


def test_widget_group_dropdown_priority():
    pygame.display.set_mode((800, 600))
    chosen = []
    dd = Dropdown((10, 10, 300, 30), "Pick", [(1, "one"), (2, "two")], 1, chosen.append)
    under = Button((10, 50, 300, 40), "B", lambda: chosen.append("button"))
    g = WidgetGroup([dd, under])
    g.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=dd.box.center, button=1))
    assert dd.open
    lr = dd._list_rect()
    p = (lr.x + 10, lr.y + 2 + Dropdown.ROW_H + 5)
    g.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=p, button=1))
    g.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=p, button=1))
    assert chosen == [2] and not dd.open
    s = pygame.Surface((800, 600))
    g.update(0.1)
    g.draw(s)


def test_backdrop_scene_is_alive_and_survives_resizes():
    b = Backdrop()
    a = pygame.Surface((800, 500))
    for _ in range(300):                       # 30 s of menu time: fly-bys, flashes, a rocket
        b.update(0.1, (800, 500))
    kinds = {x["type"] for x in b._actors}
    assert "bird" in kinds and "car" not in kinds
    b.draw(a)
    first = pygame.image.tostring(a, "RGB")
    b.update(0.5, (800, 500))
    b.draw(a)
    assert pygame.image.tostring(a, "RGB") != first            # the picture moves
    big = pygame.Surface((1280, 720))
    for _ in range(5):                         # a resize rebuilds the layers cleanly
        b.update(0.1, (1280, 720))
        b.draw(big)
    for _ in range(5):
        b.update(0.1, (800, 500))
        b.draw(a)
    assert not any(x["type"] == "car" for x in b._actors)


def test_backdrop_events_happen_over_time():
    b = Backdrop()
    seen = set()
    for _ in range(900):
        b.update(0.1, (800, 500))
        seen |= {x["type"] for x in b._actors}
        if b._flashes:
            seen.add("flash")
    assert {"heli", "rocket", "flash"} <= seen
