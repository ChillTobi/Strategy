"""Tests for the sidebar (wasteland.hud): minimap, oil, energy, context buttons."""
import pygame
import pytest

from wasteland import data
from wasteland.app import App, GameScene
from wasteland.hud import BUTTON_KEYS, Notifications, format_clock
from wasteland.settings import MINIMAP_SIZE, SIDEBAR_W, TILE, UserSettings


def post(t, **kw):
    pygame.event.post(pygame.event.Event(t, **kw))


def click(app, pos, button=1):
    post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
    post(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)
    post(pygame.MOUSEBUTTONUP, pos=pos, button=button)
    app.step(1 / 60)


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


@pytest.fixture()
def game(bank, tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    app = App(["--quickstart", "raiders", "--seed", "21", "--map-size", "small", "--no-sound"],
              settings=UserSettings(), sprites=bank)
    app.force_mouse_focus = False
    for _ in range(300):
        if isinstance(app.top, GameScene):
            break
        app.step(1 / 30)
    g = app.top
    assert isinstance(g, GameScene)
    g.world.fog_of_war = False
    # the minimap needs radar (a powered com station) even without fog; the
    # radar rule itself is tested in test_content_ui / test_content_fixes_ui
    g.world.has_radar = lambda pid: True
    yield g
    pygame.event.clear()


def own(world, role, pid=0):
    return [e for e in world.entities.values() if e.owner == pid and e.role == role]


def test_layout_sections_stack_top_to_bottom(game):
    h = game.hud
    assert h.minimap_rect.size == (MINIMAP_SIZE, MINIMAP_SIZE)
    assert h.rect.w == SIDEBAR_W
    order = [h.minimap_rect, h.oil_rect, h.energy_rect, h.ctx_rect, h.menu_button.rect]
    for a, b in zip(order, order[1:]):
        assert a.bottom <= b.top
    assert h.menu_button.rect.bottom <= h.rect.bottom
    for r in order:
        assert h.rect.contains(r)


def test_oil_counter_animates(game):
    app = game.app
    p = game.world.players[0]
    app.step(1 / 60)
    assert game.hud.oil_shown == pytest.approx(p.oil)
    p.oil += 1000
    game.hud.update(0.05)
    assert p.oil - 1000 < game.hud.oil_shown < p.oil
    for _ in range(60):
        game.hud.update(0.05)
    assert game.hud.oil_shown == pytest.approx(p.oil)


def test_energy_bar_draws_low_power(game):
    p = game.world.players[0]
    surf = game.app.screen
    p.power_produced, p.power_consumed = 40, 120
    assert p.low_power
    game.hud._draw_energy(surf)        # must not fail; flashing red bar
    p.power_produced, p.power_consumed = 200, 50
    game.hud._draw_energy(surf)


def test_dozer_shows_construction_menu_with_reasons(game):
    dozer = own(game.world, "bulldozer")[0]
    game.input.select_ids([dozer.id])
    game.hud.update(0.0)
    roles = [b.role for b in game.hud.buttons]
    assert roles == list(data.construction_menu(game.world.players[0].faction))
    by = {b.role: b for b in game.hud.buttons}
    air = "heliport" if "heliport" in by else "airfield"
    assert by["power_plant"].enabled
    assert not by["vehicle_factory"].enabled and "Requires" in by["vehicle_factory"].reason
    assert not by[air].enabled
    assert [b.hotkey_name for b in game.hud.buttons][:3] == ["Z", "X", "C"]
    # hotkey enters placement mode
    post(pygame.KEYDOWN, key=BUTTON_KEYS[0], mod=0, unicode="z", scancode=0)
    game.app.step(1 / 60)
    assert game.input.placement_role == "power_plant"
    # tooltips render for hovered buttons
    game.hud.hover_button = by["vehicle_factory"]
    game.hud.draw_tooltip(game.app.screen)
    # disabled button: notification with the reason
    click(game.app, by[air].rect.center)
    assert any("Requires" in t for t in game.hud.notifications.texts())


def test_production_queue_and_cancel_refund(game):
    w = game.world
    mb = own(w, "main_building")[0]
    game.input.select_ids([mb.id])
    game.app.step(1 / 60)
    assert game.hud._mode == "produce"
    btn = next(b for b in game.hud.buttons if b.role == "bulldozer")
    oil0 = w.players[0].oil
    click(game.app, btn.rect.center)
    click(game.app, btn.rect.center)
    assert [q["role"] for q in mb.queue] == ["bulldozer", "bulldozer"]
    cost = data.unit_def("raiders", "bulldozer").cost
    assert w.players[0].oil == pytest.approx(oil0 - 2 * cost)
    game.app.step(1 / 30)
    game.hud.update(0.0)
    assert btn.count == 2 and btn.progress is not None and btn.progress > 0
    game.app.draw()
    # right click cancels the last queued item with a refund
    click(game.app, btn.rect.center, button=3)
    assert len(mb.queue) == 1
    assert w.players[0].oil == pytest.approx(oil0 - cost)


def test_minimap_moves_camera_and_commands(game):
    w = game.world
    h = game.hud
    cam = game.camera
    target = h.minimap_rect.center
    click(game.app, target)
    cx, cy = cam.center
    mw = w.map.width * TILE
    assert abs(cx - mw / 2) < mw * 0.15
    # drag
    a = (h.minimap_rect.x + 20, h.minimap_rect.y + 20)
    post(pygame.MOUSEBUTTONDOWN, pos=a, button=1)
    post(pygame.MOUSEMOTION, pos=(a[0] + 60, a[1] + 60), rel=(60, 60), buttons=(1, 0, 0))
    post(pygame.MOUSEBUTTONUP, pos=(a[0] + 60, a[1] + 60), button=1)
    game.app.step(1 / 60)
    assert cam.center[0] > cx - mw * 0.5 and not h._minimap_drag
    # right-click: command the selection
    dozer = own(w, "bulldozer")[0]
    game.input.select_ids([dozer.id])
    # (a plain spot: generator 4 maps have the nuclear plant at the centre,
    # where a bulldozer's right-click takes uranium - section 46)
    pos = next(p for p in ((h.minimap_rect.centerx + dx, h.minimap_rect.centery + dy)
                           for dx, dy in ((0, 0), (-8, 0), (8, 0), (0, -8), (0, 8),
                                          (-12, -12), (12, 12)))
               if w.smart_action([dozer.id], *h._minimap_world(p)) == "move")
    click(game.app, pos, button=3)
    assert dozer.order == "move"


def test_multi_selection_type_buttons(game):
    w = game.world
    mb = own(w, "main_building")[0]
    a = w.spawn_unit(0, "soldier", mb.x, mb.y + 80)
    b = w.spawn_unit(0, "soldier", mb.x + 20, mb.y + 80)
    c = w.spawn_unit(0, "buggy", mb.x + 40, mb.y + 90)
    game.input.select_ids([a.id, b.id, c.id])
    game.hud.update(0.0)
    assert game.hud._mode == "multi"
    by = {x.role: x for x in game.hud.buttons}
    assert by["soldier"].count == 2 and by["buggy"].count == 1
    click(game.app, by["buggy"].rect.center)
    assert game.input.selection == {c.id}


def test_world_events_become_messages_and_pings(game):
    h = game.hud
    mb = own(game.world, "main_building")[0]
    h.handle_world_event({"type": "under_attack", "pid": 0, "id": mb.id, "x": mb.x, "y": mb.y})
    h.handle_world_event({"type": "building_complete", "pid": 0, "id": 1, "role": "barracks"})
    h.handle_world_event({"type": "unit_ready", "pid": 0, "id": 1, "role": "medic"})
    h.handle_world_event({"type": "low_power", "pid": 0})
    h.handle_world_event({"type": "unit_ready", "pid": 1, "id": 1, "role": "medic"})
    texts = h.notifications.texts()
    assert "Base under attack!" in texts
    assert any(t.startswith("Construction complete") for t in texts)
    assert any("Patcher" in t for t in texts)
    assert len(h.pings) == 1
    game.app.draw()


def test_notifications_merge_and_expire():
    n = Notifications()
    n.push("A")
    n.push("A")
    assert len(n.items) == 1 and n.items[0][3] == 2
    for i in range(10):
        n.push(f"m{i}")
    assert len(n.items) <= 6
    n.update(10.0)
    assert n.items == []


def test_menu_button_opens_pause(game):
    click(game.app, game.hud.menu_button.rect.center)
    from wasteland.menus import PauseScene
    assert isinstance(game.app.top, PauseScene)


def test_format_clock():
    assert format_clock(59) == "00:59"
    assert format_clock(3600 + 61) == "1:01:01"
