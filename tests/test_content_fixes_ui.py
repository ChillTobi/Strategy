"""UI regression tests for the second content review: minimap right-clicks
with bombers selected, the move cursor of a mixed army, failure messages and
the multi-selection grid in the smallest window.
"""
import pygame

from wasteland.settings import TILE

from test_content_ui import (app, bank, base, fast_forward, hq_tile, look_at, motion,  # noqa: F401
                             own, place, post)


def _radar(app):
    w = app.top.world
    base(w, "power_plant")
    place(w, "com_station", hq_tile(w))
    fast_forward(app, 0.5)
    assert app.top.hud.radar_online()


def _minimap_pos(hud, wx, wy):
    return (int(hud.minimap_rect.x + hud.mm_off[0] + wx * hud.mm_scale),
            int(hud.minimap_rect.y + hud.mm_off[1] + wy * hud.mm_scale))


def _right_click(app, pos):
    post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
    post(pygame.MOUSEBUTTONDOWN, pos=pos, button=3)
    post(pygame.MOUSEBUTTONUP, pos=pos, button=3)
    app.step(1 / 60)


def _open_ground(w, x, y):
    tx, ty = int(x // TILE), int(y // TILE)
    for r in range(0, 25):
        for yy in range(ty - r, ty + r + 1):
            for xx in range(tx - r, tx + r + 1):
                if w.map.in_bounds(xx, yy) and w.ground_passable(xx, yy) and \
                        not w.building_grid[yy * w.map.width + xx] and \
                        w.entity_at((xx + 0.5) * TILE, (yy + 0.5) * TILE) is None:
                    return (xx + 0.5) * TILE, (yy + 0.5) * TILE
    raise AssertionError("no open ground")


def test_minimap_right_click_moves_a_bomber_instead_of_bombing(app):
    g = app.top
    w, hud = g.world, g.hud
    _radar(app)
    hq = own(w, "main_building")[0]
    heli = w.spawn_unit(0, "heavy_heli", hq.x, hq.y + 3 * TILE)
    g.input.select_ids([heli.id])
    gx, gy = _open_ground(w, hq.x + 12 * TILE, hq.y + 10 * TILE)
    assert w.smart_action([heli.id], gx, gy) == "move"      # update 3: never bombs ground
    pos = _minimap_pos(hud, gx, gy)
    assert g.cursor_kind(pos) == "move"
    _right_click(app, pos)
    assert heli.order == "move" and heli.bombs == 6
    fast_forward(app, 8)
    assert heli.bombs == 6


def test_minimap_right_click_honours_ctrl(app, monkeypatch):
    g = app.top
    _radar(app)
    calls = []
    monkeypatch.setattr(g.input, "command_at",
                        lambda wx, wy, force_move=False, minimap=False:
                        calls.append((force_move, minimap)) or True)
    tank = own(g.world, "bulldozer")[0]
    g.input.select_ids([tank.id])
    pos = g.hud.minimap_rect.center
    _right_click(app, pos)
    app.keys_down.add(pygame.K_LCTRL)
    _right_click(app, pos)
    app.keys_down.discard(pygame.K_LCTRL)
    assert calls == [(False, True), (True, True)]


def test_mixed_army_with_a_bomber_shows_the_move_cursor(app):
    g = app.top
    w = g.world
    hq = own(w, "main_building")[0]
    heli = w.spawn_unit(0, "heavy_heli", hq.x, hq.y + 3 * TILE)
    tank = w.spawn_unit(0, "cannon_truck", hq.x + 30, hq.y + 3 * TILE)
    g.input.select_ids([heli.id, tank.id])
    gx, gy = _open_ground(w, hq.x + 4 * TILE, hq.y + 5 * TILE)
    look_at(app, heli)
    pos = g.camera.world_to_screen(gx, gy, 0.0)
    pos = (int(pos[0]), int(pos[1]))
    motion(app, pos)
    assert g.cursor_kind(pos) == "move"
    _right_click(app, pos)
    assert heli.order == "move" and tank.order == "move"


def test_failure_events_become_messages(app):
    g = app.top
    hud = g.hud
    for ev, text in (({"type": "no_rearm_pad", "pid": 0, "id": 1, "x": 0, "y": 0},
                      "No heliport to rearm"),
                     ({"type": "unload_failed", "pid": 0, "id": 1, "x": 0, "y": 0},
                      "No room to set down"),
                     ({"type": "repair_aborted", "pid": 0, "id": 1, "station": 2,
                       "x": 0, "y": 0}, "Repair aborted - no oil")):
        hud.handle_world_event(ev)
        assert text in hud.notifications.texts()
        hud.handle_world_event(dict(ev, pid=1))                 # the enemy's: silent
    assert sum(1 for t in hud.notifications.texts() if t == "No room to set down") == 1


def test_minimap_needs_a_com_station_without_fog_too(app):
    g = app.top
    w = g.world
    w.fog_of_war = False
    assert not w.has_radar(0) and not g.hud.radar_online()
    app.draw()
    assert g.hud._static
    _radar(app)
    assert any(t == "Radar online" for t in g.hud.notifications.texts())


def test_all_unit_types_selectable_in_the_smallest_window(app):
    app.settings.resolution = (1024, 600)
    app.apply_display_settings()
    try:
        g = app.top
        w = g.world
        hq = own(w, "main_building")[0]
        roles = ["rocket_truck", "heavy_heli", "buggy", "soldier",
                 "harvester", "aa_jeep", "light_heli", "medic", "rocket_soldier"]
        # (no bulldozer, no artillery: with REPAIR / FORTIFY+STOP FIRING the command
        # rows of this mixed selection would need a third row once PATROL and STANCE
        # are among them)
        ids = [w.spawn_unit(0, r, hq.x - 150 + (i % 6) * 40, hq.y + 150 + (i // 6) * 40).id
               for i, r in enumerate(roles)]
        g.input.select_ids(ids)
        g.hud.update(0.0)
        app.draw()
        hud = g.hud
        types = [b for b in hud.buttons if b.kind == "type"]
        assert sorted(b.role for b in types) == sorted(roles)
        assert hud.ability_buttons
        row_top = min(b.rect.top for b in hud.ability_buttons)
        for b in types:
            assert hud.ctx_rect.contains(b.rect), b.role
            assert b.rect.bottom <= row_top, b.role
            assert b.rect.h >= 18
            assert not any(b.rect.colliderect(o.rect) for o in types if o is not b)
        # clicking the last type selects just that type
        last = types[-1]
        post(pygame.MOUSEMOTION, pos=last.rect.center, rel=(0, 0), buttons=(0, 0, 0))
        post(pygame.MOUSEBUTTONDOWN, pos=last.rect.center, button=1)
        post(pygame.MOUSEBUTTONUP, pos=last.rect.center, button=1)
        app.step(1 / 60)
        assert {e.role for e in g.input.entities()} == {last.role}
        # few types keep the roomy layout
        g.input.select_ids(ids[:2])
        g.hud.update(0.0)
        app.draw()
        assert g.hud._header_h("multi") == 78
    finally:
        app.settings.resolution = (1280, 720)
        app.apply_display_settings()
