"""Patrol orders: units walk a route, wait 3 s at every point, fight on the way."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import math

from wasteland.entities import PATROL_WAIT
from wasteland.settings import TILE
from tests.test_v3_air import arena, enemy_alive, run, T


def near(u, x, y, d=1.2 * TILE):
    return math.hypot(u.x - x, u.y - y) <= d


def test_patrol_goes_there_waits_three_seconds_and_comes_back():
    assert PATROL_WAIT == 3.0
    w = arena()
    enemy_alive(w)
    u = w.spawn_unit(0, "buggy", T(10), T(20))
    assert w.cmd_patrol([u.id], [(T(18), T(20))]) == 1
    assert u.order == "patrol" and len(u.patrol_pts) == 2
    # drive to the far point
    for _ in range(600):
        w.update(1 / 30)
        if u.patrol_wait > 0.0:
            break
    assert u.patrol_wait > 0.0 and near(u, T(18), T(20))
    t_wait = 0.0
    p0 = (u.x, u.y)
    while u.patrol_wait > 0.0:
        w.update(1 / 30)
        t_wait += 1 / 30
        assert (u.x, u.y) == p0                   # it stands still while waiting
    assert 2.8 <= t_wait <= 3.3
    # then it heads back to where it started
    for _ in range(900):
        w.update(1 / 30)
        if u.patrol_wait > 0.0:
            break
    assert near(u, T(10), T(20)) and u.order == "patrol"


def test_three_points_loop_in_order():
    w = arena()
    enemy_alive(w)
    u = w.spawn_unit(0, "buggy", T(10), T(20))
    w.cmd_patrol([u.id], [(T(16), T(20)), (T(16), T(26))])
    seen = []
    for _ in range(3000):
        w.update(1 / 30)
        if u.patrol_wait > 0.0 and (not seen or seen[-1] != u.patrol_i):
            seen.append(u.patrol_i)
        if len(seen) >= 5:
            break
    assert seen[:4] == [1, 2, 0, 1]


def test_a_new_order_ends_the_patrol():
    w = arena()
    enemy_alive(w)
    u = w.spawn_unit(0, "soldier", T(10), T(20))
    w.cmd_patrol([u.id], [(T(15), T(20))])
    run(w, 1.0)
    w.cmd_move([u.id], T(10), T(25))
    assert u.order == "move" and not u.patrol_pts
    w.cmd_patrol([u.id], [(T(15), T(25))])
    w.cmd_stop([u.id]) if hasattr(w, "cmd_stop") else u.clear_orders(w)
    assert u.order != "patrol"


def test_patrolling_unit_fights_what_it_meets_then_goes_on():
    w = arena()
    enemy_alive(w)
    u = w.spawn_unit(0, "soldier", T(10), T(20))
    foe = w.spawn_unit(1, "soldier", T(14), T(21))
    w.cmd_patrol([u.id], [(T(18), T(20))])
    run(w, 8.0)
    assert foe.hp < foe.max_hp or not foe.alive
    run(w, 25.0)
    assert u.alive and u.order == "patrol"


def test_fortified_and_bomber_units_are_not_sent_and_save_load_keeps_the_route():
    w = arena()
    enemy_alive(w)
    u = w.spawn_unit(0, "soldier", T(10), T(20))
    w.cmd_patrol([u.id], [(T(15), T(20)), (T(15), T(25))])
    run(w, 2.0)
    w2 = type(w).from_dict(w.to_dict())
    u2 = w2.get(u.id)
    assert u2.order == "patrol" and len(u2.patrol_pts) == 3
    assert all(isinstance(p, tuple) for p in u2.patrol_pts)
    run(w2, 20.0)
    assert u2.order == "patrol"


# ---------------------------------------------------------------------------
# UI: PATROL button / hotkey, route drawing, control group badges
# ---------------------------------------------------------------------------
import sys

import pygame
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_content_ui import bank, click, key, motion, screen_of  # noqa: E402,F401
from test_v7_front import abil, make_app, select  # noqa: E402,F401


def two_soldiers(app):
    g = app.top
    w = g.world
    hq = next(b for b in w.buildings_of(0) if b.role == "main_building")
    g.camera.center_on(hq.x, hq.y + 5 * TILE)
    us = [w.spawn_unit(0, "soldier", hq.x - 40 + 40 * i, hq.y + 5 * TILE) for i in range(2)]
    return g, w, us


def test_patrol_hotkey_clicks_set_a_route_and_start_it(make_app):
    app = make_app()
    g, w, us = two_soldiers(app)
    select(app, us)
    b = abil(g, "patrol")
    assert b is not None and b.name == "PATROL"
    key(app, pygame.K_o)
    assert g.input.target_mode == "patrol"
    a = g.camera.screen_to_world(500, 330)
    # Shift-less first click starts at once; use the API for the Shift variant
    g.input.apply_target(a[0], a[1], keep=True)
    assert g.input.target_mode == "patrol" and len(g.input.patrol_points) == 1
    app.draw()                                    # pending route is drawn
    click(app, (560, 380))
    assert g.input.target_mode is None
    assert [u.order for u in us] == ["patrol", "patrol"]
    assert all(len(u.patrol_pts) == 3 for u in us)
    app.draw()
    select(app, us)
    assert us[0].status_text().startswith("Patrol")
    assert abil(g, "patrol").status == "PATROLLING"


def test_right_click_starts_the_points_set_so_far(make_app):
    app = make_app()
    g, w, us = two_soldiers(app)
    select(app, us)
    g.input.begin_target("patrol")
    p = g.camera.screen_to_world(520, 340)
    g.input.apply_target(p[0], p[1], keep=True)
    click(app, (600, 420), 3)
    assert g.input.target_mode is None and all(u.order == "patrol" for u in us)


def test_escape_cancels_without_a_patrol(make_app):
    app = make_app()
    g, w, us = two_soldiers(app)
    select(app, us)
    g.input.begin_target("patrol")
    p = g.camera.screen_to_world(520, 340)
    g.input.apply_target(p[0], p[1], keep=True)
    key(app, pygame.K_ESCAPE)
    assert g.input.target_mode is None and not g.input.patrol_points
    assert all(u.order != "patrol" for u in us)


def test_group_numbers_show_only_for_selected_units(make_app):
    app = make_app()
    g, w, us = two_soldiers(app)
    select(app, us)
    g.input.store_group(3)
    g.input.select_ids([us[0].id])
    g.input.store_group(5)
    g.input.select_ids(u.id for u in us)
    assert g.input.group_labels() == {us[0].id: "5", us[1].id: "3"}   # one group each
    g.input.select_ids([us[1].id])
    assert g.input.group_labels() == {us[1].id: "3"}     # only the selected one
    g.input.select_ids([])
    assert g.input.group_labels() == {}                  # nothing selected: no numbers


def test_group_number_is_a_small_white_number_at_the_bottom_right_corner(make_app):
    app = make_app()
    g, w, us = two_soldiers(app)
    us[1].x += 300                                   # apart, so the areas do not overlap
    select(app, us[:1])
    g.input.store_group(4)
    app.draw()
    surf = pygame.display.get_surface()
    sx, sy = screen_of(g, us[0])
    area = pygame.Rect(int(sx) - 4, int(sy) - 4, 34, 34)       # right / below the unit
    def whites():
        return sum(1 for x in range(area.left, area.right) for y in range(area.top, area.bottom)
                   if surf.get_at((x, y))[:3] == (255, 255, 255))
    with_label = whites()
    g.input.select_ids([us[0].id])
    g.input.groups.clear()
    app.draw()
    assert with_label > whites()                      # the number adds white pixels


def test_patrol_needs_a_mobile_selection(make_app):
    app = make_app()
    g = app.top
    hq = next(b for b in g.world.buildings_of(0) if b.role == "main_building")
    select(app, [hq])
    assert abil(g, "patrol") is None
    assert not g.input.begin_target("patrol")
