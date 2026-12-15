"""Tests for wasteland.pathfinding (A* on the tile grid)."""
import math
import time

import pytest

from wasteland.mapgen import GameMap
from wasteland.pathfinding import PathFinder
from wasteland.settings import TILE


def grid_pf(rows):
    """PathFinder from ASCII rows: '#' blocked, anything else passable."""
    h = len(rows)
    w = len(rows[0])
    return PathFinder(w, h, lambda x, y: rows[y][x] != "#")


def centre(tx, ty):
    return tx * TILE + TILE / 2, ty * TILE + TILE / 2


def tiles_valid(pf, tiles):
    """Every step is 8-connected, passable and never cuts a corner."""
    for (ax, ay), (bx, by) in zip(tiles, tiles[1:]):
        dx, dy = bx - ax, by - ay
        assert max(abs(dx), abs(dy)) == 1
        assert pf.passable(bx, by)
        if dx and dy:
            assert pf.passable(ax + dx, ay) and pf.passable(ax, ay + dy), "corner cut"


def test_straight_line_open_field():
    pf = grid_pf(["." * 20] * 10)
    tiles = pf.find_tiles(1, 5, 18, 5)
    assert tiles[0] == (1, 5) and tiles[-1] == (18, 5)
    assert len(tiles) == 18
    pts = pf.find_path(*centre(1, 5), *centre(18, 5))
    # string pulling collapses an unobstructed path to the goal itself
    assert pts == [centre(18, 5)]


def test_routes_around_wall_without_corner_cutting():
    rows = [
        "..........",
        "..........",
        "....#.....",
        "....#.....",
        "....#.....",
        "....#.....",
        "..........",
    ]
    pf = grid_pf(rows)
    tiles = pf.find_tiles(2, 4, 7, 4)
    tiles_valid(pf, tiles)
    assert tiles[-1] == (7, 4)
    # diagonal squeeze between two blocked corners is not allowed
    rows2 = [
        "....",
        ".#..",
        "..#.",
        "....",
    ]
    pf2 = grid_pf(rows2)
    t2 = pf2.find_tiles(1, 2, 2, 1)
    tiles_valid(pf2, t2)
    assert len(t2) > 2


def test_path_is_optimal_length_in_simple_maze():
    rows = [
        ".....",
        "####.",
        ".....",
        ".####",
        ".....",
    ]
    pf = grid_pf(rows)
    tiles = pf.find_tiles(0, 0, 4, 4)
    tiles_valid(pf, tiles)
    assert tiles[-1] == (4, 4)
    assert (4, 1) in tiles and (0, 3) in tiles


def test_blocked_goal_goes_to_nearest_reachable_tile():
    rows = [
        "..........",
        "......###.",
        "......#.#.",
        "......###.",
        "..........",
    ]
    pf = grid_pf(rows)
    # goal (7, 2) is an enclosed pocket -> unreachable
    tiles = pf.find_tiles(0, 2, 7, 2)
    assert tiles, "should still move somewhere"
    end = tiles[-1]
    assert pf.passable(*end)
    assert math.hypot(end[0] - 7, end[1] - 2) <= 2.0
    # goal on a blocked tile
    tiles = pf.find_tiles(0, 0, 6, 2)
    assert pf.passable(*tiles[-1]) and abs(tiles[-1][0] - 6) + abs(tiles[-1][1] - 2) <= 2


def test_island_unreachable_is_cheap():
    rows = ["." * 40 for _ in range(40)]
    rows = [list(r) for r in rows]
    for i in range(40):
        rows[i][20] = "#"
    pf = grid_pf(["".join(r) for r in rows])
    assert not pf.reachable(5, 5, 30, 5)
    tiles = pf.find_tiles(5, 5, 30, 5)
    assert tiles[-1] == (19, 5)
    # no full-map flood: the goal was redirected before searching
    assert pf.last_expansions < 100


def test_set_blocked_updates_grid_and_components():
    pf = grid_pf(["." * 10] * 3)
    assert pf.reachable(0, 1, 9, 1)
    for y in range(3):
        pf.set_blocked(5, y, True)
    assert not pf.passable(5, 1)
    assert not pf.reachable(0, 1, 9, 1)
    for y in range(3):
        pf.set_blocked(5, y, False)
    assert pf.reachable(0, 1, 9, 1)
    # static terrain is never unblocked by removing a building
    pf2 = grid_pf(["#.."])
    pf2.set_blocked(0, 0, True)
    pf2.set_blocked(0, 0, False)
    assert not pf2.passable(0, 0)


def test_smoothing_keeps_clearance_and_reduces_waypoints():
    rows = [
        "..............",
        "..............",
        "......##......",
        "......##......",
        "......##......",
        "..............",
    ]
    pf = grid_pf(rows)
    pts = pf.find_path(*centre(1, 3), *centre(12, 3))
    assert 1 < len(pts) <= 4
    prev = centre(1, 3)
    for p in pts:
        assert pf.line_clear(prev[0], prev[1], p[0], p[1], 0.0)
        prev = p
    assert pts[-1] == centre(12, 3)


def test_start_inside_blocked_tile_escapes():
    rows = ["......", "..#...", "......"]
    pf = grid_pf(rows)
    pts = pf.find_path(*centre(2, 1), *centre(5, 1))
    assert pts and pts[-1] == centre(5, 1)


def test_large_map_worst_case_is_fast():
    m = GameMap.generate(5, 128)
    pf = PathFinder(m.width, m.height, m.ground_passable)
    pf.component(0, 0)       # warm the component cache (done once per grid change)
    (ax, ay), (bx, by) = m.start_positions
    cases = [(ax + 1, ay + 4, bx + 1, by + 4), (bx, by + 4, ax, ay + 4),
             (1, 1, 126, 126), (126, 1, 1, 126)]
    worst = 0.0
    for sx, sy, gx, gy in cases:
        t = time.perf_counter()
        pts = pf.find_path(*centre(sx, sy), *centre(gx, gy))
        worst = max(worst, time.perf_counter() - t)
        if pf.reachable(sx, sy, gx, gy) and pf.passable(gx, gy):
            assert pts and pts[-1] == centre(gx, gy)
    assert worst < 0.06, f"worst path took {worst * 1000:.1f} ms"
