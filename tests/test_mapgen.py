"""Tests for wasteland.mapgen: determinism, API and generation guarantees."""
import math
import time
from collections import deque

import pytest

from wasteland import data
from wasteland.mapgen import (BUILDABLE_TILES, DIRT, MOUNTAIN, OIL, PASSABLE_TILES, ROAD,
                              ROCK, RUBBLE, RUIN, SAND, TILE_NAMES, WATER, GameMap,
                              OilField, Ruin)

SIZES = (64, 96, 128)
SEEDS = range(14)


@pytest.fixture(scope="module")
def maps():
    """A batch of maps over many seeds and all sizes (generated once)."""
    return [GameMap.generate(seed * 7919 + 3, size) for size in SIZES for seed in SEEDS]


def _flood(m, start):
    seen = bytearray(m.width * m.height)
    sx, sy = start
    seen[sy * m.width + sx] = 1
    q = deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            xx, yy = x + dx, y + dy
            if m.ground_passable(xx, yy) and not seen[yy * m.width + xx]:
                seen[yy * m.width + xx] = 1
                q.append((xx, yy))
    return seen


def test_tile_ids_and_names():
    assert (SAND, DIRT, ROCK, ROAD, RUBBLE, WATER, MOUNTAIN, RUIN, OIL) == tuple(range(9))
    assert set(TILE_NAMES) == set(range(10))
    assert OIL not in BUILDABLE_TILES and OIL in PASSABLE_TILES
    assert WATER not in PASSABLE_TILES and MOUNTAIN not in PASSABLE_TILES and RUIN not in PASSABLE_TILES


def test_deterministic():
    a = GameMap.generate(1234, 96)
    b = GameMap.generate(1234, 96)
    assert a.tiles == b.tiles
    assert a.heights == b.heights
    assert a.start_positions == b.start_positions
    assert [(f.cx, f.cy, f.tiles) for f in a.oil_fields] == [(f.cx, f.cy, f.tiles) for f in b.oil_fields]
    assert [(r.tx, r.ty, r.w, r.h, r.height, r.style) for r in a.ruins] == \
           [(r.tx, r.ty, r.w, r.h, r.height, r.style) for r in b.ruins]
    c = GameMap.generate(1235, 96)
    assert c.tiles != a.tiles


@pytest.mark.parametrize("size", SIZES)
def test_basic_shape(size):
    m = GameMap.generate(5, size)
    assert m.width == m.height == size
    assert len(m.tiles) == size * size and isinstance(m.tiles, bytearray)
    assert len(m.heights) == size * size
    assert m.seed == 5
    assert len(m.start_positions) == 2


def test_size_by_name():
    assert GameMap.generate(3, "small").width == 64
    assert GameMap.generate(3, "large").width == 128


def test_queries():
    m = GameMap.generate(42, 64)
    assert m.tile(-1, 0) == MOUNTAIN and m.tile(0, 64) == MOUNTAIN
    assert not m.in_bounds(-1, 3) and m.in_bounds(0, 0) and not m.in_bounds(64, 0)
    assert not m.ground_passable(-1, -1) and not m.buildable(64, 64)
    for y in range(m.height):
        for x in range(m.width):
            t = m.tile(x, y)
            assert m.ground_passable(x, y) == (t in PASSABLE_TILES)
            assert m.buildable(x, y) == (t in BUILDABLE_TILES)
            expect = {ROAD: 1.15, SAND: 0.9, RUBBLE: 0.75}.get(t, 1.0)
            assert m.speed_mult(x, y) == expect
            f = m.field_at(x, y)
            if t == OIL:
                assert f is not None and (x, y) in f.tiles
            else:
                assert f is None
    assert m.field_at(-5, 3) is None


def test_generation_speed():
    t = time.perf_counter()
    GameMap.generate(99, 128)
    assert time.perf_counter() - t < 1.5


def test_wasteland_features(maps):
    """Every map has desert, rock, dirt, lakes, mountains and a destroyed city."""
    for m in maps:
        counts = [0] * 9
        for t in m.tiles:
            counts[t] += 1
        n = len(m.tiles)
        assert counts[SAND] > n * 0.2, "mostly desert"
        for kind in (DIRT, ROCK, ROAD, RUBBLE, WATER, MOUNTAIN, RUIN, OIL):
            assert counts[kind] > 0, TILE_NAMES[kind]
        assert len(m.ruins) >= 5


def test_ruins_consistent(maps):
    for m in maps:
        owned = set()
        for r in m.ruins:
            assert isinstance(r, Ruin)
            assert r.w >= 1 and r.h >= 1 and r.height > 0
            for (x, y) in r.tiles():
                assert m.tile(x, y) == RUIN
                assert (x, y) not in owned
                owned.add((x, y))
        for y in range(m.height):
            for x in range(m.width):
                if m.tile(x, y) == RUIN:
                    assert (x, y) in owned
        assert m.ruin_at(m.ruins[0].tx, m.ruins[0].ty) is m.ruins[0]


def test_starts_in_opposite_corners(maps):
    for m in maps:
        n = m.width
        (ax, ay), (bx, by) = m.start_positions
        for (sx, sy) in m.start_positions:
            assert sx >= 6 and sy >= 6 and sx + 3 <= n - 6 and sy + 3 <= n - 6
        # different quadrants, diagonally opposite
        assert (ax < n / 2) != (bx < n / 2)
        assert (ay < n / 2) != (by < n / 2)
        assert math.hypot(ax - bx, ay - by) > n * 0.9


def test_start_areas_buildable(maps):
    for m in maps:
        for (sx, sy) in m.start_positions:
            for y in range(sy, sy + 3):
                for x in range(sx, sx + 3):
                    assert m.buildable(x, y)
            cx, cy = sx + 1, sy + 1
            area = [(x, y) for y in range(cy - 5, cy + 5) for x in range(cx - 5, cx + 5)]
            good = sum(1 for x, y in area if m.buildable(x, y))
            assert good >= 0.85 * len(area)


def _rig_spots(m, f):
    return [(x, y) for (x, y) in f.tiles
            if all(m.tile(x + dx, y + dy) == OIL and m.field_at(x + dx, y + dy) is f
                   for dx in (0, 1) for dy in (0, 1))]


def test_oil_fields(maps):
    for m in maps:
        np_ = len(m.start_positions)
        assert np_ * 2 + 2 <= len(m.oil_fields) <= np_ * 2 + 4
        seen = set()
        for i, f in enumerate(m.oil_fields):
            assert isinstance(f, OilField)
            assert f.id == i
            assert f.reserve == data.OIL_FIELD_RESERVE
            assert len(f.tiles) >= 4
            assert _rig_spots(m, f), "a 2x2 oil rig must fit on every field"
            assert f.rig_spots == _rig_spots(m, f)
            for t in f.tiles:
                assert m.tile(*t) == OIL and t not in seen
                seen.add(t)
            assert m.tile(f.cx, f.cy) in PASSABLE_TILES
        for (sx, sy) in m.start_positions:
            cx, cy = sx + 1.5, sy + 1.5
            near = [f for f in m.oil_fields
                    if 6 <= math.hypot(sum(x for x, _ in f.tiles) / len(f.tiles) + 0.5 - cx,
                                       sum(y for _, y in f.tiles) / len(f.tiles) + 0.5 - cy) <= 14]
            assert len(near) >= 2
            # the start's own 3x3 is never oil
            assert all(m.tile(x, y) != OIL for y in range(sy, sy + 3) for x in range(sx, sx + 3))


def test_ground_connectivity(maps):
    for m in maps:
        sx, sy = m.start_positions[0]
        seen = _flood(m, (sx + 1, sy + 1))
        w = m.width
        for (px, py) in m.start_positions:
            assert seen[(py + 1) * w + px + 1]
        for f in m.oil_fields:
            for (x, y) in f.tiles:
                assert seen[y * w + x], f"field {f.id} unreachable"


def test_heights_shape_mountains(maps):
    for m in maps[:10]:
        w = m.width
        mh = [m.heights[i] for i, t in enumerate(m.tiles) if t == MOUNTAIN]
        other = [m.heights[i] for i, t in enumerate(m.tiles) if t not in (MOUNTAIN, WATER)]
        assert min(mh) > max(other)            # massifs stand out of the ground
        assert all(h < 0 for i, h in enumerate(m.heights) if m.tiles[i] == WATER)
        assert m.height_at(-1, 0) == 0.0
        assert m.height_at(0, 0) == m.heights[0] and len(m.heights) == w * w


def test_save_roundtrip():
    m = GameMap.generate(77, 96)
    m.oil_fields[0].reserve = 123.5
    m.oil_fields[-1].reserve = 0
    d = m.to_dict()
    assert d["seed"] == 77 and d["size"] == 96 and len(d["reserves"]) == len(m.oil_fields)
    import json
    m2 = GameMap.from_dict(json.loads(json.dumps(d)))
    assert m2.tiles == m.tiles
    assert [f.reserve for f in m2.oil_fields] == [f.reserve for f in m.oil_fields]
    assert m2.oil_fields[-1].depleted and not m2.oil_fields[1].depleted


def test_no_land_spits_poking_into_lakes():
    """Passable non-oil tiles never have water on 3+ sides (they'd look flooded)."""
    from wasteland.mapgen import OIL, WATER
    for seed in (21, 7, 33):
        m = GameMap.generate(seed, 64)
        starts = {(sx + dx, sy + dy) for sx, sy in m.start_positions
                  for dx in range(-6, 9) for dy in range(-6, 9)}
        for ty in range(m.height):
            for tx in range(m.width):
                if not m.ground_passable(tx, ty) or m.tile(tx, ty) == OIL or (tx, ty) in starts:
                    continue
                wet = sum(m.tile(tx + dx, ty + dy) == WATER
                          for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                assert wet < 3, (seed, tx, ty)
