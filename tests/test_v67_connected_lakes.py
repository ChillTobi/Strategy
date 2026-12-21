"""Section 67: on water "lakes" (generator 6) all water is one body for ships."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland.mapgen import BRIDGE, GENERATOR_VERSION, WATER, GameMap
from wasteland.pathfinding import PathFinder


def _wet_bodies(m):
    pf = PathFinder(m.width, m.height, lambda x, y: not m.ship_blocked(x, y))
    n = m.width
    return {pf.component(i % n, i // n) for i in range(n * n) if m.tiles[i] == WATER}


def _water(m):
    return sum(1 for t in m.tiles if t == WATER)


@pytest.mark.parametrize("seed,size,players", [
    (1, "medium", 2), (6, "small", 2), (4, "medium", 2), (1, "large", 3),
    (2, "large", 4), (8, "huge", 4)])
def test_lakes_water_is_one_body_and_nothing_dries(seed, size, players):
    m = GameMap.generate(seed, size, players, water="lakes", generator=GENERATOR_VERSION)
    assert GENERATOR_VERSION >= 6
    assert len(_wet_bodies(m)) == 1
    old = GameMap.generate(seed, size, players, water="lakes", generator=5)
    assert len(_wet_bodies(old)) > 1 or seed == 0       # (generator 5 kept them apart)
    assert old.tiles == m.tiles                         # fords: no terrain change
    assert all(b.high for b in m.bridges)


def test_fords_are_land_for_ground_units_and_water_for_ships():
    m = GameMap.generate(4, "medium", 2, water="lakes", generator=GENERATOR_VERSION)
    n = m.width
    fords = [(i % n, i // n) for i in range(n * n) if m.shallow[i]]
    assert fords
    for x, y in fords:
        assert m.ground_passable(x, y)
        assert not m.ship_blocked(x, y)
        assert not m.buildable(x, y)
        assert m.is_shallow(x, y)
        assert m._field_of[y * n + x] < 0 and m._landmark_of[y * n + x] < 0
    # every start stays dry and far from a ford
    for sx, sy in m.start_positions:
        assert all((x - sx - 1.5) ** 2 + (y - sy - 1.5) ** 2 > 4.0 ** 2 for x, y in fords)


def test_other_water_levels_and_old_generators_have_no_fords():
    for water in ("normal", "high", "islands"):
        m = GameMap.generate(3, "medium", 2, water=water, generator=GENERATOR_VERSION)
        assert not any(m.shallow)
    m = GameMap.generate(4, "medium", 2, water="lakes", generator=5)
    assert not any(m.shallow)


def test_a_ship_sails_through_a_ford_and_buildings_stay_off_it():
    from wasteland.world import World
    w = World(4, "medium", "coalition", fog_of_war=False, water="lakes")
    m = w.map
    n = m.width
    fords = [(i % n, i // n) for i in range(n * n) if m.shallow[i]]
    x, y = fords[len(fords) // 2]
    assert w.npf.terrain_passable(x, y) and w.pf.terrain_passable(x, y)
    # every water tile reaches every other for ships
    wet = [(i % n, i // n) for i in range(n * n) if m.tiles[i] == WATER]
    a, b = wet[0], wet[-1]
    assert w.npf.reachable(a[0], a[1], b[0], b[1])
    assert not w.can_place(0, "power_plant", x - 1, y - 1)
    # the save game regenerates the same fords
    from wasteland.world import World as W2
    w2 = W2.from_dict(w.to_dict())
    assert bytes(w2.map.shallow) == bytes(m.shallow)
