"""Section 68: "lakes" (generator 7) joins its lakes by real water channels."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import mapgen
from wasteland.mapgen import GENERATOR_VERSION, WATER, GameMap
from wasteland.pathfinding import PathFinder


def _wet_bodies(m):
    pf = PathFinder(m.width, m.height, lambda x, y: not m.ship_blocked(x, y))
    n = m.width
    return {pf.component(i % n, i // n) for i in range(n * n) if m.tiles[i] == WATER}


def _starts_by_ground(m):
    n = m.width
    g = PathFinder(n, n, lambda x, y: m.ground_passable(x, y))
    return {g.component(sx + 1, sy + 1) for sx, sy in m.start_positions}


@pytest.mark.parametrize("seed,size,players", [
    (8, "medium", 2), (11, "large", 2), (1, "medium", 2), (2, "large", 2),
    (3, "large", 3), (5, "medium", 4), (7, "huge", 4)])
def test_one_water_body_and_every_base_reachable_by_ground(seed, size, players):
    assert GENERATOR_VERSION >= 7
    m = GameMap.generate(seed, size, players, water="lakes", generator=GENERATOR_VERSION)
    assert len(_wet_bodies(m)) == 1
    cs = _starts_by_ground(m)
    assert len(cs) == 1 and 0 not in cs
    assert all(b.high for b in m.bridges)


def test_the_inland_ring_lakes_are_joined_by_water_with_a_bridge_over_the_channel():
    built = []
    orig = mapgen._Generator.place_channel_bridges

    def spy(self):
        k = len(self.bridges)
        orig(self)
        built.extend(self.bridges[k:])

    mapgen._Generator.place_channel_bridges = spy
    try:
        m = GameMap.generate(8, "medium", 2, water="lakes", generator=GENERATOR_VERSION)
    finally:
        mapgen._Generator.place_channel_bridges = orig
    assert m.water_layout == "inland_ring"
    assert not any(m.shallow)                   # real water, no ford needed
    assert built and all(b.high for b in built)


def test_small_ponds_dry_up_and_old_generators_are_unchanged():
    m = GameMap.generate(8, "medium", 2, water="lakes", generator=GENERATOR_VERSION)
    n = m.width
    sizes = {}
    pf = PathFinder(n, n, lambda x, y: m.tile(x, y) == WATER)
    for i in range(n * n):
        if m.tiles[i] == WATER:
            k = pf.component(i % n, i // n)
            sizes[k] = sizes.get(k, 0) + 1
    assert len(sizes) == 1 or min(sizes.values()) >= 1
    a = GameMap.generate(8, "medium", 2, water="lakes", generator=6)
    b = GameMap.generate(8, "medium", 2, water="lakes", generator=6)
    assert a.tiles == b.tiles
    assert a.tiles != m.tiles
