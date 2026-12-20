"""Section 48: rivers on "lakes" maps (map generator 4).

"With lakes there shall be still rivers" / "Rivers on lakes should also have
bridges that can be destroyed": the great lakes stay deep (no bridge, no
ford, too wide to shoot across), and narrow rivers like High water's run
between the lakes, from a lake to the map edge or across the land, crossed
by ordinary "river" bridges built in symmetry groups.  A river never
completes a land cut between two starts (a dry gap, a ford of dry ground, is
cut into it), so every start is still joined to every other by land with
every bridge down.
"""
import functools
import math
import time

import pytest

from wasteland.mapgen import (BRIDGE, LAKE_BRIDGE_DEEP_KEEP, WATER,
                              WATER_LAYOUTS, GameMap)
from wasteland.preview import water_caption
from wasteland.settings import WATER_SUMMARY
from test_v24_mapgen import _components
from test_v30_water_map import _without_bridges
from test_v35_water_layouts_map import _check_lakes


@functools.lru_cache(maxsize=None)
def _gen(seed, size, np_=2, map_type="mixed", water="lakes", generator=4):
    # (generator 4 pinned: generator 5 drops river bridges next to a dry ford)
    return GameMap.generate(seed, size, np_, map_type=map_type, water=water,
                            generator=generator)


#: (seed, size, players, map type, layout) - every layout, 1 to 6 players
CASES = [(2021, "small", 2, "mixed", "great"), (2049, "medium", 2, "open", "seas"),
         (2057, "medium", 2, "mountain", "inland_ring"), (2063, "medium", 3, "mixed", "great"),
         (2085, "medium", 4, "mixed", "seas"), (2147, "large", 5, "mixed", "seas"),
         (5, "large", 5, "open", "seas"), (6, "small", 2, "mountain", "seas"),
         (1, "medium", 3, "open", "seas")]


def _river_water(m):
    """Indices of the river tiles: water (or a standing deck) that is not
    deep, 4-connected to a river bridge deck (not a lone noise pond)."""
    n = m.width
    seen = set()
    stack = [y * n + x for b in m.bridges if b.kind == "river" for x, y in b.tiles]
    seen.update(stack)
    while stack:
        i = stack.pop()
        x, y = i % n, i // n
        for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
            if ok and j not in seen and m.tiles[j] in (WATER, BRIDGE) and not m.deep[j]:
                seen.add(j)
                stack.append(j)
    return sorted(seen)


def _joined_without_bridges(m):
    n = m.width
    comp_of = {}
    for ci, comp in enumerate(_components(_without_bridges(m))):
        for i in comp:
            comp_of[i] = ci
    return len({comp_of.get((sy + 1) * n + sx + 1, -1) for sx, sy in m.start_positions}) == 1 \
        and -1 not in {comp_of.get((sy + 1) * n + sx + 1, -1) for sx, sy in m.start_positions}


@pytest.mark.parametrize("seed,size,np_,mt,layout", CASES)
def test_lakes_maps_have_bridged_rivers(seed, size, np_, mt, layout):
    m = _gen(seed, size, np_, mt)
    assert m.water_layout == layout
    _check_lakes(m)             # section 47 still holds (deep water, land, plant, ...)
    river = [b for b in m.bridges if b.kind == "river"]
    assert river, "a Lakes map has river bridges"
    assert len(_river_water(m)) >= 40
    n = m.width
    for b in river:
        # an ordinary destroyable deck over river water, never at the deep water
        for x, y in b.tiles:
            assert not any(m.deep[yy * n + xx]
                           for yy in range(max(0, y - 1), min(n, y + 2))
                           for xx in range(max(0, x - 1), min(n, x + 2))
                           if abs(xx - x) + abs(yy - y) <= 1), (b, x, y)
        assert b.group >= 0
    assert _joined_without_bridges(m)


@pytest.mark.parametrize("seed,size,np_,mt,layout", CASES[:6])
def test_river_bridges_come_in_symmetry_groups(seed, size, np_, mt, layout):
    m = _gen(seed, size, np_, mt)
    groups = {}
    for b in m.bridges:
        if b.kind == "river":
            groups.setdefault(b.group, []).append(b)
    k = 2 if np_ in (1, 2) else np_
    for g, bs in groups.items():
        assert len(bs) % k == 0, (g, len(bs))
        assert len({b.high for b in bs}) == 1          # fair: one height per group
        assert len({b.width for b in bs}) == 1


def test_destroying_every_bridge_keeps_the_starts_joined():
    for case in CASES:
        m = GameMap.generate(case[0], case[1], case[2], map_type=case[3], water="lakes",
                             generator=4)
        for b in m.bridges:
            m.set_bridge_intact(b.id, False)
        n = m.width
        comps = _components(m)
        comp_of = {i: ci for ci, comp in enumerate(comps) for i in comp}
        assert len({comp_of.get((sy + 1) * n + sx + 1) for sx, sy in m.start_positions}) == 1
        for b in m.bridges:                          # rebuilt: the deck is back
            m.set_bridge_intact(b.id, True)
            assert m.bridge_intact(b.id)


def test_rivers_are_narrow_and_join_the_lakes():
    """A river is High water's width (a bridge spans it), and the rivers of
    "great" / "inland_ring" start in the lake."""
    for case in CASES[:5]:
        m = _gen(*case[:4])
        n = m.width
        riv = set(_river_water(m))
        # away from the lake shores (where a river mouth widens the lake a
        # little) and the map edge a river tile lies within 2 tiles of land
        rivers = [i for i in riv if 2 <= i % n < n - 2 and 2 <= i // n < n - 2 and not any(
            m.deep[yy * n + xx] for yy in range(max(0, i // n - 3), min(n, i // n + 4))
            for xx in range(max(0, i % n - 3), min(n, i % n + 4)))]
        assert len(rivers) >= 30, case
        near_land = sum(1 for i in rivers if any(
            m.tiles[yy * n + xx] not in (WATER, BRIDGE)
            for yy in range(max(0, i // n - 2), min(n, i // n + 3))
            for xx in range(max(0, i % n - 2), min(n, i % n + 3))))
        assert near_land == len(rivers), case
        if m.water_layout in ("great", "inland_ring"):
            assert any(m.deep[j] for i in riv for j in (i - 1, i + 1, i - n, i + n)
                       if 0 <= j < n * n), case


def test_river_crossings_keep_off_the_deep_water():
    m = _gen(2063, "medium", 3, "mixed")
    n, r = m.width, LAKE_BRIDGE_DEEP_KEEP
    for b in m.bridges:
        if b.kind != "river":
            continue
        bx, by, bw, bh = b.rect_tiles()
        tx, ty = bx + bw // 2, by + bh // 2
        assert not any(m.deep[yy * n + xx] for yy in range(ty - r + 1, ty + r)
                       for xx in range(tx - r + 1, tx + r)), b


def test_lakes_rivers_are_deterministic_and_survive_the_map_dict():
    m = _gen(2085, "medium", 4, "mixed")
    r = GameMap.from_dict(m.to_dict())
    assert r.tiles == m.tiles and r.deep == m.deep
    assert [(b.tiles, b.kind, b.high, b.group) for b in r.bridges] == \
        [(b.tiles, b.kind, b.high, b.group) for b in m.bridges]


def test_older_generators_never_get_lake_rivers():
    for gen in (1, 2, 3):
        m = GameMap.generate(2021, "small", 2, water="lakes", generator=gen)
        assert m.water == "normal" and m.water_layout == ""
        assert not any(b.kind == "river" for b in m.bridges)


def test_lakes_texts_name_the_rivers():
    assert WATER_SUMMARY["lakes"] == "great lakes and rivers"
    for lay in WATER_LAYOUTS["lakes"]:
        txt = water_caption("lakes", lay)
        assert "rivers" in txt and "no bridges" not in txt, txt
    assert water_caption("lakes", "great") == "Lakes: one great lake and rivers"
    assert water_caption("lakes", "seas") == "Lakes: inland seas and rivers"
    assert water_caption("lakes", "inland_ring") == "Lakes: ring of lakes and rivers"


@pytest.mark.parametrize("args", [(2337, 6, "mixed"), (2341, 2, "mountain")])
def test_giant_lakes_generation_time(args):
    t = time.perf_counter()
    m = GameMap.generate(args[0], "giant", args[1], map_type=args[2], water="lakes",
                         generator=4)
    assert time.perf_counter() - t < 2.0, args
    assert any(b.kind == "river" for b in m.bridges)
    assert math.isfinite(sum(m.heights))
