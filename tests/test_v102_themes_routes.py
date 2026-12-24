"""Section 102 (map generator 8): map themes and separate routes between the bases."""
import math

import pytest

from wasteland import mapgen
from wasteland.mapgen import (BUILDABLE_TILES, DIRT, MOUNTAIN, PASSABLE_TILES, ROAD, RUBBLE, RUIN,
                              SAND, WATER, GameMap)
from wasteland.mapthemes import count_ways, find_ways, neighbour_pairs
from wasteland.settings import MAP_THEMES

_cache = {}


def gen(seed, size, players, map_type="mixed", water="normal", generator=8):
    key = (seed, size, players, map_type, water, generator)
    if key not in _cache:
        _cache[key] = GameMap.generate(seed, size, players, map_type=map_type, water=water,
                                       generator=generator)
    return _cache[key]


def reached(m):
    """Tiles reached by ground from the first base."""
    n, t = m.width, m.tiles
    sx, sy = m.start_positions[0]
    todo = [(sy + 1) * n + sx + 1]
    seen = set(todo)
    for i in todo:
        x = i % n
        for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, i >= n), (i + n, i < n * n - n)):
            if ok and j not in seen and t[j] in PASSABLE_TILES:
                seen.add(j)
                todo.append(j)
    return seen


def share(m, kinds, r0, r1):
    """Share of the tiles ``kinds`` between ``r0`` and ``r1`` (of the map size) of the centre."""
    n = m.width
    c = n / 2.0
    got = [m.tiles[y * n + x] in kinds for y in range(n) for x in range(n)
           if r0 * n <= math.hypot(x + 0.5 - c, y + 0.5 - c) < r1 * n]
    return sum(got) / len(got)


CASES = [("small", 2, "canyon", "normal"), ("medium", 3, "canyon", "high"),
         ("large", 5, "canyon", "lakes"), ("medium", 4, "canyon", "islands"),
         ("small", 2, "crater", "lakes"), ("medium", 4, "crater", "normal"),
         ("large", 6, "crater", "high"), ("large", 2, "crater", "islands"),
         ("small", 2, "city", "high"), ("medium", 2, "city", "lakes"),
         ("large", 5, "city", "normal"), ("large", 4, "city", "islands"),
         ("small", 2, "riverbed", "islands"), ("medium", 3, "riverbed", "normal"),
         ("large", 4, "riverbed", "high"), ("large", 2, "riverbed", "lakes"),
         ("large", 6, "riverbed", "islands"), ("medium", 4, "mountain", "normal"),
         ("medium", 2, "mixed", "high"), ("large", 3, "open", "lakes")]


@pytest.mark.parametrize("size,players,map_type,water", CASES)
def test_everything_is_reached(size, players, map_type, water):
    m = gen(31, size, players, map_type, water)
    n = m.width
    assert m.map_type == map_type and len(m.start_positions) == players
    if water != "islands":
        seen = reached(m)
        for sx, sy in m.start_positions:
            assert (sy + 1) * n + sx + 1 in seen
        for f in m.oil_fields:
            if not f.offshore:
                assert all(y * n + x in seen for x, y in f.tiles)
    for sx, sy in m.start_positions:        # room to build at every base
        room = sum(m.tiles[y * n + x] in BUILDABLE_TILES
                   for y in range(max(0, sy - 19), min(n, sy + 22))
                   for x in range(max(0, sx - 19), min(n, sx + 22))
                   if math.hypot(x - sx - 1, y - sy - 1) <= 20)
        assert room > 350


@pytest.mark.parametrize("map_type,water", [("canyon", "normal"), ("riverbed", "high"),
                                            ("city", "islands"), ("crater", "normal")])
def test_same_arguments_same_map(map_type, water):
    a = gen(5, "medium", 2, map_type, water)
    b = GameMap.generate(5, "medium", 2, map_type=map_type, water=water, generator=8)
    assert bytes(a.tiles) == bytes(b.tiles) and bytes(a.levels) == bytes(b.levels)
    c = GameMap.from_dict(a.to_dict())
    assert bytes(a.tiles) == bytes(c.tiles)


@pytest.mark.parametrize("map_type", ("open", "mixed", "mountain") + MAP_THEMES)
def test_two_ways_between_neighbours(map_type):
    for seed, size, players in ((1, "small", 2), (2, "medium", 2), (3, "medium", 4),
                                (4, "large", 3)):
        m = gen(seed, size, players, map_type)
        assert min(count_ways(m, a, b) for a, b in neighbour_pairs(m)) >= 2, (seed, size)


@pytest.mark.parametrize("water", ("high", "lakes"))
def test_two_ways_across_water(water):
    good = [min(count_ways(m, a, b) for a, b in neighbour_pairs(m)) >= 2
            for m in (gen(seed, "medium", 2 + seed % 3, "mountain", water) for seed in range(6))]
    assert sum(good) >= 5


def test_mountain_map_had_one_way_and_has_more_now():
    old = new = 0
    for seed in range(8):
        for g in (7, 8):
            m = gen(seed, "small", 2, "mountain", generator=g)
            w = count_ways(m, 0, 1)
            old, new = (old + w, new) if g == 7 else (old, new + w)
    assert new > old + 5


def test_mountain_maps_keep_their_mountains():
    # (the fairness check picks other candidates than the first: a little under its 17 %)
    for size, players, lo in (("small", 2, 0.14), ("medium", 4, 0.14), ("large", 2, 0.17)):
        got = [gen(s, size, players, "mountain").tiles.count(MOUNTAIN) for s in range(4)]
        n = gen(0, size, players, "mountain").width
        assert sum(got) / len(got) / n / n > lo


def test_ways_are_apart():
    m = gen(2, "medium", 2, "open")
    n = m.width
    ways = find_ways(m, 0, 1)
    assert len(ways) >= 2
    for w in ways:
        assert all(m.tiles[i] in PASSABLE_TILES for i in w)
        for i, j in zip(w, w[1:]):
            assert abs(i % n - j % n) + abs(i // n - j // n) == 1
    ends = [(x + 1, y + 1) for x, y in m.start_positions]
    a = [(i % n, i // n) for i in ways[0]]
    for i in ways[1]:
        x, y = i % n, i // n
        if min(math.hypot(x - ex, y - ey) for ex, ey in ends) > 14:
            assert min(math.hypot(x - u, y - v) for u, v in a) > 4


def _generators(monkeypatch):
    seen = []
    real = mapgen.carve_routes

    def spy(g):
        real(g)
        seen.append(g)
    monkeypatch.setattr(mapgen, "carve_routes", spy)
    return seen


@pytest.mark.parametrize("players", (2, 4, 5))
def test_routes_are_turned_copies(monkeypatch, players):
    seen = _generators(monkeypatch)
    m = GameMap.generate(9, "large", players, map_type="mixed", generator=8, variant=0)
    g = seen[-1]
    c = m.width / 2.0
    k = 2 if players == 2 else players
    assert {w < 5.0 for _k, w, _c in g.routes} == {True, False}     # a pass and a flank
    for _kind, _width, copies in g.routes:
        assert len(copies) == k
        for j, pts in enumerate(copies):
            ca, sa = math.cos(math.tau * j / k), math.sin(math.tau * j / k)
            for (x0, y0), (x, y) in list(zip(copies[0], pts))[::9]:
                dx, dy = x0 - c, y0 - c
                assert math.hypot(c + dx * ca - dy * sa - x, c + dx * sa + dy * ca - y) < 0.01
            # open all the way (bar the big city and the water)
            for x, y in pts:
                assert m.tiles[int(y) * m.width + int(x)] != MOUNTAIN


def test_no_plateau_or_landmark_across_a_route(monkeypatch):
    seen = _generators(monkeypatch)
    for players in (2, 3):
        m = GameMap.generate(11, "large", players, map_type="mountain", generator=8, variant=0)
        mask = seen[-1].route_mask
        for lm in m.landmarks:
            if lm.kind != "nuclear":
                on = sum(mask[y * m.width + x] > 0 for y in range(lm.ty - 1, lm.ty + lm.h + 1)
                         for x in range(lm.tx - 1, lm.tx + lm.w + 1))
                assert on <= 0.3 * (lm.w + 2) * (lm.h + 2)
        assert not any(a > 1 and b for a, b in zip(mask, m.levels))


def test_canyon_shape():
    for seed in (1, 2):
        m = gen(seed, "large", 2, "canyon")
        assert 0.15 < m.tiles.count(MOUNTAIN) / len(m.tiles) < 0.40
        # massifs, not ridges: deep inside
        assert max(m._mountain_depth) >= 6


def test_crater_shape():
    for players in (2, 4):
        m = gen(3, "large", players, "crater")
        ring = share(m, (MOUNTAIN,), 0.26, 0.32)
        assert ring > 0.5                                       # a massive wall
        assert ring < 0.9                                       # ... with gaps
        assert share(m, (MOUNTAIN,), 0.0, 0.22) < 0.02          # open inside
        assert share(m, (SAND, DIRT), 0.06, 0.2) > 0.6
        # the wall stands in every direction but the gaps, and no gap is wide
        n = m.width
        wall = [any(m.tiles[int(n / 2 + math.sin(a) * r) * n + int(n / 2 + math.cos(a) * r)] == MOUNTAIN
                    for r in range(int(0.22 * n), int(0.37 * n)))
                for a in (math.tau * j / 120 for j in range(120))]
        assert sum(wall) > 78
        assert "0" * 14 not in "".join("01"[v] for v in wall * 2)


def test_crater_ring_stands_round_a_central_lake():
    m = gen(31, "large", 2, "crater", "lakes")
    n = m.width
    assert m.tiles.count(MOUNTAIN) > 0.05 * n * n
    assert share(m, (MOUNTAIN,), 0.24, 0.36) > 0.35


def test_big_city_shape():
    m = gen(3, "large", 2, "city")
    n = m.width
    town = (ROAD, RUBBLE, RUIN)
    assert share(m, town, 0.05, 0.17) > 0.7
    assert share(m, (RUIN,), 0.05, 0.17) > 0.15
    assert share(m, town, 0.33, 0.45) < 0.3
    # the middle avenues run right through (no block of ruins on them)
    for a in range(int(0.34 * n), int(0.66 * n)):
        if abs(a - n // 2) > 9:
            assert m.tiles[(n // 2) * n + a] != RUIN and m.tiles[a * n + n // 2] != RUIN


def test_riverbed_shape():
    """A brown bed between mountain banks across the straight line between the bases."""
    m = gen(3, "large", 2, "riverbed")
    n = m.width
    (x0, y0), (x1, y1) = ((x + 1.5, y + 1.5) for x, y in m.start_positions)
    ln = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / ln, (y1 - y0) / ln
    banked = 0
    lines = [s for s in range(-54, 55, 3) if abs(s) > 12]
    for s in lines:
        kinds = []
        for q in range(-22, 23):
            x, y = n / 2 - uy * s + ux * q, n / 2 + ux * s + uy * q
            if 0 <= x < n and 0 <= y < n:
                kinds.append(m.tiles[int(y) * n + int(x)])
        rock = [j for j, k in enumerate(kinds) if k == MOUNTAIN]
        banked += bool(rock) and any(b - a > 6 for a, b in zip(rock, rock[1:]))
    assert banked > 0.5 * len(lines)


def test_dry_bed_runs_from_edge_to_edge():
    """``GameMap.dry_bed``: one broad bed, open ground all along, of riverbed maps alone."""
    for size, players in (("medium", 2), ("large", 2), ("medium", 4)):
        m = gen(3, size, players, "riverbed")
        n, bed = m.width, m.dry_bed
        first = next(i for i in range(n * n) if bed[i])
        todo, seen = [first], {first}
        for i in todo:
            for j in (i - 1, i + 1, i - n, i + n):
                if 0 <= j < n * n and abs(j % n - i % n) < 2 and bed[j] and j not in seen:
                    seen.add(j)
                    todo.append(j)
        assert len(seen) == sum(bed) and 0.1 < len(seen) / n / n < 0.45
        edges = sum(any(e) for e in ((i < n for i in seen), (i >= n * n - n for i in seen),
                                     (i % n == 0 for i in seen), (i % n == n - 1 for i in seen)))
        assert edges >= 2
        assert sum(m.tiles[i] in PASSABLE_TILES for i in seen) > 0.85 * len(seen)
        # broad: a disc of 5 tiles and more fits all along (half of the bed lies deep inside)
        assert sum(all(q in seen for q in (i - 3, i + 3, i - 3 * n, i + 3 * n)) for i in seen) \
            > 0.5 * len(seen)
    assert gen(1, "small", 2, "crater").dry_bed is None


def test_themes_need_generator_8():
    a = GameMap.generate(4, "small", 2, map_type="crater", generator=7)
    b = GameMap.generate(4, "small", 2, map_type="mixed", generator=7)
    assert bytes(a.tiles) == bytes(b.tiles)


@pytest.mark.parametrize("water", ("high", "lakes", "islands"))
def test_the_water_network_is_never_filled(monkeypatch, water):
    real, seen = mapgen.apply_theme, {}

    def spy(g):
        seen["wet"] = [i for i, k in enumerate(g.keep_water) if k and g.t[i] == WATER]
        real(g)
    monkeypatch.setattr(mapgen, "apply_theme", spy)
    gens = _generators(monkeypatch)
    after = mapgen.carve_routes

    def check(g):
        after(g)
        assert seen["wet"] and all(g.t[i] == WATER for i in seen["wet"])
    monkeypatch.setattr(mapgen, "carve_routes", check)
    for map_type in MAP_THEMES + ("mixed",):
        GameMap.generate(8, "medium", 2, map_type=map_type, water=water, generator=8,
                         variant=0)
    assert len(gens) == 5
