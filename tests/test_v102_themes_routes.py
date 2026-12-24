"""Section 102 (map generator 8): map themes and separate routes between the bases."""
import math
import random

import pytest

from wasteland import mapfair, mapgen, mapthemes
from wasteland.mapfair import count_routes
from wasteland.mapgen import (BRIDGE, BUILDABLE_TILES, DIRT, MOUNTAIN, OIL, PASSABLE_TILES, ROAD,
                              RUBBLE, RUIN, SAND, WATER, GameMap, OilField, garrison_ruins)
from wasteland.settings import MAP_THEMES

_cache = {}


def gen(seed, size, players, map_type="mixed", water="normal", generator=8):
    key = (seed, size, players, map_type, water, generator)
    if key not in _cache:
        _cache[key] = GameMap.generate(seed, size, players, map_type=map_type, water=water,
                                       generator=generator)
    return _cache[key]


def neighbour_pairs(m):
    """The pairs of bases next to each other round the map centre."""
    c = m.width / 2.0
    sp = m.start_positions
    k = len(sp)
    if k < 2:
        return []
    order = sorted(range(k), key=lambda p: math.atan2(sp[p][1] + 1.5 - c, sp[p][0] + 1.5 - c))
    return [(order[i], order[(i + 1) % k]) for i in range(k if k > 2 else 1)]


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
        assert min(count_routes(m, a, b) for a, b in neighbour_pairs(m)) >= 2, (seed, size)


@pytest.mark.parametrize("water", ("high", "lakes"))
def test_two_ways_across_water(water):
    good = [min(count_routes(m, a, b) for a, b in neighbour_pairs(m)) >= 2
            for m in (gen(seed, "medium", 2 + seed % 3, "mountain", water) for seed in range(6))]
    assert sum(good) >= 5


def test_mountain_map_had_one_way_and_has_more_now():
    old = new = 0
    for seed in range(8):
        for g in (7, 8):
            m = gen(seed, "small", 2, "mountain", generator=g)
            w = count_routes(m, 0, 1)
            old, new = (old + w, new) if g == 7 else (old, new + w)
    assert new > old + 5


def test_mountain_maps_keep_their_mountains():
    for size, players, lo in (("small", 2, 0.14), ("large", 2, 0.17)):
        got = [gen(s, size, players, "mountain").tiles.count(MOUNTAIN) for s in range(4)]
        n = gen(0, size, players, "mountain").width
        assert sum(got) / len(got) / n / n > lo
    # four players: single maps differ a lot (0.13 to 0.26), so the mean of 16 seeds; of the
    # first candidates, which takes a sixth of the time (the fairness check does not prefer
    # flat maps: 0.193 of the kept ones, 0.195 of the first ones over the seeds 8 to 23)
    got = [GameMap.generate(s, "medium", 4, map_type="mountain", generator=8,
                            variant=0).tiles.count(MOUNTAIN) for s in range(16)]
    assert sum(got) / len(got) / 96 / 96 > 0.17


def test_routes_are_apart():
    m = gen(2, "medium", 2, "open")
    g = mapfair.Grid(m)
    a, b = (g.at(x + 1, y + 1) for x, y in m.start_positions)
    paths = []
    for _ in range(2):
        path = g.path(g.ways(a), b)
        assert {path[0], path[-1]} == {a, b}
        paths.append([(i % g.w - 1, i // g.w - 1) for i in path])
        assert all(m.tile(x, y) in PASSABLE_TILES for x, y in paths[-1])
        g.block(path, (a, b))
    ends = (paths[0][0], paths[0][-1])
    for x, y in paths[1]:
        if min(math.hypot(x - ex, y - ey) for ex, ey in ends) > mapfair.ROUTE_BASE_KEEP:
            assert min(math.hypot(x - u, y - v) for u, v in paths[0]) >= mapfair.ROUTE_KEEP


def _generators(monkeypatch):
    """The generators of all candidate maps built from now on (:func:`_of`: the one of ``m``)."""
    seen = []
    real = mapgen.carve_routes

    def spy(g):
        real(g)
        seen.append(g)
    monkeypatch.setattr(mapgen, "carve_routes", spy)
    return seen


def _of(seen, m):
    return next(g for g in seen if g.m is m)        # (not the last one: the fairest is kept)


@pytest.mark.parametrize("players", (2, 4, 5))
def test_routes_are_turned_copies(monkeypatch, players):
    seen = _generators(monkeypatch)
    m = GameMap.generate(9, "large", players, map_type="mixed", generator=8)
    g = _of(seen, m)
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
        m = GameMap.generate(11, "large", players, map_type="mountain", generator=8)
        mask = _of(seen, m).route_mask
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
        ring = share(m, (MOUNTAIN,), 0.21, 0.29)
        assert ring > 0.35                                      # the wall
        assert ring < 0.85                                      # ... with gaps
        assert share(m, (MOUNTAIN,), 0.0, 0.18) < 0.02          # open inside
        assert share(m, (SAND, DIRT), 0.06, 0.18) > 0.6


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
        GameMap.generate(8, "medium", 2, map_type=map_type, water=water, generator=8)
    # (several candidates per map: every one of them was checked)
    assert len(gens) >= 5 and {g.map_type for g in gens} == set(MAP_THEMES) | {"mixed"}


def test_a_river_crossing_every_base_has_is_bridged_for_all_or_none(monkeypatch):
    """The routes are turned copies and so are the rivers: where every copy of a route crosses
    the river at the same point, the crossings are one group (carve_routes), also when one of
    them meets a lake before that."""
    real, runs = mapthemes._carve_route, []

    def spy(g, rng, copies, width):
        n, found = g.n, []
        for pts in copies:                      # the river crossings of each copy: (first, middle)
            wet = [0 <= x < n and 0 <= y < n and g.t[int(y) * n + int(x)] == WATER for x, y in pts]
            out, s = [], 0
            while s < len(pts):
                if not wet[s]:
                    s += 1
                    continue
                e = s
                while e + 1 < len(pts) and wet[e + 1]:
                    e += 1
                x, y = pts[s]
                if g.keep_water[int(y) * n + int(x)]:
                    out.append((s, pts[(s + e) // 2]))
                s = e + 1
            found.append(out)
        real(g, rng, copies, width)
        for s, _p in found[0]:
            near = [min(o, key=lambda r: abs(r[0] - s), default=(999, None)) for o in found]
            at = [r[0] for r in near]
            if max(at) - min(at) <= 6:                      # (as carve_routes has it)
                runs.append((g, [p for _s, p in near]))
    monkeypatch.setattr(mapthemes, "_carve_route", spy)
    for seed in range(20, 26):
        GameMap.generate(seed, "medium", 3, water="high", generator=8, variant=0)
    assert len(runs) >= 4
    split = [(g.m.seed, [(round(x), round(y)) for x, y in points]) for g, points in runs
             if not any(all(any(math.hypot(x - q[0], y - q[1]) < 3.0 for q in group)
                            for x, y in points) for group in g.route_crossings)]
    assert not split


# --------------------------------------------------------------------------- bridges
def deck(generator, lake, field=True):
    """A bridge over the water ``lake`` (y0, y1; x 30 to 33) with, in the middle of it, a bank
    that only the side of its deck leads to; ``field``: with oil on it."""
    m = GameMap(64, 64)
    m.num_players, m.start_positions = 2, [(8, 8), (8, 50)]
    g = mapgen._Generator(m, random.Random(1), 2, "mid", "mixed", water="high",
                          generator=generator)
    t = g.t
    t[:] = bytes([SAND]) * (64 * 64)
    for y in range(*lake):
        t[y * 64 + 30:y * 64 + 34] = bytes([WATER]) * 4
    for x, y in ((31, 33), (31, 34), (31, 35), (32, 35), (31, 36), (32, 36)):
        t[y * 64 + x] = SAND
    if field:
        tiles = [(31, 35), (32, 35), (31, 36), (32, 36)]
        for x, y in tiles:
            t[y * 64 + x] = OIL
        m.oil_fields = [OilField(0, 31, 35, tiles)]
    g._build_bridge([(x, 32) for x in range(30, 34)], (29, 32), (34, 32), True, "river")
    return g


@pytest.mark.parametrize("generator,field,stays", [(8, True, True), (8, False, False),
                                                   (7, True, False)])
def test_a_deck_that_is_a_fields_only_way_from_the_side_stays(generator, field, stays):
    # over a river, its far end on an islet
    g = deck(generator, (0, 64), field)
    for y in range(64):
        for x in range(34, 64):
            if (x, y) not in ((34, 32), (35, 32), (35, 33)):
                g.t[y * 64 + x] = WATER
    g.prune_bridges()
    assert bool(g.bridges) == (g.t[32 * 64 + 31] == BRIDGE) == stays
    # over a pond one can just as well walk round
    g = deck(generator, (30, 40), field)
    g.drop_pointless_bridges()
    assert bool(g.bridges) == (g.t[32 * 64 + 31] == BRIDGE) == stays


@pytest.mark.parametrize("args,kw", [
    ((1971955755, "medium", 1), {"water": "high", "variant": 2}),       # four fields and a base
    ((1, "giant", 2), {"variant": 5})])                 # a base behind its own oil
def test_no_oil_field_plugs_the_way_to_a_base(monkeypatch, args, kw):
    """Units do not cross oil, so every start and field is reached round the others."""
    assert mapfair.cut_off(GameMap.generate(*args, generator=8, **kw)) == 0
    monkeypatch.setattr(mapgen._Generator, "_unplug_oil", lambda g: None)
    assert mapfair.cut_off(GameMap.generate(*args, generator=8, **kw)) > 0


# --------------------------------------------------------------------------- ruins
def test_small_maps_have_ruins_for_a_garrison():
    """The cities keep off the routes (no ruin stands in one), so the ruins fit into them."""
    with_ruins = 0
    for seed in range(1, 25):
        m = GameMap.generate(seed, "small", 2, generator=8, variant=0)
        with_ruins += bool(garrison_ruins(m.ruins, m.start_positions))
        assert count_routes(m, 0, 1) >= 2
        n = m.width
        for r in m.ruins:
            assert all(m.tiles[y * n + x] == RUIN for x, y in r.tiles())
    assert with_ruins >= 22


def test_the_fairness_check_misses_the_ruins():
    m = gen(3, "small", 2)
    assert garrison_ruins(m.ruins, m.start_positions)
    v = mapgen.candidate_score(m)
    m.ruins = [r for r in m.ruins if r not in garrison_ruins(m.ruins, m.start_positions)]
    assert mapgen.candidate_score(m) == v + mapgen.NO_RUIN_PENALTY
    _cache.clear()
