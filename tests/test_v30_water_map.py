"""Section 30: water level option and bridges (map generator 2).

Generator 1 (old saves, ``GameMap.generate`` default) is unchanged and has no
bridges.  Generator 2 (new games) lays bridges where highways and the
connectivity pass cross water; with water "high" it adds a connected river /
lake network.  Guarantees (CONTRACT decision 6): every start reaches its own
two home fields without bridges; with every bridge standing all starts and
fields are connected; on "high" the largest 2x2-navigable body of water holds
at least 90% of the water; the river crossings are fair (whole symmetry
groups)."""
import math
import random
import time
from collections import Counter

import pytest

from wasteland.mapgen import (BRIDGE, BRIDGE_MAX_LEN, DIRT, GENERATOR_VERSION, MOUNTAIN,
                              PASSABLE_TILES, RUIN, WATER, WATER_SURFACE, GameMap,
                              _Generator)
from test_v24_mapgen import (_check_home_paths, _check_start_guarantees, _components,
                             _digest)


def _gen(seed, size, np_=2, map_type="mixed", water="normal", resources="mid"):
    return GameMap.generate(seed, size, np_, resources=resources, map_type=map_type,
                            water=water, generator=2)


def _without_bridges(m):
    """A copy of ``m`` with every bridge down (deck tiles WATER)."""
    c = GameMap(m.width, m.height, m.seed)
    c.tiles[:] = bytes(WATER if v == BRIDGE else v for v in m.tiles)
    c.start_positions = list(m.start_positions)
    c.oil_fields = m.oil_fields
    c.num_players = m.num_players
    return c


def _check_bridges(m):
    """Every bridge is a valid straight deck with land at both ends."""
    n = m.width
    seen = set()
    for k, b in enumerate(m.bridges):
        assert b.id == k
        assert b.kind in ("river", "highway", "link")
        assert b.width in (1, 2)
        assert b.tiles and all(m.tiles[y * n + x] == BRIDGE for x, y in b.tiles), b
        assert not seen & set(b.tiles)
        seen |= set(b.tiles)
        assert all(m.bridge_at(x, y) is b for x, y in b.tiles)
        assert 1 <= b.span <= BRIDGE_MAX_LEN
        assert len(b.tiles) == b.span * b.width
        tx, ty, w, h = b.rect_tiles()
        assert w * h == len(b.tiles)              # a full rectangle
        assert (w, h) == ((b.span, b.width) if b.horizontal else (b.width, b.span))
        (x0, y0), (x1, y1) = b.ends
        if b.horizontal:
            assert y0 == y1 and ty <= y0 < ty + h and x0 == tx - 1 and x1 == tx + w
        else:
            assert x0 == x1 and tx <= x0 < tx + w and y0 == ty - 1 and y1 == ty + h
        for ex, ey in b.ends:
            t = m.tiles[ey * n + ex]
            assert t in PASSABLE_TILES and t != BRIDGE and t not in (MOUNTAIN, RUIN), (b, t)
    assert sum(1 for v in m.tiles if v == BRIDGE) == len(seen)
    assert all(m.bridge_at(x, y) is None for y in range(n) for x in range(n)
               if m.tiles[y * n + x] != BRIDGE)


def _nav_share(m):
    """Share of the water surface covered by the largest body of water a 2x2
    boat can sail (4-connected 2x2 all-water blocks)."""
    n = m.width
    wet = bytearray(1 if v in WATER_SURFACE else 0 for v in m.tiles)
    w = n - 1
    ok = bytearray(w * w)
    for y in range(w):
        for x in range(w):
            i = y * n + x
            ok[y * w + x] = wet[i] & wet[i + 1] & wet[i + n] & wet[i + n + 1]
    seen = bytearray(w * w)
    best = 0
    for s in range(w * w):
        if not ok[s] or seen[s]:
            continue
        seen[s] = 1
        stack = [s]
        cover = set()
        while stack:
            b = stack.pop()
            x, y = b % w, b // w
            i = y * n + x
            cover.update((i, i + 1, i + n, i + n + 1))
            for xx, yy in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= xx < w and 0 <= yy < w:
                    q = yy * w + xx
                    if ok[q] and not seen[q]:
                        seen[q] = 1
                        stack.append(q)
        best = max(best, len(cover))
    return best / max(1, sum(wet))


def _water_share(m):
    return sum(1 for v in m.tiles if v in WATER_SURFACE) / len(m.tiles)


# ---------------------------------------------------------------------------
# generator 1 stays as it was
# ---------------------------------------------------------------------------

def test_generator_1_is_the_default_and_has_no_bridges():
    assert GENERATOR_VERSION >= 2
    m = GameMap.generate(4, "medium", 2)
    assert m.generator == 1 and m.water == "normal" and m.bridges == []
    assert BRIDGE not in m.tiles
    d = m.to_dict()
    assert "generator" not in d and "water" not in d
    # water is a generator 2 option: generator 1 ignores it
    h = GameMap.generate(4, "medium", 2, water="high")
    assert h.water == "normal" and h.tiles == m.tiles and not h.bridges
    explicit = GameMap.generate(4, "medium", 2, water="high", generator=1)
    assert _digest(explicit) == _digest(m)


def test_generator_1_maps_never_contain_bridges():
    for seed, size, np_, mt in ((1, "large", 3, "open"), (2, "giant", 6, "mountain"),
                                (3, "huge", 4, "mixed"), (5, "small", 2, "mountain")):
        m = GameMap.generate(seed, size, np_, map_type=mt)
        assert BRIDGE not in m.tiles and not m.bridges


# ---------------------------------------------------------------------------
# generator 2: determinism, persistence
# ---------------------------------------------------------------------------

def _bridge_key(m):
    return [(b.kind, b.tiles, b.ends, b.horizontal, b.width) for b in m.bridges]


@pytest.mark.parametrize("water", ["normal", "high"])
def test_generator_2_is_deterministic(water):
    a = _gen(21, "large", 3, "mixed", water)
    b = _gen(21, "large", 3, "mixed", water)
    assert _digest(a) == _digest(b)
    assert a.heights == b.heights and _bridge_key(a) == _bridge_key(b)
    assert a.generator == 2 and a.water == water
    c = _gen(22, "large", 3, "mixed", water)
    assert c.tiles != a.tiles


#: generator 2 maps recorded when it was introduced: (seed, size, players,
#: map type, water, tile md5, rest md5, bridges).  A change here changes the
#: maps of saved generator 2 games (they regenerate from the seed).
GEN2 = [
    (1, "large", 4, "mixed", "normal", "206faa95b6f316fd7412739999ef4dfa", "17f56b541669ad57", 2),
    (2, "large", 3, "open", "high", "55564ee0a3a2f090cb3ad82534ee0a62", "b77b4333a370bd77", 13),
    (3, "huge", 4, "mountain", "high", "2a02c70f4c190b15a3c9ba9930f0c08a", "c9f93e5891b2cb35", 14),
    (4, "giant", 6, "mixed", "high", "dfa70f7f677fbb5a02383426f299f7fe", "fec7b387d4554654", 25),
]


@pytest.mark.parametrize("case", GEN2)
def test_generator_2_maps_are_pinned(case):
    seed, size, np_, mt, water, tiles, rest, nb = case
    m = _gen(seed, size, np_, mt, water)
    assert _digest(m) == (tiles, rest) and len(m.bridges) == nb


def test_generator_2_normal_without_crossings_is_the_generator_1_map():
    """(1, medium, 2 players, mixed) has no water crossing: byte for byte the
    classic map (test_v24_mapgen CLASSIC pin)."""
    m = _gen(1, "medium", 2, "mixed", "normal")
    assert not m.bridges
    assert _digest(m) == ("63eda5e3b8bb4f8e2996786099db178a", "57e047807217aa04")


def test_water_levels_differ_and_unknown_water_means_normal():
    a = _gen(8, "medium", 2, water="normal")
    b = _gen(8, "medium", 2, water="high")
    assert a.tiles != b.tiles
    assert _water_share(b) > _water_share(a) + 0.03
    c = _gen(8, "medium", 2, water="flooded")
    assert c.water == "normal" and c.tiles == a.tiles


def test_generator_2_normal_keeps_the_generator_1_layout():
    """Same random stream: same starts, oil fields and nearly every tile; only
    the crossings (bridges instead of highway gaps and fords) differ."""
    for seed, size, np_, mt in ((3, "medium", 2, "mixed"), (6, "large", 5, "open"),
                                (9, "giant", 4, "mountain")):
        g1 = GameMap.generate(seed, size, np_, map_type=mt)
        g2 = _gen(seed, size, np_, mt, "normal")
        assert g2.start_positions == g1.start_positions
        assert [f.tiles for f in g2.oil_fields] == [f.tiles for f in g1.oil_fields]
        diff = sum(1 for a, b in zip(g1.tiles, g2.tiles) if a != b)
        assert diff < 0.02 * len(g1.tiles), diff
        assert abs(_water_share(g1) - _water_share(g2)) < 0.01


@pytest.mark.parametrize("water", ["normal", "high"])
def test_map_dict_round_trip_keeps_generator_and_water(water):
    m = _gen(17, "large", 5, "open", water)
    d = m.to_dict()
    assert d["generator"] == 2 and d["water"] == water
    r = GameMap.from_dict(d)
    assert r.generator == 2 and r.water == water
    assert r.tiles == m.tiles and r.heights == m.heights
    assert _bridge_key(r) == _bridge_key(m)
    # an old save (no keys) is generator 1
    old = dict(d)
    del old["generator"], old["water"]
    o = GameMap.from_dict(old)
    assert o.generator == 1 and not o.bridges
    assert o.tiles == GameMap.generate(17, "large", 5, map_type="open").tiles


# ---------------------------------------------------------------------------
# generator 2: guarantees
# ---------------------------------------------------------------------------

_CASES = [
    (1, "small", 1, "mixed"), (2, "small", 2, "mountain"), (3, "medium", 2, "open"),
    (4, "medium", 3, "mountain"), (5, "medium", 4, "mixed"), (6, "large", 2, "mountain"),
    (7, "large", 3, "open"), (8, "large", 5, "mixed"), (9, "large", 6, "mountain"),
    (10, "huge", 4, "open"), (11, "huge", 5, "mountain"), (12, "huge", 6, "mixed"),
    (13, "giant", 2, "mountain"), (14, "giant", 3, "mixed"), (15, "giant", 6, "open"),
]


@pytest.mark.parametrize("water", ["normal", "high"])
@pytest.mark.parametrize("seed,size,np_,map_type", _CASES)
def test_generator_2_guarantees(seed, size, np_, map_type, water):
    m = _gen(seed, size, np_, map_type, water)
    # all bridges standing: every start and every field on one ground area
    _check_start_guarantees(m)
    _check_home_paths(m)
    _check_bridges(m)
    assert len(m.oil_fields) >= 2 * np_ + 1
    # every bridge down: each start still reaches its own two home fields
    _check_home_paths(_without_bridges(m))
    if water == "high":
        assert _nav_share(m) >= 0.9
        assert 0.07 <= _water_share(m) <= 0.2
        kinds = Counter(b.kind for b in m.bridges)
        assert kinds["river"] >= (4 if np_ in (1, 2, 4) else np_)


def test_high_water_splits_the_land_and_bridges_join_it():
    """With every bridge down the rivers cut the map into several areas (the
    bridges matter); with them standing it is one."""
    m = _gen(5, "huge", 4, "mixed", "high")
    big = [c for c in _components(_without_bridges(m)) if len(c) >= 200]
    assert len(big) >= 3
    _check_start_guarantees(m)


@pytest.mark.parametrize("np_", [3, 4, 5, 6])
def test_river_bridges_come_in_symmetry_groups(np_):
    """The river crossings are planned all-or-nothing per rotation group: k
    copies (k = players on a ring, 4 on a corner map), each near the rotated
    position of the others."""
    for seed in (2, 7):
        m = _gen(seed, "huge", np_, "mixed", "high")
        k = 4 if np_ == 4 else np_
        river = [b for b in m.bridges if b.kind == "river"]
        assert river and len(river) % k == 0
        c = m.width / 2.0
        centres = [((b.rect_tiles()[0] + b.rect_tiles()[2] / 2.0),
                    (b.rect_tiles()[1] + b.rect_tiles()[3] / 2.0)) for b in river]
        a = 2 * math.pi / k
        for x, y in centres:
            rx = c + (x - c) * math.cos(a) - (y - c) * math.sin(a)
            ry = c + (x - c) * math.sin(a) + (y - c) * math.cos(a)
            assert min(math.hypot(rx - u, ry - v) for u, v in centres) <= 9.0


@pytest.mark.parametrize("np_", [2, 3, 4, 5, 6])
def test_river_courses_are_rotations_of_each_other(np_):
    """Every spoke follows the same meander profile, rotated about the centre
    (k = 4 on corner maps, k = players on a ring)."""
    n = 160
    m = GameMap(n, n, 11)
    m.num_players = np_
    g = _Generator(m, random.Random(11), np_, water="high", generator=2)
    g.keep_water = bytearray(n * n)
    g.rrng = random.Random("rivers")
    g.base_terrain(shores=False)
    g.place_starts()
    g.add_rivers()
    k = 4 if np_ in (2, 4) else np_
    assert len(g.river_spokes) == k
    c = n / 2.0
    a = 2 * math.pi / k
    for j in range(k):
        p, q = g.river_spokes[j], g.river_spokes[(j + 1) % k]
        common = min(len(p), len(q))
        assert common > n // 3
        for (x, y), (u, v) in zip(p[:common], q[:common]):
            rx = c + (x - c) * math.cos(a) - (y - c) * math.sin(a)
            ry = c + (x - c) * math.sin(a) + (y - c) * math.cos(a)
            assert abs(rx - u) < 1e-6 and abs(ry - v) < 1e-6
    # and they keep clear of every start
    for pts in g.river_spokes:
        for x, y in pts:
            for p_ in range(np_):
                sx, sy = g.start_centre(p_)
                assert math.hypot(x - sx, y - sy) >= 17.0


def test_bridges_sit_at_water_level_and_carry_no_barrels():
    total = 0
    for seed in range(10, 16):
        for water in ("normal", "high"):
            m = _gen(seed, "huge", 2, "mixed", water)
            n = m.width
            total += len(m.bridges)
            for b in m.bridges:
                for x, y in b.tiles:
                    assert m.heights[y * n + x] < 0
                    assert m._water_depth[y * n + x] >= 1
            decks = {t for b in m.bridges for t in b.tiles}
            assert not any((x, y) in decks for x, y, _ in m.barrels)
    assert total >= 20


def test_set_bridge_intact_flips_the_deck():
    m = _gen(4, "medium", 2, "mixed", "high")
    b = m.bridges[0]
    assert m.bridge_intact(b.id)
    changed = m.set_bridge_intact(b.id, False)
    assert sorted(changed) == b.tiles
    assert all(m.tile(x, y) == WATER for x, y in b.tiles)
    assert not m.bridge_intact(b.id) and m.bridge_at(*b.tiles[0]) is b
    assert not m.ground_passable(*b.tiles[0])
    m.set_bridge_intact(b.id, True)
    assert m.bridge_intact(b.id) and m.ground_passable(*b.tiles[0])


def test_giant_high_water_generation_time():
    for args in ((5, 6, "mountain"), (13, 2, "mixed"), (7, 3, "open")):
        t = time.perf_counter()
        _gen(args[0], "giant", args[1], args[2], "high")
        assert time.perf_counter() - t < 1.5, args


# ---------------------------------------------------------------------------
# generator 2: crossings in the connectivity pass
# ---------------------------------------------------------------------------

def _band_map(width_tiles, network=False):
    """A 64x64 DIRT map cut by a vertical band of water."""
    n = 64
    m = GameMap(n, n, 0)
    m.tiles[:] = bytes([DIRT]) * (n * n)
    for y in range(n):
        for x in range(20, 20 + width_tiles):
            m.tiles[y * n + x] = WATER
    g = _Generator(m, random.Random(0), 1, generator=2)
    g.keep_water = bytearray(n * n)
    if network:
        for i in range(n * n):
            if m.tiles[i] == WATER:
                g.keep_water[i] = 1
    return m, g


def _cross(m, g):
    n = m.width
    return g._carve(lambda i: i % n > 40, [32 * n + 5])


def test_connectivity_lays_a_link_bridge_instead_of_a_ford():
    m, g = _band_map(5)
    path = _cross(m, g)
    assert path
    assert len(g.bridges) == 1
    b = g.bridges[0]
    assert b.kind == "link" and b.horizontal and b.span == 5
    assert all(m.tile(x, y) == BRIDGE for x, y in b.tiles)
    assert sum(1 for v in m.tiles if v == DIRT) == 64 * 64 - 64 * 5   # no ford


def test_too_wide_water_gets_a_ford_but_never_through_the_network():
    m, g = _band_map(BRIDGE_MAX_LEN + 3)
    _cross(m, g)
    assert not g.bridges
    fords = sum(1 for y in range(64) for x in range(20, 31) if m.tile(x, y) == DIRT)
    assert fords >= BRIDGE_MAX_LEN + 3
    # a river (network) is not forded while another way exists: here a
    # neck of land narrows it to a bridgeable 5 tiles at y = 10
    m, g = _band_map(BRIDGE_MAX_LEN + 3, network=True)
    n = m.width
    for x in range(20, 31):
        if not 22 <= x <= 26:
            m.tiles[10 * n + x] = DIRT
            g.keep_water[10 * n + x] = 0
    _cross(m, g)
    assert [b.span for b in g.bridges] == [5]
    assert all(m.tile(x, y) == WATER for y in range(64) for x in range(20, 31) if y != 10)


def test_home_field_paths_never_use_bridges():
    """While the home-field paths are carved no bridge is laid or crossed:
    the band is forded."""
    m, g = _band_map(4)
    g._home_mode = True
    _cross(m, g)
    assert not g.bridges and BRIDGE not in m.tiles
    assert any(all(m.tile(x, y) == DIRT for x in range(20, 24)) for y in range(64))


# ---------------------------------------------------------------------------
# review fixes: ring fallback, thin edge strips, crossings apart, 8-tile jump
# ---------------------------------------------------------------------------

def _ground_dist(m, src):
    from collections import deque
    n = m.width
    d = [-1] * (n * n)
    d[src] = 0
    q = deque([src])
    while q:
        i = q.popleft()
        x, y = i % n, i // n
        for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
            if ok and d[j] < 0 and m.tiles[j] in PASSABLE_TILES:
                d[j] = d[i] + 1
                q.append(j)
    return d


def test_ring_crossings_fall_back_round_the_ring():
    """A lake merged into the ring channel leaves one copy without a span at
    the usual point: the whole group moves round the ring (all copies the
    same), so the centre island keeps its symmetric crossings instead of
    one asymmetric link bridge (fairness)."""
    m = _gen(5, "medium", 4, "open", "high")
    river = [b for b in m.bridges if b.kind == "river"]
    assert len(river) == 12                       # ring + 2 spoke groups, 4 copies each
    n = m.width
    c = n // 2
    dists = [_ground_dist(m, (sy + 1) * n + sx + 1)[c * n + c] for sx, sy in m.start_positions]
    assert min(dists) > 0 and max(dists) - min(dists) <= 12, dists
    # every small / medium high map of this seed has its ring group
    for size in ("small", "medium"):
        for np_ in (1, 2, 4):
            for mt in ("open", "mountain", "mixed"):
                m = _gen(5, size, np_, mt, "high")
                g_c, r = m.width / 2.0, max(8.0, 0.1 * m.width)
                ring = [b for b in m.bridges if b.kind == "river" and abs(math.hypot(
                    b.centre_px()[0] / 32 - g_c, b.centre_px()[1] / 32 - g_c) - r) < 4]
                assert ring and len(ring) % 4 == 0, (size, np_, mt)


def test_no_link_bridge_onto_a_thin_edge_strip():
    """A strip of land between a river and the map edge is drowned, not
    bridged: no bridge ever ends on the outer rows / columns."""
    n = 64
    m = GameMap(n, n, 0)
    m.tiles[:] = bytes([DIRT]) * (n * n)
    for y in (1, 2, 3):
        for x in range(n):
            m.tiles[y * n + x] = WATER
    g = _Generator(m, random.Random(0), 1, generator=2)
    g.keep_water = bytearray(n * n)
    strip = list(range(n))                      # row 0
    assert g._thin_drownable(strip)
    g._net_ford_ok = False
    g._carve(lambda i: i // n > 10, strip)
    assert all(1 <= x < n - 1 and 1 <= y < n - 1 for b in g.bridges for x, y in b.ends)
    # a 3x3 block of land is worth a bridge
    for y in (1, 2, 3):
        for x in (30, 31, 32):
            m.tiles[y * n + x] = DIRT
    m.tiles[4 * n + 31] = WATER
    assert not g._thin_drownable(strip + [y * n + x for y in (1, 2, 3) for x in (30, 31, 32)])
    for args in ((0, "large", 2, "open"), (1, "large", 2, "open"), (2, "huge", 4, "mixed")):
        m = _gen(args[0], args[1], args[2], args[3], "high")
        n = m.width
        for b in m.bridges:
            assert all(1 <= x < n - 1 and 1 <= y < n - 1 for x, y in b.ends), (args, b)
        _check_start_guarantees(m)


def test_river_crossing_groups_keep_apart():
    """The crossings of different groups are never laid side by side (one
    double deck with two hit-point pools would be a single crossing)."""
    from wasteland.mapgen import HIGHWAY_BRIDGE_GAP
    for args in ((8, "small", 2, "mountain"), (9, "small", 1, "mountain"),
                 (3, "small", 2, "open"), (4, "small", 1, "mixed")):
        m = _gen(args[0], args[1], args[2], args[3], "high")
        river = [b for b in m.bridges if b.kind == "river"]
        assert river
        for i, a in enumerate(river):
            for b in river[i + 1:]:
                d = min(max(abs(x - u), abs(y - v)) for x, y in a.tiles for u, v in b.tiles)
                assert d > HIGHWAY_BRIDGE_GAP, (args, a, b)


def test_link_bridge_spans_exactly_bridge_max_len():
    """A run of exactly BRIDGE_MAX_LEN water tiles gets a link bridge, not a
    ford; one tile more is too long."""
    m, g = _band_map(BRIDGE_MAX_LEN)
    _cross(m, g)
    assert [b.span for b in g.bridges] == [BRIDGE_MAX_LEN]
    assert not any(m.tile(x, y) == DIRT for y in range(64) for x in range(20, 20 + BRIDGE_MAX_LEN))
    m, g = _band_map(BRIDGE_MAX_LEN + 1)
    _cross(m, g)
    assert not g.bridges
