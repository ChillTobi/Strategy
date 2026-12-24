"""Section 25: giant map, map types, up to 6 starts, map preview."""
import hashlib
import math
import threading
import time
from collections import deque

import pytest

from wasteland import data
from wasteland.mapgen import (_HOME_PATH_FACTOR, _HOME_PATH_SLACK, DIRT, GENERATOR_VERSION,
                              MOUNTAIN, OIL, PASSABLE_TILES, SAND, WATER, GameMap, OilField,
                              _Generator)
from wasteland.preview import (OIL_DOT, PreviewCache, caption, make_key,
                               render_preview)
from wasteland.settings import MAP_SIZES, MAP_THEMES, MAP_TYPES, MAX_PLAYERS, max_players


def _digest(m):
    """(tile hash, hash of starts / fields / barrels / ruins / heights)."""
    tiles = hashlib.md5(bytes(m.tiles)).hexdigest()
    extra = repr((m.start_positions,
                  [(f.cx, f.cy, f.tiles, round(f.reserve, 3), f.deep) for f in m.oil_fields],
                  m.barrels,
                  [(r.tx, r.ty, r.w, r.h, round(r.height, 3), r.style, round(r.damage, 4))
                   for r in m.ruins],
                  [round(h, 3) for h in m.heights]))
    return tiles, hashlib.md5(extra.encode()).hexdigest()[:16]


#: recorded on the base commit (before map types / ring starts / the new
#: connectivity pass): (seed, size, players, resources, tile md5, rest md5,
#: starts, field count).  "mixed" maps with 1, 2 or 4 players must stay
#: byte-identical (old saves regenerate their map from the seed).
CLASSIC = [
    (1, 'small', 2, 'mid', '79652522d59ba0a939228f5911517924', 'ed7a2a2e54913776', [(8, 53), (54, 7)], 6),
    (2, 'small', 2, 'mid', 'e526cdcf8534680b7268be2863067542', 'a0bd9f23c7b0a2e2', [(52, 52), (7, 7)], 6),
    (3, 'small', 2, 'mid', '987bf166bfca55841c0ba209b82bf2c5', '45d2ec75fbe38d0e', [(52, 9), (8, 54)], 6),
    (4, 'small', 2, 'mid', 'a3f02724c1ad0f1866cf18672bc223fc', '41ef3e91ca968b7e', [(52, 9), (8, 52)], 6),
    (5, 'small', 2, 'mid', '0e63d4f5767193ad667f05dc0bac6521', 'f3e6cf975c0b9d11', [(9, 52), (53, 7)], 6),
    (1, 'medium', 2, 'mid', '63eda5e3b8bb4f8e2996786099db178a', '57e047807217aa04', [(7, 9), (86, 85)], 7),
    (2, 'medium', 2, 'mid', '692e352bb7c5a68119bee4cb3a921768', 'ef60e97126645345', [(86, 85), (9, 7)], 7),
    (3, 'medium', 2, 'mid', '3684977d39c14a02f5c54dcf892031cb', '9946114ef7dbe5dc', [(84, 84), (9, 7)], 6),
    (4, 'medium', 2, 'mid', 'ad1919973d6492713d26c1df8e1f7aab', '845247096f382c09', [(8, 86), (84, 8)], 7),
    (5, 'medium', 2, 'mid', 'c7288f4ef91aa75c0d6c661bf62098ce', '2762cb024d893315', [(9, 84), (86, 8)], 6),
    (1, 'large', 2, 'mid', '53183d08c056ca7a89f52a8ab5b90cbe', 'efbff00f74576cd2', [(8, 116), (118, 8)], 8),
    (2, 'large', 2, 'mid', '9cd1e3a89d81f09ff64cf2d556315f0c', '695c0acdf25f1fd3', [(8, 116), (118, 7)], 8),
    (3, 'large', 2, 'mid', 'ae704b65a556cd066ea4590cb0ff4516', '46cada5d115d58c4', [(118, 118), (9, 9)], 8),
    (4, 'large', 2, 'mid', 'd405decbc6b8e289f7269cba55326a63', '4f784c30f0a6b72c', [(118, 116), (7, 7)], 7),
    (5, 'large', 2, 'mid', '284fbc4bd25ff51d9343a95640518a1c', 'f40add9cba1dabd7', [(117, 116), (9, 7)], 7),
    (1, 'huge', 2, 'mid', '6802c1f2beccbc40582ea89ddae060e3', 'e91270457f51abc1', [(148, 148), (7, 9)], 9),
    (2, 'huge', 2, 'mid', 'c8304d1a68b599c1216bfb7b571a6b0f', 'f34eeaba50477a58', [(8, 7), (149, 150)], 9),
    (3, 'huge', 2, 'mid', 'cca40e47aeacbccdd28559322735ae73', '01be68903a2ae2d7', [(9, 9), (149, 150)], 9),
    (4, 'huge', 2, 'mid', 'bdd06a44028acc6205f2a0c78311eae5', '2c62171b19e2efe1', [(8, 149), (148, 8)], 9),
    (5, 'huge', 2, 'mid', '2c8db8852731c5620f3429277cc34897', '9fbbf718c9f51fe9', [(149, 150), (7, 9)], 9),
    (1, 'medium', 4, 'mid', '4c29f1bba6200dfaa96f54eefe0a4af1', '8180011864ae74c8', [(7, 9), (86, 85), (86, 7), (7, 84)], 11),
    (2, 'medium', 4, 'mid', 'b80472ed408c77da87d032e426666ea8', 'e7fc41c322785ab7', [(86, 85), (9, 7), (7, 85), (85, 7)], 11),
    (3, 'medium', 4, 'mid', '021408586095919c997493816ce53335', 'f1617fd5d3c7ac59', [(84, 84), (9, 7), (7, 86), (85, 9)], 10),
    (4, 'medium', 4, 'mid', '565a2ee31f5d42d9a9ca81be6d6c565b', 'e9167f7a715aa937', [(8, 86), (84, 8), (84, 86), (8, 7)], 10),
    (5, 'medium', 4, 'mid', 'd25cf93322e931e40be59d41e8dfc5c1', 'f48f14fa7afad5a8', [(9, 84), (86, 8), (85, 85), (8, 8)], 11),
    (1, 'large', 4, 'mid', '6b42bf6c19a6eab4e38c29126c8e60aa', '66ac92b16fbbc5d3', [(8, 116), (118, 8), (117, 118), (7, 9)], 12),
    (2, 'large', 4, 'mid', '3308181f3fa2c48eb05aedf378e3e173', 'de0783d164ec8772', [(8, 116), (118, 7), (117, 116), (7, 9)], 11),
    (3, 'large', 4, 'mid', 'a303184fe8c935aacc9c3328a7a7a25f', 'de1423ece26f3503', [(118, 118), (9, 9), (9, 116), (118, 9)], 11),
    (4, 'large', 4, 'mid', '752d6bf7c08beb9abe449b5d4ced6cbf', '2b76e865d8b68fe3', [(118, 116), (7, 7), (9, 117), (116, 8)], 12),
    (5, 'large', 4, 'mid', 'ac8732d20526720d4c1ad5c65f63a945', '8d8a84c94f4172ec', [(117, 116), (9, 7), (9, 116), (117, 8)], 12),
    (1, 'medium', 1, 'mid', '668d3d4fe1e96d673814939b4e828e1d', '243ad3f76c2c20cb', [(7, 9)], 4),
    (2, 'medium', 1, 'mid', '086bd575c43213d9222cc089f8c10ad2', 'f228e518defcaa9f', [(86, 85)], 5),
    (1, 'medium', 2, 'low', '53bf24d1bcaa825019fe9d1f5283a53d', '5e200b0f9757fb2a', [(7, 9), (86, 85)], 5),
    (2, 'medium', 2, 'low', '26eee91e6efcc48d24fa64bc60c8f810', 'b938637835830e4e', [(86, 85), (9, 7)], 5),
    (1, 'medium', 2, 'high', 'd07ea513eee73d43eb79357b59967c94', 'e33d166d05df32e4', [(7, 9), (86, 85)], 9),
    (2, 'medium', 2, 'high', '55ca237667aa481b7f5d30c4c37da6ca', '7a45f0c5a86f7920', [(86, 85), (9, 7)], 9),
]


@pytest.mark.parametrize("case", CLASSIC, ids=lambda c: f"{c[1]}-{c[0]}-{c[2]}p-{c[3]}")
def test_mixed_maps_with_classic_starts_are_unchanged(case):
    seed, size, np_, res, tiles, rest, starts, nfields = case
    m = GameMap.generate(seed, size, np_, resources=res)
    assert m.map_type == "mixed"
    assert m.start_positions == starts
    assert len(m.oil_fields) == nfields
    assert _digest(m) == (tiles, rest)
    # the explicit default is the same map
    m2 = GameMap.generate(seed, size, np_, resources=res, map_type="mixed")
    assert m2.tiles == m.tiles and _digest(m2) == (tiles, rest)


def test_generator_signature_still_takes_the_classic_arguments():
    import random
    a = GameMap.generate(3, "medium")
    plain = GameMap(96, 96, 3)
    _Generator(plain, random.Random(3), 2).run()
    assert plain.tiles == a.tiles


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _components(m):
    n = m.width
    seen = bytearray(n * n)
    comps = []
    for s in range(n * n):
        if seen[s] or m.tiles[s] not in PASSABLE_TILES:
            continue
        comp = [s]
        seen[s] = 1
        q = deque([s])
        while q:
            i = q.popleft()
            x, y = i % n, i // n
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                xx, yy = x + dx, y + dy
                if 0 <= xx < n and 0 <= yy < n:
                    j = yy * n + xx
                    if not seen[j] and m.tiles[j] in PASSABLE_TILES:
                        seen[j] = 1
                        comp.append(j)
                        q.append(j)
        comps.append(comp)
    return comps


def _main(m, comps):
    n = m.width
    sx, sy = m.start_positions[0]
    target = (sy + 1) * n + sx + 1
    return next(c for c in comps if target in set(c))


def _share(m, kind):
    return sum(1 for t in m.tiles if t == kind) / len(m.tiles)


def _field_centre(f):
    return (sum(x for x, _ in f.tiles) / len(f.tiles) + 0.5,
            sum(y for _, y in f.tiles) / len(f.tiles) + 0.5)


def _check_start_guarantees(m):
    """ARCHITECTURE section 3 for every start (and ground reachability)."""
    n = m.width
    comps = _components(m)
    main = set(_main(m, comps))
    for (sx, sy) in m.start_positions:
        assert sx >= 6 and sy >= 6 and sx + 3 <= n - 6 and sy + 3 <= n - 6
        assert all(m.buildable(x, y) for y in range(sy, sy + 3) for x in range(sx, sx + 3))
        cx, cy = sx + 1, sy + 1
        area = [(x, y) for y in range(cy - 5, cy + 5) for x in range(cx - 5, cx + 5)]
        assert sum(1 for x, y in area if m.buildable(x, y)) >= 0.85 * len(area)
        assert (sy + 1) * n + sx + 1 in main, "start not reachable by ground"
        scx, scy = sx + 1.5, sy + 1.5
        near = [f for f in m.oil_fields
                if 6 <= math.hypot(_field_centre(f)[0] - scx, _field_centre(f)[1] - scy) <= 14
                and f.rig_spots]
        assert len(near) >= 2, "two oil fields with a rig spot near every start"
        assert all(m.tile(x, y) != OIL for y in range(sy, sy + 3) for x in range(sx, sx + 3))
    for f in m.oil_fields:
        assert f.rig_spots
        if f.offshore:      # (section 48: in open water, for later naval units)
            assert all(m.tiles[y * n + x] == WATER for x, y in f.tiles)
            continue
        assert all(y * n + x in main for x, y in f.tiles), f"field {f.id} unreachable"
    for i, f in enumerate(m.oil_fields):
        assert f.id == i


# ---------------------------------------------------------------------------
# players
# ---------------------------------------------------------------------------

def test_player_count_is_clamped_to_six():
    assert MAX_PLAYERS == 6
    m = GameMap.generate(4, "large", 9)
    assert m.num_players == 6 and len(m.start_positions) == 6
    assert len(GameMap.generate(4, "small", 0).start_positions) == 1


def test_four_players_keep_the_four_corners():
    m = GameMap.generate(8, "large", 4)
    n = m.width
    quads = {(sx < n / 2, sy < n / 2) for sx, sy in m.start_positions}
    assert len(quads) == 4


@pytest.mark.parametrize("size,np_,map_type", [
    ("medium", 3, "mixed"), ("medium", 4, "mountain"), ("medium", 3, "open"),
    ("large", 3, "mountain"), ("large", 5, "mixed"), ("large", 6, "open"),
    ("huge", 5, "mountain"), ("huge", 6, "mixed"),
    ("giant", 3, "open"), ("giant", 5, "mixed"), ("giant", 6, "mountain"),
])
@pytest.mark.parametrize("seed", [1, 2])
def test_every_start_gets_the_section_3_guarantees(size, np_, map_type, seed):
    m = GameMap.generate(seed, size, np_, map_type=map_type)
    assert len(m.start_positions) == np_ == m.num_players
    assert len(set(m.start_positions)) == np_
    _check_start_guarantees(m)
    n = m.width
    d = min(math.dist(a, b) for i, a in enumerate(m.start_positions)
            for b in m.start_positions[i + 1:])
    assert d >= 0.35 * n
    assert len(m.oil_fields) >= 2 * np_ + 1


@pytest.mark.parametrize("np_", [3, 5, 6])
def test_ring_starts_are_fair(np_):
    for seed in (1, 6):
        m = GameMap.generate(seed, "giant", np_)
        n = m.width
        c = n / 2
        centres = [(sx + 1.5, sy + 1.5) for sx, sy in m.start_positions]
        radii = [math.hypot(x - c, y - c) for x, y in centres]
        assert max(radii) - min(radii) <= 3.5
        # neighbours on the ring are equally far apart (up to the jitter)
        angs = sorted(math.atan2(y - c, x - c) for x, y in centres)
        gaps = [(angs[(i + 1) % np_] - angs[i]) % (2 * math.pi) for i in range(np_)]
        assert max(gaps) - min(gaps) < 0.12
        # the rotation is random: player 0 is not always at the same spot
    spots = {GameMap.generate(s, "large", np_).start_positions[0] for s in range(1, 7)}
    assert len(spots) > 1


@pytest.mark.parametrize("np_", [3, 5, 6])
def test_mid_map_fields_and_barrels_come_in_rotated_groups(np_):
    m = GameMap.generate(3, "huge", np_)
    n = m.width
    c = n / 2
    starts = [(sx + 1.5, sy + 1.5) for sx, sy in m.start_positions]
    # 2 fields per start, then an optional centre field, then groups of np
    mid = m.oil_fields[2 * np_:]
    centre = [f for f in mid if math.hypot(_field_centre(f)[0] - c, _field_centre(f)[1] - c) < 6]
    assert len(centre) <= 1
    assert (len(mid) - len(centre)) % np_ == 0 and len(mid) - len(centre) >= np_
    for f in mid:
        fx, fy = _field_centre(f)
        assert min(math.hypot(fx - x, fy - y) for x, y in starts) >= 14
    # barrels: groups of np with the same amount, each a rotation of the first
    assert len(m.barrels) >= np_ and len(m.barrels) % np_ == 0
    for g in range(0, len(m.barrels), np_):
        group = m.barrels[g:g + np_]
        assert len({oil for _, _, oil in group}) == 1
        r0 = math.hypot(group[0][0] + 0.5 - c, group[0][1] + 0.5 - c)
        for tx, ty, _ in group:
            assert abs(math.hypot(tx + 0.5 - c, ty + 0.5 - c) - r0) < 1.5
            assert m.ground_passable(tx, ty) and m.field_at(tx, ty) is None
            for sx, sy in starts:
                assert math.hypot(tx - sx, ty - sy) >= data.BARREL_KEEP_CLEAR


def test_player_counts_change_the_map_but_stay_deterministic():
    a = GameMap.generate(12, "giant", 6, map_type="mountain")
    b = GameMap.generate(12, "giant", 6, map_type="mountain")
    assert _digest(a) == _digest(b)
    assert GameMap.generate(12, "giant", 5, map_type="mountain").tiles != a.tiles


def test_size_caps():
    assert max_players("small") == 2 and max_players("medium") == 4
    assert max_players("giant") == 6 and max_players(196) == 6


def _ground_dist(m, sx, sy):
    """BFS ground distance (4-connected) from a start's centre tile."""
    n = m.width
    d = [-1] * (n * n)
    src = (sy + 1) * n + sx + 1
    d[src] = 0
    q = deque([src])
    while q:
        i = q.popleft()
        x, y = i % n, i // n
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            xx, yy = x + dx, y + dy
            if 0 <= xx < n and 0 <= yy < n and d[yy * n + xx] < 0 and m.ground_passable(xx, yy):
                d[yy * n + xx] = d[i] + 1
                q.append(yy * n + xx)
    return d


def _check_home_paths(m):
    """Every start reaches its own two fields by a short ground path."""
    n = m.width
    for p, (sx, sy) in enumerate(m.start_positions):
        d = _ground_dist(m, sx, sy)
        for f in m.oil_fields[2 * p:2 * p + 2]:
            e = math.hypot(_field_centre(f)[0] - sx - 1.5, _field_centre(f)[1] - sy - 1.5)
            path = min((d[y * n + x] for x, y in f.tiles if d[y * n + x] >= 0), default=10 ** 6)
            assert path <= _HOME_PATH_FACTOR * e + _HOME_PATH_SLACK, (p, f.id, round(e, 1), path)
            assert path <= 32


#: seeds where an own field 11-12 tiles away was 100-570 tiles away by ground
#: (a ridge "reached" the long way round before the field got its own pass)
@pytest.mark.parametrize("seed,size,np_,map_type", [
    (0, "giant", 3, "mountain"), (0, "giant", 6, "mountain"), (3, "large", 2, "mountain"),
    (3, "large", 4, "mountain"), (9, "medium", 4, "mountain"), (1, "medium", 5, "mountain"),
    (0, "medium", 6, "mixed"), (0, "huge", 5, "mountain"), (3, "huge", 5, "open"),
    (0, "giant", 2, "mixed"), (0, "giant", 4, "mixed"), (0, "giant", 3, "mixed"),
])
def test_every_start_reaches_its_home_fields_by_a_short_ground_path(seed, size, np_, map_type):
    m = GameMap.generate(seed, size, np_, map_type=map_type)
    _check_home_paths(m)
    _check_start_guarantees(m)


def test_home_field_pass_is_carved_even_when_a_long_detour_exists():
    """A thick ridge with a gap further north: the usual carve costs prefer the
    detour (longer than the bound), so a cheaper pass straight through is cut."""
    import random
    n = 64
    m = GameMap(n, n, 0)
    m.tiles[:] = bytes([DIRT]) * (n * n)
    g = _Generator(m, random.Random(0), 1, map_type="mountain")
    m.start_positions = [(10, 30)]
    for y in range(18, n - 1):          # gap at y < 18
        for x in range(16, 22):
            m.tiles[y * n + x] = MOUNTAIN
    m.oil_fields = [OilField(0, 26, 30, [(26, 30), (27, 30), (26, 31), (27, 31)]),
                    OilField(1, 25, 37, [(25, 37), (26, 37), (25, 38), (26, 38)])]
    for f in m.oil_fields:
        for x, y in f.tiles:
            m.tiles[y * n + x] = OIL
    before = _ground_dist(m, 10, 30)
    far = [min(before[y * n + x] for x, y in f.tiles) for f in m.oil_fields]
    limits = [g.home_path_limit(0, f) for f in m.oil_fields]
    assert all(d > lim for d, lim in zip(far, limits)) and max(far) < 6 * 7 + 20
    g._connect_home_fields()
    _check_home_paths(m)
    # cut through the ridge, not just round it
    assert any(m.tiles[y * n + x] != MOUNTAIN for y in range(18, n - 1) for x in range(16, 22))


@pytest.mark.parametrize("seed", [13, 23, 85])
def test_giant_mixed_corner_maps_use_the_uncapped_connectivity_pass(seed):
    """Giant (196) is newer than the classic loop: no save pins its maps, so
    "mixed" giant maps with corner starts get ``_connect_all`` too (these seeds
    used to keep 900-1450 tile valleys, some with oil barrels in them)."""
    m = GameMap.generate(seed, "giant", 2)
    n = m.width
    comps = _components(m)
    main = set(_main(m, comps))
    assert not [len(c) for c in comps if len(c) >= 20 and c[0] not in main]
    assert all(ty * n + tx in main for tx, ty, _ in m.barrels)
    _check_start_guarantees(m)
    _check_home_paths(m)


def test_only_the_classic_sizes_keep_the_classic_loop(monkeypatch):
    import random
    used = []
    monkeypatch.setattr(_Generator, "_connect_classic", lambda self: used.append(("c", self.n)))
    monkeypatch.setattr(_Generator, "_connect_all", lambda self: used.append(("a", self.n)))
    for n in (64, 96, 128, 160, 196):
        g = _Generator(GameMap(n, n, 1), random.Random(1), 2)
        g.ensure_connectivity()
    assert used == [("c", 64), ("c", 96), ("c", 128), ("c", 160), ("a", 196)]


# ---------------------------------------------------------------------------
# giant size
# ---------------------------------------------------------------------------

def test_giant_map_has_more_of_everything_than_huge():
    assert MAP_SIZES["giant"] == 196 and list(MAP_SIZES)[-1] == "giant"
    for seed in (1, 2, 3):
        g = GameMap.generate(seed, "giant")
        h = GameMap.generate(seed, "huge")
        assert g.width == 196
        assert len(g.oil_fields) == 2 * 2 + 7             # 7 mid-map fields
        assert len(g.oil_fields) > len(h.oil_fields)
        assert len(g.ruins) >= 40                          # 5-7 cities
        assert len(g.barrels) > len(h.barrels)
    assert data.SITE_QUOTA[196][0] > data.SITE_QUOTA[160][0]


def test_giant_generation_time():
    for args in ((5, "giant", 6, "mid", "mountain"), (5, "giant", 2, "high", "mixed"),
                 (13, "giant", 2, "mid", "mixed")):
        t = time.perf_counter()
        GameMap.generate(args[0], args[1], args[2], resources=args[3], map_type=args[4])
        assert time.perf_counter() - t < 1.5, args


# ---------------------------------------------------------------------------
# map types
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", ["small", "medium", "giant"])
def test_map_types_order_the_mountain_share(size):
    for seed in (1, 2, 3):
        maps = {t: GameMap.generate(seed, size, map_type=t) for t in ("open", "mixed", "mountain")}
        mnt = {t: _share(m, MOUNTAIN) for t, m in maps.items()}
        assert mnt["open"] < mnt["mixed"] < mnt["mountain"], mnt
        assert mnt["open"] <= 0.07 and mnt["mountain"] >= 0.2, mnt
        assert _share(maps["open"], WATER) < _share(maps["mixed"], WATER)
        assert _share(maps["open"], SAND) > _share(maps["mixed"], SAND)
        for t, m in maps.items():
            assert m.map_type == t
            _check_start_guarantees(m)


def test_map_themes_play_as_mixed_on_older_generators():
    """Section 104: canyon, crater, city and riverbed need generator 8."""
    assert set(MAP_TYPES) == {"open", "mixed", "mountain"} | set(MAP_THEMES) and len(MAP_THEMES) == 4
    for gen in (1, 7):
        mixed = GameMap.generate(3, "small", map_type="mixed", generator=gen)
        for t in MAP_THEMES:
            m = GameMap.generate(3, "small", map_type=t, generator=gen)
            assert m.map_type == "mixed" and _digest(m) == _digest(mixed)
    seen = {_digest(GameMap.generate(3, "small", map_type=t, generator=8, variant=0))
            for t in MAP_TYPES}
    assert len(seen) == len(MAP_TYPES)                  # (all seven differ there)


@pytest.mark.parametrize("size,seeds", [("small", (1, 2, 3)), ("medium", (1, 2, 3)), ("giant", (1,))])
def test_map_types_order_the_mountain_share_of_new_games(size, seeds):
    """The same order on generator 8; its passes and flanks between the bases take a part of
    the ridges (about 0.19 of the map on average instead of 0.24)."""
    for seed in seeds:
        maps = {t: GameMap.generate(seed, size, map_type=t, generator=GENERATOR_VERSION)
                for t in ("open", "mixed", "mountain")}
        mnt = {t: _share(m, MOUNTAIN) for t, m in maps.items()}
        assert mnt["open"] < mnt["mixed"] < mnt["mountain"], mnt
        assert mnt["open"] <= 0.07 and mnt["mountain"] >= 0.12, mnt
        assert mnt["mountain"] >= 1.4 * mnt["mixed"], mnt
        assert _share(maps["open"], SAND) > _share(maps["mixed"], SAND)
        for t, m in maps.items():
            assert m.map_type == t
            _check_start_guarantees(m)


def test_unknown_map_type_falls_back_to_mixed():
    a = GameMap.generate(7, "small", map_type="mixed")
    b = GameMap.generate(7, "small", map_type="volcano")
    assert b.map_type == "mixed" and a.tiles == b.tiles


@pytest.mark.parametrize("size,np_", [("medium", 2), ("large", 6), ("giant", 2), ("giant", 6)])
def test_mountain_maps_leave_no_big_unreachable_valleys(size, np_):
    for seed in (1, 2, 4, 7):
        m = GameMap.generate(seed, size, np_, map_type="mountain")
        comps = _components(m)
        main = _main(m, comps)
        stray = [len(c) for c in comps if c is not main and len(c) >= 20]
        assert not stray, (seed, stray)


def test_map_type_is_saved_and_old_dicts_mean_mixed():
    import json
    m = GameMap.generate(9, "medium", 3, map_type="mountain")
    m.oil_fields[0].reserve = 77.0
    d = json.loads(json.dumps(m.to_dict()))
    assert d["map_type"] == "mountain" and d["num_players"] == 3
    m2 = GameMap.from_dict(d)
    assert m2.map_type == "mountain" and m2.tiles == m.tiles
    assert m2.start_positions == m.start_positions
    assert m2.oil_fields[0].reserve == 77.0
    old = GameMap.generate(9, "medium").to_dict()
    del old["map_type"]
    m3 = GameMap.from_dict(old)
    assert m3.map_type == "mixed" and m3.tiles == GameMap.generate(9, "medium").tiles


# ---------------------------------------------------------------------------
# preview
# ---------------------------------------------------------------------------

def test_render_preview_size_markers_and_oil():
    m = GameMap.generate(3, "large", 6, map_type="open")
    cols = [(250, 0, 250), (0, 250, 250), (250, 250, 0), (10, 200, 10), (200, 10, 10),
            (10, 10, 200)]
    t = time.perf_counter()
    s = render_preview(m, 256, cols)
    assert time.perf_counter() - t < 0.5
    assert s.get_size() == (256, 256)
    sc = 256 / m.width
    for p, (sx, sy) in enumerate(m.start_positions):
        # the marker disc in the slot colour (sampled beside the number)
        x, y = int((sx + 1.5) * sc), int((sy + 1.5) * sc)
        r = max(6, int(round(256 * 0.036)))
        ring = [tuple(s.get_at((x + dx, y + dy)))[:3]
                for dx, dy in ((r - 2, 0), (-(r - 2), 0), (0, r - 2), (0, -(r - 2)))]
        assert tuple(cols[p]) in ring, (p, ring)
    # oil fields: dark dots
    away = [f for f in m.oil_fields
            if min(math.hypot(_field_centre(f)[0] - sx - 1.5, _field_centre(f)[1] - sy - 1.5)
                   for sx, sy in m.start_positions) > 9]
    assert away
    for f in away:
        fx, fy = _field_centre(f)
        assert tuple(s.get_at((int(fx * sc), int(fy * sc))))[:3] == OIL_DOT
    # fewer markers on request; the default palette is data.PLAYER_COLORS
    s2 = render_preview(m, 256, num_players=2)
    sx, sy = m.start_positions[3]
    x, y = int((sx + 1.5) * sc), int((sy + 1.5) * sc)
    r = max(6, int(round(256 * 0.036)))
    assert tuple(s2.get_at((x + r - 2, y)))[:3] != tuple(data.PLAYER_COLORS[3])
    sx, sy = m.start_positions[1]
    x, y = int((sx + 1.5) * sc), int((sy + 1.5) * sc)
    assert tuple(s2.get_at((x + r - 2, y)))[:3] == tuple(data.PLAYER_COLORS[1])


@pytest.mark.parametrize("size", list(MAP_SIZES))
def test_render_preview_works_for_every_size(size):
    m = GameMap.generate(1, size, max_players(size))
    for px in (64, 300):
        s = render_preview(m, px)
        assert s.get_size() == (px, px)
    # tiles in their colours: a mountain-free open sand patch is sand-coloured-ish
    s = render_preview(m, m.width, num_players=0)
    from wasteland.terrain import MINIMAP_COLORS
    i = next(i for i, t in enumerate(m.tiles) if t == WATER)
    c = s.get_at((i % m.width, i // m.width))
    w = MINIMAP_COLORS[WATER]
    assert all(abs(c[k] - w[k]) <= 20 for k in range(3))


def test_preview_cache_delivers_maps():
    cache = PreviewCache()
    key = cache.request(21, "medium", 3, "mid", "mountain")
    assert key == make_key(21, 96, 3, "mid", "mountain")
    m = cache.wait(key, 20)
    assert m is not None and not cache.pending(key) and cache.error(key) is None
    from wasteland.mapgen import GENERATOR_VERSION
    ref = GameMap.generate(21, "medium", 3, map_type="mountain", generator=GENERATOR_VERSION)
    assert m.tiles == ref.tiles and m.start_positions == ref.start_positions
    assert cache.get(key) is m
    # cached: a new request reuses it, no second generation
    n = cache.generated
    assert cache.request(21, 96, 3, "mid", "mountain") == key
    assert not cache.pending(key) and cache.generated == n
    s = cache.surface(key, 200)
    assert s.get_size() == (200, 200) and cache.surface(key, 200) is s
    assert cache.surface(make_key(1, 64, 2), 200) is None


def test_preview_cache_runs_one_at_a_time_and_drops_superseded_requests():
    gate = threading.Event()
    started = []
    running = []
    peak = []

    def slow(key):
        running.append(key)
        peak.append(len(running))
        started.append(key)
        gate.wait(10)
        running.remove(key)
        return GameMap.generate(key[0], key[1], key[2], resources=key[3], map_type=key[4])

    cache = PreviewCache(max_maps=2, generate=slow)
    k1 = cache.request(1, "small", 2)
    k2 = cache.request(2, "small", 2)
    k3 = cache.request(3, "small", 2)
    assert cache.pending(k1) and cache.pending(k3)
    assert not cache.pending(k2)                 # superseded by k3 while k1 ran
    assert cache.get(k1) is None
    gate.set()
    assert cache.wait(k3, 20) is not None
    assert cache.get(k1) is not None and cache.get(k2) is None
    assert started == [k1, k3] and max(peak) == 1
    assert not cache.busy()
    # LRU of max_maps (k1 was used last above, so k3 goes)
    k4 = cache.request(4, "small", 2)
    assert cache.wait(k4, 20) is not None
    assert cache.get(k3) is None and cache.get(k1) is not None


def test_preview_cache_going_back_to_the_running_or_a_cached_map_drops_the_queue():
    gate = threading.Event()
    started = []

    def slow(key):
        started.append(key)
        gate.wait(10)
        return GameMap.generate(key[0], key[1], key[2])

    cache = PreviewCache(generate=slow)
    a = cache.request(1, "small", 2)
    b = cache.request(2, "small", 2)             # queued behind a
    assert cache.pending(b)
    assert cache.request(1, "small", 2) == a     # back to a, which is running
    assert not cache.pending(b) and cache.pending(a)
    gate.set()
    assert cache.wait(a, 20) is not None
    assert not cache.busy() and started == [a] and cache.get(b) is None
    # the same for a map that is already cached
    gate.clear()
    c = cache.request(3, "small", 2)
    d = cache.request(4, "small", 2)             # queued behind c
    assert cache.request(1, "small", 2) == a     # cached: shown at once
    assert not cache.pending(d) and cache.pending(c)
    gate.set()
    assert cache.wait(c, 20) is not None
    assert not cache.busy() and started == [a, c] and cache.get(d) is None


def test_preview_cache_never_raises_into_the_ui():
    def broken(key):
        raise ValueError("boom")

    cache = PreviewCache(generate=broken)
    key = cache.request(1, "small", 2)
    assert cache.wait(key, 5) is None
    assert cache.get(key) is None and not cache.pending(key)
    assert "boom" in cache.error(key)
    assert cache.surface(key, 100) is None
    # asking again retries
    cache._generate = lambda k: GameMap.generate(k[0], k[1], k[2])
    cache.request(1, "small", 2)
    assert cache.wait(key, 20) is not None and cache.error(key) is None


def test_caption_and_key_normalisation():
    assert caption("giant", "mountain", 6) == "Giant 196x196 - Mountain - 6 players"
    assert caption(64, "open", 2) == "Small 64x64 - Open land - 2 players"
    assert make_key(5, "giant", 9, "lots", "lava") == (5, 196, 6, "mid", "mixed")
