"""Section 45: plateaus (high ground) in the map generator (generator 4).

A plateau is raised ground (``GameMap.levels`` 1, sometimes a level-2 tier on
top) ringed by a one-tile CLIFF rim and reached by RAMP tiles.  Guarantees
(CONTRACT 3 decision 2): invariant I1 (two 8-adjacent passable tiles share a
level unless one is a ramp), ramps at least 2 wide with a passable foot one
level down, every plateau top reachable, starts / home fields / oil / barrels
on level 0 and never on a cliff or ramp, plateaus far from the starts and the
map centre, symmetric groups (exact for 1, 2, 4 players), generators 1 and 2
unchanged.  ``GameMap.ground_z / project / unproject / lift_px`` map ground
points to the raised view and back."""
import functools
import hashlib
import math
import random
import time
from collections import deque

import pytest

from wasteland.mapgen import (BRIDGE, CLIFF, DIRT, GENERATOR_VERSION, LEVEL_LIFT, LEVEL_Z,
                              MAX_LIFT, MOUNTAIN, OIL, PASSABLE_TILES, PLATEAU_CENTRE_KEEP,
                              PLATEAU_START_KEEP, RAMP, RAMP_E, RAMP_N, RAMP_S, RAMP_W, ROAD,
                              ROCK, WATER, GameMap, _Generator)
from wasteland.settings import HEIGHT_SCALE, TILE
from test_v24_mapgen import (_check_home_paths, _check_start_guarantees, _components, _digest,
                             _main)
from test_v30_water_map import _check_bridges, _without_bridges

_CLIMB = {RAMP_N: (0, -1), RAMP_E: (1, 0), RAMP_S: (0, 1), RAMP_W: (-1, 0)}


@functools.lru_cache(maxsize=None)
def _gen(seed, size, np_=2, map_type="mixed", water="normal", generator=4):
    return GameMap.generate(seed, size, np_, map_type=map_type, water=water,
                            generator=generator)


def _levels_key(m):
    return hashlib.md5(bytes(m.levels) + bytes(m.ramps)).hexdigest()[:16]


#: maps covering every size, 1-6 players, every map type and both waters
CASES = [
    (1, "small", 1, "mixed", "normal"), (2, "small", 2, "mountain", "high"),
    (3, "medium", 2, "open", "normal"), (4, "medium", 3, "mixed", "high"),
    (5, "medium", 4, "mountain", "normal"), (6, "large", 4, "open", "high"),
    (7, "large", 5, "mixed", "normal"), (8, "large", 6, "mountain", "high"),
    (9, "huge", 2, "mixed", "high"), (10, "huge", 3, "open", "normal"),
    (11, "huge", 6, "mountain", "normal"), (12, "giant", 4, "mixed", "normal"),
    (13, "giant", 5, "open", "high"), (14, "giant", 2, "mountain", "normal"),
]


def _check_i1(m):
    """Invariant I1 (8-adjacency)."""
    n, t, lv = m.width, m.tiles, m.levels
    bad = []
    for y in range(n):
        for x in range(n):
            i = y * n + x
            if t[i] not in PASSABLE_TILES:
                continue
            for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
                xx, yy = x + dx, y + dy
                if 0 <= xx < n and 0 <= yy < n:
                    j = yy * n + xx
                    if (t[j] in PASSABLE_TILES and lv[i] != lv[j]
                            and t[i] != RAMP and t[j] != RAMP):
                        bad.append((x, y, xx, yy))
    assert not bad, bad[:5]


def _check_structure(m):
    """Levels only on plateau tiles, ramp directions only on ramps, every
    ramp has a passable non-ramp foot one level down and top ground of its
    level behind it, runs of ramps at least 2 wide."""
    n, t, lv, rp = m.width, m.tiles, m.levels, m.ramps
    for i in range(n * n):
        if t[i] == CLIFF:
            assert 1 <= lv[i] <= 2
        if t[i] == RAMP:
            assert 1 <= lv[i] <= 2 and rp[i] in _CLIMB
        else:
            assert rp[i] == 0
        if t[i] in (WATER, BRIDGE, OIL):
            assert lv[i] == 0
    for i in range(n * n):
        if t[i] != RAMP:
            continue
        x, y = i % n, i // n
        dx, dy = _CLIMB[rp[i]]
        foot, inner = (y - dy) * n + x - dx, (y + dy) * n + x + dx
        assert t[foot] in PASSABLE_TILES and t[foot] != RAMP and lv[foot] == lv[i] - 1, (x, y)
        assert t[inner] in PASSABLE_TILES and t[inner] != RAMP and lv[inner] == lv[i], (x, y)
        # a run: a neighbour across the climb direction is a ramp of the same kind
        side = [(y + sx) * n + x + sy for sx, sy in ((dx, dy), (-dx, -dy))]
        assert any(t[j] == RAMP and rp[j] == rp[i] and lv[j] == lv[i] for j in side), (x, y)


def _plateaus(m):
    """8-connected areas of raised tiles: [(tiles, level-1 ramp tiles)]."""
    n, lv = m.width, m.levels
    seen = set()
    out = []
    for s in range(n * n):
        if not lv[s] or s in seen:
            continue
        comp, q = [s], deque([s])
        seen.add(s)
        while q:
            i = q.popleft()
            x, y = i % n, i // n
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    j = (y + dy) * n + x + dx
                    if 0 <= x + dx < n and 0 <= y + dy < n and lv[j] and j not in seen:
                        seen.add(j)
                        comp.append(j)
                        q.append(j)
        out.append((comp, [i for i in comp if m.tiles[i] == RAMP and lv[i] == 1]))
    return out


def _check_plateau_rules(m):
    n, t, lv = m.width, m.tiles, m.levels
    comps = _components(m)
    main = set(_main(m, comps))
    c = n / 2.0
    starts = [(sx + 1.5, sy + 1.5) for sx, sy in m.start_positions]
    for i in range(n * n):
        if not lv[i]:
            continue
        x, y = i % n, i // n
        if t[i] in PASSABLE_TILES:
            assert i in main, f"plateau tile {x},{y} unreachable"
        assert min(math.hypot(x + 0.5 - a, y + 0.5 - b) for a, b in starts) >= PLATEAU_START_KEEP
        assert math.hypot(x + 0.5 - c, y + 0.5 - c) >= PLATEAU_CENTRE_KEEP
        assert 5 <= x < n - 5 and 5 <= y < n - 5
    for comp, ramps in _plateaus(m):
        # 2 or 3 ramps (2-3 tiles each) on a level-1 plateau
        assert len(ramps) >= 4, (len(comp), len(ramps))
        top = [i for i in comp if lv[i] == 1 and t[i] not in (CLIFF, RAMP)]
        assert len(top) >= 12
    for sx, sy in m.start_positions:
        assert not any(lv[y * n + x] for y in range(sy - 6, sy + 9) for x in range(sx - 6, sx + 9))
    for f in m.oil_fields:
        assert not any(lv[y * n + x] for x, y in f.tiles)
    for bx, by, _oil in m.barrels:
        assert m.tiles[by * n + bx] not in (CLIFF, RAMP)
        assert not lv[by * n + bx], (bx, by)


# ---------------------------------------------------------------------------
# generators 1 and 2 stay flat
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("generator", [1, 2, 3])
def test_old_generators_have_no_plateaus(generator):
    for seed, size, np_, mt, water in ((1, "small", 2, "mixed", "normal"),
                                       (2, "large", 3, "mountain", "high"),
                                       (3, "giant", 4, "open", "high")):
        m = _gen(seed, size, np_, mt, water, generator)
        assert m.generator == generator and not m.has_levels
        assert not any(m.levels) and not any(m.ramps)
        assert CLIFF not in m.tiles and RAMP not in m.tiles
        assert m.combat_levels() is None
        assert m.ground_z(100.0, 100.0) == 0.0 and m.lift_px(100.0, 100.0) == 0
        assert m.project(123.5, 77.0) == (123.5, 77.0) == m.unproject(123.5, 77.0)


def test_new_games_use_generator_3():
    assert GENERATOR_VERSION >= 4
    m = _gen(3, "medium", 2, generator=GENERATOR_VERSION)
    assert m.generator == GENERATOR_VERSION and m.to_dict()["generator"] == GENERATOR_VERSION


# ---------------------------------------------------------------------------
# generator 4: determinism and pins
# ---------------------------------------------------------------------------

def test_generator_3_is_deterministic():
    a = GameMap.generate(21, "large", 3, map_type="mixed", water="high", generator=4)
    b = GameMap.generate(21, "large", 3, map_type="mixed", water="high", generator=4)
    assert _digest(a) == _digest(b)
    assert a.levels == b.levels and a.ramps == b.ramps and a.has_levels
    c = GameMap.generate(22, "large", 3, map_type="mixed", water="high", generator=4)
    assert c.levels != a.levels


#: generator 4 maps recorded when it was introduced: (seed, size, players,
#: map type, water, tile md5, rest md5, levels+ramps md5).  A change here
#: changes the maps of saved generator 4 games (they regenerate from the seed).
#: (Re-pinned once before release: barrels moved off plateau tops; the two
#: "high" maps again when generator 4 got its water layouts: they are now
#: "radial" and "lake", see test_v35_water_layouts_map for the "ring" pins;
#: all of them once more when main's 2x2 oil fields (generator 3) came in;
#: the giant "lake" map's fields once more for section 48: it got 6 offshore
#: oil fields, its tiles are unchanged; both "high" maps again for section
#: 42's offshore basins: every river course of a high-water map gets an open
#: basin so that offshore fields are placed by design; the "high" maps' field
#: digests once more for section 55: offshore fields hold twice the oil.)
GEN3 = [
    (1, "medium", 2, "mixed", "normal", "739a1fa62f4fe4df67b38e5ad043dcf4",
     "baf4283f230cdad6", "5116c0979f37f8bc"),
    (2, "large", 3, "open", "high", "85693daba23ada37e9c83251c1f8d663",
     "f174d2309b51ec50", "b3375a935003653c"),
    (3, "huge", 4, "mountain", "normal", "f9b7c01f75a2252b4b15a7ea3c3be087",
     "dfa27588d55dda2e", "55db52683155d0a6"),
    (4, "giant", 6, "mixed", "high", "ec2e1428e5207b682a2bae0f4e24b233",
     "a3aaeef270120aba", "58b27ded8388d6be"),
]


@pytest.mark.parametrize("case", GEN3)
def test_generator_3_maps_are_pinned(case):
    seed, size, np_, mt, water, tiles, rest, levels = case
    m = _gen(seed, size, np_, mt, water)
    assert (_digest(m), _levels_key(m)) == ((tiles, rest), levels)


def test_generator_3_keeps_the_starts_of_generator_2():
    """The plateaus have their own random stream: same noise, starts and
    rivers as generator 2."""
    for seed, size, np_, mt, water in ((3, "medium", 2, "mixed", "normal"),
                                       (6, "large", 5, "open", "normal"),
                                       (9, "giant", 4, "mountain", "normal")):
        g2 = _gen(seed, size, np_, mt, water, 2)
        g3 = _gen(seed, size, np_, mt, water)
        assert g3.start_positions == g2.start_positions
        assert g3.has_levels


def test_map_dict_round_trip_regenerates_the_plateaus():
    m = _gen(17, "large", 5, "open", "high")
    d = m.to_dict()
    assert d["generator"] == 4
    r = GameMap.from_dict(d)
    assert r.generator == 4 and r.tiles == m.tiles and r.levels == m.levels
    assert r.ramps == m.ramps and r.heights == m.heights


# ---------------------------------------------------------------------------
# generator 4: invariants over many maps
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed,size,np_,map_type,water", CASES)
def test_plateau_invariants(seed, size, np_, map_type, water):
    m = _gen(seed, size, np_, map_type, water)
    _check_i1(m)
    _check_structure(m)
    _check_plateau_rules(m)
    _check_start_guarantees(m)
    _check_home_paths(m)
    _check_home_paths(_without_bridges(m))
    _check_bridges(m)


@pytest.mark.parametrize("seed,size,np_", [(2136, 128, 4), (4935, 96, 3)])
def test_barrels_stay_off_plateau_tops(seed, size, np_):
    """Barrels lie on level 0 only (these maps once put several on top)."""
    m = GameMap.generate(seed, size, np_, generator=4)
    n = m.width
    assert m.has_levels and m.barrels
    assert [(x, y) for x, y, _o in m.barrels if m.levels[y * n + x]] == []


def test_plateaus_are_common_and_sometimes_two_tiered():
    shares, tiers = [], 0
    for seed, size, np_, mt, water in CASES:
        m = _gen(seed, size, np_, mt, water)
        if water == "normal":
            shares.append(sum(1 for v in m.levels if v) / len(m.levels))
        tiers += any(v == 2 for v in m.levels)
        assert m.has_levels == any(m.levels)
    assert sum(shares) / len(shares) >= 0.04, shares
    assert min(shares) > 0.0, shares
    assert tiers >= 2


@pytest.mark.parametrize("seed,size,np_", [(1, "small", 1), (3, "medium", 2), (5, "medium", 4),
                                           (12, "giant", 4), (14, "giant", 2)])
def test_plateaus_are_exact_copies_for_corner_starts(seed, size, np_):
    """1-2 players: point mirror; 4 players: quarter turns (fair)."""
    for mt, water in (("mixed", "normal"), ("open", "high")):
        m = _gen(seed, size, np_, mt, water)
        n = m.width
        step = 2 if np_ in (1, 2) else 1
        for y in range(n):
            for x in range(n):
                xx, yy = x, y
                for _ in range(step):
                    xx, yy = n - 1 - yy, xx
                a, b = y * n + x, yy * n + xx
                assert m.levels[a] == m.levels[b]
                assert (m.tiles[a] == CLIFF) == (m.tiles[b] == CLIFF)
                assert (m.tiles[a] == RAMP) == (m.tiles[b] == RAMP)


@pytest.mark.parametrize("seed,size,np_,water", [(7, "large", 5, "normal"), (2, "large", 6, "high"),
                                                 (10, "huge", 3, "normal"), (4, "giant", 6, "high")])
def test_plateaus_are_rotated_copies_for_ring_starts(seed, size, np_, water):
    """A ring of starts: one plateau per start in every group (rotated
    copies, each shifted at most 3 tiles to dodge a river), as close to
    every start."""
    m = _gen(seed, size, np_, "mixed", water)
    n = m.width
    comps = _plateaus(m)
    assert comps and len(comps) % np_ == 0
    centres = [(sum(i % n for i in t) / len(t), sum(i // n for i in t) / len(t)) for t, _r in comps]
    near = sorted(min(math.hypot(x - sx - 1.5, y - sy - 1.5) for x, y in centres)
                  for sx, sy in m.start_positions)
    assert near[-1] - near[0] <= 6.0, near
    sizes = sorted(len(t) for t, _r in comps)
    assert sizes[0] >= 0.6 * sizes[-1] or len({len(t) for t, _r in comps}) > 1


@pytest.mark.parametrize("seed,size,np_", [(100, "medium", 4), (101, "medium", 4),
                                           (104, "medium", 4), (102, "small", 2),
                                           (106, "small", 2), (100, "large", 6)])
def test_high_water_maps_still_get_plateaus(seed, size, np_):
    """High water leaves little room between the rivers: when the first
    pass places (almost) nothing, a second pass of small plateaus does (these
    maps once had none).  Still symmetric and within every plateau rule."""
    m = _gen(seed, size, np_, "mixed", "high")
    assert m.has_levels and _plateaus(m)
    _check_i1(m)
    _check_structure(m)
    _check_plateau_rules(m)
    _check_start_guarantees(m)
    _check_home_paths(m)
    n = m.width
    if np_ in (2, 4):
        step = 2 if np_ == 2 else 1
        for y in range(n):
            for x in range(n):
                xx, yy = x, y
                for _ in range(step):
                    xx, yy = n - 1 - yy, xx
                assert m.levels[y * n + x] == m.levels[yy * n + xx]
    else:
        assert len(_plateaus(m)) % np_ == 0


def test_cliffs_get_rock_heights_and_ramps_dirt_heights():
    """compute_heights: a cliff rim is shaded like rock (not like a road,
    which made a dark band round every plateau)."""
    m = _gen(14, "giant", 2, "mountain", "normal")
    n = m.width
    cliff = [m.heights[i] for i in range(n * n) if m.tiles[i] == CLIFF]
    road = [m.heights[i] for i in range(n * n) if m.tiles[i] == ROAD]
    rock = [m.heights[i] for i in range(n * n) if m.tiles[i] == ROCK]
    assert min(cliff) >= 2.0
    assert sum(cliff) / len(cliff) > sum(road) / len(road)
    assert abs(sum(cliff) / len(cliff) - sum(rock) / len(rock)) < 4.0


def test_a_carve_never_opens_a_cliff():
    """Generator 2+ connectivity carving goes round a plateau rim (through
    mountains if need be), never through it."""
    m = GameMap(24, 24, 1)
    m.tiles[:] = bytes([MOUNTAIN]) * (24 * 24)
    g = _Generator(m, random.Random(1), 2, generator=4)
    g.keep_water = bytearray(24 * 24)
    n = 24
    # a plateau top (dirt) at x 10..13, y 4..19 inside a cliff rim, the goal
    # area left of it, the source right of it
    for y in range(3, 21):
        for x in range(9, 15):
            m.tiles[y * n + x] = CLIFF if x in (9, 14) or y in (3, 20) else DIRT
    for y in range(2, 22):
        m.tiles[y * n + 4] = DIRT
    path = g._carve(lambda i: i % n == 4 and 2 <= i // n < 22, [12 * n + 18])
    assert path and all(m.tiles[i] != CLIFF for i in path)
    assert sum(1 for v in m.tiles if v == CLIFF) == 2 * 18 + 2 * 4
    assert all(m.tiles[i] in PASSABLE_TILES for i in path)


@pytest.mark.parametrize("args", [(5, 6, "mountain", "high"), (13, 2, "mixed", "normal"),
                                  (7, 3, "open", "high"), (2, 4, "mixed", "normal")])
def test_giant_generator_3_generation_time(args):
    t = time.perf_counter()
    GameMap.generate(args[0], "giant", args[1], map_type=args[2], water=args[3], generator=4)
    assert time.perf_counter() - t < 2.0, args


# ---------------------------------------------------------------------------
# heights and screen projection
# ---------------------------------------------------------------------------

def test_ground_z_lift_and_ramps():
    m = _gen(14, "giant", 2, "mountain", "normal")
    n = m.width
    assert LEVEL_LIFT == LEVEL_Z * HEIGHT_SCALE and MAX_LIFT <= TILE
    seen = set()
    for i in range(n * n):
        tx, ty = i % n, i // n
        cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
        lv = m.levels[i]
        if m.tiles[i] == RAMP:
            d = m.ramps[i]
            dx, dy = _CLIMB[d]
            # the foot edge is one level down, the top edge at the level
            fx, fy = cx - dx * TILE * 0.5, cy - dy * TILE * 0.5
            ux, uy = cx + dx * TILE * 0.5 - (dx > 0) * 1e-6, cy + dy * TILE * 0.5 - (dy > 0) * 1e-6
            assert m.ground_z(fx, fy) == pytest.approx(LEVEL_Z * (lv - 1), abs=1e-3)
            assert m.ground_z(ux, uy) == pytest.approx(LEVEL_Z * lv, abs=1e-3)
            assert m.ground_z(cx, cy) == pytest.approx(LEVEL_Z * (lv - 0.5))
            seen.add("ramp")
        else:
            assert m.ground_z(cx, cy) == LEVEL_Z * lv
            assert m.lift_px(cx, cy) == round(LEVEL_LIFT * lv)
            seen.add(lv)
    assert seen >= {0, 1, "ramp"}
    assert m.ground_z(-5.0, 10.0) == 0.0 and m.ground_z(n * TILE + 3, 10.0) == 0.0


def test_project_unproject_round_trip():
    m = _gen(12, "giant", 4, "mixed", "normal")
    n = m.width
    rng = random.Random(5)
    pts = [(rng.uniform(0, n * TILE), rng.uniform(0, n * TILE)) for _ in range(6000)]
    # plus points on every ramp tile and plateau rim
    for i in range(n * n):
        if m.tiles[i] in (RAMP, CLIFF) or (m.levels[i] and i % 7 == 0):
            tx, ty = i % n, i // n
            pts += [((tx + rng.random()) * TILE, (ty + rng.random()) * TILE) for _ in range(3)]
    hidden = 0
    for x, y in pts:
        vx, vy = m.project(x, y)
        assert vx == x and vy == pytest.approx(y - m.ground_z(x, y) * HEIGHT_SCALE)
        gx, gy = m.unproject(vx, vy)
        # the front-most ground point under that view point
        assert gx == x and gy >= y - 1e-6
        px, py = m.project(gx, gy)
        assert px == pytest.approx(vx) and py == pytest.approx(vy, abs=1e-6)
        hidden += gy > y + 1e-6
    # only points hidden behind a raised rim / top differ
    assert hidden < 0.02 * len(pts)
    # a level-1 plateau top away from the rim: exact
    tops = [i for i in range(n * n) if m.levels[i] == 1 and m.tiles[i] not in (CLIFF, RAMP)
            and all(m.levels[i + d] == 1 and m.tiles[i + d] not in (CLIFF, RAMP)
                    for d in (n, 2 * n, -1, 1))]
    assert tops
    for i in tops[:200]:
        x, y = (i % n + 0.3) * TILE, (i // n + 0.6) * TILE
        assert m.unproject(*m.project(x, y)) == pytest.approx((x, y))


def test_unproject_on_a_cliff_face_gives_its_foot():
    m = _gen(12, "giant", 4, "mixed", "normal")
    n = m.width
    faces = 0
    for i in range(n * n):
        tx, ty = i % n, i // n
        if m.tiles[i] == CLIFF and m.levels[i] == 1 and ty + 1 < n and m.levels[i + n] == 0:
            # a pixel of the wall drawn below the raised rim
            vx, vy = (tx + 0.5) * TILE, (ty + 1) * TILE - LEVEL_LIFT / 2
            assert m.unproject(vx, vy) == (vx, float((ty + 1) * TILE))
            faces += 1
    assert faces > 20


def test_combat_levels_count_a_ramp_as_its_lower_level():
    m = _gen(14, "giant", 2, "mountain", "normal")
    cl = m.combat_levels()
    n = m.width
    for i in range(n * n):
        want = m.levels[i] - 1 if m.tiles[i] == RAMP else m.levels[i]
        assert cl[i] == want
        assert m.combat_level(i % n, i // n) == want
