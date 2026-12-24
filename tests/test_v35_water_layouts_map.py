"""Section 47: water layouts, "lakes" and "islands" (map generator 4).

Generator 3 picks a water layout per seed (``GameMap.water_layout``, from
its own "wasteland-water3" stream): High water is "ring" (generator 2's
network, byte for byte), "radial", "lake" or "bands"; the generator-3-only
levels "lakes" (great lakes nothing bridges, fords or shoots across; every
start joined by land with every bridge down) and "islands" (one island per
player, islands at least ``ISLAND_GAP`` apart, the same oil on every player
island, no railways) have layouts of their own.  Older generators play
"lakes" / "islands" as "normal".  The layout, ``deep``, ``island_of`` and
``islands`` are derived from the seed (never saved)."""
import functools
import hashlib
import math
import time
from collections import Counter

import pytest

from wasteland.mapgen import (BRIDGE, CLIFF, GENERATOR_VERSION, ISLAND_GAP, ISLAND_MIN_AREA,
                              NO_PLANT_LAYOUTS, PLATEAU_SEA_KEEP, RAMP, SEA_HALF, WATER,
                              WATER_LAYOUTS, GameMap, Island)
from wasteland.settings import WATER_GEN3, WATER_LEVELS, WATER_NAMES, WATER_SUMMARY
from test_v24_mapgen import (_check_home_paths, _check_start_guarantees, _components, _digest,
                             _field_centre)
from test_v30_water_map import _check_bridges, _without_bridges


@functools.lru_cache(maxsize=None)
def _gen(seed, size, np_=2, map_type="mixed", water="normal", generator=4):
    return GameMap.generate(seed, size, np_, map_type=map_type, water=water,
                            generator=generator)


def _levels_key(m):
    return hashlib.md5(bytes(m.levels) + bytes(m.ramps)).hexdigest()[:16]


# ---------------------------------------------------------------------------
# checks (also used by the scratch sweeps)
# ---------------------------------------------------------------------------

def _water_share(m):
    return sum(1 for v in m.tiles if v in (WATER, BRIDGE)) / len(m.tiles)


def _check_deep(m, bridged=False):
    """Deep water stays water (never forded or dried); no bridge deck touches
    it unless ``bridged`` (high water: the river network is deep water
    between its bridges)."""
    n, t, deep = m.width, m.tiles, m.deep
    assert len(deep) == n * n
    for i in range(n * n):
        if deep[i]:
            assert t[i] == WATER, (i % n, i // n)
    if bridged:
        return
    for b in m.bridges:
        for x, y in b.tiles:
            for xx, yy in ((x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= xx < n and 0 <= yy < n:
                    assert not deep[yy * n + xx], (b, xx, yy)


def _near_deep(m, r):
    """1 = within ``r`` tiles (Chebyshev) of deep water."""
    n = m.width
    rows = bytearray(n * n)
    for y in range(n):
        row = m.deep[y * n:(y + 1) * n]
        for x in range(n):
            if any(row[max(0, x - r):x + r + 1]):
                rows[y * n + x] = 1
    out = bytearray(n * n)
    for x in range(n):
        col = rows[x::n]
        for y in range(n):
            if any(col[max(0, y - r):y + r + 1]):
                out[y * n + x] = 1
    return out


def _check_plateau_keep(m):
    """No plateau tile (top, rim or ramp) within PLATEAU_SEA_KEEP of deep water."""
    near = _near_deep(m, PLATEAU_SEA_KEEP)
    for i, v in enumerate(m.tiles):
        if m.levels[i] or v in (CLIFF, RAMP):
            assert not near[i], (i % m.width, i // m.width)


def _deep_cover(m, slack=1.42):
    """Share of the deep tiles covered by a "fat" disc: centred on a deep
    tile c (outside the map counts as deep water) whose nearest land tile
    centre is R(c) >= SEA_HALF - 0.75 away, covering the tiles within R(c) +
    ``slack`` (tile rounding of the stamped discs).  R by a two-pass vector
    distance transform (8SSEDT) on the padded map."""
    n, deep = m.width, m.deep
    P = int(SEA_HALF) + 4
    N = n + 2 * P
    big = 1 << 20
    vx = [big] * (N * N)
    vy = [big] * (N * N)
    for y in range(n):
        for x in range(n):
            if not deep[y * n + x]:
                vx[(y + P) * N + x + P] = 0
                vy[(y + P) * N + x + P] = 0

    def relax(i, j, ox, oy):
        ax, ay = vx[j] + ox, vy[j] + oy
        if ax * ax + ay * ay < vx[i] * vx[i] + vy[i] * vy[i]:
            vx[i], vy[i] = ax, ay

    for y in range(N):
        for x in range(N):
            i = y * N + x
            if x > 0:
                relax(i, i - 1, 1, 0)
            if y > 0:
                relax(i, i - N, 0, 1)
                if x > 0:
                    relax(i, i - N - 1, 1, 1)
                if x < N - 1:
                    relax(i, i - N + 1, -1, 1)
        for x in range(N - 2, -1, -1):
            relax(y * N + x, y * N + x + 1, -1, 0)
    for y in range(N - 1, -1, -1):
        for x in range(N - 1, -1, -1):
            i = y * N + x
            if x < N - 1:
                relax(i, i + 1, -1, 0)
            if y < N - 1:
                relax(i, i + N, 0, -1)
                if x < N - 1:
                    relax(i, i + N + 1, -1, -1)
                if x > 0:
                    relax(i, i + N - 1, 1, -1)
        for x in range(1, N):
            relax(y * N + x, y * N + x - 1, 1, 0)
    cover = bytearray(n * n)
    for i in range(N * N):
        R = math.hypot(vx[i], vy[i])
        if R < SEA_HALF - 0.75 or R >= big:
            continue
        cx, cy = i % N - P, i // N - P
        rr = R + slack
        for y in range(max(0, int(cy - rr)), min(n, int(cy + rr) + 1)):
            w = rr * rr - (y - cy) ** 2
            if w < 0:
                continue
            w = math.sqrt(w)
            x0, x1 = max(0, math.ceil(cx - w)), min(n - 1, math.floor(cx + w))
            if x0 <= x1:
                cover[y * n + x0:y * n + x1 + 1] = b"\x01" * (x1 - x0 + 1)
    tot = sum(deep)
    return sum(1 for i in range(n * n) if deep[i] and cover[i]) / max(1, tot)


def _land_regions(m):
    """4-connected areas of the tiles that are not deep water (independent
    of ``island_of``): (label per tile or -1, sizes)."""
    n, deep = m.width, m.deep
    lab = [-1] * (n * n)
    sizes = []
    for s in range(n * n):
        if deep[s] or lab[s] >= 0:
            continue
        ci = len(sizes)
        lab[s] = ci
        st = [s]
        k = 0
        while st:
            i = st.pop()
            k += 1
            x, y = i % n, i // n
            for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
                if ok and not deep[j] and lab[j] < 0:
                    lab[j] = ci
                    st.append(j)
        sizes.append(k)
    return lab, sizes


def _min_gap(m, lab):
    """Least tile-centre distance between land of two different areas (the
    closest pair always lies on tiles next to deep water)."""
    n, deep = m.width, m.deep
    coast = []
    for i in range(n * n):
        if lab[i] < 0:
            continue
        x, y = i % n, i // n
        if any(ok and deep[j] for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0),
                                            (i + n, y < n - 1))):
            coast.append((x, y, lab[i]))
    cell = ISLAND_GAP + 2
    grid = {}
    for p in coast:
        grid.setdefault((p[0] // cell, p[1] // cell), []).append(p)
    best = 1e9
    for (gx, gy), pts in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for u, v, cj in grid.get((gx + dx, gy + dy), ()):
                    for x, y, ci in pts:
                        if ci != cj:
                            best = min(best, math.hypot(x - u, y - v))
    return best


def _check_start_areas(m):
    """The start rules of ``_check_start_guarantees`` that do not need one
    landmass (islands: every start on its own)."""
    n = m.width
    for (sx, sy) in m.start_positions:
        assert sx >= 6 and sy >= 6 and sx + 3 <= n - 6 and sy + 3 <= n - 6
        assert all(m.buildable(x, y) for y in range(sy, sy + 3) for x in range(sx, sx + 3))
        cx, cy = sx + 1, sy + 1
        area = [(x, y) for y in range(cy - 5, cy + 5) for x in range(cx - 5, cx + 5)]
        assert sum(1 for x, y in area if m.buildable(x, y)) >= 0.85 * len(area)
        near = [f for f in m.oil_fields
                if 6 <= math.hypot(_field_centre(f)[0] - sx - 1.5, _field_centre(f)[1] - sy - 1.5)
                <= 14 and f.rig_spots]
        assert len(near) >= 2
    for k, f in enumerate(m.oil_fields):
        assert f.id == k and f.rig_spots


def _check_lakes(m):
    n = m.width
    assert m.water == "lakes" and m.water_layout in WATER_LAYOUTS["lakes"]
    assert m.island_of is None and m.islands == [] and m.island_at(5, 5) == -1
    assert any(m.deep)
    _check_deep(m)
    _check_bridges(m)
    _check_plateau_keep(m)
    # every start joined by land with every bridge down, fields with them up
    nb = _without_bridges(m)
    comp_of = {}
    for ci, comp in enumerate(_components(nb)):
        for i in comp:
            comp_of[i] = ci
    assert len({comp_of.get((sy + 1) * n + sx + 1) for sx, sy in m.start_positions}) == 1
    _check_start_guarantees(m)
    _check_home_paths(nb)
    # no land area apart from the players' (smaller ones drown)
    lab, sizes = _land_regions(m)
    assert len(sizes) == 1
    assert _deep_cover(m) == 1.0
    plants = sum(1 for lm in m.landmarks if lm.kind == "nuclear")
    assert plants == (0 if m.water_layout in NO_PLANT_LAYOUTS else 1)


def _check_islands(m):
    n, t = m.width, m.tiles
    assert m.water == "islands" and m.water_layout in WATER_LAYOUTS["islands"]
    _check_deep(m)
    _check_bridges(m)
    _check_plateau_keep(m)
    _check_start_areas(m)
    _check_home_paths(_without_bridges(m))
    # island_of / islands match the land areas between the deep water
    lab, sizes = _land_regions(m)
    isl = m.island_of
    assert len(isl) == n * n and len(m.islands) == len(sizes)
    to_isl = {}
    for i in range(n * n):
        if t[i] == WATER:
            assert isl[i] == -1
        else:
            assert lab[i] >= 0 and isl[i] >= 0
            assert to_isl.setdefault(lab[i], isl[i]) == isl[i]
    assert len(set(to_isl.values())) == len(to_isl)
    for k, il in enumerate(m.islands):
        assert isinstance(il, Island) and il.id == k and il.neutral == (not il.starts)
        if il.neutral:
            assert il.area >= ISLAND_MIN_AREA
    home = [isl[(sy + 1) * n + sx + 1] for sx, sy in m.start_positions]
    assert -1 not in home and len(set(home)) == len(home), "one island per start"
    for p, j in enumerate(home):
        assert m.islands[j].starts == [p] and m.island_at(m.start_positions[p][0] + 1,
                                                          m.start_positions[p][1] + 1) == j
    # nothing shoots across: land of two islands >= ISLAND_GAP apart, and
    # foreign land far from every start
    assert _min_gap(m, lab) >= ISLAND_GAP
    for p, (sx, sy) in enumerate(m.start_positions):
        cx, cy = sx + 1.5, sy + 1.5
        for y in range(max(0, int(cy) - 26), min(n, int(cy) + 27)):
            for x in range(max(0, int(cx) - 26), min(n, int(cx) + 27)):
                j = isl[y * n + x]
                if j >= 0 and j != home[p]:
                    assert math.hypot(x + 0.5 - cx, y + 0.5 - cy) >= 25, (p, x, y)
    # every field, compound ring and barrel reachable on its own island
    comps = _components(m)
    comp_of = [-1] * (n * n)
    for ci, comp in enumerate(comps):
        for i in comp:
            comp_of[i] = ci
    anchor = {}
    for j in home:
        sx, sy = m.start_positions[m.islands[j].starts[0]]
        anchor[j] = comp_of[(sy + 1) * n + sx + 1]
    for il in m.islands:
        if il.id not in anchor:
            best = Counter(comp_of[i] for i in range(n * n) if isl[i] == il.id and comp_of[i] >= 0)
            anchor[il.id] = max(best.items(), key=lambda kv: (kv[1], -kv[0]))[0]

    def reached(x, y):
        i = y * n + x
        return isl[i] >= 0 and comp_of[i] == anchor[isl[i]]

    for f in m.land_fields():          # (offshore fields lie in open water, section 48)
        assert all(reached(x, y) for x, y in f.tiles), f
    for lm in m.landmarks:
        ring = [(x, y) for y in range(lm.ty - 1, lm.ty + lm.h + 1)
                for x in range(lm.tx - 1, lm.tx + lm.w + 1)
                if not (lm.tx <= x < lm.tx + lm.w and lm.ty <= y < lm.ty + lm.h)]
        assert all(reached(x, y) for x, y in ring), lm
    for bx, by, _o in m.barrels:
        assert reached(bx, by)
    # the same oil on every player island (home fields included), >= 3
    per = Counter(isl[f.tiles[0][1] * n + f.tiles[0][0]] for f in m.land_fields())
    counts = [per[j] for j in home]
    assert len(set(counts)) == 1 and counts[0] >= 3, counts
    for il in m.islands:
        assert sorted(il.fields) == sorted(f.id for f in m.land_fields()
                                           if isl[f.tiles[0][1] * n + f.tiles[0][0]] == il.id)
    # no railways; the plant only on a central island
    assert not any(m.rail) and not m.rails
    assert not any(lm.kind == "station" for lm in m.landmarks)
    plants = [lm for lm in m.landmarks if lm.kind == "nuclear"]
    assert len(plants) == (1 if m.water_layout in ("quad", "sectors") else 0)
    for lm in plants:
        cx, cy = lm.centre()
        j = isl[int(cy) * n + int(cx)]
        assert m.islands[j].neutral


def _river_group(m):
    """Copies per group of planned river crossings."""
    corner = m.num_players in (1, 2, 4)
    if m.water_layout == "bands":
        return 4 if m.num_players in (1, 2) else 2 * m.num_players
    return 4 if corner else m.num_players


def _check_high(m):
    assert m.water == "high" and m.water_layout in WATER_LAYOUTS["high"]
    assert m.island_of is None and m.islands == [] and any(m.deep)
    _check_deep(m, bridged=True)
    _check_bridges(m)
    _check_start_guarantees(m)
    _check_home_paths(_without_bridges(m))
    # (whole symmetry groups; a group that does not fit on every copy is
    # left out, rarely all of them: the connectivity pass links the banks)
    river = Counter(b.group for b in m.bridges if b.kind == "river")
    if m.generator < 8:
        assert sum(river.values()) % _river_group(m) == 0, (m.water_layout, river)
    else:
        # section 102: also the crossings of the routes between the bases, as many as bases in
        # a group (so two for two players); where a route meets a lake on one side of the map
        # only, that bridge is a group of its own
        k = 2 if m.num_players <= 2 else m.num_players
        assert -1 not in river
        assert all(c == 1 or c % k == 0 for c in river.values()), (m.water_layout, river)
    plants = sum(1 for lm in m.landmarks if lm.kind == "nuclear")
    assert plants == (0 if m.water_layout == "lake" else 1)
    # (up to 0.24: the offshore basins of section 48 add a little water; small generator 8
    # maps up to 0.26, as many as on generator 7, where 5 of the seeds 1 to 30 are over 0.24)
    assert 0.06 <= _water_share(m) <= (0.24 if m.generator < 8 else 0.265)


# ---------------------------------------------------------------------------
# settings, the generator gate, storage
# ---------------------------------------------------------------------------

def test_water_levels_and_names():
    assert WATER_LEVELS == ("normal", "high", "lakes", "islands")
    assert set(WATER_NAMES) == set(WATER_LEVELS)
    assert WATER_GEN3 == frozenset(("lakes", "islands"))
    assert set(WATER_SUMMARY) == {"high", "lakes", "islands"}
    assert set(WATER_LAYOUTS) == {"high", "lakes", "islands"}
    assert NO_PLANT_LAYOUTS < {lay for v in WATER_LAYOUTS.values() for lay in v}
    assert GENERATOR_VERSION >= 4


@pytest.mark.parametrize("water", ["lakes", "islands"])
@pytest.mark.parametrize("generator", [1, 2, 3])
def test_older_generators_play_lakes_and_islands_as_normal(water, generator):
    m = GameMap.generate(4, "small", 2, water=water, generator=generator)
    ref = GameMap.generate(4, "small", 2, water="normal", generator=generator)
    assert m.water == "normal" and m.water_layout == ""
    assert _digest(m) == _digest(ref)
    assert [b.tiles for b in m.bridges] == [b.tiles for b in ref.bridges]
    assert not any(m.deep) and m.island_of is None and m.islands == []
    assert m.to_dict().get("water", "normal") == "normal"


def test_layout_ids_on_older_generators_and_normal_water():
    assert _gen(4, "small", 2, water="high", generator=2).water_layout == "ring"
    assert _gen(4, "small", 2, water="normal", generator=2).water_layout == ""
    assert _gen(4, "small", 2, water="high", generator=1).water_layout == ""
    m = _gen(4, "small", 2, water="normal")
    assert m.water_layout == "" and not any(m.deep) and m.island_of is None


@pytest.mark.parametrize("args", [(6, "medium", 4, "mixed", "lakes"),
                                  (2, "medium", 4, "open", "islands")])
def test_map_dict_round_trip_regenerates_the_layout(args):
    m = _gen(*args)
    d = m.to_dict()
    assert d["water"] == args[4] and d["generator"] == 4     # (_gen pins generator 4)
    assert "water_layout" not in d and "deep" not in d and "islands" not in d
    r = GameMap.from_dict(d)
    assert r.tiles == m.tiles and r.water == m.water and r.water_layout == m.water_layout
    assert r.deep == m.deep and r.island_of == m.island_of
    key = lambda g: [(i.id, i.area, i.centre, i.starts, i.fields, i.neutral) for i in g.islands]
    assert key(r) == key(m)


# ---------------------------------------------------------------------------
# high water layouts
# ---------------------------------------------------------------------------

#: today's generator 4 "high" maps whose layout pick is "ring" (recorded
#: before the layouts were added: the ring layout is that map, byte for byte;
#: re-recorded with the 2x2 oil fields of generator 3+; the huge one again for
#: section 48: its group of mid-map fields moved, a generator 4 land field
#: never takes a 2x2 of water or an islet; all three again for section 48's
#: offshore basins: generator 4 digs an open basin on every river course of
#: a high-water map, the ring layout included, so that offshore oil fields
#: are placed by design - the ring network is otherwise generator 3's)
#: the second digest holds the oil fields: offshore ones carry OFFSHORE_RESERVE_MULT (x2) oil
RING = [
    (10, "medium", 2, "open", "adc019e9fac8cac2425494f2ac41ff58", "f7fc38b5a367474b",
     "58c8e5f68bfa3e73"),
    (6, "large", 4, "open", "b25ac1bc9ff8892c65621933dd6ef23c", "e4079893dd92ad8a",
     "b4abee87d8a2ad5e"),
    (7, "huge", 5, "mixed", "619211ddbd064b507bf8460d6b1dfc45", "e3600dae46a4c736",
     "7be2b9d79d906d07"),
]


@pytest.mark.parametrize("case", RING)
def test_the_ring_layout_is_the_old_high_water_map(case):
    seed, size, np_, mt, tiles, rest, levels = case
    m = _gen(seed, size, np_, mt, "high")
    assert m.water_layout == "ring"
    assert (_digest(m), _levels_key(m)) == ((tiles, rest), levels)


def _options(size, np_, water):
    from wasteland.mapgen import MAP_SIZES, _Generator
    import random
    n = MAP_SIZES[size]
    return _Generator(GameMap(n, n, 0), random.Random(0), np_, water=water,
                      generator=4).layout_options()


def test_layout_options():
    assert _options("small", 2, "high") == ["ring", "radial", "lake"]
    assert _options("medium", 2, "high") == ["ring", "radial", "lake", "bands"]
    assert _options("large", 5, "high") == ["ring", "radial", "lake"]
    assert _options("medium", 3, "high")[-1] == "bands"
    assert _options("small", 2, "islands") == ["split"]
    assert _options("medium", 2, "islands") == ["split", "quad"]
    assert _options("medium", 4, "islands") == ["quad", "cross"]
    assert _options("huge", 3, "islands") == ["sectors", "star"]
    assert _options("giant", 6, "islands") == ["sectors", "star"]
    # (cramped: more land per island without the central one)
    assert _options("medium", 3, "islands") == ["star"]
    assert _options("large", 5, "islands") == _options("large", 6, "islands") == ["star"]
    assert _options("large", 3, "islands") == ["sectors", "star"]


#: (seed, size, players, map type, layout): every layout of every level
#: appears (the pick is per seed: these seeds give these layouts)
HIGH = [(1, "small", 2, "mixed", "radial"), (2029, "small", 2, "open", "lake"),
        (5, "small", 2, "mixed", "ring"), (2057, "medium", 2, "mountain", "bands"),
        (2071, "medium", 3, "open", "bands"), (2085, "medium", 4, "mixed", "radial")]


@pytest.mark.parametrize("seed,size,np_,mt,layout", HIGH)
def test_high_water_layouts(seed, size, np_, mt, layout):
    m = _gen(seed, size, np_, mt, "high")
    assert m.water_layout == layout
    _check_high(m)
    assert any(b.kind == "river" for b in m.bridges)


# ---------------------------------------------------------------------------
# lakes
# ---------------------------------------------------------------------------

LAKES = [(2021, "small", 2, "mixed", "great"), (2049, "medium", 2, "open", "seas"),
         (2057, "medium", 2, "mountain", "inland_ring"), (2063, "medium", 3, "mixed", "great"),
         (2085, "medium", 4, "mixed", "seas"), (2147, "large", 5, "mixed", "seas")]


@pytest.mark.parametrize("seed,size,np_,mt,layout", LAKES)
def test_lakes(seed, size, np_, mt, layout):
    m = _gen(seed, size, np_, mt, "lakes")
    assert m.water_layout == layout
    _check_lakes(m)


def test_lakes_have_no_bridge_over_deep_water_and_rails_dodge_them():
    # (section 48: Lakes maps have bridged rivers too; no deck touches the
    # deep water, see _check_deep in _check_lakes)
    for case in LAKES:
        m = _gen(*case[:4], "lakes")
        assert any(b.kind == "river" for b in m.bridges)
        assert not any(m.rail[i] and m.deep[i] for i in range(len(m.deep)))


# ---------------------------------------------------------------------------
# islands
# ---------------------------------------------------------------------------

ISLANDS = [(2007, "small", 1, "open", "split"), (2021, "small", 2, "mixed", "split"),
           (2057, "medium", 2, "mountain", "quad"), (2063, "medium", 3, "mixed", "star"),
           (2077, "medium", 4, "mountain", "cross"), (2085, "medium", 4, "mixed", "quad"),
           (2127, "large", 3, "mixed", "sectors"), (2161, "large", 6, "mountain", "star")]


@pytest.mark.parametrize("seed,size,np_,mt,layout", ISLANDS)
def test_islands(seed, size, np_, mt, layout):
    m = _gen(seed, size, np_, mt, "islands")
    assert m.water_layout == layout
    _check_islands(m)


def test_island_at():
    m = _gen(2085, "medium", 4, "mixed", "islands")
    n = m.width
    assert m.island_at(-1, 0) == -1 and m.island_at(0, n) == -1
    for p, (sx, sy) in enumerate(m.start_positions):
        assert p in m.islands[m.island_at(sx + 1, sy + 1)].starts
    centre = m.islands[m.island_at(n // 2, n // 2)]
    assert centre.neutral and centre.area >= ISLAND_MIN_AREA      # (quad: the plant's island)
    assert m.island_at(*next((i % n, i // n) for i in range(n * n) if m.deep[i])) == -1


def test_neutral_island_fields_come_in_mirrored_pairs():
    m = _gen(2057, "medium", 2, "mountain", "islands")         # 2 players, quad
    n = m.width
    neutral = [il for il in m.islands if il.neutral]
    assert len(neutral) == 3
    corners = sorted((il for il in neutral if il.area > 500), key=lambda il: il.centre)
    assert len(corners) == 2 and len(corners[0].fields) == len(corners[1].fields)
    assert abs(corners[0].centre[0] + corners[1].centre[0] - n) < 3


def test_lakes_and_islands_share_the_starts():
    """The starts are placed before any water (on the same noise terrain,
    whose shores come after the water, as on "high")."""
    for seed, size, np_, mt, _lay in LAKES[:3] + ISLANDS[:4]:
        assert (_gen(seed, size, np_, mt, "lakes").start_positions
                == _gen(seed, size, np_, mt, "islands").start_positions)


# ---------------------------------------------------------------------------
# generation time
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("args", [(2329, 6, "mountain", "high"), (2337, 6, "mixed", "lakes"),
                                  (2323, 5, "open", "islands"), (2281, 2, "open", "islands")])
def test_giant_water_layout_generation_time(args):
    t = time.perf_counter()
    GameMap.generate(args[0], "giant", args[1], map_type=args[2], water=args[3], generator=4)
    assert time.perf_counter() - t < 2.0, args
