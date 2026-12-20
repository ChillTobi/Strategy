"""Section 45: old-world landmarks and railways in the map generator
(generator 4).

Every generator 4 map has one nuclear plant at the centre (variant A: it
replaces the centre oil field; none where the water layout puts water at the
centre, ``NO_PLANT_LAYOUTS``), symmetric groups of military bases,
hospitals and airports (airports on maps of 128+ tiles) within a per-size
budget, and railway spokes between the players with one station per spoke
(all spokes or none; a ring of starts: every station at one common distance
from the centre).  Compounds are RUIN blocks and core (not in ``m.ruins``),
ROAD pads and a passable, reachable ring; the core is exactly
``data.LANDMARK_FOOTPRINT[kind]``.  Rails (``m.rail`` / ``m.rails``) are an
overlay never on water, bridges, oil, plateaus or start areas."""
import functools
import math
from collections import Counter

import pytest

from wasteland import data
from wasteland.mapgen import (AIRPORT_MIN_SIZE, BRIDGE, CLIFF, LANDMARK_BUDGET, LANDMARK_KEEP,
                              OIL, PASSABLE_TILES, RAIL_MIN_RUN, RAIL_SPEED_MULT, RAIL_START_KEEP,
                              NO_PLANT_LAYOUTS, RAMP, ROAD, RUIN, WATER, GameMap, _LM_ORIENTS,
                              landmark_layout)
from test_v24_mapgen import (_check_home_paths, _check_start_guarantees, _components, _main)
from test_v30_water_map import _without_bridges

KINDS = ("military", "hospital", "airport", "nuclear", "station")
SIZES = (64, 96, 128, 160, 196)


@functools.lru_cache(maxsize=None)
def _gen(seed, size, np_=2, map_type="mixed", water="normal", generator=4):
    return GameMap.generate(seed, size, np_, map_type=map_type, water=water,
                            generator=generator)


CASES = [
    (1, "small", 1, "open", "normal"), (2, "small", 2, "mixed", "high"),
    (3, "medium", 2, "mountain", "normal"), (4, "medium", 3, "open", "high"),
    (5, "medium", 4, "mixed", "normal"), (6, "large", 2, "open", "high"),
    (7, "large", 4, "mountain", "high"), (8, "large", 5, "mixed", "normal"),
    (9, "large", 6, "open", "normal"), (10, "huge", 3, "mountain", "normal"),
    (11, "huge", 4, "open", "normal"), (12, "huge", 6, "mixed", "high"),
    (13, "giant", 2, "mixed", "normal"), (14, "giant", 5, "mountain", "high"),
    (15, "giant", 6, "open", "normal"),
]


def _rects_disjoint(rects):
    cells = set()
    for x0, y0, w, h in rects:
        for y in range(y0, y0 + h):
            for x in range(x0, x0 + w):
                if (x, y) in cells:
                    return False
                cells.add((x, y))
    return True


def _cells(rects):
    return {(x, y) for x0, y0, w, h in rects for y in range(y0, y0 + h) for x in range(x0, x0 + w)}


# ---------------------------------------------------------------------------
# layouts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("size", SIZES)
def test_layouts(kind, size):
    for q in _LM_ORIENTS[kind]:
        lay = landmark_layout(kind, size, q)
        W, H = lay["W"], lay["H"]
        cx, cy, cw, ch = lay["core"]
        # the core is the garrison site footprint (turned with the layout)
        fw, fh = data.LANDMARK_FOOTPRINT[kind]
        assert (cw, ch) in ((fw, fh), (fh, fw)), (kind, q)
        if kind != "station":
            assert (cw, ch) == (fw, fh), (kind, q)
        rects = [lay["core"]] + lay["block"] + lay["pad"]
        for x0, y0, w, h in rects:
            assert 0 <= x0 and 0 <= y0 and x0 + w <= W and y0 + h <= H, (kind, q)
        assert _rects_disjoint(rects), (kind, q)
        for key, (x, y) in lay["spots"].items():
            assert 0 <= x < W and 0 <= y < H and (x, y) not in _cells([lay["core"]] + lay["block"])
        # everything not blocked connects to the passable ring round the rect
        blocked = _cells([lay["core"]] + lay["block"])
        free = {(x, y) for y in range(-1, H + 1) for x in range(-1, W + 1)} - blocked
        seen, stack = {(-1, -1)}, [(-1, -1)]
        while stack:
            x, y = stack.pop()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p = (x + dx, y + dy)
                if p in free and p not in seen:
                    seen.add(p)
                    stack.append(p)
        assert seen == free, (kind, q)
        # the core has a free side to walk up to
        side = {(x, y) for y in range(cy - 1, cy + ch + 1) for x in range(cx - 1, cx + cw + 1)
                if (cx <= x < cx + cw) != (cy <= y < cy + ch)}
        assert side & free, (kind, q)
        # the garrison's units come out south of the core: no block there
        if kind != "station":
            south = {(x, y) for y in range(cy + ch, cy + ch + 2) for x in range(cx, cx + cw)}
            assert not south & _cells(lay["block"]), (kind, q)
        if kind == "station":
            rx, ry, rw, rh = lay["rail"]
            assert (rw, rh) == ((W, 1) if q % 2 == 0 else (1, H))
            assert not _cells([lay["rail"]]) & _cells(rects)
        if kind == "nuclear":
            assert "uranium" in lay["spots"]


def test_station_and_airport_turns_are_mirror_free():
    """Odd turns of a station are its vertical layout, an airport only
    turns half way (a runway would leave a small map's frame)."""
    assert _LM_ORIENTS["airport"] == (0, 2) and _LM_ORIENTS["station"] == (0, 1, 2, 3)
    a, b = landmark_layout("station", 128, 1), landmark_layout("station", 128, 3)
    assert (a["W"], a["H"]) == (b["W"], b["H"]) == (7, 8)
    small, big = landmark_layout("nuclear", 64, 0), landmark_layout("nuclear", 196, 0)
    assert small["W"] * small["H"] < big["W"] * big["H"]


# ---------------------------------------------------------------------------
# generators 1 and 2: none
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("generator", [1, 2, 3])
def test_old_generators_have_no_landmarks(generator):
    m = _gen(4, "large", 4, "mixed", "high", generator)
    assert m.landmarks == [] and not any(m.rail) and m.rails == []
    assert all(v == -1 for v in m._landmark_of)
    assert m.landmark_at(64, 64) is None


# ---------------------------------------------------------------------------
# generator 4 maps
# ---------------------------------------------------------------------------

def _check_landmarks(m):
    n, t, lv = m.width, m.tiles, m.levels
    main = set(_main(m, _components(m)))
    lms = m.landmarks
    kinds = Counter(lm.kind for lm in lms)
    assert kinds["nuclear"] == (0 if m.water_layout in NO_PLANT_LAYOUTS else 1)
    k = 2 if m.num_players in (1, 2) else m.num_players
    ruin_cells = {(x, y) for r in m.ruins for y in range(r.ty, r.ty + r.h)
                  for x in range(r.tx, r.tx + r.w)}
    for j, lm in enumerate(lms):
        assert lm.id == j
        sx, sy, sw, sh = lm.site
        assert (sw, sh) == data.LANDMARK_FOOTPRINT[lm.kind]
        assert lm.tx <= sx and sx + sw <= lm.tx + lm.w and lm.ty <= sy and sy + sh <= lm.ty + lm.h
        assert 3 <= lm.tx and lm.tx + lm.w <= n - 3 and 3 <= lm.ty and lm.ty + lm.h <= n - 3
        for x0, y0, w, h in lm.blocks + [lm.site]:
            for y in range(y0, y0 + h):
                for x in range(x0, x0 + w):
                    assert t[y * n + x] == RUIN and (x, y) not in ruin_cells, lm
        for x0, y0, w, h in lm.pads:
            for y in range(y0, y0 + h):
                for x in range(x0, x0 + w):
                    assert t[y * n + x] == ROAD or m.rail[y * n + x], lm
        for key, (x, y) in lm.spots.items():
            assert y * n + x in main, (lm, key)
        for y in range(lm.ty - 1, lm.ty + lm.h + 1):
            for x in range(lm.tx - 1, lm.tx + lm.w + 1):
                i = y * n + x
                assert not lv[i] and t[i] not in (CLIFF, RAMP), lm
                inside = lm.tx <= x < lm.tx + lm.w and lm.ty <= y < lm.ty + lm.h
                if inside:
                    assert m._landmark_of[i] == lm.id and m.landmark_at(x, y) is lm
                else:
                    assert i in main, ("ring", lm, x, y)       # (passable and reached)
        cx, cy = lm.centre()
        if lm.kind == "nuclear":
            assert math.hypot(cx - n / 2, cy - n / 2) <= 8.0
            assert lm.radius == data.RAD_RADIUS[n] and lm.uranium == data.URANIUM_PER_SITE
            assert "uranium" in lm.spots
            for sxx, syy in m.start_positions:
                assert math.hypot(sxx + 1.5 - cx, syy + 1.5 - cy) >= lm.radius + 3
            for f in m.oil_fields[:2 * m.num_players]:
                assert all(math.hypot(x + 0.5 - cx, y + 0.5 - cy) >= lm.radius + 1
                           for x, y in f.tiles)
        else:
            assert lm.radius == 0 and lm.uranium == 0
            d = min(math.hypot(lm.tx + lm.w / 2 - sxx - 1.5, lm.ty + lm.h / 2 - syy - 1.5)
                    for sxx, syy in m.start_positions)
            assert d >= LANDMARK_KEEP + max(lm.w, lm.h) / 2 - 1e-9, lm
        for other in lms[j + 1:]:
            assert not (lm.tx < other.tx + other.w + 2 and other.tx < lm.tx + lm.w + 2
                        and lm.ty < other.ty + other.h + 2 and other.ty < lm.ty + lm.h + 2)
    groups = Counter(lm.group for lm in lms)
    for g, cnt in groups.items():
        kind = next(lm.kind for lm in lms if lm.group == g)
        assert cnt == (1 if kind == "nuclear" else k), kind
        assert len({lm.kind for lm in lms if lm.group == g}) == 1
    assert kinds["station"] in (0, len(m.start_positions) if k > 2 else 2, k)
    if n < AIRPORT_MIN_SIZE:
        assert not kinds["airport"]
    assert (sum(cnt for kd, cnt in kinds.items() if kd not in ("nuclear", "station"))
            <= LANDMARK_BUDGET[n])
    for f in m.oil_fields:
        for x, y in f.tiles:
            assert m._landmark_of[y * n + x] == -1
            assert t[y * n + x] == (WATER if f.offshore else OIL)    # (offshore: section 47)
    for bx, by, _o in m.barrels:
        assert m._landmark_of[by * n + bx] == -1


def _check_rails(m):
    n, t = m.width, m.tiles
    cells = set()
    for i in range(n * n):
        if not m.rail[i]:
            continue
        x, y = i % n, i // n
        cells.add((x, y))
        assert t[i] in PASSABLE_TILES and t[i] not in (WATER, BRIDGE, OIL, RAMP)
        assert not m.levels[i]
        assert min(math.hypot(x + 0.5 - sx - 1.5, y + 0.5 - sy - 1.5)
                   for sx, sy in m.start_positions) >= RAIL_START_KEEP
        assert m.speed_mult(x, y) == RAIL_SPEED_MULT
    assert cells == {p for r in m.rails for p in r}
    for r in m.rails:
        assert len(r) >= RAIL_MIN_RUN and len(set(r)) == len(r)
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(r, r[1:]))
    for lm in m.landmarks:
        if lm.kind == "station":
            lay = landmark_layout("station", n, lm.orient)
            rx, ry, rw, rh = lay["rail"]
            for y in range(ry, ry + rh):
                for x in range(rx, rx + rw):
                    assert m.rail[(lm.ty + y) * n + lm.tx + x], lm
        elif lm.kind != "nuclear":
            # other compounds keep off the tracks
            for y in range(lm.ty - 1, lm.ty + lm.h + 1):
                for x in range(lm.tx - 1, lm.tx + lm.w + 1):
                    assert not m.rail[y * n + x], lm


@pytest.mark.parametrize("seed,size,np_,map_type,water", CASES)
def test_landmark_and_rail_invariants(seed, size, np_, map_type, water):
    m = _gen(seed, size, np_, map_type, water)
    _check_landmarks(m)
    _check_rails(m)
    _check_start_guarantees(m)
    _check_home_paths(m)
    _check_home_paths(_without_bridges(m))


def test_landmarks_are_common():
    kinds = Counter()
    stations = rails = 0
    for case in CASES:
        m = _gen(*case)
        kinds.update(lm.kind for lm in m.landmarks)
        stations += any(lm.kind == "station" for lm in m.landmarks)
        rails += bool(m.rails)
    assert kinds["nuclear"] == sum(_gen(*c).water_layout not in NO_PLANT_LAYOUTS for c in CASES)
    assert kinds["military"] >= len(CASES) and kinds["hospital"] >= len(CASES)
    assert kinds["airport"] >= 6
    assert stations >= len(CASES) - 2 and rails == len(CASES)


def test_generation_is_deterministic():
    a = GameMap.generate(31, "huge", 5, map_type="mixed", water="high", generator=4)
    b = GameMap.generate(31, "huge", 5, map_type="mixed", water="high", generator=4)
    key = lambda m: [(lm.kind, lm.tx, lm.ty, lm.w, lm.h, lm.orient, lm.group, lm.style)
                     for lm in m.landmarks]
    assert key(a) == key(b) and a.rail == b.rail and a.rails == b.rails and a.tiles == b.tiles


#: generator 4 landmark layouts recorded when it was introduced (the two
#: "high" maps re-pinned when generator 4 got its water layouts: "radial",
#: and "lake" without a plant; all of them again for the 2x2 oil fields; the
#: two "high" maps again for section 47's offshore basins, dug on every river
#: course of a high-water map)
GEN3 = [
    (1, "medium", 2, "mixed", "normal",
     [('nuclear', 44, 45, 0), ('station', 65, 33, 1), ('station', 24, 54, 3),
     ('military', 71, 12, 0), ('military', 16, 76, 0), ('hospital', 27, 24, 0),
     ('hospital', 63, 67, 0), ('military', 75, 59, 0), ('military', 12, 29, 0),
     ('hospital', 55, 36, 0), ('hospital', 35, 55, 0), 139]),
    (2, "large", 3, "open", "high",
     [('nuclear', 59, 60, 0), ('station', 52, 32, 1), ('station', 88, 65, 0),
     ('station', 44, 82, 1), ('military', 27, 63, 0), ('military', 73, 30, 0),
     ('military', 78, 87, 0), ('hospital', 97, 77, 0), ('hospital', 32, 85, 0),
     ('hospital', 56, 23, 0), ('hospital', 63, 34, 0), ('hospital', 84, 77, 0),
     ('hospital', 36, 74, 0), 164]),
    (3, "huge", 4, "mountain", "normal",
     [('nuclear', 75, 76, 0), ('station', 103, 79, 2), ('station', 74, 103, 3),
     ('station', 48, 76, 0), ('station', 79, 48, 1), ('military', 96, 51, 0),
     ('military', 101, 97, 0), ('military', 55, 101, 0), ('military', 51, 56, 0),
     ('hospital', 89, 69, 0), ('hospital', 86, 90, 0), ('hospital', 65, 86, 0),
     ('hospital', 69, 66, 0), ('airport', 115, 116, 0), ('airport', 32, 121, 0),
     ('airport', 27, 37, 2), ('airport', 111, 33, 2), 249]),
    (4, "giant", 6, "mixed", "high",
     [('station', 138, 108, 0), ('station', 107, 138, 1), ('station', 60, 126, 0),
     ('station', 49, 83, 2), ('station', 82, 49, 3), ('station', 127, 63, 0),
     ('hospital', 36, 61, 0), ('hospital', 95, 27, 0), ('hospital', 154, 60, 0),
     ('hospital', 154, 130, 0), ('hospital', 95, 164, 0), ('hospital', 36, 131, 0),
     ('hospital', 72, 9, 0), ('hospital', 158, 32, 0), ('hospital', 183, 119, 0),
     ('hospital', 118, 182, 0), ('hospital', 32, 159, 0), ('hospital', 9, 72, 0),
     ('hospital', 103, 38, 0), ('hospital', 149, 74, 0), ('hospital', 142, 131, 0),
     ('hospital', 88, 153, 0), ('hospital', 40, 118, 0), ('hospital', 49, 61, 0), 397]),
]


@pytest.mark.parametrize("case", GEN3)
def test_landmarks_are_pinned(case):
    m = _gen(*case[:5])
    key = [(lm.kind, lm.tx, lm.ty, lm.orient) for lm in m.landmarks]
    key.append(sum(m.rail))
    assert key == case[5]


@pytest.mark.parametrize("seed,size,np_", [(3, "medium", 2), (5, "medium", 4), (11, "huge", 4),
                                           (13, "giant", 2)])
def test_exact_copies_for_corner_starts(seed, size, np_):
    m = _gen(seed, size, np_, *(("mountain", "normal") if seed == 3 else ("mixed", "normal")
                                if seed in (5, 13) else ("open", "normal")))
    n = m.width
    step = 2 if np_ in (1, 2) else 1
    # (turned rect centres; a copy may be shifted 2 tiles to fit the ground,
    # the layout itself does not always turn)
    for lm in m.landmarks:
        if lm.kind == "nuclear":
            continue
        x, y = lm.tx + lm.w / 2.0, lm.ty + lm.h / 2.0
        for _ in range(step):
            x, y = n - y, x
        assert any(o.kind == lm.kind and o.group == lm.group and o is not lm
                   and math.hypot(o.tx + o.w / 2.0 - x, o.ty + o.h / 2.0 - y) <= 3.6
                   for o in m.landmarks), lm


@pytest.mark.parametrize("case", CASES)
def test_landmarks_are_fair(case):
    """Every start is about as far from its nearest copy of every kind."""
    m = _gen(*case)
    for kind in ("military", "hospital", "airport", "station", "nuclear"):
        ls = [lm for lm in m.landmarks if lm.kind == kind]
        if not ls:
            continue
        ds = [min(math.hypot(lm.centre()[0] - sx - 1.5, lm.centre()[1] - sy - 1.5) for lm in ls)
              for sx, sy in m.start_positions]
        assert max(ds) - min(ds) <= 10.0, (kind, ds)


def test_ring_stations_share_one_distance():
    for case in ((4, "medium", 3, "open", "high"), (8, "large", 5, "mixed", "normal"),
                 (9, "large", 6, "open", "normal"), (15, "giant", 6, "open", "normal")):
        m = _gen(*case)
        n = m.width
        st = [lm for lm in m.landmarks if lm.kind == "station"]
        if not st:
            continue
        assert len(st) == case[2]
        rs = [math.hypot(lm.spots["platform"][0] + 0.5 - n / 2, lm.spots["platform"][1] + 0.5 - n / 2)
              for lm in st]
        assert max(rs) - min(rs) <= 2 * 2.5 + 2.0, rs


def test_the_nuclear_plant_replaces_the_centre_oil_field():
    for case in CASES[:8]:
        m2 = _gen(*case[:5], generator=2)
        m3 = _gen(*case)
        if m3.water_layout not in ("", "ring"):
            continue        # (another river network than generator 2's)
        n = m3.width
        assert [f.id for f in m3.oil_fields] == list(range(len(m3.oil_fields)))
        centre2 = [f for f in m2.oil_fields
                   if math.hypot(sum(x for x, _ in f.tiles) / len(f.tiles) + 0.5 - n / 2,
                                 sum(y for _, y in f.tiles) / len(f.tiles) + 0.5 - n / 2) <= 5.5]
        # (land fields: generator 4 adds offshore ones, section 47)
        assert len(m3.land_fields()) == len(m2.oil_fields) - len(centre2)
        nuc = next(lm for lm in m3.landmarks if lm.kind == "nuclear")
        for f in m3.oil_fields:
            assert all(m3._landmark_of[y * n + x] != nuc.id for x, y in f.tiles)


def test_map_dict_round_trip_regenerates_landmarks_and_rails():
    m = _gen(12, "huge", 6, "mixed", "high")
    r = GameMap.from_dict(m.to_dict())
    key = lambda g: [(lm.id, lm.kind, lm.tx, lm.ty, lm.w, lm.h, lm.site, lm.orient, lm.blocks,
                      lm.pads, lm.spots, lm.radius, lm.uranium, lm.group, lm.style)
                     for lm in g.landmarks]
    assert key(r) == key(m) and r.rail == m.rail and r.rails == m.rails
    assert r._landmark_of == m._landmark_of


def test_an_enclosed_nuclear_plant_is_carved_a_way_out(monkeypatch):
    """The plant is forced onto any ground at the centre; when a lake walls
    its spot off from the starts, ``place_nuclear`` must carve its ring to
    the reached ground (the commit must not count the unconnected ring as
    reached)."""
    from wasteland import mapgen
    orig_prune = mapgen._Generator.prune_bridges

    def prune_then_wall(self):
        orig_prune(self)
        n, c = self.n, self.n / 2.0
        for y in range(n):
            for x in range(n):
                i = y * n + x
                if 9.0 <= math.hypot(x + 0.5 - c, y + 0.5 - c) <= 11.5 \
                        and not self.levels[i] and not self.protect[i]:
                    self.t[i] = WATER

    orig_pn = mapgen._Generator.place_nuclear
    after = {}

    def place_nuclear(self):
        orig_pn(self)
        lm = self.landmarks[-1]
        ring = self._lm_ring(lm)
        after["flag"] = any(self.lm_reached[i] for i in ring)
        sx, sy = self.m.start_positions[0]
        comp = _components_of(self.t, self.n, self.idx(sx + 1, sy + 1))
        after["real"] = any(comp[i] for i in ring)

    monkeypatch.setattr(mapgen._Generator, "prune_bridges", prune_then_wall)
    monkeypatch.setattr(mapgen._Generator, "place_nuclear", place_nuclear)
    m = GameMap.generate(3, "medium", 2, map_type="mixed", water="normal", generator=4)
    assert after == {"flag": True, "real": True}
    n = m.width
    nuc = next(lm for lm in m.landmarks if lm.kind == "nuclear")
    for sx, sy in m.start_positions:
        comp = _components_of(m.tiles, n, (sy + 1) * n + sx + 1)
        assert any(comp[y * n + x] for y in range(nuc.ty - 1, nuc.ty + nuc.h + 1)
                   for x in range(nuc.tx - 1, nuc.tx + nuc.w + 1)
                   if not (nuc.tx <= x < nuc.tx + nuc.w and nuc.ty <= y < nuc.ty + nuc.h))


def _components_of(tiles, n, src):
    seen = bytearray(n * n)
    seen[src] = 1
    stack = [src]
    while stack:
        i = stack.pop()
        x, y = i % n, i // n
        for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
            if ok and not seen[j] and tiles[j] in PASSABLE_TILES:
                seen[j] = 1
                stack.append(j)
    return seen
