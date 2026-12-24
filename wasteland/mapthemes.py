"""Map themes and routes of generator 8 (docs/ARCHITECTURE.md section 102).

:func:`apply_theme` shapes the noise terrain of the themed map types
(``settings.MAP_THEMES``): **canyon** (rock massifs with winding valleys between them),
**crater** (a ring of mountains with gaps round the middle), **city** (one huge ruined city
over the middle, :func:`build_big_city`) and **riverbed** (a broad dry river bed with steep
banks between the bases; where the map has rivers it is their old, wider bed).

:func:`carve_routes` then opens several separate ways between the bases on every map type: a
short, narrow pass and longer, open flanks (:func:`_route_plan`), as exact copies for every
player.  Both run before the plateaus and cities, which keep off ``_Generator.route_mask``
(the corridors) and ``_Generator.theme_keep`` (ground a theme needs for itself).

Everything is as symmetric as the starts: shapes are planned once and turned about the map
centre (2, 4 or, for a ring of starts, ``np`` copies); only the ragged edges differ.  Own
random streams (:func:`_stream`).  The river / lake network (``keep_water``) is never filled.
"""
from __future__ import annotations

import heapq
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from .mapgen import (_N4, _N8, _PASSABLE_LUT, BRIDGE_MAX_LEN, DIRT, MOUNTAIN, OIL, ROAD, ROCK,
                     RUBBLE, RUIN, SAND, WATER, Ruin)

Point = Tuple[float, float]

#: ground open round every base on a canyon map, and no theme mountain nearer (tiles)
BASE_BOWL = 16.0
#: canyon: distance of the massif centres (tiles, plus a share of the map size), half width of
#: the valleys, share of the massifs left out (open basins: room for cities and buildings)
CANYON_CELL = (13.0, 0.075)
CANYON_HALF = (3.6, 4.6)
CANYON_OPEN = 0.16
#: crater: ring radius and thickness as shares of the map size, half width of a gap (tiles)
CRATER_R = 0.29
CRATER_WALL = 0.09
CRATER_GAP = 4.2
#: city: half its width as a share of the map size (so 38 to 44 % of the map across)
CITY_HALF = (0.19, 0.22)
#: riverbed: half width of the bed (tiles, plus a share of the map size), thickness of the bank
BED_HALF = (4.6, 0.036)
BED_BANK = (3.4, 5.6)

#: routes: width (tiles) of a narrow pass and of an open flank
PASS_WIDTH = (3.4, 4.2)
FLANK_WIDTH = (6.4, 8.6)
#: open ground round the map centre where the ways from the bases meet (radius, tiles)
HUB_R = 9.0
#: routes keep this far from the map edge and look for their way this far off the guide line
ROUTE_MARGIN = 5
ROUTE_BAND = 11
#: ... and other routes keep this far away (tiles), except near the bases
ROUTE_APART = 11.0
#: a plateau may stand on the edge of a flank, but not this near its middle line (tiles)
ROUTE_CORE = 2.3
#: a pond of at most this many tiles in the way dries up; larger water is bridged
ROUTE_POND = 45

#: :func:`count_ways`: a way takes this much room (tiles, disc radius) from the next one,
#: except within WAY_BASE tiles of the two bases (all ways may leave a base by one exit)
WAY_BLOCK = 4
WAY_BASE = 14.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _stream(g, name: str) -> random.Random:
    """An own random stream; the draw from the main stream makes it differ between the
    candidate maps of one seed (``GameMap.variant``)."""
    return random.Random(f"wasteland-{name}:{g.m.seed}:{g.n}:{g.np}:{g.rng.getrandbits(48)}")


def symmetry(g) -> Tuple[int, bool]:
    """(copies, exact quarter turns?) of everything placed here."""
    return (2, True) if g.np <= 2 else ((4, True) if g.np == 4 else (g.np, False))


def _turns(k: int, exact: bool) -> List[Tuple[float, float]]:
    """(cos, sin) of the ``k`` turns about the map centre."""
    if exact:
        quarter = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
        return [quarter[(4 // k) * j] for j in range(k)]
    return [(math.cos(math.tau * j / k), math.sin(math.tau * j / k)) for j in range(k)]


def _brush(n: int, pts: Sequence[Point], reach: float) -> Dict[int, Tuple[float, int]]:
    """Every tile within ``reach`` of the points: tile -> (distance, index of the nearest
    point), grown from tile to tile (near enough to exact for a line of points)."""
    best: Dict[int, Tuple[float, int]] = {}
    front = []
    r2 = reach * reach
    for k, (x, y) in enumerate(pts):
        tx, ty = int(math.floor(x)), int(math.floor(y))
        if 0 <= tx < n and 0 <= ty < n:
            d = (tx + 0.5 - x) ** 2 + (ty + 0.5 - y) ** 2
            i = ty * n + tx
            if i not in best or d < best[i][0]:
                best[i] = (d, k)
                front.append(i)
    while front:
        nxt = []
        for i in front:
            k = best[i][1]
            px, py = pts[k]
            x, y = i % n, i // n
            for dx, dy in _N4:
                xx, yy = x + dx, y + dy
                if 0 <= xx < n and 0 <= yy < n:
                    d = (xx + 0.5 - px) ** 2 + (yy + 0.5 - py) ** 2
                    if d <= r2:
                        j = yy * n + xx
                        b = best.get(j)
                        if b is None or d < b[0] - 1e-9:
                            best[j] = (d, k)
                            nxt.append(j)
        front = nxt
    return {i: (math.sqrt(d), k) for i, (d, k) in best.items()}


def _foothills(g, rng: random.Random, tiles) -> None:
    """Rock at the foot of the new mountains ``tiles``."""
    n, t = g.n, g.t
    for i in tiles:
        x, y = i % n, i // n
        for dx, dy in _N4:
            xx, yy = x + dx, y + dy
            if 0 <= xx < n and 0 <= yy < n:
                j = yy * n + xx
                if t[j] in (SAND, DIRT) and rng.random() < 0.6:
                    t[j] = ROCK


def _wave(rng: random.Random, k: int = 1) -> List[Tuple[float, float, float]]:
    """A smooth random wobble (see :func:`_wob`) that repeats ``k`` times per turn."""
    return [(k * f, a, rng.uniform(0.0, math.tau)) for f, a in ((1, 0.5), (2, 0.3), (5, 0.2))]


def _wob(wave, x: float) -> float:
    """-1 .. 1"""
    return sum(a * math.sin(f * x + p) for f, a, p in wave)


# ---------------------------------------------------------------------------
# themes
# ---------------------------------------------------------------------------

def apply_theme(g) -> None:
    """Shape the terrain of generator ``g`` for its map type (settings.MAP_THEMES)."""
    n = g.n
    g.theme_keep = bytearray(n * n)     # 1: no plateau, no ordinary city (the theme's own)
    g.route_mask = bytearray(n * n)     # corridors of the routes: 1 edge, 2 core (carve_routes)
    #: open dry ground round the map centre, for the oil in it (radius in tiles; 0: none)
    g.centre_clear = 0.0
    #: a route between two bases stays this far from the centre (0: no matter)
    g.theme_rmin = 0.0
    g.big_cities = []
    shape = {"canyon": _canyon, "crater": _crater, "city": _city_ground,
             "riverbed": _riverbed}.get(g.map_type)
    if shape is None:
        return
    shape(g, _stream(g, "theme"))
    if any(g.keep_water):
        g._no_mountain_banks()


def _island_sites(g, lo: float, hi: float, base: float) -> List[Tuple[float, float, float]]:
    """"islands": the same site on every player's island (x, y, radius): the biggest disc of
    dry land, ``lo`` to ``hi`` tiles in radius and ``base`` tiles clear of the bases."""
    n, kw = g.n, g.keep_water
    c = n / 2.0
    turns = _turns(*symmetry(g))
    x0, y0 = _mean_start(g, turns)
    a0, L = math.atan2(-y0, -x0), math.hypot(x0, y0)
    rim = [(math.cos(math.tau * j / 12), math.sin(math.tau * j / 12)) for j in range(12)]
    best = None
    for d in range(16, int(L) + 8, 2):
        for da in (0.0, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6):
            x, y = x0 + math.cos(a0 + da) * d, y0 + math.sin(a0 + da) * d
            r = min(hi, d - base)
            while r >= lo and any(
                    not (3 <= px < n - 3 and 3 <= py < n - 3) or kw[int(py) * n + int(px)]
                    for ca, sa in turns for f in (1.0, 0.5) for u, v in rim
                    for px, py in ((c + x * ca - y * sa + u * r * f,
                                    c + x * sa + y * ca + v * r * f),)):
                r -= 1.0
            if r >= lo and (best is None or r > best[2] + 0.5):
                best = (x, y, r)
    if best is None:
        return []
    x, y, r = best
    return [(c + x * ca - y * sa, c + x * sa + y * ca, r) for ca, sa in turns]


def _canyon(g, rng: random.Random) -> None:
    """Massifs are the cells of a Voronoi diagram (symmetric, jittered centres), the winding
    valleys their borders; warped, and every base in an open bowl."""
    n, t, kw = g.n, g.t, g.keep_water
    c = n / 2.0
    k, exact = symmetry(g)
    turns = _turns(k, exact)
    cell = CANYON_CELL[0] + CANYON_CELL[1] * n
    half = rng.uniform(*CANYON_HALF)
    pts: List[Tuple[float, float, bool]] = []
    for _try in range(700):
        x, y = rng.uniform(-6.0, n + 6.0) - c, rng.uniform(-6.0, n + 6.0) - c
        copies = [(c + x * ca - y * sa, c + x * sa + y * ca) for ca, sa in turns]
        if any(math.hypot(copies[0][0] - px, copies[0][1] - py) < cell
               for px, py in copies[1:] + [(p[0], p[1]) for p in pts]):
            continue
        if g.dist_to_starts(*copies[0]) < 14.0:
            continue
        solid = rng.random() >= CANYON_OPEN
        pts += [(px, py, solid) for px, py in copies]
    if len(pts) < 2:        # pragma: no cover
        return
    wx, wy, det = g.warp, g.elev, g.detail
    made = []
    B = 8
    for by in range(0, n, B):
        for bx in range(0, n, B):
            # the massifs that can be first or second nearest anywhere in this block
            mx, my = bx + B / 2.0, by + B / 2.0
            ds = sorted((math.hypot(px - mx, py - my), px, py, s) for px, py, s in pts)
            near = [p for p in ds if p[0] <= ds[1][0] + 2 * (B * 0.71 + 5.7)]
            far = g.dist_to_starts(mx, my) > BASE_BOWL + 3.0 + B * 0.71     # (no bowl here)
            for y in range(by, min(n, by + B)):
                for x in range(bx, min(n, bx + B)):
                    i = y * n + x
                    if kw[i]:
                        continue
                    fx = x + 0.5 + (wx[i] - 0.5) * 8.0
                    fy = y + 0.5 + (wy[i] - 0.5) * 8.0
                    d1 = d2 = 1e9
                    s1 = False
                    for _d, px, py, s in near:
                        d = (fx - px) ** 2 + (fy - py) ** 2
                        if d < d1:
                            d1, d2, s1 = d, d1, s
                        elif d < d2:
                            d2 = d
                    e = (math.sqrt(d2) - math.sqrt(d1)) * 0.5 + (det[i] - 0.5) * 2.2
                    if s1 and e > half and t[i] != WATER:
                        if far or (g.dist_to_starts(x + 0.5, y + 0.5)
                                   > BASE_BOWL + (det[i] - 0.5) * 6):
                            t[i] = MOUNTAIN
                            made.append(i)
                    elif t[i] == MOUNTAIN and e > half - 3.0:
                        t[i] = ROCK         # (the noise's own crags only stand mid-valley)
                    elif s1 and e > half - 1.6 and t[i] == SAND:
                        t[i] = DIRT
    _foothills(g, rng, made)


def _crater(g, rng: random.Random) -> None:
    """A ring of mountains round the centre with a gap towards every player and (if it is long
    enough) one between every two; flat open ground inside, rubble thrown out all round.
    "islands": a small crater on every player's island instead."""
    n, kw = g.n, g.keep_water
    c = n / 2.0
    k, _exact = symmetry(g)
    sx, sy = g.start_centre(0)
    a0 = math.atan2(sy - c, sx - c)
    wob, thick = _wave(rng), _wave(rng)
    made: List[int] = []
    if g.water == "islands":
        for x, y, r in _island_sites(g, 8.0, 17.0, 14.0):
            a = math.atan2(y - c, x - c)
            _crater_ring(g, x, y, r - 2.5, 4.4, a, 1, 2, 2.8, wob, thick, made)
        _foothills(g, rng, made)
        return
    R = CRATER_R * n
    wall = max(5.5, CRATER_WALL * n)
    # a lake in the middle fills the crater: the ring stands round it (mean radius of the lake)
    shore = []
    for j in range(16):
        ca, sa, r = math.cos(math.tau * j / 16), math.sin(math.tau * j / 16), 0
        while r < c - 1 and kw[int(c + sa * r) * n + int(c + ca * r)]:
            r += 1
        shore.append(r)
    if min(shore) > 0.1 * n:
        R = max(R, sum(shore) / 16.0 + 0.5 * wall + 2.5)
    # (the ring keeps clear of the bases: a small map gets a smaller crater)
    dmin = min(math.hypot(g.start_centre(p)[0] - c, g.start_centre(p)[1] - c)
               for p in range(g.np))
    room = dmin - BASE_BOWL + 1.0
    if R + 0.6 * wall > room:
        wall = max(5.5, min(wall, 0.28 * room))
        R = min(R, room - 0.6 * wall)
    if any(kw):                     # ... and out of the way of the rivers and lakes
        def wet(R1: float) -> int:
            return sum(kw[int(c + math.sin(a) * q) * n + int(c + math.cos(a) * q)]
                       for a in (math.tau * j / 96 for j in range(96))
                       for q in (R1 - 0.5 * wall, R1, R1 + 0.5 * wall))
        R = min((R + d for d in range(-9, 10) if 12.0 <= R + d <= max(R, room - 0.6 * wall)),
                key=lambda q: (wet(q) + 2.0 * abs(q - R), q), default=R)
    # (four bases: the railways come in between them, through the narrow gaps)
    gaps = 2 * k if k == 4 or math.tau * R / (2 * k) >= 5.0 * CRATER_GAP else k
    _crater_ring(g, c, c, R, wall, a0, k, gaps, CRATER_GAP if k < 5 else CRATER_GAP * 0.8, wob,
                 thick, made)
    _foothills(g, rng, made)
    g.theme_rmin = R + wall * 0.5 + 6.0
    if g.has_plant_spot or not any(kw):
        g.centre_clear = R - wall * 0.5 - 2.5


def _crater_ring(g, cx: float, cy: float, R: float, wall: float, a0: float, k: int, gaps: int,
                 gap: float, wob, thick, made: List[int]) -> None:
    """One crater of radius ``R`` (middle of the ring) with ``gaps`` gaps (half width
    ``gap``), the first at angle ``a0``; its shape repeats ``k`` times per turn.  Adds its
    mountains to ``made``."""
    n, t, kw = g.n, g.t, g.keep_water
    det, warp = g.detail, g.warp
    out = R + 2.6 * wall + 3
    side_gap = max(2.4, 0.55 * gap)         # (the gaps between two players are narrow)
    for y in range(max(0, int(cy - out)), min(n, int(cy + out) + 1)):
        dy = y + 0.5 - cy
        for x in range(max(0, int(cx - out)), min(n, int(cx + out) + 1)):
            dx = x + 0.5 - cx
            r = math.hypot(dx, dy)
            i = y * n + x
            if r > out or kw[i]:
                continue
            a = math.atan2(dy, dx) - a0
            rr = R * (1.0 + 0.03 * _wob(wob, k * a)) + (warp[i] - 0.5) * 2.0
            w = wall * (1.0 + 0.2 * _wob(thick, k * a)) + (det[i] - 0.5) * 2.6
            # distance (tiles) to the nearest gap's middle line
            ga = a * gaps / math.tau
            near = round(ga)
            off = abs(ga - near) * math.tau / gaps * r
            gw = side_gap if gaps > k and near % 2 else gap
            q = r - rr
            if abs(q) <= w * 0.5 and off > gw + (det[i] - 0.5) * 2.4:
                if t[i] != WATER:
                    t[i] = MOUNTAIN
                    made.append(i)
            elif q < 0.0:                       # the floor
                if t[i] == MOUNTAIN or (t[i] == WATER and g.water == "normal"):
                    t[i] = DIRT
                elif t[i] == ROCK and q > -0.6 * R:
                    t[i] = SAND
                # (a pan of sand in the middle, brown towards the wall)
                if t[i] == SAND and 0.6 * det[i] + 0.4 * warp[i] > 0.75 - 0.5 * (1.0 + q / R):
                    t[i] = DIRT
            elif q < 1.1 * wall:                # the thrown out rock: thinner further out
                if t[i] == MOUNTAIN and off < gw + 3.0:
                    t[i] = ROCK
                elif t[i] in (SAND, DIRT) and det[i] > 0.36 + 0.4 * q / wall:
                    t[i] = ROCK
            if r < rr + w * 0.5 + 1.0:
                g.theme_keep[i] = 1


def _city_ground(g, rng: random.Random) -> None:
    """The site of the big city (built by :func:`build_big_city`): no ridges.  Round a lake in
    the middle it is as much bigger; "islands": one on every player's island."""
    n, t, kw = g.n, g.t, g.keep_water
    c = n / 2.0
    corner = min(math.hypot(g.start_centre(p)[0] - c, g.start_centre(p)[1] - c)
                 for p in range(g.np))
    if g.water == "islands":
        sites = [(x, y, int(r)) for x, y, r in _island_sites(g, 7.0, 15.0, 13.0)]
    else:
        hw = n * rng.uniform(*CITY_HALF)
        lake = 0                                # (radius of the lake in the middle)
        while lake < c and any(kw[(int(c) + dy * lake) * n + int(c) + dx * lake]
                               for dx, dy in _N4):
            lake += 1
        if lake > 0.12 * n:
            hw = max(hw, lake + 12.0)
        # (streets end before the bases begin)
        sites = [(c, c, int(min(round(hw), corner - 13.0)))]
    g.big_cities = [(int(x), int(y), hw, hw) for x, y, hw in sites]
    g.city_shape = [(int(x), int(y), float(hw), _wave(rng, 4)) for x, y, hw in sites]
    for x0, y0, hw, _hh in g.big_cities:
        for y in range(max(0, y0 - hw - 5), min(n, y0 + hw + 6)):
            for x in range(max(0, x0 - hw - 5), min(n, x0 + hw + 6)):
                i = y * n + x
                if _city_depth(g, x + 0.5, y + 0.5) > -4.0:
                    g.theme_keep[i] = 1
                    if t[i] == MOUNTAIN:
                        t[i] = ROCK
                    elif t[i] == WATER and not kw[i]:
                        t[i] = DIRT
    if g.water != "islands":
        g.theme_rmin = g.big_cities[0][2] + 4.0


def _city_depth(g, x: float, y: float) -> float:
    """Tiles inside the ragged outline of a big city (negative: outside)."""
    best = -99.0
    for cx, cy, hw, wave in g.city_shape:
        dx, dy = x - cx, y - cy
        if abs(dx) < hw + 9 and abs(dy) < hw + 9:
            r = (abs(dx) ** 3 + abs(dy) ** 3) ** (1.0 / 3.0)
            best = max(best, hw * (0.93 + 0.07 * _wob(wave, math.atan2(dy, dx))) - r)
    return best


def _riverbed(g, rng: random.Random) -> None:
    """A dry river bed with rocky banks: across the map between two bases, else arms from the
    centre out between every two; where there are rivers, their old wider bed.  The banks open
    at several fords (and where :func:`carve_routes` crosses them)."""
    n, t, kw = g.n, g.t, g.keep_water
    c = n / 2.0
    k, exact = symmetry(g)
    # (more arms leave less room each)
    half = (BED_HALF[0] + BED_HALF[1] * n) * (1.0 if k < 4 else 0.88 if k == 4 else 0.75)
    spokes = [p for p in getattr(g, "river_spokes", ()) if len(p) > 20]
    lines: List[List[Point]] = []
    if spokes:
        half = max(half, g.river_width() * 0.5 + 3.0)
        lines = [p[::2] for p in spokes]
        wet_r = g.river_width() * 0.5
    else:
        wet_r = 0.0
        sx, sy = g.start_centre(0)
        a = math.atan2(sy - c, sx - c)
        L = math.hypot(sx - c, sy - c)
        if g.water == "islands":        # a wadi in front of every base (the sea is between)
            d = L - 25.0 if L > 38.0 else L * 0.5
            ox, oy = d, -0.8 * n
            ux, uy, s1 = 0.0, 1.0, 1.6 * n
        else:
            ox = oy = 0.0
            b = math.pi / k
            ux, uy, s1 = math.cos(b), math.sin(b), 0.8 * n
        ca, sa = math.cos(a), math.sin(a)
        ox, oy = ox * ca - oy * sa, ox * sa + oy * ca
        ux, uy = ux * ca - uy * sa, ux * sa + uy * ca
        w1, w2 = (rng.uniform(0.34, 0.5) * n, rng.uniform(0.16, 0.24) * n)
        p1, p2 = rng.uniform(0.0, math.tau), rng.uniform(0.0, math.tau)
        amp = min(0.1 * n, 15.0) if k < 5 else min(0.06 * n, 9.0)
        base: List[Point] = []
        s = 0.0
        while s <= s1:
            q = amp * min(1.0, s / (0.12 * n)) * (0.65 * math.sin(s / w1 * math.tau + p1)
                                                  + 0.35 * math.sin(s / w2 * math.tau + p2))
            base.append((ox + ux * s - uy * q, oy + uy * s + ux * q))
            s += 1.0
        lines = [[(c + x * ca2 - y * sa2, c + x * sa2 + y * ca2) for x, y in base]
                 for ca2, sa2 in _turns(k, exact)]
    short = min(sum(1 for x, y in p if 0 <= x < n and 0 <= y < n) for p in lines) or 1
    # the fords (points along every line), the same on every copy; High water: at the planned
    # bridges
    fords = [0] + [int(short * f) for f in ((0.35, 0.7) if spokes else (0.52,) if short < 90
                                            else (0.38, 0.72))]
    if g.water == "islands":            # (their lines start off the map)
        mid = int(0.8 * n)
        fords = [mid - 22, mid, mid + 22]
    pools = []
    if g.water == "normal":
        pools = [int(short * (f + rng.uniform(-0.05, 0.05)))
                 for f in ((0.24, 0.62) if short > 50 else (0.7,))]
    wbed, wbar, wl, wr = _wave(rng), _wave(rng), _wave(rng), _wave(rng)
    # everything that only depends on the place along the river
    lo, span = BED_BANK[0], BED_BANK[1] - BED_BANK[0]
    prof = []
    for s in range(max(len(p) for p in lines)):
        prof.append((half * (1.0 + 0.2 * _wob(wbed, s * 0.11)),
                     lo + span * (0.5 + 0.5 * _wob(wl, s * 0.16)),
                     lo + span * (0.5 + 0.5 * _wob(wr, s * 0.16)),
                     min(abs(s - q) for q in fords),
                     min((abs(s - q) for q in pools), default=99),
                     half * 0.8 * _wob(wbar, s * 0.12)))
    det, keep = g.detail, g.theme_keep
    bed: Dict[int, Tuple[float, int, List[Point]]] = {}
    for line in lines:
        for i, (d, s) in _brush(n, line, half * 1.2 + BED_BANK[1] + 2.0).items():
            if i not in bed or d < bed[i][0]:
                bed[i] = (d, s, line)
    made = []
    floor = g.m.dry_bed = bytearray(n * n)
    for i in sorted(bed):
        if kw[i]:
            continue
        d, s, line = bed[i]
        h, wa, wb, gap, pool, bar = prof[s]
        x, y = i % n + 0.5, i // n + 0.5
        (x0, y0), (x1, y1) = line[max(0, s - 2)], line[min(len(line) - 1, s + 2)]
        left = (x1 - x0) * (y - line[s][1]) - (y1 - y0) * (x - line[s][0]) > 0
        dt = det[i] - 0.5
        h += dt * 1.6
        w = (wa if left else wb) + dt * 1.8
        if d <= h:
            keep[i] = floor[i] = 1
            if pool + d < 6.0 and math.hypot(pool, d) < 2.6 + 2.2 * dt \
                    and g.dist_to_starts(x, y) > 14.0:
                t[i] = WATER            # a leftover puddle
            elif d > h - 1.3 and dt > -0.1:
                t[i] = ROCK             # pebbles below the bank
            else:                       # brown silt with bars of sand
                t[i] = (SAND if d > wet_r + 0.5 and abs((d if left else -d) - bar) < 1.8 + dt
                        else DIRT)
        elif (d <= h + w and gap > 2.9 + (d - h) * 0.4 and t[i] != WATER
              and g.dist_to_starts(x, y) > BASE_BOWL + 1.0):
            t[i] = MOUNTAIN
            made.append(i)
        elif d <= h + w + 1.5:
            keep[i] = 1
            if t[i] == MOUNTAIN:
                t[i] = ROCK
    _foothills(g, rng, made)


# ---------------------------------------------------------------------------
# the big ruined city
# ---------------------------------------------------------------------------

def build_big_city(g, city: Tuple[int, int, int, int]) -> None:
    """The city ``city`` (centre, half sizes) of the "city" theme: two-lane streets on an
    irregular grid that is the same seen from every side (4 quarter turns), three-lane avenues
    every few blocks and a wider one through the middle, squares, burnt out lots and blocks of
    ruins (:func:`_city_block`); a ragged outline."""
    rng = _stream(g, "bigcity")
    n, t = g.n, g.t
    cx, cy, hw, _hh = city
    # streets left / above of the centre, then mirrored: (offset of the first lane, lanes)
    half: List[Tuple[int, int]] = []
    at, j = 2, 0                        # (the middle avenue covers the lanes -2 .. 1)
    while at < hw + 2:
        at += rng.choice((5, 6, 6, 7))
        j += 1
        lanes = 3 if j % 3 == 0 else 2
        half.append((at, lanes))
        at += lanes
    lanes_at = set(range(-2, 2))
    for off, lanes in half:
        lanes_at.update(range(off, off + lanes))
        lanes_at.update(-1 - q for q in range(off, off + lanes))
    lo, hi = -hw - 4, hw + 4
    depth = {}
    for y in range(max(1, cy + lo), min(n - 1, cy + hi)):
        for x in range(max(1, cx + lo), min(n - 1, cx + hi)):
            depth[y * n + x] = _city_depth(g, x + 0.5, y + 0.5)
    for i, d in depth.items():
        x, y = i % n, i // n
        if g.protect[i] or t[i] == WATER:
            continue
        street = (x - cx in lanes_at) or (y - cy in lanes_at)
        if street and (d > 0 or rng.random() < 0.75 + 0.2 * d):
            t[i] = RUBBLE if rng.random() < 0.06 else ROAD
        elif d > 0 and rng.random() < min(0.8, 0.3 + 0.1 * d):
            t[i] = RUBBLE if rng.random() < 0.6 else DIRT
    # the blocks between the streets
    edges = sorted(lanes_at)
    spans = [(a + 1, b - 1) for a, b in zip(edges, edges[1:]) if b - a > 1]
    for ax, bx in spans:
        for ay, by in spans:
            x0, x1, y0, y1 = cx + ax, cx + bx, cy + ay, cy + by
            d = depth.get(((y0 + y1) // 2) * n + (x0 + x1) // 2, -9.0)
            if d < 1.0:
                continue
            u = rng.random()
            if u < 0.13:                # a square, or a burnt out lot
                paved = u < 0.07
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        i = y * n + x
                        if t[i] != WATER and not g.protect[i]:
                            v = rng.random()
                            t[i] = ((ROAD if v < 0.8 else RUBBLE) if paved
                                    else (DIRT if v < 0.7 else RUBBLE))
                continue
            _city_block(g, rng, x0, y0, x1, y1, d)


def _city_block(g, rng: random.Random, x0: int, y0: int, x1: int, y1: int, d: float) -> None:
    """Up to four ruined houses with narrow alleys between them on a block of the big city,
    ``d`` tiles inside its outline: denser and higher towards the middle."""
    n, t, det = g.n, g.t, g.detail

    def lots(a: int, b: int) -> List[Tuple[int, int]]:
        size = b - a                    # (one less than the tiles from a to b: the alley)
        if size < 4:
            return [(a, min(b, a + 2))]
        first = min(3, size // 2 + (size % 2 and rng.random() < 0.5))
        return [(a, a + first - 1), (b - min(3, size - first) + 1, b)]

    for ax, bx in lots(x0, x1):
        for ay, by in lots(y0, y1):
            if rng.random() > min(0.92, 0.45 + 0.06 * d):
                continue
            cx0, cy0 = ax, ay
            if bx - ax > 1 and rng.random() < 0.3:
                cx0 += 1
            if by - ay > 1 and rng.random() < 0.3:
                cy0 += 1
            tiles = [y * n + x for y in range(cy0, by + 1) for x in range(cx0, bx + 1)]
            if any(t[i] in (WATER, RUIN, OIL) or g.protect[i] or not g.inb(i % n, i // n, 2)
                   for i in tiles):
                continue
            dn = min(1.0, d / 22.0)
            height = 26 + dn * 44 + rng.uniform(-10, 18) + det[tiles[0]] * 10
            g.ruins.append(Ruin(cx0, cy0, bx - cx0 + 1, by - cy0 + 1,
                                max(18.0, min(96.0, height)), rng.randrange(1 << 30),
                                damage=min(1.0, rng.uniform(0.2, 0.9))))
            for i in tiles:
                t[i] = RUIN

# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------

def _route_plan(g, rng: random.Random, k: int, R: float) -> List[Tuple[str, float, float]]:
    """The route classes of this map: ``(kind, shape, width)``, each laid ``k`` times.

    "hub": from a base to the middle of the map, where all of them meet; "side": from a base to
    its neighbour, ``shape`` tiles from the centre half way.  One class is a narrow pass, the
    rest open flanks; which one is which varies.  No hub where the centre is water."""
    n = g.n
    c = n / 2.0
    hub = g.has_plant_spot and not any(
        g.keep_water[(int(c) + y) * n + int(c) + x] for x in (-3, 0, 3) for y in (-3, 0, 3))
    narrow, wide = rng.uniform(*PASS_WIDTH), rng.uniform(*FLANK_WIDTH)
    # how far out a side route can go: as far as the map edge lets it
    sx, sy = g.start_centre(0)
    b = math.atan2(sy - c, sx - c) + math.pi / k
    edge = min((c - ROUTE_MARGIN - 4.0) / max(abs(math.cos(b + math.tau * j / k)),
                                              abs(math.sin(b + math.tau * j / k)), 1e-6)
               for j in range(k))
    rmin = g.theme_rmin
    if k == 2:
        far = max(rmin, min(edge, R * rng.uniform(0.55, 0.85)))
        if hub:
            return [("hub", 0.0, narrow), ("side", far, wide)]
        near = max(rmin, 0.42 * R)
        return [("side", far, wide)] + ([("side", near, narrow)] if n >= 128 else [])
    chord = R * math.cos(math.pi / k)       # (the straight line between two bases)
    straight = min(edge, max(rmin, chord * rng.uniform(0.95, 1.03)))
    out = []
    if not hub:
        out = [("side", straight, wide)]
    elif rng.random() < 0.5:
        out = [("side", straight, narrow), ("hub", 0.0, wide)]
    else:
        bow = chord * (rng.uniform(1.2, 1.5) if k == 3 else rng.uniform(0.82, 0.95))
        out = [("side", min(edge, max(rmin, bow)), wide), ("hub", 0.0, narrow)]
    if n >= 160 and k <= 4 or not hub and n >= 128:     # room for one more
        first = out[0][1]
        second = first * 0.66 if first * 0.66 >= max(rmin, 24.0) else first * 1.45
        if max(rmin, 20.0) <= second <= edge:
            out.append(("side", second, narrow if out[0][2] == wide else wide * 0.85))
    return out


def _guide(kind: str, shape: float, S0: Point, k: int) -> List[Point]:
    """The guide line of a route about the map centre: a hub route runs straight in, a side
    route in one bow (round the centre) that is ``shape`` tiles from it half way."""
    R = math.hypot(*S0)
    a0 = math.atan2(S0[1], S0[0])
    steps = max(8, int(R / 3.0))
    if kind == "hub":
        return [(S0[0] * (1 - j / steps), S0[1] * (1 - j / steps)) for j in range(steps + 1)]
    out = []
    steps *= 2
    mid = R * math.cos(math.pi / k) if k > 2 else 0.0
    for j in range(steps + 1):
        u = j / steps
        s = math.sin(math.pi * u)
        if k == 2:                          # half an ellipse
            r1, r2 = R * math.cos(math.pi * u), shape * s
            out.append((math.cos(a0) * r1 - math.sin(a0) * r2,
                        math.sin(a0) * r1 + math.cos(a0) * r2))
        else:                               # the straight line, bent in or out
            th = math.tau / k * (u - 0.5)
            r = mid / math.cos(th) * (1.0 + (shape / mid - 1.0) * s * s)
            a = a0 + math.tau / k * u
            out.append((math.cos(a) * r, math.sin(a) * r))
    return out


def _find_route(g, guide: Sequence[Point], turns, taken: Sequence[Point], S: Sequence[Point],
                band: int) -> Optional[List[Point]]:
    """The cheapest way along ``guide`` (points about the map centre) for all its turned
    copies at once, on cells of 2x2 tiles within ``band`` cells of the guide.  Wanders with
    the terrain noise; keeps off lakes (a river may be crossed), away from the routes
    ``taken`` and, on canyon maps, in the valleys."""
    n, t, kw = g.n, g.t, g.keep_water
    c = n / 2.0
    N = (n + 1) // 2
    deep = g.deepw if g.deepw is not None else (kw if g._deep_wall else None)
    basin = g._basin_core
    rough = 2.6 if g.map_type == "canyon" else 0.35
    lo, hi = ROUTE_MARGIN - 1.0, n - ROUTE_MARGIN + 1.0
    share = 1.0 / len(turns)
    apart = ROUTE_APART * ROUTE_APART
    # the cells round the guide line (which may lead off the map)
    lim = c - ROUTE_MARGIN - 3.0
    cells = [(int((max(-lim, min(lim, x)) + c) // 2), int((max(-lim, min(lim, y)) + c) // 2))
             for x, y in guide]
    off: Dict[Tuple[int, int], int] = {}
    front = []
    for p, q in zip(cells, cells[1:]):
        m = max(abs(p[0] - q[0]), abs(p[1] - q[1]), 1)
        for j in range(m + 1):
            cc = (p[0] + (q[0] - p[0]) * j // m, p[1] + (q[1] - p[1]) * j // m)
            if cc not in off:
                off[cc] = 0
                front.append(cc)
    for d in range(1, band + 1):
        nxt = []
        for x, y in front:
            for dx, dy in _N4:
                q = (x + dx, y + dy)
                if q not in off and 0 <= q[0] < N and 0 <= q[1] < N:
                    off[q] = d
                    nxt.append(q)
        front = nxt
    warp, elev = g.warp, g.elev
    W = BRIDGE_MAX_LEN // 2

    def price(q: Tuple[int, int]) -> float:
        x, y = 2 * q[0] + 1 - c, 2 * q[1] + 1 - c
        v = 1.0 + 0.012 * off[q] ** 2
        for ca, sa in turns:
            px, py = c + x * ca - y * sa, c + x * sa + y * ca
            if not (lo <= px < hi and lo <= py < hi):
                return math.inf
            i = int(py) * n + int(px)
            v += 4.0 * share * abs(warp[i] + elev[i] - 1.0)
            if t[i] == WATER and all(t[j] == WATER for j in (i - W, i + W, i - W * n, i + W * n)
                                     if 0 <= j < n * n):
                v += 25.0               # (too wide for a bridge)
            if kw[i]:
                if (deep is not None and deep[i]) or (basin is not None and basin[i]):
                    return math.inf
                v += 9.0 * share
            elif t[i] == WATER:
                v += 7.0
            elif t[i] == MOUNTAIN:
                v += rough * share
        if taken and all((x - sx) ** 2 + (y - sy) ** 2 > 256.0 for sx, sy in S):
            d = min((x - px) ** 2 + (y - py) ** 2 for px, py in taken)
            if d < apart:
                v += 5.0 * (1.0 - d / apart)
        return v

    src, dst = cells[0], cells[-1]
    cost: Dict[Tuple[int, int], float] = {}
    dist = {src: 0.0}
    prev: Dict[Tuple[int, int], Tuple[int, int]] = {}
    heap = [(0.0, src)]
    done = set()
    while heap:
        d, q = heapq.heappop(heap)
        if q in done:
            continue
        done.add(q)
        if q == dst:
            break
        for dx, dy in _N8:
            p = (q[0] + dx, q[1] + dy)
            if p in done or p not in off:
                continue
            v = cost.get(p)
            if v is None:
                v = cost[p] = 1.0 if p == dst else price(p)
            nd = d + v * (1.4142 if dx and dy else 1.0)
            if nd < dist.get(p, math.inf):
                dist[p] = nd
                prev[p] = q
                heapq.heappush(heap, (nd, p))
    if dst not in prev:
        return None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    pts = [(2 * x + 1 - c, 2 * y + 1 - c) for x, y in reversed(path)]
    pts[0], pts[-1] = guide[0], guide[-1]
    for _ in range(2):                      # round off the corners of the cell path
        pts = [pts[0]] + [((a[0] + 2 * b[0] + d[0]) / 4.0, (a[1] + 2 * b[1] + d[1]) / 4.0)
                          for a, b, d in zip(pts, pts[1:], pts[2:])] + [pts[-1]]
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        m = max(1, int(math.hypot(x1 - x0, y1 - y0) + 0.5))
        out += [(x0 + (x1 - x0) * j / m, y0 + (y1 - y0) * j / m) for j in range(1, m + 1)]
    return out


def carve_routes(g) -> None:
    """Open several separate ways between the bases (:func:`_route_plan`), the same for every
    player: a path is planned once for all its turned copies (:func:`_find_route`), then its
    mountains turn into rock and ponds in the way dry up.  A narrow pass gets walls where it
    would run over open land.  ``g.route_mask`` keeps plateaus, blocks of ruins and landmarks
    off; crossings of rivers and lakes are bridged later (:func:`place_route_bridges`).
    Nothing on "islands"."""
    g.route_crossings = []
    g.routes = []
    if g.water == "islands" or g.np < 2:
        return
    n = g.n
    c = n / 2.0
    rng = _stream(g, "routes")
    k, exact = symmetry(g)
    turns = _turns(k, exact)
    # (the bases are jittered copies of each other: use the mean one)
    S0 = _mean_start(g, turns)
    R = math.hypot(*S0)
    ends = [(S0[0] * ca - S0[1] * sa, S0[0] * sa + S0[1] * ca) for ca, sa in turns]
    taken: List[Point] = []
    laid = []
    for kind, shape, width in _route_plan(g, rng, k, R):
        guide = _guide(kind, shape, S0, k)
        path = (_find_route(g, guide, turns, taken, ends, ROUTE_BAND // 2 + 1)
                or _find_route(g, guide, turns, taken, ends, ROUTE_BAND + 3))
        if path is None:
            continue
        near = path[2::4]
        for ca, sa in turns:
            taken += [(x * ca - y * sa, x * sa + y * ca) for x, y in near]
        laid.append((kind, width, path))
    for kind, width, path in laid:
        copies = [[(c + x * ca - y * sa, c + x * sa + y * ca) for x, y in path]
                  for ca, sa in turns]
        g.routes.append((kind, width, copies))
        _carve_route(g, rng, copies, width)
    if any(kind == "hub" for kind, _w, _p in laid) and g.map_type != "city":
        _open_disc(g, c, c, HUB_R)
    if g.map_type in ("mixed", "mountain", "open"):
        for kind, width, copies in g.routes:
            if width < 5.0:
                _pass_walls(g, rng, copies, width, kind == "hub")


def _mean_start(g, turns) -> Point:
    """The mean of all bases turned back onto the first one (about the map centre)."""
    c = g.n / 2.0
    sx, sy = g.start_centre(0)
    x0, y0 = sx - c, sy - c
    mx = my = 0.0
    m = 0
    for ca, sa in turns:
        ex, ey = x0 * ca - y0 * sa, x0 * sa + y0 * ca
        p = min(range(g.np), key=lambda q: (g.start_centre(q)[0] - c - ex) ** 2
                + (g.start_centre(q)[1] - c - ey) ** 2)
        px, py = g.start_centre(p)
        px, py = px - c, py - c
        if math.hypot(px - ex, py - ey) > 12.0:
            continue                    # (one player: nobody in the other corner)
        m += 1
        mx += px * ca + py * sa
        my += py * ca - px * sa
    return mx / m, my / m


def _ground(g, i: int, rim: bool) -> int:
    """The floor of a cleared mountain tile."""
    d = g.detail[i]
    if rim:
        return ROCK
    return ROCK if d > 0.58 else (DIRT if d > 0.36 else SAND)


def _open_disc(g, x: float, y: float, r: float) -> None:
    n, t = g.n, g.t
    for i, (d, _k) in _brush(n, [(x, y)], r + 2.0).items():
        if d <= r + (g.detail[i] - 0.5) * 3.0 and not g.keep_water[i]:
            g.route_mask[i] = 2
            if t[i] == MOUNTAIN:
                t[i] = _ground(g, i, d > r - 1.0)


def _in_city(g, x: float, y: float) -> bool:
    return bool(g.big_cities) and _city_depth(g, x, y) > 0.0


def _carve_route(g, rng: random.Random, copies, width: float) -> None:
    n, t, kw, mask, det = g.n, g.t, g.keep_water, g.route_mask, g.detail
    wave = _wave(rng)
    r0 = width / 2.0
    radius = [r0 * (1.0 + 0.24 * _wob(wave, s * 0.14)) for s in range(len(copies[0]))]
    crossings: Dict[int, List[Tuple[int, int, int]]] = {}
    for j, pts in enumerate(copies):
        # ponds in the way dry up, rivers and lakes get a bridge
        s = 0
        while s < len(pts):
            x, y = pts[s]
            i = int(y) * n + int(x)
            if not (0 <= x < n and 0 <= y < n) or t[i] != WATER:
                s += 1
                continue
            if not kw[i] and _dry_pond(g, i):
                continue
            e = s
            while e + 1 < len(pts) and t[int(pts[e + 1][1]) * n + int(pts[e + 1][0])] == WATER:
                e += 1
            crossings.setdefault(j, []).append((s, e, 1 if kw[i] else 0))
            s = e + 1
        for i, (d, s) in _brush(n, pts, r0 * 1.24 + 1.4).items():
            r = max(1.5, radius[s] + (det[i] - 0.5) * 2.2)
            if d > r or kw[i] or _in_city(g, i % n + 0.5, i // n + 0.5):
                continue
            mask[i] = 2 if d <= ROUTE_CORE else 1
            if t[i] == MOUNTAIN:
                t[i] = _ground(g, i, d > r - 1.0)
    # network crossings lie at the same point of every copy: one group, built all or none;
    # over the random lakes of "normal" water each one stands alone
    for q in range(min((len(crossings.get(j, ())) for j in range(len(copies))), default=0)):
        runs = [crossings[j][q] for j in range(len(copies))]
        if all(r[2] for r in runs) and max(r[0] for r in runs) - min(r[0] for r in runs) <= 6:
            g.route_crossings.append([_crossing(copies[j], r) for j, r in enumerate(runs)])
            for j in range(len(copies)):
                crossings[j][q] = (0, 0, -1)
    for j in sorted(crossings):
        g.route_crossings += [[_crossing(copies[j], r)] for r in crossings[j] if r[2] >= 0]


def _dry_pond(g, i: int) -> bool:
    """Dry up the pond tile ``i`` lies in, if it is one (at most ``ROUTE_POND`` tiles)."""
    n, t = g.n, g.t
    comp = [i]
    seen = {i}
    for q in comp:
        x = q % n
        for p, ok in ((q - 1, x > 0), (q + 1, x < n - 1), (q - n, q >= n), (q + n, q < n * n - n)):
            if ok and p not in seen and t[p] == WATER:
                if g.keep_water[p] or len(comp) >= ROUTE_POND:
                    return False
                seen.add(p)
                comp.append(p)
    for q in comp:
        t[q] = DIRT
    return True


def _crossing(pts, run) -> Tuple[float, float, bool, Point]:
    """(x, y, horizontal, direction along the river) of a bridge where a route crosses the
    water between its points ``run``: across the river, whatever way the route bends."""
    s, e = run[0], run[1]
    x0, y0 = pts[max(0, s - 2)]
    x1, y1 = pts[min(len(pts) - 1, e + 2)]
    x, y = pts[(s + e) // 2]
    horizontal = abs(x1 - x0) >= abs(y1 - y0)
    return x, y, horizontal, ((0.0, 1.0) if horizontal else (1.0, 0.0))


def place_route_bridges(g) -> None:
    """Bridge the routes' water crossings (before the other planned bridges, which keep a
    distance), straight across or along the other axis."""
    if not g.route_crossings:
        return
    n = g.n
    groups = []
    for cand in g.route_crossings:
        for x, y, _h, _a in cand:           # (free ends: no mountain right at the bank)
            _open_disc(g, x, y, 5.0)
        tries = [cand, [(x, y, not h, (a[1], a[0])) for x, y, h, a in cand]]
        groups.append(tries)
    g._build_bridge_groups(groups)


def _pass_walls(g, rng: random.Random, copies, width: float, hub: bool) -> None:
    """Ridges along both sides of a narrow pass where it runs over open land (on "open" maps
    fewer), so that it is a pass; with breaks, never near a base, the hub or another route."""
    n, t, kw = g.n, g.t, g.keep_water
    L = len(copies[0])
    for side in (1, -1):
        gate, size = _wave(rng), _wave(rng)
        lim = 0.45 if g.map_type == "open" else -0.12
        s = int(0.12 * L)
        plan = []
        while s < (L - 13 if hub else int(0.88 * L)):
            if _wob(gate, s * 0.09) > lim:
                plan.append((s, 1.9 + 1.1 * _wob(size, s * 0.23)))
            s += 2
        for pts in copies:
            for s, r in plan:
                (x0, y0), (x1, y1) = pts[max(0, s - 2)], pts[min(L - 1, s + 2)]
                dx, dy = x1 - x0, y1 - y0
                ln = math.hypot(dx, dy) or 1.0
                q = side * (width * 0.62 + r + 0.7) / ln
                x, y = pts[s][0] - dy * q, pts[s][1] + dx * q
                if g.dist_to_starts(x, y) < 18.0 + r:
                    continue
                for yy in range(int(y - r) - 1, int(y + r) + 2):
                    for xx in range(int(x - r) - 1, int(x + r) + 2):
                        if not (0 <= xx < n and 0 <= yy < n):
                            continue
                        i = yy * n + xx
                        if (math.hypot(xx + 0.5 - x, yy + 0.5 - y)
                                <= r + (g.detail[i] - 0.5) * 2.0 and t[i] in (SAND, DIRT, ROCK)
                                and not g.route_mask[i] and not kw[i] and not g.protect[i]):
                            t[i] = MOUNTAIN


# ---------------------------------------------------------------------------
# measuring
# ---------------------------------------------------------------------------

def find_ways(m, a: int, b: int, max_ways: int = 3) -> List[List[int]]:
    """Separate ground ways between the bases of players ``a`` and ``b`` of a finished map
    (tile indices): the shortest one, then again and again the shortest that stays more than
    ``WAY_BLOCK`` tiles away from the ones before (except near the two bases)."""
    n, t = m.width, m.tiles
    w = n + 2                               # (bordered: no edge tests in the search)
    free = bytearray(w * w)
    for y in range(n):
        free[(y + 1) * w + 1:(y + 1) * w + 1 + n] = t[y * n:(y + 1) * n].translate(_PASSABLE_LUT)
    ends = [(sx + 1, sy + 1) for sx, sy in (m.start_positions[a], m.start_positions[b])]
    src, dst = ((y + 1) * w + x + 1 for x, y in ends)
    disc = [(dx, dy) for dy in range(-WAY_BLOCK, WAY_BLOCK + 1)
            for dx in range(-WAY_BLOCK, WAY_BLOCK + 1) if dx * dx + dy * dy <= WAY_BLOCK ** 2]
    r2 = WAY_BASE ** 2
    out: List[List[int]] = []
    while len(out) < max_ways:
        dist = [0] * (w * w)                # (steps from ``src`` + 1; 0: not seen)
        dist[src] = 1
        front = [src]
        d = 1
        while front and not dist[dst]:
            d += 1
            nxt = []
            for i in front:
                for j in (i - 1, i + 1, i - w, i + w):
                    if free[j] and not dist[j]:
                        dist[j] = d
                        nxt.append(j)
            front = nxt
        if not dist[dst]:
            break
        # of all shortest ways the one nearest the straight line between the bases
        path = [dst]
        while path[-1] != src:
            i = path[-1]
            d = dist[i] - 1
            path.append(min((j for j in (i - 1, i + 1, i - w, i + w) if dist[j] == d),
                            key=lambda j: (sum(math.hypot(j % w - 1 - ex, j // w - 1 - ey)
                                               for ex, ey in ends), j)))
        out.append([(i // w - 1) * n + i % w - 1 for i in reversed(path)])
        for i in path:
            x, y = i % w - 1, i // w - 1
            for dx, dy in disc:
                xx, yy = x + dx, y + dy
                if 0 <= xx < n and 0 <= yy < n and all(
                        (xx - ex) ** 2 + (yy - ey) ** 2 > r2 for ex, ey in ends):
                    free[(yy + 1) * w + xx + 1] = 0
    return out


def count_ways(m, a: int, b: int, max_ways: int = 3) -> int:
    """How many separate ground ways join the bases of ``a`` and ``b`` (:func:`find_ways`)."""
    return len(find_ways(m, a, b, max_ways))


def neighbour_pairs(m) -> List[Tuple[int, int]]:
    """The pairs of bases next to each other round the map centre."""
    c = m.width / 2.0
    sp = m.start_positions
    k = len(sp)
    if k < 2:
        return []
    order = sorted(range(k), key=lambda p: math.atan2(sp[p][1] + 1.5 - c, sp[p][0] + 1.5 - c))
    return [(order[i], order[(i + 1) % k]) for i in range(k if k > 2 else 1)]
