"""Scenery of generator 8 maps (docs/ARCHITECTURE.md section 102): dunes, dead forests and
wreck fields, an overlay (``GameMap.scenery``) that slows ground units down.

:func:`place_scenery` runs on the finished map and changes nothing but the overlay.  Tile sets
are big integers (bit ``y * n + x``): growing, shifting and counting them costs microseconds, so
even a giant map takes a few hundredths of a second.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

from .mapgen import (_WATER_SURFACE_LUT, BRIDGE, CLIFF, DIRT, MOUNTAIN, OIL, PASSABLE_TILES, RAMP,
                     ROAD, ROCK, RUIN, SAND, SCENERY_DUNE, SCENERY_FOREST, SCENERY_WRECKS, GameMap,
                     _rotations, variant_seed)

#: share of the walkable land under scenery (drawn per map) and how the kinds split it:
#: (dunes, dead forest, wreck fields) per map type
COVER = (0.07, 0.10)
MIX: Dict[str, Tuple[float, float, float]] = {
    "open": (0.60, 0.27, 0.13), "mixed": (0.42, 0.38, 0.20), "mountain": (0.32, 0.44, 0.24),
    "canyon": (0.38, 0.34, 0.28), "crater": (0.52, 0.22, 0.26), "city": (0.22, 0.25, 0.53),
    "riverbed": (0.27, 0.58, 0.15)}
#: canyon floors are narrow enough as they are
COVER_MULT = {"canyon": 0.72, "mountain": 0.9}
#: no scenery within this many tiles of a start, nor this near the map border
START_KEEP = 11.5
BORDER_KEEP = 2
#: passages up to NARROW - 1 tiles wide stay free
NARROW = 5
#: a shape is only placed where at least this much of it fits, in every copy
FIT_MIN = 0.62
TRIES = 2700
#: where a rotated copy is tried (tiles off its exact spot, nearest first)
SHIFTS = tuple(sorted(((x, y) for x in range(-10, 11, 2) for y in range(-10, 11, 2)
                       if x * x + y * y <= 100), key=lambda p: (p[0] ** 2 + p[1] ** 2, p)))

Shape = Tuple[int, int, int, int]           # bits (at the origin), w, h, tiles


def wind(m: GameMap) -> float:
    """Direction the prevailing wind of ``m`` blows to (radians, x right / y down).  Within 50
    degrees of the axis of the sun light, so the crests across it have a lit and a dark side."""
    # (the renderer asks again on the finished map, which carries the plain seed)
    rng = random.Random(f"wasteland-wind:{variant_seed(m.seed, m.variant)}:{m.width}")
    return math.pi / 4 + math.radians(rng.uniform(-50, 50)) + (math.pi if rng.random() < 0.5 else 0.0)


class _Bits:
    """Tile set helpers for one ``n`` x ``n`` map (bit ``y * n + x``)."""

    def __init__(self, n: int):
        self.n = n
        self.nn = n * n
        row = (1 << n) - 1
        self.all = (1 << self.nn) - 1
        ones = self.all // row                      # bit 0 of every row
        self.not_first = self.all ^ ones            # x > 0
        self.not_last = self.all ^ (ones << (n - 1))

    def of(self, flags: bytes) -> int:
        """The set of the tiles whose byte is 1 (bytes 0 / 1)."""
        return int(flags[::-1].translate(_DIGITS), 2)

    def flags(self, bits: int) -> bytes:
        """0 / 1 per tile."""
        return format(bits, f"0{self.nn}b").encode()[::-1].translate(_UNDIGITS)

    def mirror(self, bits: int) -> int:
        """Point-mirrored through the map centre."""
        return int(format(bits, f"0{self.nn}b")[::-1], 2)

    def grow(self, b: int, r: int = 1) -> int:
        for _ in range(r):
            b |= (b & self.not_last) << 1 | (b & self.not_first) >> 1
            b |= (b << self.n) & self.all | b >> self.n
        return b

    def opened(self, b: int, k: int) -> int:
        """The part of ``b`` a ``k`` x ``k`` square inside ``b`` can reach."""
        e = b
        for _ in range(k - 1):
            e &= (e & self.not_first) >> 1
        for _ in range(k - 1):
            e &= e >> self.n
        for _ in range(k - 1):
            e |= (e & self.not_last) << 1
        for _ in range(k - 1):
            e |= e << self.n
        return e


_DIGITS = bytes(49 if i else 48 for i in range(256))
_UNDIGITS = bytes(1 if i == 49 else 0 for i in range(256))


def _lut(*kinds: int) -> bytes:
    return bytes(1 if i in kinds else 0 for i in range(256))


def _shape(n: int, tiles: List[Tuple[int, int]]) -> Shape:
    x0, y0 = min(x for x, _ in tiles), min(y for _, y in tiles)
    bits = 0
    for x, y in tiles:
        bits |= 1 << ((y - y0) * n + x - x0)
    return (bits, max(x for x, _ in tiles) - x0 + 1, max(y for _, y in tiles) - y0 + 1, len(tiles))


def _blob(rng: random.Random, n: int, r: float, stretch: float) -> Shape:
    """An irregular, elongated patch of mean radius ``r``."""
    a0, p2, p3 = (rng.uniform(0, 2 * math.pi) for _ in range(3))
    k2, k3 = rng.uniform(0.08, 0.24), rng.uniform(0.08, 0.2)
    ca, sa = math.cos(a0), math.sin(a0)
    R = int(r * stretch * 1.45) + 1
    out = []
    for y in range(-R, R + 1):
        for x in range(-R, R + 1):
            u, v = (x * ca + y * sa) / stretch, (y * ca - x * sa) * stretch
            a = math.atan2(v, u)
            if math.hypot(u, v) <= r * (1 + k2 * math.sin(2 * a + p2) + k3 * math.sin(3 * a + p3)):
                out.append((x, y))
    return _shape(n, out)


def _crescent(n: int, length: float, half: float, bend: float, w: float) -> Shape:
    """One dune: a crest of ``length`` tiles across the wind ``w`` (radians), ``half`` wide at
    the middle, its horns bent ``bend`` tiles down the wind."""
    cw, sw = math.cos(w), math.sin(w)
    R = int(length / 2 + bend) + 2
    out = []
    for y in range(-R, R + 1):
        for x in range(-R, R + 1):
            v, u = x * cw + y * sw, (y * cw - x * sw) / (length / 2)
            if abs(u) <= 1 and abs(v - bend * (u * u - 0.4)) <= 0.45 + half * (1 - u * u):
                out.append((x, y))
    return _shape(n, out)


class _Placer:
    """Places shapes in symmetric groups: exact mirror pairs through the map centre
    with 1 or 2 players, ``k`` copies on the rotated spots with more (4: at 90 degrees, so both
    pairs of corners get the same).  The terrain is not symmetric, so a rotated copy may lie a few
    tiles off (SHIFTS); a group is dropped when one of its copies does not fit."""

    def __init__(self, m: GameMap):
        self.n = m.width
        self.b = _Bits(m.width)
        self.turns = m.num_players if m.num_players > 2 else 1
        self.used = 0

    def spots(self, x: int, y: int) -> List[Tuple[int, int]]:
        if self.turns == 1:
            return [(x, y)]
        return _rotations(self.n, x + 0.5, y + 0.5, self.turns)

    def _copy(self, free: int, shapes: List[Tuple[Shape, int, int]], x: int, y: int,
              need: int) -> int:
        """The tiles the ``shapes`` (with offsets of their centres) cover round tile ``(x, y)``;
        0 when fewer than ``need`` of them fit."""
        n, b = self.n, self.b
        out = got = 0
        for (bits, w, h, area), dx, dy in shapes:
            x0, y0 = x + dx - w // 2, y + dy - h // 2
            if x0 < 0 or y0 < 0 or x0 + w > n or y0 + h > n:
                continue
            s = y0 * n + x0
            fit = bits & (free >> s)
            if fit.bit_count() < area * FIT_MIN:
                continue
            fit = b.opened(fit, 2)              # no single-tile tails
            if fit.bit_count() < area * FIT_MIN:
                continue
            got += 1
            out |= fit << s
        return out if got >= need else 0

    def fits(self, free: int, shapes: List[Tuple[Shape, int, int]], x: int, y: int,
             need: int) -> Tuple[int, int]:
        """(tile set, tiles) of the whole symmetric group, (0, 0) when it does not fit."""
        b = self.b
        spots = self.spots(x, y)
        parts: List[int] = []
        for sx, sy in spots:
            for dx, dy in SHIFTS if parts else ((0, 0),):
                part = self._copy(free, shapes, sx + dx, sy + dy, need)
                if part and (not parts or 0.75 < part.bit_count() / parts[0].bit_count() < 1.34):
                    parts.append(part)
                    break
            else:
                return 0, 0
        out = 0
        for part in parts:
            out |= part
        placed = sum(part.bit_count() for part in parts)
        if self.turns == 1:
            out |= b.mirror(out)
            placed *= 2
        # two copies in each other near the map centre
        return (out, placed) if out.bit_count() == placed else (0, 0)


def place_scenery(m: GameMap) -> None:
    """Fill ``m.scenery`` (a finished map)."""
    n, t = m.width, bytes(m.tiles)
    rng = random.Random(f"wasteland-scenery:{m.seed}:{m.width}")
    pl = _Placer(m)
    b = pl.b

    def of(*kinds: int) -> int:
        return b.of(t.translate(_lut(*kinds)))

    # where scenery may lie at all: open SAND / DIRT / ROCK, clear of everything built
    walk = of(*(PASSABLE_TILES - {BRIDGE, RAMP}))
    rail = b.of(bytes(m.rail))
    shallow = b.of(bytes(m.shallow))
    land = (walk & ~shallow).bit_count()
    compound = b.of(bytes(1 if i >= 0 else 0 for i in m._landmark_of))
    roads = of(ROAD)
    ruins = of(RUIN)
    free = of(SAND, DIRT, ROCK)
    free &= b.opened(walk & ~of(OIL) & ~compound & ~shallow, NARROW)
    free &= ~b.grow(of(MOUNTAIN, CLIFF, RUIN) | rail | shallow | b.of(t.translate(_WATER_SURFACE_LUT)))
    free &= ~b.grow(of(OIL, RAMP, BRIDGE) | compound, 2)
    if m.island_of is not None:
        free &= b.of(bytes(1 if i >= 0 else 0 for i in m.island_of))
    border = b.all
    for _ in range(BORDER_KEEP):
        border = border & (border << n) & (border >> n)
        border &= ((border & b.not_last) << 1) & ((border & b.not_first) >> 1)
    free &= border
    keep = 0
    r = int(START_KEEP) + 1
    for sx, sy in m.start_positions:
        for y in range(max(0, sy + 1 - r), min(n, sy + 2 + r)):
            for x in range(max(0, sx + 1 - r), min(n, sx + 2 + r)):
                if (x - sx - 1) ** 2 + (y - sy - 1) ** 2 < START_KEEP ** 2:
                    keep |= 1 << (y * n + x)
    free &= ~keep
    off_road = ~b.grow(roads)

    # ground a kind prefers: forests near water and in the lowlands (and along a theme's dry
    # river bed), wrecks near roads and ruins
    hs = m.heights
    order = sorted(hs[i] for i in range(0, n * n, 7) if t[i] in (SAND, DIRT))
    low_z = order[len(order) * 3 // 10] if order else 0.0
    low = b.of(bytes(1 if v <= low_z else 0 for v in hs))
    bed = m.dry_bed                             # (mapthemes: the riverbed theme)
    damp = b.grow(b.of(t.translate(_WATER_SURFACE_LUT)) | (b.of(bytes(bed)) if bed else 0), 5)
    near_road = b.grow(roads, 3) | b.grow(ruins, 5)

    mix = [w * rng.uniform(0.7, 1.3) for w in MIX.get(m.map_type, MIX["mixed"])]
    goal = land * rng.uniform(*COVER) * COVER_MULT.get(m.map_type, 1.0)
    want = [goal * w / sum(mix) for w in mix]
    big = min(1.25, max(0.75, n / 128.0))       # slightly larger patches on larger maps
    if pl.turns > 4:
        big *= 0.72                             # five or six copies: small ones find room
    w = wind(m)
    grounds = {SCENERY_DUNE: free & of(SAND) & off_road, SCENERY_FOREST: free & of(SAND, DIRT) & off_road,
               SCENERY_WRECKS: free}
    if pl.turns == 1:                           # both tiles of a mirror pair must allow it
        grounds = {k: g & b.mirror(g) for k, g in grounds.items()}
    # a stock of shapes to pick from (drawing one takes longer than trying a hundred)
    pools = {SCENERY_DUNE: [_dune_field(rng, n, w, big, 1 + j % (4 if pl.turns < 3 else 3))
                            for j in range(12)],
             SCENERY_FOREST: [[(_blob(rng, n, rng.uniform(2.1, 4.3) * big, rng.uniform(1.0, 1.35)),
                                0, 0)] for _ in range(14)],
             SCENERY_WRECKS: [[(_blob(rng, n, rng.uniform(1.5, 2.5), rng.uniform(1.0, 1.3)), 0, 0)]
                              for _ in range(12)]}
    done = {k: 0 for k in grounds}
    got = {k: 0 for k in grounds}

    def fill(kind: int, target: float) -> None:
        ground = grounds[kind]
        f = ground & ~pl.used
        flags = b.flags(ground)
        pool = pools[kind]
        for _ in range(TRIES):
            if got[kind] >= target:
                break
            x, y = rng.randrange(n), rng.randrange(n)
            luck = rng.random()
            i = y * n + x
            if not flags[i]:
                continue
            if kind == SCENERY_FOREST:
                if luck > (1.0 if damp >> i & 1 else 0.5 if low >> i & 1 else 0.12):
                    continue
            elif kind == SCENERY_WRECKS and not near_road >> i & 1 and luck > 0.2:
                continue                        # (only a few battle sites out in the open)
            shapes = pool[rng.randrange(len(pool))]
            bits, k = pl.fits(f, shapes, x, y, (len(shapes) + 1) // 2)
            if not k or got[kind] + k > target * 1.25 + 24:
                continue
            got[kind] += k
            done[kind] |= bits
            pl.used |= b.grow(bits, 2)          # lanes between two patches
            f &= ~pl.used

    # dunes first (they need the most room), then the kind this map type is known for
    rest = [(SCENERY_WRECKS, 2), (SCENERY_FOREST, 1)]
    for kind, i in [(SCENERY_DUNE, 0)] + sorted(rest, key=lambda k: -want[k[1]]):
        fill(kind, want[i])
    # what did not fit (little sand, no lowlands) goes to the other kinds
    for kind, i in ((SCENERY_FOREST, 1), (SCENERY_DUNE, 0), (SCENERY_WRECKS, 2)):
        short = goal - sum(got.values())
        if short > goal * 0.1:
            fill(kind, got[kind] + min(short, want[i] * 0.6))
    sc = m.scenery
    for kind, bits in done.items():
        for i, v in enumerate(b.flags(bits)):
            if v:
                sc[i] = kind


def _dune_field(rng: random.Random, n: int, w: float, big: float, rows: int
                ) -> List[Tuple[Shape, int, int]]:
    """``rows`` staggered crests one behind the other down the wind ``w``."""
    cw, sw = math.cos(w), math.sin(w)
    gap = rng.uniform(3.9, 4.8)
    out = []
    side = rng.choice((-1, 1))
    for j in range(rows):
        along = (j - (rows - 1) / 2.0) * gap
        across = side * rng.uniform(0.5, 2.6)
        side = -side
        s = _crescent(n, rng.uniform(6.5, 11.5) * big, rng.uniform(0.8, 1.25),
                      rng.uniform(0.8, 2.0), w + rng.uniform(-0.15, 0.15))
        out.append((s, int(round(along * cw - across * sw)), int(round(along * sw + across * cw))))
    return out
