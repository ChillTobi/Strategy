"""Procedural post-apocalyptic map generation.

The map is a square grid of tiles (``settings.TILE`` world px each).  A map is
fully determined by ``(seed, size, num_players, resources, map_type)``; save
games therefore only store those plus the remaining oil reserves (see
:meth:`GameMap.to_dict`).

Generation pipeline (all pure Python, deterministic via ``random.Random``):

1. fBm value-noise fields -> desert (SAND), DIRT, ROCK, mountain ridges
   (MOUNTAIN) and lakes (WATER); the map type scales the mountain / water
   share (``MAP_TYPE_TERRAIN``).
2. Start positions: opposite corners (2 players), the four corners (4), or a
   fair ring around the centre (3, 5, 6).
3. 2-7 destroyed cities: a grid of cracked ROAD streets, RUIN blocks (each a
   :class:`Ruin` with a height for 3D extrusion) and RUBBLE; broken highways
   between cities.
4. Start areas are cleared and made buildable.
5. Oil fields: two near every start (each guaranteed to hold a 2x2 block of
   OIL so an oil rig fits) plus a few mirrored (or, for a ring of starts,
   rotated) fields mid-map.
6. Ground connectivity: every start, every oil field and every larger open
   area is made reachable by carving mountain passes / fords / rubble lanes
   (and, except on the classic maps, every start gets a short ground path to
   its own two oil fields).
7. Elevation (``heights``) for hill shading and mountain extrusion.
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

from . import data
from .settings import (MAP_SIZES, MAP_TYPES, MAX_PLAYERS, RESOURCE_EXTRA_FIELDS,
                       RESOURCE_LEVELS, RESOURCE_RESERVE_MULT, WATER_LEVELS)

# ---------------------------------------------------------------------------
# Tile types
# ---------------------------------------------------------------------------

SAND, DIRT, ROCK, ROAD, RUBBLE, WATER, MOUNTAIN, RUIN, OIL = range(9)
#: deck of an intact bridge over water (generator 2+).  A destroyed bridge's
#: tiles are plain WATER again; the :class:`Bridge` object stays.  Everything
#: that draws or floats on water treats BRIDGE as water (``WATER_SURFACE``).
BRIDGE = 9

TILE_NAMES: Dict[int, str] = {
    SAND: "sand", DIRT: "dirt", ROCK: "rock", ROAD: "road", RUBBLE: "rubble",
    WATER: "water", MOUNTAIN: "mountain", RUIN: "ruin", OIL: "oil", BRIDGE: "bridge",
}

#: tiles a ground unit can drive / walk on
PASSABLE_TILES = frozenset((SAND, DIRT, ROCK, ROAD, RUBBLE, OIL, BRIDGE))
#: tiles a (non oil rig) building may be placed on
BUILDABLE_TILES = frozenset((SAND, DIRT, ROCK, ROAD, RUBBLE))
#: water surface: drawn as water, navigable for (future) boats
WATER_SURFACE = frozenset((WATER, BRIDGE))
#: ground speed multiplier per tile type
SPEED_MULT: Dict[int, float] = {ROAD: 1.15, SAND: 0.9, RUBBLE: 0.75, BRIDGE: 1.1}

#: current map generator.  New games use it; saves without a "generator" key
#: are generator 1 (the maps before water levels and bridges) and regenerate
#: exactly as they were.
GENERATOR_VERSION = 2
#: longest bridge span (water tiles)
BRIDGE_MAX_LEN = 8

_PASSABLE_LUT = bytes(1 if t in PASSABLE_TILES else 0 for t in range(256))
_BUILDABLE_LUT = bytes(1 if t in BUILDABLE_TILES else 0 for t in range(256))


# ---------------------------------------------------------------------------
# Map objects
# ---------------------------------------------------------------------------

class OilField:
    """A cluster of OIL tiles sharing one oil reserve."""

    def __init__(self, fid: int, cx: int, cy: int, tiles: List[Tuple[int, int]],
                 reserve: float = data.OIL_FIELD_RESERVE):
        self.id = fid
        self.cx = cx
        self.cy = cy
        self.tiles: List[Tuple[int, int]] = sorted(tiles)
        self.reserve = float(reserve)
        #: the field's original reserve (section 14: harvesters may scoop a
        #: shallow field directly only while it holds more than
        #: ``(1 - data.SURFACE_OIL_SHARE) * capacity``)
        self.capacity = float(reserve)
        #: deep field: rigs pump more after the "drill_improvement" upgrade
        #: (decided by :func:`mark_deep_fields`, not part of the generation)
        self.deep = False
        tile_set = set(self.tiles)
        #: top-left tiles where a 2x2 oil rig fits entirely on this field
        self.rig_spots: List[Tuple[int, int]] = [
            (x, y) for (x, y) in self.tiles
            if (x + 1, y) in tile_set and (x, y + 1) in tile_set and (x + 1, y + 1) in tile_set]

    @property
    def depleted(self) -> bool:
        """True once the reserve has run dry."""
        return self.reserve <= 0

    @property
    def surface_floor(self) -> float:
        """Reserve below which the surface oil is gone (section 14): from
        then on only an oil rig can pump the rest."""
        return self.capacity * (1.0 - data.SURFACE_OIL_SHARE)

    @property
    def surface_oil(self) -> float:
        """Oil harvesters can still scoop directly (0 on deep fields)."""
        if self.deep:
            return 0.0
        return max(0.0, self.reserve - self.surface_floor)

    def __repr__(self) -> str:
        return f"OilField(id={self.id}, c=({self.cx},{self.cy}), n={len(self.tiles)}, reserve={self.reserve:.0f})"


class Bridge:
    """A straight, axis-aligned bridge over water (generator 2+).

    ``tiles`` are the deck tiles (water underneath), sorted; ``horizontal``
    is True when the span runs along x; ``width`` is 1 or 2 tiles across;
    ``ends`` are the two land tiles the span rests on (centre line);
    ``kind`` is "river", "highway" or "link".  Live state (hp, rebuild) is
    kept by the world; the map only knows whether the deck stands
    (:meth:`GameMap.set_bridge_intact`)."""

    def __init__(self, bid: int, tiles: List[Tuple[int, int]], horizontal: bool,
                 width: int, ends: Tuple[Tuple[int, int], Tuple[int, int]],
                 kind: str = "river"):
        self.id = bid
        self.tiles = sorted(tiles)
        self.horizontal = horizontal
        self.width = width
        self.ends = ends
        self.kind = kind

    @property
    def span(self) -> int:
        """Water tiles along the span."""
        return len(self.tiles) // max(1, self.width)

    def rect_tiles(self) -> Tuple[int, int, int, int]:
        """(tx, ty, w, h) bounding box of the deck tiles."""
        xs = [x for x, _ in self.tiles]
        ys = [y for _, y in self.tiles]
        return min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1

    def centre_px(self) -> Tuple[float, float]:
        tx, ty, w, h = self.rect_tiles()
        return (tx + w / 2.0) * data.TILE, (ty + h / 2.0) * data.TILE

    def __repr__(self) -> str:
        return f"Bridge(id={self.id}, {self.kind}, n={len(self.tiles)}, ends={self.ends})"


class Ruin:
    """A destroyed city building occupying a rectangle of RUIN tiles."""

    def __init__(self, tx: int, ty: int, w: int, h: int, height: float, style: int,
                 damage: float = 0.5):
        self.tx = tx
        self.ty = ty
        self.w = w
        self.h = h
        #: world z (px) of the tallest part
        self.height = float(height)
        #: visual variant seed
        self.style = style
        #: 0 = mostly intact shell, 1 = almost completely collapsed
        self.damage = damage

    def tiles(self) -> List[Tuple[int, int]]:
        return [(x, y) for y in range(self.ty, self.ty + self.h)
                for x in range(self.tx, self.tx + self.w)]

    def __repr__(self) -> str:
        return f"Ruin({self.tx},{self.ty},{self.w}x{self.h}, h={self.height:.0f})"


# ---------------------------------------------------------------------------
# Noise helpers (pure Python, generation time only)
# ---------------------------------------------------------------------------

def _value_noise(rng: random.Random, n: int, cell: float) -> List[float]:
    """Smooth value noise of n*n samples with lattice spacing ``cell`` tiles."""
    gw = int(n / cell) + 3
    lat = [rng.random() for _ in range(gw * gw)]
    # per-column lattice index + smoothstep weight (shared by every row)
    xs_i = []
    xs_t = []
    for x in range(n):
        f = x / cell
        i = int(f)
        t = f - i
        xs_i.append(i)
        xs_t.append(t * t * (3.0 - 2.0 * t))
    out = [0.0] * (n * n)
    for y in range(n):
        f = y / cell
        iy = int(f)
        ty = f - iy
        ty = ty * ty * (3.0 - 2.0 * ty)
        ra = lat[iy * gw:(iy + 1) * gw]
        rb = lat[(iy + 1) * gw:(iy + 2) * gw]
        col = [a + (b - a) * ty for a, b in zip(ra, rb)]
        base = y * n
        for x in range(n):
            i = xs_i[x]
            a = col[i]
            out[base + x] = a + (col[i + 1] - a) * xs_t[x]
    return out


def _fbm(rng: random.Random, n: int, cell: float, octaves: int = 4,
         persistence: float = 0.5) -> List[float]:
    """Fractal (fBm) value noise normalised to [0, 1]."""
    total = [0.0] * (n * n)
    amp = 1.0
    for _ in range(octaves):
        layer = _value_noise(rng, n, max(1.5, cell))
        total = [t + v * amp for t, v in zip(total, layer)]
        amp *= persistence
        cell /= 2.0
    return _normalise(total)


def _normalise(vals: List[float]) -> List[float]:
    lo = min(vals)
    hi = max(vals)
    span = (hi - lo) or 1.0
    return [(v - lo) / span for v in vals]


def _warp(field: List[float], n: int, wx: List[float], wy: List[float],
          amp: float) -> List[float]:
    """Domain-warp a field: sample it (bilinearly) at (x + dx, y + dy).

    ``wx``/``wy`` are [0, 1] noise fields mapped to offsets in [-amp, amp]
    tiles.  This breaks up the axis-aligned look of lattice value noise.
    """
    out = [0.0] * (n * n)
    top = n - 1.001
    for y in range(n):
        base = y * n
        for x in range(n):
            i = base + x
            fx = x + (wx[i] - 0.5) * 2.0 * amp
            fy = y + (wy[i] - 0.5) * 2.0 * amp
            fx = 0.0 if fx < 0.0 else (top if fx > top else fx)
            fy = 0.0 if fy < 0.0 else (top if fy > top else fy)
            ix = int(fx)
            iy = int(fy)
            tx = fx - ix
            ty = fy - iy
            j = iy * n + ix
            a = field[j] + (field[j + 1] - field[j]) * tx
            b = field[j + n] + (field[j + n + 1] - field[j + n]) * tx
            out[i] = a + (b - a) * ty
    return out


def _percentile(vals: Sequence[float], frac: float) -> float:
    """Value below which ``frac`` of ``vals`` lies."""
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(frac * len(s))))
    return s[k]


_N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
_N8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


# ---------------------------------------------------------------------------
# GameMap
# ---------------------------------------------------------------------------

class GameMap:
    """The tile map: terrain types, elevation, oil fields, ruins and starts."""

    def __init__(self, width: int, height: int, seed: int = 0):
        self.width = width
        self.height = height
        self.seed = seed
        self.num_players = 2
        self.tiles = bytearray(width * height)
        self.heights: List[float] = [0.0] * (width * height)
        self.resources = "mid"          # "low" / "mid" / "high" (see ``generate``)
        self.map_type = "mixed"         # "open" / "mountain" / "mixed" (see ``generate``)
        #: loose oil barrels ``(tx, ty, oil)`` (see :func:`place_barrels`); the
        #: world copies them at the start of a game and saves their live state
        self.barrels: List[Tuple[int, int, int]] = []
        self.oil_fields: List[OilField] = []
        self.ruins: List[Ruin] = []
        self.start_positions: List[Tuple[int, int]] = []
        self._field_of = [-1] * (width * height)
        self.water = "normal"           # settings.WATER_LEVELS (generator 2+)
        self.generator = 1              # see GENERATOR_VERSION
        self.bridges: List[Bridge] = []
        self._bridge_of = [-1] * (width * height)

    # -- queries -----------------------------------------------------------
    def in_bounds(self, tx: int, ty: int) -> bool:
        return 0 <= tx < self.width and 0 <= ty < self.height

    def tile(self, tx: int, ty: int) -> int:
        """Tile type at (tx, ty); MOUNTAIN outside the map."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return self.tiles[ty * self.width + tx]
        return MOUNTAIN

    def ground_passable(self, tx: int, ty: int) -> bool:
        """Terrain-only passability for ground units (ignores buildings)."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return _PASSABLE_LUT[self.tiles[ty * self.width + tx]] == 1
        return False

    def buildable(self, tx: int, ty: int) -> bool:
        """True for SAND/DIRT/ROCK/ROAD/RUBBLE (OIL needs the oil-rig rule)."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return _BUILDABLE_LUT[self.tiles[ty * self.width + tx]] == 1
        return False

    def speed_mult(self, tx: int, ty: int) -> float:
        return SPEED_MULT.get(self.tile(tx, ty), 1.0)

    def field_at(self, tx: int, ty: int) -> Optional[OilField]:
        """The oil field owning the OIL tile at (tx, ty), else None."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            fid = self._field_of[ty * self.width + tx]
            if fid >= 0:
                return self.oil_fields[fid]
        return None

    def bridge_at(self, tx: int, ty: int) -> Optional[Bridge]:
        """The bridge whose deck covers tile (tx, ty) (standing or not)."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            bid = self._bridge_of[ty * self.width + tx]
            if bid >= 0:
                return self.bridges[bid]
        return None

    def bridge_intact(self, bid: int) -> bool:
        x, y = self.bridges[bid].tiles[0]
        return self.tiles[y * self.width + x] == BRIDGE

    def set_bridge_intact(self, bid: int, ok: bool) -> List[Tuple[int, int]]:
        """Stand (BRIDGE) or drop (WATER) the deck of bridge ``bid``; returns
        the tiles that changed.  Heights need no update (deck = water level)."""
        t = BRIDGE if ok else WATER
        out = []
        for x, y in self.bridges[bid].tiles:
            i = y * self.width + x
            if self.tiles[i] != t:
                self.tiles[i] = t
                out.append((x, y))
        return out

    def index_bridges(self) -> None:
        """Rebuild ``_bridge_of`` from ``bridges`` (ids = list positions)."""
        self._bridge_of = [-1] * (self.width * self.height)
        for i, b in enumerate(self.bridges):
            b.id = i
            for x, y in b.tiles:
                self._bridge_of[y * self.width + x] = i

    def height_at(self, tx: int, ty: int) -> float:
        """Terrain elevation (px) of a tile, 0 outside the map."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return self.heights[ty * self.width + tx]
        return 0.0

    def ruin_at(self, tx: int, ty: int) -> Optional[Ruin]:
        for r in self.ruins:
            if r.tx <= tx < r.tx + r.w and r.ty <= ty < r.ty + r.h:
                return r
        return None

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-safe description; the terrain is regenerated from the seed."""
        d = {"seed": self.seed, "size": self.width, "num_players": self.num_players,
             "resources": self.resources, "map_type": self.map_type,
             "reserves": [f.reserve for f in self.oil_fields],
             "capacities": [f.capacity for f in self.oil_fields]}
        if self.generator != 1:
            d["generator"] = self.generator
            d["water"] = self.water
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GameMap":
        m = cls.generate(int(d["seed"]), int(d["size"]), int(d.get("num_players", 2)),
                         resources=d.get("resources", "mid"),
                         map_type=d.get("map_type", "mixed"),
                         water=d.get("water", "normal"),
                         generator=int(d.get("generator", 1)))
        for f, r in zip(m.oil_fields, d.get("reserves", [])):
            f.reserve = float(r)
        for f, c in zip(m.oil_fields, d.get("capacities", [])):
            f.capacity = float(c)
        return m

    # -- generation --------------------------------------------------------
    @classmethod
    def generate(cls, seed: int, size, num_players: int = 2,
                 resources: str = "mid", map_type: str = "mixed",
                 water: str = "normal", generator: int = 1) -> "GameMap":
        """Generate the map for ``seed`` and ``size`` (tiles, or a MAP_SIZES key).

        ``num_players`` (1 .. ``settings.MAX_PLAYERS``): one start per player.
        Up to 2 players sit in opposite corners and 4 in the four corners
        (exactly the classic maps); 3, 5 and 6 players get a fair ring of
        starts around the map centre (see ``_Generator.place_starts``).

        ``resources`` ("low" / "mid" / "high", see ``settings.RESOURCE_LEVELS``):
        "mid" is the classic map; the others scale every oil field's reserve and
        change the number of mid-map fields; the terrain stays the same.

        ``map_type`` (``settings.MAP_TYPES``): "mixed" is the classic map;
        "open" has few mountains and less water, "mountain" large ridges with
        carved passes.  All types use the same random stream, so one seed gives
        related layouts.  ``(seed, size, num_players, resources, map_type)``
        fully determines the map.

        ``generator`` (default 1, the classic generator; new games pass
        ``GENERATOR_VERSION``) and ``water`` (``settings.WATER_LEVELS``,
        generator 2+ only; forced to "normal" for generator 1): generator 2
        adds bridges (``GameMap.bridges``) and with water "high" a connected
        network of rivers and lakes."""
        if isinstance(size, str):
            size = MAP_SIZES[size]
        size = int(size)
        num_players = max(1, min(MAX_PLAYERS, int(num_players)))
        if map_type not in MAP_TYPES:
            map_type = "mixed"
        m = cls(size, size, seed)
        m.num_players = num_players
        m.resources = resources if resources in RESOURCE_LEVELS else "mid"
        m.map_type = map_type
        if resources not in RESOURCE_LEVELS:
            resources = "mid"
        generator = max(1, min(GENERATOR_VERSION, int(generator)))
        if generator == 1 or water not in WATER_LEVELS:
            water = "normal"
        m.generator = generator
        m.water = water
        _Generator(m, random.Random(seed), num_players, resources, map_type,
                   water=water, generator=generator).run()
        mark_deep_fields(m)
        place_barrels(m)
        return m


def place_barrels(m: GameMap) -> None:
    """Scatter loose oil barrels over the map (``GameMap.barrels``).

    Like :func:`mark_deep_fields` this has its own string-seeded random
    stream, so the terrain, cities and oil fields are exactly as before.
    Barrels lie on open ground away from the starts and oil fields, in
    pairs mirrored through the map centre with the same amount (fair).
    With 3, 5 or 6 players (a ring of starts) they come in groups of
    ``num_players`` rotated about the centre instead (see :func:`_rotations`).
    """
    rng = random.Random(f"wasteland-barrels:{m.seed}:{m.width}")
    n = m.width
    pairs = max(1, int(round(n * n * data.BARREL_PER_TILE / 2.0)))
    starts = [(sx + 1.5, sy + 1.5) for sx, sy in m.start_positions[:m.num_players]]
    field_tiles = {t for f in m.oil_fields for t in f.tiles}
    taken: List[Tuple[int, int]] = []
    out: List[Tuple[int, int, int]] = []

    def free(tx: int, ty: int) -> bool:
        if not (3 <= tx < n - 3 and 3 <= ty < n - 3) or not m.ground_passable(tx, ty):
            return False
        if m.tiles[ty * n + tx] == OIL or (tx, ty) in field_tiles:
            return False
        if any(math.hypot(tx - sx, ty - sy) < data.BARREL_KEEP_CLEAR for sx, sy in starts):
            return False
        return all(abs(tx - ax) + abs(ty - ay) > 3 for ax, ay in taken)

    lo, hi = data.BARREL_OIL
    tries = 0
    if not _point_mirrored(m.num_players):
        k = m.num_players
        groups = max(1, int(round(2 * pairs / k)))
        while len(out) < groups * k and tries < 4000:
            tries += 1
            tx, ty = rng.randint(3, n - 4), rng.randint(3, n - 4)
            spots = _rotations(n, tx + 0.5, ty + 0.5, k)
            if len(set(spots)) < k:
                continue
            ok = True
            for sx_, sy_ in spots:
                if not free(sx_, sy_):
                    ok = False
                    break
                taken.append((sx_, sy_))
            if not ok:
                del taken[len(out):]
                continue
            oil = rng.randrange(lo, hi + 1, 10)
            out.extend((sx_, sy_, oil) for sx_, sy_ in spots)
        m.barrels = out
        return
    while len(out) < 2 * pairs and tries < 4000:
        tries += 1
        tx, ty = rng.randint(3, n - 4), rng.randint(3, n - 4)
        mx, my = n - 1 - tx, n - 1 - ty
        if (tx, ty) == (mx, my) or not free(tx, ty):
            continue
        taken.append((tx, ty))
        if not free(mx, my):
            taken.pop()
            continue
        oil = rng.randrange(lo, hi + 1, 10)
        out.append((tx, ty, oil))
        out.append((mx, my, oil))
        taken.append((mx, my))
    m.barrels = out


def _point_mirrored(num_players: int) -> bool:
    """True for the classic layouts (1, 2 or 4 corner starts), whose mid-map
    oil fields and barrels are point-mirrored through the centre.  Rings of
    3, 5 or 6 starts use ``num_players``-fold rotations instead."""
    return num_players in (1, 2, 4)


def _rotations(n: int, x: float, y: float, k: int) -> List[Tuple[int, int]]:
    """The tiles holding the point ``(x, y)`` (tile units, continuous) and its
    ``k - 1`` rotations by ``2*pi/k`` about the centre of an ``n``-tile map."""
    c = n / 2.0
    dx, dy = x - c, y - c
    out = []
    for i in range(k):
        a = 2.0 * math.pi * i / k
        ca, sa = math.cos(a), math.sin(a)
        out.append((int(math.floor(c + dx * ca - dy * sa)),
                    int(math.floor(c + dx * sa + dy * ca))))
    return out


def mark_deep_fields(m: GameMap) -> None:
    """Decide which oil fields are "deep" (``OilField.deep``).

    Deterministic per map, and independent of the generator's random stream
    (each field draws from its own string-seeded ``random.Random``), so the
    map itself is exactly the same as before the flag existed.  Fair: of the
    two fields nearest to every start, exactly one is deep; of the remaining
    fields ``data.DEEP_FIELD_SHARE`` (rounded) are.
    """
    fields = list(m.oil_fields)
    for f in fields:
        f.deep = False
    if not fields:
        return
    key = {f.id: random.Random(f"wasteland-deep:{m.seed}:{m.width}:{f.id}:{f.cx}:{f.cy}")
           .random() for f in fields}
    left = {f.id: f for f in fields}
    for (sx, sy) in m.start_positions:
        cx, cy = sx + 1.5, sy + 1.5
        home = sorted(left.values(), key=lambda f: ((f.cx + 0.5 - cx) ** 2
                                                    + (f.cy + 0.5 - cy) ** 2, f.id))[:2]
        if len(home) == 2:
            min(home, key=lambda f: (key[f.id], f.id)).deep = True
        elif home:
            home[0].deep = key[home[0].id] < data.DEEP_FIELD_SHARE
        for f in home:
            left.pop(f.id, None)
    rest = sorted(left.values(), key=lambda f: (key[f.id], f.id))
    for f in rest[:int(round(len(rest) * data.DEEP_FIELD_SHARE))]:
        f.deep = True


# ---------------------------------------------------------------------------
# The generator
# ---------------------------------------------------------------------------

#: per map type: (mountain share factor, water share factor, rock percentile,
#: dirt percentile).  The factors scale the share the random stream picks
#: (``rng.uniform`` in ``base_terrain``), so every type draws exactly the same
#: random numbers and "mixed" (all 1) is the classic map.
MAP_TYPE_TERRAIN: Dict[str, Tuple[float, float, float, float]] = {
    "mixed": (1.0, 1.0, 0.86, 0.74),
    "open": (0.3, 0.7, 0.90, 0.72),
    "mountain": (2.6, 0.9, 0.86, 0.74),
}

#: rounds of the classic ``ensure_connectivity`` loop (kept for "mixed" maps
#: with the classic corner starts so they stay exactly as they were)
_LEGACY_CONNECT_ROUNDS = 60
#: the classic loop is only kept up to this size (the sizes that existed
#: before section 25; "giant" (196) is newer, so no save depends on it)
_LEGACY_MAX_SIZE = 160
#: an unreachable open area at least this big is connected to the rest
_POCKET_MIN = 20
#: on every map that uses ``_connect_all`` a start reaches each of its two
#: home fields by ground within ``_HOME_PATH_FACTOR`` times the straight-line
#: distance (start centre to field centre) plus ``_HOME_PATH_SLACK`` tiles
_HOME_PATH_FACTOR = 2.0
_HOME_PATH_SLACK = 4
#: carve costs tried in turn for a home field that is too far by ground: the
#: usual ones (passes / fords only where cheap), cheaper ones, and finally
#: uniform ones (a shortest 4-connected line, which always meets the bound)
_HOME_CARVE_COSTS = ({WATER: 9, MOUNTAIN: 7, RUIN: 5},
                     {WATER: 3, MOUNTAIN: 2, RUIN: 2},
                     {WATER: 1, MOUNTAIN: 1, RUIN: 1})


class _Generator:
    def __init__(self, m: GameMap, rng: random.Random, num_players: int,
                 resources: str = "mid", map_type: str = "mixed",
                 water: str = "normal", generator: int = 1):
        self.water = water
        self.generator = generator
        self.resources = resources
        self.map_type = map_type if map_type in MAP_TYPE_TERRAIN else "mixed"
        self.m = m
        self.rng = rng
        self.n = m.width
        self.np = num_players
        self.t = m.tiles
        self.ruins: List[Ruin] = []
        self.protect = bytearray(self.n * self.n)  # 1 = start area, keep clear
        self.city_rects: List[Tuple[int, int, int, int]] = []

    # helpers ---------------------------------------------------------------
    def idx(self, x: int, y: int) -> int:
        return y * self.n + x

    def inb(self, x: int, y: int, margin: int = 0) -> bool:
        return margin <= x < self.n - margin and margin <= y < self.n - margin

    def run(self) -> None:
        self.base_terrain()
        self.place_starts()
        self.place_cities()
        self.clear_starts()
        self.place_oil()
        self.cleanup_fragments()
        self.ensure_connectivity()
        self.fill_shore_spits()
        self.finalise_ruins()
        self.compute_heights()
        m = self.m
        m.ruins = self.ruins
        for f in m.oil_fields:
            for (x, y) in f.tiles:
                m._field_of[y * self.n + x] = f.id

    # 1. noise based terrain -------------------------------------------------
    def fill_shore_spits(self) -> None:
        """Flood one-tile land spits that poke into lakes.

        A passable tile with water on 3 or 4 sides is drawn almost entirely as
        water by the shore blending, so a unit parked there would appear to
        stand in the lake. Such a tile is always a dead end (paths never cut
        corners), so turning it into water cannot disconnect anything. Start
        areas and oil tiles are left alone. Repeats until stable, eating thin
        spits from the tip.
        """
        n, t = self.n, self.t
        queue = [(x, y) for y in range(n) for x in range(n)]
        while queue:
            nxt = []
            for x, y in queue:
                i = y * n + x
                if t[i] in (WATER, MOUNTAIN, RUIN, OIL) or self.protect[i]:
                    continue
                wet = 0
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < n and 0 <= yy < n and t[yy * n + xx] == WATER:
                        wet += 1
                if wet >= 3:
                    t[i] = WATER
                    nxt.extend((x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                               if 0 <= x + dx < n and 0 <= y + dy < n)
            queue = nxt

    def base_terrain(self) -> None:
        n, rng, t = self.n, self.rng, self.t
        scale = n / 96.0
        self.elev = _fbm(rng, n, 22 * scale, 4)
        ridge_src = _fbm(rng, n, 18 * scale, 3, 0.45)
        warp = _fbm(rng, n, 10 * scale, 2)
        warp_y = _fbm(rng, n, 10 * scale, 2)
        ridge_src = _warp(ridge_src, n, warp, warp_y, 5.0)
        rocky = _warp(_fbm(rng, n, 9, 3), n, warp_y, warp, 3.0)
        moist = _warp(_fbm(rng, n, 12, 3), n, warp_y, warp, 3.0)
        self.detail = _fbm(rng, n, 4, 2)
        self.warp = warp
        # ridged noise: high along the "zero crossings" of a smooth field
        ridge = [max(0.0, 1.0 - abs(2.0 * (r + (w - 0.5) * 0.25) - 1.0)) for r, w in zip(ridge_src, warp)]
        mscore = [r ** 2.2 * 0.75 + e * 0.35 for r, e in zip(ridge, self.elev)]
        m_mult, w_mult, r_pct, d_pct = MAP_TYPE_TERRAIN[self.map_type]
        # (x * 1.0 == x exactly: "mixed" thresholds are the classic ones)
        m_thr = _percentile(mscore, 1.0 - rng.uniform(0.07, 0.10) * m_mult)
        wscore = [(1.0 - e) * 0.85 + d * 0.15 for e, d in zip(self.elev, self.detail)]
        w_thr = _percentile(wscore, 1.0 - rng.uniform(0.035, 0.06) * w_mult)
        r_thr = _percentile(rocky, r_pct)
        d_thr = _percentile(moist, d_pct)
        for i in range(n * n):
            if mscore[i] >= m_thr:
                t[i] = MOUNTAIN
            elif wscore[i] >= w_thr:
                t[i] = WATER
            elif rocky[i] >= r_thr:
                t[i] = ROCK
            elif moist[i] >= d_thr:
                t[i] = DIRT
            else:
                t[i] = SAND
        # thicken ridges into massifs (ridged noise alone gives thin spaghetti)
        grow = []
        for y in range(1, n - 1):
            for x in range(1, n - 1):
                i = y * n + x
                if t[i] == MOUNTAIN or mscore[i] < m_thr * 0.8:
                    continue
                cnt = sum(1 for dx, dy in _N8 if t[(y + dy) * n + x + dx] == MOUNTAIN)
                if cnt >= 2:
                    grow.append(i)
        for i in grow:
            t[i] = MOUNTAIN
        # rocky foothills around mountains, damp dirt shore around lakes
        foot = []
        for y in range(n):
            for x in range(n):
                i = y * n + x
                if t[i] in (SAND, DIRT):
                    near_m = near_w = False
                    for dx, dy in _N8:
                        xx, yy = x + dx, y + dy
                        if 0 <= xx < n and 0 <= yy < n:
                            tt = t[yy * n + xx]
                            near_m = near_m or tt == MOUNTAIN
                            near_w = near_w or tt == WATER
                    if near_m and rng.random() < 0.7:
                        foot.append((i, ROCK))
                    elif near_w and rng.random() < 0.55:
                        foot.append((i, DIRT))
        for i, tt in foot:
            t[i] = tt

    # 2. start positions -----------------------------------------------------
    def place_starts(self) -> None:
        if self.np in (1, 2, 4):
            starts = self._corner_starts()
        else:
            starts = self._ring_starts()
        self.m.start_positions = starts
        rad = 8
        for (sx, sy) in starts:
            cx, cy = sx + 1, sy + 1
            for y in range(cy - rad, cy + rad + 1):
                for x in range(cx - rad, cx + rad + 1):
                    if self.inb(x, y):
                        self.protect[self.idx(x, y)] = 1

    def _corner_starts(self) -> List[Tuple[int, int]]:
        """The classic layout: 2 players in opposite corners, 4 in all four."""
        n, rng = self.n, self.rng
        corners = [(0, 0), (1, 1), (1, 0), (0, 1)]  # (right?, bottom?)
        if rng.random() < 0.5:
            corners = [(1, 0), (0, 1), (0, 0), (1, 1)]
        if rng.random() < 0.5:  # which side the human gets
            corners[0], corners[1] = corners[1], corners[0]
            corners[2], corners[3] = corners[3], corners[2]
        starts = []
        for p in range(self.np):
            rx, by = corners[p]
            mx = 7 + rng.randint(0, 2)
            my = 7 + rng.randint(0, 2)
            sx = n - mx - 3 if rx else mx
            sy = n - my - 3 if by else my
            starts.append((sx, sy))
        return starts

    def _ring_starts(self) -> List[Tuple[int, int]]:
        """3, 5 or 6 players: evenly spaced on a circle around the map centre.

        Player p sits at angle ``rot + 2*pi*p/np`` (``rot`` random), so every
        start has the same distance to the centre and to both neighbours (the
        corners alone cannot seat 3, 5 or 6 players fairly).  The circle is as
        large as it can be with every 3x3 at least ``RING_MARGIN`` tiles from
        the map edge; a 0-2 tile inward jitter per start, like the corners',
        keeps it from looking machine-made."""
        n, rng = self.n, self.rng
        rot = rng.random() * 2.0 * math.pi
        c = n / 2.0
        radius = c - self.RING_MARGIN - 1.5
        starts = []
        for p in range(self.np):
            a = rot + 2.0 * math.pi * p / self.np
            r = radius - rng.randint(0, 2)
            cx = c + math.cos(a) * r
            cy = c + math.sin(a) * r
            sx = int(round(cx - 1.5))
            sy = int(round(cy - 1.5))
            lo, hi = self.RING_MARGIN, n - self.RING_MARGIN - 3
            starts.append((min(hi, max(lo, sx)), min(hi, max(lo, sy))))
        return starts

    #: tiles between the map edge and a ring start's 3x3 (at least)
    RING_MARGIN = 8

    def start_centre(self, p: int) -> Tuple[float, float]:
        sx, sy = self.m.start_positions[p]
        return sx + 1.5, sy + 1.5

    def dist_to_starts(self, x: float, y: float) -> float:
        return min(math.hypot(x - cx, y - cy)
                   for cx, cy in (self.start_centre(p) for p in range(self.np)))

    # 3. cities --------------------------------------------------------------
    def place_cities(self) -> None:
        n, rng = self.n, self.rng
        lo, hi = {64: (2, 2), 96: (2, 3), 128: (3, 4), 160: (4, 5), 196: (5, 7)}.get(
            n, (2, 3) if n < 112 else (3, 4))
        count = rng.randint(lo, hi)
        centres: List[Tuple[int, int, int, int]] = []
        tries = 0
        while len(centres) < count and tries < 400:
            tries += 1
            hw = rng.randint(6, 10) if n >= 96 else rng.randint(5, 7)
            hh = rng.randint(6, 10) if n >= 96 else rng.randint(5, 7)
            cx = rng.randint(hw + 2, n - hw - 3)
            cy = rng.randint(hh + 2, n - hh - 3)
            if self.dist_to_starts(cx, cy) < 13 + max(hw, hh):
                continue
            if any(abs(cx - ox) < hw + ow + 4 and abs(cy - oy) < hh + oh + 4
                   for ox, oy, ow, oh in centres):
                continue
            bad = 0
            for y in range(cy - hh, cy + hh + 1):
                for x in range(cx - hw, cx + hw + 1):
                    if self.t[self.idx(x, y)] in (WATER, MOUNTAIN):
                        bad += 1
            if bad > (2 * hw + 1) * (2 * hh + 1) * (0.12 if tries < 250 else 0.3):
                continue
            centres.append((cx, cy, hw, hh))
        for c in centres:
            self.build_city(*c)
        self.city_rects = [(cx - hw, cy - hh, 2 * hw + 1, 2 * hh + 1) for cx, cy, hw, hh in centres]
        # broken highways between neighbouring cities
        for i in range(1, len(centres)):
            a = centres[i]
            b = min(centres[:i], key=lambda c: (c[0] - a[0]) ** 2 + (c[1] - a[1]) ** 2)
            self.highway(a[0], a[1], b[0], b[1])
        # one highway from a city towards a map edge
        if centres:
            cx, cy, hw, hh = centres[rng.randrange(len(centres))]
            ex, ey = (0 if cx < n // 2 else n - 1), cy
            if rng.random() < 0.5:
                ex, ey = cx, (0 if cy < n // 2 else n - 1)
            self.highway(cx, cy, ex, ey)

    def set_tile(self, x: int, y: int, tt: int, force: bool = False) -> None:
        i = self.idx(x, y)
        if not force and (self.protect[i] or self.t[i] == WATER):
            return
        self.t[i] = tt

    def build_city(self, cx: int, cy: int, hw: int, hh: int) -> None:
        rng, n = self.rng, self.n
        x0, y0, x1, y1 = cx - hw, cy - hh, cx + hw, cy + hh
        px = rng.choice((5, 6, 6, 7))
        py = rng.choice((5, 6, 6, 7))
        ox = x0 + rng.randint(0, px - 1)
        oy = y0 + rng.randint(0, py - 1)
        road_x = set(range(ox, x1 + 1, px))
        road_y = set(range(oy, y1 + 1, py))
        main_x = rng.choice(sorted(road_x)) if road_x else None
        main_y = rng.choice(sorted(road_y)) if road_y else None

        def density(x: int, y: int) -> float:
            d = max(abs(x - cx) / (hw + 0.5), abs(y - cy) / (hh + 0.5))
            return max(0.0, 1.0 - d * d) * (0.75 + 0.5 * self.detail[self.idx(x, y)])

        # ground of the city: clear mountains, scatter rubble/dirt
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                i = self.idx(x, y)
                if self.protect[i] or self.t[i] == WATER:
                    continue
                dn = density(x, y)
                if self.t[i] == MOUNTAIN:
                    self.t[i] = ROCK
                if rng.random() < 0.25 + dn * 0.5:
                    self.t[i] = RUBBLE if rng.random() < 0.6 else DIRT
        # streets
        for y in range(y0 - 1, y1 + 2):
            for x in range(x0 - 1, x1 + 2):
                if not self.inb(x, y):
                    continue
                on = (x in road_x or (main_x is not None and x == main_x + 1)) if x0 <= x <= x1 else False
                on = on or ((y in road_y or (main_y is not None and y == main_y + 1)) and x0 - 1 <= x <= x1 + 1)
                if x in road_x and y0 - 1 <= y <= y1 + 1:
                    on = True
                if not on:
                    continue
                if rng.random() < 0.06:
                    self.set_tile(x, y, RUBBLE)  # collapsed / cratered street
                else:
                    self.set_tile(x, y, ROAD)
        # streets fade out into the desert
        for rx in sorted(road_x):
            for sgn, start in ((-1, y0 - 2), (1, y1 + 2)):
                length = rng.randint(0, 5)
                for k in range(length):
                    yy = start + sgn * k
                    if self.inb(rx, yy, 1) and rng.random() < 0.85:
                        self.set_tile(rx, yy, ROAD)
        for ry in sorted(road_y):
            for sgn, start in ((-1, x0 - 2), (1, x1 + 2)):
                length = rng.randint(0, 5)
                for k in range(length):
                    xx = start + sgn * k
                    if self.inb(xx, ry, 1) and rng.random() < 0.85:
                        self.set_tile(xx, ry, ROAD)
        # blocks of ruins
        xs = sorted(road_x | ({main_x + 1} if main_x is not None else set()))
        ys = sorted(road_y | ({main_y + 1} if main_y is not None else set()))
        bx_edges = [x0 - 1] + xs + [x1 + 1]
        by_edges = [y0 - 1] + ys + [y1 + 1]
        for bi in range(len(bx_edges) - 1):
            for bj in range(len(by_edges) - 1):
                bx0, bx1 = bx_edges[bi] + 1, bx_edges[bi + 1] - 1
                by0, by1 = by_edges[bj] + 1, by_edges[bj + 1] - 1
                bx0, by0 = max(bx0, x0), max(by0, y0)
                bx1, by1 = min(bx1, x1), min(by1, y1)
                if bx1 < bx0 or by1 < by0:
                    continue
                self.fill_block(bx0, by0, bx1, by1, density((bx0 + bx1) // 2, (by0 + by1) // 2))

    def fill_block(self, bx0: int, by0: int, bx1: int, by1: int, dn: float) -> None:
        rng = self.rng
        if dn < 0.12 or rng.random() > 0.35 + dn:
            return
        bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
        attempts = 3 + int(dn * 6)
        for _ in range(attempts):
            w = rng.randint(1, min(4, bw))
            h = rng.randint(1, min(3, bh))
            if w * h == 1 and rng.random() < 0.6:
                w = min(2, bw)
            x = rng.randint(bx0, bx1 - w + 1)
            y = rng.randint(by0, by1 - h + 1)
            ok = True
            for yy in range(y - 1, y + h + 1):
                for xx in range(x - 1, x + w + 1):
                    if not self.inb(xx, yy, 1):
                        ok = False
                        break
                    i = self.idx(xx, yy)
                    inside = x <= xx < x + w and y <= yy < y + h
                    if self.t[i] == RUIN or (inside and (self.protect[i] or self.t[i] in (WATER, ROAD))):
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                continue
            height = 22 + dn * 58 + rng.uniform(-8, 16) + min(w, h) * 4
            height = max(18.0, min(96.0, height))
            r = Ruin(x, y, w, h, height, rng.randrange(1 << 30),
                     damage=min(1.0, max(0.0, rng.uniform(0.2, 0.9) - dn * 0.2)))
            self.ruins.append(r)
            for (xx, yy) in r.tiles():
                self.t[self.idx(xx, yy)] = RUIN
            # debris around the base
            for yy in range(y - 1, y + h + 1):
                for xx in range(x - 1, x + w + 1):
                    i = self.idx(xx, yy)
                    if self.t[i] in (SAND, DIRT, ROCK) and rng.random() < 0.7:
                        self.t[i] = RUBBLE

    def highway(self, ax: int, ay: int, bx: int, by: int) -> None:
        rng = self.rng
        pts = []
        if rng.random() < 0.5:
            pts += [(x, ay) for x in _span(ax, bx)]
            pts += [(bx, y) for y in _span(ay, by)]
        else:
            pts += [(ax, y) for y in _span(ay, by)]
            pts += [(x, by) for x in _span(ax, bx)]
        gap = 0
        for (x, y) in pts:
            if not self.inb(x, y):
                continue
            i = self.idx(x, y)
            if self.protect[i] or self.t[i] in (WATER, RUIN):
                continue
            if gap > 0:
                gap -= 1
                if self.t[i] == MOUNTAIN:
                    self.t[i] = ROCK
                continue
            if rng.random() < 0.05:
                gap = rng.randint(1, 3)  # washed out / buried stretch
            if self.t[i] == MOUNTAIN:
                # a pass blasted through the ridge
                for dx, dy in _N4:
                    xx, yy = x + dx, y + dy
                    if self.inb(xx, yy) and self.t[self.idx(xx, yy)] == MOUNTAIN:
                        self.t[self.idx(xx, yy)] = ROCK
            self.t[i] = RUBBLE if rng.random() < 0.07 else ROAD

    # 4. start areas ---------------------------------------------------------
    def clear_starts(self) -> None:
        rng = self.rng
        for (sx, sy) in self.m.start_positions:
            cx, cy = sx + 1, sy + 1
            for y in range(cy - 8, cy + 9):
                for x in range(cx - 8, cx + 9):
                    if not self.inb(x, y):
                        continue
                    d = math.hypot(x - cx, y - cy) + (self.detail[self.idx(x, y)] - 0.5) * 3
                    i = self.idx(x, y)
                    if d <= 7.0:
                        if self.t[i] in (WATER, MOUNTAIN, RUIN, OIL):
                            self.t[i] = ROCK if self.t[i] == MOUNTAIN else DIRT
                    if d <= 3.2 and self.t[i] not in (ROAD,):
                        self.t[i] = DIRT if rng.random() < 0.75 else ROCK
            # make sure the 3x3 plus a one tile ring is buildable
            for y in range(sy - 1, sy + 4):
                for x in range(sx - 1, sx + 4):
                    if self.inb(x, y) and not self.m.buildable(x, y):
                        self.t[self.idx(x, y)] = DIRT
        self.drop_broken_ruins()

    def drop_broken_ruins(self) -> None:
        """Remove ruins any of whose tiles were overwritten (turn them to rubble)."""
        keep = []
        for r in self.ruins:
            if all(self.t[self.idx(x, y)] == RUIN for (x, y) in r.tiles()):
                keep.append(r)
            else:
                for (x, y) in r.tiles():
                    if self.t[self.idx(x, y)] == RUIN:
                        self.t[self.idx(x, y)] = RUBBLE
        self.ruins = keep

    # 5. oil -----------------------------------------------------------------
    def place_oil(self) -> None:
        n, rng = self.n, self.rng
        fields: List[OilField] = []
        self.oil_mark = bytearray(n * n)  # 1 = oil or keep-out ring

        for p in range(self.np):
            scx, scy = self.start_centre(p)
            to_c = math.atan2(n / 2 - scy, n / 2 - scx)
            made = 0
            used_angles: List[float] = []
            for attempt in range(300):
                if made >= 2:
                    break
                spread = 1.25 if attempt < 150 else 2.6
                ang = to_c + rng.uniform(-spread, spread)
                if any(abs(_angdiff(ang, a)) < 0.7 for a in used_angles) and attempt < 250:
                    continue
                dist = rng.uniform(7.5, 11.5)
                fx = int(round(scx + math.cos(ang) * dist - 0.5))
                fy = int(round(scy + math.sin(ang) * dist - 0.5))
                f = self.try_field(fx, fy, len(fields), near_start=p, strict=attempt < 200)
                if f:
                    fields.append(f)
                    used_angles.append(ang)
                    made += 1
            while made < 2:  # practically never: force a field somewhere valid
                f = self.force_field(scx, scy, len(fields))
                fields.append(f)
                made += 1

        # extra fields mid-map, mirrored through the centre for fairness
        # (the literal evaluates every rng.choice, whatever the size: new sizes
        # get constants so the random stream of the older sizes is unchanged)
        extra = {64: 2, 96: rng.choice((2, 3)), 128: rng.choice((3, 4)), 160: 5,
                 196: 7}.get(n, 3)
        extra = max(0, extra + RESOURCE_EXTRA_FIELDS[self.resources])
        if not _point_mirrored(self.np):
            fields.extend(self.place_rotated_fields(extra, len(fields)))
            self.m.oil_fields = fields
            self.drop_broken_ruins()
            return
        placed = 0
        tries = 0
        if extra % 2 == 1:
            for k in range(60):
                fx = n // 2 - 1 + rng.randint(-3, 3)
                fy = n // 2 - 1 + rng.randint(-3, 3)
                f = self.try_field(fx, fy, len(fields), near_start=None, strict=k < 40)
                if f:
                    fields.append(f)
                    placed += 1
                    break
        while placed < extra and tries < 400:
            tries += 1
            fx = rng.randint(6, n - 8)
            fy = rng.randint(6, n - 8)
            if self.dist_to_starts(fx + 1, fy + 1) < 20:
                continue
            if math.hypot(fx - n / 2, fy - n / 2) < 8:
                continue
            f = self.try_field(fx, fy, len(fields), near_start=None, strict=tries < 300)
            if not f:
                continue
            fields.append(f)
            placed += 1
            if placed < extra:
                mx, my = n - 2 - fx, n - 2 - fy
                g = self.try_field(mx, my, len(fields), near_start=None, strict=False)
                if g:
                    fields.append(g)
                    placed += 1
        self.m.oil_fields = fields
        self.drop_broken_ruins()

    def place_rotated_fields(self, extra: int, fid: int) -> List[OilField]:
        """Mid-map fields for a ring of 3, 5 or 6 starts.

        One field at the centre if ``extra`` is odd, then groups of ``np``
        fields, each group one random spot and its rotations by ``2*pi/np``
        about the centre (every player gets the same share).  A group is
        placed completely or not at all (a failed copy rolls the group back).
        ``extra - 1`` (or ``extra``) is rounded to whole groups; "low" never
        gets more fields than "mid", "high" never fewer."""
        n, rng, k = self.n, self.rng, self.np
        out: List[OilField] = []
        if extra % 2 == 1:
            for j in range(60):
                fx = n // 2 - 1 + rng.randint(-3, 3)
                fy = n // 2 - 1 + rng.randint(-3, 3)
                f = self.try_field(fx, fy, fid + len(out), near_start=None, strict=j < 40)
                if f:
                    out.append(f)
                    break
            extra -= 1
        groups = (extra + k // 2) // k
        if extra > 0:
            groups = max(1, groups)
        # the ring of starts is ~c - 9.5 from the centre: mid-map fields stay
        # inside it (their rotations must stay on the map)
        c = n / 2.0
        r_max = c - 7.0
        placed = 0
        tries = 0
        while placed < groups and tries < 400:
            tries += 1
            fx = rng.randint(6, n - 8)
            fy = rng.randint(6, n - 8)
            r = math.hypot(fx + 1 - c, fy + 1 - c)
            if r < 8 or r > r_max:
                continue
            if self.dist_to_starts(fx + 1, fy + 1) < self.MID_FIELD_KEEP:
                continue
            # rotate the 2x2 core's centre (fx + 1, fy + 1) about the map centre
            spots = []
            for i in range(k):
                a = 2.0 * math.pi * i / k
                ca, sa = math.cos(a), math.sin(a)
                dx, dy = fx + 1 - c, fy + 1 - c
                spots.append((int(round(c + dx * ca - dy * sa)) - 1,
                              int(round(c + dx * sa + dy * ca)) - 1))
            if any(not (6 <= x <= n - 8 and 6 <= y <= n - 8) for x, y in spots):
                continue
            if any(self.dist_to_starts(x + 1, y + 1) < self.MID_FIELD_KEEP - 2 for x, y in spots):
                continue
            t_save = bytes(self.t)
            mark_save = bytes(self.oil_mark)
            group: List[OilField] = []
            for j, (x, y) in enumerate(spots):
                f = self.try_field(x, y, fid + len(out) + len(group), near_start=None,
                                   strict=(j == 0 and tries < 300))
                if not f:
                    break
                group.append(f)
            if len(group) < k:
                self.t[:] = t_save
                self.oil_mark[:] = mark_save
                continue
            out.extend(group)
            placed += 1
        return out

    #: mid-map fields keep this far (tiles) from every start
    MID_FIELD_KEEP = 20

    def try_field(self, fx: int, fy: int, fid: int, near_start: Optional[int],
                  strict: bool) -> Optional[OilField]:
        """Try to put a field with a 2x2 core at (fx, fy)."""
        n, rng = self.n, self.rng
        if not (4 <= fx <= n - 6 and 4 <= fy <= n - 6):
            return None
        core = [(fx, fy), (fx + 1, fy), (fx, fy + 1), (fx + 1, fy + 1)]
        target = rng.randint(7, 12)
        tiles = list(core)
        tile_set = set(tiles)
        frontier = []

        def add_frontier(x: int, y: int) -> None:
            for dx, dy in _N4:
                q = (x + dx, y + dy)
                if q not in tile_set:
                    frontier.append(q)

        for c in core:
            add_frontier(*c)
        ccx, ccy = fx + 0.5 + rng.uniform(-1, 1), fy + 0.5 + rng.uniform(-1, 1)
        while len(tiles) < target and frontier:
            # grow a compact blob: prefer frontier tiles close to the (jittered) centre
            k = min(range(len(frontier)),
                    key=lambda j: (frontier[j][0] - ccx) ** 2 + (frontier[j][1] - ccy) ** 2
                    + rng.random() * 2.5)
            q = frontier.pop(k)
            if q in tile_set or not self.inb(q[0], q[1], 3):
                continue
            if self.t[self.idx(*q)] in (WATER, MOUNTAIN, RUIN) and strict:
                continue
            tiles.append(q)
            tile_set.add(q)
            add_frontier(*q)
        # validate
        bad = 0
        for (x, y) in tiles:
            i = self.idx(x, y)
            if self.oil_mark[i]:
                return None
            sx_ok = True
            for p in range(self.np):
                sx, sy = self.m.start_positions[p]
                if sx - 2 <= x <= sx + 4 and sy - 2 <= y <= sy + 4:
                    sx_ok = False
            if not sx_ok:
                return None
            if self.t[i] in (WATER, MOUNTAIN, RUIN):
                bad += 1
        if strict and bad:
            return None
        if near_start is not None:
            cx = sum(x for x, _ in tiles) / len(tiles) + 0.5
            cy = sum(y for _, y in tiles) / len(tiles) + 0.5
            scx, scy = self.start_centre(near_start)
            if not 6.0 <= math.hypot(cx - scx, cy - scy) <= 13.5:
                return None
        return self.commit_field(tiles, fid)

    def commit_field(self, tiles: List[Tuple[int, int]], fid: int) -> OilField:
        n = self.n
        for (x, y) in tiles:
            self.t[self.idx(x, y)] = OIL
        for (x, y) in tiles:
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < n and 0 <= yy < n:
                        self.oil_mark[yy * n + xx] = 1
                        # oil seeps out: no water/mountain hugging the pool edge
                        if abs(dx) + abs(dy) == 1 and self.t[yy * n + xx] in (WATER, MOUNTAIN):
                            self.t[yy * n + xx] = DIRT
            # mountains just south of the pool would rise over it on screen
            for dy in range(1, 4):
                for dx in (-1, 0, 1):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < n and 0 <= yy < n and self.t[yy * n + xx] == MOUNTAIN:
                        self.t[yy * n + xx] = ROCK
        cx = int(round(sum(x for x, _ in tiles) / len(tiles)))
        cy = int(round(sum(y for _, y in tiles) / len(tiles)))
        return OilField(fid, cx, cy, tiles,
                        reserve=data.OIL_FIELD_RESERVE * RESOURCE_RESERVE_MULT[self.resources])

    def force_field(self, scx: float, scy: float, fid: int) -> OilField:
        """Fallback: carve a field near a start regardless of terrain."""
        rng = self.rng
        n = self.n
        best = None
        for _ in range(500):
            ang = rng.uniform(0, 2 * math.pi)
            dist = rng.uniform(7, 11)
            fx = int(scx + math.cos(ang) * dist)
            fy = int(scy + math.sin(ang) * dist)
            if not (4 <= fx <= n - 6 and 4 <= fy <= n - 6):
                continue
            core = [(fx, fy), (fx + 1, fy), (fx, fy + 1), (fx + 1, fy + 1),
                    (fx + 2, fy), (fx + 2, fy + 1)]
            if any(self.oil_mark[self.idx(x, y)] for x, y in core):
                continue
            if any(sx - 2 <= x <= sx + 4 and sy - 2 <= y <= sy + 4
                   for (x, y) in core for (sx, sy) in self.m.start_positions):
                continue
            best = core
            break
        if best is None:  # pragma: no cover - extremely unlikely
            sx, sy = self.m.start_positions[0]
            best = [(sx + 6, sy), (sx + 7, sy), (sx + 6, sy + 1), (sx + 7, sy + 1)]
        return self.commit_field(best, fid)

    # 6. cleanup + connectivity ------------------------------------------------
    def components(self, pred) -> List[List[int]]:
        n, t = self.n, self.t
        seen = bytearray(n * n)
        comps = []
        for start in range(n * n):
            if seen[start] or not pred(t[start]):
                continue
            comp = [start]
            seen[start] = 1
            k = 0
            while k < len(comp):
                i = comp[k]
                k += 1
                x, y = i % n, i // n
                for dx, dy in _N4:
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < n and 0 <= yy < n:
                        j = yy * n + xx
                        if not seen[j] and pred(t[j]):
                            seen[j] = 1
                            comp.append(j)
            comps.append(comp)
        return comps

    def cleanup_fragments(self) -> None:
        """Remove tiny lakes / mountain specks that look like noise."""
        for comp in self.components(lambda tt: tt == WATER):
            if len(comp) < 6:
                for i in comp:
                    self.t[i] = DIRT
        for comp in self.components(lambda tt: tt == MOUNTAIN):
            if len(comp) < 5:
                for i in comp:
                    self.t[i] = ROCK

    def ensure_connectivity(self) -> None:
        """Carve passages until all starts, oil fields and big open areas connect."""
        if (self.map_type == "mixed" and _point_mirrored(self.np)
                and self.n <= _LEGACY_MAX_SIZE):
            self._connect_classic()
        else:
            self._connect_all()

    def _targets(self) -> List[int]:
        targets = []
        for (px, py) in self.m.start_positions[1:]:
            targets.append(self.idx(px + 1, py + 1))
        for f in self.m.oil_fields:
            targets.append(self.idx(*f.tiles[0]))
        return targets

    def _connect_classic(self) -> None:
        """The original algorithm (byte-identical maps for old saves): one
        carve per round, components recomputed every round, at most
        ``_LEGACY_CONNECT_ROUNDS`` rounds (which can leave big valleys of a
        mountainous map unreachable; see :meth:`_connect_all`).  Only for
        "mixed" maps with corner starts up to ``_LEGACY_MAX_SIZE``."""
        n = self.n
        passable = PASSABLE_TILES
        for _round in range(_LEGACY_CONNECT_ROUNDS):
            comps = self.components(lambda tt: tt in passable)
            comp_of = [-1] * (n * n)
            for ci, comp in enumerate(comps):
                for i in comp:
                    comp_of[i] = ci
            sx, sy = self.m.start_positions[0]
            main = comp_of[self.idx(sx + 1, sy + 1)]
            targets = self._targets()
            missing = [i for i in targets if comp_of[i] != main]
            if not missing:
                big = [c for ci, c in enumerate(comps) if ci != main and len(c) >= _POCKET_MIN]
                if not big:
                    return
                missing = [big[0][0]]
            self.carve(comp_of, main, missing[0])
            self.drop_broken_ruins()

    def _connect_all(self) -> None:
        """Connect every start, every oil field and every open area of at
        least ``_POCKET_MIN`` tiles to the area of start 0, without a round cap.

        The components are computed once; after each carve the carved path and
        everything it opened up is flooded into the reached set, so the whole
        pass costs one component scan plus one Dijkstra per pocket (a
        "mountain" map can have dozens of enclosed valleys).

        First every start gets a short ground path to its own two oil fields
        (:meth:`_connect_home_fields`): "reached" alone does not say how far
        round a field's valley the route goes."""
        self._connect_home_fields()
        n, t = self.n, self.t
        passable = PASSABLE_TILES
        comps = self.components(lambda tt: tt in passable)
        reached = bytearray(n * n)
        sx, sy = self.m.start_positions[0]
        self._flood_reached(reached, [self.idx(sx + 1, sy + 1)])
        todo: List[List[int]] = [[i] for i in self._targets()]
        # big pockets, biggest first (ties: scan order); carved from the whole
        # pocket (its nearest tile), so a pocket in a map corner works too
        order = sorted(range(len(comps)), key=lambda ci: (-len(comps[ci]), ci))
        todo += [comps[ci] for ci in order if len(comps[ci]) >= _POCKET_MIN]
        for sources in todo:
            if reached[sources[0]]:
                continue
            path = self._carve_path(reached, sources)
            self.drop_broken_ruins()
            self._flood_reached(reached, path)

    def home_path_limit(self, p: int, f: OilField) -> float:
        """Longest allowed ground path (tiles) from start ``p`` to its home
        field ``f`` (see ``_HOME_PATH_FACTOR``)."""
        scx, scy = self.start_centre(p)
        fx = sum(x for x, _ in f.tiles) / len(f.tiles) + 0.5
        fy = sum(y for _, y in f.tiles) / len(f.tiles) + 0.5
        return _HOME_PATH_FACTOR * math.hypot(fx - scx, fy - scy) + _HOME_PATH_SLACK

    def _connect_home_fields(self) -> None:
        """Give every start a ground path to each of its two home fields
        (``oil_fields[2p]`` and ``[2p + 1]``) no longer than
        :meth:`home_path_limit`.  A field that is further by ground (a ridge
        between it and the start, only passable the long way round) gets a
        direct pass carved to the start's centre tile, with ever cheaper carve
        costs (``_HOME_CARVE_COSTS``) until the bound holds.  Carving only
        opens tiles, so later carves and passes keep the bound (and
        ``fill_shore_spits`` only floods dead ends, never a shortest path)."""
        fields = self.m.oil_fields
        for p, (sx, sy) in enumerate(self.m.start_positions):
            src = self.idx(sx + 1, sy + 1)
            for f in fields[2 * p:2 * p + 2]:
                limit = self.home_path_limit(p, f)
                goals = [self.idx(x, y) for x, y in f.tiles]
                for costs in _HOME_CARVE_COSTS:
                    if self.ground_dist(src, goals, limit) <= limit:
                        break
                    self._carve(lambda i, src=src: i == src, goals, costs)
                    self.drop_broken_ruins()

    def ground_dist(self, src: int, goals: List[int], limit: float) -> float:
        """4-connected ground distance from tile ``src`` to the nearest of
        ``goals`` (breadth-first, gives up past ``limit``: returns inf)."""
        n, t = self.n, self.t
        passable = _PASSABLE_LUT
        goal = set(goals)
        if not passable[t[src]]:
            return math.inf
        dist = {src: 0}
        frontier = [src]
        d = 0
        while frontier and d <= limit:
            nxt = []
            for i in frontier:
                if i in goal:
                    return d
                x, y = i % n, i // n
                for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1),
                              (i - n, y > 0), (i + n, y < n - 1)):
                    if ok and j not in dist and passable[t[j]]:
                        dist[j] = d + 1
                        nxt.append(j)
            frontier = nxt
            d += 1
        return math.inf

    def _flood_reached(self, reached: bytearray, seeds: List[int]) -> None:
        """Mark every passable tile 4-connected to ``seeds`` as reached."""
        n, t = self.n, self.t
        passable = _PASSABLE_LUT
        stack = [i for i in seeds if passable[t[i]] and not reached[i]]
        for i in stack:
            reached[i] = 1
        while stack:
            i = stack.pop()
            x, y = i % n, i // n
            if x > 0 and not reached[i - 1] and passable[t[i - 1]]:
                reached[i - 1] = 1
                stack.append(i - 1)
            if x < n - 1 and not reached[i + 1] and passable[t[i + 1]]:
                reached[i + 1] = 1
                stack.append(i + 1)
            if y > 0 and not reached[i - n] and passable[t[i - n]]:
                reached[i - n] = 1
                stack.append(i - n)
            if y < n - 1 and not reached[i + n] and passable[t[i + n]]:
                reached[i + n] = 1
                stack.append(i + n)

    def carve(self, comp_of: List[int], main: int, target: int) -> None:
        """Dijkstra from the target to the main component through any terrain."""
        self._carve(lambda i: comp_of[i] == main, target)

    def _carve_path(self, reached: bytearray, sources: List[int]) -> List[int]:
        """Carve from the nearest of ``sources`` to the nearest reached tile;
        returns the path plus the tiles next to it (which the pass widening
        may have opened up), all to be flooded into ``reached``."""
        path = self._carve(lambda i: reached[i] == 1, sources)
        n = self.n
        out = list(path)
        for i in path:
            x, y = i % n, i // n
            if x < n - 1:
                out.append(i + 1)
            if y < n - 1:
                out.append(i + n)
        return out

    def _carve(self, is_goal, target, cost_of: Optional[Dict[int, int]] = None) -> List[int]:
        """Cheapest path from ``target`` (a tile index, or a list of source
        tiles) to a tile where ``is_goal``; turns its blocked tiles into
        passable ones (mountain pass, ford, rubble) and returns it.
        ``cost_of``: step cost per blocked tile type (default water 9,
        mountain 7, ruin 5; every other tile costs 1)."""
        import heapq
        n, t = self.n, self.t
        if cost_of is None:
            cost_of = {WATER: 9, MOUNTAIN: 7, RUIN: 5}
        sources = [target] if isinstance(target, int) else list(target)
        dist = {i: 0 for i in sources}
        prev: Dict[int, int] = {}
        heap = [(0, i) for i in sources]
        heapq.heapify(heap)
        end = None
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist.get(i, 1 << 30):
                continue
            if is_goal(i):
                end = i
                break
            x, y = i % n, i // n
            for dx, dy in _N4:
                xx, yy = x + dx, y + dy
                if 1 <= xx < n - 1 and 1 <= yy < n - 1:
                    j = yy * n + xx
                    nd = d + cost_of.get(t[j], 1)
                    if nd < dist.get(j, 1 << 30):
                        dist[j] = nd
                        prev[j] = i
                        heapq.heappush(heap, (nd, j))
        if end is None:  # pragma: no cover
            return []
        i = end
        path = [i]
        while i in prev:
            i = prev[i]
            path.append(i)
        for i in path:
            tt = t[i]
            if tt in PASSABLE_TILES:
                continue
            x, y = i % n, i // n
            if tt == MOUNTAIN:
                t[i] = ROCK
                # widen mountain passes to two tiles for comfortable pathing
                for dx, dy in ((1, 0), (0, 1)):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < n and 0 <= yy < n and t[yy * n + xx] == MOUNTAIN:
                        t[yy * n + xx] = ROCK
            elif tt == WATER:
                t[i] = DIRT  # a muddy ford
            elif tt == RUIN:
                t[i] = RUBBLE
        return path

    def finalise_ruins(self) -> None:
        self.drop_broken_ruins()
        owned = bytearray(self.n * self.n)
        for r in self.ruins:
            for (x, y) in r.tiles():
                owned[self.idx(x, y)] = 1
        for i in range(self.n * self.n):
            if self.t[i] == RUIN and not owned[i]:
                self.t[i] = RUBBLE
        self.ruins.sort(key=lambda r: (r.ty + r.h, r.tx))

    # 7. heights ---------------------------------------------------------------
    def compute_heights(self) -> None:
        n, t, rng = self.n, self.t, self.rng
        h = self.m.heights
        # distance (in tiles) from mountain tiles to the mountain edge
        mdist = [0] * (n * n)
        q = deque()
        for i in range(n * n):
            if t[i] == MOUNTAIN:
                x, y = i % n, i // n
                edge = False
                for dx, dy in _N4:
                    xx, yy = x + dx, y + dy
                    if not (0 <= xx < n and 0 <= yy < n) or t[yy * n + xx] != MOUNTAIN:
                        edge = True
                        break
                if edge:
                    mdist[i] = 1
                    q.append(i)
        while q:
            i = q.popleft()
            x, y = i % n, i // n
            for dx, dy in _N4:
                xx, yy = x + dx, y + dy
                if 0 <= xx < n and 0 <= yy < n:
                    j = yy * n + xx
                    if t[j] == MOUNTAIN and mdist[j] == 0:
                        mdist[j] = mdist[i] + 1
                        q.append(j)
        # lake depth (tiles from shore)
        wdist = [0] * (n * n)
        for i in range(n * n):
            if t[i] == WATER:
                x, y = i % n, i // n
                if any(not (0 <= x + dx < n and 0 <= y + dy < n) or t[(y + dy) * n + x + dx] != WATER
                       for dx, dy in _N4):
                    wdist[i] = 1
                    q.append(i)
        while q:
            i = q.popleft()
            x, y = i % n, i // n
            for dx, dy in _N4:
                xx, yy = x + dx, y + dy
                if 0 <= xx < n and 0 <= yy < n:
                    j = yy * n + xx
                    if t[j] == WATER and wdist[j] == 0:
                        wdist[j] = wdist[i] + 1
                        q.append(j)
        self.m._mountain_depth = mdist
        self.m._water_depth = wdist

        dune_ang = rng.uniform(0, math.pi)
        ca, sa = math.cos(dune_ang), math.sin(dune_ang)
        wl = rng.uniform(4.0, 6.0)
        elev, det, warp = self.elev, self.detail, self.warp
        for y in range(n):
            for x in range(n):
                i = y * n + x
                tt = t[i]
                base = elev[i] * 8.0
                if tt == MOUNTAIN:
                    v = 26.0 + 12.0 * (mdist[i] - 1) + det[i] * 12.0
                    h[i] = min(74.0, v)
                elif tt == WATER:
                    h[i] = -3.0 - 2.0 * min(4, wdist[i])
                elif tt == SAND:
                    ph = (x * ca + y * sa) / wl * 2 * math.pi + warp[i] * 14.0
                    ph2 = (x * sa - y * ca) / (wl * 1.7) * 2 * math.pi + det[i] * 6.0
                    dune = (math.sin(ph) * 0.5 + 0.5) ** 1.6 * 0.7 + (math.sin(ph2) * 0.5 + 0.5) * 0.3
                    h[i] = base + dune * 6.5 * (0.25 + det[i])
                elif tt == ROCK:
                    h[i] = base + 2.0 + det[i] * 7.0
                elif tt == DIRT:
                    h[i] = base + det[i] * 3.0
                elif tt == OIL:
                    h[i] = base * 0.6
                else:  # ROAD, RUBBLE, RUIN
                    h[i] = base * 0.5 + (det[i] * 2.0 if tt == RUBBLE else 0.0)
        # flatten start plateaus a little (for nicer build areas)
        for (sx, sy) in self.m.start_positions:
            cx, cy = sx + 1, sy + 1
            for y in range(cy - 6, cy + 7):
                for x in range(cx - 6, cx + 7):
                    if self.inb(x, y):
                        i = y * n + x
                        if t[i] != MOUNTAIN:
                            d = math.hypot(x - cx, y - cy) / 6.0
                            k = max(0.0, 1.0 - d) * 0.8
                            h[i] = h[i] * (1 - k) + 3.0 * k


def _span(a: int, b: int) -> range:
    return range(a, b + 1) if b >= a else range(a, b - 1, -1)


def _angdiff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2 * math.pi) - math.pi
