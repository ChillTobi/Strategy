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

Generator 2 (``GENERATOR_VERSION``, new games; see :meth:`_Generator._run_v2`)
adds bridges (:class:`Bridge`, tile BRIDGE) where highways and the
connectivity pass cross water, and with water level "high" a connected network
of rivers (a ring channel round a central island plus spokes to the map
edges, fair by symmetry) and linked lakes.  Generator 1 maps are unchanged.
Generator 3 (``GENERATOR_VERSION``, new games) makes every oil field exactly the 2x2
block an oil rig covers; generator 1 and 2 maps are unchanged.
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
GENERATOR_VERSION = 4
#: longest bridge span (water tiles)
BRIDGE_MAX_LEN = 8

_PASSABLE_LUT = bytes(1 if t in PASSABLE_TILES else 0 for t in range(256))
#: passable with every bridge down (generator 2: the home-field guarantee)
_PASSABLE_NB_LUT = bytes(1 if t in PASSABLE_TILES and t != BRIDGE else 0 for t in range(256))
_WATER_SURFACE_LUT = bytes(1 if t in WATER_SURFACE else 0 for t in range(256))
_BUILDABLE_LUT = bytes(1 if t in BUILDABLE_TILES else 0 for t in range(256))


# ---------------------------------------------------------------------------
# Map objects
# ---------------------------------------------------------------------------

class OilField:
    """A cluster of OIL tiles sharing one oil reserve."""

    def __init__(self, fid: int, cx: int, cy: int, tiles: List[Tuple[int, int]],
                 reserve: float = data.OIL_FIELD_RESERVE, offshore: bool = False):
        self.id = fid
        #: generator 4: oil under open water (the tiles stay WATER); only a sea oil rig
        #: built by a tanker's crane can pump it (section 45)
        self.offshore = bool(offshore)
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
        #: generator 4: offshore oil fields (ids continue after ``oil_fields``)
        self.sea_fields: List[OilField] = []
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
                return self.field_by_id(fid)
        return None

    def field_by_id(self, fid: int) -> Optional[OilField]:
        """A field of ``oil_fields`` or (ids after them) of ``sea_fields``."""
        n = len(self.oil_fields)
        if 0 <= fid < n:
            return self.oil_fields[fid]
        if n <= fid < n + len(self.sea_fields):
            return self.sea_fields[fid - n]
        return None

    @property
    def all_fields(self) -> List[OilField]:
        return self.oil_fields + self.sea_fields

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
             "reserves": [f.reserve for f in self.all_fields],
             "capacities": [f.capacity for f in self.all_fields]}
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
        for f, r in zip(m.all_fields, d.get("reserves", [])):
            f.reserve = float(r)
        for f, c in zip(m.all_fields, d.get("capacities", [])):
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
        adds bridges (``GameMap.bridges``; "normal" is otherwise the
        generator 1 map) and with water "high" a connected network of rivers
        and lakes (about 10-15% water; see :meth:`_Generator._run_v2`)."""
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
        if generator >= 4:
            place_sea_fields(m)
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
        if m.tiles[ty * n + tx] in (OIL, BRIDGE) or (tx, ty) in field_tiles:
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


def place_sea_fields(m: GameMap) -> None:
    """Offshore oil (generator 4): 2x2 fields under open water, for sea oil rigs.

    Like the barrels this has its own string-seeded random stream, so terrain,
    cities, oil fields and barrels are exactly as in generator 3.  A field's 2x2
    core and the ring of tiles around it are all open WATER (a ship can sail
    all round it) in a lake of at least ``data.SEA_LAKE_MIN`` tiles.  Fields
    come in groups of ``num_players`` rotated about the centre (point mirrored
    for 2 and 4 players), all or none, so every player has the same share.
    Maps without a big enough lake simply get none.
    """
    rng = random.Random(f"wasteland-seaoil:{m.seed}:{m.width}")
    n, k = m.width, max(1, m.num_players)
    t = m.tiles
    # water components (4-connected), bridges are decks and not water for ships
    comp = [-1] * (n * n)
    sizes: List[int] = []
    for i in range(n * n):
        if t[i] != WATER or comp[i] >= 0:
            continue
        cid = len(sizes)
        comp[i] = cid
        stack, cnt = [i], 0
        while stack:
            j = stack.pop()
            cnt += 1
            x, y = j % n, j // n
            for nx_, ny_ in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx_ < n and 0 <= ny_ < n:
                    q = ny_ * n + nx_
                    if t[q] == WATER and comp[q] < 0:
                        comp[q] = cid
                        stack.append(q)
        sizes.append(cnt)
    starts = [(sx + 1.5, sy + 1.5) for sx, sy in m.start_positions[:m.num_players]]
    taken: List[Tuple[int, int]] = []

    def core_ok(x: int, y: int) -> bool:
        if not (4 <= x <= n - 6 and 4 <= y <= n - 6):
            return False
        c0 = comp[y * n + x]
        if c0 < 0 or sizes[c0] < data.SEA_LAKE_MIN:
            return False
        for yy in range(y - 2, y + 4):
            for xx in range(x - 2, x + 4):
                if t[yy * n + xx] != WATER:
                    return False
        if any(math.hypot(x + 1 - sx, y + 1 - sy) < data.SEA_FIELD_KEEP for sx, sy in starts):
            return False
        return all(abs(x - ax) > 5 or abs(y - ay) > 5 for ax, ay in taken)

    groups = {64: 1, 96: 1, 128: 2, 160: 2, 196: 3}.get(n, 1)
    made = 0
    fid = len(m.oil_fields)
    reserve = data.OIL_FIELD_RESERVE * RESOURCE_RESERVE_MULT.get(m.resources, 1.0)
    for _try in range(1500):
        if made >= groups:
            break
        x, y = rng.randint(5, n - 7), rng.randint(5, n - 7)
        if k in (1, 2, 4) and k != 1:
            spots = [(x, y)]
            if k >= 2:
                spots.append((n - 2 - x, n - 2 - y))
            if k == 4:
                spots += [(y, n - 2 - x), (n - 2 - y, x)]
        else:
            spots = []
            c = n / 2.0
            for i in range(k):
                a = 2.0 * math.pi * i / k
                ca, sa = math.cos(a), math.sin(a)
                dx, dy = x + 1 - c, y + 1 - c
                spots.append((int(round(c + dx * ca - dy * sa)) - 1,
                              int(round(c + dx * sa + dy * ca)) - 1))
        if len(set(spots)) < k:
            continue
        mark = len(taken)
        ok = True
        for sx_, sy_ in spots:
            if not core_ok(sx_, sy_):
                ok = False
                break
            taken.append((sx_, sy_))
        if not ok:
            del taken[mark:]
            continue
        for sx_, sy_ in spots:
            tiles = [(sx_ + i, sy_ + j) for j in (0, 1) for i in (0, 1)]
            f = OilField(fid, sx_, sy_, tiles, reserve=reserve, offshore=True)
            m.sea_fields.append(f)
            for (tx, ty) in tiles:
                m._field_of[ty * n + tx] = fid
            fid += 1
        made += 1
    if made == 0:
        # Lakes of the plain "normal" water are noise, not symmetric: no mirrored group
        # fits.  Fall back to single fields in the biggest lakes, one per ``k`` starts
        # worth of share (fair only by chance - the river network of high water is
        # symmetric and gets the mirrored groups above).
        solo = groups * k
        for _try in range(2000):
            if len(m.sea_fields) >= solo:
                break
            x, y = rng.randint(5, n - 7), rng.randint(5, n - 7)
            if not core_ok(x, y):
                continue
            taken.append((x, y))
            tiles = [(x + i, y + j) for j in (0, 1) for i in (0, 1)]
            f = OilField(fid, x, y, tiles, reserve=reserve, offshore=True)
            m.sea_fields.append(f)
            for (tx, ty) in tiles:
                m._field_of[ty * n + tx] = fid
            fid += 1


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

# generator 2, high water (see _Generator.add_rivers)
#: lake share factor (larger lakes; scales the same random draw)
HIGH_LAKE_MULT = 1.5
#: rivers keep this far (tiles, plus half their width) from every start centre
RIVER_START_CLEAR = 17.0
#: all water within this radius (tiles) of a start centre dries up
HOME_DRY = 15.0
#: lakes of at least this many tiles are linked into the river network
LAKE_LINK_MIN = 12
#: planned river bridges at these fractions of the (shortest) spoke
RIVER_BRIDGE_FRACS = (0.35, 0.7)
#: a planned river bridge may move this many tiles up / down the river
RIVER_BRIDGE_SHIFT = 4
#: no highway bridge within this many tiles of another bridge
HIGHWAY_BRIDGE_GAP = 3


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
        # generator 2 state (unused by generator 1)
        #: 1 = water of the river / lake network (high water): oil, fords
        #: and carving keep off it; None on generator 1
        self.keep_water: Optional[bytearray] = None
        self.bridges: List[Bridge] = []
        #: water runs under highways: (tiles, end0, end1, horizontal)
        self.highway_spans: List[tuple] = []
        #: angle of player 0 on a ring of starts (set by _ring_starts)
        self.ring_rot = 0.0
        #: True while the home-field paths are carved (no bridges allowed)
        self._home_mode = False
        #: generator 2: the carve may ford the network if nothing else works
        self._net_ford_ok = True

    # helpers ---------------------------------------------------------------
    def idx(self, x: int, y: int) -> int:
        return y * self.n + x

    def inb(self, x: int, y: int, margin: int = 0) -> bool:
        return margin <= x < self.n - margin and margin <= y < self.n - margin

    def run(self) -> None:
        if self.generator >= 2:
            self._run_v2()
            return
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
                if t[i] in (WATER, MOUNTAIN, RUIN, OIL, BRIDGE) or self.protect[i]:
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

    def base_terrain(self, shores: bool = True, water_mult: float = 1.0) -> None:
        """Noise terrain.  ``shores`` False leaves out the foothill / shore
        pass (generator 2 high water runs it after the rivers, :meth:`_shores`);
        ``water_mult`` scales the lake share (high water)."""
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
        if water_mult != 1.0:
            w_mult *= water_mult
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
        if shores:
            self._shores()

    def _shores(self) -> None:
        """Rocky foothills around mountains, damp dirt shore around water."""
        n, rng, t = self.n, self.rng, self.t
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
        self.ring_rot = rot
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
        if self.generator >= 2:
            self._record_highway_spans(pts)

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
        if self.keep_water is not None and self._near_network(tiles):
            return None
        if near_start is not None:
            cx = sum(x for x, _ in tiles) / len(tiles) + 0.5
            cy = sum(y for _, y in tiles) / len(tiles) + 0.5
            scx, scy = self.start_centre(near_start)
            if not 6.0 <= math.hypot(cx - scx, cy - scy) <= 13.5:
                return None
        return self.commit_field(tiles, fid)

    def commit_field(self, tiles: List[Tuple[int, int]], fid: int) -> OilField:
        if self.generator >= 3:
            tiles = list(tiles)[:4]     # a field is exactly the 2x2 an oil rig covers (section 37)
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
            if self.keep_water is not None and self._near_network(core):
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
        """Carve passages until all starts, oil fields and big open areas connect.

        Generator 2 keeps the classic loop where generator 1 has it (water
        "normal": the same map, crossings bridged), after the bridge-free
        home-field paths; high water always uses :meth:`_connect_all`."""
        if (self.map_type == "mixed" and _point_mirrored(self.np)
                and self.n <= _LEGACY_MAX_SIZE and self.water != "high"):
            if self.generator >= 2:
                self._connect_home_fields()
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
        n_targets = len(todo)
        todo += [comps[ci] for ci in order if len(comps[ci]) >= _POCKET_MIN]
        thin_ok = self.generator >= 2 and self.water == "high"
        for k, sources in enumerate(todo):
            if reached[sources[0]]:
                continue
            if thin_ok and k >= n_targets and self._thin_drownable(sources):
                continue      # :meth:`_flood_cut_off` drowns it
            # (generator 2: only a start or a field may, as a last resort,
            # be joined by a ford through the river network; an empty pocket
            # cut off by the rivers stays as it is)
            self._net_ford_ok = k < n_targets
            path = self._carve_path(reached, sources)
            self.drop_broken_ruins()
            self._flood_reached(reached, path)

    def _thin_drownable(self, comp: List[int]) -> bool:
        """High water: an empty pocket too thin to build on (no 3x3 block of
        its own tiles, e.g. a strip of land between a river and the map
        edge) that is bordered by nothing but water and the map edge.  It is
        not worth a bridge (one would lead nowhere and could end on the
        outer rows); :meth:`_flood_cut_off` turns it into water."""
        n, t = self.n, self.t
        cs = set(comp)
        wet = _WATER_SURFACE_LUT
        for i in comp:
            if t[i] == OIL or self.protect[i] or t[i] == BRIDGE:
                return False
            x, y = i % n, i // n
            for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
                if ok and j not in cs and not wet[t[j]]:
                    return False
        for i in comp:
            x, y = i % n, i // n
            if x + 2 < n and y + 2 < n and all(
                    (y + b) * n + x + a in cs for b in range(3) for a in range(3)):
                return False
        return True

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
        # generator 2: the paths must not need a bridge (they can fall)
        self._home_mode = self.generator >= 2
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
        self._home_mode = False

    def ground_dist(self, src: int, goals: List[int], limit: float) -> float:
        """4-connected ground distance from tile ``src`` to the nearest of
        ``goals`` (breadth-first, gives up past ``limit``: returns inf)."""
        n, t = self.n, self.t
        passable = _PASSABLE_NB_LUT if self._home_mode else _PASSABLE_LUT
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
        if self.generator >= 2:
            return self._carve_v2(is_goal, target, cost_of)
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
        # (a bridge deck counts as water: it sits at water level, so a deck
        # that falls or is rebuilt needs no new heights)
        wet = _WATER_SURFACE_LUT
        wdist = [0] * (n * n)
        for i in range(n * n):
            if wet[t[i]]:
                x, y = i % n, i // n
                if any(not (0 <= x + dx < n and 0 <= y + dy < n) or not wet[t[(y + dy) * n + x + dx]]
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
                    if wet[t[j]] and wdist[j] == 0:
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
                elif tt == WATER or tt == BRIDGE:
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

    # ------------------------------------------------------------------------
    # generator 2: water level and bridges
    # ------------------------------------------------------------------------

    def _run_v2(self) -> None:
        """Generator 2.  The main random stream draws exactly what generator
        1 draws (same order) for water "normal"; rivers use their own
        string-seeded stream.  Order:

        1. noise terrain (high: larger lakes, shores after the rivers)
        2. starts
        3. high: ring channel + spokes + linked lakes (:meth:`add_rivers`),
           then the damp shores
        4. cities (highways remember the water runs they cross)
        5. start areas, oil (high: never on or next to the network),
           fragments, shore spits (before any bridge exists: a deck would
           make an abutment look like a spit)
        6. planned bridges: river crossings (high, all-or-nothing per
           symmetry group) and highway gaps
        7. connectivity (:meth:`_connect_all`; home fields without bridges,
           everything else may cross water by a "link" bridge, a muddy ford
           only where no straight span fits), dead-end bridges pruned
        8. ruins, heights; ``GameMap.bridges`` filled
        """
        n = self.n
        high = self.water == "high"
        self.keep_water = bytearray(n * n)
        self.rrng = random.Random(f"wasteland-rivers:{self.m.seed}:{n}:{self.np}")
        self.base_terrain(shores=not high, water_mult=HIGH_LAKE_MULT if high else 1.0)
        self.place_starts()
        if high:
            self.add_rivers()
            self._shores()
        self.place_cities()
        self.clear_starts()
        self.place_oil()
        self.cleanup_fragments()
        self.fill_shore_spits()
        self._measure_land()
        if high:
            self.place_river_bridges()
        self.place_highway_bridges()
        self.ensure_connectivity()
        if high:
            self._flood_cut_off()
        self.prune_bridges()
        self.finalise_ruins()
        self.compute_heights()
        m = self.m
        m.ruins = self.ruins
        for f in m.oil_fields:
            for (x, y) in f.tiles:
                m._field_of[y * n + x] = f.id
        m.bridges = list(self.bridges)
        m.index_bridges()

    # -- rivers (high water) -------------------------------------------------
    def river_width(self) -> float:
        """River / ring channel width (disc diameter, tiles).  3 or more keeps
        the network one 2x2-navigable body of water (boats)."""
        n = self.n
        return 3.0 if n <= 96 else (3.4 if n <= 160 else 3.8)

    def ring_radius(self) -> float:
        return max(8.0, 0.1 * self.n)

    def spoke_angles(self) -> List[float]:
        """Corner layouts (1, 2, 4 players): 4 spokes to the edge midpoints
        (90 degree symmetric, hence point-mirrored too).  A ring of k starts:
        k spokes, each midway between two neighbouring starts."""
        if _point_mirrored(self.np):
            k, a0 = 4, -math.pi / 2
        else:
            k, a0 = self.np, self.ring_rot + math.pi / self.np
        return [a0 + 2 * math.pi * j / k for j in range(k)]

    def _stamp(self, x: float, y: float, r: float) -> None:
        n, t, kw, prot = self.n, self.t, self.keep_water, self.protect
        r2 = r * r
        ri = int(math.ceil(r)) + 1
        for yy in range(int(y) - ri, int(y) + ri + 1):
            if not 0 <= yy < n:
                continue
            dy2 = (yy + 0.5 - y) ** 2
            for xx in range(int(x) - ri, int(x) + ri + 1):
                if 0 <= xx < n and (xx + 0.5 - x) ** 2 + dy2 <= r2:
                    i = yy * n + xx
                    if not prot[i]:
                        t[i] = WATER
                        kw[i] = 1

    def _start_clear(self, x: float, y: float, need: float) -> bool:
        return all((x - sx) ** 2 + (y - sy) ** 2 >= need * need
                   for sx, sy in (self.start_centre(p) for p in range(self.np)))

    def add_rivers(self) -> None:
        """High water: a ring channel round a central island and spokes from
        it to beyond the map edge, all sharing one meander profile (so the
        river network is as symmetric as the starts), then every bigger lake
        linked in by a channel (:meth:`_link_lakes`).  Everything is kept
        ``RIVER_START_CLEAR`` (+ half the width) from every start centre, and
        all water within ``HOME_DRY`` of a start dries up, so a start and its
        home fields never sit across water from each other."""
        n, rr = self.n, self.rrng
        c = n / 2.0
        half = self.river_width() / 2.0
        r_ring = self.ring_radius()
        self.river_spokes: List[List[Tuple[float, float]]] = []
        # dry home zones (fair: the same radius for every start)
        for p in range(self.np):
            scx, scy = self.start_centre(p)
            for y in range(max(0, int(scy - HOME_DRY) - 1), min(n, int(scy + HOME_DRY) + 2)):
                for x in range(max(0, int(scx - HOME_DRY) - 1), min(n, int(scx + HOME_DRY) + 2)):
                    i = y * n + x
                    if self.t[i] == WATER and math.hypot(x + 0.5 - scx, y + 0.5 - scy) <= HOME_DRY:
                        self.t[i] = DIRT
        # the ring channel
        steps = max(16, int(2 * math.pi * r_ring * 2))
        for k in range(steps):
            a = 2 * math.pi * k / steps
            self._stamp(c + math.cos(a) * r_ring, c + math.sin(a) * r_ring, half)
        # the island inside is open ground (the centre oil field sits there)
        r_isl = r_ring - half - 0.5
        for y in range(int(c - r_isl) - 1, int(c + r_isl) + 2):
            for x in range(int(c - r_isl) - 1, int(c + r_isl) + 2):
                if 0 <= x < n and 0 <= y < n and math.hypot(x + 0.5 - c, y + 0.5 - c) <= r_isl:
                    i = y * n + x
                    if self.t[i] == WATER:
                        self.t[i] = DIRT
                    elif self.t[i] == MOUNTAIN:
                        self.t[i] = ROCK
        # one meander profile for every spoke
        angs = self.spoke_angles()
        amp = min(n * 0.07, 10.0)
        ph = [rr.uniform(0, 2 * math.pi) for _ in range(3)]
        wl = [rr.uniform(0.6, 0.9) * n * 0.5, rr.uniform(0.25, 0.4) * n * 0.5,
              rr.uniform(0.1, 0.18) * n * 0.5]
        need = RIVER_START_CLEAR + half
        rots = [(math.cos(a), math.sin(a)) for a in angs]
        prof: List[Tuple[float, Optional[float]]] = []
        s = r_ring
        s_end = n * 0.75
        while s < s_end:
            ramp = min(1.0, (s - r_ring) / (n * 0.12))
            off = amp * ramp * (0.6 * math.sin(s / wl[0] * 2 * math.pi + ph[0])
                                + 0.3 * math.sin(s / wl[1] * 2 * math.pi + ph[1])
                                + 0.1 * math.sin(s / wl[2] * 2 * math.pi + ph[2]))
            # shrink the meander until every rotated copy keeps clear of
            # every start; None = even the straight line is too close
            got: Optional[float] = None
            for _ in range(40):
                if all(self._start_clear(c + ca * s - sa * off, c + sa * s + ca * off, need)
                       for ca, sa in rots):
                    got = off
                    break
                if off == 0.0:
                    break
                off *= 0.8
                if abs(off) < 0.3:
                    off = 0.0
            prof.append((s, got))
            s += 0.5
        self.river_profile = prof
        for ca, sa in rots:
            pts: List[Tuple[float, float]] = []
            for s, off in prof:
                o = 0.0 if off is None else off
                x, y = c + ca * s - sa * o, c + sa * s + ca * o
                if not (-2 <= x < n + 2 and -2 <= y < n + 2):
                    break
                if off is not None:
                    self._stamp(x, y, half)
                pts.append((x, y))
            self.river_spokes.append(pts)
        self._link_lakes(r_isl)
        # rivers cut valleys: no mountain right on the bank (bridges need
        # abutments, units a way along the shore)
        n, t, kw = self.n, self.t, self.keep_water
        for i in range(n * n):
            if kw[i]:
                x, y = i % n, i // n
                for dx, dy in _N8:
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < n and 0 <= yy < n and t[yy * n + xx] == MOUNTAIN:
                        t[yy * n + xx] = ROCK

    def _link_lakes(self, r_isl: float) -> None:
        """Join every lake of at least ``LAKE_LINK_MIN`` tiles to the network
        by the cheapest 3-wide channel (over land; mountains cost more,
        existing water nothing), away from the start areas and the island;
        then flag the whole connected network in ``keep_water``."""
        import heapq
        n, t, kw = self.n, self.t, self.keep_water
        c = n / 2.0
        # tiles a channel may not touch
        block = bytearray(self.protect)
        lim = HOME_DRY + 1.5
        for p in range(self.np):
            scx, scy = self.start_centre(p)
            for y in range(max(0, int(scy - lim) - 1), min(n, int(scy + lim) + 2)):
                for x in range(max(0, int(scx - lim) - 1), min(n, int(scx + lim) + 2)):
                    if math.hypot(x + 0.5 - scx, y + 0.5 - scy) <= lim:
                        block[y * n + x] = 1
        for y in range(int(c - r_isl) - 2, int(c + r_isl) + 3):
            for x in range(int(c - r_isl) - 2, int(c + r_isl) + 3):
                if 0 <= x < n and 0 <= y < n and math.hypot(x + 0.5 - c, y + 0.5 - c) <= r_isl + 1:
                    block[y * n + x] = 1
        self._channel_block = block
        lakes = [comp for comp in self.components(lambda tt: tt == WATER)
                 if not any(kw[i] for i in comp)]
        lakes.sort(key=lambda comp: (-len(comp), comp[0]))
        for comp in lakes:
            if len(comp) < LAKE_LINK_MIN:
                break
            if kw[comp[0]]:
                continue          # already joined through an earlier channel
            dist = {i: 0 for i in comp}
            prev: Dict[int, int] = {}
            heap = [(0, i) for i in comp]
            heapq.heapify(heap)
            end = None
            while heap:
                d, i = heapq.heappop(heap)
                if d > dist[i]:
                    continue
                if kw[i]:
                    end = i
                    break
                if d > n:
                    break
                x, y = i % n, i // n
                for dx, dy in _N4:
                    xx, yy = x + dx, y + dy
                    if 1 <= xx < n - 1 and 1 <= yy < n - 1:
                        j = yy * n + xx
                        if block[j] or block[j - 1] or block[j + 1] or block[j - n] or block[j + n]:
                            continue
                        tj = t[j]
                        nd = d + (0 if tj == WATER else (4 if tj == MOUNTAIN else 1))
                        if nd < dist.get(j, 1 << 30):
                            dist[j] = nd
                            prev[j] = i
                            heapq.heappush(heap, (nd, j))
            if end is None:
                continue
            i = end
            path = []
            while i in prev:
                i = prev[i]
                path.append(i)
            for i in path:
                x, y = i % n, i // n
                for yy in (y - 1, y, y + 1):
                    for xx in (x - 1, x, x + 1):
                        if 0 <= xx < n and 0 <= yy < n:
                            j = yy * n + xx
                            if not block[j]:
                                t[j] = WATER
                                kw[j] = 1
            for i in comp:
                kw[i] = 1
        for comp in self.components(lambda tt: tt == WATER):
            if any(kw[i] for i in comp):
                for i in comp:
                    kw[i] = 1
        self._navigable_network()

    def _navigable_network(self) -> None:
        """Make the network one body of water a 2x2 boat can sail: where
        parts of it only touch through a one-tile neck (a lake brushing a
        river), dig a 2-wide channel from each part to the main body."""
        import heapq
        n, t, kw = self.n, self.t, self.keep_water
        block = self._channel_block
        w = n - 1

        def wet_block(b: int) -> bool:
            i = (b // w) * n + b % w
            return (kw[i] and kw[i + 1] and kw[i + n] and kw[i + n + 1]
                    and t[i] == WATER and t[i + 1] == WATER and t[i + n] == WATER
                    and t[i + n + 1] == WATER)

        wet = bytearray(w * w)
        for b in range(w * w):
            if wet_block(b):
                wet[b] = 1
        comp_of = [-1] * (w * w)
        comps: List[List[int]] = []
        for s0 in range(w * w):
            if not wet[s0] or comp_of[s0] >= 0:
                continue
            ci = len(comps)
            comp = [s0]
            comp_of[s0] = ci
            k = 0
            while k < len(comp):
                b = comp[k]
                k += 1
                x, y = b % w, b // w
                for xx, yy in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= xx < w and 0 <= yy < w:
                        q = yy * w + xx
                        if wet[q] and comp_of[q] < 0:
                            comp_of[q] = ci
                            comp.append(q)
            comps.append(comp)
        if len(comps) < 2:
            return
        order = sorted(range(len(comps)), key=lambda ci: (-len(comps[ci]), ci))
        main = bytearray(w * w)
        for b in comps[order[0]]:
            main[b] = 1
        for ci in order[1:]:
            comp = comps[ci]
            if main[comp[0]]:
                continue
            dist = {b: 0 for b in comp}
            prev: Dict[int, int] = {}
            heap = [(0, b) for b in comp]
            heapq.heapify(heap)
            end = None
            while heap:
                d, b = heapq.heappop(heap)
                if d > dist[b]:
                    continue
                if main[b]:
                    end = b
                    break
                if d > 2 * n:
                    break
                x, y = b % w, b // w
                for xx, yy in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= xx < w and 0 <= yy < w:
                        q = yy * w + xx
                        i = yy * n + xx
                        quad = (i, i + 1, i + n, i + n + 1)
                        if any(block[j] for j in quad):
                            continue
                        nd = d + 1 + sum(3 if t[j] == MOUNTAIN else 2
                                         for j in quad if not kw[j])
                        if nd < dist.get(q, 1 << 30):
                            dist[q] = nd
                            prev[q] = b
                            heapq.heappush(heap, (nd, q))
            if end is None:
                continue
            b = end
            while b in prev:
                b = prev[b]
                i = (b // w) * n + b % w
                for j in (i, i + 1, i + n, i + n + 1):
                    t[j] = WATER
                    kw[j] = 1
                main[b] = 1
            for b in comp:
                main[b] = 1

    def _near_network(self, tiles: Sequence[Tuple[int, int]]) -> bool:
        """True if a tile of ``tiles`` is on or next to (8-neighbourhood) the
        river / lake network (an oil field there would plug it)."""
        n, kw = self.n, self.keep_water
        for x, y in tiles:
            for yy in (y - 1, y, y + 1):
                for xx in (x - 1, x, x + 1):
                    if 0 <= xx < n and 0 <= yy < n and kw[yy * n + xx]:
                        return True
        return False

    # -- bridges -------------------------------------------------------------
    def _abutment_ok(self, x: int, y: int) -> bool:
        """A bridge end: land a unit can stand on (no mountain / ruin)."""
        return (1 <= x < self.n - 1 and 1 <= y < self.n - 1
                and self.t[y * self.n + x] not in (WATER, BRIDGE, MOUNTAIN, RUIN))

    def span_at(self, x: int, y: int, horizontal: bool):
        """The straight water run through tile (x, y) along an axis, if both
        its ends are good abutments and it is at most ``BRIDGE_MAX_LEN``
        long: ``(tiles, end0, end1)``, else None."""
        n, t = self.n, self.t
        if not (1 <= x < n - 1 and 1 <= y < n - 1) or t[y * n + x] != WATER:
            return None
        dx, dy = (1, 0) if horizontal else (0, 1)
        ax, ay = x, y
        while 0 <= ax - dx and 0 <= ay - dy and t[(ay - dy) * n + ax - dx] == WATER:
            ax, ay = ax - dx, ay - dy
            if abs(ax - x) + abs(ay - y) + 1 > BRIDGE_MAX_LEN:
                return None
        bx, by = x, y
        while bx + dx < n and by + dy < n and t[(by + dy) * n + bx + dx] == WATER:
            bx, by = bx + dx, by + dy
            if abs(bx - ax) + abs(by - ay) + 1 > BRIDGE_MAX_LEN:
                return None
        e0, e1 = (ax - dx, ay - dy), (bx + dx, by + dy)
        if not (self._abutment_ok(*e0) and self._abutment_ok(*e1)):
            return None
        ln = abs(bx - ax) + abs(by - ay) + 1
        return [(ax + k * dx, ay + k * dy) for k in range(ln)], e0, e1

    def _parallel(self, tiles, e0, e1, horizontal: bool):
        """The second lane of a 2-wide bridge: the same run shifted one tile
        across (+1 first, then -1), if it is water all along with good
        abutments level with ``e0`` / ``e1``.  ``(tiles, e0, e1)`` or None."""
        n, t = self.n, self.t
        for o in (1, -1):
            ox, oy = (0, o) if horizontal else (o, 0)
            lane = [(x + ox, y + oy) for x, y in tiles]
            if not all(1 <= x < n - 1 and 1 <= y < n - 1 and t[y * n + x] == WATER
                       for x, y in lane):
                continue
            f0 = (e0[0] + ox, e0[1] + oy)
            f1 = (e1[0] + ox, e1[1] + oy)
            if self._abutment_ok(*f0) and self._abutment_ok(*f1):
                return lane, f0, f1
        return None

    def _build_bridge(self, tiles, e0, e1, horizontal: bool, kind: str,
                      lane=None) -> "Bridge":
        """Lay a deck (tiles become BRIDGE) and protect its abutments."""
        n, t = self.n, self.t
        deck = list(tiles)
        ends = [e0, e1]
        if lane is not None:
            deck += lane[0]
            ends += [lane[1], lane[2]]
        for x, y in deck:
            t[y * n + x] = BRIDGE
            self.protect[y * n + x] = 1
        for x, y in ends:
            i = y * n + x
            if not _PASSABLE_LUT[t[i]] or t[i] == BRIDGE:  # pragma: no cover - checked
                t[i] = DIRT
            if kind == "highway" and t[i] in (SAND, DIRT, ROCK, RUBBLE):
                t[i] = ROAD
            self.protect[i] = 1
        e0, e1 = sorted((tuple(e0), tuple(e1)))
        b = Bridge(len(self.bridges), deck, horizontal, 2 if lane is not None else 1,
                   (e0, e1), kind)
        self.bridges.append(b)
        return b

    def _record_highway_spans(self, pts: List[Tuple[int, int]]) -> None:
        """Remember the straight water runs a highway crosses (they become
        bridges once the terrain is final, :meth:`place_highway_bridges`).
        Draws no random numbers."""
        n, t = self.n, self.t
        k = 0
        while k < len(pts):
            x, y = pts[k]
            if not (self.inb(x, y) and t[y * n + x] == WATER):
                k += 1
                continue
            j = k
            while j + 1 < len(pts):
                qx, qy = pts[j + 1]
                if not (self.inb(qx, qy) and t[qy * n + qx] == WATER):
                    break
                j += 1
            run = pts[k:j + 1]
            k = j + 1
            if k >= len(pts) or j - len(run) + 1 == 0 or len(run) > BRIDGE_MAX_LEN:
                continue          # open at the end of the highway
            if len(set(run)) != len(run):
                continue          # turns at the corner of the L
            before, after = pts[j - len(run)], pts[k]
            line = [before] + run + [after]
            horizontal = all(p[1] == line[0][1] for p in line)
            if not horizontal and not all(p[0] == line[0][0] for p in line):
                continue
            mid = run[len(run) // 2]
            self.highway_spans.append((mid, horizontal))

    def _label(self, lut: bytes) -> Tuple[List[int], List[int]]:
        """4-connected areas of the tiles ``t`` with ``lut[t]``: (area index
        per tile or -1, size per area).  A faster :meth:`components`."""
        n, t = self.n, self.t
        nn = n * n
        comp_of = [-1] * nn
        sizes: List[int] = []
        for s0 in range(nn):
            if comp_of[s0] >= 0 or not lut[t[s0]]:
                continue
            ci = len(sizes)
            comp_of[s0] = ci
            stack = [s0]
            k = 0
            while stack:
                i = stack.pop()
                k += 1
                x = i % n
                if x > 0 and comp_of[i - 1] < 0 and lut[t[i - 1]]:
                    comp_of[i - 1] = ci
                    stack.append(i - 1)
                if x < n - 1 and comp_of[i + 1] < 0 and lut[t[i + 1]]:
                    comp_of[i + 1] = ci
                    stack.append(i + 1)
                if i >= n and comp_of[i - n] < 0 and lut[t[i - n]]:
                    comp_of[i - n] = ci
                    stack.append(i - n)
                if i < nn - n and comp_of[i + n] < 0 and lut[t[i + n]]:
                    comp_of[i + n] = ci
                    stack.append(i + n)
            sizes.append(k)
        return comp_of, sizes

    def _measure_land(self) -> None:
        """Size of every tile's ground area (no bridges), for
        :meth:`_leads_somewhere`.  Areas only grow afterwards (carving)."""
        comp_of, sizes = self._label(_PASSABLE_NB_LUT)
        self._land_size = [sizes[c] if c >= 0 else 0 for c in comp_of]

    def _leads_somewhere(self, sp) -> bool:
        """Both ends of span ``sp`` rest on a real area of ground, not an
        islet (which :meth:`prune_bridges` would take the bridge off again)."""
        n = self.n
        return all(self._land_size[y * n + x] >= _POCKET_MIN for x, y in sp[1:3])

    def place_highway_bridges(self) -> None:
        """Bridge every highway gap over water that is still a valid span
        (2 wide where the parallel run fits too)."""
        for (x, y), horizontal in self.highway_spans:
            sp = self.span_at(x, y, horizontal)
            if sp is None or not self._leads_somewhere(sp):
                continue
            tiles, e0, e1 = sp
            if any(abs(x - u) <= HIGHWAY_BRIDGE_GAP and abs(y - v) <= HIGHWAY_BRIDGE_GAP
                   for b in self.bridges for u, v in b.tiles for x, y in tiles):
                continue      # a bridge right next to it already crosses here
            self._build_bridge(tiles, e0, e1, horizontal, "highway",
                               self._parallel(tiles, e0, e1, horizontal))

    def _bridge_zone(self, gap: int) -> set:
        """Tiles within ``gap`` (Chebyshev) of a deck tile already laid."""
        zone = set()
        for b in self.bridges:
            for u, v in b.tiles:
                for yy in range(v - gap, v + gap + 1):
                    for xx in range(u - gap, u + gap + 1):
                        zone.add((xx, yy))
        return zone

    def _span_near(self, x: float, y: float, horizontal: bool, along: Tuple[float, float],
                   longest: Optional[int] = None):
        """Shortest span crossing the river near the continuous point (x, y):
        tried at 0..``RIVER_BRIDGE_SHIFT`` tiles up and down the river; at
        most about 1.5 river widths long (straight across, not along it)
        unless ``longest`` says otherwise."""
        best = None
        if longest is None:
            longest = int(self.river_width() * 1.5) + 2
        ux, uy = along
        for d in range(RIVER_BRIDGE_SHIFT + 1):
            for sgn in ((1,) if d == 0 else (1, -1)):
                qx = int(math.floor(x + ux * d * sgn))
                qy = int(math.floor(y + uy * d * sgn))
                # step onto the water across the river if the point is on land
                for k in range(0, 4):
                    for s2 in ((1,) if k == 0 else (1, -1)):
                        px, py = (qx + s2 * k, qy) if horizontal else (qx, qy + s2 * k)
                        sp = self.span_at(px, py, horizontal)
                        if sp and (len(sp[0]) > longest or not self._leads_somewhere(sp)):
                            sp = None
                        if sp and (best is None or len(sp[0]) < len(best[0])):
                            best = sp
                    if best:
                        break
        return best

    def place_river_bridges(self) -> None:
        """High water: planned crossings.  At ``RIVER_BRIDGE_FRACS`` of the
        spokes (the same profile point on every rotated copy) and once over
        the ring channel per sector (the direction of a start on a ring map,
        of a corner on a corner map).  Each group of copies is built all or
        nothing (fair): if a copy has no valid span the point is moved a bit
        along the river, and dropped for every copy if nothing fits.  A
        group is 2 wide only if every copy can be."""
        n = self.n
        c = n / 2.0
        angs = self.spoke_angles()
        k = len(angs)
        groups = []
        # over the ring, between the spokes
        r_ring = self.ring_radius()
        # mid-sector, or on a corner map (sector centre on a diagonal, where
        # an axis-aligned span would run along the channel) a quarter of the
        # sector further round; if a copy finds no span there (a lake merged
        # into the channel), the same point is tried on every copy turned a
        # bit round the ring, so the island always gets its symmetric
        # crossings instead of one asymmetric "link" bridge
        sector = 2 * math.pi / k
        fracs = ((0.25, 0.75, 0.375, 0.625, 0.5) if k == 4
                 else (0.5, 0.375, 0.625, 0.25, 0.75))
        ring_tries = []
        for fr in fracs:
            ring = []
            for a in angs:
                b = a + sector * fr
                ca, sa = math.cos(b), math.sin(b)
                horizontal = abs(ca) >= abs(sa) - 1e-9
                # along the channel: the tangent, snapped to the other axis
                along = (0.0, 1.0) if horizontal else (1.0, 0.0)
                ring.append((c + ca * r_ring, c + sa * r_ring, horizontal, along))
            ring_tries.append(ring)
        groups.append(ring_tries)
        # along the spokes
        spokes = self.river_spokes
        short = min(len(p) for p in spokes) if spokes else 0
        # profile points are 0.5 tiles apart from the ring outwards; keep
        # clear of the junction with the ring
        i0 = int(4 * self.river_width())
        for frac in RIVER_BRIDGE_FRACS:
            tries = []
            for df in (0.0, 0.03, -0.03, 0.06, -0.06, 0.09, -0.09):
                idx = i0 + int((short - i0) * (frac + df))
                if not i0 <= idx < short:
                    continue
                cand = []
                for pts in spokes:
                    x, y = pts[idx]
                    x2, y2 = pts[min(len(pts) - 1, idx + 4)]
                    x1, y1 = pts[max(0, idx - 4)]
                    dx, dy = x2 - x1, y2 - y1
                    horizontal = abs(dy) >= abs(dx)   # river runs along y: span along x
                    ln = math.hypot(dx, dy) or 1.0
                    cand.append((x, y, horizontal, (dx / ln, dy / ln)))
                tries.append(cand)
            groups.append(tries)
        gap = HIGHWAY_BRIDGE_GAP
        for tries in groups:
            # every position at the usual length first, then (last resort,
            # still all or nothing) the same positions with any span up to
            # BRIDGE_MAX_LEN
            for cand, longest in ([(cd, None) for cd in tries]
                                  + [(cd, BRIDGE_MAX_LEN) for cd in tries]):
                spans = []
                for x, y, horizontal, along in cand:
                    sp = self._span_near(x, y, horizontal, along, longest)
                    if sp is None:
                        break
                    spans.append((sp, horizontal))
                if len(spans) < len(cand):
                    continue
                # the copies must not share tiles, and a crossing keeps clear
                # of the bridges of the groups before it (two decks side by
                # side would be one crossing point with two hit-point pools)
                near = self._bridge_zone(gap)
                used = set()
                clash = False
                for (tiles, e0, e1), _h in spans:
                    for q in tiles + [e0, e1]:
                        if q in used:
                            clash = True
                        used.add(q)
                    if any(q in near for q in tiles):
                        clash = True
                if clash:
                    continue
                lanes = [self._parallel(sp[0], sp[1], sp[2], h) for sp, h in spans]
                wide = all(ln is not None for ln in lanes)
                if wide:
                    lt = set()
                    for ln in lanes:
                        for q in ln[0] + [ln[1], ln[2]]:
                            if q in used or q in lt:
                                wide = False
                            lt.add(q)
                        if any(q in near for q in ln[0]):
                            wide = False
                for (sp, h), ln in zip(spans, lanes):
                    self._build_bridge(sp[0], sp[1], sp[2], h, "river", ln if wide else None)
                break

    def _carve_v2(self, is_goal, target, cost_of: Optional[Dict[int, int]] = None,
                  net_fords: bool = False) -> List[int]:
        """Generator 2 :meth:`_carve`: water is crossed by a "link" bridge
        where a straight run of at most ``BRIDGE_MAX_LEN`` water tiles has
        good abutments on both sides (cost ``6 + 3`` per extra tile), by a
        muddy ford only otherwise, and never through the river / lake network
        (``keep_water``) unless there is no other way at all.  While the
        home-field paths are carved (``_home_mode``) there are no bridges:
        existing decks are not crossed, no new ones laid."""
        import heapq
        n, t, kw = self.n, self.t, self.keep_water
        home = self._home_mode
        if cost_of is None:
            cost_of = {WATER: 9, MOUNTAIN: 7, RUIN: 5}
        wcost = cost_of.get(WATER, 9)
        sources = [target] if isinstance(target, int) else list(target)
        dist = {i: 0 for i in sources}
        prev: Dict[int, int] = {}
        jump: Dict[int, Tuple[int, int, int]] = {}
        heap = [(0, i) for i in sources]
        heapq.heapify(heap)
        end = None
        no_jump = (WATER, BRIDGE, MOUNTAIN, RUIN)
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist.get(i, 1 << 30):
                continue
            if is_goal(i):
                end = i
                break
            x, y = i % n, i // n
            ti = t[i]
            # the near abutment must be a good one too (not on the outer
            # rows: a source tile may lie there)
            can_jump = (not home and ti not in no_jump
                        and 1 <= x < n - 1 and 1 <= y < n - 1)
            for dx, dy in _N4:
                xx, yy = x + dx, y + dy
                if not (1 <= xx < n - 1 and 1 <= yy < n - 1):
                    continue
                j = yy * n + xx
                tj = t[j]
                if tj == BRIDGE and home:
                    continue
                if tj == WATER:
                    if can_jump:
                        # k ends on the first tile past the run: k - 1
                        # water tiles, at most BRIDGE_MAX_LEN of them (a
                        # longer run leaves water at k: no abutment)
                        k = 1
                        while (k <= BRIDGE_MAX_LEN and 1 <= x + dx * k < n - 1
                               and 1 <= y + dy * k < n - 1
                               and t[(y + dy * k) * n + x + dx * k] == WATER):
                            k += 1
                        ex, ey = x + dx * k, y + dy * k
                        if self._abutment_ok(ex, ey):
                            e = ey * n + ex
                            nd = d + 6 + 3 * (k - 2) + cost_of.get(t[e], 1)
                            if nd < dist.get(e, 1 << 30):
                                dist[e] = nd
                                prev[e] = i
                                jump[e] = (dx, dy, k - 1)
                                heapq.heappush(heap, (nd, e))
                    if kw[j] and not net_fords:
                        continue
                    nd = d + wcost
                else:
                    nd = d + cost_of.get(tj, 1)
                if nd < dist.get(j, 1 << 30):
                    dist[j] = nd
                    prev[j] = i
                    jump.pop(j, None)
                    heapq.heappush(heap, (nd, j))
        if end is None:
            if not net_fords and self._net_ford_ok and any(kw):
                return self._carve_v2(is_goal, target, cost_of, net_fords=True)
            return []
        i = end
        path = [i]
        decks = []
        while i in prev:
            p = prev[i]
            if i in jump:
                dx, dy, k = jump[i]
                px, py = p % n, p // n
                tiles = [(px + dx * s, py + dy * s) for s in range(1, k + 1)]
                decks.append((tiles, (px, py), (i % n, i // n), dy == 0))
                path.extend(yy * n + xx for xx, yy in tiles)
            i = p
            path.append(i)
        for tiles, e0, e1, horizontal in decks:
            if all(t[yy * n + xx] == WATER for xx, yy in tiles):
                self._build_bridge(tiles, e0, e1, horizontal, "link")
        for i in path:
            tt = t[i]
            if _PASSABLE_LUT[tt]:
                continue
            x, y = i % n, i // n
            if tt == MOUNTAIN:
                t[i] = ROCK
                for dx, dy in ((1, 0), (0, 1)):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < n and 0 <= yy < n and t[yy * n + xx] == MOUNTAIN:
                        t[yy * n + xx] = ROCK
            elif tt == WATER:
                t[i] = DIRT  # a muddy ford
            elif tt == RUIN:
                t[i] = RUBBLE
        return path

    def _flood_cut_off(self) -> None:
        """High water: an empty patch of land the connectivity pass could not
        join (ringed by water wider than a bridge and the map edge, e.g. a
        corner behind a big lake) becomes part of that water.  Only patches
        bordered by nothing but water and the map edge, without a start,
        oil, ruin or bridge end."""
        n, t = self.n, self.t
        comp_of, sizes = self._label(_PASSABLE_LUT)
        sx, sy = self.m.start_positions[0]
        main = comp_of[self.idx(sx + 1, sy + 1)]
        ends = {self.idx(*e) for b in self.bridges for e in b.ends}
        wet = _WATER_SURFACE_LUT
        bad = set()
        for i in range(n * n):
            ci = comp_of[i]
            if ci < 0 or ci == main or sizes[ci] < _POCKET_MIN or ci in bad:
                continue
            if t[i] == OIL or self.protect[i] or i in ends:
                bad.add(ci)
                continue
            x, y = i % n, i // n
            for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
                if ok and comp_of[j] != ci and not wet[t[j]]:
                    bad.add(ci)
                    break
        for i in range(n * n):
            ci = comp_of[i]
            if ci >= 0 and ci != main and sizes[ci] >= _POCKET_MIN and ci not in bad:
                t[i] = WATER

    def prune_bridges(self) -> None:
        """Drop bridges that only lead onto a small islet (fewer than
        ``_POCKET_MIN`` tiles, nothing on it, no other way on or off), and
        any deck that is no longer valid (defensive)."""
        n, t = self.n, self.t
        targets = set()
        for (sx, sy) in self.m.start_positions:
            targets.add(self.idx(sx + 1, sy + 1))
        for f in self.m.oil_fields:
            targets.update(self.idx(x, y) for x, y in f.tiles)
        while self.bridges:
            comp_of, sizes = self._label(_PASSABLE_NB_LUT)
            touching: Dict[int, int] = {}
            for b in self.bridges:
                for ci in {comp_of[self.idx(*e)] for e in b.ends}:
                    touching[ci] = touching.get(ci, 0) + 1
            drop = None
            for b in self.bridges:
                valid = (all(t[self.idx(x, y)] == BRIDGE for x, y in b.tiles)
                         and all(_PASSABLE_NB_LUT[t[self.idx(*e)]] for e in b.ends))
                if not valid:
                    drop = b
                    break
                for e in b.ends:
                    ci = comp_of[self.idx(*e)]
                    if (sizes[ci] < _POCKET_MIN and touching[ci] == 1
                            and not any(comp_of[i] == ci for i in targets)):
                        drop = b
                        break
                if drop is not None:
                    break
            if drop is None:
                break
            for x, y in drop.tiles:
                if t[self.idx(x, y)] == BRIDGE:
                    t[self.idx(x, y)] = WATER
            self.bridges.remove(drop)
        for k, b in enumerate(self.bridges):
            b.id = k


def _span(a: int, b: int) -> range:
    return range(a, b + 1) if b >= a else range(a, b - 1, -1)


def _angdiff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2 * math.pi) - math.pi
