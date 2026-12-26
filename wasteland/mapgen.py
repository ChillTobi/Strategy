"""Procedural post-apocalyptic map generation.

The map is a square grid of tiles (``settings.TILE`` world px each).  A map is
fully determined by ``(seed, size, num_players, resources, map_type, water,
generator, variant)``; save games therefore only store those plus the remaining
oil reserves (see :meth:`GameMap.to_dict`).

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
import threading
from collections import deque
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from . import data
from .settings import (HEIGHT_SCALE, MAP_SIZES, MAP_THEMES, MAP_TYPES, MAX_PLAYERS, RESOURCE_EXTRA_FIELDS,
                       RESOURCE_LEVELS, RESOURCE_RESERVE_MULT, TILE, WATER_GEN3, WATER_LEVELS)

# ---------------------------------------------------------------------------
# Tile types
# ---------------------------------------------------------------------------

SAND, DIRT, ROCK, ROAD, RUBBLE, WATER, MOUNTAIN, RUIN, OIL = range(9)
#: deck of an intact bridge over water (generator 2+).  A destroyed bridge's
#: tiles are plain WATER again; the :class:`Bridge` object stays.  Everything
#: that draws or floats on water treats BRIDGE as water (``WATER_SURFACE``).
BRIDGE = 9
#: plateau rim (generator 4+): impassable, unbuildable, drawn as the raised
#: edge and its wall.  ``GameMap.levels`` holds the plateau's level.
CLIFF = 10
#: slope from level L-1 up to level L (generator 4+): passable, unbuildable.
#: ``GameMap.levels`` holds L (the upper level); ``GameMap.ramps`` the
#: direction one climbs (RAMP_N / RAMP_E / RAMP_S / RAMP_W).
RAMP = 11

TILE_NAMES: Dict[int, str] = {
    SAND: "sand", DIRT: "dirt", ROCK: "rock", ROAD: "road", RUBBLE: "rubble",
    WATER: "water", MOUNTAIN: "mountain", RUIN: "ruin", OIL: "oil", BRIDGE: "bridge",
    CLIFF: "cliff", RAMP: "ramp",
}

#: tiles a ground unit can drive / walk on
PASSABLE_TILES = frozenset((SAND, DIRT, ROCK, ROAD, RUBBLE, OIL, BRIDGE, RAMP))
#: tiles a (non oil rig) building may be placed on
BUILDABLE_TILES = frozenset((SAND, DIRT, ROCK, ROAD, RUBBLE))
#: water surface: drawn as water, navigable for (future) boats
WATER_SURFACE = frozenset((WATER, BRIDGE))
#: ground speed multiplier per tile type
SPEED_MULT: Dict[int, float] = {ROAD: 1.15, SAND: 0.9, RUBBLE: 0.75, BRIDGE: 1.1,
                                RAMP: 0.85}
#: ground speed on a railway tile (``GameMap.rail``, generator 4+), whatever
#: the tile below; the holder of a train station gets data.RAIL_HOLDER_MULT more
RAIL_SPEED_MULT = 1.2
#: scenery (``GameMap.scenery``, generator 8+, section 109): an overlay over the tile below,
#: which keeps its kind (SAND / DIRT / ROCK): light obstacles, passable and buildable, that
#: only slow ground units down
SCENERY_NONE, SCENERY_DUNE, SCENERY_FOREST, SCENERY_WRECKS = range(4)
SCENERY_NAMES: Dict[int, str] = {SCENERY_DUNE: "dunes", SCENERY_FOREST: "dead forest",
                                 SCENERY_WRECKS: "wreck field"}
#: the tiles scenery lies on
SCENERY_GROUND = frozenset((SAND, DIRT, ROCK))
#: ground speed factor per scenery kind, on top of the tile's own
SCENERY_SPEED: Tuple[float, ...] = (1.0, 0.8, 0.75, 0.7)

#: plateaus (generator 4+): world z per level; a level-L top is drawn
#: LEVEL_Z * L * HEIGHT_SCALE px higher on screen.  Keep LEVEL_Z * MAX_LEVEL *
#: HEIGHT_SCALE <= one tile (the chunk renderer and picking rely on it).
LEVEL_Z = 20.0
MAX_LEVEL = 2
RAMP_N, RAMP_E, RAMP_S, RAMP_W = 1, 2, 3, 4     # direction one climbs a ramp
#: screen lift (px) per level, and the largest lift on any map
LEVEL_LIFT = LEVEL_Z * HEIGHT_SCALE
MAX_LIFT = LEVEL_LIFT * MAX_LEVEL
assert MAX_LIFT <= TILE

#: current map generator.  New games use it; saves without a "generator" key
#: are generator 1 (the maps before water levels and bridges) and regenerate
#: exactly as they were.  2: water levels and bridges; 3: 2x2 oil fields;
#: 4: plateaus (levels, cliffs, ramps), old-world landmarks, railways and the
#: water layouts, "lakes" (with bridged rivers) and "islands", offshore oil
#: fields (land fields never on an islet) and high / low bridges; 5: fewer
#: landmarks, bridges only where they save a real detour, railways routed
#: from end to end (plant, station, map edge; section 55); 6: water "lakes"
#: keeps all its water joined for ships (high bridges, shallow fords; section 67);
#: 7: "lakes" joins its lakes by real water channels, small ponds dry up
#: (section 68).
#: 8: the fairest of several candidate maps (``GameMap.variant``), home oil fields at the
#: same distance for everybody, more and rich mid-map fields, several routes between the
#: bases, map themes, scenery (dunes, dead forests, wreck fields) (section 109).
GENERATOR_VERSION = 8
#: generator 8 oil (section 109), by map size: distance (tiles) of the expansion field from
#: its start, mid-map fields with two players and per player with more; every mid-map field
#: keeps V8_FIELD_GAP tiles from the others; ways that differ by V8_EVEN percent are even
V8_EXPANSION = {64: (16.0, 21.0), 96: (20.0, 26.0), 128: (21.0, 29.0)}
V8_MID_FIELDS = {64: 3, 96: 5, 128: 7, 160: 10, 196: 14}
V8_PER_PLAYER = {64: 1.5, 96: 1.75, 128: 2.0, 160: 2.0, 196: 2.0}
V8_FIELD_GAP = 9.0
V8_EVEN = 4
#: section 68: "lakes" ponds smaller than this (tiles, not of the lake /
#: river network) dry up; channels are this wide (disc radius, tiles), keep
#: this far from the starts and get this many tries round a land cut
LAKE_POND_MAX = 60
LAKE_CHANNEL_R = 1.3
LAKE_CHANNEL_START_KEEP = 18.0
LAKE_CHANNEL_TRIES = 10
#: section 67: a shallow ford (generator 6 "lakes") is this many tiles wide
#: (its path plus the land tiles either side); fords keep this far (tiles,
#: Euclidean) from every start centre
SHALLOW_START_KEEP = 9.0
#: ... and only if no other way exists, down to this
SHALLOW_START_NEAR = 4.5
#: longest bridge span (water tiles)
BRIDGE_MAX_LEN = 8

_PASSABLE_LUT = bytes(1 if t in PASSABLE_TILES else 0 for t in range(256))
#: passable with every bridge down (generator 2: the home-field guarantee)
_PASSABLE_NB_LUT = bytes(1 if t in PASSABLE_TILES and t != BRIDGE else 0 for t in range(256))
_WATER_SURFACE_LUT = bytes(1 if t in WATER_SURFACE else 0 for t in range(256))
_DRY_LUT = bytes(0 if t == WATER else 1 for t in range(256))
_BUILDABLE_LUT = bytes(1 if t in BUILDABLE_TILES else 0 for t in range(256))
#: no railway track there
_NO_RAIL_LUT = bytes(1 if t in (WATER, BRIDGE, OIL, CLIFF, RAMP) else 0 for t in range(256))
#: land: no water, no bridge deck (generator 4: a land oil field never lies
#: on an islet, see _Generator._land_site_ok)
_LAND_LUT = bytes(0 if t in WATER_SURFACE else 1 for t in range(256))


# ---------------------------------------------------------------------------
# Map objects
# ---------------------------------------------------------------------------

class OilField:
    """A cluster of OIL tiles sharing one oil reserve.

    ``offshore`` (generator 4+): the field's 2x2 lies in open water (its
    tiles stay WATER: impassable for ground units, never built on); it is
    for the naval units that come later, every land system skips it (see
    :meth:`GameMap.offshore_at`, :meth:`GameMap.land_fields`)."""

    def __init__(self, fid: int, cx: int, cy: int, tiles: List[Tuple[int, int]],
                 reserve: float = data.OIL_FIELD_RESERVE, offshore: bool = False):
        self.id = fid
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
        #: rich field (generator 8, section 109): a bigger reserve, pumped faster
        self.rich = False
        #: generator 8: number of the symmetric group the field was placed in (-1 = home
        #: field, or an older generator); derived, never saved
        self.group = -1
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

    def to_dict(self) -> dict:
        """JSON-safe description (``"offshore"`` only when True, so the
        dict of a land field is as before)."""
        d = {"id": self.id, "cx": self.cx, "cy": self.cy,
             "tiles": [[x, y] for x, y in self.tiles], "reserve": self.reserve,
             "capacity": self.capacity, "deep": self.deep}
        if self.offshore:
            d["offshore"] = True
        if self.rich:
            d["rich"] = True
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "OilField":
        f = cls(int(d["id"]), int(d["cx"]), int(d["cy"]),
                [(int(x), int(y)) for x, y in d["tiles"]],
                reserve=float(d.get("reserve", data.OIL_FIELD_RESERVE)),
                offshore=bool(d.get("offshore", False)))
        f.capacity = float(d.get("capacity", f.reserve))
        f.deep = bool(d.get("deep", False))
        f.rich = bool(d.get("rich", False))
        return f

    def __repr__(self) -> str:
        off = ", offshore" if self.offshore else ""
        return (f"OilField(id={self.id}, c=({self.cx},{self.cy}), n={len(self.tiles)}, "
                f"reserve={self.reserve:.0f}{off})")


class Landmark:
    """An old-world compound (generator 4+): military base, train station,
    airport, hospital or nuclear plant.

    ``tx, ty, w, h``: the compound rect (tiles; a passable 1-tile ring lies
    around it).  ``site``: the core footprint ``(tx, ty, w, h)``, which the
    world turns into a garrison site of kind ``kind`` (building role
    ``"garrison_" + kind``, footprint ``data.LANDMARK_FOOTPRINT[kind]``).
    ``blocks``: impassable scenery rects (RUIN tiles, baked into the terrain);
    ``pads``: concrete / runway / platform rects (ROAD tiles); ``spots``:
    named points ``{"uranium", "apron", "helipad", "cache", "platform", "bay"}``
    -> (tx, ty); ``orient``: quarter turns of the layout; ``radius``: nuclear
    plant radiation radius in tiles from the site centre (else 0);
    ``uranium``: initial loads (nuclear: data.URANIUM_PER_SITE, else 0);
    ``group``: symmetry group (copies share it); ``style``: visual seed."""

    def __init__(self, lid: int, kind: str, tx: int, ty: int, w: int, h: int,
                 site: Tuple[int, int, int, int], orient: int = 0,
                 blocks: Optional[List[Tuple[int, int, int, int]]] = None,
                 pads: Optional[List[Tuple[int, int, int, int]]] = None,
                 spots: Optional[Dict[str, Tuple[int, int]]] = None,
                 radius: float = 0.0, uranium: int = 0, group: int = 0, style: int = 0):
        self.id = lid
        self.kind = kind
        self.tx, self.ty, self.w, self.h = tx, ty, w, h
        self.site = tuple(site)
        self.orient = orient
        self.blocks = list(blocks or [])
        self.pads = list(pads or [])
        self.spots = dict(spots or {})
        self.radius = float(radius)
        self.uranium = int(uranium)
        self.group = group
        self.style = style

    def centre(self) -> Tuple[float, float]:
        """Centre of the core site, in tiles (fractional)."""
        sx, sy, sw, sh = self.site
        return sx + sw / 2.0, sy + sh / 2.0

    def centre_px(self) -> Tuple[float, float]:
        cx, cy = self.centre()
        return cx * data.TILE, cy * data.TILE

    def __repr__(self) -> str:
        return f"Landmark(id={self.id}, {self.kind}, rect=({self.tx},{self.ty},{self.w},{self.h}), site={self.site})"


def tile_line(a: Tuple[int, int], b: Tuple[int, int]) -> List[Tuple[int, int]]:
    """The tiles from a to b, each beside the last one (4-connected)."""
    (x, y), (x1, y1) = a, b
    out = [(x, y)]
    dx, dy = abs(x1 - x), abs(y1 - y)
    sx, sy = (1 if x1 > x else -1), (1 if y1 > y else -1)
    i = j = 0
    while i < dx or j < dy:
        if j >= dy or (i < dx and (2 * i + 1) * dy <= (2 * j + 1) * dx):
            x += sx
            i += 1
        else:
            y += sy
            j += 1
        out.append((x, y))
    return out


def snap45(a: Tuple[int, int], b: Tuple[int, int], size: int = 0) -> Tuple[int, int]:
    """The end of a line from ``a`` towards ``b`` in the nearest of the 8 directions (along an
    axis or at 45 degrees); ``size``: it stays on a map of that size."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    p, q = abs(dx), abs(dy)
    sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
    if 5 * p < 2 * q:                       # (tan 22.5 is about 2 / 5)
        sx, k = 0, q
    elif 5 * q < 2 * p:
        sy, k = 0, p
    else:
        k = (p + q + 1) // 2
    while size and k and not (0 <= a[0] + sx * k < size and 0 <= a[1] + sy * k < size):
        k -= 1
    return a[0] + sx * k, a[1] + sy * k


def shore_skew(wet, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    """How the shore runs at the two ends of a bridge at 45 degrees from bank tile ``a`` to
    ``b``: 0 = square to the bridge, else the way along the deck per way across it (to the
    right of a-b), 1 or -1.  ``wet(x, y)``: is that tile water?"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    out = []
    for (x, y), s in ((a, 1), (b, -1)):
        ix, iy = (s if dx > 0 else -s), (s if dy > 0 else -s)
        u, v = wet(x + ix, y), wet(x, y + iy)
        turn = 1 if (dx > 0) == (dy > 0) else -1
        out.append(0 if u == v else turn if u else -turn)
    return out[0], out[1]


def street_lines(m) -> Tuple[List[tuple], Set[Tuple[int, int]]]:
    """The straight roads of a map as they are drawn: ``([(x0, y0, x1, y1, width, fades at the
    start, fades at the end, on tiles)], {(bridge id, end)})`` in tiles (floats).  A road that
    comes near a bridge goes on to its deck (those ends are in the set), an angled bridge without
    one gets a short road of its own; a road that leads nowhere ends in the sand."""
    roads = []
    for x0, y0, x1, y1, w in m.streets:
        e = 0.5 if w % 2 else 1.0
        roads.append((x0 + e, y0 + e, x1 + e, y1 + e, float(w)))
    more, joined = [], set()

    def near(ln, x: float, y: float) -> Tuple[float, float, float]:
        ax, ay, bx, by = ln[:4]
        dx, dy = bx - ax, by - ay
        f = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / ((dx * dx + dy * dy) or 1.0)))
        cx, cy = ax + dx * f, ay + dy * f
        return math.hypot(x - cx, y - cy), cx, cy
    for b in m.bridges:
        if not (roads or b.line):
            continue
        p0, p1 = b.axis()
        ln = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) or 1.0
        ux, uy = (p1[0] - p0[0]) / ln, (p1[1] - p0[1]) / ln
        for k, ((x, y), s) in enumerate(((p0, -1), (p1, 1))):
            vx, vy = ux * s, uy * s
            sx, sy = x - vx * 0.7, y - vy * 0.7         # (under the deck)
            qx, qy = x + vx * 1.0, y + vy * 1.0
            d, cx, cy, i = min((near(r, qx, qy) + (i,) for i, r in enumerate(roads)), default=(9.0, 0.0, 0.0, 0))
            if d < 2.6 and (cx - x) * vx + (cy - y) * vy > -0.4:
                r = roads[i]
                w = min(r[4], float(b.width))
                more.append((sx, sy, qx, qy, w))
                ln = math.hypot(r[2] - r[0], r[3] - r[1])
                for j, f in ((0, 1), (2, -1)):      # (it swings over from its end, not in a corner)
                    if ln > 1 and math.hypot(cx - r[j], cy - r[j + 1]) < 0.3:
                        t = min(3.0, ln * 0.6) * f / ln
                        cx, cy = r[j] + (r[2] - r[0]) * t, r[j + 1] + (r[3] - r[1]) * t
                        roads[i] = (cx, cy, *r[2:]) if f > 0 else (*r[:2], cx, cy, r[4])
                        break
                more.append((qx, qy, cx, cy, w))
                joined.add((b.id, k))
            elif b.line:
                n = 0.0
                level = m.level_at(int(qx), int(qy))
                while n < 5.5 and m.tile(int(x + vx * (n + 1)), int(y + vy * (n + 1))) in (
                        SAND, DIRT, ROCK, ROAD, RUBBLE) and \
                        m.level_at(int(x + vx * (n + 1)), int(y + vy * (n + 1))) == level:
                    n += 0.5
                more.append((sx, sy, x + vx * max(0.6, n), y + vy * max(0.6, n), 2.0))
    out = roads + more
    lines = []
    for i, r in enumerate(out):
        fades = []
        for x, y, ox, oy in ((r[0], r[1], r[2], r[3]), (r[2], r[3], r[0], r[1])):
            ln = math.hypot(x - ox, y - oy) or 1.0
            d = r[4] / 2.0 + 0.6
            tx, ty = int(x + (x - ox) / ln * d), int(y + (y - oy) / ln * d)
            free = 1.5 < x < m.width - 1.5 and 1.5 < y < m.height - 1.5
            free = free and not any(j != i and near(o, x, y)[0] < o[4] / 2.0 + 0.4 for j, o in enumerate(out))
            free = free and not (m.tile(tx, ty) == ROAD and ty * m.width + tx not in m.street_under)
            if i >= len(roads) and (x, y) == (r[0], r[1]):
                free = False                            # (at the deck)
            fades.append(free)
        lines.append((*r, *fades, i < len(roads)))
    return lines, joined


def street_tiles(st: Tuple[int, int, int, int, int]) -> List[Tuple[int, int]]:
    """The tiles of a street (x0, y0, x1, y1, width in tiles; section 128).  One of an even
    width runs along the corners of its tiles: 2 wide it covers rows y and y + 1."""
    ax, ay, bx, by, wide = st
    dx, dy = bx - ax, by - ay
    ln2, r, e = dx * dx + dy * dy, wide // 2 + 1, 1 - wide % 2
    out = set(tile_line((ax, ay), (bx, by)))
    for y in range(min(ay, by) - r, max(ay, by) + r + 1):
        for x in range(min(ax, bx) - r, max(ax, bx) + r + 1):
            px, py = 2 * (x - ax) - e, 2 * (y - ay) - e         # (in half tiles)
            u = px * dx + py * dy
            if u < 0:
                on = px * px + py * py < wide * wide
            elif u > 2 * ln2:
                on = (px - 2 * dx) ** 2 + (py - 2 * dy) ** 2 < wide * wide
            else:
                on = (px * dy - py * dx) ** 2 < wide * wide * ln2
            if on:
                out.add((x, y))
    return sorted(out)


def slant_tiles(a: Tuple[int, int], b: Tuple[int, int]) -> List[Tuple[int, int, int]]:
    """The tiles under the 2 lanes of an angled bridge from bank tile ``a`` to bank tile ``b``
    (section 128) as (x, y, place): 1 = a bank tile it rests on, else 0 (integers only:
    the same on every machine)."""
    (ax, ay), (bx, by) = a, b
    dx, dy = bx - ax, by - ay
    ln2 = dx * dx + dy * dy
    out = []
    for y in range(min(ay, by) - 1, max(ay, by) + 2):
        for x in range(min(ax, bx) - 1, max(ax, bx) + 2):
            u = (x - ax) * dx + (y - ay) * dy
            v = (x - ax) * dy - (y - ay) * dx
            if 0 <= u <= ln2 and 100 * v * v < 81 * ln2:
                k = min(u, ln2 - u)
                out.append((x, y, int(k == 0)))
    return out


class Bridge:
    """A straight bridge over water (generator 2+), axis-aligned unless ``line`` is set.

    ``tiles`` are the deck tiles (water underneath), sorted; ``horizontal``
    is True when the span runs along x; ``width`` is 1 or 2 tiles across;
    ``ends`` are the two land tiles the span rests on (centre line);
    ``kind`` is "river", "highway" or "link".  Live state (hp, rebuild) is
    kept by the world; the map only knows whether the deck stands
    (:meth:`GameMap.set_bridge_intact`).

    ``high``: ships pass underneath (True) or the standing deck blocks them
    (False), see :meth:`GameMap.ship_blocked`.  Derived, never saved:
    :func:`bridge_default_high` (kind and span) unless the generator sets it
    (:meth:`_Generator._bridge_heights`: a symmetry group shares one height;
    generator 4 varies the middle spans from its own stream).  ``group``:
    the symmetry group of a planned river crossing (-1: none).

    ``line`` (section 128, maps made by hand): the two bank tiles an angled bridge (45 degrees) joins,
    the left one first; ``tiles`` are then the water tiles under its 2 lanes and ``skew``
    how the shore runs at its ends (:func:`shore_skew`)."""

    def __init__(self, bid: int, tiles: List[Tuple[int, int]], horizontal: bool,
                 width: int, ends: Tuple[Tuple[int, int], Tuple[int, int]],
                 kind: str = "river", high: Optional[bool] = None, group: int = -1,
                 line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
                 skew: Tuple[int, int] = (0, 0)):
        self.id = bid
        self.skew = skew
        self.tiles = sorted(tiles)
        self.line = line
        self.horizontal = horizontal
        self.width = width
        self.ends = ends
        self.kind = kind
        self.group = group
        self.high = bridge_default_high(kind, self.span) if high is None else bool(high)

    @property
    def span(self) -> int:
        """Water tiles along the span."""
        if self.line:
            (ax, ay), (bx, by) = self.line
            return max(1, int(math.hypot(bx - ax, by - ay) + 0.5) - 1)
        return len(self.tiles) // max(1, self.width)

    @property
    def angle(self) -> Optional[float]:
        """Direction of an angled bridge (degrees, clockwise from east); None: axis-aligned."""
        if not self.line:
            return None
        (ax, ay), (bx, by) = self.line
        return round(math.degrees(math.atan2(by - ay, bx - ax)), 1)

    @property
    def slant(self) -> Optional[Tuple[float, int, int]]:
        """What the sprites need of an angled bridge: its angle and the skew of its ends."""
        return (self.angle, *self.skew) if self.line else None

    def axis(self, over: float = 0.0) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """The two ends of the centre line (tiles), ``over`` tiles past the water."""
        if self.line:
            (ax, ay), (bx, by) = self.line
            k = (0.7 - over) / math.hypot(bx - ax, by - ay)
            dx, dy = (bx - ax) * k, (by - ay) * k
            return (ax + 0.5 + dx, ay + 0.5 + dy), (bx + 0.5 - dx, by + 0.5 - dy)
        tx, ty, w, h = self.rect_tiles()
        if self.horizontal:
            return (tx - over, ty + h / 2.0), (tx + w + over, ty + h / 2.0)
        return (tx + w / 2.0, ty - over), (tx + w / 2.0, ty + h + over)

    def rect_tiles(self) -> Tuple[int, int, int, int]:
        """(tx, ty, w, h) bounding box of the deck tiles."""
        xs = [x for x, _ in self.tiles]
        ys = [y for _, y in self.tiles]
        return min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1

    def centre_px(self) -> Tuple[float, float]:
        if self.line:
            (ax, ay), (bx, by) = self.line
            return (ax + bx + 1) / 2.0 * data.TILE, (ay + by + 1) / 2.0 * data.TILE
        tx, ty, w, h = self.rect_tiles()
        return (tx + w / 2.0) * data.TILE, (ty + h / 2.0) * data.TILE

    def to_dict(self) -> dict:
        """JSON-safe description (bridges are regenerated from the seed;
        this is for tools and tests)."""
        return {"id": self.id, "tiles": [[x, y] for x, y in self.tiles],
                "horizontal": self.horizontal, "width": self.width,
                "ends": [list(self.ends[0]), list(self.ends[1])], "kind": self.kind,
                "high": self.high, "group": self.group,
                **({"line": [list(p) for p in self.line], "skew": list(self.skew)} if self.line else {})}

    @classmethod
    def from_dict(cls, d: dict) -> "Bridge":
        """Inverse of :meth:`to_dict`; a missing ``high`` is derived from the
        kind and the span (:func:`bridge_default_high`)."""
        e0, e1 = d["ends"]
        h = d.get("high")
        return cls(int(d["id"]), [(int(x), int(y)) for x, y in d["tiles"]],
                   bool(d["horizontal"]), int(d["width"]),
                   ((int(e0[0]), int(e0[1])), (int(e1[0]), int(e1[1]))),
                   d.get("kind", "river"), None if h is None else bool(h),
                   int(d.get("group", -1)),
                   tuple((int(x), int(y)) for x, y in d["line"]) if d.get("line") else None,
                   tuple(int(v) for v in d.get("skew", (0, 0))))

    def __repr__(self) -> str:
        hl = "high" if self.high else "low"
        return f"Bridge(id={self.id}, {self.kind}, {hl}, n={len(self.tiles)}, ends={self.ends})"


#: river spans of at least this many water tiles make a high bridge
HIGH_BRIDGE_SPAN = 4


def bridge_default_high(kind: str, span: int) -> bool:
    """The height of a bridge from its kind and span alone (every generator;
    never random): highway bridges and river spans of ``HIGH_BRIDGE_SPAN`` or
    more are high (ships pass under), link bridges and short spans low."""
    if kind == "highway":
        return True
    if kind == "link":
        return False
    return span >= HIGH_BRIDGE_SPAN


class Island:
    """One island of an "islands" map (generator 4, derived, never saved).

    ``id`` is its index in ``GameMap.islands`` (and its value in
    ``GameMap.island_of``); ``area`` its tiles (any terrain but open water);
    ``centre`` the mean tile position (tile units, floats); ``starts`` the
    players (start indices) on it; ``neutral`` True if nobody starts there;
    ``fields`` the ids of its oil fields."""

    def __init__(self, iid: int, area: int, centre: Tuple[float, float],
                 starts: List[int], fields: List[int]):
        self.id = iid
        self.area = area
        self.centre = centre
        self.starts = starts
        self.fields = fields
        self.neutral = not starts

    def __repr__(self) -> str:
        return (f"Island(id={self.id}, area={self.area}, starts={self.starts}, "
                f"fields={len(self.fields)})")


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
#: the 8 headings of a railway track search, in turning order
_DIRS8 = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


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
        #: who sits where when starts stay empty (section 115, see :meth:`seat`)
        self.seats: List[int] = []
        self._field_of = [-1] * (width * height)        # land fields only
        #: offshore field id per tile (generator 4+; -1 = none), see offshore_at
        self._offshore_of = [-1] * (width * height)
        self.water = "normal"           # settings.WATER_LEVELS (generator 2+)
        #: generator 8+: which candidate map the fairness check kept (saved, so a loaded
        #: game builds exactly this one and never compares again)
        self.variant = 0
        #: scenery overlay per tile (SCENERY_*), see :data:`SCENERY_SPEED`
        self.scenery = bytearray(width * height)
        #: "riverbed" theme: 1 = floor of the dry bed (dead trees stand along it)
        self.dry_bed: Optional[bytearray] = None
        self.generator = 1              # see GENERATOR_VERSION
        self.bridges: List[Bridge] = []
        self._bridge_of = [-1] * (width * height)
        #: plateaus (generator 4+): level per tile (0..MAX_LEVEL; CLIFF: the
        #: plateau it rims; RAMP: the upper level), climb direction per ramp
        #: tile (0 = no ramp); ``has_levels`` False = flat map (fast paths)
        self.levels = bytearray(width * height)
        self.ramps = bytearray(width * height)
        self.has_levels = False
        #: old-world landmarks and railways (generator 4+)
        self.landmarks: List[Landmark] = []
        self.rail = bytearray(width * height)          # 1 = railway track
        self.rails: List[List[Tuple[int, int]]] = []   # track runs (drawing)
        #: straight roads of maps made by hand (section 128): (x0, y0, x1, y1, width) in tiles,
        #: and the ground below their ROAD tiles by index (both only for drawing)
        self.streets: List[Tuple[int, int, int, int, int]] = []
        self.street_under: Dict[int, int] = {}
        self._landmark_of = [-1] * (width * height)    # compound rect -> id
        #: water layouts (generator 2+, derived from the seed, never saved):
        #: the layout id (``WATER_LAYOUTS``; "" for water "normal" and on
        #: generator 1), deep water (1 = open sea / great lake water: never
        #: bridged, forded or dried; on "high" the river network's water
        #: between its bridges; generator 4 only)
        self.water_layout = ""
        self.deep = bytearray(width * height)
        #: section 67 (generator 6 "lakes", derived, never saved): 1 = a
        #: shallow ford - land for ground units and water for ships, so every
        #: water body of the map is one for ships
        self.shallow = bytearray(width * height)
        #: "islands" only: island id per tile (-1 = water) and the islands
        self.island_of: Optional[List[int]] = None
        self.islands: List[Island] = []
        #: a hand-made map (section 120): its source, a custommap dict (saved whole)
        self.custom: Optional[dict] = None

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
        """True for SAND/DIRT/ROCK/ROAD/RUBBLE (OIL needs the oil-rig rule);
        never on a shallow ford (a waterway, section 67)."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            i = ty * self.width + tx
            return _BUILDABLE_LUT[self.tiles[i]] == 1 and not self.shallow[i]
        return False

    def is_shallow(self, tx: int, ty: int) -> bool:
        """A shallow ford (section 67): ground units and ships both pass."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return self.shallow[ty * self.width + tx] == 1
        return False

    def speed_mult(self, tx: int, ty: int) -> float:
        if 0 <= tx < self.width and 0 <= ty < self.height and self.rail[ty * self.width + tx]:
            return RAIL_SPEED_MULT
        t = self.tile(tx, ty)
        v = SPEED_MULT.get(t, 1.0)
        if t in SCENERY_GROUND and 0 <= tx < self.width and 0 <= ty < self.height:
            s = self.scenery[ty * self.width + tx]
            if s:
                v *= SCENERY_SPEED[s]
        return v

    def level_at(self, tx: int, ty: int) -> int:
        """Plateau level of a tile (0 outside the map / on flat maps); a RAMP
        tile gives its upper level, see :meth:`combat_level`."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return self.levels[ty * self.width + tx]
        return 0

    def combat_level(self, tx: int, ty: int) -> int:
        """Level used for the high-ground range bonus: a ramp counts as its
        lower level."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            i = ty * self.width + tx
            lv = self.levels[i]
            return lv - 1 if (lv and self.ramps[i]) else lv
        return 0

    def combat_levels(self) -> Optional[bytearray]:
        """Per-tile :meth:`combat_level` (None on flat maps)."""
        if not self.has_levels:
            return None
        out = bytearray(self.levels)
        for i, r in enumerate(self.ramps):
            if r and out[i]:
                out[i] -= 1
        return out

    # -- plateau heights and screen projection (generator 4+) ---------------
    def ground_z(self, x: float, y: float) -> float:
        """Terrain z (world px) of the ground point (x, y) (world px): level *
        LEVEL_Z on a plateau top or cliff rim, linear along a ramp (its foot
        edge at the lower level, its top edge at the upper one), 0 elsewhere."""
        if not self.has_levels:
            return 0.0
        tx, ty = int(x // TILE), int(y // TILE)
        if not (0 <= tx < self.width and 0 <= ty < self.height):
            return 0.0
        i = ty * self.width + tx
        lv = self.levels[i]
        if not lv:
            return 0.0
        r = self.ramps[i]
        if not r:
            return LEVEL_Z * lv
        if r == RAMP_N:
            f = 1.0 - (y / TILE - ty)
        elif r == RAMP_S:
            f = y / TILE - ty
        elif r == RAMP_E:
            f = x / TILE - tx
        else:
            f = 1.0 - (x / TILE - tx)
        return LEVEL_Z * (lv - 1 + min(1.0, max(0.0, f)))

    def lift_px(self, x: float, y: float) -> int:
        """Screen lift (px) of the ground point (x, y): round(ground_z *
        HEIGHT_SCALE); 0 on flat maps."""
        if not self.has_levels:
            return 0
        return int(round(self.ground_z(x, y) * HEIGHT_SCALE))

    def project(self, x: float, y: float) -> Tuple[float, float]:
        """Ground point (world px) -> view point (the flat screen-plus-camera
        space ``Camera.screen_to_world`` returns): raised by its ground z."""
        if not self.has_levels:
            return x, y
        return x, y - self.ground_z(x, y) * HEIGHT_SCALE

    def unproject(self, vx: float, vy: float) -> Tuple[float, float]:
        """View point -> the front-most (largest y, drawn last) ground point
        that :meth:`project` maps onto it.  A point on a cliff face (no ground
        projects there) gives the foot of that face; outside the map the
        view point itself."""
        if not self.has_levels:
            return vx, vy
        T = TILE
        tx = int(vx // T)
        if not 0 <= tx < self.width:
            return vx, vy
        w, h = self.width, self.height
        K = LEVEL_LIFT
        levels, ramps = self.levels, self.ramps
        row_hi = int((vy + MAX_LIFT) // T)
        row_lo = int(vy // T)
        fx = vx / T - tx
        for row in range(row_hi, row_lo - 1, -1):
            y0 = row * T
            if 0 <= row < h:
                i = row * w + tx
                lv = levels[i]
                r = ramps[i] if lv else 0
            else:
                lv = r = 0
            if not r:
                y = vy + lv * K
            elif r == RAMP_S:
                y = (vy + K * (lv - 1) - K * y0 / T) / (1.0 - K / T)
            elif r == RAMP_N:
                y = (vy + K * lv + K * y0 / T) / (1.0 + K / T)
            else:
                f = fx if r == RAMP_E else 1.0 - fx
                y = vy + K * (lv - 1 + f)
            if y0 <= y < y0 + T:
                return vx, y
        # a cliff face: the foot (the boundary below it where the lift drops)
        for row in range(row_hi + 1, row_lo, -1):
            yb = row * T
            a = self.ground_z(vx, yb - 1e-6) * HEIGHT_SCALE
            b = self.ground_z(vx, yb) * HEIGHT_SCALE
            if yb - a <= vy < yb - b:
                return vx, float(yb)
        return vx, vy

    def landmark_at(self, tx: int, ty: int) -> Optional[Landmark]:
        """The landmark whose compound rect covers tile (tx, ty)."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            lid = self._landmark_of[ty * self.width + tx]
            if lid >= 0:
                return self.landmarks[lid]
        return None

    def field_at(self, tx: int, ty: int) -> Optional[OilField]:
        """The oil field owning the OIL tile at (tx, ty), else None."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            fid = self._field_of[ty * self.width + tx]
            if fid >= 0:
                return self.oil_fields[fid]
        return None

    def offshore_at(self, tx: int, ty: int) -> Optional[OilField]:
        """The offshore oil field (generator 4+) whose 2x2 covers the WATER
        tile (tx, ty), else None.  (:meth:`field_at` only knows land fields.)"""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            fid = self._offshore_of[ty * self.width + tx]
            if fid >= 0:
                return self.oil_fields[fid]
        return None

    def land_fields(self) -> List[OilField]:
        """The oil fields on land (every field but the offshore ones)."""
        return [f for f in self.oil_fields if not f.offshore]

    @property
    def sea_fields(self) -> List[OilField]:
        """The offshore oil fields (the naval content's sea oil rigs stand on them)."""
        return [f for f in self.oil_fields if f.offshore]

    @property
    def all_fields(self) -> List[OilField]:
        """Every oil field, land and offshore (ids are indexes into this list)."""
        return self.oil_fields

    def field_by_id(self, fid: int) -> Optional[OilField]:
        """The field (land or offshore) with id ``fid``, else None."""
        if 0 <= fid < len(self.oil_fields):
            return self.oil_fields[fid]
        return None

    def ship_blocked(self, tx: int, ty: int) -> bool:
        """Navigation query for (later) naval units: True where a ship
        cannot be - land, off the map, and the standing deck of a LOW
        bridge; False on open water (also under a destroyed bridge, whose
        tiles are WATER again) and under a standing HIGH bridge."""
        if not (0 <= tx < self.width and 0 <= ty < self.height):
            return True
        i = ty * self.width + tx
        tt = self.tiles[i]
        if tt == WATER or self.shallow[i]:
            return False
        if tt == BRIDGE:
            bid = self._bridge_of[i]
            return bid < 0 or not self.bridges[bid].high
        return True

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

    def index_fields(self) -> None:
        """Rebuild ``_field_of`` (land fields) and ``_offshore_of`` from
        ``oil_fields`` (ids = list positions)."""
        n = self.width * self.height
        self._field_of = [-1] * n
        self._offshore_of = [-1] * n
        for f in self.oil_fields:
            idx = self._offshore_of if f.offshore else self._field_of
            for x, y in f.tiles:
                idx[y * self.width + x] = f.id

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

    def island_at(self, tx: int, ty: int) -> int:
        """Id of the island tile (tx, ty) belongs to; -1 for water, off the
        map, or on a map without islands."""
        if self.island_of is None or not (0 <= tx < self.width and 0 <= ty < self.height):
            return -1
        return self.island_of[ty * self.width + tx]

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
        if self.custom is not None:
            from .custommap import SAVE_MARK
            d["custom"], d["generator"] = self.custom, SAVE_MARK
        elif self.generator != 1:
            d["generator"] = self.generator
            d["water"] = self.water
        if self.custom is None and self.generator >= 8:
            d["variant"] = self.variant
        if self.seats:
            d["seats"] = list(self.seats)
        return d

    def seat(self, seats: Sequence[int]) -> None:
        """Give player i the start ``seats[i]`` (section 115: a map may have more
        starts than players).  Afterwards ``start_positions[pid]`` is the player's
        start and the empty ones follow behind; the land stays the same."""
        seats = [int(s) for s in seats]
        n = len(self.start_positions)
        if len(set(seats)) != len(seats) or not all(0 <= s < n for s in seats):
            raise ValueError(f"bad seats {seats} for {n} starts")
        order = self._seat_order(self.seats, n)
        starts = [self.start_positions[order.index(i)] for i in range(n)]     # as generated
        self.start_positions = [starts[i] for i in self._seat_order(seats, n)]
        self.seats = [] if seats == list(range(len(seats))) else seats

    @staticmethod
    def _seat_order(seats: Sequence[int], n: int) -> List[int]:
        return list(seats) + [i for i in range(n) if i not in seats]

    @classmethod
    def from_dict(cls, d: dict) -> "GameMap":
        if d.get("custom") is not None:
            from .custommap import MapSource, checked
            m = MapSource.from_dict(checked(d["custom"])).build(d.get("resources", "mid"))
        else:
            m = cls.generate(int(d["seed"]), int(d["size"]), int(d.get("num_players", 2)),
                             resources=d.get("resources", "mid"),
                             map_type=d.get("map_type", "mixed"),
                             water=d.get("water", "normal"),
                             generator=int(d.get("generator", 1)),
                             variant=int(d.get("variant", 0)))
        for f, r in zip(m.oil_fields, d.get("reserves", [])):
            f.reserve = float(r)
        for f, c in zip(m.oil_fields, d.get("capacities", [])):
            f.capacity = float(c)
        if d.get("seats"):
            m.seat(d["seats"])
        return m

    # -- generation --------------------------------------------------------
    @classmethod
    def generate(cls, seed: int, size, num_players: int = 2,
                 resources: str = "mid", map_type: str = "mixed",
                 water: str = "normal", generator: int = 1,
                 variant: Optional[int] = None,
                 cancelled: Optional[Callable[[], bool]] = None) -> "GameMap":
        """Generate the map for ``seed`` and ``size`` (tiles, or a MAP_SIZES key).

        ``num_players`` (1 .. ``settings.MAX_PLAYERS``): one start per player.
        Up to 2 players sit in opposite corners and 4 in the four corners
        (exactly the classic maps); 3, 5 and 6 players get a fair ring of
        starts around the map centre (see ``_Generator.place_starts``).

        ``resources`` ("low" / "mid" / "high", see ``settings.RESOURCE_LEVELS``):
        "mid" is the classic map; the others scale every oil field's reserve and
        change the number of mid-map fields; starts, home fields and the shape of
        the land stay the same (only the ground at and the way to a field differ).

        ``map_type`` (``settings.MAP_TYPES``): "mixed" is the classic map;
        "open" has few mountains and less water, "mountain" large ridges with
        carved passes; the ``MAP_THEMES`` need generator 8.  All types use the
        same random stream, so on generators 1 to 7 one seed gives related layouts
        (generator 8 may keep another variant for every type).  All arguments
        together (without ``cancelled``) fully determine the map.

        ``generator`` (default 1, the classic generator; new games pass
        ``GENERATOR_VERSION``) and ``water`` (``settings.WATER_LEVELS``,
        generator 2+ only; forced to "normal" for generator 1): generator 2
        adds bridges (``GameMap.bridges``; "normal" is otherwise the
        generator 1 map) and with water "high" a connected network of rivers
        and lakes (about 10-15% water; see :meth:`_Generator._run_v2`).
        Generator 3 picks a layout per seed (``GameMap.water_layout``) and
        adds the water levels "lakes" and "islands" (``WATER_GEN3``, played
        as "normal" by older generators).

        Generator 8 (section 109) builds several candidate maps and returns the fairest;
        ``GameMap.variant`` says which one.  ``variant`` (a loaded save passes the stored
        one) builds exactly that candidate without comparing; older generators ignore it.
        ``cancelled`` is asked before every candidate: once it returns True the comparison
        ends with :class:`GenerationCancelled` and nothing is remembered."""
        if isinstance(size, str):
            size = MAP_SIZES[size]
        size = int(size)
        num_players = max(1, min(MAX_PLAYERS, int(num_players)))
        if map_type not in MAP_TYPES:
            map_type = "mixed"
        if resources not in RESOURCE_LEVELS:
            resources = "mid"
        generator = max(1, min(GENERATOR_VERSION, int(generator)))
        if generator < 8 and map_type in MAP_THEMES:
            map_type = "mixed"
        if generator == 1 or water not in WATER_LEVELS:
            water = "normal"
        if generator < 4 and water in WATER_GEN3:
            water = "normal"
        args = (seed, size, num_players, resources, map_type, water, generator)
        if generator < 8:
            return cls._build(*args)
        if variant is None:
            variant = _VARIANTS.get(_variant_key(args))
        if variant is None:
            return cls._fairest(args, cancelled)
        return cls._build(*args, variant=max(0, int(variant)))

    @classmethod
    def _build(cls, seed: int, size: int, num_players: int, resources: str, map_type: str,
               water: str, generator: int, variant: int = 0) -> "GameMap":
        """The one map of these (checked) arguments.  Variant ``k`` is the map of the derived
        seed :func:`variant_seed`; afterwards the map carries the given seed."""
        built = variant_seed(seed, variant)
        m = cls(size, size, built)
        m.num_players = num_players
        m.resources = resources
        m.map_type = map_type
        m.generator = generator
        m.water = water
        _Generator(m, random.Random(built), num_players, resources, map_type,
                   water=water, generator=generator).run()
        mark_deep_fields(m)
        place_barrels(m)
        if generator >= 8:
            place_scenery(m)
        m.seed, m.variant = seed, variant
        return m

    @classmethod
    def _fairest(cls, args: tuple, cancelled: Optional[Callable[[], bool]] = None) -> "GameMap":
        """Section 109: build candidate maps (variant 0, 1, ...) and keep the one with the
        lowest :func:`candidate_score` (the first of equal ones).  They are compared with
        "mid" resources and the chosen one is built again with the wanted ones, so that the
        option never changes the land.  :func:`candidate_count`, :func:`fair_enough` and
        ``FAIR_PATIENCE`` end the search, never the time: every machine must find the same
        map."""
        def build(resources: str, k: int) -> "GameMap":
            if cancelled is not None and cancelled():
                raise GenerationCancelled()
            return cls._build(*args[:3], resources, *args[4:], variant=k)

        size, np_, water = args[1], args[2], args[5]
        best, best_score, enough = None, 0, fair_enough(np_)
        for k in range(candidate_count(size, np_, water)):
            m = build("mid", k)
            v = candidate_score(m)
            if best is None or v < best_score:
                best, best_score = m, v
            if best_score <= enough or (k - best.variant >= FAIR_PATIENCE
                                        and best_score <= 2 * enough):
                break
        if args[3] != "mid":
            best = build(args[3], best.variant)
        _VARIANTS.put(_variant_key(args), best.variant)
        return best


class GenerationCancelled(Exception):
    """``GameMap.generate``: its ``cancelled`` callable ended the comparison."""


#: generator 8 (section 109): how many candidate maps the fairness check compares at most, per
#: size and water level, and with 3 / 4 and 5 / 6 players (on big maps they take longer to
#: build, and with every player more a perfect one is less likely)
FAIR_CANDIDATES = {"normal": {64: 6, 96: 7, 128: 6, 160: 6, 196: 5},
                   "high": {64: 6, 96: 5, 128: 5, 160: 5, 196: 4},
                   "lakes": {64: 4, 96: 4, 128: 3, 160: 2, 196: 1},
                   "islands": {64: 6, 96: 5, 128: 6, 160: 6, 196: 5}}
FAIR_CANDIDATES_MORE = {64: (6, 6), 96: (6, 6), 128: (6, 4), 160: (4, 3), 196: (3, 3)}
#: the score (:func:`candidate_score`) that ends the search at once: two players ...
FAIR_ENOUGH = 20
#: ... and more: their gaps are the widest of more pairs, so the same score is out of reach
FAIR_ENOUGH_MORE = {3: 40, 4: 40, 5: 75, 6: 90}
#: ... as do so many candidates in a row without a better one (unless the best is still poor:
#: over twice that score)
FAIR_PATIENCE = 3
#: a candidate without a rich field (no dry site in the middle) counts as this much less fair
NO_RICH_PENALTY = 40
#: ... one without a single ruin for a garrison
NO_RUIN_PENALTY = 20
#: ... and one with a start or a land field nobody can drive to, or a field in the radiation
CUT_OFF_PENALTY = 10000


def candidate_count(size: int, num_players: int, water: str) -> int:
    """How many candidate maps are compared (at most)."""
    table = FAIR_CANDIDATES.get(water, FAIR_CANDIDATES["normal"])
    near = min(table, key=lambda s: (abs(s - size), s))
    if num_players <= 2:
        return table[near]
    return min(table[near], FAIR_CANDIDATES_MORE[near][num_players > 4])


def fair_enough(num_players: int) -> int:
    """The score that ends the fairness check at once."""
    return FAIR_ENOUGH_MORE.get(num_players, FAIR_ENOUGH)


def candidate_score(m: "GameMap") -> int:
    """How the fairness check ranks a candidate: ``mapfair.score`` and the penalties."""
    from . import mapfair
    v = mapfair.score(m)
    if m.water != "islands":
        if not any(f.rich for f in m.oil_fields):
            v += NO_RICH_PENALTY
        if not garrison_ruins(m.ruins, m.start_positions):
            v += NO_RUIN_PENALTY
        if mapfair.cut_off(m):
            v += CUT_OFF_PENALTY
    if mapfair.in_radiation(m):
        v += CUT_OFF_PENALTY
    return v


def _variant_key(args: tuple) -> tuple:
    """The arguments the chosen variant depends on: all but the resources."""
    return args[:3] + args[4:]


def variant_seed(seed: int, variant: int) -> int:
    """The seed candidate ``variant`` of a map is built with (0: the map's own seed)."""
    if not variant:
        return seed
    return random.Random(f"wasteland-variant:{seed}:{variant}").getrandbits(40)


class _VariantCache:
    """The variant the fairness check chose for the last few argument tuples, so that the
    game started after the preview does not compare again.  The preview works in a background
    thread: every access is locked."""

    def __init__(self, size: int = 64):
        self.size = size
        self._lock = threading.Lock()
        self._chosen: Dict[tuple, int] = {}

    def get(self, key: tuple) -> Optional[int]:
        with self._lock:
            return self._chosen.get(key)

    def put(self, key: tuple, variant: int) -> None:
        with self._lock:
            self._chosen.pop(key, None)
            while len(self._chosen) >= self.size:       # (dicts keep the order: oldest first)
                del self._chosen[next(iter(self._chosen))]
            self._chosen[key] = variant

    def clear(self) -> None:
        with self._lock:
            self._chosen.clear()


_VARIANTS = _VariantCache()


def garrison_ruins(ruins: Sequence[Ruin], starts: Sequence[Tuple[int, int]]) -> List[Ruin]:
    """The ruins infantry may occupy (World._make_sites): 2x2 or bigger, off the starts."""
    return [r for r in ruins if r.w >= 2 and r.h >= 2 and all(
        math.hypot(r.tx + r.w / 2.0 - sx - 1.5, r.ty + r.h / 2.0 - sy - 1.5) >= data.SITE_KEEP_CLEAR
        for sx, sy in starts)]


def place_scenery(m: GameMap) -> None:
    from .mapscenery import place_scenery as place
    place(m)


def apply_theme(g: "_Generator") -> None:
    from .mapthemes import apply_theme as apply
    apply(g)


def carve_routes(g: "_Generator") -> None:
    from .mapthemes import carve_routes as carve
    carve(g)


def place_route_bridges(g: "_Generator") -> None:
    from .mapthemes import place_route_bridges as place
    place(g)


def build_big_city(g: "_Generator", city: Tuple[int, int, int, int]) -> None:
    from .mapthemes import build_big_city as build
    build(g, city)


def place_barrels(m: GameMap) -> None:
    """Scatter loose oil barrels over the map (``GameMap.barrels``).

    Like :func:`mark_deep_fields` this has its own string-seeded random
    stream, so the terrain, cities and oil fields are exactly as before.
    Barrels lie on open ground away from the starts and oil fields, in
    pairs mirrored through the map centre with the same amount (fair).
    With 3, 5 or 6 players (a ring of starts; generator 8: also with 4) they come in groups
    of ``num_players`` rotated about the centre instead (see :func:`_rotations`).
    """
    rng = random.Random(f"wasteland-barrels:{variant_seed(m.seed, m.variant)}:{m.width}")
    n = m.width
    pairs = max(1, int(round(n * n * data.BARREL_PER_TILE / 2.0)))
    starts = [(sx + 1.5, sy + 1.5) for sx, sy in m.start_positions[:m.num_players]]
    field_tiles = {t for f in m.oil_fields for t in f.tiles}
    taken: List[Tuple[int, int]] = []
    out: List[Tuple[int, int, int]] = []

    # generator 4: never inside a landmark compound or a radiation zone
    hot = [(lm.centre(), lm.radius + 1.0) for lm in m.landmarks if lm.radius > 0]
    # "islands": only on the ground of an island's main area
    reach = _island_reach(m) if m.island_of is not None else None

    def free(tx: int, ty: int) -> bool:
        if not (3 <= tx < n - 3 and 3 <= ty < n - 3) or not m.ground_passable(tx, ty):
            return False
        if m.tiles[ty * n + tx] in (OIL, BRIDGE, RAMP) or (tx, ty) in field_tiles:
            return False
        if m.has_levels and m.levels[ty * n + tx]:      # generator 4: level 0 only
            return False
        if reach is not None and not reach[ty * n + tx]:
            return False
        if m._landmark_of[ty * n + tx] >= 0 or any(
                math.hypot(tx + 0.5 - cx, ty + 0.5 - cy) < r for (cx, cy), r in hot):
            return False
        if any(math.hypot(tx - sx, ty - sy) < data.BARREL_KEEP_CLEAR for sx, sy in starts):
            return False
        return all(abs(tx - ax) + abs(ty - ay) > 3 for ax, ay in taken)

    lo, hi = data.BARREL_OIL
    tries = 0
    if not _point_mirrored(m.num_players) or (m.generator >= 8 and m.num_players == 4):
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


def _island_reach(m: GameMap) -> bytearray:
    """On "islands": 1 = ground of an island's main area (4-connected passable
    tiles with a start on them; a neutral island: its largest such area)."""
    n, t = m.width, m.tiles
    nn = n * n
    comp = [-1] * nn
    sizes: List[int] = []
    for s0 in range(nn):
        if comp[s0] >= 0 or not _PASSABLE_LUT[t[s0]]:
            continue
        ci = len(sizes)
        comp[s0] = ci
        st = [s0]
        k = 0
        while st:
            i = st.pop()
            k += 1
            x = i % n
            for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, i >= n), (i + n, i < nn - n)):
                if ok and comp[j] < 0 and _PASSABLE_LUT[t[j]]:
                    comp[j] = ci
                    st.append(j)
        sizes.append(k)
    keep = {comp[(sy + 1) * n + sx + 1] for sx, sy in m.start_positions}
    best: Dict[int, int] = {}
    for i in range(nn):
        j, ci = m.island_of[i], comp[i]
        if j >= 0 and ci >= 0 and m.islands[j].neutral:
            b = best.get(j)
            if b is None or (sizes[ci], -ci) > (sizes[b], -b):
                best[j] = ci
    keep.update(best.values())
    return bytearray(1 if c in keep and c >= 0 else 0 for c in comp)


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
    fields ``data.DEEP_FIELD_SHARE`` (rounded) are.  Generator 8 decides for whole groups:
    the same one of the two home fields for everybody, a mid-map group all or none.
    """
    for f in m.oil_fields:
        f.deep = False
    # offshore fields (generator 4) are neither home fields nor deep
    fields = [f for f in m.oil_fields if not f.offshore]
    if not fields:
        return
    seed = variant_seed(m.seed, m.variant)
    if any(f.group >= 0 for f in fields):
        rng = random.Random(f"wasteland-deep:{seed}:{m.width}")
        first = rng.randrange(2)
        groups: Dict[int, List[OilField]] = {}
        for f in fields:
            if f.group < 0:         # (home fields: ids 2p and 2p + 1)
                f.deep = f.id % 2 == first
            else:
                groups.setdefault(f.group, []).append(f)
        order = sorted(groups)
        rng.shuffle(order)
        left_ = data.DEEP_FIELD_SHARE * sum(len(g) for g in groups.values())
        for j in order:
            if left_ >= len(groups[j]) / 2.0:
                left_ -= len(groups[j])
                for f in groups[j]:
                    f.deep = True
        return
    key = {f.id: random.Random(f"wasteland-deep:{seed}:{m.width}:{f.id}:{f.cx}:{f.cy}")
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
#: random numbers and "mixed" (all 1) is the classic map (generator 8 lowers the
#: mountains of small "mixed" and "mountain" maps, see ``base_terrain``).
MAP_TYPE_TERRAIN: Dict[str, Tuple[float, float, float, float]] = {
    "mixed": (1.0, 1.0, 0.86, 0.74),
    "open": (0.3, 0.7, 0.90, 0.72),
    "mountain": (2.6, 0.9, 0.86, 0.74),
    # themes (generator 8, section 109): the noise below the theme's own shapes
    "canyon": (0.3, 0.5, 0.90, 0.80),
    "crater": (0.6, 0.7, 0.88, 0.80),
    "city": (0.5, 0.7, 0.88, 0.76),
    "riverbed": (0.4, 0.5, 0.92, 0.88),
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

# generator 4: water layouts, "lakes" and "islands" (see _Generator._run_v2)
#: the layouts of each water level (``GameMap.water_layout``), picked per
#: seed from the "wasteland-water3" stream (see :meth:`_Generator.layout_options`)
WATER_LAYOUTS = {"high": ("ring", "radial", "lake", "bands"),
                 "lakes": ("seas", "great", "inland_ring"),
                 "islands": ("split", "quad", "cross", "sectors", "star")}
#: layouts whose map centre is water: no nuclear plant
NO_PLANT_LAYOUTS = frozenset(("lake", "great", "split", "cross", "star"))
#: min distance (tile centre to tile centre) between passable tiles of two
#: islands, and min "diameter" of a great lake: the longest direct reach is
#: 15.2 tiles at level 0 (fortified heavy tank with 150 mm), a unit can stand
#: at its tile's edge (-1.41) and the target radius counts half (-0.22)
ISLAND_GAP = 20
#: half-width of a channel / radius of a lake disc (stamped every SEA_STEP
#: tiles: every land tile is >= 10.27 from the curve, islands >= 20.5 apart)
SEA_HALF = ISLAND_GAP / 2.0 + 0.3
SEA_STEP = 1.5
#: plateaus keep this far (tiles) from deep water (no level-2 bonus across)
PLATEAU_SEA_KEEP = 4
#: a neutral island / an enclosed land area smaller than this (tiles) drowns
ISLAND_MIN_AREA = 150
#: start centre -> great-lake water at least (home fields and their shore)
SEA_START_CLEAR = HOME_DRY + 3.0
# generator 4: offshore oil fields (see _Generator.place_offshore)
#: open water (tiles, Chebyshev) all round an offshore field's 2x2
OFFSHORE_SHORE = 3
#: offshore fields per map size (whole symmetry groups, at least one group)
OFFSHORE_FIELDS = {64: 2, 96: 2, 128: 4, 160: 4, 196: 6}
#: offshore field centres keep this far (tiles) apart and from land fields
OFFSHORE_KEEP = 10.0
#: random spots tried per map
OFFSHORE_TRIES = 300
#: a field in a dug basin (high water) keeps only this far (tiles) from the
#: land fields (its 8x8 of open water already keeps them off its shore)
OFFSHORE_BASIN_LAND_KEEP = 7.0
#: high water: radius (tiles) of the open basin dug on every river course
#: so that an offshore field fits there by design: centred on a tile corner,
#: it holds the 8x8 box of pure water (the 2x2 and OFFSHORE_SHORE round it;
#: tile centres up to 3.5 * sqrt(2) = 4.95 from the corner); see
#: _Generator._offshore_basins
OFFSHORE_BASIN_R = OFFSHORE_SHORE + 2.5
#: a basin's centre keeps its radius plus this (tiles) from a planned river
#: crossing (the span runs across the river, the basin along it)
OFFSHORE_BASIN_BRIDGE_KEEP = 2.0
# generator 4: rivers on "lakes" (see _Generator.add_lake_rivers)
#: where (share of the shortest river copy) dry gaps are tried in turn, and
#: their half length along the river (tiles, plus the river's half width)
LAKE_GAP_FRACS = (0.5, 0.3, 0.7, 0.15, 0.85)
LAKE_GAP_LEN = 0.5
#: "seas": meander of the river in front of a start (share of High water's;
#: a straighter river runs closer to the start, so further from the hub
#: and across more land between the seas)
LAKE_BAND_AMP = 0.3
#: a planned crossing keeps this many tiles (Chebyshev) from deep water;
#: river reaches shorter than LAKE_BRIDGE_MIN tiles get none, from
#: LAKE_BRIDGE_TWO tiles two
LAKE_BRIDGE_DEEP_KEEP = 2
LAKE_BRIDGE_MIN = 3.0
LAKE_BRIDGE_TWO = 24.0
#: generator 4 land oil fields: the least size (tiles) of the land area a
#: field's 2x2 lies on, and the least land tiles in the ring of 12 round it
#: (a placement that would end on an islet is dropped or moved)
OIL_ISLET_AREA = 100
OIL_RING_LAND = 2

# generator 4: plateaus (see _Generator.place_plateaus)
#: share of the map the plateaus aim for, per map type
PLATEAU_SHARE = {"open": 0.07, "mixed": 0.06, "mountain": 0.05,
                 "canyon": 0.02, "crater": 0.035, "city": 0.035, "riverbed": 0.03}
#: every plateau tile keeps this far (tiles) from every start centre
PLATEAU_START_KEEP = 17.0
#: ... and from the map centre (room for the nuclear plant, radius ~9)
PLATEAU_CENTRE_KEEP = 10.5
#: plateau groups tried per map (per pass)
PLATEAU_TRIES = 120
#: below this share of the target a second pass of small plateaus runs
#: (high water)
PLATEAU_SPARSE = 0.25
#: ... with this many times the tries
PLATEAU_SPARSE_TRIES = 4
#: tiles in front of a ramp (foot included) kept open: protected, no oil
PLATEAU_APRON = 3

# generator 4: old-world landmarks and railways (see _Generator.place_landmarks)
#: landmark compounds (bar the nuclear plant) keep this far from a start
#: centre, plus half their longer side
LANDMARK_KEEP = 12.0
#: landmark copies per map (stations and symmetric groups; not the plant)
LANDMARK_BUDGET = {64: 6, 96: 10, 128: 14, 160: 18, 196: 24}
#: symmetric groups tried in turn until the budget is used
LANDMARK_ORDER = ("military", "hospital", "airport", "military", "hospital", "airport",
                  "military", "hospital")
#: the airport needs a large map
AIRPORT_MIN_SIZE = 128
# generator 5 (section 55): fewer landmarks
#: symmetric groups (bar stations and the plant) per map size, one per kind
#: at most, in ``LANDMARK_ORDER_V5``
LANDMARK_GROUPS_V5 = {64: 0, 96: 1, 128: 2, 160: 3, 196: 3}
#: compounds per map (stations included, the plant not); the first group of
#: a medium or bigger map is always tried
LANDMARK_BUDGET_V5 = {64: 3, 96: 6, 128: 8, 160: 10, 196: 12}
LANDMARK_ORDER_V5 = ("military", "hospital", "airport")
AIRPORT_MIN_SIZE_V5 = 160
# generator 5: bridges only where they make sense (_Generator.drop_pointless_bridges)
#: a bridge's water body (4-connected water and decks) has at least this many tiles
BRIDGE_MIN_WATER = 40
#: without the bridge, the ground path between its ends is at least
#: ``BRIDGE_DETOUR_MULT * span + BRIDGE_DETOUR_SLACK`` tiles (or there is none)
BRIDGE_DETOUR_MULT = 3
BRIDGE_DETOUR_SLACK = 10
# generator 5: routed railways (_Generator.place_rails_v5)
#: step costs of the track search: a diagonal step (two tiles, a staircase),
#: a 45 degree turn, a mountain cutting and a ruin on the line
RAIL_DIAG_COST = 1.45
RAIL_TURN_COST = 3.0
#: a 90 degree turn (a tight spot only; the renderer rounds it off)
RAIL_SHARP_COST = 14.0
RAIL_MOUNTAIN_COST = 2.0
RAIL_RUIN_COST = 1.0
#: search states popped per track leg before it gives up
RAIL_SEARCH_MAX = 250000
#: orientations (quarter turns) a kind's layout may take: a core model always
#: faces south, so only layouts that keep the core's footprint and leave no
#: scenery right in front of (south of) the core qualify
_LM_ORIENTS: Dict[str, Tuple[int, ...]] = {
    "military": (0,), "hospital": (0,), "airport": (0, 2), "nuclear": (0,),
    "station": (0, 1, 2, 3)}
#: railway tiles keep this far from every start centre
RAIL_START_KEEP = 14.0
#: shortest railway run laid (tiles)
RAIL_MIN_RUN = 4
#: plateaus (and their foot ring) keep off the box of these half-widths
#: (tiles; along, across the track) round the spot half way out on each
#: railway spoke: a station fits there with either side of the track
STATION_KEEP = (5, 4)
#: 1, 2, 4 players: a station may sit this far (tiles) to either side of
#: its spoke's ray (exact copies keep it fair), tried in turn
STATION_OFFSETS = (0, 3, -3, 6, -6)
#: ring of starts: a station lies within this many tiles of the common point
#: on its spoke's ray (see _Generator.place_stations)
STATION_RING_TOL = 2.5
_LM_GOOD = frozenset((SAND, DIRT, ROCK, ROAD, RUBBLE, RUIN, MOUNTAIN))
_LM_FORCEABLE = _LM_GOOD | {WATER}
_LM_BAD_LUT = bytes(0 if t in _LM_GOOD else 1 for t in range(256))
_LM_MOUNTAIN_MAX = 0.35
#: a station may cut through more mountain (like its railway)
STATION_MOUNTAIN_MAX = 0.6
#: generator 8 (section 109): a compound / a station may clip the edge of a route between the
#: bases with at most this share of its rect and ring (too little to stand across a pass)
_LM_ROUTE_MAX = 0.2
STATION_ROUTE_MAX = 0.3
#: jitter (tiles) a symmetric copy may move to a free spot
_PLATEAU_JITTER = ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (-2, -2), (2, -2), (-2, 2),
                   (3, 0), (-3, 0), (0, 3), (0, -3))
_LM_JITTER = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1),
              (2, 0), (-2, 0), (0, 2), (0, -2))


class _Shape:
    """A plateau outline: ``r(theta) = R * (1 + sum a_k cos(k theta - p_k))``."""

    def __init__(self, rng: random.Random, R: float):
        self.R = R
        self.harm = [(k, rng.uniform(0.0, amp), rng.uniform(0.0, math.tau))
                     for k, amp in ((1, 0.18), (2, 0.22), (3, 0.10), (5, 0.05))]
        s = sum(h[1] for h in self.harm)
        self.rin = R * (1.0 - s)
        self.rout = R * (1.0 + s)

    def inside(self, dx: float, dy: float, scale: float = 1.0) -> bool:
        d2 = dx * dx + dy * dy
        rin = self.rin * scale
        if d2 < 0.25 or d2 <= rin * rin:
            return True
        rout = self.rout * scale
        if d2 > rout * rout:
            return False
        th = math.atan2(dy, dx)
        r = self.R * (1.0 + sum(a * math.cos(k * th - p) for k, a, p in self.harm))
        return math.sqrt(d2) <= r * scale


class _PlateauPlan:
    """One plateau, planned in tile space (no terrain read): ``tiles`` maps
    (x, y) -> (level, kind, ramp direction) with kind 0 = top, 1 = cliff rim,
    2 = ramp; ``aprons`` the level-0 tiles in front of the level-1 ramps."""

    __slots__ = ("tiles", "aprons", "has2")

    def __init__(self, tiles, aprons, has2):
        self.tiles: Dict[Tuple[int, int], Tuple[int, int, int]] = tiles
        self.aprons: List[Tuple[int, int]] = aprons
        self.has2: bool = has2


def _cardinal(ang: float) -> Tuple[int, int]:
    ux, uy = math.cos(ang), math.sin(ang)
    if abs(ux) >= abs(uy):
        return (1, 0) if ux > 0 else (-1, 0)
    return (0, 1) if uy > 0 else (0, -1)


#: outward direction of a cliff edge -> the direction one climbs a ramp there
_ASCENT = {(0, -1): RAMP_S, (0, 1): RAMP_N, (1, 0): RAMP_W, (-1, 0): RAMP_E}


def _square_up(tiles, cx: float, cy: float, angles, width: int) -> List[Tuple[int, int]]:
    """Make a straight cardinal edge (``width`` + 2 tiles long, 3 deep) where
    each ramp ray leaves the shape, so a ramp always fits there; keeps the
    4-connected part holding the most tiles (ties: the first in scan order)."""
    ts = set(tiles)
    for ang in angles:
        ux, uy = math.cos(ang), math.sin(ang)
        od = _cardinal(ang)
        perp = (od[1], od[0])
        b_tile = None
        for k in range(1, 80):
            q = (int(math.floor(cx + ux * k * 0.5)), int(math.floor(cy + uy * k * 0.5)))
            if q in ts:
                b_tile = q
            elif b_tile is not None:
                break
        if b_tile is None:
            continue
        bx, by = b_tile
        a0 = -(width // 2)
        for a in range(a0 - 1, a0 + width + 1):
            for b in range(0, 3):
                ts.add((bx + a * perp[0] - b * od[0], by + a * perp[1] - b * od[1]))
            for b in range(1, 5):
                ts.discard((bx + a * perp[0] + b * od[0], by + a * perp[1] + b * od[1]))
    best: List[Tuple[int, int]] = []
    seen = set()
    for p in sorted(ts):
        if p in seen:
            continue
        comp = [p]
        seen.add(p)
        k = 0
        while k < len(comp):
            x, y = comp[k]
            k += 1
            for dx, dy in _N4:
                q = (x + dx, y + dy)
                if q in ts and q not in seen:
                    seen.add(q)
                    comp.append(q)
        if len(comp) > len(best):
            best = comp
    return sorted(best)


def _find_ramp(lv, ring, ramps, level: int, cx: float, cy: float, ang: float,
               width: int, ring_low):
    """Ring tiles for a ramp ``width`` wide on the edge of the plateau in the
    direction ``ang`` from (cx, cy): ``[(x, y, ascent, outward)]`` or None.

    Each ramp tile T is a rim tile of ``level`` whose inner tile (T - out) is
    top ground of that level; its foot (T + out) and the tiles beyond are
    level 0 outside the plateau (level 1: a level-2 ramp lands on level-1
    top ground, never on a rim or another ramp); the tiles just past both
    ends of the run are rim tiles (so nobody steps onto the slope sideways)."""
    od = _cardinal(ang)
    asc = _ASCENT[od]
    perp = (od[1], od[0])
    ux, uy = math.cos(ang), math.sin(ang)

    def good(x: int, y: int) -> bool:
        p = (x, y)
        if p not in ring or p in ramps or lv.get(p) != level:
            return False
        inner = (x - od[0], y - od[1])
        if lv.get(inner) != level or inner in ring:
            return False
        if level == 1:
            return all((x + od[0] * s, y + od[1] * s) not in lv for s in range(1, PLATEAU_APRON + 1))
        for s in (1, 2):
            f = (x + od[0] * s, y + od[1] * s)
            if lv.get(f) != level - 1 or f in ring_low or f in ramps:
                return False
        return True

    cands = []
    for (x, y) in sorted(ring):
        rx, ry = x + 0.5 - cx, y + 0.5 - cy
        if rx * ux + ry * uy <= 0 or not good(x, y):
            continue
        cands.append((abs(rx * uy - ry * ux), x, y))
    cands.sort()
    for _off, x, y in cands[:40]:
        for side in (1, -1):
            run = [(x + perp[0] * side * j, y + perp[1] * side * j) for j in range(width)]
            if not all(good(*p) for p in run):
                continue
            ends = (run[0][0] - perp[0] * side, run[0][1] - perp[1] * side), \
                   (run[-1][0] + perp[0] * side, run[-1][1] + perp[1] * side)
            if all(e in ring and e not in ramps and lv.get(e) == level for e in ends):
                return [(px, py, asc, od) for px, py in run]
    return None


# -- old-world landmark layouts (orientation 0: fronts face south, +y) -------

def _lm_wall_ring(W: int, H: int, gates) -> List[Tuple[int, int, int, int]]:
    out = []
    for x in range(W):
        for y in (0, H - 1):
            if (x, y) not in gates:
                out.append((x, y, 1, 1))
    for y in range(1, H - 1):
        for x in (0, W - 1):
            if (x, y) not in gates:
                out.append((x, y, 1, 1))
    return out


def _lm_base_layout(kind: str, size: int) -> dict:
    """Layout of ``kind`` at orientation 0, local tiles: ``W, H`` (rect),
    ``core`` (the garrison site), ``block`` (impassable scenery), ``pad``
    (concrete / runway / platform), ``spots``, and for a station ``rail``
    (the track row through it)."""
    if kind == "military":
        W, H = 9, 8
        gates = {(4, 7), (5, 7), (8, 3), (8, 4), (4, 0)}
        return dict(W=W, H=H, core=(1, 1, 3, 3),
                    block=[(5, 1, 3, 2)] + _lm_wall_ring(W, H, gates),
                    pad=[(1, 4, 7, 3), (4, 1, 1, 3), (5, 3, 3, 1)],
                    spots={"helipad": (6, 5), "cache": (2, 5)})
    if kind == "hospital":
        return dict(W=6, H=5, core=(1, 0, 4, 3), block=[], pad=[(0, 3, 6, 2)],
                    spots={"bay": (2, 4)})
    if kind == "airport":
        L = 18 if size >= 160 else 15
        return dict(W=L, H=7, core=(6, 0, 4, 2),
                    block=[(0, 0, 3, 3), (11, 0, 1, 1), (L - 3, 2, 3, 2)],
                    pad=[(0, 5, L, 2), (3, 2, L - 6, 3)],
                    spots={"apron": (8, 3)})
    if kind == "station":
        # rail row 3, platform row 2, the hall north of it, wagons on a siding
        return dict(W=8, H=5, core=(2, 0, 4, 2), block=[(0, 4, 3, 1)],
                    pad=[(0, 2, 8, 1)], spots={"platform": (4, 2)}, rail=(0, 3, 8, 1))
    if kind == "nuclear" and size <= 64:
        return dict(W=7, H=6, core=(2, 1, 3, 3), block=[(0, 0, 2, 2), (5, 0, 2, 1)],
                    pad=[(0, 4, 7, 2)], spots={"uranium": (6, 3)})
    if kind == "nuclear" and size <= 96:
        return dict(W=8, H=7, core=(3, 2, 3, 3), block=[(0, 0, 2, 2), (5, 0, 3, 1)],
                    pad=[(2, 5, 4, 2), (6, 3, 2, 2)], spots={"uranium": (7, 4)})
    if kind == "nuclear":
        return dict(W=11, H=9, core=(4, 3, 3, 3), block=[(0, 0, 3, 3), (7, 0, 4, 2)],
                    pad=[(3, 6, 5, 2), (8, 5, 2, 2)], spots={"uranium": (9, 6)})
    raise KeyError(kind)


def _station_vertical() -> dict:
    """A station on a north-south track (orientation 1: the hall east of the
    rail; orientation 3 is this turned half way round)."""
    return dict(W=7, H=8, core=(3, 3, 4, 2), block=[(0, 0, 1, 3)], pad=[(2, 0, 1, 8)],
                spots={"platform": (2, 4)}, rail=(1, 0, 1, 8))


def _rot_rect(r: Tuple[int, int, int, int], W: int, H: int, q: int) -> Tuple[int, int, int, int]:
    """Rect ``r`` of a W x H frame turned ``q`` quarter turns ((x, y) ->
    (H - 1 - y, x) per turn)."""
    x, y, w, h = r
    for _ in range(q % 4):
        x, y, w, h = H - y - h, x, h, w
        W, H = H, W
    return (x, y, w, h)


def landmark_layout(kind: str, size: int, q: int = 0) -> dict:
    """The layout of a landmark ``kind`` on a map of ``size`` tiles turned
    ``q`` quarter turns (see :func:`_lm_base_layout`; a station with an odd
    ``q`` sits on a north-south track).  The core keeps the footprint
    ``data.LANDMARK_FOOTPRINT[kind]`` in every allowed orientation."""
    q %= 4
    if kind == "station" and q % 2:
        base, turns = _station_vertical(), q - 1
    else:
        base, turns = _lm_base_layout(kind, size), q
    W, H = base["W"], base["H"]
    out = {"kind": kind, "q": q,
           "W": H if turns % 2 else W, "H": W if turns % 2 else H,
           "core": _rot_rect(base["core"], W, H, turns),
           "block": [_rot_rect(r, W, H, turns) for r in base["block"]],
           "pad": [_rot_rect(r, W, H, turns) for r in base["pad"]],
           "spots": {k: _rot_rect((x, y, 1, 1), W, H, turns)[:2]
                     for k, (x, y) in base["spots"].items()}}
    if "rail" in base:
        out["rail"] = _rot_rect(base["rail"], W, H, turns)
    return out


def _lm_orient(kind: str, q: int) -> int:
    """The allowed orientation of ``kind`` nearest to ``q`` (quarter turns)."""
    allowed = _LM_ORIENTS[kind]
    for d in (0, -1, 1, 2):
        if (q + d) % 4 in allowed:
            return (q + d) % 4
    return allowed[0]  # pragma: no cover


class _Generator:
    #: high water, generator 4: the 8x8 open-water box of every offshore
    #: basin (_offshore_basins); no deck or link bridge is laid over it
    _basin_core: Optional[bytearray] = None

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
        # generator 4 state (None / empty on generators 1 to 3)
        #: plateau level / ramp direction per tile; 1 = within 3 tiles of a
        #: plateau (other plateaus and oil keep off it)
        self.levels: Optional[bytearray] = None
        self.ramps: Optional[bytearray] = None
        self.pkeep: Optional[bytearray] = None
        self.landmarks: List[Landmark] = []
        self.rail: Optional[bytearray] = None
        self.rails: List[List[Tuple[int, int]]] = []
        #: 1 = RUIN tile owned by a landmark (finalise_ruins keeps it)
        self.lm_owned: Optional[bytearray] = None
        #: water layout (``WATER_LAYOUTS``; "" for "normal" / generator 1)
        self.layout = ""
        #: generator 4 "lakes" / "islands": the deep water (``keep_water``)
        #: is a hard wall for every carve (no ford, no link bridge over it)
        self._deep_wall = generator >= 4 and water in WATER_GEN3
        #: "lakes": the deep water alone (``keep_water`` also holds the
        #: rivers, which are bridged); None elsewhere (``keep_water`` is it)
        self.deepw: Optional[bytearray] = None
        #: the layout has dry ground at the map centre for the nuclear plant
        self.has_plant_spot = True
        #: "islands"/"lakes": land area id per tile (-1 = deep water), see
        #: :meth:`label_regions`; the connectivity anchors of every island
        self.region: Optional[List[int]] = None
        self.anchors: List[int] = []
        #: lakes / islands: (BFS) distance to deep water, capped (plateaus)
        self._sea_dist: Optional[List[int]] = None
        self._sea_near: Optional[bytearray] = None
        #: "islands": the region of the central island (-1: none)
        self.centre_region = -1
        #: start centres (cache of :meth:`dist_to_starts`)
        self._centres: Optional[List[Tuple[float, float]]] = None
        #: next symmetry group id of the planned river crossings
        self._next_group = 0
        #: "lakes" rivers (generator 4): the courses (per group, the points of
        #: every copy) and the dry gaps cut into them (see add_lake_rivers)
        self.lake_courses: List[List[List[Tuple[float, float]]]] = []
        self.lake_gaps = 0
        #: section 68: planned bridges over channels that had to cut the land
        self._channel_crossings: List[List[Tuple[int, int, bool]]] = []
        #: generator 8 (mapthemes): corridors of the routes between the bases, 1 = edge (no
        #: ruin, a landmark only clips it), 2 = core (no plateau either)
        self.route_mask: Optional[bytearray] = None
        #: ... 1 = ground the map theme needs for itself (no plateau, no small city)
        self.theme_keep: Optional[bytearray] = None
        #: radius (tiles) of the open floor of the "crater" theme
        self.centre_clear = 0.0
        #: where no oil field may lie (:meth:`_oil_site_ok`): ``route_mask``, or only its core
        self._oil_keep: Optional[bytearray] = None
        #: the big city (cx, cy, half width, half height) of the "city" theme ("islands": one
        #: on every player's island)
        self.big_cities: List[Tuple[int, int, int, int]] = []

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
                if t[i] in (WATER, MOUNTAIN, RUIN, OIL, BRIDGE, CLIFF, RAMP) or self.protect[i]:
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
        if self.generator >= 8 and self.map_type in ("mixed", "mountain"):
            # (section 109: the routes cut a bigger share out of a small map's mountains)
            m_mult *= 1.0 + max(0.0, (112 - n) / 160.0)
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
        jit: Optional[Tuple[int, int]] = None
        for p in range(self.np):
            rx, by = corners[p]
            mx = 7 + rng.randint(0, 2)
            my = 7 + rng.randint(0, 2)
            if self.generator >= 8:         # section 109: the same for everybody, turned
                jit = jit or (mx, my)
                mx, my = jit if rx == by else jit[::-1]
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
        jit: Optional[float] = None
        for p in range(self.np):
            a = rot + 2.0 * math.pi * p / self.np
            r = radius - rng.randint(0, 2)
            if self.generator >= 8:
                jit = r = r if jit is None else jit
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
        cs = self._centres
        if cs is None or len(cs) != len(self.m.start_positions):
            cs = self._centres = [self.start_centre(p) for p in range(len(self.m.start_positions))]
        return min(math.hypot(x - cx, y - cy) for cx, cy in cs[:self.np])

    # 3. cities --------------------------------------------------------------
    def place_cities(self) -> None:
        n, rng = self.n, self.rng
        lo, hi = {64: (2, 2), 96: (2, 3), 128: (3, 4), 160: (4, 5), 196: (5, 7)}.get(
            n, (2, 3) if n < 112 else (3, 4))
        count = rng.randint(lo, hi)
        centres: List[Tuple[int, int, int, int]] = []
        keep, route = self.theme_keep, self.route_mask
        if self.big_cities:               # section 109: a huge city, the usual ones round it
            centres += self.big_cities
            count += len(centres)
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
                    if (self.t[self.idx(x, y)] in (WATER, MOUNTAIN)
                            or keep is not None and keep[self.idx(x, y)]
                            or route is not None and route[self.idx(x, y)] > 1):
                        bad += 1
            if bad > (2 * hw + 1) * (2 * hh + 1) * (0.12 if tries < 250 else 0.3):
                continue
            centres.append((cx, cy, hw, hh))
        for c in centres:
            if c in self.big_cities:
                build_big_city(self, c)
            else:
                self.build_city(*c)
        self.city_rects = [(cx - hw, cy - hh, 2 * hw + 1, 2 * hh + 1) for cx, cy, hw, hh in centres]
        if self.generator >= 8:
            self._garrison_ruins()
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
            if self._ruin_fits(x, y, w, h):
                self._add_ruin(x, y, w, h, dn)

    def _ruin_fits(self, x: int, y: int, w: int, h: int) -> bool:
        """Free ground off streets and routes, no ruin within a tile."""
        route = self.route_mask
        for yy in range(y - 1, y + h + 1):
            for xx in range(x - 1, x + w + 1):
                if not self.inb(xx, yy, 1):
                    return False
                i = self.idx(xx, yy)
                inside = x <= xx < x + w and y <= yy < y + h
                if self.t[i] == RUIN or (inside and (
                        self.protect[i] or self.t[i] in (WATER, ROAD)
                        or route is not None and route[i])):
                    return False
        return True

    def _add_ruin(self, x: int, y: int, w: int, h: int, dn: float) -> None:
        rng = self.rng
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

    def _garrison_ruins(self) -> None:
        """Section 109: the routes leave little room for the blocks of a small map's cities, so
        ruins for a garrison (:func:`garrison_ruins`) are added, in the cities, else anywhere,
        until there is one of every size (what is built later may still cost one)."""
        rng, n = self.rng, self.n
        starts = self.m.start_positions
        have = {(min(r.w, 3), min(r.h, r.w, 3)) for r in garrison_ruins(self.ruins, starts)}
        for w, h in ((3, 3), (3, 2), (2, 2)):
            for j in range(0 if (w, h) in have else 200):
                cx, cy, cw, ch = (rng.choice(self.city_rects) if j < 100 and self.city_rects
                                  else (4, 4, n - 8, n - 8))
                x, y = rng.randint(cx, cx + cw - w), rng.randint(cy, cy + ch - h)
                if (garrison_ruins([Ruin(x, y, w, h, 0.0, 0)], starts)
                        and self._ruin_fits(x, y, w, h)
                        and all(self.t[self.idx(xx, yy)] != MOUNTAIN for yy in range(y - 1, y + h + 1)
                                for xx in range(x - 1, x + w + 1))):
                    self._add_ruin(x, y, w, h, 0.5)
                    break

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
        if self.pkeep is not None:        # generator 4: no oil on / at plateaus
            self.oil_mark[:] = self.pkeep
        if self.generator >= 4:
            # land areas (water and bridges apart, 4-connected): a land
            # field never goes on an islet (see :meth:`_land_site_ok`)
            comp_of, sizes = self._label(_LAND_LUT)
            self._land_area = [sizes[ci] if ci >= 0 else 0 for ci in comp_of]
        if self.generator >= 8:
            self._place_oil_v8()
            return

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
        if not _point_mirrored(self.np) or self.water == "islands":
            # (islands: k-fold groups for the corner layouts too, so every
            # player island gets the same fields; exact turns for 2 and 4)
            fields.extend(self.place_rotated_fields(extra, len(fields), k=self.np))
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

    def place_rotated_fields(self, extra: int, fid: int, k: Optional[int] = None
                             ) -> List[OilField]:
        """Mid-map fields for a ring of 3, 5 or 6 starts (and on "islands"
        for every player count).

        One field at the centre if ``extra`` is odd, then groups of ``k``
        (default ``np``) fields, each group one random spot and its rotations
        by ``2*pi/k`` about the centre (every player gets the same share).  A
        group is placed completely or not at all (a failed copy rolls the
        group back).  ``extra - 1`` (or ``extra``) is rounded to whole
        groups; "low" never gets more fields than "mid", "high" never fewer.

        "islands": at least one group, every group on the player islands
        (one copy per island) or on neutral islands (mirrored copies, at most
        half as many groups as the players get), never the central island."""
        n, rng = self.n, self.rng
        k = k or self.np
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
        isl = self.water == "islands" and self.region is not None
        if extra > 0 or isl:
            groups = max(1, groups)
        reg = self.region if isl else None
        home = set(self._start_regions(reg)) if reg is not None else set()
        neutral, neutral_max = 0, (groups + 1) // 2
        # the ring of starts is ~c - 9.5 from the centre: mid-map fields stay
        # inside it (their rotations must stay on the map)
        c = n / 2.0
        r_max = c - 7.0
        placed = 0
        tries = 0
        while placed < groups and tries < (1200 if isl else 400):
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
            on_home = True
            if reg is not None:
                regs = [reg[(y + 1) * n + x + 1] for x, y in spots]
                on_home = regs[0] in home
                if (len(set(regs)) < k or any(r < 0 or r == self.centre_region for r in regs)
                        or any((r in home) != on_home for r in regs)
                        or (not on_home and neutral >= neutral_max)):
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
            if on_home:
                placed += 1
            else:
                neutral += 1
        return out

    #: mid-map fields keep this far (tiles) from every start
    MID_FIELD_KEEP = 20

    # -- oil of generator 8 (section 109) -------------------------------------
    #: centres of the basins :meth:`_offshore_basins` dug (high water)
    offshore_basins: Sequence[Tuple[int, int]] = ()

    def _place_oil_v8(self) -> None:
        """Generator 8 oil: everything in symmetric groups (``OilField.group``), one share for
        everybody, from a random stream of its own, so that the resources option leaves the
        terrain, the home fields and the first groups as they are.

        1. Two home fields per player at the same offsets from every start, turned with it
           (:meth:`_start_group`; a map without such a pair: every start on its own, as before).
        2. The expansion: a third field for every player, ``V8_EXPANSION`` tiles from the start.
        3. Rich fields in the contested middle (:meth:`_rich_groups`).
        4. More groups all over the map (:meth:`_spread_group`) up to ``V8_MID_FIELDS`` or
           ``V8_PER_PLAYER``; "low" one group less (if there is none: no rich fields, in a
           crater, which is all about them, no expansion), "high" one more."""
        from . import mapfair
        n, np_ = self.n, self.np
        self._orng = random.Random(f"wasteland-oil8:{self.m.seed}:{n}:{np_}")
        #: ground way (tenths of a tile) from every start as far as the middle; NO_WAY behind
        #: rivers and ridges, which are only bridged and carved later
        grid = mapfair.Grid(self.m)
        reach = int(mapfair.STEP * (0.85 * n if np_ <= 2 else 45))
        self._way = [grid.ways(grid.at(sx + 1, sy + 1), reach) for sx, sy in self.m.start_positions]
        self._way_at, self._no_way = grid.at, mapfair.INF
        self.m.oil_fields = []
        self._oil_groups = 0
        self._oil_keep = self.route_mask
        self._home_fields_v8()
        lo, hi = V8_EXPANSION[min(V8_EXPANSION, key=lambda s: (abs(s - n), s))]
        spots = self._start_group(lo, hi, 0.95, [], 240, V8_FIELD_GAP)
        t_save, mark_save = bytes(self.t), bytes(self.oil_mark)
        if spots:
            self._commit_group(spots)
        rich = self._rich_groups()
        have = len(self.m.oil_fields) - 2 * np_ + sum(len(g) for g in rich)
        k = max(2, np_)
        size = min(V8_MID_FIELDS, key=lambda s: (abs(s - n), s))
        want = max(V8_MID_FIELDS[size], V8_PER_PLAYER[size] * np_)
        groups = max(0, int((want - have) / k + 0.5))
        if self.water == "islands" and not spots:
            groups = max(1, groups)     # (an island without a third field: at least try)
        more = RESOURCE_EXTRA_FIELDS[self.resources]
        groups += (more > 0) - (more < 0)
        if groups < 0 and spots and rich and self.map_type == "crater":
            self.t[:], self.oil_mark[:] = t_save, mark_save
            del self.m.oil_fields[2 * np_:]
            self._oil_groups = groups = 0
        if groups >= 0:
            for g in rich:
                self._commit_group(g, rich=True)
        for _ in range(groups):
            spots = self._spread_group(k)
            if not spots:
                break
            self._commit_group(spots)
        self.drop_broken_ruins()

    def _commit_group(self, spots: Sequence[Tuple[int, int]], home: bool = False,
                      rich: bool = False) -> None:
        fields = self.m.oil_fields
        for x, y in spots:
            f = self.commit_field([(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)], len(fields),
                                  rich)
            if not home:
                f.group = self._oil_groups
            fields.append(f)
        if not home:
            self._oil_groups += 1

    def _oil_site_ok(self, fx: int, fy: int, hard: bool = False) -> bool:
        """A 2x2 field fits at (fx, fy): off other fields, plateaus, start buildings, the water
        network and islets, on open ground (``hard``: a ridge or ruin may give way) and not in
        a route between the bases, which a rig would plug (``hard``: but for the open middle)."""
        n, t = self.n, self.t
        if not (4 <= fx <= n - 6 and 4 <= fy <= n - 6):
            return False
        for i in (fy * n + fx, fy * n + fx + 1, fy * n + n + fx, fy * n + n + fx + 1):
            if self.oil_mark[i] or t[i] == WATER or (not hard and t[i] in (MOUNTAIN, RUIN)):
                return False
            if self._oil_keep is not None and self._oil_keep[i] and not (
                    hard and math.hypot(fx + 1 - n / 2.0, fy + 1 - n / 2.0) < 12.0):
                return False
        if any(sx - 3 <= fx <= sx + 4 and sy - 3 <= fy <= sy + 4
               for sx, sy in self.m.start_positions):
            return False
        # (high water: the basins dug for the offshore fields, which keep off land oil)
        if any(math.hypot(fx + 1 - x, fy + 1 - y) < OFFSHORE_BASIN_LAND_KEEP + 1.0
               for x, y in self.offshore_basins):
            return False
        core = ((fx, fy), (fx + 1, fy), (fx, fy + 1), (fx + 1, fy + 1))
        return self._land_site_ok(fx, fy) and not self._near_network(core)

    def _oil_way(self, p: int, spot: Tuple[int, int]) -> int:
        """Ground way from start ``p`` to the field at ``spot`` (``_no_way``: none yet)."""
        way, i = self._way[p], self._way_at(*spot)
        w = self.n + 2
        return min(way[i], way[i + 1], way[i + w], way[i + w + 1])

    def _field_gap(self, spot: Tuple[int, int]) -> float:
        """Distance (tiles) from a field at ``spot`` to the nearest one placed so far."""
        x, y = spot
        return min((math.hypot(x - f.tiles[0][0], y - f.tiles[0][1]) for f in self.m.oil_fields),
                   default=math.inf)

    def _start_turns(self) -> List[Tuple[float, float]]:
        """(cos, sin) of the turn from start 0 to every start: exact quarter turns for the
        corner layouts."""
        if not _point_mirrored(self.np):
            return [(math.cos(math.tau * p / self.np), math.sin(math.tau * p / self.np))
                    for p in range(self.np)]
        c = self.n / 2.0
        quad = []
        for p in range(self.np):
            x, y = self.start_centre(p)
            quad.append({(True, True): 0, (False, True): 1, (False, False): 2,
                         (True, False): 3}[(x < c, y < c)])
        return [((1, 0), (0, 1), (-1, 0), (0, -1))[(q - quad[0]) % 4] for q in quad]

    def _start_group(self, d0: float, d1: float, spread: float, used: List[float], tries: int,
                     apart: float = 0.0) -> Optional[List[Tuple[int, int]]]:
        """One field per start, all at the same offset (``d0`` .. ``d1`` tiles, at most
        ``spread`` off the direction to the map centre, 0.7 off the angles ``used`` so far)
        turned with the start: all or nothing.  Of the offsets tried the one whose ground ways
        differ least; the first that is even to ``V8_EVEN`` percent ends the search.  The last
        third of the tries takes ridges and ruins, and ways the connectivity pass must open."""
        n, rng = self.n, self._orng
        turns = self._start_turns()
        cs = [self.start_centre(p) for p in range(self.np)]
        to_c = math.atan2(n / 2.0 - cs[0][1], n / 2.0 - cs[0][0])
        reg = self.region if self.water == "islands" else None
        best: Tuple[int, Optional[List[Tuple[int, int]]], float] = (1000, None, 0.0)
        for j in range(tries):
            hard = 3 * j >= 2 * tries
            if hard and best[1]:
                break
            rel = rng.uniform(-spread, spread)
            d = rng.uniform(d0, d1)
            if any(abs(rel - a) < 0.7 for a in used):
                continue
            # (whole tiles plus a half: a field's centre is a tile corner, a start's a tile centre)
            dx = math.floor(math.cos(to_c + rel) * d) + 0.5
            dy = math.floor(math.sin(to_c + rel) * d) + 0.5
            if not d0 - 0.5 <= math.hypot(dx, dy) <= d1 + 0.5:
                continue
            spots = [(int(math.floor(cx + dx * ca - dy * sa - 0.5)),
                      int(math.floor(cy + dx * sa + dy * ca - 0.5)))
                     for (cx, cy), (ca, sa) in zip(cs, turns)]
            if not all(self._oil_site_ok(x, y, hard) and self._field_gap((x, y)) >= apart
                       for x, y in spots):
                continue
            if any(math.hypot(x + 1 - cx, y + 1 - cy) < 1.4 * d
                   for p, (x, y) in enumerate(spots) for q, (cx, cy) in enumerate(cs) if q != p):
                continue
            if reg is not None and any(
                    reg[self.idx(x + 1, y + 1)] != reg[self.idx(int(cx), int(cy))]
                    for (x, y), (cx, cy) in zip(spots, cs)):
                continue
            ways = [self._oil_way(p, s) for p, s in enumerate(spots)]
            if max(ways) >= self._no_way:
                gap = 900
            else:       # (a detour counts too, but less: it is the same for everybody)
                gap = 100 * (max(ways) - min(ways)) // max(ways) + int(max(0.0, max(ways) / d - 15))
            if gap <= V8_EVEN or gap < best[0]:
                best = (gap, spots, rel)
                if gap <= V8_EVEN:
                    break
        if best[1]:
            used.append(best[2])
        return best[1]

    def _home_fields_v8(self) -> None:
        """Two home fields per player (ids 2p and 2p + 1), see :meth:`_place_oil_v8`."""
        fields = self.m.oil_fields
        t_save, mark_save = bytes(self.t), bytes(self.oil_mark)
        for core, spread in ((False, 1.25), (False, 2.6), (True, 1.25), (True, 2.6)):
            if core:                    # (crowded: a field may clip the edge of a route)
                if self.route_mask is None:
                    break
                self._oil_keep = bytearray(v == 2 for v in self.route_mask)
            used: List[float] = []
            groups = []
            for _ in range(2):
                spots = self._start_group(7.5, 11.5, spread, used, 300)
                if not spots:
                    break
                groups.append(spots)
                self._commit_group(spots, home=True)
            del fields[:]
            self._oil_keep = self.route_mask
            if len(groups) == 2:
                self.t[:], self.oil_mark[:] = t_save, mark_save
                for p in range(self.np):
                    self._commit_group([groups[0][p], groups[1][p]], home=True)
                return
            self.t[:], self.oil_mark[:] = t_save, mark_save
        # no common pair (crowded starts): each start on its own, as the older generators
        for p in range(self.np):
            scx, scy = self.start_centre(p)
            to_c = math.atan2(self.n / 2 - scy, self.n / 2 - scx)
            made = 0
            for attempt in range(300):
                if made >= 2:
                    break
                ang = to_c + self._orng.uniform(-2.6, 2.6)
                d = self._orng.uniform(7.5, 11.5)
                f = self.try_field(int(round(scx + math.cos(ang) * d - 0.5)),
                                   int(round(scy + math.sin(ang) * d - 0.5)),
                                   len(fields), near_start=p, strict=attempt < 200)
                if f:
                    fields.append(f)
                    made += 1
            while made < 2:
                fields.append(self.force_field(scx, scy, len(fields)))
                made += 1

    def _turned_spots(self, x: float, y: float, k: int) -> List[Tuple[int, int]]:
        """Top-left tiles of the fields centred on (x, y) and its ``k - 1`` rotations about
        the map centre."""
        c = self.n / 2.0
        out = []
        for j in range(k):
            dx, dy = self._rot(x - c, y - c, j, k, k in (2, 4))
            out.append((int(round(c + dx)) - 1, int(round(c + dy)) - 1))
        return out

    def _rich_groups(self) -> List[List[Tuple[int, int]]]:
        """Sites of the rich fields, equally far from everybody (not committed yet): one up to
        medium size, one or two (three with a free centre) on bigger maps for two players.
        For more players one between every other pair of neighbours (4 and 6) or between all of
        them.  The nuclear plant keeps the exact centre (nothing can be built in its radiation
        anyway), so they lie round it; a layout without plant ground but dry in the middle
        gets one at the centre itself.  The "crater" theme has one or two whole groups inside
        its ring.  On "islands" only on the plant's island."""
        n, np_, rng, c = self.n, self.np, self._orng, self.n / 2.0
        pick = rng.random()             # (drawn on every map)
        rad = data.RAD_RADIUS.get(n) or data.RAD_RADIUS[
            min(data.RAD_RADIUS, key=lambda s: (abs(s - n), s))]
        isl = self.water == "islands"
        if isl and self.centre_region < 0:
            return []
        out: List[List[Tuple[int, int]]] = []
        want = 1 if n <= 112 or isl else 2
        if not self.has_plant_spot and not isl:
            for r in range(4):
                x, y = int(c) - 1 + rng.randint(-r, r), int(c) - 1 + rng.randint(-r, r)
                if self._oil_site_ok(x, y, hard=r > 1):
                    out.append([(x, y)])
                    if n < 160:
                        return out
                    break
        elif n <= 144 and pick < 0.5:
            want = 1
        scx, scy = self.start_centre(0)
        base = math.atan2(scy - c, scx - c) + math.pi / max(2, np_)
        # (copies about the centre, angle they may be off the middle between two players)
        whole = (np_, 0.8 * math.pi / max(2, np_))      # (rivers often run between neighbours)
        if np_ <= 2:
            plans = ((1, 0.06), (2, 0.35))[::1 if want == 1 else -1]
        else:
            plans = ((np_ // 2, 0.06), whole) if np_ in (4, 6) else (whole,)
        r0 = rad + 2.3 if isl else (rad + 4.0 if self.has_plant_spot else 5.0)
        r_max = 0.35 * n
        crater = self.map_type == "crater" and self.centre_clear >= r0 + 1.0
        if crater:
            # the crater is all about its oil: a group for everybody, two on bigger maps
            r_max = self.centre_clear
            plans = ((max(2, np_), whole[1] * 0.75),) * (2 if np_ <= 3 and n > 112 else 1)
        for k, free in plans:
            best: Tuple[int, Optional[List[Tuple[int, int]]]] = (1000, None)
            for j in range(160):
                r = min(r_max, r0 + rng.random() * (1.6 if isl else (0.08 + 0.12 * j / 160) * n))
                a = base + rng.uniform(-free, free)
                if rng.random() < 0.5 and k < 3:        # (the other side of the middle)
                    a += math.pi
                spots = self._turned_spots(c + math.cos(a) * r, c + math.sin(a) * r, k)
                if not all(self._oil_site_ok(x, y, j >= 110)
                           and self._field_gap((x, y)) >= V8_FIELD_GAP
                           and self.dist_to_starts(x + 1, y + 1) >= self.MID_FIELD_KEEP
                           and (not isl
                                or self.region[self.idx(x + 1, y + 1)] == self.centre_region)
                           and all(math.hypot(x - gx, y - gy) >= V8_FIELD_GAP
                                   for g in out for gx, gy in g) for x, y in spots):
                    continue
                ways = [min(self._oil_way(p, s) for s in spots) for p in range(np_)]
                if np_ > 2 or min(ways) >= self._no_way:
                    gap = 0
                elif max(ways) >= self._no_way:
                    gap = 100
                else:
                    gap = 100 * (max(ways) - min(ways)) // max(ways)
                if gap < best[0]:
                    best = (gap, spots)
                    if gap <= V8_EVEN:
                        break
            if best[1]:
                out.append(best[1])
                if not crater:
                    break
        return out

    def _spread_group(self, k: int) -> Optional[List[Tuple[int, int]]]:
        """``k`` more fields, one random spot and its rotations about the centre, well apart
        from every other field (less so the longer it takes).  "islands": one on every player
        island or a mirrored set on the neutral ones, never on the plant's."""
        n, c, rng = self.n, self.n / 2.0, self._orng
        reg = self.region if self.water == "islands" else None
        home = set(self._start_regions(reg)) if reg is not None else set()
        r_max = c - 6.0 if _point_mirrored(self.np) else c - 7.0
        plant = (data.RAD_RADIUS.get(n, 6.0) + 3.0) if self.has_plant_spot else 4.0
        tries = 500
        for j in range(tries):
            x, y = rng.randint(6, n - 7), rng.randint(6, n - 7)
            r = math.hypot(x - c, y - c)
            if r < plant or (r > r_max and not _point_mirrored(self.np)):
                continue
            apart = max(V8_FIELD_GAP, 0.2 * n * (1.0 - 1.25 * j / tries))
            if 2 * r * math.sin(math.pi / k) < apart:
                continue
            spots = self._turned_spots(x, y, k)
            if not all(self._field_gap(s) >= apart and self._oil_site_ok(*s, hard=j > 0.8 * tries)
                       and self.dist_to_starts(s[0] + 1, s[1] + 1) >= self.MID_FIELD_KEEP
                       for s in spots):
                continue
            if reg is not None:
                regs = {reg[self.idx(sx + 1, sy + 1)] for sx, sy in spots}
                if (len(regs) < k or min(regs) < 0 or self.centre_region in regs
                        or len({q in home for q in regs}) > 1):
                    continue
            return spots
        return None

    def place_offshore(self) -> None:
        """Generator 4: offshore oil fields (``OilField.offshore``) for the
        naval units that come later.  A field's 2x2 lies in open water: every
        tile within ``OFFSHORE_SHORE`` (Chebyshev) of it is WATER (no land,
        no islet, no bridge deck or abutment, no river narrower than a
        bridge), so no bridge line or river crossing.  Fair like the mid-map
        fields: groups of ``k`` copies (1, 2 players: a pair mirrored through
        the centre; 4: the four quarter turns; a ring of starts: its
        rotations), each placed whole or not at all, ``OFFSHORE_KEEP`` tiles
        apart and from every land field; up to ``OFFSHORE_FIELDS[size]``
        fields.  High water first tries the centres of the basins dug for
        them (:meth:`_offshore_basins`; ``OFFSHORE_BASIN_LAND_KEEP`` from
        land fields there), then random spots.  Normal water rarely has
        room.  Runs on the final terrain and changes no tile; its own
        stream."""
        m, n, t = self.m, self.n, self.t
        r = OFFSHORE_SHORE
        dry = bytearray(0 if v == WATER else 1 for v in t)
        S = self._sat(dry)
        box = 2 + 2 * r
        ok = bytearray(n * n)
        lo, hi = r + 1, n - 2 - r - 1          # the box stays a tile off the edge
        any_ok = False
        for fy in range(lo, hi + 1):
            for fx in range(lo, hi + 1):
                if self._sat_sum(S, fx - r, fy - r, box, box) == 0:
                    ok[fy * n + fx] = 1
                    any_ok = True
        if not any_ok:
            return
        if self.np == 4:
            k, turn = 4, True
        elif _point_mirrored(self.np):
            k, turn = 2, True
        else:
            k, turn = self.np, False
        c = n / 2.0
        cands = [i for i in range(n * n) if ok[i]]
        rng = random.Random(f"wasteland-offshore:{m.seed}:{n}:{self.np}")
        want = OFFSHORE_FIELDS.get(n, 4)
        groups = max(1, want // k)
        res = (data.OIL_FIELD_RESERVE * data.OFFSHORE_RESERVE_MULT
               * RESOURCE_RESERVE_MULT[self.resources])
        land = [(f.cx + 0.5, f.cy + 0.5) for f in m.oil_fields]
        offs: List[Tuple[float, float]] = []
        keep2 = OFFSHORE_KEEP * OFFSHORE_KEEP
        land2 = OFFSHORE_BASIN_LAND_KEEP * OFFSHORE_BASIN_LAND_KEEP
        placed = 0
        # high water: the basins dug for them (_offshore_basins) first
        firsts = [(x - 1, y - 1) for x, y in getattr(self, "offshore_basins", [])]
        for t_ in range(len(firsts) + OFFSHORE_TRIES):
            if placed >= groups:
                break
            if t_ < len(firsts):
                fx, fy = firsts[t_]
                if not (0 <= fx < n and 0 <= fy < n and ok[fy * n + fx]):
                    continue
            else:
                i = cands[rng.randrange(len(cands))]
                fx, fy = i % n, i // n
            if turn:
                spots = [(fx, fy)]
                x, y = fx, fy
                for _j in range(1, k):
                    for _q in range(4 // k):
                        x, y = n - 2 - y, x          # a 2x2 block turned a quarter
                    spots.append((x, y))
            else:
                spots = []
                for j in range(k):
                    a = 2.0 * math.pi * j / k
                    ca, sa = math.cos(a), math.sin(a)
                    dx, dy = fx + 1 - c, fy + 1 - c
                    spots.append((int(round(c + dx * ca - dy * sa)) - 1,
                                  int(round(c + dx * sa + dy * ca)) - 1))
            if not all(0 <= x < n and 0 <= y < n and ok[y * n + x] for x, y in spots):
                continue
            mids = [(x + 1.0, y + 1.0) for x, y in spots]
            if any((ax - bx) ** 2 + (ay - by) ** 2 < keep2
                   for j, (ax, ay) in enumerate(mids) for bx, by in mids[j + 1:] + offs
                   + ([] if t_ < len(firsts) else land)):
                continue
            if t_ < len(firsts) and any((ax - bx) ** 2 + (ay - by) ** 2 < land2
                                        for ax, ay in mids for bx, by in land):
                continue
            for x, y in spots:
                tiles = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
                m.oil_fields.append(OilField(len(m.oil_fields), x, y, tiles, reserve=res,
                                             offshore=True))
            offs += mids
            placed += 1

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
        if self.generator >= 4 and not self._land_site_ok(fx, fy):
            return None
        if near_start is not None:
            cx = sum(x for x, _ in tiles) / len(tiles) + 0.5
            cy = sum(y for _, y in tiles) / len(tiles) + 0.5
            scx, scy = self.start_centre(near_start)
            if not 6.0 <= math.hypot(cx - scx, cy - scy) <= 13.5:
                return None
        return self.commit_field(tiles, fid)

    def _land_site_ok(self, fx: int, fy: int) -> bool:
        """Generator 4 land field: the 2x2 at (fx, fy) is no water (a land
        field is never poured into a lake: offshore fields are placed on
        their own, :meth:`place_offshore`), lies on a land area of at least
        ``OIL_ISLET_AREA`` tiles and has at least ``OIL_RING_LAND`` land
        tiles in the ring round it (never on an islet)."""
        n, t = self.n, self.t
        if not (1 <= fx and 1 <= fy and fx + 2 < n and fy + 2 < n):
            return False
        land = 0
        for y in range(fy - 1, fy + 3):
            row = y * n
            for x in range(fx - 1, fx + 3):
                wet = _WATER_SURFACE_LUT[t[row + x]]
                if fx <= x <= fx + 1 and fy <= y <= fy + 1:
                    if wet:
                        return False
                elif not wet:
                    land += 1
        return land >= OIL_RING_LAND and self._land_area[fy * n + fx] >= OIL_ISLET_AREA

    def commit_field(self, tiles: List[Tuple[int, int]], fid: int, rich: bool = False
                     ) -> OilField:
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
        f = OilField(fid, cx, cy, tiles,
                     reserve=data.OIL_FIELD_RESERVE * RESOURCE_RESERVE_MULT[self.resources]
                     * (data.RICH_FIELD_RESERVE_MULT if rich else 1.0))
        f.rich = rich
        return f

    def force_field(self, scx: float, scy: float, fid: int) -> OilField:
        """Fallback: carve a field near a start regardless of terrain."""
        rng = self.rng
        n = self.n
        best = None
        for tries in range(500):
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
            if self.generator >= 4 and tries < 400 and not self._land_site_ok(fx, fy):
                continue      # (generator 4: land first, never an islet)
            best = core
            break
        if best is None:  # pragma: no cover - extremely unlikely
            sx, sy = self.m.start_positions[0]
            best = [(sx + 6, sy), (sx + 7, sy), (sx + 6, sy + 1), (sx + 7, sy + 1)]
        return self.commit_field(best, fid)

    # 6. cleanup + connectivity ------------------------------------------------
    def components(self, pred) -> List[List[int]]:
        """The 4-connected areas of the tiles whose kind satisfies ``pred``, in scan order."""
        n = self.n
        # (a row of zeros behind the map: the tile below the last and above the first row)
        free = bytearray(self.t).translate(bytes(1 if pred(tt) else 0 for tt in range(256)))
        free += bytes(n)
        comps = []
        start = free.find(1)
        while start >= 0:
            comp = [start]
            free[start] = 0
            for i in comp:
                j = i + 1
                if free[j] and j % n:
                    free[j] = 0
                    comp.append(j)
                j = i - 1
                if free[j] and i % n:
                    free[j] = 0
                    comp.append(j)
                j = i + n
                if free[j]:
                    free[j] = 0
                    comp.append(j)
                j = i - n
                if free[j]:
                    free[j] = 0
                    comp.append(j)
            comps.append(comp)
            start = free.find(1, start)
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
        home-field paths; high water always uses :meth:`_connect_all`,
        "lakes" / "islands" :meth:`_connect_regions`."""
        if self._deep_wall:
            self._connect_regions()
            return
        if (self.map_type == "mixed" and _point_mirrored(self.np)
                and self.n <= _LEGACY_MAX_SIZE and self.water != "high"
                and self.generator < 8):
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

    def _unplug_oil(self) -> None:
        """Generator 8: the ways carved so far may lead across an oil field, which no unit can
        do: a start or a field that is reached only like that gets a way round."""
        n, t = self.n, self.t
        oil = [self.idx(x, y) for f in self.m.oil_fields for x, y in f.tiles]
        for i in oil:
            t[i] = CLIFF                # (what no way is ever carved through)
        starts = [self.idx(sx + 1, sy + 1) for sx, sy in self.m.start_positions]
        reached = bytearray(n * n)
        self._flood_reached(reached, starts[:1])
        self._net_ford_ok = True
        for sources in [[i] for i in starts[1:]] + [
                sorted({j for i in (self.idx(x, y) for x, y in f.tiles)
                        for j in (i - n, i - 1, i + 1, i + n) if t[j] not in (CLIFF, WATER)})
                for f in self.m.oil_fields]:
            if sources and not any(reached[i] for i in sources):
                self._flood_reached(reached, self._carve_path(reached, sources))
        for i in oil:
            t[i] = OIL
        self.drop_broken_ruins()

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

    def _flood_reached(self, reached: bytearray, seeds: List[int],
                       passable: bytes = _PASSABLE_LUT) -> None:
        """Mark every passable tile 4-connected to ``seeds`` as reached
        (``passable``: a tile type LUT; ``_PASSABLE_NB_LUT``: no bridges)."""
        n, t = self.n, self.t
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
        if self.lm_owned is not None:     # generator 4: landmark scenery / cores
            for i, o in enumerate(self.lm_owned):
                if o:
                    owned[i] = 1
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
                elif tt == ROCK or tt == CLIFF:
                    h[i] = base + 2.0 + det[i] * 7.0
                elif tt == DIRT or tt == RAMP:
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
        # generator 4: landmark compounds (rect + ring) are level, like a site
        for lm in self.landmarks:
            cells = [y * n + x for y in range(lm.ty - 1, lm.ty + lm.h + 1)
                     for x in range(lm.tx - 1, lm.tx + lm.w + 1) if self.inb(x, y)]
            flat = sum(elev[i] for i in cells) * 8.0 * 0.5 / len(cells)
            for i in cells:
                if t[i] not in (MOUNTAIN, WATER, BRIDGE):
                    h[i] = flat

    # ------------------------------------------------------------------------
    # generator 2: water level and bridges
    # ------------------------------------------------------------------------

    def _run_v2(self) -> None:
        """Generator 2.  The main random stream draws exactly what generator
        1 draws (same order) for water "normal"; rivers use their own
        string-seeded stream.  Order:

        1. noise terrain (high: larger lakes, shores after the rivers)
        2. starts
        3. high: ring channel + spokes + linked lakes (:meth:`add_rivers`;
           generator 4 picks a layout, :meth:`add_rivers_v3`); generator 4
           "lakes" (:meth:`add_lakes`) / "islands" (:meth:`add_islands`);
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

        Generator 8 (section 109, :mod:`wasteland.mapthemes`): after step 3 the shapes of the
        map theme and the routes between the bases (cities, plateaus and landmarks keep off
        them); their river crossings are the first planned bridges of step 6.
        """
        n = self.n
        high = self.water == "high"
        wet = high or self.water in WATER_GEN3     # (generator 4 only)
        self.keep_water = bytearray(n * n)
        self.rrng = random.Random(f"wasteland-rivers:{self.m.seed}:{n}:{self.np}")
        #: the layout pick (generator 4): its own stream, the main and the
        #: river streams stay as they were
        self.lrand = random.Random(f"wasteland-water3:{self.m.seed}:{n}:{self.np}")
        self.base_terrain(shores=not wet, water_mult=HIGH_LAKE_MULT if high else 1.0)
        self.place_starts()
        if high:
            if self.generator >= 4:
                self.add_rivers_v3()
            else:
                self.layout = "ring"
                self.add_rivers()
        elif self.water == "lakes":
            self.add_lakes()
        elif self.water == "islands":
            self.add_islands()
        if wet:
            self._shores()
        if self.generator >= 8:
            apply_theme(self)           # section 109: canyon, crater, riverbed (and the city)
            carve_routes(self)          # ... and several ways between the bases
        if self.generator >= 4:
            self.place_plateaus()
        self.place_cities()
        self.clear_starts()
        self.place_oil()
        self.cleanup_fragments()
        self.fill_shore_spits()
        self._measure_land()
        if self.generator >= 8:
            place_route_bridges(self)
        if high:
            self.place_river_bridges()
        elif self.deepw is not None:
            self.place_lake_river_bridges()
        if self._channel_crossings:
            self.place_channel_bridges()
        self.place_highway_bridges()
        self.ensure_connectivity()
        if self.generator >= 8 and self.water != "islands":
            self._unplug_oil()
        if high:
            self._flood_cut_off()
        self.prune_bridges()
        if self.generator >= 4:
            self.place_landmarks()
        if self.generator >= 5:
            self.drop_pointless_bridges()
        self.finalise_ruins()
        self.compute_heights()
        m = self.m
        m.ruins = self.ruins
        if self.generator >= 4:
            self.place_offshore()       # (the terrain is final: tiles stay WATER)
        m.index_fields()
        self._bridge_heights()
        m.bridges = list(self.bridges)
        m.index_bridges()
        if self.generator >= 4:
            self._store_gen3()
        self._store_water()
        if self.generator >= 6 and self.water == "lakes":
            self.join_lake_water()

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

    # -- water layouts (generator 4) -----------------------------------------
    def layout_options(self) -> List[str]:
        """The layouts the "wasteland-water3" stream picks from for this
        water level, player count and map size (``WATER_LAYOUTS``)."""
        n, np_ = self.n, self.np
        if self.water == "high":
            out = ["ring", "radial", "lake"]
            if np_ in (3, 4) or (np_ in (1, 2) and n >= 96):
                out.append("bands")
            return out
        if self.water == "lakes":
            out = ["seas", "great"]
            c = n / 2.0
            dmin = min(math.hypot(self.start_centre(p)[0] - c, self.start_centre(p)[1] - c)
                       for p in range(np_))
            if self._inland_ring_radius() + SEA_HALF + SEA_START_CLEAR <= dmin:
                out.append("inland_ring")
            return out
        # islands: cramped maps (5-6 players on large or smaller, 3 on
        # medium or smaller) only get the central sea (more land per island)
        if (np_ >= 5 and n <= 128) or (np_ == 3 and n <= 96):
            return ["star"]
        if np_ in (1, 2):
            return ["split", "quad"] if n >= 96 else ["split"]
        if np_ == 4:
            return ["quad", "cross"]
        return ["sectors", "star"]

    def pick_layout(self) -> str:
        opts = self.layout_options()
        self.layout = opts[self.lrand.randrange(len(opts))]
        return self.layout

    def _sym(self) -> Tuple[int, bool, float]:
        """(k, exact, a0): copies of a water feature, exact quarter turns?,
        the direction of copy 0 (midway between two players, as
        :meth:`spoke_angles`)."""
        if _point_mirrored(self.np):
            return 4, True, -math.pi / 2
        return self.np, False, self.ring_rot + math.pi / self.np

    @staticmethod
    def _rot(dx: float, dy: float, j: int, k: int, exact: bool) -> Tuple[float, float]:
        """(dx, dy) turned by ``j`` k-th turns (exact integer quarter turns
        for the corner layouts)."""
        if exact:
            for _ in range((4 // k) * j):
                dx, dy = -dy, dx
            return dx, dy
        a = 2 * math.pi * j / k
        ca, sa = math.cos(a), math.sin(a)
        return dx * ca - dy * sa, dx * sa + dy * ca

    def _frames(self, ox: float, oy: float, ux: float, uy: float, k: int,
                exact: bool) -> List[Tuple[float, float, float, float]]:
        """The ``k`` rotated copies (about the map centre) of the frame with
        origin (ox, oy) and unit direction (ux, uy)."""
        c = self.n / 2.0
        out = []
        for j in range(k):
            dx, dy = self._rot(ox - c, oy - c, j, k, exact)
            vx, vy = self._rot(ux, uy, j, k, exact)
            out.append((c + dx, c + dy, vx, vy))
        return out

    def _dry_homes(self) -> None:
        """All water within ``HOME_DRY`` of a start centre dries up (as in
        :meth:`add_rivers`)."""
        n = self.n
        for p in range(self.np):
            scx, scy = self.start_centre(p)
            for y in range(max(0, int(scy - HOME_DRY) - 1), min(n, int(scy + HOME_DRY) + 2)):
                for x in range(max(0, int(scx - HOME_DRY) - 1), min(n, int(scx + HOME_DRY) + 2)):
                    i = y * n + x
                    if self.t[i] == WATER and math.hypot(x + 0.5 - scx, y + 0.5 - scy) <= HOME_DRY:
                        self.t[i] = DIRT

    def _course(self, frames, s0: float, s1: float, half: float, need: float, amp: float,
                step: float = 0.5, odd: bool = False, rr: Optional[random.Random] = None,
                force: bool = False) -> List[List[Tuple[float, float]]]:
        """A water course along every frame ``(o, u)``: ``o + u s + perp
        off(s)`` for s in [s0, s1], one meander profile for all copies (as
        the spokes of :meth:`add_rivers`); the meander shrinks where a copy
        comes within ``need`` of a start (if even the straight line is too
        close, that point is left out unless ``force``).  ``odd``: a profile
        that is its own point mirror about s = 0.  Stamps discs of radius
        ``half`` every ``step``; returns the points per frame."""
        n = self.n
        rr = rr or self.rrng
        ph = [rr.uniform(0, 2 * math.pi) for _ in range(3)]
        wl = [rr.uniform(0.6, 0.9) * n * 0.5, rr.uniform(0.25, 0.4) * n * 0.5,
              rr.uniform(0.1, 0.18) * n * 0.5]
        if odd:
            ph = [0.0, 0.0, 0.0]
        prof: List[Tuple[float, Optional[float]]] = []
        s = s0
        while s <= s1:
            ramp = min(1.0, abs(s - (0 if odd else s0)) / (n * 0.12))
            off = amp * ramp * (0.6 * math.sin(s / wl[0] * 2 * math.pi + ph[0])
                                + 0.3 * math.sin(s / wl[1] * 2 * math.pi + ph[1])
                                + 0.1 * math.sin(s / wl[2] * 2 * math.pi + ph[2]))
            got: Optional[float] = None
            for _ in range(40):
                if all(self._start_clear(ox + ux * s - uy * off, oy + uy * s + ux * off, need)
                       for ox, oy, ux, uy in frames):
                    got = off
                    break
                if off == 0.0:
                    break
                off *= 0.8
                if abs(off) < 0.3:
                    off = 0.0
            prof.append((s, got))
            s += step
        out = []
        for ox, oy, ux, uy in frames:
            pts: List[Tuple[float, float]] = []
            for s, off in prof:
                o = 0.0 if off is None else off
                x, y = ox + ux * s - uy * o, oy + uy * s + ux * o
                if not (-half - 2 <= x < n + half + 2 and -half - 2 <= y < n + half + 2):
                    if s > 0:
                        break
                    continue
                if off is not None or force:
                    self._stamp(x, y, half)
                pts.append((x, y))
            out.append(pts)
        return out

    def _no_mountain_banks(self) -> None:
        """No mountain right on the bank of the network (as add_rivers)."""
        n, t, kw = self.n, self.t, self.keep_water
        for i in range(n * n):
            if kw[i]:
                x, y = i % n, i // n
                for dx, dy in _N8:
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < n and 0 <= yy < n and t[yy * n + xx] == MOUNTAIN:
                        t[yy * n + xx] = ROCK

    def _disc_water(self, R: float, wob: float, k: int, ph: float) -> None:
        """A central lake: every tile within ``R (1 + wob sin(k a + ph))`` of
        the map centre becomes network water (start areas excepted)."""
        n, c = self.n, self.n / 2.0
        rb = R * (1 + abs(wob)) + 1
        for y in range(max(0, int(c - rb)), min(n, int(c + rb) + 1)):
            for x in range(max(0, int(c - rb)), min(n, int(c + rb) + 1)):
                dx, dy = x + 0.5 - c, y + 0.5 - c
                if math.hypot(dx, dy) <= R * (1 + wob * math.sin(k * math.atan2(dy, dx) + ph)):
                    i = y * n + x
                    if not self.protect[i]:
                        self.t[i] = WATER
                        self.keep_water[i] = 1

    def add_rivers_v3(self) -> None:
        """High water, generator 4: the layout of the river network is
        picked per seed (:meth:`layout_options`).  "ring" is
        :meth:`add_rivers` (generator 2's network, byte for byte); "radial":
        spokes from the map edges to a dry central hub (no ring: the hub,
        with the plant, joins every sector by ground); "lake": a central
        lake (no plant) drained to the edges by the spokes; "bands": rivers
        across the map in front of the starts (1-2 players: two parallel
        rivers across the players' axis; 4: one across every corner; 3: one
        chord in front of every start), the plant in the heartland.  Every
        layout then gets an open basin on each course for the offshore oil
        fields (:meth:`_offshore_basins`)."""
        lay = self.pick_layout()
        if lay == "ring":
            self.add_rivers()
            # (a basin may open into the ring channel, never into the island)
            self._offshore_basins(self.ring_radius() - self.river_width() / 2.0 + 0.5)
            self._no_mountain_banks()
            return
        n, c = self.n, self.n / 2.0
        half = self.river_width() / 2.0
        self._dry_homes()
        k, exact, a0 = self._sym()
        need = RIVER_START_CLEAR + half
        amp = min(n * 0.07, 10.0)
        r_isl = -10.0
        if lay == "radial":
            r0 = max(14.0, 0.15 * n)
            fr = self._frames(c, c, math.cos(a0), math.sin(a0), k, exact)
            self.river_spokes = self._course(fr, r0, n * 0.75, half, need, amp)
            for pts in self.river_spokes:
                if pts:              # a pond at the head of every spoke
                    self._stamp(pts[0][0], pts[0][1], half + 1.5)
            r_isl = r0 - 3.0
        elif lay == "lake":
            R = max(8.0, 0.11 * n)
            self._disc_water(R, 0.12, k, self.rrng.uniform(0, 2 * math.pi))
            fr = self._frames(c, c, math.cos(a0), math.sin(a0), k, exact)
            self.river_spokes = self._course(fr, R * 0.85, n * 0.75, half, need, amp)
            self.has_plant_spot = False
        else:                        # bands
            self.river_spokes = self._bands(half, need, amp * 0.6)
            r_isl = 6.0
        if lay in ("radial", "bands"):
            # the plant's ground at the centre stays dry, no channel cuts it
            r_dry = max(9.0, 0.07 * n)
            for y in range(int(c - r_dry) - 1, int(c + r_dry) + 2):
                for x in range(int(c - r_dry) - 1, int(c + r_dry) + 2):
                    i = y * n + x
                    if (math.hypot(x + 0.5 - c, y + 0.5 - c) <= r_dry and self.t[i] == WATER
                            and not self.keep_water[i]):
                        self.t[i] = DIRT
            r_isl = max(r_isl, r_dry)
        self._offshore_basins(max(9.0, 0.07 * n) + 1.0 if lay in ("radial", "bands") else 0.0)
        self._link_lakes(r_isl)
        self._no_mountain_banks()

    def _offshore_basins(self, hub_keep: float) -> None:
        """High water, generator 4: a wide open basin (``OFFSHORE_BASIN_R``)
        on every river course, at the same profile point of every copy
        (symmetric, like the bridges), so :meth:`place_offshore` finds open
        water for its offshore fields by design: rivers alone are 3-3.8
        tiles wide, far too narrow.  A basin is centred on a whole tile
        corner of copy 0, turned exactly as :meth:`place_offshore` turns a
        field (so a field fits every copy); its point is the first one from
        the course head whose basin keeps clear of the starts (no nearer
        than the river banks may come), ``hub_keep`` from the map centre
        (the ring island, the plant's hub), off the map edge and
        ``OFFSHORE_BASIN_BRIDGE_KEEP`` from the crossings planned along the
        courses (:meth:`place_river_bridges`; a crossing over the ring
        channel moves round the ring by itself); none if no point suits
        every copy.  No deck (:meth:`span_at`) or link bridge
        (:meth:`_carve_v2`) is laid over the 8x8 box of a basin
        (``_basin_core``).
        Network water (``keep_water``); no draws.  The centres are kept in
        ``offshore_basins`` (tried first by :meth:`place_offshore`)."""
        self.offshore_basins: List[Tuple[int, int]] = []
        spokes = self.river_spokes
        if not spokes or not all(spokes):
            return
        n, c = self.n, self.n / 2.0
        R = OFFSHORE_BASIN_R
        half = self.river_width() / 2.0
        exact = _point_mirrored(self.np)
        k = len(spokes) // 2 if self.layout == "bands" else len(spokes)
        short = min(len(p) for p in spokes)
        i0 = int(4 * self.river_width())
        crossings = [[p[i0 + int((short - i0) * f)] for f in RIVER_BRIDGE_FRACS
                      if i0 + int((short - i0) * f) < short] for p in spokes]
        lobe = max(1, int(R))             # side discs half a radius along the course
        keep_b = R + OFFSHORE_BASIN_BRIDGE_KEEP
        keep_s = RIVER_START_CLEAR - half + R

        def copies(x0: float, y0: float) -> List[Tuple[int, int]]:
            X0, Y0 = int(round(x0)), int(round(y0))
            out = []
            for j in range(k):
                dx, dy = self._rot(X0 - c, Y0 - c, j, k, exact)
                out.append((int(round(c + dx)), int(round(c + dy))))
            return out

        for idx in range(lobe, short - lobe):
            cents = []
            for g in range(0, len(spokes), k):
                cents += copies(*spokes[g][idx])
            if all(6 <= x <= n - 6 and 6 <= y <= n - 6
                   and math.hypot(x - c, y - c) >= hub_keep + R
                   and self._start_clear(x, y, keep_s)
                   and all(math.hypot(x - u, y - v) >= keep_b for cr in crossings for u, v in cr)
                   for x, y in cents):
                break
        else:
            return
        self.offshore_basins = cents
        core = self._basin_core = bytearray(n * n)
        r = OFFSHORE_SHORE + 1
        for x, y in cents:
            for yy in range(y - r, y + r):
                for xx in range(x - r, x + r):
                    core[yy * n + xx] = 1
        for (x, y), pts in zip(cents, spokes):
            self._stamp(x, y, R)
            for j in (idx - lobe, idx + lobe):          # an oval lagoon along the course
                self._stamp(pts[j][0], pts[j][1], R * 0.6)

    def _bands(self, half: float, need: float, amp: float) -> List[List[Tuple[float, float]]]:
        """The "bands" rivers, as half-courses from each river's middle
        outwards (bridge planning works along them like spokes)."""
        n, c = self.n, self.n / 2.0
        sx, sy = self.start_centre(0)
        ux, uy = c - sx, c - sy
        L = math.hypot(ux, uy)
        ux, uy = ux / L, uy / L
        if self.np in (1, 2):
            # two parallel rivers across the players' axis (point mirrors)
            d = max(12.0, self.lrand.uniform(0.6, 1.0) * (L - need - amp))
            k, exact = 2, True
            ox, oy = sx + ux * (L - d), sy + uy * (L - d)
        else:
            # one river across every corner / in front of every start
            d = L - need - amp - 1.0
            k, exact = (4, True) if self.np == 4 else (self.np, False)
            ox, oy = c - ux * d, c - uy * d
        vx, vy = -uy, ux
        out: List[List[Tuple[float, float]]] = []
        for sgn in (1, -1):
            fr = self._frames(ox, oy, vx * sgn, vy * sgn, k, exact)
            out += self._course(fr, 0.0, n * 1.0, half, need, amp,
                                rr=random.Random(f"wasteland-bands:{self.m.seed}:{n}:{self.np}"))
        return out

    # -- "lakes" (generator 4) -----------------------------------------------
    def _inland_ring_radius(self) -> float:
        return max(max(8.0, 0.08 * self.n) + SEA_HALF,
                   (7.0 + SEA_HALF + 8.0) / math.sin(math.pi / max(2, self.np)))

    def _fat_spine(self, pts, rmax: float, rmin: float = SEA_HALF) -> None:
        """Great-lake water as a union of discs along ``pts``: each disc as
        large as allowed (<= ``rmax``, ``SEA_START_CLEAR`` from every start);
        discs smaller than ``rmin`` are left out, so every tile of the lake
        lies in a disc of radius >= ``rmin`` (nothing shoots across)."""
        for x, y in pts:
            r = min(rmax, self.dist_to_starts(x, y) - SEA_START_CLEAR)
            if r >= rmin:
                self._stamp(x, y, r)

    def add_lakes(self) -> None:
        """Water "lakes": great lakes (``keep_water``, deep: no bridge, no
        ford, too wide to shoot across) and every player joined by land.
        "seas": a fat lake midway between every two neighbours, inland or as
        a bay of the map edge (then the way round is through the centre);
        "great": one great lake at the centre (no plant); "inland_ring": an
        annulus of water round the centre with one isthmus per player."""
        lay = self.pick_layout()
        n, c = self.n, self.n / 2.0
        rr = self.rrng
        self._dry_homes()
        k, exact, a0 = self._sym()
        if lay == "seas":
            if self.np in (1, 2):
                sx, sy = self.start_centre(0)
                k, a0 = 2, math.atan2(sy - c, sx - c) + math.pi / 2
            bay = rr.random() < 0.5
            rmax = SEA_HALF + rr.uniform(0.0, 3.0)
            shore = 6.0
            if self.generator >= 8 and n >= 96:
                # section 109: no bay, but room for a way along the map edge
                bay, shore = False, 8.0
                rmax = min(rmax, SEA_HALF + 0.03 * (n - 96))
            wob = rr.uniform(0, 2 * math.pi)
            # inner tips: >= 8 tiles of land between neighbouring tips and a
            # hub for the plant
            ra = (2 * (rmax + 2.0) + 8.0) / (2 * math.sin(math.pi / max(k, 2)))
            ra = max(ra, rmax + 2.0 + 9.0)
            if n / 2.0 - rmax - shore < ra + 6.0:
                bay = True
            rb = n * 0.75 if bay else n / 2.0 - rmax - shore
            snap = (bytes(self.t), bytes(self.keep_water))
            whole = False
            for _retry in range(6):
                for ox, oy, ux, uy in self._frames(c, c, math.cos(a0), math.sin(a0), k, exact):
                    s = ra
                    pts = []
                    while s <= rb:
                        off = 2.0 * math.sin(s / (0.2 * n) * 2 * math.pi + wob)
                        pts.append((ox + ux * s - uy * off, oy + uy * s + ux * off))
                        s += SEA_STEP
                    self._fat_spine(pts, rmax)
                if self._land_whole():
                    whole = True
                    break
                self.t[:] = snap[0]
                self.keep_water[:] = snap[1]
                ra += 4.0
            if not whole:          # (never seen in the sweeps)
                lay = self.layout = "great"
        if lay == "great":
            dmin = min(math.hypot(self.start_centre(p)[0] - c, self.start_centre(p)[1] - c)
                       for p in range(self.np))
            R = max(SEA_HALF, min(0.2 * n, dmin - SEA_START_CLEAR - 2))
            ph = rr.uniform(0, 2 * math.pi)
            # a disc and k lobes (a k-fold wobble), every one a fat disc
            r2 = max(SEA_HALF, 0.55 * R)
            lobes = [(c + math.cos(a) * (1.1 * R - r2), c + math.sin(a) * (1.1 * R - r2))
                     for a in ((math.pi / 2 - ph + 2 * math.pi * j) / k for j in range(k))]
            self._fat_spine([(c, c)], R)
            self._fat_spine(lobes, r2)
            self._great_r = R
            self.has_plant_spot = False
            self._land_whole()
        elif lay == "inland_ring":
            r_ring = self._inland_ring_radius()
            gap = rr.uniform(4.0, 7.0)           # isthmus half-width
            starts = [math.atan2(self.start_centre(p)[1] - c, self.start_centre(p)[0] - c)
                      for p in range(self.np)]
            steps = int(2 * math.pi * r_ring / SEA_STEP) + 1
            for s in range(steps):
                a = 2 * math.pi * s / steps
                if any(abs(r_ring * math.sin(_angdiff(a, b))) < gap + SEA_HALF
                       and abs(_angdiff(a, b)) < math.pi / 2 for b in starts):
                    continue
                self._fat_spine([(c + math.cos(a) * r_ring, c + math.sin(a) * r_ring)], SEA_HALF)
            self._land_whole()
        if self.generator >= 4:
            self.add_lake_rivers()
        self._fill_shoals()
        self._no_mountain_banks()
        if self.generator >= 7:
            self._channel_lakes()

    def _land_cut_key(self) -> Tuple[int, int]:
        """(land areas of 30+ tiles, 1 if every start shares one) with all
        water a wall: a channel must not change it."""
        comp_of, sizes = self._label(_DRY_LUT)
        st = {comp_of[self.idx(int(sx), int(sy))]
              for sx, sy in (self.start_centre(p) for p in range(self.np))}
        return sum(k >= 30 for k in sizes), 1 if len(st) == 1 and -1 not in st else 0

    def _channel_lakes(self) -> None:
        """Section 68 ("lakes", generator 7): ponds smaller than
        ``LAKE_POND_MAX`` tiles dry up, then every other lake is joined to the
        largest by the cheapest water channel (``LAKE_CHANNEL_R``, network
        water: ``keep_water``) that cuts no land apart - every start keeps one
        land area and no land area of 30+ tiles is cut off; a channel that
        would is tried elsewhere (``LAKE_CHANNEL_TRIES``), else that lake is
        left to the shallow fords of :meth:`join_lake_water`.  Channels keep
        ``LAKE_CHANNEL_START_KEEP`` tiles from every start and off the map
        edge.  Not symmetric by design."""
        n, t, kw = self.n, self.t, self.keep_water
        N = n * n
        for c in self.components(lambda tt: tt == WATER):
            if len(c) < LAKE_POND_MAX and not any(kw[i] for i in c):
                for i in c:
                    t[i] = DIRT
        starts = [self.start_centre(p) for p in range(self.np)]
        keep2 = LAKE_CHANNEL_START_KEEP ** 2
        cost = [0] * N
        for i in range(N):
            x, y = i % n, i // n
            if not (2 <= x < n - 2 and 2 <= y < n - 2):
                continue
            if min((x + 0.5 - a) ** 2 + (y + 0.5 - b) ** 2 for a, b in starts) <= keep2:
                continue
            cost[i] = 8 if t[i] == MOUNTAIN else 2
        key0 = self._land_cut_key()
        skip = set()
        far = 1 << 30
        while True:
            bodies = sorted(self.components(lambda tt: tt == WATER), key=lambda c: (-len(c), c[0]))
            if len(bodies) <= 1:
                return
            body_of = [-1] * N
            for k, c in enumerate(bodies):
                for i in c:
                    body_of[i] = k
            targets = {k for k in range(1, len(bodies)) if bodies[k][0] not in skip}
            if not targets:
                return
            wanted = bytearray(N)
            for k in targets:
                for i in bodies[k]:
                    wanted[i] = 1
            # (where a channel may run; 0: water, the map edge, round a start, banned)
            walk = [0 if tt == WATER else k for tt, k in zip(t, cost)]
            done = False
            last = None
            first = None
            for _try in range(LAKE_CHANNEL_TRIES):
                dist = [far] * N
                for i in bodies[0]:
                    dist[i] = 0
                prev = {}
                # nearest first, equally near ones by index; from the shore only (tiles
                # inside the lake lead nowhere).  A step costs less than 16
                ring: List[List[int]] = [[] for _ in range(16)]
                ring[0] = [i for i in bodies[0] if i < n or i >= N - n
                           or not t[i - 1] == t[i + 1] == t[i - n] == t[i + n] == WATER]
                hit = None
                d = idle = 0
                while hit is None and idle < 16:
                    cur = ring[d & 15]
                    ring[d & 15] = []
                    idle = 0 if cur else idle + 1
                    for i in sorted(cur):
                        if d > dist[i]:
                            continue
                        if d > 0:       # (never at the map edge: no cost there)
                            got = [j for j in (i - 1, i + 1, i - n, i + n) if wanted[j]]
                            if got:
                                hit = (i, body_of[got[0]])
                                break
                        for j in (i - 1, i + 1, i - n, i + n):
                            if not 0 <= j < N or not walk[j]:
                                continue    # (round the map edge: walk is 0 there too)
                            nd = d + walk[j]
                            if nd < dist[j]:
                                dist[j] = nd
                                prev[j] = i
                                ring[nd & 15].append(j)
                    d += 1
                if hit is None:
                    break
                last = hit[1]
                path = []
                i = hit[0]
                while i in prev:
                    path.append(i)
                    i = prev[i]
                if first is None:
                    first = (list(path), last)
                snap = (bytes(t), bytes(kw))
                self._dig_channel(path, cost)
                if self._land_cut_key() == key0:
                    done = True
                    break
                t[:] = snap[0]
                kw[:] = snap[1]
                # try round it: ban the middle of this channel
                L = len(path)
                for i in path[L // 3:max(L // 3 + 1, 2 * L // 3)]:
                    walk[i] = 0
            if not done:
                if first is None:
                    return
                # every way cuts the land: dig the shortest anyway and plan a
                # bridge over its middle (built with the other crossings,
                # :meth:`place_channel_bridges`; high, ships pass under)
                path, _tgt = first
                self._dig_channel(path, cost)
                L = len(path)
                plan = []
                for k in sorted(range(1, L - 1), key=lambda k: abs(k - L // 2)):
                    a, b = path[max(0, k - 2)], path[min(L - 1, k + 2)]
                    dx, dy = b % n - a % n, b // n - a // n
                    plan.append((path[k] % n, path[k] // n, abs(dy) > abs(dx)))
                self._channel_crossings.append(plan)

    def _dig_channel(self, path, cost) -> None:
        """Turn the discs (``LAKE_CHANNEL_R``) along ``path`` into network water."""
        n, t, kw, r = self.n, self.t, self.keep_water, LAKE_CHANNEL_R
        for i in path:
            cx, cy = i % n + 0.5, i // n + 0.5
            for yy in range(max(0, int(cy - r) - 1), min(n, int(cy + r) + 2)):
                for xx in range(max(0, int(cx - r) - 1), min(n, int(cx + r) + 2)):
                    j = yy * n + xx
                    if cost[j] and (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r:
                        t[j] = WATER
                        kw[j] = 1

    def place_channel_bridges(self) -> None:
        """Section 68: a bridge over every channel that had to cut the land
        (the first planned point, nearest the channel middle, where a deck
        fits; the land stays joined by it)."""
        for plan in self._channel_crossings:
            for x, y, horizontal in plan:
                sp = self.span_at(x, y, horizontal)
                if sp is None:
                    continue
                tiles, e0, e1 = sp
                lane = self._parallel(tiles, e0, e1, horizontal)
                self._build_bridge(tiles, e0, e1, horizontal, "river", lane=lane)
                break

    def label_regions(self, drown: bool = False) -> List[int]:
        """Label the land areas (every tile but the deep water, 4-connected)
        into ``region`` (-1 = deep water); ``drown``: areas without a start
        smaller than ``ISLAND_MIN_AREA`` become deep water.  Returns the
        size of every area."""
        n, kw, t = self.n, self.keep_water, self.t
        reg = [-1] * (n * n)
        sizes: List[int] = []
        for s0 in range(n * n):
            if kw[s0] or reg[s0] >= 0:
                continue
            ci = len(sizes)
            reg[s0] = ci
            st = [s0]
            cnt = 0
            while st:
                i = st.pop()
                cnt += 1
                x, y = i % n, i // n
                for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0),
                              (i + n, y < n - 1)):
                    if ok and not kw[j] and reg[j] < 0:
                        reg[j] = ci
                        st.append(j)
            sizes.append(cnt)
        if drown:
            home = set(self._start_regions(reg))
            for i in range(n * n):
                ci = reg[i]
                if ci >= 0 and ci not in home and sizes[ci] < ISLAND_MIN_AREA:
                    t[i] = WATER
                    kw[i] = 1
                    reg[i] = -1
        self.region = reg
        return sizes

    def _start_regions(self, reg: List[int]) -> List[int]:
        return [reg[self.idx(int(sx), int(sy))]
                for sx, sy in (self.start_centre(p) for p in range(self.np))]

    def _land_whole(self) -> bool:
        """Lakes: every start in one land area and no other area of
        ``ISLAND_MIN_AREA`` tiles or more (the smaller ones drown); False
        (nothing changed) if not."""
        sizes = self.label_regions()
        reg = self.region
        st = set(self._start_regions(reg))
        if len(st) != 1 or -1 in st:
            return False
        main = next(iter(st))
        if any(ci != main and v >= ISLAND_MIN_AREA for ci, v in enumerate(sizes)):
            return False
        n = self.n
        for i in range(n * n):
            if reg[i] >= 0 and reg[i] != main:
                self.t[i] = WATER
                self.keep_water[i] = 1
                reg[i] = -1
        return True

    def _fill_shoals(self) -> None:
        """Shallow (noise) water touching the deep water becomes land: clean
        fat shores, no narrow inlet to shoot across.  Never makes land within
        ``SEA_HALF`` of a separating curve (all deep water there)."""
        t, kw = self.t, self.keep_water
        for comp in self.components(lambda tt: tt == WATER):
            if any(kw[i] for i in comp) and not all(kw[i] for i in comp):
                for i in comp:
                    if not kw[i]:
                        t[i] = DIRT

    # -- rivers on "lakes" (generator 4, section 48) --------------------------
    def add_lake_rivers(self) -> None:
        """Rivers on "lakes": narrow like High water's (``river_width``),
        bridged by ordinary "river" bridges (:meth:`place_lake_river_bridges`)
        and as symmetric as the starts.  "great" / "inland_ring": one river
        midway between every two neighbouring players (1-2 players: towards
        the two empty corners) from the great lake / the ring of lakes out
        past the map edge; "seas": High water's "bands" (a river across the
        land in front of every start, through the seas in its way).  ``deepw``
        keeps the great lakes alone (deep: never bridged, forded or dried);
        ``keep_water`` holds the rivers too.  A river never completes a land
        cut between two starts: while they are not joined by land with every
        bridge down, a dry gap is cut into every copy at the same point
        (:meth:`_lake_river_gaps`); if that never joins them (not seen in
        the sweeps) the map keeps no rivers.  Own stream (the main, river
        and layout streams draw as before)."""
        n, c = self.n, self.n / 2.0
        self.deepw = bytearray(self.keep_water)
        half = self.river_width() / 2.0
        if self.np in (1, 2):
            sx, sy = self.start_centre(0)
            k, exact, a0 = 2, True, math.atan2(sy - c, sx - c) + math.pi / 2
        else:
            k, exact, a0 = self._sym()
        need = RIVER_START_CLEAR + half
        snap = (bytes(self.t), bytes(self.keep_water))
        amp = min(n * 0.07, 10.0)
        # "seas": a straight river if the meandering one leaves no reach
        # long enough for a bridge (a ring of starts with bays)
        amps = (LAKE_BAND_AMP, 0.0) if self.layout == "seas" else (1.0,)
        for band_amp in amps:
            if self.layout == "seas":
                # High water's "bands": a river across the land in front of
                # every start (1-2 players: two parallel ones across the
                # players' axis), through the seas in its way; as
                # half-courses from the middle (in front of the player)
                # outwards.  A gap, if needed, goes to the middle first.
                out = self._bands(half, need, amp * band_amp)
                kk = len(out) // 2
                groups = [out[:kk], out[kk:]]
                # the first gap: where the outward half of the river (every
                # copy) first meets deep water, right at that shore (the
                # river in front of the start keeps its longest reach), else
                # in the middle
                L0 = min((len(p) for p in groups[0]), default=0)
                e = next((i for i in range(L0) if any(
                    self.deepw[self.idx(int(pts[i][0]), int(pts[i][1]))]
                    for pts in groups[0] if 0 <= pts[i][0] < n and 0 <= pts[i][1] < n)), None)
                w = int(LAKE_GAP_LEN * 2)
                first = [(0, e - 1 - w)] if e is not None and e - 1 - w >= 0 else [(0, 0), (1, 0)]
                fracs = [first] + [[(0, f), (1, f)] for f in LAKE_GAP_FRACS]
            else:
                s0 = (0.7 * self._great_r if self.layout == "great"
                      else self._inland_ring_radius())
                rr = random.Random(f"wasteland-lake-rivers:{self.m.seed}:{n}:{self.np}")
                fr = self._frames(c, c, math.cos(a0), math.sin(a0), k, exact)
                groups = [self._course(fr, s0, n * 0.75, half, need, amp, rr=rr)]
                fracs = [[(0, f)] for f in LAKE_GAP_FRACS]
            if self._lake_river_gaps(groups, half, fracs) and (
                    band_amp == amps[-1] or any(self._lake_reaches(g) for g in groups)):
                self.lake_courses = groups
                self.river_spokes = [pts for g in groups for pts in g]
                return
            self.t[:] = snap[0]             # (the last resort: no rivers;
            self.keep_water[:] = snap[1]    # never seen in the sweeps)

    def _starts_joined(self) -> bool:
        """Every start in one land area between the ``keep_water`` (lakes
        and rivers: every bridge down, no ford)."""
        self.label_regions()
        st = set(self._start_regions(self.region))
        return len(st) == 1 and -1 not in st

    def _lake_river_gaps(self, groups, half: float, plan) -> bool:
        """Cut dry gaps into the rivers (``groups`` of symmetric copies) until
        every start is joined by land; True once they are.  ``plan``: the
        gaps tried in turn (each step a list of ``(group, where)``: a float
        is a share of the group's shortest copy, an int a profile point;
        every copy of the group at that same point).  A gap dries the river
        water (never the deep water)
        within ``half + 0.6`` of the points ``LAKE_GAP_LEN`` tiles along the
        river either side (a dry ford about 5-6 tiles long, bank to bank)."""
        if self._starts_joined():
            return True
        n, t, kw, dw = self.n, self.t, self.keep_water, self.deepw
        w = int(LAKE_GAP_LEN * 2)            # profile points are 0.5 tiles apart
        r = half + 0.6
        for step in plan:
            for gi, where in step:
                courses = groups[gi]
                L = min((len(p) for p in courses), default=0)
                g = where if isinstance(where, int) else int(L * where)
                for pts in courses:
                    for x, y in pts[max(0, g - w):g + w + 1]:
                        for yy in range(max(0, int(y - r) - 1), min(n, int(y + r) + 2)):
                            for xx in range(max(0, int(x - r) - 1), min(n, int(x + r) + 2)):
                                i = yy * n + xx
                                if (kw[i] and not dw[i] and
                                        (xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= r * r):
                                    kw[i] = 0
                                    t[i] = DIRT
            self.lake_gaps += 1
            if self._starts_joined():
                return True
        return False

    def _lake_reaches(self, courses) -> List[Tuple[int, int]]:
        """The reaches ``[a, b)`` (profile point indices) of the river copies
        ``courses`` where the point of every copy is river water at least
        ``LAKE_BRIDGE_DEEP_KEEP`` tiles (Chebyshev) from deep water, at
        least ``LAKE_BRIDGE_MIN`` tiles long."""
        n, t, kw, dw = self.n, self.t, self.keep_water, self.deepw
        r = LAKE_BRIDGE_DEEP_KEEP
        L = min((len(p) for p in courses), default=0)
        ok = []
        for i in range(L):
            good = True
            for pts in courses:
                x, y = int(math.floor(pts[i][0])), int(math.floor(pts[i][1]))
                if not (r <= x < n - r and r <= y < n - r):
                    good = False
                    break
                j = y * n + x
                if t[j] != WATER or not kw[j] or any(
                        dw[yy * n + xx] for yy in range(y - r, y + r + 1)
                        for xx in range(x - r, x + r + 1)):
                    good = False
                    break
            ok.append(good)
        out = []
        i = 0
        while i < L:
            if not ok[i]:
                i += 1
                continue
            a = i
            while i < L and ok[i]:
                i += 1
            if (i - a) * 0.5 >= LAKE_BRIDGE_MIN:
                out.append((a, i))
        return out

    def place_lake_river_bridges(self) -> None:
        """"lakes": planned crossings of the rivers (:meth:`add_lake_rivers`),
        built all or nothing per symmetry group like High water's
        (:meth:`_build_bridge_groups`; no deck touches the deep water).  A
        river is split into reaches of profile points that are river water
        on every copy, ``LAKE_BRIDGE_DEEP_KEEP`` tiles from the deep water
        (not in a lake or a gap); a reach of ``LAKE_BRIDGE_MIN`` tiles gets a
        crossing at its middle, one of ``LAKE_BRIDGE_TWO`` tiles two (at a
        quarter and three quarters)."""
        groups = []
        for courses in self.lake_courses:
            for a, b in self._lake_reaches(courses):
                ln = (b - a) * 0.5          # (profile points are 0.5 tiles apart)
                for fr in ((0.5,) if ln < LAKE_BRIDGE_TWO else (0.25, 0.75)):
                    tries = []
                    for d in (0, 2, -2, 4, -4, 6, -6):
                        idx = a + int((b - a) * fr) + d
                        if not a <= idx < b:
                            continue
                        cand = []
                        for pts in courses:
                            x, y = pts[idx]
                            x2, y2 = pts[min(len(pts) - 1, idx + 4)]
                            x1, y1 = pts[max(0, idx - 4)]
                            dx, dy = x2 - x1, y2 - y1
                            ln2 = math.hypot(dx, dy) or 1.0
                            cand.append((x, y, abs(dy) >= abs(dx), (dx / ln2, dy / ln2)))
                        tries.append(cand)
                    groups.append(tries)
        self._build_bridge_groups(groups)

    # -- "islands" (generator 4) ---------------------------------------------
    def add_islands(self) -> None:
        """Water "islands": one island per player, separated by channels of
        deep water ``2 SEA_HALF`` wide (union of discs along symmetric
        curves, so any two islands are >= ``ISLAND_GAP`` apart).  "split"
        (1-2 players): one channel across the players' axis; "quad": 4
        channels to the edge midpoints round a central island; "cross": the
        same into a central sea; "sectors" (ring of starts): a channel
        between every two neighbours round a central island; "star": the
        same into a central sea.  The central island holds the plant.  A
        ring of starts gets a round world (the corners are ocean), a corner
        layout sometimes an ocean along the map edges; neutral areas smaller
        than ``ISLAND_MIN_AREA`` drown."""
        lay = self.pick_layout()
        n, c = self.n, self.n / 2.0
        rr = self.rrng
        self._dry_homes()
        k, exact, a0 = self._sym()
        need = HOME_DRY + 0.5 + SEA_HALF
        amp = n * 0.035
        centre_isl = lay in ("quad", "sectors")
        if lay == "split":
            sx, sy = self.start_centre(0)
            ux, uy = c - sx, c - sy
            L = math.hypot(ux, uy)
            fr = self._frames(c, c, -uy / L, ux / L, 2, True)[:1]
            self._course(fr, -n * 0.75, n * 0.75, SEA_HALF, need, amp, step=SEA_STEP, odd=True,
                         force=True)
        else:
            if centre_isl:
                # room for the plant and a landing outside its radiation
                rad = data.RAD_RADIUS.get(n) or data.RAD_RADIUS[
                    min(data.RAD_RADIUS, key=lambda s: (abs(s - n), s))]
                r_isl = max(rad + 5.0, 0.065 * n)
                r_ring = r_isl + SEA_HALF + 0.5
                steps = int(2 * math.pi * r_ring / SEA_STEP) + 1
                for s in range(steps):
                    a = 2 * math.pi * s / steps
                    self._stamp(c + math.cos(a) * r_ring, c + math.sin(a) * r_ring, SEA_HALF)
                s0 = r_ring
            else:
                s0 = 0.0
                self._stamp(c, c, SEA_HALF + 2.0)
            fr = self._frames(c, c, math.cos(a0), math.sin(a0), k, exact)
            self._course(fr, s0, n * 0.75, SEA_HALF, need, amp, step=SEA_STEP, force=True)
            if centre_isl:
                for y in range(int(c - r_isl) - 1, int(c + r_isl) + 2):
                    for x in range(int(c - r_isl) - 1, int(c + r_isl) + 2):
                        if math.hypot(x + 0.5 - c, y + 0.5 - c) <= r_isl:
                            i = y * n + x
                            self.keep_water[i] = 0
                            if self.t[i] == WATER:
                                self.t[i] = DIRT
                            elif self.t[i] == MOUNTAIN:
                                self.t[i] = ROCK
        self.has_plant_spot = centre_isl
        if not exact:
            # a ring of starts on a square map: the corners go to the ocean,
            # every island has the same shape (round world)
            R_w = c - 2.0
            for y in range(n):
                dy = y + 0.5 - c
                for x in range(n):
                    if (x + 0.5 - c) ** 2 + dy * dy > R_w * R_w:
                        i = y * n + x
                        if not self.protect[i]:
                            self.t[i] = WATER
                            self.keep_water[i] = 1
        # sometimes an ocean along the map edges (corner layouts; k-fold wobble)
        if rr.random() < 0.5 and exact:
            ph = rr.uniform(0, 2 * math.pi)
            w0 = rr.uniform(3.0, 6.0)
            band = int(math.ceil(w0 * 1.5)) + 1
            for y in range(n):
                xs = range(n) if (y < band or y >= n - band) else \
                    list(range(band)) + list(range(n - band, n))
                for x in xs:
                    e = min(x + 0.5, y + 0.5, n - x - 0.5, n - y - 0.5)
                    w = w0 * (1 + 0.5 * math.sin(4 * k * math.atan2(y + 0.5 - c, x + 0.5 - c)
                                                 + ph))
                    if e >= w:
                        continue
                    ds = self.dist_to_starts(x + 0.5, y + 0.5)
                    w *= max(0.0, min(1.0, (ds - SEA_START_CLEAR) / 8.0))
                    if e < w:
                        i = y * n + x
                        if not self.protect[i]:
                            self.t[i] = WATER
                            self.keep_water[i] = 1
        self.label_regions(drown=True)
        self.centre_region = self.region[self.idx(int(c), int(c))] if centre_isl else -1
        self._fill_shoals()
        self._no_mountain_banks()

    def region_anchors(self) -> List[int]:
        """Connectivity seeds: every start, and on "islands" the biggest
        passable patch of every island without a start (lakes: start 0
        only, the other starts are joined to it by ground)."""
        n = self.n
        seeds = [self.idx(sx + 1, sy + 1) for sx, sy in self.m.start_positions]
        if self.water != "islands":
            return seeds[:1]
        reg = self.region
        have = {reg[i] for i in seeds}
        comp_of, sizes = self._label(_PASSABLE_LUT)
        best: Dict[int, int] = {}
        for i in range(n * n):
            ci, ri = comp_of[i], reg[i]
            if ci < 0 or ri < 0 or ri in have:
                continue
            if ri not in best or sizes[comp_of[best[ri]]] < sizes[ci]:
                best[ri] = i
        return seeds + [best[r] for r in sorted(best)]

    def _connect_regions(self) -> None:
        """:meth:`_connect_all` for "lakes" / "islands": the deep water is a
        wall (``_deep_wall``); every island is seeded from its anchors
        (:meth:`region_anchors`), so a target is joined on its own island;
        on "lakes" every start is joined by ground (no bridge on the way)."""
        self._net_ford_ok = False
        self._connect_home_fields()
        n = self.n
        comps = self.components(lambda tt: tt in PASSABLE_TILES)
        reached = bytearray(n * n)
        self.anchors = self.region_anchors()
        if self.deepw is not None:
            # "lakes" with rivers: their bridges stand already, so join every
            # start to start 0 by ground with every bridge down first
            nb = bytearray(n * n)
            self._flood_reached(nb, self.anchors, _PASSABLE_NB_LUT)
            for (px, py) in self.m.start_positions[1:]:
                i = self.idx(px + 1, py + 1)
                if nb[i]:
                    continue
                self._home_mode = True
                path = self._carve_path(nb, [i])
                self._home_mode = False
                self.drop_broken_ruins()
                self._flood_reached(nb, path + [i], _PASSABLE_NB_LUT)
        self._flood_reached(reached, self.anchors)
        todo: List[List[int]] = [[i] for i in self._targets()]
        order = sorted(range(len(comps)), key=lambda ci: (-len(comps[ci]), ci))
        todo += [comps[ci] for ci in order if len(comps[ci]) >= _POCKET_MIN]
        nst = len(self.m.start_positions) - 1
        self.unreached = 0
        for kk, sources in enumerate(todo):
            if reached[sources[0]]:
                continue
            self._home_mode = self.water == "lakes" and kk < nst
            path = self._carve_path(reached, sources)
            self._home_mode = False
            if not path:
                self.unreached += 1
            self.drop_broken_ruins()
            self._flood_reached(reached, path)

    # -- section 67: one water body on "lakes" (generator 6) -----------------
    def join_lake_water(self) -> None:
        """Water "lakes": every water tile one body for ships.  Every bridge
        is high (ships pass under), then each separate water body (a sea, a
        river cut by its dry gap, a pond) is joined to the main one by the
        cheapest shallow ford across the land: ``GameMap.shallow`` tiles stay
        land for ground units (no land cut, no bridge to lose) and are water
        for ships.  Fords never touch a start area, an oil field, a landmark,
        a railway, a plateau or a ramp; a body no ford can reach (walled in
        by mountains, not seen in the sweeps) dries up."""
        import heapq
        m, n = self.m, self.n
        N = n * n
        for b in m.bridges:
            b.high = True
        tiles = m.tiles
        ship = bytearray(N)
        for i in range(N):
            tt = tiles[i]
            if tt == WATER or (tt == BRIDGE and m._bridge_of[i] >= 0):
                ship[i] = 1
        comp = [0] * N
        sizes = [0]
        for s0 in range(N):
            if not ship[s0] or comp[s0]:
                continue
            lab = len(sizes)
            comp[s0] = lab
            st = [s0]
            cnt = 0
            while st:
                i = st.pop()
                cnt += 1
                x, y = i % n, i // n
                for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
                    if ok and ship[j] and not comp[j]:
                        comp[j] = lab
                        st.append(j)
            sizes.append(cnt)
        # a deck over dry land (no water under it) is no water body
        wet = set(comp[i] for i in range(N) if ship[i] and tiles[i] == WATER)
        for i in range(N):
            if ship[i] and comp[i] not in wet:
                ship[i] = 0
                comp[i] = 0
        if len(wet) <= 1:
            return
        main = max(wet, key=lambda c: (sizes[c], -c))
        starts = [self.start_centre(p) for p in range(self.np)]
        okt = (SAND, DIRT, ROCK, ROAD, RUBBLE)
        # ford cost per tile and tier: 0 = never.  Tier 0 keeps off railways,
        # plateaus and ramps; tier 1 crosses them (dearer); tier 2 also comes
        # closer to the starts
        base = [0] * N
        dear = [0] * N
        near = [0] * N
        keep_far, keep_near = SHALLOW_START_KEEP ** 2, SHALLOW_START_NEAR ** 2
        blocked = bytearray(N)
        # (and a margin: tall scenery reaches up to three tiles north)
        for r in list(m.ruins) + list(m.landmarks):
            for y in range(max(0, r.ty - 3), min(n, r.ty + r.h + 1)):
                for x in range(max(0, r.tx - 1), min(n, r.tx + r.w + 1)):
                    blocked[y * n + x] = 1
        for i in range(N):
            if (tiles[i] not in okt or blocked[i] or m._field_of[i] >= 0
                    or m._landmark_of[i] >= 0):
                continue
            x, y = i % n + 0.5, i // n + 0.5
            d2 = min((x - a) ** 2 + (y - b) ** 2 for a, b in starts)
            if d2 <= keep_near:
                continue
            c = 3 if tiles[i] == ROAD else 2
            rough = bool(m.rail[i] or m.levels[i] or m.ramps[i])
            if d2 > keep_far and not rough:
                base[i] = c
            if d2 > keep_far:
                dear[i] = c + (10 if rough else 0)
            near[i] = c + (10 if rough else 0) + (0 if d2 > keep_far else 20)
        tiers = (base, dear, near)
        shallow = m.shallow

        def neigh(i):
            x, y = i % n, i // n
            if x > 0:
                yield i - 1
            if x < n - 1:
                yield i + 1
            if y > 0:
                yield i - n
            if y < n - 1:
                yield i + n

        nbody = len(wet)
        while True:
            # the water ships reach from the main body (fords included)
            reach = bytearray(N)
            joined = set()
            st = [i for i in range(N) if comp[i] == main]
            for i in st:
                reach[i] = 1
            while st:
                i = st.pop()
                if ship[i]:
                    joined.add(comp[i])
                for j in neigh(i):
                    if not reach[j] and (ship[j] or shallow[j]):
                        reach[j] = 1
                        st.append(j)
            if len(joined) >= nbody:
                break
            # Dijkstra from there over allowed land to the first tile
            # touching another body
            seeds = [i for i in range(N) if reach[i]]
            hit = None
            for cost in tiers:
                dist = {i: 0 for i in seeds}
                prev = {}
                pq = [(0, i) for i in seeds]
                heapq.heapify(pq)
                while pq:
                    d, i = heapq.heappop(pq)
                    if d > dist.get(i, 1 << 30):
                        continue
                    if d > 0:
                        other = next((comp[j] for j in neigh(i)
                                      if ship[j] and comp[j] not in joined), None)
                        if other is not None:
                            hit = (i, other)
                            break
                    for j in neigh(i):
                        cj = cost[j]
                        if not cj or reach[j]:
                            continue
                        nd = d + cj
                        if nd < dist.get(j, 1 << 30):
                            dist[j] = nd
                            prev[j] = i
                            heapq.heappush(pq, (nd, j))
                if hit is not None:
                    break
            if hit is None:
                # the rest cannot be reached: dry it up
                for i in range(N):
                    if ship[i] and comp[i] not in joined and tiles[i] == WATER:
                        tiles[i] = DIRT
                        m.deep[i] = 0
                        ship[i] = 0
                break
            i = hit[0]
            path = []
            while i in prev:
                path.append(i)
                i = prev[i]
            for i in path:
                shallow[i] = 1
            for i in path:                # widen: a ford three tiles wide
                for j in neigh(i):
                    if base[j] and not ship[j]:
                        shallow[j] = 1

    def _store_water(self) -> None:
        """Copy the water layout results onto the map (derived data:
        ``water_layout``, ``deep``, and on "islands" ``island_of`` and
        ``islands``)."""
        m, n, t = self.m, self.n, self.t
        m.water_layout = self.layout
        m.deep = bytearray(n * n)
        m.island_of = None
        m.islands = []
        if self.generator < 4 or self.water == "normal":
            return
        kw = self.deep_mask()
        for i in range(n * n):
            if kw[i] and t[i] == WATER:
                m.deep[i] = 1
        if self.water != "islands":
            return
        self.label_regions()
        reg = self.region
        ids: Dict[int, int] = {}
        area: List[int] = []
        sx: List[float] = []
        sy: List[float] = []
        isl = [-1] * (n * n)
        for i in range(n * n):
            r = reg[i]
            if r < 0:
                continue
            j = ids.get(r)
            if j is None:
                j = ids[r] = len(area)
                area.append(0)
                sx.append(0.0)
                sy.append(0.0)
            area[j] += 1
            sx[j] += i % n + 0.5
            sy[j] += i // n + 0.5
            if t[i] != WATER:
                isl[i] = j
        starts: List[List[int]] = [[] for _ in area]
        for p, (px, py) in enumerate(m.start_positions):
            j = isl[self.idx(px + 1, py + 1)]
            if j >= 0:
                starts[j].append(p)
        fields: List[List[int]] = [[] for _ in area]
        for f in m.oil_fields:
            x, y = f.tiles[0]
            j = isl[y * n + x]
            if j >= 0:
                fields[j].append(f.id)
        m.island_of = isl
        m.islands = [Island(j, area[j], (sx[j] / area[j], sy[j] / area[j]), starts[j], fields[j])
                     for j in range(len(area))]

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

    def deep_mask(self) -> bytearray:
        """1 = deep water (never bridged, forded or dried): ``deepw`` on
        "lakes" (whose ``keep_water`` holds the rivers too), else
        ``keep_water``."""
        return self.keep_water if self.deepw is None else self.deepw

    def _touches_deep(self, tiles: Sequence[Tuple[int, int]]) -> bool:
        """A tile of ``tiles`` is deep water or 4-next to it ("lakes": no
        bridge deck there)."""
        n, dw = self.n, self.deep_mask()
        for x, y in tiles:
            for xx, yy in ((x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= xx < n and 0 <= yy < n and dw[yy * n + xx]:
                    return True
        return False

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
                and self.t[y * self.n + x] not in (WATER, BRIDGE, MOUNTAIN, RUIN, CLIFF, RAMP))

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
        tiles = [(ax + k * dx, ay + k * dy) for k in range(ln)]
        core = self._basin_core
        if core is not None and any(core[v * n + u] for u, v in tiles):
            return None               # (an offshore basin stays open water)
        return tiles, e0, e1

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
        n = self.n
        free = bytearray(self.t).translate(lut)
        free += bytes(n)                # (a row of zeros, as in components)
        comp_of = [-1] * (n * n)
        sizes: List[int] = []
        start = free.find(1)
        while start >= 0:
            ci = len(sizes)
            comp = [start]
            free[start] = 0
            for i in comp:
                comp_of[i] = ci
                j = i + 1
                if free[j] and j % n:
                    free[j] = 0
                    comp.append(j)
                j = i - 1
                if free[j] and i % n:
                    free[j] = 0
                    comp.append(j)
                j = i + n
                if free[j]:
                    free[j] = 0
                    comp.append(j)
                j = i - n
                if free[j]:
                    free[j] = 0
                    comp.append(j)
            sizes.append(len(comp))
            start = free.find(1, start)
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
        (2 wide where the parallel run fits too); never over deep water
        ("lakes" / "islands")."""
        kw, n = self.keep_water, self.n
        for (x, y), horizontal in self.highway_spans:
            sp = self.span_at(x, y, horizontal)
            if sp is None or not self._leads_somewhere(sp):
                continue
            if self._deep_wall and (any(kw[v * n + u] for u, v in sp[0]) if self.deepw is None
                                    else self._touches_deep(sp[0])):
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
        if self.layout == "ring":         # (generator 4 layouts without a ring)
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
        self._build_bridge_groups(groups)

    def _build_bridge_groups(self, groups) -> None:
        """Build each group of planned crossings (a list of tries, each one
        candidate point per copy) all or nothing: the first try every copy
        of which has a valid span; at the usual length first, then with any
        span up to ``BRIDGE_MAX_LEN``.  On "lakes" no deck touches the deep
        water (:meth:`_touches_deep`)."""
        gap = HIGHWAY_BRIDGE_GAP
        deep = self.deepw is not None
        for tries in groups:
            # every position at the usual length first, then (last resort,
            # still all or nothing) the same positions with any span up to
            # BRIDGE_MAX_LEN
            for cand, longest in ([(cd, None) for cd in tries]
                                  + [(cd, BRIDGE_MAX_LEN) for cd in tries]):
                spans = []
                for x, y, horizontal, along in cand:
                    sp = self._span_near(x, y, horizontal, along, longest)
                    if sp is None or (deep and self._touches_deep(sp[0])):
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
                if deep:
                    lanes = [None if ln is not None and self._touches_deep(ln[0]) else ln
                             for ln in lanes]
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
                gid = self._next_group
                self._next_group += 1
                for (sp, h), ln in zip(spans, lanes):
                    b = self._build_bridge(sp[0], sp[1], sp[2], h, "river", ln if wide else None)
                    b.group = gid
                break

    def _bridge_heights(self) -> None:
        """Decide ``Bridge.high`` for every bridge (derived, draws nothing
        from the map streams): :func:`bridge_default_high` of the kind and
        the span, a symmetry group by its shortest copy (every copy the
        same height, fair).  Generator 4 varies the river crossings one
        tile short of ``HIGH_BRIDGE_SPAN`` (half of them high) from its own
        stream, one draw per group / single bridge in id order."""
        hr = (random.Random(f"wasteland-bridge-height:{self.m.seed}:{self.n}:{self.np}")
              if self.generator >= 4 else None)
        done = set()
        for b in self.bridges:
            if b.group >= 0:
                if b.group in done:
                    continue
                done.add(b.group)
                copies = [c for c in self.bridges if c.group == b.group]
            else:
                copies = [b]
            span = min(c.span for c in copies)
            high = bridge_default_high(b.kind, span)
            if hr is not None:
                r = hr.random()
                if b.kind == "river" and span == HIGH_BRIDGE_SPAN - 1:
                    high = r < 0.5
            for c in copies:
                c.high = high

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
        no_jump = (WATER, BRIDGE, MOUNTAIN, RUIN, RAMP, CLIFF)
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
                if (tj == BRIDGE and home) or tj == CLIFF:
                    continue        # (a carve never opens a plateau rim)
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
                        if self._deep_wall and (
                                any(kw[(y + dy * q) * n + x + dx * q] for q in range(1, k))
                                if self.deepw is None else self._touches_deep(
                                    [(x + dx * q, y + dy * q) for q in range(1, k)])):
                            pass            # (never a bridge over / at deep water)
                        elif self._basin_core is not None and any(
                                self._basin_core[(y + dy * q) * n + x + dx * q]
                                for q in range(1, k)):
                            pass            # (nor over an offshore basin)
                        elif self._abutment_ok(ex, ey):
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
            if not net_fords and self._net_ford_ok and not self._deep_wall and any(kw):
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
        any deck that is no longer valid (defensive).  Generator 8: a deck may also be
        entered from the side, so it stays if that is a way to a field or to open land
        (:meth:`_deck_sides`)."""
        n, t = self.n, self.t
        targets = set()
        for (sx, sy) in self.m.start_positions:
            targets.add(self.idx(sx + 1, sy + 1))
        for f in self.m.oil_fields:
            targets.update(self.idx(x, y) for x, y in f.tiles)
        while self.bridges:
            comp_of, sizes = self._label(_PASSABLE_NB_LUT)
            touching: Dict[int, int] = {}
            holds = {comp_of[i] for i in targets}
            sides: Dict[int, set] = {}
            for b in self.bridges:
                near = {comp_of[self.idx(*e)] for e in b.ends}
                if self.generator >= 8:
                    sides[b.id] = side = {comp_of[i] for i in self._deck_sides(b)} - near
                    near |= side
                for ci in near:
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
                    if (sizes[ci] < _POCKET_MIN and touching[ci] == 1 and ci not in holds
                            and not any(sizes[c] >= _POCKET_MIN or c in holds
                                        for c in sides.get(b.id, ()))):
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

    def _deck_sides(self, b: "Bridge") -> List[int]:
        """The ground tiles along the deck of ``b`` from which one can step onto it (its ends
        apart)."""
        n, t = self.n, self.t
        ends = {self.idx(*e) for e in b.ends}
        near = {y * n + x + d for x, y in b.tiles
                for d, ok in ((-1, x > 0), (1, x < n - 1), (-n, y > 0), (n, y < n - 1)) if ok}
        return sorted(i for i in near - ends if _PASSABLE_NB_LUT[t[i]])

    def _sides_need(self, copies: Sequence["Bridge"]) -> bool:
        """With the decks of ``copies`` gone: does one of them hold the only way to a field, a
        start or open land beside it?"""
        comp_of = sizes = None
        for b in copies:
            side = self._deck_sides(b)
            if side:
                if comp_of is None:
                    comp_of, sizes = self._label(_PASSABLE_LUT)
                    holds = {comp_of[i] for i in self._targets()}
                near = {comp_of[self.idx(*e)] for e in b.ends}
                if any(comp_of[i] not in near and (sizes[comp_of[i]] >= _POCKET_MIN
                                                   or comp_of[i] in holds) for i in side):
                    return True
        return False

    def drop_pointless_bridges(self) -> None:
        """Generator 5: take every bridge off again that crosses water where
        no bridge is needed (section 55).  A bridge stays if, with its deck
        gone, there is no ground path between its two ends (a connectivity
        guarantee may rest on it), or that path is at least
        ``BRIDGE_DETOUR_MULT * span + BRIDGE_DETOUR_SLACK`` tiles and its
        water body has ``BRIDGE_MIN_WATER`` tiles or more.  A symmetry group
        goes only as a whole (every copy pointless with all of them gone:
        fair).  Bridges are judged in id order; taking one off only makes
        the others' detours longer, so the ones kept stay justified.  The
        water stays; ``prune_bridges`` runs again afterwards (an islet that
        lost one of its two bridges)."""
        n, t = self.n, self.t
        wcomp, wsize = self._label(_WATER_SURFACE_LUT)
        self.bridges_dropped = 0
        done = set()
        for b in list(self.bridges):
            if b.id in done:
                continue
            copies = ([c for c in self.bridges if c.group == b.group] if b.group >= 0 else [b])
            done.update(c.id for c in copies)
            for c in copies:
                for x, y in c.tiles:
                    t[y * n + x] = WATER
            pointless = True
            for c in copies:
                (x0, y0), (x1, y1) = c.ends
                limit = BRIDGE_DETOUR_MULT * c.span + BRIDGE_DETOUR_SLACK
                body = wsize[wcomp[self.idx(*c.tiles[0])]]
                d = self.ground_dist(self.idx(x0, y0), [self.idx(x1, y1)],
                                     math.inf if body < BRIDGE_MIN_WATER else limit)
                if d == math.inf or (d > limit and body >= BRIDGE_MIN_WATER):
                    pointless = False
                    break
            if pointless and self.generator >= 8 and self._sides_need(copies):
                pointless = False
            if pointless:
                for c in copies:
                    self.bridges.remove(c)
                self.bridges_dropped += len(copies)
            else:
                for c in copies:
                    for x, y in c.tiles:
                        t[y * n + x] = BRIDGE
        if self.bridges_dropped:
            self.prune_bridges()
        for k, b in enumerate(self.bridges):
            b.id = k

    # ------------------------------------------------------------------------
    # generator 4: plateaus (high ground)
    # ------------------------------------------------------------------------

    def place_plateaus(self) -> None:
        """Stamp plateaus: raised ground (``levels`` 1, sometimes a level-2
        tier on top) ringed by a one-tile CLIFF rim, reached by RAMP tiles
        (2 or 3 ramps, 2-3 tiles wide, on different sides; a level-2 tier
        one ramp from level-1 ground).

        Runs before the cities with its own string-seeded random stream, so
        the noise terrain, the starts and the rivers are those of generator 2.
        Plateaus come in symmetry groups like the mid-map oil fields (a point
        mirror for 1-2 players, exact 90 degree turns for 4, ``np``-fold
        rotations for a ring of starts), all-or-nothing, a level-2 tier on
        every copy or none.  Each keeps ``PLATEAU_START_KEEP`` from every
        start centre and ``PLATEAU_CENTRE_KEEP`` from the map centre, off the
        river network and other plateaus; mountains / lakes under it and its
        foot ring are cleared.  Plateau, rim, foot ring and ramp aprons are
        then ``protect``-ed (cities, highways, bridges, landmarks and
        railways keep off) and ``pkeep`` (3 tiles round it) keeps oil off.

        Invariant (I1): two 8-adjacent passable tiles have the same level
        unless one of them is a RAMP."""
        n = self.n
        self.levels = bytearray(n * n)
        self.ramps = bytearray(n * n)
        self.pkeep = bytearray(n * n)
        rng = random.Random(f"wasteland-plateaus:{self.m.seed}:{n}:{self.np}")
        target = PLATEAU_SHARE.get(self.map_type, 0.06) * n * n
        if self._deep_wall:
            # lakes / islands: the share is of the land; plateaus keep
            # PLATEAU_SEA_KEEP from the deep water (no level-2 shot across)
            target *= (n * n - sum(self.deep_mask())) / float(n * n)
            self._sea_distances()
        self.plateau_groups = 0
        self._reserve_stations()
        exact = max(2, self.np) in (2, 4)
        crowded = self.plateau_crowded = not exact and self.water == "high"
        placed = self._plateau_pass(rng, target, 0, crowded)
        if placed < target * PLATEAU_SPARSE:
            # (high water often leaves little room: a second pass, with its
            # own stream, of small plateaus allowed nearer the river network)
            self.plateau_crowded = True
            rng2 = random.Random(f"wasteland-plateaus-2:{self.m.seed}:{n}:{self.np}")
            self._plateau_pass(rng2, target, placed, True, sparse=True)
            self.plateau_crowded = crowded

    def _plateau_pass(self, rng: random.Random, target: float, placed: int,
                      crowded: bool, sparse: bool = False) -> int:
        """Try plateau groups until ``placed`` (tiles) reaches ``target``;
        returns the new ``placed``.  ``sparse``: the second pass of a sparse
        map (more tries, small plateaus)."""
        n = self.n
        k = max(2, self.np)
        exact = k in (2, 4)
        c = n / 2.0
        tries = PLATEAU_TRIES * (PLATEAU_SPARSE_TRIES if sparse else 1)
        for _try in range(tries):
            if placed >= target:
                break
            R = rng.uniform(4.0, 7.5)
            if sparse:
                R = 3.5 + (R - 4.0) / 3.5      # (3.5 .. 4.5)
            elif crowded:
                R = 4.0 + (R - 4.0) * 0.4      # (small ones between the rivers)
            shape = _Shape(rng, R)
            ang = rng.uniform(0.0, math.tau)
            rad = rng.uniform(0.1, 0.95) * (c - 6)
            cx, cy = c + math.cos(ang) * rad, c + math.sin(ang) * rad
            two = R >= 6.0 and rng.random() < 0.5
            nramp = 2 if R < 5.5 else 3
            ph = rng.uniform(0.0, math.tau)
            angles = [ph + j * math.tau / nramp + rng.uniform(-0.3, 0.3) for j in range(nramp)]
            ph2 = rng.uniform(0.0, math.tau)
            width = 2 if rng.random() < 0.6 else 3
            centres = []
            for j in range(k):
                a = math.tau * j / k
                ca, sa = math.cos(a), math.sin(a)
                centres.append((c + (cx - c) * ca - (cy - c) * sa,
                                c + (cx - c) * sa + (cy - c) * ca, a))
            if min(math.hypot(p[0] - q[0], p[1] - q[1])
                   for i, p in enumerate(centres) for q in centres[i + 1:]) < 3.4 * R + 7:
                continue
            rmax = shape.rout
            if any(not (6 + rmax <= x <= n - 6 - rmax and 6 + rmax <= y <= n - 6 - rmax)
                   or self.dist_to_starts(x, y) < PLATEAU_START_KEEP + rmax
                   or math.hypot(x - c, y - c) < PLATEAU_CENTRE_KEEP
                   or self.pkeep[int(y) * n + int(x)] or self.protect[int(y) * n + int(x)]
                   for x, y, _a in centres):
                continue
            if self.route_mask is not None and self._on_routes(
                    centres, shape.rin * 0.8 if exact else shape.rin - 3.5):
                continue
            plans = self._plateau_plans(shape, cx, cy, centres, angles, width, two, ph2, exact, k)
            if plans is None:
                continue
            for p in plans:
                self._plateau_commit(p)
            placed += sum(len(p.tiles) for p in plans)
            self.plateau_groups += 1
        return placed

    def _on_routes(self, centres, r: float) -> bool:
        """Generator 8: a plateau at one of ``centres`` would cover a corridor or theme ground
        (a cheap test before any planning; ``r``: radius every plan of the shape fills)."""
        n, rm, tk = self.n, self.route_mask, self.theme_keep
        return any(rm[y * n + x] > 1 or tk[y * n + x] for cx, cy, _a in centres
                   for x, y in self._plateau_core(cx, cy, max(r, 0.8)))

    def _reserve_stations(self) -> None:
        """Keep the ground where the stations will go (half way out on every
        railway spoke, see :meth:`place_stations`) free of plateaus: they
        like the same spots, far from every start."""
        n = self.n
        self.station_keep = bytearray(n * n)
        self.lm_exact = _point_mirrored(self.np)
        if self.lm_exact or self.water == "islands":
            return      # (exact copies: a station may go anywhere on the track;
            #            no railways on islands)
        R = int(math.floor(0.5 * (n / 2.0 - 6) + 0.5))
        along, across = STATION_KEEP
        for a in self.rail_angle_sets()[0]:     # (the first choice of spokes)
            poly, (px, py) = self._through(a, R)
            horizontal = any(p[1] == py and q[1] == py and p[0] != q[0]
                             for p, q in zip(poly, poly[1:]))
            wx, wy = (along, across) if horizontal else (across, along)
            for y in range(max(0, py - wy), min(n, py + wy + 1)):
                for x in range(max(0, px - wx), min(n, px + wx + 1)):
                    self.station_keep[y * n + x] = 1

    def _sea_distances(self) -> None:
        """Lakes / islands: ``_sea_dist`` (4-connected steps to the deep
        water, capped at 20: plateau centres too close are dropped before
        any planning) and ``_sea_near`` (1 = within ``PLATEAU_SEA_KEEP + 1``
        tiles, 8-connected, of the deep water: no plateau tile there)."""
        n, kw = self.n, self.deep_mask()
        cap = 20
        d = [0 if kw[i] else cap for i in range(n * n)]
        front = [i for i in range(n * n) if kw[i]]
        deep = front
        step = 0
        while front and step < cap:
            step += 1
            nxt = []
            for i in front:
                x = i % n
                for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, i >= n),
                              (i + n, i < n * n - n)):
                    if ok and d[j] > step:
                        d[j] = step
                        nxt.append(j)
            front = nxt
        self._sea_dist = d
        K = PLATEAU_SEA_KEEP + 1
        near = bytearray(n * n)
        for i in deep:
            near[i] = 1
        front = deep
        for _step in range(K):
            nxt = []
            for i in front:
                x, y = i % n, i // n
                for dx, dy in _N8:
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < n and 0 <= yy < n and not near[yy * n + xx]:
                        near[yy * n + xx] = 1
                        nxt.append(yy * n + xx)
            front = nxt
        self._sea_near = near

    def _plateau_plans(self, shape, cx, cy, centres, angles, width, two, ph2, exact, k):
        """The plans of one symmetry group, each fitting the terrain (None
        if a copy does not work)."""
        sd = self._sea_dist
        if sd is not None:
            n = self.n
            for x, y, _a in centres:
                xi, yi = min(n - 1, max(0, int(x))), min(n - 1, max(0, int(y)))
                if sd[yi * n + xi] < shape.rout + PLATEAU_SEA_KEEP + 2:
                    return None
        if exact:
            p0 = self._plateau_plan(shape, cx, cy, 0.0, angles, width, two, ph2)
            if two and (p0 is None or not p0.has2):
                p0 = self._plateau_plan(shape, cx, cy, 0.0, angles, width, False, ph2)
            if p0 is None:
                return None
            step = 4 // k
            plans = [p0] + [self._plateau_turn(p0, step * j) for j in range(1, k)]
            return plans if all(self._plateau_site_ok(p) for p in plans) else None
        # (a ring of starts: rotated copies, each may shift up to 3 tiles to
        # dodge a river / lake, the rivers of the ring maps not being copies)
        gap = 2 * shape.rout + 6
        for lvl2 in ((True, False) if two else (False,)):
            plans, at = [], []
            for x, y, a in centres:
                for dx, dy in _PLATEAU_JITTER:
                    px, py = x + dx, y + dy
                    if any(math.hypot(px - qx, py - qy) < gap for qx, qy in at):
                        continue
                    p = self._plateau_plan(shape, px, py, a, [q + a for q in angles], width,
                                           lvl2, ph2 + a)
                    if p is not None and (p.has2 or not lvl2) and self._plateau_site_ok(p):
                        break
                else:
                    break     # (fair: a level-2 tier on every copy or none)
                plans.append(p)
                at.append((px, py))
            if len(plans) == k:
                return plans
        return None

    @staticmethod
    def _plateau_core(cx: float, cy: float, r: float) -> List[Tuple[int, int]]:
        """Tiles every plan centred at (cx, cy) holds (``r`` = rin - 2.7: the
        raster holds every tile centre within rin, and the straight ramp
        edges of :func:`_square_up` only cut tiles further out)."""
        out: List[Tuple[int, int]] = []
        if r <= 0.0:
            return out
        ri = int(r) + 1
        r2 = r * r
        for y in range(int(cy) - ri, int(cy) + ri + 1):
            dy2 = (y + 0.5 - cy) ** 2
            for x in range(int(cx) - ri, int(cx) + ri + 1):
                if (x + 0.5 - cx) ** 2 + dy2 <= r2:
                    out.append((x, y))
        return out

    def _plateau_tiles_ok(self, tiles) -> bool:
        """The cheap part of :meth:`_plateau_site_ok` (a plan's tiles are
        fixed before its ramps are planned): on the map with a margin, not
        protected, not on the river network, not kept for oil / stations."""
        n = self.n
        prot, pk, kw, sk = self.protect, self.pkeep, self.keep_water, self.station_keep
        rm, tk = self.route_mask, self.theme_keep
        for (x, y) in tiles:
            if not (5 <= x < n - 5 and 5 <= y < n - 5):
                return False
            i = y * n + x
            if prot[i] or kw[i] or pk[i] or sk[i] or rm is not None and (rm[i] > 1 or tk[i]):
                return False
        return True

    def _plateau_raster(self, shape: _Shape, cx: float, cy: float, a: float,
                        scale: float) -> List[Tuple[int, int]]:
        """Tiles whose centre lies in ``shape`` (scaled) centred at (cx, cy)
        and turned by ``a``."""
        R = int(math.ceil(shape.rout * scale)) + 1
        ca, sa = math.cos(-a), math.sin(-a)
        out = []
        # (:meth:`_Shape.inside` inlined, the same arithmetic)
        rin, rout = shape.rin * scale, shape.rout * scale
        rin2, rout2 = rin * rin, rout * rout
        harm, R0 = shape.harm, shape.R
        atan2, cos, sqrt = math.atan2, math.cos, math.sqrt
        for y in range(int(cy) - R, int(cy) + R + 1):
            dy = y + 0.5 - cy
            for x in range(int(cx) - R, int(cx) + R + 1):
                dx = x + 0.5 - cx
                ux, uy = dx * ca - dy * sa, dx * sa + dy * ca
                d2 = ux * ux + uy * uy
                if d2 < 0.25 or d2 <= rin2:
                    out.append((x, y))
                elif d2 <= rout2:
                    th = atan2(uy, ux)
                    r = R0 * (1.0 + sum(h * cos(k * th - p) for k, h, p in harm))
                    if sqrt(d2) <= r * scale:
                        out.append((x, y))
        return out

    def _plateau_plan(self, shape, cx, cy, a, angles, width, two, ph2) -> Optional[_PlateauPlan]:
        """Plan one plateau (pure geometry: levels, rim, ramps), or None.
        None too if its tiles fail :meth:`_plateau_tiles_ok` (the site check
        would reject it: saves the ramp planning)."""
        if not self._plateau_tiles_ok(self._plateau_core(cx, cy, shape.rin - 2.7)):
            return None
        lv: Dict[Tuple[int, int], int] = {}
        for p in _square_up(self._plateau_raster(shape, cx, cy, a, 1.0), cx, cy, angles, width):
            lv[p] = 1
        if not self._plateau_tiles_ok(lv):
            return None

        def rim(tiles, level):
            return {p for p in tiles
                    if any(lv.get((p[0] + dx, p[1] + dy), 0) < level for dx, dy in _N8)}

        ring1 = rim(lv, 1)
        ramps: Dict[Tuple[int, int], int] = {}
        aprons: List[Tuple[int, int]] = []
        for ang in angles:
            run = _find_ramp(lv, ring1, ramps, 1, cx, cy, ang, width, None)
            if run is None:
                return None
            for x, y, d, od in run:
                ramps[(x, y)] = d
                aprons.extend((x + od[0] * s, y + od[1] * s) for s in range(1, PLATEAU_APRON + 1))
        ring2: set = set()
        has2 = False
        if two:
            def top1(p):
                return lv.get(p) == 1 and p not in ring1
            inner = [p for p in self._plateau_raster(shape, cx, cy, a, 0.5)
                     if all(top1((p[0] + dx, p[1] + dy)) for dy in range(-2, 3) for dx in range(-2, 3))]
            if len(inner) >= 16:
                r1 = list(ramps)
                top = [p for p in _square_up(inner, cx, cy, [ph2], 2)
                       if all(top1((p[0] + dx, p[1] + dy)) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
                       and all(max(abs(p[0] - rx), abs(p[1] - ry)) >= 3 for rx, ry in r1)]
                if len(top) >= 16:
                    for p in top:
                        lv[p] = 2
                    ring2 = rim(top, 2)
                    run = _find_ramp(lv, ring2, ramps, 2, cx, cy, ph2, 2, ring1)
                    if run is not None and len(top) - len(ring2) >= 4:
                        for x, y, d, _od in run:
                            ramps[(x, y)] = d
                        has2 = True
                    else:
                        for p in top:
                            lv[p] = 1
                        ring2 = set()
        ring = ring1 | ring2
        kind = {p: (2 if p in ramps else 1 if p in ring else 0) for p in lv}
        # every top tile must be reachable from a level-1 ramp: cut-off bits
        # (a neck closed by the 8-neighbour rim) become rim; a ramp that
        # leads nowhere, or more than a speck cut off, rejects the plan
        seen = {p for p, d in ramps.items() if lv[p] == 1}
        stack = list(seen)
        while stack:
            x, y = stack.pop()
            for dx, dy in _N4:
                q = (x + dx, y + dy)
                if q not in seen and kind.get(q, 1) != 1:
                    seen.add(q)
                    stack.append(q)
        cut = [p for p in kind if kind[p] != 1 and p not in seen]
        if len(cut) > 6 or any(kind[p] == 2 for p in cut):
            return None
        for p in cut:
            kind[p] = 1
        if sum(1 for p, kd in kind.items() if kd == 0 and lv[p] == 1) < 12:
            return None
        return _PlateauPlan({p: (lv[p], kind[p], ramps.get(p, 0)) for p in sorted(lv)},
                            aprons, has2)

    def _plateau_turn(self, plan: _PlateauPlan, q: int) -> _PlateauPlan:
        """``plan`` turned ``q`` quarter turns about the map centre (exact)."""
        n = self.n

        def turn(x, y):
            for _ in range(q):
                x, y = n - 1 - y, x
            return x, y

        def turn_dir(d):
            for _ in range(q):
                d = d % 4 + 1          # N -> E -> S -> W -> N
            return d

        tiles = {}
        for (x, y), (lvl, kd, d) in plan.tiles.items():
            tiles[turn(x, y)] = (lvl, kd, turn_dir(d) if d else 0)
        return _PlateauPlan(dict(sorted(tiles.items())), [turn(x, y) for x, y in plan.aprons],
                            plan.has2)

    def _plateau_site_ok(self, plan: _PlateauPlan) -> bool:
        """``plan`` fits the terrain: on the map with a margin, away from the
        starts and the map centre, no start area / bridge / other plateau /
        river network within 2 tiles, no other plateau's keep-out under it
        or its foot ring, the ramp aprons on the map and off the network."""
        n, c = self.n, self.n / 2.0
        prot, pk, kw, sk = self.protect, self.pkeep, self.keep_water, self.station_keep
        crowded = self.plateau_crowded
        rm, tk = self.route_mask, self.theme_keep
        tiles = plan.tiles
        for (x, y) in tiles:
            if not (5 <= x < n - 5 and 5 <= y < n - 5):
                return False
            i = y * n + x
            if prot[i] or kw[i] or pk[i] or sk[i] or rm is not None and (rm[i] > 1 or tk[i]):
                return False
            if (self.dist_to_starts(x + 0.5, y + 0.5) < PLATEAU_START_KEEP
                    or math.hypot(x + 0.5 - c, y + 0.5 - c) < PLATEAU_CENTRE_KEEP):
                return False
        for (x, y), (lvl, kd, _d) in tiles.items():
            if kd == 0 and lvl == 1 and all((x + dx, y + dy) in tiles for dx, dy in _N8):
                continue        # (the 2-ring of the plateau is that of its rim)
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    j = (y + dy) * n + x + dx
                    if prot[j] or ((abs(dx) <= 1 and abs(dy) <= 1 or not crowded) and kw[j]) or (
                            abs(dx) <= 1 and abs(dy) <= 1 and (pk[j] or sk[j])):
                        return False
        for (x, y) in plan.aprons:
            if not (2 <= x < n - 2 and 2 <= y < n - 2):
                return False
            i = y * n + x
            if prot[i] or kw[i] or sk[i]:
                return False
        near = self._sea_near
        if near is not None and any(near[y * n + x] for (x, y) in tiles):
            return False
        return True

    def _plateau_commit(self, plan: _PlateauPlan) -> None:
        n, t = self.n, self.t
        lvb, rpb, prot, pk = self.levels, self.ramps, self.protect, self.pkeep
        foot = set(plan.aprons)
        for (x, y) in plan.tiles:
            for dx, dy in _N8:
                foot.add((x + dx, y + dy))
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    pk[(y + dy) * n + x + dx] = 1
        for (x, y) in foot | set(plan.tiles):
            i = y * n + x
            if t[i] == MOUNTAIN:
                t[i] = ROCK
            elif t[i] == WATER:
                t[i] = DIRT
            prot[i] = 1
        for (x, y), (lvl, kd, d) in plan.tiles.items():
            i = y * n + x
            lvb[i] = lvl
            if kd == 1:
                t[i] = CLIFF
            elif kd == 2:
                t[i] = RAMP
                rpb[i] = d

    # ------------------------------------------------------------------------
    # generator 4: old-world landmarks and railways
    # ------------------------------------------------------------------------

    def place_landmarks(self) -> None:
        """Old-world compounds and railways, after the connectivity pass
        (variant A of the design: the main random stream is untouched).

        1. one nuclear plant at the map centre (it replaces the centre oil
           field, if there is one);
        2. railway spokes from the plant outwards, midway between players
           (exact copies for 1, 2 and 4 players); gaps at water, oil,
           plateaus, start areas and landmarks;
        3. one station per spoke (all or none; a ring of starts: all at a
           common radius);
        4. symmetric groups (``LANDMARK_ORDER``) of military bases,
           hospitals and airports within ``LANDMARK_BUDGET``.

        A compound is a rect with a passable one-tile ring round it (so it
        never cuts a path: whatever crossed the rect goes round by the
        ring); scenery blocks and the core are RUIN tiles (not ``ruins``),
        pads ROAD, the rest of the rect ground.  Never on a plateau, its rim
        or ramp aprons (``protect``), oil, the river network or a start area.
        A group that would lengthen a home-field path past its bound is
        rolled back."""
        n = self.n
        self.lrng = random.Random(f"wasteland-landmarks:{self.m.seed}:{n}:{self.np}")
        self.landmarks = []
        self.lm_mask = bytearray(n * n)
        self.lm_owned = bytearray(n * n)
        self.lm_boxes: List[Tuple[int, int, int, int]] = []
        self.rail = bytearray(n * n)
        self.rails = []
        self.lm_reached = bytearray(n * n)
        self._flood_reached(self.lm_reached, self._reach_seeds())
        self.lm_k = 2 if self.np in (1, 2) else self.np
        self.lm_exact = _point_mirrored(self.np)
        self._lm_group = 0
        self.station_line = bytearray(n * n)
        if self.has_plant_spot:         # (no plant where the centre is water)
            self.place_nuclear()
        self.spoke_polys: List[List[Tuple[int, int]]] = []
        if self.water != "islands":     # (no railways on islands)
            self.place_stations()
        if self.generator >= 5:
            self.place_rails_v5()
        else:
            self.place_rails()
        self._lm_build_sat()
        if self.generator >= 5:
            self._place_lm_groups_v5()
            return
        budget = LANDMARK_BUDGET.get(n, 10)
        used = sum(1 for lm in self.landmarks if lm.kind == "station")
        k = self.lm_k
        for kind in LANDMARK_ORDER:
            if used + k > budget:
                break
            if kind == "airport" and n < AIRPORT_MIN_SIZE:
                continue
            if self.place_lm_group(kind):
                used += k

    def _place_lm_groups_v5(self) -> None:
        """Generator 5: at most ``LANDMARK_GROUPS_V5`` symmetric groups, one
        per kind (``LANDMARK_ORDER_V5``; airports from
        ``AIRPORT_MIN_SIZE_V5``), within ``LANDMARK_BUDGET_V5`` compounds
        (stations count) except the first group of a medium or bigger map."""
        n, k = self.n, self.lm_k
        size = min(LANDMARK_GROUPS_V5, key=lambda s: (abs(s - n), s))
        groups = LANDMARK_GROUPS_V5[size]
        budget = LANDMARK_BUDGET_V5[size]
        used = sum(1 for lm in self.landmarks if lm.kind == "station")
        placed = 0
        for kind in LANDMARK_ORDER_V5:
            if placed >= groups:
                break
            if kind == "airport" and n < AIRPORT_MIN_SIZE_V5:
                continue
            if used + k > budget and not (placed == 0 and n >= 96):
                break
            if self.place_lm_group(kind):
                used += k
                placed += 1

    def _reach_seeds(self) -> List[int]:
        """Seeds of the ground the landmarks must reach: start 0 (on
        "islands" every island's anchor, :meth:`region_anchors`)."""
        sx, sy = self.m.start_positions[0]
        seeds = [self.idx(sx + 1, sy + 1)]
        if self.water == "islands":
            seeds += [i for i in self.anchors if _PASSABLE_LUT[self.t[i]]]
        return seeds

    # -- checks ----------------------------------------------------------
    def _lm_build_sat(self) -> None:
        """Summed-area tables (n+1)^2 of tiles a compound or its ring may not
        cover (``_lm_bad``), railway tiles, mountains and reached tiles, so a
        candidate rect is checked in O(1).  Built once after the railways:
        later commits only change tiles inside their own keep-out box (which
        ``lm_boxes`` rejects) and only open tiles elsewhere."""
        n = self.n
        t, prot, om, kw, lv = self.t, self.protect, self.oil_mark, self.keep_water, self.levels
        bad_lut = _LM_BAD_LUT
        bad = [1 if (bad_lut[t[i]] or prot[i] or om[i] or kw[i] or lv[i]) else 0
               for i in range(n * n)]
        mnt = [1 if v == MOUNTAIN else 0 for v in t]
        self.sat_bad = self._sat(bad)
        self.sat_rail = self._sat(self.rail)
        self.sat_mnt = self._sat(mnt)
        self.sat_route = (self._sat([r > 0 for r in self.route_mask])
                          if self.route_mask is not None else None)
        self.sat_reach = self._sat(self.lm_reached)

    def _sat(self, vals) -> List[int]:
        n = self.n
        w1 = n + 1
        S = [0] * (w1 * (n + 1))
        for y in range(n):
            row = 0
            prev = y * w1
            base = prev + w1
            for x in range(n):
                row += vals[y * n + x]
                S[base + x + 1] = S[prev + x + 1] + row
        return S

    def _sat_sum(self, S, x0: int, y0: int, w: int, h: int) -> int:
        w1 = self.n + 1
        return (S[(y0 + h) * w1 + x0 + w] - S[y0 * w1 + x0 + w]
                - S[(y0 + h) * w1 + x0] + S[y0 * w1 + x0])

    def _lm_far_enough(self, tx: int, ty: int, W: int, H: int) -> bool:
        """Away from the starts and outside every radiation zone (+2)."""
        cx, cy = tx + W / 2.0, ty + H / 2.0
        if self.dist_to_starts(cx, cy) < LANDMARK_KEEP + max(W, H) / 2.0:
            return False
        for lm in self.landmarks:
            if lm.radius:
                ncx, ncy = lm.centre()
                dx = max(tx - ncx, 0.0, ncx - (tx + W))
                dy = max(ty - ncy, 0.0, ncy - (ty + H))
                if math.hypot(dx, dy) < lm.radius + 2:
                    return False
        return True

    def _lm_fast_ok(self, tx: int, ty: int, W: int, H: int, ignore_rail: bool = False) -> bool:
        """Rect (tx, ty, W, H) plus its ring may take a compound (SAT check)."""
        n = self.n
        if tx < 3 or ty < 3 or tx + W > n - 3 or ty + H > n - 3:
            return False
        x0, y0, w, h = tx - 1, ty - 1, W + 2, H + 2
        if self._sat_sum(self.sat_bad, x0, y0, w, h):
            return False
        if not ignore_rail and self._sat_sum(self.sat_rail, x0, y0, w, h):
            return False
        if not self._sat_sum(self.sat_reach, x0, y0, w, h):
            return False
        if self._sat_sum(self.sat_mnt, x0, y0, w, h) > _LM_MOUNTAIN_MAX * w * h:
            return False
        if (self.sat_route is not None
                and self._sat_sum(self.sat_route, x0, y0, w, h) > _LM_ROUTE_MAX * w * h):
            return False
        for bx0, by0, bx1, by1 in self.lm_boxes:
            if x0 < bx1 and bx0 < x0 + w and y0 < by1 and by0 < y0 + h:
                return False
        return self._lm_far_enough(tx, ty, W, H)

    def _lm_slow_ok(self, tx: int, ty: int, W: int, H: int, oil_keep: bool = True) -> bool:
        """The forced check of the centre plant: any ground, mountain or
        (non-network) water, but no protect / oil / plateau / landmark."""
        n, t = self.n, self.t
        if tx < 3 or ty < 3 or tx + W > n - 3 or ty + H > n - 3:
            return False
        for y in range(ty - 1, ty + H + 1):
            for x in range(tx - 1, tx + W + 1):
                i = y * n + x
                if (t[i] not in _LM_FORCEABLE or self.protect[i] or self.lm_mask[i]
                        or self.keep_water[i] or self.levels[i] or self.rail[i]
                        or (oil_keep and self.oil_mark[i])):
                    return False
        return True

    # -- commit ------------------------------------------------------------
    def _lm_commit(self, kind: str, tx: int, ty: int, q: int, group: int,
                   size: Optional[int] = None) -> Landmark:
        """Stamp a compound: ring and rect passable, city ruins under it
        dropped, pads ROAD (not under a rail), scenery and core RUIN."""
        n, t = self.n, self.t
        lay = landmark_layout(kind, size or n, q)
        W, H = lay["W"], lay["H"]
        cx, cy, cw, ch = lay["core"]
        assert (cw, ch) == data.LANDMARK_FOOTPRINT[kind], (kind, q, lay["core"])
        radius = 0.0
        if kind == "nuclear":
            radius = data.RAD_RADIUS.get(n) or data.RAD_RADIUS[
                min(data.RAD_RADIUS, key=lambda s: (abs(s - n), s))]
        lm = Landmark(len(self.landmarks), kind, tx, ty, W, H, (tx + cx, ty + cy, cw, ch),
                      orient=q,
                      blocks=[(tx + x, ty + y, w, h) for x, y, w, h in lay["block"]],
                      pads=[(tx + x, ty + y, w, h) for x, y, w, h in lay["pad"]],
                      spots={k: (tx + x, ty + y) for k, (x, y) in lay["spots"].items()},
                      radius=radius,
                      uranium=data.URANIUM_PER_SITE if kind == "nuclear" else 0,
                      group=group, style=self.lrng.randrange(1 << 16))
        for y in range(ty - 1, ty + H + 1):
            for x in range(tx - 1, tx + W + 1):
                i = y * n + x
                if t[i] == MOUNTAIN:
                    t[i] = ROCK
                elif t[i] == RUIN:
                    t[i] = RUBBLE
                elif t[i] == WATER:
                    t[i] = DIRT
        self.drop_broken_ruins()
        for (x0, y0, w, h) in lm.pads:
            for y in range(y0, y0 + h):
                for x in range(x0, x0 + w):
                    if not self.rail[y * n + x]:
                        t[y * n + x] = ROAD
        for (x0, y0, w, h) in lm.blocks + [lm.site]:
            for y in range(y0, y0 + h):
                for x in range(x0, x0 + w):
                    t[y * n + x] = RUIN
                    self.lm_owned[y * n + x] = 1
        for y in range(max(0, ty - 2), min(n, ty + H + 2)):
            for x in range(max(0, tx - 2), min(n, tx + W + 2)):
                self.lm_mask[y * n + x] = 1
        self.lm_boxes.append((tx - 2, ty - 2, tx + W + 2, ty + H + 2))
        self.landmarks.append(lm)
        # flood the compound into the reached ground only where one of its
        # now passable tiles touches it (an enclosed plant stays unreached,
        # so place_nuclear carves it a way out)
        reached, passable = self.lm_reached, _PASSABLE_LUT
        seeds = []
        for y in range(ty - 1, ty + H + 1):
            for x in range(tx - 1, tx + W + 1):
                i = y * n + x
                if not passable[t[i]]:
                    continue
                for xx, yy in ((x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= xx < n and 0 <= yy < n:
                        j = yy * n + xx
                        if reached[j] and passable[t[j]]:
                            seeds.append(i)
                            break
        for i in seeds:
            reached[i] = 0
        self._flood_reached(reached, seeds)
        return lm

    def _lm_ring(self, lm: Landmark) -> List[int]:
        n = self.n
        return [y * n + x for y in range(lm.ty - 1, lm.ty + lm.h + 1)
                for x in range(lm.tx - 1, lm.tx + lm.w + 1)
                if not (lm.tx <= x < lm.tx + lm.w and lm.ty <= y < lm.ty + lm.h)]

    def _lm_save(self):
        return (bytes(self.t), bytes(self.lm_mask), bytes(self.lm_owned), bytes(self.lm_reached),
                list(self.ruins), len(self.landmarks), len(self.lm_boxes))

    def _lm_restore(self, s) -> None:
        self.t[:] = s[0]
        self.lm_mask[:] = s[1]
        self.lm_owned[:] = s[2]
        self.lm_reached[:] = s[3]
        self.ruins = s[4]
        del self.landmarks[s[5]:]
        del self.lm_boxes[s[6]:]

    def _home_paths_ok(self) -> bool:
        """Every start still reaches its two home fields within the bound
        (without bridges)."""
        self._home_mode = True
        try:
            for p, (sx, sy) in enumerate(self.m.start_positions):
                src = self.idx(sx + 1, sy + 1)
                for f in self.m.oil_fields[2 * p:2 * p + 2]:
                    limit = self.home_path_limit(p, f)
                    goals = [self.idx(x, y) for x, y in f.tiles]
                    if self.ground_dist(src, goals, limit) > limit:
                        return False
            return True
        finally:
            self._home_mode = False

    # -- nuclear plant -------------------------------------------------------
    def place_nuclear(self) -> None:
        """One nuclear plant at the map centre (variant A).  The centre oil
        field, if any, gives way (its tiles become dirt, the field is
        dropped, ids renumbered); the plant's rect may cover mountains,
        ruins and lakes (not the river network).  The nearest free offset
        within 3, then 5 tiles; then the compact layouts of the smaller maps;
        last without the oil keep-out ring.  Its ring is carved to the
        reached ground if need be."""
        n = self.n
        c = n / 2.0
        fields = self.m.oil_fields
        home = 2 * self.np
        # the centre field is the first one after the home fields (placed
        # within 3 tiles of the centre; every other mid field keeps >= 8 off)
        if len(fields) > home:
            f = fields[home]
            fx = sum(x for x, _ in f.tiles) / len(f.tiles) + 0.5
            fy = sum(y for _, y in f.tiles) / len(f.tiles) + 0.5
            if math.hypot(fx - c, fy - c) <= 5.5:
                for (x, y) in f.tiles:
                    self.t[y * n + x] = DIRT
                del fields[home]
                for i, g in enumerate(fields):
                    g.id = i
        # oil keep-out (without the plateau margin generator 4 added to it)
        om = bytearray(n * n)
        for f in fields:
            for (x, y) in f.tiles:
                for yy in range(max(0, y - 2), min(n, y + 3)):
                    for xx in range(max(0, x - 2), min(n, x + 3)):
                        om[yy * n + xx] = 1
        self.oil_mark = om
        sizes = [s for s in (n, 96, 64) if s <= n]
        sizes = sorted(set(sizes), key=lambda s: -s)
        offsets = sorted(((dx, dy) for dy in range(-5, 6) for dx in range(-5, 6)),
                         key=lambda d: (d[0] * d[0] + d[1] * d[1], d[1], d[0]))
        found = None
        for oil_keep in (True, False):
            for size in sizes:
                lay = landmark_layout("nuclear", size, 0)
                W, H = lay["W"], lay["H"]
                cx, cy, cw, ch = lay["core"]
                bx = int(math.floor(c - (cx + cw / 2.0) + 0.5))
                by = int(math.floor(c - (cy + ch / 2.0) + 0.5))
                for reach in (3, 5):
                    for dx, dy in offsets:
                        if max(abs(dx), abs(dy)) > reach:
                            continue
                        if self._lm_slow_ok(bx + dx, by + dy, W, H, oil_keep):
                            found = (bx + dx, by + dy, size)
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        if found is None:      # pragma: no cover - never seen in the sweeps
            return
        lm = self._lm_commit("nuclear", found[0], found[1], 0, self._lm_group, size=found[2])
        self._lm_group += 1
        ring = self._lm_ring(lm)
        if not any(self.lm_reached[i] for i in ring):
            self._net_ford_ok = not self._deep_wall
            path = self._carve_path(self.lm_reached, ring)
            self.drop_broken_ruins()
            self._flood_reached(self.lm_reached, path + ring)

    # -- railways ------------------------------------------------------------
    def rail_angles(self, side: int = 1) -> List[float]:
        """Spoke angles midway between players: the anti-diagonal (1-2
        players), the edge midpoints (4), between ring neighbours (3, 5, 6);
        with high water or lakes turned off the water spokes (to ``side``)."""
        n, np_ = self.n, self.np
        c = n / 2.0
        if np_ in (1, 2):
            sx, sy = self.start_centre(0)
            a = math.atan2(sy - c, sx - c)
            return [a + math.pi / 2, a - math.pi / 2]
        offset = self.water in ("high", "lakes")    # (lakes lie on the spokes too)
        if np_ == 4:
            off = side * math.pi / 8 if offset else 0.0
            return [off + j * math.pi / 2 for j in range(4)]
        off = side * math.pi / (2 * np_) if offset else 0.0
        return [self.ring_rot + math.pi / np_ + off + 2 * math.pi * j / np_ for j in range(np_)]

    def rail_angle_sets(self) -> List[List[float]]:
        """The spoke angle sets tried in turn (high water with river spokes
        where the railways go: either side of them)."""
        if self.water in ("high", "lakes") and self.np not in (1, 2):
            return [self.rail_angles(1), self.rail_angles(-1)]
        return [self.rail_angles(1)]

    def _spoke(self, a: float) -> List[List[Tuple[int, int]]]:
        """Axis-aligned polylines (vertices) a spoke at angle ``a`` may take,
        from just outside the plant to 4 tiles from the map edge: straight
        if the ends line up, else a Z of three runs (bend half way, a
        quarter or three quarters of the way) or an L (the default, a Z
        bending half way along the longer axis, first)."""
        x0, y0, x1, y1 = self._spoke_ends(a)[:4]
        dx, dy = x1 - x0, y1 - y0
        if abs(dy) <= 1:
            return [[(x0, y0), (x1, y0)]]
        if abs(dx) <= 1:
            return [[(x0, y0), (x0, y1)]]
        hz = [[(x0, y0), (x0 + dx * f // 4, y0), (x0 + dx * f // 4, y1), (x1, y1)]
              for f in (2, 1, 3)]
        vz = [[(x0, y0), (x0, y0 + dy * f // 4), (x1, y0 + dy * f // 4), (x1, y1)]
              for f in (2, 1, 3)]
        ls = [[(x0, y0), (x1, y0), (x1, y1)], [(x0, y0), (x0, y1), (x1, y1)]]
        return (hz + vz if abs(dx) >= abs(dy) else vz + hz) + ls

    def _spoke_ends(self, a: float) -> Tuple[int, int, int, int, float, float]:
        """(x0, y0, x1, y1, r_in, r_out): the tiles where a spoke at angle
        ``a`` starts (just outside the plant) and ends (4 tiles from the
        edge), and their distances from the map centre."""
        n = self.n
        c = (n - 1) / 2.0
        lay = landmark_layout("nuclear", n, 0)       # (whatever was placed)
        r_in = math.hypot(lay["W"], lay["H"]) / 2.0 + 2.0
        m = 4
        ca, sa = math.cos(a), math.sin(a)
        ts = []
        if abs(ca) > 1e-6:
            ts.append(((n - 1 - m if ca > 0 else m) - c) / ca)
        if abs(sa) > 1e-6:
            ts.append(((n - 1 - m if sa > 0 else m) - c) / sa)
        r_out = min(ts)
        return (int(math.floor(c + ca * r_in + 0.5)), int(math.floor(c + sa * r_in + 0.5)),
                int(math.floor(c + ca * r_out + 0.5)), int(math.floor(c + sa * r_out + 0.5)),
                r_in, r_out)

    def _through(self, a: float, R: float, off: float = 0.0
                 ) -> Tuple[List[Tuple[int, int]], Tuple[int, int]]:
        """A spoke at angle ``a`` whose middle run passes the point at
        distance ``R`` along its ray, ``off`` tiles to its side (a Z bending
        there; straight if the ends line up): (vertices, that point's tile
        on the track)."""
        x0, y0, x1, y1 = self._spoke_ends(a)[:4]
        c = self.n / 2.0
        px = int(math.floor(c + math.cos(a) * R - math.sin(a) * off))
        py = int(math.floor(c + math.sin(a) * R + math.cos(a) * off))
        if abs(y1 - y0) <= 1 and not off:
            return [(x0, y0), (x1, y0)], (px, y0)
        if abs(x1 - x0) <= 1 and not off:
            return [(x0, y0), (x0, y1)], (x0, py)
        if abs(math.cos(a)) >= abs(math.sin(a)):
            return [(x0, y0), (x0, py), (x1, py), (x1, y1)], (px, py)
        return [(x0, y0), (px, y0), (px, y1), (x1, y1)], (px, py)

    @staticmethod
    def _poly_tiles(poly) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for (ax, ay), (bx, by) in zip(poly, poly[1:]):
            if ax == bx:
                pts = [(ax, y) for y in _span(ay, by)]
            else:
                pts = [(x, ay) for x in _span(ax, bx)]
            if out and pts and out[-1] == pts[0]:
                pts = pts[1:]
            out.extend(pts)
        return out

    def _rail_blocked(self, tiles) -> int:
        n = self.n
        return sum(1 for x, y in tiles
                   if not self._rail_tile_ok(x, y) or self.lm_mask[y * n + x])

    def _spoke_options(self, angles) -> List[List[Tuple[int, List[List[Tuple[int, int]]]]]]:
        """Track options: for 1, 2, 4 players one list of (score, [the
        tiles of every spoke]) with exact copies of spoke 0; for a ring of
        starts one list of (score, [tiles]) per spoke.  Sorted by score:
        tiles a track cannot take (plateaus, water, oil, ...) plus 3 per
        bend, ties in the order of :meth:`_spoke`."""
        n = self.n
        if not self.lm_exact:
            out = []
            for a in angles:
                opts = []
                for v, poly in enumerate(self._spoke(a)):
                    tiles = self._poly_tiles(poly)
                    opts.append((self._rail_blocked(tiles) + 3 * (len(poly) - 2), v, [tiles]))
                opts.sort(key=lambda o: (o[0], o[1]))
                out.append([(sc, ts) for sc, _v, ts in opts])
            return out
        step = 4 // len(angles)
        opts = []
        for v, poly in enumerate(self._spoke(angles[0])):
            p0 = self._poly_tiles(poly)
            polys = [p0]
            for j in range(1, len(angles)):
                q = p0
                for _ in range(step * j):
                    q = [(n - 1 - y, x) for x, y in q]
                polys.append(q)
            score = sum(self._rail_blocked(p) for p in polys) + 3 * (len(poly) - 2) * len(polys)
            opts.append((score, v, polys))
        opts.sort(key=lambda o: (o[0], o[1]))
        return [[(sc, ps) for sc, _v, ps in opts]]

    def _rail_tile_ok(self, x: int, y: int) -> bool:
        """A track may be laid on tile (x, y) (landmark masks aside)."""
        n = self.n
        if not (0 <= x < n and 0 <= y < n):
            return False
        i = y * n + x
        return not (_NO_RAIL_LUT[self.t[i]] or self.oil_mark[i]
                    or self.protect[i] or self.levels[i]
                    or self.dist_to_starts(x + 0.5, y + 0.5) < RAIL_START_KEEP)

    def place_rails(self) -> None:
        """Lay the railway spokes (``rail`` mask, ``rails`` runs) along the
        planned tracks.  A track tile is never water, a bridge, oil or its
        keep-out ring, a plateau (or its rim, foot ring and aprons), a start
        area (``RAIL_START_KEEP``) or a landmark (bar a station's own track
        row); runs shorter than ``RAIL_MIN_RUN`` are left out.  Mountains on
        the line become rock (a cutting), ruins rubble: a railway only opens
        ground."""
        n, t = self.n, self.t
        for tiles in self.spoke_polys:
            runs: List[List[Tuple[int, int]]] = []
            cur: List[Tuple[int, int]] = []
            for (x, y) in tiles:
                ok = self._rail_tile_ok(x, y)
                if ok:
                    i = y * n + x
                    ok = self.station_line[i] or not self.lm_mask[i]
                if ok:
                    cur.append((x, y))
                else:
                    if cur:
                        runs.append(cur)
                    cur = []
            if cur:
                runs.append(cur)
            for run in runs:
                if len(run) < RAIL_MIN_RUN:
                    continue
                for (x, y) in run:
                    i = y * n + x
                    if t[i] == MOUNTAIN:
                        t[i] = ROCK
                    elif t[i] == RUIN:
                        t[i] = RUBBLE
                    self.rail[i] = 1
                self.rails.append(run)
        self.drop_broken_ruins()
        if self.rails:          # cuttings may have opened pockets: flood afresh
            self.lm_reached = bytearray(n * n)
            self._flood_reached(self.lm_reached, self._reach_seeds())

    # -- routed railways (generator 5, section 55) ----------------------------
    def _rail_costs(self) -> None:
        """Per tile: -1 no track, -2 a landmark's keep-out (only where a
        route allows it), else the extra cost of laying track there."""
        n = self.n
        rc = [-1.0] * (n * n)
        for i, bad in enumerate(zip(bytes(self.t).translate(_NO_RAIL_LUT), self.oil_mark,
                                    self.protect, self.levels, self.rail)):
            if not any(bad) and self._rail_tile_ok(i % n, i // n):
                rc[i] = -2.0 if self.lm_mask[i] else self._rail_tile_cost(i)
        self._rc = rc

    def _rail_tile_cost(self, i: int) -> float:
        tt = self.t[i]
        return RAIL_MOUNTAIN_COST if tt == MOUNTAIN else (RAIL_RUIN_COST if tt == RUIN else 0.0)

    def _rail_cost_fn(self, allow):
        n, rc = self.n, self._rc

        def cost(x: int, y: int) -> Optional[float]:
            i = y * n + x
            v = rc[i]
            if v >= 0.0:
                return v
            if i in allow and self._rail_tile_ok(x, y):
                return self._rail_tile_cost(i)
            return None
        return cost

    def _rail_reachable(self, start, cost, reach) -> bool:
        """A 4-connected way of trackable tiles from ``start`` to a tile
        where ``reach(x, y)`` (cheap check before the search)."""
        n = self.n
        seen = {start}
        stack = [start]
        while stack:
            x, y = stack.pop()
            if (x, y) != start and reach(x, y):
                return True
            for dx, dy in _N4:
                q = (x + dx, y + dy)
                if q in seen or not (0 <= q[0] < n and 0 <= q[1] < n):
                    continue
                if cost(*q) is None:
                    continue
                seen.add(q)
                stack.append(q)
        return False

    def _goal_tile(self, goal: Tuple[int, int], goal_dir: int):
        """(is_goal, heuristic, reach) of a track arriving on tile ``goal``
        heading ``_DIRS8[goal_dir]``."""
        gx, gy = goal

        def h(x, y):
            dx, dy = abs(x - gx), abs(y - gy)
            return max(dx, dy) + (RAIL_DIAG_COST - 1.0) * min(dx, dy)
        return (lambda x, y, d: x == gx and y == gy and d == goal_dir, h,
                lambda x, y: x == gx and y == gy)

    def _goal_edges(self, edges):
        """... of a track ending on one of the map edge lines ``edges``
        ((0, x) or (1, y))."""
        def on(x, y):
            return any((x if a == 0 else y) == v for a, v in edges)

        def h(x, y):
            return float(min(abs((x if a == 0 else y) - v) for a, v in edges))
        return (lambda x, y, d: on(x, y), h, on)

    def _goal_set(self, tiles):
        """... of a track ending on one of ``tiles`` (a junction)."""
        n = self.n
        # (a row of zeros behind the map, as in components)
        dist = [-1] * (n * n) + [0] * n
        q = [y * n + x for x, y in tiles]
        for i in q:
            dist[i] = 0
        for i in q:
            d = dist[i] + 1
            for j in (i - n, i + n):
                if dist[j] < 0:
                    dist[j] = d
                    q.append(j)
            if i % n and dist[i - 1] < 0:
                dist[i - 1] = d
                q.append(i - 1)
            if (i + 1) % n and dist[i + 1] < 0:
                dist[i + 1] = d
                q.append(i + 1)
        s = set(tiles)
        return (lambda x, y, d: (x, y) in s,
                lambda x, y: 0.7 * dist[y * n + x],
                lambda x, y: (x, y) in s)

    def _rail_route(self, start, d0: int, cost, goal) -> Optional[List[Tuple[int, int]]]:
        """Cheapest track from tile ``start`` heading ``_DIRS8[d0]`` to a
        ``goal`` (:meth:`_goal_tile`, :meth:`_goal_edges`,
        :meth:`_goal_set`).  A* over (tile, heading): straight steps,
        diagonal steps (laid as a two-tile staircase, x first, so a 45
        degree stretch is an even staircase the renderer smooths into a
        line), turns of 45 degrees (``RAIL_TURN_COST`` each: long straight
        stretches, no zig-zag) and, only where nothing else fits, of 90
        degrees (``RAIL_SHARP_COST``).  Returns the tiles after ``start``
        (4-connected), or None."""
        import heapq
        n = self.n
        D = _DIRS8
        is_goal, h, reach = goal
        if not self._rail_reachable(start, cost, reach):
            return None
        sx, sy = start
        k0 = (sy * n + sx) * 8 + d0
        best = {k0: 0.0}
        prev: Dict[int, int] = {}
        heap = [(h(sx, sy), 0.0, k0)]
        end = None
        pops = 0
        inf = math.inf
        while heap:
            _f, g, key = heapq.heappop(heap)
            if g > best.get(key, inf):
                continue
            i, d = divmod(key, 8)
            x, y = i % n, i // n
            if key != k0 and is_goal(x, y, d):
                end = key
                break
            pops += 1
            if pops > RAIL_SEARCH_MAX:
                break
            for nd in (d, (d + 1) % 8, (d - 1) % 8, (d + 2) % 8, (d - 2) % 8):
                dx, dy = D[nd]
                tx, ty = x + dx, y + dy
                if not (0 <= tx < n and 0 <= ty < n):
                    continue
                c = cost(tx, ty)
                if c is None:
                    continue
                if dx and dy:
                    cm = cost(tx, y)
                    if cm is None:
                        continue
                    step = RAIL_DIAG_COST + c + cm
                else:
                    step = 1.0 + c
                if nd != d:
                    step += RAIL_TURN_COST if (nd - d) % 2 else RAIL_SHARP_COST
                nk = (ty * n + tx) * 8 + nd
                ng = g + step
                if ng < best.get(nk, inf):
                    best[nk] = ng
                    prev[nk] = key
                    heapq.heappush(heap, (ng + h(tx, ty), ng, nk))
        if end is None:
            return None
        keys = [end]
        while keys[-1] in prev:
            keys.append(prev[keys[-1]])
        keys.reverse()
        tiles: List[Tuple[int, int]] = []
        for a, b in zip(keys, keys[1:]):
            ia, ib = a // 8, b // 8
            ax, ay, bx, by = ia % n, ia // n, ib % n, ib // n
            if ax != bx and ay != by:
                tiles.append((bx, ay))
            tiles.append((bx, by))
        return tiles

    def _ray_edge(self, x: float, y: float, ang: float) -> Tuple[int, int]:
        """The map edge line ((0, x) or (1, y)) a ray from (x, y) at ``ang``
        leaves the map by."""
        n = self.n
        ca, sa = math.cos(ang), math.sin(ang)
        tx = ((n - x) / ca if ca > 1e-9 else (-x / ca if ca < -1e-9 else math.inf))
        ty = ((n - y) / sa if sa > 1e-9 else (-y / sa if sa < -1e-9 else math.inf))
        if tx <= ty:
            return (0, n - 1 if ca > 0 else 0)
        return (1, n - 1 if sa > 0 else 0)

    def _plant_exit(self, plant: "Landmark", ang: float):
        """Where a line leaves the plant towards ``ang``: the two tiles from
        its fence ring out through its keep-out band on the side facing
        ``ang`` (as near the ray as they can be laid), and the heading out
        (``_DIRS8`` index); None if that side takes no track."""
        cx, cy = plant.tx + plant.w / 2.0, plant.ty + plant.h / 2.0
        ca, sa = math.cos(ang), math.sin(ang)
        rc = self._rc
        n = self.n
        if abs(ca) >= abs(sa):
            sgn = 1 if ca > 0 else -1
            want = cy + (plant.w / 2.0) * sa / abs(ca)
            lo, hi = plant.ty + 1, plant.ty + plant.h - 2
            x0 = plant.tx + plant.w if sgn > 0 else plant.tx - 1
            cands = [(x0, y, (sgn, 0)) for y in range(lo, hi + 1)]
            cands.sort(key=lambda c: (abs(c[1] + 0.5 - want), c[1]))
        else:
            sgn = 1 if sa > 0 else -1
            want = cx + (plant.h / 2.0) * ca / abs(sa)
            lo, hi = plant.tx + 1, plant.tx + plant.w - 2
            y0 = plant.ty + plant.h if sgn > 0 else plant.ty - 1
            cands = [(x, y0, (0, sgn)) for x in range(lo, hi + 1)]
            cands.sort(key=lambda c: (abs(c[0] + 0.5 - want), c[0]))
        for x, y, d in cands:
            pre = [(x, y), (x + d[0], y + d[1])]
            if all(0 <= u < n and 0 <= v < n and rc[v * n + u] != -1.0 for u, v in pre):
                return pre, _DIRS8.index(d)
        return None

    def _station_row(self, lm: "Landmark", inner: Tuple[float, float]):
        """A station's track row, two tiles beyond the rect at each end,
        ordered from the end nearer ``inner`` (the plant): (tiles, heading
        into the row at the inner end, heading out at the outer end)."""
        lay = landmark_layout("station", self.n, lm.orient)
        rx, ry, rw, rh = lay["rail"]
        if rw > 1:
            row = [(lm.tx + rx + k, lm.ty + ry) for k in range(-2, rw + 2)]
            d = (1, 0)
        else:
            row = [(lm.tx + rx, lm.ty + ry + k) for k in range(-2, rh + 2)]
            d = (0, 1)
        a, b = row[0], row[-1]
        if (b[0] - inner[0]) ** 2 + (b[1] - inner[1]) ** 2 < \
                (a[0] - inner[0]) ** 2 + (a[1] - inner[1]) ** 2:
            row.reverse()
            d = (-d[0], -d[1])
        return row, _DIRS8.index(d), _DIRS8.index(d)

    def _claim(self, tiles, line: bool = True) -> None:
        """Keep other track off ``tiles``; ``line``: a junction may join them."""
        n = self.n
        for x, y in tiles:
            self._rc[y * n + x] = -1.0
            if line:
                self._line_tiles.append((x, y))

    def _junctions(self, own) -> List[Tuple[int, int]]:
        """Free tiles next to the line tiles claimed so far (not ``own``):
        where a leg may join another line."""
        n, rc = self.n, self._rc
        own = set(own)
        out = set()
        for x, y in self._line_tiles:
            if (x, y) in own:
                continue
            for dx, dy in _N4:
                u, v = x + dx, y + dy
                if 0 <= u < n and 0 <= v < n and rc[v * n + u] >= 0.0:
                    out.add((u, v))
        return sorted(out)

    def _lay_run(self, run: List[Tuple[int, int]]) -> None:
        n, t = self.n, self.t
        for (x, y) in run:
            i = y * n + x
            if t[i] == MOUNTAIN:
                t[i] = ROCK
            elif t[i] == RUIN:
                t[i] = RUBBLE
            self.rail[i] = 1
            self._rc[i] = -1.0
        self.rails.append(run)

    def place_rails_v5(self) -> None:
        """Generator 5 railways (section 55): every line runs between two
        meaningful ends (the plant, a station, the map edge, a junction with
        another line), routed round what a track may not cross
        (:meth:`_rail_route`) instead of being cut into pieces.

        With stations (:meth:`place_stations`, one per spoke): each line
        runs from the plant's fence (:meth:`_plant_exit`) to the station's
        track row, through it and on to the map edge in the station's
        direction (any edge if that one is out of reach); 1, 2, 4 players
        route the outer legs as exact turned copies where they fit.  A leg
        that cannot be routed then tries to join another line (a junction);
        failing that it is left out and the line ends at the station (a
        station with neither leg runs its inner side to any edge instead).
        Without stations: one line per spoke from the plant to the edge, or
        none.  No railways on "islands"."""
        n = self.n
        if self.water == "islands":
            return
        self._rail_costs()
        self._line_tiles: List[Tuple[int, int]] = []
        c = n / 2.0
        plant = next((lm for lm in self.landmarks if lm.kind == "nuclear"), None)
        inner = (plant.tx + plant.w / 2.0, plant.ty + plant.h / 2.0) if plant else (c, c)
        stations = [lm for lm in self.landmarks if lm.kind == "station"]
        if not stations:
            if plant is None:
                return
            for ang in self.rail_angles(1):
                ex = self._plant_exit(plant, ang)
                if ex is None:
                    continue
                pre, d0 = ex
                r = self._rail_route(pre[-1], d0, self._rail_cost_fn(()),
                                     self._goal_edges([self._ray_edge(inner[0], inner[1], ang)]))
                if r is not None:
                    self._claim(pre, False)
                    self._claim(r)
                    self._lay_run(pre + r)
            self._rails_done()
            return
        rows = [self._station_row(lm, inner) for lm in stations]
        for row, _a, _b in rows:
            self._claim(row, False)
        legs_b = self._station_outer_legs(stations, rows)
        legs_a: List[Optional[List[Tuple[int, int]]]] = [None] * len(stations)
        if plant is not None:
            for j, (row, d_in, _d_out) in enumerate(rows):
                ex = self._plant_exit(plant, math.atan2(row[0][1] + 0.5 - inner[1],
                                                        row[0][0] + 0.5 - inner[0]))
                if ex is None:
                    continue
                pre, d0 = ex
                if not all(self._rail_tile_ok(*q) for q in row[:2]):
                    continue
                cost = self._rail_cost_fn({self.idx(*row[0])})
                r = self._rail_route(pre[-1], d0, cost, self._goal_tile(row[0], d_in))
                if r is not None:
                    legs_a[j] = pre + r[:-1]
                    self._claim(pre, False)
                    self._claim(r[:-1])
        # junctions for the legs still missing
        for j, (row, d_in, d_out) in enumerate(rows):
            for side in (0, 1):
                if (legs_a, legs_b)[side][j] is not None:
                    continue
                ends = row[:2] if side == 0 else row[-2:]
                if not all(self._rail_tile_ok(*q) for q in ends):
                    continue
                cost = self._rail_cost_fn(())
                own = (legs_a[j] or []) + (legs_b[j] or [])
                goals = self._junctions(own)
                if not goals:
                    continue
                start = row[0] if side == 0 else row[-1]
                head = (d_in + 4) % 8 if side == 0 else d_out
                r = self._rail_route(start, head, cost, self._goal_set(goals))
                if r is None:
                    continue
                self._claim(r)
                if side == 0:
                    legs_a[j] = r[::-1]
                else:
                    legs_b[j] = r
        # a station cut off on its outer side: its inner side to an edge
        every = self._goal_edges([(0, 0), (0, n - 1), (1, 0), (1, n - 1)])
        for j, (row, d_in, _d_out) in enumerate(rows):
            if legs_a[j] is not None or legs_b[j] is not None:
                continue
            if not all(self._rail_tile_ok(*q) for q in row[:2]):
                continue
            r = self._rail_route(row[0], (d_in + 4) % 8, self._rail_cost_fn(()), every)
            if r is not None:
                self._claim(r)
                legs_a[j] = r[::-1]
        for j, (row, _d_in, _d_out) in enumerate(rows):
            run = list(legs_a[j] or []) + (row if legs_a[j] else row[2:])
            if legs_b[j] is not None:
                run += legs_b[j]
            else:
                run = run[:-2]
            self._lay_run(run)
        self._rails_done()

    def _rails_done(self) -> None:
        n = self.n
        self.drop_broken_ruins()
        if self.rails:          # cuttings may have opened pockets: flood afresh
            self.lm_reached = bytearray(n * n)
            self._flood_reached(self.lm_reached, self._reach_seeds())

    def _station_outer_legs(self, stations, rows) -> List[Optional[List[Tuple[int, int]]]]:
        """The leg from each station's outer row end to the map edge in its
        direction from the map centre, else to any edge (None where none
        fits); exact turned copies of the first one for 1, 2, 4 players
        where they fit.  Their tiles take no other track (the caller lays
        them with the rest of each line)."""
        n = self.n
        c = n / 2.0
        k = len(stations)
        out: List[Optional[List[Tuple[int, int]]]] = [None] * k
        every = [(0, 0), (0, n - 1), (1, 0), (1, n - 1)]

        def edge_of(lm):
            sx, sy = lm.tx + lm.w / 2.0, lm.ty + lm.h / 2.0
            return self._ray_edge(sx, sy, math.atan2(sy - c, sx - c))

        if self.lm_exact and k in (2, 4):
            step = 4 // k

            def turned(x, y, j):
                for _ in range(step * j):
                    x, y = n - 1 - y, x
                return x, y

            costs = [self._rail_cost_fn(()) for j in range(k)]
            row0 = rows[0][0]
            # the copies must line up exactly (they do for exact stations)
            if all([turned(x, y, j) for x, y in row0] == rows[j][0] for j in range(k)):
                def agg(x, y):
                    worst = 0.0
                    for j in range(k):
                        v = costs[j](*turned(x, y, j))
                        if v is None:
                            return None
                        worst = max(worst, v)
                    return worst
                if all(self._rail_tile_ok(*turned(x, y, j)) for x, y in row0[-2:]
                       for j in range(k)):
                    for edges in ([edge_of(stations[0])], every):
                        r = self._rail_route(row0[-1], rows[0][2], agg, self._goal_edges(edges))
                        if r is None:
                            continue
                        legs = [[turned(x, y, j) for x, y in r] for j in range(k)]
                        flat = [q for leg in legs for q in leg]
                        if len(set(flat)) == len(flat):
                            self._claim(flat)
                            return legs
        for j, (lm, (row, _d_in, d_out)) in enumerate(zip(stations, rows)):
            cost = self._rail_cost_fn(())
            if not all(self._rail_tile_ok(*q) for q in row[-2:]):
                continue
            for edges in ([edge_of(lm)], every):
                r = self._rail_route(row[-1], d_out, cost, self._goal_edges(edges))
                if r is not None:
                    out[j] = r
                    self._claim(r)          # (the next leg keeps off it)
                    break
        return out

    # -- stations ------------------------------------------------------------
    def _station_at(self, x: int, y: int, q: int):
        """(tx, ty, layout) of a station with orientation ``q`` whose track
        row (column) runs through tile (x, y), (x, y) in its middle."""
        lay = landmark_layout("station", self.n, q)
        rx, ry, rw, rh = lay["rail"]
        if rw > 1:
            return x - (rx + rw // 2), y - ry, lay
        return x - rx, y - (ry + rh // 2), lay

    def _lm_check(self, tx: int, ty: int, W: int, H: int,
                  mnt_max: float = _LM_MOUNTAIN_MAX) -> bool:
        """Rect plus ring may take a compound (tile by tile, before the SAT
        exists): good ground, mountains <= 35%, something reached, no
        protect / oil / network / plateau / landmark / rail, far enough."""
        n, t, route = self.n, self.t, self.route_mask
        if tx < 3 or ty < 3 or tx + W > n - 3 or ty + H > n - 3:
            return False
        reach = mnt = on_route = 0
        for y in range(ty - 1, ty + H + 1):
            for x in range(tx - 1, tx + W + 1):
                i = y * n + x
                tt = t[i]
                if (_LM_BAD_LUT[tt] or self.protect[i] or self.oil_mark[i] or self.lm_mask[i]
                        or self.keep_water[i] or self.levels[i] or self.rail[i]):
                    return False
                if route is not None:
                    on_route += route[i] > 0
                reach += self.lm_reached[i]
                mnt += tt == MOUNTAIN
        if not reach or mnt > mnt_max * (W + 2) * (H + 2):
            return False
        if on_route > STATION_ROUTE_MAX * (W + 2) * (H + 2):
            return False
        return self._lm_far_enough(tx, ty, W, H)

    def _station_ok(self, x: int, y: int, q: int) -> bool:
        tx, ty, lay = self._station_at(x, y, q)
        if not self._lm_check(tx, ty, lay["W"], lay["H"], STATION_MOUNTAIN_MAX):
            return False
        rx, ry, rw, rh = lay["rail"]
        # the track row can be laid all along (and a tile beyond each end)
        return all(self._rail_tile_ok(tx + xx, ty + yy)
                   for yy in range(ry - (rh > 1), ry + rh + (rh > 1))
                   for xx in range(rx - (rw > 1), rx + rw + (rw > 1)))

    def _station_cands(self, tiles) -> List[Tuple[float, int, int, int]]:
        """(radius, x, y, q) for every tile of a planned track in the middle
        of a straight stretch of 9 tiles, both orientations for its axis."""
        c = self.n / 2.0
        out = []
        for k in range(4, len(tiles) - 4):
            x, y = tiles[k]
            (ax, ay), (bx, by) = tiles[k - 4], tiles[k + 4]
            if abs(ax - bx) + abs(ay - by) != 8 or (ax != bx and ay != by):
                continue                # (quickly: no straight stretch)
            r = math.hypot(x + 0.5 - c, y + 0.5 - c)
            if all(tiles[k + d] == (x + d, y) for d in range(-4, 5)) or \
                    all(tiles[k - d] == (x + d, y) for d in range(-4, 5)):
                out += [(r, x, y, 0), (r, x, y, 2)]
            elif all(tiles[k + d] == (x, y + d) for d in range(-4, 5)) or \
                    all(tiles[k - d] == (x, y + d) for d in range(-4, 5)):
                out += [(r, x, y, 1), (r, x, y, 3)]
        return out

    def _commit_stations(self, picks, group: int) -> None:
        n = self.n
        for x, y, q in picks:
            tx, ty, lay = self._station_at(x, y, q)
            self._lm_commit("station", tx, ty, q, group)
            rx, ry, rw, rh = lay["rail"]
            for yy in range(ry - (rh > 1) * 2, ry + rh + (rh > 1) * 2):
                for xx in range(rx - (rw > 1) * 2, rx + rw + (rw > 1) * 2):
                    if 0 <= tx + xx < n and 0 <= ty + yy < n:
                        self.station_line[(ty + yy) * n + tx + xx] = 1

    def place_stations(self) -> None:
        """Choose the spokes' tracks and one station per spoke, all or none
        (the railway is laid afterwards, through the stations).

        For radii R nearest half way out: every spoke gets a track whose
        middle run passes the point at R along its ray, with a station on
        it within ``STATION_RING_TOL`` tiles of that point (1, 2, 4
        players: spoke 0's, and its exact copies on the other spokes; a
        ring of starts: each spoke its own, so the stations are as fair as
        rotated copies).  1, 2, 4 players then also try the best-scored
        track options (:meth:`_spoke_options`) with a station anywhere on
        them.  No station: the best-scored tracks."""
        group = self._lm_group
        self._lm_group += 1
        for i, angles in enumerate(self.rail_angle_sets()):
            options = self._spoke_options(angles)
            if i == 0:
                if self.lm_exact:
                    self.spoke_polys = options[0][0][1]
                else:
                    self.spoke_polys = [opts[0][1][0] for opts in options]
            if self._stations_on(angles, options, group):
                return

    def _stations_on(self, angles, options, group: int) -> bool:
        n = self.n
        c = n / 2.0
        wanted = 0.5 * (c - 6)
        exact = self.lm_exact
        k = len(angles)
        step = 4 // k if exact else 0
        lo = max(self._spoke_ends(a)[4] for a in angles) + 5
        hi = min(self._spoke_ends(a)[5] for a in angles) - 5
        radii = sorted(range(int(math.ceil(lo)), int(hi) + 1),
                       key=lambda r: (abs(r - wanted), r))

        def turned(x, y, j):
            for _ in range(step * j):
                x, y = n - 1 - y, x
            return x, y

        def near(tiles, p):
            cs = [(math.hypot(x - p[0], y - p[1]), x, y, q)
                  for _r, x, y, q in self._station_cands(tiles)]
            return sorted(s for s in cs if s[0] <= STATION_RING_TOL)

        def try_set(spots, polys) -> bool:
            if not all(self._station_ok(*s) for s in spots):
                return False
            boxes = [self._station_at(*s) for s in spots]
            if self._lm_overlap([(tx, ty, l["W"], l["H"]) for tx, ty, l in boxes]):
                return False
            self.spoke_polys = polys
            self._commit_stations(spots, group)
            return True

        for R in radii[:40]:
            if exact:
                seen = set()
                for off in STATION_OFFSETS:
                    poly, p = self._through(angles[0], R, off)
                    if tuple(poly) in seen:
                        continue
                    seen.add(tuple(poly))
                    t0 = self._poly_tiles(poly)
                    polys = [[turned(x, y, j) for x, y in t0] for j in range(k)]
                    for _d, x, y, q in near(t0, p):
                        spots = [turned(x, y, j) + ((q + step * j) % 4,) for j in range(k)]
                        if try_set(spots, polys):
                            return True
                continue
            for off in STATION_OFFSETS:     # (the same R and offset on every spoke)
                spots, polys = [], []
                for a in angles:
                    poly, p = self._through(a, R, off)
                    tiles = self._poly_tiles(poly)
                    got = next(((x, y, q) for _d, x, y, q in near(tiles, p)
                                if self._station_ok(x, y, q)), None)
                    if got is None:
                        break
                    spots.append(got)
                    polys.append(tiles)
                if len(spots) == k and try_set(spots, polys):
                    return True
        if not exact:
            return False
        for _score, polys in options[0][:6]:
            cands = sorted(self._station_cands(polys[0]),
                           key=lambda s: (abs(s[0] - wanted), s[1], s[2], s[3]))
            for _r, x, y, q in cands[:150]:
                spots = [turned(x, y, j) + ((q + step * j) % 4,) for j in range(k)]
                if try_set(spots, polys):
                    return True
        return False

    @staticmethod
    def _lm_overlap(rects) -> bool:
        """Two of ``rects`` (tx, ty, w, h) closer than 3 tiles."""
        for i, (ax, ay, aw, ah) in enumerate(rects):
            for bx, by, bw, bh in rects[i + 1:]:
                if ax < bx + bw + 3 and bx < ax + aw + 3 and ay < by + bh + 3 and by < ay + ah + 3:
                    return True
        return False

    # -- symmetric groups ----------------------------------------------------
    def _lm_copies(self, kind: str, tx: int, ty: int, q0: int) -> List[Tuple[int, int, int]]:
        """(tx, ty, q) of the ``lm_k`` symmetric copies of a compound (the
        first is the given one): its centre turned about the map centre
        (exact quarter / half turns for 1, 2, 4 players), the layout turned
        with it where the kind allows."""
        n, k = self.n, self.lm_k
        lay0 = landmark_layout(kind, n, q0)
        cx, cy = tx + lay0["W"] / 2.0, ty + lay0["H"] / 2.0
        c = n / 2.0
        out = [(tx, ty, q0)]
        for j in range(1, k):
            if self.lm_exact:
                turns = j * (4 // k)
                rx, ry = cx, cy
                for _ in range(turns):
                    rx, ry = n - ry, rx
            else:
                a = math.tau * j / k
                ca, sa = math.cos(a), math.sin(a)
                rx = c + (cx - c) * ca - (cy - c) * sa
                ry = c + (cx - c) * sa + (cy - c) * ca
                turns = int(math.floor(a / (math.pi / 2) + 0.5))
            q = _lm_orient(kind, q0 + turns)
            lay = landmark_layout(kind, n, q)
            out.append((int(math.floor(rx - lay["W"] / 2.0 + 0.5)),
                        int(math.floor(ry - lay["H"] / 2.0 + 0.5)), q))
        return out

    def place_lm_group(self, kind: str) -> bool:
        """One symmetry group of ``kind``: random clean spots (SAT), each
        copy at its exact spot or the nearest free one within 2 tiles; all
        copies or none; rolled back if a home-field path got too long."""
        n, rng = self.n, self.lrng
        orients = _LM_ORIENTS[kind]
        lays = {q: landmark_layout(kind, n, q) for q in orients}
        cands = []
        for _ in range(4000):
            if len(cands) >= 150:
                break
            q0 = orients[rng.randrange(len(orients))]
            W, H = lays[q0]["W"], lays[q0]["H"]
            if n - 3 - W < 3 or n - 3 - H < 3:
                continue
            tx = rng.randint(3, n - 3 - W)
            ty = rng.randint(3, n - 3 - H)
            if self._lm_fast_ok(tx, ty, W, H):
                cands.append((tx, ty, q0))
        for tx, ty, q0 in cands:
            placed = [(tx, ty, q0)]
            for x, y, q in self._lm_copies(kind, tx, ty, q0)[1:]:
                W, H = lays[q]["W"], lays[q]["H"]
                spot = None
                for dx, dy in _LM_JITTER:
                    if not self._lm_fast_ok(x + dx, y + dy, W, H):
                        continue
                    rects = [(px, py, lays[pq]["W"], lays[pq]["H"]) for px, py, pq in placed]
                    if self._lm_overlap(rects + [(x + dx, y + dy, W, H)]):
                        continue
                    spot = (x + dx, y + dy, q)
                    break
                if spot is None:
                    break
                placed.append(spot)
            if len(placed) < self.lm_k:
                continue
            save = self._lm_save()
            group = self._lm_group
            for x, y, q in placed:
                self._lm_commit(kind, x, y, q, group)
            if not self._home_paths_ok():
                self._lm_restore(save)
                continue
            self._lm_group += 1
            return True
        return False

    def _store_gen3(self) -> None:
        """Copy the generator 4 results onto the map."""
        m, n = self.m, self.n
        if self.levels is not None:
            m.levels = self.levels
            m.ramps = self.ramps
            m.has_levels = any(self.levels)
        m.landmarks = list(self.landmarks)
        if self.rail is not None:
            m.rail = self.rail
        m.rails = [list(r) for r in self.rails]
        m._landmark_of = [-1] * (n * n)
        for lm in m.landmarks:
            for y in range(lm.ty, lm.ty + lm.h):
                for x in range(lm.tx, lm.tx + lm.w):
                    m._landmark_of[y * n + x] = lm.id


def _span(a: int, b: int) -> range:
    return range(a, b + 1) if b >= a else range(a, b - 1, -1)


def _angdiff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2 * math.pi) - math.pi
