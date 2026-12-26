"""Hand-made maps (docs/ARCHITECTURE.md section 120): files, checks and the finished map.

A map file is JSON in :func:`maps_dir`.  It holds the *source* of a map: the ground without
what stands on it, the plateau levels and the objects.  :meth:`MapSource.build` makes the
:class:`~wasteland.mapgen.GameMap` a game plays on; cliffs, pools, wrecked buildings, heights and
so on follow from the source, on every computer alike.  The same dict travels inside a save and
to the guests of a multiplayer game, so everything read from it is checked (:class:`MapError`)
and :meth:`MapSource.tidy` drops what cannot stand where it was put.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import data, mapgen
from .mapgen import (BRIDGE, BRIDGE_MAX_LEN, CLIFF, DIRT, GENERATOR_VERSION, MAX_LEVEL, MOUNTAIN, OIL,
                     RAMP, RAMP_E, RAMP_N, RAMP_S, RAMP_W, ROAD, ROCK, RUBBLE, RUIN, SAND, WATER,
                     Bridge, GameMap, Landmark, OilField, Ruin)
from .settings import MAP_SIZES, MAP_TYPES, RESOURCE_RESERVE_MULT, max_players, user_dir

#: 2: with units or buildings (section 127); maps without them are still written as 1
FORMAT = 3
#: tiles of water under a bridge at most, and of land under one end of an angled one
BRIDGE_LONGEST = 40
STREET_MAX = 12
SLANT_LAND = 3
#: the hand-made maps that come with the game (read only; the player's own are in maps_dir)
SHIPPED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "maps")
SUFFIX = ".json"
MAX_FILE = 4 * 1024 * 1024
MAX_NAME = 40
#: written as the generator of a save: older versions of the game refuse it instead of
#: drawing some other map under the saved units
SAVE_MARK = 1000

#: the letters of the ground layer
GROUND = {SAND: "s", DIRT: "d", ROCK: "r", ROAD: "=", RUBBLE: "u", WATER: "w", MOUNTAIN: "m"}
_LETTER = {ord(c): t for t, c in GROUND.items()}
#: the other layers and their highest value (rows of digits; left out where all are 0)
LAYERS = {"levels": MAX_LEVEL, "ramps": 4, "scenery": 3, "fords": 1, "bed": 1}
OPEN_GROUND = (SAND, DIRT, ROCK)

#: a start (its top-left tile) keeps this far from the map border
START_BORDER = 5
#: tiles round the main building that are always free, level ground
START_RING = 2
BORDER = 1                      # other objects
PLATEAU_BORDER = 3
OIL_KINDS = ("normal", "rich", "sea")
#: the biggest wrecked building (tiles)
RUIN_MAX = 8
MAX_OBJECTS = 2000
#: a gap between the starts (percent) worth telling
UNEVEN = 25

LANDMARK_KINDS = tuple(data.LANDMARK_FOOTPRINT)
#: what can stand on a map from the beginning (section 127)
UNIT_ROLES = tuple(r for r in data.ALL_UNIT_ROLES if r != "recon_scanner")
BUILDING_ROLES = tuple(r for r in data.ALL_BUILDING_ROLES if not r.startswith("garrison_"))
WALLS = ("concrete_wall", "sea_wall")
_STEP = {RAMP_N: (0, -1), RAMP_S: (0, 1), RAMP_E: (1, 0), RAMP_W: (-1, 0)}     # the way up

Rect = Tuple[int, int, int, int]


class MapError(ValueError):
    """A map file or a received map that cannot be used (the text says why)."""


def maps_dir() -> str:
    """Folder of the hand-made maps (created on demand)."""
    d = os.path.join(user_dir(), "maps")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


def clean_name(s) -> str:
    return "".join(ch for ch in str(s or "") if ch.isprintable()).strip()[:MAX_NAME]


def file_for(name: str) -> str:
    """The file a map called ``name`` is saved to."""
    base = re.sub(r"[^\w\- ]+", "_", clean_name(name)).strip(" _") or "map"
    if re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", base):      # (names Windows keeps)
        base += "_"
    return os.path.join(maps_dir(), base + SUFFIX)


def map_files(d: Optional[str] = None) -> List[str]:
    """The player's map files (or those in folder ``d``), by name."""
    d = d or maps_dir()
    try:
        names = sorted((n for n in os.listdir(d) if n.lower().endswith(SUFFIX)), key=str.lower)
    except OSError:
        return []
    return [os.path.join(d, n) for n in names]


def is_shipped(path: Optional[str]) -> bool:
    return bool(path) and os.path.dirname(os.path.abspath(path)) == SHIPPED_DIR


def footprint(role: str) -> Tuple[int, int]:
    return data.building_def("coalition", role).footprint


def overlap(a: Rect, b: Rect) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def grown(r: Rect, k: int) -> Rect:
    return r[0] - k, r[1] - k, r[2] + 2 * k, r[3] + 2 * k


def slant(a: Tuple[int, int], b: Tuple[int, int], high) -> tuple:
    """The entry of an angled bridge between two bank tiles (the left one first)."""
    return (a[0], min(a[1], b[1]), b[0] - a[0] + 1, abs(b[1] - a[1]) + 1, 2 if b[1] > a[1] else 3, int(high))


def bridge_length(it: tuple) -> int:
    """Tiles of water a bridge spans."""
    return max(1, int(math.dist(*slant_ends(it)) + 0.5) - 1) if it[4] > 1 else it[2] if it[4] else it[3]


def strip(line: Tuple[int, int, int, int], wide: float) -> List[Tuple[float, float]]:
    """The corners of a strip ``wide`` tiles across from tile to tile."""
    ax, ay, bx, by = (v + 0.5 for v in line)
    k = wide / 2.0 / math.hypot(bx - ax, by - ay)
    vx, vy = (ay - by) * k, (bx - ax) * k
    return [(ax + vx, ay + vy), (bx + vx, by + vy), (bx - vx, by - vy), (ax - vx, ay - vy)]


def slant_ends(it: tuple) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """The two bank tiles of an angled bridge."""
    x, y, w, h, way = it[:5]
    return ((x, y), (x + w - 1, y + h - 1)) if way == 2 else ((x, y + h - 1), (x + w - 1, y))


def tiles_of(r: Rect) -> List[Tuple[int, int]]:
    return [(x, y) for y in range(r[1], r[1] + r[3]) for x in range(r[0], r[0] + r[2])]


def _int(v, lo: int, hi: int, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise MapError(f"{what}: {str(v)[:30]!r} is not a whole number from {lo} to {hi}")
    return v


def _items(d: dict, key: str, width: int) -> List[list]:
    v = d.get(key, [])
    if not isinstance(v, list) or len(v) > MAX_OBJECTS:
        raise MapError(f"{key}: must be a list")
    for it in v:
        if not isinstance(it, list) or len(it) != width:
            raise MapError(f"{key}: every entry needs {width} values")
    return v


class MapSource:
    """What a map file holds.  The editor changes these fields, then calls :meth:`tidy`.

    Objects are plain tuples: ``starts`` (x, y) of the main building's top-left tile; ``oil``
    (x, y, kind, deep) of a 2x2 field; ``barrels`` (x, y, oil); ``ruins`` (x, y, w, h, height,
    style, damage percent); ``landmarks`` (kind, x, y, quarter turns, layout size, style);
    ``bridges`` (x, y, w, h, 1 = runs along x, 1 = high) of the deck, or, angled, of the box
    round the two bank tiles it joins with 2 = down to the right, 3 = up to the right instead of
    1 (section 128); ``buildings`` and
    ``units`` (x, y, role, number of the start whose player owns it, from 0); ``rails`` lists of
    tiles; ``streets`` (x0, y0, x1, y1, width) straight roads over the ground (section 128)."""

    def __init__(self, size: int, name: str = "", seed: int = 1, fill: int = SAND):
        n = self.size = int(size)
        self.name = name
        self.seed = seed
        self.map_type = "mixed"
        self.ground = bytearray([fill]) * (n * n)
        for k in LAYERS:
            setattr(self, k, bytearray(n * n))
        self.starts: List[tuple] = []
        self.oil: List[tuple] = []
        self.barrels: List[tuple] = []
        self.ruins: List[tuple] = []
        self.landmarks: List[tuple] = []
        self.bridges: List[tuple] = []
        self.buildings: List[tuple] = []
        self.units: List[tuple] = []
        self.rails: List[List[Tuple[int, int]]] = []
        self.streets: List[tuple] = []

    # -- copies ----------------------------------------------------------------
    OBJECTS = ("starts", "oil", "barrels", "ruins", "landmarks", "bridges", "buildings", "units",
               "rails", "streets")
    #: ... those that take their ground for themselves
    SOLID = OBJECTS[:-2]

    def state(self) -> tuple:
        """Everything as one comparable value (undo)."""
        return (self.name, self.seed, self.map_type, bytes(self.ground),
                tuple(bytes(getattr(self, k)) for k in LAYERS),
                tuple(tuple(map(tuple, getattr(self, k))) for k in self.OBJECTS), self.size)

    def set_state(self, s: tuple) -> None:
        self.name, self.seed, self.map_type = s[:3]
        self.size = s[6]
        self.ground = bytearray(s[3])
        for k, v in zip(LAYERS, s[4]):
            setattr(self, k, bytearray(v))
        for k, v in zip(self.OBJECTS, s[5]):
            setattr(self, k, [list(r) for r in v] if k == "rails" else list(v))

    # -- file --------------------------------------------------------------------
    def to_dict(self) -> dict:
        n = self.size
        d: dict = {"format": 3 if self.streets or any(b[4] > 1 or max(b[2:4]) > 3 * BRIDGE_MAX_LEN for b in self.bridges) else
                   2 if self.units or self.buildings else 1, "name": self.name, "size": n, "seed": self.seed,
                   "map_type": self.map_type}
        text = "".join(GROUND[t] for t in self.ground)
        d["ground"] = [text[y * n:y * n + n] for y in range(n)]
        for k in LAYERS:
            v = getattr(self, k)
            if any(v):
                text = "".join(map(str, v))
                d[k] = [text[y * n:y * n + n] for y in range(n)]
        for k in self.OBJECTS:
            if k in ("buildings", "units", "streets") and not getattr(self, k):
                continue                # (the map stays the same for older versions)
            d[k] = [[list(p) for p in it] if k == "rails" else list(it) for it in getattr(self, k)]
        return d

    @classmethod
    def from_dict(cls, d) -> "MapSource":
        """Read and check a map (:class:`MapError`)."""
        if not isinstance(d, dict) or "ground" not in d:
            raise MapError("this is not a map file")
        fmt = d.get("format")
        if isinstance(fmt, bool) or not isinstance(fmt, int) or fmt < 1:
            raise MapError("this is not a map file")
        if fmt > FORMAT:
            raise MapError("this map needs a newer version of the game")
        n = d.get("size")
        if isinstance(n, bool) or n not in MAP_SIZES.values():
            raise MapError("size: must be one of " + ", ".join(map(str, MAP_SIZES.values())))
        s = cls(n, clean_name(d.get("name")), _int(d.get("seed", 1), 0, 10 ** 13, "seed"))
        s.map_type = d.get("map_type", "mixed")
        if s.map_type not in MAP_TYPES:
            raise MapError("map_type: must be one of " + ", ".join(MAP_TYPES))

        def rows(key: str) -> str:
            v = d[key]
            if not isinstance(v, list) or len(v) != n or any(
                    not isinstance(r, str) or len(r) != n for r in v):
                raise MapError(f"{key}: must be {n} rows of {n} letters")
            return "".join(v)

        text = rows("ground")
        bad = set(text) - set(GROUND.values())
        if bad:
            raise MapError(f"ground: there is no {min(bad)!r}")
        s.ground = bytearray(text.translate(_LETTER).encode("latin-1"))
        for k, hi in LAYERS.items():
            if k in d:
                text = rows(k)
                if set(text) - set("0123456789"[:hi + 1]):
                    raise MapError(f"{k}: only digits from 0 to {hi}")
                setattr(s, k, bytearray(int(c) for c in text))
        m = n - 1
        s.starts = [(_int(x, 0, m, "starts"), _int(y, 0, m, "starts"))
                    for x, y in _items(d, "starts", 2)]
        for x, y, kind, deep in _items(d, "oil", 4):
            if kind not in OIL_KINDS:
                raise MapError(f"oil: there is no kind {str(kind)[:30]!r}")
            s.oil.append((_int(x, 0, m, "oil"), _int(y, 0, m, "oil"), kind, _int(deep, 0, 1, "oil")))
        s.barrels = [(_int(x, 0, m, "barrels"), _int(y, 0, m, "barrels"), _int(o, 10, 5000, "barrels"))
                     for x, y, o in _items(d, "barrels", 3)]
        s.ruins = [(_int(x, 0, m, "ruins"), _int(y, 0, m, "ruins"), _int(w, 1, RUIN_MAX, "ruins"),
                    _int(h, 1, RUIN_MAX, "ruins"), _int(z, 5, 200, "ruins"),
                    _int(st, 0, 1 << 30, "ruins"), _int(dm, 0, 100, "ruins"))
                   for x, y, w, h, z, st, dm in _items(d, "ruins", 7)]
        for kind, x, y, q, size, style in _items(d, "landmarks", 6):
            if kind not in LANDMARK_KINDS:
                raise MapError(f"landmarks: there is no {str(kind)[:30]!r}")
            q = _int(q, 0, 3, "landmarks")
            if q not in mapgen._LM_ORIENTS[kind]:
                raise MapError(f"landmarks: a {kind} cannot be turned like that")
            s.landmarks.append((kind, _int(x, 0, m, "landmarks"), _int(y, 0, m, "landmarks"), q,
                                _int(size, 1, 400, "landmarks"), _int(style, 0, 1 << 16, "landmarks")))
        s.bridges = [(_int(x, 0, m, "bridges"), _int(y, 0, m, "bridges"),
                      _int(w, 1, n, "bridges"), _int(h, 1, n, "bridges"), _int(o, 0, 3, "bridges"),
                      _int(hi, 0, 1, "bridges")) for x, y, w, h, o, hi in _items(d, "bridges", 6)]
        for key, roles in (("buildings", BUILDING_ROLES), ("units", UNIT_ROLES)):
            for x, y, role, owner in _items(d, key, 4):
                if role not in roles:
                    raise MapError(f"{key}: there is no {str(role)[:30]!r}")
                getattr(s, key).append((_int(x, 0, m, key), _int(y, 0, m, key), role, _int(owner, 0, 99, key)))
        s.streets = [(*(_int(v, 0, m, "streets") for v in (a, b, c, e)), _int(w, 1, STREET_MAX, "streets"))
                     for a, b, c, e, w in _items(d, "streets", 5)]
        rails = d.get("rails", [])
        if not isinstance(rails, list) or len(rails) > MAX_OBJECTS or sum(
                len(r) if isinstance(r, list) else n ** 3 for r in rails) > n * n:
            raise MapError("rails: must be lists of tiles")
        for run in rails:
            for p in run:
                if not isinstance(p, list) or len(p) != 2:
                    raise MapError("rails: must be lists of tiles")
            s.rails.append([(_int(x, 0, m, "rails"), _int(y, 0, m, "rails")) for x, y in run])
        s.tidy()
        return s

    @classmethod
    def load(cls, path: str) -> "MapSource":
        try:
            if os.path.getsize(path) > MAX_FILE:
                raise MapError("the file is too big for a map")
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except OSError as exc:
            raise MapError(exc.strerror or "the file cannot be read") from exc
        except (ValueError, RecursionError) as exc:
            if isinstance(exc, MapError):
                raise
            raise MapError("this is not a map file") from exc
        s = cls.from_dict(d)
        if not s.name:
            s.name = clean_name(os.path.splitext(os.path.basename(path))[0])
        return s

    def save(self, path: str) -> None:
        """Write the file (the old one stays until the new one is complete)."""
        d = self.to_dict()
        lines = [f"{json.dumps(k)}: " + ("[\n  " + ",\n  ".join(json.dumps(r) for r in v) + "\n ]"
                                         if isinstance(v, list) and v else json.dumps(v))
                 for k, v in d.items()]
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("{\n " + ",\n ".join(lines) + "\n}\n")
        os.replace(tmp, path)

    # -- from a generated map -----------------------------------------------------
    @classmethod
    def from_map(cls, m: GameMap) -> "MapSource":
        """The source of a finished map (the starting point for changes by hand)."""
        s = cls(m.width, seed=mapgen.variant_seed(m.seed, m.variant))
        s.map_type = m.map_type
        under = {RUIN: RUBBLE, OIL: DIRT, BRIDGE: WATER, CLIFF: ROCK, RAMP: DIRT}
        s.ground = bytearray(under.get(t, t) for t in m.tiles)
        s.levels, s.ramps = bytearray(m.levels), bytearray(m.ramps)
        s.scenery, s.fords = bytearray(m.scenery), bytearray(m.shallow)
        s.bed = bytearray(m.dry_bed or bytes(m.width * m.width))
        s.starts = [tuple(p) for p in m.start_positions]
        for f in m.oil_fields:
            x, y = min(f.tiles)
            s.oil.append((x, y, "sea" if f.offshore else "rich" if f.rich else "normal", int(f.deep)))
        s.barrels = [tuple(map(int, b)) for b in m.barrels]
        s.ruins = [(r.tx, r.ty, r.w, r.h, int(r.height), r.style, int(r.damage * 100)) for r in m.ruins]
        for lm in m.landmarks:
            size = next((k for k in (m.width, *MAP_SIZES.values())
                         if _layout_fits(lm, mapgen.landmark_layout(lm.kind, k, lm.orient))), m.width)
            s.landmarks.append((lm.kind, lm.tx, lm.ty, lm.orient, size, lm.style))
        for b in m.bridges:
            s.bridges.append(slant(*b.line, b.high) if b.line else
                             (*b.rect_tiles(), int(b.horizontal), int(b.high)))
        s.rails = [list(map(tuple, r)) for r in m.rails]
        s.streets = list(m.streets)
        for i, t in m.street_under.items():
            if s.ground[i] == ROAD:
                s.ground[i] = t
        s.tidy()
        return s

    # -- what stands where ----------------------------------------------------------
    @staticmethod
    def rect(kind: str, it: tuple) -> Rect:
        """The tiles an object covers (kind: a list of :data:`SOLID`)."""
        if kind == "starts":
            return it[0], it[1], 3, 3
        if kind == "oil":
            return it[0], it[1], 2, 2
        if kind in ("barrels", "units"):
            return it[0], it[1], 1, 1
        if kind == "buildings":
            return (it[0], it[1], *footprint(it[2]))
        if kind == "landmarks":
            lay = mapgen.landmark_layout(it[0], it[4], it[3])
            return it[1], it[2], lay["W"], lay["H"]
        return it[:4]

    @staticmethod
    def parts(kind: str, it: tuple) -> List[Rect]:
        """The same without the corners an angled bridge leaves free."""
        if kind == "bridges" and it[4] > 1:
            return [(x, y, 1, 1) for x, y, end in mapgen.slant_tiles(*slant_ends(it)) if not end]
        return [MapSource.rect(kind, it)]

    @staticmethod
    def outline(kind: str, it: tuple):
        """What the editor draws round an object: its rect, or the corners of an angled deck."""
        if kind != "bridges" or it[4] < 2:
            return MapSource.rect(kind, it)
        a, b = slant_ends(it)
        return strip((*a, *b), 1.84)

    def touching(self, kind: str, rects: Sequence[Rect]) -> List[tuple]:
        """The objects of one list that cover a part of these rects."""
        return [it for it in getattr(self, kind)
                if any(overlap(p, r) for p in self.parts(kind, it) for r in rects)]

    @staticmethod
    def zone(kind: str, it: tuple) -> Rect:
        """... with the ground round it that has to stay free and level."""
        k = {"starts": START_RING, "oil": 1, "landmarks": 1}.get(kind, 0)
        return grown(MapSource.rect(kind, it), k)

    def objects(self) -> Iterable[Tuple[str, tuple]]:
        for k in self.SOLID:
            for it in getattr(self, k):
                yield k, it

    def at(self, x: int, y: int) -> List[Tuple[str, tuple]]:
        """The objects that cover a tile."""
        return [(k, it) for k in self.SOLID for it in self.touching(k, [(x, y, 1, 1)])]

    # -- order ----------------------------------------------------------------------
    def tidy(self) -> None:
        """Make the parts fit: objects clear the ground they need, and those that cannot
        stand (off the map, on another one, a bridge without water ...) disappear."""
        n, g = self.size, self.ground
        taken: List[Rect] = []

        def fits(kind: str, it: tuple, border: int) -> bool:
            r = self.rect(kind, it)
            if not (border <= r[0] and border <= r[1] and r[0] + r[2] <= n - border
                    and r[1] + r[3] <= n - border):
                return False
            parts = self.parts(kind, it)
            if any(overlap(p, o) for p in parts for o in taken):
                return False
            taken.extend([self.zone(kind, it)] if kind == "starts" else parts)
            return True

        def level(r: Rect) -> None:
            for x, y in tiles_of(r):
                i = y * n + x
                self.levels[i] = self.ramps[i] = self.scenery[i] = self.fords[i] = 0
                if g[i] in (WATER, MOUNTAIN):
                    g[i] = ROCK if g[i] == MOUNTAIN else DIRT

        self.keep_starts([i for i, s in enumerate(self.starts) if fits("starts", s, START_BORDER)][:max_players(n)])
        for s in self.starts:
            level(self.zone("starts", s))
        self.oil = [f for f in self.oil if fits("oil", f, BORDER + 1)]
        self.landmarks = [lm for lm in self.landmarks if fits("landmarks", lm, BORDER + 1)]
        for f in self.oil:
            if f[2] != "sea":
                level(self.zone("oil", f))
                for x, y in tiles_of((f[0] - 1, f[1] + 2, 4, 3)):
                    if y < n and g[y * n + x] == MOUNTAIN:      # (it would hide the pool)
                        g[y * n + x] = ROCK
        for lm in self.landmarks:
            level(self.zone("landmarks", lm))
        # an offshore field needs open water round it
        self.oil = [f for f in self.oil if f[2] != "sea" or all(
            g[y * n + x] == WATER for x, y in tiles_of(self.zone("oil", f)))]
        self._tidy_levels()
        self.bridges = [b for b in self.bridges if self._bridge_stands(b) and fits("bridges", b, BORDER)]
        self._tidy_buildings(taken)
        flat = self.levels
        self.ruins = [r for r in self.ruins if fits("ruins", r, 0) and not any(
            flat[y * n + x] or g[y * n + x] in (WATER, MOUNTAIN) or self.fords[y * n + x]
            for x, y in tiles_of(r[:4]))]
        self.barrels = [b for b in self.barrels if 0 <= b[0] < n and 0 <= b[1] < n and
                        not flat[b[1] * n + b[0]] and not self.fords[b[1] * n + b[0]] and
                        g[b[1] * n + b[0]] not in (WATER, MOUNTAIN) and fits("barrels", b, BORDER)]
        self._tidy_units(taken)
        covered: Set[Tuple[int, int]] = {t for k, it in self.objects() if k not in ("barrels", "units")
                                         for r in self.parts(k, it) for t in tiles_of(r)}
        for x, y in covered:
            self.scenery[y * n + x] = self.fords[y * n + x] = 0
        for i, t in enumerate(g):
            if self.scenery[i] and (t not in OPEN_GROUND or self.ramps[i] or self.fords[i]):
                self.scenery[i] = 0
            if self.fords[i] and (t in (WATER, MOUNTAIN) or flat[i]):
                self.fords[i] = 0
        self._tidy_rails(covered)
        self.streets = [st for st in dict.fromkeys(self.streets) if max(st[:4]) < n and min(st[:4]) >= 0]

    def keep_starts(self, keep: Sequence[int]) -> None:
        """Only the starts with these numbers stay; units and buildings follow their owner
        and go with him."""
        if len(keep) == len(self.starts):
            return
        new = {old: i for i, old in enumerate(keep)}
        self.starts = [self.starts[i] for i in keep]
        for k in ("buildings", "units"):
            setattr(self, k, [(*it[:3], new[it[3]]) for it in getattr(self, k) if it[3] in new])

    def building_stands(self, it: tuple, rim: Optional[Set[int]] = None) -> str:
        """Why the ground does not carry a building ("": it does), by the game's rules."""
        x, y, role, _owner = it
        n, g, d = self.size, self.ground, data.building_def("coalition", role)
        w, h = d.footprint
        if not (BORDER <= x and BORDER <= y and x + w <= n - BORDER and y + h <= n - BORDER):
            return "Too close to the border of the map."
        if d.requires_oil_field:
            sea = d.water_mode == "sea"
            if any(f[:2] == (x, y) and (f[2] == "sea") == sea for f in self.oil):
                return ""
            return "This needs an oil field" + (" at sea." if sea else " on land.")
        rim = self.rim() if rim is None else rim
        wet = land = 0
        for a, b in tiles_of((x, y, w, h)):
            i = b * n + a
            if g[i] == WATER:
                wet += 1
            elif g[i] == MOUNTAIN or self.fords[i] or self.ramps[i] or i in rim:
                return "This needs flat ground."
            else:
                land += 1
        mode = d.water_mode
        if mode == "sea" and land:
            return "This stands in the water."
        if mode == "shore" and not (wet and land):
            return "This stands on the shore: partly on land, partly in the water."
        if wet and (not mode or (mode == "dual" and land)):
            return "This cannot stand in the water." if not mode else "All of it on land or all of it in the water."
        if wet and mode in ("shore", "partial"):
            if not land:
                return "A part of it has to stand on land."
            if not any(self._wet(a, b) for a, b in tiles_of(grown((x, y, w, h), 1))
                       if not (x <= a < x + w and y <= b < y + h)):
                return "There is no open water next to it."
        return ""

    def unit_stands(self, it: tuple, rim: Optional[Set[int]] = None) -> str:
        """Why a unit cannot start on its tile ("": it can)."""
        x, y, role, _owner = it
        n, d = self.size, data.unit_def("coalition", role)
        if not (BORDER <= x < n - BORDER and BORDER <= y < n - BORDER):
            return "Too close to the border of the map."
        if d.category == "air":
            return ""
        i = y * n + x
        if d.naval:
            return "" if self._wet(x, y) or self.fords[i] else "Ships need water."
        rim = self.rim() if rim is None else rim
        if self.ground[i] in (WATER, MOUNTAIN) or (i in rim and not self.ramps[i]):
            return "Units cannot stand here."
        return ""

    def _tidy_buildings(self, taken: List[Rect]) -> None:
        if not self.buildings:
            return
        rim, full, out = self.rim(), {t for r in taken for t in tiles_of(r)}, []
        for it in self.buildings:
            tiles = tiles_of(self.rect("buildings", it))
            rig = data.building_def("coalition", it[2]).requires_oil_field
            if it[3] >= len(self.starts) or self.building_stands(it, rim) or (
                    ("rig", tiles[0]) in full if rig else not full.isdisjoint(tiles)):
                continue
            full.update(tiles)
            full.add(("rig", tiles[0]))
            out.append(it)
            if not rig:
                taken.append(self.rect("buildings", it))
        self.buildings = out

    def _tidy_units(self, taken: List[Rect]) -> None:
        if not self.units:
            return
        rim, full, out = self.rim(), {t for r in taken for t in tiles_of(r)}, []
        for it in self.units:
            if it[3] < len(self.starts) and it[:2] not in full and not self.unit_stands(it, rim):
                full.add(it[:2])
                out.append(it)
        self.units = out

    def resize(self, size: int) -> int:
        """Make the map ``size`` tiles wide: the middle stays the middle.  New ground is like
        most of the open ground there is; returns how many objects were lost at the edge."""
        old, d = self.size, (size - self.size) // 2
        count = sum(1 for _ in self.objects())
        fill = max(OPEN_GROUND, key=lambda t: (self.ground.count(t), t == SAND))
        self.size = size
        for k in ("ground", *LAYERS):
            a, b = getattr(self, k), bytearray([fill if k == "ground" else 0]) * (size * size)
            lo, hi = max(0, -d), min(old, size - d)
            for y in range(lo, hi):
                b[(y + d) * size + lo + d:(y + d) * size + hi + d] = a[y * old + lo:y * old + hi]
            setattr(self, k, b)
        for k in self.SOLID:
            at = 1 if k == "landmarks" else 0
            setattr(self, k, [(*it[:at], it[at] + d, it[at + 1] + d, *it[at + 2:]) for it in getattr(self, k)])
        self.rails = [[(x + d, y + d) for x, y in run if 0 <= x + d < size and 0 <= y + d < size]
                      for run in self.rails]
        self.streets = [(a + d, b + d, c + d, e + d, w) for a, b, c, e, w in self.streets]
        self.tidy()
        return count - sum(1 for _ in self.objects())

    def rim(self) -> Set[int]:
        """The tiles at the edge of a plateau: cliffs, unless a ramp leads up there."""
        n, lv = self.size, self.levels
        out = set()
        for i, v in enumerate(lv):
            if v and any(lv[i + d] < v for d in (-n - 1, -n, -n + 1, -1, 1, n - 1, n, n + 1)):
                out.add(i)
        return out

    def _tidy_levels(self) -> None:
        n, lv, rp = self.size, self.levels, self.ramps
        if not any(lv):
            self.ramps = bytearray(n * n)
            return
        b = PLATEAU_BORDER
        for i in range(n * n):
            x, y = i % n, i // n
            if lv[i] and not (b <= x < n - b and b <= y < n - b):
                lv[i] = 0
        around = (-n - 1, -n, -n + 1, -1, 1, n - 1, n, n + 1)
        for i in [i for i, v in enumerate(lv) if v == 2]:       # (one step at a time)
            if any(lv[i + d] == 0 for d in around):
                lv[i] = 1
        for i, v in enumerate(lv):
            if v:
                for j in (i, *(i + d for d in around)):
                    if self.ground[j] in (WATER, MOUNTAIN):
                        self.ground[j] = ROCK if self.ground[j] == MOUNTAIN else DIRT
        rim = self.rim()
        again = True
        while again:
            again = False
            for i, d in enumerate(rp):
                if d and not self.ramp_fits(i, d, rim):
                    rp[i] = 0
                    again = True

    def ramp_fits(self, i: int, d: int, rim: Set[int]) -> bool:
        """Can a ramp that climbs towards ``d`` stand on the cliff tile ``i``?"""
        n, lv, rp = self.size, self.levels, self.ramps
        dx, dy = _STEP[d]
        up, side = dy * n + dx, dx * n + dy
        v = lv[i]
        if not v or i not in rim or lv[i + up] != v or i + up in rim or rp[i + up]:
            return False
        if any(lv[i - up * k] != v - 1 or i - up * k in rim or rp[i - up * k] for k in (1, 2)):
            return False
        return all(i + s in rim and lv[i + s] == v and rp[i + s] in (0, d) for s in (side, -side))

    def ramp_way(self, x: int, y: int, rim: Set[int]) -> int:
        """The way up of a ramp at (x, y), 0 = none fits."""
        return next((d for d in _STEP if self.ramp_fits(y * self.size + x, d, rim)), 0)

    def _bridge_stands(self, b: tuple) -> bool:
        x, y, w, h, along, _high = b
        n, g = self.size, self.ground
        if along > 1:
            return self._slant_stands(*slant_ends(b))
        span, wide = (w, h) if along else (h, w)
        if wide > 2 or span > BRIDGE_LONGEST or not (
                1 <= x and 1 <= y and x + w <= n - 1 and y + h <= n - 1):
            return False
        if any(g[yy * n + xx] != WATER for xx, yy in tiles_of((x, y, w, h))):
            return False
        ends = [(xx, yy + k) for k in range(wide) for xx, yy in ((x - 1, y), (x + w, y))] if along \
            else [(xx + k, yy) for k in range(wide) for xx, yy in ((x, y - 1), (x, y + h))]
        return all(g[yy * n + xx] not in (WATER, MOUNTAIN) and not self.levels[yy * n + xx]
                   for xx, yy in ends)

    def _slant_stands(self, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        """Does an angled bridge fit between two bank tiles: level ground at both ends and
        water, only water, between them?"""
        n, g = self.size, self.ground
        dx, dy = b[0] - a[0], b[1] - a[1]
        if dx < 1 or not dy or dx * dx + dy * dy > (BRIDGE_LONGEST + 1) ** 2:
            return False
        for x, y, end in mapgen.slant_tiles(a, b):
            if not (1 <= x < n - 1 and 1 <= y < n - 1):
                return False
            i = y * n + x
            if g[i] == MOUNTAIN or self.levels[i] or (end and g[i] == WATER):
                return False
        k = max(dx, abs(dy))
        wet = [g[(a[1] + round(dy * i / k)) * n + a[0] + round(dx * i / k)] == WATER for i in range(k + 1)]
        if not any(wet):
            return False
        i, j = wet.index(True), wet[::-1].index(True)
        return max(i, j) <= SLANT_LAND and all(wet[i:k + 1 - j])

    def drag_bridge(self, p: Tuple[int, int], q: Tuple[int, int], wide: int = 2,
                    high: Optional[bool] = None, longest: int = BRIDGE_MAX_LEN) -> Optional[tuple]:
        """The bridge in the direction of the line from ``p`` to ``q`` over the water it crosses
        (section 128), None = none fits.  It is as short as the banks allow."""
        n = self.size
        dx, dy = q[0] - p[0], q[1] - p[1]
        ln = math.hypot(dx, dy)
        if not ln:
            return self.find_bridge(*p, wide, high, longest)
        ux, uy = dx / ln, dy / ln

        def tile(s: float) -> Tuple[int, int]:
            return round(p[0] + ux * s), round(p[1] + uy * s)
        at = next((s / 2 for s in range(int(ln * 2) + 1) if self._wet(*tile(s / 2))), None)
        if at is None:
            return None
        if not dx or not dy:
            return self.find_bridge(*tile(at), wide, high, longest, int(not dy))

        def made(a, b) -> Optional[tuple]:
            a, b = min(a, b), max(a, b)
            if math.dist(a, b) >= longest + 1.5 or not self._slant_stands(a, b):
                return None
            up = mapgen.bridge_default_high("river", int(math.dist(a, b) + 0.5) - 1) if high is None else high
            return slant(a, b, up)
        banks = []
        for way in (-1, 1):
            ray = [tile(at + way * s / 2) for s in range(1, 2 * longest + 6)]
            dry = next((i for i, t in enumerate(ray) if not self._wet(*t)), len(ray))
            near = dict.fromkeys(ray[max(0, dry - 3):dry + 6])
            banks.append([(x + i, y + j) for x, y in near for i, j in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
                          if 0 < x + i < n - 1 and 0 < y + j < n - 1 and not self._wet(x + i, y + j)])
        found = []
        for a in dict.fromkeys(banks[0]):
            for b in dict.fromkeys(banks[1]):
                d = math.dist(a, b)
                if d <= 1:
                    continue
                turn = abs((b[0] - a[0]) * uy - (b[1] - a[1]) * ux) / d
                off = abs((a[0] + b[0] - 2 * p[0]) * uy - (a[1] + b[1] - 2 * p[1]) * ux) / 2
                if turn < 0.2:
                    found.append((d + 12 * turn + off, a, b))
        return next(filter(None, (made(a, b) for _cost, a, b in sorted(found)[:80])), None)

    def find_bridge(self, x: int, y: int, wide: int = 2, high: Optional[bool] = None,
                    longest: int = BRIDGE_MAX_LEN, way: Optional[int] = None) -> Optional[tuple]:
        """The shortest bridge over the water at (x, y), None = none fits.  ``high``: ships pass
        under it (None: from its length, as on generated maps); ``longest``: tiles of water at
        most; ``way``: 1 = only along x,
        0 = only along y."""
        n, g = self.size, self.ground
        if not (0 < x < n - 1 and 0 < y < n - 1) or g[y * n + x] != WATER:
            return None
        best = None
        for along in (1, 0) if way is None else (way,):
            dx, dy = (1, 0) if along else (0, 1)
            a = b = 0
            while a <= longest and self._wet(x - dx * (a + 1), y - dy * (a + 1)):
                a += 1
            while b <= longest and self._wet(x + dx * (b + 1), y + dy * (b + 1)):
                b += 1
            span = a + b + 1
            if span > longest:
                continue
            up = int(mapgen.bridge_default_high("river", span) if high is None else high)
            x0, y0 = x - dx * a, y - dy * a
            for k, off in ((wide, 0), (wide, -1), (1, 0)):
                r = (x0, y0 + off, span, k) if along else (x0 + off, y0, k, span)
                if self._bridge_stands((*r, along, up)):
                    if best is None or span < max(best[2:4]):
                        best = (*r, along, up)
                    break
        return best

    def _wet(self, x: int, y: int) -> bool:
        n = self.size
        return 0 <= x < n and 0 <= y < n and self.ground[y * n + x] == WATER

    def _solid(self) -> Set[Tuple[int, int]]:
        """Tiles of the compounds nobody can cross."""
        out = set()
        for kind, x, y, q, size, _st in self.landmarks:
            lay = mapgen.landmark_layout(kind, size, q)
            for bx, by, w, h in [lay["core"], *lay["block"]]:
                out.update(tiles_of((x + bx, y + by, w, h)))
        return out

    def _tidy_rails(self, covered: Set[Tuple[int, int]]) -> None:
        if not self.rails:
            return
        n, g = self.size, self.ground
        yards = {t for lm in self.landmarks for t in tiles_of(self.rect("landmarks", lm))}
        decks = {t for b in self.bridges if b[4] < 2 for t in tiles_of(b[:4])}
        blocked = (covered - yards - decks) | self._solid()
        rim = self.rim()
        out: List[List[Tuple[int, int]]] = []
        for run in self.rails:
            part: List[Tuple[int, int]] = []
            for p in run:
                i = p[1] * n + p[0]
                ok = p not in blocked and g[i] != MOUNTAIN and (g[i] != WATER or p in decks) \
                    and i not in rim
                if part and (not ok or abs(p[0] - part[-1][0]) + abs(p[1] - part[-1][1]) != 1):
                    out.append(part)
                    part = []
                if ok:
                    part.append(p)
            out.append(part)
        self.rails = [r for r in out if len(r) >= 2]
        for r in self.rails:
            for x, y in r:
                self.scenery[y * n + x] = 0

    # -- the finished map -------------------------------------------------------------
    def digest(self) -> str:
        return digest(self.to_dict())

    def build(self, resources: str = "mid") -> GameMap:
        """The map a game plays on."""
        n = self.size
        if resources not in RESOURCE_RESERVE_MULT:
            resources = "mid"
        m = GameMap(n, n, self.seed)
        t = m.tiles = bytearray(self.ground)
        m.custom = self.to_dict()
        m.generator = GENERATOR_VERSION
        m.resources, m.map_type = resources, self.map_type
        m.start_positions = [tuple(s) for s in self.starts]
        m.num_players = len(self.starts)
        m.levels, m.ramps = bytearray(self.levels), bytearray(self.ramps)
        m.has_levels = any(m.levels)
        if m.has_levels:
            for i in self.rim():
                t[i] = RAMP if m.ramps[i] else CLIFF
        m.scenery, m.shallow = bytearray(self.scenery), bytearray(self.fords)
        m.streets = list(self.streets)
        for st in m.streets:                # (over open ground; what stands there hides them)
            for x, y in mapgen.street_tiles(st):
                i = y * n + x
                if 0 <= x < n and 0 <= y < n and t[i] in (*OPEN_GROUND, RUBBLE):
                    m.street_under[i] = t[i]
                    t[i] = ROAD
                    m.scenery[i] = 0
        if any(self.bed):
            m.dry_bed = bytearray(self.bed)
        mult = data.OIL_FIELD_RESERVE * RESOURCE_RESERVE_MULT[resources]
        for x, y, kind, deep in self.oil:
            f = OilField(len(m.oil_fields), x + 1, y + 1, [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)],
                         reserve=mult * {"rich": data.RICH_FIELD_RESERVE_MULT,
                                         "sea": data.OFFSHORE_RESERVE_MULT}.get(kind, 1.0),
                         offshore=kind == "sea")
            f.rich, f.deep = kind == "rich", bool(deep) and kind != "sea"
            m.oil_fields.append(f)
            if kind != "sea":
                for xx, yy in f.tiles:
                    t[yy * n + xx] = OIL
        m.index_fields()
        m.barrels = [tuple(b) for b in self.barrels]
        for x, y, w, h, z, style, dmg in self.ruins:
            m.ruins.append(Ruin(x, y, w, h, z, style, dmg / 100.0))
            for xx, yy in tiles_of((x, y, w, h)):
                t[yy * n + xx] = RUIN
        m.ruins.sort(key=lambda r: (r.ty + r.h, r.tx))
        for x, y, w, h, along, high in self.bridges:
            if along > 1:
                a, b = ends = slant_ends((x, y, w, h, along))
                tiles = [(xx, yy) for xx, yy, _end in mapgen.slant_tiles(a, b)
                         if self.ground[yy * n + xx] == WATER]
                m.bridges.append(Bridge(len(m.bridges), tiles, w >= h, 2, ends, "river", bool(high), line=ends))
                for xx, yy in tiles:
                    t[yy * n + xx] = BRIDGE
                continue
            tiles = tiles_of((x, y, w, h))
            ends = ((x - 1, y), (x + w, y)) if along else ((x, y - 1), (x, y + h))
            m.bridges.append(Bridge(len(m.bridges), tiles, bool(along), h if along else w, ends,
                                    "river", bool(high)))
            for xx, yy in tiles:
                t[yy * n + xx] = BRIDGE
        m.index_bridges()
        m.rails = [list(r) for r in self.rails]
        for r in m.rails:
            for x, y in r:
                m.rail[y * n + x] = 1
        for it in self.landmarks:
            self._stamp(m, it)
        _heights(m)
        m.water = "islands" if self._split(m) else "normal"
        return m

    @staticmethod
    def _stamp(m: GameMap, it: tuple) -> None:
        kind, tx, ty, q, size, style = it
        n = m.width
        lay = mapgen.landmark_layout(kind, size, q)

        def there(r):
            return tx + r[0], ty + r[1], r[2], r[3]
        nuclear = kind == "nuclear"
        lm = Landmark(len(m.landmarks), kind, tx, ty, lay["W"], lay["H"], there(lay["core"]), orient=q,
                      blocks=[there(r) for r in lay["block"]], pads=[there(r) for r in lay["pad"]],
                      spots={k: (tx + x, ty + y) for k, (x, y) in lay["spots"].items()},
                      radius=data.RAD_RADIUS[n] if nuclear else 0.0,
                      uranium=data.URANIUM_PER_SITE if nuclear else 0, group=len(m.landmarks), style=style)
        for r in lm.pads:
            for x, y in tiles_of(r):
                if not m.rail[y * n + x]:
                    m.tiles[y * n + x] = ROAD
        for r in lm.blocks + [lm.site]:
            for x, y in tiles_of(r):
                m.tiles[y * n + x] = RUIN
        for x, y in tiles_of((tx, ty, lm.w, lm.h)):
            m._landmark_of[y * n + x] = lm.id
        m.landmarks.append(lm)

    @staticmethod
    def _split(m: GameMap) -> bool:
        """Is there a start no ground unit can reach from the first one?"""
        if len(m.start_positions) < 2:
            return False
        lands = land_areas(m)
        return len({lands[(y + 1) * m.width + x + 1] for x, y in m.start_positions}) > 1


def digest(d: dict) -> str:
    """Name of a map's content (its name aside): equal maps have equal ones."""
    d = {k: v for k, v in d.items() if k != "name"}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _layout_fits(lm: Landmark, lay: dict) -> bool:
    cx, cy, w, h = lay["core"]
    return (lay["W"], lay["H"]) == (lm.w, lm.h) and (lm.tx + cx, lm.ty + cy, w, h) == tuple(lm.site) \
        and [(lm.tx + x, lm.ty + y, a, b) for x, y, a, b in lay["block"]] == [tuple(r) for r in lm.blocks]


@lru_cache(maxsize=2)
def _noise(seed: int, n: int) -> Tuple[list, list, list]:
    """Height, detail and warp noise of a map (as the generator makes them)."""
    rng = random.Random(f"wasteland-custom:{seed}:{n}")
    scale = n / 96.0
    return (mapgen._fbm(rng, n, 22 * scale, 4), mapgen._fbm(rng, n, 4, 2),
            mapgen._fbm(rng, n, 10 * scale, 2))


def _heights(m: GameMap) -> None:
    rng = random.Random(f"wasteland-custom-dunes:{m.seed}")
    g = mapgen._Generator(m, rng, max(1, m.num_players), generator=GENERATOR_VERSION)
    g.elev, g.detail, g.warp = _noise(m.seed, m.width)
    g.compute_heights()


def land_areas(m: GameMap) -> List[int]:
    """Number of the connected ground every tile belongs to (0: nobody drives there)."""
    n = m.width
    free = [m.ground_passable(i % n, i // n) and m.tiles[i] != OIL for i in range(n * n)]
    out = [0] * (n * n)
    k = 0
    for start in range(n * n):
        if not free[start] or out[start]:
            continue
        k += 1
        out[start] = k
        stack = [start]
        while stack:
            i = stack.pop()
            x = i % n
            for j in (i - n, i + n, i - 1 if x else -1, i + 1 if x < n - 1 else -1):
                if 0 <= j < n * n and free[j] and not out[j]:
                    out[j] = k
                    stack.append(j)
    return out


# -- checks ---------------------------------------------------------------------------

def check(m: GameMap) -> List[Tuple[str, str, Optional[Tuple[int, int]]]]:
    """What is wrong with a map: ``(kind, text, tile or None)``, worst first.  An "error" keeps
    the map out of the game, a "warn" is worth a look."""
    from . import mapfair
    n = m.width
    starts = m.start_positions
    out: List[Tuple[str, str, Optional[Tuple[int, int]]]] = []
    if len(starts) < 2:
        out.append(("error", "The map needs at least two starts.", None))
        if not starts:
            return out
    lands = land_areas(m)
    home = [lands[(y + 1) * n + x + 1] for x, y in starts]

    def touches(f: OilField) -> Set[int]:
        return {lands[y * n + x] for a, b in f.tiles
                for x, y in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1))}

    rep = mapfair.report(m)
    for p, (x, y) in enumerate(starts):
        near = [f for f in m.land_fields() if home[p] in touches(f)
                and math.hypot(f.cx - x - 1.5, f.cy - y - 1.5) <= 17]
        if not near:
            out.append(("warn", f"Start {p + 1} has no oil field close by.", (x + 1, y + 1)))
        if rep["room"][p] < 150:
            out.append(("warn", f"Start {p + 1} has little room to build.", (x + 1, y + 1)))
    if len(set(home)) > 1:
        away = [str(p + 1) for p, h in enumerate(home) if h != home[0]]
        out.append(("warn", f"No way on land from start 1 to start{'s' if len(away) > 1 else ''} "
                    f"{', '.join(away)}: ground units need helicopters.", None))
    for f in m.land_fields():
        if not touches(f) & set(home):
            out.append(("warn", "Nobody can drive to this oil field.", (f.cx, f.cy)))
    placed = [(it[3], it[2], data.unit_def if k == "units" else data.building_def, it[:2])
              for k in ("buildings", "units") for it in (m.custom or {}).get(k, ())]
    lone = [p for p in placed if sum(p[2](f, p[1]).available for f in data.FACTION_IDS) == 1]
    if lone:
        out.append(("warn", f"{len(lone)} unit{'s' if len(lone) > 1 else ''} or buildings belong to one faction only: "
                    "a player of the other one does not get them.", tuple(lone[0][3])))
    for role in ("gunship", "bomber"):
        for p in sorted({p[0] for p in placed if p[1] == role} - {p[0] for p in placed if p[1] == "airfield"}):
            out.append(("warn", f"Player {p + 1} has a {data.unit_def('raiders', role).name} but no airfield: "
                        "it will be missing.", None))
    if mapfair.in_radiation(m):
        out.append(("warn", "An oil field lies in a nuclear plant's radiation.", None))
    if len(starts) > 1:
        what = {"home": "the way to the two nearest oil fields", "third": "the way to the third oil field",
                "enemies": "the way to the next opponents", "room": "the room to build"}
        for k, text in what.items():
            v = rep["gaps"][k]
            if v > UNEVEN and max(rep[k]) < mapfair.INF:
                p = rep[k].index(max(rep[k]) if k != "room" else min(rep[k]))
                out.append(("warn", f"Uneven: {text} differs by {v}%. Start {p + 1} is worst off.",
                            (starts[p][0] + 1, starts[p][1] + 1)))
        if len(set(home)) == 1:
            for (a, b), k in rep["routes"].items():
                if k < 2:
                    out.append(("warn", f"Only one way leads from start {a + 1} to start {b + 1}.", None))
    out.sort(key=lambda p: p[0] != "error")
    return out


def playable(d: dict) -> bool:
    return len(d.get("starts", ())) >= 2


# -- for the game's menus ----------------------------------------------------------------

_LISTED: Dict[tuple, Optional[dict]] = {}


def shipped() -> List[dict]:
    """The maps that come with the game, like :func:`available`."""
    return available(SHIPPED_DIR)


def available(folder: Optional[str] = None) -> List[dict]:
    """The player's maps a game can be played on (their dicts), by name.  Broken and unfinished
    files are left out; a file is only read again after it changed."""
    out = []
    for path in map_files(folder):
        try:
            st = os.stat(path)
        except OSError:
            continue
        key = (path, st.st_mtime_ns, st.st_size)
        if key not in _LISTED:
            try:
                d = MapSource.load(path).to_dict()
            except MapError:
                d = None
            _LISTED[key] = d if d is not None and playable(d) else None
        if _LISTED[key] is not None:
            out.append(_LISTED[key])
    return sorted(out, key=lambda d: d["name"].lower())


def checked(d) -> dict:
    """A map from outside (a save, another player) as a safe, tidy dict."""
    s = MapSource.from_dict(d).to_dict()
    if not playable(s):
        raise MapError("the map needs at least two starts")
    return s


def size_name(n: int) -> str:
    return next((k for k, v in MAP_SIZES.items() if v == n), "medium")


def summary(d: dict) -> str:
    n = d["size"]
    return f"{size_name(n).title()} {n}x{n} - {len(d['starts'])} players"
