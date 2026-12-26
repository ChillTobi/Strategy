"""The map being edited: tools, symmetry, undo and the file (no Qt in here)."""
from __future__ import annotations

import os
import random
from typing import List, Optional, Sequence, Tuple

from wasteland import custommap as cm
from wasteland import data
from wasteland import mapgen
from wasteland.custommap import MapSource, grown, overlap, tiles_of
from wasteland.mapgen import DIRT, MOUNTAIN, ROAD, ROCK, RUBBLE, SAND, WATER, GameMap
from wasteland.settings import max_players

#: brushes that change tiles: name -> what they do (see :meth:`MapDocument.paint`)
GROUND = {"sand": SAND, "dirt": DIRT, "rock": ROCK, "road": ROAD, "rubble": RUBBLE, "water": WATER,
          "mountain": MOUNTAIN}
SCENERY = {"dunes": 1, "forest": 2, "wrecks": 3}
LEVEL = {"flat": 0, "plateau": 1, "high": 2}
BRUSHES = (*GROUND, "ford", *SCENERY, *LEVEL, "erase")
#: tools that put something down with one click
STAMPS = ("start", "oil", "barrel", "ruin", "landmark", "bridge", "ramp", "building", "unit")
SIZES = (1, 2, 3, 5, 8, 12)
FILL = 0
RUINS = ((2, 2), (3, 2), (2, 3), (3, 3), (4, 3))
#: symmetry: number of copies (2: turned half way round, 4: by quarters)
SYMMETRY = (1, 2, 4)
UNDO_STEPS = 100

Rect = Tuple[int, int, int, int]


def turned(r: Rect, n: int, quarters: int) -> Rect:
    """A rect of an n x n map after the map was turned by ``quarters``."""
    x, y, w, h = r
    for _ in range(quarters % 4):
        x, y, w, h = n - y - h, x, h, w
    return x, y, w, h


def brush(x: int, y: int, size: int) -> List[Tuple[int, int]]:
    """The tiles under a round brush of ``size`` tiles at (x, y)."""
    x0, y0 = x - (size - 1) // 2, y - (size - 1) // 2
    c, r2 = (size - 1) / 2.0, (size / 2.0) ** 2 + (0.3 if size > 3 else 9.0)
    return [(x0 + i, y0 + j) for j in range(size) for i in range(size)
            if (i - c) ** 2 + (j - c) ** 2 <= r2]


line = mapgen.tile_line


class MapDocument:
    """A :class:`MapSource` with undo.  Painting works in strokes: :meth:`begin`, any number
    of :meth:`paint`, :meth:`end`; everything else is one step by itself."""

    def __init__(self):
        self.symmetry = 1
        self.rng = random.Random()
        self.message = ""               # why the last tool did not do (all of) what was asked
        self.reset(MapSource(96, "", self.rng.randrange(1, 10 ** 6)))

    # -- file --------------------------------------------------------------------
    def reset(self, src: MapSource, path: Optional[str] = None) -> None:
        self.src = src
        self.path = path
        self._undo: List[tuple] = []
        self._redo: List[tuple] = []
        self._before: Optional[tuple] = None
        self._now = src.state()
        self._saved = self._now if path or not self._content(src) else None

    @staticmethod
    def _content(src: MapSource) -> bool:
        return bool(src.starts or src.oil or any(src.levels) or len(set(src.ground)) > 1)

    def new(self, name: str, size: int) -> None:
        self.reset(MapSource(size, cm.clean_name(name), self.rng.randrange(1, 10 ** 6)))

    def resize(self, size: int) -> int:
        """Another size for this map (one undo step); how many objects were lost at the edge."""
        if size == self.src.size:
            return 0
        lost = self.src.resize(size)
        self._commit()
        return lost

    def generate(self, name: str, size: int, players: int, map_type: str, water: str, seed: int) -> None:
        """Start from a map of the game's generator (its fairest one for these options)."""
        m = GameMap.generate(seed, size, players, map_type=map_type, water=water,
                             generator=mapgen.GENERATOR_VERSION)
        src = MapSource.from_map(m)
        src.name = cm.clean_name(name)
        self.reset(src)

    def open(self, path: str) -> None:
        self.reset(MapSource.load(path), path)

    def target(self) -> str:
        """The file :meth:`save` writes (a map that comes with the game: a copy of it)."""
        p = cm.file_for(self.src.name)
        if self.path and not cm.is_shipped(self.path) and \
                os.path.abspath(p) != os.path.abspath(self.path):
            try:                        # (a file that is not called like its map keeps its name)
                if MapSource.load(self.path).name == self.src.name:
                    return self.path
            except cm.MapError:
                pass
        return p

    def replaces(self) -> Optional[str]:
        """Another map's file that saving would overwrite."""
        p = self.target()
        if os.path.exists(p) and (not self.path or os.path.abspath(p) != os.path.abspath(self.path)):
            return p
        return None

    def save(self) -> str:
        p = self.target()
        self.src.save(p)
        self.path = p
        self._saved = self._now
        return p

    @property
    def dirty(self) -> bool:
        return self._now != self._saved and (self._saved is not None or self._content(self.src))

    # -- undo ----------------------------------------------------------------------
    can_undo = property(lambda self: bool(self._undo))
    can_redo = property(lambda self: bool(self._redo))

    def _commit(self) -> bool:
        """Close a step: tidy up, remember what was before.  False: nothing changed."""
        self.src.tidy()
        now = self.src.state()
        if now == self._now:
            return False
        self._undo.append(self._now)
        del self._undo[:-UNDO_STEPS]
        self._redo.clear()
        self._now = now
        return True

    def undo(self) -> bool:
        return self._step(self._undo, self._redo)

    def redo(self) -> bool:
        return self._step(self._redo, self._undo)

    def _step(self, a: List[tuple], b: List[tuple]) -> bool:
        if not a:
            return False
        b.append(self._now)
        self._now = a.pop()
        self.src.set_state(self._now)
        return True

    def set_info(self, **kw) -> bool:
        """Change name, look (seed) or map type."""
        for k, v in kw.items():
            setattr(self.src, k, cm.clean_name(v) if k == "name" else v)
        return self._commit()

    # -- symmetry ----------------------------------------------------------------------
    def quarters(self) -> Sequence[int]:
        return {1: (0,), 2: (0, 2), 4: (0, 1, 2, 3)}[self.symmetry]

    def copies(self, r: Rect) -> List[Rect]:
        """A rect and its copies (each only once)."""
        return list(dict.fromkeys(turned(r, self.src.size, q) for q in self.quarters()))

    # -- brushes -------------------------------------------------------------------------
    def paint(self, tool: str, tiles: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Paint on some tiles and their copies; returns those on the map.  Call
        :meth:`end` when the stroke is over."""
        s, n = self.src, self.src.size
        out = [(x, y) for q in self.quarters() for tx, ty in tiles
               for x, y, _w, _h in (turned((tx, ty, 1, 1), n, q),) if 0 <= x < n and 0 <= y < n]
        out = list(dict.fromkeys(out))
        if tool == "erase":
            self._erase(out)
            return out
        if tool in LEVEL:               # (what stands on level ground keeps it)
            taken = {t for k, it in s.objects() if k in ("starts", "oil", "landmarks", "bridges")
                     for r in (s.parts(k, it) if k == "bridges" else [s.zone(k, it)]) for t in tiles_of(r)}
            out = [t for t in out if t not in taken]
        for x, y in out:
            i = y * n + x
            if tool in GROUND:
                t = s.ground[i] = GROUND[tool]
                s.fords[i] = s.bed[i] = 0
                if t in (WATER, MOUNTAIN):
                    s.levels[i] = s.ramps[i] = 0
                if t not in cm.OPEN_GROUND:
                    s.scenery[i] = 0
            elif tool == "ford":
                if s.ground[i] in (WATER, MOUNTAIN):
                    s.ground[i] = DIRT
                s.fords[i], s.levels[i], s.scenery[i] = 1, 0, 0
            elif tool in SCENERY:
                if s.ground[i] in (ROAD, RUBBLE):
                    s.ground[i] = DIRT
                s.scenery[i] = SCENERY[tool]
            else:
                s.levels[i] = LEVEL[tool]
        return out

    def _erase(self, tiles: List[Tuple[int, int]]) -> None:
        """Take away what stands and lies there; the ground itself stays."""
        s, n = self.src, self.src.size
        gone = set(tiles)
        for x, y in tiles:
            i = y * n + x
            s.scenery[i] = s.ramps[i] = s.fords[i] = 0
        s.keep_starts([i for i, it in enumerate(s.starts) if not gone.intersection(tiles_of(s.rect("starts", it)))])
        for k in s.SOLID[1:]:
            setattr(s, k, [it for it in getattr(s, k) if not any(gone.intersection(tiles_of(r)) for r in s.parts(k, it))])
        rails = []
        for run in s.rails:
            part: List[Tuple[int, int]] = []
            for p in run:
                if p in gone:
                    rails.append(part)
                    part = []
                else:
                    part.append(p)
            rails.append(part)
        s.rails = [r for r in rails if len(r) >= 2]
        s.streets = [st for st in s.streets if gone.isdisjoint(mapgen.street_tiles(st))]

    def area(self, tool: str, x: int, y: int) -> List[Tuple[int, int]]:
        """The connected tiles like the one at (x, y): what filling with ``tool`` changes."""
        s, n = self.src, self.src.size
        if not (0 <= x < n and 0 <= y < n):
            return []
        look = s.levels if tool in LEVEL else s.ground
        if tool in SCENERY or tool == "erase":
            look = bytearray(a * 8 + b for a, b in zip(s.ground, s.scenery))
        want = look[y * n + x]
        seen = {(x, y)}
        stack = [(x, y)]
        while stack:
            a, b = stack.pop()
            for p in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if p not in seen and 0 <= p[0] < n and 0 <= p[1] < n and look[p[1] * n + p[0]] == want:
                    seen.add(p)
                    stack.append(p)
        return list(seen)

    def end(self) -> bool:
        """The stroke is over: one undo step (False: it changed nothing)."""
        return self._commit()

    def cancel(self) -> bool:
        """Give up the stroke: everything is as it was before it (False: nothing had changed)."""
        if self.src.state() == self._now:
            return False
        self.src.set_state(self._now)
        return True

    def rail(self, tiles: Sequence[Tuple[int, int]]) -> bool:
        """Lay a railway along a line of neighbouring tiles."""
        n = self.src.size
        before = len(tiles)
        tiles = [t for t in tiles if 0 <= t[0] < n and 0 <= t[1] < n]
        if before < 2 or len(tiles) < 2:
            self.message = "Drag with the mouse to lay a railway."
            return False
        for q in self.quarters():
            self._join_rail([turned((x, y, 1, 1), n, q)[:2] for x, y in tiles])
        ok = self._commit()
        self.message = "" if ok else "No railway fits here."
        return ok

    def _join_rail(self, run: List[Tuple[int, int]]) -> None:
        """Add a track; one that starts or ends where another ends carries it on."""
        for r in self.src.rails:
            for new in (run, run[::-1]):
                if tuple(r[-1]) == new[0]:
                    r += new[1:]
                    return
                if tuple(r[0]) == new[-1]:
                    r[:0] = new[:-1]
                    return
        self.src.rails.append(run)

    def street(self, a: Tuple[int, int], b: Tuple[int, int], wide: int) -> bool:
        """A straight road from tile to tile, along an axis or at 45 degrees (section 128)."""
        n = self.src.size
        b = mapgen.snap45(a, b, n)
        for q in self.quarters():
            k = 2 - wide % 2                    # (an even road lies on the corners of its tiles)
            st = (*turned((*a, k, k), n, q)[:2], *turned((*b, k, k), n, q)[:2], wide)
            if st not in self.src.streets:
                self.src.streets.append(st)
        ok = self._commit()
        self.message = "" if ok else "The road has to begin and end on the map."
        return ok

    # -- objects -------------------------------------------------------------------------
    def item(self, tool: str, x: int, y: int, opt, to=None) -> Optional[Tuple[str, tuple]]:
        """What a stamp would put down with the mouse on tile (x, y): (list, object).
        ``opt``: the tool's option (oil kind, barrel oil, ruin size, (landmark, quarters),
        bridge width or (width, high, longest), (role, start number) of a unit or building); ``to``: the
        tile a bridge was dragged to."""
        s = self.src
        if tool == "start":
            return "starts", (x - 1, y - 1)
        if tool == "oil":
            return "oil", (x, y, "normal" if opt == "deep" else opt, int(opt == "deep"))
        if tool == "barrel":
            return "barrels", (x, y, opt)
        if tool == "ruin":
            w, h = opt
            return "ruins", (x - (w - 1) // 2, y - (h - 1) // 2, w, h, 30, 0, 50)
        if tool == "landmark":
            kind, q = opt
            q = mapgen._lm_orient(kind, q)
            lay = mapgen.landmark_layout(kind, s.size, q)
            return "landmarks", (kind, x - lay["W"] // 2, y - lay["H"] // 2, q, s.size, 0)
        if tool == "unit":
            return "units", (x, y, *opt)
        if tool == "building":
            w, h = cm.footprint(opt[0])
            bx, by = x - (w - 1) // 2, y - (h - 1) // 2
            if data.building_def("coalition", opt[0]).requires_oil_field:
                near = [f for f in s.oil if overlap(grown(s.rect("oil", f), 1), (x, y, 1, 1))]
                if near:                # (a rig snaps to its field)
                    bx, by = near[0][:2]
            return "buildings", (bx, by, *opt)
        if tool == "bridge":
            opt = opt if isinstance(opt, tuple) else (opt,)
            b = s.drag_bridge((x, y), to, *opt) if to else s.find_bridge(x, y, *opt)
            return ("bridges", b) if b else None
        return None

    def ramp_at(self, x: int, y: int) -> List[Tuple[int, int]]:
        """The tiles of the ramp that fits nearest to (x, y) and the way up: 2 wide if possible."""
        s, n = self.src, self.src.size
        if not any(s.levels):
            return []
        rim = s.rim()
        near = sorted(((a - x) ** 2 + (b - y) ** 2, a, b) for a in range(x - 2, x + 3)
                      for b in range(y - 2, y + 3) if 0 <= a < n and 0 <= b < n and b * n + a in rim)
        for _d, a, b in near:
            way = 0 if s.ramps[b * n + a] else s.ramp_way(a, b, rim)
            if way:
                dx, dy = cm._STEP[way]
                out = [(a, b)]
                s.ramps[b * n + a] = way
                for p in ((a + dy, b + dx), (a - dy, b - dx)):
                    if not s.ramps[p[1] * n + p[0]] and s.ramp_fits(p[1] * n + p[0], way, rim):
                        out.append(p)
                        break
                s.ramps[b * n + a] = 0
                return out
        return []

    def stamp(self, tool: str, x: int, y: int, opt=None, to=None) -> bool:
        """Put an object (and its copies) down.  ``message`` says what did not work."""
        s, n = self.src, self.src.size
        self.message = ""
        if not (0 <= x < n and 0 <= y < n):
            return False
        spots = [turned((x, y, 1, 1), n, q) for q in self.quarters()]
        if tool == "ramp":
            for a, b, _w, _h in spots:
                rim = s.rim()
                for i, j in self.ramp_at(a, b):
                    s.ramps[j * n + i] = s.ramp_way(i, j, rim)
            if self._commit():
                return True
            self.message = "A ramp needs a straight edge of a plateau with level ground in front."
            return False
        it = self.item(tool, x, y, opt, to)
        if it is None:
            self.message = self.why_no_bridge(x, y, opt, to)
            return False
        kind, first = it
        if tool == "ruin":
            _x, _y, w, h, *_ = first
            first = (*first[:4], int(self.rng.uniform(24, 60) + 5 * min(w, h)), self.rng.randrange(1 << 30),
                     self.rng.randrange(15, 85))
        elif tool == "landmark":
            first = (*first[:5], self.rng.randrange(1 << 16))
        want = self._turned_items(kind, first)
        done = 0
        for w in want:
            if self._put(kind, w):
                done += 1
            elif w is want[0]:
                break
        if not done:
            s.set_state(self._now)
            self.message = self.message or self._why(kind, want[0])
            return False
        ok = self._commit()
        if done < len(want):
            self.message = f"Only {done} of {len(want)} fit."
        return ok

    def why_no_bridge(self, x: int, y: int, opt, to=None) -> str:
        wide, high, longest = (*(opt if isinstance(opt, tuple) else (opt,)), None, mapgen.BRIDGE_MAX_LEN)[:3]
        b = self.item("bridge", x, y, (wide, high, cm.BRIDGE_LONGEST), to)
        if b:
            return f"This bridge would be {cm.bridge_length(b[1])} tiles long. LONGEST is set to {longest}."
        return f"A bridge needs water with flat land on both sides, {cm.BRIDGE_LONGEST} tiles apart at most."

    def _turned_items(self, kind: str, it: tuple) -> List[tuple]:
        """An object and its copies."""
        s, n = self.src, self.src.size
        out = []
        for q in self.quarters():
            x, y, w, h = turned(s.rect(kind, it), n, q)
            if kind in ("buildings", "units"):
                # a copy belongs to the player of the start's copy
                own = it[3] if not q else self._start_copy(it[3], q)
                if own is None:
                    continue
                a, b = s.rect(kind, it)[2:]
                c = (x + (w - a) // 2, y + (h - b) // 2, it[2], own)
                if not any(overlap(s.rect(kind, c), s.rect(kind, o)) for o in out):
                    out.append(c)
                continue
            if kind == "landmarks":
                o = mapgen._lm_orient(it[0], it[3] + q)
                lay = mapgen.landmark_layout(it[0], it[4], o)
                c = (it[0], x + (w - lay["W"]) // 2, y + (h - lay["H"]) // 2, o, *it[4:])
            elif kind == "ruins":
                c = (x, y, w, h, *it[4:])
            elif kind == "bridges":
                c = (x, y, w, h, it[4] ^ (q & 1), it[5])
            else:
                c = (x, y, *it[2:])
            if not any(overlap(p, r) for o in out for p in s.parts(kind, c) for r in s.parts(kind, o)):
                out.append(c)
        return out

    def _start_copy(self, i: int, q: int) -> Optional[int]:
        """The number of the start that lies where start ``i`` is after turning the map."""
        s = self.src
        if i >= len(s.starts):
            return None
        r = turned(s.rect("starts", s.starts[i]), s.size, q)
        return next((j for j, o in enumerate(s.starts) if overlap(s.rect("starts", o), r)), None)

    def wall(self, role: str, owner: int, tiles: Sequence[Tuple[int, int]]) -> bool:
        """A wall along a line of tiles, in one step."""
        self.message = ""
        put = 0
        for x, y in dict.fromkeys(tiles):
            for it in self._turned_items("buildings", (x, y, role, owner)):
                put += self._put("buildings", it)
        if not put:
            self.message = self._why("buildings", (*tiles[0], role, owner))
        return self._commit()

    #: what a new unit or building does not take the place of
    _KEEPS = {"units": ("oil", "ruins", "bridges", "buildings"), "buildings": ("oil", "bridges")}

    def _put(self, kind: str, it: tuple) -> bool:
        """Add one object in place of what is there; False: it cannot stand.  Starts stay, and
        only another landmark replaces a landmark (the eraser removes them)."""
        s = self.src
        before = s.state()
        r = [s.zone("starts", it)] if kind == "starts" else s.parts(kind, it)
        for k in s.SOLID:
            hit = s.touching(k, r)
            if k == "oil" and kind == "buildings" and data.building_def("coalition", it[2]).requires_oil_field:
                continue                # (the rig stands on it)
            if hit and (k == "landmarks" != kind or k in self._KEEPS.get(kind, ())):
                s.set_state(before)
                return False
            if k != "starts":
                setattr(s, k, [o for o in getattr(s, k) if o not in hit])
        starts = list(s.starts)
        if it in starts:
            return False
        getattr(s, kind).append(it)
        s.tidy()
        if it in getattr(s, kind) and all(p in s.starts for p in starts):
            return True
        s.set_state(before)
        return False

    def _why(self, kind: str, it: tuple) -> str:
        s, n = self.src, self.src.size
        if kind == "starts" and len(s.starts) >= max_players(n):
            return f"A map of this size holds {max_players(n)} starts at most."
        if kind == "oil" and it[2] == "sea":
            return "A field at sea needs 4 x 4 tiles of open water."
        if kind in ("buildings", "units"):
            if it[3] >= len(s.starts):
                return f"Player {it[3] + 1} has no start yet. Place start {it[3] + 1} first."
            why = s.building_stands(it) if kind == "buildings" else s.unit_stands(it)
            if why:
                return why
        x, y, w, h = s.rect(kind, it)
        b = cm.START_BORDER if kind == "starts" else 2
        if x < b or y < b or x + w > n - b or y + h > n - b:
            return "Too close to the border of the map."
        if any(overlap(s.zone("starts", o), (x, y, w, h)) for o in s.starts):
            return "Too close to a start."
        if any(overlap(s.rect("landmarks", o), (x, y, w, h)) for o in s.landmarks):
            return "A landmark is in the way. The eraser removes it."
        if kind in ("ruins", "barrels"):
            return "This needs flat, dry ground."
        return "It does not fit here."

    def grab(self, x: int, y: int) -> Optional[Tuple[str, tuple]]:
        """The object at a tile (small ones first)."""
        found = self.src.at(x, y)
        # (a rig comes before its field)
        return min(found[::-1], key=lambda f: self.src.rect(*f)[2] * self.src.rect(*f)[3]) if found else None

    def moved(self, kind: str, it: tuple, dx: int, dy: int) -> tuple:
        if kind == "landmarks":
            return (it[0], it[1] + dx, it[2] + dy, *it[3:])
        return (it[0] + dx, it[1] + dy, *it[2:])

    def move(self, kind: str, it: tuple, dx: int, dy: int) -> bool:
        """Move one object (without its copies)."""
        self.message = ""
        s = self.src
        if not (dx or dy):
            return False
        new = self.moved(kind, it, dx, dy)
        objs = getattr(s, kind)
        i = objs.index(it)
        del objs[i]
        if not self._put(kind, new):
            self.message = self._why(kind, new)
            s.set_state(self._now)
            return False
        objs = getattr(s, kind)         # (a start keeps its number)
        objs.remove(new)
        objs.insert(i, new)
        return self._commit()

    def build(self) -> GameMap:
        return self.src.build()


