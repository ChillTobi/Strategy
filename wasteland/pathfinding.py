"""A* path finding on the tile grid.

The :class:`PathFinder` keeps a padded passability grid (one byte per tile,
with a one-tile blocked border so the inner loop needs no bounds checks).
The static terrain part is computed once from the :class:`GameMap`; buildings
are layered on top with :meth:`PathFinder.set_blocked`.

Features
--------
* 8-neighbour A* with the octile heuristic; diagonal steps never cut corners
  (both orthogonal neighbours must be passable).
* Connected components (4-connectivity, which is exactly equivalent to
  8-connectivity without corner cutting) are cached and recomputed lazily
  when buildings change.  A request whose goal lies in another component, or
  on a blocked tile, is redirected to the nearest tile reachable from the
  start - unreachable goals therefore never trigger a full-map search.
  Goals whose ring search finds nothing (far across an ocean, section 47)
  are cached per 4x4 block and fall back to the nearest tile of the start's
  component (:meth:`PathFinder.far_goal_tile`): the unit drives to its shore.
* An expansion cap; when it is hit the path to the explored node closest to
  the goal is returned.
* Sliced searches (:meth:`PathFinder.start_search`): one long search can be
  spread over several simulation ticks so a single cross-map request never
  blows the per-tick path budget.
* Paths are smoothed by "string pulling": collinear tiles are dropped and
  corners that can see each other (with a clearance margin for the unit's
  width) are joined, leaving a short list of world-pixel waypoints.
* A soft cost overlay (burning fields, see :meth:`PathFinder.add_fire`):
  burning tiles stay passable but cost ``fire_cost`` extra, so A* routes
  around a fire when a reasonable detour exists and goes through it
  otherwise (a unit is never trapped); smoothing never cuts a corner
  through a burning tile.
* A static cost layer under it (radiation zones, see
  :meth:`PathFinder.add_static_cost`): fires come and go on top of it
  without erasing it; smoothing never cuts through it either.

Everything is deterministic and pure Python.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Callable, List, Optional, Sequence, Tuple

from .settings import TILE

SQRT2 = math.sqrt(2.0)
#: default A* expansion cap per request
MAX_EXPANSIONS = 20000
#: heuristic weight (> 1 trades a little optimality for far fewer expansions)
HEURISTIC_WEIGHT = 1.5
#: path smoothing joins corners at most this far apart (px)
SMOOTH_REACH_PX = 16 * TILE
#: line-of-sight samples (see ``PathFinder.work``) that cost about as much
#: time as one A* expansion
LINE_STEPS_PER_EXPANSION = 5
#: default radius (tiles) of :meth:`PathFinder.nearest_passable`
NEAR_RADIUS = 64
#: most entries of the unreachable-goal cache before it is emptied
NEAR_CACHE_MAX = 4096
#: "not computed yet" marker of the unreachable-goal cache
_UNSET = object()

Waypoint = Tuple[float, float]


class PathFinder:
    """Grid path finder for ground units.

    ``terrain_passable(tx, ty) -> bool`` gives the static terrain passability
    (normally ``GameMap.ground_passable``); building tiles are added and
    removed with :meth:`set_blocked`.
    """

    def __init__(self, width: int, height: int,
                 terrain_passable: Callable[[int, int], bool]):
        self.width = width
        self.height = height
        self.pw = pw = width + 2               # padded width
        self.size = pw * (height + 2)
        static = bytearray(self.size)
        for ty in range(height):
            row = (ty + 1) * pw + 1
            for tx in range(width):
                if terrain_passable(tx, ty):
                    static[row + tx] = 1
        #: static terrain passability (padded); changes only through
        #: :meth:`set_terrain` (bridges) and :meth:`reset_static`
        self.static = static
        #: current passability = terrain and no building (padded)
        self.grid = bytearray(static)
        self._blocked_count = bytearray(self.size)
        # search scratch arrays (invalidated by bumping their stamp): one set for
        # ordinary searches, one for the sliced search of start_search()
        self._scratch = _Scratch(self.size)
        self._bg_scratch = _Scratch(self.size)
        self._bg_search: Optional["PathSearch"] = None
        # index -> padded column / row (avoids divmod in the A* inner loop)
        self._xs = [i % pw for i in range(self.size)]
        self._ys = [i // pw for i in range(self.size)]
        self._comp: List[int] = []
        self._comp_dirty = True
        # components of the terrain alone (buildings ignored; bridges count)
        self._tcomp: List[int] = []
        self._tcomp_dirty = True
        #: bumped whenever the terrain components may change (a deck falls or
        #: is rebuilt: :meth:`set_terrain`; :meth:`reset_static`); callers
        #: cache terrain-component derived data on it (section 47)
        self.tcomp_version = 0
        #: bumped by :meth:`reset_static` only (the whole terrain re-read)
        self.static_version = 0
        #: unreachable-goal cache (section 47): ``(gx >> 2, gy >> 2, comp)`` ->
        #: fallback tile (or None) of a 4x4 goal block that has no tile of
        #: ``comp`` within ``NEAR_RADIUS + 3`` (so every goal of the block
        #: fails the ring search); emptied whenever ``_comp`` is relabelled
        self._near_cache: dict = {}
        #: exact goals whose ring search failed but whose block could not be
        #: proven to fail: ``(gx, gy, comp)`` -> fallback tile (or None)
        self._near_exact: dict = {}
        #: failed ring searches so far (statistics for tests / profiling)
        self.near_failures = 0
        # neighbour table: (offset, cost, ortho_a, ortho_b) - ortho 0 = straight move
        self._nbrs = (
            (1, 1.0, 0, 0), (-1, 1.0, 0, 0), (pw, 1.0, 0, 0), (-pw, 1.0, 0, 0),
            (pw + 1, SQRT2, 1, pw), (pw - 1, SQRT2, -1, pw),
            (-pw + 1, SQRT2, 1, -pw), (-pw - 1, SQRT2, -1, -pw),
        )
        #: statistics of the last request (for tests / profiling)
        self.last_expansions = 0
        #: running count of line-of-sight samples (smoothing, shared paths);
        #: lets callers budget that work deterministically
        self.work = 0
        #: soft cost overlay: number of burning fields per tile (padded) and
        #: the extra A* cost of stepping onto each tile
        self.fire = bytearray(self.size)
        self.extra = [0.0] * self.size
        #: tiles that currently burn (0: the overlay is empty)
        self.fire_tiles = 0
        #: extra cost of one burning tile (World sets data.FIRE_PATH_COST)
        self.fire_cost = 8.0
        #: static cost layer (radiation zones, section 46): ``extra`` is
        #: ``base`` plus the fire cost of burning tiles; fires never erase it
        self.base = [0.0] * self.size
        #: tiles with a static cost (0: the layer is empty)
        self.base_tiles = 0

    # ------------------------------------------------------------------
    # grid access
    # ------------------------------------------------------------------
    def index(self, tx: int, ty: int) -> int:
        """Padded grid index of tile (tx, ty)."""
        return (ty + 1) * self.pw + tx + 1

    def tile_of(self, idx: int) -> Tuple[int, int]:
        """Tile coordinates of a padded grid index."""
        y, x = divmod(idx, self.pw)
        return x - 1, y - 1

    def passable(self, tx: int, ty: int) -> bool:
        """Terrain passable and no building on the tile."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return self.grid[(ty + 1) * self.pw + tx + 1] == 1
        return False

    def terrain_passable(self, tx: int, ty: int) -> bool:
        """Static terrain passability (cached)."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return self.static[(ty + 1) * self.pw + tx + 1] == 1
        return False

    def set_blocked(self, tx: int, ty: int, blocked: bool) -> None:
        """Add (``blocked=True``) or remove a building block on a tile."""
        if not (0 <= tx < self.width and 0 <= ty < self.height):
            return
        i = (ty + 1) * self.pw + tx + 1
        c = self._blocked_count[i]
        c = c + 1 if blocked else max(0, c - 1)
        self._blocked_count[i] = c
        new = 1 if (self.static[i] and c == 0) else 0
        if new != self.grid[i]:
            self.grid[i] = new
            self._comp_dirty = True

    def set_terrain(self, tx: int, ty: int, passable: bool) -> None:
        """Change the terrain passability of one tile (a bridge deck falling
        or being rebuilt); building blocks on the tile stay counted."""
        if not (0 <= tx < self.width and 0 <= ty < self.height):
            return
        i = (ty + 1) * self.pw + tx + 1
        s = 1 if passable else 0
        if self.static[i] != s:
            self.static[i] = s
            self._tcomp_dirty = True
            self.tcomp_version += 1
        new = 1 if (s and self._blocked_count[i] == 0) else 0
        if new != self.grid[i]:
            self.grid[i] = new
            self._comp_dirty = True

    def add_fire(self, tx: int, ty: int, delta: int) -> None:
        """Add (``delta`` > 0) or remove (< 0) burning fields on a tile.

        Burning tiles stay passable; they only cost ``fire_cost`` extra.
        """
        if not (0 <= tx < self.width and 0 <= ty < self.height):
            return
        i = (ty + 1) * self.pw + tx + 1
        old = self.fire[i]
        new = min(255, max(0, old + delta))
        if new == old:
            return
        self.fire[i] = new
        if old == 0:
            self.fire_tiles += 1
            self.extra[i] = self.base[i] + self.fire_cost
        elif new == 0:
            self.fire_tiles -= 1
            self.extra[i] = self.base[i]

    def clear_fire(self) -> None:
        """Remove the whole fire overlay (the static cost layer stays)."""
        if self.fire_tiles:
            self.fire = bytearray(self.size)
            self.extra = list(self.base)
            self.fire_tiles = 0

    def add_static_cost(self, tx: int, ty: int, cost: float) -> None:
        """Add ``cost`` to the static A* cost of tile (tx, ty) (radiation,
        section 46): the tile stays passable, fires add on top of it."""
        if not (0 <= tx < self.width and 0 <= ty < self.height) or cost == 0.0:
            return
        i = (ty + 1) * self.pw + tx + 1
        old = self.base[i]
        new = max(0.0, old + cost)
        self.base[i] = new
        if old <= 0.0 < new:
            self.base_tiles += 1
        elif new <= 0.0 < old:
            self.base_tiles -= 1
        self.extra[i] = new + (self.fire_cost if self.fire[i] else 0.0)

    def clear_static_cost(self) -> None:
        """Remove the whole static cost layer (fires stay)."""
        if self.base_tiles:
            self.base = [0.0] * self.size
            self.base_tiles = 0
            fc = self.fire_cost
            self.extra = [fc if f else 0.0 for f in self.fire]

    def static_cost(self, tx: int, ty: int) -> float:
        """Static A* cost of tile (tx, ty) (0 outside every zone)."""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return self.base[(ty + 1) * self.pw + tx + 1]
        return 0.0

    def burning(self, tx: int, ty: int) -> bool:
        """Is tile (tx, ty) inside a burning field?"""
        if 0 <= tx < self.width and 0 <= ty < self.height:
            return self.fire[(ty + 1) * self.pw + tx + 1] > 0
        return False

    def reset_static(self, terrain_passable: Callable[[int, int], bool]) -> None:
        """Recompute the terrain layer for the whole map (after editing map
        tiles, e.g. in tests; single tiles: :meth:`set_terrain`)."""
        pw = self.pw
        static = bytearray(self.size)
        for ty in range(self.height):
            row = (ty + 1) * pw + 1
            for tx in range(self.width):
                if terrain_passable(tx, ty):
                    static[row + tx] = 1
        self.static = static
        self._tcomp_dirty = True
        self.tcomp_version += 1
        self.static_version += 1
        for i in range(self.size):
            self.grid[i] = 1 if (static[i] and self._blocked_count[i] == 0) else 0
        self._comp_dirty = True

    # ------------------------------------------------------------------
    # connected components
    # ------------------------------------------------------------------
    def _components(self) -> List[int]:
        if not self._comp_dirty:
            return self._comp
        self._comp = self._label(self.grid)
        self._comp_dirty = False
        if self._near_cache or self._near_exact:
            self._near_cache = {}
            self._near_exact = {}
        return self._comp

    def terrain_component(self, tx: int, ty: int) -> int:
        """Component label of a tile on the terrain alone (buildings and
        walls ignored; 0 = impassable terrain): which land a fallen bridge
        cut off, whatever stands on it."""
        if not (0 <= tx < self.width and 0 <= ty < self.height):
            return 0
        if self._tcomp_dirty:
            self._tcomp = self._label(self.static)
            self._tcomp_dirty = False
        return self._tcomp[self.index(tx, ty)]

    def _label(self, grid) -> List[int]:
        """4-connected component labels of the cells set in ``grid``."""
        pw = self.pw
        comp = [0] * self.size
        label = 0
        for start in range(self.size):
            if not grid[start] or comp[start]:
                continue
            label += 1
            comp[start] = label
            dq = deque((start,))
            pop = dq.popleft
            push = dq.append
            while dq:
                i = pop()
                for j in (i + 1, i - 1, i + pw, i - pw):
                    if grid[j] and not comp[j]:
                        comp[j] = label
                        push(j)
        return comp

    def component(self, tx: int, ty: int) -> int:
        """Connected-component label of a tile (0 = impassable)."""
        if not (0 <= tx < self.width and 0 <= ty < self.height):
            return 0
        return self._components()[self.index(tx, ty)]

    def reachable(self, ax: int, ay: int, bx: int, by: int) -> bool:
        """True if tile b can be reached from tile a by ground."""
        ca = self.component(ax, ay)
        return ca != 0 and ca == self.component(bx, by)

    def nearest_passable(self, tx: int, ty: int, comp: int = 0,
                         max_radius: int = NEAR_RADIUS) -> Optional[Tuple[int, int]]:
        """Nearest passable tile to (tx, ty), optionally in component ``comp``.

        Searches square rings of growing radius and returns the closest
        (Euclidean) candidate of the first ring that has any.  With ``comp``
        a goal block known to be far from every tile of ``comp`` answers
        None at once (the unreachable-goal cache, section 47; exact: it only
        holds blocks proven to fail for every goal in them).
        """
        comps = self._components() if comp else None
        w, h = self.width, self.height
        tx = min(max(tx, 0), w - 1)
        ty = min(max(ty, 0), h - 1)
        if comps is not None and max_radius <= NEAR_RADIUS:
            if ((tx >> 2, ty >> 2, comp) in self._near_cache
                    or (tx, ty, comp) in self._near_exact):
                return None
        best = self._ring_scan(tx, ty, comps, comp, 0, max_radius)
        if best is None and comps is not None and max_radius == NEAR_RADIUS:
            self._note_far(tx, ty, comp, comps)
        return best

    def _ring_scan(self, tx: int, ty: int, comps, comp: int, r0: int,
                   r1: int) -> Optional[Tuple[int, int]]:
        """The ring search of :meth:`nearest_passable` over radii r0..r1."""
        grid = self.grid
        w, h = self.width, self.height
        pw = self.pw
        for r in range(r0, r1 + 1):
            best = None
            bestd = 1e18
            x0, x1, y0, y1 = tx - r, tx + r, ty - r, ty + r
            for y in range(max(0, y0), min(h - 1, y1) + 1):
                edge = y == y0 or y == y1
                xs = range(max(0, x0), min(w - 1, x1) + 1) if edge else (x0, x1)
                row = (y + 1) * pw + 1
                for x in xs:
                    if x < 0 or x >= w:
                        continue
                    i = row + x
                    if not grid[i]:
                        continue
                    if comps is not None and comps[i] != comp:
                        continue
                    d = (x - tx) ** 2 + (y - ty) ** 2
                    if d < bestd:
                        bestd = d
                        best = (x, y)
            if best is not None:
                return best
            if x0 < 0 and y0 < 0 and x1 >= w and y1 >= h:
                break
        return None

    def _note_far(self, tx: int, ty: int, comp: int, comps) -> None:
        """The ring search for goal (tx, ty) in ``comp`` failed: remember it.
        When the next 3 rings are empty too, no goal of its 4x4 block can
        reach a tile of ``comp`` within ``NEAR_RADIUS`` (their squares lie
        inside this one), so the whole block is cached; else only this goal."""
        self.near_failures += 1
        if len(self._near_cache) + len(self._near_exact) >= NEAR_CACHE_MAX:
            self._near_cache = {}
            self._near_exact = {}
        if self._ring_scan(tx, ty, comps, comp, NEAR_RADIUS + 1, NEAR_RADIUS + 3) is None:
            self._near_cache.setdefault((tx >> 2, ty >> 2, comp), _UNSET)
        else:
            self._near_exact.setdefault((tx, ty, comp), _UNSET)

    def far_goal_tile(self, tx: int, ty: int, comp: int) -> Optional[Tuple[int, int]]:
        """Fallback of a goal (tx, ty) whose ring search for ``comp`` failed
        (section 47): the nearest tile of ``comp`` to the goal's 4x4 block,
        from a search over the rest of the map, cached per block - so a far
        click across an ocean takes the unit to its nearest shore.  The
        answer depends on the block only (deterministic whatever the cache
        holds).  None if ``comp`` has no tile at all."""
        comps = self._components()
        w, h = self.width, self.height
        tx = min(max(tx, 0), w - 1)
        ty = min(max(ty, 0), h - 1)
        key = (tx >> 2, ty >> 2, comp)
        cache = self._near_cache
        hit = cache.get(key, _UNSET) if key in cache else self._near_exact.get(
            (tx, ty, comp), _UNSET)
        if hit is not _UNSET:
            return hit
        # the block's centre lies within 3 tiles of every goal of the block,
        # whose search found nothing within NEAR_RADIUS: nothing of ``comp``
        # within NEAR_RADIUS - 3 of the centre either
        cx = min((tx >> 2) * 4 + 2, w - 1)
        cy = min((ty >> 2) * 4 + 2, h - 1)
        best = self._ring_scan(cx, cy, comps, comp, NEAR_RADIUS - 3, max(w, h))
        if key in cache:
            cache[key] = best
        elif (tx, ty, comp) in self._near_exact:
            self._near_exact[(tx, ty, comp)] = best
        return best

    # ------------------------------------------------------------------
    # A*
    # ------------------------------------------------------------------
    def _endpoints(self, sx: int, sy: int, gx: int, gy: int
                   ) -> Optional[Tuple[int, int, int, int]]:
        """Start / goal tiles actually searched (blocked or unreachable ends are
        replaced by the nearest suitable tile); None if the start is stuck."""
        if not self.passable(sx, sy):
            near = self.nearest_passable(sx, sy, max_radius=6)
            if near is None:
                return None
            sx, sy = near
        comp = self.component(sx, sy)
        gx = min(max(gx, 0), self.width - 1)
        gy = min(max(gy, 0), self.height - 1)
        if self.component(gx, gy) != comp:
            near = self.nearest_passable(gx, gy, comp)
            if near is None:
                # far across the water (section 47): the nearest shore
                near = self.far_goal_tile(gx, gy, comp)
                if near is None:
                    return sx, sy, sx, sy
            gx, gy = near
        return sx, sy, gx, gy

    def find_tiles(self, sx: int, sy: int, gx: int, gy: int,
                   max_expansions: int = MAX_EXPANSIONS,
                   extra: Optional[List[float]] = None) -> List[Tuple[int, int]]:
        """Raw A* tile path from (sx, sy) to (gx, gy), both ends included.

        Blocked / unreachable goals are replaced by the nearest tile reachable
        from the start.  Returns ``[]`` if the start has no passable tile
        nearby.

        ``extra`` replaces :attr:`extra` (the per-tile cost overlay) for this
        one search: a private list of length :attr:`size` that the caller
        builds fresh (e.g. ``list(pf.extra)`` plus its own costs).
        """
        self.last_expansions = 0
        ends = self._endpoints(sx, sy, gx, gy)
        if ends is None:
            return []
        sx, sy, gx, gy = ends
        if (sx, sy) == (gx, gy):
            return [(sx, sy)]
        search = _AStar(self, self._scratch, self.index(sx, sy), self.index(gx, gy),
                        max_expansions, extra=extra)
        search.run(max_expansions)
        self.last_expansions = search.expansions
        return search.tiles()

    def start_search(self, x0: float, y0: float, x1: float, y1: float,
                     clearance: float = 10.0,
                     max_expansions: int = MAX_EXPANSIONS) -> "PathSearch":
        """Begin a world-px path search that can be run in slices.

        Call :meth:`PathSearch.run` with an expansion budget until it returns
        True, then read :meth:`PathSearch.path` (the same result
        :meth:`find_path` gives).  Only one sliced search can be in progress
        at a time: starting a new one abandons the previous one.  Searches
        done with :meth:`find_path` / :meth:`find_tiles` in between are fine.
        """
        if self._bg_search is not None:
            self._bg_search.abandon()
        s = PathSearch(self, x0, y0, x1, y1, clearance, max_expansions)
        self._bg_search = s if not s.done else None
        return s

    def _astar(self, start: int, goal: int, max_exp: int) -> List[Tuple[int, int]]:
        search = _AStar(self, self._scratch, start, goal, max_exp)
        search.run(max_exp)
        self.last_expansions = search.expansions
        return search.tiles()

    # ------------------------------------------------------------------
    # smoothing
    # ------------------------------------------------------------------
    def line_clear(self, x0: float, y0: float, x1: float, y1: float,
                   clearance: float = 10.0, avoid_fire: bool = True) -> bool:
        """True if a unit of half-width ``clearance`` (px) can drive straight
        from (x0, y0) to (x1, y1) without touching a blocked tile (nor, with
        ``avoid_fire``, a burning one or one of the static cost layer: the
        line's centre must stay out of the cost overlay)."""
        fire = self.fire if (avoid_fire and self.fire_tiles) else None
        base = self.base if (avoid_fire and self.base_tiles) else None
        dx = x1 - x0
        dy = y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return self.passable(int(x0 // TILE), int(y0 // TILE))
        steps = int(length / 8.0) + 1
        self.work += steps
        ux = dx / length
        uy = dy / length
        px = -uy * clearance
        py = ux * clearance
        grid = self.grid
        pw = self.pw
        w, h = self.width, self.height
        sx = dx / steps
        sy = dy / steps
        for s in range(steps + 1):
            cx = x0 + sx * s
            cy = y0 + sy * s
            for ox, oy in ((0.0, 0.0), (px, py), (-px, -py)):
                tx = int((cx + ox) // TILE)
                ty = int((cy + oy) // TILE)
                if tx < 0 or ty < 0 or tx >= w or ty >= h or not grid[(ty + 1) * pw + tx + 1]:
                    return False
            if fire is not None or base is not None:
                j = (int(cy // TILE) + 1) * pw + int(cx // TILE) + 1
                if (fire is not None and fire[j]) or (base is not None and base[j] > 0.0):
                    return False
        return True

    def smooth(self, tiles: Sequence[Tuple[int, int]], clearance: float = 10.0,
               start: Optional[Waypoint] = None) -> List[Waypoint]:
        """Turn a tile path into a short list of world-px waypoints."""
        if not tiles:
            return []
        half = TILE / 2
        # 1) keep only the tiles where the direction changes
        corners = [tiles[0]]
        for i in range(1, len(tiles) - 1):
            ax, ay = tiles[i - 1]
            bx, by = tiles[i]
            cx, cy = tiles[i + 1]
            if (bx - ax, by - ay) != (cx - bx, cy - by):
                corners.append(tiles[i])
        if len(tiles) > 1:
            corners.append(tiles[-1])
        pts = [(tx * TILE + half, ty * TILE + half) for tx, ty in corners]
        if start is not None:
            pts[0] = start
        # 2) string pulling between corners
        out = [pts[0]]
        anchor = pts[0]
        i = 1
        n = len(pts)
        reach2 = SMOOTH_REACH_PX * SMOOTH_REACH_PX
        while i < n:
            j = i
            # extend as far as the anchor can see (but not too far: each try
            # re-checks the whole line, which gets expensive on long paths)
            while j + 1 < n:
                nx, ny = pts[j + 1]
                if (nx - anchor[0]) ** 2 + (ny - anchor[1]) ** 2 > reach2:
                    break
                if not self.line_clear(anchor[0], anchor[1], nx, ny, clearance):
                    break
                j += 1
            out.append(pts[j])
            anchor = pts[j]
            i = j + 1
        return out[1:] if start is not None else out

    def find_path(self, x0: float, y0: float, x1: float, y1: float,
                  clearance: float = 10.0,
                  max_expansions: int = MAX_EXPANSIONS) -> List[Waypoint]:
        """World-px path from (x0, y0) to (x1, y1) as smoothed waypoints.

        The returned list excludes the start point.  If the goal tile is
        reachable the last waypoint is exactly (x1, y1); otherwise it is the
        centre of the nearest reachable tile.  Returns ``[]`` when no move is
        possible.
        """
        sx, sy = int(x0 // TILE), int(y0 // TILE)
        gx, gy = int(x1 // TILE), int(y1 // TILE)
        tiles = self.find_tiles(sx, sy, gx, gy, max_expansions)
        return self._waypoints(tiles, x0, y0, x1, y1, clearance)

    def _waypoints(self, tiles: Sequence[Tuple[int, int]], x0: float, y0: float,
                   x1: float, y1: float, clearance: float) -> List[Waypoint]:
        """Smoothed world-px waypoints of a tile path (see :meth:`find_path`)."""
        if not tiles:
            return []
        sx, sy = int(x0 // TILE), int(y0 // TILE)
        gx, gy = int(x1 // TILE), int(y1 // TILE)
        start_ok = self.passable(sx, sy)
        if len(tiles) == 1:
            pts = [(tiles[0][0] * TILE + TILE / 2, tiles[0][1] * TILE + TILE / 2)]
        else:
            pts = self.smooth(tiles, clearance, (x0, y0) if start_ok else None)
        if tiles[-1] == (gx, gy):
            if pts:
                pts[-1] = (float(x1), float(y1))
            else:
                pts = [(float(x1), float(y1))]
        return pts


class _Scratch:
    """Per-node search arrays, invalidated by bumping ``stamp``."""

    __slots__ = ("stamp", "seen", "closed", "g", "parent")

    def __init__(self, size: int):
        self.stamp = 0
        self.seen = [0] * size
        self.closed = [0] * size
        self.g = [0.0] * size
        self.parent = [0] * size


class _AStar:
    """Weighted A* between two padded grid indices that can run in slices.

    All node state lives in a :class:`_Scratch`; the search stays valid as
    long as nobody else starts a search on the same scratch arrays.
    """

    def __init__(self, pf: PathFinder, scratch: _Scratch, start: int, goal: int,
                 max_exp: int, extra: Optional[List[float]] = None):
        self.pf = pf
        self.extra = extra          # private cost overlay (None: pf.extra)
        self.sc = scratch
        scratch.stamp += 1
        self.stamp = scratch.stamp
        self.start = start
        self.goal = goal
        self.max_exp = max_exp
        self.expansions = 0
        self.best = start
        self.besth = 1e18
        self.done = False
        scratch.seen[start] = self.stamp
        scratch.g[start] = 0.0
        scratch.parent[start] = -1
        self.heap: List[Tuple[float, float, int]] = [(0.0, 0.0, start)]

    @property
    def valid(self) -> bool:
        return self.sc.stamp == self.stamp

    def run(self, budget: int) -> bool:
        """Expand up to ``budget`` nodes. Returns True once the search is over."""
        if self.done:
            return True
        if not self.valid:
            raise RuntimeError("A* scratch arrays were reused by another search")
        pf = self.pf
        pw = pf.pw
        grid = pf.grid
        sc = self.sc
        stamp = self.stamp
        seen = sc.seen
        closed = sc.closed
        gs = sc.g
        parent = sc.parent
        nbrs = pf._nbrs
        extra = self.extra if self.extra is not None else pf.extra
        w = HEURISTIC_WEIGHT
        k = (SQRT2 - 2.0)
        xs = pf._xs
        ys = pf._ys
        goal = self.goal
        gy, gx = divmod(goal, pw)
        heap = self.heap
        pop = heapq.heappop
        push = heapq.heappush
        best = self.best
        besth = self.besth
        expansions = self.expansions
        max_exp = self.max_exp
        stop_at = min(max_exp, expansions + max(1, int(budget)))
        finished = False
        while True:
            if not heap:
                finished = True
                break
            _f, _neg, cur = pop(heap)
            if closed[cur] == stamp:
                continue
            closed[cur] = stamp
            if cur == goal:
                best = goal
                finished = True
                break
            expansions += 1
            cx = xs[cur]
            cy = ys[cur]
            dx = cx - gx if cx > gx else gx - cx
            dy = cy - gy if cy > gy else gy - cy
            h = dx + dy + k * (dx if dx < dy else dy)
            if h < besth:
                besth = h
                best = cur
            if expansions >= max_exp:
                finished = True
                break
            gc = gs[cur]
            for off, cost, oa, ob in nbrs:
                n = cur + off
                if not grid[n] or closed[n] == stamp:
                    continue
                if oa and not (grid[cur + oa] and grid[cur + ob]):
                    continue
                ng = gc + cost + extra[n]
                if seen[n] == stamp and ng >= gs[n]:
                    continue
                seen[n] = stamp
                gs[n] = ng
                parent[n] = cur
                nx = xs[n]
                ny = ys[n]
                dx = nx - gx if nx > gx else gx - nx
                dy = ny - gy if ny > gy else gy - ny
                push(heap, (ng + w * (dx + dy + k * (dx if dx < dy else dy)), -ng, n))
            if expansions >= stop_at:
                break
        self.best = best
        self.besth = besth
        self.expansions = expansions
        if finished:
            self.done = True
            self.heap = []
        return finished

    def tiles(self) -> List[Tuple[int, int]]:
        """Tile path from the start to the goal (or the closest node found)."""
        pw = self.pf.pw
        parent = self.sc.parent
        start = self.start
        out = []
        node = self.best
        while node != -1:
            y, x = divmod(node, pw)
            out.append((x - 1, y - 1))
            node = parent[node] if node != start else -1
        out.reverse()
        return out


class PathSearch:
    """A world-px path request that can be computed over several calls.

    Created by :meth:`PathFinder.start_search`; it uses its own scratch
    arrays, so ordinary :meth:`PathFinder.find_path` calls can run while it
    is suspended.  The result equals :meth:`PathFinder.find_path` for the
    same arguments (as long as the grid does not change in between).
    """

    def __init__(self, pf: PathFinder, x0: float, y0: float, x1: float, y1: float,
                 clearance: float, max_expansions: int):
        self.pf = pf
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.clearance = clearance
        #: expansions spent so far (all slices)
        self.expansions = 0
        self._astar: Optional[_AStar] = None
        self._tiles: Optional[List[Tuple[int, int]]] = None
        self.abandoned = False
        ends = pf._endpoints(int(x0 // TILE), int(y0 // TILE), int(x1 // TILE),
                             int(y1 // TILE))
        if ends is None:
            self._tiles = []
        else:
            sx, sy, gx, gy = ends
            if (sx, sy) == (gx, gy):
                self._tiles = [(sx, sy)]
            else:
                self._astar = _AStar(pf, pf._bg_scratch, pf.index(sx, sy), pf.index(gx, gy),
                                     max_expansions)

    @property
    def done(self) -> bool:
        return self._tiles is not None

    def abandon(self) -> None:
        """Stop this search for good (its scratch arrays are being reused)."""
        if self._tiles is None:
            self._tiles = []
        self.abandoned = True
        if self.pf._bg_search is self:
            self.pf._bg_search = None

    def run(self, budget: int) -> bool:
        """Expand up to ``budget`` nodes; True once the path is ready."""
        if self._tiles is not None:
            return True
        a = self._astar
        before = a.expansions
        finished = a.run(budget)
        self.expansions += a.expansions - before
        if finished:
            self._tiles = a.tiles()
            self._astar = None
            if self.pf._bg_search is self:
                self.pf._bg_search = None
        return finished

    def path(self) -> List[Waypoint]:
        """Smoothed waypoints (only meaningful once :meth:`run` returned True)."""
        if not self._tiles:
            return []
        return self.pf._waypoints(self._tiles, self.x0, self.y0, self.x1, self.y1,
                                  self.clearance)
