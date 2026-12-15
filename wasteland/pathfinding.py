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
* An expansion cap; when it is hit the path to the explored node closest to
  the goal is returned.
* Paths are smoothed by "string pulling": collinear tiles are dropped and
  corners that can see each other (with a clearance margin for the unit's
  width) are joined, leaving a short list of world-pixel waypoints.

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
        #: static terrain passability (padded), never changes
        self.static = bytes(static)
        #: current passability = terrain and no building (padded)
        self.grid = bytearray(static)
        self._blocked_count = bytearray(self.size)
        # search scratch arrays, invalidated by bumping the stamp
        self._stamp = 0
        self._seen = [0] * self.size
        self._closed = [0] * self.size
        self._g = [0.0] * self.size
        self._parent = [0] * self.size
        # index -> padded column / row (avoids divmod in the A* inner loop)
        self._xs = [i % pw for i in range(self.size)]
        self._ys = [i // pw for i in range(self.size)]
        self._comp: List[int] = []
        self._comp_dirty = True
        # neighbour table: (offset, cost, ortho_a, ortho_b) - ortho 0 = straight move
        self._nbrs = (
            (1, 1.0, 0, 0), (-1, 1.0, 0, 0), (pw, 1.0, 0, 0), (-pw, 1.0, 0, 0),
            (pw + 1, SQRT2, 1, pw), (pw - 1, SQRT2, -1, pw),
            (-pw + 1, SQRT2, 1, -pw), (-pw - 1, SQRT2, -1, -pw),
        )
        #: statistics of the last request (for tests / profiling)
        self.last_expansions = 0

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

    def reset_static(self, terrain_passable: Callable[[int, int], bool]) -> None:
        """Recompute the terrain layer (e.g. after editing map tiles in tests)."""
        pw = self.pw
        static = bytearray(self.size)
        for ty in range(self.height):
            row = (ty + 1) * pw + 1
            for tx in range(self.width):
                if terrain_passable(tx, ty):
                    static[row + tx] = 1
        self.static = bytes(static)
        for i in range(self.size):
            self.grid[i] = 1 if (static[i] and self._blocked_count[i] == 0) else 0
        self._comp_dirty = True

    # ------------------------------------------------------------------
    # connected components
    # ------------------------------------------------------------------
    def _components(self) -> List[int]:
        if not self._comp_dirty:
            return self._comp
        grid = self.grid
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
        self._comp = comp
        self._comp_dirty = False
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
                         max_radius: int = 64) -> Optional[Tuple[int, int]]:
        """Nearest passable tile to (tx, ty), optionally in component ``comp``.

        Searches square rings of growing radius and returns the closest
        (Euclidean) candidate of the first ring that has any.
        """
        comps = self._components() if comp else None
        grid = self.grid
        w, h = self.width, self.height
        tx = min(max(tx, 0), w - 1)
        ty = min(max(ty, 0), h - 1)
        for r in range(0, max_radius + 1):
            best = None
            bestd = 1e18
            x0, x1, y0, y1 = tx - r, tx + r, ty - r, ty + r
            for y in range(max(0, y0), min(h - 1, y1) + 1):
                edge = y == y0 or y == y1
                xs = range(max(0, x0), min(w - 1, x1) + 1) if edge else (x0, x1)
                row = (y + 1) * self.pw + 1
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

    # ------------------------------------------------------------------
    # A*
    # ------------------------------------------------------------------
    def find_tiles(self, sx: int, sy: int, gx: int, gy: int,
                   max_expansions: int = MAX_EXPANSIONS) -> List[Tuple[int, int]]:
        """Raw A* tile path from (sx, sy) to (gx, gy), both ends included.

        Blocked / unreachable goals are replaced by the nearest tile reachable
        from the start.  Returns ``[]`` if the start has no passable tile
        nearby.
        """
        self.last_expansions = 0
        if not self.passable(sx, sy):
            near = self.nearest_passable(sx, sy, max_radius=6)
            if near is None:
                return []
            sx, sy = near
        comp = self.component(sx, sy)
        gx = min(max(gx, 0), self.width - 1)
        gy = min(max(gy, 0), self.height - 1)
        if self.component(gx, gy) != comp:
            near = self.nearest_passable(gx, gy, comp)
            if near is None:
                return [(sx, sy)]
            gx, gy = near
        if (sx, sy) == (gx, gy):
            return [(sx, sy)]
        return self._astar(self.index(sx, sy), self.index(gx, gy), max_expansions)

    def _astar(self, start: int, goal: int, max_exp: int) -> List[Tuple[int, int]]:
        pw = self.pw
        grid = self.grid
        self._stamp += 1
        stamp = self._stamp
        seen = self._seen
        closed = self._closed
        gs = self._g
        parent = self._parent
        nbrs = self._nbrs
        w = HEURISTIC_WEIGHT
        k = (SQRT2 - 2.0)
        xs = self._xs
        ys = self._ys
        gy, gx = divmod(goal, pw)

        seen[start] = stamp
        gs[start] = 0.0
        parent[start] = -1
        heap = [(0.0, 0.0, start)]
        pop = heapq.heappop
        push = heapq.heappush
        best = start
        besth = 1e18
        expansions = 0
        while heap:
            _f, _neg, cur = pop(heap)
            if closed[cur] == stamp:
                continue
            closed[cur] = stamp
            if cur == goal:
                best = goal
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
                break
            gc = gs[cur]
            for off, cost, oa, ob in nbrs:
                n = cur + off
                if not grid[n] or closed[n] == stamp:
                    continue
                if oa and not (grid[cur + oa] and grid[cur + ob]):
                    continue
                ng = gc + cost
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
        self.last_expansions = expansions
        out = []
        node = best
        while node != -1:
            y, x = divmod(node, pw)
            out.append((x - 1, y - 1))
            node = parent[node] if node != start else -1
        out.reverse()
        return out

    # ------------------------------------------------------------------
    # smoothing
    # ------------------------------------------------------------------
    def line_clear(self, x0: float, y0: float, x1: float, y1: float,
                   clearance: float = 10.0) -> bool:
        """True if a unit of half-width ``clearance`` (px) can drive straight
        from (x0, y0) to (x1, y1) without touching a blocked tile."""
        dx = x1 - x0
        dy = y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return self.passable(int(x0 // TILE), int(y0 // TILE))
        steps = int(length / 8.0) + 1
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
        while i < n:
            j = i
            # extend as far as the anchor can see
            while j + 1 < n and self.line_clear(anchor[0], anchor[1], pts[j + 1][0],
                                                pts[j + 1][1], clearance):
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
        if not tiles:
            return []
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
