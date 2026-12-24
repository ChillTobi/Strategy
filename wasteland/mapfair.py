"""Fairness check of generator 8 maps (docs/ARCHITECTURE.md section 109).

:meth:`GameMap.generate` builds several candidate maps and keeps the one with the lowest
:func:`score`.  Everything here is integer arithmetic on the finished map, so two machines
always agree: a way is the cheapest ground path in tenths of a tile of plain ground
(``GameMap.speed_mult``: roads are shorter, sand and scenery longer; diagonal steps as the
units walk them), a gap is the difference between the best and the worst placed player in
percent.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .mapgen import (_BUILDABLE_LUT, PASSABLE_TILES, RAIL_SPEED_MULT, SCENERY_SPEED, SPEED_MULT,
                     GameMap)

#: cost of one straight / diagonal step onto plain ground
STEP = 10
STEP_DIAG = 14
#: unreachable
INF = 1 << 30
#: buckets of the Dijkstra (one more than the dearest step, a power of two)
_RING = 64
#: tiles round a start whose buildable ground counts as its building room
ROOM_RADIUS = 20
#: a separate route keeps this far (tiles) from the ones before it
ROUTE_KEEP = 5
#: ... except near the two bases: a fifth of the straight way, at most this far
ROUTE_BASE_KEEP = 16

#: weights of the gaps (percent) in the score
WEIGHTS = {"home": 3, "third": 2, "room": 2, "rich": 1, "enemies": 1}
#: a gap over this many percent counts double from there on
BIG_GAP = 15
#: two neighbours with only one way (or none on land) between them
ROUTE_PENALTY = 60


def _step(speed: float) -> Tuple[int, int]:
    return (min(_RING - 1, int(STEP / speed + 0.5)), min(_RING - 1, int(STEP_DIAG / speed + 0.5)))


_LUT = [bytes(_step(SPEED_MULT.get(t, 1.0))[k] if t in PASSABLE_TILES else 0 for t in range(256))
        for k in (0, 1)]


class Grid:
    """Step costs of a map with a blocked rim of one tile (index ``(y + 1) * w + x + 1``):
    ``straight`` / ``diag`` per tile entered, 0 = no ground."""

    def __init__(self, m: GameMap):
        n, h = m.width, m.height
        self.n = n
        self.w = w = n + 2
        self.size = w * (h + 2)
        both = []
        for lut in _LUT:
            t = bytes(m.tiles).translate(lut)
            both.append(bytearray(bytes(w) + b"".join(
                b"\0" + t[y * n:y * n + n] + b"\0" for y in range(h)) + bytes(w)))
        self.straight, self.diag = both
        if any(m.rail) or any(m.scenery):
            rail = _step(RAIL_SPEED_MULT)
            for i, (r, s) in enumerate(zip(m.rail, m.scenery)):
                if r or s:
                    j = (i // n + 1) * w + i % n + 1
                    if self.straight[j]:
                        self.straight[j], self.diag[j] = rail if r else _step(
                            SPEED_MULT.get(m.tiles[i], 1.0) * SCENERY_SPEED[s])

    def at(self, x: int, y: int) -> int:
        return (y + 1) * self.w + x + 1

    def ways(self, src: int, limit: int = INF, targets: Optional[Dict[int, int]] = None,
             done=None) -> List[int]:
        """Cost of the cheapest path from tile ``src`` to every tile (INF: not reached).

        Stops past ``limit``, or as soon as ``done(target, cost)`` is true: it is called once
        for every tile of ``targets`` (tile -> target), nearest first."""
        w, S, D, last = self.w, self.straight, self.diag, _RING - 1
        dist = [INF] * self.size
        dist[src] = 0
        ring: List[List[int]] = [[] for _ in range(_RING)]
        ring[0].append(src)
        left = 1
        d = 0
        mark = bytearray(self.size)
        for i in targets or ():
            mark[i] = 1
        while left and d <= limit:
            cur = ring[d & last]
            if not cur:
                d += 1
                continue
            ring[d & last] = []
            left -= len(cur)
            for i in cur:
                if dist[i] != d:
                    continue
                if mark[i]:
                    mark[i] = 0
                    if done(targets[i], d):
                        return dist
                a, b, u, v = i - 1, i + 1, i - w, i + w
                ca, cb, cu, cv = S[a], S[b], S[u], S[v]
                if ca:
                    e = d + ca
                    if e < dist[a]:
                        dist[a] = e
                        ring[e & last].append(a)
                        left += 1
                    if cu:
                        j = u - 1
                        if D[j] and d + D[j] < dist[j]:
                            dist[j] = e = d + D[j]
                            ring[e & last].append(j)
                            left += 1
                    if cv:
                        j = v - 1
                        if D[j] and d + D[j] < dist[j]:
                            dist[j] = e = d + D[j]
                            ring[e & last].append(j)
                            left += 1
                if cb:
                    e = d + cb
                    if e < dist[b]:
                        dist[b] = e
                        ring[e & last].append(b)
                        left += 1
                    if cu:
                        j = u + 1
                        if D[j] and d + D[j] < dist[j]:
                            dist[j] = e = d + D[j]
                            ring[e & last].append(j)
                            left += 1
                    if cv:
                        j = v + 1
                        if D[j] and d + D[j] < dist[j]:
                            dist[j] = e = d + D[j]
                            ring[e & last].append(j)
                            left += 1
                if cu:
                    e = d + cu
                    if e < dist[u]:
                        dist[u] = e
                        ring[e & last].append(u)
                        left += 1
                if cv:
                    e = d + cv
                    if e < dist[v]:
                        dist[v] = e
                        ring[e & last].append(v)
                        left += 1
            d += 1
        return dist

    def path(self, dist: List[int], end: int) -> List[int]:
        """The path :meth:`ways` found to ``end`` (from the end backwards)."""
        w, S, D = self.w, self.straight, self.diag
        out = [end]
        i = end
        while dist[i]:
            d = dist[i]
            for j in (i - 1, i + 1, i - w, i + w):
                if dist[j] == d - S[i]:
                    break
            else:
                for dx, dy in ((-1, -w), (1, -w), (-1, w), (1, w)):
                    j = i + dx + dy
                    if dist[j] == d - D[i] and S[i + dx] and S[i + dy]:
                        break
                else:  # pragma: no cover - dist is always a finished search
                    return out
            i = j
            out.append(i)
        return out

    def joined(self, a: int, b: int) -> bool:
        """Is there any ground path from ``a`` to ``b``?"""
        w = self.w
        free = bytearray(self.straight)
        free[a] = 0
        stack = [a]
        while stack:
            i = stack.pop()
            for j in (i - 1, i + 1, i - w, i + w):
                if free[j]:
                    if j == b:
                        return True
                    free[j] = 0
                    stack.append(j)
        return False

    def block(self, path: Sequence[int], ends: Sequence[int]) -> None:
        """Close the ground round ``path`` but for the surroundings of its two ``ends``."""
        w = self.w
        r = ROUTE_KEEP
        (ax, ay), (bx, by) = ((i % w, i // w) for i in ends)
        keep2 = min(ROUTE_BASE_KEEP ** 2, ((ax - bx) ** 2 + (ay - by) ** 2) // 25)
        blank = bytes(2 * r + 1)
        for i in path[::2]:
            x, y = i % w, i // w
            if ((x - ax) ** 2 + (y - ay) ** 2 <= keep2 or (x - bx) ** 2 + (y - by) ** 2 <= keep2):
                continue
            x0, x1 = max(0, x - r), min(w, x + r + 1)
            for yy in range(max(0, y - r), min(self.size // w, y + r + 1)):
                self.straight[yy * w + x0:yy * w + x1] = blank[:x1 - x0]
                self.diag[yy * w + x0:yy * w + x1] = blank[:x1 - x0]


def _start(g: Grid, m: GameMap, p: int) -> int:
    sx, sy = m.start_positions[p]
    return g.at(sx + 1, sy + 1)


def _routes(g: Grid, a: int, b: int, dist: List[int], most: int) -> int:
    """Separate routes from ``a`` to ``b``; ``dist``: the ways from ``a`` on ``g``, which
    is used up."""
    k = 0
    while dist[b] < INF:
        k += 1
        if k >= most:
            break
        g.block(g.path(dist, b), (a, b))
        if k + 1 == most:       # (the last one only has to exist)
            return k + g.joined(a, b)
        dist = g.ways(a, INF, {b: b}, lambda _t, _d: True)
    return k


def count_routes(m: GameMap, a: int, b: int, most: int = 3) -> int:
    """How many separate ground routes (0 .. ``most``) join the starts of players ``a`` and
    ``b``: the cheapest path, then the cheapest one that keeps off the first
    (``ROUTE_KEEP``) but for the surroundings of the bases, and so on."""
    g = Grid(m)
    i, j = _start(g, m, a), _start(g, m, b)
    return _routes(g, i, j, g.ways(i, INF, {j: j}, lambda _t, _d: True), most)


def room(m: GameMap, p: int, radius: int = ROOM_RADIUS) -> int:
    """Buildable tiles within ``radius`` tiles of the start of player ``p``."""
    n = m.width
    sx, sy = m.start_positions[p]
    cx, cy = sx + 1, sy + 1
    out = 0
    half = radius
    for dy in range(radius + 1):
        while half * half + dy * dy > radius * radius:
            half -= 1
        x0, x1 = max(0, cx - half), min(n, cx + half + 1)
        for y in {cy - dy, cy + dy}:
            if 0 <= y < m.height:
                a, b = y * n + x0, y * n + x1
                out += bytes(m.tiles[a:b]).translate(_BUILDABLE_LUT).count(1)
                if any(m.shallow[a:b]):
                    out -= sum(1 for i in range(a, b)
                               if m.shallow[i] and _BUILDABLE_LUT[m.tiles[i]])
    return out


def gap(vals: Sequence[int]) -> int:
    """Percent the lowest of ``vals`` is below the highest; nothing at all (INF, no ground
    way) for everybody is even, for some of them the worst case."""
    lo, hi = min(vals), max(vals)
    if hi >= INF:
        return 0 if lo >= INF else 100
    return 100 * (hi - lo) // hi if hi else 0


def report(m: GameMap) -> dict:
    """The measures per player (``home``: the ways to the two nearest oil fields together,
    ``third``: to the next one, ``rich``: to the nearest rich one, ``enemies``: to the two
    nearest starts together, ``room``: buildable tiles nearby), their ``gaps`` in percent,
    ``routes`` ((a, b): 0 .. 2 separate routes between neighbouring starts) and the
    ``score``.  Ways in tenths of a tile, INF = none on the ground."""
    np_ = len(m.start_positions)
    g = Grid(m)
    starts = [_start(g, m, p) for p in range(np_)]
    targets: Dict[int, Tuple[str, int]] = {i: ("start", p) for p, i in enumerate(starts)}
    for f in m.land_fields():
        for x, y in f.tiles:
            targets[g.at(x, y)] = ("rich" if f.rich else "oil", f.id)
    has_rich = any(f.rich for f in m.oil_fields)
    foes = min(2, np_ - 1)
    out: dict = {k: [] for k in WEIGHTS}
    pairs: Dict[Tuple[int, int], List[int]] = {}
    for p in range(np_):
        oil: List[int] = []
        rich: List[int] = []
        enemy: List[Tuple[int, int]] = []
        seen = set()

        def done(t, d):
            if t in seen or t == ("start", p):
                return False
            seen.add(t)
            if t[0] == "start":
                enemy.append((d, t[1]))
            else:
                oil.append(d)
                if t[0] == "rich":
                    rich.append(d)
            return len(oil) >= 3 and len(enemy) >= foes and (rich or not has_rich)

        dist = g.ways(starts[p], INF, targets, done)
        oil += [INF] * 3
        out["home"].append(min(INF, oil[0] + oil[1]))
        out["third"].append(oil[2])
        out["rich"].append(rich[0] if rich else INF)
        out["enemies"].append(sum(d for d, _q in enemy[:foes]) if len(enemy) >= foes and foes
                              else INF)
        out["room"].append(room(m, p))
        if enemy:
            q = enemy[0][1]
            pairs.setdefault((min(p, q), max(p, q)), [p, q, dist])
    if np_ == 2:            # (the same way there and back)
        out["enemies"][1] = out["enemies"][0]
    out["gaps"] = {k: gap(out[k]) if np_ else 0 for k in WEIGHTS}
    out["routes"] = {k: _routes(Grid(m) if len(pairs) > 1 else g, starts[p], starts[q], dist, 2)
                     for k, (p, q, dist) in sorted(pairs.items())}
    out["score"] = sum(WEIGHTS[k] * (v + max(0, v - BIG_GAP)) for k, v in out["gaps"].items())
    if pairs:
        # (by the share of the pairs, so that more players do not weigh more)
        single = sum(1 for v in out["routes"].values() if v < 2)
        out["score"] += ROUTE_PENALTY * single // len(pairs)
    return out


def cut_off(m: GameMap) -> int:
    """How many starts and land fields nobody can drive to from the first start (units do not
    cross oil; every one counts on "islands")."""
    g = Grid(m)
    w, free = g.w, bytearray(g.straight)
    fields = [[g.at(x, y) for x, y in f.tiles] for f in m.land_fields()]
    for f in fields:
        for i in f:
            free[i] = 0
    starts = [_start(g, m, p) for p in range(len(m.start_positions))]
    stack = starts[:1]
    seen = bytearray(g.size)
    for i in stack:
        seen[i] = 1
    while stack:
        i = stack.pop()
        for j in (i - 1, i + 1, i - w, i + w):
            if free[j] and not seen[j]:
                seen[j] = 1
                stack.append(j)
    return (sum(not seen[i] for i in starts)
            + sum(not any(seen[i + d] for i in f for d in (-1, 1, -w, w)) for f in fields))


def in_radiation(m: GameMap) -> int:
    """How many oil fields reach into the radiation of a nuclear plant, where nobody can build
    a rig (the plant had to leave the exact map centre)."""
    hot = [(2 * sx + sw, 2 * sy + sh, int(4 * lm.radius * lm.radius))      # (in half tiles)
           for lm in m.landmarks if lm.radius for sx, sy, sw, sh in (lm.site,)]
    return sum(any((2 * x + 1 - cx) ** 2 + (2 * y + 1 - cy) ** 2 <= r2
                   for cx, cy, r2 in hot for x, y in f.tiles) for f in m.oil_fields)


def score(m: GameMap) -> int:
    """How unfair the finished map ``m`` is (0 = perfectly even): the weighted gaps of
    :func:`report` and ``ROUTE_PENALTY`` for neighbours joined by a single route."""
    return report(m)["score"]
