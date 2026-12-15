"""The simulation world: players, entities, commands, events and save data.

:class:`World` owns the :class:`~wasteland.mapgen.GameMap`, the two
:class:`Player` objects, every entity and projectile, and runs the fixed-step
simulation (``update(SIM_DT)`` at ``SIM_HZ``).  The human UI and the AI talk
to it exclusively through the query methods and the ``cmd_*`` commands; the
app consumes the event dicts returned by :meth:`World.drain_events`.

Order of one tick (``update``)::

    spatial buckets -> power -> path requests (budgeted) -> buildings
    -> units -> separation / push-out -> projectiles -> clean-up
    -> fog of war (every FOG_EVERY ticks) -> victory check
"""
from __future__ import annotations

import base64
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import data
from .entities import (Building, Entity, Projectile, Unit, gap, point_rect_dist)
from .mapgen import OIL, GameMap
from .pathfinding import LINE_STEPS_PER_EXPANSION, PathFinder
from .settings import HEIGHT_SCALE, MAP_SIZES, SIM_DT, TILE

#: fog of war is recomputed every this many ticks (~0.27 s at 30 Hz)
FOG_EVERY = 8
#: radius (tiles) around each start that is explored from the beginning
START_REVEAL_TILES = 12
#: oil fields whose centre is this close (tiles) to a start are explored too
START_FIELD_TILES = 17
#: A* expansions allowed per tick; a search that needs more is suspended and
#: resumed next tick, requests beyond it wait for the next tick
PATH_BUDGET = 3000
#: seconds between two "under_attack" events for the same player
UNDER_ATTACK_THROTTLE = 8.0
#: spatial bucket size (px) for target / radius queries
BUCKET = 128
#: ground units push-out speed (px/s) when standing on a blocked tile
PUSH_OUT_SPEED = 90.0
#: a moving unit counts as driving into another one when its heading is
#: within acos(HEAD_ON_COS) of the line between them...
HEAD_ON_COS = 0.7
#: ...and then sidesteps to its right by this fraction of the overlap per tick
SIDESTEP = 0.8
SAVE_VERSION = 1

#: How far (px) the drawn sprite of a building rises above the north edge of
#: its footprint: (finished, construction site) per (faction, role).  Clicks
#: and hovers on the visible tall part of a building (towers, chimneys, roofs)
#: must hit it, not the ground behind it.  The values follow the pre-rendered
#: sprites (tests/test_world.py checks them against the SpriteBank).
BUILDING_RISE: Dict[Tuple[str, str], Tuple[float, float]] = {
    ("coalition", "main_building"): (15, 21), ("coalition", "power_plant"): (10, 13),
    ("coalition", "refinery"): (20, 19), ("coalition", "oil_rig"): (4, 5),
    ("coalition", "barracks"): (9, 10), ("coalition", "light_tower"): (32, 19),
    ("coalition", "vehicle_factory"): (30, 21), ("coalition", "heliport"): (13, 10),
    ("raiders", "main_building"): (12, 21), ("raiders", "power_plant"): (26, 18),
    ("raiders", "refinery"): (14, 17), ("raiders", "oil_rig"): (23, 18),
    ("raiders", "barracks"): (12, 10), ("raiders", "light_tower"): (37, 21),
    ("raiders", "vehicle_factory"): (16, 17), ("raiders", "heliport"): (10, 7),
}
_MAX_RISE = max(max(v) for v in BUILDING_RISE.values())

STAT_KEYS = ("units_built", "units_lost", "units_killed", "buildings_built",
             "buildings_lost", "buildings_killed", "oil_harvested")


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------

class Player:
    """One side of the battle."""

    def __init__(self, pid: int, faction: str, is_ai: bool, n_tiles: int,
                 oil: float = data.STARTING_OIL):
        self.id = pid
        self.faction = faction
        self.color = data.FACTIONS[faction].color
        self.is_ai = is_ai
        self.oil = float(oil)
        self.power_produced = 0
        self.power_consumed = 0
        self.explored = bytearray(n_tiles)
        self.visible = bytearray(n_tiles)
        self.defeated = False
        self.stats: Dict[str, float] = {k: 0 for k in STAT_KEYS}
        self.was_low_power = False

    @property
    def name(self) -> str:
        return data.FACTIONS[self.faction].name

    @property
    def low_power(self) -> bool:
        """True when the base consumes more energy than it produces."""
        return self.power_consumed > self.power_produced

    @property
    def power_ratio(self) -> float:
        """Fraction of the demand that is covered (1.0 = fully powered)."""
        if self.power_consumed <= 0:
            return 1.0
        return min(1.0, self.power_produced / self.power_consumed)

    def to_dict(self) -> dict:
        return {"id": self.id, "faction": self.faction, "is_ai": self.is_ai, "oil": self.oil,
                "power_produced": self.power_produced, "power_consumed": self.power_consumed,
                "explored": base64.b64encode(bytes(self.explored)).decode("ascii"),
                "visible": base64.b64encode(bytes(self.visible)).decode("ascii"),
                "defeated": self.defeated, "stats": dict(self.stats),
                "was_low_power": self.was_low_power}

    @classmethod
    def from_dict(cls, d: dict) -> "Player":
        explored = base64.b64decode(d["explored"])
        p = cls(int(d["id"]), d["faction"], bool(d["is_ai"]), len(explored), d["oil"])
        p.oil = float(d["oil"])
        p.power_produced = int(d["power_produced"])
        p.power_consumed = int(d["power_consumed"])
        p.explored[:] = explored
        p.visible[:] = base64.b64decode(d["visible"])
        p.defeated = bool(d["defeated"])
        p.stats.update(d.get("stats", {}))
        p.was_low_power = bool(d.get("was_low_power", False))
        return p


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------

class World:
    """Complete simulation state plus the command / query API."""

    def __init__(self, seed: int, map_size="medium", human_faction: str = "coalition",
                 difficulty: str = "normal", fog_of_war: bool = True, _empty: bool = False,
                 _map: Optional[GameMap] = None):
        """Create a new game.

        ``_empty=True`` creates the map and the players but no entities (used
        by :meth:`from_dict` and by tests).  ``_map`` lets callers reuse an
        already generated map.
        """
        self.seed = int(seed)
        if isinstance(map_size, int):
            size = map_size
            map_size = next((k for k, v in MAP_SIZES.items() if v == size), str(size))
        else:
            size = MAP_SIZES[map_size]
        self.map_size = map_size
        self.human_faction = human_faction
        self.difficulty = difficulty
        self.fog_of_war = bool(fog_of_war)
        self.map: GameMap = _map if _map is not None else GameMap.generate(self.seed, size)
        m = self.map
        W, H = m.width, m.height
        self.rng = random.Random(self.seed * 7919 + 17)
        self.time = 0.0
        self.tick = 0
        self.winner: Optional[int] = None
        self.entities: Dict[int, Entity] = {}
        self.projectiles: List[Projectile] = []
        self.building_grid: List[int] = [0] * (W * H)
        self.next_id = 1
        self._events: List[dict] = []
        self.path_queue: List[int] = []
        self._hq_tick = -1
        self._hq: List[bool] = []
        self._dozer_tiles = None
        #: a game was decided (also set for a draw, when ``winner`` stays None)
        self.game_over = False
        #: entities have existed (an empty sandbox world never ends)
        self._populated = False
        #: sliced path search in progress: (unit id, goal, PathSearch)
        self._active_search = None
        self.under_attack_t: List[float] = [-1e9, -1e9]
        self.depleted_fields: List[int] = [f.id for f in m.oil_fields if f.reserve <= 0]
        self.pf = PathFinder(W, H, m.ground_passable)
        self._speed = [m.speed_mult(tx, ty) for ty in range(H) for tx in range(W)]
        self._ones = b"\x01" * W
        self._zero = bytes(W * H)
        self._circles: Dict[int, List[Tuple[int, int]]] = {}
        self._bw = (W * TILE + BUCKET - 1) // BUCKET
        self._bh = (H * TILE + BUCKET - 1) // BUCKET
        self._buckets: List[List[Entity]] = [[] for _ in range(self._bw * self._bh)]
        self._buckets_dirty = True
        other = data.other_faction(human_faction)
        self.players: List[Player] = [Player(0, human_faction, False, W * H),
                                      Player(1, other, True, W * H)]
        if not _empty:
            self._setup_start()
            self._update_power()
            self._update_fog()
            self._reveal_start_areas()

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def _setup_start(self) -> None:
        for p in self.players:
            sx, sy = self.map.start_positions[p.id]
            hq = self.spawn_building(p.id, "main_building", sx, sy, complete=True)
            spot = self.spawn_spot(hq)
            if spot is None:
                spot = (hq.x, hq.y + 2 * TILE)
            self.spawn_unit(p.id, "bulldozer", spot[0], spot[1])

    def _reveal_start_areas(self) -> None:
        """Mark each player's home area and its nearby oil fields as explored.

        Construction needs explored land (see :meth:`placement_problem`), so
        the oil fields next to the start are known from the beginning, as in
        the classic games; everything further out must be scouted.
        """
        m = self.map
        W, H = m.width, m.height
        for p in self.players:
            sx, sy = m.start_positions[p.id]
            cx, cy = sx + 1.5, sy + 1.5
            exp = p.explored
            r = START_REVEAL_TILES
            for y in range(max(0, int(cy - r)), min(H, int(cy + r) + 1)):
                for x in range(max(0, int(cx - r)), min(W, int(cx + r) + 1)):
                    if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r * r:
                        exp[y * W + x] = 1
            for f in m.oil_fields:
                if math.hypot(f.cx + 0.5 - cx, f.cy + 0.5 - cy) > START_FIELD_TILES:
                    continue
                for (fx, fy) in f.tiles:
                    for y in range(max(0, fy - 1), min(H, fy + 2)):
                        for x in range(max(0, fx - 1), min(W, fx + 2)):
                            exp[y * W + x] = 1

    def _new_id(self) -> int:
        i = self.next_id
        self.next_id += 1
        return i

    def spawn_unit(self, pid: int, role: str, x: float, y: float,
                   angle: float = math.pi / 2) -> Unit:
        """Create a unit (no cost, no event). Used by production, setup and tests."""
        u = Unit(self._new_id(), pid, self.players[pid].faction, role, x, y, angle)
        self.entities[u.id] = u
        self._buckets_dirty = True
        return u

    def spawn_building(self, pid: int, role: str, tx: int, ty: int,
                       complete: bool = True) -> Building:
        """Create a building on the grid (no cost, no validation)."""
        b = Building(self._new_id(), pid, self.players[pid].faction, role, tx, ty, complete)
        self.entities[b.id] = b
        self._hq_tick = -1
        for (x, y) in b.tiles():
            if self.map.in_bounds(x, y):
                self.building_grid[y * self.map.width + x] = b.id
                self.pf.set_blocked(x, y, True)
        if b.defn.requires_oil_field:
            f = self.map.field_at(b.tx, b.ty)
            b.field_id = f.id if f is not None else None
        self._buckets_dirty = True
        self._refresh_docks()
        return b

    def refresh_terrain(self) -> None:
        """Re-read terrain passability / speed after the map tiles were edited."""
        m = self.map
        self.pf.reset_static(m.ground_passable)
        self._speed = [m.speed_mult(tx, ty) for ty in range(m.height) for tx in range(m.width)]
        self._refresh_docks()

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def emit(self, etype: str, **kw) -> None:
        """Queue an event dict for the app (see ARCHITECTURE.md)."""
        kw["type"] = etype
        self._events.append(kw)

    def drain_events(self) -> List[dict]:
        """Return and clear the events produced since the last call."""
        ev = self._events
        self._events = []
        return ev

    # ------------------------------------------------------------------
    # basic queries
    # ------------------------------------------------------------------
    def get(self, eid) -> Optional[Entity]:
        """Alive entity by id (or None)."""
        if eid is None:
            return None
        return self.entities.get(eid)

    def units_of(self, pid: int) -> List[Unit]:
        return [e for e in self.entities.values() if e.kind == "unit" and e.owner == pid]

    def buildings_of(self, pid: int) -> List[Building]:
        return [e for e in self.entities.values() if e.kind == "building" and e.owner == pid]

    def has_building(self, pid: int, role: str, completed: bool = True) -> bool:
        for e in self.entities.values():
            if (e.kind == "building" and e.owner == pid and e.role == role
                    and (e.complete or not completed)):
                return True
        return False

    def ground_passable(self, tx: int, ty: int) -> bool:
        """Terrain passable and no building on the tile."""
        return self.pf.passable(tx, ty)

    def passable_px(self, x: float, y: float) -> bool:
        return self.pf.passable(int(x // TILE), int(y // TILE))

    def speed_mult_at(self, x: float, y: float) -> float:
        tx, ty = int(x // TILE), int(y // TILE)
        m = self.map
        if 0 <= tx < m.width and 0 <= ty < m.height:
            return self._speed[ty * m.width + tx]
        return 1.0

    def clamp_point(self, x: float, y: float) -> Tuple[float, float]:
        m = self.map
        return (min(max(float(x), 2.0), m.width * TILE - 2.0),
                min(max(float(y), 2.0), m.height * TILE - 2.0))

    # ------------------------------------------------------------------
    # spatial buckets
    # ------------------------------------------------------------------
    def _rebuild_buckets(self) -> None:
        bw, bh = self._bw, self._bh
        buckets = self._buckets
        for b in buckets:
            b.clear()
        for e in self.entities.values():
            if not e.alive:
                continue
            if e.kind == "unit":
                bx = min(bw - 1, max(0, int(e.x // BUCKET)))
                by = min(bh - 1, max(0, int(e.y // BUCKET)))
                buckets[by * bw + bx].append(e)
            else:
                x0, y0, x1, y1 = e.rect_px()
                by_end = min(bh - 1, int((y1 - 1) // BUCKET))
                for by in range(max(0, int(y0 // BUCKET)), by_end + 1):
                    for bx in range(max(0, int(x0 // BUCKET)),
                                    min(bw - 1, int((x1 - 1) // BUCKET)) + 1):
                        buckets[by * bw + bx].append(e)
        self._buckets_dirty = False

    def _query(self, x: float, y: float, r: float) -> List[Entity]:
        """Entities in the buckets overlapping the circle (unfiltered, unique)."""
        if self._buckets_dirty:
            self._rebuild_buckets()
        bw, bh = self._bw, self._bh
        bx0 = max(0, int((x - r) // BUCKET))
        bx1 = min(bw - 1, int((x + r) // BUCKET))
        by0 = max(0, int((y - r) // BUCKET))
        by1 = min(bh - 1, int((y + r) // BUCKET))
        out: List[Entity] = []
        seen_b = None
        buckets = self._buckets
        for by in range(by0, by1 + 1):
            row = by * bw
            for bx in range(bx0, bx1 + 1):
                for e in buckets[row + bx]:
                    if e.kind == "building":
                        if seen_b is None:
                            seen_b = set()
                        if e.id in seen_b:
                            continue
                        seen_b.add(e.id)
                    out.append(e)
        return out

    def entities_in_radius(self, x: float, y: float, r: float) -> List[Entity]:
        """Alive entities within ``r`` px (unit centres / building footprints)."""
        out = []
        r2 = r * r
        for e in self._query(x, y, r):
            if not e.alive:
                continue
            if e.kind == "unit":
                dx = e.x - x
                dy = e.y - y
                if dx * dx + dy * dy <= r2:
                    out.append(e)
            elif point_rect_dist(x, y, *e.rect_px()) <= r:
                out.append(e)
        return out

    def entity_at(self, x: float, y: float, pid_filter: Optional[int] = None,
                  visible_to: Optional[int] = None) -> Optional[Entity]:
        """Topmost entity at world point (x, y).

        Aircraft are hit-tested at their drawn (raised) position, then ground
        units, then buildings.  ``pid_filter`` restricts the result to that
        owner; ``visible_to`` ignores entities that player cannot see.
        """
        best = None
        bestd = 1e18
        cands = self._query(x, y, 3 * TILE)
        for e in cands:
            if not e.alive or e.kind != "unit" or not e.is_air:
                continue
            if pid_filter is not None and e.owner != pid_filter:
                continue
            if visible_to is not None and not self.is_visible_to(e, visible_to):
                continue
            d = math.hypot(e.x - x, e.y - e.z * HEIGHT_SCALE - y)
            if d <= e.selected_radius + 2 and d < bestd:
                best, bestd = e, d
        if best is not None:
            return best
        for e in cands:
            if not e.alive or e.kind != "unit" or e.is_air:
                continue
            if pid_filter is not None and e.owner != pid_filter:
                continue
            if visible_to is not None and not self.is_visible_to(e, visible_to):
                continue
            d = math.hypot(e.x - x, e.y - y)
            if d <= e.selected_radius + 2 and d < bestd:
                best, bestd = e, d
        if best is not None:
            return best
        # buildings: the footprint plus the part of the sprite that rises above
        # it; where sprites overlap the southern (front-most, drawn last) wins
        m = self.map
        tx = int(x // TILE)
        if not 0 <= tx < m.width:
            return None
        W = m.width
        grid = self.building_grid
        ty0 = max(0, int(y // TILE))
        ty1 = min(m.height - 1, int((y + _MAX_RISE) // TILE))
        seen = set()
        for ty in range(ty0, ty1 + 1):
            b = self.entities.get(grid[ty * W + tx])
            if b is None or b.id in seen:
                continue
            seen.add(b.id)
            if not b.alive or (pid_filter is not None and b.owner != pid_filter):
                continue
            if y < b.ty * TILE - self.building_rise(b) or y >= (b.ty + b.h) * TILE:
                continue
            if visible_to is not None and not self.is_visible_to(b, visible_to):
                continue
            if best is None or b.ty + b.h > best.ty + best.h:
                best = b
        return best

    @staticmethod
    def building_rise(b: Building) -> float:
        """Px the drawn building sprite reaches above its footprint's north edge."""
        full, site = BUILDING_RISE.get((b.faction, b.role), (16.0, 16.0))
        if b.complete:
            return full
        # the finished building grows out of the scaffolding from 30 % on
        grown = full * max(0.0, (b.build_progress - 0.3) / 0.7)
        return max(site, grown)

    def units_in_rect(self, rect, pid: int) -> List[Unit]:
        """Own units of ``pid`` whose (drawn) centre lies in the world rect."""
        if hasattr(rect, "x"):
            x0, y0, w, h = rect.x, rect.y, rect.w, rect.h
        else:
            x0, y0, w, h = rect
        if w < 0:
            x0, w = x0 + w, -w
        if h < 0:
            y0, h = y0 + h, -h
        x1, y1 = x0 + w, y0 + h
        out = []
        for e in self.entities.values():
            if e.kind != "unit" or e.owner != pid or not e.alive:
                continue
            ey = e.y - e.z * HEIGHT_SCALE
            if x0 <= e.x <= x1 and y0 <= ey <= y1:
                out.append(e)
        return out

    # ------------------------------------------------------------------
    # visibility
    # ------------------------------------------------------------------
    def is_visible_to(self, entity: Entity, pid: int) -> bool:
        """Fog-of-war check: can player ``pid`` currently see ``entity``?"""
        if not self.fog_of_war or entity.owner == pid:
            return True
        vis = self.players[pid].visible
        W = self.map.width
        if entity.kind == "unit":
            tx, ty = int(entity.x // TILE), int(entity.y // TILE)
            if 0 <= tx < W and 0 <= ty < self.map.height:
                return vis[ty * W + tx] == 1
            return False
        for y in range(entity.ty, entity.ty + entity.h):
            row = y * W
            for x in range(entity.tx, entity.tx + entity.w):
                if vis[row + x]:
                    return True
        return False

    def tile_visible(self, pid: int, tx: int, ty: int) -> bool:
        if not self.fog_of_war:
            return True
        if not self.map.in_bounds(tx, ty):
            return False
        return self.players[pid].visible[ty * self.map.width + tx] == 1

    def _circle(self, r: int) -> List[Tuple[int, int]]:
        c = self._circles.get(r)
        if c is None:
            c = []
            for dy in range(-r, r + 1):
                hw = int(math.sqrt(max(0.0, (r + 0.5) ** 2 - dy * dy)))
                c.append((dy, hw))
            self._circles[r] = c
        return c

    def _update_fog(self) -> None:
        m = self.map
        W, H = m.width, m.height
        if not self.fog_of_war:
            full = b"\x01" * (W * H)
            for p in self.players:
                p.visible[:] = full
                p.explored[:] = full
            return
        ones = self._ones
        for p in self.players:
            p.visible[:] = self._zero
        for e in self.entities.values():
            if not e.alive:
                continue
            p = self.players[e.owner]
            vis, exp = p.visible, p.explored
            cx, cy = int(e.x // TILE), int(e.y // TILE)
            r = int(e.defn.sight + (max(e.w, e.h) // 2 if e.kind == "building" else 0))
            if e.kind == "building" and not e.complete:
                if e.build_progress <= 0.0:
                    continue    # a bare site sees nothing until a bulldozer works on it
                r = min(r, 3)
            for dy, hw in self._circle(r):
                y = cy + dy
                if y < 0 or y >= H:
                    continue
                x0 = cx - hw
                x1 = cx + hw + 1
                if x0 < 0:
                    x0 = 0
                if x1 > W:
                    x1 = W
                if x0 >= x1:
                    continue
                row = y * W
                seg = ones[:x1 - x0]
                vis[row + x0:row + x1] = seg
                exp[row + x0:row + x1] = seg

    # ------------------------------------------------------------------
    # build / train validation
    # ------------------------------------------------------------------
    def can_build_role(self, pid: int, role: str) -> Tuple[bool, str]:
        """May player ``pid`` construct ``role`` (main building + prerequisites)?"""
        if role not in data.BUILDING_ROLES:
            return False, "Unknown building"
        p = self.players[pid]
        defn = data.building_def(p.faction, role)
        if not defn.buildable:
            return False, f"{defn.name} cannot be built"
        if not self.has_building(pid, "main_building"):
            name = data.building_def(p.faction, "main_building").name
            return False, f"Requires {name}"
        for pre in defn.prereqs:
            if not self.has_building(pid, pre):
                return False, f"Requires {data.building_def(p.faction, pre).name}"
        return True, ""

    def can_produce(self, pid: int, unit_role: str) -> Tuple[bool, str]:
        """Can player ``pid`` train ``unit_role`` (producer + prerequisites)?"""
        if unit_role not in data.UNIT_ROLES:
            return False, "Unknown unit"
        p = self.players[pid]
        udef = data.unit_def(p.faction, unit_role)
        if not any(e.kind == "building" and e.owner == pid and e.complete
                   and e.role in udef.produced_at and unit_role in e.defn.produces
                   for e in self.entities.values()):
            names = " or ".join(data.building_def(p.faction, r).name for r in udef.produced_at)
            return False, f"Requires {names}"
        for pre in udef.prereqs:
            if not self.has_building(pid, pre):
                return False, f"Requires {data.building_def(p.faction, pre).name}"
        return True, ""

    def placement_problem(self, pid: int, role: str, tx: int, ty: int,
                          builder: Optional[Unit] = None) -> str:
        """Why ``role`` cannot be placed at (tx, ty) ("" if it can).

        ``builder`` is the bulldozer that will construct it; without one, any
        bulldozer of ``pid`` will do.  The site must be reachable by ground
        from the builder.  Human players can only build on explored land, and
        nothing the player cannot see (hidden enemy buildings / units) is
        reported as such.  (The computer player plans with the full map
        layout anyway, so the explored check does not apply to it.)
        """
        if role not in data.BUILDING_ROLES:
            return "Unknown building"
        p = self.players[pid]
        defn = data.building_def(p.faction, role)
        w, h = defn.footprint
        m = self.map
        W = m.width
        explored = p.explored if (self.fog_of_war and not p.is_ai) else None
        field = None
        for y in range(ty, ty + h):
            for x in range(tx, tx + w):
                if not m.in_bounds(x, y):
                    return "Out of bounds"
                if explored is not None and not explored[y * W + x]:
                    return "Unexplored area"
                bid = self.building_grid[y * W + x]
                if bid:
                    other = self.entities.get(bid)
                    if (other is None or other.owner == pid
                            or self.tile_visible(pid, x, y)):
                        return "Blocked by a building"
                    return "Cannot build here"      # do not reveal hidden buildings
                if not self.pf.terrain_passable(x, y):
                    return "Terrain is blocked"
                if defn.requires_oil_field:
                    if m.tile(x, y) != OIL:
                        return "Must be placed on an oil field"
                    f = m.field_at(x, y)
                    if f is None or (field is not None and f is not field):
                        return "Must be placed on an oil field"
                    field = f
                elif not m.buildable(x, y):
                    return "Cannot build here"
        if defn.requires_oil_field:
            if field.reserve <= 0:
                return "Oil field is depleted"
            for e in self.entities.values():
                if e.kind == "building" and e.defn.requires_oil_field and e.field_id == field.id:
                    return "Oil field already has a rig"
        x0, y0 = tx * TILE, ty * TILE
        x1, y1 = (tx + w) * TILE, (ty + h) * TILE
        for e in self._query((x0 + x1) / 2, (y0 + y1) / 2, max(w, h) * TILE):
            if (e.kind == "unit" and e.alive and e.owner != pid and not e.is_air
                    and x0 - 2 <= e.x <= x1 + 2 and y0 - 2 <= e.y <= y1 + 2
                    and self.is_visible_to(e, pid)):
                return "Blocked by enemy units"
        comps = self._builder_components(pid, builder)
        if comps and not any(self.pf.passable(rx, ry) and self.pf.component(rx, ry) in comps
                             for rx, ry in self._ring_rect(tx, ty, w, h)):
            return "Bulldozer cannot reach this place"
        return ""

    def _builder_components(self, pid: int, builder: Optional[Unit]) -> set:
        """Ground components the builder (or any bulldozer of ``pid``) can drive in."""
        if builder is not None:
            tiles = [builder.tile()]
        else:
            key = (pid, self.tick, self.next_id, len(self.entities))
            cache = self._dozer_tiles
            if cache is None or cache[0] != key:
                tiles = [u.tile() for u in self.entities.values()
                         if u.kind == "unit" and u.owner == pid and u.alive
                         and u.defn.can_build and not u.is_air]
                self._dozer_tiles = (key, tiles)
            else:
                tiles = cache[1]
        pf = self.pf
        out = set()
        for (x, y) in tiles:
            c = pf.component(x, y)
            if not c:
                near = pf.nearest_passable(x, y, max_radius=4)
                if near is not None:
                    c = pf.component(*near)
            if c:
                out.add(c)
        return out

    def can_place(self, pid: int, role: str, tx: int, ty: int,
                  builder: Optional[Unit] = None) -> bool:
        """Footprint check for placing ``role`` with its top-left at (tx, ty)."""
        return self.placement_problem(pid, role, tx, ty, builder) == ""

    def has_main_building(self, pid: int) -> bool:
        """Does ``pid`` own a completed main building? (cached per tick)"""
        if self._hq_tick != self.tick:
            self._hq_tick = self.tick
            hq = [False] * len(self.players)
            for e in self.entities.values():
                if e.kind == "building" and e.role == "main_building" and e.complete \
                        and e.alive and 0 <= e.owner < len(hq):
                    hq[e.owner] = True
            self._hq = hq
        return self._hq[pid]

    def construction_problem(self, pid: int) -> str:
        """Why bulldozers of ``pid`` cannot work at all right now ("" if they can)."""
        if self.has_main_building(pid):
            return ""
        return f"Requires {data.building_def(self.players[pid].faction, 'main_building').name}"

    # ------------------------------------------------------------------
    # commands
    # ------------------------------------------------------------------
    def _units(self, ids: Iterable[int]) -> List[Unit]:
        out = []
        for i in ids:
            e = self.entities.get(i)
            if e is not None and e.alive and e.kind == "unit":
                out.append(e)
        return out

    def cmd_move(self, ids, x: float, y: float, queue: bool = False) -> None:
        """Move units to (x, y); groups spread into a formation around it."""
        units = self._units(ids)
        if not units:
            return
        slots = self._formation(units, x, y)
        for u in units:
            sx, sy = slots[u.id]
            if queue and u.order == "move" and (u.goal is not None or u.path_pending):
                u.move_queue.append((sx, sy))
                continue
            u.clear_orders(self)
            u.order = "move"
            u.set_goal(self, sx, sy)

    def _formation(self, units: Sequence[Unit], x: float,
                   y: float) -> Dict[int, Tuple[float, float]]:
        """Formation slot (world px) per unit id around the destination."""
        x, y = self.clamp_point(x, y)
        out: Dict[int, Tuple[float, float]] = {}
        if len(units) == 1:
            out[units[0].id] = (x, y)
            return out
        for air in (False, True):
            group = [u for u in units if u.is_air == air]
            if not group:
                continue
            n = len(group)
            if air:
                spacing = 40.0
            else:
                spacing = max(16.0, min(36.0, max(u.radius for u in group) * 2 + 6))
            comp = 0
            if not air:
                tx, ty = int(x // TILE), int(y // TILE)
                near = self.pf.nearest_passable(tx, ty)
                if near is not None:
                    comp = self.pf.component(*near)
            slots: List[Tuple[float, float]] = []
            k = 0
            while len(slots) < n and k < 30:
                if k == 0:
                    ring = [(x, y)]
                else:
                    ring = []
                    for i in range(-k, k + 1):
                        ring.append((x + i * spacing, y - k * spacing))
                        ring.append((x + i * spacing, y + k * spacing))
                    for j in range(-k + 1, k):
                        ring.append((x - k * spacing, y + j * spacing))
                        ring.append((x + k * spacing, y + j * spacing))
                    ring.sort(key=lambda p: ((p[0] - x) ** 2 + (p[1] - y) ** 2,
                                             math.atan2(p[1] - y, p[0] - x)))
                for px, py in ring:
                    if len(slots) >= n:
                        break
                    if not (0 < px < self.map.width * TILE and 0 < py < self.map.height * TILE):
                        continue
                    if not air:
                        ptx, pty = int(px // TILE), int(py // TILE)
                        if not self.pf.passable(ptx, pty):
                            continue
                        if comp and self.pf.component(ptx, pty) != comp:
                            continue
                    slots.append((px, py))
                k += 1
            while len(slots) < n:
                slots.append((x, y))
            remaining = list(group)
            for sx, sy in slots:
                best = min(remaining, key=lambda u: (u.x - sx) ** 2 + (u.y - sy) ** 2)
                remaining.remove(best)
                out[best.id] = (sx, sy)
        return out

    def cmd_attack(self, ids, target_id: int) -> None:
        """Attack ``target_id``; units that cannot hit it move toward it."""
        target = self.get(target_id)
        if target is None:
            return
        movers = []
        for u in self._units(ids):
            if u.owner == target.owner:
                continue
            if u.can_attack(target):
                u.clear_orders(self)
                u.order = "attack"
                u.target_id = target.id
                u.auto_target = False
                u.lost_t = 0.0
                u.chase_t = 0.0
            else:
                movers.append(u.id)
        if movers:
            self.cmd_move(movers, target.x, target.y)

    def cmd_stop(self, ids) -> None:
        """Stop: drop orders and stand still."""
        for u in self._units(ids):
            u.clear_orders(self)

    def cmd_smart(self, ids, x: float, y: float) -> None:
        """Right-click semantics (see ARCHITECTURE.md)."""
        units = self._units(ids)
        if not units:
            return
        pid = units[0].owner
        units = [u for u in units if u.owner == pid]
        target = self.entity_at(x, y, visible_to=pid)
        rest = [u.id for u in units]
        if target is not None:
            if target.owner != pid:
                self.cmd_attack(rest, target.id)
                return
            if target.kind == "building":
                if target.role == "oil_rig" and target.complete:
                    hv = [u.id for u in units if u.defn.can_harvest]
                    if hv:
                        self.cmd_harvest(hv, target.id)
                        rest = [i for i in rest if i not in hv]
                elif target.role == "refinery" and target.complete:
                    hv = [u for u in units if u.defn.can_harvest and u.cargo > 0]
                    for h in hv:
                        h.return_cargo(self, target)
                    rest = [i for i in rest if i not in {h.id for h in hv}]
                if not target.complete:
                    dz = [u.id for u in units if u.defn.can_build]
                    if dz:
                        self.cmd_resume_build(dz, target.id)
                        rest = [i for i in rest if i not in dz]
            elif (target.kind == "unit" and target.is_infantry and target.hp < target.max_hp):
                md = [u.id for u in units if u.defn.can_heal and u.id != target.id]
                if md:
                    self.cmd_heal(md, target.id)
                    rest = [i for i in rest if i not in md]
        if rest:
            self.cmd_move(rest, x, y)

    def cmd_build(self, dozer_id: int, role: str, tx: int, ty: int) -> bool:
        """Place a construction site, pay for it and send the bulldozer."""
        dozer = self.get(dozer_id)
        if dozer is None or dozer.kind != "unit" or not dozer.defn.can_build:
            return False
        pid = dozer.owner
        p = self.players[pid]
        ok, reason = self.can_build_role(pid, role)
        if not ok:
            self.emit("cannot_build", pid=pid, reason=reason)
            return False
        problem = self.placement_problem(pid, role, tx, ty, builder=dozer)
        if problem:
            self.emit("cannot_build", pid=pid, reason=problem)
            return False
        defn = data.building_def(p.faction, role)
        if p.oil < defn.cost:
            self.emit("insufficient_oil", pid=pid)
            return False
        p.oil -= defn.cost
        b = self.spawn_building(pid, role, tx, ty, complete=False)
        self.emit("building_placed", pid=pid, id=b.id, role=role)
        self._nudge_units_from(b)
        self.cmd_resume_build([dozer.id], b.id)
        return True

    def _nudge_units_from(self, b: Building) -> None:
        """Get the owner's ground units off a new footprint without losing orders.

        Idle / guarding units step to the nearest free spot next to the site.
        Units already on their way somewhere keep their order and only get a
        new path around the site (their goal moves next to the site if it
        lay on it).  Other players' units are never given orders: the
        separation pass pushes them off the blocked tiles.
        """
        x0, y0, x1, y1 = b.rect_px()
        for e in self._query(b.x, b.y, max(b.w, b.h) * TILE):
            if e.kind != "unit" or e.is_air or not e.alive or e.owner != b.owner:
                continue
            if not (x0 - 2 <= e.x <= x1 + 2 and y0 - 2 <= e.y <= y1 + 2):
                continue
            if e.goal is None and not e.path_pending:
                if e.order in ("idle", "guard"):
                    e.clear_orders(self)
                    e.order = "move"
                    e.set_goal(self, *self.adjacent_spot(b, e.x, e.y))
                # units with other orders are pushed out by the separation pass
                continue
            if e.goal is None:
                continue
            gx, gy = e.goal
            if x0 <= gx < x1 and y0 <= gy < y1:
                gx, gy = self.adjacent_spot(b, gx, gy)
            e.set_goal(self, gx, gy)        # re-path around the site, same order

    def cmd_resume_build(self, dozer_ids, site_id: int) -> None:
        """Send bulldozers to (continue to) construct ``site_id``."""
        site = self.get(site_id)
        if site is None or site.kind != "building" or site.complete:
            return
        problem = self.construction_problem(site.owner)
        if problem:
            if any(u.defn.can_build and u.owner == site.owner for u in self._units(dozer_ids)):
                self.emit("cannot_build", pid=site.owner, reason=problem)
            return
        for u in self._units(dozer_ids):
            if not u.defn.can_build or u.owner != site.owner:
                continue
            u.clear_orders(self)
            u.order = "build"
            u.build_id = site.id
            u.tries = 0

    def cmd_harvest(self, harvester_ids, rig_id: int) -> None:
        """Make harvesters work the given oil rig."""
        rig = self.get(rig_id)
        if rig is None or rig.kind != "building" or rig.role != "oil_rig":
            return
        for u in self._units(harvester_ids):
            if u.defn.can_harvest and u.owner == rig.owner:
                u.harvest_rig(self, rig)

    def cmd_heal(self, medic_ids, target_id: int) -> None:
        """Order medics to heal an own infantry unit."""
        t = self.get(target_id)
        if t is None or t.kind != "unit" or not t.is_infantry:
            return
        for u in self._units(medic_ids):
            if u.defn.can_heal and u.owner == t.owner and u is not t:
                u.clear_orders(self)
                u.order = "heal"
                u.heal_id = t.id

    def cmd_train(self, building_id: int, unit_role: str) -> bool:
        """Pay for and enqueue a unit at a producing building."""
        b = self.get(building_id)
        if b is None or b.kind != "building":
            return False
        pid = b.owner
        p = self.players[pid]
        if not b.complete or unit_role not in b.defn.produces:
            self.emit("cannot_build", pid=pid, reason="Cannot produce that here")
            return False
        ok, reason = self.can_produce(pid, unit_role)
        if not ok:
            self.emit("cannot_build", pid=pid, reason=reason)
            return False
        if len(b.queue) >= data.MAX_QUEUE:
            self.emit("cannot_build", pid=pid, reason="Queue is full")
            return False
        cost = data.unit_def(p.faction, unit_role).cost
        if p.oil < cost:
            self.emit("insufficient_oil", pid=pid)
            return False
        p.oil -= cost
        b.queue.append({"role": unit_role, "progress": 0.0, "cost": cost})
        return True

    def cmd_cancel_train(self, building_id: int, index: int = -1) -> None:
        """Remove a queue entry (default: the last one) and refund its cost."""
        b = self.get(building_id)
        if b is None or b.kind != "building" or not b.queue:
            return
        try:
            item = b.queue.pop(index)
        except IndexError:
            return
        self.players[b.owner].oil += item.get("cost", 0)

    def cmd_set_rally(self, building_id: int, x: float, y: float) -> None:
        """Set the rally point new units of a producing building drive to."""
        b = self.get(building_id)
        if b is None or b.kind != "building" or not b.defn.produces:
            return
        b.rally = self.clamp_point(x, y)

    # ------------------------------------------------------------------
    # helpers used by entities
    # ------------------------------------------------------------------
    def request_path(self, unit: Unit) -> None:
        """Queue a path computation toward ``unit.goal`` (served by budget)."""
        if not unit.path_pending:
            unit.path_pending = True
            self.path_queue.append(unit.id)

    def _serve_paths(self) -> None:
        """Serve queued path requests within the per-tick expansion budget.

        Units of a group that start close together and go to nearby goals
        share one A* search: the waypoints of a path computed earlier in the
        same tick are reused when the unit can see its first waypoint and the
        last shared waypoint can see the unit's own goal.

        A search is never allowed to blow the budget: once the budget of the
        tick is used up, the search in progress is suspended and resumed
        first thing next tick (the unit keeps waiting with ``path_pending``).
        """
        q = self.path_queue
        pf = self.pf
        work0 = pf.work
        searched = 0
        shared: List[Tuple[int, int, int, int, List[Tuple[float, float]]]] = []
        while True:
            # A* expansions + line-of-sight work (smoothing, shared paths)
            spent = searched + (pf.work - work0) // LINE_STEPS_PER_EXPANSION
            if spent >= PATH_BUDGET:
                break
            act = self._active_search
            if act is not None:
                uid, goal, search = act
                u = self.entities.get(uid)
                if u is None or not u.alive or not u.path_pending or search.abandoned:
                    # unit gone / stopped meanwhile (or the search was reset)
                    self._active_search = None
                    if u is not None and u.alive and u.path_pending:
                        q.insert(0, uid)
                    continue
                before = search.expansions
                done = search.run(PATH_BUDGET - spent)
                searched += search.expansions - before + 20
                if not done:
                    break
                self._active_search = None
                if u.goal != goal:
                    q.insert(0, uid)         # re-ordered while we searched: search again
                    continue
                u.path_pending = False
                path = search.path()
                self._share(shared, u, goal, path, search)
                u.path = list(path)
                continue
            if not q:
                break
            uid = q.pop(0)
            u = self.entities.get(uid)
            if u is None or not u.alive or not u.path_pending:
                continue
            if u.goal is None:
                u.path_pending = False
                continue
            gx, gy = u.goal
            clearance = min(12.0, u.radius + 2.0)
            stx, sty = int(u.x // TILE), int(u.y // TILE)
            gtx, gty = int(gx // TILE), int(gy // TILE)
            path = None
            if pf.passable(gtx, gty):
                for (a, b, c, d, pts) in shared:
                    if abs(a - stx) > 6 or abs(b - sty) > 6 or abs(c - gtx) > 5 \
                            or abs(d - gty) > 5:
                        continue
                    lx, ly = pts[-2]
                    if not pf.line_clear(lx, ly, gx, gy, clearance):
                        continue
                    # join the shared path at the furthest visible early waypoint
                    for i in range(min(3, len(pts) - 1) - 1, -1, -1):
                        fx, fy = pts[i]
                        if pf.line_clear(u.x, u.y, fx, fy, clearance):
                            path = pts[i:-1] + [(gx, gy)]
                            break
                    if path is not None:
                        break
            if path is None:
                self._active_search = (uid, u.goal,
                                       pf.start_search(u.x, u.y, gx, gy, clearance=clearance))
                continue
            u.path_pending = False
            u.path = list(path)

    @staticmethod
    def _share(shared, u: Unit, goal, path, search) -> None:
        """Offer a freshly searched path for reuse by the rest of the tick."""
        if len(path) >= 3 and search.expansions > 50:
            shared.append((int(u.x // TILE), int(u.y // TILE), int(goal[0] // TILE),
                           int(goal[1] // TILE), path))
            if len(shared) > 8:
                shared.pop(0)

    def adjacent_spot(self, b: Building, x: float, y: float) -> Tuple[float, float]:
        """Centre of the passable tile around ``b`` closest to (x, y)."""
        best = None
        bestd = 1e18
        for tx, ty in self._ring_tiles(b):
            if not self.pf.passable(tx, ty):
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            d = (cx - x) ** 2 + (cy - y) ** 2
            if d < bestd:
                best, bestd = (cx, cy), d
        if best is None:
            near = self.pf.nearest_passable(int(b.x // TILE), int(b.y // TILE))
            if near is None:
                return (b.x, b.y)
            return ((near[0] + 0.5) * TILE, (near[1] + 0.5) * TILE)
        return best

    def build_spot(self, site: Building, unit: Unit, attempt: int = 0
                   ) -> Tuple[float, float]:
        """Where a bulldozer should drive to work on ``site``.

        Candidates are the passable tiles around the footprint that the unit
        can reach, free ones (no other ground unit on them) first, each
        group closest first.  ``attempt`` > 0 (the previous approach failed)
        cycles to the next candidate instead of retrying the same crowded
        tile.
        """
        pf = self.pf
        utx, uty = unit.tile()
        comp = pf.component(utx, uty)
        if not comp:
            near = pf.nearest_passable(utx, uty, max_radius=4)
            comp = pf.component(*near) if near is not None else 0
        free = []
        busy = []
        for tx, ty in self._ring_tiles(site):
            if not pf.passable(tx, ty) or (comp and pf.component(tx, ty) != comp):
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            d = (cx - unit.x) ** 2 + (cy - unit.y) ** 2
            occupied = any(e.kind == "unit" and e is not unit and e.alive and not e.is_air
                           and abs(e.x - cx) < TILE * 0.5 and abs(e.y - cy) < TILE * 0.5
                           for e in self._query(cx, cy, TILE))
            (busy if occupied else free).append((d, cx, cy))
        cands = sorted(free) + sorted(busy)
        if not cands:
            return self.adjacent_spot(site, unit.x, unit.y)
        _d, cx, cy = cands[attempt % len(cands)]
        return cx, cy

    @staticmethod
    def _ring_tiles(b: Building) -> List[Tuple[int, int]]:
        """Tiles surrounding a footprint, south side first (exit order)."""
        return World._ring_rect(b.tx, b.ty, b.w, b.h)

    @staticmethod
    def _ring_rect(tx: int, ty: int, w: int, h: int) -> List[Tuple[int, int]]:
        """Tiles surrounding the footprint rect, south side first (exit order)."""
        cx = tx + (w - 1) / 2.0
        south = sorted(range(tx - 1, tx + w + 1), key=lambda x: (abs(x - cx), x))
        out = [(x, ty + h) for x in south]
        side = sorted(range(ty, ty + h), key=lambda y: (-y, y))
        out += [(tx + w, y) for y in side]
        out += [(tx - 1, y) for y in side]
        north = sorted(range(tx - 1, tx + w + 1), key=lambda x: (abs(x - cx), x))
        out += [(x, ty - 1) for x in north]
        return out

    def spawn_spot(self, b: Building) -> Optional[Tuple[float, float]]:
        """Free passable tile centre next to the building's exit (south first)."""
        first = None
        for tx, ty in self._ring_tiles(b):
            if not self.pf.passable(tx, ty):
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            if first is None:
                first = (cx, cy)
            busy = False
            for e in self.entities.values():
                if (e.kind == "unit" and not e.is_air and abs(e.x - cx) < 14
                        and abs(e.y - cy) < 14):
                    busy = True
                    break
            if not busy:
                return (cx, cy)
        return first

    def _refresh_docks(self) -> None:
        for e in self.entities.values():
            if e.kind == "building" and e.role in ("oil_rig", "refinery"):
                spot = None
                for tx, ty in self._ring_tiles(e):
                    if self.pf.passable(tx, ty):
                        spot = ((tx + 0.5) * TILE, (ty + 0.5) * TILE)
                        break
                if spot is not None:
                    e.dock = spot

    def find_target(self, ent: Entity, radius: Optional[float] = None) -> Optional[Entity]:
        """Best visible enemy ``ent`` can hit, within weapon range (or ``radius``)."""
        rmax = radius if radius is not None else ent.max_range()
        if rmax <= 0:
            return None
        best = None
        bests = 1e18
        owner = ent.owner
        for e in self._query(ent.x, ent.y, rmax + TILE):
            if e.owner == owner or not e.alive:
                continue
            if not ent.can_attack(e):
                continue
            rng = ent.range_vs(e) if radius is None else radius
            d = gap(ent, e)
            if d > rng:
                continue
            if not self.is_visible_to(e, owner):
                continue
            score = d
            if e.kind == "building":
                score += 2 * TILE
            elif e.weapons:
                score -= TILE
            if score < bests:
                best, bests = e, score
        return best

    def find_heal_target(self, medic: Unit) -> Optional[Unit]:
        """Closest damaged own infantry within the medic's sight."""
        best = None
        bestd = 1e18
        for e in self._query(medic.x, medic.y, medic.sight_px):
            if (e.kind != "unit" or e is medic or e.owner != medic.owner or not e.alive
                    or not e.is_infantry or e.hp >= e.max_hp):
                continue
            d = math.hypot(e.x - medic.x, e.y - medic.y)
            if d <= medic.sight_px and d < bestd:
                best, bestd = e, d
        return best

    # -- combat ------------------------------------------------------------
    def fire(self, shooter: Entity, weapon: data.WeaponDef, target: Entity) -> None:
        """Launch the projectile(s) of one shot and emit a ``shot`` event."""
        ang = math.atan2(target.y - shooter.y, target.x - shooter.x)
        if shooter.kind == "building":
            r = 14.0
            z0 = 24.0 if shooter.role == "main_building" else 40.0
        else:
            r = shooter.defn.radius * 0.8
            z0 = shooter.z + 8.0
        mx = shooter.x + math.cos(ang) * r
        my = shooter.y + math.sin(ang) * r
        tz = target.z + (4.0 if target.kind == "unit" else 10.0)
        dmg = weapon.damage * shooter.damage_mult
        for k in range(max(1, weapon.burst)):
            off = (k - (weapon.burst - 1) / 2.0) * 5.0
            px = mx - math.sin(ang) * off
            py = my + math.cos(ang) * off
            self.projectiles.append(Projectile(px, py, z0, weapon, shooter.owner, target,
                                               target.x, target.y, tz, dmg, shooter.id))
        self.emit("shot", x=shooter.x, y=shooter.y, tx=target.x, ty=target.y,
                  weapon=weapon.id, owner=shooter.owner, z=shooter.z, tz=tz, id=shooter.id)

    def projectile_impact(self, p: Projectile, target: Optional[Entity]) -> None:
        """Apply direct and splash damage of a projectile that arrived."""
        w = data.WEAPONS[p.weapon_id]
        if target is not None and target.alive and target.owner != p.owner:
            if target.is_air == p.air:
                self.damage(target, p.damage * data.damage_multiplier(w.warhead, target.armor),
                            p.owner, p.shooter_id)
        if w.splash > 0:
            for e in self.entities_in_radius(p.x, p.y, w.splash):
                if e is target or e.owner == p.owner or not e.alive:
                    continue
                is_air = e.kind == "unit" and e.is_air
                if is_air != p.air:
                    continue
                if e.kind == "unit":
                    d = math.hypot(e.x - p.x, e.y - p.y)
                else:
                    d = point_rect_dist(p.x, p.y, *e.rect_px())
                f = max(0.0, 1.0 - d / w.splash)
                if f > 0:
                    self.damage(e, p.damage * f * data.damage_multiplier(w.warhead, e.armor),
                                p.owner, p.shooter_id)
        self.emit("impact", x=p.x, y=p.y, z=p.z, warhead=w.warhead, splash=w.splash)

    def damage(self, target: Entity, amount: float, by_pid: Optional[int] = None,
               by_id: Optional[int] = None) -> None:
        """Apply ``amount`` damage, trigger alerts / retaliation, kill at 0 hp."""
        if not target.alive or amount <= 0:
            return
        target.hp -= amount
        if by_id is not None:
            target.last_attacker = by_id
        if by_pid is not None and by_pid != target.owner:
            o = target.owner
            if 0 <= o < len(self.under_attack_t) and self.time - self.under_attack_t[o] >= \
                    UNDER_ATTACK_THROTTLE:
                self.under_attack_t[o] = self.time
                self.emit("under_attack", pid=o, id=target.id, x=target.x, y=target.y)
            attacker = self.get(by_id)
            if attacker is not None and target.hp > 0:
                self._retaliate(target, attacker)
        if target.hp <= 0:
            self.kill(target, by_pid, by_id)

    def _retaliate(self, victim: Entity, attacker: Entity) -> None:
        if not victim.weapons or not victim.can_attack(attacker):
            return
        if victim.kind == "unit":
            if victim.order not in ("idle", "guard"):
                return
            cur = self.get(victim.target_id)
            if cur is not None and gap(victim, cur) <= victim.range_vs(cur):
                return
            victim.target_id = attacker.id
            victim.auto_target = True
        else:
            cur = self.get(victim.target_id)
            if cur is None and gap(victim, attacker) <= victim.range_vs(attacker):
                victim.target_id = attacker.id

    def kill(self, e: Entity, by_pid: Optional[int] = None, by_id: Optional[int] = None) -> None:
        """Destroy an entity: events, stats, grid clean-up, removal."""
        if not e.alive:
            return
        e.alive = False
        e.hp = 0.0
        owner = self.players[e.owner]
        killer = self.players[by_pid] if by_pid is not None and 0 <= by_pid < len(
            self.players) and by_pid != e.owner else None
        if e.kind == "building":
            size = "large"
            owner.stats["buildings_lost"] += 1
            if killer is not None:
                killer.stats["buildings_killed"] += 1
            W = self.map.width
            for (x, y) in e.tiles():
                if self.map.in_bounds(x, y) and self.building_grid[y * W + x] == e.id:
                    self.building_grid[y * W + x] = 0
                    self.pf.set_blocked(x, y, False)
            occ = self.get(e.docked_id)
            if occ is not None and occ.kind == "unit":
                occ.dock_id = None
            e.docked_id = None
            if e.queue:
                # production is prepaid: give back what was not yet built
                refund = sum(float(item.get("cost", 0)) * (1.0 - float(item.get("progress", 0.0)))
                             for item in e.queue)
                e.queue = []
                if refund > 0:
                    owner.oil += refund
                    self.emit("production_refund", pid=e.owner, id=e.id,
                              amount=round(refund, 1))
            if e.role == "main_building":
                self._hq_tick = -1
        else:
            if e.is_infantry:
                size = "small"
            else:
                size = "large" if e.role in ("heavy", "harvester") else "medium"
            owner.stats["units_lost"] += 1
            if killer is not None:
                killer.stats["units_killed"] += 1
            e.release_dock(self)
        shooter = self.get(by_id)
        if shooter is not None and shooter.alive and killer is not None:
            shooter.kills += 1
            shooter.veterancy = sum(1 for k in (3, 7, 12) if shooter.kills >= k)
        z = e.z
        self.emit("explosion", x=e.x, y=e.y, z=z, size=size, air=z > 4)
        self.emit("destroyed", pid=e.owner, id=e.id, kind=e.kind, role=e.role, x=e.x, y=e.y,
                  z=z, angle=e.angle, by=(by_pid if killer is not None else None))
        self.entities.pop(e.id, None)
        self._buckets_dirty = True
        if e.kind == "building":
            self._refresh_docks()

    # -- construction / production / oil -------------------------------------
    def advance_construction(self, site: Building, dt: float) -> None:
        """One bulldozer works ``dt`` seconds on ``site``."""
        if site.complete or not site.alive:
            return
        if not self.has_main_building(site.owner):
            return          # the main building is required for all construction
        bt = max(0.1, site.defn.build_time)
        dp = min(dt / bt, 1.0 - site.build_progress)
        site.build_progress += dp
        site.hp = min(site.max_hp, site.hp + site.max_hp * 0.9 * dp)
        if site.build_progress >= 1.0 - 1e-9:
            self.complete_building(site)

    def complete_building(self, b: Building) -> None:
        """Finish construction (free unit, events, stats)."""
        b.complete = True
        b.build_progress = 1.0
        p = self.players[b.owner]
        p.stats["buildings_built"] += 1
        self.emit("building_complete", pid=b.owner, id=b.id, role=b.role)
        self._update_power()
        if b.defn.free_unit and not b.free_unit_given:
            b.free_unit_given = True
            spot = self.spawn_spot(b) or (b.x, b.y + b.h * TILE / 2 + TILE / 2)
            u = self.spawn_unit(b.owner, b.defn.free_unit, spot[0], spot[1])
            self.emit("unit_ready", pid=b.owner, id=u.id, role=u.role)
            if u.defn.can_harvest:
                self.harvester_seek_work(u)

    def advance_production(self, b: Building, dt: float) -> None:
        """Advance the active queue entry; spawn the unit when done."""
        item = b.queue[0]
        p = self.players[b.owner]
        udef = data.unit_def(p.faction, item["role"])
        f = data.LOW_POWER_PRODUCTION_FACTOR if p.low_power else 1.0
        item["progress"] = min(1.0, item["progress"] + dt / max(0.1, udef.build_time) * f)
        if item["progress"] < 1.0:
            return
        if udef.flying:
            pos = (b.x, b.y)
        else:
            pos = self.spawn_spot(b)
            if pos is None:
                return      # exit blocked - hold the finished unit
        b.queue.pop(0)
        u = self.spawn_unit(b.owner, item["role"], pos[0], pos[1])
        p.stats["units_built"] += 1
        self.emit("unit_ready", pid=b.owner, id=u.id, role=u.role)
        if b.rally is not None:
            u.order = "move"
            u.set_goal(self, *b.rally)
        elif u.defn.can_harvest:
            self.harvester_seek_work(u)
        else:
            # step away from the door so the exit stays free
            dx, dy = u.x - b.x, u.y - b.y
            d = math.hypot(dx, dy) or 1.0
            if udef.flying:
                dx, dy, d = 0.0, 1.0, 1.0
            off = 1.5 * TILE + (self.tick % 3) * 6
            tx, ty = u.x + dx / d * off, u.y + dy / d * off
            if udef.flying or self.passable_px(tx, ty):
                u.order = "move"
                u.set_goal(self, tx, ty)

    def pump_rig(self, rig: Building, dt: float) -> None:
        """Pump oil from the rig's field into its storage."""
        if rig.field_id is None:
            return
        field = self.map.oil_fields[rig.field_id]
        if field.reserve <= 0:
            return
        space = rig.defn.storage - rig.stored_oil
        if space <= 0:
            return
        amt = min(rig.defn.pump_rate * dt, field.reserve, space)
        field.reserve -= amt
        rig.stored_oil += amt
        if field.reserve <= 1e-9:
            field.reserve = 0.0
            if field.id not in self.depleted_fields:
                self.depleted_fields.append(field.id)
                self.emit("field_depleted", field_id=field.id)

    def field_dry(self, rig: Building) -> bool:
        if rig.field_id is None:
            return True
        return self.map.oil_fields[rig.field_id].reserve <= 0

    def rig_usable(self, rig: Entity, pid: int) -> bool:
        """Is ``rig`` an alive, completed own rig that has (or will have) oil?"""
        return (rig is not None and rig.alive and rig.kind == "building"
                and rig.role == "oil_rig" and rig.owner == pid and rig.complete
                and (rig.stored_oil > 1e-6 or not self.field_dry(rig)))

    def dock_free(self, b: Building, unit: Unit) -> bool:
        occ = self.get(b.docked_id)
        return (occ is None or occ is unit or not occ.alive
                or getattr(occ, "dock_id", None) != b.id)

    def nearest_refinery(self, pid: int, x: float, y: float,
                         exclude: Optional[int] = None) -> Optional[Building]:
        best = None
        bestd = 1e18
        for e in self.entities.values():
            if (e.kind != "building" or e.owner != pid or e.role != "refinery"
                    or not e.complete or e.id == exclude):
                continue
            d = math.hypot(e.dock[0] - x, e.dock[1] - y)
            if e.docked_id is not None and self.get(e.docked_id) is not None:
                d += 6 * TILE
            if d < bestd:
                best, bestd = e, d
        return best

    def harvester_seek_work(self, u: Unit, exclude: Optional[int] = None) -> None:
        """Send an idle (or redirected) harvester to the best rig / refinery."""
        cap = u.defn.cargo_capacity
        if u.cargo >= cap - 1e-6:
            u._go_refinery(self)
            return
        assigned: Dict[int, int] = {}
        for e in self.entities.values():
            if e.kind == "unit" and e is not u and e.defn.can_harvest and e.order == "harvest" \
                    and e.rig_id is not None:
                assigned[e.rig_id] = assigned.get(e.rig_id, 0) + 1
        best = None
        bests = 1e18
        for e in self.entities.values():
            if e.kind != "building" or e.role != "oil_rig" or e.id == exclude:
                continue
            if not self.rig_usable(e, u.owner):
                continue
            s = (math.hypot(e.dock[0] - u.x, e.dock[1] - u.y)
                 + assigned.get(e.id, 0) * 12 * TILE - e.stored_oil * 0.05)
            if s < bests:
                best, bests = e, s
        if best is not None:
            u.harvest_rig(self, best)
            return
        if u.cargo > 0 and self.nearest_refinery(u.owner, u.x, u.y) is not None:
            u._go_refinery(self)
            return
        u.release_dock(self)
        if u.order != "idle":
            u.stop_moving()
            u.become_idle()
        u.harvest_state = ""
        u.rig_id = None
        u.refinery_id = None
        u.idle_t = 0.0

    def rig_with_oil(self, u: Unit, need: float, exclude: Optional[int] = None
                     ) -> Optional[Building]:
        """Closest other own rig holding at least ``min(need, 250)`` oil whose
        dock is free and that no other harvester is heading to."""
        want = min(need, 250.0)
        busy = set()
        for e in self.entities.values():
            if e.kind == "unit" and e is not u and e.defn.can_harvest and e.order == "harvest" \
                    and e.rig_id is not None and e.harvest_state in ("to_rig", "loading",
                                                                      "waiting"):
                busy.add(e.rig_id)
        best = None
        bestd = 1e18
        for e in self.entities.values():
            if (e.kind != "building" or e.role != "oil_rig" or e.id == exclude
                    or e.id in busy or e.owner != u.owner or not e.complete
                    or e.stored_oil < want):
                continue
            d = math.hypot(e.dock[0] - u.x, e.dock[1] - u.y)
            if d < bestd:
                best, bestd = e, d
        return best

    def deliver_oil(self, pid: int, amount: float) -> float:
        """Credit refined oil (AI income multiplier applied). Returns credited amount."""
        p = self.players[pid]
        mult = data.AI_INCOME_MULT.get(self.difficulty, 1.0) if p.is_ai else 1.0
        got = amount * mult
        p.oil += got
        p.stats["oil_harvested"] += got
        return got

    # ------------------------------------------------------------------
    # simulation step
    # ------------------------------------------------------------------
    def _update_power(self) -> None:
        prod = [0] * len(self.players)
        cons = [0] * len(self.players)
        for e in self.entities.values():
            if e.kind == "building" and e.complete and e.alive:
                pw = e.defn.power
                if pw >= 0:
                    prod[e.owner] += pw
                else:
                    cons[e.owner] -= pw
        for p in self.players:
            p.power_produced = prod[p.id]
            p.power_consumed = cons[p.id]
            low = p.low_power
            if low and not p.was_low_power:
                self.emit("low_power", pid=p.id)
            p.was_low_power = low
        for e in self.entities.values():
            if e.kind == "building":
                e.powered = not self.players[e.owner].low_power

    def update(self, dt: float = SIM_DT) -> None:
        """Advance the simulation by ``dt`` seconds (one fixed tick)."""
        self.tick += 1
        self.time += dt
        self._rebuild_buckets()
        self._update_power()
        self._serve_paths()
        ents = list(self.entities.values())
        for e in ents:
            if e.alive and e.kind == "building":
                e.update(self, dt)
        ground: List[Unit] = []
        air: List[Unit] = []
        for e in ents:
            if e.alive and e.kind == "unit":
                e.update(self, dt)
                if e.alive:
                    (air if e.is_air else ground).append(e)
        self._separate(ground, air, dt)
        if self.projectiles:
            for p in list(self.projectiles):
                if p.alive:
                    p.update(self, dt)
            self.projectiles = [p for p in self.projectiles if p.alive]
        if self.tick % FOG_EVERY == 0:
            self._update_fog()
        self._check_victory()

    def _separate(self, ground: List[Unit], air: List[Unit], dt: float) -> None:
        """Soft separation between units and push-out from blocked tiles."""
        W = self.map.width
        cells: Dict[int, List[Unit]] = {}
        for u in ground:
            key = int(u.y // TILE) * W + int(u.x // TILE)
            lst = cells.get(key)
            if lst is None:
                cells[key] = [u]
            else:
                lst.append(u)
        push: Dict[int, List[float]] = {}
        for u in ground:
            cx, cy = int(u.x // TILE), int(u.y // TILE)
            ru = u.radius
            for oy in (-1, 0, 1):
                base = (cy + oy) * W
                for ox in (-1, 0, 1):
                    lst = cells.get(base + cx + ox)
                    if not lst:
                        continue
                    for v in lst:
                        if v.id <= u.id:
                            continue
                        dx = v.x - u.x
                        dy = v.y - u.y
                        md = (ru + v.radius) * 0.8
                        d2 = dx * dx + dy * dy
                        if d2 >= md * md:
                            continue
                        d = math.sqrt(d2)
                        if d < 1e-3:
                            a = (u.id * 2.399) % (2 * math.pi)
                            dx, dy, d = math.cos(a), math.sin(a), 1.0
                        overlap = min(md - d, 6.0) * 0.5
                        wu = self._push_weight(u, v)
                        wv = self._push_weight(v, u)
                        tot = wu + wv
                        if tot <= 0:
                            continue
                        nx, ny = dx / d * overlap, dy / d * overlap
                        if wu > 0:
                            pu = push.setdefault(u.id, [0.0, 0.0, u])
                            k = 2 * wu / tot
                            pu[0] -= nx * k
                            pu[1] -= ny * k
                        if wv > 0:
                            pv = push.setdefault(v.id, [0.0, 0.0, v])
                            k = 2 * wv / tot
                            pv[0] += nx * k
                            pv[1] += ny * k
                        # head-on: a push along the centre line alone cannot
                        # resolve it, so a unit driving into the other one
                        # also sidesteps to its own right (both do when they
                        # meet face to face, which lets them pass)
                        if wu > 0 and u.moving:
                            hx, hy = math.cos(u.angle), math.sin(u.angle)
                            if (hx * dx + hy * dy) > HEAD_ON_COS * d and not (
                                    v.moving and math.cos(v.angle - u.angle) > 0.3):
                                pu = push.setdefault(u.id, [0.0, 0.0, u])
                                pu[0] -= hy * overlap * SIDESTEP
                                pu[1] += hx * overlap * SIDESTEP
                        if wv > 0 and v.moving:
                            hx, hy = math.cos(v.angle), math.sin(v.angle)
                            if -(hx * dx + hy * dy) > HEAD_ON_COS * d and not (
                                    u.moving and math.cos(u.angle - v.angle) > 0.3):
                                pv = push.setdefault(v.id, [0.0, 0.0, v])
                                pv[0] -= hy * overlap * SIDESTEP
                                pv[1] += hx * overlap * SIDESTEP
        for px, py, u in push.values():
            m = math.hypot(px, py)
            if m > 3.0:
                px, py = px / m * 3.0, py / m * 3.0
            nx, ny = u.x + px, u.y + py
            if self.passable_px(nx, ny):
                u.x, u.y = nx, ny
            elif self.passable_px(nx, u.y):
                u.x = nx
            elif self.passable_px(u.x, ny):
                u.y = ny
        # push-out of blocked tiles
        pf = self.pf
        for u in ground:
            tx, ty = int(u.x // TILE), int(u.y // TILE)
            if pf.passable(tx, ty):
                continue
            near = pf.nearest_passable(tx, ty, max_radius=5)
            if near is None:
                continue
            gx, gy = (near[0] + 0.5) * TILE, (near[1] + 0.5) * TILE
            dx, dy = gx - u.x, gy - u.y
            d = math.hypot(dx, dy)
            step = min(d, PUSH_OUT_SPEED * dt)
            if d > 1e-6:
                u.x += dx / d * step
                u.y += dy / d * step
        # aircraft keep some distance from each other
        n = len(air)
        for i in range(n):
            a = air[i]
            for j in range(i + 1, n):
                b = air[j]
                dx = b.x - a.x
                dy = b.y - a.y
                md = (a.radius + b.radius) * 1.1
                d2 = dx * dx + dy * dy
                if d2 >= md * md:
                    continue
                d = math.sqrt(d2)
                if d < 1e-3:
                    ang = (a.id * 2.399) % (2 * math.pi)
                    dx, dy, d = math.cos(ang), math.sin(ang), 1.0
                k = min(md - d, 4.0) * 0.25
                a.x -= dx / d * k
                a.y -= dy / d * k
                b.x += dx / d * k
                b.y += dy / d * k

    @staticmethod
    def _push_weight(u: Unit, other: Unit) -> float:
        """How much ``u`` yields when overlapping ``other``."""
        if u.dock_id is not None and u.harvest_state in ("loading", "unloading"):
            return 0.0
        if u.order == "build" and not u.moving and not u.path_pending:
            return 0.0      # a working bulldozer holds its spot at the site
        if u.moving and not other.moving:
            return 0.3
        if not u.moving and other.moving:
            return 0.7
        return 0.5

    def _check_victory(self) -> None:
        if self.game_over:
            return
        counts = [0] * len(self.players)
        # what can still fight back: buildings and armed units (a lone
        # bulldozer / harvester / medic can neither build without a main
        # building nor ever destroy anything)
        assets = [0] * len(self.players)
        for e in self.entities.values():
            if e.alive:
                counts[e.owner] += 1
                if e.kind == "building" or e.weapons:
                    assets[e.owner] += 1
        if any(counts):
            self._populated = True
        elif not self._populated:
            return          # empty sandbox world (tests / editor): nothing to decide
        for p in self.players:
            if not p.defeated and assets[p.id] == 0:
                p.defeated = True
        alive = [p for p in self.players if not p.defeated]
        if len(alive) <= 1:
            # one survivor wins; if the last forces died together it is a draw
            self.game_over = True
            self.winner = alive[0].id if alive else None
            self.emit("game_over", winner=self.winner)

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """Full JSON-safe snapshot of the simulation."""
        v, internal, gauss = self.rng.getstate()
        return {
            "version": SAVE_VERSION,
            "seed": self.seed,
            "map_size": self.map_size,
            "human_faction": self.human_faction,
            "difficulty": self.difficulty,
            "fog_of_war": self.fog_of_war,
            "map": self.map.to_dict(),
            "time": self.time,
            "tick": self.tick,
            "winner": self.winner,
            "game_over": self.game_over,
            "populated": self._populated,
            "next_id": self.next_id,
            "rng": [v, list(internal), gauss],
            "players": [p.to_dict() for p in self.players],
            "entities": [e.to_dict() for e in self.entities.values()],
            "projectiles": [p.to_dict() for p in self.projectiles],
            "path_queue": self._pending_path_ids(),
            "under_attack_t": list(self.under_attack_t),
            "depleted_fields": list(self.depleted_fields),
        }

    def _pending_path_ids(self) -> List[int]:
        """Path requests to save: the suspended search (if any) comes first."""
        out = list(self.path_queue)
        if self._active_search is not None and self._active_search[0] not in out:
            out.insert(0, self._active_search[0])
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "World":
        """Rebuild a world saved with :meth:`to_dict`."""
        game_map = GameMap.from_dict(d["map"])
        w = cls(d["seed"], d.get("map_size", game_map.width), d.get("human_faction", "coalition"),
                d.get("difficulty", "normal"), d.get("fog_of_war", True), _empty=True,
                _map=game_map)
        w.time = float(d["time"])
        w.tick = int(d["tick"])
        w.winner = d.get("winner")
        w.game_over = bool(d.get("game_over", w.winner is not None))
        w.next_id = int(d["next_id"])
        v, internal, gauss = d["rng"]
        w.rng.setstate((v, tuple(internal), gauss))
        w.players = [Player.from_dict(p) for p in d["players"]]
        for ed in d["entities"]:
            if ed["kind"] == "building":
                b = Building.from_dict(ed)
                w.entities[b.id] = b
                for (x, y) in b.tiles():
                    if w.map.in_bounds(x, y):
                        w.building_grid[y * w.map.width + x] = b.id
                        w.pf.set_blocked(x, y, True)
            else:
                u = Unit.from_dict(ed)
                w.entities[u.id] = u
        w.projectiles = [Projectile.from_dict(p) for p in d.get("projectiles", [])]
        w.path_queue = [int(i) for i in d.get("path_queue", [])]
        w.under_attack_t = [float(t) for t in d.get("under_attack_t", [-1e9, -1e9])]
        w.depleted_fields = [int(i) for i in d.get("depleted_fields", [])]
        w._populated = bool(d.get("populated", bool(w.entities)))
        w._buckets_dirty = True
        return w
