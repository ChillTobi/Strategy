"""Entities of the simulation: units, buildings and projectiles.

Every entity carries the attributes documented in ARCHITECTURE.md section 5
(the renderer, HUD and AI rely on them) plus private-ish bookkeeping for its
behaviour.  Behaviour lives in the ``update(world, dt)`` methods; the
:class:`~wasteland.world.World` provides queries (spatial look-ups, path
finding, visibility) and side effects (firing, damage, spawning, events).

All state that matters is serialised by ``to_dict()`` / ``from_dict()`` with
JSON-safe types only.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from . import data
from .settings import SIM_DT, TILE

TAU = 2.0 * math.pi

#: seconds between target-acquisition scans
ACQUIRE_INTERVAL = 0.4
#: how far (px) an idle unit chases an auto-acquired target from its guard post
LEASH_PX = 6 * TILE
#: extra px an idle unit will chase beyond its weapon range
CHASE_MARGIN_PX = 3 * TILE
#: minimum seconds between re-paths while chasing a target
CHASE_REPATH = 0.6
#: seconds without progress before a moving unit re-paths
STUCK_TIME = 1.0
#: re-path attempts before a blocked unit gives up its move
MAX_REPATHS = 4
#: px from a dock at which a harvester claims / waits for it
DOCK_CLAIM_PX = 2.0 * TILE
#: px a harvester must be from the dock to count as docked
DOCK_EPS = 6.0
#: px from a construction site (footprint edge) a bulldozer works from
BUILD_REACH_PX = TILE * 1.05
#: failed approaches in a row before a bulldozer gives up on a site
MAX_BUILD_TRIES = 4
#: turret rotation speed (rad/s) for buildings
BUILDING_TURRET_RATE = 4.5
#: veterancy thresholds (kills) and damage bonus per level
VETERANCY_KILLS = (3, 7, 12)
VETERANCY_BONUS = 0.12
#: idle seconds before a harvester looks for work on its own
HARVESTER_IDLE_SEEK = 1.5
#: altitude change rate (px/s) for aircraft
CLIMB_RATE = 60.0


# ---------------------------------------------------------------------------
# small geometry helpers
# ---------------------------------------------------------------------------

def angdiff(a: float, b: float) -> float:
    """Signed smallest difference ``a - b`` in (-pi, pi]."""
    return (a - b + math.pi) % TAU - math.pi


def turn_toward(cur: float, target: float, max_step: float) -> float:
    """Rotate angle ``cur`` toward ``target`` by at most ``max_step`` radians."""
    d = angdiff(target, cur)
    if -max_step <= d <= max_step:
        return target
    return cur + (max_step if d > 0 else -max_step)


def point_rect_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    """Euclidean distance from a point to an axis-aligned rectangle (0 inside)."""
    dx = x0 - px if px < x0 else (px - x1 if px > x1 else 0.0)
    dy = y0 - py if py < y0 else (py - y1 if py > y1 else 0.0)
    if dx == 0.0:
        return dy
    if dy == 0.0:
        return dx
    return math.hypot(dx, dy)


def gap(a: "Entity", b: "Entity") -> float:
    """Distance between two entities' shapes (used for weapon ranges).

    Units are points (minus a bit of the target's radius), buildings are
    their footprint rectangles.
    """
    if b.kind == "building":
        if a.kind == "building":
            ax0, ay0, ax1, ay1 = a.rect_px()
            bx0, by0, bx1, by1 = b.rect_px()
            dx = max(0.0, bx0 - ax1, ax0 - bx1)
            dy = max(0.0, by0 - ay1, ay0 - by1)
            return math.hypot(dx, dy)
        return point_rect_dist(a.x, a.y, *b.rect_px())
    if a.kind == "building":
        return max(0.0, point_rect_dist(b.x, b.y, *a.rect_px()) - b.defn.radius * 0.5)
    return max(0.0, math.hypot(b.x - a.x, b.y - a.y) - b.defn.radius * 0.5)


def _tup(v):
    return None if v is None else (float(v[0]), float(v[1]))


# ---------------------------------------------------------------------------
# Entity
# ---------------------------------------------------------------------------

class Entity:
    """Common base of units and buildings."""

    kind = "entity"

    def __init__(self, eid: int, owner: int, faction: str, role: str, defn, x: float, y: float):
        self.id = eid
        self.owner = owner
        self.faction = faction
        self.role = role
        self.defn = defn
        self.x = float(x)
        self.y = float(y)
        self.z = 0.0
        self.angle = math.pi / 2          # facing south (towards the viewer)
        self.turret_angle = self.angle
        self.max_hp = float(defn.hp)
        self.hp = self.max_hp
        self.alive = True
        self.target_id: Optional[int] = None
        self.auto_target = False           # target picked automatically (not ordered)
        self.last_fire = -100.0
        self.weapons: List[data.WeaponDef] = [data.WEAPONS[w] for w in defn.weapons]
        self.cooldowns: List[float] = [0.0] * len(self.weapons)
        # stagger target scans so not every entity scans on the same tick
        self.acquire_t = (eid % 12) * SIM_DT
        self.last_attacker: Optional[int] = None
        self.kills = 0
        self.veterancy = 0

    # -- descriptive properties ------------------------------------------
    @property
    def armor(self) -> str:
        """Armor class used in ``data.DAMAGE_TABLE``."""
        return self.defn.armor

    @property
    def is_air(self) -> bool:
        return False

    @property
    def sight_px(self) -> float:
        return self.defn.sight * TILE

    @property
    def selected_radius(self) -> float:
        return 16.0

    @property
    def armed(self) -> bool:
        return bool(self.weapons)

    @property
    def has_turret(self) -> bool:
        return any(w.turret for w in self.weapons)

    @property
    def damage_mult(self) -> float:
        """Weapon damage factor: faction weapon quality and veterancy."""
        return getattr(self.defn, "damage_mult", 1.0) * (1.0 + VETERANCY_BONUS * self.veterancy)

    def hp_ratio(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0

    # -- weapons -----------------------------------------------------------
    def weapon_hits(self, w: data.WeaponDef, target: "Entity") -> bool:
        """Can weapon ``w`` hit ``target`` (air/ground layer)?"""
        return w.targets_air if target.is_air else w.targets_ground

    def can_attack(self, target: "Entity") -> bool:
        """True if any weapon of this entity can hit ``target``."""
        air = target.is_air
        for w in self.weapons:
            if (w.targets_air if air else w.targets_ground):
                return True
        return False

    def range_vs(self, target: "Entity") -> float:
        """Longest range (px) of the weapons that can hit ``target``; 0 if none."""
        best = 0.0
        air = target.is_air
        for w in self.weapons:
            if (w.targets_air if air else w.targets_ground) and w.range_px > best:
                best = w.range_px
        return best

    def max_range(self) -> float:
        return max((w.range_px for w in self.weapons), default=0.0)

    def _aim_angle(self) -> float:
        return self.turret_angle if self.has_turret else self.angle

    def update_weapons(self, world, dt: float, can_fire: bool = True) -> None:
        """Cool down weapons, aim at ``target_id`` and fire when ready."""
        cds = self.cooldowns
        for i in range(len(cds)):
            if cds[i] > 0.0:
                cds[i] = max(0.0, cds[i] - dt)
        target = world.get(self.target_id) if self.target_id is not None else None
        turret = self.has_turret
        if target is None:
            if turret and self.kind == "unit":
                self.turret_angle = turn_toward(self.turret_angle, self.angle, 4.0 * dt)
            return
        desired = math.atan2(target.y - self.y, target.x - self.x)
        dist = gap(self, target)
        if turret:
            rate = BUILDING_TURRET_RATE if self.kind == "building" else max(
                4.0, self.defn.turn_rate * 1.6)
            self.turret_angle = turn_toward(self.turret_angle, desired, rate * dt)
            aligned = abs(angdiff(self.turret_angle, desired)) < 0.2
        else:
            aligned = abs(angdiff(self.angle, desired)) < 0.25
        if not can_fire or not aligned:
            return
        for i, w in enumerate(self.weapons):
            if cds[i] > 0.0 or not self.weapon_hits(w, target) or dist > w.range_px:
                continue
            world.fire(self, w, target)
            cds[i] = w.cooldown
            self.last_fire = world.time

    def acquire(self, world, radius: Optional[float] = None) -> Optional["Entity"]:
        """Pick the best visible enemy within ``radius`` (default: weapon range)."""
        return world.find_target(self, radius)

    def rect_px(self) -> Tuple[float, float, float, float]:
        r = self.defn.radius if self.kind == "unit" else 16.0
        return (self.x - r, self.y - r, self.x + r, self.y + r)

    # -- persistence ---------------------------------------------------------
    _BASE_FIELDS = ("id", "owner", "faction", "role", "x", "y", "z", "angle", "turret_angle",
                    "hp", "max_hp", "alive", "target_id", "auto_target", "last_fire",
                    "cooldowns", "acquire_t", "last_attacker", "kills", "veterancy")
    _FIELDS: Tuple[str, ...] = ()
    _TUPLE_FIELDS: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = {"kind": self.kind}
        for k in self._BASE_FIELDS + self._FIELDS:
            v = getattr(self, k)
            if isinstance(v, tuple):
                v = list(v)
            elif isinstance(v, list):
                v = [list(i) if isinstance(i, tuple) else (dict(i) if isinstance(i, dict) else i)
                     for i in v]
            d[k] = v
        return d

    def _load_fields(self, d: dict) -> None:
        for k in self._BASE_FIELDS + self._FIELDS:
            if k in d:
                setattr(self, k, d[k])
        for k in self._TUPLE_FIELDS:
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, _tup(v))
        self.cooldowns = [float(c) for c in self.cooldowns]


# ---------------------------------------------------------------------------
# Unit
# ---------------------------------------------------------------------------

class Unit(Entity):
    """A mobile unit (infantry, vehicle or aircraft)."""

    kind = "unit"

    def __init__(self, eid: int, owner: int, faction: str, role: str,
                 x: float, y: float, angle: float = math.pi / 2):
        super().__init__(eid, owner, faction, role, data.unit_def(faction, role), x, y)
        self.angle = angle
        self.turret_angle = angle
        self.z = data.HELI_ALTITUDE if self.defn.flying else 0.0
        self.order = "idle"
        self.path: List[Tuple[float, float]] = []
        self.moving = False
        self.anim = 0.0
        self.cargo = 0.0
        self.harvest_state = ""
        # movement bookkeeping
        self.goal: Optional[Tuple[float, float]] = None
        self.path_pending = False
        self.move_queue: List[Tuple[float, float]] = []
        self.guard_pos: Optional[Tuple[float, float]] = (self.x, self.y)
        self.stuck_t = 0.0
        self.repaths = 0
        self.last_pos = (self.x, self.y)
        self.chase_t = 0.0
        self.chase_pos: Optional[Tuple[float, float]] = None
        self.lost_t = 0.0
        # order targets
        self.build_id: Optional[int] = None
        self.heal_id: Optional[int] = None
        self.rig_id: Optional[int] = None
        self.refinery_id: Optional[int] = None
        self.dock_id: Optional[int] = None
        self.wait_t = 0.0
        self.idle_t = 0.0
        self.delivered = 0.0
        self.healing = False
        self.tries = 0              # approach attempts (bulldozer -> site)

    _FIELDS = ("order", "path", "moving", "anim", "cargo", "harvest_state", "goal",
               "path_pending", "move_queue", "guard_pos", "stuck_t", "repaths", "last_pos",
               "chase_t", "chase_pos", "lost_t", "build_id", "heal_id", "rig_id",
               "refinery_id", "dock_id", "wait_t", "idle_t", "delivered", "healing", "tries")
    _TUPLE_FIELDS = ("goal", "guard_pos", "last_pos", "chase_pos")

    @classmethod
    def from_dict(cls, d: dict) -> "Unit":
        u = cls(int(d["id"]), int(d["owner"]), d["faction"], d["role"], d["x"], d["y"])
        u._load_fields(d)
        u.path = [_tup(p) for p in u.path]
        u.move_queue = [_tup(p) for p in u.move_queue]
        return u

    # -- properties --------------------------------------------------------
    @property
    def is_air(self) -> bool:
        return self.defn.flying

    @property
    def radius(self) -> float:
        return self.defn.radius

    @property
    def selected_radius(self) -> float:
        return self.defn.radius + 4.0

    @property
    def is_infantry(self) -> bool:
        return self.defn.category == "infantry"

    def tile(self) -> Tuple[int, int]:
        return int(self.x // TILE), int(self.y // TILE)

    # -- order helpers -------------------------------------------------------
    def clear_orders(self, world) -> None:
        """Drop the current order (keeps cargo) and stop."""
        self.release_dock(world)
        self.order = "idle"
        self.target_id = None
        self.auto_target = False
        self.build_id = None
        self.heal_id = None
        self.healing = False
        self.harvest_state = ""
        self.move_queue = []
        self.stop_moving()
        self.guard_pos = (self.x, self.y)
        self.idle_t = 0.0

    def release_dock(self, world) -> None:
        if self.dock_id is not None:
            b = world.get(self.dock_id)
            if b is not None and getattr(b, "docked_id", None) == self.id:
                b.docked_id = None
            self.dock_id = None

    def become_idle(self) -> None:
        self.order = "idle"
        self.target_id = None
        self.auto_target = False
        self.guard_pos = (self.x, self.y)
        self.idle_t = 0.0

    # -- movement ------------------------------------------------------------
    def set_goal(self, world, x: float, y: float) -> None:
        """Start moving to world point (x, y) (path finding for ground units)."""
        x, y = world.clamp_point(x, y)
        self.goal = (x, y)
        self.path = []
        self.stuck_t = 0.0
        self.repaths = 0
        self.moving = True
        if self.is_air:
            self.path = [(x, y)]
            self.path_pending = False
        else:
            world.request_path(self)

    def stop_moving(self) -> None:
        self.path = []
        self.goal = None
        self.moving = False
        self.path_pending = False
        self.stuck_t = 0.0

    def _repath(self, world) -> None:
        self.repaths += 1
        self.stuck_t = 0.0
        world.request_path(self)

    def step_move(self, world, dt: float) -> bool:
        """Advance along the path. Returns True once the goal is reached."""
        if self.goal is None:
            self.moving = False
            return True
        if self.path_pending:
            return False
        path = self.path
        if not path:
            self.stop_moving()
            return True
        speed = self.defn.speed
        air = self.is_air
        if not air:
            speed *= world.speed_mult_at(self.x, self.y)
        budget = speed * dt
        moved_any = False
        expected = 0.0
        while budget > 1e-6 and path:
            wx, wy = path[0]
            dx = wx - self.x
            dy = wy - self.y
            dist = math.hypot(dx, dy)
            last = len(path) == 1
            eps = 1.0 if last else min(12.0, max(4.0, self.radius))
            if dist <= eps:
                path.pop(0)
                if last:
                    if dist > 0.0 and (air or world.passable_px(wx, wy)):
                        self.x, self.y = wx, wy
                    self.stop_moving()
                    return True
                continue
            desired = math.atan2(dy, dx)
            if self.is_infantry:
                self.angle = desired
                factor = 1.0
            else:
                self.angle = turn_toward(self.angle, desired, self.defn.turn_rate * dt)
                diff = abs(angdiff(self.angle, desired))
                if air:
                    factor = max(0.35, math.cos(diff)) if diff < math.pi / 2 else 0.35
                else:
                    factor = math.cos(diff) if diff < 1.25 else 0.0
            step = min(dist, budget * factor)
            if step <= 1e-6:
                break
            expected += step
            nx = self.x + dx / dist * step
            ny = self.y + dy / dist * step
            if air or world.passable_px(nx, ny):
                self.x, self.y = nx, ny
                moved_any = True
            elif world.passable_px(nx, self.y):
                self.x = nx
                moved_any = True
            elif world.passable_px(self.x, ny):
                self.y = ny
                moved_any = True
            budget -= step / max(factor, 1e-3)
            if step < dist:
                break
        # progress / stuck detection (ground units)
        if not air:
            lx, ly = self.last_pos
            real = math.hypot(self.x - lx, self.y - ly)
            if expected > 0.3 * speed * dt and real < 0.25 * expected:
                self.stuck_t += dt
            elif real >= 0.5 * expected:
                self.stuck_t = max(0.0, self.stuck_t - dt * 0.5)
            if not moved_any and expected > 0:
                self.stuck_t += dt * 0.5
            if self.stuck_t > 0.0 and self.goal is not None:
                gd = math.hypot(self.goal[0] - self.x, self.goal[1] - self.y)
                # crowded around the destination: good enough
                if gd < self.radius * 2.5 + 10 and self.stuck_t > 0.35:
                    self.stop_moving()
                    return True
                if self.stuck_t > STUCK_TIME:
                    if self.repaths >= MAX_REPATHS:
                        self.stop_moving()
                        return True
                    self._repath(world)
        return False

    # -- main update -----------------------------------------------------------
    def update(self, world, dt: float) -> None:
        """Run one simulation step for this unit."""
        if self.is_air and self.z < data.HELI_ALTITUDE:
            self.z = min(float(data.HELI_ALTITUDE), self.z + CLIMB_RATE * dt)
        self.acquire_t -= dt
        scan = False
        if self.acquire_t <= 0.0:
            self.acquire_t += ACQUIRE_INTERVAL
            scan = True
        order = self.order
        if order == "move":
            self._update_move(world, dt, scan)
        elif order == "attack":
            self._update_attack(world, dt)
        elif order == "harvest":
            self._update_harvest(world, dt)
        elif order == "build":
            self._update_build(world, dt)
        elif order == "heal":
            self._update_heal(world, dt)
        else:
            self._update_idle(world, dt, scan)
        if self.weapons:
            self.update_weapons(world, dt)
        if self.moving or self.is_air:
            self.anim += dt
        self.last_pos = (self.x, self.y)

    # -- idle / guard --------------------------------------------------------
    def _update_idle(self, world, dt: float, scan: bool) -> None:
        self.idle_t += dt
        if self.guard_pos is None:
            self.guard_pos = (self.x, self.y)
        d = self.defn
        if self.weapons:
            target = world.get(self.target_id) if self.target_id is not None else None
            if target is not None and (not target.alive or target.owner == self.owner
                                       or not self.can_attack(target)
                                       or not world.is_visible_to(target, self.owner)):
                target = None
            if target is None:
                self.target_id = None
            if scan:
                in_range = target is not None and gap(self, target) <= self.range_vs(target)
                if not in_range:
                    t2 = self.acquire(world)
                    if t2 is not None:
                        target = t2
                        self.target_id = t2.id
                        self.auto_target = True
            if target is not None:
                self._engage(world, target, dt, leash=True)
                return
            # nothing to shoot: walk back to the guard post if we chased away
            if self.chase_pos is not None:
                gx, gy = self.guard_pos
                if math.hypot(gx - self.x, gy - self.y) > 24.0:
                    if self.goal is None and not self.path_pending:
                        self.set_goal(world, gx, gy)
                else:
                    self.stop_moving()
                    self.chase_pos = None
        if d.can_heal and scan:
            t = world.find_heal_target(self)
            if t is not None:
                self.order = "heal"
                self.heal_id = t.id
                self.guard_pos = (self.x, self.y)
                return
        if d.can_harvest and self.idle_t > HARVESTER_IDLE_SEEK and scan:
            self.idle_t = 0.0
            world.harvester_seek_work(self)
            if self.order == "harvest":
                return
        if self.goal is not None or self.path_pending:
            if self.step_move(world, dt):
                self.chase_pos = None
                if not self.weapons:
                    self.guard_pos = (self.x, self.y)

    def _engage(self, world, target: Entity, dt: float, leash: bool) -> None:
        """Close in on ``target`` until in range (optionally on a leash)."""
        rng = self.range_vs(target)
        dist = gap(self, target)
        if dist <= rng:
            if self.goal is not None:
                self.stop_moving()
            if not self.has_turret:
                desired = math.atan2(target.y - self.y, target.x - self.x)
                rate = self.defn.turn_rate * (3.0 if self.is_infantry else 1.0)
                self.angle = turn_toward(self.angle, desired, rate * dt)
            self.chase_pos = None
            return
        if leash:
            gx, gy = self.guard_pos or (self.x, self.y)
            too_far = (math.hypot(target.x - gx, target.y - gy) > LEASH_PX + rng
                       or dist > rng + CHASE_MARGIN_PX)
            if too_far:
                self.target_id = None
                self.auto_target = False
                if math.hypot(gx - self.x, gy - self.y) > 24.0:
                    self.set_goal(world, gx, gy)
                return
        self._chase(world, target, rng, dt)

    def _chase(self, world, target: Entity, rng: float, dt: float) -> None:
        self.chase_t -= dt
        cp = self.chase_pos
        moved = cp is None or math.hypot(target.x - cp[0], target.y - cp[1]) > TILE
        if (self.goal is None or moved) and self.chase_t <= 0.0 and not self.path_pending:
            # far-away targets are re-pathed less often (long paths are expensive)
            far = math.hypot(target.x - self.x, target.y - self.y)
            self.chase_t = CHASE_REPATH + far / (8 * TILE)
            self.chase_pos = (target.x, target.y)
            if self.is_air:
                # hover at ~80% of the range on the line towards the target
                dx = self.x - target.x
                dy = self.y - target.y
                dd = math.hypot(dx, dy) or 1.0
                k = min(dd, rng * 0.8) / dd
                self.set_goal(world, target.x + dx * k, target.y + dy * k)
            else:
                self.set_goal(world, target.x, target.y)
        if self.goal is not None:
            self.step_move(world, dt)

    # -- move ------------------------------------------------------------------
    def _update_move(self, world, dt: float, scan: bool) -> None:
        if self.weapons and self.has_turret:
            # turreted units shoot at things in range while driving
            t = world.get(self.target_id) if self.target_id is not None else None
            if t is not None and (not world.is_visible_to(t, self.owner)
                                  or gap(self, t) > self.range_vs(t)):
                t = None
                self.target_id = None
            if scan and t is None:
                t = self.acquire(world)
                self.target_id = t.id if t is not None else None
                self.auto_target = t is not None
        else:
            self.target_id = None
        if self.goal is None and not self.path_pending:
            self._next_queued_or_idle(world)
            return
        if self.step_move(world, dt):
            self._next_queued_or_idle(world)

    def _next_queued_or_idle(self, world) -> None:
        if self.move_queue:
            x, y = self.move_queue.pop(0)
            self.set_goal(world, x, y)
            self.order = "move"
        else:
            self.stop_moving()
            self.become_idle()

    # -- attack ----------------------------------------------------------------
    def _update_attack(self, world, dt: float) -> None:
        target = world.get(self.target_id) if self.target_id is not None else None
        if target is None or not target.alive or not self.can_attack(target):
            self.stop_moving()
            self.become_idle()
            return
        if not world.is_visible_to(target, self.owner):
            self.lost_t += dt
            if self.lost_t > 2.0:
                # lost sight: go to where it was last seen
                lx, ly = self.chase_pos or (target.x, target.y)
                self.target_id = None
                self.order = "move"
                self.set_goal(world, lx, ly)
                return
        else:
            self.lost_t = 0.0
        self._engage(world, target, dt, leash=False)

    # -- bulldozer ---------------------------------------------------------------
    def _update_build(self, world, dt: float) -> None:
        site = world.get(self.build_id) if self.build_id is not None else None
        if site is None or site.kind != "building" or site.complete or site.owner != self.owner:
            self.build_id = None
            self.stop_moving()
            self.become_idle()
            return
        problem = world.construction_problem(self.owner)
        if problem:
            # the main building is gone: no construction is possible any more
            world.emit("cannot_build", pid=self.owner, reason=problem)
            self._give_up_build()
            return
        dist = point_rect_dist(self.x, self.y, *site.rect_px())
        if dist <= BUILD_REACH_PX:
            if self.goal is not None:
                self.stop_moving()
            self.tries = 0          # in reach: later approaches start afresh
            desired = math.atan2(site.y - self.y, site.x - self.x)
            self.angle = turn_toward(self.angle, desired, self.defn.turn_rate * dt)
            self.anim += dt
            world.advance_construction(site, dt)
            return
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                # cannot reach the site: give up (right-click it again to retry)
                world.emit("cannot_build", pid=self.owner,
                           reason="Construction site unreachable")
                self._give_up_build()
                return
            sx, sy = world.build_spot(site, self, self.tries)
            self.set_goal(world, sx, sy)
            self.tries += 1
            return
        self.step_move(world, dt)

    def _give_up_build(self) -> None:
        self.build_id = None
        self.tries = 0
        self.stop_moving()
        self.become_idle()

    # -- medic -------------------------------------------------------------------
    def _update_heal(self, world, dt: float) -> None:
        t = world.get(self.heal_id) if self.heal_id is not None else None
        self.healing = False
        if (t is None or not t.alive or t.kind != "unit" or not t.is_infantry
                or t.owner != self.owner or t.hp >= t.max_hp or t is self):
            self.heal_id = None
            self.stop_moving()
            self.become_idle()
            nxt = world.find_heal_target(self)
            if nxt is not None:
                self.order = "heal"
                self.heal_id = nxt.id
            return
        reach = self.defn.heal_range * TILE
        dist = math.hypot(t.x - self.x, t.y - self.y)
        if dist <= reach:
            if self.goal is not None:
                self.stop_moving()
            self.angle = math.atan2(t.y - self.y, t.x - self.x)
            t.hp = min(t.max_hp, t.hp + self.defn.heal_rate * dt)
            self.healing = True
            self.last_fire = world.time
            return
        self._chase(world, t, reach * 0.8, dt)

    # -- harvester ---------------------------------------------------------------
    def _update_harvest(self, world, dt: float) -> None:
        st = self.harvest_state
        cap = self.defn.cargo_capacity
        if st == "waiting" and self.refinery_id == -1:
            # no refinery exists: retry every second
            self.wait_t += dt
            if self.wait_t >= 1.0:
                self._go_refinery(world)
            return
        if st in ("to_rig", "loading") or (st == "waiting" and self.refinery_id is None):
            rig = world.get(self.rig_id) if self.rig_id is not None else None
            if rig is None or not world.rig_usable(rig, self.owner):
                self.release_dock(world)
                if self.cargo > 0:
                    self._go_refinery(world)
                else:
                    world.harvester_seek_work(self, exclude=self.rig_id)
                return
            if st == "loading":
                self._load(world, rig, dt, cap)
            else:
                self._approach_dock(world, rig, dt, "loading")
            return
        if st in ("to_refinery", "unloading") or st == "waiting":
            ref = world.get(self.refinery_id) if self.refinery_id is not None else None
            if ref is None or not ref.alive or not ref.complete or ref.owner != self.owner:
                self.release_dock(world)
                self.refinery_id = None
                self._go_refinery(world)
                return
            if st == "unloading":
                self._unload(world, ref, dt)
            else:
                self._approach_dock(world, ref, dt, "unloading")
            return
        # unknown state: start over
        world.harvester_seek_work(self)

    def _approach_dock(self, world, b, dt: float, next_state: str) -> None:
        dx, dy = b.dock
        dist = math.hypot(dx - self.x, dy - self.y)
        if self.dock_id == b.id:
            # we own the dock: drive onto it
            if dist <= DOCK_EPS:
                self.stop_moving()
                self.x, self.y = dx, dy
                self.harvest_state = next_state
                self.delivered = 0.0
                return
            if self.goal is None and not self.path_pending:
                if dist < TILE * 1.5:
                    self.goal = (dx, dy)
                    self.path = [(dx, dy)]
                    self.moving = True
                else:
                    self.set_goal(world, dx, dy)
            if self.step_move(world, dt) and dist > DOCK_EPS:
                # arrived somewhere else (blocked?) - snap if close, else retry
                if math.hypot(dx - self.x, dy - self.y) < TILE:
                    self.x, self.y = dx, dy
            return
        if dist <= DOCK_CLAIM_PX:
            if world.dock_free(b, self):
                b.docked_id = self.id
                self.dock_id = b.id
                self.harvest_state = "to_rig" if next_state == "loading" else "to_refinery"
                self.goal = (dx, dy)
                self.path = [(dx, dy)]
                self.moving = True
                self.path_pending = False
                return
            # occupied: wait nearby
            if self.goal is not None:
                self.stop_moving()
            self.harvest_state = "waiting"
            self.wait_t += dt
            if self.wait_t > 25.0:
                # waited too long, look for another place
                self.wait_t = 0.0
                if next_state == "loading":
                    world.harvester_seek_work(self, exclude=b.id)
                else:
                    self._go_refinery(world, exclude=b.id)
            return
        self.harvest_state = "to_rig" if next_state == "loading" else "to_refinery"
        if self.goal is None and not self.path_pending:
            self.set_goal(world, dx, dy)
        self.step_move(world, dt)

    def _load(self, world, rig, dt: float, cap: float) -> None:
        if self.dock_id != rig.id:
            self.harvest_state = "to_rig"
            return
        amt = min(data.HARVEST_LOAD_RATE * dt, rig.stored_oil, cap - self.cargo)
        if amt > 0:
            rig.stored_oil -= amt
            self.cargo += amt
        if self.cargo >= cap - 1e-6:
            self.cargo = float(cap)
            self.release_dock(world)
            self._go_refinery(world)
            return
        if rig.stored_oil <= 1e-6:
            if world.field_dry(rig):
                # rig is exhausted for good
                self.release_dock(world)
                if self.cargo > 0:
                    self._go_refinery(world)
                else:
                    world.harvester_seek_work(self, exclude=rig.id)
                return
            # rig is empty for now: switch to another rig that has oil waiting
            self.wait_t += dt
            if self.wait_t >= 1.0:
                self.wait_t = 0.0
                alt = world.rig_with_oil(self, cap - self.cargo, exclude=rig.id)
                if alt is not None:
                    self.harvest_rig(world, alt)

    def _go_refinery(self, world, exclude: Optional[int] = None) -> None:
        ref = world.nearest_refinery(self.owner, self.x, self.y, exclude)
        self.order = "harvest"
        self.wait_t = 0.0
        if ref is None:
            # no refinery: wait where we are and retry later
            self.refinery_id = -1
            self.harvest_state = "waiting"
            self.stop_moving()
            return
        self.refinery_id = ref.id
        self.harvest_state = "to_refinery"
        self.set_goal(world, *ref.dock)

    def _unload(self, world, ref, dt: float) -> None:
        if self.dock_id != ref.id:
            self.harvest_state = "to_refinery"
            return
        amt = min(data.HARVEST_UNLOAD_RATE * dt, self.cargo)
        if amt > 0:
            self.cargo -= amt
            self.delivered += world.deliver_oil(self.owner, amt)
        if self.cargo <= 1e-6:
            self.cargo = 0.0
            world.emit("oil_delivered", pid=self.owner, amount=round(self.delivered, 1))
            self.delivered = 0.0
            self.release_dock(world)
            self.refinery_id = None
            rig = world.get(self.rig_id) if self.rig_id is not None else None
            if rig is not None and world.rig_usable(rig, self.owner):
                self.harvest_state = "to_rig"
                self.wait_t = 0.0
                self.set_goal(world, *rig.dock)
            else:
                world.harvester_seek_work(self)

    def harvest_rig(self, world, rig) -> None:
        """Start (or redirect) the harvest cycle at ``rig``."""
        self.release_dock(world)
        self.target_id = None
        self.build_id = None
        self.heal_id = None
        self.move_queue = []
        self.order = "harvest"
        self.rig_id = rig.id
        self.wait_t = 0.0
        if self.cargo >= self.defn.cargo_capacity - 1e-6:
            self._go_refinery(world)
            return
        self.refinery_id = None
        self.harvest_state = "to_rig"
        self.set_goal(world, *rig.dock)

    def return_cargo(self, world, refinery) -> None:
        """Send this harvester to unload at ``refinery`` now."""
        self.release_dock(world)
        self.order = "harvest"
        self.refinery_id = refinery.id
        self.harvest_state = "to_refinery"
        self.wait_t = 0.0
        self.set_goal(world, *refinery.dock)

    def status_text(self) -> str:
        """Short human readable state for the HUD."""
        if self.defn.can_harvest:
            cap = self.defn.cargo_capacity
            txt = {"to_rig": "Driving to oil rig", "loading": "Loading oil",
                   "to_refinery": "Returning to refinery", "unloading": "Unloading oil",
                   "waiting": "Waiting"}.get(self.harvest_state, "Idle")
            return f"{txt} {int(self.cargo)}/{cap}"
        if self.order == "build":
            return "Constructing"
        if self.order == "heal":
            return "Healing" if self.healing else "Moving to patient"
        if self.order == "attack":
            return "Attacking"
        if self.order == "move":
            return "Moving"
        return "Idle"


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

class Building(Entity):
    """A structure occupying a rectangle of tiles."""

    kind = "building"

    def __init__(self, eid: int, owner: int, faction: str, role: str, tx: int, ty: int,
                 complete: bool = True):
        defn = data.building_def(faction, role)
        w, h = defn.footprint
        super().__init__(eid, owner, faction, role, defn,
                         (tx + w / 2.0) * TILE, (ty + h / 2.0) * TILE)
        self.tx = tx
        self.ty = ty
        self.w = w
        self.h = h
        self.complete = complete
        self.build_progress = 1.0 if complete else 0.0
        if not complete:
            self.hp = self.max_hp * 0.1
        self.queue: List[dict] = []
        self.rally: Optional[Tuple[float, float]] = None
        self.powered = True
        self.stored_oil = 0.0
        self.field_id: Optional[int] = None
        self.dock: Tuple[float, float] = (self.x, (ty + h) * TILE + TILE / 2.0)
        self.docked_id: Optional[int] = None
        self.free_unit_given = False

    _FIELDS = ("tx", "ty", "w", "h", "complete", "build_progress", "queue", "rally",
               "powered", "stored_oil", "field_id", "dock", "docked_id", "free_unit_given")
    _TUPLE_FIELDS = ("rally", "dock")

    @classmethod
    def from_dict(cls, d: dict) -> "Building":
        b = cls(int(d["id"]), int(d["owner"]), d["faction"], d["role"], int(d["tx"]),
                int(d["ty"]), bool(d["complete"]))
        b._load_fields(d)
        b.queue = [dict(q) for q in b.queue]
        return b

    @property
    def selected_radius(self) -> float:
        return max(self.w, self.h) * TILE * 0.6

    def rect_px(self) -> Tuple[float, float, float, float]:
        return (self.tx * TILE, self.ty * TILE, (self.tx + self.w) * TILE,
                (self.ty + self.h) * TILE)

    def tiles(self) -> List[Tuple[int, int]]:
        return [(x, y) for y in range(self.ty, self.ty + self.h)
                for x in range(self.tx, self.tx + self.w)]

    def contains_px(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.rect_px()
        return x0 <= x < x1 and y0 <= y < y1

    @property
    def producing(self) -> Optional[str]:
        """Role currently being produced, if any."""
        return self.queue[0]["role"] if self.queue else None

    def status_text(self) -> str:
        if not self.complete:
            return f"Under construction {int(self.build_progress * 100)}%"
        if self.role == "oil_rig":
            return f"Stored oil {int(self.stored_oil)}/{self.defn.storage}"
        if self.queue:
            q = self.queue[0]
            name = data.unit_def(self.faction, q["role"]).name
            return f"Producing {name} {int(q['progress'] * 100)}%"
        if self.defn.needs_power_to_fire and not self.powered:
            return "Offline - low power"
        return "Ready"

    def update(self, world, dt: float) -> None:
        """One simulation step: pumping, production and turret."""
        if not self.complete:
            return
        d = self.defn
        if d.pump_rate > 0:
            world.pump_rig(self, dt)
        if self.queue:
            world.advance_production(self, dt)
        if self.weapons:
            can_fire = self.powered or not d.needs_power_to_fire
            self.acquire_t -= dt
            if self.acquire_t <= 0.0:
                self.acquire_t += ACQUIRE_INTERVAL
                if can_fire:
                    t = world.get(self.target_id) if self.target_id is not None else None
                    if (t is None or not world.is_visible_to(t, self.owner)
                            or gap(self, t) > self.range_vs(t)):
                        t = self.acquire(world)
                    self.target_id = t.id if t is not None else None
                else:
                    self.target_id = None
            self.update_weapons(world, dt, can_fire)


# ---------------------------------------------------------------------------
# Projectile
# ---------------------------------------------------------------------------

class Projectile:
    """A flying bullet / shell / rocket / flak round.

    Projectiles home on their target while it is alive (so shots never miss
    a moving target - accuracy is not modelled) and otherwise fly to the last
    known target point.
    """

    _FIELDS = ("x", "y", "z", "angle", "kind", "owner", "alive", "weapon_id", "target_id",
               "tx", "ty", "tz", "speed", "damage", "shooter_id", "sx", "sy", "sz", "air",
               "travelled", "total")

    def __init__(self, x: float, y: float, z: float, weapon: data.WeaponDef, owner: int,
                 target: Optional[Entity], tx: float, ty: float, tz: float,
                 damage: float, shooter_id: Optional[int]):
        self.x = x
        self.y = y
        self.z = z
        self.sx, self.sy, self.sz = x, y, z
        self.kind = weapon.projectile
        self.weapon_id = weapon.id
        self.owner = owner
        self.alive = True
        self.target_id = target.id if target is not None else None
        self.air = bool(target is not None and target.is_air)
        self.tx, self.ty, self.tz = tx, ty, tz
        self.speed = weapon.projectile_speed
        self.damage = damage
        self.shooter_id = shooter_id
        self.angle = math.atan2(ty - y, tx - x)
        self.travelled = 0.0
        self.total = max(1.0, math.hypot(tx - x, ty - y))

    @property
    def weapon(self) -> data.WeaponDef:
        return data.WEAPONS[self.weapon_id]

    def update(self, world, dt: float) -> None:
        """Fly toward the (homing) target; impact when it is reached."""
        t = world.get(self.target_id) if self.target_id is not None else None
        if t is not None:
            self.tx, self.ty = t.x, t.y
            self.tz = t.z + (4.0 if t.kind == "unit" else 10.0)
        dx = self.tx - self.x
        dy = self.ty - self.y
        dist = math.hypot(dx, dy)
        step = self.speed * dt
        if dist <= step or dist < 1e-6:
            self.x, self.y, self.z = self.tx, self.ty, self.tz
            self.alive = False
            world.projectile_impact(self, t)
            return
        self.angle = math.atan2(dy, dx)
        self.x += dx / dist * step
        self.y += dy / dist * step
        self.travelled += step
        # height: interpolate to the target height, shells fly a ballistic arc
        frac = min(1.0, self.travelled / max(1.0, self.travelled + dist))
        base = self.sz + (self.tz - self.sz) * frac
        if self.kind == "shell":
            base += math.sin(frac * math.pi) * min(40.0, (self.travelled + dist) * 0.12)
        self.z = base
        if self.travelled > 4000:       # safety net
            self.alive = False

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self._FIELDS}

    @classmethod
    def from_dict(cls, d: dict) -> "Projectile":
        p = cls.__new__(cls)
        for k in cls._FIELDS:
            setattr(p, k, d[k])
        return p
