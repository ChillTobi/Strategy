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
from typing import Dict, List, Optional, Tuple

from . import data, gunship
from .settings import SIM_DT, TILE

TAU = 2.0 * math.pi

#: seconds between target-acquisition scans
ACQUIRE_INTERVAL = 0.4
#: an idle unit drops its auto target for one scoring this much better
#: (``World.target_score``, section 14)
TARGET_SWITCH_MARGIN = 1.5 * TILE
#: a turreted unit chasing a target keeps closing in to this share of its range
CHASE_STOP = 0.85
#: how far (px) an idle unit chases an auto-acquired target from its guard post
LEASH_PX = 6 * TILE
#: extra px an idle unit will chase beyond its weapon range
CHASE_MARGIN_PX = 3 * TILE
#: stances (``Unit.stance``): offense chases much further and sees further for
#: targets, defense hardly leaves its post
STANCES = ("normal", "offense", "defense")
OFFENSE_LEASH_PX = 16 * TILE
OFFENSE_CHASE_MARGIN_PX = 10 * TILE
DEFENSE_LEASH_PX = 1.0 * TILE
DEFENSE_CHASE_MARGIN_PX = 0.5 * TILE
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
#: s between two looks for a target of a secondary gun that has none (section 118)
SECONDARY_SCAN = 0.3
MAX_BUILD_TRIES = 4
#: turret rotation speed (rad/s) for buildings
BUILDING_TURRET_RATE = 4.5
#: turn rate (rad/s) of a building turret going back to its resting direction
BUILDING_REST_RATE = 1.5
#: veterancy thresholds (kills) and damage bonus per level
VETERANCY_KILLS = (3, 7, 12)
VETERANCY_BONUS = 0.12
#: idle seconds before a harvester looks for work on its own
HARVESTER_IDLE_SEEK = 1.5
#: altitude change rate (px/s) for aircraft
CLIMB_RATE = 60.0
#: descent rate (px/s): slower than the climb, so a landing is seen
DESCEND_RATE = 26.0
#: px from a repair station's / heliport's pad at which a unit claims it or
#: waits for its turn
PAD_CLAIM_PX = 3.0 * TILE
#: px from the unit to be lifted at which a heavy helicopter starts hooking
HOOK_RANGE_PX = 6.0
#: seconds an unloading helicopter waits for a free drop spot before giving up
UNLOAD_PATIENCE = 4.0
#: transport boat (section 52): path attempts to a berth before the order is given up
MAX_BERTH_TRIES = 4
#: px a vehicle may move beyond the distance of the transport's landing spot
#: (chosen next to it) and still be lifted; further: the transport lands again
LIFT_REACH_SLACK = 0.75 * TILE
#: s a repair waits with the owner out of oil before the unit gives up
REPAIR_NO_OIL_PATIENCE = 20.0
#: px beyond the last drop point a bomber keeps flying before it turns home
BOMB_OVERSHOOT_PX = 2.0 * TILE
#: a bomber commits to its line when it is at most this much further out than
#: the first drop point (the line is fixed from then on)
BOMB_COMMIT_PX = 3.0 * TILE
#: rad: a moving helicopter fires at targets within this angle of its heading
AIR_FIRE_CONE = 1.2
#: px from a heliport pad within which a helicopter claims the landing slot or
#: joins the queue (the waiting ones hover at ``LAND_HOVER_TILES``)
LAND_CLAIM_PX = max(PAD_CLAIM_PX, (data.LAND_HOVER_TILES + 1.0) * TILE)
#: px from the attack-move destination that counts as arrived
ATTACK_MOVE_ARRIVE_PX = 1.0 * TILE
#: px from the drop point at which a helicopter releases a scanner box
SCANNER_DROP_PX = 6.0
#: orders after which a helicopter that ran out of ammunition rearms on its own
AUTO_REARM_ORDERS = ("idle", "guard", "attack", "attack_move", "attack_ground", "patrol")
#: seconds a patrolling unit waits at each of its patrol points
PATROL_WAIT = 3.0
#: most points of one patrol route (the start point included)
PATROL_MAX_POINTS = 9
#: s a stealth unit (sniper) must stand still before the point it stands on
#: becomes the new reference of its free movement (``still_pos``)
STEALTH_SETTLE = 1.0
#: reason of the ``cannot_move`` event of fortified / deploying units
FORTIFIED_REASON = "Fortified - undeploy first"
#: reason of the ``cannot_move`` event of a ground move order to other land
#: (section 47: an Islands map - the units drive to the nearest shore)
NO_LAND_ROUTE_REASON = "No land route - use a transport helicopter"
#: a ground unit counts as standing in a fire this long after the last burn
#: pass found it there (the World burns every FIRE_EVERY ticks, < this)
FIRE_HOLD = 0.3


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


#: a bulldozer this close to the main building (tiles from its footprint) may change mode
MODE_CHANGE_REACH = 2.0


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


def _load_tank_routes(raw) -> Dict[str, List[Tuple[float, float]]]:
    """``Unit.tank_routes`` from save data (section 63); anything malformed: none."""
    out: Dict[str, List[Tuple[float, float]]] = {}
    if not isinstance(raw, dict):
        return out
    for k in ("rig", "ref"):
        v = raw.get(k)
        if isinstance(v, list) and v and all(
                isinstance(p, (list, tuple)) and len(p) == 2
                and all(isinstance(c, (int, float)) and not isinstance(c, bool)
                        and math.isfinite(c) for c in p) for p in v):
            out[k] = [(float(p[0]), float(p[1])) for p in v]
    return out


# ---------------------------------------------------------------------------
# Entity
# ---------------------------------------------------------------------------

class Entity:
    """Common base of units and buildings."""

    kind = "entity"
    #: plateaus (section 45): the world's per-tile combat levels
    #: (``World.levels``) and the map width, set by ``World._attach_terrain``
    #: on every entity of a map with levels; None = flat map (old behaviour,
    #: no elevation maths).  Derived, never saved.
    _lv = None
    _lvw = 0
    #: sandstorm weapon range factor box (``World._storm_box``; None: not hindered)
    _storm = None
    _dzw = None               # the world, for designated-only weapons (Longbow)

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
        self.stream_t: List[float] = [0.0] * len(self.weapons)   # s of the running flame stream
        #: some weapon has a minimum range (lobbed barrel); derived, not saved
        self._weapon_min = any(w.min_range > 0.0 for w in self.weapons)
        # stagger target scans so not every entity scans on the same tick
        self.acquire_t = (eid % 12) * SIM_DT
        self.last_attacker: Optional[int] = None
        self.mg_target: Optional[int] = None    # what the secondary gun shoots at
        self.smoked = 1.0           # sight factor inside enemy smoke (section 118)
        self.kills = 0
        self.veterancy = 0
        # upgrade effects (feature update 3): recomputed by World.apply_upgrades
        # from the owner's researched upgrades (not saved)
        self.upgrade_damage = 1.0
        self.upgrade_range = 1.0
        self.upgrade_shell_speed = 1.0     # shell flight speed (150mm Cannon, section 37)
        self.upgrade_armor = 1.0           # damage taken (Raiders' heavy armor: bulldozers)
        self.upgrade_ram = 1.0             # ram damage (bulldozer blade)
        self.upgrade_speed = 1.0           # move speed (Special Force Training, section 75)
        self.upgrade_front = 1.0           # damage taken from the front (Scrap Crawler dozer blade)
        self.upgrade_warhead: Dict[str, float] = {}   # damage by warhead (Uranium Ammunition)
        self.upgrade_vs: Dict[str, float] = {}        # damage vs armour classes (Hollow Point)

    # -- descriptive properties ------------------------------------------
    @property
    def armor(self) -> str:
        """Armor class used in ``data.DAMAGE_TABLE``."""
        return self.defn.armor

    @property
    def is_air(self) -> bool:
        return False

    @property
    def air_layer(self) -> bool:
        """Hit as an aircraft (only weapons with ``targets_air``)?  A
        helicopter landed in the field is a ground target (section 13)."""
        return False

    @property
    def has_min_range(self) -> bool:
        """Some weapon has a minimum range now (lobbed barrel; a fortified
        artillery's dead zone)."""
        return self._weapon_min

    @property
    def sight_tiles(self) -> float:
        """Field of view (tiles): the unit's own sight, but never less than its
        longest weapon reach plus ``data.SIGHT_RANGE_MARGIN`` (5%) - a fortified
        artillery or a tower with more range sees correspondingly further.
        On a plateau (section 45) x ``data.ELEV_SIGHT_MULT`` of its level."""
        mr = self.max_range()
        if self._storm is not None and self._storm[0] != 1.0:
            mr /= self._storm[0]        # the storm halves sight on its own (weather.sight_tiles_of)
        s = max(self.defn.sight, mr / TILE * data.SIGHT_RANGE_MARGIN)
        op = getattr(self.defn, "outpost", None)
        if op is not None and self.outpost_ready:       # fortified Recon Outpost (section 91)
            s = max(s, self.outpost_range / TILE * op.sight_mult)
        if self._lv is not None:
            lv = self.terrain_level
            if lv > 0:
                s *= data.ELEV_SIGHT_MULT[min(lv, data.MAX_TERRAIN_LEVEL)]
        return s * self.smoked

    # -- plateaus / high ground (section 45) ------------------------------
    @property
    def terrain_level(self) -> int:
        """Combat level of the ground this entity stands on (0..2; a ramp
        counts as its lower level), -1 in the air layer; 0 on flat maps.
        Units: their tile (a garrison passenger: the building's centre, where
        ``World._garrison_tick`` keeps it); buildings: the footprint centre."""
        lv = self._lv
        if lv is None:
            return 0
        if self.air_layer:
            return -1
        w = self._lvw
        tx, ty = int(self.x // TILE), int(self.y // TILE)
        if 0 <= tx < w and ty >= 0:
            i = ty * w + tx
            if i < len(lv):
                return lv[i]
        return 0

    def point_level(self, x: float, y: float) -> int:
        """Combat level of the ground point (x, y) px (0 on flat maps / off
        the map) - the same as ``World.level_px``."""
        lv = self._lv
        if lv is None:
            return 0
        w = self._lvw
        tx, ty = int(x // TILE), int(y // TILE)
        if 0 <= tx < w and ty >= 0:
            i = ty * w + tx
            if i < len(lv):
                return lv[i]
        return 0

    def elev_mult(self, target: "Entity") -> float:
        """High-ground range factor against ``target`` (1.0 unless this
        entity stands above a ground target; nothing to / from the air)."""
        if self._lv is None:
            return 1.0
        return data.elev_range_mult(self.terrain_level, target.terrain_level)

    def elev_mult_level(self, level: int) -> float:
        """High-ground range factor against a ground point of ``level``."""
        if self._lv is None:
            return 1.0
        return data.elev_range_mult(self.terrain_level, level)

    def elev_top_mult(self) -> float:
        """The widest high-ground range factor (against level 0): search
        radii and range rings."""
        if self._lv is None:
            return 1.0
        return data.elev_range_mult(self.terrain_level, 0)

    @property
    def sight_px(self) -> float:
        return self.sight_tiles * TILE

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
        """Weapon damage factor: faction weapon quality, veterancy and upgrades."""
        return (getattr(self.defn, "damage_mult", 1.0) * (1.0 + VETERANCY_BONUS * self.veterancy)
                * self.upgrade_damage)

    def damage_for(self, w: data.WeaponDef) -> float:
        """Damage factor of one shot of weapon ``w``: :attr:`damage_mult` x the warhead
        upgrades (Uranium Ammunition: +10 % mg / autocannon / cannon)."""
        d = self.damage_mult
        if self.upgrade_warhead:
            d *= self.upgrade_warhead.get(w.warhead, 1.0)
        if w.secondary and self.upgrade_damage > 0.0:
            d /= self.upgrade_damage        # (the 150mm Cannon upgrade is the main gun's)
        return d

    @property
    def range_mult(self) -> float:
        """Weapon range factor (upgrades; units: also fortified mode; x
        ``STORM_RANGE_MULT`` in a sandstorm)."""
        if self._storm is not None:
            return self.upgrade_range * self._storm[0]
        return self.upgrade_range

    def weapon_range(self, w: data.WeaponDef) -> float:
        """Effective range (px) of weapon ``w`` of this entity."""
        return w.range_px * self.range_mult

    def hp_ratio(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0

    @property
    def ammo_max(self) -> int:
        """Magazine size (0: unlimited ammunition; buildings always)."""
        return 0

    # -- weapons -----------------------------------------------------------
    @staticmethod
    def _wet(target: "Entity") -> bool:
        """Is ``target`` a ship or a building standing in the water (torpedo targets)?"""
        if target.kind == "unit":
            return bool(target.defn.naval)
        return bool(getattr(target, "in_water", False))

    def _dz_ok(self, w: data.WeaponDef, target: "Entity") -> bool:
        """A designated-only weapon needs a target an own sniper designates."""
        if not w.designated_only:
            return True
        world = self._dzw
        return world is not None and world.is_designated(target.id, self.owner)

    def _stowed(self, w: data.WeaponDef) -> bool:
        """A weapon that cannot be used now: the last missile is gone, or the deck rocket
        of a submarine under water / without its upgrade (section 100)."""
        if w.own_stock:             # section 89: the last missile is gone
            return getattr(self, "missiles", 0) <= 0
        return w.surface_only and (getattr(self, "sub_state", "surf") != "surf"
                                   or not getattr(self, "deck_rocket", False))

    def weapon_hits(self, w: data.WeaponDef, target: "Entity") -> bool:
        """Can weapon ``w`` hit ``target`` (air/ground layer)?"""
        if w.naval_only and not self._wet(target):
            return False
        if (w.surface_only or w.own_stock) and self._stowed(w):
            return False
        if w.designated_only and not self._dz_ok(w, target):
            return False
        if w.spares_infantry and getattr(target, "is_infantry", False):
            return False            # section 102: the IFV keeps its rocket for bigger things
        return w.targets_air if target.air_layer else w.targets_ground

    def can_attack(self, target: "Entity") -> bool:
        """True if any weapon of this entity can hit ``target``."""
        if target.kind == "building" and target.plan:
            return False                    # (a blueprint, section 130)
        air = target.air_layer
        for w in self.weapons:
            if w.naval_only and not self._wet(target):
                continue
            if (w.surface_only or w.own_stock) and self._stowed(w):
                continue
            if (w.targets_air if air else w.targets_ground) and self._dz_ok(w, target):
                return True
        return False

    def range_vs(self, target: "Entity") -> float:
        """Longest range (px) of the weapons that can hit ``target``; 0 if none."""
        best = 0.0
        air = target.air_layer
        for w in self.weapons:
            if w.naval_only and not self._wet(target):
                continue
            if (w.surface_only or w.own_stock) and self._stowed(w):
                continue
            if ((w.targets_air if air else w.targets_ground) and w.range_px > best
                    and self._dz_ok(w, target)):
                best = w.range_px
        if self._lv is not None:
            return best * self.range_mult * self.elev_mult(target)
        return best * self.range_mult

    def max_range(self) -> float:
        return max((w.range_px for w in self.weapons), default=0.0) * self.range_mult

    def ground_range(self) -> float:
        """Longest range (px) of the weapons that hit the ground (0: none)."""
        return max((w.range_px for w in self.weapons
                    if w.targets_ground and not w.designated_only),
                   default=0.0) * self.range_mult

    def can_hurt_bridges(self) -> bool:
        """Has a ground weapon that damages a bridge deck (section 32; machine
        guns, flamers and sniper rifles do not)?"""
        return any(w.targets_ground and not w.designated_only
                   and data.bridge_damage_multiplier(w.warhead) > 0.0
                   for w in self.weapons)

    def weapon_min_range(self, w: data.WeaponDef, air: bool = False) -> float:
        """Minimum range (px) of weapon ``w`` against the air / ground layer."""
        return w.min_range_px

    def min_range_vs(self, target: "Entity") -> float:
        """Minimum range (px) against ``target``: closer than this none of
        the weapons that can hit it may fire (0: no minimum)."""
        if not self.has_min_range:
            return 0.0
        air = target.air_layer
        best = None
        for w in self.weapons:
            if w.targets_air if air else w.targets_ground:
                m = self.weapon_min_range(w, air)
                if best is None or m < best:
                    best = m
        return best or 0.0

    def ground_min_range(self) -> float:
        """Minimum range (px) of the ground weapons (0: none)."""
        if not self.has_min_range:
            return 0.0
        return min((self.weapon_min_range(w) for w in self.weapons
                    if w.targets_ground and not w.designated_only),
                   default=0.0)

    def weapon_reach(self, world, w: data.WeaponDef, target: "Entity") -> float:
        """Range (px) of weapon ``w`` against ``target`` (high ground included,
        section 45)."""
        if self._lv is not None:
            return self.weapon_range(w) * self.elev_mult(target)
        return self.weapon_range(w)

    def reach_vs(self, world, target: "Entity") -> float:
        """Longest range (px) against ``target`` (``range_vs`` plus, for a
        fortified cannon truck, the artillery reach into its owner's marks)."""
        return self.range_vs(target)

    def _aim_angle(self) -> float:
        return self.turret_angle if self.has_turret else self.angle

    def point_target(self, world):
        """Ground point this entity fires at instead of a target entity:
        ``(x, y, mark)`` (``mark``: the sniper mark dict of an artillery
        bombardment, else None) or None.  Units: orders ``attack_ground`` /
        ``bombard`` (section 13)."""
        return None

    def update_weapons(self, world, dt: float, can_fire: bool = True) -> None:
        """Cool down weapons, aim at ``target_id`` (or the ground point of
        :meth:`point_target`) and fire when ready."""
        cds = self.cooldowns
        for i in range(len(cds)):
            if cds[i] > 0.0:
                cds[i] = max(0.0, cds[i] - dt)
            elif can_fire and self.weapons[i].secondary:
                self._fire_secondary(world, i)
        target = world.get(self.target_id) if self.target_id is not None else None
        if (target is not None and target.kind == "unit" and target.hidden
                and world.hostile(target.owner, self.owner)):
            # a camouflaged sniper cannot be aimed at (it is not seen)
            target = None
            if self.auto_target:
                self.target_id = None
        point = self.point_target(world) if target is None else None
        turret = self.has_turret
        if target is None and point is None:
            if any(self.stream_t):
                self.stream_t = [0.0] * len(self.stream_t)      # a lost target ends the stream
            if turret and self.kind == "unit":
                self.turret_angle = turn_toward(self.turret_angle, self.angle, 4.0 * dt)
            elif turret and self.rest_angle is not None:
                # the Main Dock's cannon swings back to face outside (section 96)
                self.turret_angle = turn_toward(self.turret_angle, self.rest_angle,
                                                BUILDING_REST_RATE * dt)
            return
        if target is not None:
            tx, ty = target.x, target.y
            dist = gap(self, target)
        else:
            tx, ty = point[0], point[1]
            dist = math.hypot(tx - self.x, ty - self.y)
        desired = math.atan2(ty - self.y, tx - self.x)
        if turret:
            rate = BUILDING_TURRET_RATE if self.kind == "building" else max(
                4.0, self.defn.turn_rate * 1.6)
            self.turret_angle = turn_toward(self.turret_angle, desired, rate * dt)
            aligned = abs(angdiff(self.turret_angle, desired)) < 0.2
        elif self.kind == "building":
            # a building gun without a turret model (the old military base's
            # mounted gun, section 46) fires all around
            self.turret_angle = desired
            aligned = True
        else:
            # a flying helicopter's chin gun swivels: it also fires at targets
            # off its flight path (still only in the forward half)
            cone = AIR_FIRE_CONE if self.is_air and self.moving else 0.25
            aligned = abs(angdiff(self.angle, desired)) < cone
        if self.kind == "unit" and self.defn.submarine and self.sub_state not in ("sub", "surf"):
            can_fire = False            # coming up / diving: no torpedo (section 51)
        if not can_fire or not (aligned or any(w.boost > 0.0 for w in self.weapons)):
            return
        magazine = self.ammo_max
        # high ground (section 45): the reach into a ground point of a lower level
        pmult = (self.elev_mult_level(self.point_level(tx, ty))
                 if point is not None and self._lv is not None else 1.0)
        for i, w in enumerate(self.weapons):
            if cds[i] > 0.0:
                continue
            if w.secondary:
                continue        # (it has its own target: _fire_secondary)
            if not aligned and w.boost <= 0.0:
                continue        # (a vertically launched rocket needs no aim)
            if (w.surface_only or w.own_stock) and self._stowed(w):
                continue
            if target is not None:
                if (not self.weapon_hits(w, target)
                        or dist > self.weapon_reach(world, w, target)
                        or dist < self.weapon_min_range(w, target.air_layer)):
                    continue
            elif (not w.targets_ground or w.designated_only or dist < self.weapon_min_range(w)
                  or dist > (self.mark_range(w) if point[2] is not None
                             else self.weapon_range(w)) * pmult):
                continue
            if magazine > 0 and self.ammo <= 0 and not w.own_stock:
                continue        # out of ammunition: rearm on a heliport
            if world.line_blocked(self, w, tx, ty, target, marked=(target is None and point[2] is not None)):
                # a wall is in the way: direct fire is held; a unit that picked
                # the target itself looks for another one
                if target is not None and self.auto_target:
                    self.target_id = None
                continue
            if target is not None:
                world.fire(self, w, target)
            else:
                world.fire_at_point(self, w, tx, ty, point[2])
            cds[i] = w.cooldown
            if w.stream > 0.0:
                st = self.stream_t
                if len(st) != len(cds):
                    st = self.stream_t = [0.0] * len(cds)
                if st[i] <= 0.0:
                    st[i] = w.stream
                st[i] -= w.cooldown
                if st[i] <= 0.0:                # the stream is over: rest, then a new one
                    st[i] = 0.0
                    cds[i] = w.stream_rest
            self.last_fire = world.time
            if w.own_stock:
                self.missiles -= 1
            elif magazine > 0:
                self.ammo -= 1      # a burst counts as one shot
                if self.ammo <= 0:
                    self.ammo = 0
                    world.emit("ammo_empty", pid=self.owner, id=self.id, x=self.x, y=self.y)

    @staticmethod
    def _secondary_target(e: "Entity") -> bool:
        return e.kind == "unit" and not e.air_layer and (e.is_infantry or e.armor == "light")

    def _fire_secondary(self, world, i: int) -> None:
        """A ready secondary gun (section 118): at the main target if that is infantry or a
        light vehicle, else at the best one within its own range, whatever the main gun does."""
        w = self.weapons[i]
        reach = w.range_px * (self._storm[0] if self._storm is not None else 1.0)

        def ok(e):
            return (e is not None and e.alive and self._secondary_target(e)
                    and e.carried_by is None and self.weapon_hits(w, e) and gap(self, e) <= reach
                    and not (e.hidden and world.hostile(e.owner, self.owner))
                    and world.is_visible_to(e, self.owner)
                    and not world.line_blocked(self, w, e.x, e.y, e))

        t = world.get(self.target_id) if self.target_id is not None else None
        if not ok(t):
            t = world.get(self.mg_target) if self.mg_target is not None else None
            if not ok(t) or not world.hostile(t.owner, self.owner):
                t = world.find_target(self, reach, only=ok)
        self.mg_target = t.id if t is not None else None
        if t is None:
            self.cooldowns[i] = SECONDARY_SCAN
            return
        world.fire(self, w, t)
        self.cooldowns[i] = w.cooldown
        self.last_fire = world.time

    def mark_range(self, w: data.WeaponDef) -> float:
        """Bombardment reach (px) of weapon ``w`` into a sniper mark (units)."""
        return 0.0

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
        strip = getattr(self, "gs_strip", None)
        if strip is not None:                   # (four numbers, section 97)
            self.gs_strip = tuple(float(c) for c in strip)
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
        self.tanker = False         # bulldozer in tanker mode (section 23)
        self.harvest_state = ""
        # movement bookkeeping
        self.goal: Optional[Tuple[float, float]] = None
        self.path_pending = False
        self.move_queue: List[Tuple[float, float]] = []
        #: patrol route (the unit's start point first), index of the point it heads
        #: for / waits at, and the seconds left of the wait there
        self.patrol_pts: List[Tuple[float, float]] = []
        self.patrol_i = 0
        self.patrol_wait = 0.0
        self.guard_pos: Optional[Tuple[float, float]] = (self.x, self.y)
        self.stuck_t = 0.0
        self.repaths = 0
        self.last_pos = (self.x, self.y)
        self.chase_t = 0.0
        self.chase_pos: Optional[Tuple[float, float]] = None
        self.lost_t = 0.0
        self.garrison_t = 0.0       # s until the soldiers riding inside look for targets again
        # order targets
        self.build_id: Optional[int] = None
        self.heal_id: Optional[int] = None
        self.rig_id: Optional[int] = None
        self.refinery_id: Optional[int] = None
        self.dock_id: Optional[int] = None
        # oil tanker ship (section 45): hauling state, rig / refinery and mode
        self.tank_state = ""
        self.tank_rig: Optional[int] = None
        #: "transport" = Tanker mode (1000 oil) | "mixed" = Constructor mode (crane, no
        #: oil; section 69 - the internal values are kept for old saves and the AI)
        self.tank_mode = "transport"
        #: Corvette module (section 69): "mining" (sea mines) | "aux" (a tank on deck)
        self.ship_module = "mining"
        #: the Longbow / Bastion a Corvette in Auxiliary mode carries (hidden, not in
        #: ``world.entities``; saved inside the ship)
        self.deck: Optional["Unit"] = None
        #: a Constructor support ship's repair of ships this tick (view only, not saved)
        self.crane_fix_ids: Tuple[int, ...] = ()
        self.crane_fix_t = -100.0
        #: AI tankers only (section 63): water routes of the haul legs set by
        #: ``World.cmd_tank_route`` - ``{"rig": [...], "ref": [...]}`` waypoints (px),
        #: the last one the berth; empty (every player tanker): the plain
        #: ``World._ship_path`` and ``ship_berth``.  Saved only when set.
        self.tank_routes: Dict[str, List[Tuple[float, float]]] = {}
        self.wait_t = 0.0
        self.idle_t = 0.0
        self.delivered = 0.0
        self.healing = False
        self.tries = 0              # approach attempts (bulldozer -> site)
        # -- abilities (content update, see ARCHITECTURE.md section 9) ----------
        d = self.defn
        # heavy helicopter: "bomber" | "transport" ("" for every other unit)
        self.heli_mode = "bomber" if d.can_bomb else ""
        self.td = False                 # Hawk tank destroyer mode (section 33)
        self.bombs = d.bomb_load.count if d.bomb_load is not None else self.bombs_max
        self.missiles = d.missiles      # shots of an ``own_stock`` weapon (section 89)
        self.chute_t = 0.0              # s a paratrooper still floats down (section 89)
        self.reload = 0.0           # bomb reload progress on a heliport pad, 0..1
        self.rearm_id: Optional[int] = None
        self.rearm_state = ""       # "to_pad" | "waiting" | "reloading" | "no_pad" | ""
        self.bomb_target: Optional[Tuple[float, float]] = None   # centre of the bomb line
        self.bomb_target_id: Optional[int] = None
        self.bomb_dir = 0.0         # flight direction of the committed bomb run
        self.bomb_phase = ""        # "approach" | "run" | ""
        self.bomb_n = 0             # bombs in the committed line
        self.bomb_i = 0             # bombs of that line dropped so far
        self.bomb_origin: Optional[Tuple[float, float]] = None   # where the run was ordered
        self.carried: Optional["Unit"] = None   # vehicle hanging under this helicopter
        self.carried_by: Optional[int] = None   # helicopter carrying this unit
        self.carry_target_id: Optional[int] = None   # vehicle to pick up
        self.unload_pos: Optional[Tuple[float, float]] = None
        self.carry_state = ""       # "to_unit" | "hooking" | "to_drop" | "lowering" | ""
        self.salvo_cooldown = 0.0   # s until the salvo is ready again
        self.salvo_target: Optional[Tuple[float, float]] = None
        self.salvo_left = 0         # rockets of the running salvo still to fire
        self.salvo_t = 0.0          # s until the next rocket of the salvo
        self.repair_id: Optional[int] = None
        self.repair_state = ""      # "to_station"|"waiting"|"repairing"|"no_oil"|"parked"|""
        self.repair_return: Optional[Tuple[float, float]] = None
        # -- feature update 3 (ARCHITECTURE.md section 10) ---------------------
        # part 1: economy
        self.repair_park = False    # repair order also parks a full-hp unit on the pad
        self.build_queue: List[int] = []   # bulldozer: sites to build after build_id
        self.fix_id: Optional[int] = None  # building (bulldozer) / vehicle (engineer) to repair
        self.fix_state = ""         # "to_site" | "repairing" | ""
        self.upgrade_heal = 1.0     # medic heal factor from upgrades (not saved)
        # part 2: air and commands
        self.ammo = d.ammo          # shots left (ammo_max 0: unlimited, unused)
        self.attack_pos: Optional[Tuple[float, float]] = None   # attack-move destination
        self.rearm_return: Optional[Tuple[float, float]] = None  # back here after rearming
        self.scanners = 0           # recon scanner boxes carried (upgrade "recon_drop")
        self.scanner_target: Optional[Tuple[float, float]] = None
        # part 3: infantry and armour
        self.fortify_state = ""     # "" | "deploying" | "fortified" | "undeploying"
        self.fortify_t = 0.0        # s left of the current deploy / undeploy
        self.trophy_cd = 0.0        # s until the trophy system can fire again
        # airfield / gunship (section 71): own state machine (``gunship.py``)
        gs = d.gunship
        self.gs_state = gunship.AIR if gs is not None else ""   # spawned directly: in the air
        self.gs_home: Optional[int] = None      # airfield id
        self.gs_slot = -1                       # parking slot held (-1: none)
        self.gs_t = 0.0                         # s in the current ground state
        self.gs_fuel = gs.fuel if gs is not None else 0.0     # s of flight left
        self.gs_orbit: Optional[Tuple[float, float]] = None   # centre it circles
        self.gs_follow: Optional[int] = None    # target whose position it circles
        self.gs_back: Optional[Tuple[float, float]] = None    # fly out here after refuelling
        self.gs_strip: Optional[Tuple[float, float, float, float]] = None   # section 97: in the open
        self.gs_homebound = False               # home as soon as it is up (RETURN HOME)
        self.gs_go = False                      # parked: take off as soon as the runway is free
        self.gs_wait = ""                       # "runway" | "storm" | "oil": why it waits
        self.gs_paid = False                    # the refuel is paid
        self.gs_guns = []                       # a Gunship's target id per gun (section 108)
        self.flares_max = 0                     # charges it may carry (upgrade, section 100)
        self.gs_flares = 0
        self.deck_rocket = False                # a submarine's launcher is fitted (section 100)
        self.gs_flare_t = 0.0                   # s until the next flare charge
        self.gs_auto = False                    # AUTO ATTACK: it also shoots on its way out
        # attack run of a Fire Bomber (section 89; see ``gunship.cmd_run``)
        self.gs_run = ""                        # "guns" | "barrels" | "" (none)
        self.gs_run_pos: Optional[Tuple[float, float]] = None    # centre of the line
        self.gs_run_dir = 0.0                   # flight direction along it
        self.gs_run_phase = ""                  # "approach" | "line" | "attack"
        self.gs_run_i = 0                       # shots / barrels of this run so far
        self.gs_engaged = False                 # it has reached the battle zone (shoots on its own)
        self.dock_spot = -1                     # helicopter on an airfield: its parking spot
        if gs is not None:
            self.z = float(data.HELI_ALTITUDE)
        self.hidden = False         # stealth: currently hidden from enemies
        # naval update 2 (section 51): the U-Boat's dive state, the Corvette's mine reload
        self.sub_state = "sub" if self.defn.submarine else ""   # "sub"|"surfacing"|"surf"|"diving"
        self.sub_t = 0.0            # s left of the current surfacing / dive
        self.sub_idle = 0.0         # s on the surface without a target
        self.smoke_cd = 0.0         # s until the smoke launchers are loaded (section 118)
        self.mine_cd = 0.0          # s until the Corvette can lay the next mine
        self.mines = self.mine_cap   # mines on board
        self.mine_rl = 0.0          # s of the current mine reload at the Main Dock
        #: the Scavenger (section 132): the wreck it works on and where the last one lay
        self.wreck_id: Optional[int] = None
        self.salvage_pos: Optional[Tuple[float, float]] = None
        if self.defn.submarine:
            self.hidden = True
        self.reveal_t = 0.0         # s the unit stays revealed
        self.still_pos: Optional[Tuple[float, float]] = None   # where it last stood still
        self.last_shot_t = -999.0   # world time of the last shot (stealth shot gap)
        self.still_t = 0.0          # s it has been standing still (stealth)
        self.sabotage_id: Optional[int] = None
        self.sabotage_t = 0.0       # s the charge has been planted so far
        # -- Sand Mutant (ARCHITECTURE.md section 21) -------------------------------
        self.dig_state = ""         # "" | "digging" | "dug" | "undigging"
        self.dig_t = 0.0            # s left in the current dig transition
        self.knife_cd = 0.0         # s until the knife rush is ready again
        self.knife_left = 0         # kills left in the running rush
        self.knife_id: Optional[int] = None   # the victim it is running at
        self.knife_repath = 0.0
        self.remote_id: Optional[int] = None  # vehicle carrying its remote charge
        self.remote_target: Optional[int] = None  # vehicle it is walking to
        self.remote_t = 0.0         # s the remote charge has been planted so far
        self.garrison_site: Optional[int] = None   # neutral ruin it walks to (section 22)
        self.stance: str = "normal"                # "normal" | "offense" | "defense" (stances)
        self.mode_bid: Optional[int] = None        # main building a bulldozer walks to to change its mode
        self.mode_want: bool = False               # ... True: become a tanker, False: back to builder
        self.life_t = d.lifetime    # s until a unit with a lifetime expires (0: never)
        # faction update: world.time when the burn pass last found it in a fire
        self.fire_t = -1e9
        # -- artillery rework (ARCHITECTURE.md section 13) -------------------------
        self.fire_pos: Optional[Tuple[float, float]] = None   # attack_ground point
        self.mark_id: Optional[int] = None    # bombard: the sniper mark shelled
        self.ram_t = 0.0            # s until the next blade impact event (bulldozer)
        #: transport: infantry on board (NOT in world.entities, saved inside us)
        self.passengers: List["Unit"] = []
        self.load_ids: List[int] = []         # transport: units to take on board
        self.land_pos: Optional[Tuple[float, float]] = None   # field landing spot
        #: transport boat (section 52): the land point next to its berth where the
        #: units gather to board / are put ashore
        self.shore_pos: Optional[Tuple[float, float]] = None
        self.cargo_t = 0.0          # transport: s landed for the current load / unload
        self.board_id: Optional[int] = None   # infantry: the transport it boards
        self.attack_force = False   # the attack / ram order is a force attack (own target)
        #: oil actually paid for this unit (sell refund basis); None = its list
        #: price (older saves, units spawned by tests / scripts); 0 = a free
        #: unit (start units, a refinery's harvester)
        self.paid: Optional[float] = None
        #: transport pickup: how far the vehicle may be from the landed
        #: transport and still be lifted (0 = the default reach)
        self.lift_reach = 0.0
        # -- balance tweaks (ARCHITECTURE.md section 14) ---------------------------
        #: STOP FIRING toggle (units with ``UnitDef.can_hold_fire``): no shots at all
        self.hold_fire = False
        #: FIRE ON SIGHT toggle (the sniper): False = never fires on its own (no auto
        #: targets, no retaliation); ordered attacks still fire
        self.fire_on_sight = True
        #: AUTO DESIGNATE toggle (sniper, fortified Recon Outpost): an idle designator picks
        #: a visible enemy in reach by itself; ``designate_auto`` marks such a designation
        #: (it is dropped, not followed, when the target leaves the reach)
        self.auto_designate = False
        self.designate_auto = False
        #: an idle unit moved away from its guard post to fight: it walks back
        #: once nothing is left to shoot
        self.left_post = False
        #: called to help a friend under attack: the post to return to afterwards
        #: and the time until which the unit stays out at the fight (see
        #: ``World._call_for_help``)
        self.help_home: Optional[Tuple[float, float]] = None
        self.help_until = 0.0
        #: harvester scooping a shallow oil field directly (no rig): the field
        #: and the spot on it
        self.field_id: Optional[int] = None
        self.scoop_pos: Optional[Tuple[float, float]] = None
        #: the field was chosen automatically (no rig available): such a
        #: harvester switches to an own rig as soon as one can be worked
        self.field_auto = False
        #: sniper laser designation (order "designate"): the enemy unit it
        #: designates for a homing cruise missile and its last known position
        self.designate_id: Optional[int] = None
        self.designate_pos: Optional[Tuple[float, float]] = None
        # -- Patrol Jeep / MedVehicle (ARCHITECTURE.md section 15) -------------------
        #: a Patrol Jeep with exactly 2 medics on board and the owner's Advanced
        #: Medic Training: shown as "MedVehicle", heals up to 5 own infantry
        self.med_active = False
        #: a Patrol Jeep with 2 snipers on board and the owner's Recon Drop (section 34):
        #: a Recon Outpost (detects hidden units, 2 extra seats, can fortify)
        self.outpost_active = False
        #: a Patrol Jeep with a Mortar Team on board and a Repair Depot (section 75)
        self.mortar_active = False
        self.upgrade_mortar = 1.0       # range bonus of the Mortar Team role (Special Force Training)
        self.shell = "blast"            # Advanced Artillery Shells: "blast" | "long" (section 35)
        #: MedVehicle: ids of the infantry it heals right now (GFX heal effect)
        self.med_targets: List[int] = []
        self.med_t = 0.0            # s until the next target choice
        self.med_pulse_t = 0.0      # s until the next "med_heal" event
        # -- sandstorm (ARCHITECTURE.md section 27) --------------------------------
        #: an aircraft the storm holds on the ground (until it ends): it does
        #: not take off, move or shoot; off a pad it is a ground target
        self.storm_grounded = False
        #: LAND on open ground (section 36): True once it reached ``land_pos`` and sinks / sits there
        self.field_landed = False
        #: forced landing in progress: the spot it comes down on (None: down)
        self.storm_spot: Optional[Tuple[float, float]] = None
        # -- bridges (ARCHITECTURE.md section 32) ----------------------------------
        #: bulldozer: the bridge it rebuilds / repairs (order "rebuild_bridge")
        self.bridge_id: Optional[int] = None
        #: rebuild progress (0..1) of that bridge, for the status line
        self.bridge_progress = 0.0
        #: attack_ground on a bridge: its id (the unit goes idle once it is down)
        self.fire_bridge: Optional[int] = None
        # -- old-world landmarks (ARCHITECTURE.md section 46) ------------------------
        #: bulldozer: uranium loads carried (0 | 1; slower, cannot become a tanker)
        self.uranium = 0
        #: order "take_uranium": the nuclear site / the dropped crate it loads from
        self.uranium_site: Optional[int] = None
        self.uranium_drop: Optional[int] = None
        self.uranium_t = 0.0        # s loaded so far
        #: order "deliver_uranium": the main building / power plant it drives to
        self.uranium_bid: Optional[int] = None
        #: world.time when the radiation pass last hurt it (``World.in_radiation``)
        self.rad_t = -1e9

    _FIELDS = ("order", "garrison_t", "path", "moving", "anim", "cargo", "harvest_state", "goal",
               "path_pending", "move_queue", "patrol_pts", "patrol_i", "patrol_wait",
               "guard_pos", "stuck_t", "repaths", "last_pos",
               "chase_t", "chase_pos", "lost_t", "build_id", "heal_id", "rig_id",
               "refinery_id", "dock_id", "wait_t", "idle_t", "delivered", "healing", "tries",
               "heli_mode", "bombs", "reload", "rearm_id", "rearm_state", "bomb_target",
               "bomb_target_id", "bomb_dir", "bomb_phase", "bomb_n", "bomb_i", "bomb_origin",
               "carried_by",
               "carry_target_id", "unload_pos", "carry_state", "salvo_cooldown",
               "salvo_target", "salvo_left", "salvo_t", "repair_id", "repair_state",
               "repair_return",
               # feature update 3
               "repair_park", "build_queue", "fix_id", "fix_state", "ammo", "attack_pos",
               "rearm_return", "scanners", "scanner_target", "fortify_state", "fortify_t",
               "trophy_cd", "tanker", "hidden", "reveal_t", "last_shot_t", "still_pos", "sabotage_id", "sabotage_t",
               "life_t", "still_t",
               # faction update
               "fire_t",
               # artillery rework
               "fire_pos", "mark_id", "ram_t", "load_ids", "land_pos", "cargo_t", "board_id",
               "attack_force",
               # review fixes
               "paid", "lift_reach",
               # balance tweaks (section 14)
               "hold_fire", "fire_on_sight", "left_post", "help_home", "help_until", "field_id", "scoop_pos", "field_auto",
               "designate_id", "designate_pos", "auto_designate", "designate_auto",
               # Sand Mutant (section 21)
               "dig_state", "dig_t", "knife_cd", "knife_left", "knife_id", "remote_id",
               "remote_target", "remote_t", "garrison_site", "mode_bid", "mode_want", "stance",
               # Patrol Jeep / MedVehicle (section 15)
               "med_active", "med_targets", "med_t", "med_pulse_t",
               # sandstorm (section 27)
               "storm_grounded", "storm_spot", "field_landed",
               # bridges (section 32)
               "bridge_id", "bridge_progress", "fire_bridge",
               # tank destroyer mode (section 33)
               "td",
               # oil tanker ship (section 45)
               "tank_state", "tank_rig", "tank_mode",
               # naval update 3 (section 69)
               "ship_module",
               # Recon Outpost (section 34)
               "outpost_active", "mortar_active",
               # artillery shell type (section 35)
               "shell",
               # old-world landmarks (section 46)
               "uranium", "uranium_site", "uranium_drop", "uranium_t", "uranium_bid", "rad_t",
               # sea mines and the U-Boat (section 51)
               "sub_state", "sub_t", "sub_idle", "smoke_cd", "smoked", "mg_target", "mine_cd", "mines", "mine_rl",
               # the Scavenger (section 132)
               "wreck_id", "salvage_pos",

               # transport boat (section 52)
               "shore_pos",
               # Fire Bomber, heat-seeking missiles, paratroopers (section 89)
               "gs_run", "gs_run_pos", "gs_run_dir", "gs_run_phase", "gs_run_i",
               "missiles", "chute_t",
               # airfield / gunship (section 71)
               "gs_state", "gs_home", "gs_slot", "gs_t", "gs_fuel", "gs_orbit", "gs_follow",
               "gs_back", "gs_go", "gs_wait", "gs_paid", "gs_flares", "gs_flare_t", "dock_spot", "gs_auto", "gs_engaged",
               "gs_strip", "gs_homebound", "flares_max", "gs_guns")
    _TUPLE_FIELDS = ("goal", "guard_pos", "last_pos", "chase_pos", "bomb_target", "unload_pos",
                     "salvo_target", "repair_return", "bomb_origin", "attack_pos",
                     "rearm_return", "scanner_target", "still_pos", "fire_pos", "land_pos",
                     "scoop_pos", "designate_pos", "storm_spot", "shore_pos", "gs_orbit",
                     "gs_back", "gs_run_pos", "salvage_pos")

    def to_dict(self) -> dict:
        d = super().to_dict()
        # the carried vehicle / the passengers are not in world.entities: they
        # are saved inside us
        d["carried"] = self.carried.to_dict() if self.carried is not None else None
        d["passengers"] = [p.to_dict() for p in self.passengers]
        if self.deck is not None:
            d["deck"] = self.deck.to_dict()     # (section 69: the Corvette's tank)
        if self.tank_routes:
            # (section 63: only AI tankers have them; older saves have none)
            d["tank_routes"] = {k: [list(p) for p in v]
                                for k, v in sorted(self.tank_routes.items())}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Unit":
        u = cls(int(d["id"]), int(d["owner"]), d["faction"], d["role"], d["x"], d["y"])
        u._load_fields(d)
        if u.tanker:
            u.defn = data.tanker_def(u.faction)
        if u.ship_module not in data.SHIP_MODULES:
            u.ship_module = "mining"
        if d.get("deck") and u.defn.naval and "module" in u.defn.abilities:
            u.deck = cls.from_dict(d["deck"])
            u.deck.carried_by = u.id
        cds, tid = u.cooldowns, u.target_id
        if u.td:
            u.apply_td(True)            # weapons are not saved: swap them back
        else:
            u.sync_weapons()            # a fortified Rocket Tank keeps its air rockets
        if len(cds) == len(u.weapons):
            u.cooldowns, u.target_id = cds, tid     # (no change of weapons: the reload goes on)
        while len(u.cooldowns) < len(u.weapons):
            u.cooldowns.append(0.0)     # (an older save: the Hawk had no missiles yet)
        u.path = [_tup(p) for p in u.path]
        u.move_queue = [_tup(p) for p in u.move_queue]
        u.patrol_pts = [_tup(p) for p in u.patrol_pts]
        u.tank_routes = _load_tank_routes(d.get("tank_routes"))
        if u.help_home is not None:
            u.help_home = _tup(u.help_home)
        u.build_queue = [int(i) for i in u.build_queue]
        u.load_ids = [int(i) for i in u.load_ids]
        u.med_targets = [int(i) for i in u.med_targets]
        if d.get("carried"):
            u.carried = cls.from_dict(d["carried"])
            u.carried.carried_by = u.id
        for pd in d.get("passengers") or ():
            p = cls.from_dict(pd)
            p.carried_by = u.id
            u.passengers.append(p)
        if u.carry_state in ("hooking", "lowering"):
            # a save from before the landing transports: land instead
            u.carry_state = "to_unit" if u.carry_state == "hooking" else "to_drop"
            if u.carry_state == "to_drop" and u.land_pos is None:
                u.land_pos = u.unload_pos
        if u.heli_mode == "transport":
            u.bombs = 0                 # a transport never carries bombs (older saves did)
        return u

    # -- properties --------------------------------------------------------
    @property
    def is_air(self) -> bool:
        return self.defn.flying

    @property
    def touchdown(self) -> bool:
        """A transport landed in the field to load / unload (section 13): it
        sits on the ground and is a ground target meanwhile."""
        if (self.defn.flying and self.dock_id is None
                and self.carry_state in ("loading", "unloading")
                and self.z <= self.target_altitude() + 0.5):
            return True
        return self.field_down

    @property
    def field_down(self) -> bool:
        """A helicopter that took the LAND order for open ground and sits on it
        (section 36): a ground target, safe from a sandstorm's forced landing."""
        return (self.defn.flying and self.order == "land" and self.rearm_state == "field"
                and self.field_landed and self.dock_id is None
                and self.z <= self.target_altitude() + 0.5)

    @property
    def storm_down(self) -> bool:
        """Held on the ground by a sandstorm off any pad (after its forced
        landing): a ground target like a touched-down transport (section 27)."""
        return self.storm_grounded and self.storm_spot is None and self.dock_id is None

    @property
    def air_layer(self) -> bool:
        if self.defn.gunship is not None:       # on the airfield it is a ground target
            return self.gs_state in gunship.AIRBORNE
        return self.defn.flying and not self.touchdown and not self.storm_down

    @property
    def has_min_range(self) -> bool:
        if self._weapon_min:
            return True
        f = self.defn.fortify
        return f is not None and f.min_range > 0.0 and self.fortify_state == "fortified"

    def weapon_min_range(self, w: data.WeaponDef, air: bool = False) -> float:
        """Minimum range (px) of ``w``: its own, and a fortified artillery's
        dead zone (``FortifyDef.min_range``) for ground targets."""
        m = w.min_range_px
        f = self.defn.fortify
        if (not air and f is not None and f.min_range > 0.0
                and self.fortify_state == "fortified"):
            m = max(m, f.min_range_px)
        return m

    @property
    def plated(self) -> bool:
        """Armoured by an upgrade (the Raiders' heavy armor on bulldozers):
        takes less damage and is drawn with extra plates).  The Scrap Crawler's
        plates are its dozer blade (the Scrap Plating upgrade only cuts damage)."""
        if self.role == "heavy":
            return self.upgrade_front < 1.0
        return self.upgrade_armor < 1.0 or self.upgrade_front < 1.0

    @property
    def cargo_count(self) -> int:
        """Passengers on board (infantry; a carried vehicle counts as 0)."""
        return len(self.passengers)

    @property
    def cargo_room(self) -> int:
        """Infantry this transport can still take on board (0 while it carries
        a vehicle or is not a troop transport).  A transport boat (section 52):
        free slots (a vehicle on board takes ``BOAT_VEHICLE_SLOTS``)."""
        cap = self.troop_cap
        if cap <= 0 or self.carried is not None:
            return 0
        return max(0, cap - self.cargo_slots)

    def slot_of(self, e) -> int:
        """Slots unit ``e`` takes on board: a vehicle on a transport boat
        ``BOAT_VEHICLE_SLOTS``, anybody else 1 (section 52)."""
        if self.defn.vehicle_capacity > 0 and not e.is_infantry:
            return data.BOAT_VEHICLE_SLOTS
        if e.defn.fortify_seat:
            return 2                # a Mortar Team takes two seats (section 75)
        return 1

    @property
    def cargo_slots(self) -> int:
        """Slots taken by the passengers on board."""
        return sum(self.slot_of(p) for p in self.passengers)

    @property
    def cargo_vehicles(self) -> int:
        """Vehicles on board (a transport boat, section 52)."""
        return sum(1 for p in self.passengers if not p.is_infantry)

    @property
    def vehicle_room(self) -> int:
        """Vehicles this transport boat can still take on board (0: none, or
        not a boat): ``vehicle_capacity`` minus those on board, limited by
        the free slots (section 52)."""
        vc = self.defn.vehicle_capacity
        if vc <= 0:
            return 0
        return max(0, min(vc - self.cargo_vehicles,
                          self.cargo_room // data.BOAT_VEHICLE_SLOTS))

    @property
    def troop_cap(self) -> int:
        """Infantry seats: ``UnitDef.troop_capacity`` plus the Recon Outpost's extra
        slots while it works as one (section 34)."""
        op = self.defn.outpost
        extra = op.extra_slots if op is not None and self.outpost_active else 0
        return self.defn.troop_capacity + extra

    @property
    def outpost_range(self) -> float:
        """How far (px, clear weather) a Recon Outpost marks and designates:
        ``crew_mult`` x the designate reach of its snipers with their
        upgrades, never less than ``mark_range`` (section 91)."""
        op = self.defn.outpost
        r = op.mark_range_px
        for p in self.passengers:
            if p.alive and p.defn.can_designate:
                storm = p._storm[0] if p._storm is not None else 1.0
                r = max(r, p.ground_range() / (storm or 1.0) * data.DESIGNATE_RANGE_MULT
                        * op.crew_mult)
        return r

    @property
    def outpost_ready(self) -> bool:
        """A fortified, working Recon Outpost (hidden, marks, shoots from inside)."""
        return self.outpost_active and self.fortify_state == "fortified"

    @property
    def has_cargo(self) -> bool:
        return self.carried is not None or bool(self.passengers)

    @property
    def board_ready(self) -> bool:
        """Infantry ordered to board can get in now: an Atlas landed in the
        field (``touchdown``) or a ground troop carrier (Patrol Jeep) waiting
        for its passengers (order ``"pickup"``, section 15)."""
        if self.defn.flying:
            return self.touchdown
        return (self.defn.ground_transport and self.order == "pickup"
                and self.carry_state == "loading")

    @property
    def display_name(self) -> str:
        """Name for the HUD: the def's name, or ``"MedVehicle"`` while a
        Patrol Jeep works as one (section 15)."""
        mv = self.defn.med_vehicle
        if mv is not None and self.med_active:
            return mv.name
        op = self.defn.outpost
        if op is not None and self.outpost_active:
            return op.name
        mj = self.defn.mortar_jeep
        if mj is not None and self.mortar_active:
            return mj.name
        return self.defn.name

    def point_target(self, world):
        if self.order == "attack_ground" and self.fire_pos is not None:
            return (self.fire_pos[0], self.fire_pos[1], None)
        if self.order == "bombard" and self.mark_id is not None and self.mark_ready:
            m = world.mark_by_id(self.mark_id)
            if m is not None:
                return (m["x"], m["y"], m)
        return None

    @property
    def radius(self) -> float:
        return self.defn.radius

    @property
    def selected_radius(self) -> float:
        return self.defn.radius + 4.0

    @property
    def is_infantry(self) -> bool:
        return self.defn.category == "infantry"

    @property
    def builds(self) -> bool:
        """Can construct buildings: a bulldozer, or a support ship with its crane up
        (Constructor mode)."""
        return self.defn.can_build or (self.defn.crane and self.tank_mode == "mixed")

    @property
    def can_fix_buildings(self) -> bool:
        """Repairs own buildings: a bulldozer, or a tanker ship with its crane up."""
        d = self.defn
        return d.can_repair_buildings or (d.crane_repair_rate > 0 and self.tank_mode == "mixed")

    @property
    def fix_rate(self) -> float:
        """Hp / s this unit restores on a size-2 building."""
        d = self.defn
        if d.can_repair_buildings:
            return d.building_repair_rate
        return d.crane_repair_rate if self.tank_mode == "mixed" else 0.0

    @property
    def tank_capacity(self) -> int:
        """Oil an oil tanker ship carries in its current mode."""
        d = self.defn
        return d.mixed_capacity if self.tank_mode == "mixed" else d.cargo_capacity

    @property
    def is_dug(self) -> bool:
        """Dug in (Sand Mutant): crawling, regenerating, never uncovered by moving."""
        return self.dig_state == "dug"

    @property
    def armed(self) -> bool:
        """Can fight: has weapons or a bomb load (heavy helicopter)."""
        return bool(self.weapons) or self.defn.bomb_load is not None

    @property
    def carried_id(self) -> Optional[int]:
        """Id of the vehicle this helicopter carries (None if empty)."""
        return self.carried.id if self.carried is not None else None

    @property
    def salvo_ready(self) -> bool:
        return self.defn.salvo is not None and self.salvo_cooldown <= 0.0

    @property
    def bombs_max(self) -> int:
        return self.defn.bomb_load.count if self.defn.bomb_load is not None else 0

    # -- feature update 3 ----------------------------------------------------
    @property
    def ammo_max(self) -> int:
        """Magazine size (0: unlimited ammunition)."""
        return data.TD_AMMO if self.td else self.defn.ammo

    @property
    def bombs_max(self) -> int:
        """Bombs of a full load (a Fire Bomber: its barrels)."""
        if self.defn.bomber is not None:
            return self.defn.bomber.barrels
        return self.defn.bomb_load.count if self.defn.bomb_load is not None else 0

    @property
    def missiles_max(self) -> int:
        """Missiles beside the magazine: a Hawk's, not in tank destroyer mode."""
        return 0 if self.td else self.defn.missiles

    # -- tank destroyer mode (section 33) ------------------------------------
    def apply_td(self, on: bool) -> None:
        """Swap the chin gun for the tank rockets (or back).  Ammunition and
        cooldowns are the caller's business."""
        self.td = on
        ids = ("td_rocket",) if on else self.defn.weapons
        self.weapons = [data.WEAPONS[w] for w in ids]
        self.cooldowns = [0.0] * len(self.weapons)
        self._weapon_min = any(w.min_range > 0.0 for w in self.weapons)

    def sync_weapons(self) -> None:
        """Weapons now in use: the Hawk's tank rockets (``td``), the fortified weapons
        of a Rocket Tank (air only, section 35) or the unit's normal ones.  Cooldowns
        restart on a change."""
        f = self.defn.fortify
        if self.td:
            ids = ("td_rocket",)
        elif self.mortar_active and self.defn.mortar_jeep is not None:
            ids = (self.defn.mortar_jeep.weapon,)       # section 75: the mortar replaces the MG
        elif f is not None and f.fortified_weapons and self.fortify_state == "fortified":
            ids = f.fortified_weapons
        else:
            ids = self.defn.weapons
        if self.deck is not None:
            # section 69: the tank on a Corvette's stern lends its weapons
            ids = tuple(ids) + data.DECK_WEAPONS.get(self.deck.role, ())
        cur = tuple(w.id for w in self.weapons)
        if cur == tuple(ids):
            return
        self.weapons = [data.WEAPONS[w] for w in ids]
        self.cooldowns = [0.0] * len(self.weapons)
        self.stream_t = [0.0] * len(self.weapons)
        self._weapon_min = any(w.min_range > 0.0 for w in self.weapons)
        self.target_id = None

    @property
    def mark_ready(self) -> bool:
        """May this unit bombard a sniper mark now: fortified artillery, or a Rocket
        Tank that is NOT fortified (``FortifyDef.mark_when``)."""
        f = self.defn.fortify
        if f is None or f.mark_range_mult <= 0.0:
            return False
        if f.mark_when == "mobile":
            return self.fortify_state == ""
        return self.fortify_state == "fortified"

    def td_designated(self, world, target: "Entity") -> bool:
        """Is ``target`` marked by an own sniper (rockets: +20 % damage, +50 % range)?"""
        return ((self.td or self.defn.designated_fire or self.deck_longbow)
                and target is not None and world.is_designated(target.id, self.owner))

    @property
    def deck_longbow(self) -> bool:
        """A Corvette carrying a Longbow on its stern (section 69)."""
        return self.deck is not None and self.deck.role == "rocket_truck"

    def deck_weapon(self, w: data.WeaponDef) -> bool:
        """Is ``w`` lent by the tank on this Corvette's stern (section 69)?"""
        return self.deck is not None and w.id in data.DECK_WEAPONS.get(self.deck.role, ())

    def designated_bonus(self, world, w: data.WeaponDef, target: "Entity") -> bool:
        """Does weapon ``w`` get the designated range / damage bonus at ``target``?
        (A Corvette's own cannon does not, only the Longbow's rockets on its deck.)"""
        if not self.td_designated(world, target):
            return False
        return not (self.deck_longbow and not self.defn.designated_fire and not self.td
                    and not self.deck_weapon(w))

    def weapon_reach(self, world, w: data.WeaponDef, target: "Entity") -> float:
        r = Entity.weapon_reach(self, world, w, target)     # (high ground included)
        if self.designated_bonus(world, w, target):
            r *= data.TD_DESIGNATED_RANGE
        return r

    def reach_vs(self, world, target: "Entity") -> float:
        r = self.range_vs(target)
        if self.td_designated(world, target):
            r *= data.TD_DESIGNATED_RANGE
        return r

    @property
    def fortified(self) -> bool:
        return self.fortify_state == "fortified"

    @property
    def immobile(self) -> bool:
        """Fortified or switching modes: move orders are refused."""
        return self.fortify_state != ""

    @property
    def landed(self) -> bool:
        """A helicopter sitting on a heliport pad (rearming or parked)."""
        return self.dock_id is not None and self.rearm_state in ("reloading", "landed")

    def needs_rearm(self, world) -> bool:
        """Is anything to reload on a heliport (ammo, bombs, scanner box)?"""
        gs = self.defn.gunship
        if gs is not None:      # section 71: fuel or ammunition used, and not already home
            return ((self.gs_state in gunship.AIRBORNE or self.gs_state == gunship.FIELD)
                    and (self.gs_fuel < gs.fuel - 0.5 or self.ammo < self.ammo_max
                         or self.bombs < self.bombs_max))
        if self.ammo_max > 0 and self.ammo < self.ammo_max:
            return True
        if self.missiles < self.missiles_max:
            return True
        bl = self.defn.bomb_load
        if bl is not None and self.heli_mode == "bomber" and self.bombs < bl.count:
            return True
        return self.scanners < self.scanner_max(world)

    def scanner_max(self, world) -> int:
        """Scanner boxes this helicopter can carry (0 until the upgrade)."""
        sd = self.defn.scanner
        if self.td or sd is None or not world.ability_unlocked(self.owner, self.role, "scanner"):
            return 0                    # (tank destroyer mode: no recon drop)
        return sd.count

    def in_fire(self, world) -> bool:
        """Standing in a burning field (found there by the last burn pass)?"""
        return world.time - self.fire_t <= FIRE_HOLD

    @property
    def mine_cap(self) -> int:
        """Mines this unit carries when full (Corvette, Minelayer)."""
        if self.defn.land_mines:
            return self.defn.land_mines
        return data.MINE_STOCK if "mine" in self.defn.abilities else 0

    @property
    def lays_mines(self) -> bool:
        """A Minelayer, or a Corvette with its Mining module."""
        return "mine" in self.defn.abilities and self.ship_module == "mining"

    @property
    def wants_land_mines(self) -> bool:
        """A Minelayer that has laid some of its mines."""
        return self.mines < self.defn.land_mines

    @property
    def parked(self) -> bool:
        """Sitting on a repair station pad (sellable there)."""
        return (self.order == "repair" and self.dock_id is not None
                and self.dock_id == self.repair_id
                and self.repair_state in ("repairing", "no_oil", "no_power", "parked", "loading_mines"))

    @property
    def range_mult(self) -> float:
        f = self.defn.fortify
        r = self.upgrade_range
        if self.mortar_active:
            r *= self.upgrade_mortar        # Special Force Training reaches the mortar jeep too
        if f is not None and self.fortify_state == "fortified":
            r *= f.range_mult
        if self.shell == "long":
            r *= data.SHELL_LONG_RANGE       # long-range shells (section 35)
        if self._storm is not None:
            r *= self._storm[0]              # sandstorm: shorter range (section 27)
        return r

    @property
    def shell_long(self) -> bool:
        return self.shell == "long" and self.defn.shells

    def damage_for(self, w: data.WeaponDef) -> float:
        d = Entity.damage_for(self, w)
        if self.shell_long and w.indirect:
            d *= data.SHELL_LONG_DAMAGE      # 15 % less damage per long-range shell
        return d

    @property
    def marks_artillery(self) -> bool:
        """A fortified unit that may shell its owner's sniper marks (cannon truck)."""
        f = self.defn.fortify
        return f is not None and f.mark_range_mult > 0.0 and self.fortify_state == "fortified"

    def mark_range(self, w: data.WeaponDef) -> float:
        """Artillery reach (px) of weapon ``w`` into a sniper mark: a multiple
        of its NORMAL (unfortified) range, upgrades included."""
        if self.deck is not None and self.deck_weapon(w):
            return 0.0              # (section 69: the deck tank does not bombard marks)
        f = self.defn.fortify
        r = w.range_px * self.upgrade_range * (f.mark_range_mult if f is not None else 0.0)
        if not self.shell_long:
            return r
        return r * (data.SHIP_LONG_MARK_RANGE if self.defn.naval
                    else data.SHELL_LONG_MARK_RANGE)

    def max_mark_range(self) -> float:
        """Longest artillery reach (px) of the ground weapons (0: none)."""
        if not self.marks_artillery:
            return 0.0
        return max((self.mark_range(w) for w in self.weapons
                    if w.targets_ground and not w.designated_only), default=0.0)

    # (section 13: the artillery no longer fires automatically into marks;
    # it bombards a mark on order - ``World.cmd_fire_at_mark`` - so its reach
    # against entities is its normal (fortified) range)

    def target_altitude(self) -> float:
        """Height (world z) an aircraft climbs / sinks to in its current state."""
        if not self.is_air:
            return 0.0
        if self.defn.gunship is not None:
            return self.z                       # (section 71: gunship.py sets the height)
        if self.storm_grounded:
            # sandstorm (section 27): down on the pad / the ground until it
            # ends - nothing else (a stop, a lost pad) makes it climb
            if self.carried is not None:
                return float(data.CARRY_HANG_Z + 2)
            return float(data.PAD_ALTITUDE if self.dock_id is not None
                         else data.LANDED_ALTITUDE)
        if self.order == "land" and self.rearm_state == "field" and self.field_landed:
            return float(data.LANDED_ALTITUDE)         # LAND on open ground (section 36)
        if self.dock_id is not None and (self.rearm_state in ("reloading", "landed")
                                         or self.repair_state in ("repairing", "no_oil", "no_power",
                                                                  "parked")):
            # with a vehicle hanging below, stay high enough to keep it off the pad
            return float(data.CARRY_HANG_Z + 2 if self.carried is not None
                         else data.PAD_ALTITUDE)
        if self.carry_state in ("landing", "loading", "unloading"):
            # landed in the field (a vehicle on the sling touches the ground)
            return float(data.CARRY_HANG_Z + 2 if self.carried is not None
                         else data.LANDED_ALTITUDE)
        if self.carried is not None:
            # higher with a vehicle on the long sling, so it can be seen below
            return float(data.CARRY_ALTITUDE)
        return float(data.HELI_ALTITUDE)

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
        self.patrol_pts = []
        self.patrol_i = 0
        self.patrol_wait = 0.0
        self.help_home = None           # a new order ends a call for help
        self.build_queue = []
        self.fix_id = None
        self.fix_state = ""
        self.sabotage_id = None
        self.sabotage_t = 0.0
        self.garrison_site = None
        self.mode_bid = None            # a new order cancels a pending mode change
        self.knife_id = None            # a new order ends a knife rush / a charge walk
        self.knife_left = 0
        self.remote_target = None
        self.remote_t = 0.0
        self.attack_pos = None
        self.fire_pos = None
        self.mark_id = None
        self.board_id = None
        self.tank_routes = {}           # (section 63: an AI sets them again after its order)
        self.attack_force = False
        self.left_post = False
        self.field_id = None
        self.scoop_pos = None
        self.designate_id = None        # a new order ends a designation (section 14)
        self.bridge_id = None           # (section 32)
        self.fire_bridge = None
        self.uranium_site = None        # (section 46; the load itself stays)
        self.uranium_drop = None
        self.uranium_t = 0.0
        self.uranium_bid = None
        self._clear_ability_orders()
        self.stop_moving()
        self.guard_pos = (self.x, self.y)
        self.idle_t = 0.0

    def _clear_ability_orders(self) -> None:
        """Forget repair / transport / bomb / rearm / salvo order state.

        Ammunition, the carried vehicle, the mode and the salvo cooldown stay.
        """
        self.repair_id = None
        self.repair_state = ""
        self.repair_return = None
        self.repair_park = False
        self.rearm_return = None
        self.scanner_target = None
        self.carry_target_id = None
        self.unload_pos = None
        self.carry_state = ""
        self.load_ids = []
        self.land_pos = None
        self.field_landed = False
        self.cargo_t = 0.0
        self.bomb_target = None
        self.bomb_target_id = None
        self.bomb_phase = ""
        self.bomb_n = 0
        self.bomb_i = 0
        self.bomb_origin = None
        self.rearm_id = None
        self.rearm_state = ""
        self.reload = 0.0
        self.salvo_target = None
        self.salvo_left = 0
        self.salvo_t = 0.0

    def release_dock(self, world) -> None:
        """Give up a held pad and a place in a heliport's landing queue."""
        if self.dock_id is not None:
            b = world.get(self.dock_id)
            if b is not None and getattr(b, "docked_id", None) == self.id:
                b.docked_id = None
            self.dock_id = None
            self.dock_spot = -1
            if b is not None and b.kind == "building" and b.defn.heli_spots:
                world.refresh_dock(b)       # (airfield: another helicopter may still sit there)
        if self.rearm_id is not None:
            b = world.get(self.rearm_id)
            if b is not None and b.kind == "building" and self.id in b.pad_queue:
                b.pad_queue.remove(self.id)

    def become_idle(self) -> None:
        self.order = "idle"
        self.target_id = None
        self.auto_target = False
        self.attack_force = False
        self.left_post = False
        self.designate_id = None
        self.guard_pos = (self.x, self.y)
        self.idle_t = 0.0

    # -- movement ------------------------------------------------------------
    def set_goal(self, world, x: float, y: float) -> None:
        """Start moving to world point (x, y) (path finding for ground units).

        Fortified / deploying units cannot move: the call only stops them.
        """
        if self.fortify_state:
            self.stop_moving()
            return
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
        speed = self.defn.speed * self.upgrade_speed
        air = self.is_air
        if self.dig_state == "dug" and self.defn.dig is not None:
            speed *= self.defn.dig.speed_mult           # crawling through the sand
        elif self.order == "knife" and self.defn.knife is not None:
            speed *= self.defn.knife.speed_mult         # the knife rush
        naval = self.defn.naval
        ok = world.npassable_px if naval else world.passable_px
        if naval and self.defn.cargo_capacity and self.cargo > 0.0:
            # a loaded tanker wallows: up to 20% slower when full
            speed *= 1.0 - data.TANKER_FULL_SLOWDOWN * min(
                1.0, self.cargo / max(1.0, float(self.defn.cargo_capacity)))
        if not air and not naval:
            speed *= world.speed_mult_at(self.x, self.y, self.owner)
            if self.uranium:
                speed *= data.URANIUM_SPEED_MULT        # a uranium load (section 46)
            if world.time - self.fire_t <= FIRE_HOLD:
                speed *= data.FIRE_SLOW.get(self.defn.armor, 1.0)   # heavy armour in fire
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
                    if dist > 0.0 and (air or ok(wx, wy)):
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
            if air or ok(nx, ny):
                self.x, self.y = nx, ny
                moved_any = True
            elif ok(nx, self.y):
                self.x = nx
                moved_any = True
            elif ok(self.x, ny):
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
        d = self.defn
        if d.lifetime > 0.0:
            self.life_t -= dt
            if self.life_t <= 0.0:
                world.expire(self)
                return
        if d.is_object:
            return          # a static object (recon scanner box): no orders, no weapons
        if self.chute_t > 0.0:
            # section 89: floating down on a parachute - no walking, no shooting; orders
            # given meanwhile start on the ground
            self.chute_t = max(0.0, self.chute_t - dt)
            self.z = data.HELI_ALTITUDE * self.chute_t / data.CHUTE_TIME
            self.last_pos = (self.x, self.y)
            return
        x0, y0 = self.x, self.y
        if d.dig is not None:
            self._update_dig(world, dt)
            if self.dig_state in ("digging", "undigging"):
                # busy digging: no walking until it is done
                if self.goal is not None or self.path_pending:
                    self.stop_moving()
                if d.stealth is not None:
                    self._update_stealth(world, dt, x0, y0)
                return
        self._tick_modes(world, dt)
        if self.is_air:
            alt = self.target_altitude()
            if self.z < alt:
                self.z = min(alt, self.z + CLIMB_RATE * dt)
            elif self.z > alt:
                self.z = max(alt, self.z - DESCEND_RATE * dt)
        self._tick_salvo(world, dt)
        v = self.carried
        if v is not None:
            # the vehicle hanging below is not in world.entities: keep its
            # position and its reload timers running from here
            v.x, v.y = self.x, self.y
            v.tick_carried(world, dt)
        if d.crew_seat and self.passengers:
            world.update_crew_seat(self, dt)
        if d.med_vehicle is not None:
            world.update_med_vehicle(self, dt)
        if d.outpost is not None:
            world.update_outpost(self, dt)
        if d.mortar_jeep is not None:
            world.update_mortar_jeep(self, dt)
        if d.submarine:
            self._update_sub(world, dt)
        if self.smoke_cd > 0.0:
            self.smoke_cd = max(0.0, self.smoke_cd - dt)
        if self.defn.ram_light > 0.0 and self.ram_t > 0.0:
            self.ram_t = max(0.0, self.ram_t - dt)
        if self.mine_cd > 0.0:
            self.mine_cd = max(0.0, self.mine_cd - dt)
        if self.defn.naval and "mine" in self.defn.abilities:
            if (self.ship_module == "mining" and self.mines < data.MINE_STOCK
                    and world.at_harbor(self)):
                # at the Main Dock the crew loads a new mine every MINE_RELOAD_TIME s,
                # for MINE_RELOAD_COST oil each (section 69: it waits without the oil)
                self.mine_rl = min(data.MINE_RELOAD_TIME, self.mine_rl + dt * (
                    data.LOW_POWER_RESUPPLY_FACTOR if world.players[self.owner].low_power else 1.0))
                if self.mine_rl >= data.MINE_RELOAD_TIME:
                    p = world.players[self.owner]
                    if p.oil >= data.MINE_RELOAD_COST:
                        p.oil -= data.MINE_RELOAD_COST
                        self.mine_rl = 0.0
                        self.mines += 1
                        world.emit("reloaded", pid=self.owner, id=self.id, ability="mines",
                                   x=self.x, y=self.y)
            else:
                self.mine_rl = 0.0
        if d.crane_ship_repair > 0.0 and self.tank_mode == "mixed":
            world.crane_ship_repair(self, dt)       # (section 69)
        if self.deck is not None:
            dk = self.deck                          # (section 69: riding on the stern)
            dk.x, dk.y = self.x, self.y
        if self.storm_grounded and self._storm_hold(world, dt):
            self.anim += dt
            self.last_pos = (self.x, self.y)
            return
        self.acquire_t -= dt
        scan = False
        if self.acquire_t <= 0.0:
            self.acquire_t += ACQUIRE_INTERVAL
            scan = True
        order = self.order
        if d.gunship is not None:
            gunship.update(self, world, dt, scan)
        elif order == "move":
            self._update_move(world, dt, scan)
        elif order == "attack":
            self._update_attack(world, dt)
        elif order == "harvest":
            self._update_harvest(world, dt)
        elif order == "tank":
            self._update_tank(world, dt)
        elif order == "build":
            self._update_build(world, dt)
        elif order == "repair_building":
            self._update_fix(world, dt)
        elif order == "rebuild_bridge":
            self._update_bridge_work(world, dt)
        elif order == "heal":
            self._update_heal(world, dt)
        elif order == "repair":
            self._update_repair(world, dt, scan)
        elif order == "salvo":
            self._update_salvo(world, dt, scan)
        elif order == "bomb":
            self._update_bomb(world, dt)
        elif order in ("rearm", "land"):
            self._update_rearm(world, dt, scan)
        elif order == "attack_move":
            self._update_attack_move(world, dt, scan)
        elif order == "patrol":
            self._update_patrol(world, dt, scan)
        elif order == "drop_scanner":
            self._update_drop_scanner(world, dt, scan)
        elif order == "pickup":
            self._update_pickup(world, dt, scan)
        elif order == "unload":
            self._update_unload(world, dt)
        elif order == "paradrop":
            self._update_paradrop(world, dt)
        elif order == "fuel_plane":
            self._update_fuel_plane(world, dt)
        elif order == "field_repair":
            self._update_field_repair(world, dt)
        elif order == "sabotage":
            self._update_sabotage(world, dt)
        elif order == "garrison":
            self._update_garrison(world, dt)
        elif order == "modechange":
            self._update_modechange(world, dt)
        elif order == "take_uranium":
            self._update_take_uranium(world, dt)
        elif order == "deliver_uranium":
            self._update_deliver_uranium(world, dt)
        elif order == "knife":
            self._update_knife(world, dt)
        elif order == "remote_plant":
            self._update_remote_plant(world, dt)
        elif order == "attack_ground":
            self._update_attack_ground(world, dt)
        elif order == "bombard":
            self._update_bombard(world, dt)
        elif order == "ram":
            self._update_ram(world, dt)
        elif order == "board":
            self._update_board(world, dt)
        elif order == "board_deck":
            self._update_board_deck(world, dt)
        elif order == "deck_unload":
            self._update_deck_unload(world, dt)
        elif order == "designate":
            self._update_designate(world, dt)
        else:
            self._update_idle(world, dt, scan)
        if self.weapons and not self.salvo_launching() and not self.storm_grounded:
            fire = gunship.fire_guns if self.gs_guns else Unit.update_weapons    # (section 108)
            fire(self, world, dt, can_fire=not self.hold_fire and not (
                self.mortar_active and self.moving))      # a mortar jeep fires standing still
            if (self.ammo_max > 0 and self.ammo <= 0 and self.order in AUTO_REARM_ORDERS
                    and self.carried_by is None):
                # out of ammunition: back to a heliport, then to where it was
                world.auto_rearm(self)
        if d.stealth is not None:
            self._update_stealth(world, dt, x0, y0)
        if self.moving or self.is_air:
            self.anim += dt
        self.last_pos = (self.x, self.y)
        if d.ground_transport and self.passengers:
            for p in self.passengers:       # riding along (section 15)
                p.x, p.y = self.x, self.y
                for q in p.passengers:      # riders of a vehicle on a boat (section 52)
                    q.x, q.y = self.x, self.y

    def _storm_hold(self, world, dt: float) -> bool:
        """An aircraft grounded by the sandstorm (section 27).  Returns True
        when this tick is handled here: a forced landing in progress (fly
        to the spot, sink, touch down and roll), or sitting on the ground
        (no movement, no shots; the order is kept for after the storm).
        On a pad, reloading / repairing go on (False: the order runs, it
        just never leaves the pad); a transport that touched down in the
        field (or was setting down at ground height) finishes loading /
        unloading."""
        self.target_id = None
        spot = self.storm_spot
        if spot is not None:
            sx, sy = spot
            if math.hypot(sx - self.x, sy - self.y) > 2.0:
                if self.goal is None or math.hypot(self.goal[0] - sx, self.goal[1] - sy) > 1.0:
                    self.set_goal(world, sx, sy)
                if self.step_move(world, dt) or math.hypot(sx - self.x, sy - self.y) <= 2.0:
                    self.x, self.y = sx, sy
                return True
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            self.x, self.y = sx, sy
            if self.z <= self.target_altitude() + 0.5:
                world.storm_touchdown(self)
            return True
        if self.dock_id is not None and self.order in ("rearm", "land", "repair"):
            return False
        st = self.carry_state
        if st == "landing" and self.land_pos is None:
            st = ""
        if self.dock_id is None and (
                (self.order == "unload" and st in ("landing", "unloading"))
                or (self.order == "pickup" and st in ("landing", "loading")
                    and self.carry_target_id is None)):
            # (infantry only: a vehicle is not lifted in the storm; "landing":
            # it was already at ground height when the storm hit and only
            # finishes touching down where it is)
            return False
        if self.goal is not None or self.path_pending:
            self.stop_moving()
        return True

    def _tick_modes(self, world, dt: float) -> None:
        """Fortify deploy / undeploy timer and the trophy system's reload."""
        if self.trophy_cd > 0.0:
            self.trophy_cd = max(0.0, self.trophy_cd - dt)
        st = self.fortify_state
        if st in ("deploying", "undeploying"):
            self.fortify_t -= dt
            if self.fortify_t <= 0.0:
                self.fortify_t = 0.0
                self.fortify_state = "fortified" if st == "deploying" else ""
                if not self.fortify_state:
                    self.guard_pos = (self.x, self.y)
                self.sync_weapons()
                world.emit("fortify", pid=self.owner, id=self.id,
                           state=self.fortify_state or "mobile", x=self.x, y=self.y)

    def _update_stealth(self, world, dt: float, x0: float, y0: float) -> None:
        """Recompute ``hidden`` (section 10.6, ``StealthDef``).

        Standing still hides the unit.  Moving no further than ``free_move``
        from the point where it last stood still keeps it hidden, unless an
        enemy is within ``detect_range``; otherwise it is revealed while it
        moves and ``move_reveal`` s after.  Shots reveal it (``World.fire``).
        """
        sd = self.defn.stealth
        if self.reveal_t > 0.0:
            self.reveal_t = max(0.0, self.reveal_t - dt)
        moved = abs(self.x - x0) + abs(self.y - y0) > 1e-3
        if moved:
            self.still_t = 0.0
            if self.still_pos is None:
                self.still_pos = (x0, y0)
            sx, sy = self.still_pos
            if self.dig_state == "dug":
                pass                    # crawling in the sand gives nothing away
            elif (math.hypot(self.x - sx, self.y - sy) > sd.free_move_px
                    or world.enemy_near(self, sd.detect_range_px)):
                self.reveal_t = max(self.reveal_t, sd.move_reveal)
        else:
            self.still_t += dt
            if self.still_pos is None or self.still_t >= STEALTH_SETTLE:
                self.still_pos = (self.x, self.y)
        self.hidden = self.reveal_t <= 0.0

    def _update_sub(self, world, dt: float) -> None:
        """The U-Boat (section 51): hidden while submerged and while coming up; the first
        torpedo is fired submerged, then it surfaces (2 s) and fires on; with no target for
        a while it dives again (2 s, no fire during the dive)."""
        st = self.sub_state
        if st in ("surfacing", "diving"):
            self.sub_t -= dt
            if self.sub_t <= 0.0:
                self.sub_state = "surf" if st == "surfacing" else "sub"
                self.sub_t = 0.0
                self.sub_idle = 0.0
                world.emit("sub_state", pid=self.owner, id=self.id, state=self.sub_state,
                           x=self.x, y=self.y)
        elif st == "surf":
            tgt = world.get(self.target_id) if self.target_id is not None else None
            if tgt is not None and tgt.alive:
                self.sub_idle = 0.0
            else:
                self.sub_idle += dt
                if self.sub_idle >= data.SUB_AUTO_DIVE and self.order in ("idle", "move"):
                    world.start_dive(self)
        self.hidden = self.sub_state in ("sub", "surfacing")

    def shot_fired(self, world) -> None:
        """A stealth unit fired: it is only uncovered when the previous shot
        was less than ``StealthDef.shot_gap`` s ago (0: every shot).  A fortified
        Recon Outpost is uncovered for ``OutpostDef.reveal_time`` s by every shot."""
        sd = self.defn.stealth
        if sd is None:
            op = self.defn.outpost
            if op is not None and self.outpost_active:
                self.reveal_t = max(self.reveal_t, op.reveal_time)
                self.hidden = False
            return
        quick = world.time - self.last_shot_t < sd.shot_gap or sd.shot_gap <= 0.0
        self.last_shot_t = world.time
        if quick:
            self.reveal(sd.shot_reveal)

    def reveal(self, seconds: float) -> None:
        """Uncover a stealth unit for ``seconds`` (a shot)."""
        if self.defn.stealth is not None or (self.defn.outpost is not None
                                             and self.outpost_active):
            self.reveal_t = max(self.reveal_t, seconds)
            self.hidden = False

    def _tick_salvo(self, world, dt: float) -> None:
        if self.salvo_cooldown > 0.0:
            self.salvo_cooldown = max(0.0, self.salvo_cooldown - dt)
            if self.salvo_cooldown <= 0.0:
                world.emit("reloaded", pid=self.owner, id=self.id, ability="salvo",
                           x=self.x, y=self.y)

    def tick_carried(self, world, dt: float) -> None:
        """Run the reload timers of a vehicle hanging under a helicopter."""
        self._tick_salvo(world, dt)
        cds = self.cooldowns
        for i in range(len(cds)):
            if cds[i] > 0.0:
                cds[i] = max(0.0, cds[i] - dt)

    def salvo_launching(self) -> bool:
        """Is a salvo being aimed / fired right now (the launcher is busy)?

        While driving into range the truck's normal weapon keeps working.
        """
        sd = self.defn.salvo
        if self.order != "salvo" or sd is None or self.salvo_target is None:
            return False
        if self.salvo_left < sd.count:
            return True
        tx, ty = self.salvo_target
        return math.hypot(tx - self.x, ty - self.y) <= sd.range_px

    # -- idle / guard --------------------------------------------------------
    def _update_idle(self, world, dt: float, scan: bool) -> None:
        self.idle_t += dt
        if self.guard_pos is None:
            self.guard_pos = (self.x, self.y)
        d = self.defn
        if scan and self.auto_designate and world.try_auto_designate(self):
            return
        if d.can_heal and scan:
            # medics heal first and only shoot (sidearm) when nobody needs them
            t = world.find_heal_target(self)
            if t is not None:
                self.target_id = None
                self.auto_target = False
                self.order = "heal"
                self.heal_id = t.id
                self.guard_pos = (self.x, self.y)
                return
        if d.can_field_repair and scan:
            # engineers repair damaged own vehicles nearby before they shoot
            v = world.find_field_repair_target(self)
            if v is not None:
                self.target_id = None
                self.auto_target = False
                self.order = "field_repair"
                self.fix_id = v.id
                self.fix_state = "to_site"
                self.guard_pos = (self.x, self.y)
                return
        if self.weapons:
            target = world.get(self.target_id) if self.target_id is not None else None
            if target is not None and (not target.alive or world.allied(target.owner, self.owner)
                                       or not self.can_attack(target)
                                       or not world.is_visible_to(target, self.owner)):
                target = None
            if target is None:
                self.target_id = None
            if scan:
                in_range = (target is not None
                            and gap(self, target) <= self.reach_vs(world, target))
                if not in_range:
                    t2 = self.acquire(world, self.acquire_radius())
                    if t2 is not None:
                        target = t2
                        self.target_id = t2.id
                        self.auto_target = True
                elif self.auto_target:
                    # section 14: an auto target is re-evaluated - a much
                    # better one (a threat, a target the weapons actually
                    # hurt) replaces it; the margin keeps it from flip-flopping
                    t2 = self.acquire(world)
                    if (t2 is not None and t2 is not target
                            and world.target_score(self, t2) + TARGET_SWITCH_MARGIN
                            < world.target_score(self, target)):
                        target = t2
                        self.target_id = t2.id
            if target is not None:
                self._engage(world, target, dt, leash=True)
                if self.goal is not None or self.path_pending:
                    self.left_post = True
                return
            # nothing to shoot: walk back to the guard post if we left it to
            # fight (whatever ended the fight: the target died, fled out of
            # sight or out of the leash)
            if self.help_home is not None and world.time >= self.help_until:
                # called to a friend's help: back to the original post
                self.guard_pos = self.help_home
                self.help_home = None
                self.left_post = True
            if self.chase_pos is not None or self.left_post:
                gx, gy = self.guard_pos
                if math.hypot(gx - self.x, gy - self.y) > 24.0:
                    g = self.goal
                    if ((g is None and not self.path_pending)
                            or (g is not None and math.hypot(g[0] - gx, g[1] - gy) > 4.0)):
                        self.set_goal(world, gx, gy)     # (replaces a stale chase goal)
                else:
                    self.stop_moving()
                    self.chase_pos = None
                    self.left_post = False
        if (scan and d.bomb_load is not None and self.heli_mode == "bomber"
                and self.bombs < d.bomb_load.count and self.carried is None):
            # an empty bomber flies home to reload on its own (with no
            # heliport it waits in the "no_pad" state, which says why)
            if not world.start_rearm(self):
                world.hold_no_pad(self, None)
            return
        if d.can_harvest and self.idle_t > HARVESTER_IDLE_SEEK and scan:
            self.idle_t = 0.0
            world.harvester_seek_work(self)
            if self.order == "harvest":
                return
        if self.goal is not None or self.path_pending:
            if self.step_move(world, dt):
                self.chase_pos = None
                self.left_post = False
                if not self.weapons:
                    self.guard_pos = (self.x, self.y)

    def acquire_radius(self) -> Optional[float]:
        """Search radius for an idle unit's auto target (``None``: its weapon range)."""
        if self.stance == "offense":
            return self.max_range() * self.elev_top_mult() + OFFENSE_CHASE_MARGIN_PX
        return None

    def leash_limits(self) -> Tuple[float, float]:
        """(leash from the guard post, chase margin beyond weapon range) in px."""
        if self.stance == "offense":
            return OFFENSE_LEASH_PX, OFFENSE_CHASE_MARGIN_PX
        if self.stance == "defense":
            return DEFENSE_LEASH_PX, DEFENSE_CHASE_MARGIN_PX
        return LEASH_PX, CHASE_MARGIN_PX

    def _engage(self, world, target: Entity, dt: float, leash: bool) -> None:
        """Close in on ``target`` until in range (optionally on a leash).

        Fortified units cannot close in: a target out of reach is dropped.
        """
        rng = self.reach_vs(world, target)
        dist = gap(self, target)
        if self.has_min_range and dist <= rng and dist < self.min_range_vs(target):
            if self.fortify_state:
                # dug in (artillery dead zone): it cannot back off - drop it
                self.target_id = None
                self.auto_target = False
                self.chase_pos = None
                return
            self._back_off(world, target, dt)
            return
        if dist <= rng:
            if (leash and self.goal is not None and self.chase_pos is not None
                    and self.has_turret and not self.is_air and dist > CHASE_STOP * rng):
                # section 14: a turreted unit chasing a receding target keeps
                # closing in a little (it fires meanwhile) instead of stopping
                # on the range edge and losing the target again at once
                self.step_move(world, dt)
                return
            if self.goal is not None:
                self.stop_moving()
            if not self.has_turret and (not self.fortify_state or self.defn.fortify_seat):
                desired = math.atan2(target.y - self.y, target.x - self.x)
                rate = self.defn.turn_rate * (3.0 if self.is_infantry else 1.0)
                self.angle = turn_toward(self.angle, desired, rate * dt)
            self.chase_pos = None
            return
        if self.fortify_state:
            self.target_id = None
            self.auto_target = False
            self.chase_pos = None
            return
        if leash:
            gx, gy = self.guard_pos or (self.x, self.y)
            leash_px, margin_px = self.leash_limits()
            too_far = (math.hypot(target.x - gx, target.y - gy) > leash_px + rng
                       or dist > rng + margin_px)
            if too_far:
                self.target_id = None
                self.auto_target = False
                if math.hypot(gx - self.x, gy - self.y) > 24.0:
                    self.set_goal(world, gx, gy)
                return
        self._chase(world, target, rng, dt)

    def _back_off(self, world, target: Entity, dt: float) -> None:
        """Too close for a lobbed weapon: drive away from ``target`` until it
        is beyond the minimum range (fortified units cannot: they wait)."""
        need = max(TILE, self.min_range_vs(target) + TILE - gap(self, target))
        self._back_off_from(world, target.x, target.y, need, dt)

    def _back_off_from(self, world, x: float, y: float, need: float, dt: float) -> None:
        """Drive ``need`` px further away from the point (x, y) (re-planned
        every ``2 * CHASE_REPATH`` s; fortified units and aircraft do not)."""
        if self.fortify_state or self.is_air:
            return
        self.chase_t -= dt
        if (self.goal is None and not self.path_pending) or self.chase_t <= 0.0:
            self.chase_t = CHASE_REPATH * 2
            dx, dy = self.x - x, self.y - y
            d = math.hypot(dx, dy)
            if d < 1e-3:
                ang = (self.id * 2.399) % TAU
                dx, dy, d = math.cos(ang), math.sin(ang), 1.0
            # moving straight away widens the gap by as much as the distance
            self.set_goal(world, x + dx / d * (d + need), y + dy / d * (d + need))
            self.chase_pos = (x, y)
        if self.goal is not None:
            self.step_move(world, dt)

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
        self._turret_targets(world, scan)
        if self.goal is None and not self.path_pending:
            self._next_queued_or_idle(world)
            return
        if self.step_move(world, dt):
            self._next_queued_or_idle(world)

    def _turret_targets(self, world, scan: bool) -> None:
        """Turreted units shoot at enemies in range while busy with something
        else; so does a flying helicopter's chin gun (within ``AIR_FIRE_CONE``
        of its heading, see ``update_weapons``) while it has ammunition."""
        if self.weapons and (self.has_turret or self.is_air) and not (
                self.ammo_max > 0 and self.ammo <= 0):
            t = world.get(self.target_id) if self.target_id is not None else None
            if t is not None and (not t.alive or not world.is_visible_to(t, self.owner)
                                  or gap(self, t) > self.reach_vs(world, t)):
                t = None
                self.target_id = None
            if scan and t is None:
                t = self.acquire(world)
                self.target_id = t.id if t is not None else None
                self.auto_target = t is not None
        else:
            self.target_id = None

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

    # -- force attack: ground point / artillery bombardment / ram (section 13) ---
    def _update_attack_ground(self, world, dt: float) -> None:
        """Order ``attack_ground``: close in until ``fire_pos`` is within the
        range of a ground weapon (backing off out of a minimum range), then
        fire at the point (``update_weapons``) until ordered otherwise."""
        pos = self.fire_pos
        rng = self.ground_range()
        if self.fire_bridge is not None and not world.bridge_standing(
                world.bridge(self.fire_bridge)):
            pos = None                  # the bridge it shelled is down (section 32)
        if pos is None or rng <= 0.0:
            self.fire_pos = None
            self.fire_bridge = None
            self.stop_moving()
            self.become_idle()
            return
        px, py = pos
        dist = math.hypot(px - self.x, py - self.y)
        minr = self.ground_min_range()
        # high ground (section 45): recomputed each tick, the unit's level
        # changes as it moves; ``fire_spot`` gets the base range (per tile)
        erng = rng * self.elev_mult_level(self.point_level(px, py)) \
            if self._lv is not None else rng
        if dist <= erng and dist >= minr:
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            self.tries = 0
            if (not self.has_turret and (not self.fortify_state or self.defn.fortify_seat)
                    and dist > 1.0):
                desired = math.atan2(py - self.y, px - self.x)
                rate = self.defn.turn_rate * (3.0 if self.is_infantry else 1.0)
                self.angle = turn_toward(self.angle, desired, rate * dt)
            self.chase_pos = None
            return
        if self.fortify_state:
            # dug in: the point is out of reach (or in the dead zone) - give up
            self.fire_pos = None
            self.become_idle()
            return
        if dist < minr:
            self._back_off_from(world, px, py, minr + TILE - dist, dt)
            return
        self.chase_t -= dt
        if (self.goal is None and not self.path_pending) or self.chase_t <= 0.0:
            self.chase_t = CHASE_REPATH * 4
            if self.is_air:
                # hover at ~80 % of the range on the line towards the point
                dx, dy = self.x - px, self.y - py
                dd = math.hypot(dx, dy) or 1.0
                k = min(dd, rng * 0.8) / dd
                self.set_goal(world, px + dx * k, py + dy * k)
            elif self.goal is None and not self.path_pending:
                # the nearest reachable spot with the point in range; none
                # (a point in a wide lake) or still out of range after a few
                # approaches: give up with a notice instead of wandering
                spot = world.fire_spot(self, px, py, rng, minr) \
                    if self.tries < MAX_BUILD_TRIES else None
                if spot is None:
                    world.emit("cannot_move", pid=self.owner, id=self.id, ids=[self.id],
                               reason="Target out of reach")
                    self.fire_pos = None
                    self.tries = 0
                    self.become_idle()
                    return
                self.tries += 1
                self.set_goal(world, *spot)
        if self.goal is not None:
            self.step_move(world, dt)

    def _update_bombard(self, world, dt: float) -> None:
        """Order ``bombard``: a fortified artillery shells an own sniper mark
        (random points inside it, ``update_weapons`` / ``World.fire_at_point``)
        until stopped, undeployed or the mark is gone."""
        m = world.mark_by_id(self.mark_id) if self.mark_id is not None else None
        if m is None or not self.mark_ready or not world.artillery_can_fire_at_mark(
                self.id, m["id"])[0]:
            self.mark_id = None
            self.stop_moving()
            self.become_idle()
            return
        self.target_id = None

    def _update_ram(self, world, dt: float) -> None:
        """Order ``ram`` (bulldozer blade): drive up to the target and ram it
        (``RamDef.dps`` x the ``ram`` warhead, buildings / light vehicles)."""
        rd = self.defn.ram
        t = world.get(self.target_id) if self.target_id is not None else None
        if rd is None or not world.can_ram(self, t, force=self.attack_force):
            self.target_id = None
            self.stop_moving()
            self.become_idle()
            return
        if t.kind == "building":
            dist = point_rect_dist(self.x, self.y, *t.rect_px())
        else:
            dist = max(0.0, math.hypot(t.x - self.x, t.y - self.y) - t.radius - self.radius)
        if dist <= rd.reach_px:
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            self.tries = 0
            desired = math.atan2(t.y - self.y, t.x - self.x)
            self.angle = turn_toward(self.angle, desired, self.defn.turn_rate * dt)
            self.anim += dt
            self.last_fire = world.time
            self.ram_t -= dt
            if self.ram_t <= 0.0:
                self.ram_t = rd.event_every
                # the blade hits: an impact of the "ram" warhead (no splash)
                world.emit("impact", x=(self.x + t.x) * 0.5, y=(self.y + t.y) * 0.5, z=4.0,
                           warhead=rd.warhead, splash=0.0, pid=self.owner, id=self.id,
                           target=t.id, ram=True)
            world.damage(t, rd.dps * self.upgrade_ram * dt
                         * world.warhead_factor(rd.warhead, t), self.owner, self.id)
            return
        if t.kind != "building":
            if not world.is_visible_to(t, self.owner):
                self.target_id = None
                self.become_idle()
                return
            self._chase(world, t, 0.0, dt)
            return
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                world.emit("cannot_build", pid=self.owner, reason="Target unreachable")
                self.target_id = None
                self.tries = 0
                self.become_idle()
                return
            sx, sy = world.build_spot(t, self, self.tries)
            self.set_goal(world, sx, sy)
            self.tries += 1
            return
        self.step_move(world, dt)

    # -- sniper laser designation (section 14) -----------------------------------
    def _update_designate(self, world, dt: float) -> None:
        """Order ``designate``: keep the laser on ``designate_id`` (a red dot
        for the cruise missile).  The sniper does not shoot; it follows the
        target when it gets beyond ``World.designate_range`` (closing in to
        ``DESIGNATE_FOLLOW_STOP`` of it).  Ends (idle) when the target is
        gone, hidden or no longer designatable (``World.designation_valid``)."""
        t = world.get(self.designate_id) if self.designate_id is not None else None
        if not world.designation_valid(self, t):
            world.end_designation(self, "lost")
            return
        self.designate_pos = (t.x, t.y)
        self.target_id = None
        rng = world.designate_range(self, t)
        dist = gap(self, t)
        if (self.defn.outpost is not None and not self.defn.can_designate) or self.designate_auto:
            # a fortified Recon Outpost is dug in (and an automatic designation is not
            # worth a chase): it never drives after the target
            if dist > rng:
                world.end_designation(self, "lost")
            return
        following = self.goal is not None or self.path_pending
        if dist > rng or (following and dist > rng * data.DESIGNATE_FOLLOW_STOP):
            self._chase(world, t, rng, dt)
            return
        if following:
            self.stop_moving()
            self.chase_pos = None
        self.angle = turn_toward(self.angle, math.atan2(t.y - self.y, t.x - self.x),
                                 self.defn.turn_rate * dt)

    # -- infantry boarding a transport (section 13) ------------------------------
    def _update_board(self, world, dt: float) -> None:
        """Order ``board``: walk to the transport's landing spot and get in
        once it has landed there (``World.board``)."""
        h = world.get(self.board_id) if self.board_id is not None else None
        if (h is None or not h.alive or h.kind != "unit" or h.order != "pickup"
                or self.id not in h.load_ids):
            self.board_id = None
            self.stop_moving()
            self.become_idle()
            return
        if h.defn.boat_transport:
            self._update_board_boat(world, dt, h)
            return
        if h.board_ready:
            tx, ty = h.x, h.y
            if math.hypot(tx - self.x, ty - self.y) <= (
                    h.radius + self.radius + data.BOARD_REACH * TILE):
                world.board(h, self)
                return
        else:
            tx, ty = h.land_pos if h.land_pos is not None else (h.x, h.y)
            if math.hypot(tx - self.x, ty - self.y) <= h.radius + self.radius + TILE:
                if self.goal is not None or self.path_pending:
                    self.stop_moving()      # wait beside the landing spot
                return
        self.chase_t -= dt
        g = self.goal
        if (g is None and not self.path_pending) or (
                self.chase_t <= 0.0 and g is not None
                and math.hypot(g[0] - tx, g[1] - ty) > TILE):
            self.chase_t = CHASE_REPATH * 2
            self.set_goal(world, tx, ty)
        if self.goal is not None:
            self.step_move(world, dt)

    # -- section 69: a tank boards a Corvette's stern --------------------------------
    def _update_board_deck(self, world, dt: float) -> None:
        """Order ``board_deck``: drive to the shore point the Corvette lies at and
        get on its stern once within ``BOAT_BOARD_REACH`` tiles of its edge."""
        c = world.get(self.board_id) if self.board_id is not None else None
        shore = world.boat_shore(c) if c is not None and c.kind == "unit" else None
        if not world.deck_can_load(c, self) or shore is None:
            if c is not None and shore is None and c.alive:
                world.emit("cannot_build", pid=self.owner,
                           reason="The corvette left the shore")
            self.board_id = None
            self.stop_moving()
            self.become_idle()
            return
        if math.hypot(c.x - self.x, c.y - self.y) <= (
                c.radius + self.radius + data.BOAT_BOARD_REACH * TILE):
            world.deck_load(c, self)
            return
        tx, ty = shore
        self.chase_t -= dt
        g = self.goal
        if (g is None and not self.path_pending) or (
                self.chase_t <= 0.0 and g is not None
                and math.hypot(g[0] - tx, g[1] - ty) > TILE):
            if g is None and not self.path_pending and math.hypot(
                    tx - self.x, ty - self.y) <= self.radius + TILE:
                self.tries += 1
                if self.tries > 3:
                    world.emit("cannot_build", pid=self.owner,
                               reason="Cannot reach the corvette")
                    self.board_id = None
                    self.become_idle()
                    return
            self.chase_t = CHASE_REPATH * 2
            self.set_goal(world, tx, ty)
        if self.goal is not None:
            self.step_move(world, dt)

    def _update_deck_unload(self, world, dt: float) -> None:
        """Order ``deck_unload`` (Alt + right-click): sail to the berth
        ``unload_pos`` and put the tank ashore at ``shore_pos``."""
        if self.deck is None or self.unload_pos is None:
            self.stop_moving()
            self.become_idle()
            return
        bx, by = self.unload_pos
        if math.hypot(bx - self.x, by - self.y) <= TILE * 0.8 or (
                self.goal is None and not self.path_pending and self.tries >= 3):
            self.stop_moving()
            shore = world.boat_shore(self) or self.shore_pos
            if shore is None or not world.deck_unload(self, shore):
                world.emit("unload_failed", pid=self.owner, id=self.id, x=self.x, y=self.y,
                           reason="no_room" if shore is not None
                           else "Move the corvette to a shore")
            self.unload_pos = None
            self.become_idle()
            return
        if self.goal is None and not self.path_pending:
            self.tries += 1
            self.set_goal(world, bx, by)
        self.step_move(world, dt)

    def _update_board_boat(self, world, dt: float, h: "Unit") -> None:
        """Order ``board`` toward a transport boat (section 52): go to the land
        point next to its berth (``shore_pos``) and get in once the boat lies
        there (within ``BOAT_BOARD_REACH`` tiles of its edge)."""
        if h.board_ready and math.hypot(h.x - self.x, h.y - self.y) <= (
                h.radius + self.radius + data.BOAT_BOARD_REACH * TILE):
            world.board(h, self)
            return
        tx, ty = h.shore_pos if h.shore_pos is not None else (h.x, h.y)
        if not h.board_ready and math.hypot(tx - self.x, ty - self.y) <= self.radius + TILE:
            if self.goal is not None or self.path_pending:
                self.stop_moving()          # wait on the shore for the boat
            return
        self.chase_t -= dt
        g = self.goal
        if (g is None and not self.path_pending) or (
                self.chase_t <= 0.0 and g is not None
                and math.hypot(g[0] - tx, g[1] - ty) > TILE):
            self.chase_t = CHASE_REPATH * 2
            self.set_goal(world, tx, ty)
        if self.goal is not None:
            self.step_move(world, dt)

    # -- bulldozer ---------------------------------------------------------------
    def _update_build(self, world, dt: float) -> None:
        site = world.get(self.build_id) if self.build_id is not None else None
        if site is None or site.kind != "building" or site.complete or site.owner != self.owner:
            # finished / gone: go on with the next queued site (wall lines)
            site = self._next_build_site(world)
            if site is None:
                site = self._nearby_site(world)   # help with unfinished sites around
            if site is None:
                self.build_id = None
                self.build_queue = []
                self.stop_moving()
                self.become_idle()
                return
            self.build_id = site.id
            self.tries = 0
            self.stop_moving()
        problem = world.construction_problem(self.owner, site.role)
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
            if site.plan:
                problem = world.begin_construction(site)
                if problem and site.alive:          # (it stays a blueprint: right-click it later)
                    world.emit("cannot_build", pid=self.owner, reason=problem)
                    if self.build_queue:
                        self.build_id = None
                    else:
                        self._give_up_build()
                    return
            world.advance_construction(site, dt)
            return
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                # cannot reach the site: give up (right-click it again to retry)
                world.emit("cannot_build", pid=self.owner,
                           reason="Construction site unreachable")
                if self.build_queue:
                    # skip it: go on with the next queued site (section 12)
                    self.build_id = None
                    self.tries = 0
                    self.stop_moving()
                    return
                self._give_up_build()
                return
            sx, sy = (world.ship_build_spot(site, self, self.tries) if self.defn.naval
                      else world.build_spot(site, self, self.tries))
            self.set_goal(world, sx, sy)
            self.tries += 1
            return
        self.step_move(world, dt)

    # -- oil tanker ship (section 45) ------------------------------------------------
    def _tank_berth(self, world, b, leg: str):
        """Berth of the haul leg ``leg`` ("rig" / "ref") at building ``b``: the
        end of the AI's route for it when that is a free berth of ``b``
        (section 63), else the plain ``World.ship_berth``."""
        route = self.tank_routes.get(leg) if self.tank_routes else None
        if route:
            spot = world.route_berth(b, self, route[-1])
            if spot is not None:
                return spot
        return world.ship_berth(b, self)

    def _update_tank(self, world, dt: float) -> None:
        """Haul oil: sea rig -> a refinery with a dock in the water, again and again."""
        cap = self.tank_capacity
        rig = world.get(self.tank_rig) if self.tank_rig is not None else None
        rig_ok = (rig is not None and rig.alive and rig.kind == "building"
                  and rig.role == "sea_oil_rig" and rig.owner == self.owner and rig.complete
                  and (rig.stored_oil > 1e-6 or not world.field_dry(rig)))
        st = self.tank_state
        if st in ("", "to_rig", "loading") and cap <= 0:
            # section 69: a Constructor loads no oil (an old save's load is unloaded)
            if self.cargo > 1e-6:
                self.tank_state = "to_ref"
                self.stop_moving()
                return
            self.tank_state = ""
            self.tank_rig = None
            self.stop_moving()
            self.become_idle()
            return
        if st in ("", "to_rig", "loading"):
            if not rig_ok:
                if self.cargo > 1e-6:
                    self.tank_state = "to_ref"
                    self.stop_moving()
                    return
                self.tank_state = ""
                self.tank_rig = None
                self.stop_moving()
                self.become_idle()
                return
            if self.cargo >= cap - 1e-6:
                self.tank_state = "to_ref"
                self.stop_moving()
                return
            spot = self._tank_berth(world, rig, "rig")
            if spot is None:
                self.become_idle()
                return
            if math.hypot(spot[0] - self.x, spot[1] - self.y) > TILE * 0.7:
                self.tank_state = "to_rig"
                if self.goal is None and not self.path_pending:
                    self.set_goal(world, *spot)
                self.step_move(world, dt)
                return
            self.stop_moving()
            self.tank_state = "loading"
            amt = min(data.HARVEST_LOAD_RATE * 3 * dt, rig.stored_oil, cap - self.cargo)
            if amt > 0:
                rig.stored_oil -= amt
                self.cargo += amt
            return
        if st in ("to_ref", "unloading"):
            ref = world.nearest_naval_refinery(self.owner, self.x, self.y)
            if ref is None:
                self.stop_moving()
                self.tank_state = "to_ref"       # wait for a refinery with a dock
                return
            spot = self._tank_berth(world, ref, "ref")
            if spot is None:
                return
            if math.hypot(spot[0] - self.x, spot[1] - self.y) > TILE * 0.7:
                self.tank_state = "to_ref"
                if self.goal is None and not self.path_pending:
                    self.set_goal(world, *spot)
                self.step_move(world, dt)
                return
            self.stop_moving()
            self.tank_state = "unloading"
            amt = min(data.HARVEST_UNLOAD_RATE * 3 * dt, self.cargo)
            if amt > 0:
                mult = world.income_mult(self.owner)
                amt = min(amt, world.oil_room(self.owner) / max(mult, 1e-6))
                if amt <= 1e-6:
                    if self.wait_t <= 0.0:
                        world.emit("storage_full", pid=self.owner, id=self.id)
                    self.wait_t = 5.0 if self.wait_t <= 0.0 else self.wait_t - dt
                    return
                self.cargo -= amt
                self.delivered += world.deliver_oil(self.owner, amt)
            if self.cargo <= 1e-6:
                self.cargo = 0.0
                world.emit("oil_delivered", pid=self.owner, amount=round(self.delivered, 1))
                self.delivered = 0.0
                self.tank_state = "to_rig" if rig_ok else ""
                if not rig_ok:
                    self.tank_rig = None
                    self.become_idle()

    ASSIST_RADIUS_TILES = 9.0

    def _nearby_site(self, world):
        """Nearest unfinished own site within ``ASSIST_RADIUS_TILES`` that no other
        bulldozer is working on (a finished job rolls on to the next one)."""
        busy = world.sites_in_work(self)
        best, best_d = None, (self.ASSIST_RADIUS_TILES * TILE) ** 2
        for s in world.buildings_of(self.owner):
            if s.complete or not s.alive or s.id in busy:
                continue
            if world.construction_problem(self.owner, s.role):
                continue
            d = (s.x - self.x) ** 2 + (s.y - self.y) ** 2
            if d < best_d:
                best, best_d = s, d
        return best

    def _give_up_build(self) -> None:
        self.build_id = None
        self.build_queue = []
        self.tries = 0
        self.stop_moving()
        self.become_idle()

    def _next_build_site(self, world):
        """Next unfinished own site of ``build_queue`` (dropped from the queue).

        Sites no other bulldozer is working on come first (a group of dozers
        spreads over a wall line); the queue order decides among equals.
        """
        sites = []
        for sid in self.build_queue:
            s = world.get(sid)
            if (s is not None and s.kind == "building" and not s.complete
                    and s.owner == self.owner):
                sites.append(s)
        self.build_queue = [s.id for s in sites]
        if not sites:
            return None
        busy = world.sites_in_work(self)
        pick = next((s for s in sites if s.id not in busy), sites[0])
        self.build_queue.remove(pick.id)
        return pick

    # -- bulldozer: repair own buildings ------------------------------------------
    def _update_fix(self, world, dt: float) -> None:
        b = world.get(self.fix_id) if self.fix_id is not None else None
        if not world.building_repairable(b, self) or b.hp >= b.max_hp - 1e-6:
            self.fix_id = None
            self.fix_state = ""
            self.stop_moving()
            self.become_idle()
            return
        dist = point_rect_dist(self.x, self.y, *b.rect_px())
        if dist <= BUILD_REACH_PX:
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            self.tries = 0
            desired = math.atan2(b.y - self.y, b.x - self.x)
            self.angle = turn_toward(self.angle, desired, self.defn.turn_rate * dt)
            self.anim += dt
            self.fix_state = "repairing"
            if not world.repair_building_step(b, self, dt):
                # out of oil: the repair stops
                world.emit("insufficient_oil", pid=self.owner)
                self.fix_id = None
                self.fix_state = ""
                self.become_idle()
            elif b.hp >= b.max_hp - 1e-6:
                self.fix_id = None
                self.fix_state = ""
                self.become_idle()
            return
        self.fix_state = "to_site"
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                world.emit("cannot_build", pid=self.owner, reason="Building unreachable")
                self.fix_id = None
                self.fix_state = ""
                self.tries = 0
                self.become_idle()
                return
            # (a support ship works from the water, section 98)
            sx, sy = (world.ship_build_spot(b, self, self.tries) if self.defn.naval
                      else world.build_spot(b, self, self.tries))
            self.set_goal(world, sx, sy)
            self.tries += 1
            return
        self.step_move(world, dt)

    # -- bulldozer: rebuild / repair a bridge (section 32) --------------------------
    def _update_bridge_work(self, world, dt: float) -> None:
        """Order ``rebuild_bridge``: drive next to the deck of bridge
        ``bridge_id`` and rebuild it (destroyed) or repair it (damaged),
        paying oil as the work goes on (``World.bridge_work_step``)."""
        b = world.bridge(self.bridge_id)
        if not world.bridge_needs_work(b):
            self.bridge_id = None
            self.fix_state = ""
            self.stop_moving()
            self.become_idle()
            return
        self.bridge_progress = b["progress"]
        if world._at_bridge(b, self):
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            self.tries = 0
            cx, cy = world.bridge_centre(b["id"])
            desired = math.atan2(cy - self.y, cx - self.x)
            self.angle = turn_toward(self.angle, desired, self.defn.turn_rate * dt)
            self.anim += dt
            self.fix_state = "rebuilding" if b["state"] == "destroyed" else "repairing"
            if not world.bridge_work_step(b, self, dt):
                world.emit("insufficient_oil", pid=self.owner)
                self.bridge_id = None
                self.fix_state = ""
                self.become_idle()
                return
            self.bridge_progress = b["progress"]
            if not world.bridge_needs_work(b):
                self.bridge_id = None
                self.fix_state = ""
                self.become_idle()
            return
        self.fix_state = "to_site"
        if self.goal is None and not self.path_pending:
            spot = world.bridge_work_spot(b, self, self.tries) \
                if self.tries < MAX_BUILD_TRIES else None
            if spot is None:
                world.emit("cannot_build", pid=self.owner, reason="Bridge unreachable")
                self.bridge_id = None
                self.fix_state = ""
                self.tries = 0
                self.become_idle()
                return
            self.set_goal(world, *spot)
            self.tries += 1
            return
        self.step_move(world, dt)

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
            t.hp = min(t.max_hp, t.hp + self.defn.heal_rate * self.upgrade_heal * dt)
            self.healing = True
            self.last_fire = world.time
            return
        self._chase(world, t, reach * 0.8, dt)

    # -- engineer ----------------------------------------------------------------
    def _update_field_repair(self, world, dt: float) -> None:
        """Walk to an own damaged vehicle and repair it (free, slower than a
        repair station); then look for the next one nearby."""
        v = world.get(self.fix_id) if self.fix_id is not None else None
        if not world.field_repairable(v, self):
            self.fix_id = None
            self.fix_state = ""
            self.stop_moving()
            self.become_idle()
            nxt = world.find_field_repair_target(self)
            if nxt is not None:
                self.order = "field_repair"
                self.fix_id = nxt.id
                self.fix_state = "to_site"
            return
        reach = self.defn.field_repair_range * TILE
        dist = max(0.0, math.hypot(v.x - self.x, v.y - self.y) - v.radius)
        if dist <= reach:
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            self.angle = math.atan2(v.y - self.y, v.x - self.x)
            self.fix_state = "repairing"
            v.hp = min(v.max_hp, v.hp + self.defn.field_repair_rate * dt)
            self.last_fire = world.time
            if v.hp >= v.max_hp - 1e-6:
                v.hp = v.max_hp
                world.emit("field_repaired", pid=self.owner, id=self.id, unit=v.id,
                           x=v.x, y=v.y)
            return
        self.fix_state = "to_site"
        self._chase(world, v, reach * 0.8, dt)

    def _update_fuel_plane(self, world, dt: float) -> None:
        """Order ``fuel_plane`` (section 97): drive to an own plane standing in the open
        and pump the oil on board into its tanks."""
        v = world.get(self.fix_id) if self.fix_id is not None else None
        if self.cargo <= 1e-6 or not world.can_fuel_plane(self, v):
            done = self.fix_state == "pumping"
            self.fix_id = None
            self.fix_state = ""
            self.stop_moving()
            self.become_idle()
            if done and v is not None and v.alive:
                world.emit("plane_fuelled", pid=self.owner, id=self.id, unit=v.id, x=v.x, y=v.y)
            return
        dist = math.hypot(v.x - self.x, v.y - self.y) - v.radius - self.radius
        reach = data.FUEL_PLANE_RANGE * TILE
        if dist <= reach:
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            self.angle = turn_toward(self.angle, math.atan2(v.y - self.y, v.x - self.x),
                                     self.defn.turn_rate * dt)
            if self.fix_state != "pumping":
                world.emit("gunship_refuel", pid=self.owner, id=v.id, x=v.x, y=v.y)
            self.fix_state = "pumping"
            used = gunship.take_oil(v, min(self.cargo, data.FUEL_PLANE_RATE * dt))
            self.cargo = max(0.0, self.cargo - used)
            return
        self.fix_state = "to_site"
        self._chase(world, v, v.radius + self.radius + reach * 0.6, dt)

    # -- Sand Mutant (ARCHITECTURE.md section 21) ------------------------------
    def can_dig_here(self, world) -> bool:
        """Sand or dirt under the unit (the only ground it can dig into)."""
        from .mapgen import DIRT, SAND
        return world.map.tile(int(self.x // TILE), int(self.y // TILE)) in (SAND, DIRT)

    def start_dig(self, world, on: bool) -> bool:
        """Dig in / climb out.  Digging needs sand or dirt; True if it started."""
        dg = self.defn.dig
        if dg is None or self.dig_state in ("digging", "undigging"):
            return False
        if on and self.dig_state == "":
            if not self.can_dig_here(world):
                world.emit("cannot_dig", pid=self.owner, id=self.id, reason="Needs sand or dirt")
                return False
            self.clear_orders(world)
            self.dig_state, self.dig_t = "digging", dg.dig_time
            return True
        if not on and self.dig_state == "dug":
            self.dig_state, self.dig_t = "undigging", dg.dig_time
            return True
        return False

    def _update_dig(self, world, dt: float) -> None:
        dg = self.defn.dig
        if self.knife_cd > 0.0:
            self.knife_cd = max(0.0, self.knife_cd - dt)
        if self.dig_state in ("digging", "undigging"):
            self.dig_t -= dt
            if self.dig_t <= 0.0:
                self.dig_state = "dug" if self.dig_state == "digging" else ""
                self.dig_t = 0.0
                world.emit("dug_in" if self.dig_state == "dug" else "dug_out",
                           pid=self.owner, id=self.id, x=self.x, y=self.y)
            return
        if self.dig_state == "dug":
            if not self.can_dig_here(world):
                self.dig_state, self.dig_t = "undigging", dg.dig_time   # rock / road: out
                return
            if self.hp < self.max_hp and self.still_t >= 0.5:
                self.hp = min(self.max_hp, self.hp + dg.regen * dt)     # self-regeneration
        if self.remote_id is not None:
            t = world.get(self.remote_id)
            if t is None or not t.alive:
                self.remote_id = None                                   # charge gone with it

    # neutral fortified ruins (section 22) --------------------------------------------
    def _update_garrison(self, world, dt: float) -> None:
        """Order ``garrison``: walk next to the ruin and get in."""
        st = world.site(self.garrison_site) if self.garrison_site is not None else None
        b = world.get(st["bid"]) if st is not None and st["bid"] is not None else None
        if st is None or (b is not None and b.owner != self.owner):
            self.garrison_site = None
            self.stop_moving()
            self.become_idle()
            return
        if point_rect_dist(self.x, self.y, *world.site_rect_px(st)) <= 1.4 * TILE:
            self.stop_moving()
            if not world.enter_site(self, st):
                world.emit("cannot_move", pid=self.owner, ids=[self.id], reason="It is full")
                self.garrison_site = None
                self.become_idle()
            return
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                world.emit("cannot_move", pid=self.owner, ids=[self.id],
                           reason="Cannot reach it")
                self.garrison_site = None
                self.tries = 0
                self.become_idle()
                return
            spot = world.site_spot(st, self)
            if spot is None:
                self.tries = MAX_BUILD_TRIES
                return
            self.set_goal(world, spot[0], spot[1])
            self.tries += 1
            return
        self.step_move(world, dt)

    # bulldozer mode change (builder <-> tanker) happens at the main building ------
    def _update_modechange(self, world, dt: float) -> None:
        """Order ``modechange``: walk next to the main building, then switch mode."""
        b = world.get(self.mode_bid) if self.mode_bid is not None else None
        if b is None or not b.alive or b.owner != self.owner or not b.complete:
            self.mode_bid = None
            self.stop_moving()
            self.become_idle()
            world.emit("cannot_move", pid=self.owner, ids=[self.id], reason="The main building is gone")
            return
        if point_rect_dist(self.x, self.y, *b.rect_px()) <= MODE_CHANGE_REACH * TILE:
            self.stop_moving()
            want, self.mode_bid = self.mode_want, None
            self.become_idle()
            ok, reason = world.can_set_tanker(self.id, want)
            if ok:
                world.apply_tanker(self, want)
            else:
                world.emit("cannot_build", pid=self.owner, reason=reason)
            return
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                world.emit("cannot_move", pid=self.owner, ids=[self.id], reason="Cannot reach it")
                self.mode_bid = None
                self.tries = 0
                self.become_idle()
                return
            bx0, by0, bx1, by1 = b.rect_px()
            self.set_goal(world, (bx0 + bx1) / 2, by1 + TILE)
            self.tries += 1
            return
        self.step_move(world, dt)

    # uranium (section 46) ---------------------------------------------------------
    def _update_take_uranium(self, world, dt: float) -> None:
        """Order ``take_uranium``: drive next to the nuclear plant (or the
        dropped crate), load for URANIUM_LOAD_TIME (URANIUM_PICKUP_TIME) s,
        then deliver it by itself."""
        ok, reason = world.can_take_uranium(self, self.uranium_site, self.uranium_drop)
        if not ok:
            world.emit("cannot_move", pid=self.owner, ids=[self.id], reason=reason)
            self.uranium_site = self.uranium_drop = None
            self.uranium_t = 0.0
            self.stop_moving()
            self.become_idle()
            return
        if world.uranium_reach(self):
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            if self.uranium_t <= 0.0:
                world.emit("uranium_loading", pid=self.owner, id=self.id,
                           site=self.uranium_site, drop=self.uranium_drop, x=self.x, y=self.y)
            self.uranium_t += dt
            need = data.URANIUM_PICKUP_TIME if self.uranium_drop is not None \
                else data.URANIUM_LOAD_TIME
            if self.uranium_t >= need - 1e-9:
                world.load_uranium(self)
            return
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                world.emit("cannot_move", pid=self.owner, ids=[self.id],
                           reason="Cannot reach it")
                self.uranium_site = self.uranium_drop = None
                self.uranium_t = 0.0
                self.tries = 0
                self.become_idle()
                return
            spot = world.uranium_spot(self)
            self.tries += 1
            if spot is None:
                self.tries = MAX_BUILD_TRIES
                return
            self.set_goal(world, spot[0], spot[1])
            return
        self.step_move(world, dt)

    def _update_deliver_uranium(self, world, dt: float) -> None:
        """Order ``deliver_uranium``: drive to the own main building / power
        plant (another one if it is lost) and hand the load over there."""
        b = world.get(self.uranium_bid) if self.uranium_bid is not None else None
        if not self.uranium:
            self.uranium_bid = None
            self.stop_moving()
            self.become_idle()
            return
        if not world.uranium_target_ok(b, self.owner):
            b = world.uranium_target(self)
            self.stop_moving()
            self.tries = 0
            if b is None:
                self.uranium_bid = None
                self.become_idle()
                world.emit("cannot_move", pid=self.owner, ids=[self.id],
                           reason="Needs a main building or power plant")
                return
            self.uranium_bid = b.id
        if point_rect_dist(self.x, self.y, *b.rect_px()) <= data.URANIUM_REACH * TILE:
            self.stop_moving()
            self.become_idle()
            world.deliver_uranium(self, b)
            return
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                world.emit("cannot_move", pid=self.owner, ids=[self.id], reason="Cannot reach it")
                self.uranium_bid = None
                self.tries = 0
                self.become_idle()
                return
            spot = world.build_spot(b, self, self.tries)
            self.tries += 1
            self.set_goal(world, spot[0], spot[1])
            return
        self.step_move(world, dt)

    # knife rush ------------------------------------------------------------------
    def knife_victims(self, world) -> list:
        """Visible enemy infantry within the rush radius, nearest first."""
        kd = self.defn.knife
        if kd is None:
            return []
        out = []
        r = kd.radius * TILE
        for e in world.entities_in_radius(self.x, self.y, r):
            if (e.kind == "unit" and e.alive and e.is_infantry
                    and world.hostile(e.owner, self.owner)
                    and e.carried_by is None and world.is_visible_to(e, self.owner)):
                out.append((math.hypot(e.x - self.x, e.y - self.y), e.id, e))
        out.sort(key=lambda v: (v[0], v[1]))
        return [v[2] for v in out]

    def start_knife(self, world) -> bool:
        kd = self.defn.knife
        if kd is None or self.knife_cd > 0.0 or self.dig_state in ("digging", "undigging"):
            return False
        if not self.knife_victims(world):
            world.emit("cannot_knife", pid=self.owner, id=self.id, reason="No soldiers nearby")
            return False
        self.clear_orders(world)
        if self.dig_state == "dug":
            self.dig_state = ""                 # springs out of the sand at once
        self.order = "knife"
        self.knife_left = kd.count
        self.knife_cd = kd.cooldown
        self.knife_id = None
        self.knife_repath = 0.0
        world.emit("knife_rush", pid=self.owner, id=self.id, x=self.x, y=self.y)
        return True

    def _end_knife(self, world) -> None:
        kd = self.defn.knife
        self.knife_id = None
        self.knife_left = 0
        self.stop_moving()
        self.reveal(kd.reveal if kd is not None else 3.0)
        self.become_idle()

    def _update_knife(self, world, dt: float) -> None:
        if self.knife_left <= 0:
            self._end_knife(world)
            return
        t = world.get(self.knife_id) if self.knife_id is not None else None
        if t is None or not t.alive or world.allied(t.owner, self.owner):
            vict = self.knife_victims(world)
            if not vict:
                self._end_knife(world)
                return
            t = vict[0]
            self.knife_id = t.id
            self.goal = None
            self.knife_repath = 0.0
        dist = math.hypot(t.x - self.x, t.y - self.y)
        self.angle = math.atan2(t.y - self.y, t.x - self.x)
        if dist <= 1.0 * TILE:
            self.stop_moving()
            self.last_fire = world.time
            world.kill(t, self.owner, self.id)
            world.emit("knife_kill", pid=self.owner, id=self.id, target=t.id, x=t.x, y=t.y)
            self.knife_left -= 1
            self.knife_id = None
            return
        self.knife_repath -= dt
        if self.knife_repath <= 0.0 or (self.goal is None and not self.path_pending):
            self.knife_repath = 0.4
            self.set_goal(world, t.x, t.y)
        self.step_move(world, dt)

    # remote charge -----------------------------------------------------------------
    def _update_remote_plant(self, world, dt: float) -> None:
        rc = self.defn.remote_charge
        t = world.get(self.remote_target) if self.remote_target is not None else None
        if (rc is None or t is None or not t.alive or t.kind != "unit"
                or not world.is_visible_to(t, self.owner)):
            self.remote_target = None
            self.remote_t = 0.0
            self.stop_moving()
            self.become_idle()
            return
        dist = math.hypot(t.x - self.x, t.y - self.y)
        if dist <= rc.reach_px + t.radius:
            self.stop_moving()
            self.angle = math.atan2(t.y - self.y, t.x - self.x)
            self.remote_t += dt
            self.last_fire = world.time
            if self.remote_t >= rc.plant_time:
                self.remote_id = t.id               # only one at a time: replaces the old
                self.remote_target = None
                self.remote_t = 0.0
                world.emit("remote_charge_set", pid=self.owner, id=self.id, target=t.id,
                           x=t.x, y=t.y)
                self.become_idle()
            return
        self.remote_t = 0.0
        self.knife_repath -= dt
        if self.knife_repath <= 0.0 or (self.goal is None and not self.path_pending):
            self.knife_repath = 0.4
            self.set_goal(world, t.x, t.y)
        self.step_move(world, dt)

    def detonate_remote(self, world) -> bool:
        """Set off the remote charge if the vehicle is within range."""
        rc = self.defn.remote_charge
        t = world.get(self.remote_id) if self.remote_id is not None else None
        if rc is None or t is None or not t.alive:
            self.remote_id = None
            return False
        if math.hypot(t.x - self.x, t.y - self.y) > rc.range_px:
            world.emit("cannot_detonate", pid=self.owner, id=self.id, reason="Out of range")
            return False
        self.remote_id = None
        world.remote_blast(self, t)
        self.reveal(3.0)
        return True

    def _update_sabotage(self, world, dt: float) -> None:
        """Walk next to an enemy building and plant a charge for
        ``SabotageDef.plant_time`` s; leaving its reach loses the progress."""
        sd = self.defn.sabotage
        b = world.get(self.sabotage_id) if self.sabotage_id is not None else None
        if (sd is None or b is None or b.kind != "building" or not b.alive
                or world.allied(b.owner, self.owner)):
            self.sabotage_id = None
            self.sabotage_t = 0.0
            self.stop_moving()
            self.become_idle()
            return
        dist = point_rect_dist(self.x, self.y, *b.rect_px())
        if dist <= sd.reach_px:
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            self.tries = 0
            self.angle = math.atan2(b.y - self.y, b.x - self.x)
            if self.sabotage_t <= 0.0:
                world.emit("sabotage_started", pid=self.owner, id=self.id, building=b.id,
                           role=b.role, owner=b.owner, x=self.x, y=self.y)
            self.sabotage_t += dt
            self.last_fire = world.time
            if self.sabotage_t >= sd.plant_time:
                if sd.fuse > 0.0:
                    world.plant_charge(self, b)     # timed charge: it may leave now
                else:
                    world.detonate(self, b)
                self.sabotage_id = None
                self.sabotage_t = 0.0
                self.become_idle()
            return
        self.sabotage_t = 0.0        # moved away: the charge is lost
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                world.emit("cannot_build", pid=self.owner, reason="Building unreachable")
                self.sabotage_id = None
                self.tries = 0
                self.become_idle()
                return
            sx, sy = world.build_spot(b, self, self.tries)
            self.set_goal(world, sx, sy)
            self.tries += 1
            return
        self.step_move(world, dt)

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
        if st in ("to_field", "scooping"):
            self._update_scoop(world, dt, cap)
            return
        if st in ("to_wreck", "salvaging"):
            self._update_salvage(world, dt, cap)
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
            if (ref is None or not ref.alive or not ref.complete or ref.owner != self.owner
                    or not ref.enabled):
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

    def _update_scoop(self, world, dt: float, cap: float) -> None:
        """Direct field harvesting (section 14): drive to ``scoop_pos`` on
        the shallow field ``field_id`` and load oil there at half the rig
        rate until full (or the surface oil is gone)."""
        field = world.oil_field(self.field_id)
        if field is None or not world.field_scoopable(field.id, self):
            # deep / surface oil used up / a rig was put on it
            self.stop_moving()
            self.scoop_pos = None
            if self.cargo > 0:
                self._go_refinery(world)
            else:
                world.harvester_seek_work(self)
            return
        if self.scoop_pos is None:
            self.scoop_pos = world.field_spot(self, field)
            if self.scoop_pos is None:
                world.harvester_seek_work(self)
                return
        if self.field_auto:
            # a rig beats the slow scooping: look for one now and then
            self.wait_t += dt
            if self.wait_t >= HARVESTER_IDLE_SEEK:
                self.wait_t = 0.0
                rig = world.rig_for(self)
                if rig is not None:
                    self.harvest_rig(world, rig)
                    return
        sx, sy = self.scoop_pos
        if self.harvest_state == "scooping":
            world.scoop_field(self, field, dt)
            self.anim += dt
            if self.cargo >= cap - 1e-6:
                self.cargo = float(cap)
                self._go_refinery(world)
            return
        dist = math.hypot(sx - self.x, sy - self.y)
        on_field = world.field_at_px(self.x, self.y) is field
        if dist <= DOCK_EPS or (on_field and self.goal is None and not self.path_pending):
            # there (or stopped somewhere on the field): start scooping
            self.stop_moving()
            self.harvest_state = "scooping"
            self.tries = 0
            return
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                # cannot get onto the field: look for other work
                self.tries = 0
                self.scoop_pos = None
                world.harvester_seek_work(self)
                return
            self.tries += 1
            self.set_goal(world, sx, sy)
        self.step_move(world, dt)

    def salvage(self, world, wreck: dict) -> None:
        """Section 132: a Scavenger drives to ``wreck`` and pumps its oil out."""
        self.release_dock(world)
        self.target_id = None
        self.move_queue = []
        self.order = "harvest"
        self.rig_id = self.field_id = self.scoop_pos = None
        self.field_auto = False
        self.wait_t = 0.0
        self.tries = 0
        if self.cargo >= self.defn.cargo_capacity - 1e-6:
            self._go_refinery(world)
            return
        self.refinery_id = None
        self.wreck_id = wreck["id"]
        self.salvage_pos = (wreck["x"], wreck["y"])
        self.harvest_state = "to_wreck"
        self.set_goal(world, wreck["x"], wreck["y"])

    def _update_salvage(self, world, dt: float, cap: float) -> None:
        wr = world.wreck(self.wreck_id)
        if wr is None or self.cargo >= cap - 1e-6:      # empty, burnt out, or the tank is full
            self.stop_moving()
            self.wreck_id = None
            world.harvester_seek_work(self)
            return
        if math.hypot(wr["x"] - self.x, wr["y"] - self.y) <= data.SALVAGE_REACH * TILE + self.radius:
            if self.harvest_state != "salvaging":
                self.stop_moving()
                self.harvest_state = "salvaging"
                world.emit("salvage", pid=self.owner, id=self.id, x=wr["x"], y=wr["y"])
            self.anim += dt
            world.take_wreck_oil(self, wr, dt)
            return
        self.harvest_state = "to_wreck"
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                wr["no"].append(self.id)            # it cannot get there: another one
                self.wreck_id = None
                world.harvester_seek_work(self)
                return
            self.tries += 1
            self.set_goal(world, wr["x"], wr["y"])
        self.step_move(world, dt)

    def harvest_field(self, world, field, auto: bool = False) -> None:
        """Start (or redirect) the harvest cycle scooping the shallow oil
        field ``field`` directly (section 14).  ``auto``: picked by
        ``World.harvester_seek_work`` (no rig available) - the harvester
        moves on to a rig once there is one.  Offshore fields (section 48:
        naval units later) are ignored."""
        if getattr(field, "offshore", False):
            return
        self.release_dock(world)
        self.target_id = None
        self.build_id = None
        self.heal_id = None
        self.move_queue = []
        self.order = "harvest"
        self.rig_id = None
        self.field_id = field.id
        self.field_auto = bool(auto)
        self.wait_t = 0.0
        self.tries = 0
        if self.cargo >= self.defn.cargo_capacity - 1e-6:
            self._go_refinery(world)
            return
        self.refinery_id = None
        self.scoop_pos = world.field_spot(self, field)
        self.harvest_state = "to_field"
        self.stop_moving()
        if self.scoop_pos is not None:
            self.set_goal(world, *self.scoop_pos)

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
            self.tries = 0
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
                if next_state == "loading" and self.tanker:
                    pass                    # (it has no other work: it keeps its place)
                elif next_state == "loading":
                    world.harvester_seek_work(self, exclude=b.id)
                else:
                    self._go_refinery(world, exclude=b.id)
            return
        self.harvest_state = "to_rig" if next_state == "loading" else "to_refinery"
        if self.goal is None and not self.path_pending:
            if self.tries >= MAX_BUILD_TRIES:
                # cannot get there (e.g. a fallen bridge, section 32): other work
                self.tries = 0
                if next_state == "loading":
                    world.harvester_seek_work(self, exclude=b.id)
                else:
                    self._go_refinery(world, exclude=b.id)
                return
            self.tries += 1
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
        self.tries = 0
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
            mult = world.income_mult(self.owner)
            amt = min(amt, world.oil_room(self.owner) / max(mult, 1e-6))
            if amt <= 1e-6:
                # the storage is full: wait at the dock (build a reservoir or spend)
                if self.wait_t <= 0.0:
                    world.emit("storage_full", pid=self.owner, id=self.id)
                self.wait_t = 5.0 if self.wait_t <= 0.0 else self.wait_t - dt
                return
            self.cargo -= amt
            self.delivered += world.deliver_oil(self.owner, amt)
        if self.cargo <= 1e-6:
            self.cargo = 0.0
            world.emit("oil_delivered", pid=self.owner, amount=round(self.delivered, 1))
            self.delivered = 0.0
            self.release_dock(world)
            self.refinery_id = None
            if (self.field_id is not None and not self.field_auto
                    and world.field_scoopable(self.field_id, self)):
                self.harvest_field(world, world.oil_field(self.field_id))   # back to the field
                return
            if self.field_id is not None:
                self.field_id = None
                world.harvester_seek_work(self)     # a rig if there is one, else a field
                return
            self.field_id = None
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
        self.field_id = None
        self.scoop_pos = None
        self.field_auto = False
        self.wait_t = 0.0
        self.tries = 0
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
        self.tries = 0
        self.set_goal(world, *refinery.dock)

    # -- pads (repair station, heliport) ---------------------------------------
    def _dock_on(self, world, b, dt: float) -> str:
        """Claim ``b``'s pad (one unit at a time) and move onto its centre.

        Returns ``"docked"`` once on the pad centre, ``"waiting"`` while
        another unit holds the pad (we wait within ``PAD_CLAIM_PX``) and
        ``"moving"`` otherwise.
        """
        px, py = b.pad_point()
        dist = math.hypot(px - self.x, py - self.y)
        air = self.is_air
        if self.dock_id == b.id:
            if dist <= DOCK_EPS:
                if self.goal is not None or self.path_pending:
                    self.stop_moving()
                self.x, self.y = px, py
                return "docked"
            if self.goal is None and not self.path_pending:
                if air or dist < TILE * 1.5:
                    self.goal = (px, py)
                    self.path = [(px, py)]
                    self.moving = True
                else:
                    self.set_goal(world, px, py)
            if self.step_move(world, dt) and math.hypot(px - self.x, py - self.y) > DOCK_EPS:
                if math.hypot(px - self.x, py - self.y) < TILE:
                    self.x, self.y = px, py
            return "moving"
        if dist <= PAD_CLAIM_PX:
            if world.dock_free(b, self):
                b.docked_id = self.id
                self.dock_id = b.id
                if not air:
                    world.clear_pad(b, self)
                self.goal = (px, py)
                self.path = [(px, py)]
                self.moving = True
                self.path_pending = False
                return "moving"
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            return "waiting"
        if self.goal is None and not self.path_pending:
            self.set_goal(world, px, py)
        self.step_move(world, dt)
        return "moving"

    def _leave_pad(self, world, b, back: Optional[Tuple[float, float]]) -> None:
        """Done on a pad: drive back to ``back`` or just off the pad."""
        self.release_dock(world)
        self._clear_ability_orders()
        if back is None:
            back = world.pad_exit(b, self)
        self.order = "move"
        self.set_goal(world, *back)

    # -- repair station --------------------------------------------------------
    def _update_repair(self, world, dt: float, scan: bool) -> None:
        st = world.get(self.repair_id) if self.repair_id is not None else None
        if not world.repair_usable(st, self):
            self.release_dock(world)
            self._clear_ability_orders()
            self.stop_moving()
            self.become_idle()
            return
        sound = self.hp >= self.max_hp - 1e-6
        mines = self.wants_land_mines   # (section 132: a Minelayer also loads mines here)
        full = sound and not mines
        hold = self.storm_grounded      # sandstorm: it never leaves the pad (section 27)
        if hold and self.dock_id != st.id:
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            return
        if full and not self.repair_park:
            if hold:
                self.repair_state = "parked"
                return
            self._finish_repair(world, st)
            return
        # out of oil for a while: give up instead of blocking the pad / queue
        if full or world.players[self.owner].oil > (
                data.LAND_MINE_RELOAD_COST - 1e-6 if sound else 1e-9):
            self.wait_t = 0.0
        else:
            self.wait_t += dt
            if self.wait_t > REPAIR_NO_OIL_PATIENCE and not hold:
                self.wait_t = 0.0
                world.emit("repair_aborted", pid=self.owner, id=self.id, station=st.id,
                           x=self.x, y=self.y)
                back = self.repair_return
                if self.dock_id != st.id and back is None:
                    # not on the pad: just stay where we are
                    self.release_dock(world)
                    self._clear_ability_orders()
                    self.stop_moving()
                    self.become_idle()
                else:
                    self._leave_pad(world, st, back)
                return
        res = self._dock_on(world, st, dt)
        if res != "docked":
            self.repair_state = "waiting" if res == "waiting" else "to_station"
            self._turret_targets(world, scan)
            return
        if sound and mines:
            self._load_land_mines(world, dt)
            return
        if full:
            # parked on the pad (it can be sold here); makes room for others
            self.repair_state = "parked"
            self._turret_targets(world, scan)
            if scan and not hold and world.pad_wanted(st, self):
                self._leave_pad(world, st, None)
            return
        if self.repair_state not in ("repairing", "no_oil", "no_power"):
            world.emit("repair_started", pid=self.owner, id=self.id, station=st.id,
                       x=self.x, y=self.y)
        if world.repair_step(st, self, dt):
            self.repair_state = "no_power" if world.players[self.owner].low_power else "repairing"
        else:
            if self.repair_state != "no_oil":
                world.emit("insufficient_oil", pid=self.owner)
            self.repair_state = "no_oil"
        self._turret_targets(world, scan)
        if self.hp >= self.max_hp - 1e-6:
            if self.repair_park:
                self.hp = self.max_hp
                world.emit("repair_finished", pid=self.owner, id=self.id, station=st.id,
                           x=self.x, y=self.y)
                self.repair_state = "parked"
            elif mines:
                self.hp = self.max_hp       # (repaired: now the mines)
            elif hold:
                self.hp = self.max_hp       # done: it leaves once the storm is over
                self.repair_state = "parked"
            else:
                self._finish_repair(world, st)

    def _load_land_mines(self, world, dt: float) -> None:
        """Section 132: on the pad the crew loads a mine every ``LAND_MINE_RELOAD_TIME`` s
        for ``LAND_MINE_RELOAD_COST`` oil (slower without power; it waits for the oil)."""
        p = world.players[self.owner]
        self.repair_state = "loading_mines"
        self.mine_rl = min(data.LAND_MINE_RELOAD_TIME, self.mine_rl + dt * (
            data.LOW_POWER_RESUPPLY_FACTOR if p.low_power else 1.0))
        if self.mine_rl < data.LAND_MINE_RELOAD_TIME:
            return
        if p.oil < data.LAND_MINE_RELOAD_COST:
            self.repair_state = "no_oil"
            return
        p.oil -= data.LAND_MINE_RELOAD_COST
        self.mine_rl = 0.0
        self.mines += 1
        if not self.wants_land_mines:
            world.emit("reloaded", pid=self.owner, id=self.id, ability="land_mines",
                       x=self.x, y=self.y)

    def _finish_repair(self, world, st) -> None:
        self.hp = self.max_hp
        world.emit("repair_finished", pid=self.owner, id=self.id, station=st.id,
                   x=self.x, y=self.y)
        self._leave_pad(world, st, self.repair_return)

    # -- rocket truck salvo ----------------------------------------------------
    def _update_salvo(self, world, dt: float, scan: bool = False) -> None:
        sd = self.defn.salvo
        if sd is None or self.salvo_target is None or (
                self.salvo_left <= 0 or (self.salvo_left >= sd.count
                                         and self.salvo_cooldown > 0.0)):
            self._clear_ability_orders()
            self.stop_moving()
            self.become_idle()
            return
        tx, ty = self.salvo_target
        dist = math.hypot(tx - self.x, ty - self.y)
        if dist > sd.range_px:
            # out of range: drive toward the area until it is in range
            if self.goal is None and not self.path_pending:
                if self.tries >= MAX_REPATHS:
                    self._clear_ability_orders()
                    self.tries = 0
                    self.become_idle()
                    return
                self.tries += 1
                self.set_goal(world, tx, ty)
            self.step_move(world, dt)
            self._turret_targets(world, scan)    # the guided rockets fire on the way
            return
        if self.goal is not None or self.path_pending:
            self.stop_moving()
        self.tries = 0
        self.target_id = None
        desired = math.atan2(ty - self.y, tx - self.x)
        if self.has_turret:
            rate = max(4.0, self.defn.turn_rate * 1.6)
            self.turret_angle = turn_toward(self.turret_angle, desired, rate * dt)
            aligned = abs(angdiff(self.turret_angle, desired)) < 0.15
        else:
            self.angle = turn_toward(self.angle, desired, self.defn.turn_rate * dt)
            aligned = abs(angdiff(self.angle, desired)) < 0.15
        self.salvo_t -= dt
        if not aligned or self.salvo_t > 0.0:
            return
        if self.salvo_left >= sd.count:
            # the first rocket starts the reload: an interrupted salvo is spent
            self.salvo_cooldown = sd.reload
            world.emit("salvo", pid=self.owner, id=self.id, x=self.x, y=self.y, tx=tx, ty=ty,
                       count=sd.count, radius=world.salvo_scatter_px(sd))
        world.fire_salvo_rocket(self, tx, ty)
        self.salvo_left -= 1
        self.salvo_t = sd.interval
        self.last_fire = world.time
        if self.salvo_left <= 0:
            self._clear_ability_orders()
            self.become_idle()

    # -- heavy helicopter: bomber --------------------------------------------
    def _update_bomb(self, world, dt: float) -> None:
        bd = self.defn.bomb_load
        if (bd is None or self.heli_mode != "bomber" or self.carried is not None
                or self.bomb_target is None):
            self._clear_ability_orders()
            self.stop_moving()
            self.become_idle()
            return
        if self.bomb_phase != "run":
            if self.bombs <= 0:
                self._go_rearm(world)
                return
            if self.bomb_target_id is not None and world.get(self.bomb_target_id) is None:
                # the target was destroyed before the run started: keep the bombs
                self._clear_ability_orders()
                self.stop_moving()
                self.become_idle()
                return
            self._bomb_approach(world, bd)
            if self.bomb_phase != "run":
                self.step_move(world, dt)
                return
        self._bomb_run(world, bd, dt)

    def _bomb_approach(self, world, bd) -> None:
        """Fly toward the target; commit to the line once far enough out."""
        t = world.get(self.bomb_target_id) if self.bomb_target_id is not None else None
        if t is not None and world.is_visible_to(t, self.owner):
            self.bomb_target = (t.x, t.y)
        px, py = self.bomb_target
        n = self.bombs
        half = (n - 1) / 2.0 * bd.spacing_px
        lead = half + data.BOMB_LEAD_PX + TILE * 0.5
        dx, dy = px - self.x, py - self.y
        dist = math.hypot(dx, dy)
        if dist > lead + BOMB_COMMIT_PX:
            # still far out: home in on the (possibly moving) target
            self.bomb_dir = math.atan2(dy, dx)
            if self.goal is None or math.hypot(self.goal[0] - px, self.goal[1] - py) > 8.0:
                self.set_goal(world, px, py)
            return
        if dist >= lead:
            # on the line toward the target, behind the first drop point: go
            self.bomb_dir = math.atan2(dy, dx)
            self.bomb_phase = "run"
            self.bomb_n = n
            self.bomb_i = 0
            cx, cy = math.cos(self.bomb_dir), math.sin(self.bomb_dir)
            # near the map edge the line slides back so that every bomb lands
            # on its own point inside the map
            px, py = world.fit_bomb_line(px, py, self.bomb_dir, half, BOMB_OVERSHOOT_PX)
            self.bomb_target = (px, py)
            ex, ey = world.clamp_point(px + cx * (half + BOMB_OVERSHOOT_PX),
                                       py + cy * (half + BOMB_OVERSHOOT_PX))
            self.goal = (ex, ey)
            self.path = [(ex, ey)]
            self.moving = True
            self.path_pending = False
            return
        # too close to line up: fly out to an entry point behind the target
        cx, cy = math.cos(self.bomb_dir), math.sin(self.bomb_dir)
        ex, ey = world.clamp_point(px - cx * (lead + TILE), py - cy * (lead + TILE))
        if self.goal is None or math.hypot(self.goal[0] - ex, self.goal[1] - ey) > 4.0:
            self.set_goal(world, ex, ey)

    def _bomb_run(self, world, bd, dt: float) -> None:
        px, py = self.bomb_target
        cx, cy = math.cos(self.bomb_dir), math.sin(self.bomb_dir)
        sp = bd.spacing_px
        n = self.bomb_n
        half = (n - 1) / 2.0 * sp
        done = self.step_move(world, dt)
        s = (self.x - px) * cx + (self.y - py) * cy     # progress along the line
        while self.bomb_i < n and self.bombs > 0:
            si = -half + self.bomb_i * sp
            if s < si - data.BOMB_LEAD_PX and not done:
                break
            world.drop_bomb(self, px + cx * si, py + cy * si, self.bomb_i, n)
            self.bomb_i += 1
            self.bombs -= 1
        if self.bomb_i >= n or self.bombs <= 0:
            # load spent: fly home to reload
            self._go_rearm(world)

    def _go_rearm(self, world) -> None:
        """Load spent: reload at the nearest heliport, or - with none left -
        fly back to where the run was ordered from and wait there."""
        home = self.bomb_origin or world.base_point(self.owner, self.x, self.y)
        self._clear_ability_orders()
        if not world.start_rearm(self):
            world.hold_no_pad(self, home, notify=True)

    # -- helicopters: land / rearm on a heliport (one landing slot each) --------
    def _update_rearm(self, world, dt: float, scan: bool = False) -> None:
        """Orders ``"rearm"`` and ``"land"``: fly to a heliport, wait for its
        landing slot (hovering beside the pad), land and reload ammunition,
        bombs and the scanner box.  ``"rearm"`` lifts off when done (back to
        ``rearm_return`` or just beside the pad); ``"land"`` stays landed
        until ordered away or another helicopter waits for the pad."""
        if self.order == "land" and self.rearm_state == "field":
            self._update_field_land(world, dt, scan)
            return
        stay = self.order == "land"
        #: sandstorm (section 27): it reloads on the pad but never leaves it
        hold = self.storm_grounded
        pad = world.get(self.rearm_id) if self.rearm_id is not None else None
        on_pad = pad is not None and self.dock_id == pad.id
        if hold and not (on_pad and world.rearm_pad_usable(pad, self.owner)):
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            return
        if not stay and not on_pad and not self.needs_rearm(world):
            # nothing (left) to reload
            self.release_dock(world)
            back = self.rearm_return
            self._clear_ability_orders()
            self.stop_moving()
            self.become_idle()
            if back is not None:
                self.order = "move"
                self.set_goal(world, *back)
            return
        if not world.rearm_pad_usable(pad, self.owner):
            self.release_dock(world)
            self.reload = 0.0
            self.rearm_id = None
            no_pad = self.rearm_state == "no_pad"
            if no_pad and (self.goal is not None or self.path_pending):
                self.step_move(world, dt)       # flying back home to wait there
            elif not no_pad and self.goal is not None:
                self.stop_moving()
            self._fire_at_will(world, scan, dt)
            self.wait_t -= dt
            if self.wait_t > 0.0 and no_pad:
                return
            self.wait_t = 1.0
            pad = world.nearest_rearm_pad(self.owner, self.x, self.y, self)
            if pad is None:
                # no heliport: wait (hover) and look again every second
                self.rearm_state = "no_pad"
                return
            self.stop_moving()
            self.rearm_id = pad.id
        elif scan and not on_pad and not world.pad_open(pad, self):
            # section 85: its pad is taken - a free one nearby is as good
            other = world.free_pad_near(pad, self, self.x, self.y)
            if other is not None:
                if self.id in pad.pad_queue:
                    pad.pad_queue.remove(self.id)
                self.stop_moving()
                self.rearm_id = other.id
                self.rearm_state = "to_pad"
                pad = other
        res = self._land_on(world, pad, dt)
        if res != "docked":
            self.rearm_state = "waiting" if res == "waiting" else "to_pad"
            self._fire_at_will(world, scan, dt)
            return
        if self.rearm_state not in ("reloading", "landed"):
            # touch-down: the scanner box is loaded at once
            self.rearm_state = "reloading"
            self.reload = 0.0
            world.emit("landed", pid=self.owner, id=self.id, pad=pad.id, x=self.x, y=self.y)
            n = self.scanner_max(world)
            if self.scanners < n:
                self.scanners = n
                world.emit("reloaded", pid=self.owner, id=self.id, ability="scanner",
                           x=self.x, y=self.y)
        self._fire_at_will(world, scan, dt)
        if self.z > self.target_altitude() + 0.5:
            return      # still sinking onto the pad
        # section 97: the airfield's crew repairs a helicopter too, for oil
        mending = gunship.is_airfield(pad) and gunship.repair_helicopter(self, world, dt)
        if self.rearm_state == "reloading":
            t = world.rearm_time(self)
            if t > 0.0:
                f = (data.LOW_POWER_RESUPPLY_FACTOR     # (a neutral airport needs no power)
                     if pad.defn.power < 0 and world.players[self.owner].low_power else 1.0)
                self.reload = min(1.0, self.reload + dt / t * f)
                if self.reload < 1.0:
                    return
                self._reloaded(world)
            if (not stay and not hold and (mending or world.airport_repairs(pad, self))
                    and not world.pad_queue_waiting(pad, self)):
                self.reload = 1.0
                return          # a held airport repairs it: it stays until whole (section 46)
            if not stay and not hold:
                self._leave_pad(world, pad, self.rearm_return)
                return
            self.rearm_state = "landed"
            self.reload = 1.0
        if hold:
            return
        if not stay:
            # reloaded while a sandstorm held it here: off it goes now
            self._leave_pad(world, pad, self.rearm_return)
            return
        if scan and not world.storm_imminent() and world.pad_queue_waiting(pad, self):
            # parked on the pad, but another helicopter wants to land: make room
            # (not with a sandstorm coming: it stays to sit the storm out)
            self._leave_pad(world, pad, None)

    def _update_field_land(self, world, dt: float, scan: bool) -> None:
        """Order ``"land"`` on open ground (section 36): fly to ``land_pos``, set
        down there and stay (a ground target, safe from a sandstorm's forced
        landing) until ordered away.  Nothing is reloaded: that needs a pad."""
        if self.land_pos is None:
            self.become_idle()
            return
        lx, ly = self.land_pos
        if not self.field_landed:
            if self.storm_grounded:
                if self.goal is not None or self.path_pending:
                    self.stop_moving()
                return
            if math.hypot(lx - self.x, ly - self.y) > 4.0:
                if self.goal is None or math.hypot(self.goal[0] - lx, self.goal[1] - ly) > 1.0:
                    self.set_goal(world, lx, ly)
                self.step_move(world, dt)
                self._fire_at_will(world, scan, dt)
                return
            self.stop_moving()
            self.x, self.y = lx, ly
            self.field_landed = True
            world.emit("landed", pid=self.owner, id=self.id, x=self.x, y=self.y, pad=None,
                       field=True, loading=False)
            return
        self._fire_at_will(world, scan, dt)

    def _reloaded(self, world) -> None:
        """Reload finished on the pad: full ammunition and bombs (events)."""
        if (self.ammo_max > 0 and self.ammo < self.ammo_max) or \
                self.missiles < self.missiles_max:
            self.ammo = self.ammo_max
            self.missiles = self.missiles_max
            world.emit("reloaded", pid=self.owner, id=self.id, ability="ammo",
                       x=self.x, y=self.y)
        bl = self.defn.bomb_load
        if bl is not None and self.heli_mode == "bomber" and self.bombs < bl.count:
            self.bombs = bl.count
            world.emit("reloaded", pid=self.owner, id=self.id, ability="bomb",
                       x=self.x, y=self.y)

    def _land_on(self, world, pad, dt: float) -> str:
        """Approach heliport ``pad`` and land on its single landing slot.

        Returns ``"docked"`` once over the pad centre (holding the slot),
        ``"waiting"`` while queued in ``pad.pad_queue`` (hovering beside the
        pad) and ``"moving"`` otherwise.
        """
        px, py = pad.pad_point_for(self)
        dist = math.hypot(px - self.x, py - self.y)
        if self.dock_id == pad.id:
            if dist <= DOCK_EPS:
                if self.goal is not None:
                    self.stop_moving()
                self.x, self.y = px, py
                return "docked"
            if self.goal is None or math.hypot(self.goal[0] - px, self.goal[1] - py) > 1.0:
                self.set_goal(world, px, py)
            self.step_move(world, dt)
            return "moving"
        if dist <= LAND_CLAIM_PX:
            q = world.pad_queue_clean(pad)
            if world.dock_free(pad, self) and (not q or q[0] == self.id):
                if self.id in q:
                    q.remove(self.id)
                world.claim_pad(pad, self)
                self.dock_id = pad.id
                px, py = pad.pad_point_for(self)
                self.set_goal(world, px, py)
                return "moving"
            if self.id not in q:
                q.append(self.id)
            hx, hy = world.pad_hover_spot(pad, self)
            if math.hypot(hx - self.x, hy - self.y) > 4.0:
                if self.goal is None or math.hypot(self.goal[0] - hx, self.goal[1] - hy) > 4.0:
                    self.set_goal(world, hx, hy)
                self.step_move(world, dt)
            elif self.goal is not None:
                self.stop_moving()
            return "waiting"
        if self.goal is None or math.hypot(self.goal[0] - px, self.goal[1] - py) > 1.0:
            self.set_goal(world, px, py)
        self.step_move(world, dt)
        return "moving"

    def _fire_at_will(self, world, scan: bool, dt: float) -> None:
        """Shoot at enemies within range while busy with something else
        (helicopters landing, waiting for a pad or dropping a scanner); a
        hovering helicopter turns toward its target."""
        if not self.weapons or (self.ammo_max > 0 and self.ammo <= 0):
            self.target_id = None
            return
        t = world.get(self.target_id) if self.target_id is not None else None
        if t is not None and (not t.alive or world.allied(t.owner, self.owner)
                              or not self.can_attack(t)
                              or not world.is_visible_to(t, self.owner)
                              or gap(self, t) > self.reach_vs(world, t)):
            t = None
            self.target_id = None
        if scan and t is None:
            t = self.acquire(world)
            self.target_id = t.id if t is not None else None
            self.auto_target = t is not None
        if t is not None and not self.moving and not self.has_turret:
            desired = math.atan2(t.y - self.y, t.x - self.x)
            self.angle = turn_toward(self.angle, desired, self.defn.turn_rate * dt)

    # -- attack-move -----------------------------------------------------------
    def _update_attack_move(self, world, dt: float, scan: bool) -> None:
        """Move to ``attack_pos``, fighting visible enemies met on the way."""
        dest = self.attack_pos
        if dest is None:
            self.stop_moving()
            self.become_idle()
            return
        target = world.get(self.target_id) if self.target_id is not None else None
        if target is not None and (not target.alive or world.allied(target.owner, self.owner)
                                   or not self.can_attack(target)
                                   or not world.is_visible_to(target, self.owner)):
            target = None
        if self.ammo_max > 0 and self.ammo <= 0:
            target = None
        if target is None and self.target_id is not None:
            self.target_id = None
            self.chase_pos = None
            self.stop_moving()          # back on the route
        if scan and (self.ammo_max <= 0 or self.ammo > 0) and (
                target is None or gap(self, target) > self.range_vs(target)):
            t2 = world.find_target(self, self.max_range() * self.elev_top_mult()
                                   + CHASE_MARGIN_PX)
            if t2 is not None and t2 is not target:
                if target is None:
                    self.guard_pos = (self.x, self.y)   # leash anchor on the route
                target = t2
                self.target_id = t2.id
                self.auto_target = True
        if target is not None:
            self.tries = 0
            self._engage(world, target, dt, leash=True)
            if self.target_id is None:
                # out of the leash: forget it and continue along the route
                self.chase_pos = None
                self.stop_moving()
            return
        if self.goal is None and not self.path_pending:
            arrive = max(ATTACK_MOVE_ARRIVE_PX, self.radius * 2.5 + 12.0)
            if (math.hypot(dest[0] - self.x, dest[1] - self.y) <= arrive
                    or self.tries >= MAX_REPATHS):
                self.attack_pos = None
                self.tries = 0
                self.become_idle()
                return
            self.tries += 1
            self.set_goal(world, *dest)
        self.step_move(world, dt)

    # -- patrol ----------------------------------------------------------------
    def _update_patrol(self, world, dt: float, scan: bool) -> None:
        """Walk the patrol route in a loop, waiting ``PATROL_WAIT`` s at each
        point; visible enemies met on the way (or at a point) are fought
        like in attack-move, then the route goes on."""
        pts = self.patrol_pts
        if len(pts) < 2:
            self.stop_moving()
            self.become_idle()
            return
        target = world.get(self.target_id) if self.target_id is not None else None
        if target is not None and (not target.alive or world.allied(target.owner, self.owner)
                                   or not self.can_attack(target)
                                   or not world.is_visible_to(target, self.owner)):
            target = None
        if self.ammo_max > 0 and self.ammo <= 0:
            target = None
        if target is None and self.target_id is not None:
            self.target_id = None
            self.chase_pos = None
            self.stop_moving()          # back on the route
        if scan and (self.ammo_max <= 0 or self.ammo > 0) and (
                target is None or gap(self, target) > self.range_vs(target)):
            t2 = world.find_target(self, self.max_range() * self.elev_top_mult()
                                   + CHASE_MARGIN_PX)
            if t2 is not None and t2 is not target:
                if target is None:
                    self.guard_pos = (self.x, self.y)   # leash anchor on the route
                target = t2
                self.target_id = t2.id
                self.auto_target = True
        if target is not None:
            self.tries = 0
            self._engage(world, target, dt, leash=True)
            if self.target_id is None:
                self.chase_pos = None
                self.stop_moving()
            return
        if self.patrol_wait > 0.0:
            self.patrol_wait -= dt
            if self.patrol_wait <= 0.0:
                self.patrol_wait = 0.0
                self.patrol_i = (self.patrol_i + 1) % len(pts)
                self.tries = 0
            return
        dest = pts[self.patrol_i % len(pts)]
        if self.goal is None and not self.path_pending:
            arrive = max(ATTACK_MOVE_ARRIVE_PX, self.radius * 2.5 + 12.0)
            if (math.hypot(dest[0] - self.x, dest[1] - self.y) <= arrive
                    or self.tries >= MAX_REPATHS):
                self.stop_moving()
                self.patrol_wait = PATROL_WAIT      # wait here, then go on
                self.tries = 0
                return
            self.tries += 1
            self.set_goal(world, *dest)
        self.step_move(world, dt)

    # -- recon drop ------------------------------------------------------------
    def _update_drop_scanner(self, world, dt: float, scan: bool) -> None:
        """Fly to ``scanner_target`` (shooting what is in range) and drop the box."""
        tgt = self.scanner_target
        if tgt is None or self.scanners <= 0:
            self._clear_ability_orders()
            self.stop_moving()
            self.become_idle()
            return
        self._fire_at_will(world, scan, dt)
        if math.hypot(tgt[0] - self.x, tgt[1] - self.y) <= SCANNER_DROP_PX:
            self.stop_moving()
            world.drop_scanner(self, *tgt)
            self.scanner_target = None
            self.become_idle()
            return
        if self.goal is None or math.hypot(self.goal[0] - tgt[0], self.goal[1] - tgt[1]) > 1.0:
            self.set_goal(world, *tgt)
        self.step_move(world, dt)

    # -- heavy helicopter: transport (landing, section 13) -----------------------
    def _take_off(self) -> None:
        """Loading / unloading done: lift off and hover (idle)."""
        self._clear_ability_orders()
        self.stop_moving()
        self.become_idle()

    def _fly_and_land(self, world, dt: float) -> bool:
        """Fly to ``land_pos`` and land there.  True once landed (the state
        is then ``"loading"`` / ``"unloading"`` and the transport sits on the
        ground: a ground target)."""
        lx, ly = self.land_pos
        st = self.carry_state
        if st in ("to_unit", "to_drop", ""):
            if math.hypot(lx - self.x, ly - self.y) > 4.0:
                if self.goal is None or math.hypot(self.goal[0] - lx, self.goal[1] - ly) > 1.0:
                    self.set_goal(world, lx, ly)
                self.step_move(world, dt)
                return False
            self.stop_moving()
            self.x, self.y = lx, ly
            self.carry_state = "landing"
            self.cargo_t = 0.0
            return False
        if st == "landing":
            if self.z > self.target_altitude() + 0.5:
                return False
            self.carry_state = "loading" if self.order == "pickup" else "unloading"
            self.cargo_t = 0.0
            world.emit("landed", pid=self.owner, id=self.id, x=self.x, y=self.y, pad=None,
                       field=True, loading=self.order == "pickup")
        return True

    def _update_ground_pickup(self, world, dt: float, scan: bool) -> None:
        """Order ``pickup`` of a ground troop carrier (Patrol Jeep, section
        15): stand still while the infantry of ``load_ids`` walk over and get
        in (``World.board``); done when full, when everybody is in, or after
        ``BOARD_PATIENCE``.  It keeps shooting meanwhile."""
        cands = []
        for i in self.load_ids:
            e = world.get(i)
            if (e is None or not world.can_load(self, e) or e.order != "board"
                    or e.board_id != self.id):
                continue
            cands.append(e)
        self.load_ids = [e.id for e in cands]
        if not cands or self.cargo_room <= 0:
            self._take_off()
            return
        if self.goal is not None or self.path_pending:
            self.stop_moving()
        self.carry_state = "loading"
        self.cargo_t += dt
        self._fire_at_will(world, scan, dt)
        if self.cargo_t > data.BOARD_PATIENCE:
            self._take_off()

    def _update_pickup(self, world, dt: float, scan: bool = False) -> None:
        """Order ``pickup``: fly to a free spot next to the cargo, land, lift
        the vehicle / let the infantry board (``World.board``), take off."""
        if self.defn.boat_transport:
            self._update_boat_pickup(world, dt, scan)
            return
        if not self.defn.flying:
            self._update_ground_pickup(world, dt, scan)
            return
        if not self.load_ids and self.carry_target_id is not None:
            self.load_ids = [self.carry_target_id]      # an older save
        cands = []
        for i in self.load_ids:
            e = world.get(i)
            if e is None or not world.can_load(self, e):
                continue
            if e.is_infantry and (e.order != "board" or e.board_id != self.id):
                continue        # ordered elsewhere meanwhile
            cands.append(e)
        self.load_ids = [e.id for e in cands]
        vehicle = cands[0] if cands and not cands[0].is_infantry else None
        self.carry_target_id = vehicle.id if vehicle is not None else None
        landed = self.carry_state == "loading"
        if not cands or (landed and vehicle is None and self.cargo_room <= 0):
            self._take_off()
            return
        if self.land_pos is None:
            if vehicle is not None:
                cx, cy = vehicle.x, vehicle.y
            else:
                cx = sum(e.x for e in cands) / len(cands)
                cy = sum(e.y for e in cands) / len(cands)
            spot = world.landing_spot(cx, cy, self)
            if spot is None:
                world.emit("cannot_move", pid=self.owner, id=self.id, x=cx, y=cy,
                           reason="No place to land there")
                self._take_off()
                return
            self.land_pos = spot
            # the vehicle is lifted from as far as the spot found next to it
            # (inside a blob of units the nearest clear spot can be several
            # tiles away): otherwise the transport would land there, find the
            # vehicle "too far" and land on the same spot again forever
            self.lift_reach = (math.hypot(spot[0] - cx, spot[1] - cy)
                               + LIFT_REACH_SLACK) if vehicle is not None else 0.0
            if self.carry_state not in ("to_unit", ""):
                self.carry_state = "to_unit"
        if not self._fly_and_land(world, dt):
            self._fire_at_will(world, scan, dt)
            return
        self.cargo_t += dt
        if vehicle is not None:
            near = math.hypot(vehicle.x - self.x, vehicle.y - self.y) <= max(
                self.radius + vehicle.radius + 1.5 * TILE, self.lift_reach)
            if not near:
                # it was moved away: land next to it again
                self.land_pos = None
                self.carry_state = "to_unit"
                return
            if self.cargo_t >= data.CARGO_DWELL:
                world.lift(self, vehicle)
                self._take_off()
            return
        if self.cargo_t > data.BOARD_PATIENCE:
            # the rest does not come: take off with whoever got in
            self._take_off()

    # -- transport boat (section 52) ------------------------------------------------
    def _sail_to_berth(self, world, dt: float, spot) -> bool:
        """Sail to the berth ``spot``.  True once there.  Every new path attempt
        counts in ``tries``; past ``MAX_BERTH_TRIES`` (the ship found no way
        there) it returns False for good and the caller gives the order up."""
        if math.hypot(spot[0] - self.x, spot[1] - self.y) <= TILE * 0.25:
            if self.goal is not None or self.path_pending:
                self.stop_moving()
            return True
        if self.goal is None and not self.path_pending:
            if math.hypot(spot[0] - self.x, spot[1] - self.y) <= TILE * 0.9 and self.tries:
                return True                 # nudged off the berth by another ship
            self.tries += 1
            if self.tries > MAX_BERTH_TRIES:
                return False
            self.set_goal(world, *spot)
        self.step_move(world, dt)
        return False

    def _update_boat_pickup(self, world, dt: float, scan: bool) -> None:
        """Order ``pickup`` of a transport boat: sail to the berth ``land_pos``
        (``carry_state`` ``"to_unit"``), then wait there (``"loading"``) while
        the units of ``load_ids`` come over from the shore and get in; done
        when full, when everybody is in or after ``BOARD_PATIENCE``."""
        cands = []
        for i in self.load_ids:
            e = world.get(i)
            if (e is None or not world.can_load(self, e) or e.order != "board"
                    or e.board_id != self.id):
                continue
            cands.append(e)
        self.load_ids = [e.id for e in cands]
        if not cands or self.cargo_room <= 0 or self.land_pos is None:
            self._take_off()
            return
        if self.carry_state != "loading":
            self.carry_state = "to_unit"
            if not self._sail_to_berth(world, dt, self.land_pos):
                if self.tries > MAX_BERTH_TRIES:
                    world.emit("cannot_move", pid=self.owner, id=self.id, ids=[self.id],
                               reason="No shore the boat can reach")
                    self._take_off()
                    return
                self._fire_at_will(world, scan, dt)
                return
            self.carry_state = "loading"
            self.cargo_t = 0.0
        if self.goal is not None or self.path_pending:
            self.stop_moving()
        self.cargo_t += dt
        self._fire_at_will(world, scan, dt)
        if self.cargo_t > data.BOARD_PATIENCE:
            self._take_off()

    def _update_boat_unload(self, world, dt: float, scan: bool = False) -> None:
        """Order ``unload`` of a transport boat: sail to the berth
        ``unload_pos``, put everyone ashore around ``shore_pos``
        (``World.boat_unload``); who does not fit stays on board
        (``unload_failed`` after ``UNLOAD_PATIENCE``)."""
        if not self.has_cargo or self.unload_pos is None or self.shore_pos is None:
            self._take_off()
            return
        if self.carry_state != "unloading":
            self.carry_state = "to_drop"
            if not self._sail_to_berth(world, dt, self.unload_pos):
                if self.tries > MAX_BERTH_TRIES:
                    world.emit("unload_failed", pid=self.owner, id=self.id,
                               x=self.unload_pos[0], y=self.unload_pos[1],
                               reason="No shore the boat can reach there")
                    self._take_off()
                    return
                self._fire_at_will(world, scan, dt)
                return
            self.carry_state = "unloading"
            self.cargo_t = 0.0
        if self.goal is not None or self.path_pending:
            self.stop_moving()
        self.cargo_t += dt
        self._fire_at_will(world, scan, dt)
        if self.cargo_t < data.CARGO_DWELL:
            return
        if world.boat_unload(self, self.shore_pos):
            self._take_off()
            return
        if self.cargo_t > data.CARGO_DWELL + UNLOAD_PATIENCE:
            world.emit("unload_failed", pid=self.owner, id=self.id, x=self.x, y=self.y,
                       reason="no_room")
            self._take_off()

    def _update_paradrop(self, world, dt: float) -> None:
        """Order ``paradrop`` (section 89): fly over ``unload_pos`` without landing; the
        infantry on board jump one after the other along the flight path, then the
        transport flies back to where it was ordered from (``bomb_origin``)."""
        if not self.passengers or self.unload_pos is None:
            self._end_paradrop(world)
            return
        px, py = self.unload_pos
        sp = data.CHUTE_SPACING * TILE
        if self.bomb_phase != "run":
            half = (len(self.passengers) - 1) / 2.0 * sp
            dx, dy = px - self.x, py - self.y
            dist = math.hypot(dx, dy)
            if dist > half + 2.0 * TILE:
                self.bomb_dir = math.atan2(dy, dx)
                if self.goal is None or math.hypot(self.goal[0] - px, self.goal[1] - py) > 8.0:
                    self.set_goal(world, px, py)
                self.step_move(world, dt)
                return
            # committed: straight on over the drop zone (ordered right above it: the zone
            # begins below the transport)
            c, s = math.cos(self.bomb_dir), math.sin(self.bomb_dir)
            if dist < half:
                px, py = self.x + c * half, self.y + s * half
            self.unload_pos = (px, py)
            self.bomb_phase = "run"
            self.bomb_n = len(self.passengers)
            self.bomb_i = 0
            ex, ey = world.clamp_point(px + c * (half + 1.5 * TILE), py + s * (half + 1.5 * TILE))
            self.goal = (ex, ey)
            self.path = [(ex, ey)]
            self.moving = True
            self.path_pending = False
        c, s = math.cos(self.bomb_dir), math.sin(self.bomb_dir)
        half = (self.bomb_n - 1) / 2.0 * sp
        done = self.step_move(world, dt)
        at = (self.x - px) * c + (self.y - py) * s
        while self.bomb_i < self.bomb_n and self.passengers and (
                done or at >= -half + self.bomb_i * sp):
            q = -half + self.bomb_i * sp
            world.para_jump(self, px + c * q, py + s * q)
            self.bomb_i += 1
        if self.bomb_i >= self.bomb_n or not self.passengers:
            if self.passengers:         # no room below (water, buildings): they stay on board
                world.emit("unload_failed", pid=self.owner, id=self.id, x=px, y=py,
                           reason=world.unload_fail_reason(px, py))
            self._end_paradrop(world)

    def _end_paradrop(self, world) -> None:
        back = self.bomb_origin
        self._clear_ability_orders()
        self.stop_moving()
        self.become_idle()
        if back is not None:
            self.order = "move"
            self.set_goal(world, *back)

    def _update_unload(self, world, dt: float) -> None:
        """Order ``unload``: fly to ``unload_pos``, land, set the vehicle down /
        let the passengers out around it, take off."""
        if self.defn.boat_transport:
            self._update_boat_unload(world, dt)
            return
        if not self.has_cargo or self.unload_pos is None:
            self._take_off()
            return
        if self.land_pos is None:
            self.land_pos = self.unload_pos
        if not self._fly_and_land(world, dt):
            return
        self.cargo_t += dt
        if self.cargo_t < data.CARGO_DWELL:
            return
        if self.storm_grounded and self.carried is not None:
            # sandstorm (section 27): it stays on the ground afterwards, so
            # the vehicle is set down beside it, not below it
            if world.storm_set_down(self):
                self._take_off()
            elif self.cargo_t > data.CARGO_DWELL + UNLOAD_PATIENCE:
                world.emit("unload_failed", pid=self.owner, id=self.id, x=self.x, y=self.y,
                           reason=world.unload_fail_reason(self.x, self.y))
                self._take_off()
            return
        if world.unload_cargo(self):
            self._take_off()
            return
        if self.cargo_t > data.CARGO_DWELL + UNLOAD_PATIENCE:
            # nowhere to put it down: keep the cargo and take off again
            world.emit("unload_failed", pid=self.owner, id=self.id, x=self.x, y=self.y,
                       reason=world.unload_fail_reason(self.x, self.y))
            self._take_off()

    def status_text(self) -> str:
        """Short human readable state for the HUD."""
        if self.storm_grounded and self.dock_id is None:
            if self.storm_spot is not None:
                return "Emergency landing - sandstorm"
            if not (self.order in ("pickup", "unload")
                    and self.carry_state in ("loading", "unloading")):
                return "Grounded - sandstorm"
        if self.defn.naval and self.order == "tank":
            txt = {"to_rig": "Sailing to sea rig", "loading": "Loading oil",
                   "to_ref": "Sailing to refinery",
                   "unloading": "Unloading oil"}.get(self.tank_state, "Idle")
            return f"{txt} {int(self.cargo)}/{self.tank_capacity}"
        if self.defn.can_harvest:
            cap = self.defn.cargo_capacity
            txt = {"to_rig": "Driving to oil rig", "loading": "Loading oil",
                   "to_refinery": "Returning to refinery", "unloading": "Unloading oil",
                   "waiting": "Waiting", "to_field": "Driving to oil field",
                   "scooping": "Collecting oil (slow)",
                   "to_wreck": "Driving to a wreck", "salvaging": "Stripping a wreck"}.get(self.harvest_state, "Idle")
            return f"{txt} {int(self.cargo)}/{cap}"
        if self.order == "take_uranium":
            need = data.URANIUM_PICKUP_TIME if self.uranium_drop is not None \
                else data.URANIUM_LOAD_TIME
            if self.uranium_t > 0.0:
                return f"Loading uranium {int(min(1.0, self.uranium_t / need) * 100)}%"
            return "Driving to the uranium"
        if self.order == "deliver_uranium":
            return "Delivering uranium"
        if self.uranium and self.order in ("idle", "guard"):
            return "Idle - carrying uranium"
        if self.order == "repair":
            return {"to_station": "Driving to repair", "waiting": "Waiting for repair",
                    "repairing": f"Repairing {int(self.hp_ratio() * 100)}%",
                    "no_oil": "Repair halted - no oil", "loading_mines": f"Loading mines {self.mines}/{self.defn.land_mines}",
                    "no_power": "Repair halted - no power",
                    "parked": "Parked on the repair pad"}.get(self.repair_state, "Repair")
        if self.order == "repair_building":
            return "Repairing building" if self.fix_state == "repairing" else \
                "Driving to repair"
        if self.order == "rebuild_bridge":
            if self.fix_state == "rebuilding":
                return f"Rebuilding bridge {int(self.bridge_progress * 100)}%"
            if self.fix_state == "repairing":
                return "Repairing bridge"
            return "Driving to the bridge"
        if (not self.fire_on_sight and self.order in ("idle", "guard") and self.defn.stealth
                is not None):
            return "Idle - hidden, fire on sight off" if self.hidden else \
                "Idle - fire on sight off"
        if self.hold_fire and self.order in ("idle", "guard", "bombard"):
            if self.fortify_state == "fortified":
                return "Fortified - holding fire"
            if not self.fortify_state:
                return "Holding fire"
        if self.fortify_state:
            f = self.defn.fortify
            op = self.defn.outpost
            total = (f.deploy_time if f is not None and f.deploy_time > 0
                     else op.deploy_time if op is not None else 1.0)
            pct = int(round((1.0 - self.fortify_t / total) * 100))
            return {"deploying": f"Fortifying {pct}%", "undeploying": f"Undeploying {pct}%",
                    }.get(self.fortify_state, "Fortified")
        if self.order == "fuel_plane":
            return "Refuelling a plane" if self.fix_state == "pumping" else "Driving to a plane"
        if self.order == "field_repair":
            return "Repairing vehicle" if self.fix_state == "repairing" else \
                "Moving to repair"
        if self.order == "designate":
            return "Designating target" if not (self.goal is not None or self.path_pending) \
                else "Following the designated target"
        if self.order == "sabotage":
            sd = self.defn.sabotage
            if self.sabotage_t > 0.0 and sd is not None:
                return f"Planting charge {int(min(1.0, self.sabotage_t / sd.plant_time) * 100)}%"
            return "Moving to sabotage"
        if self.order == "salvo":
            return "Firing salvo" if self.salvo_left < (
                self.defn.salvo.count if self.defn.salvo else 0) else "Salvo: moving into range"
        if self.order == "bomb":
            return "Bombing run" if self.bomb_phase == "run" else "Approaching target"
        if self.order in ("rearm", "land"):
            land = self.order == "land"
            what = "bombs" if self.defn.bomb_load is not None and self.heli_mode == "bomber" \
                else "ammo"
            return {"to_pad": "Flying to the heliport" if land else "Returning to rearm",
                    "waiting": "Waiting for the pad",
                    "reloading": f"Reloading {what} {int(self.reload * 100)}%",
                    "landed": "Landed",
                    "field": "Landed" if self.field_landed and self.z <= self.target_altitude() + 0.5
                    else "Landing",
                    "no_pad": "No heliport to land on" if land else "No heliport to rearm",
                    }.get(self.rearm_state, "Landing" if land else "Rearming")
        if self.order == "patrol":
            n = max(1, len(self.patrol_pts))
            if self.target_id is not None:
                return "Patrol: engaging"
            if self.patrol_wait > 0.0:
                return f"Patrol: waiting {int(math.ceil(self.patrol_wait))} s"
            return f"Patrol: to point {self.patrol_i % n + 1}/{n}"
        if self.order == "attack_move":
            return "Attack-move: engaging" if self.target_id is not None else "Attack-move"
        if self.order == "drop_scanner":
            return "Flying to drop the scanner"
        if self.defn.is_object:
            return f"Scanning {int(math.ceil(max(0.0, self.life_t)))} s" \
                if self.defn.lifetime > 0 else "Scanning"
        if self.defn.boat_transport and self.order in ("pickup", "unload"):
            cargo = f"{self.cargo_slots}/{self.troop_cap}"
            if self.order == "pickup":
                return (f"Loading at the shore {cargo}" if self.carry_state == "loading"
                        else f"Sailing to the shore {cargo}")
            return (f"Unloading {cargo}" if self.carry_state == "unloading"
                    else f"Sailing to unload {cargo}")
        if self.order == "pickup" and not self.defn.flying:
            return f"Waiting for passengers {len(self.passengers)}/{self.troop_cap}"
        if self.order == "pickup":
            return {"landing": "Landing", "loading": (
                "Lifting vehicle" if self.carry_target_id is not None
                else f"Boarding {len(self.passengers)}/{self.troop_cap}")
            }.get(self.carry_state, "Flying to pick up")
        if self.order == "paradrop":
            return "Dropping paratroopers" if self.bomb_phase == "run" else "Flying to drop zone"
        if self.order == "unload":
            return {"landing": "Landing", "unloading": "Unloading"}.get(
                self.carry_state, "Flying to drop zone")
        if self.order in ("board", "board_deck"):
            return "Boarding"
        if self.order == "deck_unload":
            return "Sailing to unload"
        if self.order == "attack_ground":
            return "Firing at the bridge" if self.fire_bridge is not None else \
                "Firing at the ground"
        if self.order == "bombard":
            return "Bombarding the mark"
        if self.order == "ram":
            return "Ramming"
        if self.order == "build":
            n = len(self.build_queue)
            return f"Constructing (+{n} queued)" if n else "Constructing"
        if self.order == "heal":
            return "Healing" if self.healing else "Moving to patient"
        if self.order == "attack":
            return "Attacking"
        if self.defn.med_vehicle is not None and self.med_active and self.med_targets:
            return f"MedVehicle - healing {len(self.med_targets)}"
        if self.order == "move":
            return "Moving (carrying)" if self.has_cargo else "Moving"
        if self.has_cargo and not self.defn.flying:
            if self.med_active:
                return "MedVehicle - ready"
            if self.outpost_active:
                return ("Recon Outpost - hidden" if self.hidden else
                        "Recon Outpost - ready" if self.fortify_state == "fortified"
                        else "Recon Outpost")
            if self.defn.boat_transport:
                return f"Idle - {self.cargo_slots}/{self.troop_cap} slots taken"
            return f"Idle - {len(self.passengers)}/{self.troop_cap} on board"
        if self.has_cargo:
            return "Hovering with cargo"
        if self.defn.stealth is not None:
            return "Idle - hidden" if self.hidden else "Idle - revealed"
        if self.defn.gunship is not None:
            return ""           # (section 71: the gunship's own lines in the sidebar say it)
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
        #: only a blueprint so far (section 130): no bulldozer has begun, it is not on
        #: the grid and enemies can neither see nor hit it
        self.plan = False
        if not complete:
            self.hp = self.max_hp * 0.1
        self.queue: List[dict] = []
        self.rally: Optional[Tuple[float, float]] = None
        self.powered = True
        self.stored_oil = 0.0
        self.field_id: Optional[int] = None
        self.dock: Tuple[float, float] = (self.x, (ty + h) * TILE + TILE / 2.0)
        self.docked_id: Optional[int] = None
        #: ships the Main Dock repaired in its last tick (for the repair arcs; not saved)
        self.dock_fix_ids: Tuple[int, ...] = ()
        self.dock_fix_t = -99.0
        self.free_unit_given = False
        self.free_unit_id: Optional[int] = None   # the free unit it spawned (refinery)
        self.in_water = False       # stands (partly) in the water: dock for ships (section 45)
        #: Main Dock: where its idle cannon points (``world.dock_rest_angle``, section 96)
        self.rest_angle: Optional[float] = None
        self.scan_t = (eid % 12) * SIM_DT   # repair station: next look for idle units on the pad
        # -- feature update 3 (ARCHITECTURE.md section 10) ---------------------
        self.enabled = True         # DISABLE button: False = switched off (no energy, idle)
        # oil paid for it (sell refund basis); a pre-placed main building
        # (the start) was free (section 14: built ones cost 4000)
        self.paid = 0.0 if (complete and role == "main_building") else float(defn.cost)
        #: running research: {"id": upgrade id, "progress": 0..1, "cost": oil paid}
        self.research: Optional[dict] = None
        self.recon_cd = 0.0         # com station: s until the recon ability is ready
        self.detect_t = 0.0         # main building: s the detector stays active (radar waves)
        #: radar disturbed by a sandstorm (derived every tick, not saved; section 27)
        self.jammed = False
        self.pad_queue: List[int] = []   # heliport: helicopters waiting to land, in order
        # -- faction update (ARCHITECTURE.md section 11) -------------------------
        self.burn_t = 0.0           # oil rig: s it keeps burning (0 = not on fire)
        self.burn_by: Optional[int] = None   # player who set it on fire
        self.missile_state = ""     # missile launcher: "" | "loading" | "ready"
        self.missile_progress = 0.0  # 0..1 loading progress
        self.missile_paid = 0.0     # oil paid for the missile in the launcher
        # -- neutral fortified ruins (ARCHITECTURE.md section 22) ----------------------
        self.passengers: List["Unit"] = []   # the garrison (not in world.entities)
        self.garrison_t = 0.0       # s until the garrison looks for targets again

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["passengers"] = [p.to_dict() for p in self.passengers]
        return d

    @property
    def garrison_room(self) -> int:
        return max(0, self.defn.garrison - sum(1 for p in self.passengers if p.is_infantry))

    @property
    def dozer_room(self) -> int:
        return max(0, self.defn.dozer_slot - sum(1 for p in self.passengers
                                                  if not p.is_infantry))

    _FIELDS = ("tx", "ty", "w", "h", "complete", "build_progress", "plan", "queue", "rally",
               "powered", "stored_oil", "field_id", "dock", "docked_id", "free_unit_given",
               "scan_t", "enabled", "paid", "research", "recon_cd", "detect_t", "pad_queue",
               # faction update
               "burn_t", "burn_by", "missile_state", "missile_progress", "missile_paid",
               # review fixes
               "free_unit_id",
               # garrison scan timer (section 22; unsaved it broke save/load determinism)
               "garrison_t",
               # naval update (section 45)
               "in_water",
               # the dock cannon's resting direction (section 96)
               "rest_angle")
    _TUPLE_FIELDS = ("rally", "dock")

    @classmethod
    def from_dict(cls, d: dict) -> "Building":
        b = cls(int(d["id"]), int(d["owner"]), d["faction"], d["role"], int(d["tx"]),
                int(d["ty"]), bool(d["complete"]))
        b._load_fields(d)
        b.queue = [dict(q) for q in b.queue]
        b.research = dict(b.research) if b.research else None
        b.pad_queue = [int(i) for i in b.pad_queue]
        b.paid = float(b.paid)
        for pd in d.get("passengers") or ():
            p = Unit.from_dict(pd)
            p.carried_by = b.id
            b.passengers.append(p)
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

    def blocked_tiles(self) -> List[Tuple[int, int]]:
        """Footprint tiles that block ground movement (all but the pad tiles)."""
        pad = self.defn.pad_tiles
        if not pad:
            return self.tiles()
        return [(x, y) for (x, y) in self.tiles() if (x - self.tx, y - self.ty) not in pad]

    def pad_point(self) -> Tuple[float, float]:
        """World px of the pad centre (repair station apron, heliport pad)."""
        ox, oy = self.defn.pad_offset
        return (self.tx * TILE + ox, self.ty * TILE + oy)

    def pad_point_for(self, u=None) -> Tuple[float, float]:
        """The spot ``u`` lands on: on an airfield its own parking spot, else the pad."""
        if self.defn.heli_spots and u is not None and u.dock_spot >= 0:
            return gunship.spot_xy(self, u.dock_spot)
        return self.pad_point()

    @property
    def radar_active(self) -> bool:
        """A completed, powered, enabled radar building (com station)."""
        return (self.defn.provides_radar and self.complete and self.alive and self.powered
                and self.enabled and not self.jammed)

    @property
    def operational(self) -> bool:
        """Completed, enabled and - if it consumes energy - powered."""
        return self.complete and self.enabled and (self.powered or self.defn.power >= 0)

    @property
    def burning(self) -> bool:
        """An oil rig on fire (no pumping, damage over time, a fire around it)."""
        return self.burn_t > 0.0

    @property
    def researching(self) -> Optional[str]:
        """Upgrade id currently being researched here, if any."""
        return self.research["id"] if self.research else None

    def contains_px(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.rect_px()
        return x0 <= x < x1 and y0 <= y < y1

    @property
    def producing(self) -> Optional[str]:
        """Role currently being produced, if any."""
        return self.queue[0]["role"] if self.queue else None

    def status_text(self) -> str:
        if self.plan:
            return "Blueprint: waits for a bulldozer"
        if not self.complete:
            return f"Under construction {int(self.build_progress * 100)}%"
        if self.burn_t > 0.0:
            return f"On fire! ({int(math.ceil(self.burn_t))} s)"
        if not self.enabled:
            return "Disabled"
        if self.missile_state == "loading":
            note = ""
            if not self.enabled:
                note = " (halted)"
            elif not self.powered:
                note = " (slowed - low power)"
            return f"Loading missile {int(self.missile_progress * 100)}%{note}"
        if self.missile_state == "ready":
            return "Missile ready"
        if self.role == "oil_rig":
            return f"Stored oil {int(self.stored_oil)}/{self.defn.storage}"
        if self.research:
            name = data.upgrade_def(self.faction, self.research["id"]).name
            pct = int(self.research["progress"] * 100)
            halted = "" if self.operational else " (halted - low power)"
            return f"Researching {name} {pct}%{halted}"
        if self.queue:
            q = self.queue[0]
            name = data.unit_def(self.faction, q["role"]).name
            if q.get("wait") == "storm":
                return f"{name} ready - waiting for the storm"   # section 27
            return f"Producing {name} {int(q['progress'] * 100)}%"
        if self.defn.needs_power_to_fire and not self.powered:
            return "Offline - low power"
        if self.defn.provides_radar:
            if self.jammed:
                return "Radar jammed - sandstorm"
            return "Radar online" if self.powered else "Radar offline - low power"
        if self.defn.repair_rate > 0 and self.docked_id is not None:
            return "Repairing"
        return "Ready"

    def update(self, world, dt: float) -> None:
        """One simulation step: pumping, production, research and turret."""
        if not self.complete:
            return
        if self.recon_cd > 0.0:
            self.recon_cd = max(0.0, self.recon_cd - dt)    # reloads even when disabled
        if self.detect_t > 0.0:
            self.detect_t = max(0.0, self.detect_t - dt)    # the detector's radar waves
        if self.burn_t > 0.0:
            world.burn_rig(self, dt)        # a burning oil rig (also when disabled)
            if not self.alive:
                return
        if not self.enabled:
            # switched off: no energy, no pumping, production, repairs or firing
            self.target_id = None
            return
        d = self.defn
        if self.research:
            world.advance_research(self, dt)
        if self.missile_state == "loading":
            world.advance_missile(self, dt)
        if d.pump_rate > 0 and self.burn_t <= 0.0:
            world.pump_rig(self, dt)
        if self.queue:
            world.advance_production(self, dt)
        if d.ship_repair > 0:
            world.harbor_repair(self, dt)
        if d.repair_rate > 0:
            self.scan_t -= dt
            if self.scan_t <= 0.0:
                self.scan_t += ACQUIRE_INTERVAL
                world.repair_scan(self)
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

#: climb rate (px/s) of a vertically launched rocket (``WeaponDef.boost``)
BOOST_CLIMB = 170.0


class Projectile:
    """A flying bullet / shell / rocket / flak round.

    Projectiles home on their target while it is alive (so shots never miss
    a moving target - accuracy is not modelled) and otherwise fly to the last
    known target point.
    """

    _FIELDS = ("x", "y", "z", "angle", "kind", "owner", "alive", "weapon_id", "target_id",
               "tx", "ty", "tz", "speed", "damage", "shooter_id", "sx", "sy", "sz", "air",
               "travelled", "total", "fall_t", "fall_time", "force", "splash",
               "track_id", "track_pid", "aim_dx", "aim_dy", "scatter", "blast_mult",
               "boost_t")
    #: fields added after the first release: (name, default) for old saves
    _DEFAULTS = {"fall_t": 0.0, "fall_time": 0.0, "force": False, "splash": None,
                 "track_id": None, "track_pid": None, "aim_dx": 0.0, "aim_dy": 0.0,
                 "scatter": 0.0, "blast_mult": 1.0, "boost_t": 0.0}

    def __init__(self, x: float, y: float, z: float, weapon: data.WeaponDef, owner: int,
                 target: Optional[Entity], tx: float, ty: float, tz: float,
                 damage: float, shooter_id: Optional[int], force: bool = False,
                 splash: Optional[float] = None):
        self.x = x
        self.y = y
        self.z = z
        self.sx, self.sy, self.sz = x, y, z
        self.kind = weapon.projectile
        self.weapon_id = weapon.id
        self.owner = owner
        self.alive = True
        self.target_id = target.id if target is not None else None
        self.air = bool(target is not None and target.air_layer)
        #: force attack (section 13): the impact also hurts the shooter's
        #: own side (direct hit and splash; never the shooter itself)
        self.force = bool(force)
        #: splash radius (px) overriding the weapon's (artillery on a mark)
        self.splash = splash
        self.tx, self.ty, self.tz = tx, ty, tz
        self.speed = weapon.projectile_speed
        self.damage = damage
        self.shooter_id = shooter_id
        self.angle = math.atan2(ty - y, tx - x)
        self.travelled = 0.0
        self.total = max(1.0, math.hypot(tx - x, ty - y))
        # bombs fall for ``fall_time`` s (``fall_t`` = seconds fallen so far)
        self.fall_t = 0.0
        self.fall_time = data.BOMB_FALL_TIME if self.kind == "bomb" else 0.0
        #: homing cruise missile (section 14): the unit designated by a sniper
        #: of ``track_pid`` it follows while the designation lasts (then it
        #: flies on to the last designated position); splash damage only
        self.track_id: Optional[int] = None
        self.track_pid: Optional[int] = None
        #: sandstorm miss of a cruise missile (section 27): offset (px) of the
        #: impact from the aimed point, and the largest possible miss (0: none)
        self.aim_dx = 0.0
        self.aim_dy = 0.0
        self.scatter = 0.0
        #: blast shells (section 35): factor on the SPLASH damage only
        self.blast_mult = 1.0
        #: vertical launch (section 82): s it still climbs straight up
        self.boost_t = weapon.boost

    @property
    def weapon(self) -> data.WeaponDef:
        return data.WEAPONS[self.weapon_id]

    def update(self, world, dt: float) -> None:
        """Fly toward the (homing) target; impact when it is reached."""
        if self.fall_time > 0.0:
            self._fall(world, dt)
            return
        if self.boost_t > 0.0:
            # vertical launch: straight up out of the tube, then it turns to the target
            self.boost_t -= dt
            self.z += BOOST_CLIMB * dt
            self.sz = self.z
            return
        t = world.get(self.target_id) if self.target_id is not None else None
        if t is not None:
            self.tx, self.ty = t.x, t.y
            self.tz = t.z + (4.0 if t.kind == "unit" else 10.0)
        if self.track_id is not None:
            tr = world.get(self.track_id)
            if tr is not None and world.is_designated(tr.id, self.track_pid):
                if self.scatter:
                    self.tx, self.ty = world.clamp_point(tr.x + self.aim_dx, tr.y + self.aim_dy)
                else:
                    self.tx, self.ty = tr.x, tr.y
            else:
                self.track_id = None    # designation gone: on to the last position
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
        else:
            arc = data.WEAPONS[self.weapon_id].arc
            if arc > 0.0:
                base += math.sin(frac * math.pi) * min(arc, (self.travelled + dist) * 0.25)
        self.z = base
        if self.travelled > (4000 if self.kind != "missile" else 12000):   # safety net
            self.alive = False

    def _fall(self, world, dt: float) -> None:
        """A dropped bomb: accelerating fall from (sx, sy, sz) onto (tx, ty, tz)."""
        self.fall_t += dt
        f = min(1.0, self.fall_t / self.fall_time)
        self.x = self.sx + (self.tx - self.sx) * f
        self.y = self.sy + (self.ty - self.sy) * f
        self.z = self.sz + (self.tz - self.sz) * f * f
        self.travelled = math.hypot(self.x - self.sx, self.y - self.sy)
        if f >= 1.0:
            self.alive = False
            world.projectile_impact(self, None)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self._FIELDS}

    @classmethod
    def from_dict(cls, d: dict) -> "Projectile":
        p = cls.__new__(cls)
        for k in cls._FIELDS:
            setattr(p, k, d[k] if k in d else cls._DEFAULTS[k])
        return p
