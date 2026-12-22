"""Airfield and Gunship (Rust Raiders, ARCHITECTURE.md section 71).

The Gunship is a heavy four-prop aircraft with a side cannon and a gatling gun.  It lives
on an *airfield* (a 5 x 4 tile building with a runway and three parking slots) and runs a
state machine of its own, independent of the heliport machinery (``Unit.dock_id``,
``rearm_state``):

    parked -> taxi_out (3 s apron -> runway) -> roll (3 s to lift-off) -> air
    air    -> return (fuel / ammunition low, or LAND / RELOAD) -> hold (queue for the runway)
           -> final (descent) -> rollin (landing roll) -> taxi_in -> refuel -> parked

Ordered to a point it circles it (``air``) and shoots every ground unit and ship in reach
(never aircraft).  It carries ``GunshipDef.fuel`` seconds of flight; refuelling on the
apron costs ``refuel_cost`` oil and reloads the magazine.  Two flares (20 s reload each)
decoy rockets aimed at it.  A sandstorm calls it home; a gunship that runs out of fuel in
the air crashes; one without an airfield circles until then.

The Fire Bomber (``UnitDef.bomber``, section 89) shares all of it - runway, apron, fuel -
but instead of shooting from its circle it flies *attack runs* along a line
(:func:`cmd_run`): ``approach`` the point ``line_up`` tiles before the line, ``line`` up on
it, then drop the barrels / empty the machine cannons along it.  One load of each; with
both spent (or the fuel low) it goes home and stays there until it is ordered out again.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

from . import data
from .data import TILE

PARKED = "parked"
TAXI_OUT = "taxi_out"
ROLL = "roll"
AIR = "air"
RETURN = "return"
HOLD = "hold"
FINAL = "final"
ROLLIN = "rollin"
TAXI_IN = "taxi_in"
REFUEL = "refuel"

AIRBORNE = (AIR, RETURN, HOLD, FINAL)
GROUND = (PARKED, TAXI_OUT, ROLL, ROLLIN, TAXI_IN, REFUEL)
#: states that use the runway (nobody else takes off or lands meanwhile)
RUNWAY_STATES = (TAXI_OUT, ROLL, ROLLIN, FINAL)
#: states in which a unit holds one of the parking slots
#: A gunship is a classic (fixed-wing) aircraft: it parks on three neighbouring apron spots
#: (the smaller Fire Bomber on two: ``GunshipDef.bay``).
BAY_SPOTS = 3
SLOT_STATES = (PARKED, TAXI_OUT, REFUEL, TAXI_IN, ROLLIN, FINAL)

CLIMB = 24.0                 # px/s of height after lift-off
LIFT_Z = 14.0                # height reached at the end of the take-off roll
FINAL_SPEED = 0.8            # speed factor on the final approach
APPROACH_TILES = 4.0         # the approach point lies this far west of the runway start
#: it counts as "in the battle zone" within this many orbit radii of the circle's centre
ENGAGE_FACTOR = 1.5
#: tiles: the waiting circle (the approach point lies on it).  It must stay wider than the
#: gunship's turning circle (speed / turn_rate, about 3 tiles) or it can never fly it
HOLD_RADIUS = 3.5
#: tiles it may fly past the map's edge: more than a circle around a point on the edge needs
EDGE_TILES = 24.0
ORBIT_STEP = 0.55            # rad ahead on the circle the unit aims at
#: attack runs (section 89)
RUN_KINDS = ("guns", "barrels")
RUN_LOOK = 3.0               # tiles ahead on the line it steers for while lining up
RUN_CIRCLE = 1.15            # x its tightest turn: the circle it joins the line from
RUN_OFF = 0.8                # tiles: farther off the line at its start it goes round again
RUN_TURN = 0.3               # rad: ... or pointing this far off it


def is_gunship(e) -> bool:
    return getattr(e, "kind", "") == "unit" and e.defn.gunship is not None


def airborne(u) -> bool:
    return u.gs_state in AIRBORNE


# ---------------------------------------------------------------------------
# airfield geometry
# ---------------------------------------------------------------------------
def pt(b, fx: float, fy: float) -> Tuple[float, float]:
    """World point (px) ``fx``, ``fy`` tiles from the airfield's top-left corner."""
    return (b.tx * TILE + fx * TILE, b.ty * TILE + fy * TILE)


def runway_start(b) -> Tuple[float, float]:
    return pt(b, data.AIRFIELD_RUNWAY_X0, data.AIRFIELD_RUNWAY_Y)


def runway_end(b) -> Tuple[float, float]:
    return pt(b, data.AIRFIELD_RUNWAY_X1, data.AIRFIELD_RUNWAY_Y)


def spot_xy(b, i: int) -> Tuple[float, float]:
    """Centre of apron parking spot ``i`` (0..4)."""
    i = max(0, min(len(data.AIRFIELD_SPOTS) - 1, i))
    return pt(b, data.AIRFIELD_SPOTS[i], data.AIRFIELD_APRON_Y)


def slot_xy(b, s: int, n: int = BAY_SPOTS) -> Tuple[float, float]:
    """Bay ``s`` of a plane that takes the ``n`` spots from ``s`` on: it parks in their
    middle."""
    s = max(0, min(len(data.AIRFIELD_SPOTS) - n, s))
    a, z = spot_xy(b, s), spot_xy(b, s + n - 1)
    return ((a[0] + z[0]) / 2.0, a[1])


def bay_of(u) -> int:
    """Apron spots plane ``u`` takes."""
    return u.defn.gunship.bay


def approach_point(b) -> Tuple[float, float]:
    x, y = runway_start(b)
    # (near the west edge: as far in as the waiting circle needs)
    return (max(x - APPROACH_TILES * TILE, (HOLD_RADIUS + 0.5) * TILE), y)


def is_airfield(b) -> bool:
    return (b is not None and b.kind == "building" and b.alive and b.role == "airfield"
            and b.complete)


def gunships_of(world, b) -> List:
    """Gunships whose home is airfield ``b``."""
    return [u for u in world.entities.values()
            if u.kind == "unit" and u.alive and u.defn.gunship is not None
            and u.gs_home == b.id]


def runway_busy(world, b, me) -> bool:
    return any(u is not me and u.gs_state in RUNWAY_STATES for u in gunships_of(world, b))


def spots_used(world, b, me=None) -> set:
    """Parking spots of airfield ``b`` that are taken: three for every gunship (two for a
    Fire Bomber) on (or coming to) the apron, one for every helicopter that has landed there to reload."""
    used = set()
    for u in world.entities.values():
        if u.kind != "unit" or not u.alive or u is me:
            continue
        if u.defn.gunship is not None:
            if u.gs_home == b.id and u.gs_state in SLOT_STATES and u.gs_slot >= 0:
                used.update(range(u.gs_slot, u.gs_slot + bay_of(u)))
        elif u.dock_id == b.id and u.dock_spot >= 0:
            used.add(u.dock_spot)
    return used


def free_slot(world, b, me=None, n: Optional[int] = None) -> Optional[int]:
    """The first bay (``n`` free spots side by side; default: what ``me`` needs, else a
    gunship's three), or None."""
    if n is None:
        n = bay_of(me) if me is not None else BAY_SPOTS
    used = spots_used(world, b, me)
    for s in range(len(data.AIRFIELD_SPOTS) - n + 1):
        if not any(i in used for i in range(s, s + n)):
            return s
    return None


def free_heli_spot(world, b, me=None) -> Optional[int]:
    """A parking spot for a helicopter (from the far end, which keeps the gunship bays
    free for as long as possible), or None."""
    used = spots_used(world, b, me)
    for i in range(len(data.AIRFIELD_SPOTS) - 1, -1, -1):
        if i not in used:
            return i
    return None


def room(world, b, udef=None) -> bool:
    """Can the airfield take one more plane (``udef``, default a gunship; production waits
    otherwise)?"""
    n = udef.gunship.bay if udef is not None else BAY_SPOTS
    return free_slot(world, b, n=n) is not None


def nearest_airfield(world, u):
    best = None
    bd = 1e18
    for b in world.buildings_of(u.owner):
        if is_airfield(b):
            d = math.hypot(b.x - u.x, b.y - u.y)
            if d < bd:
                best, bd = b, d
    return best


def _home(world, u):
    b = world.get(u.gs_home) if u.gs_home is not None else None
    if is_airfield(b) and b.owner == u.owner:
        return b
    return None


# ---------------------------------------------------------------------------
# birth
# ---------------------------------------------------------------------------
def on_spawn(world, u, b) -> None:
    """A gunship finished at airfield ``b``: parked on a free slot, fuelled and armed."""
    u.gs_home = b.id
    u.gs_slot = free_slot(world, b, u)
    if u.gs_slot is None:
        u.gs_slot = 0
    park(u, b)


def park(u, b) -> None:
    u.gs_state = PARKED
    u.gs_t = 0.0
    u.gs_go = False
    u.x, u.y = slot_xy(b, u.gs_slot, bay_of(u))
    u.angle = 0.0
    u.z = float(data.LANDED_ALTITUDE)
    u.target_id = None
    u.stop_moving()


# ---------------------------------------------------------------------------
# commands (World.cmd_* hand gunships over; see World.split_gunships)
# ---------------------------------------------------------------------------
def cmd_orbit(world, u, x: float, y: float, follow: Optional[int] = None) -> None:
    """Circle (x, y) - or follow target ``follow`` - shooting everything in reach.  A Fire
    Bomber told to attack ``follow`` flies a run over it instead."""
    x, y = world.clamp_point(x, y)
    if u.defn.bomber is not None and follow is not None:
        t = world.get(follow)
        kind = run_load(u)
        if t is not None and not t.air_layer:
            cmd_run(world, u, kind, x, y, math.atan2(y - u.y, x - u.x))
            return
        follow = None
    clear_run(u)
    u.gs_orbit = (x, y)
    u.gs_follow = follow
    u.target_id = None
    u.gs_engaged = False                    # auto attack comes on again in the battle zone
    st = u.gs_state
    if st == PARKED:
        u.gs_go = True
    elif st in (RETURN, HOLD, FINAL):
        if _must_return(u, world):
            u.gs_back = (x, y)              # out of fuel / ammunition: refuel first
        else:
            u.gs_state = AIR                # (a go-around on the final approach)
            u.gs_back = None
    elif st in (ROLLIN, TAXI_IN, REFUEL):
        u.gs_back = (x, y)                  # after the refuel it flies out again
    # TAXI_OUT / ROLL / AIR: the new point is used as soon as it is up


def cmd_stop(world, u) -> None:
    """Stop: circle where it is (an airborne gunship), or stay parked."""
    clear_run(u)
    u.gs_follow = None
    u.gs_back = None
    u.gs_go = False
    u.target_id = None
    if u.gs_state in (AIR, ):
        u.gs_orbit = (u.x, u.y)
        u.gs_engaged = True                 # it circles right here


def cmd_land(world, u, back: bool = False) -> bool:
    """LAND / RELOAD: back to the airfield, refuel and reload.  ``back`` (RELOAD): then fly
    out to the circle again.  Returns False when there is no airfield."""
    st = u.gs_state
    clear_run(u)
    if st in GROUND:
        if st in (REFUEL, TAXI_IN, ROLLIN):
            u.gs_back = u.gs_orbit if back else None
        return True
    b = _home(world, u) or nearest_airfield(world, u)
    if b is None:
        return False
    u.gs_home = b.id
    u.gs_back = (u.gs_orbit or (u.x, u.y)) if back else None
    if st == AIR:
        u.gs_state = RETURN
    return True


def _must_return(u, world) -> bool:
    d = u.defn.gunship
    return u.gs_fuel <= d.bingo * d.fuel or (u.ammo <= 0 and u.bombs <= 0)


# -- attack runs of the Fire Bomber (section 89) ------------------------------
def load_of(u, kind: str) -> int:
    """Rounds / barrels left for a ``kind`` run."""
    return u.ammo if kind == "guns" else u.bombs


def run_load(u) -> str:
    """The run a plain attack order flies: the guns first, then the barrels."""
    return "guns" if u.ammo > 0 or u.bombs <= 0 else "barrels"


def clear_run(u) -> None:
    u.gs_run = ""
    u.gs_run_pos = None
    u.gs_run_phase = ""
    u.gs_run_i = 0


def cmd_run(world, u, kind: str, x: float, y: float, angle: float) -> bool:
    """Fly a ``kind`` run (:data:`RUN_KINDS`) along the line through (x, y) in direction
    ``angle``.  On the ground, or on its way home with nothing left, it does so once it is
    refuelled and reloaded; False: this load is spent while the other one is not (go home
    first)."""
    if u.defn.bomber is None or kind not in RUN_KINDS:
        return False
    home_first = u.gs_state in (ROLLIN, TAXI_IN, REFUEL) or (
        u.gs_state in AIRBORNE and _must_return(u, world))
    if load_of(u, kind) <= 0 and not home_first:
        return False
    x, y = world.clamp_point(x, y)
    u.gs_follow = None
    u.target_id = None
    u.gs_orbit = (x, y)
    u.gs_run = kind
    u.gs_run_pos = (x, y)
    u.gs_run_dir = math.atan2(math.sin(angle), math.cos(angle))
    u.gs_run_phase = "approach"
    u.gs_run_i = 0
    if u.gs_state == PARKED:
        u.gs_go = True
    elif home_first:
        u.gs_back = (x, y)
        if u.gs_state == AIR:
            u.gs_state = RETURN
    elif u.gs_state in (RETURN, HOLD, FINAL):
        u.gs_state = AIR
        u.gs_back = None
    return True


def _update_run(u, world, dt: float) -> None:
    """One tick of an attack run: to the point before the line, line up, then attack."""
    from .entities import angdiff
    b = u.defn.bomber
    cx, cy = u.gs_run_pos
    c, s = math.cos(u.gs_run_dir), math.sin(u.gs_run_dir)
    half = b.length_px(u.gs_run) / 2.0
    lead = (b.gun_lead * TILE if u.gs_run == "guns"
            else 0.8 * u.defn.speed * data.BOMB_FALL_TIME)
    start = -half - lead                    # along the line: where the attack begins
    dx, dy = u.x - cx, u.y - cy
    along, off = dx * c + dy * s, -dx * s + dy * c
    if u.gs_run_phase == "approach":
        ix = start - b.line_up * TILE
        turned = abs(angdiff(u.angle, u.gs_run_dir))
        # on the line before its start and pointing along it: no (more) detour
        if along < start - TILE and abs(off) < TILE and turned < 0.5:
            u.gs_run_phase = "line"
            return
        # it has to pass the point before the line in the line's direction, so it flies
        # there on a circle that touches the line in that point (on its own side of it)
        side = 1 if off >= 0.0 else -1
        r = RUN_CIRCLE * u.defn.speed / u.defn.turn_rate
        px, py = cx + ix * c - side * r * s, cy + ix * s + side * r * c
        ex, ey = u.x - px, u.y - py
        d = math.hypot(ex, ey)
        phi = math.atan2(ey, ex)
        phi += side * (math.acos(r / d) if d > 1.15 * r else ORBIT_STEP)
        _steer(u, world, px + r * math.cos(phi), py + r * math.sin(phi), dt)
        return
    aim = along + RUN_LOOK * TILE
    _steer(u, world, cx + aim * c, cy + aim * s, dt)
    if u.gs_run_phase == "line":
        if along < start:
            return
        if abs(off) > RUN_OFF * TILE or abs(angdiff(u.angle, u.gs_run_dir)) > RUN_TURN:
            u.gs_run_phase = "approach"     # not on the line: go round again
            return
        u.gs_run_phase = "attack"
        u.gs_run_i = 0
        world.emit("bomber_run", pid=u.owner, id=u.id, run=u.gs_run, x=u.x, y=u.y)
    if u.gs_run == "guns":
        _strafe(u, world, b, along + lead, half, c, s)
    else:
        _drop_barrels(u, world, b, along + lead, half, c, s)


def _strafe(u, world, b, at: float, half: float, c: float, s: float) -> None:
    """Rounds strike the line up to ``at`` (px from its centre), one from each gun."""
    cx, cy = u.gs_run_pos
    pairs = max(1, u.defn.ammo // 2)
    step = 2.0 * half / pairs
    while u.ammo > 0 and u.gs_run_i < pairs and -half + u.gs_run_i * step <= at:
        p = -half + u.gs_run_i * step
        for side in (-1, 1):
            if u.ammo > 0:
                q = side * b.gun_gap
                world.strafe_shot(u, b.gun, cx + p * c - q * s, cy + p * s + q * c, side)
                u.ammo -= 1
        u.gs_run_i += 1
    if u.ammo <= 0 or u.gs_run_i >= pairs:
        clear_run(u)


def _drop_barrels(u, world, b, at: float, half: float, c: float, s: float) -> None:
    cx, cy = u.gs_run_pos
    while u.bombs > 0 and -half + u.gs_run_i * b.spacing * TILE <= at:
        p = -half + u.gs_run_i * b.spacing * TILE
        world.drop_barrel(u, b.barrel, cx + p * c, cy + p * s, u.gs_run_i, b.barrels)
        u.bombs -= 1
        u.gs_run_i += 1
    if u.bombs <= 0:
        clear_run(u)


# ---------------------------------------------------------------------------
# per-tick update
# ---------------------------------------------------------------------------
def update(u, world, dt: float, scan: bool) -> None:
    """One tick of a gunship (called from ``Unit.update`` instead of the order dispatch)."""
    d = u.defn.gunship
    st = u.gs_state
    _tick_flares(u, d, dt)
    home = _home(world, u)
    if home is None:
        if st in GROUND:
            world.kill(u, blast=True)       # it burns with its airfield
            return
        home = nearest_airfield(world, u)
        if home is not None:
            u.gs_home = home.id
        elif st in (RETURN, HOLD, FINAL):
            u.gs_state = st = AIR           # nowhere to land: circle on until the fuel is out
            u.gs_orbit = (u.x, u.y)
    u.moving = st in AIRBORNE
    if st in AIRBORNE:
        # cleared to land (lining up with a free runway and bay, or gliding in): no fuel used
        if not (st == FINAL or (st == HOLD and not runway_busy(world, home, u)
                                and free_slot(world, home, u) is not None)):
            u.gs_fuel -= dt
        if u.gs_fuel <= 0.0:
            u.gs_fuel = 0.0
            world.emit("gunship_crash", pid=u.owner, id=u.id, x=u.x, y=u.y, z=u.z)
            world.kill(u, blast=True)
            return
        if world.storm_on and st == AIR and home is not None:
            clear_run(u)
            u.gs_back = None                # the sandstorm calls it home
            u.gs_state = st = RETURN
    if st == PARKED:
        _update_parked(u, world, home, d, dt)
    elif st == TAXI_OUT:
        _update_taxi_out(u, world, home, d, dt)
    elif st == ROLL:
        _update_roll(u, world, home, d, dt)
    elif st == AIR:
        _update_air(u, world, home, d, dt, scan)
    elif st == RETURN:
        _update_return(u, world, home, d, dt, scan)
    elif st == HOLD:
        _update_hold(u, world, home, d, dt, scan)
    elif st == FINAL:
        _update_final(u, world, home, d, dt)
    elif st == ROLLIN:
        _update_rollin(u, world, home, d, dt)
    elif st == TAXI_IN:
        _update_taxi_in(u, world, home, d, dt)
    elif st == REFUEL:
        _update_refuel(u, world, home, d, dt)
    if st in GROUND:
        u.target_id = None


def _tick_flares(u, d, dt: float) -> None:
    if u.gs_flares < d.flares:
        u.gs_flare_t -= dt
        if u.gs_flare_t <= 0.0:
            u.gs_flares += 1
            u.gs_flare_t = d.flare_reload if u.gs_flares < d.flares else 0.0


def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: Tuple[float, float], b: Tuple[float, float], f: float) -> Tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)


def _face(u, a: Tuple[float, float], b: Tuple[float, float]) -> None:
    if math.hypot(b[0] - a[0], b[1] - a[1]) > 1.0:
        u.angle = math.atan2(b[1] - a[1], b[0] - a[0])


# -- ground handling ---------------------------------------------------------
def _update_parked(u, world, home, d, dt: float) -> None:
    u.z = float(data.LANDED_ALTITUDE)
    repairing = _repair(u, world, d, dt)   # damaged on the ground: the crew patches it up
    if not u.gs_go:
        u.gs_wait = "repair" if repairing else ""
        return
    if world.storm_on:
        u.gs_wait = "storm"
        return
    if runway_busy(world, home, u):
        u.gs_wait = "runway"
        return
    u.gs_wait = ""
    u.gs_go = False
    u.gs_state = TAXI_OUT
    u.gs_t = 0.0
    world.emit("gunship_taxi", pid=u.owner, id=u.id, x=u.x, y=u.y)


def _update_taxi_out(u, world, home, d, dt: float) -> None:
    u.gs_t += dt
    a, b = slot_xy(home, u.gs_slot, bay_of(u)), runway_start(home)
    f = _ease(u.gs_t / d.taxi_time)
    u.x, u.y = _lerp(a, b, f)
    _face(u, a, b)
    if u.gs_t >= d.taxi_time:
        u.x, u.y = b
        u.angle = 0.0
        u.gs_state = ROLL
        u.gs_t = 0.0
        u.gs_slot = -1                      # the slot is free for others now


def _update_roll(u, world, home, d, dt: float) -> None:
    u.gs_t += dt
    a, b = runway_start(home), runway_end(home)
    f = (u.gs_t / d.roll_time) ** 2         # accelerating
    u.x, u.y = _lerp(a, b, min(1.0, f))
    u.angle = 0.0
    lift_from = 0.65 * d.roll_time
    if u.gs_t > lift_from:
        u.z = data.LANDED_ALTITUDE + (LIFT_Z - data.LANDED_ALTITUDE) * _ease(
            (u.gs_t - lift_from) / (d.roll_time - lift_from))
    if u.gs_t >= d.roll_time:
        u.x, u.y = b
        u.z = LIFT_Z
        u.gs_state = AIR
        u.gs_engaged = False                # auto attack waits for the battle zone
        if u.gs_orbit is None:
            u.gs_orbit = world.clamp_point(b[0] + 6 * TILE, b[1])
        world.emit("gunship_liftoff", pid=u.owner, id=u.id, x=u.x, y=u.y)


def _update_rollin(u, world, home, d, dt: float) -> None:
    u.gs_t += dt
    a, b = runway_start(home), runway_end(home)
    f = _ease(u.gs_t / d.roll_time)
    f = 1.0 - (1.0 - f) ** 2                # braking
    u.x, u.y = _lerp(a, b, f)
    u.angle = 0.0
    u.z = float(data.LANDED_ALTITUDE)
    if u.gs_t >= d.roll_time:
        u.x, u.y = b
        u.gs_state = TAXI_IN
        u.gs_t = 0.0


def _update_taxi_in(u, world, home, d, dt: float) -> None:
    u.gs_t += dt
    a = runway_end(home)
    b = slot_xy(home, u.gs_slot if u.gs_slot >= 0 else 0, bay_of(u))
    f = _ease(u.gs_t / d.taxi_time)
    u.x, u.y = _lerp(a, b, f)
    _face(u, a, b)
    u.z = float(data.LANDED_ALTITUDE)
    if u.gs_t >= d.taxi_time:
        u.x, u.y = b
        u.angle = 0.0
        u.gs_state = REFUEL
        u.gs_t = 0.0
        u.gs_paid = False
        world.emit("gunship_landed", pid=u.owner, id=u.id, x=u.x, y=u.y)


def _update_refuel(u, world, home, d, dt: float) -> None:
    """Pay ``refuel_cost`` oil (it waits without), then ``refuel_time`` s of work."""
    u.z = float(data.LANDED_ALTITUDE)
    need = u.gs_fuel < d.fuel - 0.5 or u.ammo < u.ammo_max or u.bombs < u.bombs_max
    if not need:
        if _repair(u, world, d, dt):
            u.gs_wait = "repair"
        else:
            _finish_refuel(u, world, d)
        return
    p = world.players[u.owner]
    if not u.gs_paid:
        if p.oil < d.refuel_cost:
            u.gs_wait = "oil"
            return
        p.oil -= d.refuel_cost
        u.gs_paid = True
        u.gs_wait = ""
        world.emit("gunship_refuel", pid=u.owner, id=u.id, x=u.x, y=u.y, cost=d.refuel_cost)
    u.gs_t += dt
    repairing = _repair(u, world, d, dt)   # after the refuel is paid: it must not eat that oil
    if u.gs_t >= d.refuel_time:
        if repairing:
            u.gs_wait = "repair"
        else:
            _finish_refuel(u, world, d)


def _repair(u, world, d, dt: float) -> bool:
    """Repair on the apron, paying oil.  True while damaged and still being repaired
    (False: undamaged, or no oil left - then nothing holds it back)."""
    if u.hp >= u.max_hp - 1e-6:
        return False
    p = world.players[u.owner]
    if p.oil <= 1e-9:
        return False
    f = data.LOW_POWER_REPAIR_FACTOR if p.low_power else 1.0
    gain = min(d.repair_rate * f * dt, u.max_hp - u.hp)
    per_hp = u.defn.cost / max(1.0, u.max_hp) * d.repair_cost
    cost = gain * per_hp
    if cost > p.oil:
        gain, cost = p.oil / per_hp, p.oil
    p.oil -= cost
    u.hp = min(u.max_hp, u.hp + gain)
    return u.hp < u.max_hp - 1e-6


def _finish_refuel(u, world, d) -> None:
    u.gs_fuel = d.fuel
    u.ammo = u.ammo_max
    u.bombs = u.bombs_max
    u.gs_wait = ""
    u.gs_state = PARKED
    u.gs_t = 0.0
    if u.gs_back is not None:               # RELOAD / automatic: fly out again
        u.gs_orbit = u.gs_back
        u.gs_back = None
        u.gs_go = True
    world.emit("reloaded", pid=u.owner, id=u.id, ability="gunship", x=u.x, y=u.y)


# -- flight ------------------------------------------------------------------
def _steer(u, world, tx: float, ty: float, dt: float, speed: float = 1.0) -> None:
    from .entities import turn_toward
    desired = math.atan2(ty - u.y, tx - u.x)
    u.angle = turn_toward(u.angle, desired, u.defn.turn_rate * dt)
    sp = u.defn.speed * speed
    u.x += math.cos(u.angle) * sp * dt
    u.y += math.sin(u.angle) * sp * dt
    # it alone may fly past the map's edge and comes back (held at the edge it got stuck)
    m = world.map
    u.x = min(max(u.x, -EDGE_TILES * TILE), (m.width + EDGE_TILES) * TILE)
    u.y = min(max(u.y, -EDGE_TILES * TILE), (m.height + EDGE_TILES) * TILE)


def _climb(u, dt: float) -> None:
    if u.z < data.HELI_ALTITUDE:
        u.z = min(float(data.HELI_ALTITUDE), u.z + CLIMB * dt)


def _circle_point(u, cx: float, cy: float, r: float, turn: int = 1) -> Tuple[float, float]:
    """The point to aim at on the circle (``turn`` 1: clockwise, -1: the other way round)."""
    dx, dy = u.x - cx, u.y - cy
    dist = math.hypot(dx, dy)
    if dist > 1.8 * r:
        return cx, cy                       # far away: head for the middle first
    phi = math.atan2(dy, dx) if dist > 1.0 else u.angle
    phi += turn * ORBIT_STEP
    return cx + r * math.cos(phi), cy + r * math.sin(phi)


def _update_air(u, world, home, d, dt: float, scan: bool) -> None:
    _climb(u, dt)
    if u.defn.bomber is not None:
        u.target_id = None                  # its guns only fire in a run
        if u.gs_run and u.gs_run_phase != "attack" and load_of(u, u.gs_run) <= 0:
            clear_run(u)
        if u.gs_run:
            # (only a lack of fuel breaks a run off, and never the attack itself)
            if u.gs_run_phase != "attack" and home is not None and (
                    _must_return(u, world) or _fuel_short(u, home, d)):
                u.gs_back = u.gs_orbit      # it flies the run after the refuel
                u.gs_state = RETURN
                return
            _update_run(u, world, dt)
            return
    fol = world.get(u.gs_follow) if u.gs_follow is not None else None
    if fol is not None and fol.alive and (fol.owner == u.owner
                                          or world.is_visible_to(fol, u.owner)):
        u.gs_orbit = (fol.x, fol.y)
    elif u.gs_follow is not None:
        u.gs_follow = None                  # lost it: keep circling the last point
    if u.gs_orbit is None:
        u.gs_orbit = (u.x, u.y)
    cx, cy = u.gs_orbit
    tx, ty = _circle_point(u, cx, cy, d.orbit_px)
    _steer(u, world, tx, ty, dt)
    if not u.gs_engaged and math.hypot(cx - u.x, cy - u.y) <= ENGAGE_FACTOR * d.orbit_px:
        u.gs_engaged = True                 # the battle zone: auto attack is on from here
    _aim(u, world, scan, u.gs_engaged or u.gs_auto, fol)
    if home is not None and (_must_return(u, world) or _fuel_short(u, home, d)):
        # refuel, then back out to the circle (a Fire Bomber waits for its next run)
        u.gs_back = u.gs_orbit if u.defn.bomber is None else None
        u.gs_state = RETURN


def _fuel_short(u, home, d) -> bool:
    """So far out that the way home needs more than the ``bingo`` share of the fuel?"""
    if home is None:
        return False
    ax, ay = approach_point(home)
    eta = math.hypot(ax - u.x, ay - u.y) / max(1.0, u.defn.speed)
    return u.gs_fuel <= d.home_reserve + eta


def _update_return(u, world, home, d, dt: float, scan: bool) -> None:
    _climb(u, dt)
    if home is None:
        u.gs_state = AIR
        return
    ax, ay = approach_point(home)
    _steer(u, world, ax, ay, dt)
    _aim(u, world, scan, u.gs_auto, None)
    if math.hypot(ax - u.x, ay - u.y) <= 3.0 * TILE:
        u.gs_state = HOLD


def _update_hold(u, world, home, d, dt: float, scan: bool) -> None:
    """Circle south of the approach point (north of it near the map's south edge), flying
    east through it, until the runway and a parking slot are free, then turn in along the
    runway."""
    from .entities import angdiff
    _climb(u, dt)
    ax, ay = approach_point(home)
    r = HOLD_RADIUS * TILE
    if (math.hypot(ax - u.x, ay - u.y) <= 1.2 * TILE and abs(angdiff(u.angle, 0.0)) < 0.6
            and not runway_busy(world, home, u)):
        slot = free_slot(world, home, u)
        if slot is not None:
            bx, by = runway_start(home)
            u.gs_slot = slot
            u.gs_state = FINAL
            u.gs_t = max(1.0, math.hypot(bx - u.x, by - u.y))   # the glide path length
            return
    side = 1 if ay + 2.0 * r + TILE <= world.map.height * TILE else -1
    tx, ty = _circle_point(u, ax, ay + side * r, r, side)
    _steer(u, world, tx, ty, dt)
    _aim(u, world, scan, u.gs_auto, None)


def _update_final(u, world, home, d, dt: float) -> None:
    """Straight in to the start of the runway, sinking to the ground there."""
    from .entities import turn_toward
    b = runway_start(home)
    u.target_id = None
    dist = math.hypot(b[0] - u.x, b[1] - u.y)
    u.angle = turn_toward(u.angle, math.atan2(b[1] - u.y, b[0] - u.x), 3.0 * dt)
    step = min(dist, u.defn.speed * FINAL_SPEED * dt)
    if dist > 1.0:
        u.x += (b[0] - u.x) / dist * step
        u.y += (b[1] - u.y) / dist * step
    dist = math.hypot(b[0] - u.x, b[1] - u.y)
    frac = max(0.0, min(1.0, dist / max(1.0, u.gs_t)))
    u.z = data.LANDED_ALTITUDE + (data.HELI_ALTITUDE - data.LANDED_ALTITUDE) * frac
    if dist <= 3.0:
        u.x, u.y = b
        u.z = float(data.LANDED_ALTITUDE)
        u.angle = 0.0
        u.gs_state = ROLLIN
        u.gs_t = 0.0
        u.gs_follow = None


def _aim(u, world, scan: bool, allowed: bool, follow) -> None:
    """Pick what to shoot: the followed target when it can be hit, else the best enemy in
    reach - the latter only when ``allowed`` (auto attack: in the battle zone, or AUTO ATTACK
    on its way) and on a ``scan`` tick; without it a gunship holds its fire unless it was
    told what to attack."""
    if u.defn.bomber is not None:
        u.target_id = None                  # (attack runs only)
        return
    if not allowed and (follow is None or not follow.alive):
        t0 = world.get(u.target_id) if u.target_id is not None else None
        if t0 is None or u.auto_target:
            u.target_id = None
    t = world.get(u.target_id) if u.target_id is not None else None
    if t is not None and (not t.alive or not u.can_attack(t)
                          or not world.is_visible_to(t, u.owner)):
        u.target_id = t = None
    if follow is not None and follow.alive and world.hostile(follow.owner, u.owner) \
            and u.can_attack(follow) and world.is_visible_to(follow, u.owner):
        u.target_id = follow.id
        u.auto_target = False
        return
    if t is None and scan and allowed:
        found = world.find_target(u)
        if found is not None:
            u.target_id = found.id
            u.auto_target = True


# ---------------------------------------------------------------------------
# flares (called from World.update with every gunship)
# ---------------------------------------------------------------------------
def flare_defence(world, gunships: Iterable) -> None:
    """Each airborne gunship with a charge decoys the nearest incoming rocket / missile
    aimed at it within ``flare_range`` (the rocket burns out beside it)."""
    for u in gunships:
        if not u.alive or u.gs_flares <= 0 or u.gs_state not in AIRBORNE:
            continue
        d = u.defn.gunship
        best = None
        bd = 1e18
        for p in world.projectiles:
            if not p.alive or p.target_id != u.id or world.allied(p.owner, u.owner):
                continue
            if p.kind not in ("rocket", "missile"):
                continue
            dist = math.hypot(p.x - u.x, p.y - u.y)
            if dist <= d.flare_px and dist < bd:
                best, bd = p, dist
        if best is not None:
            best.alive = False
            if u.gs_flares >= d.flares:
                u.gs_flare_t = d.flare_reload
            u.gs_flares -= 1
            world.emit("flare", pid=u.owner, id=u.id, x=u.x, y=u.y, z=u.z,
                       px=best.x, py=best.y, weapon=best.weapon_id)
