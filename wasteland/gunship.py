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
apron costs ``refuel_cost`` oil and reloads the magazine.  With the upgrade two flares (20 s reload each)
decoy rockets aimed at it.  A sandstorm calls it home; a gunship that runs out of fuel in
the air crashes; one without an airfield circles until then.

The Fire Bomber (``UnitDef.bomber``, section 89) shares all of it - runway, apron, fuel -
but instead of shooting from its circle it flies *attack runs* along a line
(:func:`cmd_run`): ``approach`` the point ``line_up`` tiles before the line, ``line`` up on
it, then drop the barrels / empty the machine cannons along it.  One load of each; with
both spent (or the fuel low) it goes home, reloads and comes back to the battle zone.

Planes also land in the open (section 97): LAND on the map finds a straight free strip
(:func:`find_strip`), ``field_in`` -> ``field_final`` -> ``field_roll`` -> ``field``; a
tanker brings oil for the engines (:func:`take_oil`), ammunition is only loaded at home;
``field_out`` turns and takes off again.  A plane that cannot reach its runway any more
sets down like that by itself.  :func:`range_check` keeps orders inside the fuel range.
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
FIELD_IN = "field_in"        # section 97: lining up with a strip in the open
FIELD_FINAL = "field_final"
FIELD_ROLL = "field_roll"    # landing roll
FIELD = "field"              # standing there
FIELD_OUT = "field_out"      # turning and taking off again

AIRBORNE = (AIR, RETURN, HOLD, FINAL, FIELD_IN, FIELD_FINAL)
GROUND = (PARKED, TAXI_OUT, ROLL, ROLLIN, TAXI_IN, REFUEL)
FIELD_GROUND = (FIELD_ROLL, FIELD, FIELD_OUT)
#: states that use the runway (nobody else takes off or lands meanwhile)
RUNWAY_STATES = (TAXI_OUT, ROLL, ROLLIN, FINAL)
#: states in which a unit holds one of the parking slots
#: A gunship is a classic (fixed-wing) aircraft: it parks on three neighbouring apron spots
#: (the smaller Fire Bomber on one: ``GunshipDef.bay``).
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
#: landing in the open (section 97)
STRIP_TILES = 4.0            # length of the free strip
STRIP_SEARCH = 5             # tiles around the click a strip is looked for
STRIP_GLIDE = 5.0            # tiles it lines up before the strip
FIELD_TURN = 1.4             # rad/s turning on the spot before the take-off
TURN_RESERVE = 6.0           # s of fuel for turns in a planned flight
QUEUE_RESERVE = 10.0         # s of fuel per other plane on its way to the same runway
DIVERT_FUEL = 15.0           # s: with less it looks for a strip when the runway is out of reach
DIVERT_SEARCH = 12           # tiles around it
SHIFT_SPEED = 20.0           # px/s: a parked bomber making room for a gunship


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
    y = a[1]
    if n == 1:                              # single spots are staggered: wings overlap less
        y += data.AIRFIELD_STAGGER[s] * TILE
    return ((a[0] + z[0]) / 2.0, y)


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
    """Parking spots of airfield ``b`` that are taken: three for every gunship (one for a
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
    bays = range(len(data.AIRFIELD_SPOTS) - n + 1)
    # (small planes from the far end: the three spots of a gunship stay free)
    for s in (reversed(bays) if n == 1 else bays):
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


def spots_booked(world, b) -> int:
    """Spots of airfield ``b`` that belong to somebody: its planes (also those in the air:
    they come back), the planes in its queue and the helicopters on the apron."""
    n = sum(bay_of(u) for u in gunships_of(world, b))
    for it in b.queue:
        g = data.unit_def(b.faction, it["role"]).gunship
        n += g.bay if g is not None else 0
    return n + sum(1 for u in world.entities.values()
                   if u.kind == "unit" and u.alive and u.defn.gunship is None
                   and u.dock_id == b.id and u.dock_spot >= 0)


def can_order(world, b, udef) -> bool:
    """May airfield ``b`` build another plane ``udef`` (section 97)?"""
    return spots_booked(world, b) + udef.gunship.bay <= len(data.AIRFIELD_SPOTS)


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
# fuel range (section 97)
# ---------------------------------------------------------------------------
def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def range_check(world, u, x: float, y: float, one_way: bool = False) -> str:
    """Can plane ``u`` fly to (x, y) and home again?  ``""``: yes; ``"fuel"``: not with the
    fuel on board; ``"far"``: not even with full tanks.  ``one_way``: it lands there."""
    d = u.defn.gunship
    home = _home(world, u) or nearest_airfield(world, u)
    v = max(1.0, u.defn.speed)
    left = 0.0
    if not one_way:
        if home is None:
            return ""
        back = _dist(x, y, *approach_point(home)) / v
        left = max(d.bingo * d.fuel, d.home_reserve + back)
    if home is not None:
        out = _dist(x, y, *runway_end(home)) / v
        if out + left + TURN_RESERVE > d.fuel:
            return "far"
    if u.gs_state in AIRBORNE or u.gs_state in FIELD_GROUND:
        if _dist(u.x, u.y, x, y) / v + left + TURN_RESERVE > u.gs_fuel:
            return "fuel"
    return ""


def _refuse(world, u, reason: str) -> bool:
    world.emit("cannot_move", pid=u.owner, id=u.id, ids=[u.id], reason=reason)
    return False


FAR_REASON = "Too far: the fuel does not last for the way back"
DRY_REASON = "Not enough fuel - send a loaded harvester or tanker to the plane"


def _leave_strip(u) -> None:
    """A new order ends a landing in the open; a plane standing there takes off."""
    u.gs_homebound = False
    if u.gs_state in (FIELD_IN, FIELD_FINAL):
        u.gs_state = AIR
        u.gs_strip = None
    elif u.gs_state in (FIELD_ROLL, FIELD):
        u.gs_go = True
    elif u.gs_state != FIELD_OUT:
        u.gs_strip = None


# ---------------------------------------------------------------------------
# commands (World.cmd_* hand gunships over; see World.split_gunships)
# ---------------------------------------------------------------------------
def cmd_orbit(world, u, x: float, y: float, follow: Optional[int] = None) -> bool:
    """Circle (x, y) - or follow target ``follow`` - shooting everything in reach.  A Fire
    Bomber told to attack ``follow`` flies a run over it instead."""
    x, y = world.clamp_point(x, y)
    if u.defn.bomber is not None and follow is not None:
        t = world.get(follow)
        kind = run_load(u)
        if t is not None and not t.air_layer:
            return cmd_run(world, u, kind, x, y, math.atan2(y - u.y, x - u.x))
        follow = None
    reach = range_check(world, u, x, y)
    if reach == "far":
        return _refuse(world, u, FAR_REASON)
    if reach and u.gs_state in FIELD_GROUND:
        return _refuse(world, u, DRY_REASON)
    clear_run(u)
    _leave_strip(u)
    u.gs_orbit = (x, y)
    u.gs_follow = follow
    u.target_id = None
    u.gs_engaged = False                    # auto attack comes on again in the battle zone
    st = u.gs_state
    if st == PARKED:
        u.gs_go = True
    elif st in AIRBORNE:
        if reach or (st in (RETURN, HOLD, FINAL) and _must_return(u, world)):
            u.gs_back = (x, y)              # out of fuel / ammunition: refuel first
            if u.gs_state == AIR:
                u.gs_state = RETURN
        else:
            u.gs_state = AIR                # (a go-around on the final approach)
            u.gs_back = None
    elif st in (ROLLIN, TAXI_IN, REFUEL):
        u.gs_back = (x, y)                  # after the refuel it flies out again
    # TAXI_OUT / ROLL: the new point is used as soon as it is up
    return True


def cmd_stop(world, u) -> None:
    """Stop: circle where it is (an airborne gunship), or stay parked."""
    clear_run(u)
    if u.gs_state in (FIELD_IN, FIELD_FINAL):
        _leave_strip(u)
    u.gs_homebound = False
    u.gs_follow = None
    u.gs_back = None
    u.gs_go = False
    u.target_id = None
    if u.gs_state in (AIR, ):
        u.gs_orbit = (u.x, u.y)
        u.gs_engaged = True                 # it circles right here


def cmd_land(world, u, back: bool = False) -> bool:
    """RETURN HOME / RELOAD: back to the airfield, refuel and reload.  ``back`` (RELOAD):
    then fly out to the circle again.  Returns False when there is no airfield."""
    st = u.gs_state
    if st in GROUND:
        clear_run(u)
        u.gs_strip = None
        if st in (REFUEL, TAXI_IN, ROLLIN):
            u.gs_back = u.gs_orbit if back else None
        elif st == PARKED:
            u.gs_go = False
        else:
            u.gs_homebound = not back       # already rolling: once round and in again
        return True
    b = _home(world, u) or nearest_airfield(world, u)
    if b is None:
        return False
    if st in FIELD_GROUND and (_dist(u.x, u.y, *approach_point(b)) / max(1.0, u.defn.speed)
                               + u.defn.gunship.home_reserve + TURN_RESERVE > u.gs_fuel):
        _refuse(world, u, DRY_REASON)
        return True                         # (there is an airfield: it said why)
    clear_run(u)
    _leave_strip(u)
    u.gs_home = b.id
    u.gs_back = (u.gs_orbit or (u.x, u.y)) if back else None
    if st in FIELD_GROUND:
        u.gs_homebound = True
    elif u.gs_state == AIR:
        u.gs_state = RETURN
    return True


def cmd_land_at(world, u, x: float, y: float) -> str:
    """LAND in the open near (x, y) (section 97).  Returns the reason of a refusal."""
    if u.gs_state in FIELD_GROUND or u.gs_state in (ROLLIN, TAXI_IN, REFUEL):
        return "Still on the ground"
    x, y = world.clamp_point(x, y)
    reach = range_check(world, u, x, y, one_way=True)
    if reach:
        return "Too far: the fuel does not last"
    strip = find_strip(world, u, x, y)
    if strip is None:
        return "No room for a plane to land there"
    clear_run(u)
    u.gs_homebound = False
    u.gs_follow = u.gs_back = None
    u.target_id = None
    u.gs_strip = strip
    u.gs_orbit = (strip[2], strip[3])
    if u.gs_state == PARKED:
        u.gs_go = True
    elif u.gs_state in AIRBORNE:
        u.gs_state = FIELD_IN
    return ""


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
    x, y = world.clamp_point(x, y)
    reach = range_check(world, u, x, y)
    home_first = u.gs_state in (ROLLIN, TAXI_IN, REFUEL) or (
        u.gs_state in AIRBORNE and (_must_return(u, world) or bool(reach)))
    if load_of(u, kind) <= 0 and not home_first:
        return False
    if reach == "far":
        return _refuse(world, u, FAR_REASON)
    if reach and u.gs_state in FIELD_GROUND:
        return _refuse(world, u, DRY_REASON)
    _leave_strip(u)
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


def _join_line(u, world, px: float, py: float, c: float, s: float, off: float,
               dt: float) -> None:
    """Steer for point (px, py) of a line so that it passes it in the line's direction
    (c, s): on a circle that touches the line there, on its own side (``off``) of it."""
    side = 1 if off >= 0.0 else -1
    r = RUN_CIRCLE * u.defn.speed / u.defn.turn_rate
    px, py = px - side * r * s, py + side * r * c
    ex, ey = u.x - px, u.y - py
    d = math.hypot(ex, ey)
    phi = math.atan2(ey, ex)
    phi += side * (math.acos(r / d) if d > 1.15 * r else ORBIT_STEP)
    _steer(u, world, px + r * math.cos(phi), py + r * math.sin(phi), dt)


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
        _join_line(u, world, cx + ix * c, cy + ix * s, c, s, off, dt)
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
            world.kill(u, blast=True)       # it burns with its airfield (not in the open)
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
        if not (st in (FINAL, FIELD_FINAL) or (st == HOLD and not runway_busy(world, home, u)
                                and free_slot(world, home, u) is not None)):
            u.gs_fuel -= dt
            if (st in (AIR, RETURN, HOLD) and u.gs_run_phase != "attack"
                    and u.gs_fuel <= DIVERT_FUEL
                    and int(u.gs_fuel / 2.0) != int((u.gs_fuel + dt) / 2.0)
                    and (home is None or st == HOLD or not _reaches(u, home))
                    and _divert(u, world)):
                st = u.gs_state
        if u.gs_fuel <= 0.0:
            u.gs_fuel = 0.0
            world.emit("gunship_crash", pid=u.owner, id=u.id, x=u.x, y=u.y, z=u.z)
            world.kill(u, blast=True)
            return
        if world.storm_on and st == AIR and home is not None:
            clear_run(u)
            u.gs_back = None                # the sandstorm calls it home
            u.gs_strip = None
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
    elif st == FIELD_IN:
        _update_field_in(u, world, dt)
    elif st == FIELD_FINAL:
        _update_field_final(u, world, dt)
    elif st == FIELD_ROLL:
        _update_field_roll(u, world, d, dt)
    elif st == FIELD:
        _update_field(u, world, d)
    elif st == FIELD_OUT:
        _update_field_out(u, world, d, dt)
    if st in GROUND or st in FIELD_GROUND:
        u.target_id = None
    if u.gs_state not in (AIR, RETURN, HOLD) or u.target_id is None:
        u.gs_guns = []


#: flare reload time and range of a helicopter (section 102)
_HELI_FLARES = data.GunshipDef()


def _tick_flares(u, d, dt: float) -> None:
    if u.gs_flares < u.flares_max:
        u.gs_flare_t -= dt
        if u.gs_flare_t <= 0.0:
            u.gs_flares += 1
            u.gs_flare_t = d.flare_reload if u.gs_flares < u.flares_max else 0.0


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
    if bay_of(u) == 1 and u.gs_slot < BAY_SPOTS and _gunship_expected(world, home):
        far = free_slot(world, home, u)     # make room: a gunship needs the first three
        if far is not None and far >= BAY_SPOTS:
            u.gs_slot = far
    sx, sy = slot_xy(home, u.gs_slot, bay_of(u))
    off = _dist(u.x, u.y, sx, sy)
    if off > 0.0:
        f = min(1.0, SHIFT_SPEED * dt / off)
        u.x, u.y = _lerp((u.x, u.y), (sx, sy), f)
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


def _gunship_expected(world, b) -> bool:
    """Has (or builds) airfield ``b`` a plane that needs the big bay?"""
    return (any(bay_of(g) > 1 for g in gunships_of(world, b))
            or any((data.unit_def(b.faction, it["role"]).gunship or data.GunshipDef(bay=1)).bay > 1
                   for it in b.queue))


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
        _airborne_now(u)
        if u.gs_orbit is None:
            u.gs_orbit = world.clamp_point(b[0] + 6 * TILE, b[1])
        world.emit("gunship_liftoff", pid=u.owner, id=u.id, x=u.x, y=u.y)


def _airborne_now(u) -> None:
    """Off the ground: on to the circle, to a strip in the open, or home."""
    u.gs_engaged = False                    # auto attack waits for the battle zone
    u.gs_state = RETURN if u.gs_homebound else (FIELD_IN if u.gs_strip is not None else AIR)
    u.gs_homebound = False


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
    u.gs_t += dt * (data.LOW_POWER_RESUPPLY_FACTOR if p.low_power else 1.0)
    repairing = _repair(u, world, d, dt)   # after the refuel is paid: it must not eat that oil
    if u.gs_t >= d.refuel_time:
        if repairing:
            u.gs_wait = "repair"
        else:
            _finish_refuel(u, world, d)


def _repair(u, world, d, dt: float) -> bool:
    """Repair on the apron (planes and helicopters), paying oil.  True while damaged and still being repaired
    (False: undamaged, or no oil left - then nothing holds it back)."""
    if u.hp >= u.max_hp - 1e-6:
        return False
    p = world.players[u.owner]
    if p.oil <= 1e-9 or p.low_power:      # (section 114: no repair without power)
        return False
    gain = min(d.repair_rate * dt, u.max_hp - u.hp)      # (d: the rates of a plane)
    per_hp = u.defn.cost / max(1.0, u.max_hp) * d.repair_cost
    cost = gain * per_hp
    if cost > p.oil:
        gain, cost = p.oil / per_hp, p.oil
    p.oil -= cost
    u.hp = min(u.max_hp, u.hp + gain)
    return u.hp < u.max_hp - 1e-6


#: a helicopter on the apron is repaired at the rate and price of the planes
_HELI_REPAIR = data.GunshipDef()


def repair_helicopter(u, world, dt: float) -> bool:
    """The airfield's crew works on helicopter ``u`` on its apron; True: not finished."""
    hurt = u.hp < u.max_hp - 1e-6
    going = _repair(u, world, _HELI_REPAIR, dt)
    if hurt and not going and u.hp >= u.max_hp - 1e-6:
        world.emit("repair_finished", pid=u.owner, id=u.id, station=u.dock_id, x=u.x, y=u.y,
                   airport=True)
    return going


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
                    _must_return(u, world) or _fuel_short(u, home, d, world)):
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
    if home is not None and (_must_return(u, world) or _fuel_short(u, home, d, world)):
        # refuel, then back out to the battle zone (the AI sends its Fire Bombers itself)
        u.gs_back = (None if u.defn.bomber is not None and world.players[u.owner].is_ai
                     else u.gs_orbit)
        u.gs_state = RETURN


def _fuel_short(u, home, d, world) -> bool:
    """So far out that the way home (and the queue there) needs more than the ``bingo``
    share of the fuel?"""
    if home is None:
        return False
    ax, ay = approach_point(home)
    eta = math.hypot(ax - u.x, ay - u.y) / max(1.0, u.defn.speed)
    queue = sum(1 for o in gunships_of(world, home)
                if o is not u and o.gs_state in (RETURN, HOLD, FINAL))
    return u.gs_fuel <= d.home_reserve + eta + QUEUE_RESERVE * queue


def _reaches(u, home) -> bool:
    """Is the fuel enough for the straight way to the runway?"""
    return u.gs_fuel >= _dist(u.x, u.y, *approach_point(home)) / max(1.0, u.defn.speed)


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
    if _glide(u, runway_start(home), dt):
        u.angle = 0.0
        u.gs_state = ROLLIN
        u.gs_t = 0.0
        u.gs_follow = None


def _glide(u, b: Tuple[float, float], dt: float) -> bool:
    """One tick of a final approach to ``b`` (``gs_t``: its length); True on the ground."""
    from .entities import turn_toward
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
    if dist > 3.0:
        return False
    u.x, u.y = b
    u.z = float(data.LANDED_ALTITUDE)
    return True


# -- landing in the open (section 97) -----------------------------------------
def _strip_clear(world, u, ax: float, ay: float, c: float, s: float, seen: dict,
                 taken) -> bool:
    """Is the strip from (ax, ay) in direction (c, s) flat, passable, unbuilt ground on one
    level, clear of other planes standing in the open?"""
    hw = 0.75 * TILE if bay_of(u) > 1 else 0.5 * TILE
    n = int(STRIP_TILES * 2)
    level = None
    for i in range(n + 1):
        px, py = ax + c * i * TILE / 2.0, ay + s * i * TILE / 2.0
        for q in (0.0, -hw, hw):
            t = (int((px - s * q) // TILE), int((py + c * q) // TILE))
            if t not in seen:
                seen[t] = world.level_at(*t) if world._storm_ground_ok(*t) else None
            if seen[t] is None or (level is not None and seen[t] != level):
                return False
            level = seen[t]
        if any(_dist(px, py, ox, oy) < u.radius + r for ox, oy, r in taken):
            return False
    if not world._spot_free(ax + c * STRIP_TILES * TILE, ay + s * STRIP_TILES * TILE, u):
        return False
    return True


def _field_planes(world, u) -> list:
    """(x, y, radius) of the other planes standing (or about to stand) in the open."""
    out = []
    for o in world.entities.values():
        if o.kind != "unit" or not o.alive or o is u or o.defn.gunship is None:
            continue
        if o.gs_state in FIELD_GROUND:
            out.append((o.x, o.y, o.radius))
        elif o.gs_strip is not None:
            out.append((o.gs_strip[2], o.gs_strip[3], o.radius))
    return out


def find_strip(world, u, x: float, y: float, search: int = STRIP_SEARCH
               ) -> Optional[Tuple[float, float, float, float]]:
    """The free landing strip (start x, y, end x, y) nearest (x, y), in the direction that
    needs the least turning."""
    from .entities import angdiff
    seen: dict = {}
    taken = _field_planes(world, u)
    tx, ty = int(x // TILE), int(y // TILE)
    half = STRIP_TILES * TILE / 2.0
    for r in range(search + 1):
        best, bests = None, 1e18
        for oy in range(-r, r + 1):
            for ox in range(-r, r + 1):
                if max(abs(ox), abs(oy)) != r:
                    continue
                mx, my = (tx + ox + 0.5) * TILE, (ty + oy + 0.5) * TILE
                want = math.atan2(my - u.y, mx - u.x)
                for k in range(8):
                    a = k * math.pi / 4.0
                    cost = _dist(mx, my, x, y) / TILE + 2.0 * abs(angdiff(want, a))
                    if cost >= bests:
                        continue
                    c, s = math.cos(a), math.sin(a)
                    ax, ay = mx - c * half, my - s * half
                    if _strip_clear(world, u, ax, ay, c, s, seen, taken):
                        best, bests = (ax, ay, mx + c * half, my + s * half), cost
        if best is not None:
            return best
    return None


def _takeoff_strip(world, u) -> Optional[Tuple[float, float, float, float]]:
    """A free strip starting where the plane stands: back the way it came, else any."""
    seen: dict = {}
    taken = _field_planes(world, u)
    back = u.angle + math.pi
    ln = STRIP_TILES * TILE
    for k in (0, 1, -1, 2, -2, 3, -3, 4):
        a = back + k * math.pi / 4.0
        c, s = math.cos(a), math.sin(a)
        if _strip_clear(world, u, u.x, u.y, c, s, seen, taken):
            return (u.x, u.y, u.x + c * ln, u.y + s * ln)
    return None


def _divert(u, world) -> bool:
    """The runway is out of reach (or stays blocked): set down on the next free strip."""
    strip = find_strip(world, u, u.x, u.y, DIVERT_SEARCH)
    if strip is None:
        return False
    clear_run(u)
    u.gs_strip = strip
    u.gs_back = u.gs_follow = None
    u.gs_state = FIELD_IN
    world.emit("gunship_divert", pid=u.owner, id=u.id, role=u.role, x=strip[2], y=strip[3])
    return True


def _strip_dir(u) -> Tuple[float, float, float]:
    ax, ay, bx, by = u.gs_strip
    ln = max(1.0, _dist(ax, ay, bx, by))
    return (bx - ax) / ln, (by - ay) / ln, ln


def _update_field_in(u, world, dt: float) -> None:
    """Line up with the strip."""
    from .entities import angdiff
    _climb(u, dt)
    if u.gs_strip is None:
        u.gs_state = AIR
        return
    ax, ay = u.gs_strip[:2]
    c, s, _ln = _strip_dir(u)
    dx, dy = u.x - ax, u.y - ay
    along, off = dx * c + dy * s, -dx * s + dy * c
    if (-2.0 * STRIP_GLIDE * TILE < along < -0.6 * STRIP_GLIDE * TILE and abs(off) < TILE
            and abs(angdiff(u.angle, math.atan2(s, c))) < 0.5):
        if not _strip_clear(world, u, ax, ay, c, s, {}, _field_planes(world, u)):
            u.gs_strip = find_strip(world, u, ax, ay)       # something stands there now
            if u.gs_strip is None:
                u.gs_state = AIR
                _refuse(world, u, "No room for a plane to land there")
            return
        u.gs_state = FIELD_FINAL
        u.gs_t = max(1.0, _dist(u.x, u.y, ax, ay))
        return
    ix = -STRIP_GLIDE * TILE
    _join_line(u, world, ax + ix * c, ay + ix * s, c, s, off, dt)


def _update_field_final(u, world, dt: float) -> None:
    if _glide(u, u.gs_strip[:2], dt):
        c, s, _ln = _strip_dir(u)
        u.angle = math.atan2(s, c)
        u.gs_state = FIELD_ROLL
        u.gs_t = 0.0


def _update_field_roll(u, world, d, dt: float) -> None:
    u.gs_t += dt
    f = 1.0 - (1.0 - _ease(u.gs_t / d.roll_time)) ** 2      # braking
    u.x, u.y = _lerp(u.gs_strip[:2], u.gs_strip[2:], f)
    u.z = float(data.LANDED_ALTITUDE)
    if u.gs_t >= d.roll_time:
        u.x, u.y = u.gs_strip[2:]
        u.gs_state = FIELD
        u.gs_t = 0.0
        world.emit("gunship_landed", pid=u.owner, id=u.id, x=u.x, y=u.y, field=True)


def _update_field(u, world, d) -> None:
    """Standing in the open: a tanker can bring oil, nothing is reloaded or repaired."""
    u.z = float(data.LANDED_ALTITUDE)
    u.gs_wait = ""
    if not u.gs_go:
        return
    if world.storm_on:
        u.gs_wait = "storm"
        return
    if world.tick % 15 != u.id % 15 and u.gs_t > 0.0:
        u.gs_wait = "strip"                 # (looks again twice a second)
        return
    u.gs_t = 1.0
    strip = _takeoff_strip(world, u)
    if strip is None:
        u.gs_wait = "strip"
        return
    u.gs_strip = strip
    u.gs_go = False
    u.gs_state = FIELD_OUT
    u.gs_t = 0.0
    world.emit("gunship_taxi", pid=u.owner, id=u.id, x=u.x, y=u.y)


def _update_field_out(u, world, d, dt: float) -> None:
    from .entities import angdiff, turn_toward
    c, s, _ln = _strip_dir(u)
    a = math.atan2(s, c)
    if u.gs_t <= 0.0 and abs(angdiff(u.angle, a)) > 0.01:
        u.angle = turn_toward(u.angle, a, FIELD_TURN * dt)
        return
    u.angle = a
    u.gs_t += dt
    f = min(1.0, u.gs_t / d.roll_time)
    u.x, u.y = _lerp(u.gs_strip[:2], u.gs_strip[2:], f * f)
    if f > 0.65:
        u.z = data.LANDED_ALTITUDE + (LIFT_Z - data.LANDED_ALTITUDE) * _ease((f - 0.65) / 0.35)
    if f >= 1.0:
        u.z = LIFT_Z
        u.gs_strip = None
        _airborne_now(u)
        if u.gs_orbit is None:
            u.gs_orbit = (u.x, u.y)
        world.emit("gunship_liftoff", pid=u.owner, id=u.id, x=u.x, y=u.y)


def wants_oil(u) -> bool:
    """A plane standing in the open whose tanks are not full."""
    return (u.defn.gunship is not None and u.alive and u.gs_state == FIELD
            and u.gs_fuel < u.defn.gunship.fuel - 0.5)


def take_oil(u, amount: float) -> float:
    """Fill up to ``amount`` oil from a tanker into the tanks (fuel only); the oil used."""
    d = u.defn.gunship
    per_s = d.refuel_cost / d.fuel          # oil per second of flight
    used = min(amount, (d.fuel - u.gs_fuel) * per_s)
    u.gs_fuel = min(d.fuel, u.gs_fuel + used / per_s)
    return used


def _cannon_target(e) -> bool:
    """Work for the cannon: buildings, ships, heavy and medium vehicles; the rest (infantry
    and light vehicles) is the gatling's."""
    return e.kind == "building" or e.defn.naval or e.defn.armor in ("heavy", "medium")


def _gatling_target(e) -> bool:
    return not _cannon_target(e)


def _gun_ok(u, world, e) -> bool:
    from .entities import gap
    return (e is not None and e.alive and world.hostile(e.owner, u.owner) and u.can_attack(e)
            and not (e.kind == "unit" and e.hidden) and world.is_visible_to(e, u.owner)
            and gap(u, e) <= u.reach_vs(world, e))


def _aim(u, world, scan: bool, allowed: bool, follow) -> None:
    """:func:`_aim_main`, then a target for each gun (section 108): the best of the kind it is
    made for in reach, else the main target.  Guns that are not ``allowed`` to pick for
    themselves only shoot at the main target."""
    _aim_main(u, world, scan, allowed, follow)
    main = world.get(u.target_id) if u.target_id is not None else None
    if u.defn.bomber is not None or main is None:
        u.gs_guns = []
        return
    old = u.gs_guns
    guns = []
    for i, w in enumerate(u.weapons):
        suits = _cannon_target if w.id == "gunship_cannon" else _gatling_target
        pick = main
        if allowed and not (suits(main) and _gun_ok(u, world, main)):
            cur = world.get(old[i]) if i < len(old) and old[i] is not None else None
            if cur is not None and cur is not main and suits(cur) and _gun_ok(u, world, cur):
                pick = cur
            elif scan:
                pick = world.find_target(u, only=suits) or main
        guns.append(pick.id)
    u.gs_guns = guns


def fire_guns(u, world, dt: float, can_fire: bool = True) -> None:
    """``Unit.update_weapons`` of a Gunship: every side gun swivels to its own target."""
    from .entities import gap
    cds = u.cooldowns
    for i, w in enumerate(u.weapons):
        cds[i] = max(0.0, cds[i] - dt)
        t = world.get(u.gs_guns[i]) if i < len(u.gs_guns) else None
        if (not can_fire or cds[i] > 0.0 or t is None or not t.alive or u.ammo <= 0
                or (t.kind == "unit" and t.hidden and world.hostile(t.owner, u.owner))
                or not u.weapon_hits(w, t) or gap(u, t) > u.weapon_reach(world, w, t)
                or world.line_blocked(u, w, t.x, t.y, t)):
            continue
        world.fire(u, w, t)
        cds[i] = w.cooldown
        u.last_fire = world.time
        u.ammo -= 1
        if u.ammo <= 0:
            world.emit("ammo_empty", pid=u.owner, id=u.id, x=u.x, y=u.y)


def _aim_main(u, world, scan: bool, allowed: bool, follow) -> None:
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
def tick_heli_flares(u, dt: float) -> None:
    """Reload the flare of a helicopter (section 102); same times as a gunship's."""
    _tick_flares(u, _HELI_FLARES, dt)


def flare_defence(world, gunships: Iterable) -> None:
    """Each airborne gunship with a charge decoys the nearest incoming rocket / missile
    aimed at it within ``flare_range`` (the rocket burns out beside it)."""
    for u in gunships:
        d = u.defn.gunship
        if not u.alive or u.gs_flares <= 0 or \
                not (u.gs_state in AIRBORNE if d is not None else u.air_layer):
            continue
        d = d or _HELI_FLARES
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
            if u.gs_flares >= u.flares_max:
                u.gs_flare_t = d.flare_reload
            u.gs_flares -= 1
            world.emit("flare", pid=u.owner, id=u.id, x=u.x, y=u.y, z=u.z,
                       px=best.x, py=best.y, weapon=best.weapon_id)
