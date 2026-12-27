"""WorldRenderer: draws the battlefield (terrain, entities, effects, overlays).

Draw order (all clipped to ``camera.view_rect``)::

    terrain -> decals -> ruins -> building + ground-unit shadows
    -> buildings and ground units (y-sorted together; construction progress;
       buildings with a drivable pad sort by their back row, so units parked
       on the pad are drawn on top of it)
    -> projectiles (shells, rockets, falling bombs)
    -> air-unit shadows -> air units (+ animated rotors, a carried vehicle
       hanging on its cable below a transport helicopter)
    -> repair arcs between a repair station's rigs and the unit on its pad,
       bulldozer / engineer repair sparks, planted sabotage charges
    -> effects -> fog of war
    -> overlays: selection markers, health bars, harvester cargo pips,
       rally point of a selected producer, the viewer's artillery marks,
       recon reveals and scanner radar rings, placement ghost (wall lines
       too), drag rectangle

Feature update 3 (ARCHITECTURE.md section 10): concrete walls are drawn
joined toward their neighbours (``World.wall_links``), switched-off
buildings dark with a power-off icon, fortified artillery / heavies
with their outriggers (and the trophy launcher once researched), an own
hidden sniper semi-transparent (enemy hidden snipers are never drawn), a
dropped scanner box under its parachute and with a blinking beacon, and deep
oil fields with a subtle marker.

Faction update (ARCHITECTURE.md section 11): burning fields
(``world.fires``) as a glowing, charred bed under flickering flame tongues
with smoke, fading out with ``fire_strength`` (napalm burns hotter); burning
oil rigs with big flames on the derrick and a black smoke column; units
standing in fire lick flames; flame blobs, tumbling burning barrels with
their ground shadow and cruise missiles climbing on their arc; the
catapult's throwing arm (turret variants after each throw) and the missile
launcher's erector rising with the load (building overlays); the camera
shakes near big blasts (``Effects.shake_offset``).

The renderer never mutates the world. It is written against the documented
entity attributes with duck typing (see ARCHITECTURE.md, section 5), so it
works with any object exposing those attributes.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, Optional, Tuple

import pygame

from . import data, models, stormfx
from .effects import BOOST_PX, ROCKET_JET, launch_shift, projectile_lift, shooter_air
from .sprites import bridge_approach_decals, bridge_origin, clip_to_water, waterfront_decal
from .settings import HEIGHT_SCALE, LIGHT_DIR, TILE

#: coarse cull margin (px) round a bridge's sprite box: more than the
#: farthest its sprites reach past the box (a high deck's shadow, cast on the
#: water far below, about 75 px); the exact cull uses the sprites' rects
BRIDGE_CULL_PAD = TILE + 96

K = HEIGHT_SCALE
# ground offset of a shadow cast from height z (light from the north-west)
_SHADOW_DX = -LIGHT_DIR[0] / LIGHT_DIR[2]
_SHADOW_DY = -LIGHT_DIR[1] / LIGHT_DIR[2]
# Aircraft cast their shadow with a shortened light offset.  The true offset
# (z * (0.64, 0.79), ~(31, 38) px at cruising altitude) on top of the
# z * HEIGHT_SCALE lift of the sprite would put the shadow ~75 px from the
# aircraft, where it no longer reads as its shadow; the lift alone already
# conveys the altitude.
AIR_SHADOW_SCALE = 0.35

_OWN_SEL = (120, 255, 140)
_ENEMY_SEL = (255, 96, 72)
_HOVER = (230, 230, 210)
_OIL = (236, 176, 48)
_BOMB = (226, 96, 58)
_SALVO = (250, 150, 60)
_CARGO = (230, 190, 90)
_AMMO = (250, 214, 90)
_MARK = (255, 70, 50)
_SCAN = (110, 230, 255)
#: a long-range shooter glimpsed by its muzzle flash (data.MUZZLE_FLASH)
_FLASH = (255, 90, 50)
_FORTIFY = (200, 200, 120)
_CHARGE = (255, 60, 40)
_THROW = (240, 120, 50)
_MISSILE = (235, 235, 225)
#: the Longbow's weapons: all of them are the one rocket on its rail (section 112)
_LONGBOW_ROCKETS = ("tank_rocket", "tank_rocket_aa", "tank_rocket_dz_air", "tank_rocket_dz_ground")

# base intensity of each kind of burning field (napalm burns hotter)
_FIRE_BASE = {"patch": data.FLAME_PATCH.intensity, "barrel": data.BARREL_FIRE.intensity,
              "rig": data.RIG_FIRE.intensity}


def _hp_color(r: float) -> Tuple[int, int, int]:
    if r > 0.6:
        return (70, 220, 70)
    if r > 0.3:
        return (235, 210, 50)
    return (230, 60, 40)


#: outline of a blueprint (section 130)
_PLAN = (130, 200, 255)


class _Remembered:
    """Snapshot of an enemy building as the viewer last saw it.

    Has the attributes ``_draw_building`` needs, so it is drawn exactly like
    the real thing (and then darkened by the fog on top).
    """

    __slots__ = ("id", "owner", "faction", "role", "tx", "ty", "w", "h", "complete",
                 "build_progress", "hp", "max_hp", "turret_angle", "kind", "x", "y",
                 "enabled", "wall_mask", "defn", "missile_state", "missile_progress")

    def __init__(self, b):
        self.id = b.id
        self.kind = "building"
        self.wall_mask = models.WALL_EW
        self.update(b)

    def update(self, b) -> None:
        self.owner, self.faction, self.role = b.owner, b.faction, b.role
        self.tx, self.ty, self.w, self.h = b.tx, b.ty, b.w, b.h
        self.x, self.y = b.x, b.y
        self.complete = getattr(b, "complete", True)
        self.build_progress = getattr(b, "build_progress", 1.0)
        self.hp, self.max_hp = b.hp, b.max_hp
        self.turret_angle = getattr(b, "turret_angle", 0.0)
        self.enabled = getattr(b, "enabled", True)
        self.defn = getattr(b, "defn", None)
        self.missile_state = getattr(b, "missile_state", "")
        self.missile_progress = getattr(b, "missile_progress", 0.0)


class _CraneAnim:
    """The pose of one slewing repair crane (section 95): view state only, kept per
    owner (the Main Dock, a support ship) and advanced by the effects clock."""

    __slots__ = ("ang", "vel", "ext", "ext_v", "drop", "focus", "dwell", "travel", "zwork",
                 "bx", "by", "bvx", "bvy", "tx", "ty", "t", "busy", "weld", "near",
                 "seen", "base", "hello")

    def __init__(self, ang: float):
        self.t = 0.0            # own clock (stands still while the game is paused)
        self.seen = None        # world time the viewer last watched it
        self.base = None        # heading of the hull under it, last frame (a ship)
        self.hello = 0.0        # s the beacon still flashes after it was commissioned
        self.reset(ang)

    def reset(self, ang: float) -> None:
        """Parked at the boom angle ``ang``, everything in, the hook hoisted."""
        self.ang = ang          # boom heading (a ship: from its bow), rad
        self.vel = 0.0          # slewing speed, rad / s
        self.ext = 0.0          # how far the trolley / the boom is out, px
        self.ext_v = 0.0
        self.drop = 0.0         # hook: 0 hoisted .. 1 on the work
        self.focus = None       # id of the job the hook serves
        self.dwell = 0.0        # s the hook has been on that job
        self.travel = False     # slewing a long way: the hook stays hoisted
        self.zwork = 6.0        # height of the work under the hook
        self.bx = None          # the hook's pendulum: position and speed on the map
        self.by = 0.0
        self.bvx = 0.0
        self.bvy = 0.0
        self.tx = 0.0           # the map point below the sheave, last frame
        self.ty = 0.0
        self.busy = False       # at work or on the way: the beacon flashes
        self.weld = False       # the hook is down on a job
        self.near = False       # the job is within the boom's reach


class _CraneRig:
    """One crane in view this frame (section 95): its owner, model, pose, the map
    point below its slewing axis (``px``, ``py``; ``mx``, ``my`` from the owner's
    sprite origin), the hull heading ``base``, its jobs, sprite colour keywords and
    dimming; ``sx`` / ``sy``: the screen pixel of that point once the owner is drawn."""

    __slots__ = ("e", "cm", "st", "px", "py", "base", "jobs", "kw", "dim", "mx", "my",
                 "sx", "sy")

    def __init__(self, e, cm, st, px, py, base, jobs, kw, dim, mx, my):
        self.e, self.cm, self.st = e, cm, st
        self.px, self.py, self.base = px, py, base
        self.jobs, self.kw, self.dim = jobs, kw, dim
        self.mx, self.my = mx, my
        self.sx = self.sy = 0


class WorldRenderer:
    """Draws the world for one viewing player.

    ``effects`` gets ``sprites``, ``world`` and ``pid_factions`` attached so
    it can spawn wreck hulks and aim tracers at aircraft.
    """

    #: section 45: the map with levels (None: flat; also for renderers built
    #: without ``__init__`` in tests)
    _lmap = None
    #: section 95: crane poses per owner id (None for renderers built without
    #: ``__init__`` in tests: created on first use)
    _cranes = None
    _crane_wt = None
    _crane_gc = 0
    _crane_done = ()
    _crane_view = frozenset()
    _crane_live = frozenset()
    _crane_scratch = None
    #: screen pixel of the footprint / body origin of the sprite drawn last
    _org = (0, 0)

    CULL_MARGIN = 96          # px around the view for sprites that stick out
    TALL_MARGIN = 140         # buildings below the view can rise into it

    def __init__(self, world, sprites, terrain, effects):
        self.sprites = sprites
        self.terrain = terrain
        self.effects = effects
        self.world = None
        self.set_world(world)
        self._rng = random.Random(4242)
        self._last_t: Optional[float] = None
        self._last_fx_time: Optional[float] = None
        self._dust_acc: Dict[int, float] = {}
        self._amb_acc: Dict[int, float] = {}
        self._tile_tints: Dict[tuple, pygame.Surface] = {}
        self._rect_fill: Dict[tuple, pygame.Surface] = {}
        self.anim_time = 0.0
        self._erector_up: Dict[int, Tuple[bool, float]] = {}    # launcher id: (was ready, when)
        # enemy buildings remembered under the fog: viewer pid -> {id: snapshot}
        self._memory: Dict[int, Dict[int, _Remembered]] = {}
        self._memory_t: Dict[int, float] = {}
        self._viewer = 0
        self._masks: Dict[int, int] = {}          # wall id -> join mask (this frame)
        self._landed_fx: Dict[int, float] = {}    # scanner box id -> landing dust done
        self._mark_fill: Dict[tuple, pygame.Surface] = {}
        self._repairing: set = set()              # buildings a bulldozer repairs now
        #: recent world positions (x, y, z) of barrels / cruise missiles for
        #: their smoke trails: id(projectile) -> [last seen, [(x, y, z), ...]]
        self._trails: Dict[int, list] = {}
        self._font: Optional[pygame.font.Font] = None
        self._group_font: Optional[pygame.font.Font] = None
        #: world position of the mouse (set by the game scene before ``draw``;
        #: hovered sniper marks show their ring labels)
        self.mouse_world: Optional[Tuple[float, float]] = None
        #: control group numbers of the selected own entities ({id: "2,5"}), set by the
        #: game scene before each draw; shown at the corner of the selection brackets
        self.group_labels: Dict[int, str] = {}
        self._fires_vis: list = []                # burning fields drawn this frame
        self._fire_layout: Dict[tuple, list] = {} # (fire id, n) -> flame tongue spots
        self._fire_acc: Dict[object, float] = {}  # smoke emission accumulators
        #: section 32: bridge looks the viewer last saw (pid -> {bridge id:
        #: (sprite state, hp ratio, rebuild progress, live state)})
        self._bridge_mem: Dict[int, Dict[int, tuple]] = {}
        self._bridge_mem_t: Dict[int, float] = {}
        #: section 55: approach road decals per bridge id (built on first sight)
        self._bridge_roads: Dict[int, list] = {}
        #: section 55: high-deck shadows clipped to the water ((bid, shadow
        #: surface id) -> (shadow surface, clipped copy))
        self._bridge_shadows: Dict[tuple, tuple] = {}

    def set_world(self, world) -> None:
        """Switch to another world (e.g. after loading a save)."""
        self.world = world
        #: section 45: the map when it has plateaus (everything standing on
        #: one is drawn lifted), None on flat maps (no lift work at all)
        m = getattr(world, "map", None)
        self._lmap = m if getattr(m, "has_levels", False) else None
        self._memory = {}
        self._memory_t = {}
        self._bridge_mem = {}
        self._bridge_mem_t = {}
        self._bridge_roads = {}
        self._bridge_shadows = {}
        #: section 57: waterfront decals of buildings in the water, per building
        self._waterfronts = {}
        #: section 95: the poses of the slewing repair cranes, per owner id
        self._cranes = {}
        self._crane_wt = None
        self._crane_done = {}
        self._crane_view = frozenset()
        self._crane_live = frozenset()
        #: section 46: landmark emitters and their emission accumulators
        #: (what the viewer last saw of a site: World.site_known)
        self._lm_emit: Optional[list] = None
        self._lm_acc: Dict[int, float] = {}
        self._view_world: Optional[Tuple[float, float, float, float]] = None
        fx = self.effects
        if fx is not None:
            if getattr(fx, "sprites", None) is None:
                fx.sprites = self.sprites
            fx.world = world
            try:
                fx.pid_factions = {p.id: p.faction for p in world.players}
            except (AttributeError, TypeError):
                pass
        #: section 26: owner -> trim colour, only for players whose colour is
        #: not their faction's (a duel draws exactly as before)
        self._pcolors: Dict[int, tuple] = {}
        for p in getattr(world, "players", None) or ():
            col = getattr(p, "color", None)
            f = data.FACTIONS.get(getattr(p, "faction", None))
            if col is not None and f is not None and tuple(col) != tuple(f.color):
                self._pcolors[p.id] = tuple(col)
        if fx is not None:
            fx.pid_colors = dict(self._pcolors)

    # ------------------------------------------------------------------
    # plateaus (section 45): screen lift of things standing on high ground
    # ------------------------------------------------------------------
    def _lift(self, x: float, y: float) -> int:
        """Screen lift (px) of the ground point (x, y): 0 on flat maps."""
        m = self._lmap
        return m.lift_px(x, y) if m is not None else 0

    def _blift(self, b) -> int:
        """Screen lift of a building (a footprint is always on one level)."""
        m = self._lmap
        if m is None:
            return 0
        return m.lift_px((b.tx + b.w * 0.5) * TILE, (b.ty + b.h * 0.5) * TILE)

    def _air_gz(self, u, z: float) -> float:
        """Ground z added to an aircraft at height ``z`` above its local
        ground: all of it on the ground / a pad, fading out towards cruising
        altitude, so nothing jumps when an aircraft crosses a cliff."""
        m = self._lmap
        if m is None:
            return 0.0
        gz = m.ground_z(u.x, u.y)
        return gz * max(0.0, 1.0 - z / data.HELI_ALTITUDE) if gz else 0.0

    def _ulift(self, u) -> int:
        """Screen lift of a unit: its ground lift, or for an aircraft the
        fading ground lift of :meth:`_air_gz`."""
        m = self._lmap
        if m is None:
            return 0
        if getattr(u.defn, "flying", False):
            return int(round(self._air_gz(u, getattr(u, "z", 0.0)) * K))
        return m.lift_px(u.x, u.y)

    def _tile_lift(self, tx: int, ty: int) -> int:
        """Screen lift of the centre of tile (tx, ty)."""
        m = self._lmap
        return m.lift_px((tx + 0.5) * TILE, (ty + 0.5) * TILE) if m is not None else 0

    def _elev_top(self, u) -> float:
        """High-ground range factor of ``u`` against level-0 ground (1.0 on
        flat maps / for duck-typed entities)."""
        if self._lmap is None:
            return 1.0
        fn = getattr(u, "elev_top_mult", None)
        try:
            return float(fn()) if fn is not None else 1.0
        except (AttributeError, TypeError):
            return 1.0

    def _ckw(self, e) -> dict:
        """``color=`` keyword for the sprite calls of ``e``'s owner (empty for
        the faction colour, so sprite banks without colours keep working)."""
        col = self._pcolors.get(getattr(e, "owner", None)) if self._pcolors else None
        return {"color": col} if col is not None else {}

    def owner_color(self, owner, faction=None):
        """Colour of player ``owner`` (rally flags, accents); ``faction``'s
        colour if the world has no such player."""
        try:
            return tuple(self.world.players[owner].color)
        except (AttributeError, IndexError, TypeError):
            f = data.FACTIONS.get(faction)
            return tuple(f.color) if f is not None else _OWN_SEL

    # ------------------------------------------------------------------
    # visibility
    # ------------------------------------------------------------------
    def _visible(self, e, pid: int) -> bool:
        if e.owner == pid:
            return True
        w = self.world
        fn = getattr(w, "is_visible_to", None)
        if fn is not None:
            try:
                return bool(fn(e, pid))
            except Exception:       # never let a query crash the frame
                return True
        try:
            p = w.players[pid]
            vis = p.visible
            mw = w.map.width
            tx, ty = int(e.x // TILE), int(e.y // TILE)
            return bool(vis[ty * mw + tx])
        except (AttributeError, IndexError, TypeError):
            return True

    # ------------------------------------------------------------------
    # remembered enemy buildings (classic RTS "last seen" structures)
    # ------------------------------------------------------------------
    MEMORY_INTERVAL = 0.25    # s of game time between memory refreshes

    def _footprint_seen(self, player, b) -> bool:
        """Is any footprint tile of ``b`` currently visible to ``player``?"""
        vis = getattr(player, "visible", None)
        if vis is None:
            return True
        mw = self.world.map.width
        mh = self.world.map.height
        for y in range(max(0, b.ty), min(mh, b.ty + b.h)):
            row = y * mw
            for x in range(max(0, b.tx), min(mw, b.tx + b.w)):
                if vis[row + x]:
                    return True
        return False

    def update_memory(self, viewer_pid: int, force: bool = False) -> None:
        """Remember enemy buildings the viewer sees; forget ones seen gone.

        Called by :meth:`draw` (throttled). Render-side state only: the world
        is never touched.
        """
        world = self.world
        if not getattr(world, "fog_of_war", True):
            self._memory.pop(viewer_pid, None)
            return
        t = float(getattr(world, "time", self.anim_time))
        last = self._memory_t.get(viewer_pid)
        if not force and last is not None and 0.0 <= t - last < self.MEMORY_INTERVAL:
            return
        self._memory_t[viewer_pid] = t
        mem = self._memory.setdefault(viewer_pid, {})
        try:
            player = world.players[viewer_pid]
        except (IndexError, TypeError, AttributeError):
            return
        ents = world.entities
        for e in ents.values():
            if e.kind != "building" or e.owner == viewer_pid or not getattr(e, "alive", True):
                continue
            if self._visible(e, viewer_pid):
                snap = mem.get(e.id)
                if snap is None:
                    snap = mem[e.id] = _Remembered(e)
                else:
                    snap.update(e)
                if self._is_wall(e):
                    snap.wall_mask = self._wall_mask(e)
        for bid in list(mem):
            e = ents.get(bid)
            alive = e is not None and getattr(e, "alive", True)
            if not alive and self._footprint_seen(player, mem[bid]):
                del mem[bid]

    # ------------------------------------------------------------------
    # bridges (section 32): dynamic deck sprites over the water, last-seen looks
    # ------------------------------------------------------------------
    #: hp ratio below which a standing bridge shows the damaged (sagging) deck
    BRIDGE_DAMAGED_RATIO = 0.6

    @classmethod
    def bridge_look_of(cls, b: dict) -> tuple:
        """(sprite state, hp ratio, rebuild progress, live state) of the live
        bridge dict ``b`` (``World.bridges``)."""
        st = b.get("state", "intact")
        mx = max(1e-6, float(b.get("max_hp", 1.0)))
        ratio = max(0.0, min(1.0, float(b.get("hp", mx)) / mx))
        prog = max(0.0, min(1.0, float(b.get("progress", 0.0))))
        if st == "destroyed":
            k = min(3, int(prog * 4.0))
            look = "destroyed" if k == 0 else f"rebuild{k}"
            ratio = 0.0
        elif st == "collapsing":
            look = "damaged"
        else:
            look = "damaged" if ratio < cls.BRIDGE_DAMAGED_RATIO else "intact"
        return (look, ratio, prog, st)

    def _bridge_visible(self, player, bd) -> bool:
        vis = getattr(player, "visible", None)
        if vis is None:
            return True
        W = self.world.map.width
        try:
            return any(vis[y * W + x] for x, y in bd.tiles)
        except (IndexError, TypeError):
            return True

    def bridge_looks(self, viewer_pid: int) -> Dict[int, tuple]:
        """Bridge id -> look (:meth:`bridge_look_of`) of every bridge the
        viewer has explored, as last seen: a bridge under the fog keeps the
        look it had when the viewer last had eyes on it (a collapse in the
        dark does not leak).  With the fog off: the live looks."""
        world = self.world
        bridges = getattr(world, "bridges", None)
        if not bridges:
            return {}
        if not getattr(world, "fog_of_war", True):
            return {b["id"]: self.bridge_look_of(b) for b in bridges}
        try:
            player = world.players[viewer_pid]
        except (IndexError, TypeError, AttributeError):
            return {}
        seen = getattr(world, "bridge_seen", None)
        known = getattr(world, "bridge_known", None)
        if known is not None:
            # the world keeps (and saves) every player's last-seen bridge
            # states, so a load / a new renderer reveals nothing
            out = {}
            for b in bridges:
                if seen is not None and not seen(b, viewer_pid):
                    continue
                out[b["id"]] = self.bridge_look_of(known(b, viewer_pid))
            return out
        # (worlds without bridge memory: the renderer remembers)
        mem = self._bridge_mem.setdefault(viewer_pid, {})
        t = float(getattr(world, "time", 0.0))
        fresh = self._bridge_mem_t.get(viewer_pid) != t
        self._bridge_mem_t[viewer_pid] = t
        defs = world.map.bridges
        out = {}
        for b in bridges:
            bid = b["id"]
            if seen is not None and not seen(b, viewer_pid):
                continue
            if fresh or bid not in mem:
                if bid not in mem or self._bridge_visible(player, defs[bid]):
                    mem[bid] = self.bridge_look_of(b)
            out[bid] = mem[bid]
        return out

    def bridge_anchor(self, bd) -> Tuple[float, float]:
        """World px of the top-left corner of bridge ``bd``'s sprite box
        (deck plus one abutment tile per bank)."""
        return bridge_origin(bd)

    def bridge_roads(self, bd) -> list:
        """Approach road decals of bridge ``bd`` (section 55,
        :func:`sprites.bridge_approach_decals`): ``[(surface, (world x,
        world y))]``, built once per bridge from the map (and the terrain's
        textures) and cached; render only."""
        roads = self._bridge_roads.get(bd.id)
        if roads is None:
            tex = getattr(self.terrain, "tex", None)
            try:
                roads = bridge_approach_decals(self.world.map, bd,
                                               tex if isinstance(tex, dict) else None)
            except (AttributeError, TypeError, IndexError):
                roads = []
            roads = [(r.convert_alpha() if pygame.display.get_surface() is not None else r, at)
                     for r, at in roads]
            self._bridge_roads[bd.id] = roads
        return roads

    def _draw_bridges(self, surf, pid, ox, oy, vr) -> None:
        """Bridge decks the viewer has explored, in the look last seen; drawn
        over the terrain and under decals, units and the fog."""
        world = self.world
        sp = self.sprites
        if not getattr(world, "bridges", None) or not hasattr(sp, "bridge"):
            return
        looks = self.bridge_looks(pid)
        if not looks:
            return
        defs = world.map.bridges
        # coarse: the sprite box plus BRIDGE_CULL_PAD all round (a high deck's
        # shadow falls on the far water, up to ~75 px past the box); then the
        # sprites' own rects, so no shadow pops in or out at the view's edge
        cull = vr.inflate(2 * BRIDGE_CULL_PAD, 2 * BRIDGE_CULL_PAD)
        # section 55: the sand-covered approach roads first (ground decals
        # under every deck, unit and effect)
        for bid in looks:
            for road, (rx, ry) in self.bridge_roads(defs[bid]):
                at = (rx + ox, ry + oy)
                if vr.colliderect(pygame.Rect(at, road.get_size())):
                    surf.blit(road, at)
        for bid, look in looks.items():
            bd = defs[bid]
            x0, y0 = self.bridge_anchor(bd)
            span = (bd.span + 2) * TILE
            w, h = (span, bd.width * TILE) if bd.horizontal else (bd.width * TILE, span)
            if not cull.colliderect((x0 + ox, y0 + oy, w, h) if not bd.line else
                                    (x0 + ox - span / 2, y0 + oy - span / 2, span, span)):
                continue
            state = look[0]
            jx = jy = 0
            if look[3] == "collapsing":            # the crumbling deck shudders
                jx = int(round(math.sin(self.anim_time * 61.0 + bid) * 1.5))
                jy = int(round(math.cos(self.anim_time * 47.0 + bid)))
            hi = bool(getattr(bd, "high", False))   # section 48: ships pass under
            sh, (sx, sy) = sp.bridge_shadow(bd.span, bd.width, state, bid, bd.horizontal, hi, bd.slant)
            s, (ax, ay) = sp.bridge(bd.span, bd.width, state, bid, bd.horizontal, hi, bd.slant)
            if models.bridge_high_look(hi, state):
                # section 55: the shadow on the far water only, not on the banks
                key = (bid, id(sh))
                hit = self._bridge_shadows.get(key)
                if hit is None or hit[0] is not sh:
                    hit = (sh, clip_to_water(world.map, sh, int(x0 + sx), int(y0 + sy)))
                    self._bridge_shadows[key] = hit
                sh = hit[1]
            sh_at = (x0 + ox + sx, y0 + oy + sy)
            at = (x0 + ox + ax + jx, y0 + oy + ay + jy)
            if not (vr.colliderect(pygame.Rect(sh_at, sh.get_size()))
                    or vr.colliderect(pygame.Rect(at, s.get_size()))):
                continue
            surf.blit(sh, sh_at)
            surf.blit(s, at)

    def hovered_bridge(self, pid: int) -> Optional[dict]:
        """The explored bridge under :attr:`mouse_world` (or None)."""
        mw = self.mouse_world
        at = getattr(self.world, "bridge_at", None)
        if mw is None or at is None or not getattr(self.world, "bridges", None):
            return None
        try:
            return at(mw[0], mw[1], pid)
        except (TypeError, IndexError):
            return None

    def _draw_bridge_bars(self, surf, pid, ox, oy, vr) -> None:
        """Hp bar over a damaged bridge the viewer sees (or hovers), rebuild
        progress bar over a fallen one being rebuilt; drawn above the fog."""
        world = self.world
        if not getattr(world, "bridges", None):
            return
        looks = self.bridge_looks(pid)
        if not looks:
            return
        hov = self.hovered_bridge(pid)
        hid = hov["id"] if hov is not None else None
        try:
            player = world.players[pid]
        except (IndexError, TypeError, AttributeError):
            player = None
        defs = world.map.bridges
        for bid, look in looks.items():
            _state, ratio, prog, live = look
            hovered = bid == hid
            bd = defs[bid]
            if live == "destroyed":
                if prog <= 0.0:
                    continue
            elif ratio >= 0.999 and not hovered:
                continue
            if not hovered and player is not None and getattr(world, "fog_of_war", True) \
                    and not self._bridge_visible(player, bd):
                continue
            cx, cy = bd.centre_px()
            tx, ty, w, h = bd.rect_tiles()
            bw = max(24, min(64, int((w if bd.horizontal else h) * TILE * 0.6)))
            top = ty * TILE + oy - (10 if bd.horizontal else 6)
            x = int(cx + ox - bw / 2)
            if not vr.collidepoint(x, top) and not vr.collidepoint(x + bw, top):
                continue
            if live == "destroyed":
                self._bar(surf, x, int(top), bw, 4, prog, (120, 170, 230))
            else:
                self._bar(surf, x, int(top), bw, 4, ratio)

    def remembered_buildings(self, viewer_pid: int):
        """Snapshots of enemy buildings the viewer remembers but can't see now."""
        mem = self._memory.get(viewer_pid)
        if not mem:
            return []
        ents = self.world.entities
        out = []
        for bid, snap in mem.items():
            e = ents.get(bid)
            if e is not None and getattr(e, "alive", True) and self._visible(e, viewer_pid):
                continue
            out.append(snap)
        return out

    # ------------------------------------------------------------------
    # main entry
    # ------------------------------------------------------------------
    def draw(self, surf: pygame.Surface, camera, viewer_pid: int, selection=(),
             hover_id: Optional[int] = None, placement: Optional[dict] = None,
             drag_rect: Optional[pygame.Rect] = None) -> None:
        """Render the battlefield into ``camera.view_rect`` of ``surf``."""
        world = self.world
        vr = pygame.Rect(camera.view_rect)
        cam_x, cam_y = float(camera.x), float(camera.y)
        ox = vr.x - cam_x
        oy = vr.y - cam_y
        selection = selection or set()
        fx = self.effects
        if fx is not None and hasattr(fx, "shake_offset"):
            dx, dy = fx.shake_offset(cam_x + vr.w / 2.0, cam_y + vr.h / 2.0)
            cam_x += dx
            cam_y += dy
            ox, oy = vr.x - cam_x, vr.y - cam_y
        now = time.perf_counter()
        dt = 0.0 if self._last_t is None else max(0.0, min(0.1, now - self._last_t))
        self._last_t = now
        self.anim_time += dt
        # ambient emitters follow the effects clock, so nothing piles up while
        # the game (and Effects.update) is paused
        fx_time = getattr(fx, "time", None)
        if fx_time is not None:
            last = self._last_fx_time
            amb_dt = 0.0 if last is None else max(0.0, min(0.1, fx_time - last))
            self._last_fx_time = fx_time
        else:
            amb_dt = 0.0

        old_clip = surf.get_clip()
        surf.set_clip(vr)
        self._viewer = viewer_pid
        self._masks = {}
        self.terrain.draw(surf, cam_x, cam_y, vr)
        if hasattr(self.terrain, "draw_glints"):
            self.terrain.draw_glints(surf, cam_x, cam_y, vr, self.anim_time)
        self._draw_bridges(surf, viewer_pid, ox, oy, vr)
        if fx is not None and hasattr(fx, "draw_decals"):
            fx.draw_decals(surf, cam_x, cam_y, vr)
        self._draw_deep_fields(surf, viewer_pid, ox, oy, vr)
        self._draw_docks(surf, ox, oy)
        self._draw_barrels(surf, viewer_pid, ox, oy, vr)
        self._draw_mines(surf, viewer_pid, ox, oy, vr)
        self._draw_wreck_oil(surf, viewer_pid, ox, oy, vr)
        self._draw_fire_beds(surf, viewer_pid, cam_x, cam_y, ox, oy, vr)
        if hasattr(self.terrain, "draw_ruins"):
            self.terrain.draw_ruins(surf, cam_x, cam_y, vr)
        self._draw_site_models(surf, viewer_pid, ox, oy, vr)
        self._draw_landmark_items(surf, viewer_pid, ox, oy, vr)
        self._view_world = (cam_x, cam_y, cam_x + vr.w, cam_y + vr.h)

        # ---- gather visible entities ----------------------------------
        m = self.CULL_MARGIN
        wx0, wy0 = cam_x - m, cam_y - m
        wx1, wy1 = cam_x + vr.w + m, cam_y + vr.h + self.TALL_MARGIN
        buildings, ground, air = [], [], []
        for e in list(world.entities.values()):
            if not getattr(e, "alive", True):
                continue
            if e.kind == "building":
                x0 = e.tx * TILE
                y0 = e.ty * TILE
                if x0 > wx1 or y0 > wy1 or x0 + e.w * TILE < wx0 or y0 + e.h * TILE < wy0:
                    continue
            else:
                z = getattr(e, "z", 0.0)
                if e.x < wx0 or e.x > wx1 or e.y - z * K < wy0 or e.y > wy1:
                    continue
            if not self._visible(e, viewer_pid):
                continue
            if e.kind == "building":
                buildings.append(e)
            elif getattr(e.defn, "flying", False):
                air.append(e)
            else:
                ground.append(e)
        self.update_memory(viewer_pid)
        ghosts = [g for g in self.remembered_buildings(viewer_pid)
                  if not (g.tx * TILE > wx1 or g.ty * TILE > wy1 or
                          (g.tx + g.w) * TILE < wx0 or (g.ty + g.h) * TILE < wy0)]

        drawn: Dict[int, pygame.Rect] = {}     # entity id -> screen rect of its sprite
        # ---- slewing repair cranes (section 95): this frame's poses -------------
        rigs = self._crane_rigs(buildings, ghosts, ground, viewer_pid,
                                amb_dt if fx_time is not None else None)

        # ---- ships: hull shade, foam line, bow wave and wake (section 57) ----
        sp = self.sprites
        solid = [b for b in buildings if not getattr(b, "plan", False)] + ghosts
        self._draw_waterfronts(surf, solid, ox, oy)
        for u in ground:
            if getattr(u.defn, "naval", False):
                self._draw_wake(surf, u, u.x + ox, u.y + oy - self._ulift(u))

        # ---- shadows ---------------------------------------------------
        for b in solid:
            if self._is_wall(b) and hasattr(sp, "wall_shadow"):
                s, (ax, ay) = sp.wall_shadow(b.faction, self._wall_mask(b), self._bstate(b),
                                             **self._sea_kw(b))
            else:
                s, (ax, ay) = sp.building_shadow(b.faction, b.role, self._bstate(b))
            boy = oy - self._blift(b)
            surf.blit(s, (b.tx * TILE + ox + ax, b.ty * TILE + boy + ay))
            ov = self._overlay_stage(b)
            if ov and hasattr(sp, "building_overlay_shadow"):
                osh = sp.building_overlay_shadow(b.faction, b.role, ov)
                if osh is not None:
                    s, (ax, ay) = osh
                    surf.blit(s, (b.tx * TILE + ox + ax, b.ty * TILE + boy + ay))
        for u in ground:
            if self._submerged(u):
                continue                # under the water: no shadow (section 57)
            if self._dig_stage(u):
                continue                # flat in the sand: the scrape is shaded itself
            s, (ax, ay) = sp.unit_shadow(u.faction, u.role, u.angle)
            surf.blit(s, (u.x + ox + ax, u.y + oy + ay - self._ulift(u)))

        # ---- buildings + ground units, y-sorted ------------------------
        items = [(self._sort_y(b), 0, b) for b in buildings + ghosts]
        items += [(u.y, 1, u) for u in ground]
        items.sort(key=lambda it: (it[0], it[1], it[2].id))
        late = []
        for _, kind, e in items:
            if kind == 0:
                r = self._draw_building(surf, e, ox, oy)
                if not isinstance(e, _Remembered):
                    drawn[e.id] = r
            else:
                drawn[e.id] = self._draw_unit(surf, e, ox, oy)
            if rigs:
                # section 95: a parked crane is drawn with its dock / ship ...
                rig = rigs.get(e.id)
                if rig is not None:
                    self._crane_placed(surf, rig, amb_dt, late)
        # ---- ... a crane at work swings over everything on the ground ---------
        for rig in late:
            self._draw_crane(surf, rig, amb_dt)

        # ---- projectiles ----------------------------------------------
        projs = getattr(world, "projectiles", ())
        if fx is not None and hasattr(fx, "track_projectiles"):
            fx.track_projectiles(projs)
        # the viewer's own cruise missiles fly above the fog (drawn after it):
        # the player follows the strike they ordered over unseen ground too
        own_missiles = [p for p in projs if getattr(p, "kind", "") == "missile"
                        and getattr(p, "owner", None) == viewer_pid]
        self._draw_projectiles(surf, [p for p in projs if p not in own_missiles]
                               if own_missiles else projs, ox, oy, vr)

        # ---- flames of burning fields and burning rigs ----------------------
        self._draw_fire_flames(surf, buildings, ox, oy, amb_dt)

        # ---- smoke clouds (section 118) lie over the ground units ------------
        if getattr(world, "smokes", None):
            self._draw_smokes(surf, viewer_pid, ox, oy, vr)

        # ---- aircraft ----------------------------------------------------
        air.sort(key=lambda u: u.y)
        for u in air:
            z = getattr(u, "z", 0.0)
            s, (ax, ay) = sp.unit_shadow(u.faction, u.role, u.angle)
            # on a plateau the shadow lies on the raised ground, offset by the
            # drawn height above it
            glift = self._lift(u.x, u.y)
            zs = z
            if glift:
                zs = max(0.0, z + self._air_gz(u, z) - glift / K)
            gx, gy = self.air_shadow_offset(zs)
            aoy = oy - glift
            surf.blit(s, (u.x + gx + ox + ax, u.y + gy + aoy + ay))
            cargo = getattr(u, "carried", None)
            if cargo is not None:
                s, (ax, ay) = sp.unit_shadow(cargo.faction, cargo.role, u.angle)
                gx, gy = self.air_shadow_offset(max(0.0, zs - data.CARRY_HANG_Z))
                surf.blit(s, (u.x + gx + ox + ax, u.y + gy + aoy + ay))
        for u in air:
            drawn[u.id] = self._draw_unit(surf, u, ox, oy)

        # ---- repair arcs (rig tips -> unit on the pad) ---------------------
        self._draw_repairs(surf, buildings, ox, oy, amb_dt)
        # ---- bulldozer / engineer work: repair sparks, sabotage charges -----
        self._draw_field_work(surf, ground, ox, oy, amb_dt)
        # ---- MedVehicles healing their patients (section 15) ------------------
        self._draw_med_heals(surf, ground, drawn, ox, oy)

        # ---- ambient emitters (smoke, dust, fire on damaged things) -----
        if fx is not None and amb_dt > 0:
            self._ambient(buildings, ground, air, amb_dt)

        # ---- effects + fog ------------------------------------------------
        if fx is not None:
            fx.draw(surf, cam_x, cam_y, vr)
        if hasattr(self.terrain, "draw_fog"):
            try:
                player = world.players[viewer_pid]
            except (IndexError, TypeError, AttributeError):
                player = None
            if player is not None:
                self.terrain.draw_fog(surf, cam_x, cam_y, vr, player)
        if own_missiles:
            self._draw_projectiles(surf, own_missiles, ox, oy, vr)
        # ---- sandstorm haze and blowing sand (section 27) ------------------
        self._draw_storm(surf, vr, cam_x, cam_y)

        # ---- overlays ------------------------------------------------------
        self._draw_reveals(surf, viewer_pid, ox, oy, vr)
        self._draw_detectors(surf, viewer_pid, ox, oy, vr)
        self._draw_marks(surf, viewer_pid, ox, oy, vr, selection)
        self._draw_dead_zones(surf, selection, viewer_pid, ox, oy, vr)
        self._draw_stealth_ranges(surf, selection, viewer_pid, ox, oy, vr)
        self._draw_defence_ranges(surf, selection, viewer_pid, ox, oy, vr)
        self._draw_missile_marks(surf, viewer_pid, ox, oy, vr)
        self._draw_mutant_overlays(surf, selection, viewer_pid, ox, oy, vr)
        self._draw_radiation(surf, viewer_pid, ox, oy, vr)
        self._draw_sites(surf, viewer_pid, ox, oy, vr)
        self._draw_bridge_bars(surf, viewer_pid, ox, oy, vr)
        self._draw_scanner_rings(surf, ground, viewer_pid, ox, oy)
        for e in buildings:
            r = drawn.get(e.id)
            if r is not None:
                self._building_overlay(surf, e, r, ox, oy - self._blift(e), viewer_pid,
                                       selection, hover_id)
        for e in ground + air:
            r = drawn.get(e.id)
            if r is not None:
                self._unit_overlay(surf, e, r, viewer_pid, selection, hover_id)
        self._draw_designations(surf, viewer_pid, ox, oy, vr, selection, drawn)
        self._draw_outpost_overlays(surf, viewer_pid, ox, oy, vr, selection)
        for e in buildings:
            if e.id in selection and e.owner == viewer_pid:
                self._draw_rally(surf, e, ox, oy)
                self._draw_pad_queue(surf, e, ox, oy)
        if placement:
            self._draw_placement(surf, placement, ox, oy)
        if drag_rect is not None and drag_rect.w > 1 and drag_rect.h > 1:
            self._draw_drag(surf, drag_rect)
        surf.set_clip(old_clip)

    # ------------------------------------------------------------------
    # entities
    # ------------------------------------------------------------------
    @staticmethod
    def air_shadow_offset(z: float) -> Tuple[float, float]:
        """Ground offset of an aircraft's shadow at altitude ``z`` (world px)."""
        k = z * AIR_SHADOW_SCALE
        return k * _SHADOW_DX, k * _SHADOW_DY

    @staticmethod
    def _sort_y(b) -> float:
        """Y-sort key of a building: its bottom edge, or, for buildings with
        a drivable pad (repair station), the back edge of the pad so that
        units parked on it are drawn on top."""
        bdef = data.BUILDINGS.get((b.faction, b.role))
        pad = getattr(bdef, "pad_tiles", ()) if bdef is not None else ()
        if pad:
            return (b.ty + min(t[1] for t in pad)) * TILE - 0.5
        return (b.ty + b.h) * TILE - 0.5

    @staticmethod
    def _bstate(b) -> str:
        if not getattr(b, "complete", True):
            return "construct"
        if b.hp < b.max_hp * 0.5:
            return "damaged"
        return "complete"

    @staticmethod
    def _is_wall(b) -> bool:
        d = getattr(b, "defn", None)
        if d is None:
            d = data.BUILDINGS.get((b.faction, b.role))
        return bool(getattr(d, "wall", False))

    @staticmethod
    def _sea_kw(b) -> dict:
        """``{"sea": True}`` for a Concrete Sea Wall (section 69), else {}."""
        return {"sea": True} if getattr(b, "role", "") == "sea_wall" else {}

    def _wall_mask(self, b) -> int:
        """Join mask of a wall segment toward its own neighbours (cached per frame)."""
        if isinstance(b, _Remembered):
            return b.wall_mask
        mask = self._masks.get(b.id)
        if mask is None:
            fn = getattr(self.world, "wall_links", None)
            try:
                links = fn(b) if fn is not None else ()
            except (AttributeError, IndexError, KeyError, TypeError):
                links = ()
            mask = models.wall_mask(links)
            self._masks[b.id] = mask
        return mask

    def _building_sprite(self, b, state: str):
        sp = self.sprites
        if self._is_wall(b) and hasattr(sp, "wall"):
            return sp.wall(b.faction, self._wall_mask(b), state, **self._ckw(b),
                           **self._sea_kw(b))
        return sp.building(b.faction, b.role, state, **self._ckw(b))

    @staticmethod
    def _switched_off(b) -> bool:
        """A completed building its owner switched off (DISABLE button)."""
        return getattr(b, "complete", True) and not getattr(b, "enabled", True)

    def _draw_building(self, surf, b, ox, oy) -> pygame.Rect:
        sp = self.sprites
        oy -= self._blift(b)            # on a plateau: drawn on the raised top
        bx = b.tx * TILE + ox
        by = b.ty * TILE + oy
        if getattr(b, "plan", False):
            return self._draw_blueprint(surf, b, bx, by)
        state = self._bstate(b)
        off = self._switched_off(b) and hasattr(sp, "dimmed")
        spr = self._building_sprite(b, state)
        if off:
            spr = sp.dimmed(spr, self.DISABLED_DIM)
        s, (ax, ay) = spr
        surf.blit(s, (bx + ax, by + ay))
        self._org = (int(bx + ax) - ax, int(by + ay) - ay)
        rect = pygame.Rect(bx + ax, by + ay, s.get_width(), s.get_height())
        if state == "construct":
            prog = max(0.0, min(1.0, getattr(b, "build_progress", 0.0)))
            if prog > 0.3:
                # the finished building rises out of the scaffolding
                cs, (cax, cay) = self._building_sprite(b, "complete")
                h = cs.get_height()
                reveal = int(h * (prog - 0.3) / 0.7)
                if reveal > 0:
                    area = pygame.Rect(0, h - reveal, cs.get_width(), reveal)
                    surf.blit(cs, (bx + cax, by + cay + h - reveal), area)
                rect.union_ip(pygame.Rect(bx + cax, by + cay, cs.get_width(), h))
        else:
            ov = self._overlay_stage(b)
            if ov:
                o = sp.building_overlay(b.faction, b.role, ov, **self._ckw(b))
                if o is not None:
                    if off:
                        o = sp.dimmed(o, self.DISABLED_DIM)
                    elif state == "damaged" and hasattr(sp, "dimmed"):
                        o = sp.dimmed(o, 0.68)
                    os_, (oax, oay) = o
                    surf.blit(os_, (bx + oax, by + oay))
                    rect.union_ip(pygame.Rect(bx + oax, by + oay, os_.get_width(),
                                              os_.get_height()))
            cx = (b.tx + b.w / 2.0) * TILE + ox
            cy = (b.ty + b.h / 2.0) * TILE + oy
            t = sp.building_turret(b.faction, b.role, getattr(b, "turret_angle", 0.0),
                                   **self._ckw(b))
            if t is not None:
                ts, (tax, tay) = sp.dimmed(t, self.DISABLED_DIM) if off else t
                surf.blit(ts, (cx + tax, cy + tay))
            spin = (sp.building_spinner(b.faction, b.role, self._spinner_angle(b), **self._ckw(b))
                    if hasattr(sp, "building_spinner") else None)
            if spin is not None:
                ts, (tax, tay) = sp.dimmed(spin, self.DISABLED_DIM) if off else spin
                surf.blit(ts, (cx + tax, cy + tay))
            if b.role == "airfield" and not off and getattr(b, "powered", True):
                self._runway_lights(surf, bx, by)
        return rect

    def _draw_blueprint(self, surf, b, bx, by) -> pygame.Rect:
        """A planned building no bulldozer has begun yet (section 130): a blue ghost."""
        s, (ax, ay) = self.sprites.blueprint(self._building_sprite(b, "complete"))
        surf.blit(s, (bx + ax, by + ay))
        x, y, w, h = int(bx) + 1, int(by) + 1, b.w * TILE - 3, b.h * TILE - 3
        for i in range(0, w, 8):
            pygame.draw.line(surf, _PLAN, (x + i, y), (x + min(i + 4, w), y))
            pygame.draw.line(surf, _PLAN, (x + i, y + h), (x + min(i + 4, w), y + h))
        for i in range(0, h, 8):
            pygame.draw.line(surf, _PLAN, (x, y + i), (x, y + min(i + 4, h)))
            pygame.draw.line(surf, _PLAN, (x + w, y + i), (x + w, y + min(i + 4, h)))
        return pygame.Rect(bx + ax, by + ay, s.get_width(), s.get_height())

    def _runway_lights(self, surf, bx, by) -> None:
        """The airfield's edge lights (section 75): all glow softly, a bright pair runs
        along the runway in the take-off direction."""
        n = len(models.AIRFIELD_LIGHTS) // 2
        run = int(self.anim_time * 7.0) % (n + 4)
        fx = self.effects
        for i, (x, y) in enumerate(models.AIRFIELD_LIGHTS):
            px, py = int(bx + x), int(by + y - 2.4 * K)
            hot = i // 2 == run
            surf.fill((255, 250, 220) if hot else (240, 200, 110), (px - 1, py - 1, 2, 2))
            if hot and fx is not None and hasattr(fx, "_glow"):
                surf.blit(fx._glow(6, "white", 6), (px - 6, py - 6),
                          special_flags=pygame.BLEND_RGB_ADD)

    #: brightness of a switched-off building (DISABLE button)
    DISABLED_DIM = 0.52

    def _overlay_stage(self, b) -> str:
        """Overlay stage of a completed building with a moving part (the
        missile launcher's erector), "" for every other building."""
        if not getattr(b, "complete", True) or not hasattr(self.sprites, "building_overlay"):
            return ""
        try:
            if not models.building_model(b.faction, b.role).overlays:
                return ""
        except KeyError:
            return ""
        stage = models.launcher_stage(getattr(b, "missile_state", "") or "",
                                      float(getattr(b, "missile_progress", 0.0) or 0.0))
        if isinstance(b, _Remembered):
            return stage
        if stage != "idle":
            self._erector_up[b.id] = (stage == "ready", self.anim_time)
            return stage
        # just launched: the empty erector stays upright, then comes down (section 112)
        up, t = self._erector_up.get(b.id, (False, 0.0))
        since = self.anim_time - t
        if not up or since >= 5.0:
            return stage
        return "fired" if since < 3.0 else "lower2" if since < 4.0 else "lower1"

    SPIN_RATE = 1.4           # rad/s of a working radar antenna

    def _spinner_angle(self, b) -> float:
        """Radar antennas turn while the station has power and is switched on
        (frozen otherwise)."""
        base = (b.id * 0.7) % (2 * math.pi)
        if (isinstance(b, _Remembered) or not getattr(b, "powered", True)
                or not getattr(b, "enabled", True)):
            return base
        return base + self.anim_time * self.SPIN_RATE

    #: alpha of an own sniper while it is hidden from the enemy
    HIDDEN_ALPHA = 140
    #: ... and of an own hidden mutant in its scrape (the sand itself stays solid)
    DUG_ALPHA = 215
    #: s a dropped scanner box hangs under its parachute
    SCANNER_FALL = 1.1
    SCANNER_DROP_Z = 34.0

    def _body_variant(self, u) -> str:
        """Sprite variant of a unit: bare bomb racks, the fortify stage and the
        add-ons it carries (trophy launcher, scanner box)."""
        variant = ""
        if self._submerged(u):
            return "sub"                # only the periscope and snorkel (section 57)
        if getattr(u.defn, "bomb_load", None) is not None and getattr(u, "bombs", 1) <= 0:
            variant = "empty"           # the bomb racks are bare until reloaded
        fs = getattr(u, "fortify_state", "")
        if fs:
            variant = self._fortify_stage(u)
        if u.defn.category == "infantry" and not getattr(u, "moving", False) and \
                0.0 <= self.world.time - getattr(u, "last_fire", -99.0) < self.AIM_TIME and \
                "aim" in models.unit_model(u.faction, u.role).variants:
            variant = "aim"             # weapon at the shoulder while it fights (section 103)
        dig = self._dig_stage(u)
        if dig:
            variant = dig               # Sand Mutant in the sand (section 94)
            if dig == "dug" and getattr(u, "moving", False):
                variant = "crawl1" if int(self.anim_time * 2.2 + u.id) % 2 else "crawl2"
        if getattr(u, "td", False):
            variant = "td"              # tank rockets instead of the chin gun (section 33)
        if (getattr(u.defn, "crane", False) and getattr(u.defn, "naval", False)
                and getattr(u, "tank_mode", "") == "mixed"):
            variant = "crane"           # the support ship's crane is up (section 69)
        dk = getattr(u, "deck", None)
        if dk is not None:
            # section 69: the tank on a Corvette's stern shows as a launcher / turret
            variant = "turret2" if dk.role != "rocket_truck" else \
                "vls_empty" if self._rocket_away(u, data.DECK_WEAPONS["rocket_truck"]) else "vls"
        extras = []
        if getattr(u, "deck_rocket", False):    # the U-Boat's launcher (section 100)
            extras.append("tube" if self._rocket_away(u, ("sub_rocket",)) else "rocket")
        if getattr(u.defn, "trophy", None) is not None and self._trophy_fitted(u):
            extras.append("trophy")
        if getattr(u, "scanners", 0) > 0:
            extras.append("scanner")
        if getattr(u, "plated", False):
            extras.append("plates")         # the Raiders' heavy armor (section 13)
        if getattr(u.defn, "boat_transport", False):
            # transport boat (section 52): cargo on deck by the slots taken
            slots = int(getattr(u, "cargo_slots", 0) or 0)
            if slots:
                extras.append("load1" if slots <= 7 else "load2" if slots <= 14 else "load3")
        elif getattr(u.defn, "ground_transport", False):
            # Patrol Jeep (section 15): soldiers on the rear bench, MedVehicle look
            n = len(getattr(u, "passengers", ()) or ())
            if getattr(u, "mortar_active", False):
                extras.append("mortar")         # the mortar on the bed (section 75)
            elif n:
                extras.append("riders2" if n >= 2 else "riders1")
            if getattr(u, "med_active", False):
                extras.append("medic")
            if getattr(u, "outpost_active", False):
                extras.append("outpost")
        if extras:
            variant += "+" + "+".join(extras)
        return variant

    #: s an infantryman keeps the weapon at the shoulder after a shot (section 103)
    AIM_TIME = 1.6

    @staticmethod
    def _dig_stage(u) -> str:
        """"" / "dig1" / "dig2" / "dug": how deep a Sand Mutant sits in the sand."""
        ds = getattr(u, "dig_state", "")
        if ds in ("", "dug"):
            return ds
        total = max(0.01, u.defn.dig.dig_time)
        left = max(0.0, min(1.0, u.dig_t / total))
        deep = 1.0 - left if ds == "digging" else left
        return "dig1" if deep < 0.45 else "dig2" if deep < 0.88 else "dug"

    @staticmethod
    def _fortify_stage(u) -> str:
        """"" / "deploy" / "fortified": how far the outriggers are out."""
        fs = getattr(u, "fortify_state", "")
        if fs == "fortified":
            return "fortified"
        if fs not in ("deploying", "undeploying"):
            return ""
        fd = getattr(u.defn, "fortify", None)
        total = max(0.01, getattr(fd, "deploy_time", 3.0))
        left = max(0.0, min(1.0, getattr(u, "fortify_t", 0.0) / total))
        out = 1.0 - left if fs == "deploying" else left
        return "" if out < 0.3 else "deploy" if out < 0.75 else "fortified"

    def _trophy_fitted(self, u) -> bool:
        fn = getattr(self.world, "ability_unlocked", None)
        if fn is None:
            return False
        try:
            return bool(fn(u.owner, u.role, "trophy"))
        except (AttributeError, IndexError, KeyError, TypeError):
            return False

    def _draw_unit(self, surf, u, ox, oy) -> pygame.Rect:
        sp = self.sprites
        z = getattr(u, "z", 0.0)
        anim = getattr(u, "anim", 0.0)
        flying = getattr(u.defn, "flying", False)
        grounded = bool(getattr(u, "touchdown", False)) or (
            (getattr(u, "dock_id", None) is not None
             or (getattr(u, "storm_grounded", False) and getattr(u, "storm_spot", 1) is None))
            and flying and hasattr(u, "target_altitude") and z <= u.target_altitude() + 0.5)
        if z > 0 and flying and not grounded:
            z += math.sin(anim * 2.3 + u.id) * 1.2          # gentle hover bob
        falling = self._scanner_fall(u)
        if falling > 0.0:
            z += falling * self.SCANNER_DROP_Z
        sx = u.x + ox
        sy = u.y - z * K + oy - self._ulift(u)
        cargo = getattr(u, "carried", None)
        if cargo is not None:
            self._draw_cargo(surf, u, cargo, sx, sy, z)
        frame = 0
        if u.defn.category == "infantry" and getattr(u, "moving", False):
            frame = (0, 1, 0, 2)[int(anim * 7.0) % 4]
        variant = self._body_variant(u)
        dig = self._dig_stage(u)
        if dig:
            frame = 0
            s, (ax, ay) = sp.scrape(u.angle, "crawl" if variant.startswith("crawl") else dig)
            surf.blit(s, (sx + ax, sy + ay))
        ckw = self._ckw(u)
        if variant:
            spr = sp.unit_body(u.faction, u.role, u.angle, frame, variant, **ckw)
        else:
            spr = sp.unit_body(u.faction, u.role, u.angle, frame, **ckw)
        hidden = getattr(u, "hidden", False) and hasattr(sp, "translucent")
        if hidden:
            spr = sp.translucent(spr, self.DUG_ALPHA if dig else self.HIDDEN_ALPHA)
        s, (ax, ay) = spr
        surf.blit(s, (sx + ax, sy + ay))
        self._org = (int(sx + ax) - ax, int(sy + ay) - ay)
        rect = pygame.Rect(int(sx + ax), int(sy + ay), s.get_width(), s.get_height())
        tv = self._turret_variant(u)
        if tv:
            t = sp.unit_turret(u.faction, u.role, getattr(u, "turret_angle", u.angle), u.angle,
                               variant=tv, **ckw)
        else:
            t = sp.unit_turret(u.faction, u.role, getattr(u, "turret_angle", u.angle), u.angle,
                               **ckw)
        if t is not None:
            ts, (tax, tay) = t
            surf.blit(ts, (sx + tax, sy + tay))
        if hasattr(sp, "rotors"):
            # a helicopter sitting on a pad idles its rotor
            # (also a transport landed in the field to load / unload)
            phase = anim * (0.45 if getattr(u, "landed", False) or grounded else 1.0)
            rots = sp.rotors(u.faction, u.role, u.angle, phase)
        else:
            rot = sp.rotor(u.faction, u.role, u.angle, anim) if hasattr(sp, "rotor") else None
            rots = [rot] if rot is not None else []
        for rs, (rax, ray) in rots:
            surf.blit(rs, (sx + rax, sy + ray))
        if hasattr(sp, "props"):
            gs = getattr(u, "gs_state", "air")
            for rs, (rax, ray) in sp.props(u.faction, u.role, u.angle, self.anim_time,
                                           gs not in ("parked", "refuel", "field")):
                surf.blit(rs, (sx + rax, sy + ray))
        if self.anim_time % 1.2 < 0.6 or flying:
            self._nav_lights(surf, u, sx, sy)
        if getattr(u, "chute_t", 0.0) > 0.0:
            self._draw_parachute(surf, u, sx, sy)
        if getattr(u.defn, "category", "") == "object":
            self._draw_scanner_box(surf, u, sx, sy, falling)
        if getattr(u, "fortify_state", "") == "fortified" and self._trophy_ready(u):
            self._trophy_light(surf, u, sx, sy)
        if getattr(u, "med_active", False):
            self._med_light(surf, u, sx, sy)
        if getattr(u, "uranium", 0):
            self._draw_uranium_load(surf, u, sx, sy)
        return rect

    def _nav_lights(self, surf, u, sx, sy) -> None:
        """Navigation lights (section 75): red to port, green to starboard on ships and the
        gunship; the gunship's fin also carries a white strobe."""
        naval = getattr(u.defn, "naval", False)
        plane = getattr(u.defn, "gunship", None) is not None
        if not (naval or plane) or self._submerged(u) or getattr(u, "hidden", False):
            return
        if plane:
            small = getattr(u.defn, "bomber", None) is not None
            hb, zl = (23.0, 8.0) if small else (30.0, 14.0)
            pts = [(1.0, -hb, zl, (255, 70, 50)), (1.0, hb, zl, (80, 255, 110))]
            if (self.anim_time + u.id * 0.37) % 1.1 < 0.12:
                pts.append((-22.0, 0.0, 13.0, (255, 255, 255)) if small
                           else (-34.0, 0.0, 23.0, (255, 255, 255)))
        else:
            wl = models.unit_model(u.faction, u.role).waterline or [(8.0, 6.0)]
            hb = max(abs(p[1]) for p in wl)
            pts = [(2.0, -hb, 6.0, (255, 70, 50)), (2.0, hb, 6.0, (80, 255, 110))]
        a = self.sprites.rot_index(u.angle) * 2 * math.pi / self.sprites.ROTATIONS
        c, s_ = math.cos(a), math.sin(a)
        for x, y, z, col in pts:
            surf.fill(col, (int(sx + x * c - y * s_), int(sy + x * s_ + y * c - z * K), 1, 1)
                      if col != (255, 255, 255) else
                      (int(sx + x * c - y * s_) - 1, int(sy + x * s_ + y * c - z * K) - 1, 3, 3))

    #: MedVehicle light bar ends (body space x, y, z): red left, white right
    MED_LIGHTS = ((2.5, -1.8, 12.2, (255, 70, 60)), (2.5, 1.8, 12.2, (255, 250, 240)))

    def _med_light(self, surf, u, sx, sy) -> None:
        """The MedVehicle's light bar flashes red / white in turn."""
        phase = int(self.anim_time * 3.0 + u.id * 0.31) % 2
        x, y, z, col = self.MED_LIGHTS[phase]
        a = self.sprites.rot_index(u.angle) * 2 * math.pi / self.sprites.ROTATIONS
        c, s_ = math.cos(a), math.sin(a)
        px = sx + x * c - y * s_
        py = sy + x * s_ + y * c - z * K
        fx = self.effects
        if fx is not None and hasattr(fx, "_glow"):
            g = fx._glow(5, "medred" if phase == 0 else "white", 6)
            surf.blit(g, (px - 5, py - 5), special_flags=pygame.BLEND_RGB_ADD)
        pygame.draw.circle(surf, col, (int(px), int(py)), 1)

    def _draw_med_heals(self, surf, ground, drawn, ox, oy) -> None:
        """MedVehicles (section 15): a pulsing green link from the jeep to
        every soldier it heals right now and a soft ring at the patient's
        feet (the rising green crosses come from the ``med_heal`` events)."""
        ents = getattr(self.world, "entities", {})
        pulse = 0.5 + 0.5 * math.sin(self.anim_time * 6.0)
        col = (120, 255, 150)
        for u in ground:
            if not getattr(u, "med_active", False) or u.id not in drawn:
                continue
            ux, uy = u.x + ox, u.y + oy - 6 - self._ulift(u)
            for tid in getattr(u, "med_targets", ()) or ():
                t = ents.get(tid)
                if t is None or tid not in drawn:
                    continue
                tx, ty = t.x + ox, t.y + oy - self._ulift(t)
                self._dashed(surf, (ux, uy), (tx, ty - 4), (90, 200, 120), 4.0)
                rw = 9 + int(2 * pulse)
                pygame.draw.ellipse(surf, (40, 120, 60),
                                    (int(tx - rw), int(ty - rw * 0.5 + 1), rw * 2, rw), 1)
                pygame.draw.ellipse(surf, col, (int(tx - rw + 1), int(ty - rw * 0.5 + 1),
                                                rw * 2 - 2, rw - 1), 1)

    #: s after a throw the catapult arm is shown slammed forward / swinging
    #: back; the barrel is loaded when this much reload time is left
    THROW_FIRED = 0.3
    THROW_RETURN = 1.0
    THROW_LOADED = 1.2

    #: s before the next shot at which the new rocket lies on the launcher
    ROCKET_LOADED = 0.6

    def _rocket_away(self, u, ids) -> bool:
        """Has ``u`` fired one of its rockets ``ids`` and not reloaded yet (section 112)?"""
        return any(cd > self.ROCKET_LOADED and w.id in ids
                   for w, cd in zip(getattr(u, "weapons", ()), getattr(u, "cooldowns", ())))

    def _turret_variant(self, u) -> str:
        """The catapult truck's arm pose from its weapon cooldown: slammed
        forward right after the throw, swinging back, cocked empty while
        reloading, cocked with a lit barrel when ready ("")."""
        try:
            um = models.unit_model(u.faction, u.role)
        except KeyError:
            return ""
        if getattr(u, "mortar_active", False) and "mortar" in um.turret_variants:
            return "mortar"             # the pintle gun is gone (section 75)
        if not um.turret_variants:
            return ""
        if u.role == "rocket_truck":    # the Longbow's one big rocket
            return "empty" if self._rocket_away(u, _LONGBOW_ROCKETS) else ""
        cds = getattr(u, "cooldowns", None)
        weapons = getattr(u.defn, "weapons", ())
        if not cds or not weapons:
            return ""
        cd = float(cds[0])
        if cd <= self.THROW_LOADED:
            return ""
        w = data.WEAPONS.get(weapons[0])
        since = (w.cooldown if w is not None else cd) - cd
        if since < self.THROW_FIRED:
            return "fired"
        if since < self.THROW_RETURN:
            return "return"
        return "empty"

    # -- scanner box (dropped by a Hawk) -----------------------------------
    def _scanner_age(self, u) -> float:
        life = float(getattr(u.defn, "lifetime", 0.0) or 0.0)
        if life <= 0.0:
            return 1e9
        return life - float(getattr(u, "life_t", life))

    def _scanner_fall(self, u) -> float:
        """0..1 height fraction of a box still hanging under its parachute."""
        if getattr(u.defn, "category", "") != "object":
            return 0.0
        age = self._scanner_age(u)
        if age >= self.SCANNER_FALL:
            if u.id not in self._landed_fx and age < self.SCANNER_FALL + 1.0:
                self._landed_fx[u.id] = age
                fx = self.effects
                if fx is not None and hasattr(fx, "scanner_landed"):
                    fx.scanner_landed(u.x, u.y)
            return 0.0
        return 1.0 - age / self.SCANNER_FALL

    def _draw_parachute(self, surf, u, sx, sy) -> None:
        """The canopy above a paratrooper floating down (section 89); it opens during the
        first moments and collapses on the ground."""
        t = u.chute_t / data.CHUTE_TIME
        k = min(1.0, 0.35 + (1.0 - t) * 5.0)
        sway = math.sin(self.anim_time * 2.6 + u.id) * 2.0
        cx, cy, r = sx + sway, sy - 27, 12.0 * k
        rim = [(cx - r + 2 * r * i / 4.0, cy + (1.6 if i % 2 else 0.0)) for i in range(5)]
        for x, y in rim:
            pygame.draw.line(surf, (74, 70, 62), (x, y), (sx, sy - 9), 1)
        top = [(cx + math.cos(math.pi * i / 12) * r, cy - math.sin(math.pi * i / 12) * r * 0.8)
               for i in range(13)]
        pygame.draw.polygon(surf, (28, 26, 22), [(x, y - 1) for x, y in top] + rim)
        pygame.draw.polygon(surf, (176, 178, 146), top + rim)
        pygame.draw.polygon(surf, (208, 208, 178),
                            [top[7], top[9], top[11], rim[1], rim[2]])
        pygame.draw.lines(surf, (112, 112, 88), False, [top[4], rim[3]])
        pygame.draw.lines(surf, (112, 112, 88), False, [top[8], rim[1]])
        pygame.draw.lines(surf, (40, 38, 32), False, top)

    def _draw_scanner_box(self, surf, u, sx, sy, falling: float) -> None:
        """Parachute while it falls; then a blinking beacon on its mast."""
        if len(self._landed_fx) > 256:
            self._landed_fx.clear()
        if falling > 0.0:
            cy = sy - 26
            sway = math.sin(self.anim_time * 3.0 + u.id) * 2.0
            cx = sx + sway
            canopy = pygame.Rect(int(cx - 11), int(cy - 6), 22, 12)
            pygame.draw.ellipse(surf, (30, 28, 24), canopy.inflate(2, 2))
            pygame.draw.ellipse(surf, (226, 222, 204), canopy)
            pygame.draw.ellipse(surf, (196, 92, 52), canopy.inflate(-10, -2))
            pygame.draw.arc(surf, (120, 116, 104), canopy, 0.0, math.pi, 1)
            for dx in (-10, -4, 4, 10):
                pygame.draw.line(surf, (70, 66, 60), (cx + dx, cy + 3), (sx, sy - 6), 1)
            return
        if int(self.anim_time * 1.6 + u.id * 0.37) % 2 == 0:
            fx = self.effects
            col = (255, 80, 60) if u.faction == "coalition" else (255, 140, 50)
            bx, by = sx - (2.8 if u.faction == "coalition" else 2.0), sy - 13 * K - 1
            if fx is not None and hasattr(fx, "_glow"):
                g = fx._glow(5, "fire", 8)
                surf.blit(g, (bx - 5, by - 5), special_flags=pygame.BLEND_RGB_ADD)
            pygame.draw.circle(surf, col, (int(bx), int(by)), 1)

    def _trophy_ready(self, u) -> bool:
        return (getattr(u, "trophy_cd", 1.0) <= 0.0 and getattr(u.defn, "trophy", None)
                is not None and self._trophy_fitted(u))

    def _trophy_light(self, surf, u, sx, sy) -> None:
        """A small green "armed" light on a fortified unit's trophy launcher."""
        if int(self.anim_time * 2.0 + u.id) % 3 == 0:
            return
        um = models.unit_model(u.faction, u.role)
        trophy = um.extras.get("trophy")
        if trophy is None:
            return
        x0, y0, z0, x1, y1, z1 = trophy.bounds()
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        a = self.sprites.rot_index(u.angle) * 2 * math.pi / self.sprites.ROTATIONS
        c, s_ = math.cos(a), math.sin(a)
        px = sx + mx * c - my * s_
        py = sy + mx * s_ + my * c - z1 * K
        pygame.draw.circle(surf, (20, 40, 20), (int(px), int(py)), 2)
        pygame.draw.circle(surf, (140, 255, 150), (int(px), int(py)), 1)

    def _draw_cargo(self, surf, heli, cargo, sx, sy, z) -> None:
        """The vehicle hanging below a transport helicopter, on its cable.

        ``(sx, sy)`` is the helicopter's projected screen position at its
        (bobbing) altitude ``z``; the vehicle hangs ``CARRY_HANG_Z`` lower,
        turned with the helicopter and swinging slightly.
        """
        sp = self.sprites
        hang = min(float(data.CARRY_HANG_Z), max(0.0, z))
        swing = math.sin(self.anim_time * 1.9 + heli.id) * 1.2
        ang = heli.angle
        vx = sx - math.sin(ang) * swing
        vy = sy + hang * K + math.cos(ang) * swing
        ckw = self._ckw(cargo)
        s, (ax, ay) = sp.unit_body(cargo.faction, cargo.role, ang, **ckw)
        surf.blit(s, (vx + ax, vy + ay))
        tv = self._turret_variant(cargo) if cargo.role == "rocket_truck" else ""
        if tv:
            ckw = dict(ckw, variant=tv)
        t = sp.unit_turret(cargo.faction, cargo.role, ang, ang, **ckw)
        if t is not None:
            ts, (tax, tay) = t
            surf.blit(ts, (vx + tax, vy + tay))
        # cable from the hook to the vehicle's roof (four slings meet there)
        top = sp.unit_top(cargo.faction, cargo.role) if hasattr(sp, "unit_top") else 10.0
        if hasattr(sp, "hook_offset"):
            hx, hy, hz = sp.hook_offset(heli.faction, heli.role, ang)
        else:
            hx, hy, hz = 0.0, 0.0, 2.0
        p0 = (sx + hx, sy + hy - hz * K)
        p1 = (vx, vy - top * K)
        pygame.draw.line(surf, (24, 22, 20), p0, p1, 2)
        pygame.draw.line(surf, (120, 116, 104), (p0[0] - 1, p0[1]), (p1[0] - 1, p1[1]), 1)
        pygame.draw.rect(surf, (40, 38, 34), (int(p1[0]) - 2, int(p1[1]) - 1, 4, 3))

    def _proj_lift(self, p) -> int:
        """Screen lift of a projectile: the shooter's lift at its start, the
        target's at its end, linear by the share of the flight done."""
        if self._lmap is None:
            return 0
        return projectile_lift(self._lmap, p, shooter_air(self.world, p))

    def _fx_source(self, air):
        """Tell the effects whether the particles spawned next come from an
        aircraft (None: by height; False: buildings / ground units keep the
        full plateau lift for high points); returns the previous setting."""
        fx = self.effects
        if fx is None or not hasattr(fx, "set_source_air"):
            return None
        return fx.set_source_air(air)

    def _draw_projectiles(self, surf, projs, ox, oy, vr) -> None:
        fx = self.effects
        ox0, oy0 = ox, oy
        for p in projs:
            if not getattr(p, "alive", True):
                continue
            kind = getattr(p, "kind", "bullet")
            if kind == "bullet":
                continue        # bullets are shown as tracers by Effects
            z = getattr(p, "z", 0.0)
            # section 45: the lift is interpolated from the shooter's to the
            # target's (no sim change: the projectile's z is relative)
            oy = oy0 - self._proj_lift(p) if self._lmap is not None else oy0
            ox = ox0
            if kind in ("rocket", "missile"):
                shx, shy = launch_shift(self.world, p)      # (starts at its launcher)
                ox, oy = ox + shx, oy + shy
            sx = p.x + ox
            sy = p.y - z * K + oy
            if not vr.collidepoint(sx, sy):
                continue
            a = getattr(p, "angle", 0.0)
            ca, sa = math.cos(a), math.sin(a)
            if getattr(p, "boost_t", 0.0) > 0.0:
                ca, sa = 0.0, -1.0          # vertical launch: nose up
            if kind == "bomb":
                self._draw_bomb(surf, p, sx, sy, ox, oy, ca, sa)
            elif kind == "rocket" and getattr(p, "weapon_id", "") == "salvo_rocket":
                # heavier artillery rocket: longer body, big exhaust flame
                gx, gy = p.x + z * _SHADOW_DX + ox, p.y + z * _SHADOW_DY + oy
                if z < 60:
                    pygame.draw.line(surf, (60, 54, 44), (gx - ca * 4, gy - sa * 4),
                                     (gx + ca * 4, gy + sa * 4), 2)
                pygame.draw.line(surf, (58, 60, 56), (sx - ca * 5, sy - sa * 5),
                                 (sx + ca * 4, sy + sa * 4), 3)
                pygame.draw.line(surf, (214, 210, 196), (sx - ca * 2, sy - sa * 2),
                                 (sx + ca * 4, sy + sa * 4), 1)
                self._draw_jet(surf, p, sx - ca * 5, sy - sa * 5, ca, sa)
            elif kind == "rocket" and getattr(p, "weapon_id", "").startswith("tank_rocket"):
                # the Longbow's big rocket as it lay on the rail: white, red nose, fins
                gx, gy = p.x + z * _SHADOW_DX + ox, p.y + z * _SHADOW_DY + oy
                pygame.draw.line(surf, (60, 54, 44), (gx - ca * 7, gy - sa * 7),
                                 (gx + ca * 7, gy + sa * 7), 3)
                self._draw_jet(surf, p, sx - ca * 8, sy - sa * 8, ca, sa)
                tail, neck = (sx - ca * 8, sy - sa * 8), (sx + ca * 5, sy + sa * 5)
                nose = (sx + ca * 9, sy + sa * 9)
                fin = (sx - ca * 7, sy - sa * 7)
                pygame.draw.line(surf, (52, 54, 50), (fin[0] - sa * 4, fin[1] + ca * 4),
                                 (fin[0] + sa * 4, fin[1] - ca * 4), 2)
                pygame.draw.line(surf, (44, 44, 42), tail, nose, 5)
                pygame.draw.line(surf, (232, 230, 222), tail, neck, 3)
                pygame.draw.line(surf, (206, 40, 32), neck, nose, 3)
            elif kind == "rocket":
                # tiny shadow, body and exhaust flame
                gx, gy = p.x + z * _SHADOW_DX + ox, p.y + z * _SHADOW_DY + oy
                pygame.draw.line(surf, (60, 54, 44), (gx - ca * 3, gy - sa * 3),
                                 (gx + ca * 3, gy + sa * 3), 2)
                pygame.draw.line(surf, (70, 72, 70), (sx - ca * 4, sy - sa * 4),
                                 (sx + ca * 3, sy + sa * 3), 3)
                pygame.draw.line(surf, (200, 200, 190), (sx, sy), (sx + ca * 3, sy + sa * 3), 1)
                self._draw_jet(surf, p, sx - ca * 4, sy - sa * 4, ca, sa)
            elif kind == "barrel":
                self._draw_barrel(surf, p, sx, sy, ox, oy)
            elif kind == "missile":
                self._draw_missile(surf, p, sx, sy, ox, oy, ca, sa)
            elif kind == "flame":
                if fx is not None and hasattr(fx, "_glow"):
                    g = fx._glow(5, "fire", 8)
                    surf.blit(g, (sx - 5, sy - 5), special_flags=pygame.BLEND_RGB_ADD)
                pygame.draw.circle(surf, (255, 170, 60), (int(sx), int(sy)), 2)
                pygame.draw.circle(surf, (255, 240, 190), (int(sx), int(sy)), 1)
            elif kind == "shell":
                pygame.draw.line(surf, (255, 200, 110), (sx - ca * 5, sy - sa * 5), (sx, sy), 2)
                pygame.draw.circle(surf, (255, 240, 190), (int(sx), int(sy)), 1)
            elif kind == "flak":
                pygame.draw.line(surf, (255, 170, 80), (sx - ca * 4, sy - sa * 4), (sx, sy), 2)
            elif kind == "torpedo":
                # a dark torpedo body and a short white bubble wake
                for k in range(1, 5):
                    pygame.draw.circle(surf, (210, 230, 240), (int(sx - ca * (5 + k * 5)),
                                                               int(sy - sa * (5 + k * 5))), max(1, 3 - k // 2))
                pygame.draw.line(surf, (36, 38, 42), (sx - ca * 5, sy - sa * 5),
                                 (sx + ca * 4, sy + sa * 4), 3)
                pygame.draw.line(surf, (190, 70, 50), (sx + ca * 2, sy + sa * 2),
                                 (sx + ca * 4, sy + sa * 4), 3)
            else:
                pygame.draw.circle(surf, (255, 230, 160), (int(sx), int(sy)), 1)

    def _draw_jet(self, surf, p, x: float, y: float, ca: float, sa: float) -> None:
        """The flickering flame out of a rocket's tail at screen (x, y): long
        while the booster burns, a short one after it (section 112)."""
        size = ROCKET_JET.get(getattr(p, "weapon_id", ""), 0.75)
        burn = 1.0 - min(1.0, getattr(p, "travelled", 0.0) / BOOST_PX)
        flick = 0.85 + 0.15 * math.sin(self.anim_time * 70.0 + getattr(p, "sx", 0.0))
        ln = size * (5.0 + 9.0 * burn) * flick
        w = size * (1.5 + 0.9 * burn)
        fx = self.effects
        if fx is not None and hasattr(fx, "_glow"):
            r = int(size * (5 + 4 * burn))
            surf.blit(fx._glow(r, "fire", 8), (x - ca * ln * 0.3 - r, y - sa * ln * 0.3 - r),
                      special_flags=pygame.BLEND_RGB_ADD)
        for k, ww, col in ((1.0, w, (246, 128, 34)), (0.62, w * 0.62, (255, 222, 120)),
                           (0.32, w * 0.36, (255, 255, 240))):
            pygame.draw.polygon(surf, col, [(x - sa * ww, y + ca * ww), (x + sa * ww, y - ca * ww),
                                            (x - ca * ln * k, y - sa * ln * k)])

    TRAIL_LEN = {"barrel": 14, "missile": 26}

    def _trail(self, p, kind: str) -> list:
        """Record this frame's position of a barrel / missile and return its
        recent positions (oldest first).  Stale trails are dropped."""
        now = self.anim_time
        rec = self._trails.get(id(p))
        if rec is None or rec[2] is not p:
            rec = self._trails[id(p)] = [now, [], p]
        z = float(getattr(p, "z", 0.0))
        if self._lmap is not None:
            z += self._proj_lift(p) / K     # drawn height incl. the plateau lift
        pts = rec[1]
        if not pts or (pts[-1][0] - p.x) ** 2 + (pts[-1][1] - p.y) ** 2 + (pts[-1][2] - z) ** 2 > 9.0:
            pts.append((p.x, p.y, z))
            del pts[:-self.TRAIL_LEN[kind]]
        rec[0] = now
        if len(self._trails) > 64 or self._rng.random() < 0.05:
            for k in [k for k, r in self._trails.items() if now - r[0] > 0.5]:
                del self._trails[k]
        return pts

    def _trail_lift(self, p) -> int:
        """The lift already in ``oy`` while ``p`` is drawn (trail points carry
        their own, see :meth:`_trail`)."""
        return self._proj_lift(p) if self._lmap is not None else 0

    def _draw_trail(self, surf, pts, ox, oy, col, width, fade_to_fire=False) -> None:
        """Fading smoke puffs along recorded positions (oldest = faintest)."""
        n = len(pts)
        for i, (x, y, z) in enumerate(pts[:-1]):
            f = (i + 1) / n                       # 0 = oldest .. 1 = newest
            r = max(1, int(width * (1.6 - 0.8 * f)))
            sx, sy = x + ox, y - z * K + oy
            if fade_to_fire and f > 0.75:
                c = (255, int(150 + 60 * f), 60)
            else:
                g = int(col[0] * (0.55 + 0.45 * f))
                c = (g, int(col[1] * (0.55 + 0.45 * f)), int(col[2] * (0.55 + 0.45 * f)))
            pygame.draw.circle(surf, c, (int(sx), int(sy)), r)

    def _draw_barrel(self, surf, p, sx, sy, ox, oy) -> None:
        """A burning oil barrel tumbling on its arc, with its ground shadow and
        a trail of black smoke; it looks bigger the higher it flies."""
        z = getattr(p, "z", 0.0)
        scale = 1.0 + min(0.6, z / 160.0)          # nearer the camera at the apex
        r = max(3, 6 - int(z / 40))
        pygame.draw.ellipse(surf, (34, 30, 26), (p.x + ox - r, p.y + oy - 2, 2 * r, 4))
        self._draw_trail(surf, self._trail(p, "barrel"), ox, oy + self._trail_lift(p),
                         (70, 62, 56), 3.0 * scale, fade_to_fire=True)
        spin = self.anim_time * 11.0 + id(p) % 7
        c, s_ = math.cos(spin), math.sin(spin)
        hl, hw = 6.5 * scale, 4.5 * scale          # half length / half width on screen
        pts = [(sx + c * hl * a - s_ * hw * b, sy + s_ * hl * a + c * hw * b)
               for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        pygame.draw.polygon(surf, (24, 20, 18), pts, 0)
        inner = [(sx + (x - sx) * 0.82, sy + (y - sy) * 0.82) for x, y in pts]
        pygame.draw.polygon(surf, (150, 46, 30), inner, 0)
        for k in (-0.45, 0.45):                    # the barrel's two hoops
            pygame.draw.line(surf, (40, 30, 26),
                             (sx + c * hl * k - s_ * hw * 0.82, sy + s_ * hl * k + c * hw * 0.82),
                             (sx + c * hl * k + s_ * hw * 0.82, sy + s_ * hl * k - c * hw * 0.82), 2)
        fx = self.effects
        if fx is not None and hasattr(fx, "flame_tongue"):
            img = fx.flame_tongue(14, int(self.anim_time * 12.0))
            surf.blit(img, (sx - img.get_width() // 2 + 1, sy - img.get_height() + 2))
            g = fx._glow(10, "fire", 7)
            surf.blit(g, (sx - 10, sy - 12), special_flags=pygame.BLEND_RGB_ADD)

    def _draw_missile(self, surf, p, sx, sy, ox, oy, ca, sa) -> None:
        """A cruise missile: a long white body pitched along its climb / dive,
        a big exhaust flame, a long smoke trail and its shadow on the ground."""
        z = getattr(p, "z", 0.0)
        gx, gy = p.x + z * _SHADOW_DX * 0.5 + ox, p.y + z * _SHADOW_DY * 0.5 + oy
        pygame.draw.line(surf, (40, 36, 30), (gx - ca * 16, gy - sa * 16), (gx + ca * 16, gy + sa * 16),
                         4)
        self._draw_trail(surf, self._trail(p, "missile"), ox, oy + self._trail_lift(p),
                         (196, 194, 188), 3.5)
        # climb rate on its arc (Projectile.update): z ~ sin(frac * pi) * apex
        total = max(1.0, float(getattr(p, "total", 1.0)))
        frac = min(1.0, float(getattr(p, "travelled", 0.0)) / total)
        w = data.WEAPONS.get(getattr(p, "weapon_id", ""), None)
        apex = min(getattr(w, "arc", 0.0) or 0.0, total * 0.25)
        dz = math.cos(frac * math.pi) * math.pi * apex / total
        dx, dy = ca, sa - dz * K
        n = math.hypot(dx, dy) or 1.0
        dx, dy = dx / n, dy / n
        L = 17.0                                    # half length on screen
        fx = self.effects
        if fx is not None and hasattr(fx, "_glow"):
            g = fx._glow(20, "exhaust", 8)
            surf.blit(g, (sx - dx * (L + 6) - 20, sy - dy * (L + 6) - 20),
                      special_flags=pygame.BLEND_RGB_ADD)
        tail = (sx - dx * L, sy - dy * L)
        nose = (sx + dx * L, sy + dy * L)
        pygame.draw.line(surf, (30, 30, 30), tail, nose, 9)
        pygame.draw.line(surf, _MISSILE, tail, nose, 6)
        pygame.draw.line(surf, (255, 255, 255), (tail[0] - dy * 1.5, tail[1] + dx * 1.5),
                         (nose[0] - dy * 1.5, nose[1] + dx * 1.5), 1)            # highlight
        pygame.draw.line(surf, (60, 64, 60), (sx + dx * (L - 6), sy + dy * (L - 6)), nose, 6)
        pygame.draw.circle(surf, (190, 40, 30), (int(sx + dx * (L - 9)), int(sy + dy * (L - 9))), 2)
        for k in (0.0, -5.0):                       # tail fins + mid wings
            bx, by = tail[0] + dx * (6 - k * 2.4), tail[1] + dy * (6 - k * 2.4)
            span = 7 if k == 0.0 else 9
            pygame.draw.line(surf, (30, 30, 30), (bx - dy * span, by + dx * span),
                             (bx + dy * span, by - dx * span), 3)
        pygame.draw.line(surf, (255, 236, 180), (tail[0] - dx * 12, tail[1] - dy * 12), tail, 6)
        pygame.draw.line(surf, (255, 255, 240), (tail[0] - dx * 7, tail[1] - dy * 7), tail, 3)

    @staticmethod
    def _draw_bomb(surf, p, sx, sy, ox, oy, ca, sa) -> None:
        """A dark finned bomb falling (nose tipping down) + its small shadow."""
        z = getattr(p, "z", 0.0)
        ft = getattr(p, "fall_time", 0.0) or 1.0
        f = max(0.0, min(1.0, getattr(p, "fall_t", 0.0) / ft))
        gx, gy = WorldRenderer.air_shadow_offset(z)
        r = max(1, 3 - int(z / 30))
        pygame.draw.ellipse(surf, (30, 28, 24), (p.x + gx + ox - r, p.y + gy + oy - 1, 2 * r, 3))
        ln = 4.0 * (1.0 - 0.6 * f)       # it pitches nose-down: shorter from above
        nx, ny = sx + ca * ln * 0.5, sy + sa * ln * 0.5 + 1.5 * f
        bx, by = sx - ca * ln * 0.5, sy - sa * ln * 0.5 - 1.5 * f
        pygame.draw.line(surf, (34, 34, 30), (bx, by), (nx, ny), 4)
        pygame.draw.line(surf, (96, 98, 88), (bx, by - 1), (nx, ny - 1), 1)
        pygame.draw.line(surf, (24, 24, 22), (bx - sa * 2.5, by + ca * 2.5),
                         (bx + sa * 2.5, by - ca * 2.5), 1)        # tail fins

    # ------------------------------------------------------------------
    # repair stations (welding arcs between rigs and the unit on the pad)
    # ------------------------------------------------------------------
    REPAIR_FLASH = 0.3        # s after the last repair tick the arcs keep burning

    def _draw_repairs(self, surf, buildings, ox, oy, dt) -> None:
        sp = self.sprites
        if not hasattr(sp, "building_tool_points"):
            return
        world = self.world
        now = float(getattr(world, "time", 0.0))
        fx = self.effects
        rng = self._rng
        for b in buildings:
            if not getattr(b.defn, "repair_rate", 0) or not getattr(b, "complete", True):
                continue
            uid = getattr(b, "docked_id", None)
            if uid is None or now - getattr(b, "last_fire", -99.0) > self.REPAIR_FLASH:
                continue
            u = world.entities.get(uid) if hasattr(world, "entities") else None
            if u is None:
                continue
            uz = getattr(u, "z", 0.0) + (6.0 if getattr(u, "z", 0.0) > 4 else 5.0)
            boy = oy - self._blift(b)
            x0, y0 = b.tx * TILE, b.ty * TILE
            for i, (px, py, pz) in enumerate(sp.building_tool_points(b.faction, b.role)):
                # each rig burns in short bursts
                if math.sin(self.anim_time * 9.0 + i * 2.1 + b.id) < -0.35:
                    continue
                ex = u.x + rng.uniform(-4.0, 4.0) + (px - b.defn.pad_offset[0]) * 0.18
                ey = u.y + rng.uniform(-3.0, 3.0)
                a = (x0 + px + ox, y0 + py - pz * K + boy)
                e = (ex + ox, ey - uz * K + boy)
                self._arc(surf, a, e)
                if fx is not None:
                    if hasattr(fx, "_glow"):
                        g = fx._glow(5, "spark", 8)
                        surf.blit(g, (e[0] - 5, e[1] - 5), special_flags=pygame.BLEND_RGB_ADD)
                    if dt > 0 and hasattr(fx, "repair_sparks") and rng.random() < dt * 14:
                        fx.repair_sparks(ex, ey, uz)

    # ------------------------------------------------------------------
    # slewing repair cranes (section 95): the Main Dock's tower crane and the
    # support ship's deck crane.  Pre-rendered model parts (the top per heading,
    # the trolley / boom sections sliding along it, the hook block) drawn on the
    # mast / pedestal of the building / hull sprite; the cable, the lights and the
    # welding are drawn live at the projected position of the sheave.
    # ------------------------------------------------------------------
    CRANE_DWELL = 3.5         # s the hook stays on one job while others wait
    CRANE_HOLD = 0.7          # s the hook stays on the work after the last repair tick
    CRANE_HOOK_DOWN = 1.25    # s the hook takes down to the work ...
    CRANE_HOOK_UP = 0.95      # ... and back up
    CRANE_SLACK = 4.0         # px past the boom's reach the hook still gets to
    CRANE_DEAD = 3.0          # px the work may drift under a lowered hook before the boom follows
    CRANE_DECK_Z = 5.0        # height of a ship's deck (the work under the hook)
    CRANE_STALE = 0.5         # s unseen after which a crane is put into its pose, not animated
    CRANE_HELLO = 1.6         # s the beacon flashes when a crane is commissioned

    @staticmethod
    def _noise(n: float) -> float:
        """A fixed pseudo-random number in [0, 1) for ``n`` (flicker that stands
        still with the clock it is derived from)."""
        v = math.sin(n * 12.9898) * 43758.5453
        return v - math.floor(v)

    @staticmethod
    def _deck_point(u, px: float, py: float) -> Tuple[float, float]:
        """The point on the middle of ship ``u``'s deck nearest to (px, py)."""
        r = float(getattr(u.defn, "radius", 12.0))
        c, s_ = math.cos(u.angle), math.sin(u.angle)
        dx, dy = px - u.x, py - u.y
        hl, hw = r * 0.6, r * 0.14
        lx = max(-hl, min(hl, dx * c + dy * s_))
        ly = max(-hw, min(hw, -dx * s_ + dy * c))
        return u.x + lx * c - ly * s_, u.y + lx * s_ + ly * c

    @staticmethod
    def _work_point(b, px: float, py: float) -> Tuple[float, float]:
        """Where a crane at (px, py) works on building ``b``: a little inside the
        nearest edge, clear of the repair icon over the middle of its top edge."""
        x0, y0 = b.tx * TILE, b.ty * TILE
        x1, y1 = x0 + b.w * TILE, y0 + b.h * TILE
        x = min(max(px, x0 + 6.0), x1 - 6.0)
        y = min(max(py, y0 + 6.0), y1 - 6.0)
        cx = (x0 + x1) * 0.5
        if py < y0 and abs(x - cx) < 16.0 and x1 - x0 > 48.0:
            x = cx + (16.0 if px >= cx else -16.0)
        return x, y

    def _crane_jobs(self, e, px: float, py: float, pid: int, now: float, ents) -> list:
        """What the crane of ``e`` works on right now: ``(id, x, y, z, kind, live,
        hull angle)`` per job (kind 0: a ship, 1: a building; ``live``: the repair
        ticked just now - the hook stays ``CRANE_HOLD`` s longer).  Only what the
        viewer sees - a crane never points at a hidden ship."""
        jobs = []
        if e.kind == "building":
            ids = getattr(e, "dock_fix_ids", ())
            age = now - getattr(e, "dock_fix_t", -99.0)
        else:
            ids = getattr(e, "crane_fix_ids", ())
            age = now - getattr(e, "crane_fix_t", -99.0)
        if ids and 0.0 <= age <= self.CRANE_HOLD:
            live = age <= self.REPAIR_FLASH
            for uid in ids:
                u = ents.get(uid)
                if (u is None or not getattr(u, "alive", True) or u.kind != "unit"
                        or not self._visible(u, pid)):
                    continue
                x, y = self._deck_point(u, px, py)
                jobs.append((uid, x, y, getattr(u, "z", 0.0) + self.CRANE_DECK_Z, 0, live,
                             u.angle))
        if (e.kind == "unit" and getattr(e, "order", "") == "repair_building"
                and getattr(e, "fix_state", "") == "repairing"):
            b = ents.get(getattr(e, "fix_id", None))
            age = now - getattr(e, "last_fire", -99.0)
            if (b is not None and b.kind == "building" and getattr(b, "alive", True)
                    and 0.0 <= age <= self.CRANE_HOLD):
                x, y = self._work_point(b, px, py)
                jobs.append((b.id, x, y, 4.0, 1, age <= self.WORK_FLASH, None))
        return jobs

    def _crane_rigs(self, buildings, ghosts, ground, pid: int, dt: Optional[float]) -> dict:
        """The cranes in view this frame, their poses advanced by ``dt`` s (None: by
        the world clock; nothing moves while the game is paused): owner id ->
        :class:`_CraneRig`."""
        sp = self.sprites
        crane_of = getattr(sp, "crane", None)
        self._crane_done = {}
        if crane_of is None:
            return {}
        world = self.world
        now = float(getattr(world, "time", 0.0))
        if dt is None:          # no effects clock: follow the world's
            last = self._crane_wt
            dt = 0.0 if last is None else max(0.0, min(0.1, now - last))
        self._crane_wt = now
        states = self._cranes
        if states is None:
            states = self._cranes = {}
        ents = getattr(world, "entities", None) or {}
        was = self._crane_view          # what could carry a crane, in view last frame
        live = self._crane_live         # whose crane was animated last frame
        moved = set()
        view = set()
        rigs = {}
        for b in buildings:
            cm = crane_of(b.faction, b.role)
            if cm is None:
                continue
            view.add(b.id)
            if not getattr(b, "complete", True):
                continue
            st = states.get(b.id)
            if st is None:
                st = states[b.id] = _CraneAnim(cm.park)
            mx, my = int(round(cm.mount[0])), int(round(cm.mount[1]))
            px, py = b.tx * TILE + mx, b.ty * TILE + my
            jobs = self._crane_jobs(b, px, py, pid, now, ents)
            self._crane_advance(st, cm, px, py, 0.0, jobs, dt, now, b.id in was, b.id in live)
            moved.add(b.id)
            rigs[b.id] = _CraneRig(b, cm, st, px, py, 0.0, jobs, self._ckw(b),
                                   self._crane_dim(b), mx, my)
        for g in ghosts:        # a remembered dock: its crane as it was last seen
            if not getattr(g, "complete", True):
                continue
            cm = crane_of(g.faction, g.role)
            if cm is None:
                continue
            st = states.get(g.id)
            if st is None:
                st = states[g.id] = _CraneAnim(cm.park)
            mx, my = int(round(cm.mount[0])), int(round(cm.mount[1]))
            rigs[g.id] = _CraneRig(g, cm, st, g.tx * TILE + mx, g.ty * TILE + my, 0.0, (),
                                   self._ckw(g), self._crane_dim(g), mx, my)
        n = getattr(sp, "ROTATIONS", 32)
        two_pi = 2.0 * math.pi
        for u in ground:
            if not getattr(u.defn, "crane", False):
                continue
            cm = crane_of(u.faction, u.role)
            if cm is None:
                continue
            view.add(u.id)
            if (getattr(u, "tank_mode", "") != "mixed"
                    or not self._body_variant(u).startswith("crane")):
                continue
            st = states.get(u.id)
            if st is None:
                st = states[u.id] = _CraneAnim(cm.park)
            # the pedestal turns with the hull sprite (snapped like a turret mount)
            base = sp.rot_index(u.angle) * two_pi / n
            c, s_ = math.cos(base), math.sin(base)
            mx = int(round(cm.mount[0] * c - cm.mount[1] * s_))
            my = int(round(cm.mount[0] * s_ + cm.mount[1] * c))
            px, py = u.x + mx, u.y + my
            if st.base is not None and st.base != base and st.busy:
                # the hull turns under a working boom: the boom keeps its heading
                st.ang = (st.ang + st.base - base + math.pi) % two_pi - math.pi
            st.base = base
            jobs = self._crane_jobs(u, px, py, pid, now, ents)
            self._crane_advance(st, cm, px, py, base, jobs, dt, now, u.id in was, u.id in live)
            moved.add(u.id)
            self._crane_done[u.id] = True
            rigs[u.id] = _CraneRig(u, cm, st, px, py, base, jobs, self._ckw(u), 0.0, mx, my)
        self._crane_view = view
        self._crane_live = moved
        # forget the cranes of things that are gone
        self._crane_gc += 1
        if self._crane_gc >= 240:
            self._crane_gc = 0
            for k in [k for k in states if k not in ents
                      or not getattr(ents[k], "alive", True)]:
                del states[k]
        return rigs

    def _crane_dim(self, b) -> float:
        """How much the crane of dock ``b`` (or of its remembered picture) is
        darkened with it: switched off, or sooted with the damaged look."""
        if self._switched_off(b):
            return self.DISABLED_DIM
        return 0.68 if self._bstate(b) == "damaged" else 0.0

    def _crane_advance(self, st, cm, px: float, py: float, base: float, jobs, dt: float,
                       now: float, in_place: bool, live: bool = False) -> None:
        """Move one crane on by ``dt`` s.  A crane the viewer has not watched for a
        while (first sight, scrolled back into view) is put straight into its pose;
        one that appears where they look (the dock was completed, the ship rigged
        its crane) starts parked with its beacon flashing.  ``live``: it was drawn
        last frame - then a jump of the world clock (a network catch-up) is no
        reason for either: it just moves on."""
        seen = st.seen
        if live and seen is not None and now >= seen:
            if dt > 0.0:
                self._crane_step(st, cm, px, py, base, jobs, dt)
        elif seen is None or now < seen or now - seen > self.CRANE_STALE:
            if in_place:
                st.reset(cm.park)
                st.hello = self.CRANE_HELLO
            else:
                self._crane_snap(st, cm, px, py, base, jobs)
        elif dt > 0.0:
            self._crane_step(st, cm, px, py, base, jobs, dt)
        st.seen = now

    def _crane_pick(self, st, cm, px: float, py: float, jobs):
        """The job under the hook: stay on it, move on after ``CRANE_DWELL`` s when
        others wait; the jobs within the boom's reach first."""
        if not jobs:
            st.focus = None
            st.dwell = 0.0
            return None
        lim = cm.reach1 + self.CRANE_SLACK
        near = [j for j in jobs if math.hypot(j[1] - px, j[2] - py) <= lim]
        job = None
        for j in jobs:
            if j[0] == st.focus:
                job = j
                break
        pool = near or jobs
        if (job is None or (near and job not in near)
                or (st.dwell > self.CRANE_DWELL and len(pool) > 1)):
            pool = sorted(pool, key=lambda j: j[0])
            cur = st.focus if st.focus is not None else -1
            job = next((j for j in pool if j[0] > cur), pool[0])
        if job[0] != st.focus:
            st.focus = job[0]
            st.dwell = 0.0
            st.near = False
        return job

    def _crane_goal(self, st, cm, px: float, py: float, base: float, job):
        """(boom angle, extension, hook travel) the crane heads for."""
        if job is None:
            st.near = False
            return cm.park, 0.0, 0.0
        span = max(1e-3, cm.reach1 - cm.reach0)
        dx, dy = job[1] - px, job[2] - py
        dist = math.hypot(dx, dy)
        # (a little more slack once it is on the job: no flapping at the limit)
        st.near = dist <= cm.reach1 + self.CRANE_SLACK * (2.0 if st.near else 1.0)
        st.zwork = job[3]
        ang = (math.atan2(dy, dx) - base) if dist > 1e-3 else st.ang
        # a job the boom cannot reach: it points there, all the way out, the hook
        # stays up (the crew welds on the deck in its floodlight)
        return ang, min(span, max(0.0, dist - cm.reach0)), (1.0 if st.near else 0.0)

    def _crane_snap(self, st, cm, px: float, py: float, base: float, jobs) -> None:
        """Put a crane straight into the pose its work asks for (parked without)."""
        st.reset(cm.park)
        job = self._crane_pick(st, cm, px, py, jobs)
        if job is None:
            return
        ang, ext, drop = self._crane_goal(st, cm, px, py, base, job)
        st.ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
        st.ext, st.drop = ext, drop
        st.busy = True
        st.weld = drop >= 0.97

    def _crane_step(self, st, cm, px: float, py: float, base: float, jobs, dt: float) -> None:
        """Advance one crane by ``dt`` s: pick the job, hoist the hook before a long
        swing, slew and run out with eased speeds, lower the hook on the work; with
        nothing to do hoist, swing back and park."""
        two_pi = 2.0 * math.pi
        span = max(1e-3, cm.reach1 - cm.reach0)
        st.t += dt
        if st.hello > 0.0:
            st.hello = max(0.0, st.hello - dt)
        job = self._crane_pick(st, cm, px, py, jobs)
        goal_a, goal_e, goal_d = self._crane_goal(st, cm, px, py, base, job)
        if job is not None and st.near and not st.travel and st.drop > 0.5:
            # the hook is down on the work: small drift is welded from where it hangs
            a = base + st.ang
            r = cm.reach0 + st.ext
            if math.hypot(job[1] - px - r * math.cos(a),
                          job[2] - py - r * math.sin(a)) <= self.CRANE_DEAD:
                goal_a, goal_e = st.ang, st.ext
        aerr = (goal_a - st.ang + math.pi) % two_pi - math.pi
        eerr = goal_e - st.ext
        if st.travel:
            if abs(aerr) < 0.03 and abs(eerr) < 1.0 and abs(st.vel) < 0.2:
                st.travel = False
        elif abs(aerr) > 0.3 or abs(eerr) > 10.0:
            st.travel = True            # a long way: hoist the hook first
        can_move = not st.travel or st.drop < 0.12
        if st.travel:
            goal_d = 0.0
        # ---- slewing: speed up, cruise, brake into the heading ------------------
        vmax = cm.slew
        acc = vmax * 1.8
        want = 0.0
        if can_move and abs(aerr) > 1e-4:
            want = math.copysign(min(vmax, math.sqrt(1.6 * acc * abs(aerr))), aerr)
        st.vel += max(-acc * 1.5 * dt, min(acc * 1.5 * dt, want - st.vel))
        step = st.vel * dt
        if abs(aerr) < 0.012 and abs(st.vel) < 0.25:
            st.ang, st.vel = goal_a, 0.0        # (exactly: the park pose is one pose)
        elif step * aerr > 0.0 and abs(step) > abs(aerr):
            st.ang, st.vel = goal_a, st.vel * 0.3
        else:
            st.ang += step
        if not -math.pi <= st.ang <= math.pi:
            st.ang = (st.ang + math.pi) % two_pi - math.pi
        # ---- trolley / telescopic boom (runs out when it points there) -----------
        emax = span / 1.6
        eacc = emax * 3.0
        want = 0.0
        if can_move and abs(eerr) > 0.05 and (eerr < 0.0 or abs(aerr) <= cm.gate):
            want = math.copysign(min(emax, math.sqrt(1.6 * eacc * abs(eerr))), eerr)
        st.ext_v += max(-eacc * 1.5 * dt, min(eacc * 1.5 * dt, want - st.ext_v))
        step = st.ext_v * dt
        if abs(eerr) < 0.3 and abs(st.ext_v) < 4.0:
            st.ext, st.ext_v = goal_e, 0.0
        elif step * eerr > 0.0 and abs(step) > abs(eerr):
            st.ext, st.ext_v = goal_e, 0.0
        else:
            st.ext = max(0.0, min(span, st.ext + step))
        # ---- hoist ----------------------------------------------------------------
        if st.drop < goal_d:
            st.drop = min(goal_d, st.drop + dt / self.CRANE_HOOK_DOWN)
        elif st.drop > goal_d:
            st.drop = max(goal_d, st.drop - dt / self.CRANE_HOOK_UP)
        st.weld = job is not None and st.near and not st.travel and st.drop >= 0.97
        if st.weld:
            st.dwell += dt
        elif job is not None and not st.near and not st.travel:
            st.dwell += dt              # pointing at a far one: move on as well
        st.busy = (job is not None or st.travel or st.drop > 0.01
                   or abs(aerr) > 0.02 or abs(eerr) > 0.5)
        # ---- the hook swings on its cable behind the sheave ----------------------
        a = base + st.ang
        r = cm.reach0 + st.ext
        tx, ty = px + r * math.cos(a), py + r * math.sin(a)
        if st.bx is None or abs(tx - st.tx) + abs(ty - st.ty) > 48.0:
            st.bx, st.by, st.bvx, st.bvy = tx, ty, 0.0, 0.0
        else:
            w = 5.0
            z = 1.0 if st.weld else 0.2
            tvx, tvy = (tx - st.tx) / dt, (ty - st.ty) / dt
            st.bvx += (w * w * (tx - st.bx) - 2.0 * z * w * (st.bvx - tvx)) * dt
            st.bvy += (w * w * (ty - st.by) - 2.0 * z * w * (st.bvy - tvy)) * dt
            st.bx += st.bvx * dt
            st.by += st.bvy * dt
            dx, dy = st.bx - tx, st.by - ty
            d = math.hypot(dx, dy)
            if d > 7.0:
                st.bx, st.by = tx + dx * 7.0 / d, ty + dy * 7.0 / d
        st.tx, st.ty = tx, ty

    def _crane_placed(self, surf, rig, dt: float, late: list) -> None:
        """The carrier of ``rig`` was just drawn: pin the crane to its sprite's
        pixel origin (no jitter between the two) and draw it right away if it is
        parked - a crane at work swings over everything on the ground and waits
        in ``late``."""
        rig.sx = self._org[0] + rig.mx
        rig.sy = self._org[1] + rig.my
        if rig.st.busy:
            late.append(rig)
        else:
            self._draw_crane(surf, rig, dt)

    def _hook_shadow(self, level: int) -> pygame.Surface:
        key = ("hookshadow", level)
        s = self._rect_fill.get(key)
        if s is None:
            s = pygame.Surface((9, 6), pygame.SRCALPHA)
            pygame.draw.ellipse(s, (8, 10, 6, 22 * level), (0, 0, 9, 6))
            pygame.draw.ellipse(s, (8, 10, 6, 34 * level), (2, 1, 5, 4))
            self._rect_fill[key] = s
        return s

    def _crane_shadow(self, surf, rig, a: float, c: float, s_: float, rise: float) -> None:
        """The soft shadow of the crane's top and of what is run out of it, on
        whatever lies under the boom (roofs, the quay, decks, the water)."""
        sp = self.sprites
        e, cm, st = rig.e, rig.cm, rig.st
        s, (ax, ay) = sp.crane_shadow(e.faction, e.role, -1, a)
        x0, y0 = rig.sx + ax, rig.sy + ay
        if st.ext <= 1.0:               # all in: the slides lie in the top's shadow
            surf.blit(s, (x0, y0))
            return
        parts = [(s, x0, y0)]
        l, t = x0, y0
        r, b = x0 + s.get_width(), y0 + s.get_height()
        for i, sl in enumerate(cm.slides):
            d = st.ext * sl.share
            s2, (ax, ay) = sp.crane_shadow(e.faction, e.role, i, a)
            x = rig.sx + ax + int(round(d * (c + rise * _SHADOW_DX)))
            y = rig.sy + ay + int(round(d * (s_ + rise * _SHADOW_DY)))
            parts.append((s2, x, y))
            l, t = min(l, x), min(t, y)
            r, b = max(r, x + s2.get_width()), max(b, y + s2.get_height())
        if not surf.get_clip().colliderect((l, t, r - l, b - t)):
            return
        # overlapping shadows must not darken twice: merged in one scratch surface
        w, h = r - l, b - t
        scr = self._crane_scratch
        if scr is None or scr.get_width() < w or scr.get_height() < h:
            scr = self._crane_scratch = pygame.Surface(
                (max(w, 288, scr.get_width() if scr else 0),
                 max(h, 288, scr.get_height() if scr else 0)), pygame.SRCALPHA)
        area = (0, 0, w, h)
        scr.fill((0, 0, 0, 0), area)
        for s2, x, y in parts:
            scr.blit(s2, (x - l, y - t), special_flags=pygame.BLEND_RGBA_MAX)
        surf.blit(scr, (l, t), area)

    def _crane_arc(self, surf, a, e, seed: float) -> None:
        """Jagged welding arc from ``a`` to ``e`` (screen px), its kinks fixed by
        ``seed``."""
        noise = self._noise
        pts = [a]
        for i, k in enumerate((0.35, 0.7)):
            pts.append((a[0] + (e[0] - a[0]) * k + (noise(seed + i * 3.1) - 0.5) * 3.0,
                        a[1] + (e[1] - a[1]) * k + (noise(seed + i * 5.3 + 1.7) - 0.5) * 3.0))
        pts.append(e)
        pygame.draw.lines(surf, (90, 150, 255), False, pts, 3)
        pygame.draw.lines(surf, (230, 245, 255), False, pts, 1)

    def _draw_crane(self, surf, rig, dt: float) -> None:
        """One crane on its carrier (``rig.sx`` / ``rig.sy``: the screen pixel of the
        ground point below its slewing axis): shadow, cable, boom sections / jib /
        trolley, hook block, beacon, floodlight and the welding where the hook
        works (a job out of the boom's reach is welded by its crew on deck).
        Everything that flickers follows the crane's own clock, so a paused frame
        is drawn exactly as the one before."""
        sp = self.sprites
        e, cm, st = rig.e, rig.cm, rig.st
        fac, role = e.faction, e.role
        a = sp.crane_angle(fac, role, rig.base + st.ang)
        c, s_ = math.cos(a), math.sin(a)
        span = max(1e-3, cm.reach1 - cm.reach0)
        rise = (cm.tip_z1 - cm.tip_z0) / span
        sx, sy = rig.sx, rig.sy
        ghost = isinstance(e, _Remembered)
        dim = rig.dim
        kw = rig.kw
        if not ghost:
            self._crane_shadow(surf, rig, a, c, s_, rise)
        # where the hook hangs on its cable below the sheave (px from the axis)
        r = cm.reach0 + st.ext
        tz = cm.tip_z0 + st.ext * rise
        gx, gy = r * c, r * s_
        z_up = tz - 1.2
        z_dn = min(z_up, st.zwork + cm.hook_len + 0.6)
        q = st.drop * st.drop * (3.0 - 2.0 * st.drop)
        hz = z_up + (z_dn - z_up) * q
        hx, hy = gx, gy
        if st.bx is not None:
            swing = min(1.0, 0.12 + (tz - hz) / 12.0)
            hx += (st.bx - st.tx) * swing
            hy += (st.by - st.ty) * swing
        top_pt = (sx + gx, sy + gy - tz * K)
        hook_pt = (sx + hx, sy + hy - hz * K)
        over = hz - cm.hook_len - st.zwork          # air between the hook and the work
        if st.drop > 0.05 and over < 12.0:
            lv = 3 if over < 3.0 else 2 if over < 7.0 else 1
            surf.blit(self._hook_shadow(lv),
                      (hook_pt[0] + (over + 1.0) * _SHADOW_DX - 4,
                       sy + hy - st.zwork * K + (over + 1.0) * _SHADOW_DY - 3))
        # the cable hangs behind the boom (hidden where the jib lies in front of it)
        if hook_pt[1] - top_pt[1] > 1.5:
            pygame.draw.line(surf, (20, 18, 16), top_pt, hook_pt, 1)
            pygame.draw.line(surf, (150, 146, 132), (top_pt[0] + 1, top_pt[1]),
                             (hook_pt[0] + 1, hook_pt[1]), 1)
        # telescopic sections come out from under the top (innermost first), a
        # trolley rides on it; all on the carrier's pixel grid
        slides = cm.slides
        for i in cm.under + (-1,) + cm.over:
            spr = sp.crane_part(fac, role, i, a, **kw)
            if dim:
                spr = sp.dimmed(spr, dim)
            ps, (ax, ay) = spr
            if i >= 0:
                d = st.ext * slides[i].share
                surf.blit(ps, (sx + ax + int(round(d * c)),
                               sy + ay + int(round(d * (s_ - rise * K)))))
            else:
                surf.blit(ps, (sx + ax, sy + ay))
        spr = sp.crane_hook(fac, role)
        if dim:
            spr = sp.dimmed(spr, dim)
        hs, (ax, ay) = spr
        surf.blit(hs, (int(hook_pt[0]) + ax, int(hook_pt[1]) + ay))
        if ghost:
            return
        fx = self.effects
        glow = getattr(fx, "_glow", None) if fx is not None else None
        add = pygame.BLEND_RGB_ADD
        t = st.t
        # beacon: flashes while the crane moves or works
        if (st.busy or st.hello > 0.0) and (t * 2.4 + e.id * 0.37) % 1.0 < 0.5:
            lx, ly, lz = cm.lamp
            bx = sx + int(round(lx * c - ly * s_))
            by = sy + int(round(lx * s_ + ly * c - lz * K))
            surf.fill((255, 196, 70), (bx - 1, by - 1, 2, 2))
            if glow is not None:
                surf.blit(glow(5, "coin", 6), (bx - 5, by - 5), special_flags=add)
        jobs = rig.jobs
        if not jobs:
            return
        noise = self._noise
        rng = self._rng
        tip_pt = (hook_pt[0], hook_pt[1] + cm.hook_len * K)
        for uid, jx, jy, jz, kind, live, ha in jobs:
            jx -= rig.px
            jy -= rig.py
            focus = uid == st.focus
            n0 = uid * 0.618
            if focus and not st.travel and glow is not None:
                # floodlight under the boom head, its pool on the work
                surf.blit(glow(4, "white", 7), (top_pt[0] - 4, top_pt[1] - 3), special_flags=add)
                if st.near:
                    surf.blit(glow(12, "white", 2), (sx + hx - 12, sy + hy - jz * K - 12),
                              special_flags=add)
                else:
                    surf.blit(glow(16, "white", 3), (sx + jx - 16, sy + jy - jz * K - 16),
                              special_flags=add)
            if not live:
                continue
            if ha is None:
                ux, uy = (1.0, 0.0) if abs(jy - gy) >= abs(jx - gx) else (0.0, 1.0)
            else:
                ux, uy = math.cos(ha), math.sin(ha)
            if focus and st.weld:
                # the weld under the hook: bursts of a steady white point, a
                # flickering blue glare and an arc, sparks and a wisp of smoke; it
                # works its way along the seam while the hook hangs still
                k = int(t * 30.0)
                wa = math.sin(t * 0.8 + uid) * 3.0
                wx = hx + wa * ux + (noise(k + n0) - 0.5) * 3.0
                wy = hy + wa * uy + (noise(k * 1.7 + n0) - 0.5) * 2.0
                w_pt = (sx + wx, sy + wy - jz * K)
                if noise(int(t * 3.2) * 7.3 + n0) > 0.2:
                    self._crane_arc(surf, tip_pt, w_pt, k * 0.71 + n0)
                    if glow is not None:
                        gr = 8 if noise(k * 0.37 + n0) > 0.3 else 5
                        surf.blit(glow(gr, "weld", 8), (w_pt[0] - gr, w_pt[1] - gr),
                                  special_flags=add)
                        surf.blit(glow(5, "white", 8), (w_pt[0] - 5, w_pt[1] - 5),
                                  special_flags=add)
                    surf.fill((255, 252, 236), (int(w_pt[0]) - 1, int(w_pt[1]) - 1, 2, 2))
                    if dt > 0 and fx is not None:
                        if rng.random() < dt * 13 and hasattr(fx, "repair_sparks"):
                            fx.repair_sparks(rig.px + wx, rig.py + wy, jz)
                        if rng.random() < dt * 1.8 and hasattr(fx, "emit_smoke"):
                            fx.emit_smoke(rig.px + wx, rig.py + wy, jz + 2.0, 2.2, False, 1.3)
                elif glow is not None:
                    surf.blit(glow(3, "spark", 6), (w_pt[0] - 3, w_pt[1] - 3), special_flags=add)
                continue
            # the hook is on its way, it is not this one's turn or it lies out of
            # reach: the crew welds on the deck (the repair shows from its first
            # tick, not only when the hook has come round)
            k = int(t * 5.0)
            kk = int(t * 30.0)
            for j in (0, 1):
                if noise(k * 1.3 + n0 + j * 17.0) < 0.42:
                    continue
                al = (noise(k * 2.1 + n0 + j * 5.0) - 0.5) * 14.0
                ac = (noise(k * 3.7 + n0 + j * 9.0) - 0.5) * 3.0
                wx = jx + al * ux - ac * uy
                wy = jy + al * uy + ac * ux
                w_pt = (sx + wx, sy + wy - jz * K)
                if glow is not None:
                    gr = 7 if noise(kk * 0.53 + n0 + j) > 0.35 else 4
                    surf.blit(glow(gr, "weld", 8), (w_pt[0] - gr, w_pt[1] - gr),
                              special_flags=add)
                surf.fill((240, 248, 255), (int(w_pt[0]), int(w_pt[1]), 1, 1))
                if dt > 0 and fx is not None and rng.random() < dt * 7 \
                        and hasattr(fx, "repair_sparks"):
                    fx.repair_sparks(rig.px + wx, rig.py + wy, jz)

    # ------------------------------------------------------------------
    # bulldozers repairing buildings, engineers repairing / sabotaging
    # ------------------------------------------------------------------
    WORK_FLASH = 0.3          # s after the last work tick the sparks keep flying

    @staticmethod
    def _edge_point(b, x: float, y: float) -> Tuple[float, float]:
        """The point of ``b``'s footprint nearest to (x, y)."""
        x0, y0 = b.tx * TILE, b.ty * TILE
        return (min(max(x, x0 + 3.0), x0 + b.w * TILE - 3.0),
                min(max(y, y0 + 3.0), y0 + b.h * TILE - 3.0))

    def _draw_field_work(self, surf, ground, ox, oy, dt) -> None:
        self._repairing = set()
        world = self.world
        ents = getattr(world, "entities", None)
        if not ents:
            return
        now = float(getattr(world, "time", 0.0))
        fx = self.effects
        rng = self._rng
        glow = getattr(fx, "_glow", None) if fx is not None else None
        oy0 = oy
        for u in ground:
            order = getattr(u, "order", "")
            oy = oy0 - self._ulift(u)
            if order == "repair_building" and getattr(u, "fix_state", "") == "repairing":
                if now - getattr(u, "last_fire", -99.0) > self.WORK_FLASH:
                    continue
                b = ents.get(getattr(u, "fix_id", None))
                if b is None:
                    continue
                self._repairing.add(b.id)
                # sparks fly where the blade touches the building + a few on it
                ex, ey = self._edge_point(b, u.x + math.cos(u.angle) * u.defn.radius,
                                          u.y + math.sin(u.angle) * u.defn.radius)
                if u.id in self._crane_done:
                    continue        # a support ship welds with its deck crane (section 95)
                for k in range(2):
                    if math.sin(self.anim_time * 11.0 + k * 2.4 + u.id) < -0.2:
                        continue
                    px = ex + rng.uniform(-5.0, 5.0)
                    py = ey + rng.uniform(-4.0, 4.0)
                    pz = rng.uniform(4.0, 12.0)
                    if glow is not None:
                        g = glow(5, "spark", 8)
                        surf.blit(g, (px + ox - 5, py - pz * K + oy - 5),
                                  special_flags=pygame.BLEND_RGB_ADD)
                    if dt > 0 and fx is not None and rng.random() < dt * 10:
                        fx.sparks(px, py, pz, 3, 50, 0.35)
            elif order == "rebuild_bridge" and getattr(u, "fix_state", "") in ("repairing",
                                                                                "rebuilding"):
                # section 32: welding sparks where the blade meets the deck
                if now - getattr(u, "last_fire", -99.0) > self.WORK_FLASH:
                    continue
                box = getattr(world, "_bridge_box", None)
                bid = getattr(u, "bridge_id", None)
                if box is None or bid is None:
                    continue
                try:
                    x0, y0, x1, y1 = box(bid)
                except (IndexError, TypeError, ValueError):
                    continue
                ex = min(max(u.x + math.cos(u.angle) * u.defn.radius, x0 + 2), x1 - 2)
                ey = min(max(u.y + math.sin(u.angle) * u.defn.radius, y0 + 2), y1 - 2)
                if math.sin(self.anim_time * 11.0 + u.id) < -0.2:
                    continue
                px = ex + rng.uniform(-5.0, 5.0)
                py = ey + rng.uniform(-4.0, 4.0)
                pz = rng.uniform(2.0, 8.0)
                if glow is not None:
                    g = glow(5, "spark", 8)
                    surf.blit(g, (px + ox - 5, py - pz * K + oy - 5),
                              special_flags=pygame.BLEND_RGB_ADD)
                if dt > 0 and fx is not None and rng.random() < dt * 8:
                    fx.sparks(px, py, pz, 3, 50, 0.35)
            elif order == "field_repair" and getattr(u, "fix_state", "") == "repairing":
                if now - getattr(u, "last_fire", -99.0) > self.WORK_FLASH:
                    continue
                v = ents.get(getattr(u, "fix_id", None))
                if v is None:
                    continue
                if math.sin(self.anim_time * 9.0 + u.id) < -0.4:
                    continue
                hx = u.x + math.cos(u.angle) * 4.0
                hy = u.y + math.sin(u.angle) * 4.0
                d = max(1.0, math.hypot(v.x - hx, v.y - hy))
                tx = v.x - (v.x - hx) / d * v.defn.radius * 0.6 + rng.uniform(-2, 2)
                ty = v.y - (v.y - hy) / d * v.defn.radius * 0.6 + rng.uniform(-2, 2)
                a = (hx + ox, hy - 7.0 * K + oy)
                e = (tx + ox, ty - 6.0 * K + oy)
                self._arc(surf, a, e)
                if glow is not None:
                    g = glow(4, "weld", 8)
                    surf.blit(g, (e[0] - 4, e[1] - 4), special_flags=pygame.BLEND_RGB_ADD)
                if dt > 0 and fx is not None and rng.random() < dt * 8 and \
                        hasattr(fx, "repair_sparks"):
                    fx.repair_sparks(tx, ty, 6.0)
            elif order == "sabotage" and getattr(u, "sabotage_t", 0.0) > 0.0:
                b = ents.get(getattr(u, "sabotage_id", None))
                if b is not None:
                    self._draw_charge(surf, u, b, ox, oy)

    def _draw_charge(self, surf, eng, b, ox, oy) -> None:
        """Satchel charge on the building's wall, its light blinking faster
        as the timer runs down."""
        sd = getattr(eng.defn, "sabotage", None)
        total = max(0.1, getattr(sd, "plant_time", 5.0))
        prog = max(0.0, min(1.0, getattr(eng, "sabotage_t", 0.0) / total))
        x, y = self._edge_point(b, eng.x, eng.y)
        sx, sy = x + ox, y - 3.0 * K + oy
        box = pygame.Rect(int(sx) - 3, int(sy) - 3, 7, 5)
        pygame.draw.rect(surf, (20, 18, 16), box.inflate(2, 2))
        pygame.draw.rect(surf, (96, 84, 60), box)
        pygame.draw.line(surf, (60, 50, 36), (box.x, box.centery), (box.right - 1, box.centery))
        rate = 2.0 + 10.0 * prog * prog
        if math.sin(self.anim_time * rate * math.pi) > 0.0:
            fx = self.effects
            if fx is not None and hasattr(fx, "_glow"):
                g = fx._glow(6, "fire", 8)
                surf.blit(g, (sx - 6, sy - 9), special_flags=pygame.BLEND_RGB_ADD)
            pygame.draw.circle(surf, _CHARGE, (int(sx), int(sy) - 3), 2)
        pygame.draw.line(surf, (30, 28, 24), (sx, sy + 2), (eng.x + ox, eng.y - 5 * K + oy), 1)

    def _arc(self, surf, a, e) -> None:
        """Jagged bright welding arc from ``a`` to ``e`` (screen px)."""
        rng = self._rng
        pts = [a]
        for k in (0.3, 0.55, 0.8):
            pts.append((a[0] + (e[0] - a[0]) * k + rng.uniform(-2.0, 2.0),
                        a[1] + (e[1] - a[1]) * k + rng.uniform(-2.0, 2.0)))
        pts.append(e)
        pygame.draw.lines(surf, (90, 150, 255), False, pts, 3)
        pygame.draw.lines(surf, (230, 245, 255), False, pts, 1)

    # ------------------------------------------------------------------
    # burning fields (world.fires) and burning oil rigs
    # ------------------------------------------------------------------
    #: about one flame tongue per this many px² of a field (capped)
    TONGUE_AREA = 300.0
    MAX_TONGUES = 30
    #: tongue height (px) per kind of field, at full strength
    TONGUE_H = {"patch": 11, "barrel": 18, "rig": 18}
    #: s a new field takes to flare up to its full size
    FIRE_GROW = 0.35
    #: flame tongue height (px) on a burning rig's fire points
    RIG_TONGUE_H = 22

    def _fire_seen(self, f, pid: int) -> bool:
        """Is any part of field ``f`` currently visible to ``pid``?"""
        fn = getattr(self.world, "tile_visible", None)
        if fn is None:
            return True
        x, y, r = f["x"], f["y"], f["radius"] * 0.7
        try:
            for px, py in ((x, y), (x - r, y), (x + r, y), (x, y - r), (x, y + r)):
                if fn(pid, int(px // TILE), int(py // TILE)):
                    return True
        except (AttributeError, IndexError, KeyError, TypeError):
            return True
        return False

    #: puffs of a smoke cloud, and their sprites by (radius, alpha step)
    SMOKE_PUFFS = 26
    _smoke_imgs: Dict[tuple, object] = {}

    @classmethod
    def _smoke_puff(cls, r: int, level: int):
        """A soft grey-white puff of radius ``r``; ``level`` 0..8 is its opacity."""
        img = cls._smoke_imgs.get((r, level))
        if img is None:
            img = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)
            for i in range(r, 0, -2):
                k = 1.0 - i / r
                shade = int(178 + 44 * k)
                pygame.draw.circle(img, (shade, shade, shade - 4,
                                         int(82 * level / 8 * min(1.0, k * 1.9))), (r, r), i)
            cls._smoke_imgs[(r, level)] = img
        return img

    def _draw_smokes(self, surf, pid, ox, oy, vr) -> None:
        """Every visible smoke cloud: slowly drifting puffs that well up from the
        tank, then thin out (``world.smokes``)."""
        now = float(self.world.time)
        for s in self.world.smokes:
            r = s["radius"]
            sx, sy = s["x"] + ox, s["y"] + oy - self._lift(s["x"], s["y"])
            if not (-r - 40 < sx - vr.x < vr.w + r + 40 and -r - 40 < sy - vr.y < vr.h + r + 40):
                continue
            if not self._fire_seen(s, pid):
                continue
            grow = min(1.0, (now - s["start"]) / 0.9)
            grow = 1.0 - (1.0 - grow) ** 2
            fade = min(1.0, max(0.0, (s["until"] - now) / 2.5))
            level = int(round(8 * fade * (0.4 + 0.6 * grow)))
            if level <= 0:
                continue
            rng = random.Random(int(s["id"]) * 131 + int(s["start"] * 10))
            for i in range(self.SMOKE_PUFFS):
                a = i * 2.399963 + rng.uniform(-0.3, 0.3)
                d = r * 0.86 * math.sqrt((i + 0.5) / self.SMOKE_PUFFS) * grow
                ph = rng.uniform(0.0, 6.28)
                size = int(r * rng.uniform(0.26, 0.40) * (0.55 + 0.45 * grow)) // 2 * 2
                px = sx + math.cos(a) * d + math.sin(now * 0.8 + ph) * 4.0
                py = sy + math.sin(a) * d + math.cos(now * 0.6 + ph) * 3.0 - 4.0
                img = self._smoke_puff(max(4, size), level)
                surf.blit(img, (px - img.get_width() // 2, py - img.get_height() // 2))

    def _fire_strength(self, f) -> float:
        fn = getattr(self.world, "fire_strength", None)
        if fn is not None:
            try:
                return float(fn(f))
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                pass
        dur = float(f.get("duration", 0.0) or 0.0)
        now = float(getattr(self.world, "time", 0.0))
        return max(0.0, min(1.0, (f.get("until", now) - now) / dur)) if dur > 0 else 0.0

    @staticmethod
    def _fire_hot(f) -> bool:
        """Napalm field (its intensity is above the kind's base)?"""
        base = _FIRE_BASE.get(f.get("kind", "patch"), 1.0)
        return float(f.get("intensity", base)) > base * 1.2

    def _draw_fire_beds(self, surf, pid, cam_x, cam_y, ox, oy, vr) -> None:
        """Charred, glowing ground under every visible burning field (and
        remember those fields for the flame pass)."""
        self._fires_vis = []
        fires = getattr(self.world, "fires", None)
        fx = self.effects
        if not fires or fx is None or not hasattr(fx, "fire_bed"):
            return
        x0, y0 = cam_x - 40, cam_y - 40
        x1, y1 = cam_x + vr.w + 40, cam_y + vr.h + 60
        now = float(getattr(self.world, "time", 0.0))
        add = pygame.BLEND_RGB_ADD
        for f in fires:
            x, y, r = f["x"], f["y"], f["radius"]
            if x + r < x0 or x - r > x1 or y + r < y0 or y - r > y1:
                continue
            if not self._fire_seen(f, pid):
                continue
            st = self._fire_strength(f)
            if st <= 0.0:
                continue
            grow = min(1.0, max(0.0, now - f.get("start", now)) / self.FIRE_GROW)
            hot = self._fire_hot(f)
            self._fires_vis.append((f, st, grow, hot))
            sx, sy = x + ox, y + oy - self._lift(x, y)
            rc = r * (0.55 + 0.45 * grow)
            char = fx.char_bed(int(rc))
            cw = char.get_width() // 2
            surf.blit(char, (sx - cw, sy - cw))
            flick = 0.75 + 0.25 * math.sin(self.anim_time * 11.0 + f.get("id", 0) * 1.7)
            level = int(round(4 * min(1.0, st * 1.6) * flick * grow))
            if level > 0:
                bed = fx.fire_bed(int(r * (0.7 + 0.3 * st)), hot, level)
                bw = bed.get_width() // 2
                surf.blit(bed, (sx - bw, sy - bw), special_flags=add)

    def _tongue_spots(self, f, n: int) -> list:
        """Deterministic flame spots of a field: (dx, dy, size factor, phase,
        rank); a fading field keeps the spots of the lowest ranks."""
        key = (f.get("id", 0), n, int(f["radius"]))
        spots = self._fire_layout.get(key)
        if spots is None:
            if len(self._fire_layout) > 400:
                self._fire_layout.clear()
            rng = random.Random(f.get("id", 0) * 7919 + n)
            r = f["radius"] * 0.82
            ranks = list(range(n))
            rng.shuffle(ranks)
            spots = []
            for i in range(n):
                a = rng.uniform(0.0, 2 * math.pi)
                d = r * ((i + rng.random()) / n) ** 0.65         # denser in the middle
                k = 1.45 - 0.9 * d / max(1.0, r)                 # tall core, low edge
                spots.append((math.cos(a) * d, math.sin(a) * d, k * rng.uniform(0.75, 1.25),
                              rng.uniform(0.0, 6.0), ranks[i]))
            spots.sort(key=lambda sp_: sp_[1])                   # back to front
            self._fire_layout[key] = spots
        return spots

    def _draw_fire_flames(self, surf, buildings, ox, oy, dt) -> None:
        """Flame tongues of the visible fields (after the ground units, which
        stand in them) and the flames of burning oil rigs; smoke rises (from
        the ground: high points keep the full plateau lift)."""
        prev = self._fx_source(False)
        try:
            self._draw_fire_flames_fx(surf, buildings, ox, oy, dt)
        finally:
            self._fx_source(prev)

    def _draw_fire_flames_fx(self, surf, buildings, ox, oy, dt) -> None:
        fx = self.effects
        if fx is None or not hasattr(fx, "flame_tongue"):
            return
        rng = self._rng
        anim = self.anim_time * 9.0
        blit = surf.blit
        for f, st, grow, hot in self._fires_vis:
            r = f["radius"]
            n = max(2, min(self.MAX_TONGUES, int(math.pi * r * r / self.TONGUE_AREA)))
            shown = max(1, int(math.ceil(n * min(1.0, st * 2.5))))
            hk = self.TONGUE_H.get(f.get("kind", "patch"), 12) * (1.25 if hot else 1.0)
            size = (0.35 + 0.65 * min(1.0, st * 1.8)) * (0.3 + 0.7 * grow)
            sx0, sy0 = f["x"] + ox, f["y"] + oy
            for dx, dy, k, ph, rank in self._tongue_spots(f, n):
                if rank >= shown:
                    continue
                h = int(hk * k * size) // 2 * 2
                if h < 4:
                    continue
                img = fx.flame_tongue(h, int(anim + ph * 6.0), hot)
                lift = self._lift(f["x"] + dx, f["y"] + dy) if self._lmap is not None else 0
                blit(img, (sx0 + dx - img.get_width() // 2, sy0 + dy - h + 2 - lift))
            if dt > 0:
                key = ("f", f.get("id", 0))
                acc = self._fire_acc.get(key, 0.0) + dt * (0.5 + r / 40.0) * st
                while acc >= 1.0:
                    acc -= 1.0
                    a = rng.uniform(0, 2 * math.pi)
                    d = rng.uniform(0, r * 0.6)
                    fx.emit_smoke(f["x"] + math.cos(a) * d, f["y"] + math.sin(a) * d,
                                  hk * 0.7, 2.5 + r / 24.0, True, 2.2)
                    if rng.random() < 0.3:
                        fx.sparks(f["x"] + math.cos(a) * d, f["y"] + math.sin(a) * d,
                                  hk * 0.5, 2, 30, 0.6)
                self._fire_acc[key] = acc
        sp = self.sprites
        for b in buildings:
            if not getattr(b, "burning", False) or not hasattr(sp, "building_fire_points"):
                continue
            pts = sp.building_fire_points(b.faction, b.role)
            if not pts:
                pts = [(b.w * TILE / 2.0, b.h * TILE / 2.0, 8.0)]
            x0, y0 = b.tx * TILE, b.ty * TILE
            glow = fx._glow(14, "fire", 7) if hasattr(fx, "_glow") else None
            boy = oy - self._blift(b)
            for i, (px, py, pz) in enumerate(pts):
                gx, gy = x0 + px + ox, y0 + py - pz * K + boy
                if glow is not None:
                    blit(glow, (gx - 14, gy - 18), special_flags=pygame.BLEND_RGB_ADD)
                for j, (ddx, scale) in enumerate(((-3, 0.8), (3, 0.9), (0, 1.0))):
                    h = int(self.RIG_TONGUE_H * scale * (0.85 + 0.15 * math.sin(
                        self.anim_time * 7.0 + i * 1.3 + j))) // 2 * 2
                    img = fx.flame_tongue(h, int(anim + i * 2 + j * 3))
                    blit(img, (gx + ddx - img.get_width() // 2, gy - h + 3))
            if dt > 0:
                key = ("r", b.id)
                acc = self._fire_acc.get(key, 0.0) + dt * 7.0
                top = max(p[2] for p in pts)
                while acc >= 1.0:          # the black smoke column + licking flames
                    acc -= 1.0
                    px, py, pz = pts[rng.randrange(len(pts))]
                    if hasattr(fx, "smoke_column"):
                        fx.smoke_column(x0 + px + rng.uniform(-4, 4), y0 + py, top + 8.0)
                    fx.emit_flame(x0 + px, y0 + py, pz + 4.0, 3.6)
                self._fire_acc[key] = acc
        if len(self._fire_acc) > 512:
            self._fire_acc.clear()

    # ------------------------------------------------------------------
    # ambient effects (purely visual)
    # ------------------------------------------------------------------
    def _ambient(self, buildings, ground, air, dt) -> None:
        """Ambient emitters of buildings, ground units, aircraft and
        landmarks (buildings / ground units: high points such as chimney
        smoke keep the full plateau lift; aircraft fade by height)."""
        prev = self._fx_source(False)
        try:
            self._ambient_fx(buildings, ground, air, dt)
        finally:
            self._fx_source(prev)

    def _ambient_fx(self, buildings, ground, air, dt) -> None:
        fx = self.effects
        rng = self._rng
        sp = self.sprites
        for b in buildings:
            complete = getattr(b, "complete", True)
            ratio = b.hp / b.max_hp if b.max_hp else 1.0
            acc = self._amb_acc.get(b.id, rng.random()) + dt
            if acc < 0.25:
                self._amb_acc[b.id] = acc
                continue
            self._amb_acc[b.id] = 0.0
            x0, y0 = b.tx * TILE, b.ty * TILE
            if complete and getattr(b, "enabled", True) and hasattr(sp, "building_emitters"):
                for em in sp.building_emitters(b.faction, b.role):
                    ex, ey, ez = em[0], em[1], em[2]
                    kind = em[3] if len(em) > 3 else "smoke"
                    if kind == "flame":
                        fx.emit_flame(x0 + ex, y0 + ey, ez, 2.2)
                        fx.emit_flame(x0 + ex, y0 + ey, ez, 1.8)
                    elif kind == "spark":
                        # tesla coil: crackling sparks while the lab has power
                        if getattr(b, "powered", True) and rng.random() < 0.6 and \
                                hasattr(fx, "zap"):
                            fx.zap(x0 + ex, y0 + ey, ez)
                    elif getattr(b, "powered", True) or kind != "steam":
                        fx.emit_smoke(x0 + ex, y0 + ey, ez, 3.0 if kind == "steam" else 3.5,
                                      dark=kind == "smoke", life=2.6)
            if ratio < 0.5 and complete:
                n = 1 if ratio > 0.25 else 2
                for _ in range(n):
                    px = x0 + rng.uniform(0.2, 0.8) * b.w * TILE
                    py = y0 + rng.uniform(0.3, 0.8) * b.h * TILE
                    pz = rng.uniform(6, 18)
                    fx.emit_smoke(px, py, pz, 4.0, True, 2.4)
                    if ratio < 0.3 or rng.random() < 0.4:
                        fx.emit_flame(px, py, pz - 3, 2.6)
            elif not complete and rng.random() < 0.35:
                fx.emit_dust(x0 + rng.uniform(0.1, 0.9) * b.w * TILE, y0 + b.h * TILE - 4, 3.0)
        now = float(getattr(self.world, "time", 0.0))
        for u in ground:
            cat = u.defn.category
            if now - float(getattr(u, "fire_t", -99.0)) < 0.4 and rng.random() < dt * (
                    10.0 if cat == "infantry" else 6.0):
                # standing in a burning field: flames lick at it
                r = u.defn.radius * 0.6
                fx.emit_flame(u.x + rng.uniform(-r, r), u.y + rng.uniform(-r, r) * 0.6,
                              rng.uniform(2.0, 7.0), 2.0 if cat == "infantry" else 2.6)
            if cat == "infantry":
                ds = getattr(u, "dig_state", "")
                if ds in ("digging", "undigging") and rng.random() < dt * 22.0:
                    # sand thrown out on all sides (section 94)
                    t = rng.uniform(0.0, 2 * math.pi)
                    fx.emit_dust(u.x + math.cos(t) * 8.0, u.y + math.sin(t) * 6.0, 2.2)
                elif ds == "dug" and getattr(u, "moving", False) and rng.random() < dt * 3.0:
                    fx.emit_dust(u.x - math.cos(u.angle) * 12.0, u.y - math.sin(u.angle) * 12.0,
                                 1.6)
                continue
            if getattr(u, "moving", False):
                acc = self._dust_acc.get(u.id, 0.0) + dt
                if acc > 0.14:
                    acc = 0.0
                    back = u.defn.radius * 0.8
                    fx.emit_dust(u.x - math.cos(u.angle) * back, u.y - math.sin(u.angle) * back,
                                 2.0 + u.defn.radius * 0.12)
                self._dust_acc[u.id] = acc
            if u.hp < u.max_hp * 0.4 and rng.random() < dt * 4.0:
                fx.emit_smoke(u.x, u.y, 8.0, 2.6, True, 1.8)
                if u.hp < u.max_hp * 0.2:
                    fx.emit_flame(u.x, u.y, 6.0, 1.8)
        for u in air:
            z = getattr(u, "z", 0.0)
            if u.hp < u.max_hp * 0.4 and rng.random() < dt * 5.0:
                prev = self._fx_source(None)        # (an aircraft: fades by height)
                fx.emit_smoke(u.x, u.y, z + 6, 2.4, True, 1.4)
                self._fx_source(prev)
            if z < data.HELI_ALTITUDE * 0.7 and rng.random() < dt * 10.0:
                # rotor wash kicks up dust while hooking / landing on a pad
                a = rng.uniform(0, 2 * math.pi)
                r = u.defn.radius * rng.uniform(0.6, 1.2)
                fx.emit_dust(u.x + math.cos(a) * r, u.y + math.sin(a) * r, 3.0)
        self._landmark_ambient(ground, dt)
        if len(self._dust_acc) > 512:
            self._dust_acc.clear()
        if len(self._amb_acc) > 512:
            self._amb_acc.clear()

    # ------------------------------------------------------------------
    # overlays
    # ------------------------------------------------------------------
    @staticmethod
    def _brackets(surf, rect: pygame.Rect, color, length: int = 5, width: int = 1) -> None:
        x0, y0, x1, y1 = rect.left, rect.top, rect.right - 1, rect.bottom - 1
        ln = max(3, min(length, rect.w // 3, rect.h // 3))
        for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1),
                                 (x1, y1, -1, -1)):
            pygame.draw.line(surf, color, (cx, cy), (cx + dx * ln, cy), width)
            pygame.draw.line(surf, color, (cx, cy), (cx, cy + dy * ln), width)

    def _group_label(self, surf, ent_id: int, rect: pygame.Rect) -> None:
        """The control group number(s) of a selected entity: a small white number
        just inside the bottom right corner of its selection brackets."""
        label = self.group_labels.get(ent_id)
        if not label or not pygame.font.get_init():
            return
        if self._group_font is None:
            self._group_font = pygame.font.Font(None, 15)
        img = self._group_font.render(label, True, (255, 255, 255))
        shade = self._group_font.render(label, True, (10, 10, 8))
        x = rect.right - img.get_width() - 2
        y = rect.bottom - img.get_height() - 1
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            surf.blit(shade, (x + dx, y + dy))
        surf.blit(img, (x, y))

    @staticmethod
    def _bar(surf, x: int, y: int, w: int, h: int, ratio: float, color=None) -> None:
        ratio = max(0.0, min(1.0, ratio))
        pygame.draw.rect(surf, (12, 12, 10), (x - 1, y - 1, w + 2, h + 2))
        pygame.draw.rect(surf, (52, 48, 42), (x, y, w, h))
        fw = int(round(w * ratio))
        if fw > 0:
            col = color or _hp_color(ratio)
            pygame.draw.rect(surf, col, (x, y, fw, h))
            if h >= 3:
                hi = (min(255, col[0] + 50), min(255, col[1] + 50), min(255, col[2] + 50))
                pygame.draw.line(surf, hi, (x, y), (x + fw - 1, y))

    @staticmethod
    def _pips(surf, x: int, y: int, n: int, filled: int, color) -> None:
        for i in range(n):
            r = pygame.Rect(x + i * 4, y, 3, 3)
            pygame.draw.rect(surf, (12, 12, 10), r.inflate(2, 2))
            pygame.draw.rect(surf, color if i < filled else (60, 56, 48), r)

    def _unit_overlay(self, surf, u, rect: pygame.Rect, pid, selection, hover_id) -> None:
        sel = u.id in selection
        hov = u.id == hover_id
        ratio = u.hp / u.max_hp if u.max_hp else 1.0
        damaged = ratio < 0.999
        own = u.owner == pid
        passengers = len(getattr(u, "passengers", ()) or ())
        if passengers and own:
            # troops on board: a small count badge on the transport
            self._passenger_badge(surf, rect.right - 2, rect.centery - 4, passengers)
        if not (sel or hov or damaged):
            return
        r = rect.inflate(-2, -2)
        if sel:
            self._brackets(surf, r, _OWN_SEL if own else _ENEMY_SEL, 5)
            if own:
                self._group_label(surf, u.id, r)
        elif hov:
            self._brackets(surf, r, _HOVER, 4)
        bw = max(14, min(30, r.w))
        bx = r.centerx - bw // 2
        by = r.top - 5
        self._bar(surf, bx, by, bw, 2 if not sel else 3, ratio)
        cap = getattr(u.defn, "cargo_capacity", 0)
        if cap and own and (sel or hov):
            filled = int(round(5 * getattr(u, "cargo", 0.0) / cap))
            self._pips(surf, r.centerx - 10, r.bottom + 2, 5, filled, _OIL)
        if own and (sel or hov):
            self._ability_marks(surf, u, r)
        vet = getattr(u, "veterancy", 0) or 0
        if vet and (sel or hov):
            for i in range(min(3, vet)):
                cx = bx + bw + 3
                cy = by + 1 + i * 3
                pygame.draw.lines(surf, (250, 220, 90), False,
                                  [(cx, cy), (cx + 2, cy + 2), (cx + 4, cy)], 1)

    def _ability_marks(self, surf, u, r: pygame.Rect) -> None:
        """Bomb pips / bomb reload bar (heavy helicopter in bomber mode) and
        salvo reload bar (rocket truck) below a selected or hovered own unit;
        a transport shows a cargo mark left of its health bar instead (the
        space below belongs to the hanging vehicle)."""
        load = getattr(u.defn, "bomb_load", None)
        if getattr(u, "heli_mode", "") == "transport":
            bw = max(14, min(30, r.w))
            self._cargo_mark(surf, r.centerx - bw // 2 - 8, r.top - 9,
                             bool(getattr(u, "has_cargo", getattr(u, "carried", None)
                                          is not None)))
        elif load is not None:
            n = load.count
            bombs = int(getattr(u, "bombs", n))
            x = r.centerx - n * 2
            if bombs <= 0 and getattr(u, "reload", 0.0) > 0.0:
                self._bar(surf, x, r.bottom + 2, n * 4 - 1, 2, u.reload, _BOMB)
            else:
                self._pips(surf, x, r.bottom + 2, n, bombs, _BOMB)
        if any(getattr(data.WEAPONS.get(w), "min_range", 0.0) > 0 for w in u.defn.weapons):
            # lobbing weapon (catapult): reload bar while the arm is re-cocked
            cds = getattr(u, "cooldowns", None)
            w = data.WEAPONS.get(u.defn.weapons[0]) if u.defn.weapons else None
            if cds and w is not None and cds[0] > 0.0:
                self._bar(surf, r.centerx - 10, r.bottom + 2, 20, 2,
                          1.0 - cds[0] / max(0.1, w.cooldown), _THROW)
        salvo = getattr(u.defn, "salvo", None)
        if salvo is not None:
            cd = float(getattr(u, "salvo_cooldown", 0.0))
            if cd > 0.0:
                self._bar(surf, r.centerx - 10, r.bottom + 2, 20, 2,
                          1.0 - cd / max(0.1, salvo.reload), _SALVO)
        # the magazine of the current weapon mode (a Hawk in tank destroyer mode: its rockets)
        amax = int(getattr(u, "ammo_max", getattr(u.defn, "ammo", 0)) or 0)
        if amax > 0:
            ammo = int(getattr(u, "ammo", amax))
            y = r.bottom + 2
            if getattr(u, "rearm_state", "") == "reloading" and ammo < amax:
                self._bar(surf, r.centerx - 10, y, 20, 2, getattr(u, "reload", 0.0), _AMMO)
            elif ammo <= 0:
                # out of ammo: a blinking red empty magazine
                if int(self.anim_time * 3.0) % 2 == 0:
                    self._bar(surf, r.centerx - 10, y, 20, 2, 1.0, (230, 60, 40))
            else:
                self._bar(surf, r.centerx - 10, y, 20, 2, ammo / amax, _AMMO)
        gd = getattr(u.defn, "gunship", None)
        if gd is None and getattr(u, "flares_max", 0):      # a helicopter's flares (section 102)
            for i in range(u.flares_max):
                pygame.draw.circle(surf, (255, 236, 160) if i < u.gs_flares else (70, 62, 52),
                                   (r.centerx - 4 * (u.flares_max - 1) + i * 8, r.bottom + 8), 2)
        if gd is not None:      # section 71: the fuel bar and a pip per flare charge
            fr = max(0.0, min(1.0, u.gs_fuel / gd.fuel))
            self._bar(surf, r.centerx - 10, r.bottom + 5, 20, 2, fr,
                      (96, 176, 230) if fr > 0.25 else (230, 60, 40))
            for i in range(getattr(u, "bombs_max", 0) if u.defn.bomber is not None else 0):
                pygame.draw.circle(surf, (255, 130, 50) if i < u.bombs else (70, 62, 52),
                                   (r.centerx - 14 + i * 4, r.bottom + 10), 1)
            # (a Fire Bomber's below its row of barrels)
            fy = r.bottom + (15 if u.defn.bomber is not None else 10)
            for i in range(u.flares_max):
                pygame.draw.circle(surf, (255, 236, 160) if i < u.gs_flares else (70, 62, 52),
                                   (r.centerx - 4 * (u.flares_max - 1) + i * 8, fy), 2)
        fs = getattr(u, "fortify_state", "")
        if fs in ("deploying", "undeploying"):
            fd = getattr(u.defn, "fortify", None)
            total = max(0.01, getattr(fd, "deploy_time", 3.0))
            prog = 1.0 - max(0.0, min(1.0, getattr(u, "fortify_t", 0.0) / total))
            self._bar(surf, r.centerx - 10, r.bottom + 2, 20, 2, prog, _FORTIFY)
        elif fs == "fortified":
            self._fort_mark(surf, r.left - 2, r.top - 8)
        sd = getattr(u.defn, "sabotage", None)
        if sd is not None and getattr(u, "sabotage_t", 0.0) > 0.0:
            self._bar(surf, r.centerx - 10, r.bottom + 2, 20, 2,
                      u.sabotage_t / max(0.1, sd.plant_time), _CHARGE)

    def _passenger_badge(self, surf, cx: int, cy: int, n: int) -> None:
        """A round amber badge with the number of passengers on board."""
        pygame.draw.circle(surf, (16, 14, 12), (cx, cy), 8)
        pygame.draw.circle(surf, _CARGO, (cx, cy), 7)
        pygame.draw.circle(surf, (90, 64, 24), (cx, cy), 7, 1)
        if pygame.font.get_init():
            if self._font is None:
                self._font = pygame.font.Font(None, 18)
            img = self._font.render(str(n), True, (24, 18, 10))
            surf.blit(img, img.get_rect(center=(cx, cy + 1)))
        else:
            self._digit(surf, cx - 3, cy - 5, n)

    @staticmethod
    def _fort_mark(surf, x: int, y: int) -> None:
        """Small spade / anchor glyph: the unit is fortified."""
        pygame.draw.rect(surf, (16, 16, 14), (x - 1, y - 1, 9, 8))
        pygame.draw.line(surf, _FORTIFY, (x + 3, y), (x + 3, y + 4), 1)
        pygame.draw.polygon(surf, _FORTIFY, [(x, y + 3), (x + 6, y + 3), (x + 3, y + 6)])

    @staticmethod
    def _cargo_mark(surf, cx: int, y: int, loaded: bool) -> None:
        """Small hook + crate below a transport helicopter: filled when a
        vehicle hangs on the hook, an empty outline otherwise."""
        pygame.draw.line(surf, (20, 18, 16), (cx, y - 1), (cx, y + 2), 3)
        pygame.draw.line(surf, _CARGO, (cx, y - 1), (cx, y + 2), 1)
        box = pygame.Rect(cx - 5, y + 3, 11, 6)
        pygame.draw.rect(surf, (20, 18, 16), box.inflate(2, 2))
        if loaded:
            pygame.draw.rect(surf, _CARGO, box)
            pygame.draw.line(surf, (90, 70, 30), (box.x + 1, box.centery), (box.right - 2, box.centery))
        else:
            pygame.draw.rect(surf, (120, 116, 104), box, 1)

    def _building_overlay(self, surf, b, rect: pygame.Rect, ox, oy, pid, selection,
                          hover_id) -> None:
        sel = b.id in selection
        hov = b.id == hover_id
        ratio = b.hp / b.max_hp if b.max_hp else 1.0
        own = b.owner == pid
        fx0 = b.tx * TILE + ox
        fy0 = b.ty * TILE + oy
        fw, fh = b.w * TILE, b.h * TILE
        complete = getattr(b, "complete", True)
        if sel or hov:
            br = pygame.Rect(fx0 + 1, rect.top + 2, fw - 2, fy0 + fh - rect.top - 3)
            col = (_OWN_SEL if own else _ENEMY_SEL) if sel else _HOVER
            self._brackets(surf, br, col, 9 if sel else 6, 2 if sel else 1)
            if sel and own:
                self._group_label(surf, b.id, br)
        plan = getattr(b, "plan", False)
        if (sel or hov or ratio < 0.999) and not plan:
            bw = max(24, int(fw * 0.7))
            self._bar(surf, int(fx0 + (fw - bw) / 2), max(rect.top - 6, fy0 - 80), bw, 3, ratio)
        if not complete and not plan:
            prog = max(0.0, min(1.0, getattr(b, "build_progress", 0.0)))
            bw = int(fw * 0.8)
            self._bar(surf, int(fx0 + (fw - bw) / 2), int(fy0 + fh - 7), bw, 3, prog,
                      (240, 196, 60))
        if own and complete and (sel or hov) and getattr(b.defn, "storage", 0):
            filled = int(round(5 * getattr(b, "stored_oil", 0.0) / b.defn.storage))
            self._pips(surf, int(fx0 + fw / 2 - 10), int(fy0 + fh + 2), 5, filled, _OIL)
        if own and self._switched_off(b):
            self._power_off_icon(surf, int(fx0 + fw / 2), int(fy0 + fh / 2 - 10))
        elif (own and complete and not getattr(b, "powered", True)
                and getattr(b.defn, "power", 0) < 0 and int(self.anim_time * 2.5) % 2 == 0):
            self._power_icon(surf, int(fx0 + fw / 2), int(fy0 + fh / 2 - 10))
        if b.id in self._repairing and int(self.anim_time * 2.0) % 2 == 0:
            self._wrench_icon(surf, int(fx0 + fw / 2), max(rect.top + 8, int(fy0 - 2)))
        if own and complete and getattr(b.defn, "rearms_aircraft", False):
            self._pad_lamp(surf, b, ox, oy)
        if own and complete and (sel or hov) and getattr(b, "missile_state", "") == "loading":
            bw = max(24, int(fw * 0.7))
            self._bar(surf, int(fx0 + (fw - bw) / 2), int(fy0 + fh + 2), bw, 2,
                      float(getattr(b, "missile_progress", 0.0)), _MISSILE)
        if own and complete and sel:
            q = getattr(b, "queue", None)
            if q:
                bw = max(24, int(fw * 0.7))
                self._bar(surf, int(fx0 + (fw - bw) / 2), max(rect.top - 1, fy0 - 75), bw, 2,
                          float(q[0].get("progress", 0.0)), (90, 170, 255))

    @staticmethod
    def _power_off_icon(surf, cx: int, cy: int) -> None:
        """Switched off: a grey power symbol in a dark disc with a red slash."""
        pygame.draw.circle(surf, (14, 14, 12), (cx, cy), 9)
        pygame.draw.circle(surf, (64, 60, 54), (cx, cy), 8)
        pygame.draw.arc(surf, (210, 206, 196), (cx - 5, cy - 5, 11, 11), 2.1, 7.3, 2)
        pygame.draw.line(surf, (210, 206, 196), (cx, cy - 6), (cx, cy), 2)
        pygame.draw.line(surf, (230, 60, 40), (cx - 6, cy + 6), (cx + 6, cy - 6), 2)

    @staticmethod
    def _wrench_icon(surf, cx: int, cy: int) -> None:
        """Building under repair (classic RTS wrench)."""
        pygame.draw.circle(surf, (14, 14, 12), (cx, cy), 8)
        pygame.draw.circle(surf, (40, 72, 40), (cx, cy), 7)
        pygame.draw.line(surf, (230, 230, 220), (cx - 4, cy + 4), (cx + 2, cy - 2), 3)
        pygame.draw.circle(surf, (230, 230, 220), (cx + 3, cy - 3), 3)
        pygame.draw.circle(surf, (40, 72, 40), (cx + 4, cy - 4), 1)

    def _pad_lamp(self, surf, b, ox, oy) -> None:
        """Heliport landing light: green = slot free, amber = a helicopter
        holds it; the number of helicopters waiting next to it."""
        cx = (b.tx + b.w / 2.0) * TILE + ox
        cy = (b.ty + b.h / 2.0) * TILE + oy
        if hasattr(b, "pad_point"):
            try:
                px, py = b.pad_point()
                cx, cy = px + ox, py + oy
            except (AttributeError, TypeError):
                pass
        held = getattr(b, "docked_id", None) is not None
        q = [i for i in getattr(b, "pad_queue", ()) or ()
             if i in getattr(self.world, "entities", {})]
        lx, ly = int(cx - b.w * TILE * 0.36), int(cy - b.h * TILE * 0.36)
        if not getattr(b, "enabled", True):
            col = (90, 86, 80)
        elif held:
            col = (255, 170, 40) if int(self.anim_time * 3.0) % 2 == 0 else (150, 96, 30)
        else:
            col = (90, 240, 110)
        pygame.draw.circle(surf, (16, 16, 14), (lx, ly), 4)
        pygame.draw.circle(surf, col, (lx, ly), 3)
        if q:
            for i in range(min(len(q), 4)):
                pygame.draw.rect(surf, (16, 16, 14), (lx + 6 + i * 4, ly - 2, 3, 5))
                pygame.draw.rect(surf, (255, 170, 40), (lx + 6 + i * 4, ly - 1, 2, 3))

    def _draw_pad_queue(self, surf, b, ox, oy) -> None:
        """Selected heliport: dashed lines to the helicopters queued for it."""
        q = getattr(b, "pad_queue", None)
        if not q:
            return
        ents = getattr(self.world, "entities", {})
        px, py = (b.tx + b.w / 2.0) * TILE, (b.ty + b.h / 2.0) * TILE
        if hasattr(b, "pad_point"):
            try:
                px, py = b.pad_point()
            except (AttributeError, TypeError):
                pass
        for n, hid in enumerate(q):
            h = ents.get(hid)
            if h is None:
                continue
            hx, hy = h.x + ox, h.y - getattr(h, "z", 0.0) * K + oy - self._ulift(h)
            self._dashed(surf, (px + ox, py + oy - self._blift(b)), (hx, hy), (255, 190, 80))
            self._digit(surf, int(hx) + 9, int(hy) - 12, n + 1)

    def _dashed(self, surf, a, b, col, dash: float = 5.0) -> None:
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if d < 2:
            return
        ux, uy = (b[0] - a[0]) / d, (b[1] - a[1]) / d
        t = (self.anim_time * 18.0) % (dash * 2)
        while t < d:
            t1 = min(d, t + dash)
            pygame.draw.line(surf, col, (a[0] + ux * t, a[1] + uy * t),
                             (a[0] + ux * t1, a[1] + uy * t1), 1)
            t += dash * 2

    _DIGITS = {0: "111101101101111", 1: "010110010010111", 2: "111001111100111",
               3: "111001111001111", 4: "101101111001001", 5: "111100111001111",
               6: "111100111101111", 7: "111001010010010", 8: "111101111101111",
               9: "111101111001111"}

    def _digit(self, surf, x: int, y: int, n: int) -> None:
        """A tiny 3x5 pixel digit with a dark backing (no font needed)."""
        bits = self._DIGITS.get(n % 10, self._DIGITS[0])
        pygame.draw.rect(surf, (16, 16, 14), (x - 1, y - 1, 8, 12))
        for i, ch in enumerate(bits):
            if ch == "1":
                pygame.draw.rect(surf, (255, 200, 90), (x + (i % 3) * 2, y + (i // 3) * 2, 2, 2))

    @staticmethod
    def _power_icon(surf, cx: int, cy: int) -> None:
        pts = [(cx + 1, cy - 7), (cx - 4, cy + 1), (cx, cy + 1), (cx - 2, cy + 7),
               (cx + 4, cy - 1), (cx, cy - 1)]
        pygame.draw.polygon(surf, (255, 220, 40), pts)
        pygame.draw.polygon(surf, (90, 30, 10), pts, 1)

    def _draw_rally(self, surf, b, ox, oy) -> None:
        rally = getattr(b, "rally", None)
        if not rally or not getattr(b.defn, "produces", ()):
            return
        sx = (b.tx + b.w / 2.0) * TILE + ox
        sy = (b.ty + b.h / 2.0) * TILE + oy - self._blift(b)
        rx, ry = rally[0] + ox, rally[1] + oy - self._lift(rally[0], rally[1])
        d = math.hypot(rx - sx, ry - sy)
        if d < 2:
            return
        ux, uy = (rx - sx) / d, (ry - sy) / d
        dash = 6.0
        off = (self.anim_time * 20.0) % (dash * 2)
        t = off
        while t < d:
            t1 = min(d, t + dash)
            pygame.draw.line(surf, (230, 230, 210), (sx + ux * t, sy + uy * t),
                             (sx + ux * t1, sy + uy * t1), 1)
            t += dash * 2
        col = self.owner_color(b.owner, b.faction)       # the owner's flag (section 26)
        pygame.draw.ellipse(surf, (20, 20, 20), (rx - 4, ry - 2, 8, 4))
        pygame.draw.line(surf, (220, 220, 210), (rx, ry), (rx, ry - 14), 1)
        wave = math.sin(self.anim_time * 6.0) * 1.5
        pygame.draw.polygon(surf, col, [(rx + 1, ry - 14), (rx + 9, ry - 11 + wave),
                                        (rx + 1, ry - 8)])

    # ------------------------------------------------------------------
    # feature update 3: reveals, marks, scanner rings, deep oil fields
    # ------------------------------------------------------------------
    def _query(self, name: str, *args):
        fn = getattr(self.world, name, None)
        if fn is None:
            return []
        try:
            return fn(*args) or []
        except (AttributeError, IndexError, KeyError, TypeError):
            return []

    def _ring(self, surf, c, r: float, col, width: int = 1, dashes: int = 0,
              phase: float = 0.0) -> None:
        r = int(r)
        if r < 2:
            return
        rect = pygame.Rect(int(c[0]) - r, int(c[1]) - r, 2 * r, 2 * r)
        if not dashes:
            pygame.draw.circle(surf, col, (int(c[0]), int(c[1])), r, width)
            return
        step = 2 * math.pi / dashes
        for i in range(dashes):
            a = phase + i * step
            pygame.draw.arc(surf, col, rect, a, a + step * 0.55, width)

    def _draw_reveals(self, surf, pid, ox, oy, vr) -> None:
        """The viewer's com-station recon reveals: an expanding scan wave when
        it starts, then a faint dashed ring with a slow radar sweep."""
        reveals = self._query("reveals_of", pid)
        if not reveals:
            return
        now = float(getattr(self.world, "time", 0.0))
        dur = data.ReconDef().duration
        for rv in reveals:
            try:
                x, y, rad, until = (float(rv["x"]), float(rv["y"]), float(rv["radius"]),
                                    float(rv["until"]))
            except (KeyError, TypeError, ValueError):
                continue
            c = (x + ox, y + oy - self._lift(x, y))
            if not vr.inflate(2 * rad, 2 * rad).collidepoint(c):
                continue
            if rv.get("kind") == "flash":
                # a long-range shooter glimpsed by its muzzle flash: a pulsing
                # red ring with corner ticks where the fire came from
                k = (self.anim_time * 2.5) % 1.0
                pr = rad * (0.45 + 0.35 * k)
                self._ring(surf, c, pr, (255, int(120 * (1.0 - k)) + 40, 40), 2)
                for a in (0.785, 2.356, 3.927, 5.498):
                    ca, sa = math.cos(a), math.sin(a)
                    pygame.draw.line(surf, _FLASH, (c[0] + ca * rad * 0.9, c[1] + sa * rad * 0.9),
                                     (c[0] + ca * rad * 1.3, c[1] + sa * rad * 1.3), 2)
                continue
            age = max(0.0, dur - (until - now))
            left = until - now
            if left < 2.0 and int(self.anim_time * 4.0) % 2:
                continue                                   # about to close
            if age < 1.2:
                k = age / 1.2
                for i, f in enumerate((1.0, 0.82, 0.64)):
                    rr = rad * k * f
                    lvl = int(255 * (1.0 - k) * (1.0 - 0.3 * i))
                    if rr > 3 and lvl > 20:
                        self._ring(surf, c, rr, (lvl // 3, lvl, lvl), 2 if i == 0 else 1)
            self._ring(surf, c, rad, (70, 170, 190), 1, 24, self.anim_time * 0.4)
            a = self.anim_time * 2.2
            ex, ey = c[0] + math.cos(a) * rad, c[1] + math.sin(a) * rad
            pygame.draw.line(surf, (60, 150, 170), c, (ex, ey), 1)
            for k in (0.06, 0.12):
                pygame.draw.line(surf, (40, 100, 116), c, (c[0] + math.cos(a - k) * rad,
                                                           c[1] + math.sin(a - k) * rad), 1)
            pygame.draw.circle(surf, _SCAN, (int(c[0]), int(c[1])), 2)

    def _draw_detectors(self, surf, pid, ox, oy, vr) -> None:
        """Main-building detectors while they are active: radar waves rolling
        out of the building up to the detector radius (a faint dashed outline
        and a sweeping arm), drawn for everyone who can see the building."""
        ents = getattr(self.world, "entities", None)
        if not ents:
            return
        vis = getattr(self.world, "is_visible_to", None)
        for b in ents.values():
            if b.kind != "building" or not b.alive or getattr(b, "detect_t", 0.0) <= 0.0:
                continue
            dd = getattr(b.defn, "detector", None)
            if dd is None:
                continue
            if b.owner != pid and vis is not None and not vis(b, pid):
                continue
            rad = float(dd.radius_px)
            c = (b.x + ox, b.y + oy - self._blift(b))
            if not vr.inflate(2 * rad, 2 * rad).collidepoint(c):
                continue
            left = b.detect_t
            fade = min(1.0, left / 1.5)                    # the waves fade out at the end
            col = (110, 255, 150) if b.owner == pid else (255, 150, 90)
            for i in range(4):                              # four waves, phase-shifted
                k = (self.anim_time * 0.55 + i / 4.0) % 1.0
                rr = rad * k
                a = (1.0 - k) * fade
                if rr > 4 and a > 0.05:
                    lvl = (int(col[0] * a), int(col[1] * a), int(col[2] * a))
                    self._ring(surf, c, rr, lvl, 3 if k < 0.5 else 2)
            edge = (int(col[0] * 0.45 * fade), int(col[1] * 0.45 * fade), int(col[2] * 0.45 * fade))
            self._ring(surf, c, rad, edge, 1, 36, self.anim_time * 0.3)
            ang = self.anim_time * 3.0
            for j, f in enumerate((1.0, 0.55, 0.3)):
                aa = ang - j * 0.12
                end = (c[0] + math.cos(aa) * rad, c[1] + math.sin(aa) * rad)
                pygame.draw.line(surf, (int(col[0] * f * fade), int(col[1] * f * fade),
                                        int(col[2] * f * fade)), c, end, 2 if j == 0 else 1)
            pygame.draw.circle(surf, col, (int(c[0]), int(c[1])), 3)

    def _mark_disc(self, r: int) -> pygame.Surface:
        s = self._mark_fill.get(r)
        if s is None:
            s = pygame.Surface((2 * r + 2, 2 * r + 2), pygame.SRCALPHA)
            pygame.draw.circle(s, (255, 60, 40, 34), (r + 1, r + 1), r)
            pygame.draw.circle(s, (255, 60, 40, 22), (r + 1, r + 1), int(r * 0.55))
            if len(self._mark_fill) > 32:
                self._mark_fill.clear()
            self._mark_fill[r] = s
        return s

    def _label(self, surf, msg: str, pos, col, anchor: str = "midbottom") -> None:
        """Small text with a dark backing plate (world overlays)."""
        if not pygame.font.get_init():
            return
        if self._font is None:
            self._font = pygame.font.Font(None, 18)
        img = self._font.render(msg, True, col)
        r = img.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
        back = pygame.Surface((r.w + 6, r.h + 2), pygame.SRCALPHA)
        back.fill((10, 8, 6, 170))
        surf.blit(back, (r.x - 3, r.y - 1))
        surf.blit(img, r)

    def _mark_focus(self, selection, pid) -> bool:
        """Is an own sniper or artillery selected (the mark rings show bright)?"""
        is_arty = getattr(self.world, "is_artillery", None)
        for i in selection or ():
            e = self.world.entities.get(i)
            if e is None or e.kind != "unit" or e.owner != pid:
                continue
            if getattr(e.defn, "mark", None) is not None and (
                    getattr(e.defn, "outpost", None) is None
                    or getattr(e, "outpost_ready", False)):
                return True
            if is_arty is not None and is_arty(e):
                return True
        return False

    def _draw_marks(self, surf, pid, ox, oy, vr, selection=()) -> None:
        """The viewer's sniper artillery marks (owner only, section 13): a
        pulsing red target circle with crosshair ticks - marks stay until
        they are replaced or cleared - and around it the artillery's range
        rings: the outer ring is the farthest a fortified artillery can
        bombard the mark from, the inner (red) ring its minimum range.
        Faint normally, bright while a sniper / an artillery is selected,
        labelled while the mouse rests on the mark."""
        marks = self._query("marks_of", pid)
        if not marks:
            return
        now = float(getattr(self.world, "time", 0.0))
        focus = self._mark_focus(selection, pid)
        mw = self.mouse_world
        for mk in marks:
            try:
                x, y, rad = float(mk["x"]), float(mk["y"]), float(mk["radius"])
            except (KeyError, TypeError, ValueError):
                continue
            placed = float(mk.get("placed", now)) if isinstance(mk, dict) else now
            age = max(0.0, now - placed)
            rings = self._query("mark_rings", mk) or {}
            inner = float(rings.get("inner", 0.0) or 0.0)
            outer = float(rings.get("outer", 0.0) or 0.0)
            c = (x + ox, y + oy - self._lift(x, y))
            reach = max(rad + 20, outer + 4)
            if not vr.inflate(2 * reach, 2 * reach).collidepoint(c):
                continue
            hovered = mw is not None and math.hypot(mw[0] - x, mw[1] - y) <= rad + 6
            if outer > 0:
                bright = focus or hovered
                oc = (255, 170, 80) if bright else (150, 96, 52)
                ic = (255, 80, 60) if bright else (140, 54, 40)
                if bright:
                    self._ring(surf, c, outer, (30, 20, 10), 3, 72, self.anim_time * 0.05)
                self._ring(surf, c, outer, oc, 1, 72, self.anim_time * 0.05)
                if self._lmap is not None and bright:
                    # section 45: how far artillery 1 / 2 levels above reaches
                    for k, ro in enumerate(rings.get("outer_levels") or ()):
                        if ro and ro > outer:
                            self._ring(surf, c, ro, (120, 92, 60) if k else (150, 112, 70),
                                       1, 96, -self.anim_time * 0.04)
                if inner > 0:
                    dashes = max(32, int(inner / 4))        # ~25 px dashes
                    if bright:
                        self._ring(surf, c, inner, (30, 10, 8), 3, dashes, -self.anim_time * 0.1)
                    self._ring(surf, c, inner, ic, 1, dashes, -self.anim_time * 0.1)
                if hovered:
                    self._label(surf, f"ARTILLERY RANGE {outer / TILE:.0f} tiles",
                                (c[0], c[1] - outer - 3), oc)
                    if inner > 0:
                        self._label(surf, f"MIN RANGE {inner / TILE:.1f}",
                                    (c[0], c[1] - inner - 3), ic)
                    self._label(surf, "fortify artillery between the rings",
                                (c[0], c[1] + outer + 3), (230, 220, 200), "midtop")
            r = int(rad)
            surf.blit(self._mark_disc(r), (c[0] - r - 1, c[1] - r - 1))
            pulse = 0.5 + 0.5 * math.sin(self.anim_time * 4.0)
            col = (255, int(60 + 80 * pulse), 50)
            self._ring(surf, c, rad, (40, 10, 8), 3)
            self._ring(surf, c, rad, col, 1)
            self._ring(surf, c, rad * (0.35 + 0.15 * pulse), col, 1, 8, -self.anim_time)
            for i in range(4):
                a = i * math.pi / 2 + 0.25 * math.sin(self.anim_time)
                p0 = (c[0] + math.cos(a) * (rad - 4), c[1] + math.sin(a) * (rad - 4))
                p1 = (c[0] + math.cos(a) * (rad + 5), c[1] + math.sin(a) * (rad + 5))
                pygame.draw.line(surf, (40, 10, 8), p0, p1, 3)
                pygame.draw.line(surf, _MARK, p0, p1, 1)
            pygame.draw.line(surf, _MARK, (c[0] - 3, c[1]), (c[0] + 3, c[1]), 1)
            pygame.draw.line(surf, _MARK, (c[0], c[1] - 3), (c[0], c[1] + 3), 1)
            if age < 0.6:                                   # new mark: ring closes in
                k = age / 0.6
                self._ring(surf, c, rad * (2.2 - 1.2 * k), (255, int(200 * (1 - k)) + 40, 60), 2)
            if hovered:
                self._label(surf, "ARTILLERY MARK", (c[0], c[1] - rad - 6), (255, 214, 90))

    def _draw_outpost_overlays(self, surf, pid, ox, oy, vr, selection=()) -> None:
        """Recon Outposts (section 34): for the viewer's selected outposts the
        detection radius (dashed, green) and - fortified - the sensing radius
        (dotted); and for every enemy a fortified outpost senses in the fog a
        small pulsing red marker (only a marker - nothing else is revealed)."""
        w = self.world
        outs = getattr(w, "outposts", None)
        if outs is None:
            return
        t = self.anim_time
        for u in outs(pid):
            if u.id not in (selection or ()):
                continue
            op = u.defn.outpost
            c = (int(u.x + ox), int(u.y + oy))
            self._ring(surf, c, op.detect_px, (120, 230, 130), 1, dashes=24, phase=t * 0.25)
            if u.outpost_ready:
                self._ring(surf, c, op.blip_px, (230, 200, 90), 1, dashes=40, phase=-t * 0.18)
        for (bx, by, bid) in self._query("outpost_blips", pid):
            cx, cy = int(bx + ox), int(by + oy)
            if not vr.inflate(40, 40).collidepoint(cx, cy):
                continue
            pulse = 0.5 + 0.5 * math.sin(t * 5.0 + bid)
            rad = 4 + int(2 * pulse)
            col = (255, int(60 + 40 * pulse), 50)
            pts = [(cx, cy - rad), (cx + rad, cy), (cx, cy + rad), (cx - rad, cy)]
            pygame.draw.polygon(surf, (30, 8, 8), [(px, py + 1) for px, py in pts])
            pygame.draw.polygon(surf, col, pts, 2)
            pygame.draw.circle(surf, col, (cx, cy), 1)

    def _draw_designations(self, surf, pid, ox, oy, vr, selection=(), drawn=None) -> None:
        """Sniper target designations (section 14): a pulsing RED laser DOT on
        every designated unit the viewer may know about - its own snipers'
        targets and its own units an enemy sniper designates (a warning) -
        and, for its own selected (or hovered-target) snipers, a thin laser
        line from the sniper to the dot."""
        ds = self._query("designations_seen_by", pid)
        if not ds:
            return
        ents = self.world.entities
        drawn = drawn or {}
        t = self.anim_time
        for d in ds:
            try:
                tgt = ents.get(d["target"])
                sn = ents.get(d["sniper"])
            except (KeyError, TypeError):
                continue
            if tgt is None:
                continue
            z = getattr(tgt, "z", 0.0)
            r = drawn.get(tgt.id)
            if r is not None:
                cx, cy = r.centerx, r.centery
            else:
                cx, cy = tgt.x + ox, tgt.y + oy - z * K - self._ulift(tgt)
            if not vr.inflate(80, 80).collidepoint(cx, cy):
                if not (sn is not None and d.get("pid") == pid and sn.id in (selection or ())):
                    continue
            # the dot wanders a little over the hull (a hand-held laser)
            jx = math.sin(t * 7.3 + tgt.id) * 1.5
            jy = math.cos(t * 5.1 + tgt.id * 0.7) * 1.5
            dot = (int(cx + jx), int(cy + jy))
            own = d.get("pid") == pid
            if own and sn is not None and sn.id in (selection or ()):
                sx, sy = sn.x + ox, sn.y + oy - 6 - self._ulift(sn)
                pygame.draw.line(surf, (120, 10, 8), (sx, sy), dot, 3)
                pygame.draw.line(surf, (255, 60, 45), (sx, sy), dot, 1)
            pulse = 0.5 + 0.5 * math.sin(t * 9.0 + tgt.id)
            glow = self._laser_glow(int(6 + 4 * pulse))
            surf.blit(glow, (dot[0] - glow.get_width() // 2, dot[1] - glow.get_height() // 2))
            pygame.draw.circle(surf, (90, 0, 0), dot, 4)
            pygame.draw.circle(surf, (255, 30, 20), dot, 3)
            pygame.draw.circle(surf, (255, 220, 200), dot, 1)
            if not own:
                # the target's owner: a warning bracket around the unit
                rr = (r.inflate(6, 6) if r is not None
                      else pygame.Rect(int(cx) - 14, int(cy) - 14, 28, 28))
                if int(t * 4) % 2 == 0:
                    self._brackets(surf, rr, (255, 50, 40), 6, 2)

    def _laser_glow(self, r: int) -> pygame.Surface:
        """Cached soft red glow disc of radius ``r`` (the laser dot)."""
        cache = self.__dict__.setdefault("_glow_cache", {})
        g = cache.get(r)
        if g is None:
            g = pygame.Surface((2 * r + 2, 2 * r + 2), pygame.SRCALPHA)
            for i in range(r, 0, -1):
                a = int(150 * (1 - i / (r + 1)) ** 1.5)
                pygame.draw.circle(g, (255, 40, 30, a), (r + 1, r + 1), i)
            cache[r] = g
        return g

    def _draw_missile_marks(self, surf, pid, ox, oy, vr) -> None:
        """The viewer's cruise missile target marks: a pulsing red circle with
        a crosshair from the launch until 3 s after the impact (fading)."""
        for m in self._query("missile_marks", pid):
            try:
                x, y, rad = float(m["x"]), float(m["y"]), max(6.0, float(m["radius"]))
            except (KeyError, TypeError, ValueError):
                continue
            c = (x + ox, y + oy - self._lift(x, y))
            if not vr.inflate(2 * rad + 8, 2 * rad + 8).collidepoint(c):
                continue
            left = m.get("left")
            fade = 1.0 if left is None else max(0.0, min(1.0, float(left) / 3.0))
            pulse = 0.5 + 0.5 * math.sin(self.anim_time * 6.0)
            col = (255, int(60 + 80 * (1 - fade)), 40)
            if fade < 1.0:
                col = tuple(int(v * (0.35 + 0.65 * fade)) for v in col)
            self._ring(surf, c, rad + 2 * pulse, (40, 10, 8), 3)
            self._ring(surf, c, rad + 2 * pulse, col, 1)
            self._ring(surf, c, rad * 0.45, col, 1, 8, -self.anim_time)
            scatter = float(m.get("scatter") or 0.0)
            if scatter > 0.0 and rad - scatter > 6.0:
                # sandstorm (section 27): the outer circle is the possible
                # miss; the dashed one the blast of an exact hit
                self._ring(surf, c, rad - scatter, (230, 180, 100), 1, 18,
                           self.anim_time * 0.4)
            r = int(rad + 6)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                pygame.draw.line(surf, col, (int(c[0] + dx * (r - 6)), int(c[1] + dy * (r - 6))),
                                 (int(c[0] + dx * (r + 4)), int(c[1] + dy * (r + 4))), 1)

    def _draw_site_models(self, surf, pid, ox, oy, vr) -> None:
        """Neutral fortified ruins (section 22): a free ruin the viewer has explored is
        drawn as the fortified building it is (concrete shell, firing slits, sandbags,
        a grey banner) instead of the plain ruin underneath."""
        world = self.world
        sites = getattr(world, "sites", None)
        sp = self.sprites
        if not sites or not hasattr(sp, "neutral_building"):
            return
        try:
            explored = world.players[pid].explored
            W = world.map.width
            faction = world.players[pid].faction
        except (AttributeError, IndexError):
            return
        known = getattr(world, "site_known", None)
        for st in sites:
            if st["kind"] == "hq":
                continue
            # (held as the viewer knows it: a capture under the fog does not show)
            held = known(st, pid)["holder"] is not None if known else st["bid"] is not None
            if held:
                continue
            if not explored[(st["ty"] + st["h"] // 2) * W + st["tx"] + st["w"] // 2]:
                continue
            bx = st["tx"] * TILE + ox
            by = st["ty"] * TILE + oy
            if not vr.inflate(160, 160).collidepoint((bx, by)):
                continue
            try:
                s, (ax, ay) = sp.neutral_building(faction, "garrison_" + st["kind"])
            except Exception:                      # (sprite banks without the model)
                continue
            if st.get("landmark") is not None and hasattr(sp, "building_shadow"):
                # an old-world landmark (section 46) casts its shadow like a building
                sh, (sx, sy) = sp.building_shadow(faction, "garrison_" + st["kind"])
                surf.blit(sh, (bx + sx, by + sy))
            surf.blit(s, (bx + ax, by + ay))

    def _draw_sites(self, surf, pid, ox, oy, vr) -> None:
        """Neutral fortified ruins (section 22): a small grey capacity number under every
        free (explored) ruin - the ruin itself is drawn as a building by
        ``_draw_site_models`` - and the garrison count under an occupied one."""
        world = self.world
        sites = getattr(world, "sites", None)
        if not sites:
            return
        try:
            explored = world.players[pid].explored
            W = world.map.width
        except (AttributeError, IndexError):
            return
        for st in sites:
            cx = (st["tx"] + st["w"] / 2.0) * TILE + ox
            cy = (st["ty"] + st["h"] / 2.0) * TILE + oy
            if not vr.inflate(60, 60).collidepoint((cx, cy)):
                continue
            b = world.entities.get(st["bid"]) if st["bid"] is not None else None
            if not explored[(st["ty"] + st["h"] // 2) * W + st["tx"] + st["w"] // 2]:
                continue
            x, y = int(cx), int(cy + st["h"] * TILE / 2.0 + 4)
            if st["kind"] != "hq" and hasattr(world, "site_known"):
                holder = world.site_known(st, pid)["holder"]      # (as last seen)
            else:
                holder = b.owner if b is not None else None
            if holder is None:
                b = None
                label = str(world.site_capacity(st))
            elif b is not None and b.owner == pid:
                label = f"{len(b.passengers)}/{b.defn.garrison}"
                x, y = int(cx), int(cy + b.h * TILE / 2.0 + 4)
            else:
                label = ""
            # old-world landmarks (section 46): uranium loads left / the loot
            # cache, as the viewer last saw them
            extra = None
            if st.get("landmark") is not None:
                if st["kind"] == "nuclear":
                    extra = ("rad", self._lm_value(pid, st, "uranium") or 0)
                elif st["kind"] == "military" and self._lm_value(pid, st, "loot"):
                    extra = ("loot", 0)
            if not pygame.font.get_init() or (not label and extra is None):
                continue
            if self._group_font is None:
                self._group_font = pygame.font.Font(None, 15)
            parts = []
            if label:
                parts.append((self._group_font.render(
                    label, True, (255, 255, 255) if b is not None else (206, 204, 196)),
                    self._group_font.render(label, True, (10, 10, 8))))
            if extra is not None and extra[0] == "rad":
                txt = str(extra[1])
                parts.append(("rad", None))
                parts.append((self._group_font.render(txt, True, (250, 226, 90)),
                               self._group_font.render(txt, True, (10, 10, 8))))
            elif extra is not None:
                parts.append((self._group_font.render("$", True, (255, 206, 80)),
                              self._group_font.render("$", True, (10, 10, 8))))
            gap = 4
            tw = sum((12 if p[0] == "rad" else p[0].get_width()) for p in parts) + gap * (len(parts) - 1)
            px = x - tw // 2
            for img, shade in parts:
                if img == "rad":
                    self._trefoil(surf, px + 5, y + 5, 5)
                    px += 12 + gap
                    continue
                surf.blit(shade, (px + 1, y + 1))
                surf.blit(img, (px, y))
                px += img.get_width() + gap

    # ------------------------------------------------------------------
    # old-world landmarks (section 46): uranium, loot, crates, radiation
    # ------------------------------------------------------------------
    #: radiation ring / trefoil yellow, the glow of uranium
    RAD_COL = (236, 206, 46)
    RAD_GLOW = (170, 255, 70)

    def _lm_value(self, pid: int, st: dict, key: str) -> Optional[int]:
        """``st[key]`` (uranium loads / loot) as the viewer knows it: live
        while the site's core is visible, as last seen under the fog (the
        world's saved memory, :meth:`World.site_known`); the initial stock
        until it was ever seen."""
        known = getattr(self.world, "site_known", None)
        if known is not None:
            return int(known(st, pid).get(key, 0) or 0)
        return int(st.get(key, 0) or 0)

    def _site_explored(self, pid: int, st: dict) -> bool:
        try:
            explored = self.world.players[pid].explored
            W = self.world.map.width
        except (AttributeError, IndexError):
            return False
        return bool(explored[(st["ty"] + st["h"] // 2) * W + st["tx"] + st["w"] // 2])

    def _landmark_of_site(self, st: dict):
        lid = st.get("landmark")
        lms = getattr(self.world.map, "landmarks", None) or ()
        if isinstance(lid, int) and 0 <= lid < len(lms):
            return lms[lid]
        return None

    @staticmethod
    def _drum(surf, x: int, y: int, w: int = 7, h: int = 9, glow: float = 0.0) -> None:
        """A small yellow uranium drum standing at (x, y) (its foot)."""
        rect = pygame.Rect(x - w // 2, y - h, w, h)
        pygame.draw.rect(surf, (214, 176, 40), rect, border_radius=2)
        pygame.draw.rect(surf, (150, 118, 22), (rect.x, rect.y, 2, h), border_radius=2)
        pygame.draw.line(surf, (30, 28, 24), (rect.x, rect.y + h // 2), (rect.right - 1, rect.y + h // 2), 2)
        pygame.draw.ellipse(surf, (240, 214, 96), (rect.x, rect.y - 1, w, 3))
        if glow > 0.0:
            g = int(60 + 120 * glow)
            pygame.draw.circle(surf, (g // 2, g, 20), (x, y - h // 2), 2)

    def _trefoil(self, surf, cx: int, cy: int, r: int) -> None:
        """The radiation sign: three black blades on a yellow disc."""
        pygame.draw.circle(surf, (14, 12, 10), (cx, cy), r + 1)
        pygame.draw.circle(surf, self.RAD_COL, (cx, cy), r)
        for k in range(3):
            a0 = math.radians(-90 + k * 120 - 30)
            a1 = math.radians(-90 + k * 120 + 30)
            pts = [(cx + math.cos(a0) * r * 0.3, cy + math.sin(a0) * r * 0.3)]
            for j in range(5):
                a = a0 + (a1 - a0) * j / 4
                pts.append((cx + math.cos(a) * r * 0.85, cy + math.sin(a) * r * 0.85))
            pts.append((cx + math.cos(a1) * r * 0.3, cy + math.sin(a1) * r * 0.3))
            pygame.draw.polygon(surf, (14, 12, 10), pts)
        pygame.draw.circle(surf, (14, 12, 10), (cx, cy), max(1, int(r * 0.2)))

    def _draw_landmark_items(self, surf, pid, ox, oy, vr) -> None:
        """Ground props of the landmarks the viewer has explored: the nuclear
        plant's uranium drums (one per load left, as last seen) at its fuel
        store, a military base's loot cache while it is there, and the
        uranium crates dropped by lost carriers (seen ones, glowing)."""
        world = self.world
        sites = getattr(world, "sites", None) or ()
        pulse = 0.5 + 0.5 * math.sin(self.anim_time * 4.0)
        area = vr.inflate(96, 96)
        for st in sites:
            if st.get("landmark") is None or st["kind"] not in ("nuclear", "military"):
                continue
            lm = self._landmark_of_site(st)
            if lm is None:
                continue
            spot = lm.spots.get("uranium" if st["kind"] == "nuclear" else "cache")
            if spot is None:
                continue
            sx, sy = int(spot[0] * TILE + 16 + ox), int(spot[1] * TILE + 16 + oy)
            if not area.collidepoint(sx, sy) or not self._site_explored(pid, st):
                continue
            if st["kind"] == "nuclear":
                n = self._lm_value(pid, st, "uranium") or 0
                for k, (dx, dy) in enumerate(((-6, -3), (5, -4), (0, 5))[:max(0, min(3, n))]):
                    self._drum(surf, sx + dx, sy + dy + 4, glow=pulse)
            else:
                if not self._lm_value(pid, st, "loot"):
                    continue
                for dx, dy, c in ((-7, 2, (96, 104, 64)), (5, 3, (84, 92, 58)), (-1, -5, (106, 112, 70))):
                    r = pygame.Rect(sx + dx - 6, sy + dy - 7, 12, 9)
                    pygame.draw.rect(surf, (24, 22, 18), r.move(1, 1))
                    pygame.draw.rect(surf, c, r)
                    pygame.draw.line(surf, (60, 64, 40), (r.x, r.centery), (r.right - 1, r.centery))
                pygame.draw.circle(surf, (255, 206, 80), (sx + 9, sy - 9), 2 + int(pulse * 1.5))
        drops = getattr(world, "uranium_drops", None) or ()
        for c in drops:
            tx, ty = int(c["x"] // TILE), int(c["y"] // TILE)
            try:
                if not world.tile_visible(pid, tx, ty):
                    continue
            except (AttributeError, IndexError, TypeError):
                pass
            sx = int(c["x"] + ox)
            sy = int(c["y"] + oy - self._lift(c["x"], c["y"]))
            if not area.collidepoint(sx, sy):
                continue
            glow = self._crate_glow(int(10 + 4 * pulse))
            surf.blit(glow, (sx - glow.get_width() // 2, sy - 5 - glow.get_height() // 2),
                      special_flags=pygame.BLEND_RGB_ADD)
            pygame.draw.ellipse(surf, (60, 50, 36), (sx - 8, sy - 2, 16, 5))
            self._drum(surf, sx - 3, sy + 1, 8, 10, pulse)
            self._drum(surf, sx + 4, sy + 2, 7, 9, pulse)

    def _crate_glow(self, r: int) -> pygame.Surface:
        key = ("rad", r)
        s = self._rect_fill.get(key)
        if s is None:
            s = pygame.Surface((2 * r + 1, 2 * r + 1))
            s.fill((0, 0, 0))
            for i in range(r, 0, -1):
                f = 0.55 * (1.0 - i / r) ** 1.5
                pygame.draw.circle(s, (int(170 * f), int(255 * f), int(70 * f)), (r, r), i)
            self._rect_fill[key] = s
        return s

    def _draw_radiation(self, surf, pid, ox, oy, vr) -> None:
        """A slowly turning dashed yellow ring round every radiation zone the
        viewer has explored (a faint one at the deadly core), and a small
        green ring round each seen uranium crate."""
        world = self.world
        zones = self._query("radiation_zones")
        sites = {st["id"]: st for st in getattr(world, "sites", None) or ()}
        phase = self.anim_time * 0.12
        for z in zones:
            c = (z["x"] + ox, z["y"] + oy)
            R = float(z["radius"])
            if (c[0] + R < vr.left or c[0] - R > vr.right or c[1] + R < vr.top
                    or c[1] - R > vr.bottom):
                continue
            st = sites.get(z.get("sid"))
            if st is not None and not self._site_explored(pid, st):
                continue
            self._ring(surf, (c[0] + 1, c[1] + 1), R, (40, 34, 10), 2, dashes=36, phase=phase)
            self._ring(surf, c, R, self.RAD_COL, 2, dashes=36, phase=phase)
            self._ring(surf, c, float(z["core"]), (196, 172, 50), 1, dashes=24, phase=-phase)
            self._trefoil(surf, int(c[0]), int(c[1] - R), 7)
        cr = data.CRATE_RAD_RADIUS * TILE
        for cd in getattr(world, "uranium_drops", None) or ():
            try:
                if not world.tile_visible(pid, int(cd["x"] // TILE), int(cd["y"] // TILE)):
                    continue
            except (AttributeError, IndexError, TypeError):
                pass
            c = (cd["x"] + ox, cd["y"] + oy - self._lift(cd["x"], cd["y"]))
            if vr.inflate(2 * cr, 2 * cr).collidepoint(c):
                self._ring(surf, c, cr, self.RAD_GLOW, 1, dashes=16, phase=phase * 2)

    def _draw_uranium_load(self, surf, u, sx: float, sy: float) -> None:
        """A bulldozer carrying uranium: a yellow drum strapped on its back,
        glowing faintly."""
        ca, sa = math.cos(u.angle), math.sin(u.angle)
        x = int(sx - ca * 4.5)
        y = int(sy - sa * 4.5 - 9 * K)
        g = self._crate_glow(9)
        surf.blit(g, (x - 9, y - 13), special_flags=pygame.BLEND_RGB_ADD)
        self._drum(surf, x, y, 7, 9, 0.5 + 0.5 * math.sin(self.anim_time * 4.0))

    def _landmark_emitters(self) -> list:
        """World-space ambient emitters of the map's landmarks (steam over
        the cooling tower and from the reactor): ``(x, y, z, kind, site)``."""
        em = self._lm_emit
        if em is None:
            em = []
            try:
                from .models import landmark_emitters
            except ImportError:                     # pragma: no cover
                landmark_emitters = None
            m = getattr(self.world, "map", None)
            for lm in (getattr(m, "landmarks", None) or ()) if landmark_emitters else ():
                blocks = [(x - lm.tx, y - lm.ty, w, h) for (x, y, w, h) in lm.blocks]
                site = (lm.site[0] - lm.tx, lm.site[1] - lm.ty)
                for (x, y, z, kind) in landmark_emitters(lm.kind, lm.w, lm.h, blocks, site):
                    em.append((lm.tx * TILE + x, lm.ty * TILE + y, z, kind,
                               (int(lm.centre()[0]), int(lm.centre()[1]))))
            self._lm_emit = em
        return em

    def _landmark_ambient(self, ground, dt: float) -> None:
        """Steam from the explored nuclear plants in view, radiation motes
        on units hurt by it and over seen uranium crates."""
        fx = self.effects
        world = self.world
        pid = self._viewer
        rng = self._rng
        view = self._view_world
        try:
            explored = world.players[pid].explored
            W = world.map.width
        except (AttributeError, IndexError):
            return
        if view is not None:
            vx0, vy0, vx1, vy1 = view
            for i, (x, y, z, kind, (ctx, cty)) in enumerate(self._landmark_emitters()):
                if not (vx0 - 64 < x < vx1 + 64 and vy0 - 64 < y < vy1 + 160):
                    continue
                if not explored[cty * W + ctx]:
                    continue
                big = kind == "steam_big"
                acc = self._lm_acc.get(i, rng.random() * 0.3) + dt
                if acc >= (0.16 if big else 0.45):
                    acc = 0.0
                    steam = getattr(fx, "emit_steam", None)
                    for _ in range(2 if big else 1):
                        r = 10.0 if big else 3.0
                        px, py = x + rng.uniform(-r, r), y + rng.uniform(-r, r) * 0.6
                        if steam is not None:
                            steam(px, py, z, 7.0 if big else 3.5, 3.6 if big else 2.4)
                        else:
                            fx.emit_smoke(px, py, z, 7.0 if big else 3.5, dark=False)
                self._lm_acc[i] = acc
        if not hasattr(fx, "rad_motes"):
            return
        inrad = getattr(world, "in_radiation", None)
        if inrad is not None:
            for u in ground:
                try:
                    hot = inrad(u)
                except (AttributeError, TypeError):
                    hot = False
                if hot and rng.random() < dt * 5.0:
                    fx.rad_motes(u.x, u.y, 1, u.defn.radius * 0.6)
        for c in getattr(world, "uranium_drops", None) or ():
            if rng.random() < dt * 2.0:
                try:
                    if not world.tile_visible(pid, int(c["x"] // TILE), int(c["y"] // TILE)):
                        continue
                except (AttributeError, IndexError, TypeError):
                    pass
                fx.rad_motes(c["x"], c["y"], 1, 6.0)

    def _draw_mutant_overlays(self, surf, selection, pid, ox, oy, vr) -> None:
        """Sand Mutant (section 21), the viewer's own: a blinking charge with a
        countdown on every rigged building, the remote range ring around a
        vehicle carrying a remote charge (green while the mutant is in range)."""
        pulse = 0.5 + 0.5 * math.sin(self.anim_time * 10.0)
        for c in self._query("charges_of", pid):
            try:
                p = (float(c["x"]) + ox, float(c["y"]) + oy - self._lift(float(c["x"]),
                                                                           float(c["y"])))
                left = float(c["left"])
            except (KeyError, TypeError, ValueError):
                continue
            if not vr.inflate(60, 60).collidepoint(p):
                continue
            col = (255, int(50 + 120 * pulse), 40)
            pygame.draw.circle(surf, (20, 8, 6), (int(p[0]), int(p[1])), 8)
            pygame.draw.circle(surf, col, (int(p[0]), int(p[1])), 6)
            pygame.draw.circle(surf, (255, 240, 200), (int(p[0]), int(p[1])), 2)
            if pygame.font.get_init():
                if self._group_font is None:
                    self._group_font = pygame.font.Font(None, 15)
                lab = f"{left:.1f}"
                img = self._group_font.render(lab, True, (255, 235, 200))
                shade = self._group_font.render(lab, True, (10, 6, 4))
                pos = (int(p[0]) - img.get_width() // 2, int(p[1]) - 22)
                surf.blit(shade, (pos[0] + 1, pos[1] + 1))
                surf.blit(img, pos)
        sel = set(selection or ())
        for r in self._query("remote_charges_of", pid):
            try:
                p = (float(r["x"]) + ox, float(r["y"]) + oy - self._lift(float(r["x"]),
                                                                           float(r["y"])))
                rad = float(r["range"])
            except (KeyError, TypeError, ValueError):
                continue
            if not vr.inflate(2 * rad + 8, 2 * rad + 8).collidepoint(p):
                continue
            strong = r.get("mutant") in sel
            ok = bool(r.get("in_range"))
            col = (120, 235, 130) if ok else (255, 90, 60)
            self._ring(surf, p, rad, (20, 24, 20), 3 if strong else 2, 72, self.anim_time * 0.06)
            self._ring(surf, p, rad, col, 2 if strong else 1, 72, self.anim_time * 0.06)
            pygame.draw.circle(surf, (20, 8, 6), (int(p[0]), int(p[1]) - 18), 6)
            pygame.draw.circle(surf, (255, int(60 + 120 * pulse), 40),
                               (int(p[0]), int(p[1]) - 18), 4)

    def _draw_stealth_ranges(self, surf, selection, pid, ox, oy, vr) -> None:
        """Selected own snipers (and other camouflaged shooters): a dashed
        ring at the weapon range, so you can see how far they can hit."""
        for i in selection or ():
            u = self.world.entities.get(i)
            if (u is None or u.kind != "unit" or u.owner != pid or not u.alive
                    or getattr(u.defn, "stealth", None) is None):
                continue
            rng = u.ground_range() if hasattr(u, "ground_range") else 0.0
            c = (u.x + ox, u.y + oy - self._ulift(u))
            hi = rng * self._elev_top(u)
            if rng <= 0 or not vr.inflate(2 * hi + 8, 2 * hi + 8).collidepoint(c):
                continue
            self._ring(surf, c, rng, (20, 30, 40), 3, 64, self.anim_time * 0.05)
            self._ring(surf, c, rng, (130, 210, 255), 1, 64, self.anim_time * 0.05)
            if hi > rng + 1:
                # high ground (section 45): the reach against lower ground
                self._ring(surf, c, hi, (80, 130, 160), 1, 96, -self.anim_time * 0.04)

    #: range rings of selected defences (section 130): ground, aircraft
    DEFENCE_RINGS = ((255, 150, 80), (130, 210, 255))

    def defence_ranges(self, b) -> List[Tuple[float, Tuple[int, int, int]]]:
        """(radius px, colour) per range ring of the armed building ``b``: orange what it
        can hit on the ground, blue aircraft (one ring when both are equal).  Ranges
        count from the edge of the footprint."""
        out = []
        for air, col in enumerate(self.DEFENCE_RINGS):
            rng = max((b.weapon_range(w) for w in b.weapons
                       if (w.targets_air if air else w.targets_ground)), default=0.0)
            if rng > 0 and all(abs(rng + b.w * TILE / 2.0 - r) > 1.0 for r, _c in out):
                out.append((rng + b.w * TILE / 2.0, col))
        return out

    def _draw_defence_ranges(self, surf, selection, pid, ox, oy, vr) -> None:
        """Selected own armed buildings (also blueprints): how far they shoot."""
        for i in selection or ():
            b = self.world.entities.get(i)
            if b is None or b.kind != "building" or b.owner != pid or not b.weapons:
                continue
            c = (b.x + ox, b.y + oy - self._blift(b))
            top = self._elev_top(b)
            half = b.w * TILE / 2.0
            for r, col in self.defence_ranges(b):
                hi = (r - half) * top + half
                if not vr.inflate(2 * hi + 8, 2 * hi + 8).collidepoint(c):
                    continue
                self._ring(surf, c, r, (30, 24, 20), 3, 64, self.anim_time * 0.05)
                self._ring(surf, c, r, col, 1, 64, self.anim_time * 0.05)
                if hi > r + 1:              # high ground (section 45): against lower ground
                    self._ring(surf, c, hi, tuple(v * 2 // 3 for v in col), 1, 96,
                               -self.anim_time * 0.04)

    def _draw_dead_zones(self, surf, selection, pid, ox, oy, vr) -> None:
        """Selected own fortified artillery: its minimum-range dead zone (a
        red hatched ring it cannot fire into) and its fortified range."""
        for i in selection or ():
            u = self.world.entities.get(i)
            if (u is None or u.kind != "unit" or u.owner != pid
                    or getattr(u, "fortify_state", "") != "fortified"):
                continue
            fd = getattr(u.defn, "fortify", None)
            mn = float(getattr(fd, "min_range_px", 0.0) or 0.0)
            if mn <= 0:
                continue
            c = (u.x + ox, u.y + oy - self._ulift(u))
            rng = u.ground_range() if hasattr(u, "ground_range") else 0.0
            hi = rng * self._elev_top(u)
            if not vr.inflate(2 * hi + 8, 2 * hi + 8).collidepoint(c):
                continue
            if rng > mn:
                self._ring(surf, c, rng, (210, 170, 90), 1, 56, self.anim_time * 0.08)
            if hi > rng + 1:
                # high ground (section 45): the reach against lower ground
                self._ring(surf, c, hi, (140, 112, 66), 1, 96, -self.anim_time * 0.04)
            r = int(mn)
            key = ("dead", r)
            disc = self._mark_fill.get(key)
            if disc is None:
                disc = pygame.Surface((2 * r + 2, 2 * r + 2), pygame.SRCALPHA)
                pygame.draw.circle(disc, (255, 50, 30, 26), (r + 1, r + 1), r)
                for k in range(-2 * r, 2 * r, 10):         # diagonal hatching
                    pygame.draw.line(disc, (255, 70, 40, 34), (k, 0), (k + 2 * r + 2, 2 * r + 2))
                mask = pygame.Surface(disc.get_size(), pygame.SRCALPHA)
                pygame.draw.circle(mask, (255, 255, 255, 255), (r + 1, r + 1), r)
                disc.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
                self._mark_fill[key] = disc
            surf.blit(disc, (c[0] - r - 1, c[1] - r - 1))
            self._ring(surf, c, mn, (40, 10, 8), 3, 40, -self.anim_time * 0.2)
            self._ring(surf, c, mn, (255, 80, 60), 1, 40, -self.anim_time * 0.2)

    SCAN_PERIOD = 2.4

    def _draw_storm(self, surf, vr, cam_x: float, cam_y: float) -> None:
        """The sandstorm over the battlefield (``World.storm_level``)."""
        level_fn = getattr(self.world, "storm_level", None)
        level = level_fn() if level_fn is not None else 0.0
        if level > 0.01:
            stormfx.draw_storm(surf, vr, level, stormfx.storm_clock(self.effects, self.world),
                               cam_x, cam_y)

    def _draw_scanner_rings(self, surf, ground, pid, ox, oy) -> None:
        """Own scanner boxes send out a faint radar ring to their sight radius
        (none in a sandstorm: the boxes see nothing then, section 27)."""
        if getattr(self.world, "storm_active", False):
            return
        for u in ground:
            if u.owner != pid or getattr(u.defn, "category", "") != "object":
                continue
            if self._scanner_fall(u) > 0.0:
                continue
            rad = getattr(u.defn, "sight", 7) * TILE
            k = ((self.anim_time + u.id * 0.31) % self.SCAN_PERIOD) / self.SCAN_PERIOD
            lvl = int(200 * (1.0 - k))
            c = (u.x + ox, u.y + oy - self._ulift(u))
            if lvl > 15:
                self._ring(surf, c, 6 + (rad - 6) * k, (lvl // 3, lvl, lvl), 1)
            self._ring(surf, c, rad, (44, 110, 126), 1, 30, self.anim_time * 0.25)

    def _draw_deep_fields(self, surf, pid, ox, oy, vr) -> None:
        """Deep oil fields (``OilField.deep``): a subtle ring of gas bubbles
        on a free tile of the field; brighter once the viewer owns the Drill
        Improvement upgrade (they pump more then).  Rich fields (section 109):
        gold glints on the oil (:meth:`_rich_glints`)."""
        world = self.world
        m = getattr(world, "map", None)
        fields = getattr(m, "oil_fields", None)
        if not fields:
            return
        try:
            player = world.players[pid]
        except (IndexError, TypeError, AttributeError):
            return
        explored = getattr(player, "explored", None) if getattr(world, "fog_of_war", True) \
            else None
        W = m.width
        grid = getattr(world, "building_grid", None)
        ents = getattr(world, "entities", {})
        x0, y0 = vr.x - ox - TILE, vr.y - oy - TILE
        x1, y1 = x0 + vr.w + 2 * TILE, y0 + vr.h + 2 * TILE
        boosted = False
        fn = getattr(world, "has_upgrade", None)
        if fn is not None:
            try:
                boosted = bool(fn(pid, "drill_improvement"))
            except (AttributeError, IndexError, KeyError, TypeError):
                boosted = False
        for f in fields:
            deep, rich = getattr(f, "deep", False), getattr(f, "rich", False)
            if not (deep or rich) or getattr(f, "reserve", 1.0) <= 0:
                continue
            cx, cy = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
            if not (x0 - 64 < cx < x1 + 64 and y0 - 64 < cy < y1 + 64):
                continue
            if rich:
                self._rich_glints(surf, f, explored, W, grid, ents, ox, oy)
            if not deep:
                continue
            spot = None
            for tx, ty in sorted(f.tiles, key=lambda t: (t[0] - f.cx) ** 2 + (t[1] - f.cy) ** 2):
                i = ty * W + tx
                if explored is not None and not explored[i]:
                    continue
                if grid is not None and ents.get(grid[i]) is not None:
                    continue
                spot = (tx, ty)
                break
            if spot is None:
                continue
            sx = (spot[0] + 0.5) * TILE + ox
            sy = (spot[1] + 0.5) * TILE + oy
            self._deep_marker(surf, sx, sy, boosted, f.id)

    @staticmethod
    def _submerged(u) -> bool:
        """A U-Boat below the surface: submerged, or still coming up (the hull
        breaks the surface ``SUB_SURFACE_TIME`` s after the shot, not with it)."""
        return (bool(getattr(u.defn, "submarine", False))
                and getattr(u, "sub_state", "") in ("sub", "surfacing"))

    #: foam frames per second of the ship water (section 57)
    WAKE_FPS = 5.0

    def _draw_wake(self, surf, u, sx: float, sy: float) -> None:
        """The water round a ship (section 57, cached sprites): the shade under the
        hull and its foam line; under way the bow wave and the wake; a submerged
        U-Boat is a dark shape with a periscope ripple or feather."""
        sp = self.sprites
        if not hasattr(sp, "ship_water"):
            return
        moving = bool(getattr(u, "moving", False))
        if self._submerged(u):
            mode = "sub_moving" if moving else "sub"
        else:
            mode = "moving" if moving else "idle"
        phase = int(self.anim_time * self.WAKE_FPS + (u.id % 7) * 0.37)
        spr = sp.ship_water(u.faction, u.role, u.angle, mode, phase)
        if spr is None:
            return
        s, (ax, ay) = spr
        surf.blit(s, (sx + ax, sy + ay))

    #: building roles that may stand in the water (section 57 waterfront decals)
    WATERFRONT_ROLES = ("harbor", "refinery", "sea_oil_rig", "cannon_tower", "sea_wall",
                       "oil_reservoir")

    def _draw_waterfronts(self, surf, buildings, ox, oy) -> None:
        """Foam, wet shade and sand spill where buildings standing in the water
        meet it (``sprites.waterfront_decal``, built once per building and
        cached); drawn under the buildings, for the ones the viewer sees or
        remembers."""
        m = getattr(self.world, "map", None)
        if m is None:
            return
        cache = getattr(self, "_waterfronts", None)
        if cache is None:
            cache = self._waterfronts = {}
        for b in buildings:
            if b.role not in self.WATERFRONT_ROLES:
                continue
            key = (b.id, b.role, b.tx, b.ty)
            dec = cache.get(key, False)
            if dec is False:
                dec = waterfront_decal(m, b.tx, b.ty, b.w, b.h, b.role, b.id)
                if dec is not None:
                    dec = (dec[0].convert_alpha() if pygame.display.get_surface() else dec[0],
                           dec[1])
                if len(cache) > 512:
                    cache.clear()
                cache[key] = dec
            if dec is None:
                continue
            s, (px, py) = dec
            surf.blit(s, (px + ox, py + oy - self._blift(b)))

    def _draw_docks(self, surf, ox, oy) -> None:
        """Jetties of refineries standing in the water (sections 45, 57): weathered
        planks on piles on the open water tiles next to them, where tankers moor
        (cached tile sprites)."""
        world = self.world
        sp = self.sprites
        for e in world.entities.values():
            if (e.kind != "building" or e.role != "refinery" or not getattr(e, "in_water", False) or not e.complete
                    or not e.alive):
                continue
            n = 0
            for tx, ty in world._ring_tiles(e):
                if not world.npf.passable(tx, ty):
                    continue
                sx, sy = tx * TILE + ox, ty * TILE + oy
                inside = (e.tx - 1 <= tx <= e.tx + e.w and e.ty - 1 <= ty <= e.ty + e.h)
                if not inside:
                    continue
                horizontal = e.ty <= ty < e.ty + e.h          # beside it: planks across x
                if hasattr(sp, "jetty"):
                    surf.blit(sp.jetty(tx * 7 + ty * 3, not horizontal), (sx, sy))
                else:
                    pygame.draw.rect(surf, (96, 70, 44), (sx + 4, sy + 4, TILE - 8, TILE - 8))
                n += 1
                if n >= 2:
                    break

    def _draw_mines(self, surf, pid, ox, oy, vr) -> None:
        """Sea mines (sections 51, 57): own mines and the ones radar detection shows - a
        rusty horned ball bobbing in a ring of foam; a radar-revealed enemy mine blinks
        red."""
        world = self.world
        mines = getattr(world, "mines", None)
        if not mines:
            return
        x0, y0 = vr.x - ox - TILE, vr.y - oy - TILE
        x1, y1 = x0 + vr.w + 2 * TILE, y0 + vr.h + 2 * TILE
        for m in mines:
            if not (x0 < m["x"] < x1 and y0 < m["y"] < y1):
                continue
            if not world.mine_visible_to(m, pid):
                continue
            own = m["owner"] == pid
            if m.get("land"):
                self._draw_land_mine(surf, m, own, ox, oy)
                continue
            bob = math.sin(self.anim_time * 2.2 + m["id"]) * 1.2
            sx, sy = int(m["x"] + ox), int(m["y"] + oy - self._lift(m["x"], m["y"]) + bob)
            armed = world.time - m["t0"] >= 2.0
            pygame.draw.ellipse(surf, (16, 34, 40), (sx - 7, sy - 2, 14, 6))          # shade
            r = 7 + int(bob + 1.2)
            pygame.draw.ellipse(surf, (150, 182, 180), (sx - r, sy - 2, 2 * r, 6), 1)  # foam
            sp = self.sprites
            if hasattr(sp, "sea_mine"):
                ms, (ax, ay) = sp.sea_mine()
                surf.blit(ms, (sx + ax, sy + ay))
            else:
                pygame.draw.circle(surf, (36, 38, 42), (sx, sy - 4), 5)
            blink = int(self.anim_time * 3) % 2 == 0
            led = (255, 70, 50) if (not own or armed) and blink else (90, 30, 26)
            pygame.draw.circle(surf, led, (sx, sy - 6), 1)

    def _draw_land_mine(self, surf, m: dict, own: bool, ox, oy) -> None:
        """A land mine (section 132): a flat steel disc in a ring of dug-up earth."""
        sx, sy = int(m["x"] + ox), int(m["y"] + oy - self._lift(m["x"], m["y"]))
        pygame.draw.ellipse(surf, (92, 74, 52), (sx - 9, sy - 6, 18, 12))        # turned earth
        pygame.draw.ellipse(surf, (122, 100, 70), (sx - 9, sy - 6, 18, 12), 1)
        pygame.draw.ellipse(surf, (34, 36, 32), (sx - 6, sy - 3, 12, 8))
        pygame.draw.ellipse(surf, (88, 96, 78), (sx - 6, sy - 4, 12, 7))
        pygame.draw.ellipse(surf, (128, 136, 112), (sx - 6, sy - 4, 12, 7), 1)
        pygame.draw.ellipse(surf, (56, 62, 50), (sx - 3, sy - 3, 6, 4))          # pressure plate
        armed = self.world.time - m["t0"] >= data.MINE_ARM_TIME
        blink = int(self.anim_time * 3 + m["id"] * 0.7) % 2 == 0
        col = (255, 70, 50) if not own else (110, 230, 120) if armed else (255, 200, 80)
        if blink or not own:
            pygame.draw.circle(surf, col, (sx, sy - 1), 1 if own else 2)

    def _draw_wreck_oil(self, surf, pid, ox, oy, vr) -> None:
        """Section 132: an oil drop over every seen wreck that holds oil, for a player who
        can train Scavengers; it empties as the oil is taken and blinks before it is gone."""
        world = self.world
        wrecks = getattr(world, "wrecks", None)
        if not wrecks or not 0 <= pid < len(world.players) or not data.unit_available(
                world.players[pid].faction, "scavenger"):
            return
        x0, y0 = vr.x - ox - TILE, vr.y - oy - TILE
        x1, y1 = x0 + vr.w + 2 * TILE, y0 + vr.h + 2 * TILE
        for q in wrecks:
            if not (x0 < q["x"] < x1 and y0 < q["y"] < y1) or pid not in q["seen"]:
                continue
            left = data.WRECK_LIFE - (world.time - q["t0"])
            if left < 10.0 and int(self.anim_time * 4) % 2:
                continue
            sx = int(q["x"] + ox)
            sy = int(q["y"] + oy - self._lift(q["x"], q["y"]) - 20 + math.sin(
                self.anim_time * 2.4 + q["id"]) * 1.5)
            drop = [(sx, sy - 8), (sx + 4, sy - 1), (sx + 5, sy + 2), (sx + 3, sy + 5),
                    (sx, sy + 6), (sx - 3, sy + 5), (sx - 5, sy + 2), (sx - 4, sy - 1)]
            pygame.draw.polygon(surf, (62, 48, 30), drop)
            level = sy + 6 - int(14 * q["oil"] / max(1.0, q["max"]))
            old = surf.get_clip()
            surf.set_clip(pygame.Rect(sx - 6, level, 13, sy + 8 - level).clip(old))
            pygame.draw.polygon(surf, _OIL, drop)
            surf.set_clip(old)
            pygame.draw.polygon(surf, (24, 20, 16), drop, 1)

    def _draw_barrels(self, surf, pid, ox, oy, vr) -> None:
        """Loose oil barrels the viewer has seen (their tile is explored): a
        small red barrel with steel hoops; a set-off one flashes white."""
        world = self.world
        barrels = getattr(world, "barrels", None)
        if not barrels:
            return
        seen = getattr(world, "barrel_seen", None)
        x0, y0 = vr.x - ox - TILE, vr.y - oy - TILE
        x1, y1 = x0 + vr.w + 2 * TILE, y0 + vr.h + 2 * TILE
        for b in barrels:
            if not (x0 < b["x"] < x1 and y0 < b["y"] < y1):
                continue
            if seen is not None and not seen(b, pid):
                continue
            sx, sy = int(b["x"] + ox), int(b["y"] + oy - self._lift(b["x"], b["y"]))
            big = b["oil"] >= 600
            w, h = (11, 14) if big else (9, 12)
            lit = "fuse" in b and int(self.anim_time * 14) % 2 == 0
            pygame.draw.ellipse(surf, (74, 60, 44),
                                (sx - w // 2 - 1, sy - 2, w + 4, 6))        # shadow
            body = (235, 235, 225) if lit else (150, 52, 36)
            dark = (210, 205, 195) if lit else (104, 34, 24)
            rect = pygame.Rect(sx - w // 2, sy - h, w, h)
            pygame.draw.rect(surf, body, rect, border_radius=3)
            pygame.draw.rect(surf, dark, (rect.x, rect.y, 3, h), border_radius=3)
            for hy in (rect.y + 3, rect.bottom - 4):
                pygame.draw.line(surf, (60, 58, 56), (rect.x, hy), (rect.right - 1, hy), 1)
            pygame.draw.ellipse(surf, (190, 120, 60) if not lit else (255, 255, 255),
                                (rect.x, rect.y - 2, w, 5))                  # lid
            if b["oil"] >= 800:
                pygame.draw.circle(surf, (255, 200, 60), (sx, rect.y + h // 2 + 1), 2)

    def _rich_glints(self, surf, f, explored, W, grid, ents, ox, oy) -> None:
        """A rich oil field: on every free explored tile a small gold star twinkles now
        and then, each at its own spot and time."""
        for tx, ty in f.tiles:
            i = ty * W + tx
            if (explored is not None and not explored[i]) or (
                    grid is not None and ents.get(grid[i]) is not None):
                continue
            h = (tx * 73 + ty * 151 + f.id * 37) % 101
            t = (self.anim_time * 0.4 + h / 101.0) % 1.0
            if t > 0.6:
                continue
            k = math.sin(t / 0.6 * math.pi)
            x = int((tx + 0.2 + 0.6 * (h % 10) / 9.0) * TILE + ox)
            y = int((ty + 0.2 + 0.6 * (h // 10) / 10.0) * TILE + oy)
            r = int(1 + 5 * k)
            col = (int(90 + 165 * k), int(66 + 138 * k), int(24 + 50 * k))
            pygame.draw.line(surf, col, (x - r, y), (x + r, y), 1)
            pygame.draw.line(surf, col, (x, y - r), (x, y + r), 1)
            if k > 0.5:
                pygame.draw.circle(surf, (255, 236, 160), (x, y), 2)

    def _deep_marker(self, surf, sx: float, sy: float, boosted: bool, seed: int) -> None:
        base = (64, 150, 140) if boosted else (52, 96, 92)
        hi = (150, 240, 220) if boosted else (96, 150, 140)
        for i in range(3):
            t = (self.anim_time * 0.5 + i / 3.0 + seed * 0.13) % 1.0
            r = 2 + int(7 * t)
            col = tuple(int(c * (1.0 - t) + 22 * t) for c in base)
            pygame.draw.ellipse(surf, col, (sx - r, sy - r * 0.6, 2 * r, r * 1.2), 1)
        for k, (dx, dy) in enumerate(((-5, 2), (4, -3), (1, 5))):
            ph = (self.anim_time * 1.3 + k * 0.7 + seed) % 2.0
            if ph < 1.2:
                pygame.draw.circle(surf, hi, (int(sx + dx), int(sy + dy)), 1)
        if boosted:
            pygame.draw.line(surf, hi, (sx + 8, sy - 9), (sx + 12, sy - 9), 1)
            pygame.draw.line(surf, hi, (sx + 10, sy - 11), (sx + 10, sy - 7), 1)

    def _tile_tint(self, ok: bool) -> pygame.Surface:
        key = ("tile", ok)
        s = self._tile_tints.get(key)
        if s is None:
            s = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
            col = (60, 230, 90) if ok else (240, 50, 40)
            s.fill(col + (70,))
            pygame.draw.rect(s, col + (170,), s.get_rect(), 1)
            self._tile_tints[key] = s
        return s

    def _draw_placement(self, surf, pl: dict, ox, oy) -> None:
        if pl.get("segments") is not None:
            self._draw_wall_placement(surf, pl, ox, oy)
            return
        try:
            faction, role = pl["faction"], pl["role"]
            tx, ty = int(pl["tx"]), int(pl["ty"])
        except (KeyError, TypeError, ValueError):
            return
        valid = bool(pl.get("valid", True))
        bdef = data.BUILDINGS.get((faction, role))
        if bdef is None:
            return
        w, h = bdef.footprint
        per_tile = {}
        for item in pl.get("tiles", ()) or ():
            try:
                per_tile[(int(item[0]), int(item[1]))] = bool(item[2])
            except (IndexError, TypeError, ValueError):
                pass
        for j in range(h):
            for i in range(w):
                ok = per_tile.get((tx + i, ty + j), valid)
                tl = self._tile_lift(tx + i, ty + j)
                surf.blit(self._tile_tint(ok), ((tx + i) * TILE + ox, (ty + j) * TILE + oy - tl))
        if hasattr(self.sprites, "ghost"):
            gs, (gx, gy) = self.sprites.ghost(faction, role)
        else:
            gs, (gx, gy) = self.sprites.building(faction, role, "complete")
        # on a plateau the ghost stands on the raised top (section 45)
        oy -= self._lift((tx + w * 0.5) * TILE, (ty + h * 0.5) * TILE)
        surf.blit(gs, (tx * TILE + ox + gx, ty * TILE + oy + gy))
        col = (90, 240, 110) if valid else (250, 70, 50)
        pygame.draw.rect(surf, col, (tx * TILE + ox, ty * TILE + oy, w * TILE, h * TILE), 2)

    def _draw_wall_placement(self, surf, pl: dict, ox, oy) -> None:
        """Wall line ghost: ``placement = {"faction", "role", "segments":
        [(tx, ty, ok), ...], "cost": int (optional)}`` where ``ok`` is a bool or
        a problem string (``World.wall_plan``: "" = valid). Each segment gets a
        green / red tile and a joined translucent wall."""
        faction = pl.get("faction", "coalition")
        segs = []
        for item in pl.get("segments") or ():
            try:
                ok = item[2] if isinstance(item[2], bool) else not item[2]
                segs.append((int(item[0]), int(item[1]), bool(ok)))
            except (IndexError, TypeError, ValueError):
                continue
        if not segs:
            return
        cells = {(x, y) for x, y, ok in segs if ok}
        sp = self.sprites
        for x, y, ok in segs:
            surf.blit(self._tile_tint(ok), (x * TILE + ox, y * TILE + oy - self._tile_lift(x, y)))
        for x, y, ok in sorted(segs, key=lambda c: (c[1], c[0])):
            if not ok:
                continue
            links = [(dx, dy) for dx, dy in models.WALL_DIRS if (x + dx, y + dy) in cells]
            mask = models.wall_mask(links)
            if hasattr(sp, "wall_ghost"):
                if pl.get("role") == "sea_wall":
                    gs, (gx, gy) = sp.wall_ghost(faction, mask, sea=True)
                else:
                    gs, (gx, gy) = sp.wall_ghost(faction, mask)
            else:
                gs, (gx, gy) = sp.ghost(faction, pl.get("role", "concrete_wall"))
            surf.blit(gs, (x * TILE + ox + gx, y * TILE + oy + gy - self._tile_lift(x, y)))
        cost = pl.get("cost")
        if cost is not None and pygame.font.get_init():
            if self._font is None:
                self._font = pygame.font.Font(None, 18)
            x, y, _ = segs[-1]
            n = len(cells)
            txt = self._font.render(f"{n} x  {int(cost)}", True, (250, 236, 180))
            bx, by = x * TILE + ox + TILE + 4, y * TILE + oy - 4 - self._tile_lift(x, y)
            back = pygame.Rect(bx - 3, by - 2, txt.get_width() + 6, txt.get_height() + 3)
            pygame.draw.rect(surf, (16, 16, 14), back)
            pygame.draw.rect(surf, (90, 240, 110) if n else (250, 70, 50), back, 1)
            surf.blit(txt, (bx, by))

    def _draw_drag(self, surf, r: pygame.Rect) -> None:
        r = pygame.Rect(r)
        r.normalize()
        key = (r.w, r.h)
        fill = self._rect_fill.get(key)
        if fill is None:
            if len(self._rect_fill) > 64:
                self._rect_fill.clear()
            fill = pygame.Surface((max(1, r.w), max(1, r.h)), pygame.SRCALPHA)
            fill.fill((120, 255, 140, 28))
            self._rect_fill[key] = fill
        surf.blit(fill, r.topleft)
        pygame.draw.rect(surf, (150, 255, 160), r, 1)
