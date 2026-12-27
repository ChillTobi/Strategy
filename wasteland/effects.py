"""Visual effects: explosions, muzzle flashes, tracers, smoke, fire, decals.

:class:`Effects` consumes world events (``shot``, ``impact``, ``explosion``,
``destroyed``) and keeps a bounded particle system plus persistent ground
decals (scorch marks, burnt-out wrecks). It never touches the simulation.

Drawing is split in two passes:

* :meth:`Effects.draw_decals` - right after the terrain (scorch marks, wrecks)
* :meth:`Effects.draw`        - after the units (fire, smoke, flashes, tracers)

Content-update events are handled too: rocket salvos (launch blast, artillery
impacts), bomb lines (big blasts), repair sparks, helicopter rotor wash when
a vehicle is picked up / set down, and downed transports whose cargo falls.

Feature update 3 (ARCHITECTURE.md 10.7): sold buildings sink into the ground
with dust and a sparkle of oil money, crushed infantry leave a small splat,
sabotage charges detonate in a demolition blast, the trophy system's
intercepts flash where the rocket dies, the sniper's shot leaves a long
bright trail, fortified cannons fire with a heavier blast, scanner boxes
drop with a release puff and land in dust, fortifying units dig in.

Faction update (ARCHITECTURE.md 11): flame streams from the flamethrower's
nozzle, burning oil barrels tumbling on their arc with a fire trail and a
splash of burning oil where they land, cruise missiles with a long exhaust
trail, a launch plume and a huge blast with a shockwave, scorch and screen
shake (:meth:`Effects.shake_offset`), rigs flaring up when set on fire. The
burning fields themselves are drawn by the view from ``world.fires`` with the
flame tongue / fire bed images cached here (:meth:`Effects.flame_tongue`,
:meth:`Effects.fire_bed`); napalm fires use the hotter palette.

All particle images (soft puffs, additive glows, rings, scorch blotches) are
generated procedurally on demand and cached, so per-frame work is a handful
of blits per particle.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import pygame

from . import data
from .mapgen import WATER
from .sprites import bridge_origin
from .settings import HEIGHT_SCALE, TILE

K = HEIGHT_SCALE

#: plateaus (section 45): a point higher than this above its ground (an
#: aircraft, a shot at one) gets less of the ground's lift, fading out at
#: cruising altitude like the drawn aircraft (view.WorldRenderer._air_gz)
AIR_FADE_Z = 20.0
#: a N-S bridge's sinking piece runs this far (px) past its last water tile:
#: the deck's front edge (high or low alike); the south abutment stays put
BRIDGE_SINK_DROP = 6


def point_lift(m, x: float, y: float, z: float = 0.0, air: Optional[bool] = None) -> int:
    """Screen lift (px) of a point ``z`` above the ground point (x, y) of map
    ``m``: the plateau lift, faded for airborne points; 0 on flat maps.
    ``air``: whether the point belongs to an aircraft; None judges by ``z``
    alone, False (a building's chimney, a tower's muzzle) never fades."""
    if m is None or not getattr(m, "has_levels", False):
        return 0
    gz = m.ground_z(x, y)
    if not gz:
        return 0
    if z > AIR_FADE_Z and air is not False:
        gz *= max(0.0, 1.0 - z / data.HELI_ALTITUDE)
    return int(round(gz * K))


def shooter_air(world, p) -> Optional[bool]:
    """Whether the shooter of projectile ``p`` is an aircraft (None when it
    is gone or unknown)."""
    ents = getattr(world, "entities", None)
    sid = getattr(p, "shooter_id", None)
    if ents is None or sid is None:
        return None
    s = ents.get(sid)
    return None if s is None else bool(getattr(s, "air_layer", False))


def projectile_lift(m, p, src_air: Optional[bool] = None) -> int:
    """Screen lift of a flying projectile: the lift of its start point at
    the start, of its target at the end, linear by the share of the flight
    done (the sim's projectile z stays relative to the ground).  ``src_air``:
    whether the shooter is an aircraft (see :func:`shooter_air`; a tower's
    high muzzle keeps the full lift of its plateau)."""
    if m is None or not getattr(m, "has_levels", False):
        return 0
    sx, sy = getattr(p, "sx", p.x), getattr(p, "sy", p.y)
    tx, ty = getattr(p, "tx", p.x), getattr(p, "ty", p.y)
    ls = point_lift(m, sx, sy, float(getattr(p, "sz", 0.0) or 0.0), src_air)
    lt = 0 if getattr(p, "air", False) else m.lift_px(tx, ty)
    if ls == lt:
        return ls
    done = float(getattr(p, "travelled", 0.0) or 0.0)
    left = math.hypot(tx - p.x, ty - p.y)
    f = done / (done + left) if done + left > 0 else 1.0
    return int(round(ls + (lt - ls) * f))

# weapon id -> (muzzle distance ahead of the shooter centre, muzzle height,
#               flash radius)
_MUZZLE = {
    "rifle": (9.5, 16.4, 3),
    "rocket_launcher": (6.8, 13.3, 5),
    "buggy_mg": (8.0, 12.0, 4),
    "jeep_mg": (6.0, 12.5, 4),
    "bastion_mg": (3.0, 16.8, 4),       # (the roof gun of models._heavy)
    "truck_cannon": (13.0, 12.0, 8),
    "aa_cannon": (8.0, 14.0, 5),
    "heavy_cannon": (22.0, 12.4, 10),
    "rocket_pods": (6.0, 14.0, 6),
    "heli_mg": (14.0, 1.0, 4),
    "hawk_cannon": (14.0, 1.0, 4),
    "hq_machine_cannon": (17.0, 31.0, 6),
    "ifv_cannon": (17.0, 11.2, 5),     # (models._ifv muzzle; not the main building's)
    "shell_cannon": (18.6, 11.4, 6),    # (models._light_tank muzzle)
    "boat_cannon": (12.6, 5.3, 5),     # (models._speed_boat muzzle)
    "tower_mg": (11.0, 49.0, 4),
    "tower_cannon": (20.0, 23.5, 9),
    "tower_flak": (13.0, 39.0, 5),
    "guided_rocket": (4.0, 13.0, 5),
    "salvo_rocket": (4.0, 14.0, 7),
    "sniper_rifle": (9.9, 12.4, 3),
    "sidearm": (7.0, 15.5, 2),
    "flamethrower": (9.0, 12.6, 3),
    "fire_barrel": (-3.4, 22.0, 0),     # no muzzle flash: the arm throws it
}

#: size of the booster fire of the bigger rockets (others 0.75; section 112)
ROCKET_JET = {"tank_rocket": 1.45, "tank_rocket_aa": 1.45, "tank_rocket_dz_air": 1.45,
              "tank_rocket_dz_ground": 1.45, "sub_rocket": 1.35, "salvo_rocket": 1.2,
              "guided_rocket": 1.0, "ifv_rocket": 0.9, "td_rocket": 0.9, "aa_missile": 0.9}
#: a rocket's booster burns with full fire over this first stretch (px)
BOOST_PX = 150.0

_SIZE_SCALE = {"small": 1.0, "medium": 1.7, "large": 2.8}

# puff colour palettes
_PUFF_COLORS = {
    "smoke": (88, 84, 78),
    "smoke_dark": (38, 35, 32),
    "dust": (166, 146, 108),
    "blood": (142, 14, 12),
    "flak": (62, 60, 58),
    "fire_y": (255, 222, 130),
    "fire_o": (250, 142, 42),
    "fire_r": (186, 62, 22),
    "steam": (210, 210, 205),
    "napalm_y": (255, 246, 200),
    "napalm_o": (255, 196, 80),
}
_FLAME_SEQ = ("fire_y", "fire_o", "fire_r", "smoke_dark")
_NAPALM_SEQ = ("napalm_y", "napalm_o", "fire_o", "smoke_dark")
# flame tongue palettes (outer -> core), normal and napalm (hotter)
_TONGUE_COLS = {
    False: ((176, 48, 18), (238, 112, 30), (255, 186, 70), (255, 236, 170)),
    True: ((214, 84, 24), (255, 160, 50), (255, 226, 130), (255, 252, 232)),
}
_GLOW_COLORS = {
    "fire": (255, 170, 70),
    "white": (255, 240, 200),
    "muzzle": (255, 210, 120),
    "flak": (255, 190, 110),
    "spark": (255, 220, 150),
    "weld": (150, 200, 255),
    "heal": (150, 255, 170),
    "zap": (140, 190, 255),
    "coin": (255, 206, 80),
    "trophy": (210, 255, 225),
    "napalm": (255, 214, 120),
    "exhaust": (255, 200, 140),
    "medred": (255, 70, 60),
    "rad": (180, 255, 70),
}

# draw layers
L_GROUND, L_LOW, L_SMOKE, L_FIRE, L_GLOW = range(5)


#: weapons of a Corvette: (px of the mount ahead of the ship's middle, muzzle px before the
#: mount, height)
_CORVETTE_GUNS = {"corvette_cannon": (19.0, 13.0, 8.0), "heavy_cannon": (-23.5, 11.0, 8.0),
                  "tank_rocket_aa": (-23.5, 0.0, 12.0), "tank_rocket_dz_ground": (-23.5, 0.0, 12.0)}


#: the missile launcher's rail, px from the middle of the building
MISSILE_RAIL = (23.0, 0.0)


def launch_shift(world, p) -> Tuple[float, float]:
    """Drawing only: a rocket starts at its launcher (a Corvette's stern module,
    the missile launcher's rail) and not at the middle of its shooter; the
    shift fades over the first ``BOOST_PX`` of its flight (section 112)."""
    wid = getattr(p, "weapon_id", "")
    missile = getattr(p, "kind", "") == "missile"
    if not missile and not wid.startswith("tank_rocket"):
        return 0.0, 0.0
    k = 1.0 - getattr(p, "travelled", BOOST_PX) / BOOST_PX
    if k <= 0.0 or world is None:
        return 0.0, 0.0
    if missile:
        return MISSILE_RAIL[0] * k, MISSILE_RAIL[1] * k
    ship = getattr(world, "entities", {}).get(getattr(p, "shooter_id", None))
    if ship is None or getattr(ship, "role", "") != "corvette" or wid not in _CORVETTE_GUNS:
        return 0.0, 0.0
    along = _CORVETTE_GUNS[wid][0]
    return ((ship.x + math.cos(ship.angle) * along - p.sx) * k,
            (ship.y + math.sin(ship.angle) * along - p.sy) * k)


class Particle:
    """One effect particle (simple physics in world px; z = height)."""

    __slots__ = ("kind", "x", "y", "z", "vx", "vy", "vz", "age", "life", "size", "grow",
                 "color", "gravity", "drag", "alpha", "delay", "layer", "ex", "ey", "ez",
                 "trail", "tag", "lift", "elift")

    def __init__(self, kind, x, y, z, life, size=3.0, color="smoke", layer=L_SMOKE,
                 vx=0.0, vy=0.0, vz=0.0, grow=0.0, gravity=0.0, drag=0.0, alpha=1.0,
                 delay=0.0):
        self.kind = kind
        self.x, self.y, self.z = x, y, z
        self.vx, self.vy, self.vz = vx, vy, vz
        self.age = 0.0
        self.life = life
        self.size = size
        self.grow = grow
        self.color = color
        self.gravity = gravity
        self.drag = drag
        self.alpha = alpha
        self.delay = delay
        self.layer = layer
        self.ex = self.ey = self.ez = 0.0
        self.trail = 0.0
        self.tag = ""
        #: plateaus (section 45): screen lift of the ground it was spawned on
        #: (its z stays relative to that ground) and of its end point
        self.lift = 0
        self.elift = 0


class _Fire:
    __slots__ = ("x", "y", "z", "until", "size", "acc", "smoke_acc", "spread")

    def __init__(self, x, y, z, until, size, spread):
        self.x, self.y, self.z = x, y, z
        self.until = until
        self.size = size
        self.spread = spread
        self.acc = 0.0
        self.smoke_acc = 0.0


class Effects:
    """Bounded particle system + ground decals driven by world events.

    Optional attributes the view may set: ``sprites`` (a SpriteBank, for
    wreck hulks), ``pid_factions`` ({player id: faction}) and ``world``
    (used to find the altitude of air targets for tracers).
    """

    MAX_PARTICLES = 750
    MAX_DECALS = 180
    #: blood stains (section 131): at most this many, each lies this long (s)
    MAX_BLOOD = 60
    BLOOD_TIME = 45.0
    MAX_FIRES = 40
    WRECK_TIME = data.WRECK_LIFE        # (as long as the oil in it, section 132)

    def __init__(self, seed: Optional[int] = None, sprites=None):
        self.rng = random.Random(seed if seed is not None else 1234)
        self.time = 0.0
        self.particles: List[Particle] = []
        self.decals: List[list] = []          # [x, y, surf, dx, dy, expire|None, faded]
        self.fires: List[_Fire] = []
        self.sprites = sprites
        self.pid_factions: Dict[int, str] = {}
        #: owner -> trim colour of players not in their faction colour (section 26)
        self.pid_colors: Dict[int, tuple] = {}
        self.world = None
        self._tracked: Dict[int, list] = {}
        self._recent_blasts: List[Tuple[float, float, float]] = []
        #: soldiers run over just now: (x, y, time)
        self._crushed: List[Tuple[float, float, float]] = []
        #: burning soldiers: [x, y, angle, t0, faction, role, colour, flame time]
        self.burners: List[list] = []
        self._puffs: Dict[tuple, pygame.Surface] = {}
        self._glows: Dict[tuple, pygame.Surface] = {}
        self._rings: Dict[tuple, pygame.Surface] = {}
        self._scorch: Dict[int, List[pygame.Surface]] = {}
        self._splats: Dict[tuple, pygame.Surface] = {}
        # sold buildings sinking into the ground: [surf, x, y, t0, duration, w_px]
        self.sinkers: List[list] = []
        # screen shakes: [x, y, t0, duration, amplitude px]
        self.shakes: List[list] = []
        self._tongues: Dict[tuple, List[pygame.Surface]] = {}
        self._beds: Dict[tuple, pygame.Surface] = {}
        #: lift given to the particles spawned now (a projectile's trail)
        self._lift_override: Optional[int] = None
        #: whether the source of the particles spawned now is an aircraft:
        #: None judges each point by its height (see :func:`point_lift`),
        #: False (a building, a ground unit) keeps the full ground lift for
        #: high points (chimney smoke, a tower's muzzle flash and tracers)
        self._src_air: Optional[bool] = None

    # ------------------------------------------------------------------
    # cached images
    # ------------------------------------------------------------------
    def _puff(self, r: int, color: str, alevel: int) -> pygame.Surface:
        """Soft round puff, alpha level 1..8."""
        key = (r, color, alevel)
        s = self._puffs.get(key)
        if s is None:
            rgb = _PUFF_COLORS[color]
            size = 2 * r + 2
            s = pygame.Surface((size, size), pygame.SRCALPHA)
            amax = 200 * alevel / 8.0
            c = size // 2
            for i in range(r, 0, -1):
                t = i / r
                a = int(amax * (1.0 - t * t) ** 1.2)
                shade = 1.0 - 0.18 * (1 - t)       # slightly darker core for volume
                if color.startswith("fire"):
                    shade = 1.0 + 0.1 * (1 - t)
                col = (min(255, int(rgb[0] * shade)), min(255, int(rgb[1] * shade)),
                       min(255, int(rgb[2] * shade)), a)
                pygame.draw.circle(s, col, (c - (1 - t) * r * 0.15, c - (1 - t) * r * 0.2), i)
            self._puffs[key] = s
        return s

    def _glow(self, r: int, color: str, level: int) -> pygame.Surface:
        """Additive glow (opaque black background, use BLEND_RGB_ADD)."""
        key = (r, color, level)
        s = self._glows.get(key)
        if s is None:
            rgb = _GLOW_COLORS[color]
            size = 2 * r + 1
            s = pygame.Surface((size, size))
            s.fill((0, 0, 0))
            inten = level / 8.0
            for i in range(r, 0, -1):
                t = i / r
                f = inten * (1.0 - t) ** 1.6
                pygame.draw.circle(s, (int(rgb[0] * f), int(rgb[1] * f), int(rgb[2] * f)),
                                   (r, r), i)
            self._glows[key] = s
        return s

    def _ring(self, r: int, alevel: int) -> pygame.Surface:
        key = (r, alevel)
        s = self._rings.get(key)
        if s is None:
            size = 2 * r + 4
            s = pygame.Surface((size, size), pygame.SRCALPHA)
            a = int(150 * alevel / 8)
            c = size // 2
            pygame.draw.circle(s, (235, 225, 200, a // 2), (c, c), r, 3)
            pygame.draw.circle(s, (255, 250, 235, a), (c, c), max(1, r - 1), 1)
            self._rings[key] = s
        return s

    def _scorch_variants(self, d: int) -> List[pygame.Surface]:
        lst = self._scorch.get(d)
        if lst is None:
            lst = []
            rng = random.Random(d * 7919)
            for _ in range(3):
                s = pygame.Surface((d, d), pygame.SRCALPHA)
                c = d / 2
                for _i in range(14):
                    rr = rng.uniform(0.18, 0.45) * d
                    ox = rng.uniform(-0.18, 0.18) * d
                    oy = rng.uniform(-0.18, 0.18) * d
                    layer = pygame.Surface((d, d), pygame.SRCALPHA)
                    pygame.draw.ellipse(layer, (18, 14, 10, rng.randint(22, 40)),
                                        (c + ox - rr, c + oy - rr * 0.85, rr * 2, rr * 1.7))
                    s.blit(layer, (0, 0))
                core = pygame.Surface((d, d), pygame.SRCALPHA)
                pygame.draw.ellipse(core, (10, 8, 6, 70),
                                    (c - d * 0.2, c - d * 0.17, d * 0.4, d * 0.34))
                s.blit(core, (0, 0))
                for _i in range(int(d / 3)):      # radial soot streaks / specks
                    a = rng.uniform(0, math.tau)
                    rr = rng.uniform(0.25, 0.48) * d
                    pygame.draw.circle(s, (20, 16, 12, rng.randint(40, 90)),
                                       (int(c + math.cos(a) * rr), int(c + math.sin(a) * rr)),
                                       rng.randint(1, 2))
                lst.append(s)
            self._scorch[d] = lst
        return lst

    #: directions a blood splash is drawn in
    BLOOD_DIRS = 12

    def _blood(self, crushed: bool, angle: float) -> pygame.Surface:
        """A blood stain (section 131), one of three: a pool with drops thrown towards
        ``angle``; ``crushed``: a long smear with torn gear in it."""
        k = int(round(angle / math.tau * self.BLOOD_DIRS)) % self.BLOOD_DIRS
        key = (crushed, k, self.rng.randrange(3))
        img = self._splats.get(key)
        if img is not None:
            return img
        rng = random.Random(97 + key[2] * 31 + k * 7 + (1000 if crushed else 0))
        q = 3                                       # drawn larger, then smoothed down
        d = 58 if crushed else 34
        # (one opaque colour per shade: overlapping blobs join into a single pool)
        s = pygame.Surface((d * q, d * q), pygame.SRCALPHA)
        s.fill((74, 6, 6, 0))
        c = d / 2.0
        ca, sa = math.cos(k * math.tau / self.BLOOD_DIRS), math.sin(k * math.tau / self.BLOOD_DIRS)

        def blob(u, v, r, col):
            x, y = c + ca * u - sa * v, c + (sa * u + ca * v) * 0.8
            pygame.draw.ellipse(s, col, ((x - r) * q, (y - r * 0.8) * q, 2 * r * q, 1.6 * r * q))
        rim, wet = (74, 6, 6, 205), (118, 10, 9, 215)
        size = 6.4 if crushed else 4.2
        pool = [(rng.uniform(-size, size) * 0.7, rng.uniform(-size, size) * 0.7,
                 rng.uniform(0.45, 0.8) * size) for _ in range(9)]
        drops = []
        for _ in range(30 if crushed else 14):      # thrown forward, a few to the sides
            u = rng.uniform(0.15, 1.0) ** 0.8 * (c - 3.0) * (1.0 if rng.random() < 0.8 else -0.6)
            drops.append((u, rng.gauss(0.0, 0.32) * (3.0 + abs(u) * 0.8),
                          rng.uniform(0.5, 1.5 if crushed else 1.1)))
        for u, v, r in pool:
            blob(u, v, r + 0.8, rim)
        for u, v, r in drops:
            for j in range(3):                      # a drop with its tail
                blob(u - j * r * 0.8, v, r * (1.0 - 0.25 * j), rim)
        for u, v, r in pool:
            blob(u, v, r * 0.8, wet)
        if crushed:
            for v in (-4.5, 4.5):                   # smeared on by the tracks
                for i in range(9):
                    blob(4.0 + i * 2.3, v + rng.uniform(-0.6, 0.6), 1.5 - 0.1 * i, rim)
            for _ in range(5):                      # flattened gear and uniform
                blob(rng.uniform(-4, 5), rng.uniform(-4, 4), rng.uniform(0.9, 1.7),
                     rng.choice(((50, 48, 38, 235), (66, 60, 44, 235), (36, 34, 30, 235))))
        blob(-1.0, -1.5, 1.0, (168, 40, 34, 200))   # a wet glint
        img = pygame.transform.smoothscale(s, (d, d))
        self._splats[key] = img
        return img

    #: animation frames of a flame tongue
    TONGUE_FRAMES = 6

    def flame_tongue(self, h: int, frame: int, hot: bool = False) -> pygame.Surface:
        """One frame of a licking flame tongue ``h`` px tall (normal alpha
        blend; ``hot``: the brighter napalm palette). The flame's base is the
        bottom centre of the surface."""
        h = max(4, min(48, int(h)))
        key = (h, hot)
        frames = self._tongues.get(key)
        if frames is None:
            frames = [self._make_tongue(h, i, hot) for i in range(self.TONGUE_FRAMES)]
            self._tongues[key] = frames
        return frames[frame % self.TONGUE_FRAMES]

    def _make_tongue(self, h: int, frame: int, hot: bool) -> pygame.Surface:
        ss = 2
        w = max(4, int(h * 0.7))
        H, W = h * ss, w * ss
        big = pygame.Surface((W, H), pygame.SRCALPHA)
        rng = random.Random(h * 31 + frame * 7 + (1 if hot else 0))
        ph = frame / self.TONGUE_FRAMES * math.tau
        sway = math.sin(ph) * 0.18 + rng.uniform(-0.05, 0.05)
        cols = _TONGUE_COLS[hot]
        alphas = (170, 215, 235, 250)
        for k, (col, a) in enumerate(zip(cols, alphas)):
            f = 1.0 - k * 0.22                      # inner layers are smaller
            top = 1.0 - f * (0.92 + 0.08 * math.sin(ph * 2 + k))
            pts = []
            n = 9
            for i in range(n + 1):                  # left edge bottom -> tip
                t = i / n
                half = W * 0.46 * f * (1.0 - t) ** 1.25 * min(1.0, 0.55 + t * 2.5)
                x = W / 2 + sway * W * t * t - half
                y = H - 1 - t * (H - 1) * (1.0 - top)
                pts.append((x, y))
            tip = pts[-1]
            # mirror the left edge about the (swaying) centre line
            right = []
            for x, y in pts[-2::-1]:
                t = (H - 1 - y) / max(1, H - 1)
                cx = W / 2 + sway * W * t * t
                right.append((2 * cx - x, y))
            poly = pts + [tip] + right
            pygame.draw.polygon(big, col + (a,), poly)
            # a little flicker notch so the frames differ
            if k == 0 and rng.random() < 0.7:
                fy = H * rng.uniform(0.15, 0.45)
                fx = W / 2 + rng.uniform(-0.25, 0.25) * W
                pygame.draw.circle(big, col + (a,), (int(fx), int(fy)), max(1, int(W * 0.1)))
        return pygame.transform.smoothscale(big, (w, h))

    def fire_bed(self, r: int, hot: bool = False, level: int = 4) -> pygame.Surface:
        """Additive orange glow on the ground under a burning field (a disc of
        radius ``r``, brightness ``level`` 1..4; blit with ``BLEND_RGB_ADD``)."""
        r = max(4, min(160, int(r) // 4 * 4))
        level = max(1, min(4, int(level)))
        key = (r, hot, level)
        s = self._beds.get(key)
        if s is None:
            d = 2 * r
            s = pygame.Surface((d, d))
            s.fill((0, 0, 0))
            base = (196, 92, 22) if not hot else (226, 140, 52)
            k = level / 4.0
            for i in range(24, 0, -1):
                t = i / 24.0
                f = k * (1.0 - t) ** 0.9
                col = (int(base[0] * f), int(base[1] * f), int(base[2] * f))
                pygame.draw.circle(s, col, (r, r), max(1, int(r * t)))
            self._beds[key] = s
        return s

    def char_bed(self, r: int) -> pygame.Surface:
        """Dark scorched ground under a burning field (alpha disc)."""
        r = max(4, min(160, int(r) // 4 * 4))
        key = (r, "char")
        s = self._beds.get(key)
        if s is None:
            d = 2 * r
            s = pygame.Surface((d, d), pygame.SRCALPHA)
            for i in range(24, 0, -1):
                t = i / 24.0
                a = int(150 * (1.0 - t) ** 0.5)
                pygame.draw.circle(s, (22, 16, 12, a), (r, r), max(1, int(r * t)))
            self._beds[key] = s
        return s

    # ------------------------------------------------------------------
    # spawning helpers
    # ------------------------------------------------------------------
    def _map_levels(self):
        """The world's map when it has plateaus, else None."""
        w = self.world
        m = getattr(w, "map", None) if w is not None else None
        return m if getattr(m, "has_levels", False) else None

    def _lift_at(self, x: float, y: float, z: float = 0.0) -> int:
        """Screen lift of the point (x, y, z) (0 on flat maps)."""
        return point_lift(self._map_levels(), x, y, z)

    def set_source_air(self, air: Optional[bool]) -> Optional[bool]:
        """Set whether the particles spawned from now come from an aircraft
        (None: judge by height; False: a building or ground unit); returns
        the previous setting (to restore)."""
        prev, self._src_air = self._src_air, air
        return prev

    def _add(self, p: Particle) -> None:
        m = self._map_levels()
        if m is not None:
            lo = self._lift_override
            p.lift = lo if lo is not None else point_lift(m, p.x, p.y, p.z, self._src_air)
            if p.kind in ("trail", "bolt"):     # (their end lies at the source)
                p.elift = point_lift(m, p.ex, p.ey, p.ez, self._src_air)
            else:
                p.elift = p.lift
        if len(self.particles) >= self.MAX_PARTICLES:
            # drop the oldest smoke first to stay bounded
            for i, q in enumerate(self.particles):
                if q.layer == L_SMOKE:
                    del self.particles[i]
                    break
            else:
                del self.particles[0]
        self.particles.append(p)

    def emit_smoke(self, x: float, y: float, z: float = 0.0, size: float = 4.0,
                   dark: bool = True, life: float = 2.2) -> None:
        """A single rising smoke puff (used for chimneys, damage smoke, trails)."""
        rng = self.rng
        self._add(Particle("puff", x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), z,
                           life * rng.uniform(0.8, 1.2), size,
                           "smoke_dark" if dark else "smoke", L_SMOKE,
                           vx=rng.uniform(3, 9), vy=rng.uniform(-3, 2),
                           vz=rng.uniform(10, 18), grow=size * 0.9, drag=0.6,
                           alpha=0.75))

    def emit_steam(self, x: float, y: float, z: float = 0.0, size: float = 6.0,
                   life: float = 3.4) -> None:
        """A white steam puff billowing up (a cooling tower, section 46)."""
        rng = self.rng
        self._add(Particle("puff", x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), z,
                           life * rng.uniform(0.8, 1.2), size, "steam", L_SMOKE,
                           vx=rng.uniform(4, 10), vy=rng.uniform(-3, 1),
                           vz=rng.uniform(12, 20), grow=size * 1.1, drag=0.5,
                           alpha=0.6))

    def emit_dust(self, x: float, y: float, size: float = 3.0) -> None:
        """Low dust cloud kicked up by a moving vehicle."""
        rng = self.rng
        self._add(Particle("puff", x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), 1.0,
                           rng.uniform(0.6, 1.0), size, "dust", L_LOW,
                           vx=rng.uniform(-4, 4), vy=rng.uniform(-4, 4), vz=rng.uniform(2, 6),
                           grow=size * 1.4, drag=1.5, alpha=0.45))

    def emit_flame(self, x: float, y: float, z: float = 0.0, size: float = 3.0) -> None:
        """A single licking flame (yellow -> orange -> red -> smoke)."""
        rng = self.rng
        self._add(Particle("flame", x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), z,
                           rng.uniform(0.45, 0.8), size * rng.uniform(0.7, 1.2), "fire_y",
                           L_FIRE, vx=rng.uniform(-2, 4), vy=rng.uniform(-2, 2),
                           vz=rng.uniform(14, 26), grow=-size * 0.5, alpha=0.95))

    def add_fire(self, x: float, y: float, duration: float = 8.0, size: float = 3.0,
                 z: float = 0.0, spread: float = 4.0) -> None:
        """Persistent burning spot (flames + smoke) for ``duration`` seconds
        (nothing burns on open water)."""
        if self._wet(x, y):
            return
        if len(self.fires) >= self.MAX_FIRES:
            self.fires.pop(0)
        self.fires.append(_Fire(x, y, z, self.time + duration, size, spread))

    def _wet(self, x: float, y: float) -> bool:
        """Is (x, y) px open water (a lake, a river, a fallen bridge's gap)?
        A standing bridge deck is not: it scorches like a road."""
        w = self.world
        m = getattr(w, "map", None) if w is not None else None
        if m is None:
            return False
        try:
            return m.tile(int(x // TILE), int(y // TILE)) == WATER
        except (AttributeError, TypeError, IndexError):
            return False

    def water_splash(self, x: float, y: float, scale: float = 1.0) -> None:
        """Something hits / falls into the water: a white spray column, a
        ring on the surface and a little drifting mist."""
        rng = self.rng
        s = max(0.4, float(scale))
        self._add(Particle("ring", x, y, 0.0, 0.5 + 0.1 * s, 3.0, "white", L_GROUND,
                           grow=(18 * s) / (0.5 + 0.1 * s)))
        for _ in range(int(3 + 4 * s)):
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(4, 16) * s
            self._add(Particle("puff", x + math.cos(a) * 2 * s, y + math.sin(a) * 2 * s,
                               rng.uniform(0.5, 3.0), rng.uniform(0.5, 0.9) * (0.8 + 0.2 * s),
                               rng.uniform(1.6, 2.8) * s, "steam", L_LOW,
                               vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(30, 60) * (0.7 + 0.3 * s), gravity=90.0,
                               grow=2.0 * s, drag=1.2, alpha=0.8))
        self._add(Particle("puff", x, y, 2.0, rng.uniform(1.2, 1.8), 3.0 * s, "steam",
                           L_SMOKE, vx=rng.uniform(-3, 3), vz=rng.uniform(4, 8),
                           grow=5.0 * s, drag=0.8, alpha=0.45))

    def add_scorch(self, x: float, y: float, diameter: int = 24) -> None:
        """Persistent scorch-mark decal on the ground (a splash on water)."""
        if self._wet(x, y):
            self.water_splash(x, y, max(0.5, diameter / 30.0))
            return
        d = max(8, int(diameter) // 4 * 4)
        surf = self.rng.choice(self._scorch_variants(d))
        self._add_decal([x, y, surf, -d // 2, -d // 2, None, False])

    def _add_decal(self, dec: list) -> None:
        lift = self._lift_at(dec[0], dec[1])
        if lift:
            dec[4] -= lift          # on a plateau: drawn on the raised top
        if len(self.decals) >= self.MAX_DECALS:
            # remove the oldest scorch (keep wrecks if possible)
            del self.decals[0]
        self.decals.append(dec)

    def add_wreck(self, faction: str, role: str, x: float, y: float, angle: float) -> None:
        """Burnt-out vehicle hulk decal (needs ``self.sprites``); a vehicle
        lost on open water sinks in a splash instead."""
        if self._wet(x, y):
            self.water_splash(x, y, 1.4)
            return
        if self.sprites is None or not hasattr(self.sprites, "wreck"):
            return
        try:
            surf, (ax, ay) = self.sprites.wreck(faction, role, angle)
        except (KeyError, AttributeError):
            return
        self._add_decal([x, y, surf.copy(), ax, ay, self.time + self.WRECK_TIME, False])

    def muzzle_flash(self, x: float, y: float, z: float, angle: float, radius: int = 4) -> None:
        rng = self.rng
        self._add(Particle("glow", x, y, z, 0.07, radius, "muzzle", L_GLOW))
        p = Particle("streak", x, y, z, 0.05, radius * 1.6, "muzzle", L_GLOW)
        p.ex, p.ey = math.cos(angle), math.sin(angle)
        self._add(p)
        if radius >= 6:
            for _ in range(2):
                self._add(Particle("puff", x + math.cos(angle) * 3, y + math.sin(angle) * 3, z,
                                   rng.uniform(0.6, 1.0), radius * 0.5, "smoke", L_SMOKE,
                                   vx=math.cos(angle) * 18 + rng.uniform(-4, 4),
                                   vy=math.sin(angle) * 18 + rng.uniform(-4, 4),
                                   vz=rng.uniform(3, 8), grow=radius * 0.8, drag=2.0,
                                   alpha=0.5))

    def tracer(self, x, y, z, tx, ty, tz, speed: float = 950.0) -> None:
        """Glowing bullet streak travelling from (x, y, z) to (tx, ty, tz)."""
        d = math.sqrt((tx - x) ** 2 + (ty - y) ** 2 + (tz - z) ** 2)
        if d < 2:
            return
        p = Particle("tracer", x, y, z, d / speed, 1.0, "spark", L_GLOW)
        p.vx, p.vy, p.vz = (tx - x) / d * speed, (ty - y) / d * speed, (tz - z) / d * speed
        p.ex, p.ey, p.ez = x, y, z
        self._add(p)
        if p.lift or self._map_levels() is not None:
            p.elift = self._lift_at(tx, ty, tz)

    def sparks(self, x, y, z, n=4, speed=60.0, life=0.3) -> None:
        rng = self.rng
        for _ in range(n):
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(0.4, 1.0) * speed
            self._add(Particle("spark", x, y, z, rng.uniform(0.5, 1.0) * life, 1.0, "spark",
                               L_GLOW, vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(10, 50), gravity=160.0))

    def explosion(self, x: float, y: float, size: str = "medium", z: float = 0.0,
                  scorch: bool = True) -> None:
        """Animated fireball + shockwave + debris + rising smoke (+ scorch)."""
        rng = self.rng
        s = _SIZE_SCALE.get(size, 1.7)
        self._recent_blasts.append((x, y, self.time))
        # flash
        self._add(Particle("glow", x, y, z + 3 * s, 0.18 + 0.05 * s, int(10 * s + 4), "white",
                           L_GLOW))
        self._add(Particle("glow", x, y, z + 2 * s, 0.45 + 0.1 * s, int(7 * s + 4), "fire",
                           L_GLOW))
        # fireball blobs
        for _ in range(int(4 + 4 * s)):
            a = rng.uniform(0, math.tau)
            rr = rng.uniform(0, 4.5 * s)
            sp = rng.uniform(8, 22) * s
            self._add(Particle("flame", x + math.cos(a) * rr, y + math.sin(a) * rr,
                               z + rng.uniform(0, 4) * s, rng.uniform(0.5, 0.9) * (0.8 + 0.2 * s),
                               rng.uniform(3.6, 5.8) * s, "fire_y", L_FIRE,
                               vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(12, 30) * (0.7 + 0.3 * s), grow=2.5 * s,
                               drag=2.2, alpha=1.0, delay=rng.uniform(0, 0.08 * s)))
        # shockwave + ground dust
        if z < 4:
            wet = self._wet(x, y)
            self._add(Particle("ring", x, y, 0.0, 0.32 + 0.06 * s, 3.0, "white", L_GROUND,
                               grow=(26 * s) / (0.32 + 0.06 * s)))
            for _ in range(int(3 * s)):
                a = rng.uniform(0, math.tau)
                self._add(Particle("puff", x + math.cos(a) * 4 * s, y + math.sin(a) * 4 * s, 1.0,
                                   rng.uniform(0.9, 1.5), 3.0 * s, "steam" if wet else "dust",
                                   L_LOW, vx=math.cos(a) * 30 * s, vy=math.sin(a) * 30 * s, vz=4,
                                   grow=5 * s, drag=2.5, alpha=0.55))
        # debris
        for _ in range(int(3 + 3 * s)):
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(30, 90) * (0.7 + 0.3 * s)
            p = Particle("debris", x, y, z + 2, 1.6, rng.uniform(1.0, 2.0) * (0.8 + 0.2 * s),
                         "smoke_dark", L_LOW, vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                         vz=rng.uniform(40, 110) * (0.8 + 0.2 * s), gravity=240.0)
            p.trail = 1.0 if (s > 1.5 and rng.random() < 0.35) else 0.0
            self._add(p)
        self.sparks(x, y, z + 3, int(4 * s), 70 * s, 0.4)
        # rising smoke
        for _ in range(int(2 + 3 * s)):
            self._add(Particle("puff", x + rng.uniform(-3, 3) * s, y + rng.uniform(-3, 3) * s,
                               z + rng.uniform(2, 6) * s, rng.uniform(1.8, 3.0) * (0.8 + 0.2 * s),
                               rng.uniform(3, 5) * s, "smoke_dark", L_SMOKE,
                               vx=rng.uniform(2, 8), vy=rng.uniform(-3, 3),
                               vz=rng.uniform(10, 20), grow=3.0 * s, drag=0.5, alpha=0.8,
                               delay=rng.uniform(0.15, 0.4)))
        if scorch and z < 4:
            self.add_scorch(x, y, int(16 * s + 6))

    def air_burst(self, x: float, y: float, z: float) -> None:
        """Flak burst in the air: dark puff + orange flash + sparks."""
        rng = self.rng
        self._add(Particle("glow", x, y, z, 0.14, 7, "flak", L_GLOW))
        for _ in range(3):
            self._add(Particle("puff", x + rng.uniform(-3, 3), y + rng.uniform(-3, 3),
                               z + rng.uniform(-2, 2), rng.uniform(0.8, 1.3), 3.5, "flak",
                               L_SMOKE, vx=rng.uniform(-6, 6), vy=rng.uniform(-6, 6),
                               vz=rng.uniform(-2, 4), grow=5.0, drag=1.5, alpha=0.85))
        self.sparks(x, y, z, 5, 60, 0.35)

    def bomb_blast(self, x: float, y: float) -> None:
        """Heavy bomb hitting the ground: big fireball, tall smoke column,
        dirt fountain and a wide scorch mark."""
        rng = self.rng
        self.explosion(x, y, "large", 0.0, scorch=False)
        self.add_scorch(x, y, 56)
        self._add(Particle("glow", x, y, 10.0, 0.5, 26, "fire", L_GLOW))
        for _ in range(6):                 # dirt fountain
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(6, 20)
            self._add(Particle("puff", x + math.cos(a) * 3, y + math.sin(a) * 3, 2.0,
                               rng.uniform(1.0, 1.6), rng.uniform(4.0, 6.0), "dust", L_LOW,
                               vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(40, 70), grow=7.0, gravity=40.0, drag=1.2,
                               alpha=0.75))
        for k in range(3):                 # rising smoke column
            self._add(Particle("puff", x + rng.uniform(-3, 3), y + rng.uniform(-3, 3),
                               8.0 + k * 10.0, rng.uniform(2.6, 3.6), 7.0, "smoke_dark",
                               L_SMOKE, vx=rng.uniform(2, 6), vy=rng.uniform(-2, 2),
                               vz=rng.uniform(16, 24), grow=6.0, drag=0.4, alpha=0.85,
                               delay=0.2 + k * 0.12))
        if rng.random() < 0.35:
            self.add_fire(x, y, rng.uniform(3, 6), 3.0, spread=6)

    def he_blast(self, x: float, y: float, z: float = 0.0) -> None:
        """Artillery rocket (salvo) impact: sharp blast with a dust ring."""
        rng = self.rng
        self.explosion(x, y, "medium", z, scorch=z < 4)
        if z < 4:
            for _ in range(4):
                a = rng.uniform(0, math.tau)
                self._add(Particle("puff", x + math.cos(a) * 6, y + math.sin(a) * 6, 1.0,
                                   rng.uniform(1.0, 1.5), 4.0, "dust", L_LOW,
                                   vx=math.cos(a) * 40, vy=math.sin(a) * 40,
                                   vz=rng.uniform(6, 14), grow=6.0, drag=2.2, alpha=0.6))

    def launch_blast(self, x: float, y: float, angle: float, size: float = 1.0) -> None:
        """Back-blast of a rocket launch: smoke and dust blown out behind."""
        rng = self.rng
        bx, by = x - math.cos(angle) * 8, y - math.sin(angle) * 8
        for _ in range(int(3 * size)):
            sp = rng.uniform(20, 45) * size
            a = angle + math.pi + rng.uniform(-0.7, 0.7)
            self._add(Particle("puff", bx, by, rng.uniform(4, 10), rng.uniform(1.2, 2.0),
                               3.0 * size, "smoke", L_SMOKE, vx=math.cos(a) * sp,
                               vy=math.sin(a) * sp, vz=rng.uniform(4, 12), grow=7.0 * size,
                               drag=1.6, alpha=0.7))
        self._add(Particle("puff", bx, by, 1.0, 1.4, 4.0 * size, "dust", L_LOW,
                           vx=-math.cos(angle) * 20, vy=-math.sin(angle) * 20, vz=3,
                           grow=8.0 * size, drag=2.0, alpha=0.55))

    def rocket_ignition(self, x: float, y: float, z: float, angle: float, size: float = 1.0,
                        vertical: bool = False) -> None:
        """A rocket's booster lights: a jet of fire out of its tail and rolling
        smoke, backwards (or down onto the deck and out for a vertical tube)."""
        rng = self.rng
        self._add(Particle("glow", x, y, z, 0.16, 9.0 * size, "white", L_GLOW))
        self._add(Particle("glow", x, y, z, 0.4, 13.0 * size, "exhaust", L_GLOW))
        back = angle + math.pi
        n = int(6 + 5 * size)
        for i in range(n):
            if vertical:
                a = math.tau * i / n
                sp, vz = rng.uniform(16, 42) * size, rng.uniform(8, 60)
            else:
                a = back + rng.uniform(-0.22, 0.22)
                sp, vz = rng.uniform(40, 150) * size, rng.uniform(-4, 8)
            self._add(Particle("flame", x, y, z, rng.uniform(0.22, 0.42),
                               rng.uniform(1.8, 3.0) * size, "fire_y", L_FIRE,
                               vx=math.cos(a) * sp, vy=math.sin(a) * sp * (0.75 if vertical else 1),
                               vz=vz, grow=5.0 * size, drag=3.0, delay=rng.uniform(0.0, 0.1)))
        for i in range(int(3 + 4 * size)):
            a = (math.tau * i / 7 if vertical else back) + rng.uniform(-0.5, 0.5)
            sp = rng.uniform(22, 60) * size
            self._add(Particle("puff", x, y, z * 0.6, rng.uniform(1.0, 1.9), 2.6 * size, "steam",
                               L_SMOKE, vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(3, 10), grow=6.5 * size, drag=2.0, alpha=0.65,
                               delay=rng.uniform(0.02, 0.18)))

    def _rocket_stream(self, p, rec, z: float, px: float, py: float) -> None:
        """The stream behind a flying rocket: fire while the booster burns
        (``BOOST_PX`` / the vertical climb), white smoke all the way."""
        rng = self.rng
        size = ROCKET_JET.get(getattr(p, "weapon_id", ""), 0.75)
        z0 = rec[5] if len(rec) > 5 else z
        dx, dy, dz = px - rec[1], py - rec[2], z - z0
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d < 4.0:
            return
        climb = getattr(p, "boost_t", 0.0) > 0.0
        burn = climb or getattr(p, "travelled", BOOST_PX) < BOOST_PX
        n = min(6, max(1, int(d / 4.0)))
        for i in range(n):
            f = (i + 0.5) / n
            x, y, zz = rec[1] + dx * f, rec[2] + dy * f, z0 + dz * f
            if burn:
                self._add(Particle("flame", x, y, zz, rng.uniform(0.24, 0.42), 2.7 * size,
                                   "fire_y", L_FIRE, vx=rng.uniform(-5, 5), vy=rng.uniform(-5, 5),
                                   vz=-18.0 if climb else 2.0, grow=3.0 * size))
            self._add(Particle("puff", x, y, zz, rng.uniform(0.6, 1.2) * (0.7 + 0.4 * size),
                               rng.uniform(1.9, 2.7) * size, "steam", L_SMOKE,
                               vx=rng.uniform(-4, 4), vy=rng.uniform(-4, 4),
                               vz=rng.uniform(1, 5), grow=4.0 * size, drag=0.9, alpha=0.6))
        rec[1], rec[2] = px, py
        rec[5:] = [z]

    def rotor_wash(self, x: float, y: float, n: int = 10, radius: float = 14.0) -> None:
        """Ring of dust blown out from under a low-hovering helicopter."""
        rng = self.rng
        for i in range(n):
            a = math.tau * i / n + rng.uniform(-0.2, 0.2)
            self._add(Particle("puff", x + math.cos(a) * radius * 0.4,
                               y + math.sin(a) * radius * 0.4, 1.0, rng.uniform(0.8, 1.3),
                               3.0, "dust", L_LOW, vx=math.cos(a) * 50, vy=math.sin(a) * 50,
                               vz=rng.uniform(2, 6), grow=6.0, drag=2.4, alpha=0.6))

    def repair_sparks(self, x: float, y: float, z: float = 6.0) -> None:
        """Welding sparks and a blue-white flash where a repair arc touches."""
        self._add(Particle("glow", x, y, z, 0.08, 6, "weld", L_GLOW))
        self.sparks(x, y, z, 4, 55, 0.35)

    def repair_done(self, x: float, y: float, z: float = 0.0) -> None:
        """Short green sparkle when a unit leaves the pad fully repaired."""
        self._add(Particle("glow", x, y, z + 6, 0.45, 14, "heal", L_GLOW))
        self._add(Particle("ring", x, y, 0.5 + z, 0.4, 4.0, "white", L_GROUND, grow=50.0))
        self.sparks(x, y, z + 8, 6, 45, 0.5)

    # -- feature update 3 -------------------------------------------------------
    def zap(self, x: float, y: float, z: float) -> None:
        """Crackling electric spark (the Tinker Lab's tesla coil)."""
        rng = self.rng
        self._add(Particle("glow", x, y, z, 0.12, rng.randint(5, 8), "zap", L_GLOW))
        for _ in range(2):
            a = rng.uniform(0, math.tau)
            ln = rng.uniform(6, 12)
            p = Particle("bolt", x, y, z, 0.1, 1.0, "zap", L_GLOW)
            p.ex, p.ey, p.ez = (x + math.cos(a) * ln, y + math.sin(a) * ln * 0.6,
                                z - rng.uniform(2, 9))
            self._add(p)

    def scanner_landed(self, x: float, y: float) -> None:
        """A scanner box touches down: a small dust ring."""
        self.rotor_wash(x, y, 7, 8.0)

    def sell_building(self, faction: str, role: str, x: float, y: float,
                      color=None) -> None:
        """A sold building sinks into the ground in dust while oil money
        sparkles up from it (``color``: the owner's trim, if not the faction's)."""
        rng = self.rng
        w = h = 2
        for f in data.FACTION_IDS:
            d = data.BUILDINGS.get((f, role))
            if d is not None:
                w, h = d.footprint
                break
        x0, y0 = x - w * TILE / 2.0, y - h * TILE / 2.0
        if self.sprites is not None and faction:
            try:
                ckw = {"color": tuple(color)} if color is not None else {}
                # (with what stands on it: the dock's crane sinks with the dock)
                whole = getattr(self.sprites, "building_whole", None)
                if whole is not None:
                    surf, (ax, ay) = whole(faction, role, **ckw)
                else:
                    surf, (ax, ay) = self.sprites.building(faction, role, "complete", **ckw)
                self.sinkers.append([surf.copy(), x0 + ax, y0 + ay - self._lift_at(x, y),
                                     self.time, self.SINK_TIME, w * TILE])
                if len(self.sinkers) > 12:
                    self.sinkers.pop(0)
            except (KeyError, AttributeError, TypeError):
                pass
        for _ in range(4 + 2 * w):
            px = x0 + rng.uniform(0.05, 0.95) * w * TILE
            self._add(Particle("puff", px, y0 + h * TILE - rng.uniform(2, 8), 1.0,
                               rng.uniform(1.0, 1.8), rng.uniform(3.0, 5.0), "dust", L_LOW,
                               vx=rng.uniform(-8, 8), vy=rng.uniform(-2, 8),
                               vz=rng.uniform(4, 12), grow=6.0, drag=1.4, alpha=0.6,
                               delay=rng.uniform(0.0, self.SINK_TIME * 0.7)))
        self.money_sparkle(x, y, 10.0, 8 + 2 * w)

    SINK_TIME = 1.3

    def money_sparkle(self, x: float, y: float, z: float = 8.0, n: int = 10) -> None:
        """Golden glints rising: oil money credited (sales)."""
        rng = self.rng
        for _ in range(n):
            self._add(Particle("glow", x + rng.uniform(-10, 10), y + rng.uniform(-8, 8),
                               z + rng.uniform(0, 8), rng.uniform(0.6, 1.0),
                               rng.randint(2, 4), "coin", L_GLOW, vz=rng.uniform(18, 34),
                               delay=rng.uniform(0.0, 0.5)))
        self._add(Particle("ring", x, y, 0.5, 0.45, 4.0, "white", L_GROUND, grow=40.0))

    def blood(self, x: float, y: float, z: float = 0.0, crushed: bool = False,
              angle: Optional[float] = None) -> None:
        """A soldier dies (section 131): a red burst, flying drops and a stain on the
        ground.  ``crushed``: a bigger one, thrown the way (``angle``) the vehicle drives."""
        rng = self.rng
        ang = rng.uniform(0, math.tau) if angle is None else angle
        if z < 4.0 and not self._wet(x, y):
            old = [i for i, d in enumerate(self.decals) if len(d) > 7]
            if len(old) >= self.MAX_BLOOD:
                del self.decals[old[0]]
            surf = self._blood(crushed, ang)
            self._add_decal([x, y, surf, -surf.get_width() // 2, -surf.get_height() // 2,
                             self.time + self.BLOOD_TIME, False, "blood"])
        for _ in range(5 if crushed else 3):        # the spray
            a = ang + rng.gauss(0.0, 0.7)
            sp = rng.uniform(10, 38 if crushed else 22)
            self._add(Particle("puff", x, y, z + rng.uniform(3, 7), rng.uniform(0.25, 0.45),
                               rng.uniform(2.0, 3.4), "blood", L_LOW, vx=math.cos(a) * sp,
                               vy=math.sin(a) * sp, vz=rng.uniform(4, 20),
                               grow=12.0 if crushed else 8.0, drag=2.0, alpha=0.75))
        for _ in range(16 if crushed else 8):
            a = ang + rng.gauss(0.0, 0.8 if crushed else 1.1)
            sp = rng.uniform(15, 85 if crushed else 50)
            self._add(Particle("drop", x, y, z + rng.uniform(3, 8), rng.uniform(0.5, 1.1),
                               rng.choice((1.0, 1.0, 2.0)), "blood", L_LOW,
                               vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(25, 85 if crushed else 60), gravity=260.0))

    #: a burning soldier staggers this long (s), then lies burning
    BURN_RUN = 1.7
    MAX_BURNERS = 24

    def burning_soldier(self, ev: dict, x: float, y: float, role: str) -> None:
        """A soldier killed by flames (section 131) staggers on, burning, and collapses:
        a few seconds of fire and a charred spot stay."""
        if len(self.burners) >= self.MAX_BURNERS:
            self._collapse_burner(self.burners.pop(0))
        ang = float(ev.get("angle", 0.0) or 0.0) + self.rng.uniform(-1.2, 1.2)
        fac = self.pid_factions.get(ev.get("pid"))
        self.burners.append([x, y, ang, self.time, fac, role,
                             self.pid_colors.get(ev.get("pid")), 0.0])

    def _update_burners(self, dt: float) -> None:
        rng = self.rng
        keep = []
        for b in self.burners:
            t = (self.time - b[3]) / self.BURN_RUN
            if t >= 1.0:
                self._collapse_burner(b)
                continue
            b[2] += rng.gauss(0.0, 5.0) * math.sqrt(dt)
            v = 26.0 * (1.0 - t) ** 0.7
            nx, ny = b[0] + math.cos(b[2]) * v * dt, b[1] + math.sin(b[2]) * v * dt
            if self._wet(nx, ny):
                b[2] += math.pi             # (not into the water)
            else:
                b[0], b[1] = nx, ny
            b[7] += dt * 45.0
            while b[7] >= 1.0:
                b[7] -= 1.0
                self._add(Particle("flame", b[0] + rng.uniform(-3, 3), b[1] + rng.uniform(0, 2),
                                   rng.uniform(1.0, 15.0), rng.uniform(0.3, 0.5),
                                   rng.uniform(2.2, 3.6), "fire", L_LOW,
                                   vx=rng.uniform(-3, 3), vz=rng.uniform(14, 30), alpha=0.8))
            if rng.random() < dt * 5.0:
                self.emit_smoke(b[0], b[1], 12.0, 2.2, True, 1.6)
            keep.append(b)
        self.burners = keep

    def _collapse_burner(self, b: list) -> None:
        self.add_scorch(b[0], b[1], 16)
        self.add_fire(b[0], b[1], self.rng.uniform(2.5, 4.0), 1.7, spread=3.0)

    def _draw_burners(self, surf, ox: float, oy: float) -> None:
        sp = self.sprites
        if sp is None or not hasattr(sp, "unit_body"):
            return
        for x, y, ang, t0, fac, role, col, _acc in self.burners:
            t = (self.time - t0) / self.BURN_RUN
            try:
                img, (ax, ay) = sp.unit_body(fac or data.FACTION_IDS[0], role, ang,
                                             1 + int(self.time * 9.0) % 2,
                                             **({"color": col} if col else {}))
            except (KeyError, AttributeError, TypeError):
                continue
            img = img.copy()                # charring
            c = int(235 - 190 * min(1.0, t * 1.3))
            img.fill((c, int(c * 0.86), int(c * 0.75), 255), special_flags=pygame.BLEND_RGBA_MULT)
            surf.blit(img, (int(x + ox + ax), int(y + oy + ay - self._lift_at(x, y))))

    def crush(self, x: float, y: float, angle: Optional[float] = None) -> None:
        """Infantry run over by a heavy vehicle: a blood splash, dust, bits of gear."""
        rng = self.rng
        self.blood(x, y, 0.0, True, angle)
        self._crushed.append((x, y, self.time))     # ("destroyed" follows: only one stain)
        for _ in range(2):
            self._add(Particle("puff", x + rng.uniform(-3, 3), y + rng.uniform(-2, 2), 1.0,
                               rng.uniform(0.7, 1.0), 3.4, "dust", L_LOW, vz=8, grow=8,
                               drag=2, alpha=0.5))
        for _ in range(4):
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(20, 45)
            self._add(Particle("debris", x, y, 2.0, 0.8, 1.0, "smoke_dark", L_LOW,
                               vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(30, 60), gravity=240.0))

    def demolition(self, x: float, y: float) -> None:
        """Sabotage charge going off: a staggered series of blasts, a tall
        dust column and a wide shockwave."""
        rng = self.rng
        self._add(Particle("glow", x, y, 8.0, 0.35, 30, "white", L_GLOW))
        self._add(Particle("ring", x, y, 0.0, 0.6, 6.0, "white", L_GROUND, grow=140.0))
        self.explosion(x, y, "large", 0.0)
        for k in range(4):
            a = rng.uniform(0, math.tau)
            r = rng.uniform(8, 26)
            ex, ey = x + math.cos(a) * r, y + math.sin(a) * r
            self._add(Particle("glow", ex, ey, 6.0, 0.3, 16, "fire", L_GLOW,
                               delay=0.12 + 0.14 * k))
            for _ in range(3):
                self._add(Particle("flame", ex + rng.uniform(-4, 4), ey + rng.uniform(-4, 4),
                                   rng.uniform(2, 8), rng.uniform(0.5, 0.9),
                                   rng.uniform(5, 8), "fire_y", L_FIRE,
                                   vx=rng.uniform(-14, 14), vy=rng.uniform(-14, 14),
                                   vz=rng.uniform(20, 40), grow=4.0, drag=2.0,
                                   delay=0.12 + 0.14 * k))
        for k in range(5):                  # dust column
            self._add(Particle("puff", x + rng.uniform(-6, 6), y + rng.uniform(-6, 6),
                               4.0 + k * 8.0, rng.uniform(2.4, 3.4), 8.0, "dust", L_SMOKE,
                               vx=rng.uniform(-4, 4), vy=rng.uniform(-3, 3),
                               vz=rng.uniform(14, 26), grow=7.0, drag=0.5, alpha=0.8,
                               delay=0.1 + k * 0.08))
        self.add_fire(x, y, rng.uniform(5, 9), 4.0, spread=10)

    def ram_hit(self, x: float, y: float) -> None:
        """A bulldozer blade biting into a building / vehicle: a shower of
        hot sparks, chips of concrete and scrap, and grinding dust."""
        rng = self.rng
        self._add(Particle("glow", x, y, 4.0, 0.1, 5, "fire", L_GLOW))
        self.sparks(x, y, 4.0, 7, 85, 0.35)
        for _ in range(3):
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(15, 40)
            self._add(Particle("debris", x, y, 3.0, 0.7, rng.uniform(0.8, 1.4), "smoke_dark",
                               L_LOW, vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(25, 55), gravity=240.0))
        self._add(Particle("puff", x + rng.uniform(-3, 3), y + rng.uniform(-3, 3), 1.0,
                           rng.uniform(0.6, 0.9), 2.4, "dust", L_LOW, vz=6, grow=6,
                           drag=2, alpha=0.55))

    def boots_dust(self, x: float, y: float, n: int = 1) -> None:
        """Infantry boarding / leaving a landed transport: small dust puffs."""
        rng = self.rng
        for _ in range(max(1, min(8, n))):
            self._add(Particle("puff", x + rng.uniform(-10, 10), y + rng.uniform(-8, 8), 0.5,
                               rng.uniform(0.4, 0.7), 1.6, "dust", L_LOW, vz=5, grow=4,
                               drag=2, alpha=0.5))

    def heal_pulse(self, x: float, y: float) -> None:
        """A MedVehicle's patient gets a dose: a soft green glow and a small
        green cross rising from it (section 15)."""
        rng = self.rng
        self._add(Particle("glow", x, y, 7.0, 0.5, 10, "heal", L_GLOW))
        p = Particle("cross", x + rng.uniform(-3, 3), y, 12.0, 0.9, 3.0, "heal", L_GLOW,
                     vz=16.0, drag=0.8)
        self._add(p)

    def rad_motes(self, x: float, y: float, n: int = 1, spread: float = 8.0) -> None:
        """Radiation (section 46): small yellow-green motes drifting up from
        a unit in a zone, a crate or the reactor."""
        rng = self.rng
        for _ in range(n):
            self._add(Particle("glow", x + rng.uniform(-spread, spread),
                               y + rng.uniform(-spread, spread) * 0.6, rng.uniform(2.0, 8.0),
                               rng.uniform(0.5, 0.9), rng.choice((3, 4)), "rad", L_GLOW,
                               vx=rng.uniform(-3, 3), vy=rng.uniform(-2, 2),
                               vz=rng.uniform(8, 16), drag=0.5))

    def uranium_flash(self, x: float, y: float, z: float = 6.0, big: bool = False) -> None:
        """A uranium load taken / delivered: a green glow, a ring, motes."""
        self._add(Particle("glow", x, y, z, 0.7 if big else 0.5, 26 if big else 14, "rad",
                           L_GLOW))
        self._add(Particle("ring", x, y, 0.5, 0.7 if big else 0.5, 4.0, "white", L_GROUND,
                           grow=110.0 if big else 50.0))
        self.rad_motes(x, y, 6 if big else 3, 14.0 if big else 6.0)

    def med_ready(self, x: float, y: float) -> None:
        """A Patrol Jeep becomes a MedVehicle: a green flash and ring."""
        self._add(Particle("glow", x, y, 10.0, 0.6, 18, "heal", L_GLOW))
        self._add(Particle("ring", x, y, 0.5, 0.6, 4.0, "white", L_GROUND, grow=70.0))
        self.sparks(x, y, 12.0, 5, 40, 0.4)

    def oil_fireball(self, x: float, y: float, radius: float = 80.0) -> None:
        """A loaded oil harvester exploding: a white flash, a huge rolling
        fireball of burning crude, a dust shockwave the size of the blast,
        burning debris arcing out, a black oil-smoke column, a wide scorch
        mark and a screen shake."""
        rng = self.rng
        radius = max(24.0, radius)
        self._recent_blasts.append((x, y, self.time))
        self._add(Particle("glow", x, y, 8.0, 0.3, int(min(48, radius * 0.55)), "white",
                           L_GLOW))
        self._add(Particle("glow", x, y, 14.0, 1.1, int(min(46, radius * 0.5)), "fire",
                           L_GLOW))
        self._add(Particle("ring", x, y, 0.0, 0.5, 5.0, "white", L_GROUND,
                           grow=radius * 2.0 / 0.5))
        self._add(Particle("ring", x, y, 0.0, 0.8, 4.0, "dust", L_GROUND,
                           grow=radius * 1.6 / 0.8, delay=0.06))
        self.explosion(x, y, "large", 0.0, scorch=False)
        for _ in range(14):                # rolling crude fireball
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(0.25, 0.6) * radius
            self._add(Particle("flame", x + math.cos(a) * 5, y + math.sin(a) * 4,
                               rng.uniform(3, 12), rng.uniform(0.8, 1.4), rng.uniform(8, 13),
                               "fire_y", L_FIRE, vx=math.cos(a) * sp, vy=math.sin(a) * sp * 0.8,
                               vz=rng.uniform(20, 50), grow=5.0, drag=1.8,
                               delay=rng.uniform(0.0, 0.15)))
        for _ in range(9):                 # burning debris (trails of smoke)
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(50, 110) * min(1.6, radius / 80.0)
            p = Particle("debris", x, y, 5.0, 2.0, rng.uniform(1.5, 2.4), "smoke_dark", L_LOW,
                         vx=math.cos(a) * sp, vy=math.sin(a) * sp, vz=rng.uniform(80, 150),
                         gravity=240.0)
            p.trail = 1.0
            self._add(p)
        for k in range(6):                 # black oil smoke column
            self._add(Particle("puff", x + rng.uniform(-5, 5), y + rng.uniform(-5, 5),
                               8.0 + k * 12.0, rng.uniform(3.5, 5.0), 9.0 - k * 0.4,
                               "smoke_dark", L_SMOKE, vx=rng.uniform(2, 8),
                               vy=rng.uniform(-3, 3), vz=rng.uniform(14, 26), grow=8.0,
                               drag=0.4, alpha=0.95, delay=0.2 + k * 0.08))
        self.sparks(x, y, 8.0, 12, 140, 0.6)
        self.add_scorch(x, y, int(radius * 1.6))
        for _ in range(4):                 # burning oil splashes
            a = rng.uniform(0, math.tau)
            r = rng.uniform(0.1, 0.6) * radius
            self.add_fire(x + math.cos(a) * r, y + math.sin(a) * r, rng.uniform(3, 6), 3.4,
                          spread=8)
        self.shake(x, y, 6.0, 0.8)

    def flares(self, x: float, y: float, z: float, vx: float = 0.0, vy: float = 0.0,
               rocket=None) -> None:
        """A gunship fires its decoy flares: four pairs of burning stars, one after the other
        along its path (``vx``, ``vy``), fall away to both sides and trail white smoke;
        the ``rocket`` (x, y) burns out."""
        rng = self.rng
        sp = math.hypot(vx, vy)
        sx, sy = (-vy / sp, vx / sp) if sp > 1.0 else (1.0, 0.0)      # sideways
        for k in range(4):
            d = 0.13 * k
            px, py = x + vx * d, y + vy * d
            self._add(Particle("glow", px, py, z, 0.16, 16, "fire", L_GLOW, delay=d))
            for sgn in (-1, 1):
                v = sgn * rng.uniform(45, 65)
                fx, fy = sx * v + vx * 0.35, sy * v + vy * 0.35
                fall = rng.uniform(10, 18)
                for size, col in ((13, "fire"), (6, "white")):
                    self._add(Particle("glow", px, py, z, 1.5, size, col, L_GLOW, vx=fx, vy=fy,
                                       vz=-fall, delay=d))
                for i in range(6):              # the smoke it leaves behind
                    t = 0.18 * i
                    self._add(Particle("puff", px + fx * t, py + fy * t, z - fall * t, 1.5, 2.2,
                                       "smoke", L_SMOKE, grow=3.0, alpha=0.5, delay=d + t))
        if rocket is not None:
            self._add(Particle("glow", rocket[0], rocket[1], z, 0.3, 14, "fire", L_GLOW))

    def intercept(self, x: float, y: float, z: float, src=None) -> None:
        """Trophy system kill: a white flash and shrapnel where the rocket
        dies, and the interceptor's streak from the launcher."""
        rng = self.rng
        if src is not None:
            p = Particle("tracer", src[0], src[1], src[2], 0.0, 1.0, "spark", L_GLOW)
            d = math.sqrt((x - src[0]) ** 2 + (y - src[1]) ** 2 + (z - src[2]) ** 2)
            if d > 2:
                speed = max(600.0, d / 0.06)
                p.life = d / speed
                p.vx, p.vy, p.vz = ((x - src[0]) / d * speed, (y - src[1]) / d * speed,
                                    (z - src[2]) / d * speed)
                p.ex, p.ey, p.ez = src
                self._add(p)
            self._add(Particle("glow", src[0], src[1], src[2], 0.08, 4, "muzzle", L_GLOW))
        self._add(Particle("glow", x, y, z, 0.07, 18, "white", L_GLOW))
        self._add(Particle("glow", x, y, z, 0.18, 12, "trophy", L_GLOW))
        self._add(Particle("glow", x, y, z, 0.3, 7, "fire", L_GLOW))
        self.sparks(x, y, z, 10, 110, 0.4)
        for _ in range(2):
            self._add(Particle("puff", x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), z,
                               rng.uniform(0.7, 1.1), 2.6, "smoke", L_SMOKE,
                               vx=rng.uniform(-6, 6), vy=rng.uniform(-6, 6), vz=4,
                               grow=5.0, drag=1.6, alpha=0.7))

    def dig_in(self, x: float, y: float, radius: float = 14.0) -> None:
        """Outriggers / spades hitting the ground: a ring of dust."""
        self.rotor_wash(x, y, 8, radius)
        self.sparks(x, y, 3.0, 3, 40, 0.3)

    # -- faction update: fire and the cruise missile ---------------------------
    def flame_stream(self, x: float, y: float, z: float, tx: float, ty: float,
                     tz: float = 4.0, hot: bool = False) -> None:
        """A gout of flame from a nozzle at (x, y, z) to (tx, ty, tz): flame
        blobs racing to the target, growing and curling up."""
        rng = self.rng
        d = math.hypot(tx - x, ty - y)
        if d < 1.0:
            return
        sp = 300.0
        life = max(0.12, d / sp)
        ux, uy = (tx - x) / d, (ty - y) / d
        col = "napalm_y" if hot else "fire_y"
        self._add(Particle("glow", x, y, z, 0.1, 5, "fire", L_GLOW))
        for i in range(10):                # a dense gout, thickening towards the target
            k = rng.uniform(0.85, 1.1)
            p = Particle("flame", x, y, z, life * rng.uniform(0.95, 1.25), 3.0 + i * 0.45, col,
                         L_FIRE, vx=ux * sp * k + rng.uniform(-16, 16),
                         vy=uy * sp * k + rng.uniform(-16, 16),
                         vz=(tz - z) / life + rng.uniform(0, 10), grow=16.0, alpha=0.95,
                         delay=i * 0.02)
            self._add(p)

    def fire_splash(self, x: float, y: float, radius: float = 48.0, hot: bool = False) -> None:
        """A burning oil barrel bursting: a fireball, blobs of burning oil
        flung out in a ring, black smoke and a scorch mark."""
        rng = self.rng
        col = "napalm_y" if hot else "fire_y"
        self._recent_blasts.append((x, y, self.time))
        self._add(Particle("glow", x, y, 6.0, 0.35, 30 if hot else 24,
                           "napalm" if hot else "fire", L_GLOW))
        self._add(Particle("ring", x, y, 0.0, 0.35, 4.0, "white", L_GROUND,
                           grow=radius * 1.4 / 0.35))
        for _ in range(7):                 # fireball
            a = rng.uniform(0, math.tau)
            self._add(Particle("flame", x + math.cos(a) * 4, y + math.sin(a) * 3,
                               rng.uniform(1, 6), rng.uniform(0.5, 0.9), rng.uniform(5, 8),
                               col, L_FIRE, vx=math.cos(a) * 20, vy=math.sin(a) * 14,
                               vz=rng.uniform(18, 34), grow=5.0, drag=2.0))
        for _ in range(14):                # blobs of burning oil
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(0.5, 1.0) * radius * 1.6
            self._add(Particle("flame", x, y, 3.0, rng.uniform(0.6, 0.9), rng.uniform(2.0, 3.2),
                               col, L_FIRE, vx=math.cos(a) * sp, vy=math.sin(a) * sp * 0.8,
                               vz=rng.uniform(40, 80), gravity=200.0, drag=0.6))
        for k in range(4):                 # thick black smoke
            self._add(Particle("puff", x + rng.uniform(-6, 6), y + rng.uniform(-5, 5),
                               6.0 + k * 4.0, rng.uniform(2.2, 3.2), 6.0, "smoke_dark",
                               L_SMOKE, vx=rng.uniform(2, 7), vy=rng.uniform(-3, 3),
                               vz=rng.uniform(12, 20), grow=6.0, drag=0.5, alpha=0.85,
                               delay=0.1 + k * 0.1))
        self.add_scorch(x, y, int(radius * 1.6))

    def smoke_column(self, x: float, y: float, z: float) -> None:
        """One puff of a thick black smoke column (burning oil rig)."""
        rng = self.rng
        # mostly black, some grey so it reads on dark ground too
        self._add(Particle("puff", x, y, z, rng.uniform(3.6, 4.8), rng.uniform(5.0, 7.0),
                           "smoke_dark" if rng.random() < 0.65 else "smoke", L_SMOKE,
                           vx=rng.uniform(4, 10), vy=rng.uniform(-3, 2),
                           vz=rng.uniform(22, 32), grow=9.0, drag=0.25, alpha=1.0))

    def flare_up(self, x: float, y: float, z: float = 6.0, size: float = 1.0,
                 hot: bool = False) -> None:
        """Fire catching: a quick bright whoosh of flames (ignite events)."""
        rng = self.rng
        col = "napalm_y" if hot else "fire_y"
        self._add(Particle("glow", x, y, z, 0.3, int(12 * size + 4), "fire", L_GLOW))
        for _ in range(int(3 + 3 * size)):
            self._add(Particle("flame", x + rng.uniform(-4, 4) * size,
                               y + rng.uniform(-3, 3) * size, z, rng.uniform(0.5, 0.8),
                               rng.uniform(3, 5) * size, col, L_FIRE, vx=rng.uniform(-8, 8),
                               vy=rng.uniform(-6, 6), vz=rng.uniform(24, 44), grow=2.0 * size,
                               drag=1.5))

    def missile_launch(self, x: float, y: float, z: float = 24.0) -> None:
        """Cruise missile leaving the erector: a blinding flash, a column of
        fire and a big cloud of white exhaust rolling over the pad."""
        rng = self.rng
        self._add(Particle("glow", x, y, z, 0.5, 34, "white", L_GLOW))
        self._add(Particle("glow", x, y, z * 0.5, 1.0, 26, "exhaust", L_GLOW))
        for _ in range(6):
            self._add(Particle("flame", x + rng.uniform(-3, 3), y + rng.uniform(-3, 3),
                               rng.uniform(0, z), rng.uniform(0.4, 0.7), rng.uniform(5, 8),
                               "fire_y", L_FIRE, vz=rng.uniform(-10, 30), grow=4.0))
        for i in range(14):                # exhaust cloud rolling out over the ground
            a = math.tau * i / 14 + rng.uniform(-0.2, 0.2)
            sp = rng.uniform(40, 80)
            self._add(Particle("puff", x, y, 2.0, rng.uniform(2.5, 4.0), 6.0, "steam",
                               L_SMOKE, vx=math.cos(a) * sp, vy=math.sin(a) * sp * 0.75,
                               vz=rng.uniform(3, 12), grow=9.0, drag=1.2, alpha=0.8,
                               delay=rng.uniform(0.0, 0.25)))
        for k in range(5):                 # rising column
            self._add(Particle("puff", x + rng.uniform(-3, 3), y + rng.uniform(-3, 3),
                               z + k * 12.0, rng.uniform(3.0, 4.5), 7.0, "steam", L_SMOKE,
                               vx=rng.uniform(2, 6), vy=rng.uniform(-2, 2),
                               vz=rng.uniform(10, 20), grow=7.0, drag=0.4, alpha=0.75,
                               delay=0.05 + k * 0.06))
        for i in range(46):                # the booster's fire keeps pouring onto the pad
            a = rng.uniform(0.0, math.tau)
            sp = rng.uniform(15, 75)
            self._add(Particle("flame", x + rng.uniform(-3, 3), y + rng.uniform(-2, 2),
                               rng.uniform(2, z), rng.uniform(0.3, 0.55), rng.uniform(3, 6),
                               "fire_y", L_FIRE, vx=math.cos(a) * sp, vy=math.sin(a) * sp * 0.6,
                               vz=rng.uniform(-6, 14), grow=9.0, drag=2.0, delay=i * 0.02))
        self.shake(x, y, 3.0, 0.6)

    def missile_blast(self, x: float, y: float, radius: float = 80.0) -> None:
        """Cruise missile impact: white flash, a huge fireball, a fast
        shockwave ring, a dust wall, debris, a towering smoke column, a big
        scorch mark and a strong screen shake."""
        rng = self.rng
        self._recent_blasts.append((x, y, self.time))
        self._add(Particle("glow", x, y, 10.0, 0.4, 48, "white", L_GLOW))
        self._add(Particle("glow", x, y, 16.0, 1.2, 44, "fire", L_GLOW))
        for k in range(2):                 # shockwaves
            self._add(Particle("ring", x, y, 0.0, 0.55 + 0.2 * k, 6.0, "white", L_GROUND,
                               grow=radius * (2.6 - 0.8 * k) / (0.55 + 0.2 * k), delay=0.08 * k))
        self.explosion(x, y, "large", 0.0, scorch=False)
        for _ in range(5):                 # secondary fireballs inside the blast radius
            a = rng.uniform(0, math.tau)
            r = rng.uniform(0.2, 0.7) * radius
            self.explosion(x + math.cos(a) * r, y + math.sin(a) * r * 0.8, "medium",
                           0.0, scorch=False)
        for _ in range(12):                # big fireball blobs
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(20, 50)
            self._add(Particle("flame", x + math.cos(a) * 6, y + math.sin(a) * 5,
                               rng.uniform(4, 16), rng.uniform(0.8, 1.3), rng.uniform(9, 14),
                               "fire_y", L_FIRE, vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(30, 60), grow=6.0, drag=1.6,
                               delay=rng.uniform(0.0, 0.12)))
        for i in range(18):                # dust wall racing outwards
            a = math.tau * i / 18
            self._add(Particle("puff", x + math.cos(a) * 10, y + math.sin(a) * 8, 2.0,
                               rng.uniform(1.4, 2.2), 7.0, "dust", L_LOW,
                               vx=math.cos(a) * radius * 2.2, vy=math.sin(a) * radius * 1.7,
                               vz=rng.uniform(4, 10), grow=10.0, drag=2.2, alpha=0.7))
        for k in range(7):                 # towering smoke column / mushroom
            self._add(Particle("puff", x + rng.uniform(-5, 5), y + rng.uniform(-5, 5),
                               10.0 + k * 14.0, rng.uniform(4.0, 5.5), 10.0 - k * 0.4,
                               "smoke_dark", L_SMOKE, vx=rng.uniform(2, 8),
                               vy=rng.uniform(-3, 3), vz=rng.uniform(16, 30), grow=9.0,
                               drag=0.35, alpha=0.9, delay=0.25 + k * 0.08))
        for _ in range(10):
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(60, 150)
            p = Particle("debris", x, y, 6.0, 2.2, rng.uniform(1.5, 2.6), "smoke_dark", L_LOW,
                         vx=math.cos(a) * sp, vy=math.sin(a) * sp, vz=rng.uniform(90, 170),
                         gravity=240.0)
            p.trail = 1.0 if rng.random() < 0.5 else 0.0
            self._add(p)
        self.sparks(x, y, 10.0, 14, 160, 0.6)
        self.add_scorch(x, y, int(radius * 2.2))
        for _ in range(3):
            a = rng.uniform(0, math.tau)
            r = rng.uniform(0.1, 0.5) * radius
            self.add_fire(x + math.cos(a) * r, y + math.sin(a) * r, rng.uniform(5, 9), 4.0,
                          spread=8)
        self.shake(x, y, 9.0, 1.1)

    # -- screen shake -----------------------------------------------------------
    #: distance (world px) up to which a shake is felt in full, and where it ends
    SHAKE_NEAR = 420.0
    SHAKE_FAR = 1500.0

    def shake(self, x: float, y: float, amplitude: float, duration: float) -> None:
        """Start a screen shake centred at world (x, y)."""
        self.shakes.append([x, y, self.time, max(0.05, duration), amplitude])
        if len(self.shakes) > 8:
            self.shakes.pop(0)

    def shake_offset(self, cx: float, cy: float) -> Tuple[int, int]:
        """Camera offset (px) of the active shakes for a view centred at world
        (cx, cy): strongest near the blast, decaying over its duration."""
        amp = 0.0
        for x, y, t0, dur, a in self.shakes:
            age = self.time - t0
            if age < 0.0 or age >= dur:
                continue
            d = math.hypot(x - cx, y - cy)
            if d >= self.SHAKE_FAR:
                continue
            k = 1.0 if d <= self.SHAKE_NEAR else \
                1.0 - (d - self.SHAKE_NEAR) / (self.SHAKE_FAR - self.SHAKE_NEAR)
            amp = max(amp, a * k * (1.0 - age / dur) ** 1.5)
        if amp < 0.5:
            return (0, 0)
        ph = self.time * 47.0
        return (int(round(math.sin(ph) * amp)), int(round(math.cos(ph * 1.3) * amp * 0.7)))

    # ------------------------------------------------------------------
    # event handling
    # ------------------------------------------------------------------
    def handle(self, event: dict) -> None:
        """Consume one world event (unknown types are ignored)."""
        t = event.get("type")
        try:
            if t == "shot":
                self._on_shot(event)
            elif t == "impact":
                self._on_impact(event)
            elif t == "explosion" and event.get("blast"):
                # a loaded oil harvester goes up (section 13)
                self.oil_fireball(float(event["x"]), float(event["y"]),
                                  float(event.get("radius", 2.5 * 32.0) or 80.0))
            elif t == "explosion" and event.get("troop"):
                pass                # a soldier dies: blood or flames, no fireball (section 131)
            elif t == "explosion":
                z = float(event.get("z", data.HELI_ALTITUDE if event.get("air") else 0.0))
                self.explosion(float(event["x"]), float(event["y"]),
                               event.get("size", "medium"), z, scorch=z < 4)
            elif t == "destroyed":
                self._on_destroyed(event)
            elif t == "salvo":
                x, y = float(event["x"]), float(event["y"])
                ang = math.atan2(float(event["ty"]) - y, float(event["tx"]) - x)
                self.launch_blast(x, y, ang, 1.6)
                self._add(Particle("glow", x + math.cos(ang) * 4, y + math.sin(ang) * 4,
                                   14.0, 0.25, 14, "fire", L_GLOW))
            elif t == "bomb_drop":
                self._add(Particle("puff", float(event["x"]), float(event["y"]),
                                   float(event.get("z", 30.0)), 0.5, 1.6, "smoke", L_SMOKE,
                                   vz=-6, grow=3.0, drag=1.0, alpha=0.45))
            elif t == "med_heal":
                for tid in event.get("targets", ()) or ():
                    e = self._entity(tid)
                    if e is not None:
                        self.heal_pulse(e.x, e.y)
            elif t == "med_vehicle":
                if event.get("active"):
                    self.med_ready(float(event["x"]), float(event["y"]))
            elif t == "unload" and event.get("bailout"):
                # the crew of a wrecked Patrol Jeep scrambles out
                self.boots_dust(float(event["x"]), float(event["y"]),
                                len(event.get("ids", ()) or ()) or 2)
            elif t in ("pickup", "unload") and event.get("infantry"):
                # soldiers jump in / out of a landed transport: a little dust
                self.boots_dust(float(event["x"]), float(event["y"]),
                                int(event.get("count", 1) or 1) if t == "unload" else 1)
            elif t in ("pickup", "unload"):
                self.rotor_wash(float(event["x"]), float(event["y"]), 12, 18.0)
            elif t == "repair_started":
                self.repair_sparks(float(event["x"]), float(event["y"]),
                                   float(event.get("z", 6.0)))
            elif t == "repair_finished":
                self.repair_done(float(event["x"]), float(event["y"]))
            elif t == "hospital_heal":
                # an old hospital heals its holder's infantry (section 46)
                for tid in event.get("targets", ()) or ():
                    e = self._entity(tid)
                    if e is not None:
                        self.heal_pulse(e.x, e.y)
            elif t == "loot_cache":
                self.money_sparkle(float(event["x"]), float(event["y"]), 14.0, 16)
            elif t in ("uranium_loaded", "uranium_delivered"):
                self.uranium_flash(float(event["x"]), float(event["y"]),
                                   big=t == "uranium_delivered")
            elif t == "uranium_dropped":
                x, y = float(event["x"]), float(event["y"])
                self._add(Particle("puff", x, y, 1.0, 0.7, 3.0, "dust", L_LOW, vz=4,
                                   grow=6, drag=2, alpha=0.5))
                self.rad_motes(x, y, 4, 6.0)
            elif t == "uranium_lost":
                self.water_splash(float(event["x"]), float(event["y"]), 0.6)
            elif t == "reloaded" and event.get("ability") in ("bomb", "ammo", "scanner"):
                self.sparks(float(event["x"]), float(event["y"]), float(data.PAD_ALTITUDE),
                            5, 40, 0.4)
            else:
                self._handle_v3(t, event)
        except (KeyError, TypeError, ValueError):
            pass     # malformed event: never crash the renderer

    def _entity(self, eid):
        w = self.world
        if w is None or eid is None:
            return None
        try:
            return w.entities.get(eid)
        except AttributeError:
            return None

    def _handle_v3(self, t: str, ev: dict) -> None:
        """Events of feature update 3 (ARCHITECTURE.md 10.7)."""
        if t == "sold":
            x, y = float(ev["x"]), float(ev["y"])
            if ev.get("kind") == "building":
                self.sell_building(self.pid_factions.get(ev.get("pid"), ""),
                                   ev.get("role", ""), x, y,
                                   self.pid_colors.get(ev.get("pid")))
            else:
                self.money_sparkle(x, y, 6.0, 8)
                self.rotor_wash(x, y, 6, 8.0)
        elif t == "crush":
            a = ev.get("angle")
            self.crush(float(ev["x"]), float(ev["y"]), None if a is None else float(a))
        elif t == "sabotage_started":
            x, y = float(ev["x"]), float(ev["y"])
            self._add(Particle("glow", x, y, 4.0, 0.15, 6, "fire", L_GLOW))
            self.sparks(x, y, 4.0, 4, 40, 0.3)
        elif t == "sabotage":
            b = self._entity(ev.get("building"))
            x, y = (b.x, b.y) if b is not None else (float(ev["x"]), float(ev["y"]))
            self.demolition(x, y)
        elif t == "intercept":
            u = self._entity(ev.get("id"))
            src = (u.x, u.y, getattr(u, "z", 0.0) + 12.0) if u is not None else None
            self.intercept(float(ev["x"]), float(ev["y"]), float(ev.get("z", 8.0)), src)
        elif t == "wreck_salvaged":     # section 132: only a dark spot is left of the hulk
            x, y = float(event["x"]), float(event["y"])
            self.decals = [d for d in self.decals if len(d) > 7 or d[5] is None
                           or math.hypot(d[0] - x, d[1] - y) > 24.0]
            self.add_scorch(x, y, 28)
        elif t == "smoke":              # section 118: a ring of grenades pops
            for k in range(8):
                a = k * math.pi / 4 + 0.3
                gx = float(ev["x"]) + math.cos(a) * float(ev["radius"]) * 0.6
                gy = float(ev["y"]) + math.sin(a) * float(ev["radius"]) * 0.6
                self._add(Particle("glow", gx, gy, 6.0, 0.18, 9, "fire", L_GLOW, delay=0.03 * k))
                self.emit_smoke(gx, gy, 2.0, 6.0, False, 1.6)
        elif t == "flare":
            u = self._entity(ev.get("id"))
            ux, uy, uz = ((u.x, u.y, getattr(u, "z", 40.0)) if u is not None
                          else (float(ev["x"]), float(ev["y"]), float(ev.get("z", 40.0))))
            sp = u.defn.speed if u is not None else 0.0
            ang = getattr(u, "angle", 0.0)
            self.flares(ux, uy, uz, math.cos(ang) * sp, math.sin(ang) * sp,
                        (float(ev["px"]), float(ev["py"])) if "px" in ev else None)
        elif t == "gunship_crash":
            self.explosion(float(ev["x"]), float(ev["y"]), "large", float(ev.get("z", 0.0)))
        elif t == "scanner_drop":
            u = self._entity(ev.get("id"))
            z = getattr(u, "z", data.HELI_ALTITUDE) if u is not None else data.HELI_ALTITUDE
            x, y = (u.x, u.y) if u is not None else (float(ev["x"]), float(ev["y"]))
            self._add(Particle("puff", x, y, float(z) - 4.0, 0.6, 2.0, "smoke", L_SMOKE,
                               vz=-8, grow=4.0, drag=1.0, alpha=0.5))
        elif t == "expired":
            x, y = float(ev["x"]), float(ev["y"])
            self.sparks(x, y, 6.0, 5, 40, 0.4)
            self._add(Particle("puff", x, y, 4.0, 1.0, 2.5, "smoke", L_SMOKE, vz=8,
                               grow=4.0, drag=1.0, alpha=0.6))
        elif t == "fortify":
            x, y = float(ev["x"]), float(ev["y"])
            st = ev.get("state", "")
            if st == "fortified":
                self.dig_in(x, y, 16.0)
            elif st in ("deploying", "undeploying"):
                self._add(Particle("puff", x, y, 6.0, 0.6, 2.0, "steam", L_SMOKE, vz=10,
                                   grow=5.0, drag=1.5, alpha=0.5))
            else:
                self.rotor_wash(x, y, 5, 10.0)
        elif t == "landed":
            if ev.get("field"):
                # a transport touching down in the open: a big dust ring
                self.rotor_wash(float(ev["x"]), float(ev["y"]), 18, 26.0)
                self._add(Particle("ring", float(ev["x"]), float(ev["y"]), 0.0, 0.5, 4.0,
                                   "dust", L_GROUND, grow=60.0))
            else:
                self.rotor_wash(float(ev["x"]), float(ev["y"]), 10, 16.0)
        elif t == "field_repaired":
            u = self._entity(ev.get("unit"))
            x, y = (u.x, u.y) if u is not None else (float(ev["x"]), float(ev["y"]))
            self.repair_done(x, y)
        elif t == "building_repaired":
            x, y = float(ev["x"]), float(ev["y"])
            self._add(Particle("glow", x, y, 12.0, 0.5, 20, "heal", L_GLOW))
            self.sparks(x, y, 14.0, 8, 50, 0.5)
        elif t == "building_toggled":
            b = self._entity(ev.get("id"))
            if b is not None:
                if ev.get("enabled"):
                    self.sparks(b.x, b.y, 10.0, 5, 45, 0.35)
                else:
                    self.emit_smoke(b.x, b.y, 10.0, 3.0, True, 1.4)
        else:
            self._handle_v4(t, ev)

    def _napalm(self, pid) -> bool:
        """Does player ``pid`` burn with napalm (hotter fire visuals)?"""
        w = self.world
        fn = getattr(w, "fire_factor", None) if w is not None else None
        if fn is None or pid is None:
            return False
        try:
            return float(fn(pid, "fire_damage_mult")) > 1.01
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return False

    def _handle_v4(self, t: str, ev: dict) -> None:
        """Events of the faction update (ARCHITECTURE.md 11.7)."""
        if t == "ignite":
            if ev.get("kind") != "patch":      # patches flicker up all the time
                self.flare_up(float(ev["x"]), float(ev["y"]), 4.0, 1.2,
                              self._napalm(ev.get("pid")))
        elif t == "barrel_impact":
            self.fire_splash(float(ev["x"]), float(ev["y"]), float(ev.get("radius", 48.0)),
                             self._napalm(ev.get("pid")))
        elif t == "rig_burning":
            x, y = float(ev["x"]), float(ev["y"])
            self.explosion(x, y, "small", 8.0, scorch=False)
            self.flare_up(x, y, 14.0, 2.0, self._napalm(ev.get("by")))
        elif t == "rig_extinguished":
            x, y = float(ev["x"]), float(ev["y"])
            for _ in range(4):
                self.emit_smoke(x + self.rng.uniform(-10, 10), y + self.rng.uniform(-8, 8),
                                10.0, 4.0, False, 2.4)
        elif t == "missile_launched":
            self.missile_launch(float(ev["x"]) + MISSILE_RAIL[0], float(ev["y"]) + MISSILE_RAIL[1])
        elif t == "missile_impact":
            self.missile_blast(float(ev["x"]), float(ev["y"]), float(ev.get("radius", 80.0)))
        elif t == "missile_ready":
            x, y = float(ev["x"]), float(ev["y"])
            self.sparks(x, y, 20.0, 5, 30, 0.4)
        elif isinstance(t, str) and t.startswith("bridge_"):
            self._handle_bridge(t, ev)

    def _target_z(self, event: dict) -> float:
        if "tz" in event:
            return float(event["tz"])
        w = self.world
        if w is None:
            return 0.0
        tx, ty = float(event["tx"]), float(event["ty"])
        try:
            for e in w.entities.values():
                if getattr(e, "z", 0.0) > 4 and abs(e.x - tx) < 24 and abs(e.y - ty) < 24:
                    return float(e.z)
        except AttributeError:
            pass
        return 0.0

    def _on_shot(self, ev: dict) -> None:
        # the muzzle of a tower / gun on a plateau keeps its full lift (only
        # an aircraft's shots fade toward the flat cruise-height lift)
        air = float(ev.get("z", 0.0)) > AIR_FADE_Z
        prev = self.set_source_air(None if air else False)
        try:
            self._on_shot_fx(ev)
        finally:
            self.set_source_air(prev)

    def _on_shot_fx(self, ev: dict) -> None:
        x, y = float(ev["x"]), float(ev["y"])
        tx, ty = float(ev["tx"]), float(ev["ty"])
        z = float(ev.get("z", 0.0))
        wid = ev.get("weapon", "")
        fwd, h, rad = _MUZZLE.get(wid, (8.0, 8.0, 4))
        ang = math.atan2(ty - y, tx - x)
        ship = self._entity(ev.get("id")) if wid in _CORVETTE_GUNS else None
        if ship is not None and getattr(ship, "role", "") == "corvette":
            # the long ship's gun stands on the bow, its module on the stern (section 112)
            along, fwd, h = _CORVETTE_GUNS[wid]
            hull_a = float(getattr(ship, "angle", ang))
            x, y = x + math.cos(hull_a) * along, y + math.sin(hull_a) * along
        mx, my = x + math.cos(ang) * fwd, y + math.sin(ang) * fwd
        mz = z + h
        if rad > 0:
            self.muzzle_flash(mx, my, mz, ang, rad)
        w = data.WEAPONS.get(wid)
        if w is None:
            return
        if w.projectile == "flame":
            self.flame_stream(mx, my, mz, tx, ty, self._target_z(ev) + 4.0,
                              self._napalm(ev.get("owner", ev.get("pid"))))
            return
        if w.projectile == "barrel":
            # the arm slams into its stop: the truck rocks, dust flies
            self._add(Particle("puff", x, y, 2.0, 0.8, 3.0, "dust", L_LOW, vz=6, grow=7,
                               drag=2.0, alpha=0.6))
            self.sparks(mx, my, mz, 3, 30, 0.3)
            return
        if wid == "sniper_rifle":
            # one heavy round: a long bright trail and a puff of smoke
            tz = self._target_z(ev) + 4.0
            p = Particle("trail", tx, ty, tz, 0.22, 1.0, "white", L_GLOW)
            p.ex, p.ey, p.ez = mx, my, mz
            self._add(p)
            if self._lift_override is None and self._map_levels() is not None:
                p.lift = self._lift_at(tx, ty, tz)      # (the target end)
            self.tracer(mx, my, mz, tx, ty, tz, w.projectile_speed)
            self._add(Particle("puff", mx, my, mz, 0.8, 1.6, "smoke", L_SMOKE,
                               vx=math.cos(ang) * 10, vy=math.sin(ang) * 10, vz=4,
                               grow=4.0, drag=1.5, alpha=0.5))
            return
        if w.projectile == "shell":
            shooter = self._entity(ev.get("id"))
            if shooter is not None and getattr(shooter, "fortify_state", "") == "fortified":
                # dug-in gun: heavier blast and dust thrown up around the spades
                self._add(Particle("glow", mx, my, mz, 0.12, rad + 5, "fire", L_GLOW))
                self.launch_blast(mx, my, ang + math.pi, 0.7)
                self.rotor_wash(x, y, 6, 12.0)
        if w.projectile == "bullet":
            tz = self._target_z(ev)
            jit = self.rng.uniform(-2.5, 2.5)
            self.tracer(mx, my, mz, tx + jit, ty + jit, tz + (4.0 if tz < 4 else 0.0),
                        w.projectile_speed)
            if w.burst > 1 or wid in ("hq_machine_cannon", "ifv_cannon", "boat_cannon"):
                self.tracer(mx, my, mz, tx - jit, ty + jit * 0.5, tz + 3.0, w.projectile_speed)
        elif wid == "salvo_rocket":
            self.launch_blast(mx, my, ang, 0.8)
            self.rocket_ignition(mx, my, mz, ang, ROCKET_JET[wid])
        elif w.projectile == "rocket":
            up = w.boost > 0.0 or (ship is not None and wid.startswith("tank_rocket"))
            back = 0.0 if up else fwd * 0.4
            self.rocket_ignition(x - math.cos(ang) * back, y - math.sin(ang) * back, mz, ang,
                                 ROCKET_JET.get(wid, 0.75), up)

    def _on_impact(self, ev: dict) -> None:
        x, y = float(ev["x"]), float(ev["y"])
        z = float(ev.get("z", 0.0))
        wh = ev.get("warhead", "mg")
        rng = self.rng
        if wh == "flak":
            if z > 4:
                return     # air bursts come from the vanished flak projectile
            self.air_burst(x, y, 4.0)
            return
        if wh in ("mg", "autocannon", "ap") and z < 4 and self._wet(x, y):
            # bullets into the water: small spray, no sparks / dust
            for _ in range(1 if wh == "mg" else 2):
                self._add(Particle("puff", x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), 1.0,
                                   rng.uniform(0.3, 0.5), 1.2, "steam", L_LOW,
                                   vz=rng.uniform(25, 45), gravity=120.0, grow=2.0,
                                   drag=1.0, alpha=0.7))
            return
        if wh == "mg":
            self.sparks(x, y, z + 2, 2, 40, 0.2)
            if z < 4:
                self._add(Particle("puff", x, y, 1.0, 0.45, 1.6, "dust", L_LOW,
                                   vz=8, grow=4, drag=2, alpha=0.5))
            return
        if wh in ("autocannon", "ap"):
            self._add(Particle("glow", x, y, z + 2, 0.09, 4, "fire", L_GLOW))
            self.sparks(x, y, z + 2, 3, 60, 0.25)
            if z < 4:
                self._add(Particle("puff", x, y, 1.0, 0.6, 2.2, "dust", L_LOW,
                                   vz=10, grow=5, drag=2, alpha=0.55))
            return
        if wh in ("cannon", "shellcannon"):
            self.explosion(x, y, "small", z, scorch=z < 4)
            for _ in range(3):
                self._add(Particle("puff", x + rng.uniform(-3, 3), y + rng.uniform(-3, 3), 1.0,
                                   rng.uniform(0.8, 1.2), 3.0, "dust", L_LOW,
                                   vx=rng.uniform(-10, 10), vy=rng.uniform(-10, 10),
                                   vz=rng.uniform(15, 30), grow=5, drag=1.5, alpha=0.6))
            return
        if wh == "rocket":
            self.explosion(x, y, "small", z, scorch=z < 4)
            return
        if wh == "he":
            self.he_blast(x, y, z)
            return
        if wh == "bomb":
            self.bomb_blast(x, y)
            return
        if wh == "flame":
            self._add(Particle("glow", x, y, z + 3, 0.12, 6, "fire", L_GLOW))
            if rng.random() < 0.5:
                self.emit_flame(x, y, z + 2, 2.4)
            return
        if wh in ("fire", "firebomb", "missile"):
            return      # the splash / blast comes with barrel_impact / missile_impact
        if wh == "ram" or ev.get("ram"):
            self.ram_hit(x, y)
            return
        self.sparks(x, y, z + 2, 3, 50, 0.25)

    def _on_destroyed(self, ev: dict) -> None:
        x, y = float(ev["x"]), float(ev["y"])
        role = ev.get("role", "")
        kind = ev.get("kind", "unit")
        rng = self.rng
        recent = any(abs(bx - x) < 20 and abs(by - y) < 20 and self.time - bt < 0.25
                     for bx, by, bt in self._recent_blasts)
        if kind == "building":
            w, h = 2, 2
            for f in data.FACTION_IDS:
                if (f, role) in data.BUILDINGS:
                    w, h = data.BUILDINGS[(f, role)].footprint
                    break
            if not recent:
                self.explosion(x, y, "large")
            for _ in range(max(2, w * h // 2)):
                ox = rng.uniform(-w, w) * TILE * 0.35
                oy = rng.uniform(-h, h) * TILE * 0.35
                self.explosion(x + ox, y + oy, "medium", scorch=False)
                self.add_fire(x + ox, y + oy, rng.uniform(6, 12), 4.0, spread=6)
            self.add_scorch(x, y, int(max(w, h) * TILE * 1.15))
            return
        udef = None
        for f in data.FACTION_IDS:
            udef = data.UNITS.get((f, role))
            if udef:
                break
        if udef is not None and udef.category == "infantry":
            self._add(Particle("puff", x, y, 2.0, 0.8, 2.5, "dust", L_LOW, vz=6, grow=4,
                               drag=2, alpha=0.5))
            if ev.get("burnt") and float(ev.get("z", 0.0) or 0.0) < 4.0 and not self._wet(x, y):
                self.burning_soldier(ev, x, y, role)
            elif not any(abs(cx - x) < 2 and abs(cy - y) < 2 for cx, cy, _t in self._crushed):
                self.blood(x, y, float(ev.get("z", 0.0) or 0.0))
            return
        faction = self.pid_factions.get(ev.get("pid"))
        z = float(ev.get("z", data.HELI_ALTITUDE if udef is not None and udef.flying else 0.0))
        if udef is not None and (udef.flying or z > 4):
            # a downed helicopter (or the vehicle it carried) falls and crashes
            if not recent:
                self.explosion(x, y, "medium", z, scorch=False)
            big = udef.radius >= 16 or not udef.flying
            p = Particle("faller", x, y, z, 3.0, 3.5 if big else 2.5, "smoke_dark", L_LOW,
                         vx=rng.uniform(-20, 20), vy=rng.uniform(-10, 20), vz=10,
                         gravity=120)
            p.ex = 1.0 if faction else 0.0
            p.color = faction or ""
            p.tag = role
            p.trail = 1.0
            self._add(p)
            return
        if not recent:
            self.explosion(x, y, "medium" if role not in ("heavy", "harvester") else "large")
        if faction:
            self.add_wreck(faction, role, x, y, float(ev.get("angle", rng.uniform(0, math.tau))))
        self.add_fire(x, y, rng.uniform(8, 14), 3.5 if role in ("heavy", "harvester") else 2.6)
        if ev.get("burnt"):         # killed by flames: it burns all over, for longer
            for _ in range(2):
                self.add_fire(x + rng.uniform(-9, 9), y + rng.uniform(-7, 7),
                              rng.uniform(12, 20), rng.uniform(2.8, 3.8), spread=6)

    # ------------------------------------------------------------------
    # projectile tracking (rocket trails, flak air bursts)
    # ------------------------------------------------------------------
    #: shells flying further than this (px) are artillery strikes (marks)
    ARTILLERY_RANGE = 9.5 * TILE

    def track_projectiles(self, projectiles) -> None:
        """Called by the view every frame with ``world.projectiles``.

        Emits rocket smoke trails / faint shell trails and spawns flak air
        bursts where flak projectiles vanish in the air.
        """
        seen = set()
        tracked = self._tracked
        m = self._map_levels()
        for p in projectiles:
            if not getattr(p, "alive", True):
                continue
            # trail puffs share the projectile's drawn (interpolated) lift
            self._lift_override = (projectile_lift(m, p, shooter_air(self.world, p))
                                   if m is not None else None)
            pid = id(p)
            seen.add(pid)
            kind = getattr(p, "kind", "bullet")
            z = float(getattr(p, "z", 0.0))
            rec = tracked.get(pid)
            shx, shy = launch_shift(self.world, p) if kind in ("rocket", "missile") else (0.0, 0.0)
            px, py = p.x + shx, p.y + shy
            if rec is None:
                tracked[pid] = [p, px, py, z, kind, z]
                if kind == "missile" and 0.0 < getattr(p, "travelled", 0.0) < BOOST_PX:
                    # the stream starts on the rail, not where it is first seen
                    tracked[pid][1:3] = [p.sx + MISSILE_RAIL[0], p.sy + MISSILE_RAIL[1]]
                    tracked[pid][5] = p.sz
                continue
            rec_x, rec_y = rec[1], rec[2]
            rec[3] = z
            if kind == "rocket":
                self._rocket_stream(p, rec, z, px, py)
            elif kind == "shell":
                d = math.hypot(p.x - rec_x, p.y - rec_y)
                if d >= 9.0:
                    if getattr(p, "total", 0.0) > self.ARTILLERY_RANGE:
                        # long-range strike (into a sniper's mark): a heavier trail
                        self._add(Particle("puff", p.x, p.y, z, 0.9, 1.8, "smoke", L_SMOKE,
                                           vz=2.0, grow=4.0, drag=0.8, alpha=0.5))
                    else:
                        self._add(Particle("puff", p.x, p.y, z, 0.35, 1.0, "steam", L_SMOKE,
                                           grow=3.0, alpha=0.35))
                    rec[1], rec[2] = p.x, p.y
            elif kind == "barrel":
                d = math.hypot(p.x - rec_x, p.y - rec_y)
                if d >= 6.0:         # the burning barrel trails fire and black smoke
                    rng = self.rng
                    self._add(Particle("flame", p.x, p.y, z + 2.0, rng.uniform(0.25, 0.4),
                                       rng.uniform(2.0, 2.8), "fire_y", L_FIRE,
                                       vz=rng.uniform(4, 12), grow=1.0))
                    self._add(Particle("puff", p.x, p.y, z + 3.0, rng.uniform(0.9, 1.3), 2.0,
                                       "smoke_dark", L_SMOKE, vz=rng.uniform(4, 9), grow=4.5,
                                       drag=0.8, alpha=0.6))
                    rec[1], rec[2] = p.x, p.y
            elif kind == "missile":
                d = math.hypot(px - rec_x, py - rec_y)
                if d >= 6.0:         # long, dense exhaust trail (interpolated: it is fast)
                    rng = self.rng
                    n = min(28, int(d / 6.0))
                    z0 = rec[5] if len(rec) > 5 else z
                    burn = getattr(p, "travelled", 0.0) < 3.0 * BOOST_PX
                    for i in range(n):
                        f = (i + 1) / n
                        if burn:           # a stream of fire while the booster burns
                            self._add(Particle(
                                "flame", rec_x + (px - rec_x) * f, rec_y + (py - rec_y) * f,
                                z0 + (z - z0) * f, rng.uniform(0.3, 0.5), 5.0, "fire_y", L_FIRE,
                                vx=rng.uniform(-8, 8), vy=rng.uniform(-8, 8), vz=-6.0, grow=7.0))
                        self._add(Particle("puff", rec_x + (px - rec_x) * f,
                                           rec_y + (py - rec_y) * f, z0 + (z - z0) * f,
                                           rng.uniform(1.6, 3.2), rng.uniform(3.4, 4.8), "steam", L_SMOKE,
                                           vz=rng.uniform(1, 4), grow=6.0, drag=0.8,
                                           alpha=0.7))
                    rec[1], rec[2] = px, py
                if len(rec) > 5:
                    rec[5] = z
                else:
                    rec.append(z)
            elif kind == "flame":
                d = math.hypot(p.x - rec_x, p.y - rec_y)
                if d >= 10.0:
                    self._add(Particle("flame", p.x, p.y, z, 0.25, 2.2, "fire_y", L_FIRE,
                                       vz=self.rng.uniform(6, 14), grow=4.0))
                    rec[1], rec[2] = p.x, p.y
            else:
                rec[1], rec[2] = p.x, p.y
        self._lift_override = None
        for pid in [k for k in tracked if k not in seen]:
            rec = tracked.pop(pid)
            proj = rec[0]
            if rec[4] == "flak" and rec[3] > 4:
                self.air_burst(proj.x, proj.y, rec[3])

    # ------------------------------------------------------------------
    # update + draw
    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        """Advance all particles, fires and decals by ``dt`` seconds."""
        if dt <= 0:
            return
        self.time += dt
        now = self.time
        rng = self.rng
        # fires
        alive_fires = []
        for f in self.fires:
            if f.until <= now:
                continue
            alive_fires.append(f)
            remaining = f.until - now
            strength = min(1.0, remaining / 3.0)
            f.acc += dt * 14 * strength
            while f.acc >= 1.0:
                f.acc -= 1.0
                self.emit_flame(f.x + rng.uniform(-f.spread, f.spread),
                                f.y + rng.uniform(-f.spread, f.spread) * 0.6, f.z,
                                f.size * (0.6 + 0.4 * strength))
            f.smoke_acc += dt * 3.5
            while f.smoke_acc >= 1.0:
                f.smoke_acc -= 1.0
                self.emit_smoke(f.x, f.y, f.z + 4, f.size * 1.2, True, 2.6)
        self.fires = alive_fires
        if self.burners:
            self._update_burners(dt)
        # particles
        keep = []
        for p in self.particles:
            p.age += dt
            if p.age < p.delay:
                keep.append(p)
                continue
            if p.age >= p.life + p.delay:
                if p.kind == "faller":
                    self._land_faller(p)
                continue
            kind = p.kind
            if p.drag:
                f = max(0.0, 1.0 - p.drag * dt)
                p.vx *= f
                p.vy *= f
                if kind != "debris":
                    p.vz *= f
            p.vz -= p.gravity * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.z += p.vz * dt
            if p.grow:
                p.size = max(0.5, p.size + p.grow * dt)
            if kind in ("debris", "faller", "spark", "drop") and p.z <= 0.0:
                if kind == "faller":
                    self._land_faller(p)
                    continue
                if kind == "debris" and abs(p.vz) > 30:
                    p.z = 0.0
                    p.vz = -p.vz * 0.3
                    p.vx *= 0.5
                    p.vy *= 0.5
                else:
                    p.z = 0.0
                    p.vx = p.vy = p.vz = 0.0
                    p.gravity = 0.0
                    if kind == "spark":
                        continue
            if p.trail and kind in ("debris", "faller"):
                p.trail += dt
                if p.trail > 1.035:
                    p.trail = 1.0
                    big = kind == "faller"
                    self._add(Particle("puff", p.x, p.y, p.z, 1.2 if big else 0.6,
                                       3.0 if big else 1.2, "smoke_dark", L_SMOKE, vz=4,
                                       grow=6 if big else 5, drag=1, alpha=0.6 if big else 0.45))
            keep.append(p)
        self.particles = keep
        if self.sinkers:
            self.sinkers = [sk for sk in self.sinkers if now - sk[3] < sk[4]]
        if self.shakes:
            self.shakes = [sh for sh in self.shakes if now - sh[2] < sh[3]]
        # decals (wreck expiry)
        if self.decals:
            self.decals = [d for d in self.decals if d[5] is None or d[5] > now]
        if self._crushed:
            self._crushed = [c for c in self._crushed if now - c[2] < 0.3]
        if self._recent_blasts:
            self._recent_blasts = [b for b in self._recent_blasts if now - b[2] < 0.5]

    def _land_faller(self, p: Particle) -> None:
        role = p.tag or "light_heli"
        heavy = p.size >= 3.0
        self.explosion(p.x, p.y, "large" if heavy else "medium", 0.0)
        if p.color and p.color in data.FACTIONS and (p.color, role) in data.UNITS:
            self.add_wreck(p.color, role, p.x, p.y, self.rng.uniform(0, math.tau))
        self.add_fire(p.x, p.y, self.rng.uniform(6, 10), 3.6 if heavy else 3.0)

    def draw_decals(self, surf: pygame.Surface, cam_x: float, cam_y: float,
                    view_rect: pygame.Rect) -> None:
        """Ground decals (scorch marks, burnt wrecks); call right after terrain."""
        if not self.decals:
            return
        ox = view_rect.x - cam_x
        oy = view_rect.y - cam_y
        vx0, vy0, vx1, vy1 = view_rect.left, view_rect.top, view_rect.right, view_rect.bottom
        now = self.time
        old_clip = surf.get_clip()
        surf.set_clip(view_rect)
        for d in self.decals:
            img = d[2]
            px = int(d[0] + ox + d[3])
            py = int(d[1] + oy + d[4])
            w, h = img.get_size()
            if px > vx1 or py > vy1 or px + w < vx0 or py + h < vy0:
                continue
            if d[5] is not None and not d[6] and d[5] - now < 4.0:
                d[6] = True
                img = d[2] = img.copy()         # (stains share their pictures)
            if d[6]:
                img.set_alpha(max(0, int(255 * (d[5] - now) / 4.0)))
            surf.blit(img, (px, py))
        surf.set_clip(old_clip)

    def _draw_sinkers(self, surf, ox: float, oy: float) -> None:
        """Sold buildings sliding down into the ground, fading out; fallen
        bridge decks (entries with a 7th ``drop`` px) dropping into the water."""
        for sk in self.sinkers:
            img, x, y, t0, dur, _w = sk[:6]
            k = max(0.0, min(1.0, (self.time - t0) / dur))
            if len(sk) > 6:
                img.set_alpha(int(255 * (1.0 - k) ** 1.5))
                jitter = int(round(math.sin(self.time * 50.0 + t0) * 2.0 * (1.0 - k)))
                surf.blit(img, (int(x + ox) + jitter, int(y + oy + sk[6] * k * k)))
                continue
            h = img.get_height()
            off = int(h * 0.75 * k * k)
            if h - off <= 0:
                continue
            img.set_alpha(int(255 * (1.0 - k) ** 0.6))
            jitter = int(round(math.sin(self.time * 60.0 + t0) * (1.0 - k)))
            surf.blit(img, (int(x + ox) + jitter, int(y + oy) + off),
                      pygame.Rect(0, 0, img.get_width(), h - off))

    def draw(self, surf: pygame.Surface, cam_x: float, cam_y: float,
             view_rect: pygame.Rect) -> None:
        """Draw all live particles (after units, before fog)."""
        if self.burners:
            old_clip = surf.get_clip()
            surf.set_clip(view_rect)
            self._draw_burners(surf, view_rect.x - cam_x, view_rect.y - cam_y)
            surf.set_clip(old_clip)
        if self.sinkers:
            old_clip = surf.get_clip()
            surf.set_clip(view_rect)
            self._draw_sinkers(surf, view_rect.x - cam_x, view_rect.y - cam_y)
            surf.set_clip(old_clip)
        if not self.particles:
            return
        ox = view_rect.x - cam_x
        oy = view_rect.y - cam_y
        x0, y0 = view_rect.left - 48, view_rect.top - 48
        x1, y1 = view_rect.right + 48, view_rect.bottom + 48
        old_clip = surf.get_clip()
        surf.set_clip(view_rect)
        buckets: List[List[Particle]] = [[], [], [], [], []]
        for p in self.particles:
            if p.age < p.delay:
                continue
            sx = p.x + ox
            sy = p.y - p.z * K + oy - p.lift
            if sx < x0 or sx > x1 or sy < y0 or sy > y1:
                continue
            buckets[p.layer].append(p)
        blit = surf.blit
        add = pygame.BLEND_RGB_ADD
        for layer in buckets:
            for p in layer:
                t = (p.age - p.delay) / p.life if p.life > 0 else 1.0
                sx = p.x + ox
                lift = p.lift
                if p.elift != lift and p.kind == "tracer":
                    lift += int((p.elift - lift) * min(1.0, t))
                sy = p.y - p.z * K + oy - lift
                kind = p.kind
                if kind == "puff":
                    r = max(1, min(40, int(p.size)))
                    lvl = int(8 * p.alpha * (1.0 - t) ** 0.8 + 0.5)
                    if lvl > 0:
                        img = self._puff(r, p.color, min(8, lvl))
                        blit(img, (sx - r - 1, sy - r - 1))
                elif kind == "flame":
                    seq = (_NAPALM_SEQ if p.color == "napalm_y" else _FLAME_SEQ)[
                        0 if t < 0.22 else 1 if t < 0.5 else 2 if t < 0.68 else 3]
                    r = max(1, min(30, int(p.size)))
                    lvl = int(8 * p.alpha * (1.0 - t) ** 0.7 + 0.5)
                    img = self._puff(r, seq, max(1, min(8, lvl)))
                    blit(img, (sx - r - 1, sy - r - 1))
                elif kind == "glow":
                    r = max(1, min(48, int(p.size * (1.0 - 0.3 * t))))
                    lvl = max(1, int(8 * (1.0 - t)))
                    img = self._glow(r, p.color, lvl)
                    blit(img, (sx - r, sy - r), special_flags=add)
                elif kind == "streak":
                    ln = p.size * (1.0 - t)
                    pygame.draw.line(surf, (255, 236, 170), (sx, sy),
                                     (sx + p.ex * ln, sy + p.ey * ln), 2)
                elif kind == "tracer":
                    # line from the current position back along the path
                    bx = p.x - p.vx * 0.012
                    by = p.y - p.vy * 0.012
                    bz = p.z - p.vz * 0.012
                    # never draw behind the muzzle
                    if (bx - p.ex) * p.vx + (by - p.ey) * p.vy < 0:
                        bx, by, bz = p.ex, p.ey, p.ez
                    tx, ty = bx + ox, by - bz * K + oy - lift
                    pygame.draw.line(surf, (150, 110, 40), (tx, ty), (sx, sy), 3)
                    pygame.draw.line(surf, (255, 240, 170), (tx, ty), (sx, sy), 1)
                elif kind == "spark":
                    c = 255 - int(120 * t)
                    surf.fill((c, int(c * 0.85), int(c * 0.5)), (int(sx), int(sy), 1, 1))
                elif kind == "trail":
                    # fading straight trail of a high-velocity round (sniper)
                    if t < 0.9:
                        ex, ey = p.ex + ox, p.ey - p.ez * K + oy - p.elift
                        if t < 0.3:
                            pygame.draw.line(surf, (205, 200, 170), (ex, ey), (sx, sy), 3)
                            pygame.draw.line(surf, (255, 255, 240), (ex, ey), (sx, sy), 1)
                        else:       # thin smoke line, fading into the ground tone
                            k = (t - 0.3) / 0.6
                            pygame.draw.line(surf, (int(225 - 85 * k), int(222 - 90 * k),
                                                    int(205 - 95 * k)), (ex, ey), (sx, sy), 1)
                elif kind == "bolt":
                    # jagged electric discharge from (x, y, z) to (ex, ey, ez)
                    ex, ey = p.ex + ox, p.ey - p.ez * K + oy - p.elift
                    mx_ = (sx + ex) / 2 + self.rng.uniform(-3, 3)
                    my_ = (sy + ey) / 2 + self.rng.uniform(-3, 3)
                    pygame.draw.lines(surf, (120, 170, 255), False,
                                      [(sx, sy), (mx_, my_), (ex, ey)], 2)
                    pygame.draw.lines(surf, (235, 245, 255), False,
                                      [(sx, sy), (mx_, my_), (ex, ey)], 1)
                elif kind == "ring":
                    r = max(2, min(96, int(p.size)))
                    lvl = max(1, int(8 * (1.0 - t)))
                    img = self._ring(r, lvl)
                    blit(img, (sx - r - 2, sy - r - 2))
                elif kind == "cross":
                    # small rising green cross (MedVehicle heal)
                    a = max(1, int(p.size))
                    k = max(0.0, 1.0 - t)
                    col = (int(60 + 90 * k), int(120 + 135 * k), int(70 + 100 * k))
                    ix, iy = int(sx), int(sy)
                    if k > 0.15:
                        pygame.draw.rect(surf, (18, 50, 26), (ix - a - 1, iy - 1, 2 * a + 3, 3))
                        pygame.draw.rect(surf, (18, 50, 26), (ix - 1, iy - a - 1, 3, 2 * a + 3))
                    pygame.draw.line(surf, col, (ix - a, iy), (ix + a, iy), 1)
                    pygame.draw.line(surf, col, (ix, iy - a), (ix, iy + a), 1)
                elif kind == "drop":
                    s = max(1, int(p.size))
                    surf.fill((128, 10, 9) if s > 1 else (156, 18, 15), (int(sx), int(sy), s, s))
                elif kind in ("debris", "faller"):
                    s = max(1, int(p.size))
                    surf.fill((44, 38, 32), (int(sx) - s // 2, int(sy) - s // 2, s, s))
                    if kind == "faller":
                        self._draw_glowing_core(surf, sx, sy)
        surf.set_clip(old_clip)

    def _draw_glowing_core(self, surf, sx, sy) -> None:
        img = self._glow(5, "fire", 6)
        surf.blit(img, (sx - 5, sy - 5), special_flags=pygame.BLEND_RGB_ADD)

    # ------------------------------------------------------------------
    # -- bridges (section 32) ---------------------------------------------------
    def _bridge_def(self, bid):
        w = self.world
        try:
            return w.map.bridges[int(bid)]
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

    def bridge_collapse(self, x0: float, y0: float, x1: float, y1: float,
                        bid=None) -> None:
        """A bridge deck (rect x0, y0 - x1, y1 px) falls into the water:
        staggered blasts along the span, concrete debris, spray columns, a
        screen shake and the (damaged) deck sinking away; scorch marks / wrecks
        that lay on the deck are gone with it."""
        rng = self.rng
        horiz = (x1 - x0) >= (y1 - y0)
        length = (x1 - x0) if horiz else (y1 - y0)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        bd = self._bridge_def(bid) if bid is not None else None
        line = bd.axis() if bd is not None and bd.line else None
        n = max(2, min(7, int(length / TILE)))
        for k in range(n):
            f = (k + 0.5) / n
            ex = x0 + (x1 - x0) * (f if horiz else 0.5) + rng.uniform(-4, 4)
            ey = y0 + (y1 - y0) * (0.5 if horiz else f) + rng.uniform(-4, 4)
            if line:
                ex, ey = [(p + (q - p) * f) * TILE + rng.uniform(-4, 4) for p, q in zip(*line)]
            d = 0.05 + 0.11 * k + rng.uniform(0.0, 0.06)
            self._add(Particle("glow", ex, ey, 4.0, 0.3, 18, "fire", L_GLOW, delay=d))
            for _ in range(3):
                self._add(Particle("flame", ex + rng.uniform(-5, 5), ey + rng.uniform(-5, 5),
                                   rng.uniform(1, 6), rng.uniform(0.45, 0.8),
                                   rng.uniform(4, 7), "fire_y", L_FIRE,
                                   vx=rng.uniform(-12, 12), vy=rng.uniform(-12, 12),
                                   vz=rng.uniform(16, 34), grow=4.0, drag=2.0, delay=d))
            for _ in range(4):              # concrete chunks
                a = rng.uniform(0, math.tau)
                sp = rng.uniform(25, 70)
                self._add(Particle("debris", ex, ey, 3.0, 1.4, rng.uniform(1.2, 2.2), "smoke",
                                   L_LOW, vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                                   vz=rng.uniform(40, 100), gravity=240.0, delay=d))
            # the spray where the pieces hit the water
            for j in range(4):
                self._add(Particle("puff", ex + rng.uniform(-6, 6), ey + rng.uniform(-6, 6),
                                   2.0 + j * 5.0, rng.uniform(1.0, 1.6), 4.0, "steam", L_SMOKE,
                                   vx=rng.uniform(-6, 6), vz=rng.uniform(30, 50),
                                   gravity=40.0, grow=5.0, drag=0.9, alpha=0.75,
                                   delay=d + 0.25 + j * 0.05))
            self._add(Particle("ring", ex, ey, 0.0, 0.7, 4.0, "white", L_GROUND, grow=50.0,
                               delay=d + 0.3))
            for _ in range(2):
                self._add(Particle("puff", ex + rng.uniform(-6, 6), ey + rng.uniform(-6, 6),
                                   rng.uniform(4, 10), rng.uniform(2.2, 3.2), 6.0,
                                   "smoke_dark", L_SMOKE, vx=rng.uniform(2, 8),
                                   vy=rng.uniform(-3, 3), vz=rng.uniform(10, 20), grow=5.0,
                                   drag=0.5, alpha=0.7, delay=d + 0.1))
        self._recent_blasts.append((cx, cy, self.time))
        self.shake(cx, cy, 6.0, 0.6)
        # the deck sinks away (the view draws the fallen look underneath)
        sp = self.sprites
        if bd is not None and sp is not None and hasattr(sp, "bridge"):
            try:
                surf, (ax, ay) = sp.bridge(bd.span, bd.width, "damaged", bd.id, bd.horizontal,
                                           bool(getattr(bd, "high", False)), bd.slant)
                bx, by = bridge_origin(bd)
                # only the part over the water falls (the abutments stay)
                sw, sh = surf.get_size()
                if line:
                    over = pygame.Surface((sw, sh), pygame.SRCALPHA)
                    r = math.radians(bd.angle)
                    ux, uy = math.cos(r) * 2 * TILE, math.sin(r) * 2 * TILE
                    (s0, s1), (vx, vy) = bd.skew, (-uy, ux)     # (cut along the shores)
                    (px, py), (qx, qy) = [(x * TILE - bx - ax, y * TILE - by - ay) for x, y in line]
                    pygame.draw.polygon(over, (255, 255, 255, 255), [
                        (px + k * (vx + s * ux), py + k * (vy + s * uy)) for px, py, s, k in (
                            (px, py, s0, -1), (qx, qy, s1, -1), (qx, qy, s1, 1), (px, py, s0, 1))])
                    surf = surf.copy()
                    surf.blit(over, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
                    part = pygame.Rect(0, 0, sw, sh)
                elif bd.horizontal:
                    c0 = max(0, min(sw, TILE - ax))
                    c1 = max(c0, min(sw, (bd.span + 1) * TILE - ax))
                    part = pygame.Rect(c0, 0, c1 - c0, sh)
                else:
                    c0 = max(0, min(sh, TILE - ay))
                    # (the deck's front edge, a few px past the water; a high
                    # deck's sprite ends there too - below it lie the south
                    # abutment and its shore wall, which stay put)
                    c1 = max(c0, min(sh, (bd.span + 1) * TILE - ay + BRIDGE_SINK_DROP))
                    part = pygame.Rect(0, c0, sw, c1 - c0)
                if part.w > 0 and part.h > 0:
                    self.sinkers.append([surf.subsurface(part).copy(), bx + ax + part.x,
                                         by + ay + part.y, self.time, 1.2,
                                         bd.span * TILE, 10.0])
                if len(self.sinkers) > 12:
                    self.sinkers.pop(0)
            except (KeyError, AttributeError, TypeError, pygame.error):
                pass
        # decals that lay on the deck went down with it
        pad = 2.0
        deck = set(bd.tiles) if line else None
        self.decals = [d for d in self.decals
                       if not (x0 - pad <= d[0] <= x1 + pad and y0 - pad <= d[1] <= y1 + pad)
                       or (deck and (int(d[0] // TILE), int(d[1] // TILE)) not in deck)]

    def bridge_hit(self, x: float, y: float) -> None:
        """A bridge takes damage: chips of concrete and grit off the deck."""
        rng = self.rng
        for _ in range(4):
            a = rng.uniform(0, math.tau)
            sp = rng.uniform(15, 45)
            self._add(Particle("debris", x + rng.uniform(-6, 6), y + rng.uniform(-6, 6), 3.0,
                               0.9, rng.uniform(0.9, 1.5), "smoke", L_LOW,
                               vx=math.cos(a) * sp, vy=math.sin(a) * sp,
                               vz=rng.uniform(25, 60), gravity=240.0))
        self._add(Particle("puff", x, y, 2.0, rng.uniform(0.8, 1.2), 3.4, "dust", L_LOW,
                           vz=8, grow=6, drag=2, alpha=0.55))

    def bridge_rebuilt(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """A rebuilt deck is open again: dust settling along it and a green
        "done" sparkle in the middle."""
        rng = self.rng
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        for _ in range(8):
            px, py = rng.uniform(x0, x1), rng.uniform(y0, y1)
            self._add(Particle("puff", px, py, 1.0, rng.uniform(0.8, 1.3), 3.0, "dust", L_LOW,
                               vx=rng.uniform(-8, 8), vy=rng.uniform(-8, 8), vz=6, grow=6,
                               drag=2, alpha=0.5, delay=rng.uniform(0, 0.3)))
        self.repair_done(cx, cy, 2.0)

    def _handle_bridge(self, t: str, ev: dict) -> None:
        if t == "bridge_destroyed":
            x, y = float(ev["x"]), float(ev["y"])
            if all(k in ev for k in ("x0", "y0", "x1", "y1")):
                x0, y0, x1, y1 = (float(ev["x0"]), float(ev["y0"]),
                                  float(ev["x1"]), float(ev["y1"]))
            else:
                x0, y0, x1, y1 = x - TILE, y - TILE / 2, x + TILE, y + TILE / 2
            self.bridge_collapse(x0, y0, x1, y1, ev.get("id"))
        elif t == "bridge_damaged":
            if float(ev.get("hp", 1.0)) > 0.0:
                self.bridge_hit(float(ev["x"]), float(ev["y"]))
        elif t in ("bridge_rebuilt", "bridge_repaired"):
            x, y = float(ev["x"]), float(ev["y"])
            bd = self._bridge_def(ev.get("id"))
            if bd is not None:
                tx, ty, w, h = bd.rect_tiles()
                x0, y0, x1, y1 = tx * TILE, ty * TILE, (tx + w) * TILE, (ty + h) * TILE
            else:
                x0, y0, x1, y1 = x - TILE, y - TILE / 2, x + TILE, y + TILE / 2
            if t == "bridge_rebuilt":
                self.bridge_rebuilt(x0, y0, x1, y1)
            else:
                self.repair_done(x, y, 2.0)

    def clear(self) -> None:
        """Remove every particle, fire and decal (e.g. when loading a game)."""
        self.particles.clear()
        self.decals.clear()
        self.fires.clear()
        self.sinkers.clear()
        self.shakes.clear()
        self._tracked.clear()
        self._recent_blasts.clear()
        self._crushed.clear()
        self.burners.clear()
