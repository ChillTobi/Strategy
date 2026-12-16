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
from .settings import HEIGHT_SCALE, TILE

K = HEIGHT_SCALE

# weapon id -> (muzzle distance ahead of the shooter centre, muzzle height,
#               flash radius)
_MUZZLE = {
    "rifle": (7.0, 9.0, 3),
    "rocket_launcher": (7.0, 13.0, 5),
    "buggy_mg": (8.0, 12.0, 4),
    "truck_cannon": (13.0, 12.0, 8),
    "aa_cannon": (8.0, 14.0, 5),
    "heavy_cannon": (22.0, 12.4, 10),
    "rocket_pods": (6.0, 14.0, 6),
    "heli_mg": (14.0, 1.0, 4),
    "hq_machine_cannon": (17.0, 31.0, 6),
    "tower_mg": (11.0, 49.0, 4),
    "tower_cannon": (20.0, 23.5, 9),
    "tower_flak": (13.0, 39.0, 5),
    "guided_rocket": (4.0, 13.0, 5),
    "salvo_rocket": (4.0, 14.0, 7),
}

_SIZE_SCALE = {"small": 1.0, "medium": 1.7, "large": 2.8}

# puff colour palettes
_PUFF_COLORS = {
    "smoke": (88, 84, 78),
    "smoke_dark": (38, 35, 32),
    "dust": (166, 146, 108),
    "flak": (62, 60, 58),
    "fire_y": (255, 222, 130),
    "fire_o": (250, 142, 42),
    "fire_r": (186, 62, 22),
    "steam": (210, 210, 205),
}
_FLAME_SEQ = ("fire_y", "fire_o", "fire_r", "smoke_dark")
_GLOW_COLORS = {
    "fire": (255, 170, 70),
    "white": (255, 240, 200),
    "muzzle": (255, 210, 120),
    "flak": (255, 190, 110),
    "spark": (255, 220, 150),
    "weld": (150, 200, 255),
    "heal": (150, 255, 170),
}

# draw layers
L_GROUND, L_LOW, L_SMOKE, L_FIRE, L_GLOW = range(5)


class Particle:
    """One effect particle (simple physics in world px; z = height)."""

    __slots__ = ("kind", "x", "y", "z", "vx", "vy", "vz", "age", "life", "size", "grow",
                 "color", "gravity", "drag", "alpha", "delay", "layer", "ex", "ey", "ez",
                 "trail", "tag")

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
    MAX_DECALS = 140
    MAX_FIRES = 40
    WRECK_TIME = 45.0

    def __init__(self, seed: Optional[int] = None, sprites=None):
        self.rng = random.Random(seed if seed is not None else 1234)
        self.time = 0.0
        self.particles: List[Particle] = []
        self.decals: List[list] = []          # [x, y, surf, dx, dy, expire|None, faded]
        self.fires: List[_Fire] = []
        self.sprites = sprites
        self.pid_factions: Dict[int, str] = {}
        self.world = None
        self._tracked: Dict[int, list] = {}
        self._recent_blasts: List[Tuple[float, float, float]] = []
        self._puffs: Dict[tuple, pygame.Surface] = {}
        self._glows: Dict[tuple, pygame.Surface] = {}
        self._rings: Dict[tuple, pygame.Surface] = {}
        self._scorch: Dict[int, List[pygame.Surface]] = {}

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

    # ------------------------------------------------------------------
    # spawning helpers
    # ------------------------------------------------------------------
    def _add(self, p: Particle) -> None:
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
        """Persistent burning spot (flames + smoke) for ``duration`` seconds."""
        if len(self.fires) >= self.MAX_FIRES:
            self.fires.pop(0)
        self.fires.append(_Fire(x, y, z, self.time + duration, size, spread))

    def add_scorch(self, x: float, y: float, diameter: int = 24) -> None:
        """Persistent scorch-mark decal on the ground."""
        d = max(8, int(diameter) // 4 * 4)
        surf = self.rng.choice(self._scorch_variants(d))
        self._add_decal([x, y, surf, -d // 2, -d // 2, None, False])

    def _add_decal(self, dec: list) -> None:
        if len(self.decals) >= self.MAX_DECALS:
            # remove the oldest scorch (keep wrecks if possible)
            del self.decals[0]
        self.decals.append(dec)

    def add_wreck(self, faction: str, role: str, x: float, y: float, angle: float) -> None:
        """Burnt-out vehicle hulk decal (needs ``self.sprites``)."""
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
            self._add(Particle("ring", x, y, 0.0, 0.32 + 0.06 * s, 3.0, "white", L_GROUND,
                               grow=(26 * s) / (0.32 + 0.06 * s)))
            for _ in range(int(3 * s)):
                a = rng.uniform(0, math.tau)
                self._add(Particle("puff", x + math.cos(a) * 4 * s, y + math.sin(a) * 4 * s, 1.0,
                                   rng.uniform(0.9, 1.5), 3.0 * s, "dust", L_LOW,
                                   vx=math.cos(a) * 30 * s, vy=math.sin(a) * 30 * s, vz=4,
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
            elif t in ("pickup", "unload"):
                self.rotor_wash(float(event["x"]), float(event["y"]), 12, 18.0)
            elif t == "repair_started":
                self.repair_sparks(float(event["x"]), float(event["y"]),
                                   float(event.get("z", 6.0)))
            elif t == "repair_finished":
                self.repair_done(float(event["x"]), float(event["y"]))
            elif t == "reloaded" and event.get("ability") == "bomb":
                self.sparks(float(event["x"]), float(event["y"]), float(data.PAD_ALTITUDE),
                            5, 40, 0.4)
        except (KeyError, TypeError, ValueError):
            pass     # malformed event: never crash the renderer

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
        x, y = float(ev["x"]), float(ev["y"])
        tx, ty = float(ev["tx"]), float(ev["ty"])
        z = float(ev.get("z", 0.0))
        wid = ev.get("weapon", "")
        fwd, h, rad = _MUZZLE.get(wid, (8.0, 8.0, 4))
        ang = math.atan2(ty - y, tx - x)
        mx, my = x + math.cos(ang) * fwd, y + math.sin(ang) * fwd
        mz = z + h
        self.muzzle_flash(mx, my, mz, ang, rad)
        w = data.WEAPONS.get(wid)
        if w is None:
            return
        if w.projectile == "bullet":
            tz = self._target_z(ev)
            jit = self.rng.uniform(-2.5, 2.5)
            self.tracer(mx, my, mz, tx + jit, ty + jit, tz + (4.0 if tz < 4 else 0.0),
                        w.projectile_speed)
            if w.burst > 1 or wid in ("hq_machine_cannon",):
                self.tracer(mx, my, mz, tx - jit, ty + jit * 0.5, tz + 3.0, w.projectile_speed)
        elif wid == "salvo_rocket":
            self.launch_blast(mx, my, ang, 0.8)
        elif w.projectile == "rocket":
            rng = self.rng
            bx, by = x - math.cos(ang) * fwd * 0.4, y - math.sin(ang) * fwd * 0.4
            for _ in range(2):
                self._add(Particle("puff", bx, by, mz, rng.uniform(0.5, 0.9), 2.5, "smoke",
                                   L_SMOKE, vx=-math.cos(ang) * 25 + rng.uniform(-5, 5),
                                   vy=-math.sin(ang) * 25 + rng.uniform(-5, 5), vz=3,
                                   grow=5, drag=2.5, alpha=0.6))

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
        if wh == "mg":
            self.sparks(x, y, z + 2, 2, 40, 0.2)
            if z < 4:
                self._add(Particle("puff", x, y, 1.0, 0.45, 1.6, "dust", L_LOW,
                                   vz=8, grow=4, drag=2, alpha=0.5))
            return
        if wh == "autocannon":
            self._add(Particle("glow", x, y, z + 2, 0.09, 4, "fire", L_GLOW))
            self.sparks(x, y, z + 2, 3, 60, 0.25)
            if z < 4:
                self._add(Particle("puff", x, y, 1.0, 0.6, 2.2, "dust", L_LOW,
                                   vz=10, grow=5, drag=2, alpha=0.55))
            return
        if wh == "cannon":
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

    # ------------------------------------------------------------------
    # projectile tracking (rocket trails, flak air bursts)
    # ------------------------------------------------------------------
    def track_projectiles(self, projectiles) -> None:
        """Called by the view every frame with ``world.projectiles``.

        Emits rocket smoke trails / faint shell trails and spawns flak air
        bursts where flak projectiles vanish in the air.
        """
        seen = set()
        tracked = self._tracked
        for p in projectiles:
            if not getattr(p, "alive", True):
                continue
            pid = id(p)
            seen.add(pid)
            kind = getattr(p, "kind", "bullet")
            z = float(getattr(p, "z", 0.0))
            rec = tracked.get(pid)
            if rec is None:
                tracked[pid] = [p, p.x, p.y, z, kind]
                continue
            rec_x, rec_y = rec[1], rec[2]
            rec[3] = z
            if kind == "rocket":
                d = math.hypot(p.x - rec_x, p.y - rec_y)
                if getattr(p, "weapon_id", "") == "salvo_rocket":
                    if d >= 7.0:       # thick, pale, long-lived artillery trail
                        self._add(Particle("puff", p.x, p.y, z, self.rng.uniform(1.3, 1.9),
                                           3.0, "steam", L_SMOKE, vz=self.rng.uniform(1, 4),
                                           grow=8.0, drag=0.8, alpha=0.55))
                        rec[1], rec[2] = p.x, p.y
                elif d >= 5.0:
                    self._add(Particle("puff", p.x, p.y, z, self.rng.uniform(0.7, 1.1), 1.8,
                                       "smoke", L_SMOKE, vz=self.rng.uniform(2, 6), grow=5.0,
                                       drag=1.0, alpha=0.6))
                    rec[1], rec[2] = p.x, p.y
            elif kind == "shell":
                d = math.hypot(p.x - rec_x, p.y - rec_y)
                if d >= 9.0:
                    self._add(Particle("puff", p.x, p.y, z, 0.35, 1.0, "steam", L_SMOKE,
                                       grow=3.0, alpha=0.35))
                    rec[1], rec[2] = p.x, p.y
            else:
                rec[1], rec[2] = p.x, p.y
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
            if kind in ("debris", "faller", "spark") and p.z <= 0.0:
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
        # decals (wreck expiry)
        if self.decals:
            self.decals = [d for d in self.decals if d[5] is None or d[5] > now]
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
            if d[6]:
                img.set_alpha(max(0, int(255 * (d[5] - now) / 4.0)))
            surf.blit(img, (px, py))
        surf.set_clip(old_clip)

    def draw(self, surf: pygame.Surface, cam_x: float, cam_y: float,
             view_rect: pygame.Rect) -> None:
        """Draw all live particles (after units, before fog)."""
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
            sy = p.y - p.z * K + oy
            if sx < x0 or sx > x1 or sy < y0 or sy > y1:
                continue
            buckets[p.layer].append(p)
        blit = surf.blit
        add = pygame.BLEND_RGB_ADD
        for layer in buckets:
            for p in layer:
                t = (p.age - p.delay) / p.life if p.life > 0 else 1.0
                sx = p.x + ox
                sy = p.y - p.z * K + oy
                kind = p.kind
                if kind == "puff":
                    r = max(1, min(40, int(p.size)))
                    lvl = int(8 * p.alpha * (1.0 - t) ** 0.8 + 0.5)
                    if lvl > 0:
                        img = self._puff(r, p.color, min(8, lvl))
                        blit(img, (sx - r - 1, sy - r - 1))
                elif kind == "flame":
                    seq = _FLAME_SEQ[0 if t < 0.22 else 1 if t < 0.5 else 2 if t < 0.68 else 3]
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
                    tx, ty = bx + ox, by - bz * K + oy
                    pygame.draw.line(surf, (150, 110, 40), (tx, ty), (sx, sy), 3)
                    pygame.draw.line(surf, (255, 240, 170), (tx, ty), (sx, sy), 1)
                elif kind == "spark":
                    c = 255 - int(120 * t)
                    surf.fill((c, int(c * 0.85), int(c * 0.5)), (int(sx), int(sy), 1, 1))
                elif kind == "ring":
                    r = max(2, min(96, int(p.size)))
                    lvl = max(1, int(8 * (1.0 - t)))
                    img = self._ring(r, lvl)
                    blit(img, (sx - r - 2, sy - r - 2))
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
    def clear(self) -> None:
        """Remove every particle, fire and decal (e.g. when loading a game)."""
        self.particles.clear()
        self.decals.clear()
        self.fires.clear()
        self._tracked.clear()
        self._recent_blasts.clear()
