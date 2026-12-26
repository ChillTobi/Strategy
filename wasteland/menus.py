"""Menu screens: main menu, new game, pause, save / load, settings, game over.

All screens are :class:`~wasteland.ui_widgets.Scene` subclasses living on the
app's scene stack. Sub-menus are *overlay* scenes: they draw a dimmed copy of
whatever is below (the title backdrop or the paused battlefield) plus a
riveted metal window.

The title backdrop (:class:`Backdrop`) is drawn procedurally: a dusty orange
sky with a hazy sun, three layers of ruined-city silhouettes, a broken
highway, power pylons, drifting smoke columns and blowing dust.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pygame

from . import data, saveload
from .settings import (DIFFICULTIES, GAME_TITLE, MAP_SIZES, MAP_TYPE_NAMES, MAP_TYPES,
                       MAX_PLAYERS, RESOLUTIONS, RESOURCE_LEVELS, WATER_LEVELS, WATER_NAMES,
                       WATER_SUMMARY, WEATHER_NAMES, WEATHERS,
                       max_players)
from .ui_widgets import (Button, Dropdown, Scene, Segmented, Slider, TextInput, Theme, Toggle,
                         WidgetGroup, blit_text, dim_overlay, draw_window, fit_text,
                         font, inset_panel, metal_panel, text, wrap_text)

VERSION = "1.0"


# ---------------------------------------------------------------------------
# procedural title backdrop
# ---------------------------------------------------------------------------

def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class Backdrop:
    """Animated post-apocalyptic skyline, cached per window size.

    The scene is built from separate layers that sway against each other (parallax):
    sky with a hazy sun and slow god rays, a far and a near ruined skyline, a hazy
    ground layer, and the foreground (broken highway, pylon,
    rubble). On top of that the scene is alive: smoke columns with flickering fire
    glow and rising embers, distant explosions flashing on the horizon, a rocket
    streaking across, helicopters crossing the sky, vultures circling and drifting dust.
    """

    PAD = 48                     # extra width of the swaying layers (px at 720p)

    def __init__(self, seed: int = 1983):
        self.seed = seed
        self._cache: Dict[Tuple[int, int], dict] = {}
        self._emitters: Dict[Tuple[int, int], List[Tuple[float, float, float]]] = {}
        self._puffs: List[pygame.Surface] = []
        self._glows: Dict[int, pygame.Surface] = {}
        self.t = 0.0
        self._particles: List[list] = []
        self._embers: List[list] = []
        self._actors: List[dict] = []
        self._flashes: List[dict] = []
        self._rng = random.Random(seed)
        self._next_heli = 5.0
        self._next_flash = 3.0
        self._next_rocket = 9.0
        self._seeded: set = set()
        #: the finished picture while the scene stands still (below another menu)
        self._still: Optional[pygame.Surface] = None
        self._drawn = False                 # drawn since the last update?

    # -- static layers ----------------------------------------------------
    def _sky(self, w: int, h: int) -> pygame.Surface:
        s = pygame.Surface((w, h))
        top, mid, low = (34, 22, 24), (140, 70, 34), (226, 150, 70)
        for y in range(h):
            t = y / max(1, h - 1)
            c = _lerp(top, mid, t / 0.55) if t < 0.55 else _lerp(mid, low, (t - 0.55) / 0.45)
            pygame.draw.line(s, c, (0, y), (w, y))
        # a few stars high up where the sky is still dark
        srng = random.Random(self.seed + 11)
        for _ in range(60):
            x, y = srng.randrange(w), srng.randrange(0, int(h * 0.22))
            v = srng.randrange(90, 190) * (1.0 - y / (h * 0.3))
            s.set_at((x, y), (int(v), int(v * 0.8), int(v * 0.65)))
        # hazy sun
        sun = pygame.Surface((w // 4, w // 4), pygame.SRCALPHA)
        cx = cy = w // 8
        for i in range(30, 0, -1):
            r = int(cx * i / 30)
            a = int(10 + 120 * (1 - i / 30) ** 2)
            pygame.draw.circle(sun, (255, 214, 150, min(255, a)), (cx, cy), r)
        pygame.draw.circle(sun, (255, 236, 190), (cx, cy), max(6, w // 40))
        s.blit(sun, (int(w * 0.68) - cx, int(h * 0.38) - cy))
        # long soft cloud streaks (drawn at low resolution, blurred by scaling)
        rng = random.Random(self.seed + 1)
        lw, lh = max(8, w // 6), max(8, h // 6)
        band = pygame.Surface((lw, lh), pygame.SRCALPHA)
        for _ in range(22):
            cw = rng.randrange(lw // 6, lw // 2)
            x, y = rng.randrange(-cw // 2, lw), rng.randrange(0, int(lh * 0.55))
            pygame.draw.ellipse(band, (70, 38, 34, rng.randrange(30, 70)),
                                (x, y, cw, rng.randrange(2, 5)))
        band = pygame.transform.smoothscale(band, (lw // 2, lh // 2))
        s.blit(pygame.transform.smoothscale(band, (w, h)), (0, 0))
        return s

    def _rays(self, w: int, h: int) -> pygame.Surface:
        """Slow god rays fanning out of the sun through the dusty air."""
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        sx, sy = int(w * 0.68), int(h * 0.38)
        rng = random.Random(self.seed + 21)
        for _ in range(11):
            ang = math.radians(rng.uniform(60, 150))
            spread = math.radians(rng.uniform(1.5, 4.5))
            ln = h * rng.uniform(0.8, 1.3)
            pts = [(sx, sy),
                   (sx + math.cos(ang - spread) * ln, sy + math.sin(ang - spread) * ln),
                   (sx + math.cos(ang + spread) * ln, sy + math.sin(ang + spread) * ln)]
            pygame.draw.polygon(s, (255, 190, 120, rng.randrange(9, 20)), pts)
        return pygame.transform.smoothscale(
            pygame.transform.smoothscale(s, (max(8, w // 3), max(8, h // 3))), (w, h))

    @staticmethod
    def _building(rng: random.Random, x: int, base: int, bw: int, bh: int):
        """Polygon of a ruined building silhouette (jagged broken top)."""
        top = base - bh
        pts = [(x, base)]
        left_h = top + rng.randint(0, bh // 4)
        pts.append((x, left_h))
        steps = rng.randint(2, 5)
        for i in range(1, steps):
            px = x + bw * i // steps + rng.randint(-3, 3)
            py = top + rng.randint(0, max(1, bh // 3))
            if rng.random() < 0.4:
                pts.append((px - 2, py + rng.randint(4, 14)))
            pts.append((px, py))
        pts.append((x + bw, top + rng.randint(0, bh // 2)))
        pts.append((x + bw, base))
        return pts

    def _skyline(self, w: int, h: int, base: int, color, hmin: float, hmax: float,
                 density: float, seed: int, windows: Optional[tuple] = None) -> pygame.Surface:
        rng = random.Random(seed)
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        x = -rng.randint(0, 40)
        while x < w:
            bw = rng.randint(int(w * 0.03), int(w * 0.09))
            bh = rng.randint(int(h * hmin), int(h * hmax))
            if rng.random() < density:
                pts = self._building(rng, x, base, bw, bh)
                pygame.draw.polygon(s, color, pts)
                self._detail_building(s, rng, x, base, bw, bh, color, windows)
                # exposed steel frame sticking out of the broken top
                if rng.random() < 0.35 and bw > 24:
                    body_y = base - bh + bh // 3
                    cols = [x + rng.randint(4, bw // 2), x + rng.randint(bw // 2, bw - 4)]
                    tops = []
                    for fx in cols:
                        ty = base - bh - rng.randint(6, 22)
                        pygame.draw.line(s, color, (fx, body_y), (fx, ty), 2)
                        tops.append(ty)
                    by = max(tops) + rng.randint(2, 8)
                    pygame.draw.line(s, color, (cols[0], by),
                                     (cols[0] + int((cols[1] - cols[0]) * rng.uniform(0.4, 1.0)), by), 2)
                if windows:
                    # a few burning windows - the city is dead, not dark
                    for _k in range(rng.randint(0, 3)):
                        wx = rng.randint(x + 3, max(x + 4, x + bw - 6))
                        wy = rng.randint(base - bh + 12, max(base - bh + 13, base - 10))
                        s.fill(windows, (wx, wy, 3, 4))
            x += bw + rng.randint(-4, int(w * 0.02))
        return s

    @staticmethod
    def _detail_building(s: pygame.Surface, rng: random.Random, x: int, base: int, bw: int, bh: int,
                         color, windows) -> None:
        """Make a silhouette read as a ruined tower: window grid, floor slabs, a sunlit
        edge, a collapsed corner, rooftop clutter and dangling cables."""
        dark = tuple(max(0, int(c * 0.55)) for c in color[:3])
        light = tuple(min(255, int(c * 1.35) + 18) for c in color[:3])
        if bw < 16:
            return
        y_lo = base - bh + bh // 2 + 3                 # below the ragged roofline
        # floor slabs
        for yy in range(y_lo, base - 4, 11):
            pygame.draw.line(s, dark, (x + 1, yy), (x + bw - 2, yy), 1)
        # window grid, many knocked out, a few still lit
        for yy in range(y_lo + 2, base - 8, 11):
            for xx in range(x + 4, x + bw - 6, 8):
                r = rng.random()
                if r < 0.55:
                    s.fill(dark, (xx, yy, 4, 6))
                elif r < 0.62 and windows:
                    s.fill(windows, (xx, yy, 4, 6))
        # sunlit left edge and a dark right edge give the block volume
        pygame.draw.line(s, light, (x + 1, y_lo - 4), (x + 1, base - 2), 1)
        pygame.draw.line(s, dark, (x + bw - 2, y_lo - 4), (x + bw - 2, base - 2), 2)
        # collapsed corner: a bite out of the facade showing the dark interior
        if rng.random() < 0.5:
            cx = x + bw - rng.randint(8, 14)
            cy = y_lo + rng.randint(0, 14)
            pygame.draw.polygon(s, dark, [(cx, cy), (x + bw - 2, cy - 4), (x + bw - 2, cy + 22),
                                          (cx + 3, cy + 14)])
            pygame.draw.line(s, color, (cx + 2, cy + 14), (cx - 6, cy + 24), 1)    # hanging slab
        # rooftop clutter: water tank on stilts / aerial
        top = base - bh
        r = rng.random()
        if r < 0.3 and bw > 22:
            tx = x + bw // 2
            pygame.draw.line(s, color, (tx - 4, top + 2), (tx - 4, top - 8), 1)
            pygame.draw.line(s, color, (tx + 4, top + 2), (tx + 4, top - 8), 1)
            pygame.draw.rect(s, color, (tx - 6, top - 18, 12, 10))
        elif r < 0.55:
            ax = x + rng.randint(4, bw - 5)
            pygame.draw.line(s, color, (ax, top + 4), (ax, top - rng.randint(10, 26)), 1)
        # dangling cables
        if rng.random() < 0.3:
            ex = x + rng.randint(3, bw - 4)
            pygame.draw.line(s, dark, (ex, y_lo), (ex + rng.randint(-3, 3), y_lo + rng.randint(14, 30)), 1)

    def _foreground(self, w: int, h: int) -> pygame.Surface:
        rng = random.Random(self.seed + 7)
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        ground = int(h * 0.86)
        dark = (16, 11, 10)
        # broken highway with a collapsed span
        deck_y = int(h * 0.70)
        x0, x1 = int(w * 0.04), int(w * 0.46)
        pygame.draw.polygon(s, (28, 18, 16), [(x0, deck_y), (x1, deck_y + 6), (x1 - 10, deck_y + 18),
                                              (x0, deck_y + 14)])
        for px in range(x0 + 30, x1 - 20, int(w * 0.09)):
            pygame.draw.rect(s, (24, 16, 14), (px, deck_y + 12, 14, ground - deck_y))
        pygame.draw.polygon(s, (24, 16, 14), [(x1 - 10, deck_y + 6), (x1 + 50, deck_y + 70),
                                              (x1 + 40, deck_y + 82), (x1 - 18, deck_y + 18)])
        # rebar sticking out
        for i in range(6):
            bx = x1 - 6 + rng.randint(-4, 6)
            pygame.draw.line(s, (40, 26, 20), (bx, deck_y + 4), (bx + rng.randint(4, 14),
                                                                 deck_y - rng.randint(6, 16)), 1)
        # power pylon (bent)
        px, py = int(w * 0.83), ground
        ph = int(h * 0.34)
        top = (px + 18, py - ph)
        for off in (-22, 22):
            pygame.draw.line(s, dark, (px + off, py), top, 3)
        for k in range(1, 6):
            yy = py - ph * k // 6
            half = int(22 * (1 - k / 6.5))
            pygame.draw.line(s, dark, (px - half + 18 * k // 6, yy), (px + half + 18 * k // 6, yy), 2)
            pygame.draw.line(s, dark, (px - half + 18 * k // 6, yy),
                             (px + half + 18 * (k + 1) // 6, yy - ph // 6), 1)
        pygame.draw.line(s, dark, (top[0] - 30, top[1] + 10), (top[0] + 26, top[1] + 4), 3)
        # sagging wire
        pts = [(top[0] - 30 + i * 8, top[1] + 10 + int(math.sin(i / 12 * math.pi) * 40)) for i in range(14)]
        pygame.draw.lines(s, dark, False, pts, 1)
        # rubble dunes
        pts = [(0, h)]
        for i in range(0, w + 40, 40):
            pts.append((i, ground - int(18 * math.sin(i * 0.011 + 1.3) + rng.randint(0, 10))))
        pts.append((w, h))
        pygame.draw.polygon(s, (22, 14, 12), pts)
        for _ in range(40):
            x = rng.randrange(w)
            y = ground + rng.randrange(-6, h - ground)
            r = rng.randrange(2, 9)
            pygame.draw.polygon(s, (30, 20, 16), [(x - r, y), (x, y - r + 2), (x + r, y + 1)])
        # burnt car wreck
        cx, cy = int(w * 0.62), ground + 6
        pygame.draw.polygon(s, (12, 8, 8), [(cx - 40, cy), (cx - 36, cy - 14), (cx - 18, cy - 16),
                                            (cx - 8, cy - 28), (cx + 22, cy - 28), (cx + 34, cy - 14),
                                            (cx + 44, cy - 12), (cx + 44, cy)])
        pygame.draw.circle(s, (8, 6, 6), (cx - 24, cy), 8)
        pygame.draw.circle(s, (8, 6, 6), (cx + 28, cy), 8)
        # a crashed helicopter hulk lying in the rubble
        hx, hy = int(w * 0.30), ground + 14
        pygame.draw.ellipse(s, (14, 9, 9), (hx - 34, hy - 16, 62, 24))
        pygame.draw.polygon(s, (14, 9, 9), [(hx + 24, hy - 8), (hx + 64, hy - 14), (hx + 66, hy - 9),
                                            (hx + 26, hy + 2)])
        pygame.draw.line(s, (14, 9, 9), (hx - 10, hy - 16), (hx - 54, hy - 26), 2)    # bent rotor
        pygame.draw.line(s, (14, 9, 9), (hx - 10, hy - 16), (hx + 30, hy - 30), 2)
        # bottom vignette
        vg = pygame.Surface((1, 64), pygame.SRCALPHA)
        for y in range(64):
            vg.set_at((0, y), (6, 4, 4, int(200 * (y / 63) ** 1.5)))
        s.blit(pygame.transform.scale(vg, (w, int(h * 0.2))), (0, h - int(h * 0.2)))
        return s

    def _build(self, w: int, h: int) -> dict:
        pad = max(24, int(self.PAD * h / 720))
        wp = w + 2 * pad
        base_far, base_mid = int(h * 0.80), int(h * 0.86)
        far = self._skyline(wp, h, base_far, (120, 66, 46), 0.12, 0.34, 0.9, self.seed + 2,
                            windows=(255, 150, 70, 150))
        far.set_alpha(150)
        # haze between the layers, drawn into the far layer's lower part
        hz = pygame.Surface((1, 32), pygame.SRCALPHA)
        for y in range(32):
            hz.set_at((0, y), (220, 140, 80, int(110 * math.sin(y / 31 * math.pi))))
        haze = pygame.transform.smoothscale(hz, (wp, int(h * 0.22)))
        mid = self._skyline(wp, h, base_mid, (52, 30, 26), 0.10, 0.42, 0.75, self.seed + 3,
                            windows=(255, 120, 50, 170))
        rng = random.Random(self.seed + 9)
        self._emitters[(w, h)] = [(rng.uniform(0.08, 0.92) * w, base_mid - rng.uniform(0.08, 0.3) * h,
                                   rng.uniform(0.6, 1.4)) for _ in range(4)]
        conv = pygame.display.get_surface() is not None
        def cv(x, alpha=False):
            return (x.convert_alpha() if alpha else x.convert()) if conv else x
        layers = dict(pad=pad, sky=cv(self._sky(w, h)), rays=cv(self._rays(w, h), True),
                      far=cv(far, True), haze=cv(haze, True), mid=cv(mid, True),
                      fg=cv(self._foreground(w, h), True))
        return layers

    def _puff_imgs(self) -> List[pygame.Surface]:
        if not self._puffs:
            for r in (10, 16, 24, 34, 46):
                s = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
                for i in range(r, 0, -2):
                    a = int(26 * (1 - i / r) + 4)
                    pygame.draw.circle(s, (40, 30, 28, a), (r, r), i)
                self._puffs.append(s)
        return self._puffs

    def _glow(self, r: int) -> pygame.Surface:
        """Soft orange fire glow (additive)."""
        g = self._glows.get(r)
        if g is None:
            g = pygame.Surface((r * 2, r * 2))
            for i in range(r, 0, -2):
                k = (1 - i / r) ** 2
                pygame.draw.circle(g, (int(210 * k), int(100 * k), int(34 * k)), (r, r), i)
            self._glows[r] = g
        return g

    # -- animation --------------------------------------------------------
    def update(self, dt: float, size: Tuple[int, int]) -> None:
        self._still, self._drawn = None, False
        self.t += dt
        rng = self._rng
        w, h = size
        if size not in self._seeded:                      # (re)seed the sky for this window size
            self._seeded.add(size)
            self._actors = [a for a in self._actors if a["type"] != "bird"]
            for k in range(3):
                self._actors.append(dict(type="bird", cx=rng.uniform(0.2, 0.7) * w,
                                         cy=rng.uniform(0.1, 0.22) * h, rx=rng.uniform(60, 130),
                                         ry=rng.uniform(14, 30), ph=rng.uniform(0, 6.28),
                                         sp=rng.uniform(0.25, 0.4), t=0.0))
        ems = self._emitters.get(size)
        if ems:
            for (x, y, k) in ems:
                if rng.random() < dt * 5 * k:
                    self._particles.append([x + rng.uniform(-6, 6), y, rng.uniform(4, 10),
                                            -rng.uniform(14, 26), 0.0, rng.uniform(7, 12)])
                if rng.random() < dt * 4 * k:             # embers lifting off the fires
                    self._embers.append([x + rng.uniform(-8, 8), y + 6, rng.uniform(-6, 12),
                                         -rng.uniform(20, 46), 0.0, rng.uniform(1.4, 3.0)])
        if rng.random() < dt * 8:
            self._particles.append([-10, rng.uniform(0.55, 0.95) * h, rng.uniform(40, 90), 0.0,
                                    0.0, rng.uniform(10, 16), "dust"])
        for p in self._particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[4] += dt
        self._particles = [p for p in self._particles if p[4] < p[5] and p[0] < w + 40]
        for e in self._embers:
            e[0] += e[2] * dt + math.sin(self.t * 3 + e[5]) * 6 * dt
            e[1] += e[3] * dt
            e[4] += dt
        self._embers = [e for e in self._embers if e[4] < e[5]]
        # scheduled events: helicopter fly-bys, horizon explosions, a rocket streak
        self._next_heli -= dt
        if self._next_heli <= 0:
            self._next_heli = rng.uniform(14, 26)
            d = 1 if rng.random() < 0.5 else -1
            self._actors.append(dict(type="heli", x=-60.0 if d > 0 else w + 60.0, dir=d,
                                     y=rng.uniform(0.12, 0.36) * h, speed=rng.uniform(70, 105),
                                     big=rng.random() < 0.3, t=0.0))
        self._next_flash -= dt
        if self._next_flash <= 0:
            self._next_flash = rng.uniform(4, 9)
            fx = rng.uniform(0.1, 0.9) * w
            fy = rng.uniform(0.68, 0.8) * h
            self._flashes.append(dict(x=fx, y=fy, t=0.0, life=rng.uniform(1.4, 2.2),
                                      r=int(rng.uniform(34, 64) * h / 720)))
            for _ in range(6):                            # smoke from the blast
                self._particles.append([fx + rng.uniform(-10, 10), fy, rng.uniform(-8, 8),
                                        -rng.uniform(14, 28), 0.0, rng.uniform(5, 9)])
        self._next_rocket -= dt
        if self._next_rocket <= 0:
            self._next_rocket = rng.uniform(16, 30)
            d = 1 if rng.random() < 0.5 else -1
            self._actors.append(dict(type="rocket", x=0.1 * w if d > 0 else 0.9 * w, dir=d,
                                     y=0.62 * h, t=0.0, trail=[]))
        for a in self._actors:
            a["t"] += dt
            ty = a["type"]
            if ty == "heli":
                a["x"] += a["dir"] * a["speed"] * dt
            elif ty == "rocket":
                a["x"] += a["dir"] * 330.0 * dt
                a["y"] -= (60.0 - 70.0 * a["t"]) * dt        # a flat arc, climbing then diving
                a["trail"].append((a["x"], a["y"], a["t"]))
                a["trail"] = [q for q in a["trail"] if a["t"] - q[2] < 1.2]
                if a["t"] > 1.8:
                    a["dead"] = True
                    self._flashes.append(dict(x=a["x"], y=0.8 * h, t=0.0, life=1.4,
                                              r=int(40 * h / 720)))
        self._actors = [a for a in self._actors if not a.get("dead") and (
            (a["type"] == "bird") or (a["type"] == "rocket") or
            (-160 < a["x"] < w + 160))]
        for f in self._flashes:
            f["t"] += dt
        self._flashes = [f for f in self._flashes if f["t"] < f["life"]]

    # -- actor silhouettes ---------------------------------------------------
    @staticmethod
    def _draw_heli(surf, x, y, d, big, t, s):
        """A dark helicopter silhouette: tapered fuselage with a canopy bubble, tail boom
        with fin and spinning tail rotor, skids, a blurred main rotor disc, and on the big
        gunship stub wings with rocket pods. A warm rim light runs along the top edge."""
        col, rim = (14, 9, 9), (92, 52, 34)
        k = (1.45 if big else 1.0) * s
        tilt = -0.05 * d                                       # nose slightly down in flight

        def P(pts):
            return [(x + d * px * k, y + (py + px * tilt) * k) for px, py in pts]

        # tail boom, fin and the tail rotor
        pygame.draw.polygon(surf, col, P([(-16, -4), (-50, -3.2), (-50, -0.6), (-16, 2.5)]))
        pygame.draw.polygon(surf, col, P([(-44, -2.5), (-53, -14), (-47.5, -14), (-39, -1.5)]))
        pygame.draw.polygon(surf, col, P([(-45, -1), (-52, 3), (-47, 3), (-41, 0)]))   # tail plane
        ang = t * 38.0
        tr = 6.5 * k
        tx, ty = P([(-51, -8)])[0]
        pygame.draw.line(surf, col, (tx + math.cos(ang) * 1.5, ty - tr * abs(math.cos(ang)) - 1),
                         (tx - math.cos(ang) * 1.5, ty + tr * abs(math.cos(ang)) + 1), 2)
        # fuselage with the canopy bubble at the front
        body = P([(27, 3.5), (22, -4), (13, -8.5), (0, -10), (-12, -8), (-19, -3.5),
                  (-17, 4), (-6, 8.5), (10, 8.5), (22, 7)])
        pygame.draw.polygon(surf, col, body)
        pygame.draw.lines(surf, rim, False, P([(27, 3.5), (22, -4), (13, -8.5), (0, -10), (-12, -8)]), 1)
        pygame.draw.polygon(surf, (36, 20, 16), P([(24, 2.5), (20.5, -3.2), (13, -6.8), (11, 1)]))  # canopy
        if big:                                                # stub wings with rocket pods
            pygame.draw.polygon(surf, col, P([(2, 1), (-9, 1), (-10, 4), (3, 4)]))
            for off in (-8.0, 3.0):
                pygame.draw.rect(surf, col, (min(x + d * off * k, x + d * (off + 7) * k),
                                             y + (5.5 + off * tilt) * k, 7 * k, 3.2 * k))
        # skids on two struts
        for ax in (-6, 10):
            pygame.draw.line(surf, col, *P([(ax, 7.5), (ax - 1, 12)]), 1)
        pygame.draw.line(surf, col, *P([(-12, 12.5), (17, 12.5)]), 2)
        pygame.draw.line(surf, col, *P([(17, 12.5), (21, 10.5)]), 2)
        # mast, hub and the main rotor: a flat blurred disc plus two blades
        hx, hy = P([(0, -15)])[0]
        pygame.draw.line(surf, col, *P([(0, -10), (0, -15)]), 3)
        rl = (40 if big else 36) * k
        disc = pygame.Surface((int(2 * rl) + 4, 12), pygame.SRCALPHA)
        pygame.draw.ellipse(disc, (14, 9, 9, 46), (0, 1, disc.get_width(), 10))
        surf.blit(disc, (int(hx - disc.get_width() / 2), int(hy - 6)))
        ph = t * 33.0
        for sgn in (1, -1):
            ex = hx + sgn * math.cos(ph) * rl
            pygame.draw.line(surf, col, (hx, hy), (ex, hy + sgn * math.sin(ph) * 2.2), 2)
        # blinking navigation light on the tail fin
        if int(t * 2) % 2 == 0:
            nx, ny = P([(-51, -13)])[0]
            pygame.draw.circle(surf, (255, 70, 50), (int(nx), int(ny)), max(1, int(1.6 * k)))

    def draw(self, surf: pygame.Surface) -> None:
        if self._still is not None and self._still.get_size() == surf.get_size():
            surf.blit(self._still, (0, 0))
            return
        self._paint(surf)
        # the second picture without an update in between: keep it (half the cost of a menu)
        self._still = surf.copy() if self._drawn else None
        self._drawn = True

    def _paint(self, surf: pygame.Surface) -> None:
        size = surf.get_size()
        w, h = size
        lay = self._cache.get(size)
        if lay is None:
            if len(self._cache) > 3:
                self._cache.clear()
            lay = self._build(w, h)
            self._cache[size] = lay
        pad = lay["pad"]
        t = self.t
        s = h / 720.0
        # parallax sway: far layers move a little, near ones more
        far_dx = int(math.sin(t * 0.045) * pad * 0.45)
        mid_dx = int(math.sin(t * 0.045 + 0.3) * pad * 0.9)
        surf.blit(lay["sky"], (0, 0))
        ray = lay["rays"]
        ray.set_alpha(int(150 + 90 * math.sin(t * 0.35)))
        surf.blit(ray, (0, 0))
        for b in self._actors:                                   # vultures high in the haze
            if b["type"] == "bird":
                ang = b["ph"] + t * b["sp"]
                bx, by = b["cx"] + math.cos(ang) * b["rx"], b["cy"] + math.sin(ang) * b["ry"]
                flap = math.sin(t * 2.2 + b["ph"]) * 4 * s
                pygame.draw.lines(surf, (22, 14, 14), False,
                                  [(bx - 9 * s, by - flap), (bx, by + 2 * s), (bx + 9 * s, by - flap)], 2)
        for a in self._actors:
            if a["type"] == "heli":
                self._draw_heli(surf, a["x"], a["y"], a["dir"], a["big"], a["t"], s)
        for a in self._actors:                                   # the rocket and its smoke trail
            if a["type"] == "rocket":
                for qx, qy, qt in a["trail"]:
                    age = (a["t"] - qt) / 1.2
                    r = int(1 + 3 * age)
                    col = (int(255 - 130 * age), int(170 - 100 * age), int(90 - 40 * age))
                    pygame.draw.circle(surf, col, (int(qx), int(qy)), r)
                pygame.draw.circle(surf, (255, 240, 200), (int(a["x"]), int(a["y"])), 3)
        surf.blit(lay["far"], (-pad + far_dx, 0))
        surf.blit(lay["haze"], (-pad + far_dx, int(h * 0.62)))
        for f in self._flashes:                                  # distant explosions
            k = f["t"] / f["life"]
            inten = (1.0 - k) ** 2 * (1.0 if k > 0.04 else k / 0.04)
            r = int(f["r"] * (0.6 + 1.4 * min(1.0, k * 3)))
            g = self._glow(r)
            g.set_alpha(int(255 * inten))
            surf.blit(g, (int(f["x"]) - r, int(f["y"]) - r), special_flags=pygame.BLEND_RGB_ADD)
        surf.blit(lay["mid"], (-pad + mid_dx, 0))
        ems = self._emitters.get(size, [])
        for i, (ex, ey, k) in enumerate(ems):                    # flickering fire glow
            flick = 0.65 + 0.35 * math.sin(t * (7.0 + i) + i * 2.1) * math.sin(t * 3.3 + i)
            r = int((34 + 14 * k) * s)
            g = self._glow(max(8, r))
            g.set_alpha(int(220 * max(0.2, flick)))
            surf.blit(g, (int(ex + mid_dx) - g.get_width() // 2, int(ey) - g.get_height() // 2),
                      special_flags=pygame.BLEND_RGB_ADD)
        puffs = self._puff_imgs()
        for p in self._particles:
            life = p[4] / p[5]
            if len(p) > 6:   # dust mote
                pygame.draw.circle(surf, (230, 170, 110), (int(p[0]), int(p[1])), 1)
                continue
            idx = min(len(puffs) - 1, int(life * len(puffs)))
            img = puffs[idx]
            img.set_alpha(int(255 * (1 - life) ** 0.8))
            surf.blit(img, (int(p[0]) - img.get_width() // 2, int(p[1]) - img.get_height() // 2))
        for e in self._embers:
            life = e[4] / e[5]
            v = int(255 * (1 - life))
            surf.fill((v, int(v * 0.55), int(v * 0.18)), (int(e[0]), int(e[1]), 2, 2),
                      special_flags=pygame.BLEND_RGB_ADD)
        surf.blit(lay["fg"], (0, 0))


_title_cache: Dict[tuple, pygame.Surface] = {}


def title_image(size: int) -> pygame.Surface:
    """Rusty-metal title lettering (cached)."""
    key = (size,)
    img = _title_cache.get(key)
    if img is not None:
        return img
    words = GAME_TITLE.upper().split()
    top_word = words[0] if words else "WASTELAND"
    bottom = " ".join(words[1:]) or "COMMAND"
    f_top = text(top_word, size, (255, 255, 255), bold=True, title=True)
    f_bot = text(" ".join(bottom), int(size * 0.42), Theme.AMBER, bold=True, title=True)
    w = max(f_top.get_width(), f_bot.get_width()) + 16
    h = f_top.get_height() + f_bot.get_height() + 10
    img = pygame.Surface((w, h), pygame.SRCALPHA)
    # metal gradient fill of the big word
    grad = pygame.Surface(f_top.get_size(), pygame.SRCALPHA)
    gh = grad.get_height()
    for y in range(gh):
        t = y / max(1, gh - 1)
        c = _lerp((236, 214, 170), (150, 96, 50), t) if t < 0.6 else _lerp((120, 62, 30), (200, 120, 60), (t - 0.6) / 0.4)
        pygame.draw.line(grad, c + (255,), (0, y), (grad.get_width(), y))
    word = f_top.copy()
    word.blit(grad, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    shadow = text(top_word, size, (0, 0, 0), bold=True, title=True)
    x0 = (w - f_top.get_width()) // 2
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (3, 4)):
        img.blit(shadow, (x0 + dx, 2 + dy))
    img.blit(word, (x0, 2))
    # scratches across the lettering
    rng = random.Random(5)
    for _ in range(14):
        x = rng.randrange(x0, x0 + f_top.get_width())
        y = rng.randrange(6, f_top.get_height() - 6)
        pygame.draw.line(img, (60, 36, 24, 120), (x, y), (x + rng.randrange(8, 30), y + rng.randrange(-3, 3)))
    yb = f_top.get_height() + 4
    xb = (w - f_bot.get_width()) // 2
    sh2 = text(" ".join(bottom), int(size * 0.42), (0, 0, 0), bold=True, title=True)
    img.blit(sh2, (xb + 2, yb + 2))
    img.blit(f_bot, (xb, yb))
    pygame.draw.line(img, Theme.AMBER_DIM, (8, yb + f_bot.get_height() // 2),
                     (xb - 12, yb + f_bot.get_height() // 2), 2)
    pygame.draw.line(img, Theme.AMBER_DIM, (xb + f_bot.get_width() + 12, yb + f_bot.get_height() // 2),
                     (w - 8, yb + f_bot.get_height() // 2), 2)
    _title_cache[key] = img
    return img


# ---------------------------------------------------------------------------
# base classes
# ---------------------------------------------------------------------------

class MenuScene(Scene):
    """Scene with a WidgetGroup; ``build()`` creates widgets for the window size."""

    def __init__(self, app):
        super().__init__(app)
        self.ui = WidgetGroup()
        self.build()

    def build(self) -> None:
        pass

    def on_resize(self) -> None:
        self.build()

    def handle_event(self, ev) -> None:
        if self.ui.handle_event(ev):
            return
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
            self.back()

    def back(self) -> None:
        self.app.pop()

    def update(self, dt: float) -> None:
        self.ui.update(dt)

    @property
    def size(self) -> Tuple[int, int]:
        return self.app.screen.get_size()


class OverlayMenu(MenuScene):
    """A modal window over the scene below (dimmed)."""

    overlay = True
    title = ""
    window_size = (420, 400)

    def window_rect(self) -> pygame.Rect:
        w, h = self.size
        ww, wh = min(self.window_size[0], w - 40), min(self.window_size[1], h - 40)
        r = pygame.Rect(0, 0, ww, wh)
        r.center = (w // 2, h // 2)
        return r

    def draw(self, surf) -> None:
        surf.blit(dim_overlay(surf.get_size(), 150), (0, 0))
        self.content = draw_window(surf, self.window_rect(), self.title)
        self.draw_content(surf, self.content)
        self.ui.draw(surf)

    def draw_content(self, surf, content: pygame.Rect) -> None:
        pass

    def content_rect(self) -> pygame.Rect:
        r = self.window_rect()
        return pygame.Rect(r.x + 20, r.y + 14 + 40 + 14, r.w - 40, r.h - 14 - 40 - 34)


# ---------------------------------------------------------------------------
# main menu
# ---------------------------------------------------------------------------

class MainMenuScene(MenuScene):
    """Title screen: New Game, Multiplayer, Load Game, Settings, Exit."""

    def build(self) -> None:
        self.ui.clear()
        w, h = self.size
        bw, bh, gap = 320, 48, 12
        x = w // 2 - bw // 2
        y = int(h * 0.42)
        has_saves = bool(saveload.list_saves())
        items = [("NEW GAME", self.app.open_new_game, pygame.K_n, True),
                 ("MULTIPLAYER", self.app.open_multiplayer, pygame.K_m, True),
                 ("LOAD GAME", lambda: self.app.push(SaveLoadScene(self.app, "load")), pygame.K_l,
                  has_saves),
                 ("SETTINGS", lambda: self.app.push(SettingsScene(self.app)), pygame.K_s, True),
                 ("EXIT", self.app.quit, None, True)]
        for i, (label, cb, key, en) in enumerate(items):
            b = Button((x, y + i * (bh + gap), bw, bh), label, cb, hotkey=key, enabled=en,
                       style="primary" if i == 0 else ("danger" if label == "EXIT" else "normal"),
                       size=20)
            if not en:
                b.tooltip = "No saved games yet"
            self.ui.add(b)

    def on_enter(self) -> None:
        self.build()

    def back(self) -> None:
        pass   # Esc on the title screen does nothing

    def update(self, dt: float) -> None:
        super().update(dt)
        self.app.backdrop.update(dt, self.size)

    def draw(self, surf) -> None:
        self.app.backdrop.draw(surf)
        w, h = surf.get_size()
        top = self.app.top is self
        timg = title_image(max(48, int(h * 0.12)))
        surf.blit(timg, timg.get_rect(midtop=(w // 2, int(h * 0.1))))
        if top:
            blit_text(surf, "A post-apocalyptic real-time strategy game",
                      (w // 2, int(h * 0.1) + timg.get_height() + 4), 16, (240, 210, 170),
                      anchor="midtop")
            self.ui.draw(surf)
            tip = self.ui.hovered_tooltip()
            if tip:
                blit_text(surf, tip, (w // 2, int(h * 0.44) - 26), 14, Theme.TEXT_DIM, anchor="center")
        blit_text(surf, f"v{VERSION}", (w - 12, h - 10), 13, (200, 170, 140), anchor="bottomright")


# ---------------------------------------------------------------------------
# new game
# ---------------------------------------------------------------------------

def faction_specials(fid: str) -> List[Tuple[str, str]]:
    """``(name, kind)`` of the units, buildings and upgrades only faction
    ``fid`` has (the factions are asymmetric, ARCHITECTURE.md section 11)."""
    other = data.other_faction(fid)
    out: List[Tuple[str, str]] = []
    for role in data.UNIT_ROLES:
        if data.unit_available(fid, role) and not data.unit_available(other, role):
            d = data.unit_def(fid, role)
            out.append((d.name, "infantry" if d.category == "infantry" else "vehicle"))
    for role in data.BUILDING_ROLES:
        if data.building_available(fid, role) and not data.building_available(other, role):
            out.append((data.building_def(fid, role).name, "building"))
    for uid in data.UPGRADE_IDS:
        if data.upgrade_available(fid, uid) and not data.upgrade_available(other, uid):
            out.append((data.upgrade_def(fid, uid).name, "upgrade"))
    return out


#: swatch / preview marker colour of a "Random" faction slot while the seed
#: is random (empty seed field): the faction is drawn from the seed
RANDOM_SLOT_COLOR = (150, 144, 132)

#: faction choices of a player slot (New Game screen)
FACTION_CHOICES: List[Tuple[str, str]] = \
    [(fid, data.FACTIONS[fid].name) for fid in data.FACTION_IDS] + [("random", "Random")]

def _minutes(seconds: float) -> str:
    """``seconds`` as a short minute count ("7", "7.5")."""
    return f"{round(seconds / 60.0, 1):g}"


def weather_tip() -> str:
    """Tooltip of the Weather option, with the storm schedule of
    ``data.STORM_*`` (the first storm after ``STORM_FIRST``; each next one
    ``STORM_INTERVAL`` after the previous storm ends, so start to start it is
    ``STORM_INTERVAL + STORM_DURATION``)."""
    f0, f1 = data.STORM_FIRST
    i0, i1 = (v + data.STORM_DURATION for v in data.STORM_INTERVAL)
    return (f"Sandstorms: the first storm hits after {_minutes(f0)}-{_minutes(f1)} minutes, "
            f"then a new one every {_minutes(i0)}-{_minutes(i1)} minutes. Each lasts "
            f"{_minutes(data.STORM_DURATION)} minutes, announced {data.STORM_WARNING:g} s "
            "ahead: it jams all radar, blinds recon, halves the sight and weapon "
            "range of units and buildings, makes cruise missile and artillery marks imprecise and grounds "
            "every aircraft. The Raiders' Sand Mutant does not care.")


WEATHER_TIP = weather_tip()
#: what each map type looks like: beside the open list, and all of them as its tooltip
MAP_TYPE_TIPS = {
    "open": "wide desert, few mountains",
    "mountain": "ridges, crossed by passes",
    "mixed": "the classic map",
    "canyon": "rock walls and narrow passes",
    "crater": "a ring of rock, usually with rich oil inside",
    "city": "a big dead city in the middle",
    "riverbed": "an open river bed runs across",
}
MAP_TYPE_TIP = "\n".join(f"{MAP_TYPE_NAMES.get(t, t.title())}: {MAP_TYPE_TIPS[t]}"
                         for t in MAP_TYPES if t in MAP_TYPE_TIPS)       # (one line each)
WATER_TIP = ("Normal: lakes as usual, a few bridges. High: rivers and bridges cut the map "
             "(the river layout changes with the seed). Lakes: great lakes too wide to "
             "shoot across, and rivers with bridges; every base is still reachable by "
             "land, even with every bridge down. Islands: "
             "everybody on an own island - ground units only cross in transport "
             "helicopters.")
#: one notification at the start of a new game on these water levels
WATER_HINTS = {
    "lakes": "Lakes: too wide to shoot across - armies march round the shores and "
             "over the river bridges",
    "islands": "Islands: no land route to the enemy - airlift ground units in transport "
               "helicopters (Heliport)",
}
PLAYERS_TIP = ("Free-for-all: you and up to five computer players, everybody against "
               "everybody. Small maps are duels, medium maps take 4 players. The map gets a "
               "start for each of them; with 3 or more, an AI set to None leaves its start empty.")
#: choice next to the difficulties: nobody plays this slot (section 115)
NO_AI = "none"
LAST_AI_NOTE = "At least one AI has to stay in the game"


def slot_factions(factions: Sequence[Optional[str]], seed: int) -> List[Optional[str]]:
    """The concrete faction every slot gets in a game with ``seed``: "random"
    slots are resolved exactly as the game resolves them
    (``world.resolve_faction``, keyed by the seed and the slot).  None: an empty slot."""
    from .world import resolve_faction
    return [None if f is None else resolve_faction(f, seed, i) for i, f in enumerate(factions)]


def slot_colors(factions: Sequence[Optional[str]], seed: Optional[int] = None,
                reveal: bool = True) -> List[Optional[Tuple[int, int, int]]]:
    """Colour of each New Game slot (pid order) - the ``Player.color`` the
    game will give it.

    With a ``seed`` the "random" slots are resolved like the game does
    (:func:`slot_factions`) and ``data.assign_player_colors`` runs over every
    slot, so each colour is the in-game one (a "random" slot takes a colour
    in the assignment, which can move the colour of a later slot).
    ``reveal=False`` still draws the "random" slots in
    :data:`RANDOM_SLOT_COLOR` (used while the seed field is empty: the screen
    assigns with a hidden pre-drawn seed, so the concrete slots stay exact).
    Without a seed the "random" slots are grey and left out of the
    assignment (a best guess for the concrete slots).  An empty slot (faction
    None, section 115) takes no colour: None."""
    if None in factions:
        # the empty slots drop out of the assignment, the draw keeps the slot numbers
        full = factions if seed is None else slot_factions(factions, seed)
        cols = iter(slot_colors([f for f in full if f is not None], seed))
        out = [None if f is None else next(cols) for f in full]
        if seed is not None and not reveal:
            out = [RANDOM_SLOT_COLOR if f == "random" else c for f, c in zip(factions, out)]
        return out
    if seed is not None:
        cols = [tuple(c) for c in data.assign_player_colors(slot_factions(factions, seed))]
        if not reveal:
            cols = [RANDOM_SLOT_COLOR if f not in data.FACTIONS else c
                    for f, c in zip(factions, cols)]
        return cols
    conc = [(i, f) for i, f in enumerate(factions) if f in data.FACTIONS]
    cols = data.assign_player_colors([f for _, f in conc])
    out: List[Tuple[int, int, int]] = [RANDOM_SLOT_COLOR] * len(factions)
    for (i, _), col in zip(conc, cols):
        out[i] = tuple(col)
    return out


#: under "Generating..." on the map preview: why it can take a moment (section 109)
GENERATING_NOTE = "looking for a fair map"


def map_type_dropdown(rect, value, on_change, own: Sequence[dict] = ()) -> Dropdown:
    """The "Map type" option (New Game screen and multiplayer lobby).  ``own``: hand-made
    maps (section 120), offered below the types with the value ``("own", name)``."""
    from .custommap import shipped, summary
    ours = shipped()
    tips = {t: s[0].upper() + s[1:] for t, s in MAP_TYPE_TIPS.items()}
    tips.update({("own", d["name"]): ("Handmade map: " if d in ours else "Your own map: ")
                 + summary(d) for d in own})
    return Dropdown(rect, "Map type", [(t, MAP_TYPE_NAMES.get(t, t.title())) for t in MAP_TYPES]
                    + [(("own", d["name"]), f"\u00bb {d['name']}") for d in own],
                    value, on_change, tooltip=MAP_TYPE_TIP, label_w=100, option_tips=tips)


def own_maps() -> List[dict]:
    """The hand-made maps on this computer, one per name: first those that come with the
    game, then the player's own (which replace one of the same name)."""
    from .custommap import available, shipped
    own = {d["name"]: d for d in available()}
    return [d for d in shipped() if d["name"] not in own] + list(own.values())


def draw_set_by_map(surf, row: pygame.Rect, label: str, value: str, label_w: int) -> None:
    """An option a hand-made map decides (instead of its widget)."""
    blit_text(surf, label, (row.x, row.centery), 17, Theme.TEXT, anchor="midleft")
    blit_text(surf, f"{value} - set by the map" if value else "set by the map",
              (row.x + label_w + 8, row.centery), 15, Theme.TEXT_DIM, anchor="midleft")


class NewGameScene(OverlayMenu):
    """New Game setup (section 28): a table of player slots (you plus 1-5 AIs
    with faction and difficulty), the map options, a live map preview with
    the numbered starts in the slot colours, and Start.

    State lives in plain attributes (``slots``, ``num_players``, ``map_size``,
    ...); ``build()`` lays the widgets out from it for the current window, so
    a resize keeps the setup.  ``faction`` (slot 0) and ``difficulty`` (the
    hardest AI; setting it sets every AI) are properties for the classic duel
    callers."""

    title = "New Game"
    window_size = (1240, 680)
    #: seconds after the last change before a new preview map is requested
    DEBOUNCE = 0.25

    def __init__(self, app):
        from .preview import PreviewCache
        s = app.settings
        self.map_size = s.map_size if s.map_size in MAP_SIZES else "medium"
        self.resources = s.resources if s.resources in RESOURCE_LEVELS else "mid"
        self.map_type = s.map_type if s.map_type in MAP_TYPES else "mixed"
        self.weather = s.weather if s.weather in WEATHERS else "clear"
        self.water = getattr(s, "water", "normal")
        if self.water not in WATER_LEVELS:
            self.water = "normal"
        #: the hand-made map to play on (section 120; a custommap dict), else None
        self.own_maps = own_maps()
        name = getattr(s, "custom_map", "")
        self.custom: Optional[dict] = next((d for d in self.own_maps if d["name"] == name), None)
        self.fog = bool(s.fog_of_war)
        self.seed_text = str(random.randrange(1, 999999))
        #: the seed of a game started with an empty seed field, drawn up
        #: front so the slot colours shown are the ones the game assigns
        self.blank_seed = random.randrange(1, 999999)
        default_dif = s.difficulty if s.difficulty in DIFFICULTIES else "normal"
        human = getattr(app, "last_faction", "coalition")
        if human not in data.FACTIONS and human != "random":
            human = "coalition"
        saved = [a for a in (s.ai_slots or []) if isinstance(a, dict)]
        #: slot 1 follows the human's faction (the classic opposite faction)
        #: until the player picks it or a saved setup fixes it
        self._auto_opponent = not saved
        self.slots: List[dict] = [{"faction": human, "difficulty": None}]
        for i in range(1, MAX_PLAYERS):
            src = saved[i - 1] if i - 1 < len(saved) else {}
            fac = src.get("faction")
            if fac not in data.FACTIONS and fac != "random":
                fac = data.other_faction(human) if i == 1 and human in data.FACTIONS \
                    else "random"
            dif = src.get("difficulty")
            self.slots.append({"faction": fac,
                               "difficulty": dif if dif in DIFFICULTIES else default_dif,
                               "none": src.get("none") is True})
        try:
            n = int(s.num_players)
        except (TypeError, ValueError):
            n = 2
        self.num_players = max(2, min(n, max_players(self.map_size)))
        self._use_custom()
        self.t = 0.0
        self._note = ("", 0.0)          # status line message, shown until (self.t)
        cache = getattr(app, "preview_cache", None)
        if cache is None:
            cache = PreviewCache()
            try:
                app.preview_cache = cache       # shared by every New Game screen
            except AttributeError:
                pass
        self.cache = cache
        self._want = self.map_key()
        self._key = None
        self._debounce = 0.0
        self._shown: Optional[pygame.Surface] = None
        self.L: Dict[str, pygame.Rect] = {}
        self.faction_dds: List[Dropdown] = []
        self.diff_segs: List[Optional[Segmented]] = []
        self.started = False
        self._request_now()
        super().__init__(app)

    # -- derived state ----------------------------------------------------
    @property
    def faction(self) -> str:
        """The human's faction (slot 0; may be "random")."""
        return self.slots[0]["faction"]

    @faction.setter
    def faction(self, fid: str) -> None:
        self._set_faction(0, fid)

    @property
    def difficulty(self) -> str:
        """Summary difficulty: the hardest AI in the game."""
        return max((self.slots[i]["difficulty"] for i in self.ai_rows()),
                   key=DIFFICULTIES.index, default="normal")

    @difficulty.setter
    def difficulty(self, v: str) -> None:
        if v in DIFFICULTIES:
            for s in self.slots[1:]:
                s["difficulty"] = v
            self._sync_rows()

    @property
    def max_players(self) -> int:
        if self.custom is not None:
            return len(self.custom["starts"])
        return max(2, min(MAX_PLAYERS, max_players(self.map_size)))

    def _use_custom(self) -> None:
        """A hand-made map sets the size and the number of starts (None leaves them empty)."""
        if self.custom is not None:
            from .custommap import size_name
            self.map_size = size_name(self.custom["size"])
            self.num_players = len(self.custom["starts"])

    def empty(self, i: int) -> bool:
        """Is slot ``i`` set to None (section 115: its start stays empty)?"""
        return i > 0 and bool(self.slots[i].get("none"))

    def ai_rows(self) -> List[int]:
        """The active slots with a computer player."""
        return [i for i in range(1, self.num_players) if not self.empty(i)]

    def factions(self) -> List[str]:
        """Faction choice of every active slot (may contain "random")."""
        return [s["faction"] for s in self.slots[:self.num_players]]

    def colors(self) -> List[Optional[Tuple[int, int, int]]]:
        """Colour of every active slot (swatches, preview markers): the
        ``Player.color`` each slot gets in the game started with
        :meth:`options` ("random" slots are resolved from the seed; they stay
        grey while the seed field is empty; None for an empty slot)."""
        seed = self.seed()
        sides = [None if self.empty(i) else f for i, f in enumerate(self.factions())]
        if seed is None:
            return slot_colors(sides, self.blank_seed, reveal=False)
        return slot_colors(sides, seed)

    def seed(self) -> Optional[int]:
        try:
            return int(self.seed_text)
        except ValueError:
            return None

    def map_key(self):
        """Preview cache key of the current map options (None without a seed)."""
        from .preview import custom_key, make_key
        if self.custom is not None:
            return custom_key(self.custom, self.resources)
        seed = self.seed()
        if seed is None:
            return None
        return make_key(seed, self.map_size, self.num_players, self.resources, self.map_type,
                        self.water)

    # -- preview requests -------------------------------------------------
    def _map_changed(self) -> None:
        """An option that shapes the map changed: request it after the debounce."""
        self._want = self.map_key()
        self._debounce = self.DEBOUNCE

    def _request_now(self) -> None:
        self._debounce = 0.0
        want = self._want
        if want is None:
            self.cache.release(self._key)
        self._key = None if want is None else self.cache.request(*want)

    @property
    def quiet(self) -> bool:
        """The map is still being generated: draw less often, so that it gets the time."""
        return self.preview_state()[0] == "pending"

    def on_exit(self) -> None:
        if not self.started:                # (the loading screen takes over the map)
            self.cache.release(self._key)

    def preview_state(self) -> Tuple[str, Optional[object]]:
        """("none" | "pending" | "error" | "ready", map or error text)."""
        if self._want is None:
            return "none", None
        if self._debounce > 0 or self._key != self._want:
            return "pending", None
        m = self.cache.get(self._key)
        if m is not None:
            return "ready", m
        err = self.cache.error(self._key)
        if err:
            return "error", err
        return "pending", None

    # -- layout -----------------------------------------------------------
    def build(self) -> None:
        self.ui.clear()
        c = self.content_rect()
        L = self.L = {}
        btn_h = 40
        bottom = c.bottom - btn_h - 12
        H = bottom - c.y
        # right column: square preview, two caption lines (size, type and
        # players; the water layout - always reserved so the preview never
        # jumps), faction info
        P = max(160, min(int(c.w * 0.38), H - 26 - 18 - 112))
        rx = c.right - P
        L["preview"] = pygame.Rect(rx, c.y, P, P)
        L["caption"] = pygame.Rect(rx, c.y + P + 2, P, 18)
        L["water_cap"] = pygame.Rect(rx, c.y + P + 21, P, 18)
        L["info"] = pygame.Rect(rx, c.y + P + 44, P, bottom - (c.y + P + 44))
        # left column: players table, then the map options
        x = c.x
        lw = rx - 24 - x
        base = 30 + 18 + 6 * 30 + 12 + 4 * 38
        extra = max(0, H - base)
        row_h = 30 + min(10, extra // 12)
        extra -= 6 * (row_h - 30)
        opt_h = 38 + min(10, extra // 6)
        extra -= 4 * (opt_h - 38)
        gap = 12 + extra                 # the options end level with the info box
        y = c.y
        # number of players
        np_seg = Segmented((x, y, 84 + 44 * (self.max_players - 1), 28), "Players",
                           [(n, str(n)) for n in range(2, self.max_players + 1)],
                           self.num_players, self._set_players, label_w=84)
        np_seg.tooltip = PLAYERS_TIP
        self.np_seg = self.ui.add(np_seg)
        L["players_hdr"] = pygame.Rect(x, y, lw, 30)
        y += 30
        name_w = 74
        fac_x = x + 34 + name_w
        fac_w = int((lw - (fac_x - x) - 12) * 0.44)
        diff_x = fac_x + fac_w + 12
        diff_w = x + lw - diff_x
        L["col_hdr"] = pygame.Rect(x, y, lw, 18)
        L["fac_col"] = pygame.Rect(fac_x, y, fac_w, 18)
        L["diff_col"] = pygame.Rect(diff_x, y, diff_w, 18)
        y += 18
        self.faction_dds = []
        self.diff_segs = []
        rows = []
        for i in range(MAX_PLAYERS):
            ry = y + i * row_h
            rows.append(pygame.Rect(x, ry, lw, row_h))
            dd = Dropdown((fac_x, ry, fac_w, row_h), "", FACTION_CHOICES,
                          self.slots[i]["faction"],
                          lambda v, i=i: self._set_faction(i, v), label_w=0)
            dd.slot = i
            self.faction_dds.append(self.ui.add(dd))
            if i == 0:
                self.diff_segs.append(None)
                continue
            seg = Segmented((diff_x, ry + 2, diff_w, row_h - 4), "",
                            [(d, d.title()) for d in DIFFICULTIES], self.slots[i]["difficulty"],
                            lambda v, i=i: self._set_slot_diff(i, v))
            seg.slot = i
            self.diff_segs.append(self.ui.add(seg))
        L["rows"] = rows                               # type: ignore[assignment]
        y += MAX_PLAYERS * row_h
        L["sep"] = pygame.Rect(x, y + gap // 2, lw, 1)
        y += gap
        wh = opt_h - 6
        self.size_seg = self.ui.add(Segmented(
            (x, y, lw, wh), "Map size", [(k, f"{k.title()} {v}") for k, v in MAP_SIZES.items()],
            self.map_size, self._set_size, label_w=100))
        y += opt_h
        # "Map type" and "Water" share a row (a fifth option row does not fit
        # at 1024 x 600), both as a Dropdown: four levels, seven types (section 109)
        half = (lw - 20) // 2
        x2 = x + half + 20
        L["size_row"] = pygame.Rect(self.size_seg.rect)
        L["water_row"] = pygame.Rect(x2, y, x + lw - x2, wh)
        self.type_seg = self.ui.add(map_type_dropdown((x, y, half, wh), self._type_value(),
                                                      self._set_map_type, self.own_maps))
        wa = Dropdown((x2, y, x + lw - x2, wh), "Water",
                      [(k, WATER_NAMES.get(k, k.title())) for k in WATER_LEVELS], self.water,
                      self._set_water, tooltip=WATER_TIP, label_w=80)
        self.water_dd = self.ui.add(wa)
        y += opt_h
        self.res_seg = self.ui.add(Segmented((x, y, half, wh), "Resources",
                                             [(k, k.title()) for k in RESOURCE_LEVELS],
                                             self.resources, self._set_resources, label_w=100))
        wt = Segmented((x2, y, x + lw - x2, wh), "Weather",
                       [(k, WEATHER_NAMES.get(k, k.title())) for k in WEATHERS], self.weather,
                       self._set_weather, label_w=80)
        wt.tooltip = WEATHER_TIP
        self.weather_seg = self.ui.add(wt)
        y += opt_h
        self.fog_toggle = self.ui.add(Toggle((x, y, half, wh), "Fog of war", self.fog,
                                             self._set_fog,
                                             tooltip="Off: the whole map is visible from the "
                                                     "start."))
        L["seed_label"] = pygame.Rect(x2, y, 80, wh)
        in_w = max(80, x + lw - x2 - 80 - 8 - 118)
        self.seed_input = self.ui.add(TextInput((x2 + 80, y, in_w, wh), self.seed_text, 9,
                                                numeric=True, on_change=self._set_seed,
                                                placeholder="random"))
        bx = x2 + 80 + in_w + 8
        self.ui.add(Button((bx, y, x + lw - bx, wh), "RANDOMISE", self._randomise, size=14,
                           tooltip="Roll a new map seed"))
        L["options"] = pygame.Rect(x, L["sep"].bottom, lw, y + wh - L["sep"].bottom)
        by = c.bottom - btn_h
        self.ui.add(Button((c.x, by, 150, btn_h), "BACK", self.back, hotkey=None, size=18))
        self.ui.add(Button((c.right - 200, by, 200, btn_h), "START", self.start,
                           hotkey=pygame.K_RETURN, style="primary", size=22))
        L["status"] = pygame.Rect(c.x + 166, by, c.w - 166 - 216, btn_h)
        self._sync_rows()

    def _sync_rows(self) -> None:
        """Show the rows of the active slots (and the right player counts) and
        put the state into the widgets (after a setter call)."""
        mp = self.max_players
        self.num_players = max(2, min(self.num_players, mp))
        if not self.ai_rows():
            self.slots[1]["none"] = False       # somebody has to be there to fight
        for name in ("size_seg", "water_dd"):
            if hasattr(self, name):
                getattr(self, name).visible = self.custom is None
        for name, v in (("size_seg", self.map_size), ("type_seg", self._type_value()),
                        ("res_seg", self.resources), ("weather_seg", self.weather),
                        ("water_dd", self.water)):
            w = getattr(self, name, None)
            if w is not None:
                w.value = v
        tg = getattr(self, "fog_toggle", None)
        if tg is not None:
            tg.value = self.fog
        seg = getattr(self, "np_seg", None)
        if seg is not None:
            seg.options = [(n, str(n)) for n in range(2 if self.custom is None else mp, mp + 1)]
            seg.rect.w = seg.label_w + 44 * len(seg.options)
            seg.value = self.num_players
        for i, dd in enumerate(self.faction_dds):
            on = i < self.num_players
            dd.visible = on and not self.empty(i)
            dd.value = self.slots[i]["faction"]
            if not dd.visible:
                dd.open = False
            ds = self.diff_segs[i]
            if ds is not None:
                ds.visible = on
                ds.options = [(d, d.title()) for d in DIFFICULTIES] + \
                    ([(NO_AI, "None")] if self.num_players > 2 else [])
                ds.value = NO_AI if self.empty(i) else self.slots[i]["difficulty"]

    # -- setters (widget callbacks) ----------------------------------------
    def _set_faction(self, i: int, fid: str) -> None:
        if fid not in data.FACTIONS and fid != "random":
            return
        self.slots[i]["faction"] = fid
        if i == 1:
            self._auto_opponent = False
        elif i == 0 and self._auto_opponent and fid in data.FACTIONS:
            self.slots[1]["faction"] = data.other_faction(fid)
        self._sync_rows()

    def _set_slot_diff(self, i: int, v: str) -> None:
        if i > 0 and v in DIFFICULTIES:
            self.slots[i]["difficulty"] = v
            self.slots[i]["none"] = False
        elif i > 0 and v == NO_AI:
            if self.ai_rows() == [i]:
                self._note = (LAST_AI_NOTE, self.t + 4.0)
            else:
                self.slots[i]["none"] = True
        self._sync_rows()

    def _set_diff(self, v):
        self.difficulty = v

    def _type_value(self):
        return self.map_type if self.custom is None else ("own", self.custom["name"])

    def _set_players(self, n) -> None:
        self.num_players = max(2, min(int(n), self.max_players))
        self._use_custom()
        self._sync_rows()
        self._map_changed()

    def _set_size(self, v):
        if v not in MAP_SIZES:
            return
        self.map_size = v
        self._sync_rows()          # clamps the player count to the new size
        self._map_changed()

    def _set_resources(self, v):
        if v in RESOURCE_LEVELS:
            self.resources = v
            self._sync_rows()
            self._map_changed()

    def _set_map_type(self, v):
        own = next((d for d in self.own_maps if v == ("own", d["name"])), None)
        if own is not None or v in MAP_TYPES:
            self.custom = own
            self._use_custom()
            if own is None:
                self.map_type = v
            self._sync_rows()
            self._map_changed()

    def _set_water(self, v):
        if v in WATER_LEVELS:
            self.water = v
            self._sync_rows()
            self._map_changed()       # water shapes the map: new preview

    def _set_weather(self, v):
        if v in WEATHERS:
            self.weather = v
            self._sync_rows()

    def _set_seed(self, v):
        self.seed_text = v
        self._map_changed()

    def _set_fog(self, v):
        self.fog = bool(v)
        self._sync_rows()

    def _randomise(self):
        self.seed_text = str(random.randrange(1, 999999))
        self.seed_input.value = self.seed_text
        self._map_changed()

    # -- events -----------------------------------------------------------
    def handle_event(self, ev) -> None:
        popup = any(w.visible and w.popup_open for w in self.ui.widgets)
        if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_LEFT, pygame.K_RIGHT) \
                and not popup and not self.seed_input.focused:
            order = [v for v, _ in FACTION_CHOICES]
            i = order.index(self.faction) if self.faction in order else 0
            self._set_faction(0, order[(i + (1 if ev.key == pygame.K_RIGHT else -1)) % len(order)])
            return
        super().handle_event(ev)

    def update(self, dt: float) -> None:
        super().update(dt)
        self.t += dt
        if self._debounce > 0:
            self._debounce -= dt
            if self._debounce <= 0:
                self._request_now()
        elif self._key is not None and not self.cache.pending(self._key) \
                and self.cache.get(self._key) is None and not self.cache.error(self._key):
            self._request_now()        # dropped from the cache meanwhile: ask again

    # -- result -----------------------------------------------------------
    def players(self) -> List[dict]:
        """The ``players`` slot list of the options (section 26)."""
        out = [{"faction": self.slots[0]["faction"], "ai": False, "difficulty": None}]
        for i in range(1, self.num_players):
            s = self.slots[i]
            out.append({"none": True} if self.empty(i) else
                       {"faction": s["faction"], "ai": True, "difficulty": s["difficulty"]})
        return out

    def options(self) -> dict:
        seed = self.seed()
        if seed is None:
            seed = self.blank_seed
        return {"faction": self.faction, "difficulty": self.difficulty,
                "map_size": self.map_size, "map_type": self.map_type,
                "resources": self.resources, "weather": self.weather,
                "water": self.water, "seed": seed,
                "fog_of_war": self.fog, "players": self.players(),
                **({"custom_map": self.custom} if self.custom is not None else {})}

    def start(self) -> None:
        s = self.app.settings
        s.difficulty, s.map_size, s.fog_of_war = self.difficulty, self.map_size, self.fog
        s.resources, s.map_type, s.weather = self.resources, self.map_type, self.weather
        s.water = self.water
        s.custom_map = self.custom["name"] if self.custom is not None else ""
        s.num_players = self.num_players
        s.ai_slots = [dict({"faction": sl["faction"], "difficulty": sl["difficulty"]},
                           **({"none": True} if sl["none"] else {})) for sl in self.slots[1:]]
        s.save()
        self.app.last_faction = self.faction
        self.started = True
        self.app.start_new_game(self.options())

    # -- drawing ----------------------------------------------------------
    def draw(self, surf) -> None:
        super().draw(surf)
        self.ui.draw_tooltip(surf, self.app.mouse_pos)

    def draw_content(self, surf, c) -> None:
        from .preview import draw_empty_start, draw_start_marker
        L = self.L
        cols = self.colors()
        mp = self.max_players
        # players header: hint next to the count
        seg = self.np_seg
        hint = "the starts of this map" if self.custom is not None else \
            "free-for-all - everybody against everybody" if mp >= MAX_PLAYERS else \
            f"{mp} players max on a {self.map_size} map"
        hx = seg.rect.right + 14
        blit_text(surf, fit_text(hint, L["players_hdr"].right - hx, 14),
                  (hx, seg.rect.centery), 14, Theme.TEXT_DIM, anchor="midleft")
        hy = L["col_hdr"].centery
        blit_text(surf, "PLAYER", (L["col_hdr"].x + 34, hy), 12, Theme.AMBER_DIM, bold=True,
                  anchor="midleft")
        blit_text(surf, "FACTION", (L["fac_col"].x + 2, hy), 12, Theme.AMBER_DIM, bold=True,
                  anchor="midleft")
        blit_text(surf, "AI DIFFICULTY", (L["diff_col"].x + 2, hy), 12, Theme.AMBER_DIM,
                  bold=True, anchor="midleft")
        for i, row in enumerate(L["rows"]):
            cy = row.centery
            if i < self.num_players:
                if i % 2 == 0:
                    band = dim_overlay((row.w, row.h), 60)
                    surf.blit(band, row)
                if self.empty(i):
                    draw_empty_start(surf, (row.x + 13, cy), 10, i + 1)
                    blit_text(surf, "Empty", (row.x + 34, cy), 17, Theme.TEXT_DIM,
                              anchor="midleft")
                    blit_text(surf, fit_text("nobody starts here", L["fac_col"].w - 10, 14),
                              (L["fac_col"].x + 8, cy), 14, Theme.TEXT_DIM, anchor="midleft")
                    continue
                draw_start_marker(surf, (row.x + 13, cy), 10, cols[i], i + 1)
                if self.slots[i]["faction"] == "random":
                    blit_text(surf, "?", (row.x + 27, cy - 9), 11, Theme.AMBER, bold=True,
                              anchor="center")
                name = "You" if i == 0 else f"AI {i + 1}"
                blit_text(surf, name, (row.x + 34, cy), 17,
                          Theme.AMBER if i == 0 else Theme.TEXT, bold=i == 0, anchor="midleft")
                if i == 0:
                    blit_text(surf, "Human player", (L["diff_col"].x + 8, cy), 14,
                              Theme.TEXT_DIM, anchor="midleft")
            else:
                pygame.draw.circle(surf, (70, 64, 56), (row.x + 13, cy), 10, 1)
                blit_text(surf, str(i + 1), (row.x + 13, cy), 12, (96, 90, 80), anchor="center")
                msg = "this map has no more starts" if self.custom is not None else \
                    "open - raise the player count" if i < mp else \
                    "more players need a larger map (Medium 4, Large+ 6)"
                if i == self.num_players or i == mp:
                    blit_text(surf, msg, (row.x + 34, cy), 14, (110, 102, 90), anchor="midleft")
        sep = L["sep"]
        pygame.draw.line(surf, Theme.AMBER_DIM, sep.topleft, sep.topright)
        if self.custom is not None:
            draw_set_by_map(surf, L["size_row"], "Map size",
                            f"{self.map_size.title()} {MAP_SIZES[self.map_size]}", 100)
            draw_set_by_map(surf, L["water_row"], "Water", "", 80)
        sl = L["seed_label"]
        blit_text(surf, "Seed", (sl.x, sl.centery), 17, Theme.TEXT, anchor="midleft")
        self._draw_preview(surf)
        self._draw_info(surf)
        st = L["status"]
        n_ai = len(self.ai_rows())
        parts = [f"You against {n_ai} AI{'s' if n_ai > 1 else ''}"]
        free = self.num_players - 1 - n_ai
        if free:
            parts.append(f"{free} empty start{'s' if free > 1 else ''}")
        if self.custom is not None:
            parts.append(self.custom["name"])
        elif self.water in WATER_SUMMARY:
            parts.append(WATER_SUMMARY[self.water])
        if self.weather == "sandstorm":
            parts.append("sandstorms")
        if not self.fog:
            parts.append("no fog of war")
        summary = " - ".join(parts)
        col = Theme.TEXT_DIM
        if self.t < self._note[1]:
            summary, col = self._note[0], Theme.AMBER
        blit_text(surf, fit_text(summary, st.w, 15), st.center, 15, col, anchor="center")

    def _draw_preview(self, surf) -> None:
        from .preview import caption
        fr = self.L["preview"]
        surf.blit(inset_panel(fr.w, fr.h), fr)
        inner = fr.inflate(-8, -8)
        state, val = self.preview_state()
        img = None
        if state == "ready":
            img = self.cache.surface(self._key, inner.w, self.colors(), self.num_players)
        if img is not None:
            surf.blit(img, inner)
            self._shown = img
        else:
            old = self._shown
            if old is not None and old.get_size() == inner.size:
                surf.blit(old, inner)
                surf.blit(dim_overlay(inner.size, 170), inner)
            cx, cy = inner.center
            if state == "error":
                blit_text(surf, "Map generation failed", (cx, cy - 12), 17, Theme.BAD, bold=True,
                          anchor="center")
                for k, ln in enumerate(wrap_text(str(val), inner.w - 30, 13)[:3]):
                    blit_text(surf, ln, (cx, cy + 12 + 17 * k), 13, Theme.TEXT_DIM,
                              anchor="center")
            elif state == "none":
                blit_text(surf, "Random seed", (cx, cy - 10), 17, Theme.TEXT, bold=True,
                          anchor="center")
                blit_text(surf, "the map is drawn when the game starts", (cx, cy + 14), 13,
                          Theme.TEXT_DIM, anchor="center")
            else:
                for k in range(8):
                    br = 0.25 + 0.75 * (((k - self.t * 8.0) % 8) / 8.0)
                    col = tuple(int(v * br) for v in Theme.AMBER)
                    pygame.draw.circle(surf, col, (int(cx + 16 * math.cos(k * math.pi / 4)),
                                                   int(cy - 14 + 16 * math.sin(k * math.pi / 4))),
                                       3)
                blit_text(surf, "Generating" + "." * (1 + int(self.t * 3) % 3), (cx - 46, cy + 18),
                          16, Theme.AMBER, bold=True, anchor="midleft")
                blit_text(surf, GENERATING_NOTE, (cx, cy + 38), 13, Theme.TEXT_DIM,
                          anchor="center")
        cap = self.L["caption"]
        text1 = caption(self.map_size, self.map_type, self.num_players)
        if self.custom is not None:
            from .custommap import summary
            text1 = f"{self.custom['name']} - {summary(self.custom)}"
        size1 = 14 if font(14).size(text1)[0] <= cap.w else 13
        blit_text(surf, fit_text(text1, cap.w, size1), cap.center, size1, Theme.TEXT,
                  anchor="center")
        wc = self.L.get("water_cap")
        if wc is not None:
            text2, col = self.water_caption_text(state, val)
            if text2:
                blit_text(surf, fit_text(text2, wc.w, 14), wc.center, 14, col, anchor="center")

    def water_caption_text(self, state=None, val=None) -> Tuple[str, Tuple[int, int, int]]:
        """Caption line 2 and its colour: the layout the seed picked in water
        blue once the preview is ready, else the level alone, dimmed; ""
        for normal water."""
        from .preview import WATER_CAPTION, water_caption
        if self.custom is not None:
            return "", Theme.TEXT_DIM
        if state is None:
            state, val = self.preview_state()
        if state == "ready":
            return (water_caption(getattr(val, "water", self.water),
                                  getattr(val, "water_layout", "")), WATER_CAPTION)
        return water_caption(self.water, ""), Theme.TEXT_DIM

    def _draw_info(self, surf) -> None:
        r = self.L["info"]
        if r.h < 30:
            return
        surf.blit(inset_panel(r.w, r.h, (24, 22, 19)), r)
        x, y, w = r.x + 10, r.y + 7, r.w - 20
        bottom = r.bottom - 5
        fid = self.faction
        blit_text(surf, "YOUR FACTION", (r.right - 10, y + 2), 11, Theme.TEXT_DIM, bold=True,
                  anchor="topright")
        if fid not in data.FACTIONS:
            blit_text(surf, "RANDOM", (x, y), 17, Theme.AMBER, bold=True)
            y += 24
            for ln in wrap_text("Iron Coalition or Rust Raiders - drawn when the game starts.",
                                w, 13):
                if y + 16 > bottom:
                    break
                blit_text(surf, ln, (x, y), 13, Theme.TEXT)
                y += 16
            return
        fac = data.FACTIONS[fid]
        blit_text(surf, fit_text(fac.name.upper(), w - 90, 17, True), (x, y), 17, fac.color,
                  bold=True)
        y += 23
        for ln in wrap_text(fac.blurb, w, 13):
            if y + 16 > bottom:
                return
            blit_text(surf, ln, (x, y), 13, Theme.TEXT)
            y += 16
        y += 3
        names = ", ".join(n for n, _ in faction_specials(fid))
        lab_w = font(11, True).size("ONLY HERE:")[0] + 8
        lines = wrap_text(names, w - lab_w, 13)
        if y + 16 > bottom or not lines:
            return
        blit_text(surf, "ONLY HERE:", (x, y + 2), 11, Theme.AMBER, bold=True)
        room = max(1, (bottom - y) // 16)
        if len(lines) > room:
            lines = lines[:room]
            lines[-1] = fit_text(lines[-1] + " ...", w - lab_w, 13)
        for ln in lines:
            blit_text(surf, ln, (x + lab_w, y), 13, Theme.TEXT_DIM)
            y += 16


# ---------------------------------------------------------------------------
# pause
# ---------------------------------------------------------------------------

class PauseScene(OverlayMenu):
    """In-game menu: Resume, New Game, Save, Load, Settings, Exit to Main Menu,
    Exit to Desktop."""

    title = "Paused"
    window_size = (380, 540)

    def build(self) -> None:
        self.ui.clear()
        c = self.content_rect()
        items = [("RESUME", self.back, "primary"),
                 ("NEW GAME", self._new_game, "normal"),
                 ("SAVE GAME", lambda: self.app.push(SaveLoadScene(self.app, "save")), "normal"),
                 ("LOAD GAME", lambda: self.app.push(SaveLoadScene(self.app, "load")), "normal"),
                 ("SETTINGS", lambda: self.app.push(SettingsScene(self.app)), "normal"),
                 ("EXIT TO MAIN MENU", self._to_menu, "normal"),
                 ("EXIT TO DESKTOP", self._exit, "danger")]
        # shrink the buttons on small windows so all of them fit
        bh, gap = 46, 10
        room = c.h - 30
        if len(items) * (bh + gap) > room:
            bh = max(30, room // len(items) - 6)
            gap = 6
        y = c.y + 6
        for label, cb, style in items:
            self.ui.add(Button((c.x + 10, y, c.w - 20, bh), label, cb, style=style, size=17))
            y += bh + gap

    def _new_game(self) -> None:
        self.app.push(ConfirmScene(self.app, "Start a new game?",
                                   "Unsaved progress will be lost.",
                                   self.app.open_new_game_from_game))

    def _to_menu(self) -> None:
        self.app.push(ConfirmScene(self.app, "Exit to main menu?",
                                   "Unsaved progress will be lost.", self.app.go_main_menu))

    def _exit(self) -> None:
        self.app.push(ConfirmScene(self.app, "Exit the game?",
                                   "Unsaved progress will be lost.", self.app.quit))

    def draw_content(self, surf, c) -> None:
        game = self.app.game
        if game is not None:
            r = self.window_rect()
            blit_text(surf, f"Game time {saveload.format_game_time(game.world.time)}",
                      (r.centerx, r.bottom - 22), 14, Theme.TEXT_DIM, anchor="center")


# ---------------------------------------------------------------------------
# confirm dialog
# ---------------------------------------------------------------------------

class ConfirmScene(OverlayMenu):
    """Yes / No question."""

    window_size = (460, 230)

    def __init__(self, app, title: str, message: str, on_yes: Callable[[], None],
                 yes: str = "YES", no: str = "NO"):
        self.title = title
        self.message = message
        self.on_yes = on_yes
        self.yes_label, self.no_label = yes, no
        super().__init__(app)

    def build(self) -> None:
        self.ui.clear()
        r = self.window_rect()
        self.ui.add(Button((r.x + 24, r.bottom - 70, 180, 46), self.no_label, self.back, size=17))
        self.ui.add(Button((r.right - 204, r.bottom - 70, 180, 46), self.yes_label, self._yes,
                           hotkey=pygame.K_RETURN, style="danger", size=17))

    def _yes(self) -> None:
        self.app.pop()
        self.on_yes()

    def draw_content(self, surf, c) -> None:
        y = c.y + 4
        for ln in wrap_text(self.message, c.w, 16):
            blit_text(surf, ln, (c.centerx, y), 16, Theme.TEXT, anchor="midtop")
            y += 22


class MessageScene(ConfirmScene):
    """Single-button information box."""

    def __init__(self, app, title: str, message: str):
        super().__init__(app, title, message, lambda: None)

    def build(self) -> None:
        self.ui.clear()
        r = self.window_rect()
        self.ui.add(Button((r.centerx - 90, r.bottom - 70, 180, 46), "OK", self.back,
                           hotkey=pygame.K_RETURN, style="primary", size=17))


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

class SaveLoadScene(OverlayMenu):
    """Slot list with save / overwrite / load / delete (``mode`` "save" | "load")."""

    window_size = (820, 600)
    ROW_H = 34

    def __init__(self, app, mode: str = "load"):
        self.mode = mode
        self.title = "Save Game" if mode == "save" else "Load Game"
        self.selected: Optional[object] = None
        self.status = ""
        self.status_col = Theme.TEXT_DIM
        self.hover_row = -1
        self.name_text = ""
        self.refresh()
        super().__init__(app)
        if mode == "save":
            used = [s for s in self.saves if isinstance(s, int)]
            self.select(saveload.free_slot(used))

    def refresh(self) -> None:
        self.saves = saveload.saves_by_slot()
        rows: List[object] = []
        if self.mode == "load" and saveload.QUICKSAVE in self.saves:
            rows.append(saveload.QUICKSAVE)
        rows += list(range(1, saveload.NUM_SLOTS + 1))
        self.rows = rows

    def _default_name(self) -> str:
        game = self.app.game
        if game is None:
            return "Save"
        fac = data.FACTIONS[game.world.players[game.pid].faction].name
        return f"{fac} {saveload.format_game_time(game.world.time)}"

    def select(self, slot) -> None:
        self.selected = slot
        e = self.saves.get(slot)
        if self.mode == "save":
            self.name_text = e["name"] if e else self._default_name()
            if hasattr(self, "name_input"):
                self.name_input.value = self.name_text
        self._update_buttons()

    def list_rect(self) -> pygame.Rect:
        c = self.content_rect()
        return pygame.Rect(c.x, c.y + 26, c.w, self.ROW_H * len(self.rows) + 4)

    def build(self) -> None:
        self.ui.clear()
        r = self.window_rect()
        y = r.bottom - 66
        self.name_input = None
        if self.mode == "save":
            self.name_input = self.ui.add(TextInput((r.x + 90, y, 300, 44), self.name_text, 32,
                                                    on_change=self._set_name))
            self.action = self.ui.add(Button((r.right - 360, y, 160, 44), "SAVE", self.do_action,
                                             hotkey=pygame.K_RETURN, style="primary"))
        else:
            self.action = self.ui.add(Button((r.right - 360, y, 160, 44), "LOAD", self.do_action,
                                             hotkey=pygame.K_RETURN, style="primary"))
        self.delete_btn = self.ui.add(Button((r.right - 192, y, 84, 44), "DELETE", self.do_delete,
                                             hotkey=pygame.K_DELETE, style="danger", size=14))
        self.ui.add(Button((r.right - 100, y, 80, 44), "BACK", self.back, size=15))
        self._update_buttons()

    def _set_name(self, v) -> None:
        self.name_text = v

    def _update_buttons(self) -> None:
        if not hasattr(self, "action"):
            return
        e = self.saves.get(self.selected)
        if self.mode == "save":
            self.action.enabled = self.selected is not None and self.app.game is not None
            self.action.label = "OVERWRITE" if e else "SAVE"
        else:
            self.action.enabled = bool(e) and bool(e.get("compatible"))
        self.delete_btn.enabled = bool(e)

    def handle_event(self, ev) -> None:
        lr = self.list_rect()
        if ev.type == pygame.MOUSEMOTION:
            self.hover_row = (ev.pos[1] - lr.y - 2) // self.ROW_H if lr.collidepoint(ev.pos) else -1
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and lr.collidepoint(ev.pos):
            i = (ev.pos[1] - lr.y - 2) // self.ROW_H
            if 0 <= i < len(self.rows):
                slot = self.rows[i]
                if self.mode == "save" and slot == saveload.QUICKSAVE:
                    return
                double = slot == self.selected and self.mode == "load" and \
                    self.app.time - getattr(self, "_last_click", -9) < 0.4
                self.select(slot)
                self._last_click = self.app.time
                if self.app.sound:
                    self.app.sound.play("click", 0.6)
                if double:
                    self.do_action()
            return
        if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_UP, pygame.K_DOWN) and \
                not (self.name_input and self.name_input.focused):
            i = self.rows.index(self.selected) if self.selected in self.rows else -1
            i = max(0, min(len(self.rows) - 1, i + (1 if ev.key == pygame.K_DOWN else -1)))
            self.select(self.rows[i])
            return
        super().handle_event(ev)

    def do_action(self) -> None:
        if self.selected is None:
            return
        if self.mode == "save":
            if self.saves.get(self.selected) and not getattr(self, "_confirmed", False):
                slot = self.selected

                def yes():
                    self._confirmed = True
                    self.selected = slot
                    self.do_action()
                self.app.push(ConfirmScene(self.app, "Overwrite save?",
                                           f"Slot {slot} already holds a save game.", yes,
                                           yes="OVERWRITE"))
                return
            self._confirmed = False
            ok, msg = self.app.save_current_game(self.selected, self.name_text or self._default_name())
            self.status = msg
            self.status_col = Theme.GOOD if ok else Theme.BAD
            self.refresh()
            self._update_buttons()
        else:
            e = self.saves.get(self.selected)
            if not e:
                return
            self.app.load_saved_game(self.selected)

    def do_delete(self) -> None:
        slot = self.selected
        if slot is None or slot not in self.saves:
            return

        def yes():
            saveload.delete_save(slot)
            self.status = "Save deleted"
            self.status_col = Theme.TEXT_DIM
            self.refresh()
            self._update_buttons()
        self.app.push(ConfirmScene(self.app, "Delete save?", f"\"{self.saves[slot]['name']}\" "
                                   "will be removed permanently.", yes, yes="DELETE"))

    def draw_content(self, surf, c) -> None:
        cols = [("SLOT", 0), ("NAME", 70), ("FACTION", 330), ("DIFF.", 480), ("DATE", 560),
                ("TIME", c.w - 70)]
        for lab, x in cols:
            blit_text(surf, lab, (c.x + 10 + x, c.y + 4), 12, Theme.AMBER_DIM, bold=True)
        lr = self.list_rect()
        surf.blit(inset_panel(lr.w, lr.h), lr)
        for i, slot in enumerate(self.rows):
            row = pygame.Rect(lr.x + 2, lr.y + 2 + i * self.ROW_H, lr.w - 4, self.ROW_H)
            e = self.saves.get(slot)
            if slot == self.selected:
                pygame.draw.rect(surf, (88, 58, 24), row)
                pygame.draw.rect(surf, Theme.AMBER, row, 1)
            elif i == self.hover_row:
                pygame.draw.rect(surf, (44, 38, 32), row)
            elif i % 2:
                pygame.draw.rect(surf, (24, 22, 20), row)
            cy = row.centery
            label = "Quick" if slot == saveload.QUICKSAVE else str(slot)
            blit_text(surf, label, (c.x + 10, cy), 15, Theme.AMBER, bold=True, anchor="midleft")
            if not e:
                blit_text(surf, "- empty -", (c.x + 80, cy), 15, Theme.TEXT_DISABLED, anchor="midleft")
                continue
            col = Theme.TEXT if e.get("compatible") else Theme.BAD
            blit_text(surf, fit_text(e["name"], 250, 15), (c.x + 80, cy), 15, col, anchor="midleft")
            fac = data.FACTIONS.get(e.get("faction"))
            if fac:
                fcol = tuple(min(255, int(v * 0.6 + 255 * 0.4)) for v in fac.color)
                blit_text(surf, fac.name, (c.x + 340, cy), 14, fcol, anchor="midleft")
            blit_text(surf, str(e.get("difficulty", "")).title(), (c.x + 490, cy), 14,
                      Theme.TEXT_DIM, anchor="midleft")
            blit_text(surf, saveload.format_date(e.get("date", 0)), (c.x + 570, cy), 14,
                      Theme.TEXT_DIM, anchor="midleft")
            blit_text(surf, saveload.format_game_time(e.get("game_time", 0)), (c.right - 10, cy),
                      14, Theme.TEXT, anchor="midright")
        r = self.window_rect()
        if self.mode == "save":
            blit_text(surf, "Name", (r.x + 24, r.bottom - 44), 16, Theme.TEXT, anchor="midleft")
        if self.status:
            blit_text(surf, self.status, (lr.centerx, lr.bottom + 14), 15, self.status_col,
                      anchor="center")
        elif self.mode == "load" and self.selected in self.saves and \
                not self.saves[self.selected].get("compatible"):
            blit_text(surf, "This save is from an incompatible version and cannot be loaded.",
                      (lr.centerx, lr.bottom + 14), 15, Theme.BAD, anchor="center")


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

class SettingsScene(OverlayMenu):
    """Resolution, fullscreen, scroll speed, edge scroll, effects and music
    volume, FPS."""

    title = "Settings"
    window_size = (640, 480)

    def build(self) -> None:
        self.ui.clear()
        s = self.app.settings
        c = self.content_rect()
        rows = 42
        y = c.y + 6
        res = [tuple(r) for r in RESOLUTIONS]
        cur = tuple(s.resolution)
        if cur not in res:
            res.append(cur)
        opts = [(r, f"{r[0]} x {r[1]}") for r in res]
        self.ui.add(Dropdown((c.x, y, c.w, 36), "Resolution", opts, cur, self._set_res))
        y += rows + 4
        self.ui.add(Toggle((c.x, y, c.w, 36), "Fullscreen", s.fullscreen, self._set_full))
        y += rows
        self.ui.add(Slider((c.x, y, c.w, 36), "Scroll speed", s.scroll_speed, 300, 2400, 50,
                           lambda v: f"{int(v)}", self._set_speed))
        y += rows
        self.ui.add(Toggle((c.x, y, c.w, 36), "Edge scrolling", s.edge_scroll, self._set_edge))
        y += rows
        self.ui.add(Slider((c.x, y, c.w, 36), "Effects volume", s.sfx_volume, 0.0, 1.0, 0.05,
                           lambda v: f"{int(round(v * 100))}%", self._set_vol))
        y += rows
        self.ui.add(Slider((c.x, y, c.w, 36), "Music volume", s.music_volume, 0.0, 1.0, 0.05,
                           lambda v: f"{int(round(v * 100))}%" if v > 0 else "Off",
                           self._set_music, tooltip="Background music (0 = off)"))
        y += rows
        self.ui.add(Toggle((c.x, y, c.w, 36), "Show FPS", s.show_fps, self._set_fps))
        r = self.window_rect()
        self.ui.add(Button((r.centerx - 100, r.bottom - 66, 200, 46), "BACK", self.back,
                           style="primary"))
        # keep the dropdown on top when open
        self.ui.widgets.sort(key=lambda w: isinstance(w, Dropdown))

    def _changed(self) -> None:
        self.app.settings.save()

    def _set_res(self, v) -> None:
        self.app.settings.resolution = [int(v[0]), int(v[1])]
        self._changed()
        self.app.apply_display_settings()

    def _set_full(self, v) -> None:
        self.app.settings.fullscreen = bool(v)
        self._changed()
        self.app.apply_display_settings()

    def _set_speed(self, v) -> None:
        self.app.settings.scroll_speed = int(v)
        self._changed()

    def _set_edge(self, v) -> None:
        self.app.settings.edge_scroll = bool(v)
        self._changed()

    def _set_vol(self, v) -> None:
        self.app.settings.sfx_volume = round(float(v), 2)
        if self.app.sound:
            self.app.sound.set_volume(v)
        self._changed()

    def _set_music(self, v) -> None:
        self.app.settings.music_volume = round(float(v), 2)
        if getattr(self.app, "music", None) is not None:
            self.app.music.set_volume(v)
        self._changed()

    def _set_fps(self, v) -> None:
        self.app.settings.show_fps = bool(v)
        self._changed()

    def draw_content(self, surf, c) -> None:
        r = self.window_rect()
        blit_text(surf, "Changes are applied immediately and saved.", (r.centerx, r.bottom - 82),
                  13, Theme.TEXT_DIM, anchor="center")


# ---------------------------------------------------------------------------
# game over
# ---------------------------------------------------------------------------

STAT_ROWS = (("units_built", "Units built"), ("units_lost", "Units lost"),
             ("units_killed", "Enemy units destroyed"), ("buildings_built", "Buildings built"),
             ("buildings_lost", "Buildings lost"), ("buildings_killed", "Enemy buildings destroyed"),
             ("oil_harvested", "Oil harvested"))


class GameOverScene(OverlayMenu):
    """Victory / defeat screen with statistics for every player (one column
    each, the human first; section 26)."""

    window_size = (680, 560)
    #: width of the label column and of one player column (px)
    LABEL_W = 250
    COL_W = 120

    def __init__(self, app, victory: bool):
        self.victory = victory
        game = getattr(app, "game", None)
        w = getattr(game, "world", None)
        # both sides wiped out at the same moment: a draw, not a defeat
        self.is_draw = bool(not victory and w is not None and getattr(w, "game_over", False)
                         and w.winner is None)
        self.title = "Victory" if victory else ("Draw" if self.is_draw else "Defeat")
        n = len(getattr(w, "players", ()) or ()) if w is not None else 2
        # wide enough for every column (window_rect clamps it to the screen)
        self.window_size = (max(680, self.LABEL_W + 60 + self.COL_W * max(2, n)), 560)
        self.t = 0.0
        super().__init__(app)

    def build(self) -> None:
        self.ui.clear()
        r = self.window_rect()
        items = [("MAIN MENU", self.app.go_main_menu, "primary"),
                 ("NEW GAME", self.app.open_new_game_from_game, "normal"),
                 ("LOAD GAME", lambda: self.app.push(SaveLoadScene(self.app, "load")), "normal"),
                 ("EXIT", self.app.quit, "danger")]
        gap = 10
        bw = (min(r.w, 680) - 48 - gap * (len(items) - 1)) // len(items)
        x0 = r.centerx - (bw * len(items) + gap * (len(items) - 1)) // 2
        for i, (label, cb, style) in enumerate(items):
            self.ui.add(Button((x0 + i * (bw + gap), r.bottom - 70, bw, 46), label, cb,
                               style=style, size=16))

    def back(self) -> None:
        pass            # Esc does not dismiss the result screen

    def handle_event(self, ev) -> None:
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_F9:
            # quick-load straight from the result screen
            if saveload.QUICKSAVE in saveload.saves_by_slot():
                self.app.load_saved_game(saveload.QUICKSAVE)
            elif self.app.sound:
                self.app.sound.play("error")
            return
        super().handle_event(ev)

    def update(self, dt: float) -> None:
        super().update(dt)
        self.t += dt

    @staticmethod
    def column_order(world, pid: int) -> list:
        """Players in column order: the human first, then the others by id."""
        players = list(world.players)
        return [p for p in players if p.id == pid] + [p for p in players if p.id != pid]

    @staticmethod
    def player_status(world, p) -> Tuple[str, tuple]:
        """("WINNER" | "DEFEATED" | "FIGHTING ON", colour) of player ``p``."""
        won = world.has_won(p.id) if hasattr(world, "has_won") else \
            getattr(world, "winner", None) == p.id
        if won and not p.defeated:
            return "WINNER", Theme.GOOD
        if p.defeated:
            return "DEFEATED", Theme.BAD
        if getattr(world, "game_over", False):
            return "", Theme.TEXT_DIM
        return "FIGHTING ON", Theme.TEXT_DIM

    def draw_content(self, surf, c) -> None:
        game = self.app.game
        col = Theme.GOOD if self.victory else Theme.BAD
        big = "THE WASTELAND IS YOURS" if self.victory else "YOUR BASE HAS FALLEN"
        if self.is_draw:
            col, big = Theme.WARN, "NO SIDE SURVIVED"
        k = min(1.0, self.t * 2.0)
        blit_text(surf, big, (c.centerx, c.y + 8), int(20 + 8 * k), col, bold=True, anchor="midtop",
                  title=True)
        if game is None:
            return
        w = game.world
        cols = self.column_order(w, game.pid)
        n = max(1, len(cols))
        cw = max(60, min(self.COL_W, (c.w - self.LABEL_W - 10) // n))
        xs = [c.right - 10 - cw * (n - i) + cw // 2 for i in range(n)]
        y = c.y + 56
        # my column is underlaid, so it reads at a glance among six
        mine = pygame.Rect(xs[0] - cw // 2 + 2, y - 4, cw - 4, 52 + 30 * len(STAT_ROWS))
        pygame.draw.rect(surf, (40, 36, 30), mine, border_radius=4)
        for x, p in zip(xs, cols):
            label = getattr(p, "label", data.FACTIONS[p.faction].name)
            blit_text(surf, fit_text(label, cw - 8, 14, True), (x, y), 14, p.color, bold=True,
                      anchor="midtop")
            blit_text(surf, fit_text(data.FACTIONS[p.faction].name, cw - 8, 11), (x, y + 18), 11,
                      Theme.TEXT_DIM, anchor="midtop", shadow=False)
            st, scol = self.player_status(w, p)
            if st:
                blit_text(surf, st, (x, y + 32), 11, scol, bold=True, anchor="midtop",
                          shadow=False)
        y += 54
        for i, (key, label) in enumerate(STAT_ROWS):
            row = pygame.Rect(c.x + 8, y - 4, c.w - 16, 30)
            if i % 2 == 0:
                pygame.draw.rect(surf, (26, 24, 21), row)
            blit_text(surf, fit_text(label, self.LABEL_W - 20, 16), (c.x + 20, row.centery), 16,
                      Theme.TEXT, anchor="midleft")
            for j, (x, p) in enumerate(zip(xs, cols)):
                blit_text(surf, str(int(p.stats.get(key, 0))), (x, row.centery), 16,
                          Theme.AMBER if j == 0 else Theme.TEXT_DIM, bold=True, anchor="center")
            y += 30
        blit_text(surf, f"Game time {saveload.format_game_time(w.time)}", (c.centerx, y + 12), 15,
                  Theme.TEXT_DIM, anchor="midtop")


# ---------------------------------------------------------------------------
# loading screen helpers
# ---------------------------------------------------------------------------

RICH_TIP = (f"Rich oil fields glint gold: rigs pump {data.RICH_FIELD_PUMP_MULT - 1:.0%} faster "
            "there, and they hold twice the oil.")
SLOW_GROUND_TIP = ("Dunes, dead forests and wreck fields slow ground units down - "
                   "roads are the fast way.")
TIPS = (
    "Plant oil rigs on oil fields - harvesters carry the oil to your refinery.",
    "Every refinery comes with a free harvester; more are built in the factory.",
    "Low power halves production and repair speed and silences powered towers.",
    "The main building, barracks and light towers need no energy.",
    "The main building's machine cannon defends against ground and air attacks.",
    "Barracks unlock the factory, the heliport and the com station.",
    "Skyguard / Flak jeeps shred helicopters and still hurt ground units.",
    "Medics heal nearby infantry automatically.",
    "Ctrl+1..9 stores a control group, 1..9 recalls it.",
    "Double-click a unit to select all units of that type on screen.",
    "Right-click a production button to cancel and get a refund.",
    "Hold the middle mouse button to drag the map.",
    "The minimap needs radar: build a com station and keep it powered.",
    "Rocket trucks: press F, then click an area to fire a salvo of 8 rockets.",
    "Heavy helicopters switch between transport and bomber mode only on a heliport (G).",
    "Right-click your repair station with damaged vehicles or helicopters selected.",
    "Flak towers stop helicopters, cannon towers stop tanks - neither hits the other.",
    "Press A, then click anything - even the ground or your own units - to force-attack it.",
    "Helicopters land on a heliport with L to rearm - one at a time per pad.",
    "A bulldozer repairs damaged buildings for oil: right-click them.",
    "Switch off buildings you do not need (O) to save energy.",
    "Sell a building for 80% of its price - click SELL twice.",
    "Park a vehicle on the repair pad to sell it for 80% of its price.",
    "Com station RECON (R) reveals any spot of the map for 10 seconds.",
    "Concrete walls: pick the wall, then press and drag a line on the map.",
    "The science center sells upgrades: bigger cannons, deeper drills and more.",
    "Coalition snipers stay hidden while they stand still - and mark targets with M.",
    "Fortified Artillery between a sniper mark's rings bombards it with FIRE AT MARK (T).",
    "Raider flamethrowers burn infantry and buildings - and set oil rigs on fire.",
    "Barrel Slingers lob burning oil far away, but cannot hit anything close by.",
    "Fire hurts everyone on the ground, your own troops too - units steer around it.",
    "The Raiders' Napalm upgrade makes every fire burn longer and hotter.",
    "Coalition cruise missiles hit any spot you can see - scout the target first.",
    "Engineers repair vehicles in the field and sabotage enemy buildings.",
    "Heavy vehicles crush enemy infantry - keep your troopers out of their way.",
    RICH_TIP,
    SLOW_GROUND_TIP,
)


def draw_loading(surf: pygame.Surface, backdrop: Backdrop, stage: str, progress: float,
                 tip: str) -> None:
    """Loading screen: dimmed backdrop, title, progress bar, stage and tip."""
    backdrop.draw(surf)
    w, h = surf.get_size()
    surf.blit(dim_overlay((w, h), 110), (0, 0))
    timg = title_image(max(40, int(h * 0.09)))
    surf.blit(timg, timg.get_rect(midtop=(w // 2, int(h * 0.14))))
    bar = pygame.Rect(0, 0, min(640, w - 80), 26)
    bar.center = (w // 2, int(h * 0.64))
    frame = bar.inflate(14, 14)
    surf.blit(metal_panel(frame.w, frame.h, seed=4, rivets=False), frame)
    surf.blit(inset_panel(bar.w, bar.h), bar)
    fill = pygame.Rect(bar.x + 2, bar.y + 2, int((bar.w - 4) * max(0.0, min(1.0, progress))), bar.h - 4)
    if fill.w > 0:
        surf.blit(metal_panel(fill.w, fill.h, (150, 96, 30), rivets=False, seed=9, rust=0.3,
                              border=1), fill)
    blit_text(surf, f"{stage}  {int(progress * 100)}%", (w // 2, bar.y - 22), 18, Theme.AMBER,
              bold=True, anchor="center")
    tip_img = text("TIP: " + tip, 15, Theme.TEXT, shadow=True)
    band = pygame.Rect(0, 0, tip_img.get_width() + 40, tip_img.get_height() + 12)
    band.center = (w // 2, bar.bottom + 34)
    surf.blit(dim_overlay(band.size, 170), band)
    surf.blit(tip_img, tip_img.get_rect(center=band.center))
