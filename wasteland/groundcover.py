"""Scenery of the wasteland (ARCHITECTURE.md section 107): plants, stones, road furniture,
wind-blown sand and tracks, baked into the ground by :class:`terrain.TerrainRenderer`.

Drawing only: nothing here blocks a unit, can be hit or is known to the simulation.
Every sprite is drawn ``SS`` times too large and scaled down, which gives smooth edges.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import pygame

from . import terrain as tr
from .mapgen import (BRIDGE, CLIFF, DIRT, MOUNTAIN, OIL, RAMP, ROAD, ROCK, RUBBLE, RUIN, SAND,
                     WATER)
from .settings import TILE

SS = 3
Sprite = Tuple[pygame.Surface, Tuple[int, int]]
SHADOW = (24, 16, 10, 84)


class _Canvas:
    """A supersampled sprite; coordinates in px around the ground point (0, 0)."""

    def __init__(self, x0, y0, x1, y1, tint=(120, 100, 76)):
        self.x0, self.y0, self.w, self.h = x0, y0, x1 - x0, y1 - y0
        # (transparent pixels carry the tint, so scaling down gives no dark fringe)
        self.s = pygame.Surface((self.w * SS, self.h * SS), pygame.SRCALPHA)
        self.s.fill((*tint, 0))

    def _p(self, pts):
        return [((x - self.x0) * SS, (y - self.y0) * SS) for x, y in pts]

    def poly(self, col, pts):
        if len(pts) >= 3:
            pygame.draw.polygon(self.s, col, self._p(pts))

    def line(self, col, a, b, w=1.0):
        (ax, ay), (bx, by) = self._p((a, b))
        pygame.draw.line(self.s, col, (ax, ay), (bx, by), max(1, round(w * SS)))

    def lines(self, col, pts, w=1.0):
        pygame.draw.lines(self.s, col, False, self._p(pts), max(1, round(w * SS)))

    def oval(self, col, x, y, rx, ry, w=0):
        (px, py), = self._p(((x - rx, y - ry),))
        pygame.draw.ellipse(self.s, col, (px, py, rx * 2 * SS, ry * 2 * SS), round(w * SS))

    def soft(self, col, x, y, rx, ry, power=1.4):
        """A blob that fades out towards its rim."""
        g = tr._radial(24, col[:3], col[3] if len(col) > 3 else 255, power)
        g = pygame.transform.smoothscale(g, (max(2, int(rx * 2 * SS)), max(2, int(ry * 2 * SS))))
        (px, py), = self._p(((x - rx, y - ry),))
        self.s.blit(g, (px, py))

    def done(self) -> Sprite:
        return pygame.transform.smoothscale(self.s, (self.w, self.h)), (self.x0, self.y0)


def _blob(rng, x, y, rx, ry, n=9, rough=0.22):
    o = rng.uniform(0, 6.28)
    return [(x + math.cos(o + k * math.tau / n) * rx * rng.uniform(1 - rough, 1 + rough),
             y + math.sin(o + k * math.tau / n) * ry * rng.uniform(1 - rough, 1 + rough))
            for k in range(n)]


def _shade(c, k):
    return tr._scale_color(c, k)


# ---------------------------------------------------------------------------
# sprites
# ---------------------------------------------------------------------------

def crater(rng, r) -> Sprite:
    """A shell hole: torn rim, dark throw-out rays, a shaded bowl with its lit far wall."""
    e = int(r * 2.2) + 3
    c = _Canvas(-e, -e, e, e, (110, 90, 68))
    c.soft((34, 27, 20, 120), 0, 0, r * 1.9, r * 1.7, 1.0)
    for _ in range(int(9 + r * 0.7)):                                  # throw-out
        a, d = rng.uniform(0, math.tau), rng.uniform(1.3, 2.05) * r
        b = rng.uniform(0.05, 0.16)
        col = (48, 38, 29, 80) if rng.random() < 0.6 else (196, 172, 134, 80)
        c.poly(col, [(math.cos(a - b) * r * 0.9, math.sin(a - b) * r * 0.8),
                     (math.cos(a) * d, math.sin(a) * d * 0.88),
                     (math.cos(a + b) * r * 0.9, math.sin(a + b) * r * 0.8)])
    rim = _blob(rng, 0, 0, r, r * 0.86, 15, 0.09)
    c.poly((58, 46, 35, 220), [(x + 0.9, y + 1.0) for x, y in rim])
    c.poly((186, 160, 122, 235), [(x - 0.5, y - 0.6) for x, y in rim])
    c.poly((134, 110, 82, 255), [(x * 0.92, y * 0.92) for x, y in rim])
    c.poly((62, 49, 38, 255), [(x * 0.78, y * 0.78) for x, y in rim])
    c.poly((128, 104, 78, 255), [(x * 0.62 + r * 0.13, y * 0.6 + r * 0.17) for x, y in rim])
    c.poly((92, 74, 56, 255), [(x * 0.54 + r * 0.04, y * 0.52 + r * 0.07) for x, y in rim])
    c.poly((46, 37, 29, 255), [(x * 0.38 - r * 0.04, y * 0.36) for x, y in rim])
    for _ in range(int(r * 0.9)):
        a, d = rng.uniform(0, math.tau), rng.uniform(0.9, 1.7) * r
        x, y, q = math.cos(a) * d, math.sin(a) * d * 0.88, rng.uniform(0.5, 1.5)
        c.oval((30, 23, 17, 110), x + 0.6, y + 0.7, q, q * 0.8)
        c.oval((150, 128, 100), x, y, q, q * 0.8)
    return c.done()


def boulders(rng) -> Sprite:
    """One to four facetted stones."""
    c = _Canvas(-20, -18, 20, 14, (110, 98, 84))
    n = rng.randint(1, 4)
    base = rng.choice(((142, 126, 104), (128, 118, 104), (152, 128, 98)))
    st = sorted(((rng.uniform(-10, 10) if k else 0.0, rng.uniform(-5, 6) if k else 0.0,
                  rng.uniform(2.0, 4.2) if k else rng.uniform(4.0, 7.0)) for k in range(n)),
                key=lambda t: t[1])
    for x, y, r in st:
        c.poly(SHADOW, _blob(rng, x + r * 0.6, y + r * 0.35, r * 1.2, r * 0.7))
    for x, y, r in st:
        body = _blob(rng, x, y - r * 0.3, r, r * 0.82, 8, 0.14)
        c.poly(_shade(base, 0.55), body)
        c.poly(base, [(px - (px - x) * 0.14 - r * 0.1, py - r * 0.18) for px, py in body])
        c.poly(_shade(base, 1.24), [(x + (px - x) * 0.55 - r * 0.26, y - r * 0.62
                                     + (py - y + r * 0.3) * 0.5) for px, py in body])
        c.line((*_shade(base, 0.62), 200), (x - r * 0.1, y - r * 0.7), (x + r * 0.35, y + r * 0.2),
               0.4)
    return c.done()


def tuft(rng, green: float = 0.0) -> Sprite:
    """Dry grass (``green`` > 0: near water)."""
    c = _Canvas(-13, -13, 13, 7, (140, 122, 74))
    dry = ((176, 152, 92), (150, 130, 78), (196, 172, 112), (120, 104, 62))
    wet = ((104, 128, 62), (84, 108, 54), (132, 146, 76), (68, 88, 46))
    for _ in range(rng.randint(2, 4)):
        x, y = rng.uniform(-7, 7), rng.uniform(-3, 4)
        c.soft((30, 22, 12, 90), x + 1.5, y + 0.5, 4.5, 2.2)
        for _k in range(rng.randint(7, 11)):
            a, ln = rng.uniform(-1.15, 1.15), rng.uniform(3.5, 7.5)
            col = rng.choice(wet if rng.random() < green else dry)
            tip = (x + math.sin(a) * ln, y - math.cos(a) * ln * 0.85)
            mid = (x + math.sin(a) * ln * 0.4, y - math.cos(a) * ln * 0.5)
            c.lines(col, [(x + a * 0.8, y), mid, tip], 0.5)
    return c.done()


def scrub(rng, green: float = 0.0) -> Sprite:
    """A low thorn bush: leaf clumps lit from the north-west."""
    c = _Canvas(-16, -16, 17, 10, (96, 96, 60))
    leaf = (92, 112, 58) if rng.random() < green else rng.choice(
        ((124, 118, 70), (108, 108, 66), (132, 112, 72)))
    r = rng.uniform(5, 8.5)
    c.soft((20, 14, 8, 130), 3.0, 2.0, r * 1.45, r * 0.8, 1.0)
    for _ in range(6):
        a = rng.uniform(math.pi * 1.05, math.pi * 1.95)
        c.line((82, 64, 44), (0, 0), (math.cos(a) * r, math.sin(a) * r * 0.8), 0.5)
    for k in range(46):
        a, d = rng.uniform(0, math.tau), r * math.sqrt(rng.random())
        x, y = math.cos(a) * d, -r * 0.42 + math.sin(a) * d * 0.72
        lit = 1.0 - 0.32 * (x + y) / r + rng.uniform(-0.14, 0.14)
        q = rng.uniform(0.8, 1.7) * (1.2 if k < 18 else 0.85)
        c.oval(_shade(leaf, max(0.45, min(1.45, lit * (0.72 if k < 18 else 1.0)))), x, y, q, q * 0.8)
    return c.done()


def cactus(rng) -> Sprite:
    """A saguaro with arms, or a group of barrel cacti."""
    c = _Canvas(-14, -30, 24, 9, (78, 100, 62))
    g = rng.choice(((92, 118, 70), (104, 122, 78), (82, 108, 74)))

    def limb(pts, w):
        c.lines(_shade(g, 0.6), pts, w)
        c.lines(g, [(x - 0.3, y - 0.1) for x, y in pts], w * 0.72)
        c.lines(_shade(g, 1.35), [(x - w * 0.24, y) for x, y in pts], w * 0.2)
        c.oval(_shade(g, 1.1), pts[-1][0] - 0.2, pts[-1][1], w * 0.42, w * 0.42)
    if rng.random() < 0.65:
        h = rng.uniform(17, 25)
        c.line(SHADOW, (0, 1), (h * 0.75, h * 0.24), 3)
        limb([(0, 1), (0, -h)], 4.0)
        for s in (-1, 1):
            if rng.random() < 0.8:
                y, up = -h * rng.uniform(0.3, 0.55), h * rng.uniform(0.25, 0.4)
                limb([(s * 1.4, y), (s * 5.4, y), (s * 5.8, y - up)], 2.8)
    else:
        for x, y, r in ((0, 0, 4.6), (6.4, 2.2, 3.2), (-5.4, 2.6, 2.7))[:rng.randint(1, 3)]:
            c.oval(SHADOW, x + r * 0.7, y + 0.6, r * 1.2, r * 0.6)
            c.oval(_shade(g, 0.62), x, y - r * 0.5, r, r * 0.95)
            c.oval(g, x - 0.4, y - r * 0.6, r * 0.8, r * 0.78)
            for k in (-0.5, 0.0, 0.5):
                c.line(_shade(g, 0.72), (x + k * r * 0.6, y - r * 1.25), (x + k * r * 1.2, y), 0.4)
            c.oval((206, 96, 84), x - 0.2, y - r * 1.3, 0.9, 0.7)
    return c.done()


def tree(rng) -> Sprite:
    """A dead tree: a twisted trunk, forked branches and its shadow."""
    c = _Canvas(-22, -40, 34, 12, (90, 74, 58))
    col = rng.choice(((104, 86, 66), (118, 100, 80), (90, 76, 62)))
    segs = []

    def grow(x, z, a, ln, w, depth):
        x2, z2 = x + math.sin(a) * ln, z + math.cos(a) * ln
        m = ((x + x2) / 2 + rng.uniform(-0.12, 0.12) * ln, (z + z2) / 2)
        segs.append(((x, z), m, (x2, z2), w))
        if depth:
            for s in rng.sample((-1, 1, 0.2), rng.randint(2, 3)):
                grow(x2, z2, a * 0.7 + s * rng.uniform(0.35, 0.8), ln * rng.uniform(0.58, 0.76),
                     w * 0.62, depth - 1)
    grow(0.0, 0.0, rng.uniform(-0.18, 0.18), rng.uniform(10, 13), 3.0, 4)
    for p in segs:
        c.lines((24, 16, 10, 66), [(x + z * 0.62, z * 0.2) for x, z in p[:3]], max(0.6, p[3] * 0.8))
    for a in (-0.9, 0.2, 1.0):                                         # roots
        c.line(_shade(col, 0.7), (0, 0), (math.sin(a) * 4, 1.4), 1.0)
    for p in segs:
        c.lines(_shade(col, 0.62), [(x, -z) for x, z in p[:3]], max(0.45, p[3]))
        if p[3] > 0.7:
            c.lines(_shade(col, 1.25), [(x - p[3] * 0.2, -z) for x, z in p[:3]], p[3] * 0.45)
    return c.done()


def reeds(rng) -> Sprite:
    c = _Canvas(-13, -18, 13, 6, (96, 110, 60))
    c.soft((24, 30, 20, 110), 1, 1, 9, 3.4)
    for _ in range(rng.randint(12, 20)):
        x, y = rng.uniform(-8, 8), rng.uniform(-2, 3)
        a, ln = rng.uniform(-0.3, 0.3), rng.uniform(7, 13)
        tip = (x + a * ln, y - ln)
        c.line(rng.choice(((112, 128, 66), (88, 106, 54), (150, 146, 84), (72, 90, 48))),
               (x, y), tip, 0.5)
        if rng.random() < 0.3:
            c.line((96, 66, 42), tip, (tip[0] - a, tip[1] + 2.6), 1.2)
    return c.done()


def drift(rng, col=(206, 176, 128)) -> Sprite:
    """Sand blown over asphalt and rubble: soft tongues along the wind."""
    c = _Canvas(-34, -18, 34, 18, col)
    for _ in range(rng.randint(3, 5)):
        x, y = rng.uniform(-12, 12), rng.uniform(-6, 6)
        c.soft((*tr._mix(col, (182, 150, 104), rng.random()), rng.randint(150, 215)), x, y,
               rng.uniform(12, 20), rng.uniform(4, 9), 0.9)
    for _ in range(5):                                                 # ripples on it
        x, y = rng.uniform(-14, 4), rng.uniform(-6, 6)
        c.lines((238, 214, 170, 80), [(x + k * 3, y + math.sin(k) * 0.7) for k in range(6)], 0.5)
    return c.done()


def tracks(rng) -> Sprite:
    """Old wheel tracks: two curved, half blown over ruts."""
    c = _Canvas(-52, -52, 52, 52, (112, 88, 60))
    a, bend = rng.uniform(0, math.pi), rng.uniform(-0.02, 0.02)
    ln = rng.randint(26, 40)
    x, y = -math.cos(a) * ln * 1.2, -math.sin(a) * ln * 1.2
    for k in range(ln):
        a += bend
        x, y = x + math.cos(a) * 2.4, y + math.sin(a) * 2.4
        if max(abs(x), abs(y)) > 45:
            continue
        nx, ny = -math.sin(a), math.cos(a)
        f = min(k, ln - k) / 8.0
        al = int(88 * min(1.0, f) * rng.uniform(0.55, 1.0))
        for s in (-4.4, 4.4):
            p, q = (x + nx * (s - 1.3), y + ny * (s - 1.3)), (x + nx * (s + 1.3), y + ny * (s + 1.3))
            c.line((84, 62, 40, al), p, q, 1.1)
            c.line((230, 204, 158, al // 2), (p[0] + 0.8, p[1] + 1.0), (q[0] + 0.8, q[1] + 1.0), 0.6)
    return c.done()


def mudcracks(rng) -> Sprite:
    """A dried-out puddle: pale clods between dark cracks."""
    c = _Canvas(-30, -22, 30, 22, (150, 124, 92))
    c.soft((176, 150, 114, 150), 0, 0, 29, 21, 0.7)
    pts = {}
    for i in range(-5, 6):
        for j in range(-4, 5):
            pts[i, j] = (i * 6.0 + (j % 2) * 3 + rng.uniform(-1.6, 1.6),
                         j * 5.0 + rng.uniform(-1.4, 1.4))
    for (i, j), (x, y) in pts.items():
        d = math.hypot(x / 28, y / 20)
        if d > 0.95:
            continue
        for o in ((1, 0), (0, 1), (-1, 1) if j % 2 == 0 else (1, 1)):
            q = pts.get((i + o[0], j + o[1]))
            if q and rng.random() < 0.85:
                al = int(190 * (1 - d))
                c.line((68, 50, 36, al), (x, y), q, 0.7)
                c.line((214, 190, 150, al // 2), (x + 0.6, y + 0.8), (q[0] + 0.6, q[1] + 0.8), 0.4)
    return c.done()


def ribs(rng) -> Sprite:
    """The skeleton of a big animal, half buried."""
    c = _Canvas(-24, -16, 24, 12, (200, 190, 166))
    bone, dark = (226, 216, 192), (150, 136, 112)
    c.soft((30, 22, 14, 80), 2, 2, 20, 7)
    for k in range(7):                                                 # ribs, both sides
        x, h = -6 + k * 3.2, 7.5 - abs(k - 2.5) * 0.9
        for off, col in ((0.7, dark), (0.0, bone)):
            c.lines(col, [(x + off, 0), (x + 1.6 + off, -h * 0.7), (x + 0.4 + off, -h)], 0.8)
            c.lines(col, [(x + off, 0.4), (x + 1.8 + off, h * 0.5), (x + 1.0 + off, h * 0.75)], 0.7)
    c.lines(dark, [(-9, 0.8), (4, 0.4), (18, 1.6)], 1.4)
    c.lines(bone, [(-9, 0), (4, -0.4), (18, 0.8)], 1.1)
    c.poly(dark, _blob(rng, -13.5, 1.0, 5, 3.4, 9, 0.05))              # skull with horns
    c.poly(bone, _blob(rng, -14, 0.2, 4.7, 3.1, 9, 0.05))
    c.oval((46, 36, 28), -14.6, -0.6, 1.0, 0.9)
    c.lines(bone, [(-11, -2.4), (-10, -6), (-13, -8.4)], 0.9)
    c.lines(bone, [(-11, 2.8), (-9.4, 6), (-12, 8.2)], 0.9)
    s, a = c.done()
    if rng.random() < 0.5:
        s = pygame.transform.flip(s, True, False)
    return s, a


def pole(rng) -> Sprite:
    """A leaning telegraph pole with torn wires."""
    c = _Canvas(-20, -46, 40, 8, (92, 72, 54))
    h, lean = rng.uniform(32, 40), rng.uniform(-3.5, 3.5)
    c.line(SHADOW, (0, 0), (h * 0.8, h * 0.26), 1.6)
    top = (lean, -h)
    c.line((66, 50, 38), (0, 0), top, 2.4)
    c.line((132, 106, 80), (-0.5, 0), (top[0] - 0.5, top[1]), 1.0)
    for t in (0.86, 0.97):
        x, y = lean * t, -h * t
        tilt = rng.uniform(-1.6, 1.6)
        c.line((72, 54, 40), (x - 8, y + tilt), (x + 8, y - tilt), 1.6)
        c.line((140, 112, 84), (x - 8, y + tilt - 0.5), (x + 8, y - tilt - 0.5), 0.5)
        for s in (-7, -3.5, 3.5, 7):
            c.line((176, 196, 190), (x + s, y - tilt * s / 8), (x + s, y - tilt * s / 8 - 2), 1.0)
    for s in (-7, 6):                                                  # hanging wire
        x, y = lean * 0.97 + s, -h * 0.97
        c.lines((40, 36, 34, 200), [(x, y), (x + s * 0.5, y + 9), (x + s * 0.35, y + 18)], 0.4)
    c.oval((112, 92, 68), 0, 0.4, 3.0, 1.5)
    return c.done()


def lamp(rng) -> Sprite:
    """A bent, dead street lamp."""
    c = _Canvas(-22, -36, 32, 7, (96, 96, 92))
    s, h = rng.choice((-1, 1)), rng.uniform(24, 30)
    bend = rng.choice((0.0, 0.0, 7.0))
    c.line(SHADOW, (0, 0), (h * 0.75, h * 0.24), 1.2)
    p = [(0, 0), (s * bend * 0.2, -h * 0.6), (s * (2 + bend * 0.6), -h), (s * (9 + bend), -h + bend)]
    c.lines((56, 56, 54), p, 1.9)
    c.lines((150, 146, 136), [(x - 0.4, y - 0.2) for x, y in p], 0.6)
    x, y = p[-1]
    c.poly((70, 68, 64), [(x - 3, y - 1), (x + 3, y - 1), (x + 2, y + 1.6), (x - 2, y + 1.6)])
    c.oval((108, 100, 90), 0, 0.2, 2.2, 1.2)
    return c.done()


def sign(rng, k: int = 0) -> Sprite:
    """A crooked road sign with bullet holes."""
    c = _Canvas(-12, -22, 20, 6, (140, 130, 110))
    a = rng.uniform(-3, 3)
    c.line(SHADOW, (0, 0), (12, 4), 1.4)
    c.line((86, 82, 76), (0, 0), (a, -15), 1.3)
    x, y = a, -15
    if k == 0:
        p, col = [(x, y - 6), (x + 6, y + 4), (x - 6, y + 4)], (206, 168, 62)
    elif k == 1:
        p, col = [(x - 7, y - 4), (x + 7, y - 4 + a * 0.4), (x + 7, y + 3 + a * 0.4),
                  (x - 7, y + 3)], (72, 110, 96)
    else:
        p, col = _blob(random.Random(1), x, y, 5.4, 5.2, 8, 0.0), (168, 62, 46)
    c.poly(_shade(col, 0.5), [(q[0] + 0.7, q[1] + 0.8) for q in p])
    c.poly(col, p)
    c.lines((226, 218, 196), p + p[:1], 0.6)
    for _ in range(3):
        c.oval((40, 34, 30), x + rng.uniform(-3, 3), y + rng.uniform(-1, 2), 0.6, 0.6)
    return c.done()


def _prisms(c: _Canvas, items) -> None:
    """Upright boxes: ``(corner points on the ground, z0, z1, colour)``."""
    for pts, z0, z1, col in items:
        big = c._p(pts)
        tr.draw_prism(c.s, big, z0 * SS, z1 * SS, col)


def _rect(a, x0, y0, x1, y1, ox=0.0, oy=0.0):
    ca, sa = math.cos(a), math.sin(a)
    return [(ox + x * ca - y * sa, oy + x * sa + y * ca)
            for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def barrier(rng) -> Sprite:
    """Concrete road blocks, one knocked over."""
    c = _Canvas(-28, -16, 30, 16, (150, 144, 132))
    a = rng.uniform(-0.5, 0.5)
    for k in range(rng.randint(2, 3)):
        x, b = -14 + k * 14, a + rng.uniform(-0.25, 0.25)
        p = _rect(b, -6, -1.7, 6, 1.7, x * math.cos(a), x * math.sin(a))
        c.poly(SHADOW, [(q[0] + 3, q[1] + 1.6) for q in p])
        _prisms(c, [(p, 0, 5.0, rng.choice(((158, 152, 140), (140, 134, 124))))])
        q = _rect(b, -6, -0.7, 6, 0.7, x * math.cos(a), x * math.sin(a) - 5 * tr.HEIGHT_SCALE)
        for t in (0.1, 0.45, 0.8):                                     # faded warning stripes
            m = [(q[0][0] + (q[1][0] - q[0][0]) * u, q[0][1] + (q[1][1] - q[0][1]) * u)
                 for u in (t, t + 0.14)]
            c.line((186, 92, 56), (m[0][0], m[0][1] + 0.6), (m[1][0], m[1][1] + 0.6), 1.6)
    return c.done()


def tyres(rng) -> Sprite:
    c = _Canvas(-14, -14, 16, 10, (52, 48, 45))
    for _ in range(rng.randint(2, 5)):
        x, y, n = rng.uniform(-7, 7), rng.uniform(-3, 5), rng.randint(1, 3)
        c.oval(SHADOW, x + 2, y + 1, 4.6, 2.8)
        for k in range(n):
            z = y - k * 1.9
            c.oval((28, 26, 25), x, z + 0.7, 4.0, 2.8)
            c.oval((66, 61, 57), x, z - 0.3, 3.8, 2.6)
            c.oval((34, 31, 29), x, z - 0.2, 1.9, 1.2)
    return c.done()


def truck(rng) -> Sprite:
    """The rusted shell of a lorry or bus."""
    c = _Canvas(-32, -30, 34, 26, (112, 72, 46))
    a = rng.choice((0.0, math.pi / 2, math.pi, -math.pi / 2)) + rng.uniform(-0.3, 0.3)
    col = rng.choice(((132, 78, 46), (118, 100, 74), (92, 100, 92), (142, 112, 60)))
    c.soft((18, 13, 9, 120), 2, 3, 27, 18)
    c.poly(SHADOW, [(x + 5, y + 4) for x, y in _rect(a, -19, -6, 19, 6)])
    it = [(_rect(a, x - 2.6, y - 1.1, x + 2.6, y + 1.1), 0, 4, (36, 33, 31))
          for x in (-13, -7, 13) for y in (-5.8, 5.8) if rng.random() < 0.85]
    it.append((_rect(a, -19, -5.6, 19, 5.6), 2, 4.4, _shade(col, 0.6)))
    bus = rng.random() < 0.4
    body = [(_rect(a, -19, -5.6, 7 if not bus else 19, 5.6), 4.4, 11 if bus else 7.4, col)]
    cab = [] if bus else [(_rect(a, 9, -5.2, 18, 5.2), 4.4, 12, _shade(col, 0.82))]
    order = body + cab
    if math.sin(a) < 0:                                                # the nearer part last
        order.reverse()
    _prisms(c, it + order)
    top = (11 if bus else 7.4) * tr.HEIGHT_SCALE
    if bus:
        for k in range(4):
            c.poly((34, 28, 24, 230), _rect(a, -15 + k * 8, -3.4, -10 + k * 8, 3.4, 0, -top))
    else:                                                              # an open, empty bed
        c.poly((52, 40, 31, 255), _rect(a, -17.4, -4.2, 5.6, 4.2, 0, -top))
        for k in range(5):
            r = _rect(a, -16 + k * 4.6, -4.2, -15.2 + k * 4.6, 4.2, 0, -top)
            c.poly((96, 70, 50, 255), r)
        c.poly((40, 44, 46, 255), _rect(a, 14.4, -4.2, 17.2, 4.2, 0, -12 * tr.HEIGHT_SCALE))
    for _ in range(9):
        c.soft((*rng.choice(((152, 78, 38), (54, 36, 26), (176, 104, 56))), 150),
               rng.uniform(-13, 13) * math.cos(a), rng.uniform(-12, 12) * math.sin(a) - top,
               rng.uniform(1, 3), rng.uniform(1, 2.4))
    return c.done()


def skid(rng) -> Sprite:
    """Skid marks and an oil spill on the asphalt."""
    c = _Canvas(-26, -26, 26, 26, (30, 28, 27))
    a, b = rng.uniform(0, math.pi), rng.uniform(-0.09, 0.09)
    for s in (-3.6, 3.6):
        x, y, t, p = -math.cos(a) * 20 - math.sin(a) * s, -math.sin(a) * 20 + math.cos(a) * s, a, []
        for _ in range(16):
            p.append((x, y))
            t += b
            x, y = x + math.cos(t) * 2.4, y + math.sin(t) * 2.4
        c.lines((22, 21, 20, 120), p, 1.8)
    if rng.random() < 0.5:
        c.soft((16, 15, 17, 190), rng.uniform(-9, 9), rng.uniform(-9, 9), 8, 6, 0.6)
    return c.done()


def manhole(rng) -> Sprite:
    c = _Canvas(-8, -7, 8, 7, (60, 58, 56))
    c.oval((34, 33, 32), 0, 0, 5.4, 4.6)
    if rng.random() < 0.3:
        c.oval((14, 13, 12), 0.2, 0.3, 4.4, 3.6)
    else:
        c.oval((104, 98, 90), 0, 0, 4.6, 3.8)
        for k in (-2, 0, 2):
            c.line((58, 55, 52), (-3.4, k), (3.4, k), 0.7)
            c.line((58, 55, 52), (k, -3), (k, 3), 0.5)
    return c.done()


def wet_stones(rng) -> Sprite:
    """Stones that break the surface of the shallows, with a ring of foam."""
    c = _Canvas(-14, -10, 14, 9, (120, 130, 116))
    for _ in range(rng.randint(1, 4)):
        x, y, r = rng.uniform(-8, 8), rng.uniform(-4, 4), rng.uniform(1.6, 3.6)
        c.oval((206, 212, 192, 120), x, y + 0.6, r * 1.45, r * 0.95)
        c.oval((50, 58, 50), x, y, r * 1.05, r * 0.75)
        c.oval((124, 122, 108), x - 0.2, y - 0.8, r * 0.9, r * 0.6)
        c.oval((168, 162, 142), x - r * 0.25, y - 1.1, r * 0.45, r * 0.28)
    return c.done()


def make_sprites(rng: random.Random) -> Dict[str, List[Sprite]]:
    """All scenery sprites by kind."""
    def n(f, k, *a):
        return [f(rng, *a) for _ in range(k)]
    return {
        "crater": [crater(rng, r) for r in (9, 12, 15, 19, 24)],
        "tree": n(tree, 8), "boulders": n(boulders, 10), "tuft": n(tuft, 8),
        "lush": n(tuft, 6, 0.75), "scrub": n(scrub, 6), "bush": n(scrub, 6, 0.25),
        "green": n(scrub, 6, 0.8),
        "cactus": n(cactus, 7), "reeds": n(reeds, 6), "drift": n(drift, 6),
        "tracks": n(tracks, 7), "mud": n(mudcracks, 4), "bones": n(ribs, 4),
        "pole": n(pole, 4), "lamp": n(lamp, 4), "sign": [sign(rng, k % 3) for k in range(6)], "barrier": n(barrier, 4),
        "tyres": n(tyres, 4), "truck": n(truck, 6), "skid": n(skid, 5), "manhole": n(manhole, 3),
        "wetstone": n(wet_stones, 5),
    }


# ---------------------------------------------------------------------------
# placement
# ---------------------------------------------------------------------------

#: kinds painted flat on the ground (below everything that stands up)
FLAT = frozenset(("drift", "tracks", "mud", "skid", "manhole", "crater", "scorch"))
#: living things (none in a radiation zone)
PLANTS = frozenset(("tuft", "lush", "scrub", "bush", "green", "cactus", "reeds", "tree"))
#: kinds that reach up into the tiles north of them
TALL = frozenset(("pole", "lamp", "tree", "cactus"))

#: ground kind -> (chance, decal kind), tried once per tile
_COVER = {
    SAND: ((0.040, "tuft"), (0.014, "scrub"), (0.010, "boulders"), (0.007, "cactus"),
           (0.0045, "tracks"), (0.003, "tree"), (0.0008, "bones"), (0.0008, "tyres")),
    DIRT: ((0.055, "tuft"), (0.026, "scrub"), (0.014, "boulders"), (0.016, "mud"),
           (0.006, "tree"), (0.005, "tracks"), (0.003, "cactus"), (0.0008, "bones")),
    ROCK: ((0.055, "boulders"), (0.020, "tuft"), (0.010, "scrub")),
    RUBBLE: ((0.040, "drift"), (0.018, "tuft"), (0.008, "tyres"), (0.004, "truck")),
    ROAD: ((0.060, "drift"), (0.022, "skid"), (0.012, "manhole"), (0.006, "barrier"),
           (0.004, "truck"), (0.003, "tyres")),
}
_SHORE = ((0.16, "reeds"), (0.14, "lush"), (0.07, "green"), (0.04, "boulders"))


def place(m, rng: random.Random, blocked, n_variants: Dict[str, int]) -> List[tuple]:
    """Scatter the scenery: ``(kind, variant, world x, world y)`` in px.

    ``blocked(x, y, i)`` says which tiles stay clear (starts, compounds, rails, rims).
    On a hand-made map (section 120) every tile has its own random stream: a change to the
    map in the editor then only changes the ground around it."""
    w, h, t = m.width, m.height, m.tiles
    wet = (WATER, BRIDGE)
    out = []

    def tile(x, y):
        return t[y * w + x] if 0 <= x < w and 0 <= y < h else MOUNTAIN

    def add(kind, x, y, jitter=11.0):
        if kind in TALL and (y < 2 or blocked(x, y - 1, (y - 1) * w + x)
                             or blocked(x, y - 2, (y - 2) * w + x)):
            return
        out.append((kind, rng.randrange(n_variants[kind]),
                    x * TILE + 16 + rng.uniform(-jitter, jitter),
                    y * TILE + 16 + rng.uniform(-jitter, jitter)))
    # plants grow in patches
    g, gw = 6, w // 6 + 2
    lush = [rng.random() for _ in range(gw * (h // g + 2))]
    own = rng.randrange(1 << 30) << 20 if getattr(m, "custom", None) is not None else None
    for y in range(h):
        for x in range(w):
            i = y * w + x
            tt = t[i]
            if own is not None:
                rng.seed(own | i)
            r = rng.random()
            if tt in wet:
                if r < 0.05 and any(tile(x + a, y + b) in (SAND, DIRT, ROCK) for a, b in
                                    ((1, 0), (-1, 0), (0, 1), (0, -1))) and not blocked(x, y, i):
                    add("wetstone" if r < 0.03 else "reeds", x, y, 6.0)
                continue
            rows = _COVER.get(tt)
            if rows is None or r > 0.42 or blocked(x, y, i):
                continue
            if tt in (SAND, DIRT) and any(tile(x + a, y + b) in wet for a, b in
                                          ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))):
                rows = _SHORE
            elif tt in (SAND, DIRT, ROCK):
                near = [tile(x + a, y + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
                if MOUNTAIN in near and r < 0.22:                     # scree
                    add("boulders", x, y)
                    continue
                if ROAD in near:                                      # road side
                    if (x + 2 * y) % 7 == 0 and r < 0.30:
                        add("pole" if (x // 24 + y // 24) % 2 else "lamp", x, y, 5.0)
                        continue
                    if r < 0.012:
                        add("sign", x, y, 6.0)
                        continue
            k = 0.35 + 1.5 * lush[(y // g) * gw + x // g]
            for p, kind in rows:
                q = p * k if kind in ("tuft", "scrub", "tree", "cactus", "mud") else p
                if r < q:
                    add(kind, x, y)
                    break
                r -= q
    return out
