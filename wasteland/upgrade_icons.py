"""Pictures of the research buttons (the upgrade icons).

Every upgrade has its own symbol - no two upgrades share one.  The symbol
is drawn four times too large with simple ``pygame.draw`` shapes (shaded
bodies, dark outlines, highlights) and scaled down with a smooth filter, so
the edges are soft instead of jagged.  ``hud.upgrade_icon`` calls
:func:`render` and caches the result.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Tuple

import pygame

from . import data

SS = 4                                   # supersampling factor

DARK = (14, 12, 10)
STEEL = (150, 156, 160)
STEEL_D = (78, 82, 86)
BRASS = (214, 170, 72)
BRASS_D = (140, 100, 36)
RED = (214, 66, 50)
AMBER = (240, 190, 90)

#: upgrade id -> glyph name (every upgrade has its own)
GLYPHS: Dict[str, str] = {
    "cannon_150mm": "cannon", "advanced_shells": "shell_cluster",
    "uranium_ammo": "uranium", "drill_improvement": "drill",
    "recon_drop": "recon", "medic_training": "medic",
    "trophy_system": "trophy", "napalm": "napalm",
    "heavy_armor": "armor", "dozer_blade": "blade",
    "tank_destroyer": "rocket", "hollow_point": "hollow",
    "sea_mines": "mine", "special_forces": "commando",
    "deck_rocket": "deck_rocket", "flares": "flares",
}


def _mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


class _Pen:
    """Draws in a design space about +-22 units wide around (cx, cy)."""

    def __init__(self, surf: pygame.Surface, cx: float, cy: float, u: float):
        self.s, self.cx, self.cy, self.u = surf, cx, cy, u

    def p(self, x: float, y: float) -> Tuple[int, int]:
        return (int(round(self.cx + x * self.u)), int(round(self.cy + y * self.u)))

    def n(self, v: float) -> int:
        return max(1, int(round(v * self.u)))

    def poly(self, pts, fill, edge=DARK, w=1.0) -> None:
        q = [self.p(x, y) for x, y in pts]
        if fill is not None:
            pygame.draw.polygon(self.s, fill, q)
        if edge is not None:
            pygame.draw.polygon(self.s, edge, q, self.n(w))
            for pt in q:
                pygame.draw.circle(self.s, edge, pt, max(1, self.n(w) // 2))

    def circle(self, x, y, r, fill, edge=DARK, w=1.0) -> None:
        c = self.p(x, y)
        if fill is not None:
            pygame.draw.circle(self.s, fill, c, self.n(r))
        if edge is not None:
            pygame.draw.circle(self.s, edge, c, self.n(r), self.n(w))

    def rect(self, x, y, w, h, fill, edge=DARK, ew=1.0, rad=0.0) -> None:
        a = self.p(x, y)
        r = pygame.Rect(a[0], a[1], self.n(w), self.n(h))
        if fill is not None:
            pygame.draw.rect(self.s, fill, r, border_radius=self.n(rad) if rad else 0)
        if edge is not None:
            pygame.draw.rect(self.s, edge, r, self.n(ew),
                             border_radius=self.n(rad) if rad else 0)

    def line(self, a, b, col, w=1.0) -> None:
        pygame.draw.line(self.s, col, self.p(*a), self.p(*b), self.n(w))

    def glow(self, x, y, r, col, alpha=70) -> None:
        rr = self.n(r)
        lay = pygame.Surface((rr * 2, rr * 2), pygame.SRCALPHA)
        for i in range(6, 0, -1):
            pygame.draw.circle(lay, (*col, max(4, alpha // 6)), (rr, rr), rr * i // 6)
        c = self.p(x, y)
        self.s.blit(lay, (c[0] - rr, c[1] - rr))

    def cyl(self, x0, y0, x1, y1, col, edge=DARK) -> None:
        """An upright shaded cylinder (light from the left)."""
        a, b = self.p(x0, y0), self.p(x1, y1)
        wpx = max(1, b[0] - a[0])
        for i in range(wpx):
            t = i / max(1, wpx - 1)
            sh = 1.18 - 0.7 * abs(t - 0.32)
            c = tuple(max(0, min(255, int(v * sh))) for v in col)
            pygame.draw.line(self.s, c, (a[0] + i, a[1]), (a[0] + i, b[1]))
        if edge is not None:
            pygame.draw.rect(self.s, edge, pygame.Rect(a[0], a[1], wpx, b[1] - a[1]),
                             self.n(0.9))

    def tri_fan(self, pts, col) -> None:
        pygame.draw.polygon(self.s, col, [self.p(x, y) for x, y in pts])


def _rot(pts, ang, ox=0.0, oy=0.0):
    ca, sa = math.cos(ang), math.sin(ang)
    return [(ox + x * ca - y * sa, oy + x * sa + y * ca) for x, y in pts]


# --------------------------------------------------------------------------- glyphs

def _shell(pen: _Pen, x, y, scale=1.0, body=BRASS, tip=(222, 220, 210), band=None,
           ang=0.0, mark=None) -> None:
    """One artillery shell standing at (x, y) (its middle), rotated by ``ang``."""
    sc = scale
    hw, bh = 4.2 * sc, 8.5 * sc
    pts_body = [(-hw, -bh + 1.5), (hw, -bh + 1.5), (hw, bh), (-hw, bh)]
    pts_tip = [(-hw, -bh + 2.0), (-hw * 0.7, -bh - 3.5 * sc), (0, -bh - 8.5 * sc),
               (hw * 0.7, -bh - 3.5 * sc), (hw, -bh + 2.0)]
    pen.poly(_rot(pts_tip, ang, x, y), tip, w=1.0)
    pen.poly(_rot(pts_body, ang, x, y), body, w=1.0)
    # shading strip and driving band
    pen.poly(_rot([(-hw + 0.8, -bh + 2), (-hw + 2.2, -bh + 2), (-hw + 2.2, bh - 0.5),
                   (-hw + 0.8, bh - 0.5)], ang, x, y), _mix(body, (255, 255, 255), 0.45),
             edge=None)
    pen.poly(_rot([(-hw, bh - 4.2 * sc), (hw, bh - 4.2 * sc), (hw, bh - 2.4 * sc),
                   (-hw, bh - 2.4 * sc)], ang, x, y), (176, 100, 50), w=0.7)
    if band is not None:
        pen.poly(_rot([(-hw, -bh + 1.8), (hw, -bh + 1.8), (hw, -bh + 4.2),
                       (-hw, -bh + 4.2)], ang, x, y), band, w=0.7)
    # tip highlight
    pen.line(*(_rot([(-1.2 * sc, -bh - 1.5 * sc), (-0.2 * sc, -bh - 6 * sc)], ang, x, y)),
             (255, 255, 250), 0.9)


def g_cannon(pen: _Pen) -> None:
    """The 150 mm gun barrel with muzzle brake, firing."""
    ang = -0.62
    barrel = _rot([(-19, -3.0), (10, -2.4), (10, 2.4), (-19, 3.0)], ang, -2, 4)
    pen.glow(11, -11, 11, (255, 200, 90), 90)
    pen.poly(barrel, (116, 122, 128), w=1.1)
    hi = _rot([(-19, -2.0), (10, -1.5), (10, -0.4), (-19, -0.9)], ang, -2, 4)
    pen.poly(hi, (176, 184, 190), edge=None)
    # recoil collar and muzzle brake
    for off, wd in ((-9, 2.4), (-3.5, 1.4)):
        col = _rot([(off, -4.6), (off + wd, -4.6), (off + wd, 4.6), (off, 4.6)], ang, -2, 4)
        pen.poly(col, (92, 98, 104), w=0.9)
    mb = _rot([(8, -4.8), (14, -4.8), (14, 4.8), (8, 4.8)], ang, -2, 4)
    pen.poly(mb, (84, 90, 96), w=1.0)
    for off in (9.6, 11.6, 13.0):
        a = _rot([(off, -4.8)], ang, -2, 4)[0]
        b = _rot([(off, 4.8)], ang, -2, 4)[0]
        pen.line(a, b, DARK, 0.7)
    # muzzle flash
    mx, my = _rot([(15.5, 0)], ang, -2, 4)[0]
    flash = [(mx + dx, my + dy) for dx, dy in
             ((0, 0), (3.5, -2), (7, 0), (3.5, 1.4), (6, 5), (2, 3), (0, 7), (-1.5, 3),
              (-5, 4.5), (-2, 1), (-6, -1), (-2, -1.5), (-3, -6), (0, -2.5), (2, -7))]
    pen.poly(flash, (255, 168, 54), edge=None)
    pen.circle(mx + 0.8, my, 2.0, (255, 240, 170), edge=None)
    # carriage wheel
    pen.circle(-11, 13, 5.2, (60, 58, 52), w=1.0)
    pen.circle(-11, 13, 2.0, STEEL, w=0.6)
    for a in range(0, 360, 60):
        r = math.radians(a)
        pen.line((-11, 13), (-11 + 4.2 * math.cos(r), 13 + 4.2 * math.sin(r)), STEEL_D, 0.6)
    pen.poly([(-18, 9), (-6, 9), (-8, 13), (-17, 13)], (74, 70, 62), w=0.9)


def g_shell_cluster(pen: _Pen) -> None:
    """Advanced shells: three different shells, coloured by warhead."""
    pen.glow(0, 0, 21, (255, 210, 120), 50)
    _shell(pen, -10.5, 5.0, 0.86, body=(188, 190, 196), tip=(110, 150, 220),
           band=(70, 120, 210), ang=-0.20)
    _shell(pen, 10.5, 5.0, 0.86, body=(188, 190, 196), tip=(240, 220, 80),
           band=(240, 200, 40), ang=0.20)
    _shell(pen, 0, 2.0, 1.05, body=(120, 140, 96), tip=(228, 86, 60), band=(230, 70, 50))
    # sparkle: the shells are "advanced"
    for sx, sy, r in ((0, -19, 3.4), (-17, -8, 2.2), (17, -8, 2.2)):
        pen.poly([(sx, sy - r * 1.7), (sx + r * 0.45, sy - r * 0.45), (sx + r * 1.7, sy),
                  (sx + r * 0.45, sy + r * 0.45), (sx, sy + r * 1.7),
                  (sx - r * 0.45, sy + r * 0.45), (sx - r * 1.7, sy),
                  (sx - r * 0.45, sy - r * 0.45)], (255, 244, 190), edge=DARK, w=0.5)


def g_uranium(pen: _Pen) -> None:
    pen.glow(0, 0, 21, (120, 255, 110), 80)
    # slim depleted-uranium dart round
    pen.poly([(-3.6, -16), (3.6, -16), (4.2, 8), (-4.2, 8)], (74, 84, 70), w=1.1)
    pen.poly([(-3.6, -16), (0, -21), (3.6, -16)], (190, 200, 186), w=1.0)
    pen.poly([(-2.6, -15), (-1.2, -15), (-1.4, 7), (-3.2, 7)], (140, 160, 130), edge=None)
    pen.poly([(-4.4, 8), (4.4, 8), (6, 14), (-6, 14)], BRASS, w=1.0)
    # radiation trefoil on the round
    cx, cy = 0.0, -3.5
    pen.circle(cx, cy, 7.4, (236, 220, 60), w=1.0)
    pen.circle(cx, cy, 1.5, DARK, edge=None)
    for k in range(3):
        a0 = math.radians(-90 + k * 120 + 22)
        a1 = math.radians(-90 + k * 120 + 98)
        pts = [(cx, cy)]
        for i in range(9):
            a = a0 + (a1 - a0) * i / 8
            pts.append((cx + 6.0 * math.cos(a), cy + 6.0 * math.sin(a)))
        pen.poly(pts, DARK, edge=None)


def g_drill(pen: _Pen) -> None:
    """A spiral drill bit boring down, with a drop of oil."""
    top, bot = -19, 12
    pen.poly([(-8, top), (8, top), (6, top + 7), (-6, top + 7)], (96, 100, 106), w=1.0)
    pen.poly([(-6, top + 7), (6, top + 7), (0, bot)], (176, 182, 188), w=1.1)
    for i in range(1, 6):
        t = i / 6.0
        y = top + 7 + (bot - top - 7) * t
        hw = 6 * (1 - t)
        pen.line((-hw, y - 1.2), (hw, y + 1.6), STEEL_D, 0.9)
    pen.poly([(-6, top + 7), (-2.5, top + 7), (-0.6, bot - 1), (0, bot)], (230, 234, 238),
             edge=None)
    pen.poly([(-10, top - 3), (10, top - 3), (8, top), (-8, top)], BRASS, w=0.9)
    # oil bubbling up
    for ox, oy, r in ((-13, 8, 3.0), (13, 4, 2.4), (14, 12, 1.8)):
        pen.circle(ox, oy, r, (28, 26, 30), edge=(110, 108, 118), w=0.5)
        pen.circle(ox - r * 0.3, oy - r * 0.3, r * 0.3, (170, 170, 190), edge=None)
    pen.poly([(-18, 14), (18, 14), (14, 18), (-14, 18)], (26, 24, 24), w=0.8)


def g_recon(pen: _Pen) -> None:
    """A scanner box dropping on a parachute."""
    # canopy
    cols = [(236, 232, 220), (214, 66, 50)] * 3
    cx, cy, r = 0, -8, 15
    for i in range(6):
        a0 = math.pi + math.pi * i / 6
        a1 = math.pi + math.pi * (i + 1) / 6
        pts = [(cx, cy + 4)]
        for j in range(7):
            a = a0 + (a1 - a0) * j / 6
            pts.append((cx + r * math.cos(a), cy + 4 + r * 0.82 * math.sin(a)))
        pen.poly(pts, cols[i], edge=DARK, w=0.6)
    for ax in (-14, -7, 0, 7, 14):
        pen.line((ax * 0.92, -8 + 4 - 0.4), (0, 8), (60, 56, 50), 0.4)
    # box with antenna and radar arcs
    pen.rect(-7.5, 8, 15, 10, (126, 132, 100), rad=1.0)
    pen.rect(-7.5, 8, 15, 2.6, (170, 176, 140), edge=None)
    pen.circle(-3.6, 14, 1.4, (255, 80, 60), edge=None)
    pen.rect(1, 12, 4.6, 3.4, (40, 50, 40), edge=None)
    pen.line((5.5, 8), (9.5, 0.5), (230, 230, 220), 0.9)
    pen.circle(9.5, 0.5, 1.2, (255, 80, 60), edge=None)
    for rr in (4.5, 8.0):
        arc = pygame.Rect(0, 0, pen.n(2 * rr), pen.n(2 * rr))
        arc.center = pen.p(9.5, 0.5)
        pygame.draw.arc(pen.s, (120, 230, 255), arc, math.radians(-50), math.radians(50),
                        pen.n(0.9))


def g_medic(pen: _Pen) -> None:
    """A first-aid case with a red cross and a green heal pulse."""
    pen.glow(0, 2, 20, (110, 255, 140), 55)
    pen.poly([(-6, -9), (-6, -13), (6, -13), (6, -9)], (60, 58, 54), edge=DARK, w=1.0)
    pen.rect(-4, -12, 8, 3, (30, 28, 26), edge=None)
    pen.rect(-15, -9, 30, 23, (240, 240, 232), rad=2.4, ew=1.2)
    pen.rect(-15, -9, 30, 5, (210, 214, 206), edge=None, rad=2.0)
    pen.rect(-15, -9, 30, 23, None, rad=2.4, ew=1.2)
    pen.poly([(-3.2, -5), (3.2, -5), (3.2, -0.6), (7.8, -0.6), (7.8, 5.6), (3.2, 5.6),
              (3.2, 10), (-3.2, 10), (-3.2, 5.6), (-7.8, 5.6), (-7.8, -0.6), (-3.2, -0.6)],
             (206, 40, 38), edge=(110, 16, 14), w=0.8)
    pen.circle(-12.5, -5.5, 0.9, STEEL, edge=None)
    pen.circle(12.5, -5.5, 0.9, STEEL, edge=None)
    # "+" training marks
    for px, py in ((16, -11), (-17, -12)):
        pen.rect(px - 1.2, py - 3.8, 2.4, 7.6, (120, 240, 130), edge=None)
        pen.rect(px - 3.8, py - 1.2, 7.6, 2.4, (120, 240, 130), edge=None)


def g_trophy(pen: _Pen) -> None:
    """An active-protection shield swatting an incoming rocket."""
    pts = [(-12, -10), (0, -14), (12, -10), (12, 2), (0, 16), (-12, 2)]
    pen.poly([(x + 0.8, y + 1.2) for x, y in pts], (20, 18, 16), edge=None)
    pen.poly(pts, (100, 112, 100), w=1.3)
    pen.poly([(-12, -10), (0, -14), (0, 16), (-12, 2)], (136, 150, 132), edge=None)
    pen.poly(pts, None, edge=AMBER, w=1.0)
    pen.circle(0, -2, 5.6, (60, 70, 60), edge=AMBER, w=0.9)
    pen.circle(0, -2, 1.8, (255, 120, 80), edge=None)
    for a in range(0, 360, 45):
        r = math.radians(a)
        pen.line((0 + 5.6 * math.cos(r), -2 + 5.6 * math.sin(r)),
                 (0 + 8 * math.cos(r), -2 + 8 * math.sin(r)), AMBER, 0.6)
    # the incoming rocket bursts on the shield
    pen.line((21, -19), (13, -12), (210, 210, 200), 1.5)
    pen.line((21, -19), (18, -22), (255, 160, 60), 1.2)
    burst = [(10, -14), (13, -10.5), (16.5, -12.5), (15, -8), (19.5, -7), (15, -4.5),
             (16.5, -0.5), (12.2, -3), (10.5, 1), (9, -3.5), (5.5, -2.5), (8.2, -6.5),
             (6, -10.5), (9.5, -9.5)]
    pen.poly(burst, (255, 190, 60), edge=None)
    pen.circle(11.5, -6.5, 2.4, (255, 246, 210), edge=None)


def g_napalm(pen: _Pen) -> None:
    pen.glow(0, -2, 20, (255, 140, 40), 75)
    # fuel drum
    pen.cyl(-9, 3, 9, 17, (150, 56, 34))
    for yy in (7.0, 12.5):
        pen.line((-9, yy), (9, yy), (84, 26, 16), 1.1)
    pen.poly([(-9, 3), (9, 3), (8, 1), (-8, 1)], (190, 86, 54), w=0.8)
    # layered flame
    def flame(sc, col, dy=0.0):
        pts = [(-9, 1), (-10.5, -7), (-6, -4), (-6.5, -13), (-2, -8), (0, -22), (3, -9),
               (6.5, -15), (6.5, -5), (10.5, -9), (9, 1)]
        pen.poly([(x * sc, (y - 1) * sc + 1 + dy) for x, y in pts], col,
                 edge=DARK if sc == 1.0 else None, w=1.0)
    flame(1.0, (226, 70, 24))
    flame(0.74, (252, 150, 40), 0.6)
    flame(0.46, (255, 222, 110), 1.0)
    pen.circle(0, -2, 1.8, (255, 252, 220), edge=None)
    # sticky drips
    for dx, dy in ((-11, 12), (12, 9)):
        pen.circle(dx, dy, 2.0, (255, 130, 30), edge=DARK, w=0.5)


def g_armor(pen: _Pen) -> None:
    """Heavy steel armour plate, riveted, with hazard-stripe edge."""
    plate = [(-15, -14), (15, -14), (18, -7), (18, 8), (13, 15), (-13, 15), (-18, 8), (-18, -7)]
    pen.poly([(x + 0.9, y + 1.3) for x, y in plate], (20, 18, 16), edge=None)
    pen.poly(plate, (112, 118, 124), w=1.4)
    pen.poly([(-15, -14), (0, -14), (0, 15), (-13, 15), (-18, 8), (-18, -7)],
             (146, 154, 160), edge=None)
    # layered second plate
    inner = [(-10, -9), (10, -9), (13, -4), (13, 6), (9, 10), (-9, 10), (-13, 6), (-13, -4)]
    pen.poly(inner, (88, 94, 100), edge=DARK, w=1.0)
    pen.poly([(-10, -9), (0, -9), (0, 10), (-9, 10), (-13, 6), (-13, -4)], (120, 128, 134),
             edge=None)
    # chevron
    pen.line((-8, 0.5), (0, -4.5), (238, 196, 70), 2.2)
    pen.line((0, -4.5), (8, 0.5), (238, 196, 70), 2.2)
    pen.line((-8, 5), (0, 0), (238, 196, 70), 2.2)
    pen.line((0, 0), (8, 5), (238, 196, 70), 2.2)
    # rivets
    for rx, ry in ((-13.5, -10), (13.5, -10), (-14.5, 9), (14.5, 9), (0, -11.5), (0, 13)):
        pen.circle(rx, ry, 1.15, (206, 206, 200), edge=DARK, w=0.35)
    # dented hit mark
    pen.poly([(9, -2), (12, -4), (11, -1), (14, 0), (10.5, 1), (11, 4), (8.5, 1.5)],
             (60, 60, 56), edge=None)


def g_blade(pen: _Pen) -> None:
    """A tracked dozer in side view pushing rubble with its blade."""
    # tracks
    pen.rect(-19, 5, 30, 11, (46, 44, 40), rad=5.0, ew=1.0)
    for wx in (-13, -5, 3, 8):
        pen.circle(wx, 10.5, 2.6, (96, 94, 86), edge=DARK, w=0.6)
    # body and cab
    pen.poly([(-17, 5), (-17, -3), (-4, -3), (-4, -13), (6, -13), (6, -3), (11, -1), (11, 5)],
             (226, 178, 44), w=1.2)
    pen.poly([(-17, -3), (-4, -3), (-4, -2), (-17, -1)], (252, 220, 120), edge=None)
    pen.rect(-2.6, -11.4, 7, 6, (86, 120, 132), rad=0.8, ew=0.7)
    pen.rect(-2.0, -10.8, 2.4, 4.6, (170, 210, 220), edge=None)
    pen.line((-9, -3), (-9, -9), (70, 66, 58), 1.4)                      # exhaust
    # push arm, ram and the curved blade
    pen.line((8, 6), (16, 8), (86, 82, 70), 2.0)
    pen.line((6, -1), (15, -3), (176, 180, 184), 1.4)
    blade = [(15, -8), (19, -9), (22, -6), (22, 9), (19, 14), (15, 14), (17, 8), (17, -2)]
    pen.poly(blade, (252, 214, 80), w=1.2)
    pen.poly([(15, 14), (19, 14), (19, 16.4), (15, 16.4)], (190, 194, 200), w=0.7)
    # rubble
    for rx, ry, r in ((24, 12, 2.2), (26.5, 9, 1.6), (23.5, 15, 1.5)):
        pen.circle(rx, ry, r, (150, 124, 86), edge=DARK, w=0.5)
    pen.line((-20, 18), (28, 18), (60, 52, 40), 1.0)


def g_rocket(pen: _Pen) -> None:
    """An anti-tank rocket in flight over a target ring."""
    pen.circle(7, 7, 11, None, edge=(220, 70, 54), w=1.2)
    pen.circle(7, 7, 6, None, edge=(220, 70, 54), w=0.9)
    pen.line((7, -6), (7, 20), (220, 70, 54), 0.8)
    pen.line((-6, 7), (20, 7), (220, 70, 54), 0.8)
    ang = -0.78
    body = _rot([(-12, -3.2), (6, -3.2), (6, 3.2), (-12, 3.2)], ang, -3, 2)
    nose = _rot([(6, -3.2), (13, 0), (6, 3.2)], ang, -3, 2)
    fins = _rot([(-12, -3.2), (-17, -8.5), (-8, -3.2)], ang, -3, 2)
    fin2 = _rot([(-12, 3.2), (-17, 8.5), (-8, 3.2)], ang, -3, 2)
    flame = _rot([(-12, -2.4), (-23, 0), (-12, 2.4)], ang, -3, 2)
    inner = _rot([(-12, -1.2), (-18, 0), (-12, 1.2)], ang, -3, 2)
    pen.poly(flame, (255, 150, 40), edge=None)
    pen.poly(inner, (255, 236, 150), edge=None)
    pen.poly(fins, (170, 70, 52), w=0.9)
    pen.poly(fin2, (170, 70, 52), w=0.9)
    pen.poly(body, (176, 180, 170), w=1.1)
    pen.poly(_rot([(-12, -3.0), (6, -3.0), (6, -1.0), (-12, -1.0)], ang, -3, 2),
             (226, 228, 220), edge=None)
    pen.poly(_rot([(-4, -3.2), (-1, -3.2), (-1, 3.2), (-4, 3.2)], ang, -3, 2), AMBER, w=0.6)
    pen.poly(nose, (226, 80, 56), w=1.0)


def g_hollow(pen: _Pen) -> None:
    """A hollow-point round and the way it opens up on impact."""
    # the round
    pen.poly([(-9, -14), (-3, -14), (-2.4, -4), (-10, -4)], (206, 170, 76), edge=None)
    body = [(-10.5, 17), (-10.5, -1), (-9.6, -6), (-7.6, -10), (-4.6, -13), (-1.6, -13),
            (0.8, -10), (2.6, -6), (3.4, -1), (3.4, 17)]
    pen.poly(body, BRASS, w=1.2)
    pen.poly([(-9.2, 17), (-9.2, -1.5), (-7.5, -8), (-5.6, -11.4), (-4.4, -11.4), (-5.4, -3),
              (-5.4, 17)], (246, 222, 140), edge=None)
    # hollow cavity at the tip
    pen.poly([(-7.4, -12.4), (-0.4, -12.4), (-1.4, -8.6), (-6.4, -8.6)], (26, 20, 14),
             edge=None)
    pen.line((-10.5, 12), (3.4, 12), BRASS_D, 1.0)
    pen.line((-10.5, 14.5), (3.4, 14.5), BRASS_D, 0.8)
    # mushroomed petals
    cx, cy = 13.5, -1.0
    pen.circle(cx, cy + 6, 2.6, (150, 110, 46), edge=DARK, w=0.7)
    pen.poly([(cx, cy + 8), (cx - 7.5, cy - 4.5), (cx - 4.8, cy - 9), (cx - 2.3, cy - 3.6)],
             (206, 170, 76), w=0.8)
    pen.poly([(cx, cy + 8), (cx + 7.0, cy - 4.5), (cx + 4.4, cy - 9), (cx + 2.2, cy - 3.6)],
             (206, 170, 76), w=0.8)
    pen.poly([(cx - 2.3, cy - 3.6), (cx, cy - 11), (cx + 2.2, cy - 3.6), (cx, cy + 7)],
             (230, 196, 100), w=0.8)
    pen.line((-2, -17), (-2, -21), (255, 236, 160), 0.8)


def g_mine(pen: _Pen) -> None:
    """A spiked naval mine floating on a chain."""
    # waves
    for i, yy in enumerate((14, 17.5)):
        pts = []
        for xx in range(-20, 21, 2):
            pts.append((xx, yy + 1.3 * math.sin(xx * 0.55 + i * 1.4)))
        q = [pen.p(x, y) for x, y in pts]
        pygame.draw.lines(pen.s, (96, 168, 220) if i == 0 else (60, 120, 180), False, q,
                          pen.n(1.1))
    # chain
    pen.line((0, 7), (0, 14), (70, 66, 58), 1.4)
    pen.line((-1.6, 9), (1.6, 9), STEEL, 0.8)
    pen.line((-1.6, 11.6), (1.6, 11.6), STEEL, 0.8)
    # horns
    for a in range(0, 360, 45):
        r = math.radians(a)
        base = (9 * math.cos(r), -4 + 9 * math.sin(r))
        tip = (14.5 * math.cos(r), -4 + 14.5 * math.sin(r))
        side = (1.8 * -math.sin(r), 1.8 * math.cos(r))
        pen.poly([(base[0] + side[0], base[1] + side[1]), tip,
                  (base[0] - side[0], base[1] - side[1])], (150, 56, 44), w=0.8)
        pen.circle(tip[0], tip[1], 0.8, (255, 230, 150), edge=None)
    # body
    pen.circle(0, -4, 9.4, (70, 76, 82), w=1.3)
    pen.circle(-2.6, -6.6, 4.4, (118, 126, 134), edge=None)
    pen.circle(-3.4, -7.6, 1.6, (196, 204, 210), edge=None)
    pen.line((-8, -4), (8, -4), (40, 44, 48), 0.6)
    pen.circle(0, -4, 2.2, (226, 70, 50), edge=DARK, w=0.6)


def g_commando(pen: _Pen) -> None:
    """A running soldier in a beret with a rifle, a gold star and speed lines."""
    uni, uni_d = (92, 104, 62), (58, 68, 40)
    for i, y in enumerate((-4, 2, 8)):          # speed lines trailing behind
        pen.line((-20 + i * 2, y), (-9, y), (230, 214, 150), 1.1)
    pen.poly([(-2, 12), (-6, 16), (-2.5, 17), (2, 13)], (40, 36, 30), w=0.8)       # back boot
    pen.poly([(1, 11), (7, 8), (9, 11), (3, 14.5)], uni_d, w=0.9)                   # legs
    pen.poly([(7, 8), (12, 11), (12.5, 13.5), (8.5, 13)], (40, 36, 30), w=0.8)      # front boot
    pen.poly([(-5, -3), (3, -5), (6, 7), (-2, 10)], uni, w=1.1)                     # torso leaning
    pen.poly([(-5, -3), (-1, -4), (0, 1), (-4, 3)], uni_d, edge=None)
    pen.poly([(2, -3), (9, 1), (9.5, 3.2), (2, 0.5)], uni, w=0.8)                   # arm forward
    pen.line((3, 3), (17, -1.5), (50, 52, 54), 1.5)                                 # rifle
    pen.line((17, -1.5), (20, -2.2), (30, 30, 30), 1.0)
    pen.circle(-0.5, -9, 4.2, (206, 160, 120), w=1.0)                               # head
    pen.poly([(-5, -10), (-3, -14), (3, -14.5), (5, -10.5), (1, -9)], (150, 36, 36), w=0.9)  # beret
    star = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        r = 6.2 if k % 2 == 0 else 2.6
        star.append((13 + r * math.cos(a), -11 + r * math.sin(a)))
    pen.poly(star, (246, 206, 70), edge=(120, 84, 20), w=0.8)


def g_deck_rocket(pen: _Pen) -> None:
    """A surfaced submarine with a rocket rising from its deck."""
    pen.poly([(-20, 9), (-15, 5), (13, 5), (20, 10), (14, 14), (-15, 14)], (120, 66, 44), w=1.2)
    pen.poly([(-15, 5), (13, 5), (15, 8), (-17, 8)], (168, 96, 60), edge=None)
    pen.poly([(-13, 5), (-11, -3), (-4, -3), (-3, 5)], (104, 58, 40), w=1.0)        # tower
    pen.line((-8, -3), (-8, -9), STEEL, 1.1)                                        # periscope
    pen.line((-8, -9), (-5, -9), STEEL, 1.1)
    pen.poly([(4, 5), (4, 1), (11, 1), (11, 5)], STEEL_D, w=0.9)                    # launcher
    pen.poly([(5, 1), (7.5, 7), (10, 1), (9, -4), (6, -4)], (255, 170, 60), edge=None)   # flame
    pen.poly([(5.2, -4), (5.2, -14), (7.5, -20), (9.8, -14), (9.8, -4)], (226, 222, 210), w=1.0)
    pen.poly([(5.2, -14), (7.5, -20), (9.8, -14)], RED, w=0.8)
    pen.poly([(5.2, -8), (2.6, -3), (5.2, -4)], RED, w=0.7)
    pen.poly([(9.8, -8), (12.4, -3), (9.8, -4)], RED, w=0.7)
    for i, yy in enumerate((13.5, 17.5)):
        pts = [(x, yy + 1.3 * math.sin(x * 0.55 + i * 1.4)) for x in range(-21, 22, 2)]
        pygame.draw.lines(pen.s, (96, 168, 220) if i == 0 else (60, 120, 180), False,
                          [pen.p(x, y) for x, y in pts], pen.n(1.4))


def g_flares(pen: _Pen) -> None:
    """A plane from behind throwing burning flares to both sides."""
    for side in (-1, 1):
        for x, y, r in ((9, 5, 2.0), (14, 10, 2.6), (18, 16, 3.2)):
            pen.line((side * 3, 0), (side * x, y), (200, 196, 186), 0.7)
        for x, y, r in ((9, 5, 2.0), (14, 10, 2.6), (18, 16, 3.2)):
            pen.circle(side * x, y, r + 1.4, (255, 140, 40), edge=None)
            pen.circle(side * x, y, r, (255, 236, 160), edge=None)
    pen.poly([(-20, -7), (-3, -10), (3, -10), (20, -7), (20, -5), (3, -5), (-3, -5), (-20, -5)],
             (150, 78, 50), w=1.0)                                                  # wings
    for x in (-11, 11):
        pen.circle(x, -6, 2.6, STEEL_D, w=0.8)                                      # engines
    pen.circle(0, -7, 5.2, (176, 96, 60), w=1.1)
    pen.poly([(-1, -11), (0, -19), (1, -11)], (150, 78, 50), w=0.9)                 # fin
    pen.line((-6, -15), (6, -15), (150, 78, 50), 1.4)


_GLYPH_FN: Dict[str, Callable[[_Pen], None]] = {
    "cannon": g_cannon, "shell_cluster": g_shell_cluster, "uranium": g_uranium,
    "drill": g_drill, "recon": g_recon, "medic": g_medic, "trophy": g_trophy,
    "napalm": g_napalm, "armor": g_armor, "blade": g_blade, "rocket": g_rocket,
    "hollow": g_hollow, "mine": g_mine, "commando": g_commando,
    "deck_rocket": g_deck_rocket, "flares": g_flares,
}

#: the glow behind each symbol
_SHIFT: Dict[str, float] = {"blade": -3.0}

_HALO: Dict[str, Tuple[int, int, int]] = {
    "uranium": (120, 255, 110), "napalm": (255, 150, 50), "medic": (110, 255, 140),
    "mine": (90, 160, 220), "rocket": (255, 120, 80), "commando": (255, 220, 120),
    "deck_rocket": (90, 160, 220), "flares": (255, 220, 120),
}


def render(uid: str, faction: str, size: Tuple[int, int]) -> pygame.Surface:
    """The research button picture for upgrade ``uid`` at ``size``."""
    w, h = int(size[0]), int(size[1])
    W, H = w * SS, h * SS
    big = pygame.Surface((W, H), pygame.SRCALPHA)
    fc = data.FACTIONS[faction].color if faction in data.FACTIONS else (240, 190, 90)
    tint = tuple(int(c * 0.10) for c in fc)
    top = tuple(min(255, a + t) for a, t in zip((70, 66, 58), tint))
    bot = tuple(min(255, a + t) for a, t in zip((22, 21, 20), tint))
    for y in range(H):
        t = y / max(1, H - 1)
        pygame.draw.line(big, _mix(top, bot, t), (0, y), (W - 1, y))
    # faint diagonal hatching: scratched sheet metal
    for i in range(-H, W, 9 * SS):
        pygame.draw.line(big, (255, 255, 255, 4), (i, H), (i + H, 0), SS)
    cx, cy = W / 2.0, (H - 3 * SS) / 2.0
    u = SS * max(0.5, min(w - 6, h - 7) / 43.0 * 1.15)
    kind = GLYPHS.get(uid, "")
    pen = _Pen(big, cx, cy, u)
    halo = _HALO.get(kind, (255, 236, 200))
    pen.glow(0, 0, 22, halo, 40)
    fn = _GLYPH_FN.get(kind)
    if fn is not None:
        pen.cx += _SHIFT.get(kind, 0.0) * u
        fn(pen)
    img = pygame.transform.smoothscale(big, (w, h))
    # frame (drawn at final size, crisp)
    pygame.draw.line(img, (96, 90, 80), (0, 0), (w - 1, 0))
    pygame.draw.line(img, (96, 90, 80), (0, 0), (0, h - 1))
    pygame.draw.line(img, (10, 10, 10), (0, h - 1), (w - 1, h - 1))
    pygame.draw.line(img, (10, 10, 10), (w - 1, 0), (w - 1, h - 1))
    pygame.draw.line(img, fc, (1, h - 2), (max(2, w // 4), h - 2))
    return img
