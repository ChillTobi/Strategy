"""Sandstorm visuals (ARCHITECTURE.md section 27): a sand-coloured haze and
blowing sand streaks over the battlefield view.

Everything is pre-rendered once into a few tileable textures (screen
space); a frame only tiles them with an offset that follows the camera and
the wind, so the cost is a few dozen blits.  The intensity is
``World.storm_level()`` and the clock is the effects clock (it stops while
the game is paused).
"""

from __future__ import annotations

import math
import random
from typing import Dict, Optional, Tuple

import pygame

#: wind direction (rad, screen space): the sand blows right and a little down
WIND_ANGLE = 0.22
SAND = (206, 164, 98)
SAND_DARK = (150, 112, 62)

_TEX: Dict[str, pygame.Surface] = {}
_TINT: Dict[Tuple[int, int, int], pygame.Surface] = {}


def _wrap_line(surf: pygame.Surface, col, p0, p1, width: int) -> None:
    """A line on a tileable texture (drawn again shifted by the size)."""
    w, h = surf.get_size()
    for ox in (-w, 0, w):
        for oy in (-h, 0, h):
            pygame.draw.line(surf, col, (p0[0] + ox, p0[1] + oy), (p1[0] + ox, p1[1] + oy),
                             width)


def _streaks(size: int, n: int, seed: int, lo: int, hi: int, alpha: Tuple[int, int],
             width: int = 1) -> pygame.Surface:
    rng = random.Random(seed)
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    ca, sa = math.cos(WIND_ANGLE), math.sin(WIND_ANGLE)
    for _ in range(n):
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        ln = rng.uniform(lo, hi)
        a = rng.randint(*alpha)
        shade = rng.uniform(0.85, 1.12)
        col = (min(255, int(232 * shade)), min(255, int(196 * shade)),
               min(255, int(128 * shade)), a)
        _wrap_line(s, col, (x, y), (x + ca * ln, y + sa * ln), width)
    return s


def _clouds(size: int, seed: int) -> pygame.Surface:
    """Soft billows of dust (large faint blobs)."""
    rng = random.Random(seed)
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    for _ in range(70):
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        r = rng.uniform(size * 0.05, size * 0.16)
        col = SAND_DARK if rng.random() < 0.35 else SAND
        blob = pygame.Surface((int(r * 2) + 2, int(r * 2) + 2), pygame.SRCALPHA)
        for k in range(4):
            rr = r * (1.0 - k * 0.22)
            pygame.draw.circle(blob, col + (9,), (int(r) + 1, int(r) + 1), max(1, int(rr)))
        for ox in (-size, 0, size):
            for oy in (-size, 0, size):
                s.blit(blob, (x - r + ox, y - r + oy))
    return s


def textures() -> Dict[str, pygame.Surface]:
    """The cached layers: ``clouds`` (slow billows), ``far`` (fine fast
    streaks), ``near`` (longer, brighter streaks)."""
    if not _TEX:
        _TEX["clouds"] = _clouds(512, 7)
        _TEX["far"] = _streaks(256, 170, 11, 10, 34, (40, 95))
        _TEX["near"] = _streaks(384, 70, 13, 30, 80, (55, 120), width=2)
    return _TEX


def _tint(size: Tuple[int, int], alpha: int) -> pygame.Surface:
    key = (size[0], size[1], alpha)
    s = _TINT.get(key)
    if s is None:
        if len(_TINT) > 24:
            _TINT.clear()
        s = pygame.Surface(size, pygame.SRCALPHA)
        s.fill(SAND + (alpha,))
        _TINT[key] = s
    return s


def _tile(surf: pygame.Surface, tex: pygame.Surface, rect: pygame.Rect,
          ox: float, oy: float) -> None:
    tw, th = tex.get_size()
    x0 = rect.x - int(ox % tw)
    y0 = rect.y - int(oy % th)
    y = y0
    while y < rect.bottom:
        x = x0
        while x < rect.right:
            surf.blit(tex, (x, y))
            x += tw
        y += th


def draw_storm(surf: pygame.Surface, rect: pygame.Rect, level: float, t: float,
               cam_x: float = 0.0, cam_y: float = 0.0) -> None:
    """Draw the sandstorm over ``rect`` (the battlefield view; the caller
    clips) at intensity ``level`` 0..1 and clock ``t`` (s)."""
    if level <= 0.01 or rect.w <= 0 or rect.h <= 0:
        return
    level = min(1.0, level)
    tex = textures()
    # gusts: the haze breathes a little
    gust = 0.82 + 0.18 * math.sin(t * 0.9) * math.sin(t * 0.37 + 1.3)
    alpha = int(118 * level * gust)
    if alpha > 0:
        surf.blit(_tint(rect.size, max(1, min(255, alpha // 4 * 4))), rect.topleft)
    ca, sa = math.cos(WIND_ANGLE), math.sin(WIND_ANGLE)
    for name, speed, parallax, strength in (("clouds", 55.0, 1.0, 1.0),
                                            ("far", 420.0, 1.0, 0.85),
                                            ("near", 760.0, 1.15, 1.0)):
        layer = tex[name]
        a = int(255 * min(1.0, level * strength * (gust if name == "clouds" else 1.0)))
        if a <= 4:
            continue
        layer.set_alpha(a)
        _tile(surf, layer, rect, cam_x * parallax - ca * speed * t,
              cam_y * parallax - sa * speed * t)
        layer.set_alpha(None)


def storm_clock(effects, world) -> float:
    """The animation clock: the effects clock (pauses with the game), else
    the world time."""
    t: Optional[float] = getattr(effects, "time", None)
    return float(t) if t is not None else float(getattr(world, "time", 0.0))
