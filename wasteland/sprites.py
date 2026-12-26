"""SpriteBank: cached pre-rendered rotations of every 3D model, plus icons.

Every unit body, turret and shadow is rendered at ``ROTATIONS`` (32) yaw
angles by the software renderer in :mod:`wasteland.render3d`; buildings are
rendered once per look ("complete", "construct", "damaged"); concrete wall
segments once per set of joins (:meth:`SpriteBank.wall`). Everything is
rendered lazily on first use and cached; :meth:`SpriteBank.warmup`
pre-renders it all (about 3-4 s for both factions).

All sprite getters return ``(surface, (ax, ay))``: blit the surface at the
entity's projected screen position plus the anchor offset. The projected
position is the unit centre (at its altitude) for units and the footprint
top-left corner for buildings.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import pygame

from . import data, models
from . import mapgen as _mg
from .render3d import LIGHT, Model, mix, render, render_shadow
from .settings import HEIGHT_SCALE, TILE

Sprite = Tuple[pygame.Surface, Tuple[int, int]]

_TWO_PI = 2.0 * math.pi
BUILDING_STATES = ("complete", "construct", "damaged")


def _fin(sprite: Sprite) -> Sprite:
    """Convert a finished sprite to the display's pixel format (faster blits)."""
    surf, anchor = sprite
    if pygame.display.get_surface() is not None:
        try:
            surf = surf.convert_alpha()
        except pygame.error:
            pass
    return surf, anchor


def bridge_origin(bd) -> Tuple[float, float]:
    """World px of the top-left corner of the sprite box of bridge ``bd``
    (:class:`wasteland.mapgen.Bridge`): its deck plus one abutment tile on
    each bank (:func:`models.bridge_model` footprint coordinates); of an
    angled bridge the middle."""
    if bd.line:
        return bd.centre_px()
    tx, ty, _w, _h = bd.rect_tiles()
    if bd.horizontal:
        return (tx - 1) * TILE, ty * TILE
    return tx * TILE, (ty - 1) * TILE


# ---------------------------------------------------------------------------
# section 55: worn bridge ends and sand-covered approach roads
# ---------------------------------------------------------------------------

def _noise_mask(w: int, h: int, cell: int, rng, lo: int = 0, hi: int = 255) -> pygame.Surface:
    """A white surface whose alpha is smooth value noise in lo..hi (a coarse
    random grid of ``cell`` px, smooth-scaled up)."""
    gw, gh = max(2, w // cell + 2), max(2, h // cell + 2)
    small = pygame.Surface((gw, gh), pygame.SRCALPHA)
    for y in range(gh):
        for x in range(gw):
            small.set_at((x, y), (255, 255, 255, rng.randint(lo, hi)))
    big = pygame.transform.smoothscale(small, ((gw - 1) * cell, (gh - 1) * cell))
    out = pygame.Surface((w, h), pygame.SRCALPHA)
    out.blit(big, (-(cell // 2), -(cell // 2)))
    return out


def _mask_mult(surf: pygame.Surface, mask: pygame.Surface, at=(0, 0)) -> None:
    surf.blit(mask, at, special_flags=pygame.BLEND_RGBA_MULT)


def fade_bridge_ends(surf: pygame.Surface, anchor: Tuple[int, int], n_water: int,
                     horizontal: bool, seed: int = 0) -> None:
    """Dissolve the outer :data:`models.BRIDGE_END_FADE` px at both ends of a
    rendered bridge layer (``anchor``: its offset from the sprite box's
    top-left corner) with a ragged, noisy edge (in place)."""
    import random as _random
    w, h = surf.get_size()
    if w < 2 or h < 2:
        return
    rng = _random.Random(f"bridge-end:{seed}")
    L = (max(1, int(n_water)) + 2) * TILE
    F = float(models.BRIDGE_END_FADE)
    ax, ay = anchor
    along, off = (w, ax) if horizontal else (h, ay)
    mask = pygame.Surface((w, h), pygame.SRCALPHA)
    mask.fill((255, 255, 255, 255))
    for i in range(along):
        u = i + off + 0.5
        d = min(u, L - u)
        if d >= F + 8:
            continue
        a = int(255 * max(0.0, min(1.0, (d - 3.0) / F)))
        if horizontal:
            pygame.draw.line(mask, (255, 255, 255, a), (i, 0), (i, h - 1))
        else:
            pygame.draw.line(mask, (255, 255, 255, a), (0, i), (w - 1, i))
    # a ragged, blotchy dissolve: + noise - its mean, the middle kept solid
    mask.blit(_noise_mask(w, h, 4, rng, 0, 150), (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
    mask.fill((0, 0, 0, 75), special_flags=pygame.BLEND_RGBA_SUB)
    lo, hi = int(F + 8 - off), int(L - F - 8 - off)
    if hi > lo:
        r = pygame.Rect(lo, 0, hi - lo, h) if horizontal else pygame.Rect(0, lo, w, hi - lo)
        mask.fill((255, 255, 255, 255), r)
    _mask_mult(surf, mask)


def _fade_angled_ends(surf: pygame.Surface, anchor: Tuple[int, int], n_water: int,
                      angle: float, seed: int = 0) -> None:
    """:func:`fade_bridge_ends` for a bridge turned by ``angle`` (``anchor``: the offset of
    ``surf`` from its middle)."""
    L, pad = (n_water + 2) * TILE, 6
    mask = pygame.Surface((L + 2 * pad, 6 * TILE), pygame.SRCALPHA)
    mask.fill((255, 255, 255, 255))
    fade_bridge_ends(mask, (-pad, 0), n_water, True, seed)
    mask = pygame.transform.rotate(mask, -angle)
    whole = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
    whole.blit(mask, (-anchor[0] - mask.get_width() // 2, -anchor[1] - mask.get_height() // 2))
    _mask_mult(surf, whole)


#: section 55: tiles an approach road may cross (land at ground level)
_APPROACH_GROUND = frozenset((_mg.SAND, _mg.DIRT, _mg.ROCK, _mg.ROAD, _mg.RUBBLE))
#: approach road length past the bank tile (tiles, inclusive range), per end
BRIDGE_APPROACH_TILES = (2, 4)
#: sand shoulders (px) on both sides of an approach road
BRIDGE_APPROACH_PAD = 10
_APPROACH_ASPH = (84, 80, 74)
_APPROACH_SAND = (186, 156, 106)
_APPROACH_LANE = (196, 182, 140)


def _approach_ok(m, tx: int, ty: int, level: int = 0) -> bool:
    """May an approach road (or its shoulder) lie on tile (tx, ty)?  Ground
    (no water, deck, cliff, ramp, mountain, ruin or oil), no landmark
    compound, no railway, on the bank tile's plateau level."""
    if not m.in_bounds(tx, ty):
        return False
    i = ty * m.width + tx
    if m.tiles[i] not in _APPROACH_GROUND:
        return False
    rail = getattr(m, "rail", None)
    if rail is not None and len(rail) > i and rail[i]:
        return False
    lm = getattr(m, "landmark_at", None)
    if lm is not None and lm(tx, ty) is not None:
        return False
    if getattr(m, "has_levels", False) and m.levels[i] != level:
        return False
    return True


def bridge_ends(bd) -> List[Tuple[int, int, int, int]]:
    """The two bank ends of bridge ``bd``: ``(step x, step y, tx, ty)`` -
    the outward direction and the first lane's bank tile (the end tile of
    the sprite box)."""
    tx, ty, w, h = bd.rect_tiles()
    if bd.horizontal:
        return [(-1, 0, tx - 1, ty), (1, 0, tx + w, ty)]
    return [(0, -1, tx, ty - 1), (0, 1, tx, ty + h)]


def _bank_level(m, tx: int, ty: int) -> int:
    return m.level_at(tx, ty) if getattr(m, "has_levels", False) else 0


def bridge_approach_tiles(m, bd) -> List[List[Tuple[int, int]]]:
    """Per bridge end (:func:`bridge_ends` order) the tiles of its approach
    road: the bank tile and 2-4 more outwards (deterministic per map seed
    and bridge), stopping where any lane leaves the ground
    (:func:`_approach_ok`).  An end whose bank tile is not ground has none."""
    import random as _random
    out = []
    lanes = max(1, int(bd.width))
    if bd.line:                             # (the tiles along the centre line)
        (ax, ay), (bx, by) = bd.axis(0.5)
        ln = math.hypot(bx - ax, by - ay)
        for k, (x, y, s) in enumerate(((ax, ay, -1), (bx, by, 1))):
            rng = _random.Random(f"bridge-approach:{getattr(m, 'seed', 0)}:{bd.id}:{k}")
            level, tiles = _bank_level(m, int(x), int(y)), []
            for i in range(1 + rng.randint(*BRIDGE_APPROACH_TILES)):
                t = (int(x + s * i * (bx - ax) / ln), int(y + s * i * (by - ay) / ln))
                if not _approach_ok(m, *t, level):
                    break
                tiles.append(t)
            out.append(tiles)
        return out
    for k, (dx, dy, ex, ey) in enumerate(bridge_ends(bd)):
        rng = _random.Random(f"bridge-approach:{getattr(m, 'seed', 0)}:{bd.id}:{k}")
        want = 1 + rng.randint(*BRIDGE_APPROACH_TILES)
        level = _bank_level(m, ex, ey)
        tiles: List[Tuple[int, int]] = []
        for s in range(want):
            row = [(ex + dx * s + (0 if dx else j), ey + dy * s + (0 if dy else j))
                   for j in range(lanes)]
            if not all(_approach_ok(m, x, y, level) for x, y in row):
                break
            tiles.extend(row)
        out.append(tiles)
    return out


def _tiled_tex(tex, w: int, h: int, ox: int, oy: int, fallback) -> pygame.Surface:
    """A w x h opaque surface of the periodic texture ``tex`` from (ox, oy)
    (a flat ``fallback`` colour without one)."""
    out = pygame.Surface((w, h), pygame.SRCALPHA)
    if tex is None:
        out.fill(tuple(fallback) + (255,))
        return out
    tw, th = tex.get_size()
    y = -(oy % th)
    while y < h:
        x = -(ox % tw)
        while x < w:
            out.blit(tex, (x, y))
            x += tw
        y += th
    out.fill((0, 0, 0, 255), special_flags=pygame.BLEND_RGBA_MAX)
    return out


def _approach_local(rng, Lp: int, lanes: int, textures) -> pygame.Surface:
    """One approach road drawn running east from the bank (x = along the
    road, 0 at the water side of the bank tile; y = across)."""
    pad = BRIDGE_APPROACH_PAD
    Wp = lanes * TILE + 2 * pad
    vc = Wp / 2.0
    hw = lanes * TILE / 2.0 - 4.0
    tex = textures or {}
    # -- asphalt, sun-bleached, worn lane marks and cracks
    road = _tiled_tex(tex.get(_mg.ROAD), Lp, Wp, rng.randrange(256), rng.randrange(256),
                      _APPROACH_ASPH)
    road.fill((16, 13, 7, 0), special_flags=pygame.BLEND_RGB_ADD)
    u = 4
    while u < Lp - 4:
        if rng.random() < 0.7:
            ln = rng.randint(6, 11)
            pygame.draw.rect(road, _APPROACH_LANE + (255,), (u, int(vc) - 1, ln, 2))
        u += 22
    if lanes > 1:
        for s in (-1, 1):
            u = 0
            y = int(vc + s * (hw - 3.0))
            while u < Lp:
                ln = rng.randint(4, 18)
                if rng.random() < 0.6:
                    pygame.draw.rect(road, _APPROACH_LANE + (255,), (u, y, ln, 1))
                u += ln + rng.randint(1, 8)
    for _ in range(3 + Lp // 16):
        x, y = rng.uniform(0, Lp), rng.uniform(vc - hw + 2, vc + hw - 2)
        a = rng.uniform(0, 2 * math.pi)
        pts = [(x, y)]
        for _s in range(rng.randint(2, 5)):
            a += rng.uniform(-0.8, 0.8)
            ln = rng.uniform(3, 8)
            pts.append((pts[-1][0] + math.cos(a) * ln, pts[-1][1] + math.sin(a) * ln))
        pygame.draw.lines(road, (40, 38, 36, 255), False, pts, 1)
    for _ in range(Lp // 20):                   # potholes
        x, y = rng.uniform(4, Lp - 4), rng.uniform(vc - hw + 4, vc + hw - 4)
        r = rng.uniform(1.5, 3.5)
        pygame.draw.ellipse(road, (46, 44, 42, 255), (x - r, y - r * 0.8, 2 * r, 1.6 * r))
    # ragged edges: a polygon mask, the corners crumbling off
    mask = pygame.Surface((Lp, Wp), pygame.SRCALPHA)
    top, bot = [], []
    for x in range(0, Lp + 4, 4):
        top.append((x, vc - hw + rng.uniform(-1.5, 2.5)))
        bot.append((x, vc + hw + rng.uniform(-2.5, 1.5)))
    pygame.draw.polygon(mask, (255, 255, 255, 255), top + bot[::-1])
    for _ in range(Lp // 6):                    # bites out of the edge
        x = rng.uniform(0, Lp)
        y = vc + rng.choice((-1, 1)) * (hw + rng.uniform(-1.0, 1.0))
        r = rng.uniform(1.5, 3.5)
        pygame.draw.circle(mask, (255, 255, 255, 0), (int(x), int(y)), int(r))
    _mask_mult(road, mask)
    # -- drifted sand: rippled, deeper away from the bridge, creeping in from
    # the edges, spilling over the shoulders
    sand = _tiled_tex(tex.get(_mg.SAND), Lp, Wp, rng.randrange(256), rng.randrange(256),
                      _APPROACH_SAND)
    ang = rng.uniform(-0.7, 0.7) + math.pi / 2
    ca, sa = math.cos(ang), math.sin(ang)
    rip = pygame.Surface((Lp, Wp), pygame.SRCALPHA)
    k = -Wp - Lp
    while k < Wp + Lp:                          # faint ripple crests on the dunes
        pts = []
        ph = rng.uniform(0, 6.3)
        for i in range(0, 2 * (Lp + Wp), 5):
            t = i - (Lp + Wp)
            px = Lp / 2 + ca * t - sa * k
            py = Wp / 2 + sa * t + ca * k + math.sin(t * 0.17 + ph) * 1.6
            pts.append((px, py))
        for a, b in zip(pts[::3], pts[1::3]):   # broken crests, not ruled lines
            if rng.random() < 0.75:
                pygame.draw.line(rip, (222, 200, 156, 70), a, b, 1)
                pygame.draw.line(rip, (128, 102, 70, 55), (a[0] + sa, a[1] - ca),
                                 (b[0] + sa, b[1] - ca), 1)
        k += rng.uniform(5.0, 7.5)
    sand.blit(rip, (0, 0))
    sm = pygame.Surface((Lp, Wp), pygame.SRCALPHA)
    # shoulders: sand along both sides, thinning out away from the road
    for j in range(pad + 3):
        a = int(170 * (1.0 - j / (pad + 3.0)))
        for y in (int(vc - hw) - j, int(vc + hw) + j):
            pygame.draw.line(sm, (255, 255, 255, a), (0, y), (Lp, y))
    for _ in range(Lp // 4):                    # sand creeping in from the edges
        x = Lp * rng.random() ** 0.7
        depth = x / Lp
        r = rng.uniform(1.5, 2.5 + 6.0 * depth * depth) * (1.0 + 0.3 * (lanes - 1))
        y = vc + rng.choice((-1, 1)) * (hw - rng.uniform(0, r * 0.6))
        pygame.draw.ellipse(sm, (255, 255, 255, rng.randint(140, 230)),
                            (x - r * 1.6, y - r * 0.7, r * 3.2, r * 1.4))
    x = rng.uniform(0.7, 1.0) * TILE
    while x < Lp + 8:                           # drifts across the road
        depth = x / Lp
        if rng.random() < 0.15 + 0.8 * depth ** 1.3:
            ln = rng.uniform(5, 9) + 10 * depth
            th = rng.uniform(2.5, 4.5) + 5 * depth
            a2 = ang + rng.uniform(-0.3, 0.3)
            c2, s2 = math.cos(a2), math.sin(a2)
            cy = vc + rng.uniform(-hw * 0.7, hw * 0.7)
            n = 10
            pts = []
            for i in range(n):
                t = 2 * math.pi * i / n
                ex = math.cos(t) * ln * rng.uniform(0.8, 1.1)
                ey = math.sin(t) * th * rng.uniform(0.7, 1.1)
                pts.append((x + ex * c2 - ey * s2, cy + ex * s2 + ey * c2))
            pygame.draw.polygon(sm, (255, 255, 255, rng.randint(150, 230)), pts)
        x += rng.uniform(8, 14) / lanes
    blur = pygame.transform.smoothscale(pygame.transform.smoothscale(sm, (max(1, Lp // 2),
                                                                         max(1, Wp // 2))),
                                        (Lp, Wp))
    _mask_mult(sand, blur)
    out = road
    out.blit(sand, (0, 0))
    # bank embankment stones next to the road on the bank tile
    for _ in range(4 * lanes):
        x = rng.uniform(0, TILE * 0.9)
        y = vc + rng.choice((-1, 1)) * (hw + rng.uniform(2, pad))
        r = rng.uniform(1.0, 2.2)
        c = rng.randint(104, 140)
        pygame.draw.ellipse(out, (c, c - 6, c - 14, 230), (x - r, y - r * 0.8, 2 * r, 1.6 * r))
    # -- fade-out along the road: solid on the bank tile, dissolving to the end
    fm = pygame.Surface((Lp, Wp), pygame.SRCALPHA)
    s0 = TILE * 0.9
    for x in range(Lp):
        t = max(0.0, min(1.0, (x - s0) / max(1.0, Lp - s0)))
        pygame.draw.line(fm, (255, 255, 255, int(255 * max(0.0, 1.0 - t ** 1.5 * 1.3))),
                         (x, 0), (x, Wp))
    fm.blit(_noise_mask(Lp, Wp, 7, rng, 0, 120), (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
    fm.fill((0, 0, 0, 60), special_flags=pygame.BLEND_RGBA_SUB)
    for x in range(int(Lp * 0.92), Lp):         # nothing left at the very end
        pygame.draw.line(fm, (255, 255, 255, 0), (x, 0), (x, Wp))
    fm.fill((255, 255, 255, 255), (0, 0, int(s0), Wp))
    _mask_mult(out, fm)
    return out


def clip_to_water(m, surf: pygame.Surface, wx: int, wy: int) -> pygame.Surface:
    """A copy of ``surf`` (blitted at world px ``wx, wy``) faded out over the
    tiles of ``m`` that are not water or a deck, with a soft edge: a high
    deck's shadow falls on the far water, never on the banks (section 55)."""
    w, h = surf.get_size()
    out = surf.copy()
    if w < 1 or h < 1:
        return out
    mask = pygame.Surface((w, h), pygame.SRCALPHA)
    mask.fill((255, 255, 255, 255))
    wet = _mg.WATER_SURFACE
    for ty in range(wy // TILE, (wy + h - 1) // TILE + 1):
        for tx in range(wx // TILE, (wx + w - 1) // TILE + 1):
            if m.tile(tx, ty) not in wet:
                mask.fill((255, 255, 255, 0), (tx * TILE - wx, ty * TILE - wy, TILE, TILE))
    q = 6
    soft = pygame.transform.smoothscale(
        pygame.transform.smoothscale(mask, (max(1, w // q), max(1, h // q))), (w, h))
    # keep the open water fully dark: only the edge is softened
    soft.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MAX)
    # ... and nothing more than a faint edge over the land
    soft.fill((0, 0, 0, 40), special_flags=pygame.BLEND_RGBA_SUB)
    soft.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MAX)
    out.blit(soft, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    return out


def bridge_approach_decals(m, bd, textures=None) -> List[Tuple[pygame.Surface, Tuple[int, int]]]:
    """Ground decals of the approach roads at both ends of bridge ``bd``:
    ``[(surface, (world x, world y)), ...]`` (one per end that has a road).

    Cracked old asphalt (``textures[ROAD]``: the terrain's own textures when
    given) with worn lane marks and potholes, the width of the deck, half
    buried by drifted sand (``textures[SAND]``): rippled drifts that thicken
    away from the bridge and creep in from the edges, sand shoulders and a
    few embankment stones, and a ragged end that dissolves into the terrain.
    Only on the tiles of :func:`bridge_approach_tiles` and their ground
    neighbours (shoulders; never water, cliffs, landmarks or rails).
    Deterministic per map seed and bridge; lifted with the bank's plateau
    level (section 45)."""
    import random as _random
    out = []
    lanes = max(1, int(bd.width))
    pad = BRIDGE_APPROACH_PAD
    if bd.line:
        for k, (tiles, (x, y)) in enumerate(zip(bridge_approach_tiles(m, bd), bd.axis())):
            if not tiles:
                continue
            rng = _random.Random(f"bridge-road:{getattr(m, 'seed', 0)}:{bd.id}:{k}")
            Lp = len(tiles) * TILE
            a = bd.angle + (0.0 if k else 180.0)
            surf = pygame.transform.rotate(_approach_local(rng, Lp, lanes, textures), -a)
            x = x * TILE + math.cos(math.radians(a)) * Lp / 2.0
            y = y * TILE + math.sin(math.radians(a)) * Lp / 2.0
            w, h = surf.get_size()
            x0, y0 = int(round(x - w / 2.0)), int(round(y - h / 2.0))
            level = _bank_level(m, *tiles[0])
            cut = pygame.Surface((w, h), pygame.SRCALPHA)
            cut.fill((255, 255, 255, 255))
            for ty in range(y0 // TILE, (y0 + h - 1) // TILE + 1):
                for tx in range(x0 // TILE, (x0 + w - 1) // TILE + 1):
                    if not _approach_ok(m, tx, ty, level):
                        cut.fill((255, 255, 255, 0), (tx * TILE - x0, ty * TILE - y0, TILE, TILE))
            _mask_mult(surf, cut)
            out.append((surf, (x0, y0)))
        return out
    for k, ((dx, dy, ex, ey), tiles) in enumerate(zip(bridge_ends(bd),
                                                      bridge_approach_tiles(m, bd))):
        if not tiles:
            continue
        rng = _random.Random(f"bridge-road:{getattr(m, 'seed', 0)}:{bd.id}:{k}")
        nt = len(tiles) // lanes
        Lp, Wp = nt * TILE, lanes * TILE + 2 * pad
        surf = _approach_local(rng, Lp, lanes, textures)
        if dx < 0:
            surf = pygame.transform.flip(surf, True, False)
        elif dy:
            # transpose: the road runs south; flipped once more to run north
            surf = pygame.transform.flip(pygame.transform.rotate(surf, -90), True, False)
            if dy < 0:
                surf = pygame.transform.flip(surf, False, True)
        if dx:
            x0 = ex * TILE if dx > 0 else (ex - nt + 1) * TILE
            y0 = ey * TILE - pad
        else:
            x0 = ex * TILE - pad
            y0 = ey * TILE if dy > 0 else (ey - nt + 1) * TILE
        # shoulders only on ground: clear the parts over neighbouring tiles
        # that are not (water, cliffs, landmarks, rails ...)
        allowed = set(tiles)
        level = _bank_level(m, ex, ey)
        w, h = surf.get_size()
        cut = pygame.Surface((w, h), pygame.SRCALPHA)
        cut.fill((255, 255, 255, 255))
        for ty in range(y0 // TILE, (y0 + h - 1) // TILE + 1):
            for tx in range(x0 // TILE, (x0 + w - 1) // TILE + 1):
                if (tx, ty) in allowed or _approach_ok(m, tx, ty, level):
                    continue
                r = pygame.Rect(tx * TILE - x0, ty * TILE - y0, TILE, TILE)
                cut.fill((255, 255, 255, 0), r)
                # a short soft edge beside the road instead of a hard cut
                for j in range(5):
                    a = (255, 255, 255, int(255 * (1.0 - (j + 1) / 6.0)))
                    if dx and ty < ey:
                        pygame.draw.line(cut, a, (r.left, r.bottom - 1 - j), (r.right - 1, r.bottom - 1 - j))
                    elif dx and ty >= ey + lanes:
                        pygame.draw.line(cut, a, (r.left, r.top + j), (r.right - 1, r.top + j))
                    elif dy and tx < ex:
                        pygame.draw.line(cut, a, (r.right - 1 - j, r.top), (r.right - 1 - j, r.bottom - 1))
                    elif dy and tx >= ex + lanes:
                        pygame.draw.line(cut, a, (r.left + j, r.top), (r.left + j, r.bottom - 1))
        _mask_mult(surf, cut)
        lift = int(round(_mg.LEVEL_LIFT * level)) if level else 0
        out.append((surf, (int(x0), int(y0) - lift)))
    return out


# ---------------------------------------------------------------------------
# section 57: ships in the water - foam line, hull shadow, bow wave and wake
# ---------------------------------------------------------------------------

#: ship water looks: lying still, under way, submerged still, submerged under way
SHIP_WATER_MODES = ("idle", "moving", "sub", "sub_moving")
#: animation frames of the foam (the view steps them with the clock)
SHIP_WATER_PHASES = 4
_FOAM = (232, 242, 240)
_HULL_SHADE = (6, 20, 24)
#: the wake trails this many hull lengths behind a moving ship
SHIP_WAKE_LEN = 1.3
#: half angle of the wake arms (the Kelvin angle, ~19.5 deg)
_KELVIN = 0.354


def _grow(poly, d: float):
    """A convex outline pushed ``d`` px outwards from its centre."""
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    out = []
    for x, y in poly:
        dx, dy = x - cx, y - cy
        ln = math.hypot(dx, dy) or 1.0
        out.append((x + dx / ln * d, y + dy / ln * d))
    return out


def ship_water_sprite(outline, yaw: float, mode: str = "idle", phase: int = 0,
                      point: Tuple[float, float] = (0.0, 0.0)) -> Sprite:
    """The water round a ship hull (section 57), drawn under the ship: a soft dark
    shade under the hull and a thin foam line hugging the water line; under way
    (``moving``) also a bow wave curling off the stem, two foam arms of the wake
    spreading behind at the Kelvin angle and churned white water astern.  A
    submerged boat (``sub`` / ``sub_moving``) is only a dark shape under the
    surface with a ripple (still) or a small feather and trail (moving) at
    ``point`` (its periscope).  ``outline`` is the convex water line outline in
    body space (x forward); deterministic for (outline, yaw, mode, phase).
    Anchor relative to the ship's centre on the water."""
    ss = 2
    rng = random.Random(int(round(yaw * 1000)) * 31 + SHIP_WATER_MODES.index(mode) * 7 + phase)
    ca, sa = math.cos(yaw), math.sin(yaw)
    xs_ = [p[0] for p in outline]
    xb, xst = max(xs_), min(xs_)
    L = max(1.0, xb - xst)
    beam = max(abs(p[1]) for p in outline)
    moving = mode in ("moving", "sub_moving")
    sub = mode in ("sub", "sub_moving")
    wl = L * SHIP_WAKE_LEN if moving and not sub else (L * 0.7 if moving else 0.0)
    pad = 6.0
    # body-space box of everything drawn
    bx0, bx1 = xst - wl - pad, xb + pad
    by = beam + pad + (L + wl) * _KELVIN * (0.0 if sub else 1.0) * (1.0 if moving else 0.0)
    corners = [(bx0, -by), (bx1, -by), (bx1, by), (bx0, by)]
    scr = [(x * ca - y * sa, x * sa + y * ca) for x, y in corners]
    ox = math.floor(min(p[0] for p in scr)) - 1
    oy = math.floor(min(p[1] for p in scr)) - 1
    w = int(math.ceil(max(p[0] for p in scr))) - ox + 2
    h = int(math.ceil(max(p[1] for p in scr))) - oy + 2
    big = pygame.Surface((w * ss, h * ss), pygame.SRCALPHA)

    def P(x, y):
        return ((x * ca - y * sa - ox) * ss, (x * sa + y * ca - oy) * ss)

    def poly(pts, col, width=0):
        pygame.draw.polygon(big, col, [P(x, y) for x, y in pts], width)

    def blob(x, y, r, col):
        px, py = P(x, y)
        pygame.draw.circle(big, col, (int(px), int(py)), max(1, int(r * ss)))

    if sub:
        # the dark boat under the surface
        for d, a in ((1.6, 40), (0.6, 60), (-0.6, 90)):
            poly(_grow(outline, d), _HULL_SHADE + (a,))
        px, py = point
        if moving:
            for k in range(7):          # a thin trail of bubbles behind the periscope
                t = k + (phase % 2) * 0.5
                blob(px - 2.0 - t * 3.2, py + rng.uniform(-0.6, 0.6), 1.0 - k * 0.08,
                     _FOAM + (int(150 - k * 18),))
            for s in (-1, 1):           # the feather: a small V off the periscope
                pygame.draw.line(big, _FOAM + (190,), P(px + 1.0, py), P(px - 4.0, py + s * 2.2),
                                 ss)
        else:
            r = 2.0 + (phase % SHIP_WATER_PHASES) * 0.6
            pts = [(px + math.cos(t * math.pi / 8) * r, py + math.sin(t * math.pi / 8) * r)
                   for t in range(16)]
            poly(pts, _FOAM + (int(120 - phase * 22),), ss)
        surf = pygame.transform.smoothscale(big, (w, h))
        return surf, (ox, oy)
    # shade under the hull (the ship sits in the water, not on it)
    for d, a in ((2.6, 26), (1.6, 34), (0.6, 46)):
        poly(_grow(outline, d), _HULL_SHADE + (a,))
    if moving:
        # churned water astern: a white band of blobs, widening and fading
        n = 64
        for k in range(n):
            t = (k + rng.random()) / n
            x = xst + 1.0 - t * wl * 0.85
            spread = beam * (0.35 + t * 0.7)
            y = max(-1.0, min(1.0, rng.gauss(0.0, 0.45))) * spread
            a = int(235 * (1.0 - t) ** 1.3)
            if a > 12:
                blob(x, y, rng.uniform(0.7, 1.6) * (1.0 + t * 0.5), _FOAM + (a,))
        for k in range(3):                  # the prop wash right astern: solid white
            blob(xst - 0.5 - k * 1.6, 0.0, beam * (0.45 - k * 0.08), _FOAM + (210 - k * 40,))
        # the wake arms from the bow at the Kelvin angle: short feathered strokes
        for s in (-1, 1):
            d = L * 0.45 + (phase % SHIP_WATER_PHASES) * 1.2
            end = L + wl * 0.22
            while d < end:
                seg = rng.uniform(1.6, 3.0)
                x0 = xb - d
                y0 = s * (beam * 0.75 + max(0.0, d - L * 0.45) * _KELVIN)
                a = int(200 * max(0.0, 1.0 - (d - L * 0.45) / (end - L * 0.45)) ** 0.9)
                if a > 10:
                    # a stroke slanting outwards-back like a breaking wave crest
                    pygame.draw.line(big, _FOAM + (a,), P(x0, y0),
                                     P(x0 - seg, y0 + s * seg * 0.75), ss + (1 if a > 120 else 0))
                d += seg + rng.uniform(1.6, 3.4)
        # bow wave: a crescent of white water pushed out round the stem
        tip = max(outline, key=lambda p: p[0])
        for s in (-1, 1):
            side = sorted([p for p in outline if p[1] * s > 0.01], key=lambda p: -p[0])
            if len(side) < 2:
                continue
            (x1, y1), (x2, y2) = side[0], side[1]
            inner = [(tip[0] + 0.6, 0.0), (x1, y1 + s * 0.6), (x2 - 2.0, y2 + s * 0.6)]
            outer = [(x2 - 6.0, y2 + s * 1.2), (x2, y2 + s * 3.2), (x1, y1 + s * 2.8),
                     (tip[0] + 2.0, 0.0)]
            pygame.draw.polygon(big, _FOAM + (170,), [P(*q) for q in inner + outer])
            pygame.draw.lines(big, _FOAM + (235,), False, [P(*q) for q in outer], ss)
    # the foam line at the water line (lapping: a few brighter flecks)
    rim = _grow(outline, 2.0)
    poly(rim, _FOAM + (235 if moving else 200,), ss + 1)
    for k in range(5):
        i = (k * 3 + phase * 2) % len(rim)
        x, y = rim[i]
        blob(x, y, 0.7, _FOAM + (120,))
    surf = pygame.transform.smoothscale(big, (w, h))
    return surf, (ox, oy)


#: px the waterfront decal of a building reaches beyond its footprint
WATERFRONT_PAD = 10
#: a harbor's pier reaches this far (px) into the water
HARBOR_PIER = 22
_WF_SHADE = (8, 24, 28)
_WF_SAND = (180, 150, 104)


def waterfront_decal(m, tx: int, ty: int, w: int, h: int, role: str,
                     seed: int = 0) -> Optional[Sprite]:
    """Where a building standing in the water meets it (section 57), drawn under
    the building: along every footprint edge over water a dark wet band and a
    broken double foam line (a harbor also gets the shade of its tyre fenders,
    and pile stubs under its south face); along edges over land the quay's sand
    and grit spill softly onto the terrain.  A sea oil rig gets a soft shade
    under its deck and an oil sheen.  None when no footprint tile is water.
    Deterministic for its arguments; anchor = world px of the top-left corner."""
    def wet(x, y):
        try:
            return m.tile(x, y) in _mg.WATER_SURFACE
        except (IndexError, AttributeError):
            return False
    if not any(wet(x, y) for y in range(ty, ty + h) for x in range(tx, tx + w)):
        return None
    pad = HARBOR_PIER if role == "harbor" else WATERFRONT_PAD
    W, H = w * TILE + 2 * pad, h * TILE + 2 * pad
    surf = pygame.Surface((W, H), pygame.SRCALPHA)
    rng = random.Random(seed * 7919 + tx * 131 + ty * 17 + len(role))
    if role == "sea_oil_rig":
        r = pygame.Rect(pad + 6, pad + 10, w * TILE - 4, h * TILE - 8)
        for k, a in enumerate((18, 26, 34)):
            pygame.draw.rect(surf, _WF_SHADE + (a,), r.inflate(-k * 6, -k * 6),
                             border_radius=8)
        sx, sy = pad + w * TILE * 0.7, pad + h * TILE + 2
        for col in ((60, 40, 70, 34), (40, 70, 60, 30), (70, 60, 30, 26)):
            pygame.draw.ellipse(surf, col, (sx + rng.uniform(-6, 2), sy + rng.uniform(-4, 1),
                                            rng.uniform(10, 16), rng.uniform(4, 6)))
        return surf, (tx * TILE - pad, ty * TILE - pad)
    sand = pygame.Surface((W, H), pygame.SRCALPHA)
    foam = pygame.Surface((W, H), pygame.SRCALPHA)
    edges = []
    for y in range(ty, ty + h):
        for x in range(tx, tx + w):
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = x + dx, y + dy
                if tx <= nx < tx + w and ty <= ny < ty + h:
                    continue
                edges.append((x, y, dx, dy, wet(nx, ny)))
    for x, y, dx, dy, water in edges:
        # the edge segment in decal px: from (x0, y0) to (x1, y1), outward (dx, dy)
        bx, by = (x - tx) * TILE + pad, (y - ty) * TILE + pad
        if dy:
            ey = by + (TILE if dy > 0 else 0)
            seg = [(bx + i, ey) for i in range(TILE)]
        else:
            ex = bx + (TILE if dx > 0 else 0)
            seg = [(ex, by + i) for i in range(TILE)]
        if water:
            for k, (px, py) in enumerate(seg):
                for d, a in ((1, 70), (2, 56), (3, 40), (4, 24)):
                    surf.set_at((int(px + dx * d), int(py + dy * d)), _WF_SHADE + (a,))
            for d, alpha in ((2 + (dy > 0) * 2, 255), (5 + (dy > 0) * 2, 150)):
                v = rng.random()
                for i, (px, py) in enumerate(seg):
                    v = max(0.0, min(1.0, v + rng.uniform(-0.22, 0.22)))
                    a = int(alpha * (0.25 + 0.75 * v))
                    j = 1 if v > 0.75 else 0
                    foam.set_at((int(px + dx * (d + j)), int(py + dy * (d + j))), _FOAM + (a,))
            if role == "harbor" and dy > 0:
                for i in (6, 20):                       # pile stubs under the quay face
                    px, py = seg[i]
                    pygame.draw.rect(surf, (40, 36, 32, 220), (px - 1, py + 2, 3, 4))
                    pygame.draw.line(surf, _FOAM + (170,), (px - 2, py + 6), (px + 2, py + 6))
        else:
            for px, py in seg:
                depth = rng.uniform(3.0, 8.0)
                for d in range(1, int(depth) + 1):
                    a = int(150 * (1.0 - d / (depth + 1.0)))
                    c = mix(_WF_SAND, (150, 126, 92), rng.random() * 0.4)
                    sand.set_at((int(px + dx * d), int(py + dy * d)), c + (a,))
            for _ in range(3):
                i = rng.randrange(TILE)
                px, py = seg[i]
                d = rng.uniform(2, 6)
                pygame.draw.circle(sand, (128, 120, 108, 200),
                                   (int(px + dx * d), int(py + dy * d)), 1)
    # soften the foam: a blurred copy under a fainter crisp one
    soft = pygame.transform.smoothscale(pygame.transform.smoothscale(foam, (W // 2, H // 2)),
                                        (W, H))
    surf.blit(soft, (0, 0))
    foam.fill((255, 255, 255, 120), special_flags=pygame.BLEND_RGBA_MULT)
    surf.blit(foam, (0, 0))
    surf.blit(sand, (0, 0))
    if role == "harbor":
        _harbor_pier(surf, edges, tx, ty, pad, rng)
    if role in ("cannon_tower", "oil_reservoir"):
        # section 69 / 72: the tower or the oil depot in the water stands on a concrete
        # caisson
        r = pygame.Rect(pad - 5, pad - 5, w * TILE + 10, h * TILE + 10)
        pygame.draw.rect(surf, _FOAM + (120,), r.inflate(6, 6), 2, border_radius=4)
        pygame.draw.rect(surf, (40, 44, 44, 230), r.inflate(2, 2), border_radius=3)
        pygame.draw.rect(surf, (132, 128, 118, 255), r, border_radius=3)
        pygame.draw.rect(surf, (104, 100, 92, 255), r, 2, border_radius=3)
        for px, py in ((r.left + 3, r.top + 3), (r.right - 4, r.top + 3),
                       (r.left + 3, r.bottom - 4), (r.right - 4, r.bottom - 4)):
            pygame.draw.circle(surf, (60, 56, 50, 255), (px, py), 2)        # bollards
        pygame.draw.line(surf, (70, 96, 70, 200), (r.left + 2, r.bottom - 2),
                         (r.right - 3, r.bottom - 2), 2)                    # algae line
    return surf, (tx * TILE - pad, ty * TILE - pad)


def _harbor_pier(surf, edges, tx: int, ty: int, pad: int, rng) -> None:
    """A short concrete pier on piles reaching out from the middle of the harbor's
    longest water side (where the decal's margin allows)."""
    sides: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for x, y, dx, dy, water in edges:
        if water:
            sides.setdefault((dx, dy), []).append((x, y))
    if not sides:
        return
    (dx, dy), tiles = max(sides.items(), key=lambda kv: (len(kv[1]), kv[0]))
    x, y = sorted(tiles)[len(tiles) // 2]
    cx = (x - tx) * TILE + pad + TILE // 2
    cy = (y - ty) * TILE + pad + TILE // 2
    half = TILE // 2
    ln = pad - 2
    if dx:
        x0 = cx + dx * half
        r = pygame.Rect(min(x0, x0 + dx * ln), cy - 5, ln, 10)
    else:
        y0 = cy + dy * half
        r = pygame.Rect(cx - 5, min(y0, y0 + dy * ln), 10, ln)
    piles = [(r.left + 1, r.top + 1), (r.right - 2, r.top + 1), (r.left + 1, r.bottom - 2),
             (r.right - 2, r.bottom - 2)]
    for px, py in piles:
        pygame.draw.circle(surf, _FOAM + (150,), (px, py + 3), 3, 1)
        pygame.draw.rect(surf, (52, 46, 40, 255), (px - 1, py, 2, 4))
    pygame.draw.rect(surf, (128, 124, 114, 255), r)
    pygame.draw.rect(surf, (96, 92, 84, 255), r, 1)
    pygame.draw.line(surf, (196, 160, 52, 255), r.topleft, r.topright)


_JETTY_PLANK = ((112, 84, 56), (96, 72, 48), (124, 96, 64), (84, 66, 46))


def jetty_tile(variant: int = 0, horizontal: bool = True) -> pygame.Surface:
    """One tile of a refinery's mooring jetty (section 57): weathered planks with
    gaps on rusty steel stringers, pile heads with foam at their feet, a bollard
    and two tyre fenders; ``horizontal``: the planks run across x."""
    rng = random.Random(4057 + variant * 31)
    T = TILE
    s = pygame.Surface((T, T), pygame.SRCALPHA)
    for (px, py) in ((4, 4), (T - 5, 4), (4, T - 5), (T - 5, T - 5)):
        pygame.draw.circle(s, _FOAM + (120,), (px, py + 2), 4, 1)
    pygame.draw.rect(s, _WF_SHADE + (60,), (4, 7, T - 8, T - 7))
    for y in (8, T - 10):
        pygame.draw.rect(s, (110, 62, 38, 255), (3, y, T - 6, 2))           # stringers
    y = 4
    while y < T - 5:
        hgt = rng.choice((3, 3, 4))
        col = _JETTY_PLANK[rng.randrange(len(_JETTY_PLANK))]
        x0 = 4 + (rng.randint(0, 3) if rng.random() < 0.25 else 0)
        pygame.draw.rect(s, col + (255,), (x0, y, T - 8 - (x0 - 4), hgt - 1))
        pygame.draw.line(s, mix(col, (255, 240, 200), 0.18) + (255,), (x0, y), (T - 5, y))
        y += hgt
    if rng.random() < 0.6:                                                   # a missing plank
        gy = rng.randint(10, T - 14)
        pygame.draw.rect(s, (24, 40, 44, 255), (rng.randint(6, 12), gy, rng.randint(6, 12), 2))
    for (px, py) in ((4, 4), (T - 5, 4), (4, T - 5), (T - 5, T - 5)):
        pygame.draw.circle(s, (64, 48, 36), (px, py), 3)
        pygame.draw.circle(s, (120, 70, 42), (px - 1, py - 1), 1)
    pygame.draw.circle(s, (40, 38, 36), (T // 2, 6), 2)                         # bollard
    for px in (10, T - 11):
        pygame.draw.circle(s, (26, 26, 26), (px, T - 3), 2)                      # tyres
    if not horizontal:
        s = pygame.transform.rotate(s, 90)
    return s


def outlined(sprite: Sprite, alpha: int = 120) -> Sprite:
    """Add a soft 1 px dark outline around a sprite (readability on busy ground)."""
    surf, (ax, ay) = sprite
    w, h = surf.get_size()
    sil = surf.copy()
    sil.fill((14, 12, 10, 0), special_flags=pygame.BLEND_RGBA_MAX)
    sil.fill((14, 12, 10, 255), special_flags=pygame.BLEND_RGBA_MIN)
    sil.fill((255, 255, 255, alpha), special_flags=pygame.BLEND_RGBA_MULT)
    out = pygame.Surface((w + 2, h + 2), pygame.SRCALPHA)
    for dx, dy in ((0, 1), (2, 1), (1, 0), (1, 2)):
        out.blit(sil, (dx, dy))
    out.blit(surf, (1, 1))
    return out, (ax - 1, ay - 1)


#: the Sand Mutant's scrape (section 94): half length / half width of its sand rim (px)
SCRAPE_STAGES = {"dig1": (8.5, 7.5, 0.7), "dig2": (10.0, 8.5, 1.0), "dug": (13.0, 9.5, 1.0),
                 "crawl": (13.0, 9.5, 1.0)}


def scrape_sprite(yaw: float, stage: str = "dug") -> Sprite:
    """The hollow a Sand Mutant digs, drawn under it: a scooped-out bed inside an uneven rim
    of thrown-up sand, lit like the terrain, its edges melting into whatever ground it lies
    on; ``crawl`` adds the furrow it drags behind.  Deterministic for (yaw, stage)."""
    a, b, amp = SCRAPE_STAGES[stage]
    ca, sa = math.cos(yaw), math.sin(yaw)
    tail = 15.0 if stage == "crawl" else 0.0
    rng = random.Random(93)
    waves = [(rng.uniform(0, _TWO_PI), rng.uniform(0.015, 0.05)) for _ in range(5)]
    lumps = [(q, rng.uniform(0, _TWO_PI)) for q in (3, 5, 8, 11)]
    r = int(a * 1.7 + tail) + 3
    n = 2 * r
    surf = pygame.Surface((n, n), pygame.SRCALPHA)

    def height(wx: float, wy: float) -> float:
        x, y = wx * ca + wy * sa, -wx * sa + wy * ca
        d = math.hypot(x / a, y / b)
        t = math.atan2(y / b, x / a)
        d *= 1.0 + sum(k * math.sin((i + 2) * t + p) for i, (p, k) in enumerate(waves))
        # (the rim is heaped highest in front, as cover, and at the sides)
        # and is steep inside, running out flat outside
        lump = sum(math.sin(q * t + p) for q, p in lumps) / len(lumps)
        rim = (3.0 + 1.1 * math.cos(t) + 1.7 * lump) * math.exp(
            -((d - 0.9) / (0.20 if d < 0.9 else 0.36)) ** 2)
        h = rim - 2.4 * math.exp(-(d / 0.66) ** 4)
        if tail and x < -a * 0.6:
            q = max(0.0, 1.0 + (x + a * 0.6) / tail)
            v = abs(y) / b
            h += q * (2.2 * math.exp(-((v - 0.66) / 0.22) ** 2) - 2.2 * math.exp(-(v / 0.42) ** 2))
        return h * amp
    grain = random.Random(931)
    lx, ly = -LIGHT[0] / LIGHT[2], -LIGHT[1] / LIGHT[2]
    hs = [[height(px - r - 0.5, py - r - 0.5) for px in range(n + 2)] for py in range(n + 2)]
    for py in range(n):
        up, row, dn = hs[py], hs[py + 1], hs[py + 2]
        for px in range(n):
            g = grain.uniform(-1.0, 1.0)
            h = row[px + 1]
            if abs(h) < 0.06:
                continue
            # slope towards the light (screen x / y are world x / y)
            sl = ((row[px + 2] - row[px]) * lx + (dn[px + 1] - up[px + 1]) * ly) * 0.5
            lum = 0.92 + 0.55 * sl + 0.07 * g + (0.17 * h if h < 0 else 0.02 * h)
            lum = max(0.34, min(1.22, lum))
            surf.set_at((px, py), (int(150 * lum), int(124 * lum), int(84 * lum),
                                   int(235 * min(1.0, abs(h) / 1.6))))
    return surf, (-r, -r)


def _turret_roles() -> set:
    out = set()
    for (f, role), u in data.UNITS.items():
        if any(data.WEAPONS[w].turret for w in u.weapons):
            out.add(role)
    return out


class SpriteBank:
    """Pre-rendered, cached sprites for all units, buildings and icons."""

    ROTATIONS = 32
    ROTOR_FRAMES = 12
    #: wall joins pre-rendered by the warmup (lone, ends and straight runs in
    #: the 8 drag directions); corners / junctions render on first use
    WARM_WALL_MASKS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 0x11, 0x22, 0x44, 0x88)
    WRECK_ROTATIONS = 8
    @staticmethod
    def warm_step(role: str) -> int:
        """Every how many headings of a unit the warmup renders."""
        return 4 if role in models.DETAILED_VEHICLES else 1

    #: foot soldiers: alpha of the outline, brightness of the light (section 104)
    TROOP_EDGE = 60
    TROOP_GAIN = 1.3
    #: the warmup renders every SHIP_WARM_STEP-th heading of a ship (section 57)
    SHIP_WARM_STEP = 4
    ICON_SIZE = (96, 64)

    def __init__(self):
        self._unit_sprites: Dict[tuple, List[Optional[Sprite]]] = {}
        self._building_sprites: Dict[tuple, Sprite] = {}
        self._icons: Dict[tuple, pygame.Surface] = {}
        self._rotors: Dict[tuple, List[pygame.Surface]] = {}
        self._ghosts: Dict[tuple, Sprite] = {}
        self._wreck_models: Dict[tuple, Model] = {}
        self._tops: Dict[tuple, float] = {}
        self._turret_roles = _turret_roles()
        self._combo_models: Dict[tuple, Optional[Tuple[str, Model]]] = {}
        self._wall_sprites: Dict[tuple, Sprite] = {}
        self._filtered: Dict[tuple, Tuple[pygame.Surface, pygame.Surface]] = {}
        self._crane_models: Dict[tuple, object] = {}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @classmethod
    def rot_index(cls, angle: float, n: Optional[int] = None) -> int:
        """Index of the pre-rendered rotation closest to ``angle``."""
        n = n or cls.ROTATIONS
        return int(round(angle / _TWO_PI * n)) % n

    @staticmethod
    def team_color(faction: str, color=None) -> Tuple[int, int, int]:
        """Trim colour: the player's ``color`` (section 26) or the faction's."""
        return tuple(color) if color is not None else data.FACTIONS[faction].color

    @staticmethod
    def _tk(key: tuple, faction: str, color) -> tuple:
        """Cache key of a team-coloured sprite: the colour is appended only
        when it differs from the faction's own (a duel keeps the old keys)."""
        if color is None:
            return key
        color = tuple(color)
        f = data.FACTIONS.get(faction)
        if f is not None and color == tuple(f.color):
            return key
        return key + (color,)

    def _cached_rot(self, key: tuple, idx: int, n: int, make: Callable[[float], Sprite]) -> Sprite:
        lst = self._unit_sprites.get(key)
        if lst is None:
            lst = [None] * n
            self._unit_sprites[key] = lst
        spr = lst[idx]
        if spr is None:
            spr = _fin(make(idx * _TWO_PI / n))
            lst[idx] = spr
        return spr

    # ------------------------------------------------------------------
    # units
    # ------------------------------------------------------------------
    def _variant(self, faction: str, role: str, variant: str) -> Optional[Tuple[str, Model]]:
        """Resolve ``"base+extra+..."`` to (normalised name, model) or None.

        ``base`` is one of ``UnitModel.variants`` (or empty for the normal
        body), the extras are names of ``UnitModel.extras`` added to it (e.g.
        ``"fortified+trophy"``, ``"+scanner"``). Unknown names are ignored.
        """
        key = (faction, role, variant)
        if key in self._combo_models:
            return self._combo_models[key]
        um = models.unit_model(faction, role)
        base, _, rest = variant.partition("+")
        if base not in um.variants:
            base = ""
        extras = sorted({e for e in rest.split("+") if e in um.extras}) if rest else []
        res: Optional[Tuple[str, Model]] = None
        if base or extras:
            name = base + "".join("+" + e for e in extras)
            model = um.variants[base] if base else um.body
            if extras:
                model = Model([model] + [um.extras[e] for e in extras])
            res = (name, model)
        self._combo_models[key] = res
        return res

    def unit_body(self, faction: str, role: str, angle: float, frame: int = 0,
                  variant: str = "", color=None) -> Sprite:
        """Body sprite. ``frame`` 1/2 are infantry stride poses (0 = standing);
        ``variant`` picks an alternative body (``"empty"``: a heavy helicopter
        without its bomb load; ``"fortified"`` / ``"deploy"``: a fortified /
        deploying cannon truck or heavy) plus optional add-ons joined with
        ``"+"`` (``"fortified+trophy"``, ``"+scanner"``); unknown variants give
        the normal body.  ``color``: the owner's trim colour (default: the
        faction's)."""
        um = models.unit_model(faction, role)
        if frame and um.walk:
            model = um.walk[(frame - 1) % len(um.walk)]
        else:
            frame = 0
            model = um.body
        res = self._variant(faction, role, variant) if variant and frame == 0 else None
        if res is not None:
            variant, model = res
        else:
            variant = ""
        col = self.team_color(faction, color)
        key = ("body", faction, role, frame) if not variant else ("body", faction, role, variant)
        key = self._tk(key, faction, color)
        edge = 45 if variant in ("dug", "crawl1", "crawl2") else 120    # melts into the sand
        ss = 4 if um.walk else 2            # (figures this small need the finer sampling)
        gain = 1.0
        if um.walk and role != "sand_mutant":   # ... more light and a thin edge (section 104)
            edge, gain = self.TROOP_EDGE, self.TROOP_GAIN
        return self._cached_rot(key, self.rot_index(angle), self.ROTATIONS,
                                lambda a: outlined(render(model, a, col, ss=ss, gain=gain), edge))

    def ship_water(self, faction: str, role: str, angle: float, mode: str = "idle",
                   phase: int = 0) -> Optional[Sprite]:
        """The water round a ship (section 57, :func:`ship_water_sprite`): None for
        units without a water line.  ``mode`` is one of :data:`SHIP_WATER_MODES`;
        rendered lazily per rotation, mode and foam ``phase``, then cached."""
        um = models.unit_model(faction, role)
        if not um.waterline:
            return None
        if mode not in SHIP_WATER_MODES:
            mode = "idle"
        phase = int(phase) % SHIP_WATER_PHASES
        point = (0.0, 0.0)
        sub = um.variants.get("sub")
        if sub is not None:
            b = sub.bounds()
            point = ((b[0] + b[3]) / 2.0, (b[1] + b[4]) / 2.0)
        key = ("water", faction, role, mode, phase)
        return self._cached_rot(key, self.rot_index(angle), self.ROTATIONS,
                                lambda a: ship_water_sprite(um.waterline, a, mode, phase,
                                                            point))

    def scrape(self, angle: float, stage: str = "dug") -> Sprite:
        """A Sand Mutant's sand scrape (:func:`scrape_sprite`), cached per rotation."""
        return self._cached_rot(("scrape", stage), self.rot_index(angle), self.ROTATIONS,
                                lambda a: scrape_sprite(a, stage))

    def sea_mine(self) -> Sprite:
        """The sea mine (section 57, :func:`models.sea_mine_model`), cached; anchor
        relative to its point on the water."""
        spr = self._building_sprites.get(("sea_mine",))
        if spr is None:
            spr = _fin(outlined(render(models.sea_mine_model(), 0.0, None), 90))
            self._building_sprites[("sea_mine",)] = spr
        return spr

    def jetty(self, variant: int = 0, horizontal: bool = True) -> pygame.Surface:
        """A cached refinery jetty tile (:func:`jetty_tile`)."""
        key = ("jetty", int(variant) % 3, bool(horizontal))
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin((jetty_tile(int(variant) % 3, horizontal), (0, 0)))
            self._building_sprites[key] = spr
        return spr[0]

    def unit_turret(self, faction: str, role: str, angle: float,
                    body_angle: Optional[float] = None, variant: str = "",
                    color=None) -> Optional[Sprite]:
        """Turret sprite (or None for units without a turret).

        The anchor is relative to the unit centre. If ``body_angle`` is given
        the turret mount offset (rotated with the hull) is included, so the
        turret sits exactly on its ring; otherwise it is centred. ``variant``
        picks one of ``UnitModel.turret_variants`` (the catapult's arm
        poses); unknown variants give the normal turret.
        """
        um = models.unit_model(faction, role)
        if um.turret is None:
            return None
        col = self.team_color(faction, color)
        model = um.turret_variants.get(variant) if variant else None
        if model is None:
            model, key = um.turret, ("turret", faction, role)
        else:
            key = ("turret", faction, role, variant)
        key = self._tk(key, faction, color)
        surf, (ax, ay) = self._cached_rot(key, self.rot_index(angle), self.ROTATIONS,
                                          lambda a: render(model, a, col))
        if body_angle is not None:
            ox, oy = self.turret_offset(faction, role, body_angle)
            return surf, (ax + ox, ay + oy)
        return surf, (ax, ay)

    def turret_offset(self, faction: str, role: str, body_angle: float) -> Tuple[int, int]:
        """Screen offset of the turret pivot from the unit centre."""
        um = models.unit_model(faction, role)
        mx, my = um.turret_mount
        if not mx and not my:
            return (0, 0)
        # snap to the same rotation as the body sprite to keep them aligned
        a = self.rot_index(body_angle) * _TWO_PI / self.ROTATIONS
        c, s = math.cos(a), math.sin(a)
        return (int(round(mx * c - my * s)), int(round(mx * s + my * c)))

    #: shadow opacity of ground units / rotorcraft fuselage, and of the
    #: rotor disc's shadow (a spinning rotor only half-blocks the light)
    SHADOW_ALPHA = 90
    AIR_SHADOW_ALPHA = 105
    ROTOR_SHADOW_ALPHA = 48

    def unit_shadow(self, faction: str, role: str, angle: float) -> Sprite:
        """Soft ground shadow (body + turret, + rotor disc for rotorcraft).

        Anchor relative to the ground point; for aircraft the view adds the
        altitude offset on top.
        """
        um = models.unit_model(faction, role)

        def make(a: float) -> Sprite:
            m = Model([um.body])
            if um.waterline:
                # ships (section 57): the fine deck details cast no shadow worth its cost
                m = Model([p for p in um.body.parts if p.outline and not p.fragile])
            if um.turret is not None:
                mx, my = um.turret_mount
                m.add(um.turret.move(mx, my))
            if um.rotor is None:
                return render_shadow(m, a, alpha=self.SHADOW_ALPHA)
            return self._rotor_shadow(render_shadow(m, a, alpha=self.AIR_SHADOW_ALPHA),
                                      um.rotors, a)
        return self._cached_rot(("shadow", faction, role), self.rot_index(angle),
                                self.ROTATIONS, make)

    def _rotor_shadow(self, body: Sprite, rotors, a: float) -> Sprite:
        """Add the soft disc shadows of spinning rotors to a fuselage shadow.

        ``rotors`` is one ``(x, y, z, radius, blades)`` hub or a list of them;
        overlapping discs (tandem rotors) do not darken each other.
        """
        if rotors and not isinstance(rotors[0], (tuple, list)):
            rotors = [rotors]
        c, s = math.cos(a), math.sin(a)
        sx, sy = -LIGHT[0] / LIGHT[2], -LIGHT[1] / LIGHT[2]
        discs = []
        for rx, ry, rz, radius, _blades in rotors:
            # the disc is horizontal: its shadow is a circle at the projected hub
            discs.append((rx * c - ry * s + rz * sx, rx * s + ry * c + rz * sy,
                          int(round(radius))))
        bs, (bx, by) = body
        x0 = min([bx] + [int(math.floor(hx)) - r - 2 for hx, _hy, r in discs])
        y0 = min([by] + [int(math.floor(hy)) - r - 2 for _hx, hy, r in discs])
        x1 = max([bx + bs.get_width()] + [int(math.ceil(hx)) + r + 2 for hx, _hy, r in discs])
        y1 = max([by + bs.get_height()] + [int(math.ceil(hy)) + r + 2 for _hx, hy, r in discs])
        w, h = x1 - x0, y1 - y0
        # union of the discs in one layer (BLEND_RGBA_MAX), blurred, then the body
        layer = pygame.Surface((w, h), pygame.SRCALPHA)
        for hx, hy, r in discs:
            pygame.draw.circle(layer, (8, 10, 6, self.ROTOR_SHADOW_ALPHA),
                               (int(round(hx)) - x0, int(round(hy)) - y0), r)
        layer = pygame.transform.smoothscale(
            pygame.transform.smoothscale(layer, (max(1, w // 2), max(1, h // 2))), (w, h))
        out = pygame.Surface((w, h), pygame.SRCALPHA)
        out.blit(bs, (bx - x0, by - y0))
        out.blit(layer, (0, 0))
        return out, (x0, y0)

    def rotor(self, faction: str, role: str, angle: float, phase: float) -> Optional[Sprite]:
        """Animated translucent rotor disc + blurred blades (main rotor).

        ``phase`` is any increasing animation time (e.g. ``unit.anim``); the
        anchor is relative to the unit's projected screen position (already
        including altitude) and includes the rotor hub offset.
        """
        um = models.unit_model(faction, role)
        if um.rotor is None:
            return None
        return self._rotor_sprite(faction, role, um.rotor, angle, phase)

    def rotors(self, faction: str, role: str, angle: float, phase: float) -> List[Sprite]:
        """Every rotor of a helicopter (tandem rotors: rear one last, it is higher)."""
        um = models.unit_model(faction, role)
        return [self._rotor_sprite(faction, role, r, angle, phase) for r in um.rotors]

    #: blade positions of a propeller's animation
    PROP_FRAMES = 6

    def prop(self, radius: float, angle: float, phase: float, spinning: bool = True) -> Sprite:
        """A forward-facing propeller (section 75) seen at heading ``angle``: a translucent
        blurred disc with a bright tip ring and three blades while ``spinning``, else just
        the still blades.  Anchor relative to the propeller's hub on screen; cached."""
        i = self.rot_index(angle)
        fr = int(phase * 30.0) % self.PROP_FRAMES if spinning else 0
        key = ("prop", radius, i, fr, bool(spinning))
        spr = self._rotors.get(key)
        if spr is None:
            a = i * _TWO_PI / self.ROTATIONS
            ss, r = 3, radius
            half = int(math.ceil(r)) + 2
            big = pygame.Surface((2 * half * ss, 2 * half * ss), pygame.SRCALPHA)

            def pt(t: float, k: float = 1.0):
                # the disc stands upright across the heading: body y and z
                y, z = math.cos(t) * r * k, math.sin(t) * r * k
                return ((half - y * math.sin(a)) * ss,
                        (half + y * math.cos(a) - z * HEIGHT_SCALE) * ss)
            hub = (half * ss, half * ss)
            if spinning:
                rim = [pt(k * _TWO_PI / 20) for k in range(20)]
                pygame.draw.polygon(big, (24, 26, 28, 62), rim)
                pygame.draw.polygon(big, (226, 212, 150, 70), rim, ss)
            for b in range(3):
                t = b * _TWO_PI / 3 + (fr / self.PROP_FRAMES) * _TWO_PI / 3 + 0.5
                pygame.draw.line(big, (26, 26, 28, 150 if spinning else 255), hub, pt(t),
                                 2 * ss - 1)
                if not spinning:
                    pygame.draw.line(big, (214, 170, 50, 255), pt(t, 0.82), pt(t), 2 * ss - 1)
            spr = _fin((pygame.transform.smoothscale(big, (2 * half, 2 * half)),
                        (-half, -half)))
            self._rotors[key] = spr
        return spr

    def props(self, faction: str, role: str, angle: float, phase: float,
              spinning: bool = True) -> List[Sprite]:
        """Every propeller of an aircraft, anchored relative to its projected position."""
        um = models.unit_model(faction, role)
        if not um.props:
            return []
        a = self.rot_index(angle) * _TWO_PI / self.ROTATIONS
        c, s = math.cos(a), math.sin(a)
        out = []
        for n, (x, y, z, r) in enumerate(um.props):
            surf, (ax, ay) = self.prop(r, angle, phase + n * 0.07, spinning)
            out.append((surf, (int(round(x * c - y * s)) + ax,
                               int(round(x * s + y * c - z * HEIGHT_SCALE)) + ay)))
        return out

    def _rotor_sprite(self, faction: str, role: str, rotor: tuple, angle: float,
                      phase: float) -> Sprite:
        rx, ry, rz, radius, blades = rotor
        key = (faction, role, radius, abs(blades))
        frames = self._rotors.get(key)
        if frames is None:
            frames = [_fin((self._make_rotor_frame(radius, abs(blades), i), (0, 0)))[0]
                      for i in range(self.ROTOR_FRAMES)]
            self._rotors[key] = frames
        idx = int(phase * 40.0) % self.ROTOR_FRAMES
        if blades < 0:          # counter-rotating
            idx = (self.ROTOR_FRAMES - 1 - idx + self.ROTOR_FRAMES // 2) % self.ROTOR_FRAMES
        surf = frames[idx]
        a = self.rot_index(angle) * _TWO_PI / self.ROTATIONS
        c, s = math.cos(a), math.sin(a)
        hx = rx * c - ry * s
        hy = rx * s + ry * c - rz * HEIGHT_SCALE
        half = surf.get_width() // 2
        return surf, (int(round(hx)) - half, int(round(hy)) - half)

    def unit_top(self, faction: str, role: str) -> float:
        """Height (world px) of the top of a unit's body (cargo sling point)."""
        key = ("top", faction, role)
        top = self._tops.get(key)
        if top is None:
            top = models.unit_model(faction, role).body.bounds()[5]
            self._tops[key] = top
        return top

    def hook_offset(self, faction: str, role: str, angle: float) -> Tuple[float, float, float]:
        """Rotated (dx, dy, z) of the cargo hook below a transport helicopter."""
        hx, hy, hz = models.unit_model(faction, role).hook
        a = self.rot_index(angle) * _TWO_PI / self.ROTATIONS
        c, s = math.cos(a), math.sin(a)
        return (hx * c - hy * s, hx * s + hy * c, hz)

    def _make_rotor_frame(self, radius: float, blades: int, frame: int) -> pygame.Surface:
        r = int(radius)
        size = 2 * r + 4
        c = size // 2
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(surf, (20, 22, 22, 38), (c, c), r)
        pygame.draw.circle(surf, (210, 210, 200, 40), (c, c), r, 1)
        sym = _TWO_PI / blades
        base = frame / self.ROTOR_FRAMES * sym
        layer = pygame.Surface((size, size), pygame.SRCALPHA)
        for trail, alpha, width in ((0.42, 34, 3), (0.26, 60, 3), (0.12, 100, 2), (0.0, 175, 2)):
            layer.fill((0, 0, 0, 0))
            for b in range(blades):
                a = base + b * sym - trail
                ex = c + math.cos(a) * r
                ey = c + math.sin(a) * r
                pygame.draw.line(layer, (24, 24, 24, alpha), (c, c), (ex, ey), width)
            surf.blit(layer, (0, 0))
        pygame.draw.circle(surf, (40, 40, 40, 230), (c, c), 2)
        return surf

    def wreck(self, faction: str, role: str, angle: float) -> Sprite:
        """Charred hulk of a destroyed vehicle (8 rotations, lazily rendered)."""
        key = (faction, role)
        m = self._wreck_models.get(key)
        if m is None:
            um = models.unit_model(faction, role)
            m = Model()
            for p in um.body.parts:
                if not p.fragile:
                    m.add(p.copy(color=mix(p.color if not p.team else (90, 80, 70),
                                           (30, 27, 24), 0.62),
                                 team=False, emissive=False, shine=0.0))
            if um.turret is not None:
                mx, my = um.turret_mount
                t = um.turret.rot_z(0.7).move(mx, my)
                for p in t.parts:
                    m.add(p.copy(color=mix(p.color, (30, 27, 24), 0.62), team=False,
                                 shine=0.0))
            m = m.scale(1.0, 1.0, 0.85)
            self._wreck_models[key] = m
        return self._cached_rot(("wreck", faction, role),
                                self.rot_index(angle, self.WRECK_ROTATIONS),
                                self.WRECK_ROTATIONS, lambda a: render(m, a, None))

    # ------------------------------------------------------------------
    # buildings
    # ------------------------------------------------------------------
    def _building_model(self, faction: str, role: str, state: str) -> Model:
        bm = models.building_model(faction, role)
        if state not in BUILDING_STATES:
            state = "complete"
        return getattr(bm, state)

    def building(self, faction: str, role: str, state: str = "complete", color=None) -> Sprite:
        """Building sprite; anchor relative to the footprint top-left corner."""
        if state not in BUILDING_STATES:
            state = "complete"
        key = self._tk(("b", faction, role, state), faction, color)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render(self._building_model(faction, role, state), 0.0,
                              self.team_color(faction, color)))
            self._building_sprites[key] = spr
        return spr

    def building_whole(self, faction: str, role: str, color=None) -> Sprite:
        """The complete building as one sprite with what the view draws on it as a
        part of its own: the Main Dock with its crane parked on the mast (section
        95) - for the placement ghost and the sold building sinking into the
        ground.  Every other building: :meth:`building`."""
        crane = self.crane_parked(faction, role)
        if crane is None:
            return self.building(faction, role, "complete", color)
        key = self._tk(("bw", faction, role), faction, color)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render(Model([self._building_model(faction, role, "complete"), crane]),
                              0.0, self.team_color(faction, color)))
            self._building_sprites[key] = spr
        return spr

    #: team colour of an unoccupied (neutral) garrison building: light grey, no team
    NEUTRAL_COLOR = (206, 204, 196)

    def neutral_building(self, faction: str, role: str) -> Sprite:
        """The same model with a neutral grey banner: a free fortified ruin (section 22)."""
        key = ("n", faction, role)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render(self._building_model(faction, role, "complete"), 0.0,
                              self.NEUTRAL_COLOR))
            self._building_sprites[key] = spr
        return spr

    def building_shadow(self, faction: str, role: str, state: str = "complete") -> Sprite:
        """Soft ground shadow of a building (anchor relative to footprint top-left)."""
        if state not in BUILDING_STATES:
            state = "complete"
        key = ("s", faction, role, state)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render_shadow(self._building_model(faction, role, state), 0.0, alpha=100))
            self._building_sprites[key] = spr
        return spr

    def building_turret(self, faction: str, role: str, angle: float,
                        color=None) -> Optional[Sprite]:
        """Rotating gun of main_building / light_tower; anchor relative to the
        projected (ground) building centre."""
        bm = models.building_model(faction, role)
        if bm.turret is None:
            return None
        col = self.team_color(faction, color)
        key = self._tk(("bturret", faction, role), faction, color)
        surf, (ax, ay) = self._cached_rot(key, self.rot_index(angle),
                                          self.ROTATIONS, lambda a: render(bm.turret, a, col))
        w, h = bm.footprint
        mx, my = bm.turret_mount
        return surf, (ax + int(round(mx - w * TILE / 2)), ay + int(round(my - h * TILE / 2)))

    def building_spinner(self, faction: str, role: str, angle: float,
                         color=None) -> Optional[Sprite]:
        """Turning radar antenna of a com station (None for other buildings);
        anchor relative to the projected (ground) building centre."""
        bm = models.building_model(faction, role)
        if bm.spinner is None:
            return None
        col = self.team_color(faction, color)
        key = self._tk(("spinner", faction, role), faction, color)
        surf, (ax, ay) = self._cached_rot(key, self.rot_index(angle),
                                          self.ROTATIONS, lambda a: render(bm.spinner, a, col))
        w, h = bm.footprint
        mx, my = bm.spinner_mount
        return surf, (ax + int(round(mx - w * TILE / 2)), ay + int(round(my - h * TILE / 2)))

    # -- slewing repair cranes (section 95) -----------------------------------
    #: alpha of a crane's soft shadow (lattice jibs cast a plain stand-in) and the
    #: most headings it is rendered at (it is blurred: half the long jib's will do)
    CRANE_SHADOW_ALPHA = 62
    CRANE_SHADOW_ROTATIONS = 96

    def crane(self, faction: str, role: str):
        """The :class:`models.CraneModel` of a building (the Main Dock) or of a
        ship with a deck crane (the support ship), None for everything else."""
        key = ("crane", faction, role)
        try:
            return self._crane_models[key]
        except KeyError:
            pass
        cm = None
        try:
            if (faction, role) in data.BUILDINGS:
                cm = models.building_model(faction, role).crane
            elif (faction, role) in data.UNITS:
                cm = models.unit_model(faction, role).crane
        except KeyError:
            cm = None
        self._crane_models[key] = cm
        return cm

    def crane_angle(self, faction: str, role: str, angle: float) -> float:
        """``angle`` snapped to the heading the crane's sprites are rendered at
        (``CraneModel.rotations``: finer than ``ROTATIONS`` - a long jib sweeps a
        lot of ground per step)."""
        cm = self.crane(faction, role)
        n = cm.rotations if cm is not None else self.ROTATIONS
        return (int(round(angle / _TWO_PI * n)) % n) * _TWO_PI / n

    def crane_part(self, faction: str, role: str, part: int, angle: float,
                   color=None) -> Optional[Sprite]:
        """A crane's rotating part at ``angle`` (the boom's heading on the map):
        ``part`` -1 is the top, 0.. the slides along its boom at their inner stop.
        Anchor relative to the screen position of the slewing axis at height 0."""
        cm = self.crane(faction, role)
        if cm is None or part >= len(cm.slides):
            return None
        model = cm.top if part < 0 else cm.slides[part].model
        col = self.team_color(faction, color)
        key = self._tk(("crane", faction, role, part), faction, color)
        n = cm.rotations
        if cm.outline:
            return self._cached_rot(key, self.rot_index(angle, n), n,
                                    lambda a: outlined(render(model, a, col), cm.outline))
        return self._cached_rot(key, self.rot_index(angle, n), n,
                                lambda a: render(model, a, col))

    def crane_shadow(self, faction: str, role: str, part: int, angle: float) -> Optional[Sprite]:
        """Soft ground shadow of :meth:`crane_part` (anchor relative to the ground
        point below the slewing axis)."""
        cm = self.crane(faction, role)
        if cm is None or part >= len(cm.slides):
            return None
        if part < 0:
            model = cm.shade or cm.top
        else:
            model = cm.slides[part].shade or cm.slides[part].model
        n = min(cm.rotations, self.CRANE_SHADOW_ROTATIONS)
        return self._cached_rot(("craneshadow", faction, role, part), self.rot_index(angle, n),
                                n, lambda a: render_shadow(model, a,
                                                           alpha=self.CRANE_SHADOW_ALPHA))

    def crane_parked(self, faction: str, role: str) -> Optional[Model]:
        """The whole crane in its parked pose as one model in the owner's coordinates
        (top and slides on the mount, the hook hoisted): for the building's icon
        and its placement ghost.  None without a crane."""
        cm = self.crane(faction, role)
        if cm is None:
            return None
        mx, my = cm.mount
        m = Model([cm.top])
        for sl in cm.slides:
            m.add(sl.model)
        m.add(cm.hook.move(cm.reach0, 0.0, cm.tip_z0 - 1.2))
        return m.rot_z(cm.park).move(mx, my)

    def crane_hook(self, faction: str, role: str) -> Optional[Sprite]:
        """The crane's hook block (anchor relative to the end of its cable)."""
        cm = self.crane(faction, role)
        if cm is None:
            return None
        key = ("cranehook", faction, role)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(outlined(render(cm.hook, 0.5, None), 150))
            self._building_sprites[key] = spr
        return spr

    def building_overlay(self, faction: str, role: str, stage: str,
                         color=None) -> Optional[Sprite]:
        """A moving part drawn over the building sprite (the missile
        launcher's erector + missile in ``stage``, see
        ``models.LAUNCHER_STAGES``); anchor relative to the footprint top-left.
        None if the building has no such stage."""
        bm = models.building_model(faction, role)
        m = bm.overlays.get(stage)
        if m is None:
            return None
        key = self._tk(("o", faction, role, stage), faction, color)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render(m, 0.0, self.team_color(faction, color)))
            self._building_sprites[key] = spr
        return spr

    def building_overlay_shadow(self, faction: str, role: str, stage: str) -> Optional[Sprite]:
        """Ground shadow of :meth:`building_overlay` (an upright missile casts
        a long one)."""
        bm = models.building_model(faction, role)
        m = bm.overlays.get(stage)
        if m is None:
            return None
        key = ("os", faction, role, stage)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render_shadow(m, 0.0, alpha=100))
            self._building_sprites[key] = spr
        return spr

    def building_fire_points(self, faction: str, role: str) -> List[Tuple[float, float, float]]:
        """(x, y, z) spots in footprint coordinates where a burning oil rig
        shows its flames (empty for other buildings)."""
        return list(models.building_model(faction, role).fire_points)

    def building_tool_points(self, faction: str, role: str) -> List[Tuple[float, float, float]]:
        """(x, y, z) tips of the repair rigs in footprint coordinates."""
        return list(models.building_model(faction, role).tool_points)

    def building_emitters(self, faction: str, role: str) -> List[Tuple[float, float, float, str]]:
        """Ambient (x, y, z, kind) emitters in footprint coordinates; kind is
        "smoke", "steam" or "flame"."""
        return list(models.building_model(faction, role).emitters)

    def building_height(self, faction: str, role: str) -> float:
        return models.building_model(faction, role).height

    # -- concrete walls (one look per set of joins) ---------------------------
    def wall(self, faction: str, mask: int, state: str = "complete", color=None,
             sea: bool = False) -> Sprite:
        """Wall segment joined toward the neighbours of ``mask``
        (``models.wall_mask``); anchor relative to the tile's top-left.  ``sea``:
        the Concrete Sea Wall (section 69, rendered on first use)."""
        if state not in BUILDING_STATES:
            state = "complete"
        key = self._tk(("w", faction, int(mask) & 0xFF, state) + (("sea",) if sea else ()),
                       faction, color)
        spr = self._wall_sprites.get(key)
        if spr is None:
            spr = _fin(render(models.wall_model(faction, mask, state, sea=sea), 0.0,
                              self.team_color(faction, color)))
            self._wall_sprites[key] = spr
        return spr

    def wall_shadow(self, faction: str, mask: int, state: str = "complete",
                    sea: bool = False) -> Sprite:
        if state not in BUILDING_STATES:
            state = "complete"
        key = ("ws", faction, int(mask) & 0xFF, state) + (("sea",) if sea else ())
        spr = self._wall_sprites.get(key)
        if spr is None:
            spr = _fin(render_shadow(models.wall_model(faction, mask, state, sea=sea), 0.0,
                                     alpha=100))
            self._wall_sprites[key] = spr
        return spr

    # -- bridges (section 32) --------------------------------------------------
    @staticmethod
    def _bridge_key(n_water: int, width: int, state: str, variant: int,
                    horizontal: bool, high: bool = False, angle: Optional[float] = None) -> tuple:
        if state not in models.BRIDGE_STATES:
            state = "intact"
        # four worn looks per size (section 55); the rebuild looks do not
        # depend on the variant (fewer renders);
        # only a standing deck has a high look (section 48)
        v = int(variant) & 3 if state in ("intact", "damaged", "destroyed") else 0
        return (max(1, int(n_water)), 2 if int(width) >= 2 else 1, state, v, bool(horizontal),
                models.bridge_high_look(high, state)) + (() if angle is None else (angle,))

    def bridge(self, n_water: int, width: int = 1, state: str = "intact", variant: int = 0,
               horizontal: bool = True, high: bool = False,
               angle: Optional[float] = None) -> Sprite:
        """Bridge deck sprite (:func:`models.bridge_model`); anchor relative
        to the top-left corner of the box including one abutment tile per
        bank (with an ``angle``: to the middle).  ``high``: the tall look of a bridge ships pass under.

        Section 55: the flat land-end parts (``models.BRIDGE_LAND_TAG``) are
        rendered on their own and dissolve towards the box ends
        (:func:`fade_bridge_ends`) into the approach road decal below, so the
        deck has no hard edge on the bank."""
        key = ("br",) + self._bridge_key(n_water, width, state, variant, horizontal, high, angle)
        spr = self._wall_sprites.get(key)
        if spr is None:
            mdl = models.bridge_model(*key[1:])
            land = [p for p in mdl.parts if p.tag == models.BRIDGE_LAND_TAG]
            rest = [p for p in mdl.parts if p.tag != models.BRIDGE_LAND_TAG]
            if land:
                ls, la = render(Model(land), 0.0)
                if angle is None:
                    fade_bridge_ends(ls, la, key[1], key[5], seed=key[4] * 7 + key[1])
                else:
                    _fade_angled_ends(ls, la, key[1], angle, seed=key[4] * 7 + key[1])
                ms, ma = render(Model(rest), 0.0)
                x0, y0 = min(la[0], ma[0]), min(la[1], ma[1])
                x1 = max(la[0] + ls.get_width(), ma[0] + ms.get_width())
                y1 = max(la[1] + ls.get_height(), ma[1] + ms.get_height())
                surf = pygame.Surface((x1 - x0, y1 - y0), pygame.SRCALPHA)
                surf.blit(ls, (la[0] - x0, la[1] - y0))
                surf.blit(ms, (ma[0] - x0, ma[1] - y0))
                spr = _fin((surf, (x0, y0)))
            else:
                spr = _fin(render(mdl, 0.0))
            self._wall_sprites[key] = spr
        return spr

    def bridge_shadow(self, n_water: int, width: int = 1, state: str = "intact",
                      variant: int = 0, horizontal: bool = True, high: bool = False,
                      angle: Optional[float] = None) -> Sprite:
        key = ("brs",) + self._bridge_key(n_water, width, state, variant, horizontal, high, angle)
        spr = self._wall_sprites.get(key)
        if spr is None:
            # cast onto the water surface (z = models.bridge_water_z), not
            # onto the deck's own ground plane: a high deck's shadow falls
            # far off to the side
            wl = models.bridge_water_z(key[6], key[3])
            mdl = models.bridge_model(*key[1:])
            # the flat bank parts cast nothing (section 55: no dark box on the
            # land beside a high deck)
            mdl = Model([p for p in mdl.parts
                         if p.tag not in (models.BRIDGE_LAND_TAG, models.BRIDGE_BANK_TAG)])
            mdl = mdl.move(0, 0, -wl)
            surf, (ax, ay) = render_shadow(mdl, 0.0, alpha=110)
            spr = _fin((surf, (ax, ay + int(round(-wl * HEIGHT_SCALE)))))
            self._wall_sprites[key] = spr
        return spr

    def warm_bridges(self, bridges, states: Iterable[str] = ("intact", "destroyed")) -> int:
        """Pre-render the sprites of the map's ``bridges`` (mapgen.Bridge)
        in ``states``; returns the number of distinct looks."""
        seen = set()
        for bd in bridges:
            hi = bool(getattr(bd, "high", False))
            for st in states:
                k = self._bridge_key(bd.span, bd.width, st, bd.id, bd.horizontal, hi, bd.angle)
                if k in seen:
                    continue
                seen.add(k)
                self.bridge(bd.span, bd.width, st, bd.id, bd.horizontal, hi, bd.angle)
                self.bridge_shadow(bd.span, bd.width, st, bd.id, bd.horizontal, hi, bd.angle)
        return len(seen)

    def wall_ghost(self, faction: str, mask: int, sea: bool = False) -> Sprite:
        """Translucent wall segment for the drag-placement preview."""
        return self.translucent(self.wall(faction, mask, "complete", sea=sea), 150)

    # -- filtered copies (disabled buildings, hidden snipers) ------------------
    def _filtered_copy(self, surf: pygame.Surface, key: tuple, rgba) -> pygame.Surface:
        hit = self._filtered.get(key)
        if hit is None or hit[0] is not surf:
            out = surf.copy()
            out.fill(rgba, special_flags=pygame.BLEND_RGBA_MULT)
            if len(self._filtered) > 4096:
                self._filtered.clear()
            hit = (surf, out)
            self._filtered[key] = hit
        return hit[1]

    def dimmed(self, sprite: Sprite, factor: float = 0.5) -> Sprite:
        """Darkened copy of a (cached) sprite: switched-off buildings."""
        surf, anchor = sprite
        f = max(0, min(255, int(255 * factor)))
        return self._filtered_copy(surf, ("dim", id(surf), f), (f, f, f, 255)), anchor

    def translucent(self, sprite: Sprite, alpha: int = 110) -> Sprite:
        """Semi-transparent copy of a (cached) sprite: an own hidden sniper."""
        surf, anchor = sprite
        a = max(0, min(255, int(alpha)))
        return self._filtered_copy(surf, ("alpha", id(surf), a), (255, 255, 255, a)), anchor

    def ghost(self, faction: str, role: str) -> Sprite:
        """Translucent complete-building sprite for the placement preview."""
        key = (faction, role)
        g = self._ghosts.get(key)
        if g is None:
            surf, anchor = self.building_whole(faction, role)
            s2 = surf.copy()
            s2.fill((255, 255, 255, 150), special_flags=pygame.BLEND_RGBA_MULT)
            g = (s2, anchor)
            self._ghosts[key] = g
        return g

    # ------------------------------------------------------------------
    # icons
    # ------------------------------------------------------------------
    def icon(self, faction: str, role: str, size: Tuple[int, int] = (96, 64)) -> pygame.Surface:
        """Sidebar button picture: lit model render on a dark gradient plate."""
        size = (int(size[0]), int(size[1]))
        key = (faction, role, size)
        ic = self._icons.get(key)
        if ic is None:
            ic = _fin((self._make_icon(faction, role, size), (0, 0)))[0]
            self._icons[key] = ic
        return ic

    def _icon_model(self, faction: str, role: str) -> Tuple[Model, float]:
        if (faction, role) in data.UNITS:
            um = models.unit_model(faction, role)
            m = Model([um.body])
            yaw = 2.45
            if um.turret is not None:
                mx, my = um.turret_mount
                # a dedicated pose reads better in the small picture (catapult)
                m.add(um.turret_variants.get("icon", um.turret).move(mx, my))
            for x, y, z, r in um.props:             # still propeller blades (section 75)
                for k in range(3):
                    t = 0.5 + k * _TWO_PI / 3
                    m.add(models.beam((x, y, z), (x, y + math.cos(t) * r, z + math.sin(t) * r),
                                      1.0, 0.5, (40, 40, 42)))
            return m, yaw
        bdef = data.BUILDINGS.get((faction, role))
        if getattr(bdef, "wall", False):
            # a short wall corner reads better than one straight segment
            e, s_, w_, n = (1 << models.WALL_DIRS.index(d)
                            for d in ((1, 0), (0, 1), (-1, 0), (0, -1)))
            m = Model([models.wall_model(faction, e | s_)])
            m.add(models.wall_model(faction, e | w_).move(TILE, 0))
            m.add(models.wall_model(faction, w_).move(2 * TILE, 0))
            m.add(models.wall_model(faction, n).move(0, TILE))
            return m, 0.0
        bm = models.building_model(faction, role)
        m = Model([bm.complete])
        if "ready" in bm.overlays:
            m.add(bm.overlays["ready"])        # the launcher with its missile up
        if bm.turret is not None:
            mx, my = bm.turret_mount
            m.add(bm.turret.rot_z(2.3).move(mx, my))
        if bm.spinner is not None:
            mx, my = bm.spinner_mount
            m.add(bm.spinner.rot_z(0.5).move(mx, my))
        if bm.crane is not None:
            m.add(self.crane_parked(faction, role))    # the dock's crane (section 95)
        return m, 0.0

    def _make_icon(self, faction: str, role: str, size: Tuple[int, int]) -> pygame.Surface:
        w, h = size
        plate = pygame.Surface(size, pygame.SRCALPHA)
        top, bot = (58, 55, 50), (20, 19, 18)
        tint = data.FACTIONS.get(faction).dark if faction in data.FACTIONS else (40, 40, 40)
        for y in range(h):
            t = y / max(1, h - 1)
            col = mix(top, bot, t)
            col = mix(col, tint, 0.12 * (1 - t))
            pygame.draw.line(plate, col + (255,), (0, y), (w - 1, y))
        # soft spotlight behind the model
        gw, gh = max(4, w // 4), max(4, h // 4)
        glow = pygame.Surface((gw, gh), pygame.SRCALPHA)
        for i in range(8, 0, -1):
            rw, rh = gw * i / 8.0, gh * 0.8 * i / 8.0
            pygame.draw.ellipse(glow, (255, 236, 200, int(10 * (9 - i))),
                                (gw / 2 - rw / 2, gh * 0.58 - rh / 2, rw, rh))
        plate.blit(pygame.transform.smoothscale(glow, size), (0, 0))
        model, yaw = self._icon_model(faction, role)
        surf1, a1 = render(model, yaw, self.team_color(faction), ss=1, outline=False)
        bw, bh = surf1.get_size()
        scale = min((w - 10) / max(1, bw - 4), (h - 10) / max(1, bh - 4), 6.0)
        surf, anchor = render(model, yaw, self.team_color(faction), scale=scale, ss=2)
        shadow, sa = render_shadow(model, yaw, scale=scale, alpha=110)
        sw, sh = surf.get_size()
        ox = (w - sw) // 2 - anchor[0]
        oy = (h - sh) // 2 - anchor[1]
        plate.blit(shadow, (ox + sa[0], oy + sa[1]))
        plate.blit(surf, (ox + anchor[0], oy + anchor[1]))
        # bevelled frame
        pygame.draw.line(plate, (96, 90, 80), (0, 0), (w - 1, 0))
        pygame.draw.line(plate, (96, 90, 80), (0, 0), (0, h - 1))
        pygame.draw.line(plate, (10, 10, 10), (0, h - 1), (w - 1, h - 1))
        pygame.draw.line(plate, (10, 10, 10), (w - 1, 0), (w - 1, h - 1))
        pygame.draw.line(plate, data.FACTIONS[faction].color, (1, h - 2), (w // 4, h - 2))
        return plate

    # ------------------------------------------------------------------
    # warmup
    # ------------------------------------------------------------------
    def warmup(self, factions: Optional[Iterable[str]] = None,
               progress_cb: Optional[Callable[[float], None]] = None) -> None:
        """Pre-render everything for ``factions`` (default: all).

        ``progress_cb(fraction)`` is called regularly with a value in 0..1.
        """
        facs = list(factions) if factions else list(data.FACTION_IDS)
        jobs: List[Callable[[], object]] = []
        n = self.ROTATIONS
        for f in facs:
            # only what the faction can field (+ legacy units of old saves);
            # the other faction's content renders on demand if ever needed
            legacy = data.LEGACY_UNIT_ROLES.get(f, ())
            for role in data.UNIT_ROLES:
                if not (data.unit_available(f, role) or role in legacy):
                    continue
                um = models.unit_model(f, role)
                frames = [0] + ([1, 2] if um.walk else [])
                # ships (section 57: detailed, slow to turn) warm every 4th
                # heading; the others render on first use (~3 ms each)
                # and so do the ground vehicles (section 105)
                step = self.SHIP_WARM_STEP if um.waterline else self.warm_step(role)
                for i in range(0, n, step):
                    a = i * _TWO_PI / n
                    for fr in frames:       # walking poses: every 2nd heading (~2 ms each)
                        if not (fr and i % 2):
                            jobs.append(lambda f=f, r=role, a=a, fr=fr: self.unit_body(f, r, a, fr))
                    for var in um.variants:
                        if var in um.lazy_variants:
                            continue        # short transitions render on demand
                        jobs.append(lambda f=f, r=role, a=a, v=var:
                                    self.unit_body(f, r, a, 0, v))
                    if not (um.walk and i % 2):     # (foot soldiers: like the poses)
                        jobs.append(lambda f=f, r=role, a=a: self.unit_shadow(f, r, a))
                    if um.turret is not None:
                        jobs.append(lambda f=f, r=role, a=a: self.unit_turret(f, r, a))
                    for var in um.turret_variants:
                        if var not in um.lazy_variants:
                            jobs.append(lambda f=f, r=role, a=a, v=var:
                                        self.unit_turret(f, r, a, variant=v))
                if um.rotor is not None:
                    jobs.append(lambda f=f, r=role: self.rotors(f, r, 0.0, 0.0))
                if um.crane is not None:
                    jobs.extend(self._crane_jobs(f, role, um.crane))
                jobs.append(lambda f=f, r=role: self.icon(f, r, self.ICON_SIZE))
            for role in data.BUILDING_ROLES:
                if not data.building_available(f, role):
                    continue
                for st in BUILDING_STATES:
                    jobs.append(lambda f=f, r=role, st=st: self.building(f, r, st))
                    jobs.append(lambda f=f, r=role, st=st: self.building_shadow(f, r, st))
                bm = models.building_model(f, role)
                if bm.crane is not None:
                    jobs.extend(self._crane_jobs(f, role, bm.crane))
                for stage in bm.overlays:
                    jobs.append(lambda f=f, r=role, st=stage: self.building_overlay(f, r, st))
                    jobs.append(lambda f=f, r=role, st=stage:
                                self.building_overlay_shadow(f, r, st))
                if bm.turret is not None:
                    for i in range(n):
                        a = i * _TWO_PI / n
                        jobs.append(lambda f=f, r=role, a=a: self.building_turret(f, r, a))
                if bm.spinner is not None:
                    for i in range(n):
                        a = i * _TWO_PI / n
                        jobs.append(lambda f=f, r=role, a=a: self.building_spinner(f, r, a))
                jobs.append(lambda f=f, r=role: self.icon(f, r, self.ICON_SIZE))
            for mask in self.WARM_WALL_MASKS:
                for st in BUILDING_STATES:
                    jobs.append(lambda f=f, mk=mask, st=st: self.wall(f, mk, st))
                    jobs.append(lambda f=f, mk=mask, st=st: self.wall_shadow(f, mk, st))
        total = len(jobs)
        step = max(1, total // 100)
        for i, job in enumerate(jobs):
            job()
            if progress_cb is not None and (i % step == 0 or i == total - 1):
                progress_cb((i + 1) / total)

    #: how many headings of a crane the warmup renders (evenly spread, like
    #: ``ROTATIONS``): what a parked dock crane and a boom stowed on a ship at any of
    #: its headings show.  The headings in between (the dock's jib has 192) render
    #: on first use, while it slews: about 1.5 ms a heading for the dock, well
    #: under a frame - warming them all cost a third of a second a faction
    CRANE_WARM = 32

    def _crane_jobs(self, faction: str, role: str, cm, color=None) -> List[Callable[[], object]]:
        """Warmup jobs of a slewing crane (section 95): its top and slides and their
        shadows at ``CRANE_WARM`` headings and at the parked one, the hook.  With
        ``color`` (another player's): the coloured top and slides only (the shadows
        and the hook are shared)."""
        jobs: List[Callable[[], object]] = []
        n = cm.rotations
        step = max(1, n // self.CRANE_WARM)
        idx = set(range(0, n, step))
        idx.add(self.rot_index(cm.park, n))
        for i in sorted(idx):
            a = i * _TWO_PI / n
            for part in range(-1, len(cm.slides)):
                jobs.append(lambda a=a, p=part: self.crane_part(faction, role, p, a, color))
                if color is None:
                    jobs.append(lambda a=a, p=part: self.crane_shadow(faction, role, p, a))
        if color is None:
            jobs.append(lambda: self.crane_hook(faction, role))
        return jobs

    def warm_colors(self, pairs: Iterable[Tuple[str, Tuple[int, int, int]]],
                    progress_cb: Optional[Callable[[float], None]] = None) -> None:
        """Pre-render the team-coloured sprites of extra player colours
        (section 26): for each ``(faction, colour)`` the unit bodies / walk
        frames / variants / turrets, the buildings with their overlays, guns
        and antennas, the slewing cranes (section 95) and the walls.  Shadows,
        rotors, wrecks and icons do not depend on the colour and are shared.  Already cached sprites cost
        nothing, so calling it again for the same colours is cheap."""
        jobs: List[Callable[[], object]] = []
        n = self.ROTATIONS
        for f, col in pairs:
            if f not in data.FACTIONS or col is None:
                continue
            col = tuple(col)
            if col == tuple(data.FACTIONS[f].color):
                continue                    # the faction's own: warmup() covers it
            legacy = data.LEGACY_UNIT_ROLES.get(f, ())
            for role in data.UNIT_ROLES:
                if not (data.unit_available(f, role) or role in legacy):
                    continue
                um = models.unit_model(f, role)
                frames = [0] + ([1, 2] if um.walk else [])
                # ships (section 57: detailed, slow to turn) warm every 4th
                # heading; the others render on first use (~3 ms each)
                step = self.SHIP_WARM_STEP if um.waterline else self.warm_step(role)
                for i in range(0, n, step):
                    a = i * _TWO_PI / n
                    for fr in frames:
                        jobs.append(lambda f=f, r=role, a=a, fr=fr, c=col:
                                    self.unit_body(f, r, a, fr, color=c))
                    for var in um.variants:
                        if var not in um.lazy_variants:
                            jobs.append(lambda f=f, r=role, a=a, v=var, c=col:
                                        self.unit_body(f, r, a, 0, v, color=c))
                    if um.turret is not None:
                        jobs.append(lambda f=f, r=role, a=a, c=col:
                                    self.unit_turret(f, r, a, color=c))
                    for var in um.turret_variants:
                        if var not in um.lazy_variants:
                            jobs.append(lambda f=f, r=role, a=a, v=var, c=col:
                                        self.unit_turret(f, r, a, variant=v, color=c))
                if um.crane is not None:
                    jobs.extend(self._crane_jobs(f, role, um.crane, col))
            for role in data.BUILDING_ROLES:
                if not data.building_available(f, role):
                    continue
                for st in BUILDING_STATES:
                    jobs.append(lambda f=f, r=role, st=st, c=col: self.building(f, r, st, c))
                bm = models.building_model(f, role)
                if bm.crane is not None:
                    jobs.extend(self._crane_jobs(f, role, bm.crane, col))
                for stage in bm.overlays:
                    jobs.append(lambda f=f, r=role, st=stage, c=col:
                                self.building_overlay(f, r, st, color=c))
                for i in range(n):
                    a = i * _TWO_PI / n
                    if bm.turret is not None:
                        jobs.append(lambda f=f, r=role, a=a, c=col:
                                    self.building_turret(f, r, a, color=c))
                    if bm.spinner is not None:
                        jobs.append(lambda f=f, r=role, a=a, c=col:
                                    self.building_spinner(f, r, a, color=c))
            for mask in self.WARM_WALL_MASKS:
                for st in BUILDING_STATES:
                    jobs.append(lambda f=f, mk=mask, st=st, c=col: self.wall(f, mk, st, c))
        total = len(jobs)
        step = max(1, total // 100)
        for i, job in enumerate(jobs):
            job()
            if progress_cb is not None and (i % step == 0 or i == total - 1):
                progress_cb((i + 1) / total)
        if progress_cb is not None and not total:
            progress_cb(1.0)
