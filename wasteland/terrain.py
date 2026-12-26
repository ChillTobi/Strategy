"""Terrain rendering: textured ground, extruded mountains and ruins, fog, minimap.

The battlefield is drawn from pre-rendered 512x512 px *chunks*.  Each chunk is
composed once (lazily or via :meth:`TerrainRenderer.prerender_all`) from:

* tileable procedural ground textures (sand, dirt, rock, rubble, asphalt),
  blended with soft, noise-ragged masks so terrain types melt into each other;
* hill shading computed from ``GameMap.heights`` and ``settings.LIGHT_DIR``;
* per-tile detail stamps (pebbles, cracks, debris), faded lane markings,
  oil puddles with an iridescent sheen and scattered decals (craters, burnt
  car wrecks, dead trees, bones, barrels);
* murky lakes with depth, a wet sand bank and shoreline scum;
* cast shadows, terraced mountain massifs whose south cliff faces are
  extruded upwards by ``HEIGHT_SCALE``, and 3D extruded city ruins.

Everything with height is baked into the chunks (the contract allows it), so
:meth:`draw_ruins` is a no-op.  No per-pixel Python loops are used: all pixel
work is done by pygame blits / fills / smoothscale in C.
"""
from __future__ import annotations

import math
import random
import sys
from typing import Callable, Dict, List, Optional, Tuple

import pygame

from . import groundcover
from .mapgen import (BRIDGE, CLIFF, RAMP, DIRT, MOUNTAIN, OIL, ROAD, ROCK, RUBBLE, RUIN, SAND, WATER,
                     GameMap, Ruin)
from .mapgen import (LEVEL_LIFT, LEVEL_Z, MAX_LEVEL, RAMP_E, RAMP_N, RAMP_S, RAMP_W)
from .mapgen import SCENERY_DUNE, SCENERY_FOREST, SCENERY_WRECKS, street_lines, tile_line
from .settings import HEIGHT_SCALE, LIGHT_DIR, TILE

CHUNK = 512                 # chunk size in px (multiple of TILE)
CT = CHUNK // TILE          # tiles per chunk side
SMOOTH = 4                  # lines at an angle are drawn this much larger, then scaled down
HALF = TILE // 2            # px per tile of the half-resolution masks
TEX = 512                   # period of the tileable ground textures
EXTRUDE_MARGIN = 3          # tiles south of a chunk whose features can rise into it
SHADOW_MARGIN = 2           # tiles north/west of a chunk whose shadows can fall into it
SHADOW_LEN = 0.55           # cast shadow length per px of height
SHADOW_ALPHA = 105
#: world z of the mountain terrace levels (first = the base cliff)
MOUNTAIN_LEVELS = (0.0, 26.0, 38.0, 50.0, 62.0, 74.0)
#: screen lift (px) of each plateau level (section 45): GameMap.lift_px of a top
PLATEAU_LIFT = tuple(int(round(k * LEVEL_LIFT)) for k in range(MAX_LEVEL + 1))
#: colour added to a plateau top per level (higher ground catches more sun)
PLATEAU_TOP_ADD = ((0, 0, 0), (14, 12, 7), (26, 22, 13))

_L = math.sqrt(sum(c * c for c in LIGHT_DIR))
LX, LY, LZ = (c / _L for c in LIGHT_DIR)
#: ground offset of a shadow cast by a point 1 px high
SHADOW_DX = -LX / LZ * SHADOW_LEN
SHADOW_DY = -LY / LZ * SHADOW_LEN

MINIMAP_COLORS = {
    SAND: (186, 156, 106), DIRT: (128, 104, 76), ROCK: (122, 114, 102),
    ROAD: (64, 63, 62), RUBBLE: (112, 105, 96), WATER: (52, 92, 104),
    MOUNTAIN: (98, 86, 74), RUIN: (78, 74, 72), OIL: (22, 20, 20),
    BRIDGE: (52, 92, 104),  # the deck is drawn as a sprite over the water
    CLIFF: (92, 80, 66), RAMP: (140, 118, 88),
}
#: scenery on the minimap / preview (section 109): (colour, share of it over the tile's own at
#: most, blurred cover (0..255) where the tint starts and where it is full)
SCENERY_COLORS = {SCENERY_DUNE: ((220, 190, 134), 0.40, 40, 130),
                  SCENERY_FOREST: ((98, 92, 58), 0.46, 70, 190),
                  SCENERY_WRECKS: ((104, 80, 66), 0.42, 80, 190)}
#: the open ground the scenery tint and the clay of a dry river bed show on
OPEN_GROUND = frozenset((SAND, DIRT, ROCK))
#: the dry river bed ("riverbed" maps, ``GameMap.dry_bed``) on the minimap / preview: pale clay,
#: darker along its rim
BED_COLOR = (214, 202, 176)
BED_RIM_COLOR = (170, 152, 122)
#: the ruins of a "city" map there: pale blocks between the dark streets
CITY_RUIN_COLOR = (158, 148, 138)
CITY_RUBBLE_COLOR = (92, 87, 82)

#: tiles drawn as water: a bridge deck (standing or fallen) is a dynamic
#: sprite of view.py over the water, so its fall / rebuild never touches the
#: cached chunks or minimaps (ARCHITECTURE.md section 32)
_WET = frozenset((WATER, BRIDGE))

Color = Tuple[int, int, int]


# ---------------------------------------------------------------------------
# small pixel helpers (all C-speed)
# ---------------------------------------------------------------------------

def _native_surface(buf: bytes, w: int, h: int) -> pygame.Surface:
    """Per-pixel-alpha surface in the *default* pixel format from raw bytes.

    ``buf`` must already be in that format's byte order (see
    :func:`_alpha_byte`).  Surfaces made by ``pygame.image.frombuffer`` use a
    different channel order, which makes every later blit take a slow path,
    so pixel data is written straight into a standard surface instead.
    """
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    if s.get_pitch() == w * 4:
        s.get_buffer().write(buf, 0)
        return s
    tmp = pygame.image.frombuffer(buf, (w, h), "RGBA")  # pragma: no cover - odd pitch
    s.blit(tmp, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
    return s


def _alpha_byte() -> int:
    """Byte offset of the alpha channel inside a default SRCALPHA pixel."""
    mask = pygame.Surface((1, 1), pygame.SRCALPHA).get_masks()[3]
    off = (mask.bit_length() - 8) // 8
    return off if sys.byteorder == "little" else 3 - off


def _gray_surface(vals: bytes, w: int, h: int) -> pygame.Surface:
    """RGBA surface whose four channels all equal the given grey values."""
    buf = bytearray(w * h * 4)
    for c in range(4):
        buf[c::4] = vals
    return _native_surface(bytes(buf), w, h)


def _rgb_surface(r: bytes, g: bytes, b: bytes, w: int, h: int) -> pygame.Surface:
    buf = bytearray(w * h * 3)
    buf[0::3] = r
    buf[1::3] = g
    buf[2::3] = b
    out = pygame.Surface((w, h))
    out.blit(pygame.image.frombuffer(bytes(buf), (w, h), "RGB"), (0, 0))
    return out


def _blur121(vals: bytes, w: int, h: int) -> bytes:
    """Separable (1, 2, 1) blur of a small w*h byte grid (edges replicated).

    Each pass rounds like ``(a + 2*b + c + 2) >> 2``.  The whole grid is
    processed at once as one big integer with a 16-bit lane per cell (SWAR):
    neighbours are lane shifts, and no lane can overflow into the next one
    (at most 4*255+2 before the shift), so this is exact and ~100x faster than
    a per-cell Python loop.
    """
    if w <= 0 or h <= 0:
        return b""
    W = w + 2                                 # one replicated cell left/right
    rows = [vals[j * w:(j + 1) * w] for j in range(h)]
    rows = [r[:1] + r + r[-1:] for r in rows]
    padded = b"".join([rows[0]] + rows + [rows[-1]])   # replicated top/bottom row
    n = len(padded)
    wide = bytearray(2 * n)
    wide[0::2] = padded
    g = int.from_bytes(wide, "little")
    ones = _lane_ones(n)
    mask, two = ones * 0xFF, ones * 2
    g = (((g << 16) + (g << 1) + (g >> 16) + two) >> 2) & mask      # horizontal
    s = 16 * W
    g = (((g << s) + (g << 1) + (g >> s) + two) >> 2) & mask        # vertical
    low = g.to_bytes(2 * n, "little")[0::2]
    return b"".join(low[j * W + 1:j * W + 1 + w] for j in range(1, h + 1))


_LANE_ONES: Dict[int, int] = {}


def _lane_ones(n: int) -> int:
    """Integer with the value 1 in each of ``n`` little-endian 16-bit lanes."""
    v = _LANE_ONES.get(n)
    if v is None:
        if len(_LANE_ONES) > 16:
            _LANE_ONES.clear()
        v = _LANE_ONES[n] = int.from_bytes(b"\x01\x00" * n, "little")
    return v


def _changed_boxes(old: bytes, new: bytes, w: int, h: int, dx: int, dy: int
                   ) -> List[Tuple[int, int, int, int]]:
    """Boxes ``(i0, j0, i1, j1)`` (inclusive) covering every cell of grid
    ``new`` that differs from grid ``old`` shifted by ``(dx, dy)`` cells (new
    cell (i, j) corresponds to old cell (i + dx, j + dy)); cells without an
    old counterpart count as changed.  Changed rows are grouped into bands
    (rows at most one apart), each with the union of its column ranges, so
    separate areas of change are not merged into one huge box.
    """
    lo, hi = max(0, -dx), min(w, w - dx)
    boxes: List[Tuple[int, int, int, int]] = []
    if dx > 0:
        boxes.append((hi, 0, w - 1, h - 1))         # columns scrolled in
    elif dx < 0:
        boxes.append((0, 0, lo - 1, h - 1))
    n = hi - lo
    band: Optional[List[int]] = None                 # [i0, j0, i1, j1]
    for j in range(h):
        pj = j + dy
        if not 0 <= pj < h:
            first, last = 0, w - 1                   # row scrolled in
        else:
            a = new[j * w + lo:j * w + hi]
            b = old[pj * w + lo + dx:pj * w + hi + dx]
            if a == b:
                continue
            x = int.from_bytes(a, "big") ^ int.from_bytes(b, "big")
            first = lo + n - 1 - (x.bit_length() - 1) // 8
            last = lo + n - 1 - ((x & -x).bit_length() - 1) // 8
        if band is not None and band[3] >= j - 2:
            band[0], band[2], band[3] = min(band[0], first), max(band[2], last), j
        else:
            if band is not None:
                boxes.append((band[0], band[1], band[2], band[3]))
            band = [first, j, last, j]
    if band is not None:
        boxes.append((band[0], band[1], band[2], band[3]))
    return boxes


def _edge_band(half: pygame.Surface, d: int) -> pygame.Surface:
    """The rim of a mask: mask minus the mask eroded by ``d`` px."""
    eroded = half.copy()
    for off in ((d, 0), (-d, 0), (0, d), (0, -d)):
        eroded.blit(half, off, special_flags=pygame.BLEND_RGBA_MIN)
    band = half.copy()
    band.blit(eroded, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
    return band


def _facing_bands(half: pygame.Surface, d: int) -> Tuple[pygame.Surface, pygame.Surface]:
    """The rim of a mask split by the way it faces: (north-west facing,
    south-east facing) bands ``d`` px deep (every channel = the band)."""
    out = []
    for sgn in (1, -1):
        eroded = half.copy()
        for k in range(1, d + 1):
            eroded.blit(half, (sgn * k, sgn * k), special_flags=pygame.BLEND_RGBA_MIN)
        if sgn == 1:        # the blit leaves the top / left strip: nothing NW
            eroded.fill((0, 0, 0, 0), (0, 0, half.get_width(), d))
            eroded.fill((0, 0, 0, 0), (0, 0, d, half.get_height()))
        else:
            w, h = half.get_size()
            eroded.fill((0, 0, 0, 0), (0, h - d, w, d))
            eroded.fill((0, 0, 0, 0), (w - d, 0, d, h))
        band = half.copy()
        band.blit(eroded, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
        out.append(band)
    return out[0], out[1]


def _range_table(lo: int, hi: int) -> bytes:
    """Translation table mapping 0..255 linearly onto lo..hi."""
    return bytes(int(lo + (hi - lo) * i / 255.0 + 0.5) for i in range(256))


def _double(surf: pygame.Surface, times: int) -> None:
    """Multiply every channel by 2**times (saturating)."""
    for _ in range(times):
        try:
            surf.blit(surf, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
        except pygame.error:  # pragma: no cover - plain pygame may refuse self-blit
            surf.blit(surf.copy(), (0, 0), special_flags=pygame.BLEND_RGBA_ADD)


def _upscale(small: pygame.Surface, k: int) -> pygame.Surface:
    """Bilinear upscale where source pixel i lands exactly on output pixel i*k.

    ``pygame.transform.smoothscale`` maps edges to edges, so the output is
    ``(n-1)*k+1`` wide; source pixel *centres* become output pixels 0, k, 2k...
    Callers offset the result by half a cell to align it with the grid.
    """
    w, h = small.get_size()
    return pygame.transform.smoothscale(small, ((w - 1) * k + 1, (h - 1) * k + 1))


def _smooth_noise(rng: random.Random, size: int, cell: int, lo: int, hi: int) -> pygame.Surface:
    """Tileable smooth value noise (grey RGBA), period ``size``."""
    g = max(2, size // cell)
    cell = size // g
    vals = rng.randbytes(g * g).translate(_range_table(lo, hi))
    pad = 2
    gp = g + 2 * pad
    big = bytearray(gp * gp)
    for y in range(gp):
        sy = (y - pad) % g
        row = vals[sy * g:(sy + 1) * g]
        line = row[-pad:] + row + row[:pad]
        big[y * gp:(y + 1) * gp] = line
    small = _gray_surface(bytes(big), gp, gp)
    scaled = _upscale(small, cell)
    off = pad * cell
    return scaled.subsurface((off, off, size, size)).copy()


def _grain(rng: random.Random, w: int, h: int, lo: int, hi: int) -> pygame.Surface:
    """Per-pixel grain (grey RGBA)."""
    vals = rng.randbytes(w * h).translate(_range_table(lo, hi))
    return _gray_surface(vals, w, h)


def _tiled(tex: pygame.Surface, x0: int, y0: int, w: int, h: int) -> pygame.Surface:
    """A w*h RGBA surface sampling the periodic texture ``tex`` at world (x0, y0).

    Pixels are copied exactly (additive blit onto a zeroed surface, which is
    also much faster than alpha blending).
    """
    tw, th = tex.get_size()
    out = pygame.Surface((w, h), pygame.SRCALPHA)
    sx = -(x0 % tw)
    sy = -(y0 % th)
    y = sy
    while y < h:
        x = sx
        while x < w:
            out.blit(tex, (x, y), special_flags=pygame.BLEND_RGBA_ADD)
            x += tw
        y += th
    return out


def _extrude_up(mask: pygame.Surface, d: int) -> pygame.Surface:
    """Union of ``mask`` shifted up by 0..d px (a vertical wall), log-step dilation.

    The result is ``d`` px taller; its bottom rows line up with ``mask``.
    """
    w, h = mask.get_size()
    out = pygame.Surface((w, h + d), pygame.SRCALPHA)
    out.blit(mask, (0, d), special_flags=pygame.BLEND_RGBA_ADD)
    covered = 1
    while covered <= d:
        step = min(covered, d + 1 - covered)
        out.blit(out.copy(), (0, -step), special_flags=pygame.BLEND_RGBA_MAX)
        covered += step
    return out


def plateau_shade(k: float, tt: int, lv, i: int, w: int, h: int) -> float:
    """Minimap / preview brightness factor of plateau tile ``i`` (level > 0)
    from its flat factor ``k`` (section 45): tops brighter per level, a cliff
    rim dark where it faces south (the visible wall), light elsewhere."""
    L = lv[i]
    if tt == CLIFF:
        below = lv[i + w] if i + w < w * h else 0
        return 0.55 if below < L else 1.05 + 0.1 * L
    return k * (1.0 + 0.10 * L)


def ground_colors(m: GameMap) -> List[Color]:
    """Minimap / preview colour of every tile before any shading: the tile's own
    (``MINIMAP_COLORS``), pale clay on a dry river bed, pale ruins on a "city" map and a soft
    tint over the scenery (section 109).  The tint follows the blurred cover, so it marks a few
    broad patches rather than every single grove or wreck."""
    w, h, t = m.width, m.height, m.tiles
    pal = [MINIMAP_COLORS.get(i, (0, 0, 0)) for i in range(256)]
    if m.map_type == "city":
        pal[RUIN] = CITY_RUIN_COLOR
        pal[RUBBLE] = CITY_RUBBLE_COLOR
    out = [pal[v] for v in t]
    sc = bytes(m.scenery)
    for kind, (col, share, lo, hi) in SCENERY_COLORS.items():
        if kind not in sc:
            continue
        cover = sc.translate(bytes(255 if i == kind else 0 for i in range(256)))
        for _ in range(3):
            cover = _blur121(cover, w, h)
        for i, v in enumerate(cover):
            if v > lo and t[i] in OPEN_GROUND:
                out[i] = _mix(out[i], col, share * min(1.0, (v - lo) / (hi - lo)))
    bed = m.dry_bed
    if bed:
        for i, on in enumerate(bed):
            if on and t[i] in OPEN_GROUND:
                x = i % w
                rim = ((x and not bed[i - 1]) or (x < w - 1 and not bed[i + 1])
                       or (i >= w and not bed[i - w]) or (i < w * h - w and not bed[i + w]))
                out[i] = _mix(out[i], BED_RIM_COLOR if rim else BED_COLOR, 0.85)
    return out


def _scale_color(c, k: float) -> Color:
    return (max(0, min(255, int(c[0] * k))), max(0, min(255, int(c[1] * k))),
            max(0, min(255, int(c[2] * k))))


def _mix(a, b, t: float) -> Color:
    return (int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t),
            int(a[2] + (b[2] - a[2]) * t))


def _radial(radius: int, color: Color, alpha: int, power: float = 1.5) -> pygame.Surface:
    """Soft radial blob: ``color`` with alpha fading from centre to edge."""
    s = pygame.Surface((radius * 2 + 2, radius * 2 + 2), pygame.SRCALPHA)
    for r in range(radius, 0, -1):
        a = int(alpha * (1.0 - r / radius) ** power)
        pygame.draw.circle(s, (*color, a), (radius + 1, radius + 1), r)
    return s


def _convex_hull(pts):
    pts = sorted(set(pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _side_shade(nx: float, ny: float) -> float:
    """Lambert factor of a vertical wall with outward normal (nx, ny, 0)."""
    d = nx * LX + ny * LY
    return 0.52 + 0.48 * max(0.0, d) + 0.12 * min(0.0, d)


def draw_prism(surf: pygame.Surface, pts, z0: float, z1: float, color: Color,
               top_color: Optional[Color] = None, ox: float = 0, oy: float = 0) -> None:
    """Draw a vertical convex prism (ground polygon ``pts``) in oblique projection."""
    s = HEIGHT_SCALE
    n = len(pts)
    # counter-clockwise check (screen coords, y down)
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        ex, ey = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(ex, ey) or 1.0
        nx, ny = (ey / ln, -ex / ln) if area > 0 else (-ey / ln, ex / ln)
        if ny <= 0.02:
            continue  # wall faces away from the viewer
        k = _side_shade(nx, ny)
        quad = [(a[0] + ox, a[1] + oy - z0 * s), (b[0] + ox, b[1] + oy - z0 * s),
                (b[0] + ox, b[1] + oy - z1 * s), (a[0] + ox, a[1] + oy - z1 * s)]
        pygame.draw.polygon(surf, _scale_color(color, k), quad)
    top = top_color or _scale_color(color, 1.08)
    pygame.draw.polygon(surf, top, [(p[0] + ox, p[1] + oy - z1 * s) for p in pts])


# ---------------------------------------------------------------------------
# procedural textures
# ---------------------------------------------------------------------------

def _texture(rng: random.Random, base: Color, layers, grain=(215, 255)) -> pygame.Surface:
    """Tileable texture: ``base`` modulated by multiplicative noise octaves."""
    s = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
    s.fill((*base, 255))
    for cell, lo in layers:
        s.blit(_smooth_noise(rng, TEX, cell, lo, 255), (0, 0), special_flags=pygame.BLEND_RGB_MULT)
    if grain:
        s.blit(_grain(rng, TEX, TEX, *grain), (0, 0), special_flags=pygame.BLEND_RGB_MULT)
    return s


def _speckle(surf: pygame.Surface, rng: random.Random, count: int, colors, rmax: int = 2,
             alpha=(90, 200)) -> None:
    for _ in range(count):
        x, y = rng.randrange(TEX), rng.randrange(TEX)
        c = rng.choice(colors)
        r = rng.randint(1, rmax)
        a = rng.randint(*alpha)
        dot = pygame.Surface((r * 2 + 1, r * 2 + 1), pygame.SRCALPHA)
        pygame.draw.circle(dot, (*c, a), (r, r), r)
        for dx in (-TEX, 0, TEX):
            for dy in (-TEX, 0, TEX):
                surf.blit(dot, (x + dx - r, y + dy - r))


def _crack_lines(surf: pygame.Surface, rng: random.Random, count: int, dark: Color,
                 light: Color, length=(6, 18), width: int = 1, alpha: int = 150,
                 wrap: int = TEX) -> None:
    """Random-walk cracks with a lit lower lip (gives depth)."""
    layer = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
    w, h = surf.get_size()
    for _ in range(count):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.uniform(0, 2 * math.pi)
        pts = [(x, y)]
        for _ in range(rng.randint(*length)):
            ang += rng.uniform(-0.7, 0.7)
            step = rng.uniform(2, 5)
            x += math.cos(ang) * step
            y += math.sin(ang) * step
            pts.append((x, y))
        if len(pts) > 1:
            pygame.draw.lines(layer, (*light, alpha // 2), False, [(p[0] + 1, p[1] + 1) for p in pts], width)
            pygame.draw.lines(layer, (*dark, alpha), False, pts, width)
            if rng.random() < 0.5:  # a branch
                k = rng.randrange(len(pts))
                bx, by = pts[k]
                ang2 = ang + rng.choice((-1, 1)) * rng.uniform(0.6, 1.4)
                pts2 = [(bx, by)]
                for _ in range(rng.randint(2, 6)):
                    ang2 += rng.uniform(-0.5, 0.5)
                    bx += math.cos(ang2) * 3
                    by += math.sin(ang2) * 3
                    pts2.append((bx, by))
                pygame.draw.lines(layer, (*dark, alpha * 3 // 4), False, pts2, 1)
    if wrap:
        for dx in (-w, 0, w):
            for dy in (-h, 0, h):
                surf.blit(layer, (dx, dy))
    else:
        surf.blit(layer, (0, 0))


def _pebble(surf, x, y, rx, ry, color, alpha=255):
    """A small lit stone (highlight NW, shadow SE)."""
    pygame.draw.ellipse(surf, (0, 0, 0, alpha // 3), (x - rx + 1, y - ry + 2, rx * 2 + 1, ry * 2))
    pygame.draw.ellipse(surf, (*_scale_color(color, 0.72), alpha), (x - rx, y - ry, rx * 2, ry * 2))
    pygame.draw.ellipse(surf, (*color, alpha), (x - rx, y - ry, max(2, rx * 2 - 1), max(2, ry * 2 - 1)))
    if rx >= 2:
        pygame.draw.ellipse(surf, (*_scale_color(color, 1.25), alpha),
                            (x - rx + 1, y - ry + 1, max(1, rx - 1), max(1, ry - 1)))


# ---------------------------------------------------------------------------
# the renderer
# ---------------------------------------------------------------------------

class TerrainRenderer:
    """Renders a :class:`GameMap`: ground chunks, fog of war and minimap."""

    def __init__(self, game_map: GameMap):
        global _ALPHA_BYTE
        if _ALPHA_BYTE is None:
            _ALPHA_BYTE = _alpha_byte()
        self.map = game_map
        self.w = game_map.width
        self.h = game_map.height
        self.px_w = self.w * TILE
        self.px_h = self.h * TILE
        self.cols = (self.px_w + CHUNK - 1) // CHUNK
        self.rows = (self.px_h + CHUNK - 1) // CHUNK
        self._chunks: Dict[Tuple[int, int], pygame.Surface] = {}
        # chunks whose content changed (oil field dried up): the old surface
        # stays on screen and draw() rebuilds one of them per frame
        self._stale: List[Tuple[int, int]] = []
        self._minimaps: Dict[int, pygame.Surface] = {}
        self._fog_key = None
        self._fog_surf: Optional[pygame.Surface] = None
        # (tx0, ty0, tw, th, alpha) the fog surface was last rendered from
        self._fog_prev: Optional[Tuple[int, int, int, int, bytes]] = None
        #: plateaus: map row -> columns whose southern neighbour is higher
        self._lip_rows: Optional[Dict[int, List[int]]] = None
        self._ruin_cache: Dict[int, Tuple[pygame.Surface, Tuple[int, int]]] = {}
        self._depleted = {f.id for f in game_map.oil_fields if f.reserve <= 0}
        #: section 48: offshore oil fields (generator 4): a slick on the water
        self._offshore = [f for f in game_map.oil_fields if getattr(f, "offshore", False)]
        rng = random.Random((game_map.seed * 7919 + 17) & 0xFFFFFFFF)
        self._rng_seed = rng.randrange(1 << 30)
        self._tile_rand = rng.randbytes(self.w * self.h)
        self._noise_mosaics: Dict[int, pygame.Surface] = {}
        self._build_textures(rng)
        self._build_stamps(rng)
        self._compute_shading(rng)
        self._compute_water_depth()
        #: section 67: shallow fords (generator 6 "lakes")
        self._has_shallow = any(getattr(game_map, "shallow", b""))
        #: straight roads as drawn (section 128)
        self._streets = street_lines(game_map)[0] if hasattr(game_map, "streets") else []
        self._init_landmarks()
        self._place_decals(random.Random(self._rng_seed))
        #: section 109: dunes, dead forests and wreck fields (generator 8)
        self._scenery = bytes(game_map.scenery)
        self._has_dunes = SCENERY_DUNE in self._scenery
        self._scenery_ground = any(k in self._scenery for k in (SCENERY_FOREST, SCENERY_WRECKS))
        self._decal_reach = 64          # px a decal may reach from its anchor
        if self._has_dunes or self._scenery_ground:
            self._place_scenery_decals()
        self._index_decals()
        #: section 109: the floor of a dry river bed ("riverbed" maps): cracked clay
        self._bed: Optional[bytes] = None
        if game_map.dry_bed and any(game_map.dry_bed):
            self._bed = bytes(255 if on and t in OPEN_GROUND else 0
                              for on, t in zip(game_map.dry_bed, game_map.tiles))
            self._build_clay()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def draw(self, surf: pygame.Surface, cam_x: float, cam_y: float,
             view_rect: pygame.Rect) -> None:
        """Blit the visible ground (incl. baked mountains / ruins) into ``view_rect``."""
        old_clip = surf.get_clip()
        surf.set_clip(view_rect.clip(old_clip) if old_clip else view_rect)
        cx0 = max(0, int(cam_x) // CHUNK)
        cy0 = max(0, int(cam_y) // CHUNK)
        cx1 = min(self.cols - 1, int(cam_x + view_rect.w) // CHUNK)
        cy1 = min(self.rows - 1, int(cam_y + view_rect.h) // CHUNK)
        ox = view_rect.x - int(math.floor(cam_x))
        oy = view_rect.y - int(math.floor(cam_y))
        # outside the map: dark void
        map_rect = pygame.Rect(ox, oy, self.px_w, self.px_h)
        if not map_rect.contains(view_rect):
            surf.fill((8, 7, 6), view_rect)
        if self._stale:
            # amortised re-render of changed chunks: at most one per frame
            self._chunks.pop(self._stale.pop(0), None)
        for cy in range(cy0, cy1 + 1):
            for cx in range(cx0, cx1 + 1):
                surf.blit(self._chunk(cx, cy), (ox + cx * CHUNK, oy + cy * CHUNK))
        surf.set_clip(old_clip)

    def draw_glints(self, surf: pygame.Surface, cam_x: float, cam_y: float,
                    view_rect: pygame.Rect, t: float) -> None:
        """Sun glints that come and go on open water (section 107); ``t``: seconds."""
        frames = self._glint_frames()
        n = len(frames)
        old_clip = surf.get_clip()
        surf.set_clip(view_rect.clip(old_clip) if old_clip else view_rect)
        ox = view_rect.x - int(math.floor(cam_x))
        oy = view_rect.y - int(math.floor(cam_y))
        x0, y0 = cam_x - 24, cam_y - 8
        x1, y1 = cam_x + view_rect.w, cam_y + view_rect.h
        for cy in range(max(0, int(cam_y) // CHUNK), min(self.rows - 1, int(y1) // CHUNK) + 1):
            for cx in range(max(0, int(cam_x) // CHUNK), min(self.cols - 1, int(x1) // CHUNK) + 1):
                for x, y, ph in self._glint_spots(cx, cy):
                    k = int(((t * 0.22 + ph) % 1.0) * n * 2.5)
                    if k < n and x0 < x < x1 and y0 < y < y1:
                        surf.blit(frames[k], (ox + x + k, oy + y))
        surf.set_clip(old_clip)

    def _glint_frames(self) -> List[pygame.Surface]:
        fr = self.__dict__.get("_glint_cache")
        if fr is None:
            fr = []
            for k in range(12):
                f = math.sin(math.pi * (k + 0.5) / 12)
                s = pygame.Surface((22, 5), pygame.SRCALPHA)
                w = 4 + 15 * f
                pygame.draw.line(s, (206, 232, 220, int(105 * f)), (11 - w / 2, 2), (11 + w / 2, 2))
                pygame.draw.line(s, (236, 246, 232, int(120 * f)), (11 - w / 5, 1), (11 + w / 5, 1))
                pygame.draw.line(s, (14, 40, 44, int(70 * f)), (12 - w / 2, 3), (11 + w / 2, 3))
                fr.append(s)
            self._glint_cache = fr
        return fr

    def _glint_spots(self, cx: int, cy: int) -> List[Tuple[int, int, float]]:
        cells = self.__dict__.setdefault("_glint_cells", {})
        lst = cells.get((cx, cy))
        if lst is None:
            lst = []
            dep, rnd, w = self._water_depth, self._tile_rand, self.w
            for y in range(cy * CT, min(self.h, (cy + 1) * CT)):
                for x in range(cx * CT, min(w, (cx + 1) * CT)):
                    i = y * w + x
                    if dep[i] >= 2 and rnd[i] < 150:
                        q = rnd[i] * 37 + x * 11 + y * 5
                        lst.append((x * TILE + q % 14, y * TILE + q // 14 % 26, (q * 61 % 256) / 256.0))
            cells[cx, cy] = lst
        return lst

    def draw_ruins(self, surf, cam_x, cam_y, view_rect) -> None:
        """No-op: ruins and mountain faces are baked into the ground chunks."""
        return None

    def prerender_all(self, progress_cb: Optional[Callable[[float], None]] = None) -> None:
        """Build every chunk (and the default minimap) now.

        ``progress_cb(fraction)`` is called after each chunk with a value in 0..1.
        """
        total = self.cols * self.rows
        done = 0
        for cy in range(self.rows):
            for cx in range(self.cols):
                self._chunk(cx, cy)
                done += 1
                if progress_cb:
                    progress_cb(done / total)

    def draw_fog(self, surf: pygame.Surface, cam_x: float, cam_y: float,
                 view_rect: pygame.Rect, player) -> None:
        """Soft fog of war: unexplored black, explored-but-not-visible darkened."""
        explored = getattr(player, "explored", None)
        visible = getattr(player, "visible", None)
        if explored is None or visible is None:
            return
        w, h = self.w, self.h
        # fog window snapped to 4 tiles so scrolling rarely forces a rebuild
        tx0 = (int(cam_x) // TILE) // 4 * 4 - 4
        ty0 = (int(cam_y) // TILE) // 4 * 4 - 4
        tw = view_rect.w // TILE + 12
        th = view_rect.h // TILE + 12
        # Codes are read with a margin (1 cell left/top, 2 right/bottom) so
        # that the blurred alpha of window cells 0..tw / 0..th depends on the
        # map only, never on where the window edge is: after a scroll the
        # overlapping cells are unchanged and only the strip that scrolled in
        # has to be rendered.
        ew, eh = tw + 3, th + 3
        rows = []
        cols_idx = [min(w - 1, max(0, x)) for x in range(tx0 - 1, tx0 - 1 + ew)]
        contiguous = cols_idx[0] + ew - 1 == cols_idx[-1]
        for ty in range(ty0 - 1, ty0 - 1 + eh):
            yy = min(h - 1, max(0, ty)) * w
            if contiguous:
                ex = explored[yy + cols_idx[0]:yy + cols_idx[0] + ew]
                vi = visible[yy + cols_idx[0]:yy + cols_idx[0] + ew]
            else:
                ex = bytes(explored[yy + c] for c in cols_idx)
                vi = bytes(visible[yy + c] for c in cols_idx)
            # each byte is 0/1, so e + 2*v never carries between bytes
            code = (int.from_bytes(bytes(ex), "big") + 2 * int.from_bytes(bytes(vi), "big"))
            rows.append(code.to_bytes(ew, "big"))
        codes = b"".join(rows)
        key = (tx0, ty0, tw, th, codes)
        if key != self._fog_key:
            self._fog_key = key
            src = codes
            if getattr(self.map, "has_levels", False):
                src = self._fog_lips(codes, tx0 - 1, ty0 - 1, ew, eh)
            blurred = _blur121(src.translate(_FOG_TABLE), ew, eh)
            gw = tw + 1
            alpha = b"".join(blurred[j * ew + 1:j * ew + 1 + gw] for j in range(1, th + 2))
            self._update_fog_surface(tx0, ty0, tw, th, alpha)
        if not any(_FOG_TABLE[c] for c in set(codes)):
            return  # everything visible
        old_clip = surf.get_clip()
        surf.set_clip(view_rect.clip(old_clip) if old_clip else view_rect)
        surf.blit(self._fog_surf, (view_rect.x + tx0 * TILE + TILE // 2 - int(math.floor(cam_x)),
                                   view_rect.y + ty0 * TILE + TILE // 2 - int(math.floor(cam_y))))
        surf.set_clip(old_clip)

    def _fog_lips(self, codes: bytes, wx: int, wy: int, ew: int, eh: int) -> bytes:
        """Plateaus (section 45): the raised top of a tile is drawn up to
        MAX_LIFT px over the tile north of it, so where the southern
        neighbour is higher, a cell takes the lesser fog of the two (codes
        are explored + 2 * visible: higher = less fog)."""
        rows = self._lip_rows
        if rows is None:
            rows = self._lip_rows = {}
            lv, w = self.map.levels, self.w
            for y in range(self.h - 1):
                xs = [x for x in range(w) if lv[(y + 1) * w + x] > lv[y * w + x]]
                if xs:
                    rows[y] = xs
        out = None
        for j in range(eh - 1):
            xs = rows.get(wy + j)
            if not xs:
                continue
            base = j * ew
            for x in xs:
                c = x - wx
                if 0 <= c < ew:
                    v = codes[base + ew + c]
                    if v > codes[base + c]:
                        if out is None:
                            out = bytearray(codes)
                        out[base + c] = v
        return bytes(out) if out is not None else codes

    def _update_fog_surface(self, tx0: int, ty0: int, tw: int, th: int, alpha: bytes) -> None:
        """Bring the persistent full-resolution fog surface up to date.

        ``alpha`` is the blurred fog grid of window cells 0..tw x 0..th
        (``(tw + 1) * (th + 1)`` bytes).  Cell (i, j) lands on pixel
        (i*TILE, j*TILE) of the surface and the TILE x TILE block there is the
        bilinear blend towards cells i+1 / j+1 (at half resolution, then a
        plain 2x).

        Only blocks next to cells whose alpha changed are re-rendered, in place
        (see :func:`_fog_blocks`): while units move, visibility changes in a
        few small areas, and when the window scrolls by its 4-tile snap the old
        content is scrolled and only the strip that came in is rendered.  The
        rendering is shift-invariant, so a partial update is bit-identical to
        a full rebuild.  The surface is allocated once per window size in the
        default per-pixel-alpha format: no per-rebuild ``convert_alpha``.
        """
        gw, gh = tw + 1, th + 1
        size = (tw * TILE, th * TILE)
        fs = self._fog_surf
        prev = self._fog_prev
        boxes: List[Tuple[int, int, int, int]] = [(0, 0, gw - 1, gh - 1)]
        if (prev is not None and fs is not None and fs.get_size() == size
                and prev[2] == tw and prev[3] == th
                and abs(tx0 - prev[0]) < tw and abs(ty0 - prev[1]) < th):
            dx, dy = tx0 - prev[0], ty0 - prev[1]
            if dx or dy:
                fs.scroll(-dx * TILE, -dy * TILE)
            boxes = _changed_boxes(prev[4], alpha, gw, gh, dx, dy)
        elif fs is None or fs.get_size() != size:
            fs = self._fog_surf = pygame.Surface(size, pygame.SRCALPHA)
        self._fog_prev = (tx0, ty0, tw, th, alpha)
        k = TILE // 2
        for i0, j0, i1, j1 in boxes:
            # a cell shapes the blocks on both sides of it: blocks bi0..bi1
            # need cells bi0..bi1+1
            bi0, bj0 = max(0, i0 - 1), max(0, j0 - 1)
            bi1, bj1 = min(tw - 1, i1), min(th - 1, j1)
            if bi1 < bi0 or bj1 < bj0:
                continue
            cw, ch = bi1 - bi0 + 2, bj1 - bj0 + 2
            if cw == gw:
                band = alpha[bj0 * gw:(bj0 + ch) * gw]
            else:
                band = b"".join(alpha[j * gw + bi0:j * gw + bi0 + cw]
                                for j in range(bj0, bj0 + ch))
            buf = bytearray(cw * ch * 4)
            buf[_ALPHA_BYTE::4] = band
            # n source pixels -> (n-1)*k: smoothscale then steps exactly 1/k
            # per output pixel (shift-invariant), source i at output i*k
            half = pygame.transform.smoothscale(_native_surface(bytes(buf), cw, ch),
                                                ((cw - 1) * k, (ch - 1) * k))
            full = ((cw - 1) * TILE, (ch - 1) * TILE)
            pygame.transform.scale(half, full, fs.subsurface((bi0 * TILE, bj0 * TILE) + full))

    def minimap_base(self, size: int) -> pygame.Surface:
        """Cached ``size`` x ``size`` terrain thumbnail (do not draw onto it)."""
        mm = self._minimaps.get(size)
        if mm is None:
            mm = self._build_minimap(size)
            self._minimaps[size] = mm
        return mm

    def oil_field_changed(self, field_id: int) -> None:
        """Re-render the chunks of an oil field (e.g. when it dried up)."""
        f = self.map.field_by_id(field_id)
        if f is None:
            return
        if f.reserve <= 0:
            self._depleted.add(field_id)
        else:
            self._depleted.discard(field_id)
        keys = set()
        for (x, y) in f.tiles:
            for dx in (-2, 0, 2):
                for dy in (-2, 0, 2):
                    keys.add(((x + dx) * TILE // CHUNK, (y + dy) * TILE // CHUNK))
        for k in sorted(keys):
            if k in self._chunks and k not in self._stale:
                self._stale.append(k)
        self._minimaps.clear()

    # ------------------------------------------------------------------
    # one-time preparation
    # ------------------------------------------------------------------
    def _build_textures(self, rng: random.Random) -> None:
        tx = {}
        # desert sand: warm ochre, soft dune blotches, wind ripples, fine grit
        sand = _texture(rng, (196, 164, 116), [(128, 200), (32, 215), (8, 232)], (222, 255))
        rip = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        for _ in range(170):
            x0, y0 = rng.uniform(0, TEX), rng.uniform(0, TEX)
            ln = rng.uniform(20, 60)
            pts = [(x0 + i * 2, y0 + math.sin((x0 + i * 2) * 0.21) * 2 + i * 0.25)
                   for i in range(int(ln / 2))]
            pygame.draw.lines(rip, (120, 92, 60, 38), False, pts, 1)
            pygame.draw.lines(rip, (240, 220, 180, 34), False, [(p[0], p[1] - 1) for p in pts], 1)
        for _ in range(26):     # fields of parallel wind ripples (section 107)
            cx, cy, a = rng.uniform(0, TEX), rng.uniform(0, TEX), rng.uniform(-0.35, 0.35)
            n, ph = rng.randint(6, 13), rng.uniform(0, 6)
            for k in range(n):
                f = math.sin(math.pi * (k + 0.5) / n)
                pts = []
                for i in range(-int(16 * f) - 2, int(16 * f) + 3):
                    u, v = i * 3.0, (k - n / 2) * 5.0 + math.sin(i * 0.42 + ph + k * 0.25) * 1.7
                    pts.append((cx + u * math.cos(a) - v * math.sin(a),
                                cy + u * math.sin(a) + v * math.cos(a)))
                pygame.draw.lines(rip, (112, 82, 50, int(22 + 34 * f)), False, pts, 1)
                pygame.draw.lines(rip, (250, 228, 186, int(20 + 36 * f)), False,
                                  [(q[0], q[1] - 1) for q in pts], 1)
        for dx in (-TEX, 0, TEX):
            for dy in (-TEX, 0, TEX):
                sand.blit(rip, (dx, dy))
        self._emboss(sand, rng, ((64, 255), (24, 90)), 1)       # low dunes
        _speckle(sand, rng, 500, [(120, 95, 70), (225, 205, 170), (150, 120, 90)], 1, (60, 140))
        tx[SAND] = sand
        # dry dirt: brown with darker blotches, small cracks and stones
        dirt = _texture(rng, (146, 114, 80), [(96, 185), (24, 205), (6, 225)], (205, 255))
        self._emboss(dirt, rng, ((32, 200), (10, 90)), 1)
        _crack_lines(dirt, rng, 60, (70, 52, 38), (170, 140, 110), (3, 9), 1, 120)
        _speckle(dirt, rng, 700, [(90, 70, 52), (165, 140, 110), (70, 58, 45)], 2, (80, 180))
        tx[DIRT] = dirt
        # rock: grey-brown slabs with fractures
        rock = _texture(rng, (152, 138, 116), [(80, 175), (20, 200), (5, 225)], (200, 255))
        _crack_lines(rock, rng, 110, (62, 56, 50), (190, 180, 165), (6, 16), 1, 170)
        _speckle(rock, rng, 500, [(95, 88, 80), (175, 165, 150)], 2, (90, 200))
        tx[ROCK] = rock
        # rubble ground: concrete dust with debris
        rub = _texture(rng, (128, 122, 114), [(64, 190), (16, 205), (4, 215)], (190, 255))
        _speckle(rub, rng, 900, [(90, 86, 82), (165, 160, 150), (140, 95, 70), (70, 66, 62)], 2, (120, 230))
        tx[RUBBLE] = rub
        # asphalt: dark, grainy, patched
        road = _texture(rng, (74, 72, 70), [(64, 200), (16, 215)], (175, 255))
        for _ in range(26):
            px, py = rng.randrange(TEX), rng.randrange(TEX)
            pw, ph = rng.randint(14, 40), rng.randint(10, 30)
            patch = pygame.Surface((pw, ph), pygame.SRCALPHA)
            patch.fill((52, 51, 50, 120) if rng.random() < 0.6 else (96, 92, 86, 90))
            road.blit(patch, (px, py))
        _crack_lines(road, rng, 120, (28, 27, 26), (120, 116, 110), (5, 14), 1, 190)
        _speckle(road, rng, 600, [(110, 106, 100), (40, 40, 40)], 1, (80, 160))
        tx[ROAD] = road
        # oil-soaked soil, the crude itself, its rainbow film and dried crust
        tx[OIL] = _texture(rng, (64, 52, 42), [(48, 170), (12, 200)], (190, 255))
        crude = _texture(rng, (30, 27, 32), [(64, 160), (16, 200)], (235, 255))
        sheen = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        for _ in range(160):
            x0, y0 = rng.uniform(0, TEX), rng.uniform(0, TEX)
            pygame.draw.line(sheen, (90, 90, 110, 40), (x0, y0), (x0 + rng.uniform(6, 24), y0 + rng.uniform(-2, 2)), 1)
        crude.blit(sheen, (0, 0))
        tx["crude"] = crude
        irid = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        irid.fill((0, 0, 0, 255))
        for col in ((110, 40, 130), (30, 120, 110), (140, 115, 30), (40, 60, 140)):
            n = _smooth_noise(rng, TEX, 16, 0, 255)
            n.fill((*col, 255), special_flags=pygame.BLEND_RGBA_MULT)
            irid.blit(n, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        tx["irid"] = irid
        tx["crust"] = _texture(rng, (58, 48, 40), [(32, 150), (8, 200)], (170, 255))
        # mountain textures: lit tops and darker striated cliff faces
        top = _texture(rng, (150, 132, 110), [(64, 175), (16, 200), (4, 220)], (205, 255))
        _crack_lines(top, rng, 140, (70, 60, 50), (180, 166, 146), (4, 12), 1, 150)
        _speckle(top, rng, 500, [(100, 88, 74), (128, 112, 94)], 2, (90, 180))
        tx["mtop"] = top
        face = _texture(rng, (112, 90, 70), [(48, 175), (12, 200)], (190, 255))
        strata = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        y = 0.0
        while y < TEX:
            band = rng.randint(1, 3)
            col = rng.choice(((60, 48, 38, 90), (150, 128, 104, 60), (85, 70, 56, 70)))
            pts = [(x, y + math.sin(x * 0.05 + y) * 1.5) for x in range(0, TEX + 16, 16)]
            pygame.draw.lines(strata, col, False, pts, band)
            y += rng.uniform(3, 7)
        for _ in range(240):  # vertical fissures
            x0, y0 = rng.uniform(0, TEX), rng.uniform(0, TEX)
            pygame.draw.line(strata, (40, 32, 26, 120), (x0, y0),
                             (x0 + rng.uniform(-2, 2), y0 + rng.uniform(4, 12)), 1)
        face.blit(strata, (0, 0))
        tx["mface"] = face
        # plateau walls (section 107): warm sandstone with upright clefts
        cliff = _texture(rng, (176, 134, 92), [(48, 180), (12, 205), (4, 225)], (205, 255))
        for _ in range(420):
            x0, y0, ln = rng.uniform(0, TEX), rng.uniform(0, TEX), rng.uniform(4, 15)
            for dx, col in ((0, (74, 50, 34)), (1, (216, 176, 126))):
                pygame.draw.line(cliff, col, (x0 + dx, y0), (x0 + dx + rng.uniform(-2, 2), y0 + ln), 1)
        tx["cliff"] = cliff
        # water: murky polluted green with oily sheen streaks
        water = _texture(rng, (66, 100, 88), [(96, 195), (24, 218)], (236, 255))
        streaks = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        for _ in range(220):
            x0, y0 = rng.uniform(0, TEX), rng.uniform(0, TEX)
            ln = rng.uniform(8, 30)
            col = rng.choice(((170, 190, 170, 34), (200, 210, 190, 26), (110, 150, 120, 40)))
            pygame.draw.line(streaks, col, (x0, y0), (x0 + ln, y0 + rng.uniform(-1, 1)), 1)
        for _ in range(520):    # little wave crests, in short curved strokes (section 107)
            x0, y0, ln = rng.uniform(0, TEX), rng.uniform(0, TEX), rng.uniform(7, 20)
            pts = [(x0 + ln * k / 4, y0 - math.sin(math.pi * k / 4) * 0.7) for k in range(5)]
            pygame.draw.lines(streaks, (190, 222, 210, rng.randint(22, 60)), False, pts, 1)
            pygame.draw.lines(streaks, (16, 40, 42, 40), False, [(q[0], q[1] + 1) for q in pts], 1)
        for dx in (-TEX, 0, TEX):
            water.blit(streaks, (dx, 0))
        tx["water"] = water
        deep = _texture(rng, (32, 62, 66), [(96, 200), (24, 220)], (238, 255))
        for dx in (-TEX, 0, TEX):
            deep.blit(streaks, (dx, 0), special_flags=0)
        tx["deep"] = deep
        tx["slime"] = _texture(rng, (92, 112, 52), [(32, 160), (8, 200)], (200, 255))
        tx["wet"] = _texture(rng, (128, 108, 78), [(64, 190), (8, 220)], (215, 255))
        tx["foam"] = _texture(rng, (206, 204, 176), [(16, 120), (4, 180)], (150, 255))
        self.tex = tx
        # edge noise used to rag the borders between terrain types
        n1 = _smooth_noise(rng, TEX, 32, 0, 255)
        n2 = _smooth_noise(rng, TEX, 8, 0, 255)
        n1.blit(n2, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        n3 = _smooth_noise(rng, TEX, 16, 60, 255)
        n1.blit(n3, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        # renormalise roughly to 0..255
        _double(n1, 1)
        self._edge_noise = n1

    @staticmethod
    def _emboss(tex: pygame.Surface, rng: random.Random, octaves, times: int) -> None:
        """Light a tileable texture as if its noise were a height field (lit north-west)."""
        H = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        for cell, amp in octaves:
            # the noise is linear between its lattice points: averaging over a cell rounds
            # the kinks off, or every lattice square would show in the light
            n = pygame.Surface((TEX, TEX), 0, 24)
            n.blit(_smooth_noise(rng, TEX, cell, 0, amp // 2), (0, 0))
            d = cell // 2
            while d >= 2:
                for ax, ay in ((d, 0), (0, d)):
                    c = n.copy()
                    c.set_alpha(128)
                    for ox in ((ax, ax - TEX) if ax else (0,)):
                        for oy in ((ay, ay - TEX) if ay else (0,)):
                            n.blit(c, (ox, oy))
                d //= 2
            H.blit(n, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        nw = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        for dx in (3, 3 - TEX):
            for dy in (3, 3 - TEX):
                nw.blit(H, (dx, dy), special_flags=pygame.BLEND_RGB_MAX)
        lit = H.copy()
        lit.blit(nw, (0, 0), special_flags=pygame.BLEND_RGB_SUB)
        nw.blit(H, (0, 0), special_flags=pygame.BLEND_RGB_SUB)
        _double(lit, times)
        _double(nw, times)
        lit.fill((255, 235, 200, 255), special_flags=pygame.BLEND_RGBA_MULT)
        nw.fill((225, 225, 235, 255), special_flags=pygame.BLEND_RGBA_MULT)
        tex.blit(lit, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        tex.blit(nw, (0, 0), special_flags=pygame.BLEND_RGB_SUB)

    def _noise_at(self, amp: int, px: int, py: int, w: int, h: int) -> pygame.Surface:
        """Half-resolution edge noise (0..amp, all channels) for world (px, py).

        Returned as a subsurface view of a cached 3x3 mosaic, so no copying.
        """
        mos = self._noise_mosaics.get(amp)
        if mos is None:
            half = pygame.transform.smoothscale(self._edge_noise, (TEX // 2, TEX // 2))
            half.fill((amp, amp, amp, amp), special_flags=pygame.BLEND_RGBA_MULT)
            mos = pygame.Surface((TEX * 3 // 2, TEX * 3 // 2), pygame.SRCALPHA)
            for i in range(3):
                for j in range(3):
                    mos.blit(half, (i * TEX // 2, j * TEX // 2), special_flags=pygame.BLEND_RGBA_ADD)
            self._noise_mosaics[amp] = mos
        p = TEX // 2
        return mos.subsurface(((px // 2) % p, (py // 2) % p, min(w, 2 * p), min(h, 2 * p)))

    def _build_stamps(self, rng: random.Random) -> None:
        """Per-tile detail stamps (32x32 alpha) and decal sprites."""
        st: Dict[str, List[pygame.Surface]] = {}

        def new():
            return pygame.Surface((TILE, TILE), pygame.SRCALPHA)

        def pebbles(cols, n, rmax):
            out = []
            for _ in range(8):
                s = new()
                for _ in range(rng.randint(*n)):
                    rx = rng.randint(1, rmax)
                    _pebble(s, rng.randint(3, TILE - 4), rng.randint(3, TILE - 4), rx,
                            max(1, int(rx * rng.uniform(0.6, 1.0))), rng.choice(cols))
                out.append(s)
            return out
        st["sand"] = pebbles([(170, 140, 100), (150, 120, 90), (205, 180, 140)], (1, 3), 2)
        st["dirt"] = pebbles([(110, 88, 66), (150, 130, 105), (95, 85, 75)], (2, 5), 3)
        st["rock"] = pebbles([(122, 113, 100), (106, 98, 88), (136, 127, 112)], (2, 5), 4)
        cracks = []
        for _ in range(6):
            s = new()
            _crack_lines(s, rng, rng.randint(1, 2), (60, 48, 36), (180, 150, 120), (4, 9), 1, 140, wrap=0)
            cracks.append(s)
        st["dirt"] += cracks
        # concrete debris chunks (little 3D blocks) + rebar
        rub = []
        for _ in range(10):
            s = new()
            for _ in range(rng.randint(3, 7)):
                x, y = rng.uniform(4, TILE - 4), rng.uniform(6, TILE - 3)
                r = rng.uniform(1.5, 4.5)
                a0 = rng.uniform(0, math.pi)
                pts = [(x + math.cos(a0 + k * 1.57) * r * rng.uniform(0.7, 1.1),
                        y + math.sin(a0 + k * 1.57) * r * rng.uniform(0.5, 0.8)) for k in range(4)]
                col = rng.choice(((150, 145, 138), (125, 120, 112), (128, 100, 84), (95, 92, 88)))
                draw_prism(s, pts, 0, rng.uniform(1.5, 4.0), col)
            if rng.random() < 0.5:
                x, y = rng.uniform(4, TILE - 4), rng.uniform(4, TILE - 4)
                pygame.draw.line(s, (92, 52, 34, 230), (x, y),
                                 (x + rng.uniform(-9, 9), y + rng.uniform(-6, 6)), 1)
            rub.append(s)
        st["rubble"] = rub
        # road damage: cracks and potholes
        rd = []
        for i in range(10):
            s = new()
            if i < 4:
                cx, cy = rng.uniform(9, TILE - 9), rng.uniform(9, TILE - 9)
                r = rng.uniform(4, 7)
                pygame.draw.ellipse(s, (30, 29, 28, 230), (cx - r, cy - r * 0.8, r * 2, r * 1.6))
                pygame.draw.ellipse(s, (88, 84, 78, 200), (cx - r + 2, cy - r * 0.8 + r * 0.6, r * 2 - 3, r * 0.9))
                for _ in range(5):
                    _pebble(s, int(cx + rng.uniform(-r - 3, r + 3)), int(cy + rng.uniform(-r, r)),
                            1, 1, (110, 106, 100))
            _crack_lines(s, rng, rng.randint(1, 3), (24, 23, 22), (115, 110, 104), (4, 10), 1, 210, wrap=0)
            rd.append(s)
        st["road"] = rd
        self.stamps = st
        mh = pygame.Surface((12, 2), pygame.SRCALPHA)
        mh.fill((214, 196, 140, 120))
        mv = pygame.Surface((2, 12), pygame.SRCALPHA)
        mv.fill((214, 196, 140, 120))
        self._marks = (mh, mv)

        # glossy highlights + iridescent swirls stamped onto crude oil pools
        gloss = []
        for _ in range(8):
            g = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
            for _ in range(rng.randint(1, 2)):
                cx, cy = rng.uniform(8, 24), rng.uniform(8, 24)
                rx, ry = rng.uniform(3, 7), rng.uniform(1.5, 3)
                pygame.draw.ellipse(g, (120, 120, 140, 70), (cx - rx - 2, cy - ry - 1, rx * 2 + 4, ry * 2 + 2))
                pygame.draw.ellipse(g, (210, 210, 225, 150), (cx - rx, cy - ry, rx * 2, ry * 2))
            for _ in range(rng.randint(0, 2)):
                cx, cy = rng.uniform(6, 26), rng.uniform(6, 26)
                rr = rng.uniform(4, 9)
                a0 = rng.uniform(0, 6.28)
                for k, col in enumerate(((150, 70, 170, 110), (50, 160, 150, 110), (190, 160, 50, 90))):
                    pygame.draw.arc(g, col, (cx - rr + k, cy - rr * 0.6 + k, (rr - k) * 2, (rr - k) * 1.2),
                                    a0, a0 + rng.uniform(1.5, 3.5), 1)
            gloss.append(g)
        self.gloss = gloss
        cracks = []
        for _ in range(6):
            c = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
            _crack_lines(c, rng, 3, (20, 16, 14), (120, 100, 80), (3, 8), 1, 200, wrap=0)
            cracks.append(c)
        self.crust_cracks = cracks

        self.decal_sprites: Dict[str, List[Tuple[pygame.Surface, Tuple[int, int]]]] = {
            "wreck": [self._make_wreck(rng) for _ in range(8)],
            "barrels": [self._make_barrels(rng) for _ in range(5)],
            "scorch": [(_radial(r, (12, 10, 8), 150, 1.2), (-r - 1, -r - 1)) for r in (14, 20, 28)],
        }
        # craters, plants, stones, road furniture (section 107)
        self.decal_sprites.update(groundcover.make_sprites(rng))

    # -- decal sprites (surface, anchor offset relative to the ground point) --
    def _make_wreck(self, rng):
        """Burnt-out car seen from above, with a little 3D body."""
        size = 56
        s = pygame.Surface((size, size), pygame.SRCALPHA)
        c = size / 2
        ang = rng.choice((0.0, math.pi / 2, math.pi, -math.pi / 2)) + rng.uniform(-0.35, 0.35)
        ca, sa = math.cos(ang), math.sin(ang)

        def rect(lx0, ly0, lx1, ly1):
            pts = [(lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1)]
            return [(c + x * ca - y * sa, c + 8 + x * sa + y * ca) for x, y in pts]
        L, W = rng.uniform(10, 13), rng.uniform(5, 6.5)
        burnt = rng.random() < 0.6
        body = rng.choice(((92, 52, 34), (70, 62, 54), (110, 84, 52), (60, 70, 72)))
        if burnt:
            body = _mix(body, (34, 30, 28), 0.55)
        s.blit(_radial(18, (16, 13, 11), 110, 1.1), (c - 19, c - 11))
        # shadow
        sh = [(x + 4, y + 4) for x, y in rect(-L, -W, L, W)]
        pygame.draw.polygon(s, (0, 0, 0, 80), sh)
        for wx in (-L * 0.6, L * 0.6):  # wheels / rims
            for wy in (-W, W):
                if rng.random() < 0.8:
                    draw_prism(s, rect(wx - 2.5, wy - 1.2, wx + 2.5, wy + 1.2), 0, 3.0, (28, 26, 25))
        draw_prism(s, rect(-L, -W, L, W), 1.5, 7.0, body)
        draw_prism(s, rect(-L * 0.35, -W * 0.85, L * 0.45, W * 0.85), 7.0, 11.0,
                   _scale_color(body, 0.85), top_color=_scale_color(body, 0.95))
        # empty window frames
        roof = [(x, y - 11 * HEIGHT_SCALE) for x, y in rect(-L * 0.3, -W * 0.7, L * 0.4, W * 0.7)]
        pygame.draw.polygon(s, (20, 18, 17), roof, 1)
        if rng.random() < 0.6:
            pygame.draw.polygon(s, (24, 21, 20), roof)
        # rust / soot blotches
        for _ in range(4):
            x, y = c + rng.uniform(-8, 8), c + 8 - 8 + rng.uniform(-5, 5)
            pygame.draw.circle(s, (*rng.choice(((120, 60, 30), (20, 18, 16))), 120), (x, y), rng.randint(1, 3))
        return s, (-int(c), -int(c) - 8)

    def _make_barrels(self, rng):
        s = pygame.Surface((40, 40), pygame.SRCALPHA)
        cols = ((150, 70, 34), (156, 140, 40), (70, 92, 60), (110, 50, 30))
        n = rng.randint(1, 4)
        spots = sorted([(rng.uniform(10, 30), rng.uniform(14, 32)) for _ in range(n)], key=lambda p: p[1])
        for (x, y) in spots:
            pygame.draw.ellipse(s, (0, 0, 0, 70), (x - 3, y - 2, 11, 6))
        for (x, y) in spots:
            col = rng.choice(cols)
            r = 3.6
            oct_ = [(x + math.cos(k * math.pi / 4) * r, y + math.sin(k * math.pi / 4) * r * 0.9) for k in range(8)]
            if rng.random() < 0.25:   # tipped over: a long low box
                draw_prism(s, [(x - 6, y - 2.5), (x + 6, y - 2.5), (x + 6, y + 2.5), (x - 6, y + 2.5)], 0, 4, col)
                pygame.draw.ellipse(s, _scale_color(col, 0.6), (x + 4, y - 4, 4, 5))
            else:
                draw_prism(s, oct_, 0, 11, col)
                top = [(px, py - 11 * HEIGHT_SCALE) for px, py in oct_]
                pygame.draw.polygon(s, _scale_color(col, 1.25), top)
                pygame.draw.polygon(s, _scale_color(col, 0.7), top, 1)
                pygame.draw.line(s, _scale_color(col, 0.6), (x - r, y - 4), (x + r, y - 4), 1)
        return s, (-20, -26)

    def _make_log(self, rng):
        """A stump or a fallen trunk (dead forests)."""
        s = pygame.Surface((48, 32), pygame.SRCALPHA)
        cx, cy = 24, 18
        col = rng.choice(((92, 76, 58), (104, 90, 74), (76, 64, 54)))
        if rng.random() < 0.4:                  # a stump
            pygame.draw.ellipse(s, (0, 0, 0, 70), (cx - 3, cy - 2, 13, 8))
            pygame.draw.rect(s, _scale_color(col, 0.75), (cx - 3, cy - 5, 7, 7))
            pygame.draw.ellipse(s, _scale_color(col, 1.45), (cx - 3, cy - 7, 7, 5))
            pygame.draw.ellipse(s, _scale_color(col, 0.9), (cx - 2, cy - 6, 4, 2))
            return s, (-cx, -cy)
        a, ln = rng.uniform(-0.6, 0.6), rng.uniform(9, 15)
        dx, dy = math.cos(a) * ln, math.sin(a) * ln * 0.7
        p, q = (cx - dx, cy - dy), (cx + dx, cy + dy)
        pygame.draw.line(s, (0, 0, 0, 75), (p[0] + 2, p[1] + 3), (q[0] + 3, q[1] + 3), 4)
        pygame.draw.line(s, _scale_color(col, 0.8), p, q, 4)
        pygame.draw.line(s, _scale_color(col, 1.4), (p[0], p[1] - 1), (q[0], q[1] - 1), 1)
        for f in (0.3, 0.7):                    # broken branches
            x, y = p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f
            pygame.draw.line(s, col, (x, y), (x + rng.uniform(-5, 5), y - rng.uniform(3, 7)), 1)
        return s, (-cx, -cy)

    def _make_hulk(self, rng):
        """Burnt-out tank: a wide hull on its tracks, the turret askew or blown off."""
        s = pygame.Surface((72, 72), pygame.SRCALPHA)
        c = 36
        ang = rng.uniform(0, 2 * math.pi)
        body = _mix(rng.choice(((94, 62, 42), (86, 80, 58), (74, 66, 58))), (32, 29, 27), 0.45)

        def rect(lx0, ly0, lx1, ly1, a, ox=0.0, oy=0.0):
            ca, sa = math.cos(a), math.sin(a)
            return [(c + ox + x * ca - y * sa, c + 6 + oy + x * sa + y * ca)
                    for x, y in ((lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1))]
        s.blit(_radial(26, (14, 12, 10), 150, 1.1), (c - 27, c - 20))
        L, W = rng.uniform(14, 16), rng.uniform(8.5, 9.5)
        pygame.draw.polygon(s, (0, 0, 0, 85), [(x + 5, y + 5) for x, y in rect(-L, -W, L, W, ang)])
        for side in (-1, 1):                    # tracks (one may be thrown off)
            y0, y1 = sorted((side * W, side * (W - 4)))
            draw_prism(s, rect(-L, y0, L, y1, ang), 0, 6.0, (38, 35, 33))
        draw_prism(s, rect(-L * 0.92, -W + 3.5, L * 0.92, W - 3.5, ang), 2, 9.0, body)
        blown = rng.random() < 0.4
        ta = ang + rng.uniform(-1.2, 1.2)
        ox, oy, z = (rng.uniform(-9, 9), 13.0, 0.0) if blown else (0.0, 0.0, 9.0)
        if blown:
            hole = [(x, y - 9 * HEIGHT_SCALE) for x, y in rect(-4, -4, 4, 4, ang)]
            pygame.draw.polygon(s, (12, 11, 10), hole)
        draw_prism(s, rect(-6, -5, 6, 5, ta, ox, oy), z, z + 6.0, _scale_color(body, 0.95))
        gx, gy = c + ox + math.cos(ta) * 6, c + 6 + oy + math.sin(ta) * 6 - (z + 3) * HEIGHT_SCALE
        pygame.draw.line(s, _scale_color(body, 0.6), (gx, gy),
                         (gx + math.cos(ta) * 13, gy + math.sin(ta) * 13 + 2), 2)
        for _ in range(5):                      # rust and soot
            pygame.draw.circle(s, (*rng.choice(((122, 62, 32), (18, 16, 15))), 110),
                               (c + rng.uniform(-10, 10), c + rng.uniform(-6, 6)), rng.randint(1, 3))
        return s, (-c, -c - 6)

    def _make_debris(self, rng):
        """Loose scrap: bent plates, a wheel, shards."""
        s = pygame.Surface((44, 36), pygame.SRCALPHA)
        for _ in range(rng.randint(4, 8)):
            x, y, r = rng.uniform(6, 38), rng.uniform(7, 30), rng.uniform(1.2, 3.6)
            a = rng.uniform(0, math.pi)
            pts = [(x + math.cos(a + k * 1.57) * r * rng.uniform(0.7, 1.4),
                    y + math.sin(a + k * 1.57) * r * rng.uniform(0.5, 0.9)) for k in range(4)]
            pygame.draw.polygon(s, (0, 0, 0, 70), [(p[0] + 1.5, p[1] + 2) for p in pts])
            draw_prism(s, pts, 0, rng.uniform(1, 2.5),
                       rng.choice(((96, 56, 34), (70, 66, 62), (52, 47, 43), (118, 80, 48))))
        if rng.random() < 0.6:                  # a wheel
            x, y = rng.uniform(10, 34), rng.uniform(10, 27)
            pygame.draw.ellipse(s, (22, 20, 19), (x - 4, y - 3, 8, 6))
            pygame.draw.ellipse(s, (92, 84, 76), (x - 2, y - 1, 3, 2))
        return s, (-22, -18)

    # -- shading ---------------------------------------------------------
    def _compute_shading(self, rng: random.Random) -> None:
        """Per-tile multiply / add values for hill shading + macro variation."""
        w, h = self.w, self.h
        t = self.map.tiles
        hs = []
        for i, v in enumerate(self.map.heights):
            tt = t[i]
            if tt == MOUNTAIN:
                v = min(v, 14.0)
            elif tt == WATER or tt == BRIDGE:   # a deck is a sprite (view.py)
                v = 0.0
            hs.append(v)
        # macro variation: smooth random grid every 4 tiles
        g = 4
        gw = w // g + 2
        lat = [rng.uniform(0.9, 1.06) for _ in range(gw * gw)]
        # slow colour drift of the ground (section 107): iron-red to pale
        g2 = 9
        gw2 = max(w, h) // g2 + 2
        rnd2 = random.Random(self._rng_seed ^ 0x33)
        hue = [rnd2.uniform(-1.0, 1.0) for _ in range(gw2 * gw2)]
        tint = [bytearray(w * h) for _ in range(3)]
        mult = bytearray(w * h)
        add = bytearray(w * h)
        E = 2.0  # slope exaggeration
        for y in range(h):
            fy = y / g
            iy = int(fy)
            ty = fy - iy
            for x in range(w):
                fx = x / g
                ix = int(fx)
                tx = fx - ix
                a = lat[iy * gw + ix] + (lat[iy * gw + ix + 1] - lat[iy * gw + ix]) * tx
                b = lat[(iy + 1) * gw + ix] + (lat[(iy + 1) * gw + ix + 1] - lat[(iy + 1) * gw + ix]) * tx
                macro = a + (b - a) * ty
                xl, xr = max(0, x - 1), min(w - 1, x + 1)
                yu, yd = max(0, y - 1), min(h - 1, y + 1)
                gx = (hs[y * w + xr] - hs[y * w + xl]) / ((xr - xl) * TILE) * E
                gy = (hs[yd * w + x] - hs[yu * w + x]) / ((yd - yu) * TILE) * E
                nl = math.sqrt(gx * gx + gy * gy + 1.0)
                d = (-gx * LX - gy * LY + LZ) / nl / LZ   # 1.0 on flat ground
                lit = d * macro
                v = mult[y * w + x] = max(90, min(255, int(255 * min(1.0, lit))))
                iy2, ix2 = y // g2, x // g2
                ty2, tx2 = y / g2 - iy2, x / g2 - ix2
                j = iy2 * gw2 + ix2
                a = hue[j] + (hue[j + 1] - hue[j]) * tx2
                b = hue[j + gw2] + (hue[j + gw2 + 1] - hue[j + gw2]) * tx2
                c = a + (b - a) * ty2
                tint[0][y * w + x] = int(v * (1.0 if c > 0 else 1.0 + 0.05 * c))
                tint[1][y * w + x] = int(v * (1.0 - 0.13 * c if c > 0 else 1.0))
                tint[2][y * w + x] = int(v * (1.0 - 0.25 * c if c > 0 else 1.0))
                add[y * w + x] = max(0, min(70, int((lit - 1.0) * 160)))
        self._shade_mult = bytes(mult)
        self._shade_rgb = tuple(bytes(c) for c in tint)
        self._shade_add = bytes(add)
        # slope lighting of the mountain massifs themselves (full heights)
        H = self.map.heights
        mlit = bytearray(w * h)
        mdark = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                i = y * w + x
                if t[i] != MOUNTAIN:
                    continue
                xl, xr = max(0, x - 1), min(w - 1, x + 1)
                yu, yd = max(0, y - 1), min(h - 1, y + 1)
                gx = (H[y * w + xr] - H[y * w + xl]) / ((xr - xl) * TILE) * 1.6
                gy = (H[yd * w + x] - H[yu * w + x]) / ((yd - yu) * TILE) * 1.6
                nl = math.sqrt(gx * gx + gy * gy + 1.0)
                d = (-gx * LX - gy * LY + LZ) / nl / LZ
                mlit[i] = max(0, min(60, int((d - 1.0) * 150)))
                mdark[i] = max(0, min(80, int((1.0 - d) * 180)))
        self._mtn_lit = bytes(mlit)
        self._mtn_dark = bytes(mdark)

    def _compute_water_depth(self) -> None:
        w, h = self.w, self.h
        t = self.map.tiles
        depth = [0] * (w * h)
        frontier = []
        for i in range(w * h):
            if t[i] in _WET:
                x, y = i % w, i // w
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < w and 0 <= yy < h and t[yy * w + xx] not in _WET:
                        depth[i] = 1
                        frontier.append(i)
                        break
        while frontier:
            nxt = []
            for i in frontier:
                x, y = i % w, i // w
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < w and 0 <= yy < h:
                        j = yy * w + xx
                        if t[j] in _WET and depth[j] == 0:
                            depth[j] = depth[i] + 1
                            nxt.append(j)
            frontier = nxt
        self._water_depth = depth

    # -- decal placement ---------------------------------------------------
    def _place_decals(self, rng: random.Random) -> None:
        m = self.map
        w, h = self.w, self.h
        starts = [(sx + 1.5, sy + 1.5) for sx, sy in m.start_positions]

        def near_start(x, y, r=7.5):
            return any((x - sx) ** 2 + (y - sy) ** 2 < r * r for sx, sy in starts)

        def near(x, y, kinds, r=1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if m.tile(x + dx, y + dy) in kinds:
                        return True
            return False

        # (section 128) nothing on the last stretch of a road before a bridge
        roads = set()
        for x0, y0, x1, y1, *_f, on_tiles in self._streets:
            if not on_tiles:
                for k in range(int(4 * math.hypot(x1 - x0, y1 - y0)) + 1):
                    f = min(1.0, k / (4 * math.hypot(x1 - x0, y1 - y0) or 1.0))
                    cx, cy = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
                    roads.update((int(cx + i), int(cy + j)) for i in (-0.7, 0, 0.7) for j in (-0.7, 0, 0.7))
        # plateaus (section 45): no decal on a rim / ramp or next to a level
        # change, where it would be split by the raised edge
        edge = self._level_edges() if getattr(m, "has_levels", False) else None
        # old-world landmarks (section 46): no decal on a compound (and its
        # ring) or a railway; plants die in a radiation zone
        lm_keep, rail = self._lm_keep, self._rail
        hot = [(lm.centre(), lm.radius) for lm in self._lms if lm.radius > 0]
        decals = []  # (kind, variant, world_x, world_y)
        own = getattr(m, "custom", None) is not None    # (see groundcover.place)
        for y in range(h):
            for x in range(w):
                tt = m.tiles[y * w + x]
                if own:
                    rng.seed(self._rng_seed << 20 | y * w + x)
                if tt in (WATER, BRIDGE, MOUNTAIN, RUIN, OIL) or near_start(x, y) or (
                        self._has_shallow and m.shallow[y * w + x]):
                    continue
                if edge is not None and (tt in (CLIFF, RAMP) or edge[y * w + x]):
                    continue
                if (x, y) in roads:
                    continue
                if (lm_keep is not None and lm_keep[y * w + x]) or (rail is not None
                                                                   and rail[y * w + x]):
                    continue
                if near(x, y, (OIL,), 1):
                    if rng.random() < 0.05:
                        decals.append(("barrels", rng.randrange(5), x * TILE + rng.uniform(4, 28),
                                       y * TILE + rng.uniform(6, 28)))
                    continue
                r = rng.random()
                px, py = x * TILE + rng.uniform(6, 26), y * TILE + rng.uniform(6, 26)
                city = near(x, y, (RUIN,), 3)
                if tt == ROAD:
                    if r < 0.035:
                        decals.append(("wreck", rng.randrange(8), x * TILE + 16, y * TILE + 16))
                    elif r < 0.06:
                        decals.append(("crater", rng.randrange(3), px, py))
                    elif r < 0.075:
                        decals.append(("scorch", rng.randrange(3), px, py))
                    continue
                if city:
                    if r < 0.04:
                        decals.append(("crater", rng.randrange(5), px, py))
                    elif r < 0.07:
                        decals.append(("barrels", rng.randrange(5), px, py))
                    elif r < 0.09:
                        decals.append(("wreck", rng.randrange(8), px, py))
                    elif r < 0.11:
                        decals.append(("scorch", rng.randrange(3), px, py))
                    continue
                wet = near(x, y, _WET, 2)
                if tt in (SAND, DIRT) and wet and r < 0.12:
                    decals.append(("tree" if rng.random() < 0.6 else "bush",
                                   rng.randrange(6), px, py))
                elif r < 0.006:
                    decals.append(("crater", rng.randrange(5), px, py))
                elif r < 0.012 and tt in (SAND, DIRT):
                    decals.append(("tree", rng.randrange(6), px, py))
                elif r < 0.03 and tt in (SAND, DIRT, ROCK):
                    decals.append(("bush", rng.randrange(6), px, py))
                elif r < 0.034 and tt == SAND:
                    decals.append(("bones", rng.randrange(4), px, py))
                elif r < 0.036:
                    decals.append(("wreck", rng.randrange(8), px, py))
        if hot:
            for k, (kind, var, x, y) in enumerate(decals):
                if kind in ("tree", "bush") and any(
                        (x / TILE - c[0]) ** 2 + (y / TILE - c[1]) ** 2 < r * r for c, r in hot):
                    decals[k] = ("bones", var % 4, x, y)
        shallow = m.shallow if self._has_shallow else None

        def blocked(x, y, i):
            return near_start(x, y, 5.5) or (edge is not None and (
                m.tiles[i] in (CLIFF, RAMP) or edge[i])) or (
                lm_keep is not None and lm_keep[i]) or (rail is not None and rail[i]) or (
                shallow is not None and shallow[i])
        cover = groundcover.place(m, random.Random(self._rng_seed ^ 0x5A17), blocked,
                                  {k: len(v) for k, v in self.decal_sprites.items()})
        if hot:
            cover = [d for d in cover if d[0] not in groundcover.PLANTS or not any(
                (d[2] / TILE - c[0]) ** 2 + (d[3] / TILE - c[1]) ** 2 < r * r for c, r in hot)]
        decals += cover
        decals.sort(key=lambda d: d[3])
        self._decals = decals

    def _index_decals(self) -> None:
        """``_decal_cells``: the decals by the chunks they can reach."""
        cells: Dict[Tuple[int, int], List[tuple]] = {}
        k = self._decal_reach
        for d in self._decals:
            for cy in range(int(d[3] - k) // CHUNK, int(d[3] + k) // CHUNK + 1):
                for cx in range(int(d[2] - k) // CHUNK, int(d[2] + k) // CHUNK + 1):
                    cells.setdefault((cx, cy), []).append(d)
        self._decal_cells = cells

    def _level_edges(self) -> bytearray:
        """1 for every tile with an 8-neighbour of another plateau level."""
        m = self.map
        w, h = self.w, self.h
        lv = m.levels
        out = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                v = lv[y * w + x]
                for dy in (-1, 0, 1):
                    yy = y + dy
                    if not 0 <= yy < h:
                        continue
                    row = lv[yy * w + max(0, x - 1):yy * w + min(w, x + 2)]
                    if row.count(v) != len(row):
                        out[y * w + x] = 1
                        break
        return out

    # ------------------------------------------------------------------
    # chunk composition
    # ------------------------------------------------------------------
    def _chunk(self, cx: int, cy: int) -> pygame.Surface:
        s = self._chunks.get((cx, cy))
        if s is None:
            s = self._build_chunk(cx, cy)
            if pygame.display.get_init() and pygame.display.get_surface() is not None:
                try:
                    s = s.convert()
                except pygame.error:  # pragma: no cover
                    pass
            self._chunks[(cx, cy)] = s
        return s

    def _tile_c(self, x: int, y: int) -> int:
        """Tile type with coordinates clamped to the map (edge replication)."""
        x = 0 if x < 0 else (self.w - 1 if x >= self.w else x)
        y = 0 if y < 0 else (self.h - 1 if y >= self.h else y)
        return self.map.tiles[y * self.w + x]

    def _window_vals(self, wx: int, wy: int, ww: int, wh: int, fn) -> Tuple[bytes, bool]:
        """Tile-resolution values ``fn(x, y, index) -> 0..255`` for a window."""
        w, h = self.w, self.h
        out = bytearray(ww * wh)
        any_on = False
        k = 0
        for y in range(wy, wy + wh):
            yc = 0 if y < 0 else (h - 1 if y >= h else y)
            for x in range(wx, wx + ww):
                xc = 0 if x < 0 else (w - 1 if x >= w else x)
                v = fn(xc, yc, yc * w + xc)
                if v:
                    out[k] = v
                    any_on = True
                k += 1
        return bytes(out), any_on

    def _window_blur(self, wx: int, wy: int, ww: int, wh: int, kinds) -> Tuple[bytes, bool]:
        """Like :meth:`_window_vals` for membership in ``kinds``, but with a 3x3
        weighted blur (4 centre / 2 edge / 1 corner) so tile staircases turn
        into organic, rounded shapes.  Isolated single tiles fade out."""
        tiles = self._ground_tiles()
        bw, bh = ww + 2, wh + 2
        b, on = self._window_vals(wx - 1, wy - 1, bw, bh,
                                  lambda x, y, i: 1 if tiles[i] in kinds else 0)
        if not on:
            return b"", False
        out = bytearray(ww * wh)
        k = 0
        for j in range(1, wh + 1):
            r0 = b[(j - 1) * bw:j * bw]
            r1 = b[j * bw:(j + 1) * bw]
            r2 = b[(j + 1) * bw:(j + 2) * bw]
            for i in range(1, ww + 1):
                v = (4 * r1[i] + 2 * (r1[i - 1] + r1[i + 1] + r0[i] + r2[i])
                     + r0[i - 1] + r0[i + 1] + r2[i - 1] + r2[i + 1])
                out[k] = 255 if v >= 16 else v * 16
                k += 1
        return bytes(out), True

    def _mask(self, vals: bytes, wx: int, wy: int, ww: int, wh: int, thr: int, amp: int,
              sharp: int, streets=()) -> Tuple[Optional[pygame.Surface], int, int]:
        """Soft, noise-ragged alpha mask from tile values, cropped to content.

        The mask is built at *half* resolution (``HALF`` px per tile, cheap);
        use :meth:`_full` to get the full resolution version.  Returns
        ``(mask, px, py)`` where (px, py) is the world pixel of the mask's
        top-left pixel (a tile centre), or ``(None, 0, 0)`` when empty.
        All four channels hold the mask value until :meth:`_full` / :func:`_whiten`.
        ``streets``: straight roads drawn into it (section 128).
        """
        xs0, ys0, xs1, ys1 = ww, wh, -1, -1
        for j in range(wh):
            row = vals[j * ww:(j + 1) * ww]
            if row.count(0) == ww:
                continue
            ys0 = min(ys0, j)
            ys1 = j
            first = next(i for i, v in enumerate(row) if v)
            last = ww - 1 - next(i for i, v in enumerate(reversed(row)) if v)
            xs0 = min(xs0, first)
            xs1 = max(xs1, last)
        if streets:
            xs0, ys0, xs1, ys1 = 0, 0, ww - 1, wh - 1
        if xs1 < 0:
            return None, 0, 0
        xs0, ys0 = max(0, xs0 - 1), max(0, ys0 - 1)
        xs1, ys1 = min(ww - 1, xs1 + 1), min(wh - 1, ys1 + 1)
        cw, chh = xs1 - xs0 + 1, ys1 - ys0 + 1
        if cw < 2 or chh < 2:
            return None, 0, 0
        sub = b"".join(vals[j * ww + xs0:j * ww + xs1 + 1] for j in range(ys0, ys1 + 1))
        m = _upscale(_gray_surface(sub, cw, chh), HALF)
        px, py = (wx + xs0) * TILE + HALF, (wy + ys0) * TILE + HALF
        if streets:
            self._paint_streets(m, px, py, streets)
        if amp:
            m.blit(self._noise_at(amp, px, py, *m.get_size()), (0, 0),
                   special_flags=pygame.BLEND_RGBA_ADD)
        c = min(255, thr + amp // 2)
        m.fill((c, c, c, c), special_flags=pygame.BLEND_RGBA_SUB)
        _double(m, sharp)
        return m, px, py

    @staticmethod
    def _paint_streets(m: pygame.Surface, px: int, py: int, streets) -> None:
        """Straight roads (:func:`mapgen.street_lines`) as soft-edged strips in a half-res mask at
        world px (px, py): the edge falls off over one tile, like that of road tiles; a road that
        leads nowhere breaks up into the ground."""
        for x0, y0, x1, y1, wide, fade0, fade1, _on in streets:
            a = (x0 * HALF - px / 2.0, y0 * HALF - py / 2.0)
            b = (x1 * HALF - px / 2.0, y1 * HALF - py / 2.0)
            ln = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
            nx, ny = (a[1] - b[1]) / ln, (b[0] - a[0]) / ln
            pad = int((wide + 2) * HALF)
            box = pygame.Rect(int(min(a[0], b[0])), int(min(a[1], b[1])), int(abs(a[0] - b[0])) + 1,
                              int(abs(a[1] - b[1])) + 1).inflate(pad, pad).clip(m.get_rect())
            if not box.w or not box.h:
                continue
            lay = pygame.Surface(box.size, pygame.SRCALPHA)
            a, b = (a[0] - box.x, a[1] - box.y), (b[0] - box.x, b[1] - box.y)
            for i in range(1, HALF + 1):        # (from the faint rim to the solid middle)
                r, v = wide * HALF / 2.0 + HALF / 2.0 - i, 255 * i // HALF
                if r <= 0:
                    break
                c = (v, v, v, v)
                pygame.draw.polygon(lay, c, [(a[0] + nx * r, a[1] + ny * r), (b[0] + nx * r, b[1] + ny * r),
                                             (b[0] - nx * r, b[1] - ny * r), (a[0] - nx * r, a[1] - ny * r)])
                pygame.draw.circle(lay, c, a, r)
                pygame.draw.circle(lay, c, b, r)
            for on, (ex, ey), s in ((fade0, a, 1), (fade1, b, -1)):
                if not on:
                    continue
                ux, uy = s * ny, -s * nx            # (from the end into the road)
                deep, side = min(ln * 0.6, HALF * (1.6 + wide / 3.0)), (wide + 2) * HALF
                fade = pygame.Surface(box.size, pygame.SRCALPHA)
                fade.fill((255, 255, 255, 255))
                step = 2.0
                k = deep
                while k > -side:
                    v = max(0, int(255 * k / deep))
                    x, y = ex + ux * k, ey + uy * k
                    w = ux * side, uy * side
                    pygame.draw.polygon(fade, (v, v, v, v), [
                        (x + nx * side, y + ny * side), (x - nx * side, y - ny * side),
                        (x - nx * side - w[0], y - ny * side - w[1]), (x + nx * side - w[0], y + ny * side - w[1])])
                    k -= step
                rng = random.Random(f"street-end:{x0}:{y0}:{x1}:{y1}:{s}")
                for _ in range(int(10 * wide) + 6):     # holes and last plates of asphalt
                    k, o = deep * rng.random() ** 0.8, rng.uniform(-0.6, 0.6) * wide * HALF
                    x, y, r = ex + ux * k + nx * o, ey + uy * k + ny * o, rng.uniform(1.5, 4.0)
                    v = int(255 * max(0.0, min(1.0, k / deep + rng.choice((-0.35, 0.25)))))
                    pygame.draw.ellipse(fade, (v, v, v, v), (x - r * 1.3, y - r, r * 2.6, r * 2))
                small = pygame.transform.smoothscale(fade, (max(1, box.w // 3), max(1, box.h // 3)))
                lay.blit(pygame.transform.smoothscale(small, box.size), (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            m.blit(lay, box, special_flags=pygame.BLEND_RGBA_MAX)

    def _streets_in(self, x: int, y: int, w: int, h: int) -> list:
        """The straight roads that touch a window of tiles."""
        out = []
        for st in self._streets:
            r = st[4] / 2.0 + 1.5
            if min(st[0], st[2]) - r < x + w and max(st[0], st[2]) + r > x and \
                    min(st[1], st[3]) - r < y + h and max(st[1], st[3]) + r > y:
                out.append(st)
        return out

    @staticmethod
    def _on_street(streets, x: float, y: float) -> bool:
        """Is (x, y) well inside a straight road, away from its verges and faded ends?"""
        for x0, y0, x1, y1, wide, fade0, fade1, _on in streets:
            dx, dy = x1 - x0, y1 - y0
            ln = math.hypot(dx, dy) or 1.0
            u, v = ((x - x0) * dx + (y - y0) * dy) / ln, abs((x - x0) * dy - (y - y0) * dx) / ln
            if v < max(0.3, wide / 2.0 - 0.4) and (2.0 if fade0 else 0.0) <= u <= ln - (2.0 if fade1 else 0.0):
                return True
        return False

    def _ground_tiles(self):
        """The map's tiles, with the ground below straight roads in place of their ROAD tiles."""
        under = getattr(self.map, "street_under", None)
        if not under:
            return self.map.tiles
        t = bytearray(self.map.tiles)
        for i, v in under.items():
            if t[i] == ROAD:
                t[i] = v
        return t

    def _street_marks(self, surf, X0: int, Y0: int, streets) -> None:
        """The worn dashes along the middle of straight roads."""
        def on(o, x, y):                        # (where two roads meet there are none)
            dx, dy = o[2] - o[0], o[3] - o[1]
            f = max(0.0, min(1.0, ((x - o[0]) * dx + (y - o[1]) * dy) / ((dx * dx + dy * dy) or 1.0)))
            return math.hypot(x - o[0] - dx * f, y - o[1] - dy * f) < o[4] / 2.0
        for st in streets:
            x0, y0, x1, y1, _wide, fade0, fade1, _on = st
            ax, ay = x0 * TILE - X0, y0 * TILE - Y0
            dx, dy = (x1 - x0) * TILE, (y1 - y0) * TILE
            ln = math.hypot(dx, dy)
            if ln < TILE:
                continue
            ux, uy = dx / ln, dy / ln
            rng = random.Random(f"street:{x0}:{y0}:{x1}:{y1}")
            k = 1 if not dx or not dy else SMOOTH
            size = (abs(int(ux * 12)) + 6, abs(int(uy * 12)) + 6)
            dash = pygame.Surface((size[0] * k, size[1] * k), pygame.SRCALPHA)
            dash.fill((214, 196, 140, 0))
            cx, cy = size[0] / 2.0, size[1] / 2.0
            pygame.draw.polygon(dash, (214, 196, 140, 130), [
                ((cx + sx * ux * 6 - sy * uy) * k, (cy + sx * uy * 6 + sy * ux) * k)
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            if k > 1:
                dash = pygame.transform.smoothscale(dash, size)
            others = [o for o in self._streets if o is not st]
            for i in range(int((ln - 12) // 32) + 1):
                d = 16 + i * 32
                if rng.random() < 0.7 and not (fade0 and d < 60) and not (fade1 and d > ln - 60) and \
                        not any(on(o, x0 + ux * d / TILE, y0 + uy * d / TILE) for o in others):
                    surf.blit(dash, (ax + ux * d - cx, ay + uy * d - cy))

    def _ground_relief(self, surf, half, px, py, X0, Y0) -> None:
        """Per-pixel emboss lighting of a noise height field inside a half-res mask."""
        w, h = half.get_size()
        H = pygame.Surface((w, h), pygame.SRCALPHA)
        # (world-anchored 1:1, so the relief runs on across a chunk border)
        H.blit(self._noise_at(120, px + 311, py + 97, w, h), (0, 0),
               special_flags=pygame.BLEND_RGBA_ADD)
        H.blit(half, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        nw = pygame.Surface((w, h), pygame.SRCALPHA)
        nw.blit(H, (1, 1), special_flags=pygame.BLEND_RGBA_ADD)
        lit = H.copy()
        lit.blit(nw, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
        nw.blit(H, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
        _double(lit, 1)
        _double(nw, 1)
        lit.fill((190, 180, 160, 255), special_flags=pygame.BLEND_RGBA_MULT)
        nw.fill((170, 170, 180, 255), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(_upscale(lit, 2), (px - X0, py - Y0), special_flags=pygame.BLEND_RGB_ADD)
        surf.blit(_upscale(nw, 2), (px - X0, py - Y0), special_flags=pygame.BLEND_RGB_SUB)

    @staticmethod
    def _full(half: pygame.Surface) -> pygame.Surface:
        """Full resolution version (RGB white, alpha = mask) of a half-res mask."""
        m = _upscale(half, 2)
        m.fill((255, 255, 255, 0), special_flags=pygame.BLEND_RGBA_MAX)
        return m

    @staticmethod
    def _texturize(src, m: pygame.Surface, px: int, py: int) -> pygame.Surface:
        """Turn a full-res white mask into a textured / coloured layer in place."""
        if isinstance(src, pygame.Surface):
            tw, th = src.get_size()
            w, h = m.get_size()
            y = -(py % th)
            while y < h:
                x = -(px % tw)
                while x < w:
                    m.blit(src, (x, y), special_flags=pygame.BLEND_RGBA_MULT)
                    x += tw
                y += th
        else:
            a = src[3] if len(src) > 3 else 255
            m.fill((src[0], src[1], src[2], a), special_flags=pygame.BLEND_RGBA_MULT)
        return m

    def _paint(self, dst: pygame.Surface, src, half: pygame.Surface, px: int, py: int,
               X0: int, Y0: int) -> None:
        """Blend a texture (or (r, g, b[, a]) colour) through a half-res mask."""
        dst.blit(self._texturize(src, self._full(half), px, py), (px - X0, py - Y0))

    def _chunk_raised(self, tx0: int, ty0: int, tw: int, th: int) -> bool:
        """Does a plateau (generator 4) touch the chunk's tiles, the 2 tiles
        north / west of it (cast shadows) or the 2 rows south of it (raised
        tops rise into the chunk)?"""
        m = self.map
        if not getattr(m, "has_levels", False):
            return False
        lv = m.levels
        w = self.w
        x0, x1 = max(0, tx0 - 2), min(w, tx0 + tw + 2)
        for y in range(max(0, ty0 - 2), min(self.h, ty0 + th + 2)):
            if any(lv[y * w + x0:y * w + x1]):
                return True
        return False

    def _build_chunk(self, cx: int, cy: int) -> pygame.Surface:
        X0, Y0 = cx * CHUNK, cy * CHUNK
        cw = min(CHUNK, self.px_w - X0)
        chh = min(CHUNK, self.px_h - Y0)
        tx0, ty0 = X0 // TILE, Y0 // TILE
        tiles_w, tiles_h = cw // TILE, chh // TILE
        # plateaus (section 45): the raised top of chunk row r shows the
        # ground of row r + lift (lift <= MAX_LIFT <= one tile), so the ground
        # is composed one tile row taller and the plateau pass copies it up
        raised = self._chunk_raised(tx0, ty0, tiles_w, tiles_h)
        ext = min(TILE, self.px_h - Y0 - chh) if raised else 0
        ground = self._compose_ground(X0, Y0, cw, chh + ext)
        # (always a copy under a plateau: on the map's bottom row ``ext`` is 0, and a wall
        # drawn into the ground itself would be copied up as the plateau's top)
        surf = ground.subsurface((0, 0, cw, chh)).copy() if raised else ground
        if raised:
            self._draw_plateaus(surf, ground, X0, Y0, cw, chh)
        if self._has_shallow:
            self._draw_shallows(surf, tx0, ty0, tiles_w, tiles_h)

        # 6. cast shadows, mountains and ruins (things that stick up)
        ex, ey = tx0 - SHADOW_MARGIN, ty0 - SHADOW_MARGIN
        ew, eh = tiles_w + SHADOW_MARGIN + 1, tiles_h + SHADOW_MARGIN + EXTRUDE_MARGIN
        ruins = [r for r in self.map.ruins
                 if r.tx + r.w > ex and r.tx < ex + ew and r.ty + r.h > ey and r.ty < ey + eh]
        lms = [lm for lm in self._lms
               if lm.tx + lm.w > ex and lm.tx < ex + ew and lm.ty + lm.h > ey and lm.ty < ey + eh]
        mountains = self._mountain_layers(ex, ey, ew, eh)
        self._draw_shadows(surf, ruins, mountains, X0, Y0, cw, chh, lms)
        self._draw_mountains(surf, mountains, X0, Y0)
        if lms:
            # landmark scenery (section 46) in the ruins' south-edge order
            items = [(r.ty + r.h, 0, i, r) for i, r in enumerate(ruins)]
            items += [(lm.ty + lm.h, 1, i, lm) for i, lm in enumerate(lms)]
            items.sort(key=lambda it: it[:3])
        else:
            items = [(0, 0, i, r) for i, r in enumerate(ruins)]
        for _y, kind, _i, r in items:
            if kind:
                spr, (ax, ay), _sh, _sa = self._landmark_sprite(r)
                if spr is not None:
                    surf.blit(spr, (r.tx * TILE + ax - X0, r.ty * TILE + ay - Y0))
                continue
            spr, (ax, ay) = self._ruin_sprite(r)
            surf.blit(spr, (r.tx * TILE + ax - X0, r.ty * TILE + ay - Y0))
        return surf

    def _draw_shallows(self, surf, tx0: int, ty0: int, tw: int, th: int) -> None:
        """Section 67: a shallow ford - thin water over the ground with soft
        banks and a few ripples (ground units and ships both pass)."""
        sh = self.map.shallow
        w, h = self.w, self.h
        W2, H2 = tw + 2, th + 2
        small = pygame.Surface((W2, H2), pygame.SRCALPHA)
        small.fill((0, 0, 0, 0))
        tiles = []
        for yy in range(H2):
            y = ty0 - 1 + yy
            if not 0 <= y < h:
                continue
            for xx in range(W2):
                x = tx0 - 1 + xx
                if 0 <= x < w and sh[y * w + x]:
                    small.set_at((xx, yy), (64, 104, 116, 175))
                    if 1 <= xx <= tw and 1 <= yy <= th:
                        tiles.append((x, y))
        if not tiles and not any(small.get_at((xx, yy))[3] for yy in range(H2)
                                 for xx in range(W2)):
            return
        big = pygame.transform.smoothscale(small, (W2 * TILE, H2 * TILE))
        surf.blit(big, (-TILE, -TILE))
        rnd = self._tile_rand
        for x, y in tiles:
            r = rnd[y * w + x]
            px, py = (x - tx0) * TILE, (y - ty0) * TILE
            for k in range(2):
                yy = py + 8 + ((r >> (k * 3)) & 7) + k * 10
                xx = px + 4 + ((r >> (k * 2 + 1)) & 7)
                pygame.draw.line(surf, (150, 182, 186), (xx, yy), (xx + 9 + (r & 5), yy), 1)

    def _compose_ground(self, X0: int, Y0: int, cw: int, chh: int) -> pygame.Surface:
        """Steps 1-5 of a chunk: the flat ground (textures, hill shading, oil,
        details, decals, water) of the ``cw`` x ``chh`` px window at (X0, Y0)."""
        surf = pygame.Surface((cw, chh))
        tx0, ty0 = X0 // TILE, Y0 // TILE
        tiles_w, tiles_h = cw // TILE, chh // TILE
        # ground window: chunk + 1 tile border
        gx, gy, gw, gh = tx0 - 1, ty0 - 1, tiles_w + 2, tiles_h + 2
        tiles = self._ground_tiles()
        streets = self._streets_in(gx, gy, gw, gh)

        def of(kinds):
            ks = set(kinds)
            return lambda x, y, i: 255 if tiles[i] in ks else 0

        # 1. ground textures, soft-blended (sand is the base everywhere);
        # a plateau's cliff rim reads as rock, a ramp as packed dirt
        surf.blit(_tiled(self.tex[SAND], X0, Y0, cw, chh), (0, 0))
        for kinds, tex, thr, amp, sharp, blur in (
                ((DIRT, OIL, RAMP), self.tex[DIRT], 112, 110, 2, True),
                ((ROCK, MOUNTAIN, CLIFF), self.tex[ROCK], 112, 120, 2, True),
                ((RUBBLE, RUIN), self.tex[RUBBLE], 112, 100, 2, True),
                ((ROAD,), self.tex[ROAD], 118, 58, 3, False),
                ((OIL,), self.tex[OIL], 40, 120, 1, False)):
            if kinds[0] == RUBBLE and self._bed is not None:
                self._draw_bed(surf, tx0, ty0, tiles_w, tiles_h, X0, Y0)
            if blur:
                vals, any_on = self._window_blur(gx, gy, gw, gh, set(kinds))
            else:
                vals, any_on = self._window_vals(gx, gy, gw, gh, of(kinds))
            ways = streets if kinds[0] == ROAD else ()
            if not any_on and not ways:
                continue
            mask, px, py = self._mask(vals, gx, gy, gw, gh, thr, amp, sharp, ways)
            if mask is None:
                continue
            if kinds[0] == ROAD:   # a dusty verge, the asphalt with a crumbling edge
                verge, vx, vy = self._mask(vals, gx, gy, gw, gh, 52, 70, 1, ways)
                if verge is not None:
                    self._paint(surf, (108, 90, 68, 120), verge, vx, vy, X0, Y0)
                curb = _edge_band(mask, 1)
                sand = mask.copy()
                self._paint(surf, tex, mask, px, py, X0, Y0)
                mw, mh = sand.get_size()
                curb.blit(self._noise_at(255, px + 190, py + 55, mw, mh), (0, 0),
                          special_flags=pygame.BLEND_RGBA_MULT)
                self._paint(surf, (168, 156, 136), curb, px, py, X0, Y0)
                # sand blown across it, in patches with soft edges
                sand.blit(self._noise_at(255, px + 77, py + 301, mw, mh), (0, 0),
                          special_flags=pygame.BLEND_RGBA_MULT)
                sand.fill((118, 118, 118, 118), special_flags=pygame.BLEND_RGBA_SUB)
                _double(sand, 1)
                sand.fill((255, 255, 255, 205), special_flags=pygame.BLEND_RGBA_MULT)
                self._paint(surf, self.tex[SAND], sand, px, py, X0, Y0)
            elif kinds[0] == ROCK:  # rugged, embossed rocky ground
                relief_mask = mask.copy()
                self._paint(surf, tex, mask, px, py, X0, Y0)
                self._ground_relief(surf, relief_mask, px, py, X0, Y0)
            else:
                self._paint(surf, tex, mask, px, py, X0, Y0)

        # 2. hill shading (multiply for shade, add for sun-facing slopes)
        sa = self._shade_add
        rgb = [self._window_vals(gx, gy, gw, gh, lambda x, y, i, c=c: c[i])[0]
               for c in self._shade_rgb]
        av, any_add = self._window_vals(gx, gy, gw, gh, lambda x, y, i: sa[i])
        org = HALF - TILE
        surf.blit(_upscale(_rgb_surface(*rgb, gw, gh), TILE), (org, org),
                  special_flags=pygame.BLEND_RGB_MULT)
        if any_add:
            big = _upscale(_gray_surface(av, gw, gh), TILE)
            big.fill((255, 236, 200, 255), special_flags=pygame.BLEND_RGBA_MULT)
            surf.blit(big, (org, org), special_flags=pygame.BLEND_RGB_ADD)

        # 2b. scenery (section 109): dune ridges, the ground of groves and wreck fields
        if self._scenery_ground:
            self._draw_scenery_ground(surf, tx0, ty0, tiles_w, tiles_h, X0, Y0)
        if self._has_dunes:
            self._draw_dunes(surf, tx0, ty0, tiles_w, tiles_h, X0, Y0)

        # 3. crude oil pools, per-tile detail stamps, road markings
        self._draw_oil(surf, gx, gy, gw, gh, X0, Y0)
        self._draw_details(surf, tx0, ty0, tiles_w, tiles_h, X0, Y0)
        # 3b. old-world landmarks (section 46): crisp concrete pads, runway /
        # helipad / platform markings, railways
        if self._lms or self._rail_lines:
            self._draw_landmark_ground(surf, X0, Y0, cw, chh)
        # 4. decals (craters, wrecks, trees, ...)
        self._draw_decals(surf, X0, Y0, cw, chh, True)
        # 5. lakes
        self._draw_water(surf, gx, gy, gw, gh, X0, Y0)
        self._draw_decals(surf, X0, Y0, cw, chh, False)
        # 5a. offshore oil fields (section 48): an oil slick and a buoy
        if self._offshore:
            self._draw_offshore(surf, gx, gy, gw, gh, X0, Y0)
        # 5b. the dead, yellow-green ground of a radiation zone (baked into the
        # ground, so a raised plateau top inside a zone carries its tint up)
        if self._lms:
            self._draw_radiation_tint(surf, X0, Y0, cw, chh)
        return surf

    # -- plateaus (generator 4, ARCHITECTURE.md section 45) ----------------
    def _draw_plateaus(self, surf, ground, X0, Y0, cw, chh) -> None:
        """Bake the plateaus of the chunk: per level a soft cast shadow on the
        level below, the extruded strata wall, the raised top (the composed
        ``ground`` itself, copied up by the level's lift) with a sun-lit lip
        and a dark rim, and the ramps (sliced / stretched ground)."""
        m = self.map
        lv, rp = m.levels, m.ramps
        w = self.w
        tx0, ty0 = X0 // TILE, Y0 // TILE
        tw, th = cw // TILE, chh // TILE
        # 2 tiles west / north (shadows), 2 rows south (raised tops rise)
        ex, ey, ew, eh = tx0 - 2, ty0 - 2, tw + 4, th + 4
        face = self.tex["cliff"]
        strata = self._strata()
        for L in range(1, MAX_LEVEL + 1):
            l0, l1 = PLATEAU_LIFT[L - 1], PLATEAU_LIFT[L]
            vals, on = self._window_vals(
                ex, ey, ew, eh,
                lambda x, y, i, L=L: 255 if lv[i] >= L and not (rp[i] and lv[i] == L) else 0)
            if not on:
                break
            half, px, py = self._mask(vals, ex, ey, ew, eh, 124, 46, 3)
            if half is None:
                break
            full = self._full(half)
            # (a) cast shadow on the level below (the top hides most of it)
            sh = full.copy()
            sh.fill((0, 0, 0, SHADOW_ALPHA), special_flags=pygame.BLEND_RGBA_MULT)
            dz = LEVEL_Z
            surf.blit(sh, (px - X0 + int(dz * SHADOW_DX), py - Y0 - l0 + int(dz * SHADOW_DY)))
            # (b) the cliff wall: the mask extruded up from level L-1 to L,
            # in shade, with sandstone strata
            d2 = (l1 - l0) // 2
            wall = self._texturize(face, self._full(_extrude_up(half, d2)), px, py - 2 * d2)
            wall.fill((222, 206, 188, 255), special_flags=pygame.BLEND_RGBA_MULT)
            self._texturize(strata, wall, px, py - l0 - 2 * d2)
            surf.blit(wall, (px - X0, py - Y0 - l0 - 2 * d2))
            ramps = [(x, y, rp[y * w + x]) for y in range(max(0, ey), min(self.h, ey + eh))
                     for x in range(max(0, ex), min(w, ex + ew))
                     if rp[y * w + x] and lv[y * w + x] == L]
            # (c) east / west ramps first: the rim tile south of a run hides its foot
            for x, y, d in ramps:
                if d in (RAMP_E, RAMP_W):
                    self._draw_ramp(surf, ground, x, y, d, l0, l1, X0, Y0)
            # (d) the raised top: the composed ground lifted, a sun-lit lip
            top = full.copy()
            top.blit(ground, (X0 - px, Y0 - py), special_flags=pygame.BLEND_RGBA_MULT)
            # higher ground catches more sun (like the mountain terraces)
            top.fill(PLATEAU_TOP_ADD[L] + (0,), special_flags=pygame.BLEND_RGBA_ADD)
            # bevelled rim: sun-lit where the edge faces the light (north-
            # west), shaded where it faces away, so every side reads
            lit, dark = _facing_bands(half, 2)
            lit.fill((92, 80, 54, 255), special_flags=pygame.BLEND_RGBA_MULT)
            top.blit(_upscale(lit, 2), (0, 0), special_flags=pygame.BLEND_RGB_ADD)
            dark.fill((74, 70, 64, 255), special_flags=pygame.BLEND_RGBA_MULT)
            top.blit(_upscale(dark, 2), (0, 0), special_flags=pygame.BLEND_RGB_SUB)
            surf.blit(top, (px - X0, py - Y0 - l1))
            # a dark outline along the edge so the step reads at a glance
            edge = self._full(_edge_band(half, 1))
            edge.fill((30, 24, 18, 120), special_flags=pygame.BLEND_RGBA_MULT)
            surf.blit(edge, (px - X0 + 1, py - Y0 - l1 + 1))
            # (e) north / south ramps over the top's ragged edge
            for x, y, d in ramps:
                if d in (RAMP_N, RAMP_S):
                    self._draw_ramp(surf, ground, x, y, d, l0, l1, X0, Y0)

    def _strata(self) -> pygame.Surface:
        """Tileable, gently waving sandstone strata of the plateau walls, for a multiply."""
        s = getattr(self, "_strata_tex", None)
        if s is None:
            rnd = random.Random(5)
            s = pygame.Surface((256, 30), pygame.SRCALPHA)
            s.fill((255, 255, 255, 255))
            for y0, col, w in ((3, (178, 158, 140, 255), 2), (9, (222, 210, 196, 255), 1),
                               (14, (160, 138, 120, 255), 1), (20, (196, 178, 160, 255), 2),
                               (26, (226, 214, 200, 255), 1)):
                a, b = rnd.uniform(0, 6.28), rnd.uniform(0, 6.28)
                pts = [(x, y0 + math.sin(x * math.tau / 256 * 3 + a) * 1.2
                        + math.sin(x * math.tau / 256 * 7 + b) * 0.8) for x in range(0, 260, 4)]
                pygame.draw.lines(s, col, False, pts, w)
            self._strata_tex = s
        return s

    def _draw_ramp(self, surf, ground, x, y, d, l0, l1, X0, Y0) -> None:
        """One ramp tile: the ground of the tile with tread lines and a
        gradient, stretched (north), squashed (south) or sheared (east /
        west) from lift ``l0`` at its foot to ``l1`` at its top."""
        gx, gy = x * TILE - X0, y * TILE - Y0
        gw, gh = ground.get_size()
        if not (0 <= gx and gx + TILE <= gw and 0 <= gy and gy + TILE <= gh):
            return      # its destination lies outside this chunk as well
        src = ground.subsurface((gx, gy, TILE, TILE)).copy()
        m = self.map
        rp, w = m.ramps, self.w
        dl = l1 - l0
        # packed earth with a few stones and scuffs (section 107)
        rnd = random.Random(x * 733 + y * 91)
        for _ in range(5):
            a, b, n = rnd.randint(1, TILE - 9), rnd.randint(1, TILE - 9), rnd.randint(3, 8)
            v = rnd.randint(222, 238)
            src.fill((v, v - 4, v - 10), (a, b, 2, n) if d in (RAMP_N, RAMP_S) else (a, b, n, 2),
                     special_flags=pygame.BLEND_RGB_MULT)
        for _ in range(4):
            a, b = rnd.randint(2, TILE - 4), rnd.randint(2, TILE - 4)
            src.fill((96, 78, 58), (a, b + 1, 3, 1))
            src.fill((178, 152, 116), (a, b, 2, 1))
        src.blit(self._ramp_gradient(d), (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        edge = (58, 48, 38)

        def ramp_at(xx, yy):
            return 0 <= xx < w and 0 <= yy < self.h and rp[yy * w + xx]
        if d == RAMP_N:
            surf.blit(pygame.transform.smoothscale(src, (TILE, TILE + dl)), (gx, gy - l1))
            for side, dx in ((-1, 0), (1, TILE - 1)):
                if not ramp_at(x + side, y):
                    pygame.draw.line(surf, edge, (gx + dx, gy - l1), (gx + dx, gy + TILE - l0 - 1), 2)
        elif d == RAMP_S:
            surf.blit(pygame.transform.smoothscale(src, (TILE, TILE - dl)), (gx, gy - l0))
            for side, dx in ((-1, 0), (1, TILE - 1)):
                if not ramp_at(x + side, y):
                    pygame.draw.line(surf, edge, (gx + dx, gy - l0), (gx + dx, gy + TILE - l1 - 1), 2)
        else:
            pts = []
            for c in range(0, TILE, 2):
                f = (c + 1) / TILE
                if d == RAMP_W:
                    f = 1.0 - f
                lift = int(round(l0 + dl * f))
                surf.blit(src, (gx + c, gy - lift), pygame.Rect(c, 0, 2, TILE))
                pts.append((gx + c, gy - lift))
            # top edge line where the wall of the rim tile north meets the slope
            if not ramp_at(x, y - 1):
                pygame.draw.lines(surf, edge, False, pts, 1)

    def _ramp_gradient(self, d: int) -> pygame.Surface:
        """Per-direction light gradient of a ramp tile (multiply): darker
        towards the foot of a north ramp, sun-lit south slopes, light east,
        dark west."""
        cache = self.__dict__.setdefault("_ramp_grads", {})
        g = cache.get(d)
        if g is None:
            g = pygame.Surface((TILE, TILE))
            for k in range(TILE):
                f = k / (TILE - 1)
                if d == RAMP_N:
                    v = int(250 - 50 * f)
                    g.fill((v, v, v), (0, k, TILE, 1))
                elif d == RAMP_S:
                    v = int(215 + 40 * f)
                    g.fill((min(255, v + 10), v, v - 5), (0, k, TILE, 1))
                elif d == RAMP_E:
                    v = int(225 + 30 * f)
                    g.fill((v, v, v), (k, 0, 1, TILE))
                else:
                    v = int(235 - 50 * f)
                    g.fill((v, v, v), (k, 0, 1, TILE))
            cache[d] = g
        return g

    # -- details ---------------------------------------------------------
    def _draw_details(self, surf, tx0, ty0, tw, th, X0, Y0) -> None:
        m = self.map
        w = self.w
        tr = self._tile_rand
        st = self.stamps
        kinds = {SAND: ("sand", 70), DIRT: ("dirt", 150), ROCK: ("rock", 110),
                 RUBBLE: ("rubble", 255), RUIN: ("rubble", 255), ROAD: ("road", 120),
                 CLIFF: ("rock", 110), RAMP: ("dirt", 150)}
        lm_mask = self._lm_mask
        under = getattr(m, "street_under", None) or {}
        streets = self._streets_in(tx0, ty0, tw, th)
        if streets:
            self._street_marks(surf, X0, Y0, streets)
        for ty in range(max(0, ty0 - 1), min(self.h, ty0 + th + 1)):
            for tx in range(max(0, tx0 - 1), min(w, tx0 + tw + 1)):
                i = ty * w + tx
                if lm_mask is not None and lm_mask[i]:
                    continue                    # painted by _draw_landmark_ground
                tt = m.tiles[i]
                r = tr[i]
                bx, by = tx * TILE - X0, ty * TILE - Y0
                if tt == OIL:
                    f = m.field_at(tx, ty)
                    if f is not None and f.id in self._depleted:
                        surf.blit(self.crust_cracks[r % 6], (bx, by))
                    elif r < 150:
                        surf.blit(self.gloss[r % 8], (bx + (r % 5) - 2, by + (r // 5 % 5) - 2))
                    continue
                kp = kinds.get(tt)
                if kp is None or (i in under and not self._on_street(streets, tx + 0.5, ty + 0.5)):
                    continue
                key, prob = kp
                if r < prob:
                    var = st[key]
                    surf.blit(var[r % len(var)], (bx + (r % 7) - 3, by + (r // 7 % 7) - 3))
                if tt == ROAD and i not in under:
                    self._lane_marks(surf, tx, ty, bx, by, r)

    def _lane_marks(self, surf, tx, ty, bx, by, r) -> None:
        """Faded dashed centre lines on straight road stretches."""
        if r % 10 < 3:
            return  # worn away
        t = self._tile_c
        L = t(tx - 1, ty) == ROAD
        R = t(tx + 1, ty) == ROAD
        U = t(tx, ty - 1) == ROAD
        D = t(tx, ty + 1) == ROAD
        mh, mv = self._marks
        if (L or R) and not (U or D):
            surf.blit(mh, (bx + 10, by + 15))
        elif (U or D) and not (L or R):
            surf.blit(mv, (bx + 15, by + 10))
        elif L and R and D and not U and t(tx, ty + 2) != ROAD:
            surf.blit(mh, (bx + 10, by + 31))   # centre line of a two-lane avenue
        elif U and D and R and not L and t(tx + 2, ty) != ROAD:
            surf.blit(mv, (bx + 31, by + 10))

    def _draw_decals(self, surf, X0, Y0, cw, chh, flat: bool) -> None:
        """``flat``: what lies on the ground (under the water's edge), else what stands."""
        sprites = self.decal_sprites
        cx, cy = X0 // CHUNK, Y0 // CHUNK
        lst = list(self._decal_cells.get((cx, cy), ()))
        if chh > CHUNK:                     # a plateau's extra row (section 45)
            y0 = Y0 + CHUNK + self._decal_reach
            lst += [d for d in self._decal_cells.get((cx, cy + 1), ()) if d[3] > y0]
        for kind, var, x, y in lst:
            if (kind in groundcover.FLAT) is flat:
                v = sprites[kind]
                spr, (ax, ay) = v[var % len(v)]
                surf.blit(spr, (int(x) + ax - X0, int(y) + ay - Y0))

    # -- scenery (generator 8, ARCHITECTURE.md section 109) ----------------
    def _scenery_mask(self, kind: int, tx0: int, ty0: int, tw: int, th: int):
        """Blurred cover of scenery ``kind`` round a chunk: (values, x, y, w, h) in tiles, or
        None.  The window is 3 tiles larger than the chunk, so the soft edges, the noise and the
        light run on across a chunk border."""
        sc = self._scenery
        x, y, w, h = tx0 - 3, ty0 - 3, tw + 6, th + 6
        vals, on = self._window_vals(x, y, w, h, lambda _x, _y, i: 255 if sc[i] == kind else 0)
        return (_blur121(vals, w, h), x, y, w, h) if on else None

    def _draw_scenery_ground(self, surf, tx0, ty0, tw, th, X0, Y0) -> None:
        """The ground below a grove (dark litter) and a wreck field (sooty, oil stained)."""
        for kind, col in ((SCENERY_FOREST, (50, 42, 26, 150)), (SCENERY_WRECKS, (44, 36, 30, 95))):
            win = self._scenery_mask(kind, tx0, ty0, tw, th)
            if win is not None:
                half, px, py = self._mask(*win, 70, 150, 1)
                if half is not None:
                    self._paint(surf, col, half, px, py, X0, Y0)

    def _draw_dunes(self, surf, tx0, ty0, tw, th, X0, Y0) -> None:
        """Raised sand ridges: smooth hills over the dune tiles, lit on the side that faces the
        sun, shaded on the other, with a soft shadow beyond the foot."""
        win = self._scenery_mask(SCENERY_DUNE, tx0, ty0, tw, th)
        if win is None:
            return
        half, px, py = self._mask(*win, 60, 90, 2)
        if half is None:
            return
        # (the foot of the dune in the shade, the sand of the dune itself a little paler)
        sh = self._full(half)
        sh.fill((60, 40, 24, 70), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(sh, (px - X0 + 7, py - Y0 + 8))
        self._paint(surf, self.tex[SAND], half, px, py, X0, Y0)
        layer = self._full(half)                # wind ripples along the crests
        surf.blit(self._texturize(self._dune_ripples, layer, px, py), (px - X0, py - Y0))
        # the height field under the mask, lit like _ground_relief (blurred twice: the middle
        # of a dune is its crest, not a flat top)
        vals, wx, wy, ww, wh = win
        hill = _upscale(_gray_surface(_blur121(vals, ww, wh), ww, wh), HALF)
        H = pygame.Surface(half.get_size(), pygame.SRCALPHA)
        H.blit(hill, (wx * HALF + HALF // 2 - px // 2, wy * HALF + HALF // 2 - py // 2),
               special_flags=pygame.BLEND_RGBA_ADD)
        H.blit(self._noise_at(26, px + 157, py + 401, *H.get_size()), (0, 0),
               special_flags=pygame.BLEND_RGBA_ADD)
        shift = pygame.Surface(H.get_size(), pygame.SRCALPHA)
        shift.blit(H, (4, 4), special_flags=pygame.BLEND_RGBA_ADD)
        lit = H.copy()
        lit.blit(shift, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
        shift.blit(H, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
        for s, col, flag in ((lit, (255, 226, 176, 255), pygame.BLEND_RGB_ADD),
                             (shift, (214, 220, 206, 255), pygame.BLEND_RGB_SUB)):
            _double(s, 1)
            s.blit(half, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            s.fill(col, special_flags=pygame.BLEND_RGBA_MULT)
            surf.blit(_upscale(s, 2), (px - X0, py - Y0), special_flags=flag)

    def _build_clay(self) -> None:
        """The clay of a dry river bed: pale, with mud cracks (from a random stream of its own)."""
        rng = random.Random(f"wasteland-clay:{self.map.seed}:{self.w}")
        clay = _texture(rng, (214, 200, 172), [(128, 205), (32, 222), (6, 236)], (226, 255))
        _speckle(clay, rng, 260, [(150, 132, 106), (236, 226, 204), (128, 112, 90)], 1, (60, 140))
        # the cracks: the ragged edges of a net of six-sided plates, big ones and small ones
        layer = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        for cols, wide, keep, alpha in ((16, 1, 0.8, 80), (8, 2, 0.94, 150)):
            step = TEX / cols
            rows = cols                             # (even: the net repeats)
            jit = {(i, j): (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3))
                   for i in range(2 * cols) for j in range(rows)}

            def at(i, j):
                """Corner ``i`` along the zigzag line ``j`` (a brick wall net)."""
                dx, dy = jit[i % (2 * cols), j % rows]
                up = 0.17 if (i + j) % 2 else -0.17
                return (i * 0.5 + dx * 0.7) * step, (j + up + dy) * step

            for j in range(rows):
                for i in range(2 * cols):
                    ends = [at(i + 1, j)]
                    if (i + j) % 2:                 # (every other corner: a crack down)
                        ends.append(at(i, j + 1))
                    a = at(i, j)
                    for b in ends:
                        if rng.random() > keep:
                            continue
                        ln = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
                        k = max(2, int(ln / 6))
                        pts = [a]
                        for q in range(1, k):
                            off = rng.uniform(-1.6, 1.6)
                            pts.append((a[0] + (b[0] - a[0]) * q / k - (b[1] - a[1]) / ln * off,
                                        a[1] + (b[1] - a[1]) * q / k + (b[0] - a[0]) / ln * off))
                        pts.append(b)
                        for ox in (-TEX, 0, TEX):
                            for oy in (-TEX, 0, TEX):
                                line = [(x + ox, y + oy) for x, y in pts]
                                if (max(x for x, _y in line) < -4 or min(x for x, _y in line) > TEX + 4
                                        or max(y for _x, y in line) < -4
                                        or min(y for _x, y in line) > TEX + 4):
                                    continue
                                pygame.draw.lines(layer, (246, 238, 218, alpha * 2 // 3), False,
                                                  [(x + 1, y + 1) for x, y in line], wide)
                                pygame.draw.lines(layer, (104, 84, 62, alpha), False, line, wide)
        clay.blit(layer, (0, 0))
        self.tex["clay"] = clay

    def _draw_bed(self, surf, tx0, ty0, tw, th, X0, Y0) -> None:
        """The floor of a dry river bed: pale cracked clay with a dark, damp rim below the bank.
        The window is larger than the chunk (as :meth:`_scenery_mask`)."""
        bed = self._bed
        x, y, w, h = tx0 - 3, ty0 - 3, tw + 6, th + 6
        vals, on = self._window_vals(x, y, w, h, lambda _x, _y, i: bed[i])
        if not on:
            return
        vals = _blur121(vals, w, h)
        for thr, amp, sharp, tex in ((40, 90, 1, (84, 62, 42, 120)), (104, 110, 2, self.tex["clay"])):
            half, px, py = self._mask(vals, x, y, w, h, thr, amp, sharp)
            if half is not None:
                self._paint(surf, tex, half, px, py, X0, Y0)

    def _place_scenery_decals(self) -> None:
        """Fill the groves and wreck fields with decals, from a random stream of their own (the
        scattered decals stay as they are on maps without scenery; elsewhere they make room)."""
        sc, w = self._scenery, self.w
        rng = random.Random(f"wasteland-scenery-decals:{self.map.seed}:{w}")
        # wind ripples of the dunes: short wavy lines across the map's wind (tileable)
        from .mapscenery import wind
        a = wind(self.map) + math.pi / 2
        ca, sa = math.cos(a), math.sin(a)
        rip = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        rip.fill((214, 182, 130, 0))
        for _ in range(1500):
            x, y, ln, ph = rng.uniform(0, TEX), rng.uniform(0, TEX), rng.randint(8, 18), rng.uniform(0, 6)
            pts = [(x + k * 2 * ca - math.sin(k * 0.5 + ph) * sa, y + k * 2 * sa + math.sin(k * 0.5 + ph) * ca)
                   for k in range(ln)]
            for ox in (-TEX, 0, TEX) if not 40 < x < TEX - 40 else (0,):
                for oy in (-TEX, 0, TEX) if not 40 < y < TEX - 40 else (0,):
                    pygame.draw.lines(rip, (112, 82, 50, 44), False, [(p + ox + 1, q + oy + 1) for p, q in pts])
                    pygame.draw.lines(rip, (246, 222, 174, 44), False, [(p + ox, q + oy) for p, q in pts])
        self._dune_ripples = rip
        sp = self.decal_sprites
        sp["deadwood"] = [groundcover.tree(rng) for _ in range(12)]
        sp["log"] = [self._make_log(rng) for _ in range(6)]
        sp["hulk"] = [self._make_hulk(rng) for _ in range(5)]
        sp["debris"] = [self._make_debris(rng) for _ in range(6)]
        self._decal_reach = 96
        flat = [d for d in self._decals if not sc[int(d[3]) // TILE * w + int(d[2]) // TILE]]
        out = [d for d in flat if d[0] not in groundcover.FLAT]
        flat = [d for d in flat if d[0] in groundcover.FLAT]
        own = getattr(self.map, "custom", None) is not None
        for i, kind in enumerate(sc):
            if kind not in (SCENERY_FOREST, SCENERY_WRECKS):
                continue
            if own:
                rng.seed(self._rng_seed << 21 | i)
            x0, y0 = i % w * TILE, i // w * TILE

            def put(name: str, lst=out) -> None:
                lst.append((name, rng.randrange(len(sp[name])), x0 + rng.uniform(2, 30),
                            y0 + rng.uniform(2, 30)))
            if kind == SCENERY_FOREST:
                put("deadwood")
                if rng.random() < 0.3:
                    put("deadwood")
                if rng.random() < 0.5:
                    put("bush")
                if rng.random() < 0.25:
                    put("log")
            else:
                r = rng.random()
                if r < 0.42:
                    put("wreck")
                elif r < 0.52:
                    put("hulk")
                elif r < 0.6:
                    put("barrels")
                if rng.random() < 0.45:
                    put("debris")
                r = rng.random()
                if r < 0.35:
                    put("scorch", flat)
                elif r < 0.55:
                    put("crater", flat)
        flat.sort(key=lambda d: d[3])
        out.sort(key=lambda d: d[3])
        self._decals = flat + out

    # -- oil -------------------------------------------------------------
    def _draw_oil(self, surf, gx, gy, gw, gh, X0, Y0) -> None:
        """Black glossy crude pools with a rainbow film (dried crust when depleted)."""
        m = self.map
        tiles = m.tiles
        fo = m._field_of if hasattr(m, "_field_of") else None
        dep = self._depleted
        for dried in (False, True):
            def fn(x, y, i, dried=dried):
                if tiles[i] != OIL:
                    return 0
                f = fo[i] if fo is not None else -1
                return 255 if (f in dep) == dried else 0
            vals, on = self._window_vals(gx, gy, gw, gh, fn)
            if not on:
                continue
            pool, px, py = self._mask(vals, gx, gy, gw, gh, 150, 110, 3)
            if pool is None:
                continue
            if dried:
                self._paint(surf, self.tex["crust"], pool, px, py, X0, Y0)
                continue
            # iridescent film along the pool edge: pool minus an eroded pool
            film = _edge_band(pool, 3)
            film.fill((255, 255, 255, 110), special_flags=pygame.BLEND_RGBA_MULT)
            self._paint(surf, self.tex["crude"], pool, px, py, X0, Y0)
            self._paint(surf, self.tex["irid"], film, px, py, X0, Y0)

    #: offshore oil field (section 48): the marker buoy's rusty hull, its
    #: dark band and its lamp
    BUOY_RUST = (168, 78, 36)
    BUOY_BAND = (40, 34, 30)
    BUOY_LAMP = (250, 214, 90)

    def offshore_buoy(self, f) -> Tuple[float, float]:
        """World px of the marker buoy of offshore field ``f``: off the
        slick's north-east corner (deterministic per field)."""
        xs = [x for x, _ in f.tiles]
        ys = [y for _, y in f.tiles]
        return (max(xs) + 1.25) * TILE, (min(ys) - 0.1) * TILE

    def _draw_offshore(self, surf, gx, gy, gw, gh, X0, Y0) -> None:
        """Offshore oil fields: a dark crude slick over the 2x2 on the water,
        a rainbow sheen spreading around it and a rusty marker buoy."""
        W = self.w
        near = [f for f in self._offshore
                if any(gx - 2 <= x < gx + gw + 2 and gy - 2 <= y < gy + gh + 2
                       for x, y in f.tiles)]
        if not near:
            return
        core = {}
        for f in near:
            for x, y in f.tiles:
                core[y * W + x] = 255
        vals, on = self._window_vals(gx, gy, gw, gh, lambda x, y, i: core.get(i, 0))
        if on:
            # the sheen: a wide, ragged rainbow film on the water
            film, px, py = self._mask(vals, gx, gy, gw, gh, 40, 120, 2)
            if film is not None:
                film.fill((255, 255, 255, 80), special_flags=pygame.BLEND_RGBA_MULT)
                self._paint(surf, self.tex["irid"], film, px, py, X0, Y0)
            pool, px, py = self._mask(vals, gx, gy, gw, gh, 120, 110, 3)
            if pool is not None:
                pool.fill((255, 255, 255, 225), special_flags=pygame.BLEND_RGBA_MULT)
                self._paint(surf, self.tex["crude"], pool, px, py, X0, Y0)
                band = _edge_band(pool, 2)
                band.fill((255, 255, 255, 150), special_flags=pygame.BLEND_RGBA_MULT)
                self._paint(surf, self.tex["irid"], band, px, py, X0, Y0)
        for f in near:
            bx, by = self.offshore_buoy(f)
            x, y = int(bx - X0), int(by - Y0)
            if not (-12 <= x < surf.get_width() + 12 and -12 <= y < surf.get_height() + 12):
                continue
            # ripple ring and shadow on the water, then the hull and lamp
            pygame.draw.ellipse(surf, (150, 160, 150), (x - 8, y - 2, 16, 9), 1)
            pygame.draw.ellipse(surf, (22, 30, 30), (x - 3, y + 1, 12, 6))
            pygame.draw.ellipse(surf, (34, 22, 16), (x - 6, y - 4, 12, 9))
            pygame.draw.ellipse(surf, self.BUOY_RUST, (x - 5, y - 4, 10, 7))
            pygame.draw.rect(surf, self.BUOY_BAND, (x - 3, y - 7, 6, 3))
            pygame.draw.rect(surf, self.BUOY_RUST, (x - 2, y - 11, 4, 5))
            pygame.draw.rect(surf, self.BUOY_LAMP, (x - 1, y - 13, 2, 2))

    # -- water -----------------------------------------------------------
    def _draw_water(self, surf, gx, gy, gw, gh, X0, Y0) -> None:
        tiles = self.map.tiles
        vals, any_on = self._window_vals(gx, gy, gw, gh,
                                         lambda x, y, i: 255 if tiles[i] in _WET else 0)
        if not any_on:
            return
        tex = self.tex
        # wet sand bank and a darker damp line at the waterline
        for thr, amp, sharp, src in ((28, 70, 1, tex["wet"]), (85, 50, 2, (70, 62, 48, 150))):
            mask, px, py = self._mask(vals, gx, gy, gw, gh, thr, amp, sharp)
            if mask is not None:
                self._paint(surf, src, mask, px, py, X0, Y0)
        # the water body
        body, bpx, bpy = self._mask(vals, gx, gy, gw, gh, 122, 44, 3)
        if body is None:
            return
        self._paint(surf, tex["water"], body, bpx, bpy, X0, Y0)
        bw, bh = body.get_size()
        # algae / slime blooms in the shallows
        slime = body.copy()
        slime.blit(self._noise_at(255, bpx + 266, bpy + 142, bw, bh), (0, 0),
                   special_flags=pygame.BLEND_RGBA_MULT)
        slime.fill((176, 176, 176, 176), special_flags=pygame.BLEND_RGBA_SUB)
        _double(slime, 2)
        self._paint(surf, tex["slime"], slime, bpx, bpy, X0, Y0)
        # depth
        dep = self._water_depth
        dvals, _ = self._window_vals(gx, gy, gw, gh, lambda x, y, i: min(255, dep[i] * 70))
        for thr, amp, src in ((96, 70, (44, 80, 80, 120)), (150, 90, tex["deep"]),
                              (214, 90, (10, 28, 40, 205))):
            mask, px, py = self._mask(dvals, gx, gy, gw, gh, thr, amp, 1)
            if mask is not None:
                self._paint(surf, src, mask, px, py, X0, Y0)
        # lighter shallows along the shore, then a broken line of scum / foam
        for d, al, col in ((9, 62, (96, 142, 122)), (5, 84, (132, 158, 124)), (2, 96, (176, 172, 130))):
            shallow = _edge_band(body, d)
            shallow.fill((255, 255, 255, al), special_flags=pygame.BLEND_RGBA_MULT)
            self._paint(surf, col, shallow, bpx, bpy, X0, Y0)
        foam = _edge_band(body, 1)
        foam.blit(self._noise_at(255, bpx + 114, bpy + 38, bw, bh), (0, 0),
                  special_flags=pygame.BLEND_RGBA_MULT)
        _double(foam, 1)
        foam.fill((255, 255, 255, 210), special_flags=pygame.BLEND_RGBA_MULT)
        self._paint(surf, tex["foam"], foam, bpx, bpy, X0, Y0)

    # -- mountains -------------------------------------------------------
    def _mountain_layers(self, ex, ey, ew, eh):
        """Terrace masks of the mountains in the extruded window.

        Returns ``(layers, relief)``.  ``layers`` is a list of
        ``(h0, h1, half_mask, full_mask, px, py)`` ascending, where h0/h1 are
        the screen heights (px) of a terrace's bottom/top.  ``relief`` is
        ``(lit, dark, rx, ry)``: full-res per-pixel emboss lighting of the
        rocky surface (grey in RGB) positioned at world (rx, ry), or None.
        """
        tiles = self.map.tiles
        heights = self.map.heights
        vals0, any_on = self._window_vals(
            ex, ey, ew, eh, lambda x, y, i: 255 if tiles[i] == MOUNTAIN else 0)
        if not any_on:
            return [], None
        maxh = 0.0
        for y in range(max(0, ey), min(self.h, ey + eh)):
            row = y * self.w
            for x in range(max(0, ex), min(self.w, ex + ew)):
                if tiles[row + x] == MOUNTAIN:
                    maxh = max(maxh, heights[row + x])
        out = []
        for k in range(1, len(MOUNTAIN_LEVELS)):
            z0, z1 = MOUNTAIN_LEVELS[k - 1], MOUNTAIN_LEVELS[k]
            if k > 1 and z0 + 4.0 > maxh:
                break
            if k == 1:
                vals = vals0
            else:
                zc = z0 + 3.0

                def fn(x, y, i, zc=zc):
                    if tiles[i] != MOUNTAIN:
                        return 0
                    return max(0, min(255, int(128 + (heights[i] - zc) * 20)))
                vals, on = self._window_vals(ex, ey, ew, eh, fn)
                if not on:
                    break
            half, px, py = self._mask(vals, ex, ey, ew, eh, 124, 120 if k == 1 else 100, 3)
            if half is None:
                break
            h0 = 2 * int(round(z0 * HEIGHT_SCALE / 2))
            h1 = 2 * int(round(z1 * HEIGHT_SCALE / 2))
            out.append((h0, h1, half, self._full(half), px, py))
        return out, self._relief(ex, ey, ew, eh, out)

    def _relief(self, ex, ey, ew, eh, layers):
        """Emboss lighting of a rugged height field over the mountains.

        The height field is the smooth massif + every terrace mask (so terrace
        edges get a lit north-west lip and a shaded south-east edge) + noise.
        """
        tiles = self.map.tiles
        heights = self.map.heights
        vals, _ = self._window_vals(
            ex, ey, ew, eh,
            lambda x, y, i: min(74, int(heights[i])) if tiles[i] == MOUNTAIN else 0)
        H = _upscale(_gray_surface(vals, ew, eh), HALF)
        w, h = H.get_size()
        rx, ry = ex * TILE + HALF, ey * TILE + HALF
        for (h0, h1, half, full, px, py) in layers:
            step = half.copy()
            step.fill((24, 24, 24, 24), special_flags=pygame.BLEND_RGBA_MULT)
            H.blit(step, ((px - rx) // 2, (py - ry) // 2), special_flags=pygame.BLEND_RGBA_ADD)
        # rocky detail: two octaves of noise on top of the smooth massif
        H.blit(self._noise_at(60, rx, ry, w, h), (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
        H.blit(self._noise_at(36, rx * 3 + 77, ry * 3 + 31, w, h), (0, 0),
               special_flags=pygame.BLEND_RGBA_ADD)
        # NW neighbour heights
        nw = pygame.Surface((w, h), pygame.SRCALPHA)
        nw.blit(H, (1, 1), special_flags=pygame.BLEND_RGBA_ADD)
        lit = H.copy()
        lit.blit(nw, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)   # rises towards SE: faces light
        nw.blit(H, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)     # rises towards NW: in shade
        _double(lit, 2)
        _double(nw, 3)
        # large scale slope lighting of the massif (per tile, smooth)
        ml, md = self._mtn_lit, self._mtn_dark
        mv, _ = self._window_vals(ex, ey, ew, eh, lambda x, y, i: ml[i])
        lit.blit(_upscale(_gray_surface(mv, ew, eh), HALF), (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
        mv, _ = self._window_vals(ex, ey, ew, eh, lambda x, y, i: md[i])
        nw.blit(_upscale(_gray_surface(mv, ew, eh), HALF), (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
        lit.fill((235, 215, 185, 255), special_flags=pygame.BLEND_RGBA_MULT)
        nw.fill((175, 178, 186, 255), special_flags=pygame.BLEND_RGBA_MULT)
        return _upscale(lit, 2), _upscale(nw, 2), rx, ry

    def _draw_mountains(self, surf, mountains, X0, Y0) -> None:
        """Stacked terraces: extruded cliff walls and relief-lit tops.

        Must run after :meth:`_draw_shadows` (the full masks are consumed).
        """
        layers, relief = mountains
        tex = self.tex
        for k, (h0, h1, half, full, px, py) in enumerate(layers):
            d = h1 - h0
            sx, sy = px - X0, py - Y0 - h1
            # cliff wall: the mask extruded upwards (the visible south face)
            wall = self._texturize(tex["mface"], self._full(_extrude_up(half, d // 2)), px, py - d)
            surf.blit(wall, (sx, sy))
            # terrace top: rock texture, relief lighting, brighter the higher it is
            top = self._texturize(tex["mtop"], full, px, py)  # consumes the mask
            lift = 0.80 + 0.30 * min(1.0, (h1 - MOUNTAIN_LEVELS[1] * HEIGHT_SCALE) / 36.0)
            mul = min(255, int(255 * lift))
            top.fill((mul, mul, mul, 255), special_flags=pygame.BLEND_RGB_MULT)
            if lift > 1.0:
                a = int((lift - 1.0) * 200)
                top.fill((a, a, a, 0), special_flags=pygame.BLEND_RGB_ADD)
            if relief is not None:
                lit, dark, rx, ry = relief
                top.blit(lit, (rx - px, ry - py), special_flags=pygame.BLEND_RGB_ADD)
                top.blit(dark, (rx - px, ry - py), special_flags=pygame.BLEND_RGB_SUB)
            surf.blit(top, (sx, sy))

    # -- shadows ---------------------------------------------------------
    def _draw_shadows(self, surf, ruins, mountains, X0, Y0, cw, chh, lms=()) -> None:
        """Soft cast shadows of mountains, ruins and landmark scenery (union,
        then one blend)."""
        layers = mountains[0]
        if not ruins and not layers and not lms:
            return
        sh = pygame.Surface((cw, chh), pygame.SRCALPHA)
        for (h0, h1, half, full, px, py) in layers:
            z = h1 / HEIGHT_SCALE
            sh.blit(full, (px - X0 + int(z * SHADOW_DX), py - Y0 + int(z * SHADOW_DY)),
                    special_flags=pygame.BLEND_RGBA_MAX)
        for r in ruins:
            for (bx, by, bw, bd, hz) in self._ruin_boxes(r):
                x0, y0 = r.tx * TILE + bx - X0, r.ty * TILE + by - Y0
                pts = [(x0, y0), (x0 + bw, y0), (x0 + bw, y0 + bd), (x0, y0 + bd)]
                dx, dy = hz * SHADOW_DX, hz * SHADOW_DY
                hull = _convex_hull(pts + [(x + dx, y + dy) for x, y in pts])
                pygame.draw.polygon(sh, (255, 255, 255, 255), hull)
        for lm in lms:
            _s, _a, mask, (sx, sy) = self._landmark_sprite(lm)
            if mask is not None:
                sh.blit(mask, (lm.tx * TILE + sx - X0, lm.ty * TILE + sy - Y0),
                        special_flags=pygame.BLEND_RGBA_MAX)
        sh.fill((0, 0, 0, SHADOW_ALPHA), special_flags=pygame.BLEND_RGBA_MULT)
        surf.blit(sh, (0, 0))

    # ------------------------------------------------------------------
    # ruins
    # ------------------------------------------------------------------
    def _ruin_boxes(self, r: Ruin):
        """Boxes (x, y, w, d, height) of a ruin in px relative to its tile rect."""
        cache = getattr(self, "_ruin_box_cache", None)
        if cache is None:
            cache = self._ruin_box_cache = {}
        key = id(r)
        if key in cache:
            return cache[key]
        rng = random.Random(r.style)
        W, D = r.w * TILE, r.h * TILE
        ix = rng.randint(2, 5)
        iy = rng.randint(2, 5)
        bx0, by0, bw, bd = ix, iy, W - 2 * ix, D - 2 * iy
        boxes = []
        # split into columns of varying (broken) height
        ncol = max(1, min(4, int(bw / rng.uniform(18, 30))))
        cuts = sorted(rng.uniform(0.25, 0.75) * bw for _ in range(ncol - 1))
        edges = [0.0] + cuts + [float(bw)]
        tall = r.height
        for i in range(len(edges) - 1):
            cx0, cx1 = bx0 + edges[i], bx0 + edges[i + 1]
            f = 1.0
            if rng.random() < 0.3 + r.damage * 0.5:
                f = rng.uniform(0.3, 0.75)
            hz = max(10.0, tall * f * rng.uniform(0.85, 1.0))
            # optional lower front annex (depth split)
            if r.h >= 2 and rng.random() < 0.4:
                split = rng.uniform(0.45, 0.65) * bd
                boxes.append((cx0, by0, cx1 - cx0, split, hz))
                boxes.append((cx0, by0 + split, cx1 - cx0, bd - split, max(8.0, hz * rng.uniform(0.3, 0.6))))
            else:
                boxes.append((cx0, by0, cx1 - cx0, bd, hz))
        boxes.sort(key=lambda b: b[1] + b[3])
        cache[key] = boxes
        return boxes

    def _ruin_sprite(self, r: Ruin):
        """Pre-rendered extruded ruin: (surface, offset from the tile rect top-left).

        Each box of the ruin is drawn as a lit roof slab with a parapet rim and
        a shaded south wall with rows of broken windows; collapsed parts get a
        jagged top edge, exposed rusty girders and rubble; soot and scorch
        marks are multiplied over the result.
        """
        key = id(r)
        hit = self._ruin_cache.get(key)
        if hit:
            return hit
        rng = random.Random(r.style ^ 0x5A5A5A)
        s = HEIGHT_SCALE
        W, D = r.w * TILE, r.h * TILE
        top_pad = int(r.height * s) + 14
        surf = pygame.Surface((W + 8, D + top_pad + 4), pygame.SRCALPHA)
        oy = top_pad  # canvas y of ground y=0
        ox = 4
        palettes = [  # (wall, roof)
            ((150, 144, 134), (146, 140, 130)), ((172, 152, 120), (158, 144, 120)),
            ((150, 100, 80), (128, 118, 106)), ((128, 126, 120), (136, 132, 124)),
            ((160, 152, 130), (150, 142, 124)), ((138, 128, 112), (140, 130, 114))]
        wall, roof_c = rng.choice(palettes)
        roof_c = _scale_color(roof_c, 0.9)
        wall_c = _scale_color(wall, _side_shade(0, 1) * 0.95)
        boxes = self._ruin_boxes(r)
        tall = r.height
        for (bx, by, bw, bd, hz) in boxes:
            x0 = ox + bx
            x1 = ox + bx + bw
            ground = oy + by + bd
            ztop = hz * s
            broken = hz < tall * 0.8 or rng.random() < r.damage
            # jagged broken top edge, shared by the roof's south edge and the wall top
            n = max(2, int(bw / 5))
            jag = []
            for k in range(n + 1):
                drop = rng.uniform(0, 6 if broken else 1.0)
                if broken and 0 < k < n and rng.random() < 0.22:
                    drop += rng.uniform(4, 12)
                jag.append((x0 + bw * k / n, ground - ztop + drop))
            north = [(x0 + bw * k / n, oy + by - ztop + (rng.uniform(0, 4) if broken else 0))
                     for k in range(n, -1, -1)]
            roof = north + jag
            front = jag + [(x1, ground), (x0, ground)]
            # south wall
            pygame.draw.polygon(surf, wall_c, front)
            # floor slabs: faint horizontal bands
            floor_h = 9.0 * s
            fy = ground - floor_h
            while fy > ground - ztop + 3:
                pygame.draw.line(surf, _scale_color(wall_c, 0.86), (x0, fy), (x1 - 1, fy), 1)
                fy -= floor_h
            # windows: rows per floor
            fy = ground - floor_h * 0.35
            row = 0
            while fy - 4 > ground - ztop + 4:
                wx = x0 + 2 + rng.uniform(0, 2)
                while wx + 4 < x1 - 1:
                    k = min(n, int((wx - x0) / bw * n + 0.5))
                    if fy - 5 > jag[k][1] + 1:
                        roll = rng.random()
                        if row == 0 and roll < 0.2:     # doorway / shop front
                            pygame.draw.rect(surf, (16, 14, 13), (wx, fy - 5, 6, ground - fy + 5))
                        elif roll < 0.07:               # blown-out hole
                            pygame.draw.polygon(surf, (14, 12, 12), [
                                (wx - 1, fy - 6), (wx + 6, fy - 7), (wx + 7, fy + 1), (wx, fy + 2)])
                        elif roll < 0.10:               # something still burns inside
                            pygame.draw.rect(surf, (110, 52, 22), (wx, fy - 4, 3, 4))
                            pygame.draw.rect(surf, (210, 120, 40), (wx + 1, fy - 3, 1, 2))
                        elif roll < 0.88:
                            pygame.draw.rect(surf, (26, 23, 22), (wx, fy - 4, 3, 4))
                            pygame.draw.line(surf, _scale_color(wall_c, 1.2), (wx, fy), (wx + 2, fy))
                    wx += 6
                fy -= floor_h
                row += 1
            # vertical edges of the wall: lit left corner, dark right corner
            pygame.draw.line(surf, _scale_color(wall_c, 1.18), (x0, jag[0][1]), (x0, ground - 1), 1)
            pygame.draw.line(surf, _scale_color(wall_c, 0.62), (x1 - 1, jag[-1][1]), (x1 - 1, ground - 1), 1)
            # roof slab with a raised parapet rim
            pygame.draw.polygon(surf, roof_c, roof)
            inset = [(x0 + 3, oy + by - ztop + 4), (x1 - 3, oy + by - ztop + 4),
                     (x1 - 3, ground - ztop - 2), (x0 + 3, ground - ztop - 2)]
            if bw > 10 and bd > 10:
                pygame.draw.polygon(surf, _scale_color(roof_c, 0.82), inset)
                pygame.draw.line(surf, _scale_color(roof_c, 0.62), inset[0], inset[1], 1)
                pygame.draw.line(surf, _scale_color(roof_c, 0.62), inset[0], inset[3], 1)
            pygame.draw.lines(surf, _scale_color(roof_c, 1.25), False, north, 1)
            pygame.draw.line(surf, _scale_color(roof_c, 1.25), north[-1], (x0, jag[0][1]), 1)
            # the lip where roof meets wall catches the light
            pygame.draw.lines(surf, _scale_color(roof_c, 1.12), False, jag, 1)
            pygame.draw.lines(surf, _scale_color(wall_c, 0.7), False, [(x, y + 1) for x, y in jag], 1)
            # collapsed roof: a dark hole into the gutted interior
            if broken and bw > 14 and bd > 14 and rng.random() < 0.7:
                hx = rng.uniform(x0 + 4, x1 - 12)
                hy = rng.uniform(oy + by - ztop + 5, ground - ztop - 10)
                hw, hh = rng.uniform(6, min(18, x1 - hx - 3)), rng.uniform(4, 9)
                pts = [(hx, hy), (hx + hw * 0.6, hy - 1), (hx + hw, hy + hh * 0.3),
                       (hx + hw * 0.8, hy + hh), (hx + hw * 0.2, hy + hh * 0.9)]
                pygame.draw.polygon(surf, (30, 26, 24), pts)
                pygame.draw.line(surf, _scale_color(wall_c, 0.9), pts[3], pts[4], 2)
            # roof debris
            for _ in range(int(bw * bd / 200) + 1):
                rx = rng.uniform(x0 + 4, x1 - 4)
                ry = rng.uniform(oy + by - ztop + 4, ground - ztop - 3)
                _pebble(surf, int(rx), int(ry), rng.randint(1, 2), 1, _scale_color(roof_c, 0.95))
            # soot streaks running down the wall from windows
            for _ in range(int(bw / 8)):
                sx = rng.uniform(x0 + 2, x1 - 3)
                sy0 = rng.uniform(ground - ztop + 4, ground - 8)
                streak = pygame.Surface((2, max(1, int(ground - sy0))), pygame.SRCALPHA)
                streak.fill((20, 16, 14, rng.randint(25, 55)))
                surf.blit(streak, (sx, sy0))
            # exposed girders where the building collapsed
            if hz < tall * 0.8:
                gcol = (92, 56, 40)
                for _ in range(rng.randint(2, 4)):
                    gx = rng.uniform(x0 + 3, x1 - 3)
                    gy = rng.uniform(oy + by - ztop + 3, ground - ztop)
                    up = rng.uniform(0.3, 1.0) * (tall - hz) * s
                    tip = (gx + rng.uniform(-4, 4), gy - up)
                    pygame.draw.line(surf, (40, 26, 20), (gx + 1, gy), (tip[0] + 1, tip[1]), 2)
                    pygame.draw.line(surf, gcol, (gx, gy), tip, 2)
                    pygame.draw.line(surf, (160, 104, 70), (gx - 1, gy), (tip[0] - 1, tip[1]), 1)
                if rng.random() < 0.6:
                    gy = oy + by - ztop - rng.uniform(4, 10)
                    gx0 = rng.uniform(x0, x0 + bw * 0.4)
                    pygame.draw.line(surf, gcol, (gx0, gy), (gx0 + rng.uniform(8, 18), gy + rng.uniform(-3, 3)), 2)
        # concrete grain, ambient occlusion at the base
        grain = _grain(rng, surf.get_width(), surf.get_height(), 214, 255)
        surf.blit(grain, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        ao = pygame.Surface((W + 8, 8), pygame.SRCALPHA)
        for k in range(8):
            v = 150 + k * 13
            pygame.draw.line(ao, (v, v, v, 255), (0, k), (W + 8, k))
        for (bx, by, bw, bd, hz) in boxes:
            g = oy + by + bd
            surf.blit(ao, (ox + bx, g - 8), area=pygame.Rect(0, 0, bw, 8),
                      special_flags=pygame.BLEND_RGB_MULT)
        # scorch marks (multiply only colour, transparency untouched)
        for _ in range(rng.randint(1, 2) + int(r.damage * 2)):
            rad = rng.randint(6, 13)
            sc = pygame.Surface((rad * 2 + 2, rad * 2 + 2), pygame.SRCALPHA)
            sc.fill((255, 255, 255, 255))
            for rr in range(rad, 0, -1):
                v = int(255 - 190 * (1 - rr / rad) ** 0.8)
                pygame.draw.circle(sc, (v, v, v, 255), (rad + 1, rad + 1), rr)
            bx, by, bw, bd, hz = rng.choice(boxes)
            px = ox + bx + rng.uniform(0, bw)
            py = oy + by + bd - rng.uniform(0, hz * s)
            surf.blit(sc, (px - rad, py - rad), special_flags=pygame.BLEND_RGB_MULT)
        result = (surf, (-ox, -oy))
        self._ruin_cache[key] = result
        return result

    # ------------------------------------------------------------------
    # old-world landmarks and railways (generator 4, ARCHITECTURE.md section 46)
    # ------------------------------------------------------------------
    #: painted landmark ground: slab seams, slab rim, white / yellow paint
    LM_SEAM = (92, 88, 82)
    LM_EDGE = (176, 170, 158)
    LM_PAINT = (226, 222, 204)
    LM_YELLOW = (220, 180, 44)
    LM_RED = (176, 48, 38)
    #: railway: ballast bed (edge, fill), sleepers, steel, the steel's shadow
    RAIL_EDGE = (86, 78, 68)
    RAIL_BED = (122, 112, 98)
    RAIL_TIE = (76, 58, 44)
    RAIL_STEEL = (186, 186, 180)
    RAIL_DARK = (50, 48, 46)
    #: radiation tint at a plant's centre (multiplied: a dead yellow-green)
    RAD_TINT = (214, 236, 150)

    def _init_landmarks(self) -> None:
        """Masks and caches of the map's landmarks and railways: ``_lm_mask``
        (1 inside a compound rect), ``_lm_keep`` (rect + its ring: no
        decals), ``_rail`` (the railway mask, None without rails) and the
        smoothed railway polylines ``_rail_lines``."""
        m = self.map
        w, h = self.w, self.h
        self._lms = list(getattr(m, "landmarks", None) or ())
        self._lm_sprites: Dict[tuple, tuple] = {}
        self._rad_tints: Dict[int, pygame.Surface] = {}
        self._slab_tex: Optional[pygame.Surface] = None
        self._lm_mask: Optional[bytearray] = None
        self._lm_keep: Optional[bytearray] = None
        if self._lms:
            mask = bytearray(w * h)
            keep = bytearray(w * h)
            for lm in self._lms:
                for y in range(lm.ty, lm.ty + lm.h):
                    mask[y * w + lm.tx:y * w + lm.tx + lm.w] = b"\x01" * lm.w
                x0, x1 = max(0, lm.tx - 1), min(w, lm.tx + lm.w + 1)
                for y in range(max(0, lm.ty - 1), min(h, lm.ty + lm.h + 1)):
                    keep[y * w + x0:y * w + x1] = b"\x01" * (x1 - x0)
            self._lm_mask, self._lm_keep = mask, keep
        rail = getattr(m, "rail", None)
        self._rail = rail if rail is not None and rail.find(1) >= 0 else None
        self._rail_lines = []
        if self._rail is not None:
            for run in getattr(m, "rails", None) or ():
                if len(run) >= 2:
                    self._rail_lines.append(self._rail_line(run))

    @staticmethod
    def _rail_line(run) -> tuple:
        """A railway run (4-connected tiles) as a smooth px polyline: a
        moving average over 5 tiles turns the staircase of a diagonal track
        into a straight line (the ends stay on their tiles).  Returns
        ``(points, bbox)``."""
        pts = [((x + 0.5) * TILE, (y + 0.5) * TILE) for x, y in run]
        n = len(pts)
        # (section 128) a stretch laid from tile to tile is exactly straight, whatever its slope
        run, i = [tuple(p) for p in run], 0
        while i < n - 5:
            j = next((j for j in range(n - 1, i + 4, -1)
                      if abs(run[j][0] - run[i][0]) + abs(run[j][1] - run[i][1]) == j - i
                      and (tile_line(run[i], run[j]) == run[i:j + 1]
                           or tile_line(run[j], run[i])[::-1] == run[i:j + 1])), i + 1)
            if j > i + 1:
                (ax, ay), (bx, by) = pts[i], pts[j]
                for k in range(i, j + 1):
                    f = (k - i) / (j - i)
                    pts[k] = (ax + (bx - ax) * f, ay + (by - ay) * f)
            i = j
        out = []
        for i in range(n):
            k = min(i, n - 1 - i, 2)
            seg = pts[i - k:i + k + 1]
            out.append((sum(p[0] for p in seg) / len(seg), sum(p[1] for p in seg) / len(seg)))
        xs = [p[0] for p in out]
        ys = [p[1] for p in out]
        bbox = pygame.Rect(int(min(xs)) - TILE, int(min(ys)) - TILE,
                           int(max(xs) - min(xs)) + 2 * TILE, int(max(ys) - min(ys)) + 2 * TILE)
        return out, bbox

    def _slab_texture(self) -> pygame.Surface:
        """The asphalt texture lightened into weathered concrete."""
        if self._slab_tex is None:
            s = self.tex[ROAD].copy()
            s.fill((30, 29, 26), special_flags=pygame.BLEND_RGB_ADD)
            self._slab_tex = s
        return self._slab_tex

    def _lm_slab(self, surf, r, X0: int, Y0: int, tex=None, seams: int = TILE) -> pygame.Rect:
        """A crisp concrete slab over tile rect ``r`` (seams every ``seams`` px
        on the world grid, a light rim).  Returns its chunk-local px rect."""
        x, y, w, h = r
        rect = pygame.Rect(x * TILE - X0, y * TILE - Y0, w * TILE, h * TILE)
        if not rect.colliderect(surf.get_rect()):
            return rect
        surf.blit(_tiled(tex or self._slab_texture(), x * TILE, y * TILE, w * TILE, h * TILE),
                  rect.topleft)
        if seams:
            for k in range(seams, w * TILE, seams):
                pygame.draw.line(surf, self.LM_SEAM, (rect.x + k, rect.y), (rect.x + k, rect.bottom - 1))
            for k in range(seams, h * TILE, seams):
                pygame.draw.line(surf, self.LM_SEAM, (rect.x, rect.y + k), (rect.right - 1, rect.y + k))
        pygame.draw.rect(surf, self.LM_EDGE, rect, 1)
        return rect

    def _draw_landmark_ground(self, surf, X0: int, Y0: int, cw: int, chh: int) -> None:
        """Paint the landmarks' ground: concrete slabs under the core, the
        scenery and the pads, then the markings (runway, helipad, parking
        bays, platform edge, hazard stripes, the plant's fence), then the
        railways over everything (level crossings)."""
        win = pygame.Rect(X0 - TILE, Y0 - TILE, cw + 2 * TILE, chh + 2 * TILE)
        for lm in self._lms:
            if not win.colliderect((lm.tx * TILE, lm.ty * TILE, lm.w * TILE, lm.h * TILE)):
                continue
            kind = lm.kind
            runway = max(lm.pads, key=lambda r: r[2] * r[3]) if kind == "airport" else None
            for r in [lm.site] + [b for b in lm.blocks if not (kind == "military" and b[2] == b[3] == 1)]:
                self._lm_slab(surf, r, X0, Y0)
            for r in lm.pads:
                if r is runway:
                    self._lm_slab(surf, r, X0, Y0, tex=self.tex[ROAD], seams=0)
                    self._runway_marks(surf, r, X0, Y0)
                else:
                    self._lm_slab(surf, r, X0, Y0, seams=2 * TILE if kind == "airport" else TILE)
            getattr(self, "_marks_" + kind, lambda *a: None)(surf, lm, X0, Y0)
        self._draw_rails(surf, X0, Y0, cw, chh)

    def _runway_marks(self, surf, r, X0: int, Y0: int) -> None:
        x, y, w, h = r
        px, py, pw, ph = x * TILE - X0, y * TILE - Y0, w * TILE, h * TILE
        paint = self.LM_PAINT
        if pw >= ph:
            cy = py + ph // 2
            for k in range(px + 3 * TILE, px + pw - 3 * TILE, 30):
                pygame.draw.rect(surf, paint, (k, cy - 1, 16, 3))
            for end in (px + 6, px + pw - 26):
                for j in range(5, ph - 8, 9):
                    pygame.draw.rect(surf, paint, (end, py + j, 20, 4))
            pygame.draw.line(surf, paint, (px + 2, py + 3), (px + pw - 3, py + 3))
            pygame.draw.line(surf, paint, (px + 2, py + ph - 4), (px + pw - 3, py + ph - 4))
        else:
            cx = px + pw // 2
            for k in range(py + 3 * TILE, py + ph - 3 * TILE, 30):
                pygame.draw.rect(surf, paint, (cx - 1, k, 3, 16))
            for end in (py + 6, py + ph - 26):
                for j in range(5, pw - 8, 9):
                    pygame.draw.rect(surf, paint, (px + j, end, 4, 20))
            pygame.draw.line(surf, paint, (px + 3, py + 2), (px + 3, py + ph - 3))
            pygame.draw.line(surf, paint, (px + pw - 4, py + 2), (px + pw - 4, py + ph - 3))

    def _marks_airport(self, surf, lm, X0: int, Y0: int) -> None:
        """Yellow taxi line along the apron and a parking cross at its spot."""
        runway = max(lm.pads, key=lambda r: r[2] * r[3])
        for (x, y, w, h) in lm.pads:
            if (x, y, w, h) == runway:
                continue
            if w >= h:
                ly = (y + h / 2.0) * TILE - Y0
                for k in range(int(x * TILE - X0) + 6, int((x + w) * TILE - X0) - 6, 14):
                    pygame.draw.line(surf, self.LM_YELLOW, (k, ly), (k + 8, ly), 2)
        sp = lm.spots.get("apron")
        if sp is not None:
            cx, cy = sp[0] * TILE + 16 - X0, sp[1] * TILE + 16 - Y0
            pygame.draw.rect(surf, self.LM_YELLOW, (cx - 15, cy - 15, 30, 30), 2)

    def _helipad(self, surf, cx: int, cy: int, r: int) -> None:
        pygame.draw.circle(surf, self.LM_PAINT, (cx, cy), r, 2)
        pygame.draw.line(surf, self.LM_PAINT, (cx - 5, cy - 6), (cx - 5, cy + 6), 2)
        pygame.draw.line(surf, self.LM_PAINT, (cx + 4, cy - 6), (cx + 4, cy + 6), 2)
        pygame.draw.line(surf, self.LM_PAINT, (cx - 5, cy), (cx + 4, cy), 2)

    def _marks_military(self, surf, lm, X0: int, Y0: int) -> None:
        sp = lm.spots.get("helipad")
        if sp is not None:
            self._helipad(surf, sp[0] * TILE + 16 - X0, sp[1] * TILE + 16 - Y0, 14)
        # parade-ground stripes along the motor pool
        for (x, y, w, h) in lm.pads:
            if w >= 3 and h >= 3:
                for k in range(1, w):
                    bx = (x + k) * TILE - X0
                    pygame.draw.line(surf, self.LM_YELLOW, (bx, y * TILE - Y0 + 4),
                                     (bx, y * TILE - Y0 + 14), 2)

    def _marks_hospital(self, surf, lm, X0: int, Y0: int) -> None:
        for (x, y, w, h) in lm.pads:
            top = y * TILE - Y0
            for k in range(0, w * 2 + 1):
                bx = x * TILE - X0 + 4 + k * 15
                if bx > (x + w) * TILE - X0 - 3:
                    break
                pygame.draw.line(surf, self.LM_PAINT, (bx, top + 3), (bx, top + 24), 2)
        sp = lm.spots.get("bay")
        if sp is not None:
            cx, cy = sp[0] * TILE + 16 - X0, sp[1] * TILE + 16 - Y0
            pygame.draw.rect(surf, self.LM_YELLOW, (cx - 13, cy - 11, 26, 22), 2)
            pygame.draw.rect(surf, self.LM_RED, (cx - 6, cy - 2, 12, 4))
            pygame.draw.rect(surf, self.LM_RED, (cx - 2, cy - 6, 4, 12))

    def _marks_station(self, surf, lm, X0: int, Y0: int) -> None:
        """Yellow safety line along the platform's track side."""
        rail = self._rail
        n = self.w
        for (x, y, w, h) in lm.pads:
            if w >= h:          # a platform along an east-west track
                for side, yy in ((1, y + h), (-1, y - 1)):
                    if 0 <= yy < self.h and rail is not None and rail[yy * n + x + w // 2]:
                        ly = ((y + h) * TILE - 5 if side > 0 else y * TILE + 4) - Y0
                        pygame.draw.line(surf, self.LM_YELLOW, (x * TILE - X0 + 2, ly),
                                         ((x + w) * TILE - X0 - 3, ly), 3)
            else:
                for side, xx in ((1, x + w), (-1, x - 1)):
                    if 0 <= xx < n and rail is not None and rail[(y + h // 2) * n + xx]:
                        lx = ((x + w) * TILE - 5 if side > 0 else x * TILE + 4) - X0
                        pygame.draw.line(surf, self.LM_YELLOW, (lx, y * TILE - Y0 + 2),
                                         (lx, (y + h) * TILE - Y0 - 3), 3)

    def _marks_nuclear(self, surf, lm, X0: int, Y0: int) -> None:
        """Hazard stripes round the fuel store (the uranium spot) and a
        broken chain-link fence round the compound."""
        sp = lm.spots.get("uranium")
        for (x, y, w, h) in lm.pads:
            if sp is None or not (x <= sp[0] < x + w and y <= sp[1] < y + h):
                continue
            r = pygame.Rect(x * TILE - X0, y * TILE - Y0, w * TILE, h * TILE)
            old = surf.get_clip()
            for band in (pygame.Rect(r.x, r.y, r.w, 6), pygame.Rect(r.x, r.bottom - 6, r.w, 6),
                         pygame.Rect(r.x, r.y, 6, r.h), pygame.Rect(r.right - 6, r.y, 6, r.h)):
                surf.set_clip(band.clip(old) if old else band)
                surf.fill(self.LM_YELLOW, band)
                for k in range(-r.h, r.w + r.h, 12):
                    pygame.draw.line(surf, (30, 28, 24), (r.x + k, r.y), (r.x + k + r.h, r.bottom), 4)
            surf.set_clip(old)
        rng = random.Random(lm.style)
        x0, y0 = lm.tx * TILE - X0 + 3, lm.ty * TILE - Y0 + 3
        x1, y1 = (lm.tx + lm.w) * TILE - X0 - 4, (lm.ty + lm.h) * TILE - Y0 - 4
        for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)),
                     ((x0, y1), (x0, y0))):
            L = max(1.0, math.hypot(b[0] - a[0], b[1] - a[1]))
            ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            d = 0.0
            while d < L:
                seg = min(L, d + 16.0)
                if rng.random() > 0.18:          # a torn-down stretch now and then
                    p = (a[0] + ux * d, a[1] + uy * d)
                    q = (a[0] + ux * seg, a[1] + uy * seg)
                    pygame.draw.line(surf, (70, 70, 66), (p[0] + 1, p[1] + 1), (q[0] + 1, q[1] + 1), 1)
                    pygame.draw.line(surf, (150, 150, 144), p, q, 1)
                    pygame.draw.circle(surf, (60, 58, 54), (int(p[0]), int(p[1])), 2)
                d = seg

    def _draw_rails(self, surf, X0: int, Y0: int, cw: int, chh: int) -> None:
        """Railways (``GameMap.rails``) over the ground: a ballast bed,
        sleepers every 6.5 px and two steel rails with a dark offset; a buffer
        stop where a run ends."""
        if not self._rail_lines:
            return
        win = pygame.Rect(X0 - TILE, Y0 - TILE, cw + 2 * TILE, chh + 2 * TILE)
        lwin = win.move(-X0, -Y0)
        for pts, bbox in self._rail_lines:
            if not win.colliderect(bbox):
                continue
            if all(x == pts[0][0] for x, _y in pts) or all(y == pts[0][1] for _x, y in pts):
                self._draw_rail(surf, [(x - X0, y - Y0) for x, y in pts], lwin, 1)
                continue
            # at an angle: drawn larger and scaled down, so its edges are smooth
            box = bbox.move(-X0, -Y0).clip(pygame.Rect(-TILE, -TILE, cw + 2 * TILE, chh + 2 * TILE))
            if not box.w or not box.h:
                continue
            k = SMOOTH
            big = pygame.Surface((box.w * k, box.h * k), pygame.SRCALPHA)
            big.fill((*self.RAIL_EDGE, 0))
            self._draw_rail(big, [((x - X0 - box.x) * k, (y - Y0 - box.y) * k) for x, y in pts],
                            big.get_rect().inflate(2 * TILE * k, 2 * TILE * k), k)
            surf.blit(pygame.transform.smoothscale(big, box.size), box)

    def _draw_rail(self, surf, loc, lwin, k: int) -> None:
        """One track through ``loc`` (px of ``surf``, which is ``k`` times as large)."""
        def stroke(col, a, b, wd):
            if k == 1:
                pygame.draw.line(surf, col, a, b, wd)
                return
            dx, dy = b[0] - a[0], b[1] - a[1]   # (pygame's wide lines get thinner at an angle)
            f = wd / 2.0 / (math.hypot(dx, dy) or 1.0)
            vx, vy = -dy * f, dx * f
            pygame.draw.polygon(surf, col, [(a[0] + vx, a[1] + vy), (b[0] + vx, b[1] + vy),
                                            (b[0] - vx, b[1] - vy), (a[0] - vx, a[1] - vy)])

        def strokes(col, pts, wd):
            if k == 1:
                pygame.draw.lines(surf, col, False, pts, wd)
                return
            for a, b in zip(pts, pts[1:]):
                stroke(col, a, b, wd)
                pygame.draw.circle(surf, col, b, wd / 2.0)
        for col, wd in ((self.RAIL_EDGE, 22 * k), (self.RAIL_BED, 17 * k)):
            strokes(col, loc, wd)
            for p in loc:
                pygame.draw.circle(surf, col, (int(p[0]), int(p[1])), wd // 2)
        # sleepers along the line
        acc = 0.0
        normals = []
        n = len(loc)
        for i in range(n):
            a, b = loc[max(0, i - 1)], loc[min(n - 1, i + 1)]
            dx, dy = b[0] - a[0], b[1] - a[1]
            d = math.hypot(dx, dy) or 1.0
            normals.append((-dy / d, dx / d))
        for i in range(n - 1):
            a, b = loc[i], loc[i + 1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy)
            if L <= 0:
                continue
            if not lwin.collidepoint(a) and not lwin.collidepoint(b):
                acc = (acc + L) % (6.5 * k)
                continue
            ux, uy = dx / L, dy / L
            nx, ny = -uy, ux
            t = (6.5 * k - acc) % (6.5 * k)
            while t < L:
                cx, cy = a[0] + ux * t, a[1] + uy * t
                stroke(self.RAIL_TIE, (cx - nx * 8 * k, cy - ny * 8 * k),
                                 (cx + nx * 8 * k, cy + ny * 8 * k), 3 * k)
                t += 6.5 * k
            acc = (acc + L) % (6.5 * k)
        for off in (-4.5, 4.5):
            line = [(p[0] + nn[0] * off * k, p[1] + nn[1] * off * k) for p, nn in zip(loc, normals)]
            strokes(self.RAIL_DARK, [(x + k, y + k) for x, y in line], 2 * k)
            strokes(self.RAIL_STEEL, line, 2 * k)
        # buffer stops at both ends
        for i, j in ((0, 1), (n - 1, n - 2)):
            p, q = loc[i], loc[j]
            dx, dy = p[0] - q[0], p[1] - q[1]
            d = math.hypot(dx, dy) or 1.0
            ux, uy = dx / d, dy / d
            nx, ny = -uy, ux
            c = (p[0] + ux * 6 * k, p[1] + uy * 6 * k)
            stroke((30, 26, 22), (c[0] - nx * 8 * k + k, c[1] - ny * 8 * k + k),
                             (c[0] + nx * 8 * k + k, c[1] + ny * 8 * k + k), 5 * k)
            stroke(self.LM_RED, (c[0] - nx * 8 * k, c[1] - ny * 8 * k),
                             (c[0] + nx * 8 * k, c[1] + ny * 8 * k), 4 * k)
            stroke(self.LM_PAINT, (c[0] - nx * 2 * k, c[1] - ny * 2 * k),
                             (c[0] + nx * 2 * k, c[1] + ny * 2 * k), 4 * k)

    def _rad_tint(self, R: int) -> pygame.Surface:
        """Cached radial multiply surface of radius ``R`` px: white at the
        rim, ``RAD_TINT`` at the centre."""
        s = self._rad_tints.get(R)
        if s is None:
            s = pygame.Surface((2 * R + 2, 2 * R + 2))
            s.fill((255, 255, 255))
            tr, tg, tb = self.RAD_TINT
            for rr in range(R, 0, -2):
                k = (1.0 - rr / R) ** 0.55
                pygame.draw.circle(s, (int(255 - (255 - tr) * k), int(255 - (255 - tg) * k),
                                       int(255 - (255 - tb) * k)), (R + 1, R + 1), rr)
            self._rad_tints[R] = s
        return s

    def _draw_radiation_tint(self, surf, X0: int, Y0: int, cw: int, chh: int) -> None:
        for lm in self._lms:
            if lm.radius <= 0:
                continue
            cx, cy = lm.centre_px()
            R = int(lm.radius * TILE)
            if (cx + R < X0 or cx - R > X0 + cw or cy + R < Y0 or cy - R > Y0 + chh):
                continue
            surf.blit(self._rad_tint(R), (int(cx) - R - 1 - X0, int(cy) - R - 1 - Y0),
                      special_flags=pygame.BLEND_RGB_MULT)

    def _landmark_sprite(self, lm) -> tuple:
        """Pre-rendered scenery of a compound (``models.landmark_scenery``):
        ``(sprite, anchor, shadow_mask, shadow_anchor)`` relative to the
        compound's top-left corner (sprite None: no scenery).  The shadow mask
        is white with the shadow's alpha (merged into the chunk's shadow
        layer).  Cached by kind, size, orientation and style."""
        key = (lm.kind, lm.w, lm.h, lm.orient, lm.style % 4)
        hit = self._lm_sprites.get(key)
        if hit is None:
            from . import models
            from .render3d import render, render_shadow
            blocks = [(x - lm.tx, y - lm.ty, w, h) for (x, y, w, h) in lm.blocks]
            mdl = models.landmark_scenery(lm.kind, lm.w, lm.h, blocks, lm.orient, lm.style % 4)
            if not mdl.parts:
                hit = (None, (0, 0), None, (0, 0))
            else:
                spr, anc = render(mdl, 0.0, None)
                mask, sanc = render_shadow(mdl, 0.0, alpha=255)
                mask.fill((255, 255, 255), special_flags=pygame.BLEND_RGB_ADD)
                hit = (spr, anc, mask, sanc)
            self._lm_sprites[key] = hit
        return hit

    # ------------------------------------------------------------------
    # minimap
    # ------------------------------------------------------------------
    def _build_minimap(self, size: int) -> pygame.Surface:
        w, h = self.w, self.h
        t = self.map.tiles
        heights = self.map.heights
        sm = self._shade_mult
        lv = self.map.levels if getattr(self.map, "has_levels", False) else None
        cols = ground_colors(self.map)
        r = bytearray(w * h)
        g = bytearray(w * h)
        b = bytearray(w * h)
        for i in range(w * h):
            tt = t[i]
            c = cols[i]
            k = sm[i] / 255.0 * 1.06
            if tt == MOUNTAIN:
                k = 0.75 + heights[i] / 64.0 * 0.55
            elif tt == WATER or tt == BRIDGE:
                k = 1.0 - min(4, self._water_depth[i]) * 0.07
            if self._has_shallow and self.map.shallow[i]:
                wc = MINIMAP_COLORS[WATER]      # section 67: a ford reads as water
                c = ((c[0] + 2 * wc[0]) // 3, (c[1] + 2 * wc[1]) // 3, (c[2] + 2 * wc[2]) // 3)
            if lv is not None and lv[i]:
                k = plateau_shade(k, tt, lv, i, w, h)
            r[i] = max(0, min(255, int(c[0] * k)))
            g[i] = max(0, min(255, int(c[1] * k)))
            b[i] = max(0, min(255, int(c[2] * k)))
        small = _rgb_surface(bytes(r), bytes(g), bytes(b), w, h)
        mm = pygame.transform.smoothscale(small, (size, size))
        sc = size / w
        for f in self.map.all_fields:
            if f.id in self._depleted:
                continue
            x = (sum(p[0] for p in f.tiles) / len(f.tiles) + 0.5) * sc
            y = (sum(p[1] for p in f.tiles) / len(f.tiles) + 0.5) * sc
            rad = max(2, int(round(sc * 1.6)))
            if getattr(f, "offshore", False):
                # section 48: a dark oil square with a rusty rim on the water
                from .preview import draw_offshore_field
                draw_offshore_field(mm, (x, y), rad)
                continue
            if getattr(f, "rich", False):
                from .preview import draw_rich_field
                draw_rich_field(mm, (x, y), rad)
                continue
            pygame.draw.circle(mm, (210, 180, 90), (x, y), rad + 1)
            pygame.draw.circle(mm, (10, 10, 10), (x, y), rad)
        if self._lms or self._rail_lines:
            from .preview import draw_landmarks     # (preview imports this module)
            draw_landmarks(mm, self.map, sc)
        return mm


_ALPHA_BYTE: Optional[int] = None

# explored + 2 * visible -> fog alpha
_FOG_TABLE = bytes([255, 140, 0, 0] + [0] * 252)
