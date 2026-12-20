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

from .mapgen import (BRIDGE, CLIFF, RAMP, DIRT, MOUNTAIN, OIL, ROAD, ROCK, RUBBLE, RUIN, SAND, WATER,
                     GameMap, Ruin)
from .settings import HEIGHT_SCALE, LIGHT_DIR, TILE

CHUNK = 512                 # chunk size in px (multiple of TILE)
CT = CHUNK // TILE          # tiles per chunk side
HALF = TILE // 2            # px per tile of the half-resolution masks
TEX = 512                   # period of the tileable ground textures
EXTRUDE_MARGIN = 3          # tiles south of a chunk whose features can rise into it
SHADOW_MARGIN = 2           # tiles north/west of a chunk whose shadows can fall into it
SHADOW_LEN = 0.55           # cast shadow length per px of height
SHADOW_ALPHA = 105
#: world z of the mountain terrace levels (first = the base cliff)
MOUNTAIN_LEVELS = (0.0, 26.0, 38.0, 50.0, 62.0, 74.0)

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
        self._ruin_cache: Dict[int, Tuple[pygame.Surface, Tuple[int, int]]] = {}
        self._depleted = {f.id for f in game_map.oil_fields if f.reserve <= 0}
        rng = random.Random((game_map.seed * 7919 + 17) & 0xFFFFFFFF)
        self._rng_seed = rng.randrange(1 << 30)
        self._tile_rand = rng.randbytes(self.w * self.h)
        self._noise_mosaics: Dict[int, pygame.Surface] = {}
        self._build_textures(rng)
        self._build_stamps(rng)
        self._compute_shading(rng)
        self._compute_water_depth()
        self._place_decals(random.Random(self._rng_seed))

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
            blurred = _blur121(codes.translate(_FOG_TABLE), ew, eh)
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
        fields = self.map.oil_fields
        if not 0 <= field_id < len(fields):
            return
        f = fields[field_id]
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
        for dx in (-TEX, 0, TEX):
            for dy in (-TEX, 0, TEX):
                sand.blit(rip, (dx, dy))
        _speckle(sand, rng, 500, [(120, 95, 70), (225, 205, 170), (150, 120, 90)], 1, (60, 140))
        tx[SAND] = sand
        # dry dirt: brown with darker blotches, small cracks and stones
        dirt = _texture(rng, (132, 106, 78), [(96, 185), (24, 205), (6, 225)], (205, 255))
        _crack_lines(dirt, rng, 60, (70, 52, 38), (170, 140, 110), (3, 9), 1, 120)
        _speckle(dirt, rng, 700, [(90, 70, 52), (165, 140, 110), (70, 58, 45)], 2, (80, 180))
        tx[DIRT] = dirt
        # rock: grey-brown slabs with fractures
        rock = _texture(rng, (138, 128, 112), [(80, 175), (20, 200), (5, 225)], (200, 255))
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
        face = _texture(rng, (92, 76, 62), [(48, 175), (12, 200)], (190, 255))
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
        # water: murky polluted green with oily sheen streaks
        water = _texture(rng, (64, 86, 70), [(96, 190), (24, 215)], (232, 255))
        streaks = pygame.Surface((TEX, TEX), pygame.SRCALPHA)
        for _ in range(220):
            x0, y0 = rng.uniform(0, TEX), rng.uniform(0, TEX)
            ln = rng.uniform(8, 30)
            col = rng.choice(((170, 190, 170, 34), (200, 210, 190, 26), (110, 150, 120, 40)))
            pygame.draw.line(streaks, col, (x0, y0), (x0 + ln, y0 + rng.uniform(-1, 1)), 1)
        for dx in (-TEX, 0, TEX):
            water.blit(streaks, (dx, 0))
        tx["water"] = water
        deep = _texture(rng, (34, 54, 50), [(96, 200), (24, 220)], (238, 255))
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
            "crater": [self._make_crater(rng, r) for r in (9, 12, 15, 19, 24)],
            "wreck": [self._make_wreck(rng) for _ in range(8)],
            "tree": [self._make_tree(rng) for _ in range(6)],
            "bush": [self._make_bush(rng) for _ in range(6)],
            "bones": [self._make_bones(rng) for _ in range(4)],
            "barrels": [self._make_barrels(rng) for _ in range(5)],
            "scorch": [(_radial(r, (12, 10, 8), 150, 1.2), (-r - 1, -r - 1)) for r in (14, 20, 28)],
        }

    # -- decal sprites (surface, anchor offset relative to the ground point) --
    def _make_crater(self, rng, r):
        size = r * 2 + 16
        s = pygame.Surface((size, size), pygame.SRCALPHA)
        c = size // 2
        s.blit(_radial(r + 7, (22, 18, 14), 140, 1.0), (c - r - 8, c - r - 8))
        # raised rim: lit NW, shaded SE
        pygame.draw.circle(s, (70, 58, 46, 170), (c + 1, c + 1), r)
        pygame.draw.circle(s, (176, 150, 116, 120), (c - 1, c - 1), r)
        pygame.draw.circle(s, (66, 54, 42, 235), (c, c), int(r * 0.8))
        # inner wall facing NW (south-east side) catches light
        pygame.draw.circle(s, (120, 100, 78, 200), (c + int(r * 0.18), c + int(r * 0.2)), int(r * 0.6))
        pygame.draw.circle(s, (40, 33, 27, 240), (c - int(r * 0.05), c - int(r * 0.05)), int(r * 0.45))
        for _ in range(int(r * 0.8)):
            a = rng.uniform(0, 2 * math.pi)
            d = rng.uniform(r * 0.95, r * 1.5)
            _pebble(s, int(c + math.cos(a) * d), int(c + math.sin(a) * d), rng.randint(1, 2), 1,
                    (130, 112, 90))
        return s, (-c, -c)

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

    def _make_tree(self, rng):
        """Dead, leafless tree with its shadow."""
        s = pygame.Surface((64, 64), pygame.SRCALPHA)
        bx, by = 26, 52
        hgt = rng.uniform(20, 30)
        segs = []

        def branch(x, y, z, ang, ln, width, depth):
            # (x, y) ground position, z height; ang: direction in the x/z plane-ish
            x2 = x + math.cos(ang) * ln * 0.55
            y2 = y + math.sin(ang * 1.3) * ln * 0.15
            z2 = z + abs(math.sin(ang)) * ln * 0.9 + ln * 0.25
            segs.append(((x, y, z), (x2, y2, z2), width))
            if depth > 0:
                for _ in range(rng.randint(2, 3)):
                    branch(x2, y2, z2, ang + rng.uniform(-0.8, 0.8), ln * rng.uniform(0.55, 0.75),
                           max(1, width - 1), depth - 1)
        branch(bx, by, 0, -math.pi / 2 + rng.uniform(-0.2, 0.2), hgt * 0.6, 3, 3)
        # fix the trunk to grow straight up
        (x, y, _), (x2, y2, z2), wdt = segs[0]
        segs[0] = ((bx, by, 0), (bx + rng.uniform(-2, 2), by, hgt * 0.55), 3)
        for (a, b, wdt) in segs:  # shadow on the ground
            pa = (a[0] + a[2] * SHADOW_DX * 1.4, a[1] + a[2] * SHADOW_DY * 1.4)
            pb = (b[0] + b[2] * SHADOW_DX * 1.4, b[1] + b[2] * SHADOW_DY * 1.4)
            pygame.draw.line(s, (0, 0, 0, 70), pa, pb, wdt)
        col = rng.choice(((82, 70, 58), (96, 84, 70), (70, 62, 56)))
        for (a, b, wdt) in segs:
            pa = (a[0], a[1] - a[2] * HEIGHT_SCALE)
            pb = (b[0], b[1] - b[2] * HEIGHT_SCALE)
            pygame.draw.line(s, col, pa, pb, wdt)
            if wdt > 1:
                pygame.draw.line(s, _scale_color(col, 1.35), (pa[0] - 1, pa[1]), (pb[0] - 1, pb[1]), 1)
        return s, (-bx, -by)

    def _make_bush(self, rng):
        s = pygame.Surface((30, 26), pygame.SRCALPHA)
        cx, cy = 15, 15
        pygame.draw.ellipse(s, (0, 0, 0, 60), (cx - 8, cy - 3, 20, 10))
        cols = ((112, 100, 62), (92, 84, 52), (134, 118, 76), (80, 66, 46))
        for _ in range(rng.randint(14, 22)):
            a = rng.uniform(math.pi, 2 * math.pi)
            ln = rng.uniform(4, 10)
            pygame.draw.line(s, rng.choice(cols), (cx + rng.uniform(-3, 3), cy),
                             (cx + math.cos(a) * ln, cy + math.sin(a) * ln * 0.8), 1)
        for _ in range(8):
            pygame.draw.circle(s, (*rng.choice(cols), 200),
                               (cx + rng.uniform(-6, 6), cy - rng.uniform(2, 8)), 1)
        return s, (-cx, -cy)

    def _make_bones(self, rng):
        s = pygame.Surface((30, 22), pygame.SRCALPHA)
        bone = (214, 206, 186)
        shade = (150, 140, 122)
        cx, cy = 12, 11
        # ribcage arcs
        for k in range(4):
            pygame.draw.arc(s, shade, (cx - 2 + k * 3, cy - 5, 8, 10), -1.2, 1.2, 1)
            pygame.draw.arc(s, bone, (cx - 3 + k * 3, cy - 6, 8, 10), -1.2, 1.2, 1)
        pygame.draw.line(s, bone, (cx - 2, cy), (cx + 13, cy), 1)
        # skull
        sx, sy = cx - 6, cy - 2
        pygame.draw.ellipse(s, shade, (sx - 3, sy - 2, 7, 6))
        pygame.draw.ellipse(s, bone, (sx - 4, sy - 3, 7, 6))
        pygame.draw.line(s, bone, (sx - 6, sy - 4), (sx - 3, sy - 2), 1)
        pygame.draw.line(s, bone, (sx + 1, sy - 4), (sx - 1, sy - 2), 1)
        s.set_at((sx - 2, sy - 1), (40, 34, 30, 255))
        s.set_at((sx, sy - 1), (40, 34, 30, 255))
        if rng.random() < 0.5:
            s = pygame.transform.flip(s, True, False)
        return s, (-cx, -cy)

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
                mult[y * w + x] = max(90, min(255, int(255 * min(1.0, lit))))
                add[y * w + x] = max(0, min(70, int((lit - 1.0) * 160)))
        self._shade_mult = bytes(mult)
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

        decals = []  # (kind, variant, world_x, world_y)
        for y in range(h):
            for x in range(w):
                tt = m.tiles[y * w + x]
                if tt in (WATER, BRIDGE, MOUNTAIN, RUIN, OIL) or near_start(x, y):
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
        decals.sort(key=lambda d: d[3])
        self._decals = decals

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
        tiles = self.map.tiles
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
              sharp: int) -> Tuple[Optional[pygame.Surface], int, int]:
        """Soft, noise-ragged alpha mask from tile values, cropped to content.

        The mask is built at *half* resolution (``HALF`` px per tile, cheap);
        use :meth:`_full` to get the full resolution version.  Returns
        ``(mask, px, py)`` where (px, py) is the world pixel of the mask's
        top-left pixel (a tile centre), or ``(None, 0, 0)`` when empty.
        All four channels hold the mask value until :meth:`_full` / :func:`_whiten`.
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
        if amp:
            m.blit(self._noise_at(amp, px, py, *m.get_size()), (0, 0),
                   special_flags=pygame.BLEND_RGBA_ADD)
        c = min(255, thr + amp // 2)
        m.fill((c, c, c, c), special_flags=pygame.BLEND_RGBA_SUB)
        _double(m, sharp)
        return m, px, py

    def _ground_relief(self, surf, half, px, py, X0, Y0) -> None:
        """Per-pixel emboss lighting of a noise height field inside a half-res mask."""
        w, h = half.get_size()
        H = pygame.Surface((w, h), pygame.SRCALPHA)
        H.blit(self._noise_at(120, px * 2 + 311, py * 2 + 97, w, h), (0, 0),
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

    def _build_chunk(self, cx: int, cy: int) -> pygame.Surface:
        X0, Y0 = cx * CHUNK, cy * CHUNK
        cw = min(CHUNK, self.px_w - X0)
        chh = min(CHUNK, self.px_h - Y0)
        surf = pygame.Surface((cw, chh))
        tx0, ty0 = X0 // TILE, Y0 // TILE
        tiles_w, tiles_h = cw // TILE, chh // TILE
        # ground window: chunk + 1 tile border
        gx, gy, gw, gh = tx0 - 1, ty0 - 1, tiles_w + 2, tiles_h + 2
        tiles = self.map.tiles

        def of(kinds):
            ks = set(kinds)
            return lambda x, y, i: 255 if tiles[i] in ks else 0

        # 1. ground textures, soft-blended (sand is the base everywhere)
        surf.blit(_tiled(self.tex[SAND], X0, Y0, cw, chh), (0, 0))
        for kinds, tex, thr, amp, sharp, blur in (
                ((DIRT, OIL), self.tex[DIRT], 112, 110, 2, True),
                ((ROCK, MOUNTAIN), self.tex[ROCK], 112, 120, 2, True),
                ((RUBBLE, RUIN), self.tex[RUBBLE], 112, 100, 2, True),
                ((ROAD,), self.tex[ROAD], 122, 24, 4, False),
                ((OIL,), self.tex[OIL], 40, 120, 1, False)):
            if blur:
                vals, any_on = self._window_blur(gx, gy, gw, gh, set(kinds))
            else:
                vals, any_on = self._window_vals(gx, gy, gw, gh, of(kinds))
            if not any_on:
                continue
            mask, px, py = self._mask(vals, gx, gy, gw, gh, thr, amp, sharp)
            if mask is None:
                continue
            if kinds[0] == ROAD:   # broken concrete curb along the asphalt edge
                curb = _edge_band(mask, 1)
                self._paint(surf, tex, mask, px, py, X0, Y0)
                curb.fill((255, 255, 255, 120), special_flags=pygame.BLEND_RGBA_MULT)
                self._paint(surf, (150, 144, 134), curb, px, py, X0, Y0)
            elif kinds[0] == ROCK:  # rugged, embossed rocky ground
                relief_mask = mask.copy()
                self._paint(surf, tex, mask, px, py, X0, Y0)
                self._ground_relief(surf, relief_mask, px, py, X0, Y0)
            else:
                self._paint(surf, tex, mask, px, py, X0, Y0)

        # 2. hill shading (multiply for shade, add for sun-facing slopes)
        sm = self._shade_mult
        sa = self._shade_add
        mv, _ = self._window_vals(gx, gy, gw, gh, lambda x, y, i: sm[i])
        av, any_add = self._window_vals(gx, gy, gw, gh, lambda x, y, i: sa[i])
        org = HALF - TILE
        surf.blit(_upscale(_gray_surface(mv, gw, gh), TILE), (org, org),
                  special_flags=pygame.BLEND_RGB_MULT)
        if any_add:
            big = _upscale(_gray_surface(av, gw, gh), TILE)
            big.fill((255, 236, 200, 255), special_flags=pygame.BLEND_RGBA_MULT)
            surf.blit(big, (org, org), special_flags=pygame.BLEND_RGB_ADD)

        # 3. crude oil pools, per-tile detail stamps, road markings
        self._draw_oil(surf, gx, gy, gw, gh, X0, Y0)
        self._draw_details(surf, tx0, ty0, tiles_w, tiles_h, X0, Y0)
        # 4. decals (craters, wrecks, trees, ...)
        self._draw_decals(surf, X0, Y0, cw, chh)
        # 5. lakes
        self._draw_water(surf, gx, gy, gw, gh, X0, Y0)

        # 6. cast shadows, mountains and ruins (things that stick up)
        ex, ey = tx0 - SHADOW_MARGIN, ty0 - SHADOW_MARGIN
        ew, eh = tiles_w + SHADOW_MARGIN + 1, tiles_h + SHADOW_MARGIN + EXTRUDE_MARGIN
        ruins = [r for r in self.map.ruins
                 if r.tx + r.w > ex and r.tx < ex + ew and r.ty + r.h > ey and r.ty < ey + eh]
        mountains = self._mountain_layers(ex, ey, ew, eh)
        self._draw_shadows(surf, ruins, mountains, X0, Y0, cw, chh)
        self._draw_mountains(surf, mountains, X0, Y0)
        for r in ruins:
            spr, (ax, ay) = self._ruin_sprite(r)
            surf.blit(spr, (r.tx * TILE + ax - X0, r.ty * TILE + ay - Y0))
        return surf

    # -- details ---------------------------------------------------------
    def _draw_details(self, surf, tx0, ty0, tw, th, X0, Y0) -> None:
        m = self.map
        w = self.w
        tr = self._tile_rand
        st = self.stamps
        kinds = {SAND: ("sand", 70), DIRT: ("dirt", 150), ROCK: ("rock", 110),
                 RUBBLE: ("rubble", 255), RUIN: ("rubble", 255), ROAD: ("road", 120)}
        for ty in range(max(0, ty0 - 1), min(self.h, ty0 + th + 1)):
            for tx in range(max(0, tx0 - 1), min(w, tx0 + tw + 1)):
                i = ty * w + tx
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
                if kp is None:
                    continue
                key, prob = kp
                if r < prob:
                    var = st[key]
                    surf.blit(var[r % len(var)], (bx + (r % 7) - 3, by + (r // 7 % 7) - 3))
                if tt == ROAD:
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

    def _draw_decals(self, surf, X0, Y0, cw, chh) -> None:
        sprites = self.decal_sprites
        rect = pygame.Rect(X0 - 64, Y0 - 64, cw + 128, chh + 128)
        for kind, var, x, y in self._decals:
            if rect.collidepoint(x, y):
                lst = sprites[kind]
                spr, (ax, ay) = lst[var % len(lst)]
                surf.blit(spr, (int(x) + ax - X0, int(y) + ay - Y0))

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
        slime.fill((150, 150, 150, 150), special_flags=pygame.BLEND_RGBA_SUB)
        _double(slime, 2)
        self._paint(surf, tex["slime"], slime, bpx, bpy, X0, Y0)
        # depth
        dep = self._water_depth
        dvals, _ = self._window_vals(gx, gy, gw, gh, lambda x, y, i: min(255, dep[i] * 70))
        for thr, src in ((150, tex["deep"]), (225, (20, 34, 34, 170))):
            mask, px, py = self._mask(dvals, gx, gy, gw, gh, thr, 60, 2)
            if mask is not None:
                self._paint(surf, src, mask, px, py, X0, Y0)
        # lighter shallows along the shore, then a broken line of scum / foam
        shallow = _edge_band(body, 5)
        shallow.fill((255, 255, 255, 100), special_flags=pygame.BLEND_RGBA_MULT)
        self._paint(surf, (112, 124, 92), shallow, bpx, bpy, X0, Y0)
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
    def _draw_shadows(self, surf, ruins, mountains, X0, Y0, cw, chh) -> None:
        """Soft cast shadows of mountains and ruins (union, then one blend)."""
        layers = mountains[0]
        if not ruins and not layers:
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
    # minimap
    # ------------------------------------------------------------------
    def _build_minimap(self, size: int) -> pygame.Surface:
        w, h = self.w, self.h
        t = self.map.tiles
        heights = self.map.heights
        sm = self._shade_mult
        r = bytearray(w * h)
        g = bytearray(w * h)
        b = bytearray(w * h)
        for i in range(w * h):
            tt = t[i]
            c = MINIMAP_COLORS[tt]
            k = sm[i] / 255.0 * 1.06
            if tt == MOUNTAIN:
                k = 0.75 + heights[i] / 64.0 * 0.55
            elif tt == WATER or tt == BRIDGE:
                k = 1.0 - min(4, self._water_depth[i]) * 0.07
            r[i] = max(0, min(255, int(c[0] * k)))
            g[i] = max(0, min(255, int(c[1] * k)))
            b[i] = max(0, min(255, int(c[2] * k)))
        small = _rgb_surface(bytes(r), bytes(g), bytes(b), w, h)
        mm = pygame.transform.smoothscale(small, (size, size))
        sc = size / w
        for f in self.map.oil_fields:
            if f.id in self._depleted:
                continue
            x = (sum(p[0] for p in f.tiles) / len(f.tiles) + 0.5) * sc
            y = (sum(p[1] for p in f.tiles) / len(f.tiles) + 0.5) * sc
            rad = max(2, int(round(sc * 1.6)))
            pygame.draw.circle(mm, (210, 180, 90), (x, y), rad + 1)
            pygame.draw.circle(mm, (10, 10, 10), (x, y), rad)
        return mm


_ALPHA_BYTE: Optional[int] = None

# explored + 2 * visible -> fog alpha
_FOG_TABLE = bytes([255, 140, 0, 0] + [0] * 252)
