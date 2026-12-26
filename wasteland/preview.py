"""Map preview for the New Game screen.

Two parts, both independent of the simulation (no ``world`` / ``entities``):

* :func:`render_preview` draws a small top-down picture of a
  :class:`~wasteland.mapgen.GameMap`: the minimap tile colours with light hill
  shading, oil fields as dark dots (offshore fields as dark squares with a
  rusty rim on the water, rich ones in a gold ring) and a numbered marker in the player's colour on
  every start.  Costs a few milliseconds, so it runs on the UI
  thread.
* :class:`PreviewCache` generates the maps themselves in a background thread
  (``GameMap.generate`` compares several candidate maps since generator 8,
  section 109: up to some seconds on a giant one, too long for the UI
  thread), keeps the last few in an LRU and never raises into the UI.  A game
  that starts takes its map from here too (:meth:`PreviewCache.take`).

Typical use (the caller debounces option changes itself)::

    key = cache.request(seed, "giant", 6, "mid", "mountain", "high")
    m = cache.get(key)
    if m is None:
        draw "Generating..." (or cache.error(key))
    else:
        surf = cache.surface(key, 300, colors)
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Callable, Dict, Hashable, Optional, Sequence, Tuple

import pygame

from . import data
from .mapgen import (BRIDGE, GENERATOR_VERSION, MOUNTAIN, WATER, GameMap,
                     GenerationCancelled)
from .settings import MAP_SIZES, MAP_TYPES, MAX_PLAYERS, RESOURCE_LEVELS, WATER_LEVELS
from .terrain import ground_colors, plateau_shade

Color = Tuple[int, int, int]
#: (seed, size, players, resources, map type[, water]): the water level is
#: only appended when it is not "normal" (keys of normal maps keep 5 fields)
Key = Tuple

#: colours of a bridge over the water (deck, dark edge), section 32; a high
#: bridge (ships pass under, section 48) a little brighter
BRIDGE_DECK = (196, 186, 160)
BRIDGE_DECK_HIGH = (226, 218, 194)
BRIDGE_EDGE = (30, 27, 24)
#: colour of an oil field dot (with a light rim so it shows on dark ground)
OIL_DOT = (12, 10, 10)
OIL_RIM = (210, 180, 90)
#: ring and heart of a rich oil field (section 109)
RICH_OIL = (255, 204, 40)
#: an offshore oil field (section 48): a dark oil slick on the water with a
#: rusty rim (no light rim: it is not a land field)
OFFSHORE_OIL = (34, 26, 20)
OFFSHORE_RIM = (150, 84, 44)


def _shaded_tiles(m: GameMap) -> pygame.Surface:
    """One pixel per tile: minimap colours with a light hill shading."""
    w = m.width
    h = m.height
    t = m.tiles
    hs = m.heights
    wdepth = getattr(m, "_water_depth", None)
    cols = ground_colors(m)             # (with the overlays of section 109)
    # plateaus (section 45): brighter tops, dark south cliff faces
    lv = m.levels if getattr(m, "has_levels", False) else None
    buf = bytearray(w * h * 3)
    j = 0
    for y in range(h):
        row = y * w
        up = row - w if y > 0 else row
        for x in range(w):
            i = row + x
            tt = t[i]
            c = cols[i]
            if tt == MOUNTAIN:
                k = 0.75 + hs[i] / 64.0 * 0.55
            elif tt == WATER or tt == BRIDGE:     # decks are drawn on top
                k = 1.0 - min(4, wdepth[i] if wdepth else 1) * 0.07
            else:
                # lit from the top left: brighter where the ground rises
                # towards the light, darker on the far slopes
                nb = hs[up + x - 1] if x > 0 else hs[up + x]
                k = 1.0 + (hs[i] - nb) * 0.03
                k = 0.8 if k < 0.8 else (1.2 if k > 1.2 else k)
                if lv is not None and lv[i]:
                    k = plateau_shade(k, tt, lv, i, w, h)
            r = int(c[0] * k)
            g = int(c[1] * k)
            b = int(c[2] * k)
            buf[j] = 255 if r > 255 else r
            buf[j + 1] = 255 if g > 255 else g
            buf[j + 2] = 255 if b > 255 else b
            j += 3
    out = pygame.Surface((w, h))
    out.blit(pygame.image.frombuffer(bytes(buf), (w, h), "RGB"), (0, 0))
    return out


def render_preview(game_map: GameMap, size_px: int,
                   colors: Optional[Sequence[Color]] = None,
                   num_players: Optional[int] = None) -> pygame.Surface:
    """A ``size_px`` x ``size_px`` picture of ``game_map``.

    Tiles in their minimap colours (lightly hill-shaded), oil fields as dark
    dots, and a circle in the player's colour with the 1-based player number
    on each of the first ``num_players`` (default: the map's) starts.
    ``colors`` are the player colours in pid order (default
    ``data.PLAYER_COLORS``; None: the start stays empty)."""
    size_px = max(16, int(size_px))
    m = game_map
    small = _shaded_tiles(m)
    if size_px == m.width:
        surf = small
    elif size_px > m.width * 2:
        # big upscale: nearest-neighbour to 2x the size first keeps the tiles
        # crisp, smoothscale then only softens the edges
        k = max(1, size_px // m.width)
        surf = pygame.transform.smoothscale(
            pygame.transform.scale(small, (m.width * k, m.height * k)), (size_px, size_px))
    else:
        surf = pygame.transform.smoothscale(small, (size_px, size_px))
    sc = size_px / m.width
    draw_bridges(surf, m, sc)
    draw_landmarks(surf, m, sc)
    # oil fields (offshore ones: a dark slick square on the water)
    rad = max(2, int(round(sc * 1.4)))
    for f in m.oil_fields:
        x = (sum(p[0] for p in f.tiles) / len(f.tiles) + 0.5) * sc
        y = (sum(p[1] for p in f.tiles) / len(f.tiles) + 0.5) * sc
        if getattr(f, "offshore", False):
            draw_offshore_field(surf, (x, y), rad)
            continue
        if getattr(f, "rich", False):
            draw_rich_field(surf, (x, y), rad)
            continue
        pygame.draw.circle(surf, OIL_RIM, (int(x), int(y)), rad + 1)
        pygame.draw.circle(surf, OIL_DOT, (int(x), int(y)), rad)
    # start markers
    if num_players is None:
        num_players = m.num_players
    pal = list(colors) if colors else list(data.PLAYER_COLORS)
    starts = m.start_positions[:max(0, int(num_players))]
    mr = max(6, int(round(size_px * 0.036)))
    for p, (sx, sy) in enumerate(starts):
        col = pal[p % len(pal)] if pal else (220, 220, 220)
        pos = (int((sx + 1.5) * sc), int((sy + 1.5) * sc))
        if col is None:
            draw_empty_start(surf, pos, mr, p + 1)
        else:
            draw_start_marker(surf, pos, mr, tuple(col), p + 1)
    return surf


def draw_rich_field(surf: pygame.Surface, pos: Tuple[float, float], rad: int) -> None:
    """A rich oil field marker (section 109): a bigger dot in a bright gold ring with a
    gold heart (a plain field: a small dot with a thin sand rim)."""
    p = (int(pos[0]), int(pos[1]))
    rad += 1
    pygame.draw.circle(surf, OIL_DOT, p, rad + 3)
    pygame.draw.circle(surf, RICH_OIL, p, rad + 2)
    pygame.draw.circle(surf, OIL_DOT, p, rad)
    pygame.draw.circle(surf, RICH_OIL, p, max(1, rad - 2))


def draw_offshore_field(surf: pygame.Surface, pos: Tuple[float, float], rad: int) -> None:
    """An offshore oil field marker: a dark oil square with a rusty rim
    (a land field is a round dot with a light rim)."""
    x, y = int(pos[0]), int(pos[1])
    pygame.draw.rect(surf, OFFSHORE_RIM, (x - rad - 1, y - rad - 1, 2 * rad + 2, 2 * rad + 2))
    pygame.draw.rect(surf, OFFSHORE_OIL, (x - rad, y - rad, 2 * rad, 2 * rad))


def draw_bridges(surf: pygame.Surface, m: GameMap, sc: float, ox: float = 0.0,
                 oy: float = 0.0) -> None:
    """The bridges of ``m`` (generator 2+; standing decks) as short light
    lines across the water at ``sc`` px per tile (high bridges brighter)."""
    for bd in getattr(m, "bridges", ()) or ():
        if not m.bridge_intact(bd.id):
            continue
        tx, ty, w, h = bd.rect_tiles()
        if bd.horizontal:
            a = (ox + (tx - 0.4) * sc, oy + (ty + h / 2.0) * sc)
            b = (ox + (tx + w + 0.4) * sc, a[1])
        else:
            a = (ox + (tx + w / 2.0) * sc, oy + (ty - 0.4) * sc)
            b = (a[0], oy + (ty + h + 0.4) * sc)
        thick = max(1, int(round(sc * bd.width * 0.8)))
        if thick >= 2:
            pygame.draw.line(surf, BRIDGE_EDGE, a, b, thick + 2)
        pygame.draw.line(surf, BRIDGE_DECK_HIGH if getattr(bd, "high", False) else BRIDGE_DECK,
                         a, b, thick)


#: old-world landmarks on the preview / minimap (section 46): railway (line,
#: light edge), then per kind (compound fill, core mark)
RAIL_LINE = (92, 58, 40)
RAIL_EDGE = (150, 120, 90)
LANDMARK_COLORS = {"military": ((88, 96, 60), (150, 168, 92)),
                   "hospital": ((150, 146, 136), (236, 236, 228)),
                   "airport": ((96, 96, 96), (190, 200, 214)),
                   "station": ((110, 84, 64), (196, 136, 84)),
                   "nuclear": ((120, 116, 70), (244, 214, 40))}
RADIATION_RING = (244, 214, 40)


def draw_landmarks(surf: pygame.Surface, m: GameMap, sc: float, ox: float = 0.0,
                   oy: float = 0.0) -> None:
    """The old-world landmarks of ``m`` (generator 4+) at ``sc`` px per tile:
    railways as brown polylines, each compound as a translucent rect in its
    kind's colour, the core as a dark-outlined square (a red cross on a
    hospital) and a dashed yellow ring round a nuclear plant's radiation."""
    w = max(1, int(round(sc * 0.7)))
    for run in getattr(m, "rails", None) or ():
        pts = [(ox + (x + 0.5) * sc, oy + (y + 0.5) * sc) for x, y in run]
        if len(pts) >= 2:
            if w >= 2:
                pygame.draw.lines(surf, RAIL_EDGE, False, pts, w + 2)
            pygame.draw.lines(surf, RAIL_LINE, False, pts, w)
    for lm in getattr(m, "landmarks", None) or ():
        fill, mark = LANDMARK_COLORS.get(lm.kind, ((120, 120, 120), (200, 200, 200)))
        r = pygame.Rect(int(ox + lm.tx * sc), int(oy + lm.ty * sc),
                        max(2, int(round(lm.w * sc))), max(2, int(round(lm.h * sc))))
        s = pygame.Surface(r.size, pygame.SRCALPHA)
        s.fill(fill + (150,))
        surf.blit(s, r.topleft)
        x, y, cw, ch = lm.site
        c = (ox + (x + cw / 2.0) * sc, oy + (y + ch / 2.0) * sc)
        half = max(2, int(round(sc * 1.6)))
        pygame.draw.rect(surf, (14, 14, 12), (c[0] - half - 1, c[1] - half - 1,
                                              2 * half + 2, 2 * half + 2))
        pygame.draw.rect(surf, mark, (c[0] - half, c[1] - half, 2 * half, 2 * half))
        if lm.kind == "hospital" and half >= 3:
            k = 1 + half // 3
            pygame.draw.line(surf, (190, 40, 30), (c[0] - half + 1, c[1]),
                             (c[0] + half - 2, c[1]), k)
            pygame.draw.line(surf, (190, 40, 30), (c[0], c[1] - half + 1),
                             (c[0], c[1] + half - 2), k)
        if lm.radius > 0:
            R = lm.radius * sc
            lw = max(1, int(sc * 0.5))
            for a in range(0, 360, 30):
                a0, a1 = math.radians(a), math.radians(a + 15)
                pygame.draw.line(surf, RADIATION_RING,
                                 (c[0] + math.cos(a0) * R, c[1] + math.sin(a0) * R),
                                 (c[0] + math.cos(a1) * R, c[1] + math.sin(a1) * R), lw)


def draw_empty_start(surf: pygame.Surface, pos: Tuple[int, int], radius: int,
                     number: int) -> None:
    """The marker of a start nobody takes (section 115): a dark disc, a thin rim."""
    pygame.draw.circle(surf, (120, 112, 100), pos, radius + 1)
    pygame.draw.circle(surf, (34, 31, 27), pos, radius)
    from .ui_widgets import font
    img = font(max(9, int(radius * 1.45))).render(str(number), True, (150, 142, 128))
    surf.blit(img, img.get_rect(center=(pos[0], pos[1] + 1)))


def draw_start_marker(surf: pygame.Surface, pos: Tuple[int, int], radius: int,
                      color: Color, number: int) -> None:
    """A numbered start marker: a disc in ``color`` with a dark outline."""
    x, y = pos
    pygame.draw.circle(surf, (12, 12, 12), (x, y), radius + 2)
    pygame.draw.circle(surf, (235, 230, 215), (x, y), radius + 1)
    pygame.draw.circle(surf, color, (x, y), radius)
    lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    ink = (15, 15, 15) if lum > 150 else (250, 250, 245)
    try:
        from .ui_widgets import font
        img = font(max(9, int(radius * 1.45)), bold=True).render(str(number), True, ink)
    except (pygame.error, OSError, RuntimeError):  # pragma: no cover - no font module
        return
    surf.blit(img, img.get_rect(center=(x, y + 1)))


# ---------------------------------------------------------------------------
# background generation
# ---------------------------------------------------------------------------

#: first field of the key of a hand-made map (section 120): (CUSTOM, digest, resources)
CUSTOM = "custom"
_SOURCES: "OrderedDict[str, dict]" = OrderedDict()      # digest -> the map's dict


def custom_key(d: dict, resources: str = "mid") -> Key:
    """The cache key of a hand-made map (a checked ``custommap`` dict)."""
    from .custommap import digest
    k = digest(d)
    _SOURCES[k] = d
    _SOURCES.move_to_end(k)
    while len(_SOURCES) > 16:
        _SOURCES.popitem(last=False)
    return (CUSTOM, k, resources if resources in RESOURCE_LEVELS else "mid")


def make_key(seed: int, size, num_players: int, resources: str = "mid",
             map_type: str = "mixed", water: str = "normal") -> Key:
    """Normalised cache key: equal keys always give the same map.  The
    water level is appended only when it is not "normal"."""
    if seed == CUSTOM:                  # (the three fields of a custom_key)
        return (seed, size, num_players)
    if isinstance(size, str):
        size = MAP_SIZES.get(size, MAP_SIZES["medium"])
    key = (int(seed), int(size), max(1, min(MAX_PLAYERS, int(num_players))),
           resources if resources in RESOURCE_LEVELS else "mid",
           map_type if map_type in MAP_TYPES else "mixed")
    if water in WATER_LEVELS and water != "normal":
        key += (water,)
    return key


def key_water(key: Key) -> str:
    """The water level of a preview key."""
    return key[5] if len(key) > 5 else "normal"


def _generate(key: Key, cancelled: Optional[Callable[[], bool]] = None) -> GameMap:
    """The map a new game with these options plays on (the newest generator).  Raises
    ``GenerationCancelled`` once ``cancelled()`` is true (asked before each candidate)."""
    if key[0] == CUSTOM:
        from .custommap import MapSource
        return MapSource.from_dict(_SOURCES[key[1]]).build(key[2])
    seed, size, np_, resources, map_type = key[:5]
    return GameMap.generate(seed, size, np_, resources=resources, map_type=map_type,
                            water=key_water(key), generator=GENERATOR_VERSION,
                            cancelled=cancelled)


class PreviewCache:
    """Generates preview maps in a background thread; LRU of the last few.

    * :meth:`request` returns the key at once.  A map already in the cache is
      reused; otherwise it is generated in a daemon thread.  At most one
      generation runs at a time: a request made meanwhile waits, and a newer
      request replaces (drops) an older waiting one, also when the newer one
      is already cached or is the one being generated.  The running generation
      stops at its next candidate map as soon as nobody wants it any more: another
      map was requested, or the screen that asked is gone (:meth:`release`).  It then
      leaves nothing behind, neither a map nor an error.
    * :meth:`get` / :meth:`pending` / :meth:`error` poll the result.
    * Thread-safe; nothing ever raises into the caller: a failed generation is
      stored as an error string (:meth:`error`), and a new request for the
      same key tries again.

    The cached maps are shared: callers must not change them (a game started
    from the menu takes its map out of the cache with :meth:`take`).
    """

    def __init__(self, max_maps: int = 6,
                 generate: Optional[Callable[[Key], GameMap]] = None):
        self.max_maps = max(1, int(max_maps))
        #: replaces :func:`_generate` (tests); such a one is never cancelled
        self._generate = generate
        self._lock = threading.Lock()
        self._maps: "OrderedDict[Key, GameMap]" = OrderedDict()
        self._errors: Dict[Key, str] = {}
        self._running: Optional[Key] = None
        self._queued: Optional[Key] = None
        #: the latest request: any other running generation is cancelled
        self._wanted: Optional[Key] = None
        self._thread: Optional[threading.Thread] = None
        self._done = threading.Condition(self._lock)
        #: rendered surfaces (UI thread only): (key, size, colours, np) -> Surface
        self._surfaces: "OrderedDict[Hashable, pygame.Surface]" = OrderedDict()
        #: number of maps generated so far (for tests / stats)
        self.generated = 0

    key = staticmethod(make_key)

    # -- requests ---------------------------------------------------------
    def request(self, seed: int, size, num_players: int, resources: str = "mid",
                map_type: str = "mixed", water: str = "normal") -> Key:
        """Ask for a map; returns its key (generation runs in the background)."""
        k = make_key(seed, size, num_players, resources, map_type, water)
        with self._lock:
            self._wanted = k
            # the latest request wins: an older waiting one is dropped even
            # when this one needs no new generation (already cached, or the
            # one running right now, e.g. the user went back to it)
            if k in self._maps:
                self._maps.move_to_end(k)
                self._queued = None
                return k
            if k == self._running:
                self._queued = None
                return k
            self._errors.pop(k, None)
            if self._running is None:
                self._start(k)
            else:
                self._queued = k          # supersedes any older waiting request
        return k

    def release(self, key: Optional[Key]) -> None:
        """Nobody needs ``key`` any more (its screen was left): stop generating it."""
        with self._lock:
            if key is not None and key == self._wanted:
                self._wanted = self._queued = None

    def _start(self, k: Key) -> None:
        """Start the worker for ``k`` (lock held)."""
        self._running = k
        th = threading.Thread(target=self._work, args=(k,), name="map-preview", daemon=True)
        self._thread = th
        try:
            th.start()
        except RuntimeError as e:  # pragma: no cover - cannot start threads
            self._running = None
            self._errors[k] = f"{type(e).__name__}: {e}"

    def _work(self, k: Key) -> None:
        while True:
            cancelled = False
            try:
                m = self._generate(k) if self._generate is not None else \
                    _generate(k, lambda: self._wanted != k)
                err = None
            except GenerationCancelled:
                m, err, cancelled = None, None, True
            except Exception as e:  # noqa: BLE001 - never raise into the UI
                m = None
                err = f"{type(e).__name__}: {e}"
            with self._lock:
                if m is not None:
                    self._maps[k] = m
                    self._maps.move_to_end(k)
                    while len(self._maps) > self.max_maps:
                        self._maps.popitem(last=False)
                    self.generated += 1
                elif not cancelled:
                    self._errors[k] = err or "failed"
                # (cancelled, but wanted again at the last moment: once more)
                nxt = k if cancelled and k == self._wanted else self._queued
                self._queued = None
                if nxt is not None and nxt in self._maps:
                    nxt = None
                self._running = nxt
                if nxt is None:
                    self._thread = None
                self._done.notify_all()
                if nxt is None:
                    return
            k = nxt

    # -- results ----------------------------------------------------------
    def get(self, key: Key) -> Optional[GameMap]:
        """The finished map for ``key``, or None (not requested / pending / failed)."""
        with self._lock:
            m = self._maps.get(key)
            if m is not None:
                self._maps.move_to_end(key)
            return m

    def pending(self, key: Key) -> bool:
        """True while ``key`` is being generated or waiting to be."""
        with self._lock:
            return key == self._running or key == self._queued

    def error(self, key: Key) -> Optional[str]:
        """Why the last generation of ``key`` failed (None if it did not)."""
        with self._lock:
            return self._errors.get(key)

    def busy(self) -> bool:
        """True while any generation is running or queued."""
        with self._lock:
            return self._running is not None or self._queued is not None

    def wait(self, key: Key, timeout: float = 10.0) -> Optional[GameMap]:
        """Block until ``key`` is ready (or failed / dropped); for tests and
        callers that really need the map now."""
        with self._done:
            self._done.wait_for(
                lambda: key in self._maps or key in self._errors
                or (key != self._running and key != self._queued), timeout)
            return self._maps.get(key)

    def take(self, key: Key, timeout: float = 0.0) -> Optional[GameMap]:
        """The map for ``key``, taken *out* of the cache: the caller (a game that
        starts) owns it and may change it.  Waits up to ``timeout`` s; None while it is
        still pending (:meth:`pending`), or if it failed."""
        with self._done:
            self._done.wait_for(lambda: key in self._maps or (
                key != self._running and key != self._queued), timeout)
            return self._maps.pop(key, None)

    def surface(self, key: Key, size_px: int, colors: Optional[Sequence[Color]] = None,
                num_players: Optional[int] = None) -> Optional[pygame.Surface]:
        """:func:`render_preview` of the map for ``key`` (None until it is
        ready), cached per size / colours.  Call from the UI thread only."""
        m = self.get(key)
        if m is None:
            return None
        cols = tuple(None if c is None else tuple(c) for c in colors) if colors else None
        skey = (key, int(size_px), cols, num_players)
        s = self._surfaces.get(skey)
        if s is None:
            s = render_preview(m, size_px, cols, num_players)
            self._surfaces[skey] = s
            while len(self._surfaces) > 2 * self.max_maps:
                self._surfaces.popitem(last=False)
        else:
            self._surfaces.move_to_end(skey)
        return s

    def clear(self) -> None:
        """Forget every finished map and surface (a running generation goes on)."""
        with self._lock:
            self._maps.clear()
            self._errors.clear()
        self._surfaces.clear()


def caption(size, map_type: str, num_players: int) -> str:
    """Preview caption, e.g. ``"Giant 196x196 - Mountain - 6 players"``."""
    from .settings import MAP_TYPE_NAMES
    if isinstance(size, str):
        name, n = size, MAP_SIZES.get(size, 0)
    else:
        n = int(size)
        name = next((k for k, v in MAP_SIZES.items() if v == n), f"{n}")
    return (f"{name.title()} {n}x{n} - {MAP_TYPE_NAMES.get(map_type, map_type.title())}"
            f" - {int(num_players)} players")


#: second caption line: the water layout the seed picked (``GameMap.water_layout``)
WATER_LAYOUT_TEXT = {
    ("high", "ring"): "High water: river ring, central island",
    ("high", "radial"): "High water: rivers across the map",
    ("high", "lake"): "High water: big central lake",
    ("high", "bands"): "High water: diagonal river bands",
    ("lakes", "great"): "Lakes: one great lake and rivers",
    ("lakes", "seas"): "Lakes: inland seas and rivers",
    ("lakes", "inland_ring"): "Lakes: ring of lakes and rivers",
}
#: every Islands layout reads the same (the picture shows the rest)
ISLANDS_TEXT = "Islands: one island per player"
#: the level alone (pending preview, unknown layout id); nothing for "normal"
WATER_LEVEL_TEXT = {"high": "High water", "lakes": "Lakes", "islands": "Islands"}
#: caption line 2 colour once the map is ready (pending: Theme.TEXT_DIM)
WATER_CAPTION = (120, 180, 214)


def water_caption(water: str, layout: str = "") -> str:
    """Preview caption line 2, e.g. ``"High water: rivers across the map"``;
    ``""`` for normal water.  A missing (pending preview) or unknown layout
    id gives the level alone ("High water", "Lakes", "Islands")."""
    if water not in WATER_LEVEL_TEXT:
        return ""
    if water == "islands" and layout:
        return ISLANDS_TEXT
    return WATER_LAYOUT_TEXT.get((water, layout or ""), WATER_LEVEL_TEXT[water])


__all__ = ["render_preview", "draw_start_marker", "draw_bridges", "draw_landmarks", "PreviewCache", "make_key",
           "key_water", "caption", "water_caption", "WATER_LAYOUT_TEXT", "WATER_CAPTION",
           "OIL_DOT", "OIL_RIM", "BRIDGE_DECK", "BRIDGE_DECK_HIGH", "OFFSHORE_OIL", "OFFSHORE_RIM",
           "draw_offshore_field", "draw_rich_field", "RICH_OIL"]
