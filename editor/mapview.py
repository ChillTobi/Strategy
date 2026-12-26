"""The map on screen: the game's own terrain and sprites, drawn by pygame, shown by Qt."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import pygame
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from wasteland import custommap as cm
from wasteland import data
from wasteland.custommap import tiles_of
from wasteland.mapgen import GameMap, street_lines, tile_line
from wasteland.sprites import bridge_approach_decals, bridge_origin, clip_to_water
from wasteland.terrain import CHUNK, TerrainRenderer
from wasteland.ui_widgets import Theme

from . import look, mapdoc

TILE = data.TILE
ZOOMS = (0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0)
#: how far (tiles) a changed tile can change the picture (mountains rise, shadows fall)
REACH = 6
#: time (ms) one step of drawing missing pieces may take
SLICE = 14
#: colours of a stroke until the real picture is there
WET_PAINT = {"sand": (205, 178, 128), "dirt": (142, 112, 78), "rock": (128, 118, 106), "road": (84, 82, 80),
             "rubble": (120, 110, 100), "water": (44, 96, 104), "ford": (112, 140, 122),
             "mountain": (104, 84, 66), "dunes": (232, 206, 150), "forest": (88, 84, 52),
             "wrecks": (90, 66, 54), "flat": (170, 150, 116), "plateau": (222, 196, 150),
             "high": (246, 226, 186), "erase": (214, 80, 60), "rail": (110, 70, 48)}


def owner_look(defs, role: str, start: int) -> tuple:
    """(faction, colour) a start's units and buildings are shown in: as its main building,
    unless only the other faction has them."""
    fid = data.FACTION_IDS[start % 2]
    if not defs(fid, role).available:
        fid = data.FACTION_IDS[1 - start % 2]
    return fid, data.PLAYER_COLORS[start % len(data.PLAYER_COLORS)]


class Terrain(TerrainRenderer):
    """The game's renderer, quick to build again: the textures only depend on the map's
    look and are kept."""
    _kept: Dict[tuple, tuple] = {}

    def _build_textures(self, rng) -> None:
        key = (self.map.seed, self.w)
        kept = self._kept.get(key)
        if kept is None:
            before = set(vars(self))
            super()._build_textures(rng)
            super()._build_stamps(rng)
            made = {k: v for k, v in vars(self).items() if k not in before or k == "_noise_mosaics"}
            self._kept.clear()
            self._kept[key] = kept = (made, rng.getstate())
        vars(self).update(kept[0])
        rng.setstate(kept[1])

    def _build_stamps(self, rng) -> None:
        pass


def changed_chunks(a: GameMap, b: GameMap) -> Optional[Set[Tuple[int, int]]]:
    """The terrain chunks that look different on two versions of a map (None: all)."""
    if (a.width, a.seed, a.map_type) != (b.width, b.seed, b.map_type):
        return None
    n = a.width
    tiles: List[Tuple[int, int]] = []
    for k in ("tiles", "levels", "ramps", "scenery", "shallow", "rail", "heights", "dry_bed"):
        p, q = getattr(a, k) or bytes(n * n), getattr(b, k) or bytes(n * n)
        for y in range(n):
            u, v = p[y * n:y * n + n], q[y * n:y * n + n]
            if u != v:
                row = [x for x in range(n) if u[x] != v[x]]
                tiles += [(row[0], y), (row[-1], y)] + [(x, y) for x in row[1:-1:4]]
    for k in ("ruins", "landmarks", "oil_fields", "starts"):
        def marks(m):
            if k == "ruins":
                return {(r.tx, r.ty, r.w, r.h, r.height, r.style, r.damage) for r in m.ruins}
            if k == "landmarks":
                return {(lm.tx, lm.ty, lm.w, lm.h, lm.kind, lm.orient, lm.style) for lm in m.landmarks}
            if k == "starts":
                return {(x - 5, y - 5, 13, 13) for x, y in m.start_positions}
            return {(f.cx - 1, f.cy - 1, 2, 2, f.rich, f.offshore) for f in m.oil_fields}
        for x, y, w, h, *_ in marks(a) ^ marks(b):
            tiles += tiles_of((x, y, w, h))
    # (the sleepers of a railway are counted from the end of its run)
    for run in {tuple(map(tuple, r)) for r in a.rails} ^ {tuple(map(tuple, r)) for r in b.rails}:
        tiles += run
    for x0, y0, x1, y1, *_ in set(street_lines(a)[0]) ^ set(street_lines(b)[0]):
        tiles += [(x, y) for x, y in tile_line((int(x0), int(y0)), (int(x1), int(y1))) if 0 <= x < n and 0 <= y < n]
    c = CHUNK // TILE
    out = set()
    for x, y in set(tiles):
        for i in range((x - REACH) // c, (x + REACH) // c + 1):
            for j in range((y - REACH) // c, (y + REACH) // c + 1):
                out.add((i, j))
    return out


class MapView(QWidget):
    """Shows a map and turns the mouse into tiles.  The page decides what they mean."""
    pressed = Signal(int, int)
    dragged = Signal(int, int)
    released = Signal()
    canceled = Signal()                 # right button or Esc while the left button is held
    hovered = Signal(int, int)
    scrolled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)
        self.map: Optional[GameMap] = None
        self.terrain: Optional[Terrain] = None
        self.zoom = 0.5
        self.x = self.y = 0.0               # world px at the top left corner
        self.grid = False
        self.wet: List[Tuple[List[Tuple[int, int]], str]] = []      # painted, not drawn yet
        self.outline: List[Tuple[Tuple[int, int, int, int], bool]] = []     # rects under the mouse
        self.marks: List[Tuple[Tuple[int, int, int, int], str]] = []        # (rect, colour name)
        self._pix: Dict[Tuple[int, int], object] = {}
        self._pix_zoom = 0.0
        self._under = None
        self._bridges: Dict[tuple, list] = {}
        self._pan: Optional[QPointF] = None
        self._down = False
        self._fit = True
        self._timer = QTimer(self, interval=0)
        self._timer.timeout.connect(self._draw_some)

    # -- the map ----------------------------------------------------------------------
    def show_map(self, m: GameMap) -> None:
        """Show another version of the map; only what changed is drawn again."""
        old, before = self.map, self.terrain
        look._sprites()                     # (starts pygame)
        self.terrain = Terrain(m)
        self.map = m
        self.wet = []
        self._bridges = {}
        dirty = changed_chunks(old, m) if old is not None else None
        if dirty is None:
            self._pix.clear()
            self._under = None
            if old is None or old.width != m.width:
                self._fit = True
                self.fit()
        else:
            for k, s in before._chunks.items():
                if k not in dirty:
                    self.terrain._chunks[k] = s
            for k in dirty:
                self._pix.pop(k, None)
        self._timer.start()
        self.update()

    def redraw(self) -> None:
        """Draw everything afresh."""
        self.terrain = Terrain(self.map)
        self._pix.clear()
        self._timer.start()
        self.update()

    def _visible(self) -> List[Tuple[int, int]]:
        t = self.terrain
        w, h = self.width() / self.zoom, self.height() / self.zoom
        x0, x1 = max(0, int(self.x // CHUNK)), min(t.cols - 1, int((self.x + w) // CHUNK))
        y0, y1 = max(0, int(self.y // CHUNK)), min(t.rows - 1, int((self.y + h) // CHUNK))
        cx, cy = (self.x + w / 2) / CHUNK - 0.5, (self.y + h / 2) / CHUNK - 0.5
        return sorted(((i, j) for i in range(x0, x1 + 1) for j in range(y0, y1 + 1)),
                      key=lambda k: (k[0] - cx) ** 2 + (k[1] - cy) ** 2)

    def _missing(self) -> List[Tuple[int, int]]:
        if self._pix_zoom != self.zoom:
            self._pix.clear()
            self._pix_zoom = self.zoom
        return [k for k in self._visible() if k not in self._pix]

    def _draw_some(self) -> None:
        """Draw missing pieces for a moment (the window stays quick)."""
        t0 = pygame.time.get_ticks()
        for k in self._missing() if self.terrain is not None else ():
            s = self.terrain._chunk(*k)
            size = int(CHUNK * self.zoom)
            if size != CHUNK:
                s = pygame.transform.smoothscale(s, (size, size))
            self._pix[k] = look.pixmap(s)
            self.update()
            if pygame.time.get_ticks() - t0 > SLICE:
                return
        self._timer.stop()

    @property
    def busy(self) -> bool:
        return self._timer.isActive()

    # -- moving around -------------------------------------------------------------------
    def _clamp(self) -> None:
        size = self.map.width * TILE if self.map else 0
        for k, room in (("x", self.width() / self.zoom), ("y", self.height() / self.zoom)):
            pad = 3 * TILE
            v = getattr(self, k)
            v = (size - room) / 2 if size + 2 * pad < room else max(-pad, min(size + pad - room, v))
            setattr(self, k, v)
        self.scrolled.emit()
        self._timer.start()
        self.update()

    def scroll(self, dx: float, dy: float) -> None:
        self.x += dx / self.zoom
        self.y += dy / self.zoom
        self._fit = False
        self._clamp()

    def centre(self, tx: float, ty: float) -> None:
        self.x = tx * TILE - self.width() / 2 / self.zoom
        self.y = ty * TILE - self.height() / 2 / self.zoom
        self._fit = False
        self._clamp()

    def set_zoom(self, z: float, at: Optional[QPointF] = None) -> None:
        at = at or QPointF(self.width() / 2, self.height() / 2)
        wx, wy = self.x + at.x() / self.zoom, self.y + at.y() / self.zoom
        self.zoom = z
        self.x, self.y = wx - at.x() / z, wy - at.y() / z
        self._fit = False
        self._clamp()

    def step_zoom(self, up: int, at: Optional[QPointF] = None) -> None:
        i = ZOOMS.index(self.zoom)
        self.set_zoom(ZOOMS[max(0, min(len(ZOOMS) - 1, i + up))], at)

    def fit(self) -> None:
        """The whole map."""
        if self.map is None:
            return
        size = self.map.width * TILE
        self.zoom = max([z for z in ZOOMS if size * z <= min(self.width(), self.height()) + 40] or [ZOOMS[0]])
        self._clamp()
        self._fit = True

    def shown(self) -> Tuple[float, float, float, float]:
        """The visible part of the map in tiles (x, y, w, h)."""
        k = self.zoom * TILE
        return self.x / TILE, self.y / TILE, self.width() / k, self.height() / k

    def resizeEvent(self, _ev):
        if self._fit:
            self.fit()
        elif self.map is not None:
            self._clamp()

    def tile_at(self, p: QPointF) -> Tuple[int, int]:
        """The tile under a point of the widget (plateaus are drawn raised)."""
        x, y = self.x + p.x() / self.zoom, self.y + p.y() / self.zoom
        if self.map is not None:
            x, y = self.map.unproject(x, y)
        return int(x // TILE), int(y // TILE)

    # -- mouse and keys ------------------------------------------------------------------
    def mousePressEvent(self, ev):
        self.setFocus()
        if ev.button() == Qt.MouseButton.LeftButton and self.map is not None:
            self._down = True
            self.pressed.emit(*self.tile_at(ev.position()))
        elif self._down and ev.button() == Qt.MouseButton.RightButton:
            self._down = False              # (the left button is still held: its release does nothing now)
            self.canceled.emit()
        elif ev.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan = ev.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, ev):
        if self._pan is not None:
            d = self._pan - ev.position()
            self._pan = ev.position()
            self.scroll(d.x(), d.y())
        elif self.map is not None:
            t = self.tile_at(ev.position())
            self.hovered.emit(*t)
            if self._down:
                self.dragged.emit(*t)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self._down:
            self._down = False
            self.released.emit()
        elif ev.button() != Qt.MouseButton.LeftButton:
            self._pan = None
            self.unsetCursor()

    def leaveEvent(self, _ev):
        self.hovered.emit(-99, -99)

    def wheelEvent(self, ev):
        d = ev.angleDelta().y()
        if d:
            self.step_zoom(1 if d > 0 else -1, ev.position())

    KEYS = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}

    def keyPressEvent(self, ev):
        if ev.key() in self.KEYS:
            dx, dy = self.KEYS[ev.key()]
            self.scroll(dx * 90, dy * 90)
        elif ev.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Minus):
            self.step_zoom(1 if ev.key() == Qt.Key.Key_Plus else -1)
        elif ev.key() == Qt.Key.Key_Escape and self._down:
            self._down = False
            self.canceled.emit()
        else:
            super().keyPressEvent(ev)

    # -- drawing -----------------------------------------------------------------------------
    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(8, 7, 6))
        if self.map is None:
            return
        z, size = self.zoom, self.map.width * TILE
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.translate(round(-self.x * z), round(-self.y * z))
        missing = set(self._missing())
        if missing:                         # a coarse picture until the real one is drawn
            if self._under is None:
                self._under = look.pixmap(self.terrain.minimap_base(self.map.width * 2))
            p.drawPixmap(QRectF(0, 0, size * z, size * z), self._under, QRectF(self._under.rect()))
        for k in self._visible():
            if k not in missing:
                p.drawPixmap(round(k[0] * CHUNK * z), round(k[1] * CHUNK * z), self._pix[k])
        p.save()
        p.setClipRect(QRectF(0, -200, size * z, size * z + 200))
        p.scale(z, z)
        self._draw_objects(p)
        p.restore()
        p.scale(z, z)
        self._draw_help(p)

    def _sprite(self, p: QPainter, sprite, x: float, y: float) -> None:
        s, (ax, ay) = sprite
        p.drawPixmap(QPointF(x + ax, y + ay), _pixmap_of(s))

    def _draw_objects(self, p: QPainter) -> None:
        """What the game draws on top of the terrain: bridges, buildings, barrels."""
        bank, m = look._sprites(), self.map
        for b in m.bridges:
            x, y = bridge_origin(b)
            key = b.id
            if key not in self._bridges:
                sh, (sx, sy) = bank.bridge_shadow(b.span, b.width, "intact", b.id, b.horizontal, b.high, b.slant)
                at = int(x + sx), int(y + sy)
                self._bridges[key] = bridge_approach_decals(m, b, self.terrain.tex) + [
                    (clip_to_water(m, sh, *at) if b.high else sh, at)]
            for road, (rx, ry) in self._bridges[key]:
                p.drawPixmap(QPointF(rx, ry), _pixmap_of(road, keep=False))
            self._sprite(p, bank.bridge(b.span, b.width, "intact", b.id, b.horizontal, b.high, b.slant), x, y)
        for lm in m.landmarks:
            role = "garrison_" + lm.kind
            x, y = lm.site[0] * TILE, lm.site[1] * TILE
            self._sprite(p, bank.building_shadow("coalition", role), x, y)
            self._sprite(p, bank.neutral_building("coalition", role), x, y)
        for i, (sx, sy) in enumerate(m.start_positions):
            col = data.PLAYER_COLORS[i % len(data.PLAYER_COLORS)]
            fid = "coalition" if i % 2 == 0 else "raiders"
            self._sprite(p, bank.building_shadow(fid, "main_building"), sx * TILE, sy * TILE)
            self._sprite(p, bank.building(fid, "main_building", color=col), sx * TILE, sy * TILE)
        c = m.custom or {}
        for tx, ty, role, start in sorted(c.get("buildings", ()), key=lambda b: b[1]):
            fid, col = owner_look(data.building_def, role, start)
            x, y = tx * TILE, ty * TILE - m.lift_px((tx + 0.5) * TILE, (ty + 0.5) * TILE)
            self._sprite(p, bank.building_shadow(fid, role), x, y)
            self._sprite(p, bank.building_whole(fid, role, color=col), x, y)
        for bx, by, oil in m.barrels:
            x, y = (bx + 0.5) * TILE, (by + 0.5) * TILE
            w, h = (11, 14) if oil >= 600 else (9, 12)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(60, 48, 36))
            p.drawEllipse(QRectF(x - w / 2 - 1, y - 2, w + 4, 6))
            p.setBrush(QColor(170, 56, 38))
            p.drawRoundedRect(QRectF(x - w / 2, y - h, w, h), 3, 3)
            p.setBrush(QColor(204, 134, 70))
            p.drawEllipse(QRectF(x - w / 2, y - h - 2, w, 5))
        for tx, ty, role, start in sorted(c.get("units", ()), key=lambda u: u[1]):
            fid, col = owner_look(data.unit_def, role, start)
            x, y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            y -= m.lift_px(x, y)
            down = math.pi / 2
            self._sprite(p, bank.unit_shadow(fid, role, down), x, y)
            self._sprite(p, bank.unit_body(fid, role, down, color=col), x, y)
            gun = bank.unit_turret(fid, role, down, down, color=col)
            if gun is not None:
                self._sprite(p, gun, x, y)

    def _rect(self, r) -> QRectF:
        """A tile rect where it is seen (raised on a plateau)."""
        x, y, w, h = r
        lift = 0
        if self.map.has_levels and 0 <= x < self.map.width and 0 <= y < self.map.height:
            lift = self.map.lift_px((x + 0.5) * TILE, (y + 0.5) * TILE)
        return QRectF(x * TILE, y * TILE - lift, w * TILE, h * TILE)

    def _draw_help(self, p: QPainter) -> None:
        """Everything that is not part of the map: grid, wet paint, outlines, numbers."""
        n, one = self.map.width, 1.0 / self.zoom
        if self.grid and self.zoom >= 0.25:
            x0, y0, w, h = self.shown()
            p.setPen(QPen(QColor(0, 0, 0, 60), one))
            a, b = max(0, int(x0)), min(n, int(x0 + w) + 1)
            c, d = max(0, int(y0)), min(n, int(y0 + h) + 1)
            for x in range(a, b + 1):
                p.drawLine(QPointF(x * TILE, c * TILE), QPointF(x * TILE, d * TILE))
            for y in range(c, d + 1):
                p.drawLine(QPointF(a * TILE, y * TILE), QPointF(b * TILE, y * TILE))
        for tiles, tool in self.wet:
            c = QColor(*WET_PAINT.get(tool, (220, 160, 60)))
            c.setAlpha(200 if tool != "erase" else 90)
            for x, y in tiles:
                p.fillRect(self._rect((x, y, 1, 1)), c)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for lm in self.map.landmarks:
            if lm.radius:
                cx, cy = lm.centre()
                p.setPen(QPen(QColor(230, 210, 40, 150), 1.5 * one, Qt.PenStyle.DashLine))
                p.drawEllipse(QPointF(cx * TILE, cy * TILE), lm.radius * TILE, lm.radius * TILE)
        for r, col in self.marks:
            p.setPen(QPen(QColor(*getattr(Theme, col)), 2 * one))
            p.drawRect(self._rect(r))
        for r, main in self.outline:
            for c, k in ((QColor(0, 0, 0, 160), 4), (QColor(*Theme.AMBER_GLOW, 255 if main else 130), 2)):
                p.setPen(QPen(c, k * one))
                if isinstance(r, list):         # (an angled bridge, or the line dragged for it)
                    p.drawPolygon(QPolygonF([QPointF(x * TILE, y * TILE) for x, y in r]))
                else:
                    p.drawRect(self._rect(r))
        p.setPen(QPen(QColor(*Theme.AMBER_DIM), 2 * one))
        p.drawRect(QRectF(0, 0, n * TILE, n * TILE))
        f = QFont(self.font())
        f.setBold(True)
        f.setPixelSize(max(8, round(13 * one)))
        p.setFont(f)
        for i, (sx, sy) in enumerate(self.map.start_positions):
            at = QPointF((sx + 1.5) * TILE, sy * TILE - 14 * one)
            p.setPen(QPen(QColor(255, 255, 255), 1.5 * one))
            p.setBrush(QColor(*data.PLAYER_COLORS[i % len(data.PLAYER_COLORS)]))
            r = 11 * one
            p.drawEllipse(at, r, r)
            p.drawText(QRectF(at.x() - r, at.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, str(i + 1))


_PIXMAPS: Dict[int, tuple] = {}


def _pixmap_of(s: pygame.Surface, keep: bool = True):
    """The Qt picture of a sprite (made once; ``keep=False``: only while its surface lives)."""
    hit = _PIXMAPS.get(id(s))
    if hit is None or hit[0] is not s:
        if len(_PIXMAPS) > 400:
            _PIXMAPS.clear()
        hit = _PIXMAPS[id(s)] = (s, look.pixmap(s))
    return hit[1]


# -- pictures for the tool buttons ---------------------------------------------------------

_ICONS: Dict[str, object] = {}
#: where the sample map shows every tool: (centre x, y in tiles, tiles across)
_SPOTS = {"sand": (4, 58, 3), "dirt": (8, 6, 3), "rock": (16, 6, 3), "road": (24, 6, 3), "rubble": (32, 6, 3),
          "water": (42, 8, 4), "ford": (53, 9, 5), "mountain": (9, 18.2, 7), "dunes": (20, 18, 6),
          "forest": (30, 18, 6), "wrecks": (40, 18, 6), "flat": (56, 22, 3), "plateau": (10, 31, 9),
          "high": (27, 29.5, 13), "ramp": (10, 34.3, 4), "bridge_high": (47.5, 28, 8), "bridge_low": (47.5, 34.5, 8), "rail": (20, 44, 4),
          "start": (9.5, 45, 5), "oil": (29, 44, 4), "barrel": (36.5, 43.2, 1.6), "ruin": (43, 43.5, 4.4),
          "landmark": (54.5, 45, 9.5),
          "oil_deep": (7, 55, 4), "oil_rich": (15, 55, 4), "oil_sea": (56, 57, 4),
          "building": (24.5, 55.3, 4.2), "unit": (33.5, 55.5, 1.9)}


def _sample() -> GameMap:
    s = cm.MapSource(64, seed=3)
    d = mapdoc.MapDocument()
    d.reset(s)
    for tool, r in (("dirt", (5, 3, 7, 7)), ("rock", (13, 3, 7, 7)), ("road", (22, 3, 6, 6)),
                    ("rubble", (30, 3, 6, 6)), ("water", (38, 4, 9, 9)), ("water", (50, 5, 8, 9)),
                    ("ford", (52, 5, 3, 9)), ("mountain", (6, 16, 7, 6)), ("dunes", (17, 15, 7, 7)),
                    ("water", (52, 53, 8, 8)), ("forest", (27, 15, 7, 7)), ("wrecks", (37, 15, 7, 7)), ("plateau", (6, 27, 9, 8)),
                    ("plateau", (21, 25, 13, 11)), ("high", (24, 27, 7, 6)), ("water", (45, 22, 5, 16))):
        d.paint(tool, tiles_of(r))
        d.end()
    d.stamp("ramp", 10, 34)
    d.stamp("bridge", 47, 28, (2, True))
    d.stamp("bridge", 47, 34, (2, False))
    d.rail([(x, 44) for x in range(14, 27)])
    d.stamp("start", 9, 44)
    d.stamp("oil", 28, 43, "normal")
    d.stamp("oil", 6, 54, "deep")
    d.stamp("oil", 14, 54, "rich")
    d.stamp("oil", 55, 56, "sea")
    d.stamp("building", 24, 55, ("vehicle_factory", 0))
    d.stamp("unit", 33, 55, ("heavy", 0))
    d.stamp("barrel", 36, 43, 800)
    d.stamp("ruin", 43, 43, (3, 3))
    d.stamp("landmark", 55, 45, ("military", 0))
    return s.build()


def icons(px: int = 40) -> Dict[str, object]:
    """A picture of what every tool makes, cut out of a sample map."""
    if _ICONS:
        return _ICONS
    look._sprites()
    v = MapView()
    v.map = _sample()
    v.terrain = Terrain(v.map)
    v.zoom, v._pix_zoom = 1.0, 1.0
    from PySide6.QtGui import QPixmap
    whole = pygame.Surface((64 * TILE, 64 * TILE))
    v.terrain.draw(whole, 0, 0, whole.get_rect())
    big = look.pixmap(whole)
    p = QPainter(big)
    v._draw_objects(p)
    p.end()
    for k, (x, y, w) in _SPOTS.items():
        s = w * TILE
        r = QRectF(x * TILE - s / 2, y * TILE - s / 2, s, s)
        out = QPixmap(px, px)
        q = QPainter(out)
        q.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        q.drawPixmap(QRectF(0, 0, px, px), big, r)
        q.end()
        _ICONS[k] = out
    out = QPixmap(px, px)                       # the eraser and the hand
    for k in ("erase", "move"):
        out = QPixmap(px, px)
        out.fill(QColor(*Theme.INSET))
        q = QPainter(out)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        c, a = px / 2, px * 0.28
        q.setPen(QPen(QColor(*(Theme.BAD if k == "erase" else Theme.AMBER)), px / 9))
        if k == "erase":
            q.drawLine(QPointF(c - a, c - a), QPointF(c + a, c + a))
            q.drawLine(QPointF(c - a, c + a), QPointF(c + a, c - a))
        else:
            q.setPen(QPen(QColor(*Theme.AMBER), px / 14))
            for i in range(4):
                dx, dy = math.cos(i * math.pi / 2), math.sin(i * math.pi / 2)
                tip = QPointF(c + dx * a * 1.35, c + dy * a * 1.35)
                q.drawLine(QPointF(c, c), tip)
                for side in (-1, 1):
                    q.drawLine(tip, QPointF(tip.x() - dx * a * .45 - dy * a * .45 * side,
                                            tip.y() - dy * a * .45 + dx * a * .45 * side))
        q.end()
        _ICONS[k] = out
    return _ICONS
