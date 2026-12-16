"""The right-hand navigation panel (sidebar) and the map-view message ticker.

Top to bottom (see ARCHITECTURE.md section 8):

1. **minimap** - terrain thumbnail, fog of war, unit / building dots in team
   colours, white camera rectangle, attack pings. Left click / drag moves the
   camera, right click commands the selection.
2. **oil counter** - oil-drum icon and an animated count.
3. **energy bar** - produced vs consumed, colour coded, flashing when low.
4. **context panel** - selection info (name, owner, hp, state) and build /
   production buttons with icons, cost, hotkey, queue count, progress wipe,
   greyed-out state with the reason in the tooltip.
5. game clock and the **Menu** button.

The panel is drawn as a riveted, rusty metal plate with amber accents. Static
parts are cached; per frame only the dynamic read-outs are drawn.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import pygame

from . import data
from .settings import MINIMAP_SIZE, SIDEBAR_W, TILE
from .ui_widgets import (Button, Theme, blit_text, draw_rivet, draw_tooltip, fit_text,
                         inset_panel, metal_panel, text, wrap_text)

#: hotkeys of the context buttons, by grid position (row-major)
BUTTON_KEYS = (pygame.K_z, pygame.K_x, pygame.K_c, pygame.K_v, pygame.K_b, pygame.K_n, pygame.K_m,
               pygame.K_q, pygame.K_e, pygame.K_r, pygame.K_t)
BUTTON_KEY_NAMES = ("Z", "X", "C", "V", "B", "N", "M", "Q", "E", "R", "T")

#: unit abilities shown as a row of buttons below the selection info, with
#: their hotkeys (see ARCHITECTURE.md section 9)
ABILITY_KEYS = {"salvo": pygame.K_f, "mode": pygame.K_g, "unload": pygame.K_u,
                "rearm": pygame.K_r}
ABILITY_KEY_NAMES = {"salvo": "F", "mode": "G", "unload": "U", "rearm": "R"}
#: height of the ability button row
ABILITY_H = 46
#: context header height: full (picture, name, owner, hp, status) and compact
#: (small picture, name, hp - used by the construction menu when space is short)
HEADER_H = 78
HEADER_COMPACT_H = 40
#: the construction menu shrinks the header below this button height
BUILD_MIN_BUTTON_H = 52

_MSG_COLORS = {"info": Theme.TEXT, "good": Theme.GOOD, "warn": Theme.WARN, "bad": Theme.BAD}
MSG_LIFETIME = 5.0
MAX_MESSAGES = 6

PAD = (SIDEBAR_W - MINIMAP_SIZE) // 2

#: the sidebar grows with the window height between these heights ...
_SCALE_H0, _SCALE_H1 = 720, 1080
#: ... up to this width (the minimap grows with it)
SIDEBAR_W_MAX = 340


def sidebar_metrics(window_h: int) -> Tuple[int, int]:
    """``(sidebar width, minimap size)`` for a window ``window_h`` px high.

    ``SIDEBAR_W`` / ``MINIMAP_SIZE`` at 720p and below, growing linearly to
    ``SIDEBAR_W_MAX`` at 1080p and above, so the panel (names, buttons and
    minimap) does not look cramped on large screens.
    """
    t = (int(window_h) - _SCALE_H0) / float(_SCALE_H1 - _SCALE_H0)
    t = max(0.0, min(1.0, t))
    w = int(round(SIDEBAR_W + t * (SIDEBAR_W_MAX - SIDEBAR_W)))
    return w, w - 2 * PAD


def format_clock(t: float) -> str:
    t = max(0, int(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# notifications ticker
# ---------------------------------------------------------------------------

class Notifications:
    """Short messages shown in the top-left of the map view, fading out."""

    def __init__(self):
        self.items: List[list] = []    # [text, kind, age, count]
        self._plates: Dict[tuple, pygame.Surface] = {}

    def push(self, msg: str, kind: str = "info") -> None:
        for it in self.items:
            if it[0] == msg and it[2] < 2.5:
                it[2] = 0.0
                it[3] += 1
                return
        self.items.append([msg, kind, 0.0, 1])
        if len(self.items) > MAX_MESSAGES:
            self.items.pop(0)

    def update(self, dt: float) -> None:
        for it in self.items:
            it[2] += dt
        self.items = [it for it in self.items if it[2] < MSG_LIFETIME]

    def texts(self) -> List[str]:
        return [it[0] for it in self.items]

    def _plate(self, msg: str, kind: str, count: int) -> pygame.Surface:
        key = (msg, kind, count)
        bg = self._plates.get(key)
        if bg is None:
            label = msg if count == 1 else f"{msg}  x{count}"
            col = _MSG_COLORS.get(kind, Theme.TEXT)
            img = text(label, 16, col, bold=True, shadow=True)
            bg = pygame.Surface((img.get_width() + 18, img.get_height() + 6), pygame.SRCALPHA)
            bg.fill((12, 10, 8, 150))
            pygame.draw.rect(bg, col + (200,), (0, 0, 3, bg.get_height()))
            bg.blit(img, (10, 3))
            if len(self._plates) > 40:
                self._plates.clear()
            self._plates[key] = bg
        return bg

    def draw(self, surf: pygame.Surface, x: int, y: int) -> None:
        """Draw the messages stacked downwards from (x, y)."""
        for msg, kind, age, count in self.items:
            bg = self._plate(msg, kind, count)
            alpha = 255 if age < MSG_LIFETIME - 1.0 else int(255 * (MSG_LIFETIME - age))
            slide = int(max(0.0, 0.15 - age) / 0.15 * 30)
            bg.set_alpha(max(0, min(255, alpha)))
            surf.blit(bg, (x - slide, y))
            y += bg.get_height() + 3


# ---------------------------------------------------------------------------
# context buttons
# ---------------------------------------------------------------------------

class ActionButton:
    """One build / production / selection button of the context panel."""

    def __init__(self, rect: pygame.Rect, kind: str, role: str, faction: str, index: int,
                 key: Optional[str] = None):
        self.rect = rect
        self.kind = kind            # "build" | "train" | "type" | "ability"
        self.role = role            # unit / building role, or the ability name
        self.key = key              # hotkey label (abilities), else by grid position
        self.faction = faction
        self.index = index
        self.enabled = True
        self.reason = ""
        self.cost = 0
        self.affordable = True
        self.count = 0              # queued (train) / selected (type)
        self.progress: Optional[float] = None
        self.active = False         # placement / targeting in progress for this button
        self.name = ""
        self.status = ""            # abilities: second line (cooldown, bombs, ...)
        self.status_col = Theme.TEXT_DIM
        self.glyph = ""             # abilities: picture drawn on the button
        self.pips: Optional[Tuple[int, int]] = None   # abilities: (filled, total) bomb pips

    @property
    def hotkey_name(self) -> str:
        if self.key is not None:
            return self.key
        return BUTTON_KEY_NAMES[self.index] if self.index < len(BUTTON_KEY_NAMES) else ""


_overlays: Dict[tuple, pygame.Surface] = {}


def _overlay(size: Tuple[int, int], rgba: Tuple[int, int, int, int]) -> pygame.Surface:
    """Cached translucent rectangle."""
    key = (tuple(size), rgba)
    s = _overlays.get(key)
    if s is None:
        if len(_overlays) > 64:
            _overlays.clear()
        s = pygame.Surface(size, pygame.SRCALPHA)
        s.fill(rgba)
        _overlays[key] = s
    return s


def _fit_status(s: str, width: int) -> Tuple[str, int]:
    """(text, size) of an ability button's state line fitted into ``width`` px.

    Shrinks to 9 px first, then drops trailing words ("Boomstick Truck" ->
    "Boomstick"), and only then cuts with an ellipsis.
    """
    for size in (10, 9):
        if text(s, size, Theme.TEXT, True).get_width() <= width:
            return s, size
    words = s.split()
    while len(words) > 1:
        words.pop()
        short = " ".join(words)
        if text(short, 9, Theme.TEXT, True).get_width() <= width:
            return short, 9
    return fit_text(s, width, 9, True), 9


def _label_fit(name: str, width: int) -> Optional[Tuple[str, int]]:
    """``(name, font size)`` that shows ``name`` uncut in ``width`` px (11 or
    10 px font), or None if it does not fit even at the smaller size."""
    for size in (11, 10):
        if text(name, size, Theme.TEXT).get_width() <= width:
            return name, size
    return None


def _squeezed_label(name: str, width: int, col) -> pygame.Surface:
    """``name`` at 10 px, narrowed (down to 85 %) or else cut to ``width`` px."""
    img = text(name, 10, col)
    if img.get_width() <= width:
        return img
    if img.get_width() * 0.85 <= width:
        return pygame.transform.smoothscale(img, (width, img.get_height()))
    return text(fit_text(name, width, 10), 10, col)


def _wipe(size: Tuple[int, int], progress: float) -> pygame.Surface:
    """Clock-wipe overlay darkening the not-yet-done part."""
    w, h = size
    s = pygame.Surface(size, pygame.SRCALPHA)
    if progress >= 1.0:
        return s
    cx, cy = w / 2.0, h / 2.0
    R = math.hypot(w, h)
    a0 = -math.pi / 2 + progress * 2 * math.pi
    a1 = -math.pi / 2 + 2 * math.pi
    pts = [(cx, cy)]
    steps = max(2, int(24 * (1.0 - progress)) + 2)
    for i in range(steps + 1):
        a = a0 + (a1 - a0) * i / steps
        pts.append((cx + math.cos(a) * R, cy + math.sin(a) * R))
    pygame.draw.polygon(s, (0, 0, 0, 165), pts)
    return s


def weapon_text(d) -> str:
    """Weapon summary of a unit definition (abilities included)."""
    parts = [data.WEAPONS[w].name + _target_kinds((w,)) for w in d.weapons]
    if getattr(d, "bomb_load", None) is not None:
        bl = d.bomb_load
        parts.append(f"{bl.count} x {data.WEAPONS[bl.weapon].name}")
    if getattr(d, "salvo", None) is not None:
        parts.append(f"Salvo {d.salvo.count} x {data.WEAPONS[d.salvo.weapon].name}")
    return ", ".join(parts) or "Unarmed"


def _target_kinds(weapon_ids) -> str:
    """" (air only)" / " (ground only)" for single-domain weapons, else ""."""
    ws = [data.WEAPONS[w] for w in weapon_ids]
    if ws and not any(w.targets_ground for w in ws):
        return " (air only)"
    if ws and not any(w.targets_air for w in ws):
        return " (ground only)"
    return ""


def _draw_glyph(surf: pygame.Surface, kind: str, center, col) -> None:
    """Small vector picture of an ability (about 24 x 22 px around ``center``)."""
    cx, cy = int(center[0]), int(center[1])
    dark = (12, 10, 8)
    if kind == "salvo":
        for i in range(3):
            bx, by = cx - 10 + i * 6, cy + 7 - i * 3
            tip = (bx + 10, by - 10)
            pygame.draw.line(surf, dark, (bx, by), tip, 5)
            pygame.draw.line(surf, col, (bx, by), tip, 3)
            pygame.draw.polygon(surf, (240, 236, 220), [tip, (tip[0] - 4, tip[1]),
                                                        (tip[0], tip[1] + 4)])
            pygame.draw.circle(surf, (255, 120, 40), (bx - 1, by + 1), 2)
        return
    if kind in ("bomb", "rearm"):
        body = pygame.Rect(0, 0, 9, 15)
        body.center = (cx - (3 if kind == "rearm" else 0), cy + 2)
        fins = [(body.centerx, body.y + 2), (body.x - 2, body.y - 4),
                (body.right + 1, body.y - 4)]
        pygame.draw.polygon(surf, dark, fins)
        pygame.draw.polygon(surf, col, [(x, y + 1) for x, y in fins], 1)
        pygame.draw.ellipse(surf, dark, body.inflate(2, 2))
        pygame.draw.ellipse(surf, col, body)
        pygame.draw.line(surf, (255, 240, 200), (body.x + 2, body.y + 4), (body.x + 2, body.y + 9))
        if kind == "rearm":
            px, py = cx + 7, cy - 3
            pygame.draw.line(surf, dark, (px - 4, py), (px + 4, py), 5)
            pygame.draw.line(surf, dark, (px, py - 4), (px, py + 4), 5)
            pygame.draw.line(surf, Theme.GOOD, (px - 3, py), (px + 3, py), 3)
            pygame.draw.line(surf, Theme.GOOD, (px, py - 3), (px, py + 3), 3)
        return
    if kind == "transport":
        pygame.draw.line(surf, dark, (cx, cy - 11), (cx, cy + 1), 4)
        pygame.draw.line(surf, (200, 200, 205), (cx, cy - 11), (cx, cy + 1), 2)
        hook = pygame.Rect(cx - 7, cy - 2, 12, 12)
        pygame.draw.arc(surf, dark, hook.inflate(2, 2), math.pi, 2 * math.pi, 5)
        pygame.draw.arc(surf, col, hook, math.pi, 2 * math.pi, 3)
        pygame.draw.line(surf, col, (hook.x + 1, hook.centery), (hook.x + 1, hook.centery - 3), 3)
        return
    if kind == "unload":
        pts = [(cx, cy + 4), (cx - 7, cy - 3), (cx - 3, cy - 3), (cx - 3, cy - 10),
               (cx + 3, cy - 10), (cx + 3, cy - 3), (cx + 7, cy - 3)]
        pygame.draw.polygon(surf, dark, [(x + 1, y + 1) for x, y in pts])
        pygame.draw.polygon(surf, col, pts)
        pygame.draw.line(surf, dark, (cx - 10, cy + 8), (cx + 10, cy + 8), 4)
        pygame.draw.line(surf, (200, 190, 170), (cx - 10, cy + 8), (cx + 10, cy + 8), 2)
        return


# ---------------------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------------------

class Sidebar:
    """The navigation panel of the game scene.

    ``game`` must provide ``world``, ``pid``, ``camera``, ``terrain``,
    ``sprites``, ``input`` (an :class:`~wasteland.input.InputController`),
    ``app`` and ``open_pause_menu()``; ``sound`` is optional.
    """

    def __init__(self, game, rect: pygame.Rect):
        self.game = game
        self.notifications = Notifications()
        self.time = 0.0
        self.oil_shown: Optional[float] = None
        self._oil_flash = 0.0
        self._oil_dir = 0
        self.pings: List[list] = []          # [wx, wy, age]
        self._fog: Optional[pygame.Surface] = None
        self._fog_key = None
        self._fog_t = 1e9
        self._minimap_drag = False
        self.mm_size = MINIMAP_SIZE
        self._type_names = True
        self._multi_compact = False     # multi selection: compact header (many types)
        self.buttons: List[ActionButton] = []
        self.ability_buttons: List[ActionButton] = []
        self._ctx_key = None
        self._static: Optional[List[pygame.Surface]] = None   # "no signal" noise frames
        self._static_size = 0
        self.hover_button: Optional[ActionButton] = None
        self.hover_area: Optional[str] = None
        self._pressed: Optional[ActionButton] = None
        self._mode, self._subj = "none", None
        self.menu_button = Button((0, 0, 10, 10), "MENU", self.game.open_pause_menu, size=16)
        self.layout(rect)

    # ------------------------------------------------------------------
    # layout
    # ------------------------------------------------------------------
    def layout(self, rect: pygame.Rect) -> None:
        """Compute all sub-rectangles for a sidebar occupying ``rect``."""
        self.rect = pygame.Rect(rect)
        self.mm_size = max(64, self.rect.w - 2 * PAD)
        x, w = self.rect.x + PAD, self.mm_size
        H = self.rect.h
        self.minimap_rect = pygame.Rect(x, self.rect.y + PAD, w, self.mm_size)
        y = self.minimap_rect.bottom + 8
        self.oil_rect = pygame.Rect(x, y, w, 34)
        y = self.oil_rect.bottom + 6
        self.energy_rect = pygame.Rect(x, y, w, 40)
        y = self.energy_rect.bottom + 8
        bottom_h = 34
        self.ctx_rect = pygame.Rect(x, y, w, self.rect.bottom - y - bottom_h - 14)
        self.clock_rect = pygame.Rect(x, self.rect.bottom - bottom_h - 8, 104, bottom_h)
        self.menu_button.rect = pygame.Rect(self.clock_rect.right + 8, self.clock_rect.y,
                                            x + w - self.clock_rect.right - 8, bottom_h)
        self._bg = self._make_background(H)
        self._ctx_key = None
        self._fog_key = None
        cam = self.game.camera
        mm = self.mm_size
        self.mm_scale = mm / float(max(cam.map_px_w, cam.map_px_h, 1))
        self.mm_off = ((mm - cam.map_px_w * self.mm_scale) / 2.0,
                       (mm - cam.map_px_h * self.mm_scale) / 2.0)
        self._minimap_drag = False
        self._pressed = None

    def _make_background(self, H: int) -> pygame.Surface:
        W = self.rect.w
        bg = metal_panel(W, H, Theme.PANEL, rivets=False, seed=23, rust=1.4, border=3)
        bg = bg.copy()
        ox, oy = self.rect.x, self.rect.y
        # dark seam along the map edge
        pygame.draw.line(bg, (8, 7, 6), (0, 0), (0, H), 3)
        pygame.draw.line(bg, Theme.AMBER_DIM, (3, 0), (3, H), 1)
        for r in (self.minimap_rect, self.oil_rect, self.energy_rect, self.ctx_rect,
                  self.clock_rect):
            rr = r.move(-ox, -oy).inflate(6, 6)
            pygame.draw.rect(bg, (10, 9, 8), rr, 0)
            pygame.draw.rect(bg, (120, 110, 96), rr.move(1, 1), 1)
            pygame.draw.rect(bg, (8, 7, 6), rr, 1)
            inner = r.move(-ox, -oy)
            bg.blit(inset_panel(inner.w, inner.h), inner)
        # rivets along the sides of the plate
        for yy in range(18, H - 10, 64):
            draw_rivet(bg, 6, yy, 2)
            draw_rivet(bg, W - 6, yy, 2)
        # section captions
        for r, cap in ((self.oil_rect, "OIL"), (self.energy_rect, "ENERGY")):
            rr = r.move(-ox, -oy)
            blit_text(bg, cap, (rr.x + 40, rr.y + 3), 11, Theme.AMBER_DIM, bold=True, shadow=False)
        self._drum = self._make_drum()
        self._bolt = self._make_bolt()
        return bg.convert() if pygame.display.get_surface() is not None else bg

    @staticmethod
    def _make_drum() -> pygame.Surface:
        s = pygame.Surface((26, 30), pygame.SRCALPHA)
        body = pygame.Rect(3, 4, 20, 23)
        pygame.draw.rect(s, (20, 18, 16), body.inflate(2, 2), border_radius=3)
        for i in range(body.w):
            t = i / (body.w - 1)
            k = 0.55 + 0.6 * math.sin(t * math.pi) ** 0.7
            col = (int(150 * k), int(40 * k), int(26 * k))
            pygame.draw.line(s, col, (body.x + i, body.y + 2), (body.x + i, body.bottom - 3))
        for yy in (body.y + 8, body.y + 15):
            pygame.draw.line(s, (60, 16, 10), (body.x, yy), (body.right - 1, yy), 2)
            pygame.draw.line(s, (220, 120, 90), (body.x + 2, yy - 1), (body.right - 4, yy - 1), 1)
        pygame.draw.ellipse(s, (70, 22, 14), (body.x, body.y - 2, body.w, 7))
        pygame.draw.ellipse(s, (200, 80, 50), (body.x + 1, body.y - 1, body.w - 2, 5), 1)
        pygame.draw.circle(s, (40, 12, 8), (body.x + 6, body.y + 1), 2)
        # oil drop label
        cx, cy = body.centerx, body.y + 11
        pygame.draw.polygon(s, (250, 196, 64), [(cx, cy - 3), (cx + 3, cy + 2), (cx - 3, cy + 2)])
        pygame.draw.circle(s, (250, 196, 64), (cx, cy + 2), 3)
        return s

    @staticmethod
    def _make_bolt() -> pygame.Surface:
        s = pygame.Surface((22, 30), pygame.SRCALPHA)
        pts = [(13, 1), (3, 17), (10, 17), (7, 29), (19, 11), (12, 11), (16, 1)]
        pygame.draw.polygon(s, (20, 16, 8), [(x + 1, y + 1) for x, y in pts])
        pygame.draw.polygon(s, (255, 214, 60), pts)
        pygame.draw.polygon(s, (120, 70, 10), pts, 1)
        return s

    # ------------------------------------------------------------------
    # world events -> messages / pings
    # ------------------------------------------------------------------
    def notify(self, msg: str, kind: str = "info") -> None:
        self.notifications.push(msg, kind)

    def ping(self, wx: float, wy: float) -> None:
        self.pings.append([wx, wy, 0.0])
        if len(self.pings) > 8:
            self.pings.pop(0)

    def radar_online(self) -> bool:
        """Does the minimap work? It needs a completed, powered com station
        (``World.has_radar``), with or without fog of war."""
        world = self.game.world
        has = getattr(world, "has_radar", None)
        return bool(has(self.game.pid)) if has is not None else True

    def _radar_name(self) -> str:
        """The player's faction name of the radar building ("Com Station")."""
        faction = self.game.world.players[self.game.pid].faction
        for role in data.CONSTRUCTION_MENU:
            d = data.building_def(faction, role)
            if getattr(d, "provides_radar", False):
                return d.name
        return "Com Station"

    def radar_hint(self) -> str:
        """Why the minimap shows no signal (second line of the placeholder)."""
        world = self.game.world
        name = self._radar_name()
        stations = [b for b in world.buildings_of(self.game.pid)
                    if getattr(b.defn, "provides_radar", False)]
        if any(b.complete for b in stations):
            return f"{name} needs power"
        if stations:
            return f"{name} under construction"
        return f"Build a {name}"

    def handle_world_event(self, ev: dict) -> None:
        """Turn a world event into a ticker message / minimap ping."""
        pid = self.game.pid
        world = self.game.world
        t = ev.get("type")
        faction = world.players[pid].faction
        if t == "destroyed":
            role = ev.get("role", "")
            if ev.get("kind") == "building":
                if ev.get("pid") == pid:
                    name = data.building_def(faction, role).name if role in data.BUILDING_ROLES else "Building"
                    self.notify(f"{name} destroyed", "bad")
                elif ev.get("by") == pid:
                    ef = world.players[ev.get("pid", 1)].faction
                    name = data.building_def(ef, role).name if role in data.BUILDING_ROLES else "building"
                    self.notify(f"Enemy {name} destroyed", "good")
            elif ev.get("pid") == pid and role in ("harvester", "bulldozer"):
                self.notify(f"{data.unit_def(faction, role).name} lost", "bad")
            return
        if t == "field_depleted":
            self.notify("An oil field has run dry", "info")
            return
        if ev.get("pid") != pid:
            return
        if t == "building_complete":
            role = ev.get("role", "")
            self.notify(f"Construction complete: {data.building_def(faction, role).name}", "good")
        elif t == "unit_ready":
            role = ev.get("role", "")
            self.notify(f"Unit ready: {data.unit_def(faction, role).name}", "good")
        elif t == "insufficient_oil":
            self.notify("Insufficient oil", "warn")
        elif t == "low_power":
            self.notify("Low power - build more power plants", "warn")
        elif t == "cannot_build":
            self.notify(str(ev.get("reason", "Cannot build")), "warn")
        elif t == "radar":
            if ev.get("online"):
                self.notify("Radar online", "good")
            else:
                low = world.players[pid].low_power
                self.notify("Radar offline - low power" if low else "Radar offline", "warn")
        elif t == "reloaded":
            if ev.get("ability") == "salvo":
                self.notify("Rocket salvo ready", "info")
            else:
                self.notify("Bombs reloaded", "info")
        elif t == "repair_finished":
            u = world.get(ev.get("id"))
            name = u.defn.name if u is not None else "Unit"
            self.notify(f"Repair complete: {name}", "good")
        elif t == "repair_aborted":
            self.notify("Repair aborted - no oil", "warn")
        elif t == "no_rearm_pad":
            self.notify("No heliport to rearm", "warn")
        elif t == "unload_failed":
            self.notify("No room to set down", "warn")
        elif t == "under_attack":
            e = world.get(ev.get("id"))
            is_base = e is not None and e.kind == "building"
            self.notify("Base under attack!" if is_base else "Unit under attack!", "bad")
            if "x" in ev and "y" in ev:
                self.ping(float(ev["x"]), float(ev["y"]))

    # ------------------------------------------------------------------
    # context buttons
    # ------------------------------------------------------------------
    def _context(self):
        """(mode, subject) for the context panel.

        mode: "none" | "build" (dozers) | "produce" (own complete producer) |
        "building" | "unit" | "multi".
        """
        inp = self.game.input
        ents = inp.entities()
        pid = self.game.pid
        if not ents:
            return "none", None
        if len(ents) == 1:
            return self._context_single(ents[0])
        units = [e for e in ents if e.kind == "unit" and e.owner == pid]
        if len(units) != len(ents):
            # a building / enemy never shares the selection (InputController
            # enforces that); should one slip through, never show it in the
            # unit-type panel
            if not units:
                return self._context_single(ents[0])
            if len(units) == 1:
                return self._context_single(units[0])
            ents = units
        if all(e.defn.can_build for e in ents):
            return "build", ents
        return "multi", ents

    def _context_single(self, e):
        pid = self.game.pid
        if e.owner == pid and e.kind == "unit" and e.defn.can_build:
            return "build", [e]
        if e.owner == pid and e.kind == "building" and e.complete and e.defn.produces:
            return "produce", e
        return ("building" if e.kind == "building" else "unit"), e

    def _grid(self, n: int, top: int, bottom: int, max_h: int = 82, cols: int = 2,
              min_h: int = 40) -> List[pygame.Rect]:
        r = self.ctx_rect
        gap = 6
        rows = max(1, (n + cols - 1) // cols)
        bw = (r.w - 12 - gap * (cols - 1)) // cols
        avail = bottom - top
        bh = int(max(min_h, min(max_h, (avail - gap * (rows - 1)) / rows)))
        out = []
        for i in range(n):
            cx, cy = i % cols, i // cols
            out.append(pygame.Rect(r.x + 6 + cx * (bw + gap), top + cy * (bh + gap), bw, bh))
        return out

    def _header_h(self, mode: Optional[str] = None) -> int:
        if mode == "build" and self._compact_build():
            return HEADER_COMPACT_H
        if mode == "multi" and self._multi_compact:
            return HEADER_COMPACT_H
        return HEADER_H

    def _multi_layout(self, n: int, bottom: int) -> Tuple[bool, int, int]:
        """(compact header, columns, least button height) for the ``n`` type
        buttons of a multi selection above ``bottom``.

        Many types in a small window first get the compact header, then a
        fourth column and finally shorter buttons, so that every type stays
        clickable (also above an ability row).
        """
        min_h, gap = 34, 6
        cols0 = 2 if n <= 4 else 3
        for compact, cols in ((False, cols0), (True, cols0), (True, 4)):
            top = self.ctx_rect.y + (HEADER_COMPACT_H if compact else HEADER_H) + 4
            rows = max(1, (n + cols - 1) // cols)
            if rows * min_h + gap * (rows - 1) <= bottom - top:
                return compact, cols, min_h
        top = self.ctx_rect.y + HEADER_COMPACT_H + 4
        rows = max(1, (n + 3) // 4)
        return True, 4, max(18, (bottom - top - gap * (rows - 1)) // rows)

    def _compact_build(self) -> bool:
        """True if the construction menu needs the compact header so that its
        two columns of buttons stay tall enough (small windows)."""
        rows = (len(data.CONSTRUCTION_MENU) + 1) // 2
        avail = self.ctx_rect.h - HEADER_H - 4 - 6
        return (avail - 6 * (rows - 1)) / rows < BUILD_MIN_BUTTON_H

    def _rebuild_buttons(self, mode, subj) -> None:
        r = self.ctx_rect
        faction = self.game.world.players[self.game.pid].faction
        self.buttons = []
        abilities = self._abilities(mode, subj)
        bottom = r.bottom - 6 - (ABILITY_H + 6 if abilities else 0)
        self._multi_compact = False
        multi_cols, multi_min_h = 2, 34
        if mode == "multi":
            n_types = len({e.role for e in subj})
            self._multi_compact, multi_cols, multi_min_h = self._multi_layout(n_types, bottom)
        top = r.y + self._header_h(mode) + 4
        if mode == "build":
            roles = list(data.CONSTRUCTION_MENU)
            rects = self._grid(len(roles), top, bottom, min_h=34)
            self.buttons = [ActionButton(rc, "build", ro, faction, i)
                            for i, (rc, ro) in enumerate(zip(rects, roles))]
        elif mode == "produce":
            roles = list(subj.defn.produces)
            queue_h = 44
            rects = self._grid(len(roles), top, r.bottom - 6 - queue_h)
            self.buttons = [ActionButton(rc, "train", ro, subj.faction, i)
                            for i, (rc, ro) in enumerate(zip(rects, roles))]
        elif mode == "multi":
            roles = []
            for e in subj:
                if e.role not in roles:
                    roles.append(e.role)
            rects = self._grid(len(roles), top, bottom, max_h=62, cols=multi_cols,
                               min_h=multi_min_h)
            self.buttons = [ActionButton(rc, "type", ro, subj[0].faction, 99)
                            for rc, ro in zip(rects, roles)]
        self.ability_buttons = []
        if abilities:
            n = len(abilities)
            gap = 6
            y = r.bottom - 6 - ABILITY_H
            w = (r.w - 12 - gap * (n - 1)) // n
            for i, ab in enumerate(abilities):
                rc = pygame.Rect(r.x + 6 + i * (w + gap), y, w, ABILITY_H)
                self.ability_buttons.append(ActionButton(rc, "ability", ab, faction, 99,
                                                         ABILITY_KEY_NAMES[ab]))

    def _abilities(self, mode, subj) -> List[str]:
        """Ability buttons for the selected own units (in display order)."""
        pid = self.game.pid
        if mode == "unit":
            units = [subj] if subj.owner == pid else []
        elif mode == "multi":
            units = subj
        else:
            return []
        out = []
        if any(u.defn.salvo is not None for u in units):
            out.append("salvo")
        helis = [u for u in units if u.defn.can_transport or u.defn.can_bomb]
        if helis:
            out.append("mode")
            transport = (any(h.carried is not None for h in helis)
                         or all(h.heli_mode == "transport" for h in helis))
            out.append("unload" if transport else "rearm")
        return out

    def _refresh_buttons(self) -> None:
        mode, subj = self._context()
        key = (mode, subj.id if hasattr(subj, "id") else
               (tuple(sorted({e.role for e in subj})) if isinstance(subj, list) else None),
               self.ctx_rect.size, tuple(self._abilities(mode, subj)))
        if key != self._ctx_key:
            self._ctx_key = key
            self._rebuild_buttons(mode, subj)
            self.hover_button = None
        self._mode, self._subj = mode, subj
        world = self.game.world
        pid = self.game.pid
        player = world.players[pid]
        for b in self.buttons:
            if b.kind == "build":
                d = data.building_def(b.faction, b.role)
                b.name, b.cost = d.name, d.cost
                b.enabled, b.reason = world.can_build_role(pid, b.role)
                b.affordable = player.oil >= d.cost
                b.active = self.game.input.placement_role == b.role
                b.count, b.progress = 0, None
            elif b.kind == "train":
                d = data.unit_def(b.faction, b.role)
                b.name, b.cost = d.name, d.cost
                q = subj.queue
                b.enabled, b.reason = world.can_produce(pid, b.role)
                if b.enabled and len(q) >= data.MAX_QUEUE:
                    b.enabled, b.reason = False, "Queue is full"
                b.affordable = player.oil >= d.cost
                b.count = sum(1 for it in q if it.get("role") == b.role)
                b.progress = float(q[0].get("progress", 0.0)) if q and q[0].get("role") == b.role else None
            else:
                d = (data.unit_def(b.faction, b.role) if b.role in data.UNIT_ROLES
                     else data.building_def(b.faction, b.role))
                b.name, b.cost = d.name, 0
                b.count = sum(1 for e in subj if e.role == b.role)
                b.enabled, b.affordable = True, True
        for b in self.ability_buttons:
            self._refresh_ability(b)

    # -- abilities ----------------------------------------------------------
    def _ability_units(self, ability: str) -> list:
        """Selected own units an ability button acts on."""
        units = self.game.input.own_units()
        if ability == "salvo":
            return [u for u in units if u.defn.salvo is not None]
        return [u for u in units if u.defn.can_transport or u.defn.can_bomb]

    def _refresh_ability(self, b: ActionButton) -> None:
        """Label, state line, cooldown and enabled state of an ability button."""
        world = self.game.world
        units = self._ability_units(b.role)
        b.count, b.progress, b.pips, b.cost, b.status = 0, None, None, 0, ""
        b.enabled, b.affordable, b.reason = bool(units), True, ""
        b.status_col = Theme.TEXT_DIM
        b.active = False
        if b.role == "salvo":
            st = [world.ability_state(u.id).get("salvo", {}) for u in units]
            ready = sum(1 for x in st if x.get("ready"))
            b.name, b.glyph, b.count = "SALVO", "salvo", ready
            b.active = self.game.input.target_mode == "salvo"
            if ready:
                b.status = "READY" if ready == len(st) else f"{ready}/{len(st)} READY"
                b.status_col = Theme.GOOD
            elif any(x.get("firing") for x in st):
                b.status, b.status_col = "FIRING", Theme.AMBER_GLOW
            elif any(x.get("moving") for x in st):
                b.status, b.status_col = "MOVING IN", Theme.AMBER
            else:
                cds = [x.get("cooldown", 0.0) for x in st] or [0.0]
                b.status = f"RELOAD {int(math.ceil(min(cds)))} s"
                b.progress = max((x.get("progress", 0.0) for x in st), default=0.0)
                b.reason = f"Salvo reloading ({int(math.ceil(min(cds)))} s)"
            return
        hs = [world.ability_state(u.id).get("heli", {}) for u in units]
        modes = {h.get("mode") for h in hs}
        carrying = [u for u in units if u.carried is not None]
        if b.role == "mode":
            transport = modes == {"transport"}
            b.name = "TRANSPORT" if transport else ("BOMBER" if modes == {"bomber"} else "MIXED")
            b.glyph = "transport" if transport else "bomb"
            if transport:
                if carrying:
                    name = carrying[0].carried.defn.name
                    b.status = name if len(carrying) == 1 else f"{len(carrying)} carried"
                    b.status_col = Theme.AMBER
                    b.reason = "Unload the vehicle first"
                else:
                    b.status = "EMPTY"
            else:
                bombs = sum(h.get("bombs", 0) for h in hs if h.get("mode") == "bomber")
                total = sum(h.get("max_bombs", 0) for h in hs if h.get("mode") == "bomber")
                b.pips = (bombs, total)
                b.status = f"BOMBS {bombs}/{total}"
                b.status_col = Theme.AMBER if bombs else Theme.BAD
            return
        if b.role == "unload":
            b.name, b.glyph = "UNLOAD", "unload"
            b.enabled = bool(carrying)
            b.reason = "" if carrying else "Not carrying a vehicle"
            b.status = "SET DOWN" if carrying else "EMPTY"
            return
        # rearm
        b.name, b.glyph = "REARM", "rearm"
        bombers = [u for u in units if u.heli_mode == "bomber" and u.carried is None]
        reloading = [h for h in hs if h.get("rearm_state") == "reloading"]
        if reloading:
            prog = max(h.get("reload", 0.0) for h in reloading)
            b.status, b.status_col = f"LOAD {int(prog * 100)}%", Theme.AMBER
            b.progress = prog
        elif any(u.order == "rearm" for u in units):
            b.status, b.status_col = "RETURNING", Theme.AMBER
        need = [u for u in bombers if u.bombs < u.bombs_max and u.order != "rearm"]
        b.enabled = bool(need)
        if not need:
            if not bombers:
                b.reason = "Only bombers carry bombs"
            elif any(u.order == "rearm" for u in bombers):
                b.reason = "Rearming"
            else:
                b.reason = "Bombs fully loaded"
            if not b.status:
                b.status = "FULL" if bombers else "-"
        elif not b.status:
            b.status, b.status_col = "TO HELIPORT", Theme.TEXT_DIM

    def _click_ability(self, b: ActionButton, button: int) -> None:
        game = self.game
        world = game.world
        snd = getattr(game, "sound", None)
        units = self._ability_units(b.role)
        self._refresh_ability(b)
        if button == 3:
            if b.role == "salvo" and game.input.target_mode == "salvo":
                game.input.cancel_target_mode()
            return
        if not units:
            return
        if b.role == "salvo":
            if game.input.target_mode == "salvo":
                game.input.cancel_target_mode()
            elif not game.input.begin_salvo():
                self.notify(b.reason or "Salvo not ready", "warn")
                if snd:
                    snd.play("error")
                return
        elif b.role == "mode":
            ids = [u.id for u in units]
            new = "bomber" if all(u.heli_mode == "transport" for u in units) else "transport"
            ok = [i for i in ids if world.can_set_heli_mode(i, new)[0]]
            if not ok:
                reason = world.can_set_heli_mode(ids[0], new)[1]
                self.notify(reason or "Cannot switch mode", "warn")
                if snd:
                    snd.play("error")
                return
            world.cmd_set_heli_mode(ok, new)
            self.notify(f"{'Bomber' if new == 'bomber' else 'Transport'} mode", "info")
        elif b.role == "unload":
            carrying = [u for u in units if u.carried is not None]
            if not carrying:
                self.notify(b.reason or "Not carrying a vehicle", "warn")
                return
            for u in carrying:
                world.cmd_unload([u.id], u.x, u.y)
        else:
            if not b.enabled:
                self.notify(b.reason or "Not available", "warn")
                if snd:
                    snd.play("error")
                return
            world.cmd_rearm([u.id for u in units])
        if snd:
            snd.play("click", 0.6)

    def _click_button(self, b: ActionButton, button: int, shift: bool) -> None:
        game = self.game
        world = game.world
        snd = getattr(game, "sound", None)
        if b.kind == "type":
            ids = {e.id for e in self._subj if e.role == b.role}
            if button == 3 or shift:
                game.input.selection -= ids
            else:
                game.input.selection = ids
            if snd:
                snd.play("click", 0.6)
            return
        if button == 3:
            if b.kind == "train":
                bld = self._subj
                idx = max((i for i, it in enumerate(bld.queue) if it.get("role") == b.role),
                          default=None)
                if idx is not None:
                    world.cmd_cancel_train(bld.id, idx)
                    if snd:
                        snd.play("click", 0.6)
            elif b.kind == "build" and b.active:
                game.input.cancel_placement()
            return
        if not b.enabled:
            self.notify(b.reason or "Not available", "warn")
            if snd:
                snd.play("error")
            return
        if b.kind == "build":
            if b.active:
                game.input.cancel_placement()
            else:
                game.input.begin_placement(b.role)
            if snd:
                snd.play("click", 0.6)
        elif b.kind == "train":
            n = data.MAX_QUEUE if shift else 1
            for _ in range(n):
                if not world.cmd_train(self._subj.id, b.role):
                    break
            if snd:
                snd.play("click", 0.6)

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def reset_pointer(self) -> None:
        """Forget a minimap drag / pressed button whose release will not come."""
        self._minimap_drag = False
        self._pressed = None
        self.menu_button.pressed = False

    def wants_event(self, ev) -> bool:
        """Should this (mouse) event go to the sidebar?"""
        if self._minimap_drag or self._pressed is not None or self.menu_button.pressed:
            return True
        pos = getattr(ev, "pos", None)
        return pos is not None and self.rect.collidepoint(pos)

    def _minimap_world(self, pos) -> Tuple[float, float]:
        mx = (pos[0] - self.minimap_rect.x - self.mm_off[0]) / self.mm_scale
        my = (pos[1] - self.minimap_rect.y - self.mm_off[1]) / self.mm_scale
        cam = self.game.camera
        return (min(max(mx, 0.0), cam.map_px_w), min(max(my, 0.0), cam.map_px_h))

    def handle_event(self, ev) -> bool:
        """Mouse events inside the sidebar and button hotkeys."""
        if self.menu_button.handle_event(ev):
            return True
        shift = self.game.app.shift_held()
        if ev.type == pygame.KEYDOWN:
            mods = getattr(ev, "mod", 0)
            if mods & pygame.KMOD_CTRL or mods & pygame.KMOD_ALT:
                return False
            if ev.key in ABILITY_KEYS.values():
                self._refresh_buttons()
                for b in self.ability_buttons:
                    if ABILITY_KEYS[b.role] == ev.key:
                        self._click_ability(b, 1)
                        return True
            if ev.key in BUTTON_KEYS:
                self._refresh_buttons()
                idx = BUTTON_KEYS.index(ev.key)
                for b in self.buttons:
                    if b.index == idx:
                        self._click_button(b, 1, bool(mods & pygame.KMOD_SHIFT) or shift)
                        return True
            return False
        if ev.type == pygame.MOUSEMOTION:
            self._update_hover(ev.pos)
            if self._minimap_drag:
                self.game.camera.center_on(*self._minimap_world(ev.pos))
            return self.rect.collidepoint(ev.pos)
        if ev.type == pygame.MOUSEBUTTONDOWN:
            if not self.rect.collidepoint(ev.pos):
                return False
            if self.minimap_rect.collidepoint(ev.pos):
                if not self.radar_online():
                    return True         # "no signal": the minimap does nothing
                wx, wy = self._minimap_world(ev.pos)
                if ev.button == 1:
                    self._minimap_drag = True
                    self.game.camera.center_on(wx, wy)
                elif ev.button == 3:
                    self.game.input.command_at(wx, wy, force_move=self.game.app.ctrl_held(),
                                               minimap=True)
                return True
            self._refresh_buttons()
            for b in self.buttons + self.ability_buttons:
                if b.rect.collidepoint(ev.pos) and ev.button in (1, 3):
                    self._pressed = b
                    if b.kind == "ability":
                        self._click_ability(b, ev.button)
                    else:
                        self._click_button(b, ev.button, shift)
                    return True
            return True
        if ev.type == pygame.MOUSEBUTTONUP:
            if self._minimap_drag and ev.button == 1:
                self._minimap_drag = False
                return True
            if self._pressed is not None:
                self._pressed = None
                return True
            return self.rect.collidepoint(ev.pos)
        return False

    def _update_hover(self, pos) -> None:
        self.hover_button = None
        self.hover_area = None
        if not self.rect.collidepoint(pos):
            return
        for b in self.buttons + self.ability_buttons:
            if b.rect.collidepoint(pos):
                self.hover_button = b
                return
        if self.minimap_rect.collidepoint(pos) and not self.radar_online():
            self.hover_area = "minimap"
        elif self.oil_rect.collidepoint(pos):
            self.hover_area = "oil"
        elif self.energy_rect.collidepoint(pos):
            self.hover_area = "energy"

    # ------------------------------------------------------------------
    # update
    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        self.time += dt
        self.notifications.update(dt)
        self.menu_button.update(dt)
        for p in self.pings:
            p[2] += dt
        self.pings = [p for p in self.pings if p[2] < 3.0]
        oil = float(self.game.world.players[self.game.pid].oil)
        if self.oil_shown is None:
            self.oil_shown = oil
        diff = oil - self.oil_shown
        if abs(diff) < 0.5:
            self.oil_shown = oil
        else:
            step = max(abs(diff) * min(1.0, dt * 5.0), 260.0 * dt)
            self.oil_shown += math.copysign(min(abs(diff), step), diff)
            self._oil_dir = 1 if diff > 0 else -1
            self._oil_flash = 0.35
        self._oil_flash = max(0.0, self._oil_flash - dt)
        self._fog_t += dt
        self._refresh_buttons()
        self._update_hover(self.game.app.mouse_pos)

    # ------------------------------------------------------------------
    # drawing
    # ------------------------------------------------------------------
    def draw(self, surf: pygame.Surface) -> None:
        surf.blit(self._bg, self.rect.topleft)
        self._draw_minimap(surf)
        self._draw_oil(surf)
        self._draw_energy(surf)
        self._draw_context(surf)
        self._draw_bottom(surf)

    def draw_notifications(self, surf: pygame.Surface, view_rect: pygame.Rect) -> None:
        self.notifications.draw(surf, view_rect.x + 12, view_rect.y + 10)

    def draw_tooltip(self, surf: pygame.Surface) -> None:
        """Tooltip for the hovered sidebar element (drawn over the map)."""
        b = self.hover_button
        pos = self.game.app.mouse_pos
        world = self.game.world
        player = world.players[self.game.pid]
        if b is not None:
            lines: List[Tuple[str, tuple]] = []
            if b.kind == "build":
                d = data.building_def(b.faction, b.role)
                lines.append((f"Cost: {d.cost} oil", Theme.AMBER if b.affordable else Theme.BAD))
                pw = f"+{d.power}" if d.power > 0 else str(d.power)
                lines.append((f"Energy: {pw}  |  Size: {d.footprint[0]}x{d.footprint[1]}", Theme.TEXT_DIM))
                lines.append((d.description, Theme.TEXT))
                if not b.enabled:
                    lines.append((b.reason, Theme.BAD))
                elif not b.affordable:
                    lines.append(("Insufficient oil", Theme.BAD))
                else:
                    lines.append((f"Click or [{b.hotkey_name}], then place on the map", Theme.TEXT_DIM))
            elif b.kind == "train":
                d = data.unit_def(b.faction, b.role)
                lines.append((f"Cost: {d.cost} oil  |  Time: {d.build_time:.0f}s",
                              Theme.AMBER if b.affordable else Theme.BAD))
                lines.append((f"Weapon: {weapon_text(d)}", Theme.TEXT_DIM))
                lines.append((f"Armour: {d.armor}", Theme.TEXT_DIM))
                lines.append((d.description, Theme.TEXT))
                if not b.enabled:
                    lines.append((b.reason, Theme.BAD))
                else:
                    lines.append((f"Left-click [{b.hotkey_name}]: queue one", Theme.TEXT_DIM))
                    lines.append((f"Shift-click: queue {data.MAX_QUEUE}", Theme.TEXT_DIM))
                    lines.append(("Right-click: cancel (refund)", Theme.TEXT_DIM))
            elif b.kind == "ability":
                title = self._ability_tooltip(b, lines)
                draw_tooltip(surf, (self.rect.x, b.rect.centery), lines, 280, title)
                return
            else:
                lines.append((f"{b.count} selected", Theme.TEXT))
                lines.append(("Click: select only these. Right-click: deselect", Theme.TEXT_DIM))
            draw_tooltip(surf, (self.rect.x, b.rect.centery), lines, 270, b.name)
        elif self.hover_area == "energy":
            pr, co = player.power_produced, player.power_consumed
            lines = [(f"Produced: {pr}", Theme.GOOD), (f"Consumed: {co}", Theme.WARN)]
            if player.low_power:
                lines.append(("LOW POWER: production at half speed, light towers offline. "
                              "Build power plants!", Theme.BAD))
            draw_tooltip(surf, (self.rect.x, self.energy_rect.centery), lines, 260, "Energy")
        elif self.hover_area == "minimap":
            lines = [(f"The minimap needs radar: a completed, powered {self._radar_name()}.",
                      Theme.TEXT),
                     (self.radar_hint(), Theme.AMBER)]
            draw_tooltip(surf, (self.rect.x, self.minimap_rect.centery), lines, 260,
                         "No signal")
        elif self.hover_area == "oil":
            lines = [("Oil pays for buildings and units. Plant oil rigs on oil fields; "
                      "harvesters bring the oil to a refinery.", Theme.TEXT)]
            draw_tooltip(surf, (self.rect.x, self.oil_rect.centery), lines, 260,
                         f"Oil: {int(player.oil)}")

    def _ability_tooltip(self, b: ActionButton, lines: list) -> str:
        """Tooltip lines of an ability button; returns the title."""
        key = b.hotkey_name
        if b.role == "salvo":
            sd = data.SalvoDef()
            units = self._ability_units("salvo")
            if units and units[0].defn.salvo is not None:
                sd = units[0].defn.salvo
            w = data.WEAPONS[sd.weapon]
            lines.append((f"{sd.count} rockets on a ground area: {w.damage} damage each, "
                          f"heavy splash. Ground targets only.", Theme.TEXT))
            lines.append((f"Range {sd.range:g} tiles (drives closer if needed), "
                          f"reload {sd.reload:g} s", Theme.TEXT_DIM))
            lines.append((f"[{key}] then left-click the target area. "
                          "Right-click or Esc cancels.", Theme.TEXT_DIM))
            if not b.count and b.reason:
                lines.append((b.reason, Theme.BAD))
            return "Rocket Salvo"
        if b.role == "mode":
            lines.append(("Bomber: right-click an enemy or the ground for a bomb run "
                          "(6 bombs in a line), then rearm at a heliport.", Theme.TEXT))
            lines.append(("Transport: right-click an own vehicle to lift it, then "
                          "right-click the ground to set it down.", Theme.TEXT))
            lines.append((f"[{key}] switches the mode. Ctrl + right-click: move only.",
                          Theme.TEXT_DIM))
            if b.reason:
                lines.append((b.reason, Theme.WARN))
            return f"Mode: {b.name.title()}"
        if b.role == "unload":
            lines.append(("Set the carried vehicle down right here. Right-click the "
                          "ground to set it down elsewhere.", Theme.TEXT))
            lines.append((f"[{key}]", Theme.TEXT_DIM))
            return "Unload"
        lines.append(("Fly to the nearest heliport and reload the bombs now.", Theme.TEXT))
        lines.append((f"[{key}]", Theme.TEXT_DIM))
        if not b.enabled and b.reason:
            lines.append((b.reason, Theme.WARN))
        return "Rearm"

    # -- minimap ------------------------------------------------------------
    def _fog_overlay(self) -> Optional[pygame.Surface]:
        world = self.game.world
        if not world.fog_of_war:
            return None
        if self._fog is not None and self._fog_t < 0.25:
            return self._fog
        self._fog_t = 0.0
        p = world.players[self.game.pid]
        m = world.map
        n = m.width * m.height
        code = (int.from_bytes(bytes(p.explored), "big")
                + 2 * int.from_bytes(bytes(p.visible), "big")).to_bytes(n, "big")
        if code == self._fog_key and self._fog is not None:
            return self._fog
        self._fog_key = code
        alpha = code.translate(_MM_FOG_TABLE)
        buf = bytearray(n * 4)
        buf[3::4] = alpha
        small = pygame.image.frombuffer(bytes(buf), (m.width, m.height), "RGBA")
        size = (max(1, int(round(m.width * TILE * self.mm_scale))),
                max(1, int(round(m.height * TILE * self.mm_scale))))
        self._fog = pygame.transform.smoothscale(small, size)
        return self._fog

    def _static_frames(self) -> List[pygame.Surface]:
        """Pre-rendered "no signal" noise frames (blocky, greenish CRT static)."""
        mm = self.mm_size
        if self._static is not None and self._static_size == mm:
            return self._static
        n = max(16, mm // 3)
        rng = random.Random(4077)
        lut_r = bytes(int(14 + 70 * (v / 255.0) ** 1.6) for v in range(256))
        lut_g = bytes(int(18 + 92 * (v / 255.0) ** 1.6) for v in range(256))
        lut_b = bytes(int(14 + 66 * (v / 255.0) ** 1.6) for v in range(256))
        frames = []
        for _ in range(4):
            raw = bytes(rng.getrandbits(8) for _ in range(n * n))
            buf = bytearray(n * n * 3)
            buf[0::3] = raw.translate(lut_r)
            buf[1::3] = raw.translate(lut_g)
            buf[2::3] = raw.translate(lut_b)
            small = pygame.image.frombuffer(bytes(buf), (n, n), "RGB")
            frames.append(pygame.transform.scale(small, (mm, mm)))
        # scanlines and a dark vignette, baked into a shared overlay
        over = pygame.Surface((mm, mm), pygame.SRCALPHA)
        for y in range(0, mm, 3):
            pygame.draw.line(over, (0, 0, 0, 90), (0, y), (mm, y))
        for i in range(14):
            a = int(14 * (14 - i) / 14.0 * 1.6)
            pygame.draw.rect(over, (0, 0, 0, a), (i, i, mm - 2 * i, mm - 2 * i), 1)
        for f in frames:
            f.blit(over, (0, 0))
        self._static = [f.convert() if pygame.display.get_surface() is not None else f
                        for f in frames]
        self._static_size = mm
        return self._static

    def _draw_no_signal(self, surf: pygame.Surface) -> None:
        """Minimap placeholder without radar: CRT static and a "NO SIGNAL" plate."""
        r = self.minimap_rect
        frames = self._static_frames()
        surf.blit(frames[int(self.time * 14) % len(frames)], r)
        old_clip = surf.get_clip()
        surf.set_clip(r)
        # a brighter band rolling down the screen
        band_y = r.y + int((self.time * 46) % (r.h + 40)) - 20
        surf.blit(_overlay((r.w, 14), (190, 230, 190, 22)), (r.x, band_y))
        surf.blit(_overlay((r.w, 4), (220, 255, 220, 26)), (r.x, band_y + 5))
        # plate in the middle
        plate = pygame.Rect(0, 0, min(r.w - 24, 196), 62)
        plate.center = r.center
        surf.blit(_overlay(plate.size, (10, 9, 8, 215)), plate)
        pygame.draw.rect(surf, Theme.AMBER_DIM, plate, 1)
        pygame.draw.rect(surf, (6, 6, 5), plate.inflate(2, 2), 1)
        on = int(self.time * 2.5) % 2 == 0
        led = (plate.x + 14, plate.y + 19)
        pygame.draw.circle(surf, (40, 8, 6), led, 5)
        pygame.draw.circle(surf, (255, 64, 40) if on else (110, 26, 18), led, 4)
        if on:
            pygame.draw.circle(surf, (255, 190, 170), (led[0] - 1, led[1] - 1), 1)
        flicker = (255, 92, 60) if int(self.time * 9) % 11 else (150, 60, 44)
        blit_text(surf, "NO SIGNAL", (plate.centerx + 8, plate.y + 19), 20, flicker, bold=True,
                  anchor="center")
        hint = fit_text(self.radar_hint(), plate.w - 16, 12)
        blit_text(surf, hint, (plate.centerx, plate.y + 45), 12, Theme.AMBER, anchor="center",
                  shadow=False)
        surf.set_clip(old_clip)
        pygame.draw.rect(surf, Theme.AMBER_DIM, r.inflate(2, 2), 1)

    def _draw_minimap(self, surf: pygame.Surface) -> None:
        game = self.game
        world = game.world
        r = self.minimap_rect
        if not self.radar_online():
            self._draw_no_signal(surf)
            return
        base = game.terrain.minimap_base(self.mm_size)
        surf.blit(base, r)
        old_clip = surf.get_clip()
        surf.set_clip(r)
        ox, oy = r.x + self.mm_off[0], r.y + self.mm_off[1]
        k = self.mm_scale
        pid = game.pid
        sel = game.input.selection
        for e in world.entities.values():
            if not e.alive:
                continue
            if e.owner != pid and not world.is_visible_to(e, pid):
                continue
            col = world.players[e.owner].color
            if e.kind == "building":
                rect = pygame.Rect(int(ox + e.tx * TILE * k), int(oy + e.ty * TILE * k),
                                   max(3, int(e.w * TILE * k)), max(3, int(e.h * TILE * k)))
                pygame.draw.rect(surf, (10, 10, 10), rect.inflate(2, 2))
                pygame.draw.rect(surf, col if e.complete else tuple(c // 2 for c in col), rect)
                if e.id in sel:
                    pygame.draw.rect(surf, (255, 255, 255), rect.inflate(2, 2), 1)
            else:
                sz = 2 if e.is_infantry else 3
                x = int(ox + e.x * k) - 1
                y = int(oy + e.y * k) - 1
                c = (255, 255, 255) if e.id in sel else col
                surf.fill((10, 10, 10), (x - 1, y - 1, sz + 2, sz + 2))
                surf.fill(c, (x, y, sz, sz))
        # enemy structures remembered under the fog (drawn by the renderer too)
        renderer = getattr(game, "renderer", None)
        if renderer is not None and hasattr(renderer, "remembered_buildings"):
            for g in renderer.remembered_buildings(pid):
                col = world.players[g.owner].color
                rect = pygame.Rect(int(ox + g.tx * TILE * k), int(oy + g.ty * TILE * k),
                                   max(3, int(g.w * TILE * k)), max(3, int(g.h * TILE * k)))
                pygame.draw.rect(surf, (10, 10, 10), rect.inflate(2, 2))
                pygame.draw.rect(surf, col, rect)
        fog = self._fog_overlay()
        if fog is not None:
            surf.blit(fog, (int(ox), int(oy)))
        # attack pings
        for wx, wy, age in self.pings:
            if int(age * 4) % 2 == 0 or age < 1.0:
                rad = int(4 + 14 * ((age * 1.2) % 1.0))
                pygame.draw.circle(surf, (255, 60, 40), (int(ox + wx * k), int(oy + wy * k)), rad, 2)
        # camera rectangle
        cam = game.camera
        cr = pygame.Rect(int(ox + cam.x * k), int(oy + cam.y * k),
                         max(2, int(cam.view_rect.w * k)), max(2, int(cam.view_rect.h * k)))
        pygame.draw.rect(surf, (0, 0, 0), cr.move(1, 1), 1)
        pygame.draw.rect(surf, (250, 250, 240), cr, 1)
        surf.set_clip(old_clip)
        pygame.draw.rect(surf, Theme.AMBER_DIM, r.inflate(2, 2), 1)

    # -- oil / energy ---------------------------------------------------------
    def _draw_oil(self, surf: pygame.Surface) -> None:
        r = self.oil_rect
        surf.blit(self._drum, (r.x + 8, r.y + 2))
        val = int(round(self.oil_shown or 0))
        col = Theme.AMBER_GLOW
        if self._oil_flash > 0:
            col = (170, 255, 150) if self._oil_dir > 0 else (255, 140, 110)
        blit_text(surf, f"{val:,}", (r.right - 10, r.centery + 1), 24, col, bold=True,
                  anchor="midright")

    def _draw_energy(self, surf: pygame.Surface) -> None:
        r = self.energy_rect
        p = self.game.world.players[self.game.pid]
        pr, co = int(p.power_produced), int(p.power_consumed)
        low = p.low_power
        flash = low and int(self.time * 3) % 2 == 0
        surf.blit(self._bolt, (r.x + 10, r.y + 5))
        txt_col = Theme.BAD if low else Theme.TEXT
        num = blit_text(surf, f"{co} / {pr}", (r.right - 10, r.y + 3), 13, txt_col, bold=True,
                        anchor="topright", shadow=False)
        if not low:
            # "used 0 / 40": consumed of produced (the tooltip has the details)
            nx = num.x if isinstance(num, pygame.Rect) else r.right - 70
            blit_text(surf, "used", (nx - 4, r.y + 4), 11, Theme.TEXT_DIM, anchor="topright",
                      shadow=False)
        if low:
            # warning between the baked "ENERGY" caption and the numbers
            lab_col = Theme.BAD if flash else (150, 60, 50)
            right = (num.x if isinstance(num, pygame.Rect) else r.right - 70) - 8
            left = r.x + 40 + text("ENERGY", 11, Theme.AMBER_DIM, bold=True).get_width() + 6
            label = "LOW POWER"
            if right - text(label, 11, lab_col, bold=True).get_width() < left:
                label = "LOW!"
            blit_text(surf, label, (right, r.y + 3), 11, lab_col, bold=True, anchor="topright",
                      shadow=False)
        bar = pygame.Rect(r.x + 40, r.y + 19, r.w - 50, 13)
        pygame.draw.rect(surf, (8, 8, 7), bar)
        full = max(pr, co, 1)
        prod_w = int((bar.w - 2) * pr / full)
        cons_w = int((bar.w - 2) * co / full)
        ratio = co / pr if pr > 0 else (2.0 if co > 0 else 0.0)
        if ratio <= 0.8:
            col = (96, 200, 80)
        elif ratio <= 1.0:
            col = (232, 196, 60)
        else:
            col = (230, 60, 44) if not flash else (255, 120, 90)
        inner_h = bar.h - 2
        # the produced capacity is a bright fill: plenty of power = a full bar
        if prod_w > 0:
            pygame.draw.rect(surf, col, (bar.x + 1, bar.y + 1, prod_w, inner_h))
            pygame.draw.line(surf, tuple(min(255, c + 60) for c in col),
                             (bar.x + 1, bar.y + 2), (bar.x + prod_w, bar.y + 2))
        # the consumed part of it is drawn dimmed ("used up")
        used_w = min(cons_w, prod_w)
        if used_w > 0:
            pygame.draw.rect(surf, tuple(int(c * 0.45) for c in col),
                             (bar.x + 1, bar.y + 1, used_w, inner_h))
            for xx in range(bar.x + 1, bar.x + 1 + used_w, 4):
                pygame.draw.line(surf, tuple(int(c * 0.3) for c in col),
                                 (xx, bar.y + 1), (xx, bar.bottom - 2))
        # demand above the supply: hatched red overflow
        if cons_w > prod_w:
            over = pygame.Rect(bar.x + 1 + prod_w, bar.y + 1, cons_w - prod_w, inner_h)
            pygame.draw.rect(surf, (150, 30, 24) if not flash else (240, 70, 50), over)
            for xx in range(over.x - 6, over.right, 6):
                pygame.draw.line(surf, (60, 10, 8), (max(over.x, xx), over.bottom - 1),
                                 (min(over.right - 1, xx + 6), over.y), 2)
            mx = bar.x + 1 + prod_w
            pygame.draw.line(surf, (240, 240, 220), (mx, bar.y - 2), (mx, bar.bottom + 1), 2)
        elif co > 0:
            # consumption marker
            mx = bar.x + 1 + cons_w
            pygame.draw.line(surf, (240, 240, 220), (mx, bar.y - 2), (mx, bar.bottom + 1), 2)
        for i in range(1, 4):
            tx = bar.x + bar.w * i // 4
            pygame.draw.line(surf, (0, 0, 0), (tx, bar.y + 1), (tx, bar.y + 3))
        pygame.draw.rect(surf, (90, 84, 74), bar, 1)

    # -- context panel --------------------------------------------------------
    def _draw_hp(self, surf, x, y, w, ratio) -> None:
        pygame.draw.rect(surf, (8, 8, 7), (x, y, w, 8))
        col = (80, 210, 70) if ratio > 0.6 else ((230, 200, 50) if ratio > 0.3 else (230, 60, 40))
        pygame.draw.rect(surf, col, (x + 1, y + 1, max(0, int((w - 2) * ratio)), 6))
        pygame.draw.rect(surf, (90, 84, 74), (x, y, w, 8), 1)

    def _draw_header(self, surf, mode, subj) -> None:
        r = self.ctx_rect
        game = self.game
        world = game.world
        pid = game.pid
        sp = game.sprites
        if mode == "none":
            blit_text(surf, "NO SELECTION", (r.centerx, r.y + 22), 14, Theme.TEXT_DIM, bold=True,
                      anchor="center")
            lines = ["Left-click: select", "Drag: select units", "Right-click: move / attack",
                     "Middle-drag / arrows: scroll", "Ctrl+1-9: groups   H: home"]
            y = r.y + 46
            for ln in lines:
                if y > r.bottom - 18:
                    break
                blit_text(surf, ln, (r.x + 14, y), 13, Theme.TEXT_DIM, shadow=False)
                y += 20
            return
        if (mode == "build" and self._compact_build()) or (mode == "multi"
                                                           and self._multi_compact):
            ents = subj
            e = ents[0]
            surf.blit(sp.icon(e.faction, e.role, (50, 33)), (r.x + 6, r.y + 4))
            x, w = r.x + 62, r.right - r.x - 70
            name = e.defn.name if len(ents) == 1 else f"{len(ents)} units selected"
            blit_text(surf, fit_text(name, w, 15, True), (x, r.y + 3), 15, Theme.AMBER, bold=True)
            hp = sum(u.hp for u in ents) / max(1.0, sum(u.max_hp for u in ents))
            self._draw_hp(surf, x, r.y + 24, w, hp)
            return
        if mode in ("build", "multi"):
            ents = subj
            e = ents[0]
            icon = sp.icon(e.faction, e.role, (76, 50))
            surf.blit(icon, (r.x + 6, r.y + 6))
            if len(ents) == 1:
                self._entity_lines(surf, e, r.x + 88, r.y + 6, r.right - 8)
            else:
                blit_text(surf, f"{len(ents)} units selected", (r.x + 88, r.y + 8), 15,
                          Theme.AMBER, bold=True)
                hp = sum(x.hp for x in ents) / max(1.0, sum(x.max_hp for x in ents))
                self._draw_hp(surf, r.x + 88, r.y + 39, r.right - r.x - 96, hp)
                hint = "Construction menu" if mode == "build" else "Click a type to select only it"
                blit_text(surf, hint, (r.x + 8, r.y + 60), 13, Theme.TEXT_DIM, shadow=False)
            return
        e = subj
        icon = sp.icon(e.faction, e.role, (76, 50))
        surf.blit(icon, (r.x + 6, r.y + 6))
        self._entity_lines(surf, e, r.x + 88, r.y + 6, r.right - 8)
        if mode in ("building", "unit"):
            self._draw_details(surf, e, r.x + 10, r.y + self._header_h() + 8)

    def _entity_lines(self, surf, e, x, y, right) -> None:
        world = self.game.world
        pid = self.game.pid
        w = right - x
        size = next((sz for sz in (15, 13, 12)
                     if text(e.defn.name, sz, Theme.AMBER, True).get_width() <= w), 13)
        blit_text(surf, fit_text(e.defn.name, w, size, True), (x, y - 2 + (15 - size) // 2), size,
                  Theme.AMBER, bold=True)
        owner = world.players[e.owner]
        tag = data.FACTIONS[owner.faction].name if e.owner == pid else f"Enemy - {data.FACTIONS[owner.faction].name}"
        blit_text(surf, fit_text(tag, w, 11), (x, y + 16), 11, owner.color, shadow=False)
        self._draw_hp(surf, x, y + 33, w, e.hp_ratio())
        blit_text(surf, f"{int(math.ceil(e.hp))}/{int(e.max_hp)}", (right, y + 43), 10,
                  Theme.TEXT_DIM, anchor="topright", shadow=False)
        status = e.status_text() if hasattr(e, "status_text") else ""
        if e.owner != pid:
            status = "Enemy structure" if e.kind == "building" else "Enemy unit"
        r = self.ctx_rect
        blit_text(surf, fit_text(status, r.w - 16, 13), (r.x + 8, r.y + 60), 13, Theme.TEXT,
                  shadow=False)

    def _draw_details(self, surf, e, x, y) -> None:
        """Extra facts about a single unit / non-producing building."""
        r = self.ctx_rect
        bottom = r.bottom - 4
        if self.ability_buttons:
            bottom = min(bottom, self.ability_buttons[0].rect.y - 4)
        world = self.game.world
        lines: List[Tuple[str, tuple]] = []
        if e.kind == "unit":
            d = e.defn
            lines.append((f"Weapon: {weapon_text(d)}", Theme.TEXT))
            lines.append((f"Armour: {d.armor}  |  Speed: {int(d.speed)}", Theme.TEXT_DIM))
            lines.extend(self._ability_lines(e))
            if d.can_harvest:
                frac = e.cargo / max(1, d.cargo_capacity)
                lines.append((f"Cargo: {int(e.cargo)} / {d.cargo_capacity}", Theme.AMBER))
                lines.append(("bar", frac))
            vet = getattr(e, "veterancy", 0)
            if vet:
                lines.append(("Veteran " + "*" * vet, Theme.AMBER_GLOW))
            lines.append((d.description, Theme.TEXT_DIM))
        else:
            d = e.defn
            if not e.complete:
                lines.append((f"Construction: {int(e.build_progress * 100)}%", Theme.AMBER))
                lines.append(("bar", e.build_progress))
                dozers = [u for u in world.units_of(e.owner) if u.defn.can_build and
                          getattr(u, "build_id", None) == e.id]
                if e.owner == self.game.pid and not dozers:
                    lines.append(("Paused - right-click it with a bulldozer to resume", Theme.WARN))
            else:
                pw = f"+{d.power}" if d.power > 0 else str(d.power)
                lines.append((f"Energy: {pw}", Theme.GOOD if d.power > 0 else Theme.TEXT_DIM))
                if e.role == "oil_rig" and e.field_id is not None:
                    try:
                        f = world.map.oil_fields[e.field_id]
                        lines.append((f"Field reserve: {int(f.reserve)}", Theme.AMBER))
                    except (IndexError, AttributeError):
                        pass
                    lines.append(("bar", e.stored_oil / max(1, d.storage)))
                if d.weapons:
                    wpn = ", ".join(data.WEAPONS[w].name for w in d.weapons)
                    targets = _target_kinds(d.weapons)
                    lines.append((f"Weapon: {wpn}{targets}", Theme.TEXT))
                    if d.needs_power_to_fire and not e.powered:
                        lines.append(("OFFLINE - not enough energy", Theme.BAD))
                lines.extend(self._building_lines(e))
            lines.append((d.description, Theme.TEXT_DIM))
        for item, col in lines:
            if item == "bar":
                if y + 10 > bottom:
                    break
                pygame.draw.rect(surf, (8, 8, 7), (x, y + 1, r.w - 24, 8))
                pygame.draw.rect(surf, Theme.AMBER_DIM, (x + 1, y + 2, int((r.w - 26) * max(0.0, min(1.0, col))), 6))
                y += 14
                continue
            for ln in wrap_text(item, r.w - 22, 13):
                if y + 16 > bottom:
                    return
                blit_text(surf, ln, (x, y), 13, col, shadow=False)
                y += 17

    def _ability_lines(self, u) -> List[Tuple[str, object]]:
        """Selection-info lines for a unit's abilities (salvo, bombs, cargo)."""
        world = self.game.world
        st = world.ability_state(u.id) if hasattr(world, "ability_state") else {}
        lines: List[Tuple[str, object]] = []
        sv = st.get("salvo")
        if sv:
            if sv.get("ready"):
                lines.append(("Salvo ready", Theme.GOOD))
            elif sv.get("firing") or sv.get("moving"):
                lines.append(("Salvo: firing" if sv.get("firing") else "Salvo: moving into range",
                              Theme.AMBER_GLOW))
            else:
                lines.append((f"Salvo reloading {int(math.ceil(sv.get('cooldown', 0.0)))} s",
                              Theme.WARN))
                lines.append(("bar", sv.get("progress", 0.0)))
        hs = st.get("heli")
        if hs:
            mode = "Transport" if hs.get("mode") == "transport" else "Bomber"
            lines.append((f"Mode: {mode}", Theme.AMBER))
            if hs.get("carrying"):
                try:
                    name = data.unit_def(u.faction, hs["carrying"]).name
                except KeyError:
                    name = str(hs["carrying"])
                hp = hs.get("carried_hp")
                hp_txt = f" ({int(hp * 100)}%)" if hp is not None else ""
                lines.append((f"Carrying: {name}{hp_txt}", Theme.AMBER_GLOW))
            elif hs.get("mode") == "transport":
                lines.append(("Cargo hook empty", Theme.TEXT_DIM))
            bombs, mx = hs.get("bombs", 0), hs.get("max_bombs", 0)
            lines.append((f"Bombs: {bombs}/{mx}", Theme.TEXT if bombs else Theme.WARN))
            if hs.get("rearm_state") == "reloading":
                lines.append((f"Reloading {int(hs.get('reload', 0.0) * 100)}%", Theme.AMBER))
                lines.append(("bar", hs.get("reload", 0.0)))
            elif hs.get("rearm_state") == "no_pad":
                lines.append(("No heliport to rearm", Theme.BAD))
        rp = st.get("repair")
        if rp and rp.get("state") == "repairing":
            lines.append((f"Repairing: {int(u.hp_ratio() * 100)}%", Theme.GOOD))
            lines.append(("bar", u.hp_ratio()))
        elif rp and rp.get("state"):
            text_, col = {"waiting": ("Waiting for the repair pad", Theme.AMBER),
                          "no_oil": ("Repair paused - no oil", Theme.BAD)}.get(
                rp["state"], ("Heading to repair", Theme.AMBER))
            lines.append((text_, col))
        return lines

    def _building_lines(self, b) -> List[Tuple[str, object]]:
        """Selection-info lines of the content-update buildings."""
        world = self.game.world
        d = b.defn
        lines: List[Tuple[str, object]] = []
        if getattr(d, "provides_radar", False):
            if b.owner == self.game.pid:
                on = world.has_radar(b.owner)
                lines.append(("Radar online - minimap active" if on else
                              "Radar offline - not enough energy",
                              Theme.GOOD if on else Theme.BAD))
        if getattr(d, "repair_rate", 0) > 0:
            lines.append((f"Repairs {d.repair_rate:g} hp/s (vehicles, helicopters)",
                          Theme.TEXT))
            u = world.get(b.docked_id) if b.docked_id is not None else None
            if u is not None:
                lines.append((f"Repairing: {u.defn.name} {int(u.hp_ratio() * 100)}%",
                              Theme.AMBER))
                lines.append(("bar", u.hp_ratio()))
            elif b.owner == self.game.pid:
                lines.append(("Right-click it with damaged vehicles", Theme.TEXT_DIM))
        if getattr(d, "rearms_aircraft", False):
            u = world.get(b.docked_id) if b.docked_id is not None else None
            if u is not None and getattr(u, "rearm_state", "") == "reloading":
                lines.append((f"Rearming: {u.defn.name} {int(u.reload * 100)}%", Theme.AMBER))
                lines.append(("bar", u.reload))
        return lines

    def _draw_button(self, surf, b: ActionButton) -> None:
        r = b.rect
        sp = self.game.sprites
        icon = sp.icon(b.faction, b.role, (r.w, r.h))
        hovered = b is self.hover_button
        off = 1 if b is self._pressed else 0
        surf.blit(icon, (r.x, r.y + off))
        if not b.enabled:
            alpha = 100 if b.reason == "Queue is full" else 170
            surf.blit(_overlay(r.size, (20, 20, 20, alpha)), r.topleft)
        if b.progress is not None:
            surf.blit(_wipe(r.size, b.progress), r.topleft)
            pygame.draw.rect(surf, (0, 0, 0), (r.x + 2, r.bottom - 20, r.w - 4, 4))
            pygame.draw.rect(surf, Theme.AMBER, (r.x + 2, r.bottom - 20, int((r.w - 4) * b.progress), 4))
        # name strip
        surf.blit(_overlay((r.w, 16), (8, 7, 6, 190)), (r.x, r.bottom - 16))
        name_col = Theme.TEXT if b.enabled else Theme.TEXT_DISABLED
        if b.kind == "type":
            cnt = f"x{b.count}"
            cw = text(cnt, 13, Theme.AMBER_GLOW, True).get_width()
            name = _label_fit(b.name, r.w - cw - 12) if self._type_names else None
            if name:
                blit_text(surf, name[0], (r.x + 4, r.bottom - 8), name[1], name_col,
                          anchor="midleft", shadow=False)
            # without room for the whole name, the icon and the tooltip identify
            # the type and the count is centred
            pos, anchor = ((r.right - 4, r.bottom - 8), "midright") if name else \
                ((r.centerx, r.bottom - 8), "center")
            blit_text(surf, cnt, pos, 13, Theme.AMBER_GLOW, bold=True, anchor=anchor, shadow=False)
        else:
            # the name gets the whole strip; the cost sits in a badge top-right
            cost_col = (Theme.AMBER if b.affordable else Theme.BAD) if b.enabled else Theme.TEXT_DISABLED
            name = _label_fit(b.name, r.w - 8)
            if name:
                blit_text(surf, name[0], (r.x + 4, r.bottom - 8), name[1], name_col,
                          anchor="midleft", shadow=False)
            else:
                img = _squeezed_label(b.name, r.w - 8, name_col)
                surf.blit(img, img.get_rect(midleft=(r.x + 4, r.bottom - 8)))
            short = r.h < 48            # compact menu: the lock replaces the cost badge
            if short and not b.enabled and b.kind == "build":
                cost_img = text("LOCKED", 11, (200, 190, 170), True)
            else:
                cost_img = text(str(b.cost), 12, cost_col, True)
            cr = pygame.Rect(0, 0, cost_img.get_width() + 8, 15)
            cr.topright = (r.right - 3, r.y + 3)
            surf.blit(_overlay(cr.size, (10, 9, 8, 200)), cr.topleft)
            surf.blit(cost_img, cost_img.get_rect(center=cr.center))
            key = b.hotkey_name
            if key:
                kr = pygame.Rect(r.x + 3, r.y + 3, 15, 15)
                pygame.draw.rect(surf, (10, 9, 8), kr)
                pygame.draw.rect(surf, Theme.AMBER_DIM, kr, 1)
                blit_text(surf, key, kr.center, 11, Theme.AMBER, bold=True, anchor="center",
                          shadow=False)
            if b.count:
                blit_text(surf, str(b.count), (r.right - 6, cr.bottom + 1), 20, Theme.AMBER_GLOW,
                          bold=True, anchor="topright")
        if not b.enabled and b.kind == "build" and r.h >= 48:
            blit_text(surf, "LOCKED", (r.centerx, r.centery - 1), 13, (200, 190, 170), bold=True,
                      anchor="center")
        if b.active:
            pulse = int(160 + 90 * math.sin(self.time * 8))
            pygame.draw.rect(surf, (pulse, int(pulse * 0.75), 40), r, 2)
            blit_text(surf, "PLACING", (r.centerx, r.centery - 1), 13, Theme.AMBER_GLOW, bold=True,
                      anchor="center")
        elif hovered and b.enabled:
            pygame.draw.rect(surf, Theme.AMBER, r, 2)
        else:
            pygame.draw.rect(surf, (6, 6, 5), r, 1)

    def _draw_ability(self, surf, b: ActionButton) -> None:
        """An ability button: metal plate, glyph, label, state line, cooldown sweep."""
        r = b.rect
        off = 1 if b is self._pressed else 0
        rr = r.move(0, off)
        surf.blit(metal_panel(r.w, r.h, Theme.PANEL_DARK, rivets=False, seed=11, rust=0.6,
                              border=2), rr)
        if b.progress is not None and not b.count:
            surf.blit(_wipe(r.size, b.progress), rr)
        dim = not b.enabled
        col = Theme.TEXT_DISABLED if dim else (Theme.AMBER_GLOW if b.active else Theme.AMBER)
        wide = r.w >= 100
        if wide:
            _draw_glyph(surf, b.glyph, (rr.x + 16, rr.centery + 5), col)   # below the key badge
            x = rr.x + 31
            avail = rr.right - x - 4
            size = next((sz for sz in (12, 11, 10)
                         if text(b.name, sz, Theme.TEXT, True).get_width() <= avail), 10)
            name = fit_text(b.name, avail, size, True)
            blit_text(surf, name, (x, rr.y + 6), size, Theme.TEXT if not dim else Theme.TEXT_DISABLED,
                      bold=True, shadow=False)
            if b.pips is not None and b.pips[1] and b.pips[1] <= 12:
                filled, total = b.pips
                pw = max(4, min(8, (rr.right - x - 6) // max(1, total) - 2))
                for i in range(total):
                    pr = pygame.Rect(x + i * (pw + 2), rr.y + 27, pw, 9)
                    pygame.draw.rect(surf, (8, 7, 6), pr)
                    if i < filled:
                        pygame.draw.rect(surf, Theme.AMBER, pr.inflate(-2, -2))
                    pygame.draw.rect(surf, (90, 84, 74), pr, 1)
            else:
                st, sz = _fit_status(b.status, rr.right - x - 4)
                blit_text(surf, st, (x, rr.y + 27), sz, b.status_col, bold=True, shadow=False)
        else:
            _draw_glyph(surf, b.glyph, (rr.centerx, rr.y + 14), col)
            name = fit_text(b.name, r.w - 6, 11, True)
            blit_text(surf, name, (rr.centerx, rr.y + 29), 11,
                      Theme.TEXT if not dim else Theme.TEXT_DISABLED, bold=True,
                      anchor="center", shadow=False)
            st, sz = _fit_status(b.status, r.w - 6)
            blit_text(surf, st, (rr.centerx, rr.y + 40), sz, b.status_col, bold=True,
                      anchor="center", shadow=False)
        key = b.hotkey_name
        if key:
            kr = pygame.Rect((rr.x + 3) if wide else (rr.right - 17), rr.y + 3, 14, 14)
            pygame.draw.rect(surf, (10, 9, 8), kr)
            pygame.draw.rect(surf, Theme.AMBER_DIM, kr, 1)
            blit_text(surf, key, kr.center, 10, Theme.AMBER, bold=True, anchor="center",
                      shadow=False)
        if b.active:
            pulse = int(160 + 90 * math.sin(self.time * 8))
            pygame.draw.rect(surf, (pulse, int(pulse * 0.75), 40), rr, 2)
        elif b is self.hover_button and b.enabled:
            pygame.draw.rect(surf, Theme.AMBER, rr, 2)
        else:
            pygame.draw.rect(surf, (6, 6, 5), rr, 1)

    def _draw_queue(self, surf, bld) -> None:
        r = self.ctx_rect
        q = bld.queue
        y = r.bottom - 44
        blit_text(surf, "QUEUE", (r.x + 8, y + 2), 10, Theme.AMBER_DIM, bold=True, shadow=False)
        x = r.x + 8
        sz = (40, 26)
        for i in range(data.MAX_QUEUE):
            cell = pygame.Rect(x + i * (sz[0] + 4), y + 14, sz[0], sz[1])
            if i < len(q):
                surf.blit(self.game.sprites.icon(bld.faction, q[i]["role"], sz), cell)
                if i == 0:
                    pr = float(q[0].get("progress", 0.0))
                    pygame.draw.rect(surf, (0, 0, 0), (cell.x, cell.bottom - 3, cell.w, 3))
                    pygame.draw.rect(surf, Theme.AMBER, (cell.x, cell.bottom - 3, int(cell.w * pr), 3))
                    pygame.draw.rect(surf, Theme.AMBER, cell, 1)
                else:
                    pygame.draw.rect(surf, (6, 6, 5), cell, 1)
            else:
                pygame.draw.rect(surf, (30, 28, 25), cell, 1)
        if bld.rally:
            blit_text(surf, "Rally set", (r.right - 8, y + 2), 10, Theme.TEXT_DIM, anchor="topright",
                      shadow=False)

    def _draw_context(self, surf: pygame.Surface) -> None:
        mode, subj = self._mode, self._subj
        old_clip = surf.get_clip()
        surf.set_clip(self.ctx_rect)
        self._draw_header(surf, mode, subj)
        if self.buttons:
            hy = self.ctx_rect.y + self._header_h(mode)
            pygame.draw.line(surf, (70, 64, 56), (self.ctx_rect.x + 6, hy), (self.ctx_rect.right - 6, hy))
        # unit-type buttons show their names only if every name fits uncut
        self._type_names = all(
            _label_fit(b.name, b.rect.w - text(f"x{b.count}", 13, Theme.AMBER_GLOW, True).get_width() - 12)
            for b in self.buttons if b.kind == "type")
        for b in self.buttons:
            self._draw_button(surf, b)
        for b in self.ability_buttons:
            self._draw_ability(surf, b)
        if mode == "produce":
            self._draw_queue(surf, subj)
        surf.set_clip(old_clip)

    def _draw_bottom(self, surf: pygame.Surface) -> None:
        r = self.clock_rect
        blit_text(surf, format_clock(self.game.world.time), r.center, 18, Theme.AMBER,
                  bold=True, anchor="center")
        self.menu_button.draw(surf)

    # ------------------------------------------------------------------
    def warm_icons(self) -> None:
        """Pre-render the icon sizes the panel uses (call during loading)."""
        faction = self.game.world.players[self.game.pid].faction
        sizes = set()
        top = self.ctx_rect.y + self._header_h("build") + 4
        rects = self._grid(len(data.CONSTRUCTION_MENU), top, self.ctx_rect.bottom - 6, min_h=34)
        if rects:
            sizes.add(rects[0].size)
        producers = {len(d.produces) for d in data.BUILDINGS.values() if d.produces}
        for n in sorted(producers | {2, 3, 5}):
            rects = self._grid(n, top, self.ctx_rect.bottom - 6 - 44)
            if rects:
                sizes.add(rects[0].size)
        sp = self.game.sprites
        for size in sizes:
            for role in data.CONSTRUCTION_MENU:
                sp.icon(faction, role, size)
            for role in data.UNIT_ROLES:
                sp.icon(faction, role, size)
        # multi-selection type buttons (2 or 3 columns, smaller cells)
        top = self.ctx_rect.y + self._header_h() + 4
        for n, cols in ((2, 2), (4, 2), (6, 3), (9, 3)):
            rects = self._grid(n, top, self.ctx_rect.bottom - 6, max_h=62, cols=cols, min_h=34)
            for role in data.UNIT_ROLES:
                sp.icon(faction, role, rects[0].size)
        for role in data.UNIT_ROLES:
            sp.icon(faction, role, (40, 26))
        # header pictures for anything that can be selected, enemies included
        for fid in data.FACTION_IDS:
            for role in data.UNIT_ROLES:
                sp.icon(fid, role, (76, 50))
            for role in data.BUILDING_ROLES:
                sp.icon(fid, role, (76, 50))


_MM_FOG_TABLE = bytes([255, 120, 0, 0] + [0] * 252)  # unexplored, explored, -, visible
