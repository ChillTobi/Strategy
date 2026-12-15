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
from typing import Dict, List, Optional, Tuple

import pygame

from . import data
from .settings import MINIMAP_SIZE, SIDEBAR_W, TILE
from .ui_widgets import (Button, Theme, blit_text, draw_rivet, draw_tooltip, fit_text,
                         inset_panel, metal_panel, text, wrap_text)

#: hotkeys of the context buttons, by grid position (row-major)
BUTTON_KEYS = (pygame.K_z, pygame.K_x, pygame.K_c, pygame.K_v, pygame.K_b, pygame.K_n, pygame.K_m)
BUTTON_KEY_NAMES = ("Z", "X", "C", "V", "B", "N", "M")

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

    def __init__(self, rect: pygame.Rect, kind: str, role: str, faction: str, index: int):
        self.rect = rect
        self.kind = kind            # "build" | "train" | "type"
        self.role = role
        self.faction = faction
        self.index = index
        self.enabled = True
        self.reason = ""
        self.cost = 0
        self.affordable = True
        self.count = 0              # queued (train) / selected (type)
        self.progress: Optional[float] = None
        self.active = False         # placement in progress for this role
        self.name = ""

    @property
    def hotkey_name(self) -> str:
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


def _label_fit(name: str, width: int) -> Optional[Tuple[str, int]]:
    """``(name, font size)`` that shows ``name`` uncut in ``width`` px (11 or
    10 px font), or None if it does not fit even at the smaller size."""
    for size in (11, 10):
        if text(name, size, Theme.TEXT).get_width() <= width:
            return name, size
    return None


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
        self.buttons: List[ActionButton] = []
        self._ctx_key = None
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

    def _header_h(self) -> int:
        return 78

    def _rebuild_buttons(self, mode, subj) -> None:
        r = self.ctx_rect
        top = r.y + self._header_h() + 4
        faction = self.game.world.players[self.game.pid].faction
        self.buttons = []
        if mode == "build":
            roles = list(data.CONSTRUCTION_MENU)
            rects = self._grid(len(roles), top, r.bottom - 6)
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
            cols = 2 if len(roles) <= 4 else 3
            rects = self._grid(len(roles), top, r.bottom - 6, max_h=62, cols=cols, min_h=34)
            self.buttons = [ActionButton(rc, "type", ro, subj[0].faction, 99)
                            for rc, ro in zip(rects, roles)]

    def _refresh_buttons(self) -> None:
        mode, subj = self._context()
        key = (mode, subj.id if hasattr(subj, "id") else
               (tuple(sorted({e.role for e in subj})) if isinstance(subj, list) else None),
               self.ctx_rect.size)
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
                wx, wy = self._minimap_world(ev.pos)
                if ev.button == 1:
                    self._minimap_drag = True
                    self.game.camera.center_on(wx, wy)
                elif ev.button == 3:
                    self.game.input.command_at(wx, wy)
                return True
            self._refresh_buttons()
            for b in self.buttons:
                if b.rect.collidepoint(ev.pos) and ev.button in (1, 3):
                    self._pressed = b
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
        for b in self.buttons:
            if b.rect.collidepoint(pos):
                self.hover_button = b
                return
        if self.oil_rect.collidepoint(pos):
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
                wpn = ", ".join(data.WEAPONS[w].name for w in d.weapons) or "Unarmed"
                lines.append((f"Weapon: {wpn}", Theme.TEXT_DIM))
                lines.append((f"Armour: {d.armor}", Theme.TEXT_DIM))
                lines.append((d.description, Theme.TEXT))
                if not b.enabled:
                    lines.append((b.reason, Theme.BAD))
                else:
                    lines.append((f"Left-click [{b.hotkey_name}]: queue one", Theme.TEXT_DIM))
                    lines.append((f"Shift-click: queue {data.MAX_QUEUE}", Theme.TEXT_DIM))
                    lines.append(("Right-click: cancel (refund)", Theme.TEXT_DIM))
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
        elif self.hover_area == "oil":
            lines = [("Oil pays for buildings and units. Plant oil rigs on oil fields; "
                      "harvesters bring the oil to a refinery.", Theme.TEXT)]
            draw_tooltip(surf, (self.rect.x, self.oil_rect.centery), lines, 260,
                         f"Oil: {int(player.oil)}")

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

    def _draw_minimap(self, surf: pygame.Surface) -> None:
        game = self.game
        world = game.world
        r = self.minimap_rect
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
        blit_text(surf, fit_text(e.defn.name, w, 15, True), (x, y - 2), 15, Theme.AMBER, bold=True)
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
        world = self.game.world
        lines: List[Tuple[str, tuple]] = []
        if e.kind == "unit":
            d = e.defn
            wpn = ", ".join(data.WEAPONS[w].name for w in d.weapons) or "Unarmed"
            lines.append((f"Weapon: {wpn}", Theme.TEXT))
            lines.append((f"Armour: {d.armor}  |  Speed: {int(d.speed)}", Theme.TEXT_DIM))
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
                    lines.append((f"Weapon: {wpn}", Theme.TEXT))
                    if d.needs_power_to_fire and not e.powered:
                        lines.append(("OFFLINE - not enough energy", Theme.BAD))
            lines.append((d.description, Theme.TEXT_DIM))
        for item, col in lines:
            if item == "bar":
                if y + 10 > r.bottom - 4:
                    break
                pygame.draw.rect(surf, (8, 8, 7), (x, y + 1, r.w - 24, 8))
                pygame.draw.rect(surf, Theme.AMBER_DIM, (x + 1, y + 2, int((r.w - 26) * max(0.0, min(1.0, col))), 6))
                y += 14
                continue
            for ln in wrap_text(item, r.w - 22, 13):
                if y + 16 > r.bottom - 4:
                    return
                blit_text(surf, ln, (x, y), 13, col, shadow=False)
                y += 17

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
            name = _label_fit(b.name, r.w - 8) or (fit_text(b.name, r.w - 8, 10), 10)
            blit_text(surf, name[0], (r.x + 4, r.bottom - 8), name[1], name_col,
                      anchor="midleft", shadow=False)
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
        if not b.enabled and b.kind == "build":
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
            pygame.draw.line(surf, (70, 64, 56), (self.ctx_rect.x + 6, self.ctx_rect.y + self._header_h()),
                             (self.ctx_rect.right - 6, self.ctx_rect.y + self._header_h()))
        # unit-type buttons show their names only if every name fits uncut
        self._type_names = all(
            _label_fit(b.name, b.rect.w - text(f"x{b.count}", 13, Theme.AMBER_GLOW, True).get_width() - 12)
            for b in self.buttons if b.kind == "type")
        for b in self.buttons:
            self._draw_button(surf, b)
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
        for n in (len(data.CONSTRUCTION_MENU), 2, 3, 5):
            rects = self._grid(n, self.ctx_rect.y + self._header_h() + 4,
                               self.ctx_rect.bottom - 6 - (44 if n != len(data.CONSTRUCTION_MENU) else 0))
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
