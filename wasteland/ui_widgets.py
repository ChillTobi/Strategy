"""UI toolkit: theme, fonts, procedural metal panels and widgets.

Everything the menus and the sidebar draw is built from these pieces:

* :class:`Theme` colours (dark, rusty post-apocalyptic look with amber accents)
* :func:`font` / :func:`text` - cached fonts and rendered text
* :func:`metal_panel` / :func:`inset_panel` / :func:`draw_rivet` - procedurally
  drawn rusty metal plates (cached per size)
* widgets: :class:`Button`, :class:`Slider`, :class:`Toggle`,
  :class:`Dropdown`, :class:`Segmented`, :class:`TextInput`, grouped in a
  :class:`WidgetGroup` that routes events and draws open pop-ups last
* :class:`Scene` - the base class of every screen on the app's scene stack

Widgets take a screen ``pygame.Rect`` and report user actions through
callbacks; ``handle_event`` returns ``True`` when the event was consumed.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pygame

Color = Tuple[int, int, int]


# ---------------------------------------------------------------------------
# theme
# ---------------------------------------------------------------------------

class Theme:
    """Colour palette shared by menus and the HUD."""

    BG = (18, 16, 14)
    PANEL = (62, 56, 50)
    PANEL_DARK = (34, 31, 28)
    PANEL_LIGHT = (96, 88, 78)
    RUST = (122, 62, 30)
    RUST_DARK = (78, 38, 20)
    INSET = (16, 15, 13)
    EDGE_HI = (132, 120, 104)
    EDGE_LO = (12, 11, 10)
    AMBER = (242, 172, 52)
    AMBER_DIM = (168, 112, 36)
    AMBER_GLOW = (255, 210, 120)
    TEXT = (234, 224, 204)
    TEXT_DIM = (156, 146, 128)
    TEXT_DISABLED = (100, 94, 86)
    GOOD = (112, 206, 92)
    WARN = (238, 200, 64)
    BAD = (228, 72, 52)
    INFO = (120, 180, 236)
    SHADOW = (0, 0, 0)


# ---------------------------------------------------------------------------
# fonts and text
# ---------------------------------------------------------------------------

_FONT_NAMES = "dejavusans,liberationsans,arial,helvetica,freesans"
_TITLE_FONT_NAMES = "dejavusanscondensed,liberationsansnarrow,arialnarrow,dejavusans,freesans"
_fonts: Dict[tuple, pygame.font.Font] = {}
_text_cache: Dict[tuple, pygame.Surface] = {}
_TEXT_CACHE_MAX = 1500


def font(size: int, bold: bool = False, title: bool = False) -> pygame.font.Font:
    """Cached font of pixel ``size``; falls back to pygame's bundled font."""
    key = (int(size), bool(bold), bool(title))
    f = _fonts.get(key)
    if f is None:
        if not pygame.font.get_init():
            pygame.font.init()
        f = None
        try:
            path = pygame.font.match_font(_TITLE_FONT_NAMES if title else _FONT_NAMES,
                                          bold=bold)
            if path:
                f = pygame.font.Font(path, int(size))
        except (OSError, RuntimeError, ValueError, AttributeError):
            f = None
        if f is None:
            f = pygame.font.Font(None, int(size * 1.3))
            f.set_bold(bold)
        _fonts[key] = f
    return f


def text(s: str, size: int = 16, color: Color = Theme.TEXT, bold: bool = False,
         shadow: bool = False, title: bool = False) -> pygame.Surface:
    """Rendered (anti-aliased) text surface, cached by its arguments.

    With ``shadow`` a 1 px dark drop shadow is baked in (surface 1 px larger).
    """
    key = (s, size, tuple(color), bold, shadow, title)
    surf = _text_cache.get(key)
    if surf is None:
        f = font(size, bold, title)
        fg = f.render(str(s), True, color)
        if shadow:
            sh = f.render(str(s), True, (0, 0, 0))
            surf = pygame.Surface((fg.get_width() + 1, fg.get_height() + 1), pygame.SRCALPHA)
            sh.set_alpha(200)
            surf.blit(sh, (1, 1))
            surf.blit(fg, (0, 0))
        else:
            surf = fg
        if len(_text_cache) > _TEXT_CACHE_MAX:
            _text_cache.clear()
        _text_cache[key] = surf
    return surf


def blit_text(surf: pygame.Surface, s: str, pos, size: int = 16, color: Color = Theme.TEXT,
              bold: bool = False, anchor: str = "topleft", shadow: bool = True,
              title: bool = False) -> pygame.Rect:
    """Draw text anchored at ``pos`` (any pygame.Rect anchor name)."""
    img = text(s, size, color, bold, shadow, title)
    r = img.get_rect()
    setattr(r, anchor, (int(pos[0]), int(pos[1])))
    surf.blit(img, r)
    return r


def wrap_text(s: str, width: int, size: int = 14, bold: bool = False) -> List[str]:
    """Greedy word wrap of ``s`` to lines no wider than ``width`` px."""
    f = font(size, bold)
    lines: List[str] = []
    for para in str(s).split("\n"):
        words: List[str] = []
        for w in para.split():
            if words and w.rstrip(".,;:)") in ("%", "s", "oil") and words[-1][-1:].isdigit():
                words[-1] += " " + w          # keep "60 %", "45 s", "300 oil" together
            else:
                words.append(w)
        if not words:
            lines.append("")
            continue
        cur = words[0]
        for w in words[1:]:
            trial = cur + " " + w
            if f.size(trial)[0] <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def fit_text(s: str, width: int, size: int, bold: bool = False) -> str:
    """Shorten ``s`` with an ellipsis so it fits in ``width`` px."""
    f = font(size, bold)
    if f.size(s)[0] <= width:
        return s
    while s and f.size(s + "...")[0] > width:
        s = s[:-1]
    return s + "..."


# ---------------------------------------------------------------------------
# procedural metal
# ---------------------------------------------------------------------------

_panel_cache: Dict[tuple, pygame.Surface] = {}


def _mix(a: Sequence[int], b: Sequence[int], t: float) -> Color:
    return (int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t),
            int(a[2] + (b[2] - a[2]) * t))


def _shade(c: Sequence[int], k: float) -> Color:
    return (max(0, min(255, int(c[0] * k))), max(0, min(255, int(c[1] * k))),
            max(0, min(255, int(c[2] * k))))


def draw_rivet(surf: pygame.Surface, x: int, y: int, r: int = 3) -> None:
    """A small domed rivet with highlight and shadow."""
    pygame.draw.circle(surf, (14, 12, 10), (x + 1, y + 1), r)
    pygame.draw.circle(surf, (92, 84, 74), (x, y), r)
    pygame.draw.circle(surf, (140, 128, 110), (x - 1, y - 1), max(1, r - 2))


def bevel(surf: pygame.Surface, rect: pygame.Rect, hi: Color = Theme.EDGE_HI,
          lo: Color = Theme.EDGE_LO, width: int = 1) -> None:
    """Raised bevel (light top/left, dark bottom/right)."""
    r = pygame.Rect(rect)
    for i in range(width):
        pygame.draw.line(surf, hi, (r.left + i, r.top + i), (r.right - 1 - i, r.top + i))
        pygame.draw.line(surf, hi, (r.left + i, r.top + i), (r.left + i, r.bottom - 1 - i))
        pygame.draw.line(surf, lo, (r.left + i, r.bottom - 1 - i), (r.right - 1 - i, r.bottom - 1 - i))
        pygame.draw.line(surf, lo, (r.right - 1 - i, r.top + i), (r.right - 1 - i, r.bottom - 1 - i))


def _rust_texture(w: int, h: int, base: Color, seed: int, rust: float) -> pygame.Surface:
    """Brushed, scratched and rust-stained metal (drawn with primitives)."""
    rng = random.Random(seed)
    surf = pygame.Surface((w, h))
    # vertical gradient
    top, bot = _shade(base, 1.18), _shade(base, 0.78)
    for y in range(h):
        pygame.draw.line(surf, _mix(top, bot, y / max(1, h - 1)), (0, y), (w, y))
    # brushed streaks
    streak = pygame.Surface((w, h), pygame.SRCALPHA)
    for _ in range(max(4, h // 3)):
        y = rng.randrange(h)
        a = rng.randrange(6, 18)
        c = (255, 255, 255, a) if rng.random() < 0.5 else (0, 0, 0, a)
        x0 = rng.randrange(-w // 2, w)
        pygame.draw.line(streak, c, (x0, y), (x0 + rng.randrange(w // 3 + 1, w + 2), y))
    surf.blit(streak, (0, 0))
    # rust stains: soft blotches (drawn small, smooth-scaled up) in a fixed
    # density per area so large and small plates look alike
    if rust > 0:
        sw, sh = max(2, w // 4), max(2, h // 4)
        blot = pygame.Surface((sw, sh), pygame.SRCALPHA)
        n = int(sw * sh * 0.012 * rust) + 1
        for _ in range(n):
            col = rng.choice([Theme.RUST, Theme.RUST_DARK, (110, 64, 34), (40, 30, 24),
                              (30, 26, 22)])
            x, y = rng.randrange(sw), rng.randrange(sh)
            for _k in range(rng.randint(1, 3)):
                pygame.draw.circle(blot, col + (rng.randrange(18, 50),),
                                   (x + rng.randint(-2, 2), y + rng.randint(-2, 2)),
                                   rng.randint(1, 2))
        surf.blit(pygame.transform.smoothscale(blot, (w, h)), (0, 0))
    # speckles and scratches
    spk = pygame.Surface((w, h), pygame.SRCALPHA)
    for _ in range(int(w * h / 90) + 4):
        c = rng.choice([(0, 0, 0, 50), (255, 240, 220, 24), (90, 46, 22, 70)])
        spk.set_at((rng.randrange(w), rng.randrange(h)), c)
    for _ in range(max(1, (w * h) // 9000)):
        x, y = rng.randrange(w), rng.randrange(h)
        ang = rng.uniform(0, math.pi)
        ln = rng.randrange(6, 30)
        pygame.draw.line(spk, (220, 210, 190, 40), (x, y),
                         (x + math.cos(ang) * ln, y + math.sin(ang) * ln))
    surf.blit(spk, (0, 0))
    return surf


def metal_panel(w: int, h: int, base: Color = Theme.PANEL, rivets: bool = True,
                seed: int = 7, rust: float = 1.0, border: int = 2) -> pygame.Surface:
    """Cached rusty metal plate ``w`` x ``h`` with bevel and corner rivets."""
    key = ("metal", w, h, tuple(base), rivets, seed, rust, border)
    s = _panel_cache.get(key)
    if s is None:
        w2, h2 = max(4, int(w)), max(4, int(h))
        s = _rust_texture(w2, h2, base, seed * 7919 + w2 * 31 + h2, rust)
        r = s.get_rect()
        pygame.draw.rect(s, Theme.EDGE_LO, r, 1)
        if border > 1:
            bevel(s, r.inflate(-2, -2), _shade(base, 1.6), _shade(base, 0.45), border - 1)
        if rivets and w2 >= 30 and h2 >= 24:
            m = 6 if min(w2, h2) > 40 else 5
            for (x, y) in ((m, m), (w2 - m - 1, m), (m, h2 - m - 1), (w2 - m - 1, h2 - m - 1)):
                draw_rivet(s, x, y, 2 if min(w2, h2) < 60 else 3)
        if len(_panel_cache) > 300:
            _panel_cache.clear()
        _panel_cache[key] = s
    return s


def inset_panel(w: int, h: int, base: Color = Theme.INSET) -> pygame.Surface:
    """Cached recessed dark panel (sunken bevel)."""
    key = ("inset", w, h, tuple(base))
    s = _panel_cache.get(key)
    if s is None:
        w2, h2 = max(4, int(w)), max(4, int(h))
        s = pygame.Surface((w2, h2))
        top, bot = _shade(base, 0.7), _shade(base, 1.35)
        for y in range(h2):
            pygame.draw.line(s, _mix(top, bot, y / max(1, h2 - 1)), (0, y), (w2, y))
        bevel(s, s.get_rect(), (6, 5, 4), (108, 98, 86), 1)
        _panel_cache[key] = s
    return s


def dim_overlay(size: Tuple[int, int], alpha: int = 150) -> pygame.Surface:
    """Cached translucent black overlay used behind modal panels."""
    key = ("dim", size, alpha)
    s = _panel_cache.get(key)
    if s is None:
        s = pygame.Surface(size, pygame.SRCALPHA)
        s.fill((6, 5, 4, alpha))
        _panel_cache[key] = s
    return s


def draw_window(surf: pygame.Surface, rect: pygame.Rect, title: str = "") -> pygame.Rect:
    """Modal window: metal frame, amber title bar. Returns the content rect."""
    rect = pygame.Rect(rect)
    shadow = dim_overlay((rect.w, rect.h), 120)
    surf.blit(shadow, (rect.x + 8, rect.y + 10))
    surf.blit(metal_panel(rect.w, rect.h, seed=rect.w + rect.h), rect)
    content = rect.inflate(-28, -28)
    if title:
        tb = pygame.Rect(rect.x + 14, rect.y + 14, rect.w - 28, 40)
        surf.blit(inset_panel(tb.w, tb.h), tb)
        pygame.draw.line(surf, Theme.AMBER_DIM, (tb.x + 8, tb.bottom - 6),
                         (tb.right - 8, tb.bottom - 6))
        blit_text(surf, title.upper(), (tb.centerx, tb.centery - 2), 22, Theme.AMBER, bold=True,
                  anchor="center", title=True)
        content = pygame.Rect(rect.x + 20, tb.bottom + 14, rect.w - 40, rect.bottom - tb.bottom - 34)
    return content


def hazard_stripes(w: int, h: int, alpha: int = 255) -> pygame.Surface:
    """Cached yellow/black warning stripes."""
    key = ("hazard", w, h, alpha)
    s = _panel_cache.get(key)
    if s is None:
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        s.fill((30, 26, 16, alpha))
        step = 12
        for x in range(-h, w + h, step):
            pygame.draw.polygon(s, (210, 160, 30, alpha),
                                [(x, h), (x + h, 0), (x + h + step // 2, 0), (x + step // 2, h)])
        _panel_cache[key] = s
    return s


# ---------------------------------------------------------------------------
# widgets
# ---------------------------------------------------------------------------

def _click_sound() -> None:
    if Widget.click_hook is not None:
        try:
            Widget.click_hook()
        except Exception:      # a sound problem must never break the UI
            pass


class Widget:
    """Base class: a rectangle that can draw itself and handle events."""

    #: optional callable invoked when any widget is activated (UI click sound)
    click_hook: Optional[Callable[[], None]] = None

    def __init__(self, rect, enabled: bool = True, tooltip: str = ""):
        self.rect = pygame.Rect(rect)
        self.enabled = enabled
        self.visible = True
        self.hover = False
        self.tooltip = tooltip

    def handle_event(self, ev: pygame.event.Event) -> bool:
        """Process an event; return True if it was consumed."""
        if ev.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(ev.pos)
        return False

    def update(self, dt: float) -> None:
        pass

    def draw(self, surf: pygame.Surface) -> None:
        pass

    def draw_popup(self, surf: pygame.Surface) -> None:
        """Drawn after all widgets of a group (open drop-down lists)."""

    @property
    def popup_open(self) -> bool:
        return False


class Button(Widget):
    """Rusty metal push button with amber hover glow.

    ``on_click()`` is called on release inside the button. ``hotkey`` is a
    pygame key constant that also triggers it. ``style`` is "normal",
    "primary" (amber text) or "danger".
    """

    def __init__(self, rect, label: str, on_click: Optional[Callable[[], None]] = None,
                 hotkey: Optional[int] = None, enabled: bool = True, tooltip: str = "",
                 style: str = "normal", size: int = 18):
        super().__init__(rect, enabled, tooltip)
        self.label = label
        self.on_click = on_click
        self.hotkey = hotkey
        self.style = style
        self.size = size
        self.pressed = False
        self.selected = False
        self._glow = 0.0

    def handle_event(self, ev) -> bool:
        if not self.visible:
            return False
        super().handle_event(ev)
        if not self.enabled:
            self.pressed = False
            return ev.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) and \
                getattr(ev, "button", 0) == 1 and self.rect.collidepoint(ev.pos)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos):
            self.pressed = True
            self.hover = True
            return True
        if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            was = self.pressed
            self.pressed = False
            if was and self.rect.collidepoint(ev.pos):
                self.activate()
                return True
            return was
        if ev.type == pygame.KEYDOWN and self.hotkey is not None and ev.key == self.hotkey:
            self.activate()
            return True
        return False

    def activate(self) -> None:
        """Run the click action (as if clicked)."""
        _click_sound()
        if self.on_click is not None:
            self.on_click()

    def update(self, dt: float) -> None:
        target = 1.0 if (self.hover and self.enabled) or self.selected else 0.0
        self._glow += (target - self._glow) * min(1.0, dt * 12.0)

    def draw(self, surf) -> None:
        if not self.visible:
            return
        r = self.rect
        base = Theme.PANEL if self.enabled else (48, 45, 42)
        if self.style == "danger" and self.enabled:
            base = (78, 48, 40)
        plate = metal_panel(r.w, r.h, base, rivets=r.h >= 34,
                            seed=r.w * 3 + r.h + sum(map(ord, self.label)))
        off = 1 if self.pressed else 0
        surf.blit(plate, (r.x, r.y + off))
        g = self._glow
        if g > 0.02:
            glow = pygame.Surface((r.w - 4, r.h - 4), pygame.SRCALPHA)
            glow.fill((255, 180, 60, int(34 * g)))
            surf.blit(glow, (r.x + 2, r.y + 2 + off))
        edge = _mix(Theme.EDGE_LO, Theme.AMBER, g) if self.enabled else Theme.EDGE_LO
        pygame.draw.rect(surf, edge, r.move(0, off), 2 if g > 0.5 else 1)
        if self.style == "primary":
            col = Theme.AMBER if self.enabled else Theme.TEXT_DISABLED
        else:
            col = _mix(Theme.TEXT, Theme.AMBER_GLOW, g) if self.enabled else Theme.TEXT_DISABLED
        label = fit_text(self.label, r.w - 16, self.size, True)
        blit_text(surf, label, (r.centerx, r.centery + off), self.size, col, bold=True,
                  anchor="center")


class Toggle(Widget):
    """Labelled on/off switch. ``on_change(value)``."""

    def __init__(self, rect, label: str, value: bool,
                 on_change: Optional[Callable[[bool], None]] = None, tooltip: str = ""):
        super().__init__(rect, True, tooltip)
        self.label = label
        self.value = bool(value)
        self.on_change = on_change
        self._anim = 1.0 if self.value else 0.0

    def handle_event(self, ev) -> bool:
        super().handle_event(ev)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos):
            self.set(not self.value)
            _click_sound()
            return True
        return False

    def set(self, value: bool) -> None:
        self.value = bool(value)
        if self.on_change:
            self.on_change(self.value)

    def update(self, dt: float) -> None:
        t = 1.0 if self.value else 0.0
        self._anim += (t - self._anim) * min(1.0, dt * 14.0)

    def draw(self, surf) -> None:
        r = self.rect
        col = Theme.AMBER_GLOW if self.hover else Theme.TEXT
        blit_text(surf, self.label, (r.x, r.centery), 17, col, anchor="midleft")
        sw = pygame.Rect(0, 0, 54, 24)
        sw.midright = (r.right, r.centery)
        surf.blit(inset_panel(sw.w, sw.h), sw)
        fill = _mix((70, 64, 58), Theme.AMBER_DIM, self._anim)
        inner = sw.inflate(-6, -6)
        inner.w = max(2, int(inner.w * (0.25 + 0.75 * self._anim)))
        pygame.draw.rect(surf, fill, inner)
        kx = int(sw.x + 3 + (sw.w - 24) * self._anim)
        knob = pygame.Rect(kx, sw.y + 2, 18, sw.h - 4)
        surf.blit(metal_panel(knob.w, knob.h, Theme.PANEL_LIGHT, rivets=False, seed=3), knob)
        blit_text(surf, "ON" if self.value else "OFF", (sw.x - 10, sw.centery), 14,
                  Theme.AMBER if self.value else Theme.TEXT_DIM, bold=True, anchor="midright")


class Slider(Widget):
    """Horizontal slider with label and value read-out. ``on_change(value)``."""

    def __init__(self, rect, label: str, value: float, vmin: float, vmax: float,
                 step: float = 0.0, fmt: Callable[[float], str] = lambda v: f"{v:.0f}",
                 on_change: Optional[Callable[[float], None]] = None, tooltip: str = ""):
        super().__init__(rect, True, tooltip)
        self.label = label
        self.vmin, self.vmax, self.step = float(vmin), float(vmax), float(step)
        self.value = self._snap(value)
        self.fmt = fmt
        self.on_change = on_change
        self.dragging = False

    def _snap(self, v: float) -> float:
        v = min(self.vmax, max(self.vmin, float(v)))
        if self.step > 0:
            v = self.vmin + round((v - self.vmin) / self.step) * self.step
            v = min(self.vmax, max(self.vmin, v))
        return v

    @property
    def track(self) -> pygame.Rect:
        r = self.rect
        return pygame.Rect(r.x + int(r.w * 0.42), r.centery - 4, int(r.w * 0.58) - 64, 8)

    def _from_x(self, x: int) -> None:
        t = self.track
        frac = (x - t.x) / max(1, t.w)
        v = self._snap(self.vmin + frac * (self.vmax - self.vmin))
        if v != self.value:
            self.value = v
            if self.on_change:
                self.on_change(v)

    def handle_event(self, ev) -> bool:
        super().handle_event(ev)
        hit = self.track.inflate(16, 20)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and hit.collidepoint(ev.pos):
            self.dragging = True
            self._from_x(ev.pos[0])
            return True
        if ev.type == pygame.MOUSEMOTION and self.dragging:
            self._from_x(ev.pos[0])
            return True
        if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and self.dragging:
            self.dragging = False
            _click_sound()
            return True
        return False

    def draw(self, surf) -> None:
        r = self.rect
        col = Theme.AMBER_GLOW if self.hover or self.dragging else Theme.TEXT
        blit_text(surf, self.label, (r.x, r.centery), 17, col, anchor="midleft")
        t = self.track
        surf.blit(inset_panel(t.w, t.h), t)
        frac = (self.value - self.vmin) / max(1e-9, self.vmax - self.vmin)
        fill = pygame.Rect(t.x + 1, t.y + 1, max(0, int((t.w - 2) * frac)), t.h - 2)
        pygame.draw.rect(surf, Theme.AMBER_DIM, fill)
        kx = t.x + int(t.w * frac)
        knob = pygame.Rect(0, 0, 14, 22)
        knob.center = (kx, t.centery)
        surf.blit(metal_panel(knob.w, knob.h, Theme.PANEL_LIGHT, rivets=False, seed=5), knob)
        pygame.draw.line(surf, Theme.AMBER, (knob.centerx, knob.y + 5), (knob.centerx, knob.bottom - 6))
        blit_text(surf, self.fmt(self.value), (r.right, r.centery), 16, Theme.AMBER,
                  bold=True, anchor="midright")


class Dropdown(Widget):
    """Click-to-open option list. ``options`` = [(value, label)], ``on_change(value)``.

    The open list takes every key: Up / Down move the highlight, Enter picks it, Escape
    closes the list.  ``option_tips`` {value: text}: shown beside the open list for the
    highlighted row (:meth:`WidgetGroup.draw_tooltip`).  A list too long for the window
    scrolls (mouse wheel, Up / Down)."""

    ROW_H = 28

    def __init__(self, rect, label: str, options: Sequence[Tuple[object, str]], value,
                 on_change: Optional[Callable[[object], None]] = None, tooltip: str = "",
                 label_w: Optional[int] = None, option_tips: Optional[dict] = None):
        super().__init__(rect, True, tooltip)
        self.option_tips = option_tips or {}
        self.label = label
        self.options = list(options)
        self.value = value
        self.on_change = on_change
        self.open = False
        self.hover_row = -1
        self.scroll = 0                 # first option shown in the open list
        self.label_w = label_w if label_w is not None else int(self.rect.w * 0.42)

    @property
    def popup_open(self) -> bool:
        return self.open

    def _rows(self) -> int:
        """How many options the open list shows at once."""
        n, surf = len(self.options), pygame.display.get_surface()
        if surf is None:
            return n
        b = self.box
        free = max(surf.get_height() - 4 - b.bottom - 2, b.y - 6) - 4
        return min(n, max(3, free // self.ROW_H))

    def _scroll_to(self, first: int) -> None:
        self.scroll = max(0, min(len(self.options) - self._rows(), first))

    @property
    def box(self) -> pygame.Rect:
        r = self.rect
        return pygame.Rect(r.x + self.label_w, r.y + 2, r.w - self.label_w, r.h - 4)

    def _list_rect(self) -> pygame.Rect:
        b = self.box
        h = self.ROW_H * self._rows() + 4
        rect = pygame.Rect(b.x, b.bottom + 2, b.w, h)
        surf = pygame.display.get_surface()
        if surf is not None and rect.bottom > surf.get_height() - 4:
            rect.bottom = b.y - 2
        return rect

    def current_label(self) -> str:
        for v, lab in self.options:
            if v == self.value:
                return lab
        return str(self.value)

    def handle_event(self, ev) -> bool:
        super().handle_event(ev)
        if self.open:
            lr = self._list_rect()
            if ev.type == pygame.MOUSEMOTION:
                self.hover_row = self._row_at(lr, ev.pos) if lr.collidepoint(ev.pos) else -1
                return True
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (4, 5):
                self._scroll_to(self.scroll + (1 if ev.button == 5 else -1))
                return True
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3):
                if lr.collidepoint(ev.pos) and ev.button == 1:
                    i = self._row_at(lr, ev.pos)
                    if 0 <= i < len(self.options):
                        self.select(self.options[i][0])
                        _click_sound()
                self.open = False
                return True
            if ev.type == pygame.MOUSEBUTTONUP:
                return True
            if ev.type == pygame.KEYDOWN:
                self._key(ev.key)
                return True
            return False
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.box.collidepoint(ev.pos):
            self.open = True
            self.hover_row = -1
            self._scroll_to(next((j for j, o in enumerate(self.options) if o[0] == self.value), 0)
                            - self._rows() + 1)
            _click_sound()
            return True
        return False

    def _row_at(self, lr: pygame.Rect, pos) -> int:
        return self.scroll + min(self._rows() - 1, max(0, (pos[1] - lr.y - 2) // self.ROW_H))

    def _key(self, key: int) -> None:
        """A key pressed while the list is open."""
        n = len(self.options)
        if key in (pygame.K_UP, pygame.K_DOWN) and n:
            i = self.hover_row
            if i < 0:                       # nothing highlighted yet: from the current value
                i = next((j for j, o in enumerate(self.options) if o[0] == self.value), -1)
            self.hover_row = i = max(0, min(n - 1, i + (1 if key == pygame.K_DOWN else -1)))
            self._scroll_to(min(i, max(self.scroll, i - self._rows() + 1)))
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_ESCAPE):
            self.open = False
            if key != pygame.K_ESCAPE and 0 <= self.hover_row < n:
                self.select(self.options[self.hover_row][0])
                _click_sound()

    def row_tip(self) -> Tuple[str, pygame.Rect]:
        """Text about the highlighted row of the open list ("" without one) and its rect."""
        lr, i = self._list_rect(), self.hover_row
        if not (self.open and 0 <= i < len(self.options)):
            return "", lr
        return (self.option_tips.get(self.options[i][0], ""),
                pygame.Rect(lr.x, lr.y + 2 + (i - self.scroll) * self.ROW_H, lr.w, self.ROW_H))

    def select(self, value) -> None:
        self.value = value
        if self.on_change:
            self.on_change(value)

    def draw(self, surf) -> None:
        r = self.rect
        col = Theme.AMBER_GLOW if self.hover or self.open else Theme.TEXT
        blit_text(surf, self.label, (r.x, r.centery), 17, col, anchor="midleft")
        b = self.box
        surf.blit(inset_panel(b.w, b.h), b)
        blit_text(surf, fit_text(self.current_label(), b.w - 34, 16), (b.x + 10, b.centery),
                  16, Theme.TEXT, anchor="midleft")
        cx, cy = b.right - 14, b.centery
        pts = [(cx - 5, cy - 3), (cx + 5, cy - 3), (cx, cy + 3)] if not self.open else \
            [(cx - 5, cy + 3), (cx + 5, cy + 3), (cx, cy - 3)]
        pygame.draw.polygon(surf, Theme.AMBER, pts)

    def draw_popup(self, surf) -> None:
        if not self.open:
            return
        lr = self._list_rect()
        surf.blit(metal_panel(lr.w, lr.h, Theme.PANEL_DARK, rivets=False, seed=11), lr)
        pygame.draw.rect(surf, Theme.AMBER_DIM, lr, 1)
        rows = self._rows()
        self._scroll_to(self.scroll)
        for k, (v, lab) in enumerate(self.options[self.scroll:self.scroll + rows]):
            i = k + self.scroll
            row = pygame.Rect(lr.x + 2, lr.y + 2 + k * self.ROW_H, lr.w - 4, self.ROW_H)
            if i == self.hover_row:
                pygame.draw.rect(surf, (90, 62, 26), row)
            col = Theme.AMBER if v == self.value else Theme.TEXT
            blit_text(surf, fit_text(lab, row.w - 20, 16), (row.x + 10, row.centery), 16, col,
                      anchor="midleft")
        for up, more in ((True, self.scroll > 0), (False, self.scroll + rows < len(self.options))):
            if more:
                x, y, d = lr.right - 12, (lr.y + 8 if up else lr.bottom - 8), (-4 if up else 4)
                pygame.draw.polygon(surf, Theme.AMBER, [(x - 5, y - d // 2), (x + 5, y - d // 2),
                                                        (x, y + d // 2)])


class Segmented(Widget):
    """Row of mutually exclusive choices. ``options`` = [(value, label)]."""

    def __init__(self, rect, label: str, options: Sequence[Tuple[object, str]], value,
                 on_change: Optional[Callable[[object], None]] = None, label_w: int = 0):
        super().__init__(rect)
        self.label = label
        self.options = list(options)
        self.value = value
        self.on_change = on_change
        self.label_w = label_w
        self.hover_i = -1

    def _cells(self) -> List[pygame.Rect]:
        r = self.rect
        x0 = r.x + self.label_w
        w = (r.right - x0) / max(1, len(self.options))
        return [pygame.Rect(int(x0 + i * w) + 2, r.y, int(w) - 4, r.h)
                for i in range(len(self.options))]

    def handle_event(self, ev) -> bool:
        super().handle_event(ev)
        if ev.type == pygame.MOUSEMOTION:
            self.hover_i = next((i for i, c in enumerate(self._cells())
                                 if c.collidepoint(ev.pos)), -1)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for i, c in enumerate(self._cells()):
                if c.collidepoint(ev.pos):
                    self.value = self.options[i][0]
                    _click_sound()
                    if self.on_change:
                        self.on_change(self.value)
                    return True
        return False

    def draw(self, surf) -> None:
        r = self.rect
        if self.label:
            blit_text(surf, self.label, (r.x, r.centery), 17, Theme.TEXT, anchor="midleft")
        for i, c in enumerate(self._cells()):
            sel = self.options[i][0] == self.value
            if sel:
                surf.blit(metal_panel(c.w, c.h, (92, 68, 38), rivets=False, seed=i + 2), c)
                pygame.draw.rect(surf, Theme.AMBER, c, 2)
            else:
                surf.blit(inset_panel(c.w, c.h, (30, 28, 25) if i != self.hover_i else (46, 40, 34)), c)
            col = Theme.AMBER_GLOW if sel else (Theme.TEXT if i == self.hover_i else Theme.TEXT_DIM)
            blit_text(surf, self.options[i][1], c.center, 16, col, bold=sel, anchor="center")


class TextInput(Widget):
    """Single-line text field (click to focus, type, Enter/Esc to leave)."""

    def __init__(self, rect, text_value: str = "", max_len: int = 24, numeric: bool = False,
                 on_change: Optional[Callable[[str], None]] = None, placeholder: str = ""):
        super().__init__(rect)
        self.value = str(text_value)
        self.max_len = max_len
        self.numeric = numeric
        self.on_change = on_change
        self.focused = False
        self.placeholder = placeholder
        self._blink = 0.0

    def handle_event(self, ev) -> bool:
        super().handle_event(ev)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            self.focused = self.rect.collidepoint(ev.pos)
            return self.focused
        if not self.focused or ev.type != pygame.KEYDOWN:
            return False
        if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_ESCAPE, pygame.K_TAB):
            self.focused = False
            return True
        if ev.key == pygame.K_BACKSPACE:
            self.value = self.value[:-1]
        else:
            ch = getattr(ev, "unicode", "") or ""
            if not ch or not ch.isprintable():
                return True
            if self.numeric and not ch.isdigit():
                return True
            if len(self.value) < self.max_len:
                self.value += ch
        if self.on_change:
            self.on_change(self.value)
        return True

    def update(self, dt: float) -> None:
        self._blink = (self._blink + dt) % 1.0

    def draw(self, surf) -> None:
        r = self.rect
        surf.blit(inset_panel(r.w, r.h), r)
        if self.focused:
            pygame.draw.rect(surf, Theme.AMBER, r, 1)
        shown = self.value if self.value or self.focused else self.placeholder
        col = Theme.TEXT if self.value else Theme.TEXT_DIM
        s = fit_text(shown, r.w - 20, 17)
        tr = blit_text(surf, s, (r.x + 10, r.centery), 17, col, anchor="midleft")
        if self.focused and self._blink < 0.55:
            x = tr.right + 2 if self.value else r.x + 10
            pygame.draw.line(surf, Theme.AMBER, (x, r.y + 6), (x, r.bottom - 7), 2)


class WidgetGroup:
    """Holds widgets, routes events (open pop-ups first) and draws them."""

    def __init__(self, widgets: Optional[List[Widget]] = None):
        self.widgets: List[Widget] = list(widgets or [])

    def add(self, w: Widget) -> Widget:
        self.widgets.append(w)
        return w

    def clear(self) -> None:
        self.widgets.clear()

    def handle_event(self, ev) -> bool:
        for w in self.widgets:
            if w.visible and w.popup_open:
                if w.handle_event(ev):
                    return True
        consumed = False
        for w in self.widgets:
            if not w.visible or w.popup_open:
                continue
            if w.handle_event(ev):
                consumed = True
                if ev.type != pygame.MOUSEMOTION:
                    # mouse-up must still reach other pressed widgets
                    if ev.type == pygame.MOUSEBUTTONUP:
                        continue
                    return True
        return consumed

    def update(self, dt: float) -> None:
        for w in self.widgets:
            w.update(dt)

    def draw(self, surf) -> None:
        for w in self.widgets:
            if w.visible:
                w.draw(surf)
        for w in self.widgets:
            if w.visible:
                w.draw_popup(surf)

    def hovered_tooltip(self) -> str:
        for w in self.widgets:
            if w.visible and w.hover and w.tooltip:
                return w.tooltip
        return ""

    def popup(self) -> Optional[Widget]:
        """The widget whose drop-down list is open, or None."""
        return next((w for w in self.widgets if w.visible and w.popup_open), None)

    def draw_tooltip(self, surf, mouse_pos, width: int = 360) -> Optional[pygame.Rect]:
        """What the mouse is over, in a box that leaves the widget itself in view; while a
        list is open the text of its highlighted row, beside the list."""
        w = self.popup()
        if w is not None:
            tip, row = w.row_tip() if isinstance(w, Dropdown) else ("", w.rect)
            return draw_tooltip(surf, row.center, [(tip, Theme.TEXT)], width,
                                beside=row) if tip else None
        w = next((w for w in self.widgets if w.visible and w.hover and w.tooltip), None)
        return draw_tooltip(surf, mouse_pos, [(w.tooltip, Theme.TEXT)], width,
                            avoid=w.rect) if w is not None else None


def draw_tooltip(surf: pygame.Surface, pos, lines: Sequence[Tuple[str, Color]],
                 width: int = 260, title: str = "", title_color: Color = Theme.AMBER,
                 avoid: Optional[pygame.Rect] = None,
                 beside: Optional[pygame.Rect] = None) -> pygame.Rect:
    """Tooltip box near ``pos`` (kept on screen). ``lines`` = [(text, colour)].

    ``avoid``: the box goes below this rect, above it without room there, else to its side;
    ``beside``: right of this rect, else left of it, else below or above."""
    wrapped: List[Tuple[str, Color]] = []
    for s, c in lines:
        for ln in wrap_text(s, width - 20, 14):
            wrapped.append((ln, c))
    if beside and not title:                # no wider than its text
        width = min(width, 20 + max((font(14).size(s)[0] for s, _ in wrapped), default=0))
    h = 12 + (24 if title else 0) + 18 * len(wrapped)
    r = pygame.Rect(0, 0, width, h)
    r.bottomright = (int(pos[0]) - 8, int(pos[1]) + h // 2)
    sw, sh = surf.get_size()
    screen = pygame.Rect(4, 4, sw - 8, sh - 8)
    keep = beside or avoid
    if keep:
        mid = pygame.Rect(int(pos[0]) - width // 2, 0, width, h).clamp(screen).x
        side = pygame.Rect(0, keep.y, width, h).clamp(screen).y
        spots = [(mid, keep.bottom + 6), (mid, keep.y - 6 - h),
                 (keep.right + 6, side), (keep.x - 6 - width, side)]
        if beside:
            spots = spots[2:] + spots[:2]
        r.topleft = next((p for p in spots if screen.contains(pygame.Rect(p, r.size))), spots[0])
    r.clamp_ip(screen)
    bg = pygame.Surface(r.size, pygame.SRCALPHA)
    bg.fill((16, 14, 12, 236))
    surf.blit(bg, r)
    pygame.draw.rect(surf, Theme.AMBER_DIM, r, 1)
    y = r.y + 6
    if title:
        blit_text(surf, title, (r.x + 10, y), 16, title_color, bold=True)
        y += 24
    for s, c in wrapped:
        blit_text(surf, s, (r.x + 10, y), 14, c)
        y += 18
    return r


# ---------------------------------------------------------------------------
# scenes
# ---------------------------------------------------------------------------

class Scene:
    """Base class of every screen on the app's scene stack.

    ``overlay`` scenes are drawn on top of the scene below them (which keeps
    being drawn but is not updated - the game is paused underneath).
    """

    overlay = False
    #: waits for work in a background thread and wants few redraws (see ``App.step``)
    quiet = False

    def __init__(self, app):
        self.app = app

    def on_enter(self) -> None:
        """Called when the scene becomes the top of the stack."""

    def on_exit(self) -> None:
        """Called when the scene is removed from the stack."""

    def on_cover(self) -> None:
        """Called when another scene is pushed on top of this one.

        The covered scene receives no more events until it is the top again,
        so it should drop any half-finished mouse interaction (the button
        release goes to the scene on top).
        """

    def on_resize(self) -> None:
        """The window size changed: recompute the layout."""

    def handle_event(self, ev) -> None:
        pass

    def update(self, dt: float) -> None:
        pass

    def draw(self, surf: pygame.Surface) -> None:
        pass

    def cursor_kind(self, pos) -> str:
        """Name of the mouse cursor to show (see ``input.CURSORS``)."""
        return "arrow"
