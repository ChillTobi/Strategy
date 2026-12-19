"""Menu screens: main menu, new game, pause, save / load, settings, game over.

All screens are :class:`~wasteland.ui_widgets.Scene` subclasses living on the
app's scene stack. Sub-menus are *overlay* scenes: they draw a dimmed copy of
whatever is below (the title backdrop or the paused battlefield) plus a
riveted metal window.

The title backdrop (:class:`Backdrop`) is drawn procedurally: a dusty orange
sky with a hazy sun, three layers of ruined-city silhouettes, a broken
highway, power pylons, drifting smoke columns and blowing dust.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Tuple

import pygame

from . import data, saveload
from .settings import DIFFICULTIES, GAME_TITLE, MAP_SIZES, RESOLUTIONS, RESOURCE_LEVELS
from .ui_widgets import (Button, Dropdown, Scene, Segmented, Slider, TextInput, Theme, Toggle,
                         WidgetGroup, blit_text, dim_overlay, draw_window, fit_text, inset_panel,
                         metal_panel, text, wrap_text)

VERSION = "1.0"


# ---------------------------------------------------------------------------
# procedural title backdrop
# ---------------------------------------------------------------------------

def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class Backdrop:
    """Animated post-apocalyptic skyline, cached per window size."""

    def __init__(self, seed: int = 1983):
        self.seed = seed
        self._cache: Dict[Tuple[int, int], pygame.Surface] = {}
        self._fg: Dict[Tuple[int, int], pygame.Surface] = {}
        self._emitters: Dict[Tuple[int, int], List[Tuple[float, float, float]]] = {}
        self._puffs: List[pygame.Surface] = []
        self._haze: Dict[Tuple[int, int], pygame.Surface] = {}
        self.t = 0.0
        self._particles: List[list] = []
        self._rng = random.Random(seed)

    # -- static layers ----------------------------------------------------
    def _sky(self, w: int, h: int) -> pygame.Surface:
        s = pygame.Surface((w, h))
        top, mid, low = (34, 22, 24), (140, 70, 34), (226, 150, 70)
        for y in range(h):
            t = y / max(1, h - 1)
            c = _lerp(top, mid, t / 0.55) if t < 0.55 else _lerp(mid, low, (t - 0.55) / 0.45)
            pygame.draw.line(s, c, (0, y), (w, y))
        # hazy sun
        sun = pygame.Surface((w // 4, w // 4), pygame.SRCALPHA)
        cx = cy = w // 8
        for i in range(30, 0, -1):
            r = int(cx * i / 30)
            a = int(10 + 120 * (1 - i / 30) ** 2)
            pygame.draw.circle(sun, (255, 214, 150, min(255, a)), (cx, cy), r)
        pygame.draw.circle(sun, (255, 236, 190), (cx, cy), max(6, w // 40))
        s.blit(sun, (int(w * 0.68) - cx, int(h * 0.38) - cy))
        # long soft cloud streaks (drawn at low resolution, blurred by scaling)
        rng = random.Random(self.seed + 1)
        lw, lh = max(8, w // 6), max(8, h // 6)
        band = pygame.Surface((lw, lh), pygame.SRCALPHA)
        for _ in range(22):
            cw = rng.randrange(lw // 6, lw // 2)
            x, y = rng.randrange(-cw // 2, lw), rng.randrange(0, int(lh * 0.55))
            pygame.draw.ellipse(band, (70, 38, 34, rng.randrange(30, 70)),
                                (x, y, cw, rng.randrange(2, 5)))
        band = pygame.transform.smoothscale(band, (lw // 2, lh // 2))
        s.blit(pygame.transform.smoothscale(band, (w, h)), (0, 0))
        return s

    @staticmethod
    def _building(rng: random.Random, x: int, base: int, bw: int, bh: int):
        """Polygon of a ruined building silhouette (jagged broken top)."""
        top = base - bh
        pts = [(x, base)]
        left_h = top + rng.randint(0, bh // 4)
        pts.append((x, left_h))
        steps = rng.randint(2, 5)
        for i in range(1, steps):
            px = x + bw * i // steps + rng.randint(-3, 3)
            py = top + rng.randint(0, max(1, bh // 3))
            if rng.random() < 0.4:
                pts.append((px - 2, py + rng.randint(4, 14)))
            pts.append((px, py))
        pts.append((x + bw, top + rng.randint(0, bh // 2)))
        pts.append((x + bw, base))
        return pts

    def _skyline(self, w: int, h: int, base: int, color, hmin: float, hmax: float,
                 density: float, seed: int, windows: Optional[tuple] = None) -> pygame.Surface:
        rng = random.Random(seed)
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        x = -rng.randint(0, 40)
        while x < w:
            bw = rng.randint(int(w * 0.03), int(w * 0.09))
            bh = rng.randint(int(h * hmin), int(h * hmax))
            if rng.random() < density:
                pts = self._building(rng, x, base, bw, bh)
                pygame.draw.polygon(s, color, pts)
                # exposed steel frame sticking out of the broken top
                if rng.random() < 0.35 and bw > 24:
                    body_y = base - bh + bh // 3
                    cols = [x + rng.randint(4, bw // 2), x + rng.randint(bw // 2, bw - 4)]
                    tops = []
                    for fx in cols:
                        ty = base - bh - rng.randint(6, 22)
                        pygame.draw.line(s, color, (fx, body_y), (fx, ty), 2)
                        tops.append(ty)
                    by = max(tops) + rng.randint(2, 8)
                    pygame.draw.line(s, color, (cols[0], by),
                                     (cols[0] + int((cols[1] - cols[0]) * rng.uniform(0.4, 1.0)), by), 2)
                if windows:
                    # a few burning windows - the city is dead, not dark
                    for _k in range(rng.randint(0, 3)):
                        wx = rng.randint(x + 3, max(x + 4, x + bw - 6))
                        wy = rng.randint(base - bh + 12, max(base - bh + 13, base - 10))
                        s.fill(windows, (wx, wy, 3, 4))
            x += bw + rng.randint(-4, int(w * 0.02))
        return s

    def _foreground(self, w: int, h: int) -> pygame.Surface:
        rng = random.Random(self.seed + 7)
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        ground = int(h * 0.86)
        dark = (16, 11, 10)
        # broken highway with a collapsed span
        deck_y = int(h * 0.70)
        x0, x1 = int(w * 0.04), int(w * 0.46)
        pygame.draw.polygon(s, (28, 18, 16), [(x0, deck_y), (x1, deck_y + 6), (x1 - 10, deck_y + 18),
                                              (x0, deck_y + 14)])
        for px in range(x0 + 30, x1 - 20, int(w * 0.09)):
            pygame.draw.rect(s, (24, 16, 14), (px, deck_y + 12, 14, ground - deck_y))
        pygame.draw.polygon(s, (24, 16, 14), [(x1 - 10, deck_y + 6), (x1 + 50, deck_y + 70),
                                              (x1 + 40, deck_y + 82), (x1 - 18, deck_y + 18)])
        # rebar sticking out
        for i in range(6):
            bx = x1 - 6 + rng.randint(-4, 6)
            pygame.draw.line(s, (40, 26, 20), (bx, deck_y + 4), (bx + rng.randint(4, 14),
                                                                 deck_y - rng.randint(6, 16)), 1)
        # power pylon (bent)
        px, py = int(w * 0.83), ground
        ph = int(h * 0.34)
        top = (px + 18, py - ph)
        for off in (-22, 22):
            pygame.draw.line(s, dark, (px + off, py), top, 3)
        for k in range(1, 6):
            yy = py - ph * k // 6
            half = int(22 * (1 - k / 6.5))
            pygame.draw.line(s, dark, (px - half + 18 * k // 6, yy), (px + half + 18 * k // 6, yy), 2)
            pygame.draw.line(s, dark, (px - half + 18 * k // 6, yy),
                             (px + half + 18 * (k + 1) // 6, yy - ph // 6), 1)
        pygame.draw.line(s, dark, (top[0] - 30, top[1] + 10), (top[0] + 26, top[1] + 4), 3)
        # sagging wire
        pts = [(top[0] - 30 + i * 8, top[1] + 10 + int(math.sin(i / 12 * math.pi) * 40)) for i in range(14)]
        pygame.draw.lines(s, dark, False, pts, 1)
        # rubble dunes
        pts = [(0, h)]
        for i in range(0, w + 40, 40):
            pts.append((i, ground - int(18 * math.sin(i * 0.011 + 1.3) + rng.randint(0, 10))))
        pts.append((w, h))
        pygame.draw.polygon(s, (22, 14, 12), pts)
        for _ in range(40):
            x = rng.randrange(w)
            y = ground + rng.randrange(-6, h - ground)
            r = rng.randrange(2, 9)
            pygame.draw.polygon(s, (30, 20, 16), [(x - r, y), (x, y - r + 2), (x + r, y + 1)])
        # burnt car wreck
        cx, cy = int(w * 0.62), ground + 6
        pygame.draw.polygon(s, (12, 8, 8), [(cx - 40, cy), (cx - 36, cy - 14), (cx - 18, cy - 16),
                                            (cx - 8, cy - 28), (cx + 22, cy - 28), (cx + 34, cy - 14),
                                            (cx + 44, cy - 12), (cx + 44, cy)])
        pygame.draw.circle(s, (8, 6, 6), (cx - 24, cy), 8)
        pygame.draw.circle(s, (8, 6, 6), (cx + 28, cy), 8)
        # bottom vignette
        vg = pygame.Surface((1, 64), pygame.SRCALPHA)
        for y in range(64):
            vg.set_at((0, y), (6, 4, 4, int(200 * (y / 63) ** 1.5)))
        s.blit(pygame.transform.scale(vg, (w, int(h * 0.2))), (0, h - int(h * 0.2)))
        return s

    def _build(self, w: int, h: int) -> pygame.Surface:
        surf = self._sky(w, h)
        base_far, base_mid = int(h * 0.80), int(h * 0.86)
        far = self._skyline(w, h, base_far, (120, 66, 46), 0.12, 0.34, 0.9, self.seed + 2,
                            windows=(255, 150, 70, 150))
        far.set_alpha(150)
        surf.blit(far, (0, 0))
        # haze between layers
        hz = pygame.Surface((1, 32), pygame.SRCALPHA)
        for y in range(32):
            hz.set_at((0, y), (220, 140, 80, int(110 * math.sin(y / 31 * math.pi))))
        surf.blit(pygame.transform.smoothscale(hz, (w, int(h * 0.22))), (0, int(h * 0.62)))
        mid = self._skyline(w, h, base_mid, (52, 30, 26), 0.10, 0.42, 0.75, self.seed + 3,
                            windows=(255, 120, 50, 170))
        surf.blit(mid, (0, 0))
        surf.blit(self._foreground(w, h), (0, 0))
        rng = random.Random(self.seed + 9)
        self._emitters[(w, h)] = [(rng.uniform(0.08, 0.92) * w, base_mid - rng.uniform(0.08, 0.3) * h,
                                   rng.uniform(0.6, 1.4)) for _ in range(4)]
        return surf.convert() if pygame.display.get_surface() is not None else surf

    def _puff_imgs(self) -> List[pygame.Surface]:
        if not self._puffs:
            for r in (10, 16, 24, 34, 46):
                s = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
                for i in range(r, 0, -2):
                    a = int(26 * (1 - i / r) + 4)
                    pygame.draw.circle(s, (40, 30, 28, a), (r, r), i)
                self._puffs.append(s)
        return self._puffs

    # -- animation --------------------------------------------------------
    def update(self, dt: float, size: Tuple[int, int]) -> None:
        self.t += dt
        rng = self._rng
        ems = self._emitters.get(size)
        if ems:
            for (x, y, k) in ems:
                if rng.random() < dt * 5 * k:
                    self._particles.append([x + rng.uniform(-6, 6), y, rng.uniform(4, 10),
                                            -rng.uniform(14, 26), 0.0, rng.uniform(7, 12)])
        if rng.random() < dt * 8:
            w, h = size
            self._particles.append([-10, rng.uniform(0.55, 0.95) * h, rng.uniform(40, 90), 0.0,
                                    0.0, rng.uniform(10, 16), "dust"])
        for p in self._particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[4] += dt
        self._particles = [p for p in self._particles if p[4] < p[5] and p[0] < size[0] + 40]

    def draw(self, surf: pygame.Surface) -> None:
        size = surf.get_size()
        bg = self._cache.get(size)
        if bg is None:
            if len(self._cache) > 3:
                self._cache.clear()
            bg = self._build(*size)
            self._cache[size] = bg
        surf.blit(bg, (0, 0))
        puffs = self._puff_imgs()
        for p in self._particles:
            life = p[4] / p[5]
            if len(p) > 6:   # dust mote
                a = int(120 * math.sin(life * math.pi))
                pygame.draw.circle(surf, (230, 170, 110), (int(p[0]), int(p[1])), 1)
                continue
            idx = min(len(puffs) - 1, int(life * len(puffs)))
            img = puffs[idx]
            img.set_alpha(int(255 * (1 - life) ** 0.8))
            surf.blit(img, (int(p[0]) - img.get_width() // 2, int(p[1]) - img.get_height() // 2))


_title_cache: Dict[tuple, pygame.Surface] = {}


def title_image(size: int) -> pygame.Surface:
    """Rusty-metal title lettering (cached)."""
    key = (size,)
    img = _title_cache.get(key)
    if img is not None:
        return img
    words = GAME_TITLE.upper().split()
    top_word = words[0] if words else "WASTELAND"
    bottom = " ".join(words[1:]) or "COMMAND"
    f_top = text(top_word, size, (255, 255, 255), bold=True, title=True)
    f_bot = text(" ".join(bottom), int(size * 0.42), Theme.AMBER, bold=True, title=True)
    w = max(f_top.get_width(), f_bot.get_width()) + 16
    h = f_top.get_height() + f_bot.get_height() + 10
    img = pygame.Surface((w, h), pygame.SRCALPHA)
    # metal gradient fill of the big word
    grad = pygame.Surface(f_top.get_size(), pygame.SRCALPHA)
    gh = grad.get_height()
    for y in range(gh):
        t = y / max(1, gh - 1)
        c = _lerp((236, 214, 170), (150, 96, 50), t) if t < 0.6 else _lerp((120, 62, 30), (200, 120, 60), (t - 0.6) / 0.4)
        pygame.draw.line(grad, c + (255,), (0, y), (grad.get_width(), y))
    word = f_top.copy()
    word.blit(grad, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    shadow = text(top_word, size, (0, 0, 0), bold=True, title=True)
    x0 = (w - f_top.get_width()) // 2
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (3, 4)):
        img.blit(shadow, (x0 + dx, 2 + dy))
    img.blit(word, (x0, 2))
    # scratches across the lettering
    rng = random.Random(5)
    for _ in range(14):
        x = rng.randrange(x0, x0 + f_top.get_width())
        y = rng.randrange(6, f_top.get_height() - 6)
        pygame.draw.line(img, (60, 36, 24, 120), (x, y), (x + rng.randrange(8, 30), y + rng.randrange(-3, 3)))
    yb = f_top.get_height() + 4
    xb = (w - f_bot.get_width()) // 2
    sh2 = text(" ".join(bottom), int(size * 0.42), (0, 0, 0), bold=True, title=True)
    img.blit(sh2, (xb + 2, yb + 2))
    img.blit(f_bot, (xb, yb))
    pygame.draw.line(img, Theme.AMBER_DIM, (8, yb + f_bot.get_height() // 2),
                     (xb - 12, yb + f_bot.get_height() // 2), 2)
    pygame.draw.line(img, Theme.AMBER_DIM, (xb + f_bot.get_width() + 12, yb + f_bot.get_height() // 2),
                     (w - 8, yb + f_bot.get_height() // 2), 2)
    _title_cache[key] = img
    return img


# ---------------------------------------------------------------------------
# base classes
# ---------------------------------------------------------------------------

class MenuScene(Scene):
    """Scene with a WidgetGroup; ``build()`` creates widgets for the window size."""

    def __init__(self, app):
        super().__init__(app)
        self.ui = WidgetGroup()
        self.build()

    def build(self) -> None:
        pass

    def on_resize(self) -> None:
        self.build()

    def handle_event(self, ev) -> None:
        if self.ui.handle_event(ev):
            return
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
            self.back()

    def back(self) -> None:
        self.app.pop()

    def update(self, dt: float) -> None:
        self.ui.update(dt)

    @property
    def size(self) -> Tuple[int, int]:
        return self.app.screen.get_size()


class OverlayMenu(MenuScene):
    """A modal window over the scene below (dimmed)."""

    overlay = True
    title = ""
    window_size = (420, 400)

    def window_rect(self) -> pygame.Rect:
        w, h = self.size
        ww, wh = min(self.window_size[0], w - 40), min(self.window_size[1], h - 40)
        r = pygame.Rect(0, 0, ww, wh)
        r.center = (w // 2, h // 2)
        return r

    def draw(self, surf) -> None:
        surf.blit(dim_overlay(surf.get_size(), 150), (0, 0))
        self.content = draw_window(surf, self.window_rect(), self.title)
        self.draw_content(surf, self.content)
        self.ui.draw(surf)

    def draw_content(self, surf, content: pygame.Rect) -> None:
        pass

    def content_rect(self) -> pygame.Rect:
        r = self.window_rect()
        return pygame.Rect(r.x + 20, r.y + 14 + 40 + 14, r.w - 40, r.h - 14 - 40 - 34)


# ---------------------------------------------------------------------------
# main menu
# ---------------------------------------------------------------------------

class MainMenuScene(MenuScene):
    """Title screen: New Game, Load Game, Settings, Exit."""

    def build(self) -> None:
        self.ui.clear()
        w, h = self.size
        bw, bh, gap = 320, 50, 14
        x = w // 2 - bw // 2
        y = int(h * 0.44)
        has_saves = bool(saveload.list_saves())
        items = [("NEW GAME", self.app.open_new_game, pygame.K_n, True),
                 ("LOAD GAME", lambda: self.app.push(SaveLoadScene(self.app, "load")), pygame.K_l,
                  has_saves),
                 ("SETTINGS", lambda: self.app.push(SettingsScene(self.app)), pygame.K_s, True),
                 ("EXIT", self.app.quit, None, True)]
        for i, (label, cb, key, en) in enumerate(items):
            b = Button((x, y + i * (bh + gap), bw, bh), label, cb, hotkey=key, enabled=en,
                       style="primary" if i == 0 else ("danger" if label == "EXIT" else "normal"),
                       size=20)
            if not en:
                b.tooltip = "No saved games yet"
            self.ui.add(b)

    def on_enter(self) -> None:
        self.build()

    def back(self) -> None:
        pass   # Esc on the title screen does nothing

    def update(self, dt: float) -> None:
        super().update(dt)
        self.app.backdrop.update(dt, self.size)

    def draw(self, surf) -> None:
        self.app.backdrop.draw(surf)
        w, h = surf.get_size()
        top = self.app.top is self
        timg = title_image(max(48, int(h * 0.12)))
        surf.blit(timg, timg.get_rect(midtop=(w // 2, int(h * 0.1))))
        if top:
            blit_text(surf, "A post-apocalyptic real-time strategy game",
                      (w // 2, int(h * 0.1) + timg.get_height() + 4), 16, (240, 210, 170),
                      anchor="midtop")
            self.ui.draw(surf)
            tip = self.ui.hovered_tooltip()
            if tip:
                blit_text(surf, tip, (w // 2, int(h * 0.44) - 26), 14, Theme.TEXT_DIM, anchor="center")
        blit_text(surf, f"v{VERSION}", (w - 12, h - 10), 13, (200, 170, 140), anchor="bottomright")


# ---------------------------------------------------------------------------
# new game
# ---------------------------------------------------------------------------

def faction_specials(fid: str) -> List[Tuple[str, str]]:
    """``(name, kind)`` of the units, buildings and upgrades only faction
    ``fid`` has (the factions are asymmetric, ARCHITECTURE.md section 11)."""
    other = data.other_faction(fid)
    out: List[Tuple[str, str]] = []
    for role in data.UNIT_ROLES:
        if data.unit_available(fid, role) and not data.unit_available(other, role):
            d = data.unit_def(fid, role)
            out.append((d.name, "infantry" if d.category == "infantry" else "vehicle"))
    for role in data.BUILDING_ROLES:
        if data.building_available(fid, role) and not data.building_available(other, role):
            out.append((data.building_def(fid, role).name, "building"))
    for uid in data.UPGRADE_IDS:
        if data.upgrade_available(fid, uid) and not data.upgrade_available(other, uid):
            out.append((data.upgrade_def(fid, uid).name, "upgrade"))
    return out


class NewGameScene(OverlayMenu):
    """Faction choice, difficulty, map size, seed, fog of war, Start."""

    title = "New Game"
    window_size = (900, 636)

    def __init__(self, app):
        s = app.settings
        self.faction = getattr(app, "last_faction", "coalition")
        self.difficulty = s.difficulty if s.difficulty in DIFFICULTIES else "normal"
        self.map_size = s.map_size if s.map_size in MAP_SIZES else "medium"
        self.resources = s.resources if s.resources in RESOURCE_LEVELS else "mid"
        self.fog = bool(s.fog_of_war)
        self.seed_text = str(random.randrange(1, 999999))
        super().__init__(app)

    def build(self) -> None:
        self.ui.clear()
        c = self.content_rect()
        card_w = (c.w - 16) // 2
        self.cards = [pygame.Rect(c.x, c.y, card_w, 230),
                      pygame.Rect(c.x + card_w + 16, c.y, card_w, 230)]
        y = c.y + 248
        lw = 150
        self.ui.add(Segmented((c.x, y, c.w, 34), "Difficulty",
                              [(d, d.title()) for d in DIFFICULTIES], self.difficulty,
                              self._set_diff, label_w=lw))
        y += 46
        self.ui.add(Segmented((c.x, y, c.w, 34), "Map size",
                              [(k, f"{k.title()} {v}x{v}") for k, v in MAP_SIZES.items()],
                              self.map_size, self._set_size, label_w=lw))
        y += 46
        self.ui.add(Segmented((c.x, y, c.w, 34), "Resources",
                              [(k, k.title()) for k in RESOURCE_LEVELS], self.resources,
                              self._set_resources, label_w=lw))
        y += 46
        self.seed_input = self.ui.add(TextInput((c.x + lw, y, 160, 34), self.seed_text, 9,
                                                numeric=True, on_change=self._set_seed,
                                                placeholder="random"))
        self.ui.add(Button((c.x + lw + 170, y, 130, 34), "RANDOMISE", self._randomise, size=14))
        y += 46
        self.ui.add(Toggle((c.x, y, lw + 150, 34), "Fog of war", self.fog, self._set_fog))
        r = self.window_rect()
        self.ui.add(Button((r.x + 20, r.bottom - 66, 160, 46), "BACK", self.back,
                           hotkey=None, size=18))
        self.ui.add(Button((r.right - 240, r.bottom - 66, 220, 46), "START", self.start,
                           hotkey=pygame.K_RETURN, style="primary", size=22))

    def _set_diff(self, v):
        self.difficulty = v

    def _set_size(self, v):
        self.map_size = v

    def _set_resources(self, v):
        self.resources = v

    def _set_seed(self, v):
        self.seed_text = v

    def _set_fog(self, v):
        self.fog = v

    def _randomise(self):
        self.seed_text = str(random.randrange(1, 999999))
        self.seed_input.value = self.seed_text

    def handle_event(self, ev) -> None:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for i, rc in enumerate(self.cards):
                if rc.collidepoint(ev.pos):
                    self.faction = data.FACTION_IDS[i]
                    if self.app.sound:
                        self.app.sound.play("click")
                    return
        if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_LEFT, pygame.K_RIGHT) \
                and not self.seed_input.focused:
            i = data.FACTION_IDS.index(self.faction)
            self.faction = data.FACTION_IDS[(i + (1 if ev.key == pygame.K_RIGHT else -1)) % 2]
            return
        super().handle_event(ev)

    def options(self) -> dict:
        try:
            seed = int(self.seed_text)
        except ValueError:
            seed = random.randrange(1, 999999)
        return {"faction": self.faction, "difficulty": self.difficulty,
                "map_size": self.map_size, "resources": self.resources, "seed": seed,
                "fog_of_war": self.fog}

    def start(self) -> None:
        s = self.app.settings
        s.difficulty, s.map_size, s.fog_of_war = self.difficulty, self.map_size, self.fog
        s.resources = self.resources
        s.save()
        self.app.last_faction = self.faction
        self.app.start_new_game(self.options())

    def draw_content(self, surf, c) -> None:
        sp = self.app.sprites
        for i, rc in enumerate(self.cards):
            fid = data.FACTION_IDS[i]
            fac = data.FACTIONS[fid]
            sel = fid == self.faction
            surf.blit(inset_panel(rc.w, rc.h, (30, 27, 24) if sel else (18, 17, 15)), rc)
            if sel:
                pygame.draw.rect(surf, Theme.AMBER, rc, 2)
                pygame.draw.rect(surf, fac.color, rc.inflate(-6, -6), 1)
            icon = sp.icon(fid, "main_building", (168, 112))
            surf.blit(icon, (rc.x + 12, rc.y + 12))
            unit = sp.icon(fid, "heavy", (120, 80))
            surf.blit(unit, (rc.x + 30, rc.y + 132))
            tx = rc.x + 196
            blit_text(surf, fac.name.upper(), (tx, rc.y + 16), 20, fac.color, bold=True)
            y = rc.y + 48
            for ln in wrap_text(fac.blurb, rc.right - tx - 12, 14):
                blit_text(surf, ln, (tx, y), 14, Theme.TEXT if sel else Theme.TEXT_DIM)
                y += 19
            y += 6
            blit_text(surf, "ONLY HERE:", (tx, y), 12, Theme.AMBER_DIM if not sel else Theme.AMBER,
                      bold=True)
            y += 17
            for name, what in faction_specials(fid)[:4]:
                blit_text(surf, fit_text(f"- {name} ({what})", rc.right - tx - 10, 13),
                          (tx, y), 13, Theme.TEXT if sel else Theme.TEXT_DIM)
                y += 17
            if sel:
                blit_text(surf, "SELECTED", (rc.right - 12, rc.bottom - 10), 13, Theme.AMBER,
                          bold=True, anchor="bottomright")
        y = c.y + 248 + 3 * 46
        blit_text(surf, "Map seed", (c.x, y + 17), 17, Theme.TEXT, anchor="midleft")
        # summary of the chosen opponent
        opp = data.FACTIONS[data.other_faction(self.faction)]
        r = self.window_rect()
        blit_text(surf, f"Opponent: {opp.name} (AI, {self.difficulty})",
                  (r.centerx - 40, r.bottom - 43), 15, Theme.TEXT_DIM, anchor="center")


# ---------------------------------------------------------------------------
# pause
# ---------------------------------------------------------------------------

class PauseScene(OverlayMenu):
    """In-game menu: Resume, New Game, Save, Load, Settings, Exit to Main Menu,
    Exit to Desktop."""

    title = "Paused"
    window_size = (380, 540)

    def build(self) -> None:
        self.ui.clear()
        c = self.content_rect()
        items = [("RESUME", self.back, "primary"),
                 ("NEW GAME", self._new_game, "normal"),
                 ("SAVE GAME", lambda: self.app.push(SaveLoadScene(self.app, "save")), "normal"),
                 ("LOAD GAME", lambda: self.app.push(SaveLoadScene(self.app, "load")), "normal"),
                 ("SETTINGS", lambda: self.app.push(SettingsScene(self.app)), "normal"),
                 ("EXIT TO MAIN MENU", self._to_menu, "normal"),
                 ("EXIT TO DESKTOP", self._exit, "danger")]
        # shrink the buttons on small windows so all of them fit
        bh, gap = 46, 10
        room = c.h - 30
        if len(items) * (bh + gap) > room:
            bh = max(30, room // len(items) - 6)
            gap = 6
        y = c.y + 6
        for label, cb, style in items:
            self.ui.add(Button((c.x + 10, y, c.w - 20, bh), label, cb, style=style, size=17))
            y += bh + gap

    def _new_game(self) -> None:
        self.app.push(ConfirmScene(self.app, "Start a new game?",
                                   "Unsaved progress will be lost.",
                                   self.app.open_new_game_from_game))

    def _to_menu(self) -> None:
        self.app.push(ConfirmScene(self.app, "Exit to main menu?",
                                   "Unsaved progress will be lost.", self.app.go_main_menu))

    def _exit(self) -> None:
        self.app.push(ConfirmScene(self.app, "Exit the game?",
                                   "Unsaved progress will be lost.", self.app.quit))

    def draw_content(self, surf, c) -> None:
        game = self.app.game
        if game is not None:
            r = self.window_rect()
            blit_text(surf, f"Game time {saveload.format_game_time(game.world.time)}",
                      (r.centerx, r.bottom - 22), 14, Theme.TEXT_DIM, anchor="center")


# ---------------------------------------------------------------------------
# confirm dialog
# ---------------------------------------------------------------------------

class ConfirmScene(OverlayMenu):
    """Yes / No question."""

    window_size = (460, 230)

    def __init__(self, app, title: str, message: str, on_yes: Callable[[], None],
                 yes: str = "YES", no: str = "NO"):
        self.title = title
        self.message = message
        self.on_yes = on_yes
        self.yes_label, self.no_label = yes, no
        super().__init__(app)

    def build(self) -> None:
        self.ui.clear()
        r = self.window_rect()
        self.ui.add(Button((r.x + 24, r.bottom - 70, 180, 46), self.no_label, self.back, size=17))
        self.ui.add(Button((r.right - 204, r.bottom - 70, 180, 46), self.yes_label, self._yes,
                           hotkey=pygame.K_RETURN, style="danger", size=17))

    def _yes(self) -> None:
        self.app.pop()
        self.on_yes()

    def draw_content(self, surf, c) -> None:
        y = c.y + 4
        for ln in wrap_text(self.message, c.w, 16):
            blit_text(surf, ln, (c.centerx, y), 16, Theme.TEXT, anchor="midtop")
            y += 22


class MessageScene(ConfirmScene):
    """Single-button information box."""

    def __init__(self, app, title: str, message: str):
        super().__init__(app, title, message, lambda: None)

    def build(self) -> None:
        self.ui.clear()
        r = self.window_rect()
        self.ui.add(Button((r.centerx - 90, r.bottom - 70, 180, 46), "OK", self.back,
                           hotkey=pygame.K_RETURN, style="primary", size=17))


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

class SaveLoadScene(OverlayMenu):
    """Slot list with save / overwrite / load / delete (``mode`` "save" | "load")."""

    window_size = (820, 600)
    ROW_H = 34

    def __init__(self, app, mode: str = "load"):
        self.mode = mode
        self.title = "Save Game" if mode == "save" else "Load Game"
        self.selected: Optional[object] = None
        self.status = ""
        self.status_col = Theme.TEXT_DIM
        self.hover_row = -1
        self.name_text = ""
        self.refresh()
        super().__init__(app)
        if mode == "save":
            used = [s for s in self.saves if isinstance(s, int)]
            self.select(saveload.free_slot(used))

    def refresh(self) -> None:
        self.saves = saveload.saves_by_slot()
        rows: List[object] = []
        if self.mode == "load" and saveload.QUICKSAVE in self.saves:
            rows.append(saveload.QUICKSAVE)
        rows += list(range(1, saveload.NUM_SLOTS + 1))
        self.rows = rows

    def _default_name(self) -> str:
        game = self.app.game
        if game is None:
            return "Save"
        fac = data.FACTIONS[game.world.players[game.pid].faction].name
        return f"{fac} {saveload.format_game_time(game.world.time)}"

    def select(self, slot) -> None:
        self.selected = slot
        e = self.saves.get(slot)
        if self.mode == "save":
            self.name_text = e["name"] if e else self._default_name()
            if hasattr(self, "name_input"):
                self.name_input.value = self.name_text
        self._update_buttons()

    def list_rect(self) -> pygame.Rect:
        c = self.content_rect()
        return pygame.Rect(c.x, c.y + 26, c.w, self.ROW_H * len(self.rows) + 4)

    def build(self) -> None:
        self.ui.clear()
        r = self.window_rect()
        y = r.bottom - 66
        self.name_input = None
        if self.mode == "save":
            self.name_input = self.ui.add(TextInput((r.x + 90, y, 300, 44), self.name_text, 32,
                                                    on_change=self._set_name))
            self.action = self.ui.add(Button((r.right - 360, y, 160, 44), "SAVE", self.do_action,
                                             hotkey=pygame.K_RETURN, style="primary"))
        else:
            self.action = self.ui.add(Button((r.right - 360, y, 160, 44), "LOAD", self.do_action,
                                             hotkey=pygame.K_RETURN, style="primary"))
        self.delete_btn = self.ui.add(Button((r.right - 192, y, 84, 44), "DELETE", self.do_delete,
                                             hotkey=pygame.K_DELETE, style="danger", size=14))
        self.ui.add(Button((r.right - 100, y, 80, 44), "BACK", self.back, size=15))
        self._update_buttons()

    def _set_name(self, v) -> None:
        self.name_text = v

    def _update_buttons(self) -> None:
        if not hasattr(self, "action"):
            return
        e = self.saves.get(self.selected)
        if self.mode == "save":
            self.action.enabled = self.selected is not None and self.app.game is not None
            self.action.label = "OVERWRITE" if e else "SAVE"
        else:
            self.action.enabled = bool(e) and bool(e.get("compatible"))
        self.delete_btn.enabled = bool(e)

    def handle_event(self, ev) -> None:
        lr = self.list_rect()
        if ev.type == pygame.MOUSEMOTION:
            self.hover_row = (ev.pos[1] - lr.y - 2) // self.ROW_H if lr.collidepoint(ev.pos) else -1
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and lr.collidepoint(ev.pos):
            i = (ev.pos[1] - lr.y - 2) // self.ROW_H
            if 0 <= i < len(self.rows):
                slot = self.rows[i]
                if self.mode == "save" and slot == saveload.QUICKSAVE:
                    return
                double = slot == self.selected and self.mode == "load" and \
                    self.app.time - getattr(self, "_last_click", -9) < 0.4
                self.select(slot)
                self._last_click = self.app.time
                if self.app.sound:
                    self.app.sound.play("click", 0.6)
                if double:
                    self.do_action()
            return
        if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_UP, pygame.K_DOWN) and \
                not (self.name_input and self.name_input.focused):
            i = self.rows.index(self.selected) if self.selected in self.rows else -1
            i = max(0, min(len(self.rows) - 1, i + (1 if ev.key == pygame.K_DOWN else -1)))
            self.select(self.rows[i])
            return
        super().handle_event(ev)

    def do_action(self) -> None:
        if self.selected is None:
            return
        if self.mode == "save":
            if self.saves.get(self.selected) and not getattr(self, "_confirmed", False):
                slot = self.selected

                def yes():
                    self._confirmed = True
                    self.selected = slot
                    self.do_action()
                self.app.push(ConfirmScene(self.app, "Overwrite save?",
                                           f"Slot {slot} already holds a save game.", yes,
                                           yes="OVERWRITE"))
                return
            self._confirmed = False
            ok, msg = self.app.save_current_game(self.selected, self.name_text or self._default_name())
            self.status = msg
            self.status_col = Theme.GOOD if ok else Theme.BAD
            self.refresh()
            self._update_buttons()
        else:
            e = self.saves.get(self.selected)
            if not e:
                return
            self.app.load_saved_game(self.selected)

    def do_delete(self) -> None:
        slot = self.selected
        if slot is None or slot not in self.saves:
            return

        def yes():
            saveload.delete_save(slot)
            self.status = "Save deleted"
            self.status_col = Theme.TEXT_DIM
            self.refresh()
            self._update_buttons()
        self.app.push(ConfirmScene(self.app, "Delete save?", f"\"{self.saves[slot]['name']}\" "
                                   "will be removed permanently.", yes, yes="DELETE"))

    def draw_content(self, surf, c) -> None:
        cols = [("SLOT", 0), ("NAME", 70), ("FACTION", 330), ("DIFF.", 480), ("DATE", 560),
                ("TIME", c.w - 70)]
        for lab, x in cols:
            blit_text(surf, lab, (c.x + 10 + x, c.y + 4), 12, Theme.AMBER_DIM, bold=True)
        lr = self.list_rect()
        surf.blit(inset_panel(lr.w, lr.h), lr)
        for i, slot in enumerate(self.rows):
            row = pygame.Rect(lr.x + 2, lr.y + 2 + i * self.ROW_H, lr.w - 4, self.ROW_H)
            e = self.saves.get(slot)
            if slot == self.selected:
                pygame.draw.rect(surf, (88, 58, 24), row)
                pygame.draw.rect(surf, Theme.AMBER, row, 1)
            elif i == self.hover_row:
                pygame.draw.rect(surf, (44, 38, 32), row)
            elif i % 2:
                pygame.draw.rect(surf, (24, 22, 20), row)
            cy = row.centery
            label = "Quick" if slot == saveload.QUICKSAVE else str(slot)
            blit_text(surf, label, (c.x + 10, cy), 15, Theme.AMBER, bold=True, anchor="midleft")
            if not e:
                blit_text(surf, "- empty -", (c.x + 80, cy), 15, Theme.TEXT_DISABLED, anchor="midleft")
                continue
            col = Theme.TEXT if e.get("compatible") else Theme.BAD
            blit_text(surf, fit_text(e["name"], 250, 15), (c.x + 80, cy), 15, col, anchor="midleft")
            fac = data.FACTIONS.get(e.get("faction"))
            if fac:
                fcol = tuple(min(255, int(v * 0.6 + 255 * 0.4)) for v in fac.color)
                blit_text(surf, fac.name, (c.x + 340, cy), 14, fcol, anchor="midleft")
            blit_text(surf, str(e.get("difficulty", "")).title(), (c.x + 490, cy), 14,
                      Theme.TEXT_DIM, anchor="midleft")
            blit_text(surf, saveload.format_date(e.get("date", 0)), (c.x + 570, cy), 14,
                      Theme.TEXT_DIM, anchor="midleft")
            blit_text(surf, saveload.format_game_time(e.get("game_time", 0)), (c.right - 10, cy),
                      14, Theme.TEXT, anchor="midright")
        r = self.window_rect()
        if self.mode == "save":
            blit_text(surf, "Name", (r.x + 24, r.bottom - 44), 16, Theme.TEXT, anchor="midleft")
        if self.status:
            blit_text(surf, self.status, (lr.centerx, lr.bottom + 14), 15, self.status_col,
                      anchor="center")
        elif self.mode == "load" and self.selected in self.saves and \
                not self.saves[self.selected].get("compatible"):
            blit_text(surf, "This save is from an incompatible version and cannot be loaded.",
                      (lr.centerx, lr.bottom + 14), 15, Theme.BAD, anchor="center")


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

class SettingsScene(OverlayMenu):
    """Resolution, fullscreen, scroll speed, edge scroll, effects and music
    volume, FPS."""

    title = "Settings"
    window_size = (640, 480)

    def build(self) -> None:
        self.ui.clear()
        s = self.app.settings
        c = self.content_rect()
        rows = 42
        y = c.y + 6
        res = [tuple(r) for r in RESOLUTIONS]
        cur = tuple(s.resolution)
        if cur not in res:
            res.append(cur)
        opts = [(r, f"{r[0]} x {r[1]}") for r in res]
        self.ui.add(Dropdown((c.x, y, c.w, 36), "Resolution", opts, cur, self._set_res))
        y += rows + 4
        self.ui.add(Toggle((c.x, y, c.w, 36), "Fullscreen", s.fullscreen, self._set_full))
        y += rows
        self.ui.add(Slider((c.x, y, c.w, 36), "Scroll speed", s.scroll_speed, 300, 2400, 50,
                           lambda v: f"{int(v)}", self._set_speed))
        y += rows
        self.ui.add(Toggle((c.x, y, c.w, 36), "Edge scrolling", s.edge_scroll, self._set_edge))
        y += rows
        self.ui.add(Slider((c.x, y, c.w, 36), "Effects volume", s.sfx_volume, 0.0, 1.0, 0.05,
                           lambda v: f"{int(round(v * 100))}%", self._set_vol))
        y += rows
        self.ui.add(Slider((c.x, y, c.w, 36), "Music volume", s.music_volume, 0.0, 1.0, 0.05,
                           lambda v: f"{int(round(v * 100))}%" if v > 0 else "Off",
                           self._set_music, tooltip="Background music (0 = off)"))
        y += rows
        self.ui.add(Toggle((c.x, y, c.w, 36), "Show FPS", s.show_fps, self._set_fps))
        r = self.window_rect()
        self.ui.add(Button((r.centerx - 100, r.bottom - 66, 200, 46), "BACK", self.back,
                           style="primary"))
        # keep the dropdown on top when open
        self.ui.widgets.sort(key=lambda w: isinstance(w, Dropdown))

    def _changed(self) -> None:
        self.app.settings.save()

    def _set_res(self, v) -> None:
        self.app.settings.resolution = [int(v[0]), int(v[1])]
        self._changed()
        self.app.apply_display_settings()

    def _set_full(self, v) -> None:
        self.app.settings.fullscreen = bool(v)
        self._changed()
        self.app.apply_display_settings()

    def _set_speed(self, v) -> None:
        self.app.settings.scroll_speed = int(v)
        self._changed()

    def _set_edge(self, v) -> None:
        self.app.settings.edge_scroll = bool(v)
        self._changed()

    def _set_vol(self, v) -> None:
        self.app.settings.sfx_volume = round(float(v), 2)
        if self.app.sound:
            self.app.sound.set_volume(v)
        self._changed()

    def _set_music(self, v) -> None:
        self.app.settings.music_volume = round(float(v), 2)
        if getattr(self.app, "music", None) is not None:
            self.app.music.set_volume(v)
        self._changed()

    def _set_fps(self, v) -> None:
        self.app.settings.show_fps = bool(v)
        self._changed()

    def draw_content(self, surf, c) -> None:
        r = self.window_rect()
        blit_text(surf, "Changes are applied immediately and saved.", (r.centerx, r.bottom - 82),
                  13, Theme.TEXT_DIM, anchor="center")


# ---------------------------------------------------------------------------
# game over
# ---------------------------------------------------------------------------

STAT_ROWS = (("units_built", "Units built"), ("units_lost", "Units lost"),
             ("units_killed", "Enemy units destroyed"), ("buildings_built", "Buildings built"),
             ("buildings_lost", "Buildings lost"), ("buildings_killed", "Enemy buildings destroyed"),
             ("oil_harvested", "Oil harvested"))


class GameOverScene(OverlayMenu):
    """Victory / defeat screen with statistics for every player (one column
    each, the human first; section 25)."""

    window_size = (680, 560)
    #: width of the label column and of one player column (px)
    LABEL_W = 250
    COL_W = 120

    def __init__(self, app, victory: bool):
        self.victory = victory
        game = getattr(app, "game", None)
        w = getattr(game, "world", None)
        # both sides wiped out at the same moment: a draw, not a defeat
        self.is_draw = bool(not victory and w is not None and getattr(w, "game_over", False)
                         and w.winner is None)
        self.title = "Victory" if victory else ("Draw" if self.is_draw else "Defeat")
        n = len(getattr(w, "players", ()) or ()) if w is not None else 2
        # wide enough for every column (window_rect clamps it to the screen)
        self.window_size = (max(680, self.LABEL_W + 60 + self.COL_W * max(2, n)), 560)
        self.t = 0.0
        super().__init__(app)

    def build(self) -> None:
        self.ui.clear()
        r = self.window_rect()
        items = [("MAIN MENU", self.app.go_main_menu, "primary"),
                 ("NEW GAME", self.app.open_new_game_from_game, "normal"),
                 ("LOAD GAME", lambda: self.app.push(SaveLoadScene(self.app, "load")), "normal"),
                 ("EXIT", self.app.quit, "danger")]
        gap = 10
        bw = (min(r.w, 680) - 48 - gap * (len(items) - 1)) // len(items)
        x0 = r.centerx - (bw * len(items) + gap * (len(items) - 1)) // 2
        for i, (label, cb, style) in enumerate(items):
            self.ui.add(Button((x0 + i * (bw + gap), r.bottom - 70, bw, 46), label, cb,
                               style=style, size=16))

    def back(self) -> None:
        pass            # Esc does not dismiss the result screen

    def handle_event(self, ev) -> None:
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_F9:
            # quick-load straight from the result screen
            if saveload.QUICKSAVE in saveload.saves_by_slot():
                self.app.load_saved_game(saveload.QUICKSAVE)
            elif self.app.sound:
                self.app.sound.play("error")
            return
        super().handle_event(ev)

    def update(self, dt: float) -> None:
        super().update(dt)
        self.t += dt

    @staticmethod
    def column_order(world, pid: int) -> list:
        """Players in column order: the human first, then the others by id."""
        players = list(world.players)
        return [p for p in players if p.id == pid] + [p for p in players if p.id != pid]

    @staticmethod
    def player_status(world, p) -> Tuple[str, tuple]:
        """("WINNER" | "DEFEATED" | "FIGHTING ON", colour) of player ``p``."""
        if getattr(world, "winner", None) == p.id and not p.defeated:
            return "WINNER", Theme.GOOD
        if p.defeated:
            return "DEFEATED", Theme.BAD
        if getattr(world, "game_over", False):
            return "", Theme.TEXT_DIM
        return "FIGHTING ON", Theme.TEXT_DIM

    def draw_content(self, surf, c) -> None:
        game = self.app.game
        col = Theme.GOOD if self.victory else Theme.BAD
        big = "THE WASTELAND IS YOURS" if self.victory else "YOUR BASE HAS FALLEN"
        if self.is_draw:
            col, big = Theme.WARN, "NO SIDE SURVIVED"
        k = min(1.0, self.t * 2.0)
        blit_text(surf, big, (c.centerx, c.y + 8), int(20 + 8 * k), col, bold=True, anchor="midtop",
                  title=True)
        if game is None:
            return
        w = game.world
        cols = self.column_order(w, game.pid)
        n = max(1, len(cols))
        cw = max(60, min(self.COL_W, (c.w - self.LABEL_W - 10) // n))
        xs = [c.right - 10 - cw * (n - i) + cw // 2 for i in range(n)]
        y = c.y + 56
        # my column is underlaid, so it reads at a glance among six
        mine = pygame.Rect(xs[0] - cw // 2 + 2, y - 4, cw - 4, 52 + 30 * len(STAT_ROWS))
        pygame.draw.rect(surf, (40, 36, 30), mine, border_radius=4)
        for x, p in zip(xs, cols):
            label = getattr(p, "label", data.FACTIONS[p.faction].name)
            blit_text(surf, fit_text(label, cw - 8, 14, True), (x, y), 14, p.color, bold=True,
                      anchor="midtop")
            blit_text(surf, fit_text(data.FACTIONS[p.faction].name, cw - 8, 11), (x, y + 18), 11,
                      Theme.TEXT_DIM, anchor="midtop", shadow=False)
            st, scol = self.player_status(w, p)
            if st:
                blit_text(surf, st, (x, y + 32), 11, scol, bold=True, anchor="midtop",
                          shadow=False)
        y += 54
        for i, (key, label) in enumerate(STAT_ROWS):
            row = pygame.Rect(c.x + 8, y - 4, c.w - 16, 30)
            if i % 2 == 0:
                pygame.draw.rect(surf, (26, 24, 21), row)
            blit_text(surf, fit_text(label, self.LABEL_W - 20, 16), (c.x + 20, row.centery), 16,
                      Theme.TEXT, anchor="midleft")
            for j, (x, p) in enumerate(zip(xs, cols)):
                blit_text(surf, str(int(p.stats.get(key, 0))), (x, row.centery), 16,
                          Theme.AMBER if j == 0 else Theme.TEXT_DIM, bold=True, anchor="center")
            y += 30
        blit_text(surf, f"Game time {saveload.format_game_time(w.time)}", (c.centerx, y + 12), 15,
                  Theme.TEXT_DIM, anchor="midtop")


# ---------------------------------------------------------------------------
# loading screen helpers
# ---------------------------------------------------------------------------

TIPS = (
    "Plant oil rigs on oil fields - harvesters carry the oil to your refinery.",
    "Every refinery comes with a free harvester; more are built in the factory.",
    "Low power halves production and repair speed and silences powered towers.",
    "The main building, barracks and light towers need no energy.",
    "The main building's machine cannon defends against ground and air attacks.",
    "Barracks unlock the factory, the heliport and the com station.",
    "Skyguard / Flak jeeps shred helicopters and still hurt ground units.",
    "Medics heal nearby infantry automatically.",
    "Ctrl+1..9 stores a control group, 1..9 recalls it.",
    "Double-click a unit to select all units of that type on screen.",
    "Right-click a production button to cancel and get a refund.",
    "Hold the middle mouse button to drag the map.",
    "The minimap needs radar: build a com station and keep it powered.",
    "Rocket trucks: press F, then click an area to fire a salvo of 8 rockets.",
    "Heavy helicopters switch between transport and bomber mode only on a heliport (G).",
    "Right-click your repair station with damaged vehicles or helicopters selected.",
    "Flak towers stop helicopters, cannon towers stop tanks - neither hits the other.",
    "Press A, then click anything - even the ground or your own units - to force-attack it.",
    "Helicopters land on a heliport with L to rearm - one at a time per pad.",
    "A bulldozer repairs damaged buildings for oil: right-click them.",
    "Switch off buildings you do not need (O) to save energy.",
    "Sell a building for 80% of its price - click SELL twice.",
    "Park a vehicle on the repair pad to sell it for 80% of its price.",
    "Com station RECON (R) reveals any spot of the map for 10 seconds.",
    "Concrete walls: pick the wall, then press and drag a line on the map.",
    "The science center sells upgrades: bigger cannons, deeper drills and more.",
    "Coalition snipers stay hidden while they stand still - and mark targets with M.",
    "Fortified Artillery between a sniper mark's rings bombards it with FIRE AT MARK (T).",
    "Raider flamethrowers burn infantry and buildings - and set oil rigs on fire.",
    "Barrel Slingers lob burning oil far away, but cannot hit anything close by.",
    "Fire hurts everyone on the ground, your own troops too - units steer around it.",
    "The Raiders' Napalm upgrade makes every fire burn longer and hotter.",
    "Coalition cruise missiles hit any spot you can see - scout the target first.",
    "Engineers repair vehicles in the field and sabotage enemy buildings.",
    "Heavy vehicles crush enemy infantry - keep your troopers out of their way.",
)


def draw_loading(surf: pygame.Surface, backdrop: Backdrop, stage: str, progress: float,
                 tip: str) -> None:
    """Loading screen: dimmed backdrop, title, progress bar, stage and tip."""
    backdrop.draw(surf)
    w, h = surf.get_size()
    surf.blit(dim_overlay((w, h), 110), (0, 0))
    timg = title_image(max(40, int(h * 0.09)))
    surf.blit(timg, timg.get_rect(midtop=(w // 2, int(h * 0.14))))
    bar = pygame.Rect(0, 0, min(640, w - 80), 26)
    bar.center = (w // 2, int(h * 0.64))
    frame = bar.inflate(14, 14)
    surf.blit(metal_panel(frame.w, frame.h, seed=4, rivets=False), frame)
    surf.blit(inset_panel(bar.w, bar.h), bar)
    fill = pygame.Rect(bar.x + 2, bar.y + 2, int((bar.w - 4) * max(0.0, min(1.0, progress))), bar.h - 4)
    if fill.w > 0:
        surf.blit(metal_panel(fill.w, fill.h, (150, 96, 30), rivets=False, seed=9, rust=0.3,
                              border=1), fill)
    blit_text(surf, f"{stage}  {int(progress * 100)}%", (w // 2, bar.y - 22), 18, Theme.AMBER,
              bold=True, anchor="center")
    tip_img = text("TIP: " + tip, 15, Theme.TEXT, shadow=True)
    band = pygame.Rect(0, 0, tip_img.get_width() + 40, tip_img.get_height() + 12)
    band.center = (w // 2, bar.bottom + 34)
    surf.blit(dim_overlay(band.size, 170), band)
    surf.blit(tip_img, tip_img.get_rect(center=band.center))
