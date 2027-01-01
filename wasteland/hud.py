"""The right-hand navigation panel (sidebar) and the map-view message ticker.

Top to bottom (see ARCHITECTURE.md section 8):

1. **minimap** - terrain thumbnail, fog of war, unit / building dots in team
   colours, white camera rectangle, attack pings. Left click / drag moves the
   camera, right click commands the selection.
2. **oil counter** - oil-drum icon and an animated count.
3. **energy bar** - produced vs consumed, colour coded, flashing when low.
4. **context panel** - selection info (name, owner, hp, state) and build /
   production / research buttons with icons, cost, hotkey, queue count,
   progress wipe, greyed-out state with the reason in the tooltip, and a
   row (or two) of **command buttons** at the bottom: unit abilities (attack,
   salvo, fortify, mark, heli mode, unload, rearm, land, scanner, repair,
   sabotage, sell on a repair pad) and building commands (attack, recon,
   buy / launch a cruise missile, disable, sell with a confirming second
   click).
5. game clock and the **Menu** button.

The panel is drawn as a riveted, rusty metal plate with amber accents. Static
parts are cached; per frame only the dynamic read-outs are drawn.
"""
from __future__ import annotations

import math
import random
import re
from typing import Dict, List, Optional, Tuple

import pygame

from . import data, upgrade_icons
from .input import MINIMAP_TARGET_MODES
from .settings import MINIMAP_SIZE, SIDEBAR_W, TILE
from .ui_widgets import (Button, Theme, blit_text, draw_rivet, draw_tooltip, fit_text,
                         inset_panel, metal_panel, text, wrap_text)

#: hotkeys of the context buttons, by grid position (row-major)
#: (the 15th, U, is only reached by the Coalition's construction menu since the
#: Command Center became buildable - bulldozers never have UNLOAD)
BUTTON_KEYS = (pygame.K_z, pygame.K_x, pygame.K_c, pygame.K_v, pygame.K_b, pygame.K_n, pygame.K_m,
               pygame.K_q, pygame.K_e, pygame.K_r, pygame.K_t, pygame.K_y, pygame.K_i, pygame.K_o,
               pygame.K_u, pygame.K_l)
BUTTON_KEY_NAMES = ("Z", "X", "C", "V", "B", "N", "M", "Q", "E", "R", "T", "Y", "I", "O", "U",
                    "L")

#: command buttons (unit abilities and building commands) shown in a row
#: below the selection info, in display order, with their hotkeys (see
#: ARCHITECTURE.md sections 9 - 11).  Command keys win over the grid keys
#: above; they never share a panel with grid buttons using the same key
#: (units have no grid hotkeys, buildings only use Z..N; the missile
#: launcher, which uses B / N, has no grid buttons).  F is salvo when rocket
#: trucks are selected, otherwise fortify; R is rearm for helicopters and
#: recon for a com station.  Section 14: W is STOP FIRING (artillery / heavy
#: tank), D the sniper's DESIGNATE (W / D no longer scroll the camera while
#: such a unit is selected) and E the launcher's TARGET DESIGNATED.
ABILITY_ORDER = ("attack", "patrol", "stance", "salvo", "fortify", "smoke", "stop_fire", "fire_mark", "shell", "mark", "clear_mark",
                 "designate", "fire_on_sight", "gun_run", "barrels", "mode", "td", "unload", "paradrop", "rearm", "home", "land", "scanner", "repair", "sabotage",
                 "dig", "knife", "remote", "detonate", "tanker", "shipmode", "module", "mine", "dive", "deliver_uranium", "sell_unit", "buy_missile", "launch", "launch_designated", "recon", "detect", "power",
                 "evacuate", "sell", "auto_attack")
ABILITY_KEYS = {"attack": pygame.K_a, "patrol": pygame.K_o, "salvo": pygame.K_f, "fortify": pygame.K_f,
                "mark": pygame.K_m, "mode": pygame.K_g, "td": pygame.K_PERIOD, "unload": pygame.K_u,
                "rearm": pygame.K_r, "home": pygame.K_HOME, "land": pygame.K_l, "scanner": pygame.K_c,
                "repair": pygame.K_k, "sabotage": pygame.K_j, "sell_unit": pygame.K_DELETE,
                "buy_missile": pygame.K_b, "launch": pygame.K_n,
                "recon": pygame.K_r, "power": pygame.K_o, "sell": pygame.K_DELETE,
                "fire_mark": pygame.K_t, "clear_mark": pygame.K_x,
                "stop_fire": pygame.K_w, "designate": pygame.K_d,
                "shell": pygame.K_SLASH,
                "auto_attack": pygame.K_p, "fire_on_sight": pygame.K_v, "stance": pygame.K_COMMA, "dig": pygame.K_i, "knife": pygame.K_y,
                "detonate": pygame.K_h, "remote": pygame.K_z, "evacuate": pygame.K_q, "tanker": pygame.K_g, "shipmode": pygame.K_g,
                "module": pygame.K_g,
                "smoke": pygame.K_n,          # (shared with the missile launcher's)
                "mine": pygame.K_SEMICOLON, "dive": pygame.K_QUOTE,
                "deliver_uranium": pygame.K_h,
                "detect": pygame.K_c, "launch_designated": pygame.K_e,
                # section 89 (shared: V with the sniper's, P with the gunship's toggle)
                "gun_run": pygame.K_v, "barrels": pygame.K_b, "paradrop": pygame.K_p}
ABILITY_KEY_NAMES = {"attack": "A", "patrol": "O", "salvo": "F", "fortify": "F", "mark": "M", "mode": "G", "td": ".",
                     "unload": "U", "rearm": "R", "home": "Home", "land": "L", "scanner": "C", "repair": "K",
                     "sabotage": "J", "sell_unit": "Del", "buy_missile": "B", "launch": "N",
                     "recon": "R", "power": "O", "sell": "Del", "fire_mark": "T",
                     "clear_mark": "X", "shell": "/", "stop_fire": "W", "designate": "D", "auto_attack": "P", "fire_on_sight": "V", "stance": ",",
                     "dig": "I", "knife": "Y", "detonate": "H", "remote": "Z",
                     "evacuate": "Q", "detect": "C", "tanker": "G", "shipmode": "G", "module": "G", "smoke": "N", "mine": ";", "dive": "'", "deliver_uranium": "H",
                     "launch_designated": "E", "gun_run": "V", "barrels": "B", "paradrop": "P"}
#: command buttons that start a target mode of the InputController
TARGET_ABILITIES = ("attack", "patrol", "salvo", "mark", "scanner", "repair", "sabotage",
                    "recon", "launch", "designate", "remote", "land",
                    "gun_run", "barrels", "paradrop")
#: building commands that act on the single selected own building
BUILDING_ABILITIES = ("buy_missile", "launch", "launch_designated", "recon", "detect", "power",
                      "sell", "evacuate")
#: height of one command button row, and the most buttons per row
ABILITY_H = 46
ABILITY_SLIM_H = 34          # command buttons when two rows share a small panel
ABILITY_PER_ROW = 4
#: commands with long labels and state lines (missile launcher, FIRE AT MARK): two per row
WIDE_ABILITIES = ("buy_missile", "launch", "launch_designated", "fire_mark")
#: context header height: full (picture, name, owner, hp, status) and compact
#: (small picture, name, hp - used by the construction menu when space is short)
HEADER_H = 78
HEADER_COMPACT_H = 40
#: the construction menu shrinks the header below this button height
BUILD_MIN_BUTTON_H = 52
#: height of the strip under the production / research buttons (queue, research)
PRODUCE_STRIP_H = 44

#: seconds (at least) the "MISSILE LAUNCH DETECTED" banner flashes
MISSILE_ALERT_TIME = 4.0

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


_GUNSHIP_STATE_TEXT = {
    "parked": "Parked on the apron", "taxi_out": "Taxiing to the runway",
    "roll": "Take-off roll", "air": "On patrol", "return": "Returning to the airfield",
    "hold": "Waiting for the runway", "final": "On final approach",
    "rollin": "Landing roll", "taxi_in": "Taxiing to the apron", "refuel": "Refuelling",
    "field_in": "Lining up to land in the open", "field_final": "Landing in the open",
    "field_roll": "Landing roll", "field": "Landed in the open", "field_out": "Taking off",
}


def _gunship_lines(gs: dict) -> list:
    """Sidebar lines of a gunship (section 71): state, fuel, flares, what it waits for."""
    out = [(_GUNSHIP_STATE_TEXT.get(gs.get("state", ""), ""), Theme.AMBER)]
    f, fm = gs.get("fuel", 0.0), max(1.0, gs.get("fuel_max", 1.0))
    out.append((f"Fuel {int(math.ceil(f))} s", Theme.TEXT if f > 0.25 * fm else
                (Theme.WARN if f > 0.1 * fm else Theme.BAD)))
    out.append(("bar", f / fm))
    n, nm = gs.get("flares", 0), gs.get("flares_max", 0)
    run = gs.get("bomber")
    txt = f"Flares {n}/{nm}"
    if n < nm:
        txt += f" - next in {int(math.ceil(gs.get('flare_left', 0.0)))} s"
    flares = [(txt, Theme.TEXT if n else Theme.WARN)] if nm else []     # (an upgrade: section 100)
    if run:                                     # Fire Bomber (section 89)
        n = run.get("barrels", 0)
        out.append((f"Fire barrels {n}/{run.get('barrels_max', 0)}",
                    Theme.TEXT if n else Theme.WARN))
        if run.get("run"):
            out.append((("Gun run" if run["run"] == "guns" else "Barrel run")
                        + (" - attacking" if run.get("phase") == "attack" else " - lining up"),
                        Theme.GOOD))
        return out + flares + _gunship_wait(gs)
    out += flares
    if gs.get("state") in ("air", "return", "hold"):
        if gs.get("auto"):
            out.append(("Auto attack: shoots all the way", Theme.GOOD))
        elif gs.get("engaged"):
            out.append(("In the battle zone - guns hot", Theme.GOOD))
        else:
            out.append(("Guns cold until the battle zone", Theme.TEXT_DIM))
    return out + _gunship_wait(gs)


def _gunship_wait(gs: dict) -> list:
    """What the plane waits for, or the refuelling bar."""
    out = []
    wt = gs.get("wait")
    if wt == "oil":
        out.append((f"Waiting for {gs.get('cost', 800)} oil to refuel", Theme.BAD))
    elif wt == "runway":
        out.append(("Waiting for the runway", Theme.WARN))
    elif wt == "strip":
        out.append(("No free strip to take off", Theme.WARN))
    elif wt == "storm":
        out.append(("Sandstorm - stays on the ground", Theme.WARN))
    elif wt == "repair":
        out.append(("Repairing on the airfield", Theme.AMBER))
    elif gs.get("refuel"):
        out.append(("bar", gs["refuel"]))
    elif gs.get("state") == "field":
        out.append(("Harvester refuels it, no ammo", Theme.TEXT_DIM))
    return out


def _mmss(t: float) -> str:
    """``m:ss`` (rounded up): the sandstorm countdowns."""
    t = max(0, int(math.ceil(t - 1e-6)))
    return f"{t // 60}:{t % 60:02d}"


#: train tooltip line of a transport helicopter on an Islands map (section 47)
ISLANDS_TRANSPORT_LINE = ("Islands map: the only way to move ground units to another island "
                          "- comes out in transport mode")

#: sandstorm colours (section 27)
STORM_COL = (232, 182, 104)
STORM_BG = (34, 24, 10, 185)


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

    def rects(self, x: int, y: int) -> List[pygame.Rect]:
        """Screen rect of every message plate stacked downwards from (x, y)
        (before the short slide-in of a new message)."""
        out = []
        for msg, kind, _age, count in self.items:
            r = self._plate(msg, kind, count).get_rect(topleft=(x, y))
            out.append(r)
            y = r.bottom + 3
        return out

    def draw(self, surf: pygame.Surface, x: int, y: int) -> None:
        """Draw the messages stacked downwards from (x, y)."""
        for (msg, kind, age, count), r in zip(self.items, self.rects(x, y)):
            bg = self._plate(msg, kind, count)
            alpha = 255 if age < MSG_LIFETIME - 1.0 else int(255 * (MSG_LIFETIME - age))
            slide = int(max(0.0, 0.15 - age) / 0.15 * 30)
            bg.set_alpha(max(0, min(255, alpha)))
            surf.blit(bg, (r.x - slide, r.y))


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
        self.state = ""             # research: "available" | "active" | "done" | "busy" | "locked"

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


def description_rows(desc: str, width: int, space: int, size: int = 13) -> List[str]:
    """The wrapped lines of the longest leading run of whole sentences of
    ``desc`` that fits into ``space`` px of height (17 px per line), so a
    role description is never cut off in the middle of a sentence."""
    sentences = re.split(r"(?<=[.!?])\s+", desc.strip()) if desc else []
    for k in range(len(sentences), 0, -1):
        rows = wrap_text(" ".join(sentences[:k]), width, size)
        if 17 * len(rows) - 1 <= space:
            return rows
    return []


def _lock_word(b) -> str:
    """Badge of a disabled build / research button: "BUSY" when a research
    option only waits for the running one, otherwise "LOCKED"."""
    return "BUSY" if b.state == "busy" else "LOCKED"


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


def _short_name(name: str, width: int) -> str:
    """``name`` for a button strip ``width`` px wide: whole if it fits, else
    without leading words while two words stay ("Cruise Missile Launcher" ->
    "Missile Launcher"; "Barrel Slinger" stays whole and gets squeezed, so
    that "... Truck" names never collapse to the same word).  The tooltip
    keeps the whole name."""
    words = name.split()
    while len(words) > 2 and _label_fit(" ".join(words), width) is None:
        words.pop(0)
    return " ".join(words)


def _squeezed_label(name: str, width: int, col, size: int = 10, bold: bool = False,
                    squeeze: float = 0.85) -> pygame.Surface:
    """``name`` at ``size`` px, narrowed (down to ``squeeze``) or else cut to
    ``width`` px."""
    img = text(name, size, col, bold)
    if img.get_width() <= width:
        return img
    if img.get_width() * squeeze <= width:
        return pygame.transform.smoothscale(img, (width, img.get_height()))
    return text(fit_text(name, width, size, bold), size, col, bold)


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


def weapon_text(d, weapon_ids=None) -> str:
    """Weapon summary of a unit definition (abilities included).  ``weapon_ids``:
    the weapons a unit carries right now when they differ from the definition's
    (a Hawk with its tank rockets loaded, a fortified Rocket Tank)."""
    ids = tuple(d.weapons) if weapon_ids is None else tuple(weapon_ids)
    fd = getattr(d, "fortify", None)
    if not ids and not d.weapons and fd is not None and fd.fortified_weapons:
        # a Mortar Team on the move: the weapon it sets up when fortified (section 76)
        return ", ".join(
            f"{data.WEAPONS[w].name} (fortified only{_target_kinds((w,)).replace(' (', ', ').rstrip(')')}"
            f"{_min_range_text(w).replace(' (', ', ').rstrip(')')})" for w in fd.fortified_weapons)
    parts = [data.WEAPONS[w].name + (" (designated targets)" if data.WEAPONS[w].designated_only
                                     else _target_kinds((w,)) + _min_range_text(w))
             for w in ids]
    if ids != tuple(d.weapons):
        return ", ".join(parts) or "Unarmed"
    if getattr(d, "bomb_load", None) is not None:
        bl = d.bomb_load
        parts.append(f"{bl.count} x {data.WEAPONS[bl.weapon].name}")
    if getattr(d, "salvo", None) is not None:
        parts.append(f"Salvo {d.salvo.count} x {data.WEAPONS[d.salvo.weapon].name}")
    return ", ".join(parts) or "Unarmed"


def _min_range_text(weapon_id: str) -> str:
    """" (min 3 tiles)" for a lobbed weapon with a minimum range, else ""."""
    m = getattr(data.WEAPONS[weapon_id], "min_range", 0.0)
    return f" (min {m:g} tiles)" if m > 0 else ""


def _fire_traits(weapon_ids) -> List[str]:
    """Selection-info notes about fire weapons (burning ground, igniting rigs)."""
    ws = [data.WEAPONS[w] for w in weapon_ids]
    out = []
    if any(getattr(w, "fire", None) is not None for w in ws):
        out.append("Leaves burning ground - it hurts everyone, own units too")
    if any(getattr(w, "ignites", False) for w in ws):
        out.append("Sets enemy oil rigs on fire: attack a rig to ignite it")
    return out


def _target_kinds(weapon_ids) -> str:
    """" (air only)" / " (ground only)" for single-domain weapons, else ""."""
    ws = [data.WEAPONS[w] for w in weapon_ids if not data.WEAPONS[w].designated_only]
    if ws and not any(w.targets_ground for w in ws):
        return " (air only)"
    if ws and not any(w.targets_air for w in ws):
        return " (ground only)"
    return ""


def _draw_glyph(surf: pygame.Surface, kind: str, center, col) -> None:
    """Small vector picture of an ability (about 24 x 22 px around ``center``)."""
    cx, cy = int(center[0]), int(center[1])
    dark = (12, 10, 8)
    if kind == "uranium_badge":
        # a small radiation trefoil (yellow disc, three dark blades)
        pygame.draw.circle(surf, dark, (cx, cy), 7)
        pygame.draw.circle(surf, (236, 206, 46), (cx, cy), 6)
        for k in range(3):
            a0 = math.radians(-90 + k * 120 - 30)
            pts = [(cx + math.cos(a0 + j * math.radians(60) / 4) * 5.2,
                    cy + math.sin(a0 + j * math.radians(60) / 4) * 5.2) for j in range(5)]
            pygame.draw.polygon(surf, dark, [(cx, cy)] + pts)
        pygame.draw.circle(surf, (236, 206, 46), (cx, cy), 2)
        pygame.draw.circle(surf, dark, (cx, cy), 1)
        return
    if kind == "uranium":
        # section 46: the radiation trefoil and a lightning bolt (energy)
        tx, ty = cx - 3, cy
        pygame.draw.circle(surf, dark, (tx, ty), 9)
        pygame.draw.circle(surf, (236, 206, 46), (tx, ty), 8)
        for k in range(3):
            a0 = math.radians(-90 + k * 120 - 30)
            a1 = math.radians(-90 + k * 120 + 30)
            pts = [(tx + math.cos(a0) * 2.4, ty + math.sin(a0) * 2.4)]
            pts += [(tx + math.cos(a0 + (a1 - a0) * j / 3) * 6.8,
                     ty + math.sin(a0 + (a1 - a0) * j / 3) * 6.8) for j in range(4)]
            pts.append((tx + math.cos(a1) * 2.4, ty + math.sin(a1) * 2.4))
            pygame.draw.polygon(surf, dark, pts)
        bolt = [(cx + 9, cy - 9), (cx + 4, cy + 1), (cx + 7, cy + 1), (cx + 5, cy + 9),
                (cx + 11, cy - 2), (cx + 8, cy - 2)]
        pygame.draw.polygon(surf, dark, bolt)
        pygame.draw.polygon(surf, col, bolt, 0)
        pygame.draw.polygon(surf, dark, bolt, 1)
        return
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
    if kind == "gun_run":                        # two lines of strikes and an arrow
        for k in range(4):
            for q in (-5, 5):
                p = (cx - 12 + k * 6, cy + q)
                pygame.draw.circle(surf, dark, p, 3)
                pygame.draw.circle(surf, col, p, 2)
        pts = [(cx + 13, cy), (cx + 6, cy - 6), (cx + 6, cy + 6)]
        pygame.draw.polygon(surf, dark, [(x + 1, y + 1) for x, y in pts])
        pygame.draw.polygon(surf, (255, 90, 60), pts)
        return
    if kind == "barrels":                        # a burning barrel
        body = pygame.Rect(cx - 5, cy - 3, 11, 14)
        flame = [(cx - 5, cy - 3), (cx - 4, cy - 9), (cx - 1, cy - 6), (cx + 1, cy - 13),
                 (cx + 3, cy - 7), (cx + 6, cy - 9), (cx + 6, cy - 3)]
        pygame.draw.polygon(surf, (255, 120, 40), flame)
        pygame.draw.rect(surf, dark, body.inflate(2, 2), border_radius=2)
        pygame.draw.rect(surf, col, body, border_radius=2)
        for y in (body.y + 4, body.y + 9):
            pygame.draw.line(surf, dark, (body.x, y), (body.right - 1, y), 1)
        return
    if kind == "paradrop":                       # a soldier under a parachute
        pts = [(cx + math.cos(a) * 11, cy - 3 - math.sin(a) * 9)
               for a in [math.pi * i / 10 for i in range(11)]]
        pygame.draw.polygon(surf, dark, [(x, y - 1) for x, y in pts])
        pygame.draw.polygon(surf, col, pts)
        for x in (cx - 10, cx, cx + 10):
            pygame.draw.line(surf, (210, 210, 200), (x, cy - 3), (cx, cy + 6), 1)
        pygame.draw.circle(surf, (230, 200, 150), (cx, cy + 5), 2)
        pygame.draw.line(surf, col, (cx, cy + 7), (cx, cy + 11), 3)
        return
    if kind == "transport":
        pygame.draw.line(surf, dark, (cx, cy - 11), (cx, cy + 1), 4)
        pygame.draw.line(surf, (200, 200, 205), (cx, cy - 11), (cx, cy + 1), 2)
        hook = pygame.Rect(cx - 7, cy - 2, 12, 12)
        pygame.draw.arc(surf, dark, hook.inflate(2, 2), math.pi, 2 * math.pi, 5)
        pygame.draw.arc(surf, col, hook, math.pi, 2 * math.pi, 3)
        pygame.draw.line(surf, col, (hook.x + 1, hook.centery), (hook.x + 1, hook.centery - 3), 3)
        return
    if kind == "smoke":
        for dx, dy, r in ((-6, 3, 5), (6, 3, 5), (0, -3, 7), (-1, 4, 5)):    # a cloud
            pygame.draw.circle(surf, dark, (cx + dx + 1, cy + dy + 1), r + 1)
        for dx, dy, r in ((-6, 3, 5), (6, 3, 5), (0, -3, 7), (-1, 4, 5)):
            pygame.draw.circle(surf, col, (cx + dx, cy + dy), r)
        return
    if kind == "mine":
        for k in range(8):                       # a spiked sea mine
            ang = k * math.pi / 4
            pygame.draw.line(surf, dark, (cx, cy), (cx + math.cos(ang) * 11, cy + math.sin(ang) * 11), 4)
            pygame.draw.line(surf, col, (cx, cy), (cx + math.cos(ang) * 10, cy + math.sin(ang) * 10), 2)
        pygame.draw.circle(surf, dark, (cx, cy), 7)
        pygame.draw.circle(surf, (96, 100, 108), (cx, cy), 6)
        pygame.draw.circle(surf, (255, 90, 60), (cx, cy - 1), 2)
        return
    if kind == "dive":
        pts = [(cx, cy + 8), (cx - 7, cy - 1), (cx - 3, cy - 1), (cx - 3, cy - 8),
               (cx + 3, cy - 8), (cx + 3, cy - 1), (cx + 7, cy - 1)]
        pygame.draw.polygon(surf, dark, [(x + 1, y + 1) for x, y in pts])
        pygame.draw.polygon(surf, col, pts)
        for wx in (-8, 0, 8):                    # waves above
            pygame.draw.arc(surf, (140, 190, 230), (cx + wx - 4, cy - 12, 8, 6), 0, math.pi, 2)
        return
    if kind == "unload":
        pts = [(cx, cy + 4), (cx - 7, cy - 3), (cx - 3, cy - 3), (cx - 3, cy - 10),
               (cx + 3, cy - 10), (cx + 3, cy - 3), (cx + 7, cy - 3)]
        pygame.draw.polygon(surf, dark, [(x + 1, y + 1) for x, y in pts])
        pygame.draw.polygon(surf, col, pts)
        pygame.draw.line(surf, dark, (cx - 10, cy + 8), (cx + 10, cy + 8), 4)
        pygame.draw.line(surf, (200, 190, 170), (cx - 10, cy + 8), (cx + 10, cy + 8), 2)
        return
    if kind == "attack":
        pygame.draw.circle(surf, dark, (cx, cy), 9, 4)
        pygame.draw.circle(surf, col, (cx, cy), 9, 2)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = (cx + dx * 4, cy + dy * 4), (cx + dx * 12, cy + dy * 12)
            pygame.draw.line(surf, dark, a, b, 4)
            pygame.draw.line(surf, col, a, b, 2)
        pygame.draw.circle(surf, (255, 90, 60), (cx, cy), 2)
        return
    if kind == "fortify":
        # a wedge of sandbags / a shield
        pts = [(cx - 9, cy - 8), (cx + 9, cy - 8), (cx + 9, cy), (cx, cy + 10), (cx - 9, cy)]
        pygame.draw.polygon(surf, dark, [(x + 1, y + 1) for x, y in pts])
        pygame.draw.polygon(surf, col, pts, 2)
        pygame.draw.line(surf, col, (cx, cy - 8), (cx, cy + 9), 2)
        pygame.draw.line(surf, col, (cx - 9, cy - 3), (cx + 9, cy - 3), 2)
        return
    if kind == "mark":
        dia = [(cx, cy - 9), (cx + 9, cy), (cx, cy + 9), (cx - 9, cy)]
        pygame.draw.polygon(surf, dark, dia, 4)
        pygame.draw.polygon(surf, col, dia, 2)
        pygame.draw.circle(surf, (255, 90, 40), (cx, cy), 3)
        return
    if kind == "shell":
        body = pygame.Rect(0, 0, 9, 16)
        body.center = (cx, cy + 1)
        pygame.draw.rect(surf, dark, body.inflate(3, 3), border_radius=3)
        pygame.draw.rect(surf, col, body, border_radius=3)
        tip = [(body.x, body.y + 1), (cx, body.y - 8), (body.right - 1, body.y + 1)]
        pygame.draw.polygon(surf, dark, [(x, y + (0 if y > body.y else -1)) for x, y in tip])
        pygame.draw.polygon(surf, (255, 150, 60), tip)
        pygame.draw.line(surf, dark, (body.x, body.bottom - 4), (body.right - 1, body.bottom - 4), 2)
        return
    if kind == "fire_mark":
        # shells falling scattered into a dashed mark ring
        box = pygame.Rect(cx - 11, cy - 3, 22, 13)
        pygame.draw.ellipse(surf, dark, box.inflate(2, 2), 3)
        pygame.draw.ellipse(surf, col, box, 1)
        for dx, dy in ((-6, -9), (1, -12), (7, -7)):
            pygame.draw.line(surf, dark, (cx + dx - 2, cy + dy - 4), (cx + dx, cy + dy + 2), 4)
            pygame.draw.line(surf, (255, 200, 90), (cx + dx - 2, cy + dy - 4),
                             (cx + dx, cy + dy + 2), 2)
        for dx, dy in ((-5, 3), (4, 5), (0, 1)):
            pygame.draw.circle(surf, (255, 120, 50), (cx + dx, cy + dy), 2)
        return
    if kind == "clear_mark":
        dia = [(cx, cy - 9), (cx + 9, cy), (cx, cy + 9), (cx - 9, cy)]
        pygame.draw.polygon(surf, dark, dia, 4)
        pygame.draw.polygon(surf, col, dia, 2)
        for a, b in (((cx - 8, cy - 8), (cx + 8, cy + 8)), ((cx - 8, cy + 8), (cx + 8, cy - 8))):
            pygame.draw.line(surf, dark, a, b, 5)
            pygame.draw.line(surf, (255, 90, 60), a, b, 2)
        return
    if kind == "stop_fire":
        # a shell crossed out in a "no" ring
        body = pygame.Rect(cx - 3, cy - 6, 7, 13)
        pygame.draw.rect(surf, dark, body.inflate(2, 2))
        pygame.draw.rect(surf, col, body)
        pygame.draw.polygon(surf, col, [(body.x, body.y), (body.centerx, body.y - 4),
                                        (body.right - 1, body.y)])
        pygame.draw.circle(surf, dark, (cx, cy), 11, 4)
        pygame.draw.circle(surf, (255, 90, 60), (cx, cy), 10, 2)
        pygame.draw.line(surf, dark, (cx - 7, cy + 7), (cx + 7, cy - 7), 5)
        pygame.draw.line(surf, (255, 90, 60), (cx - 7, cy + 7), (cx + 7, cy - 7), 2)
        return
    if kind in ("designate", "launch_designated"):
        # a laser beam ending in a red dot inside a crosshair
        if kind == "launch_designated":
            _draw_glyph(surf, "launch", (cx - 5, cy + 1), col)
            tx, ty = cx + 6, cy - 3
        else:
            tx, ty = cx + 3, cy - 2
            pygame.draw.line(surf, dark, (cx - 11, cy + 9), (tx, ty), 4)
            pygame.draw.line(surf, (255, 60, 50), (cx - 11, cy + 9), (tx, ty), 1)
        pygame.draw.circle(surf, dark, (tx, ty), 7, 3)
        pygame.draw.circle(surf, col, (tx, ty), 6, 1)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pygame.draw.line(surf, col, (tx + dx * 5, ty + dy * 5), (tx + dx * 9, ty + dy * 9), 1)
        pygame.draw.circle(surf, (255, 40, 30), (tx, ty), 3)
        pygame.draw.circle(surf, (255, 200, 180), (tx, ty), 1)
        return
    if kind == "land":
        pygame.draw.circle(surf, dark, (cx, cy), 10, 4)
        pygame.draw.circle(surf, col, (cx, cy), 10, 2)
        for x in (cx - 4, cx + 4):
            pygame.draw.line(surf, col, (x, cy - 5), (x, cy + 5), 2)
        pygame.draw.line(surf, col, (cx - 4, cy), (cx + 4, cy), 2)
        return
    if kind == "home":
        roof = [(cx - 11, cy), (cx, cy - 10), (cx + 11, cy)]
        body = pygame.Rect(cx - 7, cy, 15, 9)
        pygame.draw.polygon(surf, dark, [(x, y - 1) for x, y in roof])
        pygame.draw.rect(surf, dark, body.inflate(2, 2))
        pygame.draw.polygon(surf, col, roof, 2)
        pygame.draw.rect(surf, col, body, 2)
        pygame.draw.rect(surf, col, (cx - 1, cy + 3, 4, 6))
        return
    if kind == "scanner":
        box = pygame.Rect(cx - 7, cy - 1, 14, 10)
        pygame.draw.rect(surf, dark, box.inflate(2, 2))
        pygame.draw.rect(surf, col, box, 2)
        pygame.draw.line(surf, col, (cx + 3, cy - 1), (cx + 6, cy - 10), 2)
        pygame.draw.circle(surf, (255, 80, 60), (cx + 6, cy - 10), 2)
        return
    if kind == "repair":
        a, b = (cx - 8, cy + 8), (cx + 4, cy - 4)
        pygame.draw.line(surf, dark, a, b, 7)
        pygame.draw.line(surf, col, a, b, 3)
        pygame.draw.circle(surf, dark, (cx + 6, cy - 6), 7)
        pygame.draw.circle(surf, col, (cx + 6, cy - 6), 5, 2)
        pygame.draw.line(surf, dark, (cx + 6, cy - 6), (cx + 12, cy - 12), 4)
        return
    if kind == "patrol":
        # two points joined by arrows both ways
        for px in (cx - 9, cx + 9):
            pygame.draw.circle(surf, dark, (px, cy), 5)
            pygame.draw.circle(surf, col, (px, cy), 3)
        pygame.draw.line(surf, dark, (cx - 5, cy - 4), (cx + 5, cy - 4), 4)
        pygame.draw.line(surf, col, (cx - 5, cy - 4), (cx + 5, cy - 4), 2)
        pygame.draw.polygon(surf, col, [(cx + 6, cy - 4), (cx + 1, cy - 8), (cx + 1, cy)])
        pygame.draw.line(surf, dark, (cx - 5, cy + 5), (cx + 5, cy + 5), 4)
        pygame.draw.line(surf, col, (cx - 5, cy + 5), (cx + 5, cy + 5), 2)
        pygame.draw.polygon(surf, col, [(cx - 6, cy + 5), (cx - 1, cy + 1), (cx - 1, cy + 9)])
        return
    if kind == "sabotage":
        for i, x in enumerate((cx - 7, cx - 2, cx + 3)):
            r = pygame.Rect(x, cy - 4, 5, 13)
            pygame.draw.rect(surf, dark, r.inflate(2, 2))
            pygame.draw.rect(surf, (220, 60, 40) if i != 1 else col, r)
        pygame.draw.lines(surf, (230, 220, 200), False, [(cx, cy - 5), (cx + 3, cy - 9),
                                                          (cx + 8, cy - 9)], 2)
        pygame.draw.circle(surf, (255, 220, 80), (cx + 9, cy - 10), 2)
        return
    if kind == "sell":
        pygame.draw.circle(surf, dark, (cx, cy), 10)
        pygame.draw.circle(surf, col, (cx, cy), 9, 2)
        img = text("$", 14, col, True)
        surf.blit(img, img.get_rect(center=(cx, cy + 1)))
        return
    if kind == "power":
        box = pygame.Rect(cx - 9, cy - 9, 18, 18)
        pygame.draw.arc(surf, dark, box.inflate(2, 2), math.radians(115), math.radians(425), 5)
        pygame.draw.arc(surf, col, box, math.radians(115), math.radians(425), 2)
        pygame.draw.line(surf, dark, (cx, cy - 11), (cx, cy - 1), 5)
        pygame.draw.line(surf, col, (cx, cy - 11), (cx, cy - 1), 2)
        return
    if kind in ("missile", "launch"):
        # an upright cruise missile; "launch": with the exhaust flame,
        # "missile" (buy): with an oil drop beside it
        mx = cx - (4 if kind == "missile" else 0)
        body = pygame.Rect(mx - 3, cy - 8, 7, 15)
        nose = [(body.x, body.y), (body.centerx, body.y - 6), (body.right - 1, body.y)]
        fins = [(body.x - 3, body.bottom), (body.x, body.bottom - 5),
                (body.right - 1, body.bottom - 5), (body.right + 2, body.bottom)]
        pygame.draw.rect(surf, dark, body.inflate(2, 2))
        pygame.draw.polygon(surf, dark, [(x, y - 1) for x, y in nose], 0)
        pygame.draw.polygon(surf, dark, fins, 0)
        pygame.draw.rect(surf, (226, 222, 210), body)
        pygame.draw.polygon(surf, (220, 60, 40), nose)
        pygame.draw.polygon(surf, col, fins, 1)
        pygame.draw.line(surf, col, (body.x, body.y + 5), (body.right - 1, body.y + 5), 2)
        if kind == "launch":
            flame = [(body.x + 1, body.bottom + 1), (body.centerx, body.bottom + 8),
                     (body.right - 2, body.bottom + 1)]
            pygame.draw.polygon(surf, (255, 150, 40), flame)
            pygame.draw.circle(surf, (255, 230, 150), (body.centerx, body.bottom + 3), 2)
        else:
            px, py = cx + 7, cy + 2
            pygame.draw.polygon(surf, dark, [(px, py - 6), (px + 4, py + 1), (px - 4, py + 1)])
            pygame.draw.circle(surf, dark, (px, py + 2), 5)
            pygame.draw.polygon(surf, (250, 196, 64), [(px, py - 5), (px + 3, py + 1),
                                                       (px - 3, py + 1)])
            pygame.draw.circle(surf, (250, 196, 64), (px, py + 2), 4)
        return
    if kind == "fire":
        pts = [(cx - 8, cy + 9), (cx - 9, cy), (cx - 4, cy - 5), (cx - 3, cy + 1),
               (cx + 1, cy - 11), (cx + 5, cy - 3), (cx + 6, cy - 7), (cx + 9, cy + 1),
               (cx + 8, cy + 9)]
        pygame.draw.polygon(surf, dark, [(x + 1, y + 1) for x, y in pts])
        pygame.draw.polygon(surf, (240, 110, 30), pts)
        inner = [(cx - 4, cy + 8), (cx - 3, cy + 2), (cx + 1, cy - 4), (cx + 4, cy + 3),
                 (cx + 4, cy + 8)]
        pygame.draw.polygon(surf, (255, 220, 110), inner)
        return
    if kind == "recon":
        for rr in (4, 8, 12):
            box = pygame.Rect(cx - rr, cy - rr + 4, 2 * rr, 2 * rr)
            pygame.draw.arc(surf, dark, box.inflate(2, 2), math.radians(40), math.radians(140), 4)
            pygame.draw.arc(surf, col, box, math.radians(40), math.radians(140), 2)
        pygame.draw.circle(surf, col, (cx, cy + 4), 2)
        return


_upgrade_icons: Dict[tuple, pygame.Surface] = {}


def upgrade_icon(uid: str, faction: str, size: Tuple[int, int]) -> pygame.Surface:
    """Picture of a research button (see :mod:`wasteland.upgrade_icons`)."""
    size = (int(size[0]), int(size[1]))
    key = (uid, faction, size)
    img = _upgrade_icons.get(key)
    if img is not None:
        return img
    img = upgrade_icons.render(uid, faction, size)
    if len(_upgrade_icons) > 96:
        _upgrade_icons.clear()
    _upgrade_icons[key] = img
    return img


_fallback_icons: Dict[tuple, pygame.Surface] = {}


def _med_badge(surf, cx: int, cy: int) -> None:
    """A small white plate with a red cross (MedVehicle icon mark)."""
    pygame.draw.rect(surf, (20, 18, 16), (cx - 7, cy - 7, 15, 15))
    pygame.draw.rect(surf, (236, 236, 228), (cx - 6, cy - 6, 13, 13))
    pygame.draw.rect(surf, (210, 34, 30), (cx - 1, cy - 5, 3, 11))
    pygame.draw.rect(surf, (210, 34, 30), (cx - 5, cy - 1, 11, 3))


def safe_icon(sprites, faction: str, role: str, size: Tuple[int, int]) -> pygame.Surface:
    """``SpriteBank.icon`` - or, for a role whose 3D model does not exist yet,
    a plain plate with the role's initials (the HUD must never crash on it)."""
    try:
        return sprites.icon(faction, role, size)
    except Exception:
        key = (faction, role, tuple(size))
        img = _fallback_icons.get(key)
        if img is None:
            w, h = int(size[0]), int(size[1])
            img = pygame.Surface((w, h), pygame.SRCALPHA)
            img.fill((40, 37, 33))
            pygame.draw.rect(img, (90, 84, 74), img.get_rect(), 1)
            ini = "".join(p[0] for p in role.split("_")[:2]).upper()
            blit_text(img, ini, (w // 2, h // 2 - 2), max(10, min(22, h // 2)), Theme.AMBER_DIM,
                      bold=True, anchor="center", shadow=False)
            _fallback_icons[key] = img
        return img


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
        self._produce_compact = False   # production menu: compact header (small window)
        self.buttons: List[ActionButton] = []
        self.ability_buttons: List[ActionButton] = []
        self._ctx_key = None
        self._static: Optional[List[pygame.Surface]] = None   # "no signal" noise frames
        self._static_size = 0
        self.hover_button: Optional[ActionButton] = None
        self.hover_area: Optional[str] = None
        self._pressed: Optional[ActionButton] = None
        self._mode, self._subj = "none", None
        #: SELL waiting for its confirming click: (role, entity ids, deadline)
        self._confirm: Optional[Tuple[str, tuple, float]] = None
        #: the "missile launch detected" banner shows until this sidebar time
        self.missile_alert_until = -1.0
        #: ids of buildings a cruise missile destroyed in the current event batch
        self._missile_kills: set = set()
        #: ids of buildings an engineer's charge destroyed in the current event batch
        self._sabotage_kills: set = set()
        self._build_abilities = 1      # command rows under the construction menu
        self._ability_top = 0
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
        self._ability_top = self.ctx_rect.bottom - 4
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

    def _bridge_seen_now(self, ev: dict) -> bool:
        """Does the player see the deck of the bridge of event ``ev``?"""
        world = self.game.world
        pid = self.game.pid
        try:
            bd = world.map.bridges[int(ev["id"])]
            return any(world.tile_visible(pid, x, y) for x, y in bd.tiles)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            try:
                return world.tile_visible(pid, int(float(ev["x"]) // TILE),
                                          int(float(ev["y"]) // TILE))
            except (AttributeError, KeyError, TypeError, ValueError):
                return False

    def _bridge_event(self, ev: dict) -> None:
        """Section 30: a bridge fell / was rebuilt / repaired - told when the
        player caused it or sees it happen."""
        t = ev.get("type")
        pid = self.game.pid
        mine = ev.get("by") == pid
        if not mine and not self._bridge_seen_now(ev):
            return
        if t == "bridge_destroyed":
            n = int(ev.get("killed", 0) or 0)
            tail = f" - {n} unit{'s' if n != 1 else ''} went down with it" if n else ""
            if mine:
                self.notify(f"Bridge destroyed{tail}", "good")
            else:
                self.notify(f"A bridge was destroyed{tail}", "warn")
            if "x" in ev and "y" in ev and not mine:
                self.ping(float(ev["x"]), float(ev["y"]))
        elif t == "bridge_rebuilt":
            self.notify("Bridge rebuilt" if mine else "A bridge was rebuilt",
                        "good" if mine else "info")
        elif t == "bridge_repaired" and mine:
            self.notify("Bridge repaired", "good")

    def _storm_event(self, ev: dict) -> None:
        """Sandstorm warning / start / end messages (global events)."""
        t = ev.get("type")
        if t == "storm_warning":
            eta = int(round(float(ev.get("eta", 30.0) or 0.0)))
            self.notify(f"Sandstorm in {eta} s - land your aircraft", "bad")
            n = self.aircraft_over_water()
            if n:
                # section 47: far out over a lake or the sea there is no land
                # within reach when the storm forces them down
                self.notify(f"Sandstorm coming - {n} aircraft over open water: land them",
                            "bad")
        elif t == "storm_start":
            self.notify("Sandstorm! Radar and recon down, sight halved, aircraft grounded",
                        "bad")
        elif t == "storm_end":
            self.notify("The sandstorm is over - radar and aircraft back", "good")

    def water_train_line(self, defn) -> str:
        """Extra train tooltip line for a transport helicopter on an Islands
        map (section 47), else ""."""
        if getattr(self.game.world, "water", "normal") == "islands" \
                and getattr(defn, "can_transport", False):
            return ISLANDS_TRANSPORT_LINE
        return ""

    def aircraft_over_water(self) -> int:
        """The human player's aircraft in the air above WATER tiles (the
        storm warning names them, section 47)."""
        from .mapgen import WATER
        world = self.game.world
        pid = self.game.pid
        m = world.map
        on_ground = getattr(world, "_aircraft_on_ground", None)
        n = 0
        for e in world.entities.values():
            if (e.kind != "unit" or not e.alive or e.owner != pid or not e.is_air
                    or e.carried_by is not None or e.defn.is_object
                    or getattr(e.defn, "storm_immune", False)):
                continue
            if on_ground is not None and on_ground(e):
                continue
            tx, ty = int(e.x // TILE), int(e.y // TILE)
            if m.in_bounds(tx, ty) and m.tile(tx, ty) == WATER:
                n += 1
        return n

    #: section 46: world events of the old-world landmarks and uranium
    LANDMARK_EVENTS = ("garrison_taken", "loot_cache", "radiation", "uranium_loaded",
                       "uranium_delivered", "uranium_dropped", "uranium_lost")
    #: what an own captured landmark does (ticker text)
    LANDMARK_TAKEN = {"military": "its gun position now fights for you",
                      "station": "your ground units drive faster on railways",
                      "airport": "your helicopters rearm and repair there",
                      "hospital": "it heals your infantry nearby",
                      "nuclear": "bulldozers can fetch its uranium"}

    def _landmark_event(self, ev: dict) -> None:
        """Ticker lines (and minimap pings) for the landmark / uranium events
        (section 46): own captures with their bonus, an enemy capture the
        player sees, loot, radiation, uranium loaded / delivered / dropped /
        lost."""
        game = self.game
        pid = game.pid
        world = game.world
        t = ev.get("type")
        own = ev.get("pid") == pid
        if t == "garrison_taken":
            kind = ev.get("landmark")
            if not kind:
                return          # a plain fortified ruin: no message (as before)
            name = self._bname(ev.get("pid") if ev.get("pid") is not None else pid,
                               "garrison_" + kind, "landmark")
            if own:
                self.notify(f"{name} taken - {self.LANDMARK_TAKEN.get(kind, 'bonus active')}",
                            "good")
            elif self._seen_at(ev):
                self.notify(f"The enemy took the {name}", "warn")
                self.ping(float(ev["x"]), float(ev["y"]))
            return
        if not own:
            return
        if t == "loot_cache":
            self.notify(f"Loot cache: +{int(ev.get('oil', 0) or 0)} oil", "good")
        elif t == "radiation":
            self.notify("Units in radiation!", "warn")
            if ev.get("x") is not None and ev.get("y") is not None:
                self.ping(float(ev["x"]), float(ev["y"]))
        elif t == "uranium_loaded":
            left = ev.get("left")
            where = ("bring it to the main building or a power plant")
            if left is None:
                self.notify(f"Uranium crate picked up - {where}", "good")
            else:
                self.notify(f"Uranium loaded ({int(left)} left) - {where}", "good")
        elif t == "uranium_delivered":
            self.notify(f"Uranium delivered: +{int(ev.get('energy', 0) or 0)} energy "
                        f"(total +{int(ev.get('total', 0) or 0)})", "good")
        elif t == "uranium_dropped":
            self.notify("Uranium dropped - a bulldozer can pick it up", "warn")
            if ev.get("x") is not None and ev.get("y") is not None:
                self.ping(float(ev["x"]), float(ev["y"]))
        elif t == "uranium_lost":
            self.notify("Uranium lost in the water", "warn")

    def _seen_at(self, ev: dict) -> bool:
        """Does the player currently see the event's point?"""
        try:
            x, y = float(ev["x"]), float(ev["y"])
            return self.game.world.tile_visible(self.game.pid, int(x // TILE), int(y // TILE))
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            return False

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

    def storm_info(self) -> dict:
        """``World.storm_info()`` (clear for worlds without weather)."""
        f = getattr(self.game.world, "storm_info", None)
        return f() if f is not None else {"state": "clear", "remaining": 0.0, "eta": None}

    def radar_hint(self) -> str:
        """Why the minimap shows no signal (second line of the placeholder)."""
        world = self.game.world
        info = self.storm_info()
        if info["state"] == "storm":
            return f"Sandstorm - radar jammed {_mmss(info['remaining'])}"
        name = self._radar_name()
        stations = [b for b in world.buildings_of(self.game.pid)
                    if getattr(b.defn, "provides_radar", False)]
        if any(b.complete for b in stations):
            return f"{name} needs power"
        if stations:
            return f"{name} under construction"
        return f"Build a {name}"

    def _bname(self, pid: int, role: str, default: str = "Building") -> str:
        """Faction name of building ``role`` for player ``pid``."""
        try:
            return data.building_def(self.game.world.players[pid].faction, role).name
        except (KeyError, IndexError, TypeError):
            return default

    def _uname(self, pid: int, role: str, default: str = "Unit") -> str:
        """Faction name of unit ``role`` for player ``pid``."""
        try:
            return data.unit_def(self.game.world.players[pid].faction, role).name
        except (KeyError, IndexError, TypeError):
            return default

    def _is_wall(self, role: str) -> bool:
        b = data.BUILDINGS.get(("coalition", role))
        return bool(b is not None and getattr(b, "wall", False))

    def scan_events(self, events) -> None:
        """Look at a whole event batch before its events are handled one by
        one: buildings that a cruise missile destroyed (their ``destroyed``
        event comes before the ``missile_impact`` of the same tick) get a
        "destroyed by missile" message.  Buildings blown up by an engineer's
        charge get only the sabotage message (no second "destroyed" line)."""
        self._missile_kills = set()
        self._sabotage_kills = {ev.get("building") for ev in events
                                if ev.get("type") == "sabotage" and ev.get("destroyed")}
        hits = [ev for ev in events if ev.get("type") == "missile_impact"]
        if not hits:
            return
        for ev in events:
            if ev.get("type") != "destroyed" or ev.get("kind") != "building":
                continue
            for h in hits:
                if h.get("pid") != ev.get("by"):
                    continue
                reach = float(h.get("radius", 0.0)) + 2.0 * TILE     # footprint distance
                if math.hypot(float(ev.get("x", 0.0)) - float(h.get("x", 0.0)),
                              float(ev.get("y", 0.0)) - float(h.get("y", 0.0))) <= reach:
                    self._missile_kills.add(ev.get("id"))
                    break

    def handle_world_event(self, ev: dict) -> None:
        """Turn a world event into a ticker message / minimap ping."""
        pid = self.game.pid
        world = self.game.world
        t = ev.get("type")
        faction = world.players[pid].faction
        if t == "destroyed":
            role = ev.get("role", "")
            if ev.get("kind") == "building":
                if self._is_wall(role) or ev.get("id") in self._sabotage_kills:
                    return              # walls: not worth it; sabotage: its own message
                how = " by missile" if ev.get("id") in self._missile_kills else ""
                if ev.get("pid") == pid:
                    self.notify(f"{self._bname(pid, role)} destroyed{how}", "bad")
                elif ev.get("by") == pid:
                    name = self._bname(ev.get("pid"), role, "building")
                    self.notify(f"Enemy {name} destroyed{how}", "good")
            elif ev.get("pid") == pid and role in ("harvester", "bulldozer"):
                self.notify(f"{data.unit_def(faction, role).name} lost", "bad")
            return
        if t == "field_depleted":
            self.notify("An oil field has run dry", "info")
            return
        if t in ("bridge_destroyed", "bridge_rebuilt", "bridge_repaired"):
            self._bridge_event(ev)
            return
        if t in ("storm_warning", "storm_start", "storm_end"):
            self._storm_event(ev)
            return
        if t in ("cannot_dig", "cannot_knife", "cannot_detonate") and ev.get("pid") == pid:
            self.notify(ev.get("reason", "Not possible"), "warn")
            return
        if t == "charge_planted" and ev.get("owner") == pid and ev.get("pid") != pid:
            self.notify(f"A charge ticks on your {self._bname(pid, ev.get('role', ''))}!",
                        "bad")
            if "x" in ev and "y" in ev:
                self.ping(float(ev["x"]), float(ev["y"]))
            return
        # events about the player's things caused by the enemy ("owner" = victim)
        if t in ("sabotage_started", "sabotage", "crush") and ev.get("owner") == pid \
                and ev.get("pid") != pid:
            if t == "sabotage_started":
                self.notify(f"Base under sabotage! ({self._bname(pid, ev.get('role', ''))})",
                            "bad")
                if "x" in ev and "y" in ev:
                    self.ping(float(ev["x"]), float(ev["y"]))
            elif t == "sabotage":
                name = self._bname(pid, ev.get("role", ""))
                self.notify(f"{name} sabotaged!" if ev.get("destroyed")
                            else f"{name} damaged by sabotage", "bad")
            else:
                self.notify(f"{self._uname(pid, ev.get('role', ''), 'Infantry')} crushed",
                            "bad")
            return
        if t == "mark" and ev.get("designate") and ev.get("target_pid") == pid \
                and ev.get("pid") != pid:
            # section 14: an enemy sniper laser-designates one of the player's units
            self.notify("You are being targeted!", "bad")
            u = world.get(ev.get("target"))
            if u is not None:
                self.ping(u.x, u.y)
            return
        if t in self.LANDMARK_EVENTS:
            self._landmark_event(ev)
            return
        if t == "rig_burning" and ev.get("by") == pid and ev.get("pid") != pid:
            name = self._bname(ev.get("pid"), "oil_rig", "oil rig")
            self.notify(f"Enemy {name} set on fire", "good")
            return
        if ev.get("pid") != pid:
            return
        if t == "missile_warning":
            # the enemy launched: no target position is given away
            self.notify("Missile launch detected!", "bad")
            eta = float(ev.get("eta", 0.0) or 0.0)
            self.missile_alert_until = self.time + max(MISSILE_ALERT_TIME, eta + 1.0)
            return
        if t == "building_complete":
            role = ev.get("role", "")
            if not self._is_wall(role):     # walls: one message per line (wall_placed)
                self.notify(f"Construction complete: {self._bname(pid, role)}", "good")
        elif t == "unit_ready":
            role = ev.get("role", "")
            self.notify(f"Unit ready: {self._uname(pid, role)}", "good")
        elif t == "insufficient_oil":
            self.notify("Insufficient oil", "warn")
        elif t == "low_power":
            self.notify("Low power - no repairs, slow production and resupply", "warn")
        elif t == "gunship_divert":
            self.notify(f"{self._uname(pid, ev.get('role', 'gunship'))} low on fuel - landing in "
                        "the open", "bad")
        elif t == "plane_fuelled":
            self.notify("Plane refuelled - ready to take off", "good")
        elif t in ("cannot_build", "cannot_move"):
            self.notify(str(ev.get("reason", "Cannot build" if t == "cannot_build"
                                   else "Cannot move")), "warn")
        elif t == "radar":
            if ev.get("reason") == "sandstorm":
                # (section 27: the storm start / end notifications say it)
                return
            if ev.get("online"):
                self.notify("Radar online", "good")
            else:
                low = world.players[pid].low_power
                self.notify("Radar offline - low power" if low else "Radar offline", "warn")
        elif t == "reloaded":
            self.notify({"salvo": "Rocket salvo ready", "ammo": "Ammunition reloaded",
                         "scanner": "Scanner box loaded",
                         "mines": "Mine loaded", "land_mines": "All land mines loaded"}.get(ev.get("ability"),
                                                              "Bombs reloaded"), "info")
        elif t == "repair_finished":
            u = world.get(ev.get("id"))
            name = u.defn.name if u is not None else "Unit"
            self.notify(f"Repair complete: {name}", "good")
        elif t == "repair_aborted":
            self.notify("Repair aborted - no oil", "warn")
        elif t == "no_rearm_pad":
            self.notify("No heliport to rearm", "warn")
        elif t == "unload_failed":
            reason = ev.get("reason")
            if reason == "no_land":
                self.notify("No land within reach - fly closer to the shore", "warn")
            elif reason in (None, "", "no_room"):
                self.notify("No room to set down", "warn")
            else:
                self.notify(str(reason), "warn")     # transport boat (section 52)
        elif t == "unload" and ev.get("bailout"):
            n = int(ev.get("count", 0) or 0)
            self.notify(f"Jeep destroyed - {n} soldier{'s' if n != 1 else ''} bailed out",
                        "warn")
        elif t == "outpost":
            if ev.get("pid") == pid:
                if ev.get("active"):
                    self.notify("Recon Outpost ready", "good")
                elif ev.get("reason"):
                    self.notify(ev["reason"], "info")
        elif t == "med_vehicle":
            if ev.get("active"):
                self.notify("MedVehicle ready", "good")
            elif ev.get("reason"):
                self.notify(f"MedVehicle offline - {str(ev['reason']).split(': ', 1)[-1]}",
                            "info")
        elif t == "unload" and ev.get("infantry"):
            n = int(ev.get("count", 0) or 0)
            self.notify(f"{n} soldier{'s' if n != 1 else ''} disembarked", "info")
        elif t == "sold":
            name = (self._bname(pid, ev.get("role", "")) if ev.get("kind") == "building"
                    else self._uname(pid, ev.get("role", "")))
            self.notify(f"{name} sold: +{int(ev.get('amount', 0))} oil", "good")
        elif t == "building_toggled":
            name = self._bname(pid, ev.get("role", ""))
            self.notify(f"{name} enabled" if ev.get("enabled") else f"{name} disabled",
                        "info")
        elif t == "building_repaired":
            self.notify(f"Repair complete: {self._bname(pid, ev.get('role', ''))}", "good")
        elif t == "wall_placed":
            n = int(ev.get("count", 0))
            self.notify(f"Wall: {n} segment{'s' if n != 1 else ''} "
                        f"{'queued' if ev.get('queued') else 'placed'} "
                        f"({int(ev.get('cost', 0))} oil)", "info")
        elif t == "build_queued":
            self.notify(f"{self._bname(pid, ev.get('role', ''))} added to the build queue "
                        f"(#{int(ev.get('pos', 0))})", "info")
        elif t == "plan_lost":
            if ev.get("pid") == pid:
                name = data.building_def(self.game.world.players[pid].faction, ev["role"]).name
                self.notify(f"{name} cancelled: somebody else builds there (+{int(ev['amount'])} oil)", "warn")
        elif t == "research_started":
            self.notify(f"Research started: {self._upgrade_name(ev.get('upgrade'))}", "info")
        elif t == "research_complete":
            name = ev.get("name") or self._upgrade_name(ev.get("upgrade"))
            self.notify(f"Upgrade complete: {name}", "good")
        elif t == "research_cancelled":
            self.notify(f"Research cancelled: +{int(ev.get('amount', 0))} oil", "info")
        elif t == "mines_empty":
            u = world.get(ev.get("id"))
            name = u.defn.name if u is not None else "Corvette"
            where = ("a repair station" if u is not None and u.defn.land_mines
                     else "the Main Dock")
            self.notify(f"{name} is out of mines - RELOAD sends it to {where}", "warn")
        elif t == "ammo_empty":
            u = world.get(ev.get("id"))
            name = u.defn.name if u is not None else "Helicopter"
            self.notify(f"{name} out of ammo - rearming", "warn")
        elif t == "heli_mode":
            self.notify("Bomber mode" if ev.get("mode") == "bomber" else "Transport mode",
                        "info")
        elif t == "td_mode" and ev.get("pid") == pid:
            self.notify("Tank destroyer mode: 10 rockets" if ev.get("on") else "Chin gun mode",
                        "info")
        elif t == "ship_module" and ev.get("pid") == pid:
            self.notify("Auxiliary module: right-click it with a Longbow or Bastion at a shore"
                        if ev.get("mode") == "aux" else "Mining module", "info")
        elif t == "tanker_mode" and ev.get("pid") == pid:
            self.notify("Tanker mode" if ev.get("on") else "Build mode", "info")
        elif t == "storage_full" and ev.get("pid") == pid:
            self.notify("Oil storage full - build an oil reservoir or spend oil", "warn")
        elif t == "reservoir_burst":
            self.notify("An oil reservoir exploded!", "warn")
        elif t == "detector":
            n = int(ev.get("found", 0))
            self.notify(f"Detector: {n} hidden unit{'s' if n != 1 else ''} uncovered"
                        if ev.get("pid") == pid else "Enemy detector pulse", "info")
        elif t == "recon":
            self.notify(f"Recon: area revealed for {float(ev.get('duration', 10)):g} s",
                        "info")
        elif t == "scanner_drop":
            self.notify("Recon scanner dropped", "info")
        elif t == "expired":
            self.notify("Recon scanner expired", "info")
        elif t == "mark":
            self.notify("Target designated" if ev.get("designate") else "Artillery mark set",
                        "info")
        elif t == "barrel_collected":
            if ev.get("pid") == self.game.pid:
                self.notify(f"Oil barrel loaded: +{int(ev.get('oil', 0))} - bring it to a refinery", "good")
        elif t == "mine_blast" and ev.get("land"):
            self.notify("An enemy hit a land mine", "good")
        elif t == "wreck_salvaged":
            self.notify("Wreck stripped", "info")
        elif t == "sabotage_started":
            self.notify("Engineer is planting a charge", "info")
        elif t == "sabotage":
            name = self._bname(int(ev.get("owner", 1)), ev.get("role", ""), "building")
            self.notify(f"Sabotage: enemy {name} destroyed" if ev.get("destroyed")
                        else f"Sabotage: enemy {name} badly damaged", "good")
        elif t == "field_repaired":
            self.notify("Vehicle repaired in the field", "good")
        elif t == "crush":
            self.notify("Enemy infantry crushed", "good")
        elif t == "rig_burning":
            self.notify(f"{self._bname(pid, 'oil_rig')} on fire!", "bad")
            if "x" in ev and "y" in ev:
                self.ping(float(ev["x"]), float(ev["y"]))
        elif t == "rig_extinguished":
            self.notify(f"{self._bname(pid, 'oil_rig')}: the fire is out", "info")
        elif t == "missile_bought":
            load = data.MissileDef().load_time
            b = world.get(ev.get("id"))
            if b is not None and getattr(b.defn, "missile", None) is not None:
                load = b.defn.missile.load_time
            self.notify(f"Missile bought - loading ({format_clock(load)})", "info")
        elif t == "missile_cancelled":
            self.notify(f"Missile cancelled: +{int(ev.get('amount', 0))} oil", "info")
        elif t == "missile_ready":
            self.notify("Missile ready", "good")
            if "x" in ev and "y" in ev:
                self.ping(float(ev["x"]), float(ev["y"]))
        elif t == "missile_launched":
            self.notify("Homing missile launched" if ev.get("homing") else "Missile launched",
                        "good")
        elif t == "under_attack":
            kind = ev.get("kind")
            if kind is None:                    # events of older versions
                e = world.get(ev.get("id"))
                kind = e.kind if e is not None else "unit"
            is_base = kind == "building"
            self.notify("Base under attack!" if is_base else "Unit under attack!", "bad")
            if "x" in ev and "y" in ev:
                self.ping(float(ev["x"]), float(ev["y"]))

    def _upgrade_name(self, uid) -> str:
        faction = self.game.world.players[self.game.pid].faction
        try:
            return data.upgrade_def(faction, str(uid)).name
        except KeyError:
            return str(uid)

    # ------------------------------------------------------------------
    # context buttons
    # ------------------------------------------------------------------
    def _context(self):
        """(mode, subject) for the context panel.

        mode: "none" | "build" (dozers) | "produce" (own complete building
        that produces units or researches upgrades) | "building" | "unit" |
        "multi".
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
        if all(getattr(e, "builds", False) for e in ents):
            return "build", ents
        return "multi", ents

    def _context_single(self, e):
        pid = self.game.pid
        if e.owner == pid and e.kind == "unit" and e.builds:
            return "build", [e]
        if (e.owner == pid and e.kind == "building" and e.complete
                and (e.defn.produces or e.defn.researches)):
            return "produce", e
        return ("building" if e.kind == "building" else "unit"), e

    def _grid(self, n: int, top: int, bottom: int, max_h: int = 82, cols: int = 2,
              min_h: int = 40, gap: int = 6) -> List[pygame.Rect]:
        r = self.ctx_rect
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
        if mode == "produce" and self._produce_compact:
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

    def _ability_h(self, rows: int) -> int:
        """Height of one command button: slim when several rows share a small panel."""
        return ABILITY_SLIM_H if rows > 2 or (rows > 1 and self.ctx_rect.h < 280) else ABILITY_H

    @staticmethod
    def _per_row(abilities=()) -> int:
        """Command buttons per row: two when a wide command is among them."""
        return 2 if any(a in WIDE_ABILITIES for a in abilities) else ABILITY_PER_ROW

    def _ability_area_h(self, n: int, per_row: int = ABILITY_PER_ROW) -> int:
        """Height of ``n`` command buttons (in rows of ``per_row``) + gaps."""
        if n <= 0:
            return 0
        rows = (n + per_row - 1) // per_row
        return rows * (self._ability_h(rows) + 6)

    def _build_layout(self, n_abilities: Optional[int] = None) -> Tuple[bool, int]:
        """(compact header, columns) of the construction menu (see :meth:`_build_spec`)."""
        return self._build_spec(n_abilities)[:2]

    def _build_spec(self, n_abilities: Optional[int] = None) -> Tuple[bool, int, int]:
        """(compact header, columns) of the construction menu.

        Two columns under the full header while the buttons stay at least
        ``BUILD_MIN_BUTTON_H`` high, then the compact header, then (13 entries
        in a small window) three columns.
        """
        if n_abilities is None:
            n_abilities = self._build_abilities
        n = len(self._construction_menu())
        # (15 entries since the main building is buildable: at 720p 8 rows of
        # 32 px only fit with narrow gaps - the hotkey and cost badges stay)
        for compact, cols, need, gap in ((False, 2, BUILD_MIN_BUTTON_H, 6), (True, 2, 34, 6),
                                         (True, 2, 32, 2), (True, 2, 28, 2)):
            top = self.ctx_rect.y + (HEADER_COMPACT_H if compact else HEADER_H) + 4
            # the compact header carries the bulldozer's commands itself
            bottom = self.ctx_rect.bottom - 6 - (0 if compact else self._ability_area_h(n_abilities))
            rows = max(1, (n + cols - 1) // cols)
            if (bottom - top - gap * (rows - 1)) / rows >= need:
                return compact, cols, gap
        return True, 3, 2           # 16 entries (oil reservoir): narrow gaps in tiny windows

    def _crane_menu(self) -> bool:
        """Is the build menu a support ship's crane menu?"""
        builders = self.game.input.selected_dozers()
        return bool(builders) and all(b.defn.naval for b in builders)

    def _crane_price(self, d) -> int:
        """Oil ``d`` costs from the menu in view: the crane builds the cannon tower in the
        water for its water price (the dock, refinery and depot show the plain price;
        a refinery in the water costs ``naval_cost``, section 72)."""
        if self._crane_menu() and d.water_mode == "dual" and d.naval_cost:
            return d.naval_cost
        return d.cost

    def _construction_menu(self) -> Tuple[str, ...]:
        """The bulldozer's build menu of the player's faction (the global
        ``CONSTRUCTION_MENU`` holds both factions' buildings)."""
        builders = self.game.input.selected_dozers()
        naval = bool(builders) and all(b.defn.naval for b in builders)
        return data.construction_menu(self.game.world.players[self.game.pid].faction, naval)

    @staticmethod
    def _produce_cols(n: int, top: int, bottom: int) -> int:
        """Two columns (whole names) while the buttons stay 38 px high, else three."""
        rows = max(1, (n + 1) // 2)
        if rows == max(1, (n + 2) // 3):
            return 2                          # a third column would not save a row
        return 2 if (bottom - top - 6 * (rows - 1)) / rows >= 38 else 3

    def _compact_build(self) -> bool:
        """True if the construction menu needs the compact header so that its
        buttons stay tall enough (small windows)."""
        return self._build_layout()[0]

    def _rebuild_buttons(self, mode, subj) -> None:
        r = self.ctx_rect
        faction = self.game.world.players[self.game.pid].faction
        self.buttons = []
        abilities = self._abilities(mode, subj)
        inline = False                       # commands inside the compact build header
        if mode == "build":
            self._build_abilities = len(abilities)
            inline = bool(abilities) and self._build_layout()[0]
        per_row = self._per_row(abilities)
        bottom = r.bottom - 6 - (0 if inline else self._ability_area_h(len(abilities), per_row))
        self._multi_compact = False
        self._produce_compact = False
        multi_cols, multi_min_h = 2, 34
        produce_gap = 6
        if mode == "produce":
            # a small window: the compact header keeps the buttons clickable
            n = len(subj.defn.produces) + len(subj.defn.researches)
            top = r.y + HEADER_H + 4
            cols = self._produce_cols(n, top, bottom - PRODUCE_STRIP_H)
            rows = max(1, (n + cols - 1) // cols)
            self._produce_compact = (bottom - PRODUCE_STRIP_H - top - 6 * (rows - 1)) / rows < 34
            if cols == 3 and self._produce_cols(n, r.y + HEADER_COMPACT_H + 4,
                                                bottom - PRODUCE_STRIP_H) == 2:
                # whole names: the compact header rather than a third column
                self._produce_compact = True
            elif cols == 3:
                # a long menu: if a name is too long for a third of the width, two columns of
                # lower buttons, closer together - as long as they stay clickable
                rows = (n + 1) // 2
                room = bottom - PRODUCE_STRIP_H - r.y - HEADER_COMPACT_H - 4
                third = self._grid(1, top, bottom, cols=3)[0].w
                names = [data.unit_def(subj.faction, ro).name for ro in subj.defn.produces]
                if (room - 4 * (rows - 1)) / rows >= 32 and not all(
                        _label_fit(name, third - 8) for name in names):
                    self._produce_compact, produce_gap = True, 4
        if mode == "multi":
            n_types = len({e.role for e in subj})
            self._multi_compact, multi_cols, multi_min_h = self._multi_layout(n_types, bottom)
        top = r.y + self._header_h(mode) + 4
        if mode == "build":
            roles = list(self._construction_menu())
            _, cols, gap = self._build_spec()
            rows = (len(roles) + cols - 1) // cols
            # tiny windows: shorter buttons rather than buttons outside the panel
            min_h = max(24, min(34, (bottom - top - gap * (rows - 1)) // rows))
            rects = self._grid(len(roles), top, bottom, min_h=min_h, cols=cols, gap=gap)
            self.buttons = [ActionButton(rc, "build", ro, faction, i)
                            for i, (rc, ro) in enumerate(zip(rects, roles))]
        elif mode == "produce":
            roles = list(subj.defn.produces)
            ups = list(subj.defn.researches)
            n = len(roles) + len(ups)
            cols = 2 if produce_gap < 6 else self._produce_cols(n, top, bottom - PRODUCE_STRIP_H)
            rows = max(1, (n + cols - 1) // cols)
            fit = (bottom - PRODUCE_STRIP_H - top - produce_gap * (rows - 1)) // rows
            rects = self._grid(n, top, bottom - PRODUCE_STRIP_H, cols=cols, gap=produce_gap,
                               min_h=max(24, min(40, fit)))
            self.buttons = [ActionButton(rc, "train", ro, subj.faction, i)
                            for i, (rc, ro) in enumerate(zip(rects, roles))]
            self.buttons += [ActionButton(rc, "research", uid, subj.faction, len(roles) + i)
                             for i, (rc, uid) in enumerate(zip(rects[len(roles):], ups))]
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
        self._ability_top = r.bottom - 4
        if inline:
            # slim buttons at the right end of the compact header
            n = len(abilities)
            gap = 4 if n < 3 else 2
            # (the bulldozer has three commands since the tanker mode: more room)
            share = r.w // 2
            w = min(96, (share - 6 - (n - 1) * gap) // n)
            h = HEADER_COMPACT_H - 6
            x0 = r.right - 6 - n * w - (n - 1) * gap
            for i, ab in enumerate(abilities):
                rc = pygame.Rect(x0 + i * (w + gap), r.y + 3, w, h)
                self.ability_buttons.append(ActionButton(rc, "ability", ab, faction, 99,
                                                         ABILITY_KEY_NAMES[ab]))
        elif abilities:
            n = len(abilities)
            rows = (n + per_row - 1) // per_row
            per = (n + rows - 1) // rows          # balanced rows
            gap = 6
            bh = self._ability_h(rows)
            y0 = r.bottom - 6 - rows * bh - (rows - 1) * gap
            self._ability_top = y0
            used = set()
            for i, ab in enumerate(abilities):
                row, col = divmod(i, per)
                cnt = min(per, n - row * per)
                w = (r.w - 12 - gap * (cnt - 1)) // cnt
                rc = pygame.Rect(r.x + 6 + col * (w + gap), y0 + row * (bh + gap), w, bh)
                # a key shared by two buttons (F: salvo / fortify) belongs to the first
                key = ABILITY_KEY_NAMES[ab]
                self.ability_buttons.append(ActionButton(rc, "ability", ab, faction, 99,
                                                         "" if key in used else key))
                used.add(key)

    def _abilities(self, mode, subj) -> List[str]:
        """Command buttons for the selection (in :data:`ABILITY_ORDER`)."""
        pid = self.game.pid
        world = self.game.world
        out = set()
        if mode in ("produce", "building"):
            b = subj
            if b is None or b.owner != pid:
                return []
            if b.complete and b.weapons:
                out.add("attack")
            if b.complete and getattr(b.defn, "recon", None) is not None:
                out.add("recon")
            if b.complete and getattr(b.defn, "detector", None) is not None:
                out.add("detect")
            if b.complete and getattr(b.defn, "missile", None) is not None:
                out.update(("buy_missile", "launch"))
                # section 14: TARGET DESIGNATED while an own sniper designates a unit
                if (world.missile_state(b.id) or {}).get("designations"):
                    out.add("launch_designated")
            if b.complete and getattr(b.defn, "can_disable", False):
                out.add("power")
            if b.complete and getattr(b.defn, "garrison", 0) > 0 and b.passengers:
                out.add("evacuate")
            if getattr(b.defn, "sellable", False):
                out.add("sell")
            return [a for a in ABILITY_ORDER if a in out]
        if mode == "unit":
            units = [subj] if subj.owner == pid and subj.kind == "unit" else []
        elif mode in ("multi", "build"):
            units = subj
        else:
            return []
        inp = self.game.input
        for u in units:
            d = u.defn
            if d.is_object:
                continue
            if inp.can_attack_now(u):
                out.add("attack")
            if inp.can_patrol(u):
                out.add("patrol")
            if d.salvo is not None:
                out.add("salvo")
            if d.can_fortify or (d.outpost is not None and u.outpost_active):
                out.add("fortify")
            if world.can_stance(u):
                out.add("stance")
            if d.smoke is not None:
                out.add("smoke")
            if getattr(d, "can_hold_fire", False):
                out.add("stop_fire")
            if getattr(d, "can_designate", False) or (d.outpost is not None
                                                      and u.outpost_ready):
                out.add("designate")
            if getattr(d, "can_fire_on_sight", False) and (d.outpost is None
                                                            or u.outpost_active):
                out.add("fire_on_sight")
            if d.bomber is not None:            # section 89: attack runs along a line
                out.add("gun_run")
                out.add("barrels")
            elif d.gunship is not None:
                out.add("auto_attack")
            if inp.can_paradrop(u):
                out.add("paradrop")
            if d.can_mark and (d.outpost is None or u.outpost_ready):
                out.add("mark")
                if world.mark_of(u.id) is not None:
                    out.add("clear_mark")
            if world.is_artillery(u) and world.marks_of(pid):
                out.add("fire_mark")
            if d.shells and world.ability_unlocked(pid, u.role, "shells"):
                out.add("shell")
            if "land" in d.abilities and u.is_air:
                out.add("land")
                if all(x.is_air for x in units):    # (a mixed group has buttons enough)
                    out.add("home")
            if (d.scanner is not None and not u.td
                    and world.ability_unlocked(pid, u.role, "scanner")):
                out.add("scanner")
            if u.role == "light_heli" and (u.td or world.ability_unlocked(pid, u.role, "td")):
                out.add("td")
            if u.can_fix_buildings or d.can_field_repair:
                out.add("repair")
            if d.can_sabotage:
                out.add("sabotage")
            if d.dig is not None:
                out.add("dig")
            if "tanker" in d.abilities:
                out.add("tanker")
            if "tanker_mode" in d.abilities:
                out.add("shipmode")
            if "module" in d.abilities:
                out.add("module")               # section 69: Mining / Auxiliary
            if "mine" in d.abilities and u.ship_module == "mining":
                out.add("mine")
            if getattr(u, "deck", None) is not None:
                out.add("unload")               # the tank on a Corvette's stern
            if d.submarine:
                out.add("dive")
            if getattr(u, "uranium", 0) or getattr(u, "order", "") == "take_uranium":
                out.add("deliver_uranium")      # section 46
            if d.knife is not None:
                out.add("knife")
            if d.remote_charge is not None:
                out.add("remote")
                out.add("detonate")
            if d.repairable and getattr(u, "parked", False):
                out.add("sell_unit")
        helis = [u for u in units if u.defn.can_transport or u.defn.can_bomb]
        if helis:
            # transports (or any heli carrying a vehicle) get UNLOAD, bombers REARM
            out.add("mode")
            transport = (any(h.has_cargo for h in helis)
                         or all(h.heli_mode == "transport" for h in helis))
            out.add("unload" if transport else "rearm")
        if any(u.is_air and "land" in u.defn.abilities and not u.has_cargo
               and u.heli_mode != "transport"
               and (u.ammo_max > 0 or u.defn.bomb_load is not None or u.defn.scanner is not None)
               for u in units):
            out.add("rearm")            # RELOAD: fly back to a heliport for ammunition
        if any(u.lays_mines for u in units):
            out.add("rearm")            # RELOAD: back to the Main Dock / a repair station for mines
        if any(getattr(u.defn, "ground_transport", False) for u in units):
            out.add("unload")           # Patrol Jeep (section 15)
        return [a for a in ABILITY_ORDER if a in out]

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
        research = None
        for b in self.buttons:
            if b.kind == "build":
                d = data.building_def(b.faction, b.role)
                price = self._crane_price(d)
                b.name, b.cost = _short_name(d.name, b.rect.w - 8), price
                b.enabled, b.reason = world.can_build_role(pid, b.role)
                b.affordable = player.oil >= price
                b.active = self.game.input.placement_role == b.role
                b.count, b.progress = 0, None
            elif b.kind == "train":
                d = data.unit_def(b.faction, b.role)
                b.name, b.cost = _short_name(d.name, b.rect.w - 8), d.cost
                q = subj.queue
                b.enabled, b.reason = world.can_produce(pid, b.role)
                if b.enabled and len(q) >= data.MAX_QUEUE:
                    b.enabled, b.reason = False, "Queue is full"
                full = world.apron_problem(subj, b.role) if b.enabled else ""
                if full:                # section 97: every parking spot is spoken for
                    b.enabled, b.reason = False, full
                b.affordable = player.oil >= d.cost
                b.count = sum(1 for it in q if it.get("role") == b.role)
                b.progress = float(q[0].get("progress", 0.0)) if q and q[0].get("role") == b.role else None
            elif b.kind == "research":
                if research is None:
                    research = world.research_state(subj.id) or {"options": []}
                opt = next((o for o in research.get("options", ()) if o["id"] == b.role), None)
                up = data.upgrade_def(b.faction, b.role)
                b.name, b.cost = up.name, up.cost
                b.state = opt["state"] if opt else "locked"
                b.reason = opt.get("reason", "") if opt else "Not available"
                b.enabled = b.state in ("available", "active")
                b.affordable = player.oil >= up.cost or b.state != "available"
                b.count = 0
                b.active = False
                b.progress = float(research.get("progress", 0.0)) if b.state == "active" \
                    else None
            else:
                d = (data.unit_def(b.faction, b.role) if b.role in data.ALL_UNIT_ROLES
                     else data.building_def(b.faction, b.role))
                b.name, b.cost = d.name, 0
                b.count = sum(1 for e in subj if e.role == b.role)
                b.enabled, b.affordable = True, True
        for b in self.ability_buttons:
            self._refresh_ability(b)

    # -- abilities ----------------------------------------------------------
    def _ability_units(self, ability: str) -> list:
        """Selected own entities a command button acts on."""
        inp = self.game.input
        world = self.game.world
        units = inp.own_units()
        if ability in BUILDING_ABILITIES:
            b = inp.selected_building()
            return [b] if b is not None and b.owner == self.game.pid else []
        if ability == "attack":
            return inp.target_actors("attack")
        if ability == "patrol":
            return inp.target_actors("patrol")
        if ability == "salvo":
            return [u for u in units if u.defn.salvo is not None]
        if ability == "fortify":
            return [u for u in units if u.defn.can_fortify
                    or (u.defn.outpost is not None and u.outpost_active)]
        if ability == "stop_fire":
            return [u for u in units if getattr(u.defn, "can_hold_fire", False)]
        if ability == "designate":
            return [u for u in units if getattr(u.defn, "can_designate", False)
                    or (u.defn.outpost is not None and u.outpost_ready)]
        if ability == "auto_attack":
            return [u for u in units if u.defn.gunship is not None and u.defn.bomber is None]
        if ability in ("gun_run", "barrels", "paradrop"):
            return inp.target_actors(ability)
        if ability == "fire_on_sight":
            return [u for u in units if getattr(u.defn, "can_fire_on_sight", False)
                    and (u.defn.outpost is None or u.outpost_active)]
        if ability == "stance":
            return [u for u in units if self.game.world.can_stance(u)]
        if ability in ("mark", "clear_mark"):
            return [u for u in units if u.defn.can_mark
                    and (u.defn.outpost is None or u.outpost_ready)]
        if ability == "fire_mark":
            return [u for u in units if world.is_artillery(u)]
        if ability in ("land", "home"):
            return [u for u in units if "land" in u.defn.abilities and u.is_air]
        if ability == "rearm":
            return [u for u in units if u.lays_mines or
                    u.is_air and "land" in u.defn.abilities
                    and u.heli_mode != "transport"
                    and (u.ammo_max > 0 or u.defn.bomb_load is not None
                         or u.defn.scanner is not None)]
        if ability == "scanner":
            return [u for u in units if u.defn.scanner is not None and not u.td
                    and world.ability_unlocked(u.owner, u.role, "scanner")]
        if ability == "shell":
            return [u for u in units if u.defn.shells
                    and world.ability_unlocked(u.owner, u.role, "shells")]
        if ability == "td":
            return [u for u in units if u.role == "light_heli"
                    and (u.td or world.ability_unlocked(u.owner, u.role, "td"))]
        if ability == "repair":
            return [u for u in units if u.can_fix_buildings or u.defn.can_field_repair]
        if ability == "sabotage":
            return [u for u in units if u.defn.can_sabotage]
        if ability == "dig":
            return [u for u in units if u.defn.dig is not None]
        if ability == "tanker":
            return [u for u in units if "tanker" in u.defn.abilities]
        if ability == "shipmode":
            return [u for u in units if u.defn.crane]
        if ability == "smoke":
            return [u for u in units if u.defn.smoke is not None]
        if ability == "mine":
            return [u for u in units if "mine" in u.defn.abilities and u.ship_module == "mining"]
        if ability == "module":
            return [u for u in units if "module" in u.defn.abilities]
        if ability == "dive":
            return [u for u in units if u.defn.submarine]
        if ability == "deliver_uranium":
            return [u for u in units if getattr(u, "uranium", 0)
                    or getattr(u, "order", "") == "take_uranium"]
        if ability == "knife":
            return [u for u in units if u.defn.knife is not None]
        if ability in ("remote", "detonate"):
            return [u for u in units if u.defn.remote_charge is not None]
        if ability == "sell_unit":
            return [u for u in units if u.defn.repairable and getattr(u, "parked", False)]
        if ability == "unload":
            return [u for u in units if u.defn.can_transport or u.defn.can_bomb
                    or getattr(u.defn, "ground_transport", False)
                    or getattr(u, "deck", None) is not None]
        return [u for u in units if u.defn.can_transport or u.defn.can_bomb]

    def _confirming(self, role: str, units) -> bool:
        """Is the SELL button of ``role`` waiting for its confirming click?"""
        c = self._confirm
        return (c is not None and c[0] == role and c[1] == tuple(sorted(u.id for u in units))
                and self.time < c[2])

    def _refresh_ability(self, b: ActionButton) -> None:
        """Label, state line, cooldown and enabled state of a command button."""
        world = self.game.world
        inp = self.game.input
        units = self._ability_units(b.role)
        b.count, b.progress, b.pips, b.cost, b.status = 0, None, None, 0, ""
        b.enabled, b.affordable, b.reason = bool(units), True, ""
        b.status_col = Theme.TEXT_DIM
        b.active = False
        if b.role in TARGET_ABILITIES and b.role != "salvo":
            b.active = inp.target_mode == b.role
        handler = getattr(self, f"_refresh_{b.role}", None)
        if handler is not None:
            handler(b, units)
            return
        hs = [world.ability_state(u.id).get("heli", {}) for u in units]
        modes = {h.get("mode") for h in hs}
        carrying = [u for u in units if u.has_cargo or getattr(u, "deck", None) is not None]
        if b.role == "mode":
            transport = modes == {"transport"}
            b.name = "TRANSPORT" if transport else ("BOMBER" if modes == {"bomber"} else "MIXED")
            b.glyph = "transport" if transport else "bomb"
            if transport:
                if carrying:
                    c0 = carrying[0]
                    if len(carrying) > 1:
                        b.status = f"{len(carrying)} LOADED"
                    elif c0.carried is not None:
                        b.status = c0.carried.defn.name
                    else:
                        b.status = f"{len(c0.passengers)}/{c0.troop_cap} TROOPS"
                    b.status_col = Theme.AMBER
                    b.reason = ("Unload the vehicle first" if c0.carried is not None
                                else "Unload the passengers first")
                else:
                    b.status = "EMPTY"
            else:
                bombs = sum(h.get("bombs", 0) for h in hs if h.get("mode") == "bomber")
                total = sum(h.get("max_bombs", 0) for h in hs if h.get("mode") == "bomber")
                b.pips = (bombs, total)
                b.status = f"BOMBS {bombs}/{total}"
                b.status_col = Theme.AMBER if bombs else Theme.BAD
            # the mode is switched on a heliport pad only (greyed while airborne)
            new = "bomber" if transport else "transport"
            checks = [world.can_set_heli_mode(u.id, new) for u in units if u.heli_mode != new]
            if units and checks and not any(ok for ok, _ in checks):
                b.enabled = False
                b.reason = b.reason or checks[0][1] or \
                    f"Land on a {self._bname(self.game.pid, 'heliport', 'Heliport')} to switch mode"
            return
        if b.role == "unload":
            b.name, b.glyph = "UNLOAD", "unload"
            b.enabled = bool(carrying)
            b.reason = "" if carrying else "Nothing on board"
            locked = [u for u in carrying if world.outpost_deployed(u)
                      and not world.outpost_extras(u)]
            if carrying and len(locked) == len(carrying):
                b.enabled = False
                b.reason = "Fold up the outpost first - the snipers stay inside while deployed"
            troops = sum(len(u.passengers) for u in carrying)
            decks = [u for u in carrying if getattr(u, "deck", None) is not None]
            if decks and len(decks) == len(carrying):
                # section 69: the tank on a Corvette's stern goes ashore at a shore
                b.status = (decks[0].deck.defn.name.upper() if len(decks) == 1
                            else f"{len(decks)} TANKS")
                b.status_col = Theme.AMBER
                if not any(world.boat_shore(u) is not None for u in decks):
                    b.enabled, b.reason = False, "Move the corvette to a shore"
                return
            if any(u.order == "unload" for u in units):
                b.status, b.status_col = "LANDING", Theme.AMBER
            elif troops and not any(u.carried is not None for u in carrying):
                b.status, b.status_col = f"{troops} TROOPS", Theme.AMBER
            else:
                b.status = "SET DOWN" if carrying else "EMPTY"
            return
        # rearm
        b.name, b.glyph = "RELOAD", "rearm"
        layers = [u for u in units if "mine" in u.defn.abilities]
        if layers and len(layers) == len(units):
            have, cap = sum(u.mines for u in layers), sum(u.mine_cap for u in layers)
            if layers[0].defn.land_mines:
                self._refresh_mine_reload(b, layers, have, cap)
                return
            b.status = f"MINES {have}/{cap}"
            b.status_col = Theme.GOOD if have == cap else (Theme.AMBER if have else Theme.BAD)
            docked = [u for u in layers if u.mines < data.MINE_STOCK and world.at_harbor(u)]
            need = [u for u in layers if u.mines < data.MINE_STOCK and not world.at_harbor(u)]
            if docked:
                b.status, b.status_col = "LOADING", Theme.AMBER
                b.progress = max(u.mine_rl for u in docked) / data.MINE_RELOAD_TIME
                if (world.players[self.game.pid].oil < data.MINE_RELOAD_COST
                        and all(u.mine_rl >= data.MINE_RELOAD_TIME - 1e-6 for u in docked)):
                    # section 69: a mine costs MINE_RELOAD_COST oil - waits without it
                    b.status, b.status_col = "NO OIL", Theme.BAD
            b.enabled = bool(need)
            b.reason = "" if need else ("Loading mines at the Main Dock" if docked
                                         else "All mines on board")
            return
        fliers = [u for u in units if u.is_air and not u.has_cargo and not u.carried]
        reloading = [u for u in fliers if u.rearm_state == "reloading"]
        if reloading:
            prog = max(u.reload for u in reloading)
            b.status, b.status_col = f"LOAD {int(prog * 100)}%", Theme.AMBER
            b.progress = prog
        elif any(u.order == "rearm" for u in fliers):
            b.status, b.status_col = "RETURNING", Theme.AMBER
        need = [u for u in fliers if u.order != "rearm" and not u.landed
                and u.needs_rearm(world)]
        b.enabled = bool(need)
        if not need:
            if not fliers:
                b.reason = "Nothing to reload"
            elif any(u.order == "rearm" or u.landed for u in fliers):
                b.reason = "Reloading"
            else:
                b.reason = "Ammunition and bombs full"
            if not b.status:
                b.status = "FULL" if fliers else "-"
        elif not b.status:
            gsh = any(u.defn.gunship is not None for u in fliers)
            b.status, b.status_col = ("TO AIRFIELD" if gsh else "TO HELIPORT"), Theme.TEXT_DIM

    def _refresh_salvo(self, b: ActionButton, units) -> None:
        world = self.game.world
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

    def _refresh_attack(self, b: ActionButton, units) -> None:
        b.name, b.glyph = "ATTACK", "attack"
        if units and all(u.kind == "unit" and u.role == "bulldozer" for u in units):
            b.name = "RAM"                  # a bulldozer's only "weapon" is its blade
        mobile = [u for u in units if u.kind == "unit"]
        if not units:
            b.reason = "Nothing armed selected"
            return
        if not mobile:
            b.status = "IN RANGE"
            return
        rams = [u for u in mobile if not u.weapons and u.defn.can_ram]
        bombers = [u for u in mobile if not u.weapons and not u.defn.can_ram]
        ammo = [u for u in mobile if u.ammo_max > 0]
        if len(rams) == len(mobile):
            b.status = "RAM"
            b.status_col = Theme.AMBER
        elif len(bombers) == len(mobile):
            bombs = sum(u.bombs for u in bombers)
            b.status = "BOMB RUN" if bombs else "NO BOMBS"
            b.status_col = Theme.AMBER if bombs else Theme.BAD
        elif ammo and len(ammo) == len(mobile):
            a, m = sum(u.ammo for u in ammo), sum(u.ammo_max for u in ammo)
            b.status = f"AMMO {a}/{m}"
            b.status_col = Theme.GOOD if a > m * 0.4 else (Theme.WARN if a else Theme.BAD)
        else:
            b.status = "TARGET"

    def _refresh_fortify(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.glyph = "fortify"
        states = [u.fortify_state for u in units]
        deployed = bool(states) and all(s in ("deploying", "fortified") for s in states)
        b.name = "UNDEPLOY" if deployed else "FORTIFY"
        switching = [world.ability_state(u.id).get("fortify", {}) for u in units
                     if u.fortify_state in ("deploying", "undeploying")]
        if switching:
            prog = min(s.get("progress", 0.0) for s in switching)
            what = "DEPLOY" if any(s.get("state") == "deploying" for s in switching) \
                else "UNDEPLOY"
            b.status, b.status_col = f"{what} {int(prog * 100)}%", Theme.AMBER
            b.progress = prog
        elif deployed:
            b.status, b.status_col = "FORTIFIED", Theme.GOOD
        elif any(s == "fortified" for s in states):
            b.status, b.status_col = "MIXED", Theme.AMBER
        else:
            b.status = "MOBILE"

    def _refresh_stop_fire(self, b: ActionButton, units) -> None:
        """STOP FIRING toggle (section 14): active (lit) while holding fire."""
        world = self.game.world
        b.name, b.glyph = "STOP FIRING", "stop_fire"
        on = [u for u in units if u.hold_fire]
        b.active = bool(units) and len(on) == len(units)
        paused = [u for u in on
                  if world.ability_state(u.id).get("hold_fire", {}).get("paused")]
        if b.active:
            b.status, b.status_col = ("PAUSED" if paused else "HOLDING"), Theme.WARN
        elif on:
            b.status, b.status_col = f"{len(on)}/{len(units)} HOLD", Theme.AMBER
        else:
            b.status, b.status_col = "FIRING", Theme.GOOD

    def _refresh_stance(self, b: ActionButton, units) -> None:
        """STANCE: cycles normal -> offense -> defense (shown in the status)."""
        b.name, b.glyph = "STANCE", "attack"
        vals = {u.stance for u in units}
        if len(vals) == 1:
            v = vals.pop()
            b.active = v != "normal"
            b.status = v.upper()
            b.status_col = {"offense": Theme.AMBER_GLOW, "defense": Theme.GOOD}.get(v, Theme.TEXT_DIM)
        else:
            b.active = True
            b.status, b.status_col = "MIXED", Theme.AMBER

    def _refresh_auto_attack(self, b: ActionButton, units) -> None:
        """AUTO ATTACK toggle of the gunship: lit while it also shoots on its way out."""
        b.name, b.glyph = "AUTO ATTACK", "attack"
        on = [u for u in units if u.gs_auto]
        b.active = bool(units) and len(on) == len(units)
        if b.active:
            b.status, b.status_col = "ON", Theme.GOOD
        elif on:
            b.status, b.status_col = f"{len(on)}/{len(units)} ON", Theme.AMBER
        else:
            b.status, b.status_col = "IN ZONE ONLY", Theme.WARN

    def _refresh_gun_run(self, b: ActionButton, units) -> None:
        self._refresh_run(b, units, "GUN RUN", "gun_run", sum(u.ammo for u in units),
                          sum(u.ammo_max for u in units), "guns")

    def _refresh_barrels(self, b: ActionButton, units) -> None:
        self._refresh_run(b, units, "BARRELS", "barrels", sum(u.bombs for u in units),
                          sum(u.bombs_max for u in units), "barrels")

    def _refresh_run(self, b: ActionButton, units, name: str, glyph: str, left: int, full: int,
                     kind: str) -> None:
        """GUN RUN / BARRELS of the Fire Bomber (section 89): what is left of the load."""
        b.name, b.glyph = name, glyph
        b.status = f"{left}/{full}"
        b.status_col = Theme.GOOD if left == full else (Theme.AMBER if left else Theme.BAD)
        if any(u.gs_run == kind for u in units):
            b.status, b.status_col = "ON THE RUN", Theme.AMBER

    def _refresh_paradrop(self, b: ActionButton, units) -> None:
        b.name, b.glyph = "PARADROP", "paradrop"
        n = sum(len(u.passengers) for u in units)
        b.status, b.status_col = f"{n} TROOPS", Theme.AMBER
        if any(u.order == "paradrop" for u in units):
            b.status = "FLYING"

    def _refresh_fire_on_sight(self, b: ActionButton, units) -> None:
        """FIRE ON SIGHT toggle of the sniper: lit while it fires on its own."""
        b.name, b.glyph = "FIRE ON SIGHT", "attack"
        on = [u for u in units if u.fire_on_sight]
        b.active = bool(units) and len(on) == len(units)
        if b.active:
            b.status, b.status_col = "ON", Theme.GOOD
        elif on:
            b.status, b.status_col = f"{len(on)}/{len(units)} ON", Theme.AMBER
        else:
            b.status, b.status_col = "OFF - HIDDEN", Theme.WARN

    def _designating(self, units) -> list:
        """The selected snipers that designate a target right now."""
        world = self.game.world
        return [u for u in units
                if world.ability_state(u.id).get("designate", {}).get("active")]

    def _refresh_designate(self, b: ActionButton, units) -> None:
        """DESIGNATE (section 14): a target mode; while every selected sniper
        designates a unit the same button clears the designation (LASER OFF)."""
        world = self.game.world
        live = self._designating(units)
        targeting = self.game.input.target_mode == "designate"
        b.glyph = "designate"
        if live and len(live) == len(units) and not targeting:
            b.name = "LASER OFF"
            b.active = True
            following = any(world.ability_state(u.id).get("designate", {}).get("following")
                            for u in live)
            b.status = "FOLLOWING" if following else "ON TARGET"
            b.status_col = Theme.AMBER_GLOW if following else Theme.BAD
            if units and all(u.auto_designate for u in units):
                b.status = "AUTO " + b.status
        else:
            b.name = "DESIGNATE"
            b.active = targeting
            if live:
                b.status, b.status_col = f"{len(live)}/{len(units)} ON", Theme.AMBER
            elif units and all(u.auto_designate for u in units):
                b.status, b.status_col = "AUTO READY", Theme.GOOD
            else:
                b.status, b.status_col = "READY", Theme.GOOD

    def _refresh_launch_designated(self, b: ActionButton, units) -> None:
        """TARGET DESIGNATED: homing missile at an own sniper's designation."""
        world = self.game.world
        b.name, b.glyph = "TARGET", "launch_designated"
        st = world.missile_state(units[0].id) if units else {}
        ds = st.get("designations") or []
        b.enabled = bool(st.get("can_launch_designated"))
        if b.enabled:
            b.status, b.status_col = "DESIGNATED", Theme.BAD
            if len(ds) > 1:
                b.count = len(ds)
        elif not ds:
            b.status, b.status_col = "NO LASER", Theme.TEXT_DIM
            b.reason = "No designated target - a sniper must DESIGNATE [D] an enemy unit"
        else:
            b.status, b.status_col = "DESIGNATED", Theme.TEXT_DIM
            b.reason = self._missile_reason(st.get("launch_reason", ""), st) or \
                "No missile ready"

    def _refresh_mark(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.name, b.glyph = "MARK", "mark"
        marks = [world.ability_state(u.id).get("mark", {}) for u in units]
        live = [m for m in marks if m.get("active")]
        if live:
            # marks stay (section 13): no countdown, a new mark replaces it
            b.status, b.status_col = "MARKED", Theme.AMBER
        else:
            b.status, b.status_col = "READY", Theme.GOOD

    def _refresh_clear_mark(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.name, b.glyph = "CLEAR MARK", "clear_mark"
        live = [u for u in units if world.mark_of(u.id) is not None]
        b.enabled = bool(live)
        if live:
            b.status, b.status_col = (f"{len(live)} MARKS" if len(live) > 1 else "MARKED",
                                      Theme.AMBER)
        else:
            b.status, b.reason = "NO MARK", "No artillery mark set"

    def _refresh_fire_mark(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.name, b.glyph = "FIRE AT MARK", "fire_mark"
        st = [world.ability_state(u.id).get("bombard", {}) for u in units]
        firing = [x for x in st if x.get("mark") is not None]
        can = [x for x in st if x.get("can")]
        b.count = len(can) if len(units) > 1 else 0
        b.enabled = bool(can) or bool(firing)
        if firing:
            b.active = True
            b.status, b.status_col = "FIRING", Theme.AMBER_GLOW
        elif can:
            b.status, b.status_col = "READY", Theme.GOOD
        else:
            reasons = [x.get("reason", "") for x in st if x.get("reason")]
            reason = reasons[0] if reasons else "No mark"
            b.reason = reason
            b.status = {"Fortify first": "FORTIFY", "Unfortify first": "UNFORTIFY",
                        "No mark": "NO MARK"}.get(
                reason, "OUT OF RANGE")
            b.status_col = Theme.BAD

    def _refresh_land(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.name, b.glyph = "LAND", "land"
        planes = [u for u in units if u.defn.gunship is not None]
        if planes and len(planes) == len(units):
            if any(u.gs_state in ("field_in", "field_final", "field_roll") for u in planes):
                b.status, b.status_col = "LANDING", Theme.AMBER
            elif all(u.gs_state == "field" for u in planes):
                b.status, b.status_col = "LANDED", Theme.GOOD
            else:
                b.status = "SET DOWN"
            return
        st = [world.ability_state(u.id).get("land", {}) for u in units]
        states = [s.get("state", "") for s in st]
        if st and all(s.get("landed") or s.get("field_down") for s in st) \
                and "reloading" not in states:
            b.status, b.status_col = "LANDED", Theme.GOOD
        elif any(s.get("field") and not s.get("field_down") for s in st):
            b.status, b.status_col = "LANDING", Theme.AMBER
        elif "reloading" in states:
            prog = max(u.reload for u in units if u.rearm_state == "reloading")
            b.status, b.status_col = f"RELOAD {int(prog * 100)}%", Theme.AMBER
            b.progress = prog
        elif "waiting" in states:
            qs = [s.get("queue_pos") for s in st if s.get("queue_pos") is not None]
            b.status = f"QUEUE #{min(qs) + 1}" if qs else "WAITING"
            b.status_col = Theme.AMBER
        elif "to_pad" in states:
            b.status, b.status_col = "TO PAD", Theme.AMBER
        elif "no_pad" in states:
            b.status, b.status_col = "NO PAD", Theme.BAD
        else:
            b.status = "SET DOWN"

    def _refresh_home(self, b: ActionButton, units) -> None:
        """RETURN HOME: to the airfield / a heliport, reload, repair and stay (section 97)."""
        b.name, b.glyph = "RETURN HOME", "home"
        going = [u for u in units if u.gs_state in ("return", "hold", "final") and u.gs_back is None
                 or u.gs_homebound or (u.order == "land" and u.rearm_state in ("to_pad", "waiting"))]
        there = [u for u in units if u.gs_state in ("parked", "refuel", "taxi_in", "rollin")
                 or (u.order == "land" and u.landed)]
        if units and len(there) == len(units):
            b.status, b.status_col = "AT BASE", Theme.GOOD
        elif going:
            b.status, b.status_col = "ON THE WAY", Theme.AMBER
        else:
            b.status = "AND STAY"

    def _refresh_shell(self, b: ActionButton, units) -> None:
        """SHELL: switches the Artillery between blast and long-range shells (section 35)."""
        b.name, b.glyph = "SHELL", "shell"
        longs = [u for u in units if u.shell == "long"]
        if units and len(longs) == len(units):
            b.active = True
            b.status, b.status_col = "LONG RANGE", Theme.AMBER_GLOW
        elif longs:
            b.status, b.status_col = f"{len(longs)}/{len(units)} LONG", Theme.AMBER
        else:
            b.status, b.status_col = "BLAST", Theme.GOOD

    def _refresh_td(self, b: ActionButton, units) -> None:
        world = self.game.world
        on = bool(units) and all(u.td for u in units)
        b.name, b.glyph = "TANK KILLER" if on else "GUN MODE", "salvo"
        b.name = "ROCKETS" if on else "CHIN GUN"
        if on:
            ammo = sum(u.ammo for u in units)
            total = sum(u.ammo_max for u in units)
            b.pips = (ammo, total)
            b.status = f"ROCKETS {ammo}/{total}"
            b.status_col = Theme.AMBER if ammo else Theme.BAD
        else:
            b.status = "10 ROCKETS"
        new = not on
        checks = [world.can_td_mode(u.id, new) for u in units if u.td != new]
        if units and checks and not any(ok for ok, _ in checks):
            b.enabled = False
            b.reason = checks[0][1] or "Cannot switch mode"

    def _refresh_scanner(self, b: ActionButton, units) -> None:
        b.name, b.glyph = "SCANNER", "scanner"
        count = sum(u.scanners for u in units)
        total = sum(u.scanner_max(self.game.world) for u in units)
        b.active = self.game.input.target_mode == "scanner"
        if any(u.order == "drop_scanner" for u in units):
            b.status, b.status_col = "DROPPING", Theme.AMBER
        elif count:
            b.status, b.status_col = f"BOX {count}/{total}", Theme.GOOD
        else:
            b.status, b.status_col = "EMPTY", Theme.BAD
        if not count:
            b.enabled = False
            b.reason = f"Land on a {self._bname(self.game.pid, 'heliport', 'Heliport')} " \
                       "to load a scanner box"

    def _refresh_repair(self, b: ActionButton, units) -> None:
        b.name, b.glyph = "REPAIR", "repair"
        if units and all(u.role == "bulldozer" for u in units):
            b.name = "FIX"                  # short: three commands share the compact header
        busy = [u for u in units if u.order in ("repair_building", "field_repair")]
        if any(u.fix_state == "repairing" for u in busy):
            b.status, b.status_col = "REPAIRING", Theme.GOOD
        elif busy:
            b.status, b.status_col = "MOVING", Theme.AMBER
        else:
            b.status = "TARGET"

    def _refresh_patrol(self, b: ActionButton, units) -> None:
        inp = self.game.input
        b.name, b.glyph = "PATROL", "patrol"
        n = len(inp.patrol_points) if inp.target_mode == "patrol" else 0
        if n:
            b.status, b.status_col = f"{n} POINT{'S' if n != 1 else ''}", Theme.AMBER
        elif any(u.order == "patrol" for u in units):
            b.status, b.status_col = "PATROLLING", Theme.GOOD
        else:
            b.status = "TARGET"

    def _refresh_sabotage(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.name, b.glyph = "SABOTAGE", "sabotage"
        st = [world.ability_state(u.id).get("sabotage", {}) for u in units]
        planting = [s for s in st if s.get("planting")]
        if planting:
            prog = max(s.get("progress", 0.0) for s in planting)
            b.status, b.status_col = f"PLANT {int(prog * 100)}%", Theme.WARN
            b.progress = prog
        elif any(s.get("target") is not None for s in st):
            b.status, b.status_col = "MOVING", Theme.AMBER
        else:
            b.status = "TARGET"

    def _refresh_tanker(self, b: ActionButton, units) -> None:
        """TANKER / BUILD MODE toggle of the bulldozer (section 23)."""
        b.glyph = "unload"
        tank = [u for u in units if u.tanker]
        b.name = "BUILD" if tank and len(tank) == len(units) else "TANK"
        b.active = bool(tank) and len(tank) == len(units)
        if tank:
            cargo = sum(u.cargo for u in tank)
            b.status, b.status_col = f"{int(cargo)}/{data.TANKER_CAPACITY * len(tank)} OIL", Theme.AMBER
            full = [u for u in tank if u.cargo > 1e-6]
            b.enabled = len(full) == 0 or len(tank) != len(units)
            if not b.enabled:
                b.reason = "Unload the oil at a refinery first"
        else:
            b.status, b.status_col = "200 OIL", Theme.TEXT_DIM

    def _refresh_smoke(self, b: ActionButton, units) -> None:
        """SMOKE (section 118): the Bastion Tank puts a smoke cloud around itself."""
        b.glyph, b.name = "smoke", "SMOKE"
        ready = [u for u in units if self.game.world.can_smoke(u)[0]]
        if ready:
            b.status, b.status_col = "READY", Theme.GOOD
        elif units:
            u = min(units, key=lambda e: e.smoke_cd)
            b.enabled, b.reason = False, self.game.world.can_smoke(u)[1]
            b.status, b.status_col = f"{math.ceil(u.smoke_cd)} S", Theme.AMBER
            b.progress = 1.0 - u.smoke_cd / u.defn.smoke.reload

    def _refresh_mine_reload(self, b: ActionButton, layers, have: int, cap: int) -> None:
        """RELOAD of Minelayers (section 132): at a repair station."""
        b.status = f"MINES {have}/{cap}"
        b.status_col = Theme.GOOD if have == cap else (Theme.AMBER if have else Theme.BAD)
        need = [u for u in layers if u.wants_land_mines]
        on_pad = [u for u in need if u.parked]
        if on_pad:
            b.progress = max(u.mine_rl for u in on_pad) / data.LAND_MINE_RELOAD_TIME
            if all(u.repair_state == "no_oil" for u in on_pad):
                b.status, b.status_col = "NO OIL", Theme.BAD
        b.enabled = len(need) > len(on_pad)
        b.reason = "" if b.enabled else ("Loading mines" if on_pad else "All mines on board")

    def _refresh_mine(self, b: ActionButton, units) -> None:
        """MINE: the Corvette lays a sea mine where it floats (section 51), the Minelayer a
        land mine where it stands (section 132)."""
        world = self.game.world
        b.glyph, b.name = "mine", "LAY MINE"
        have = sum(u.mines for u in units)
        b.status = f"{have}/{max(1, sum(u.mine_cap for u in units))} MINES"
        b.status_col = Theme.GOOD if have else Theme.BAD
        b.enabled, b.reason = False, "Needs the Sea Mines upgrade"
        for u in units:
            ok, reason = world.can_lay_mine(u)
            if ok:
                b.enabled, b.reason = True, ""
                break
            b.reason = reason
        cd = max((u.mine_cd for u in units), default=0.0)
        if cd > 0.0 and units:
            b.progress = 1.0 - min(1.0, cd / (data.LAND_MINE_COOLDOWN if units[0].defn.land_mines
                                              else data.MINE_COOLDOWN))

    def _refresh_dive(self, b: ActionButton, units) -> None:
        """DIVE / SURFACE of the U-Boat (section 51); both take 2 s."""
        b.glyph = "dive"
        down = [u for u in units if u.sub_state in ("sub", "diving")]
        b.active = bool(units) and len(down) == len(units)
        b.name = "SURFACE" if b.active else "DIVE"
        names = {"sub": "SUBMERGED", "surfacing": "SURFACING", "surf": "SURFACED",
                 "diving": "DIVING"}
        sts = {u.sub_state for u in units}
        b.status = names[next(iter(sts))] if len(sts) == 1 else "MIXED"
        b.status_col = Theme.GOOD if b.active else Theme.AMBER
        if units and all(u.sub_state in ("surfacing", "diving") for u in units):
            b.enabled, b.reason = False, "Wait for it to finish (2 s)"

    def _refresh_shipmode(self, b: ActionButton, units) -> None:
        """TANKER / CONSTRUCTOR toggle of the support ship (sections 45, 69)."""
        b.glyph = "transport"
        mixed = [u for u in units if u.tank_mode == "mixed"]
        b.active = bool(units) and len(mixed) == len(units)
        b.name = "CONSTRUCTOR" if b.active else "TANKER"
        oil = sum(u.cargo for u in units)
        if b.active:
            b.status = f"CRANE  {int(oil)} OIL" if oil > 1e-6 else "CRANE"
        else:
            b.status = f"{int(oil)}/{int(sum(u.tank_capacity for u in units))} OIL"
        b.status_col = Theme.AMBER if oil > 1e-6 else Theme.TEXT_DIM
        if units and not b.active and any(u.cargo > u.defn.mixed_capacity + 1e-6 for u in units):
            b.enabled, b.reason = False, "Unload the oil first (Constructor mode carries none)"
        world = self.game.world
        if units and not any(world.at_harbor(u) for u in units):
            b.enabled, b.reason = False, "Change the mode at a Main Dock"

    def _refresh_module(self, b: ActionButton, units) -> None:
        """MINING / AUXILIARY module of the Corvette (section 69)."""
        aux = [u for u in units if u.ship_module == "aux"]
        b.active = bool(units) and len(aux) == len(units)
        b.name = "AUXILIARY" if b.active else "MINING"
        b.glyph = "transport" if b.active else "mine"
        decks = [u.deck for u in units if u.deck is not None]
        if b.active:
            b.status = (decks[0].defn.name.upper() if len(decks) == 1 and len(units) == 1
                        else f"{len(decks)}/{len(units)} TANKS" if decks else "DECK EMPTY")
        else:
            b.status = f"{sum(u.mines for u in units)} MINES"
        b.status_col = Theme.AMBER if decks else Theme.TEXT_DIM
        if b.active and decks:
            b.enabled, b.reason = False, "Unload the tank first"
        world = self.game.world
        if units and not any(world.at_harbor(u) for u in units):
            b.enabled, b.reason = False, "Change the module at a Main Dock"
    def _refresh_deliver_uranium(self, b: ActionButton, units) -> None:
        """DELIVER URANIUM (section 46): carriers bring their load to the
        nearest own main building / power plant; the loading progress of a
        bulldozer at the plant / a crate shows as a bar."""
        world = self.game.world
        b.name, b.glyph = "DELIVER URANIUM", "uranium"
        carriers = [u for u in units if getattr(u, "uranium", 0)]
        loading = [world.ability_state(u.id).get("uranium", {}).get("loading")
                   for u in units if not getattr(u, "uranium", 0)]
        loading = [x for x in loading if x is not None]
        b.enabled = bool(carriers)
        if carriers:
            if any(u.order == "deliver_uranium" for u in carriers):
                b.status, b.status_col = "DELIVERING", Theme.AMBER
            else:
                b.status, b.status_col = f"{len(carriers)} LOADED" if len(carriers) > 1 \
                    else "LOADED", Theme.GOOD
            if all(world.uranium_target(u) is None for u in carriers):
                b.enabled = False
                b.reason = f"Needs a {self._bname(self.game.pid, 'main_building', 'main building')} or power plant"
        elif loading:
            prog = max(loading)
            b.progress = prog
            b.status, b.status_col = f"LOADING {int(prog * 100)}%", Theme.AMBER
            b.reason = "Loading the uranium"
        else:
            b.status, b.reason = "TO THE PLANT", "Driving to the uranium"

    def _refresh_dig(self, b: ActionButton, units) -> None:
        """DIG IN / CLIMB OUT toggle of the Sand Mutant (section 21)."""
        b.glyph = "fortify"
        busy = [u for u in units if u.dig_state in ("digging", "undigging")]
        dug = [u for u in units if u.dig_state in ("dug", "digging")]
        b.name = "DIG IN" if len(dug) < len(units) else "CLIMB OUT"
        b.active = bool(units) and len(dug) == len(units)
        if busy:
            b.status, b.status_col = "DIGGING", Theme.AMBER
        elif b.active:
            b.status, b.status_col = "DUG IN", Theme.GOOD
        else:
            b.status = "SAND / DIRT"

    def _refresh_knife(self, b: ActionButton, units) -> None:
        """KNIFE RUSH: kills up to 5 soldiers in a row, 30 s to recharge."""
        b.name, b.glyph = "KNIFE", "attack"
        ready = [u for u in units if u.knife_cd <= 0.0 and u.order != "knife"]
        if any(u.order == "knife" for u in units):
            b.status, b.status_col = "RUSHING", Theme.WARN
            b.active = True
        elif ready:
            b.status, b.status_col = "READY", Theme.GOOD
        else:
            left = min((u.knife_cd for u in units), default=0.0)
            cd = units[0].defn.knife.cooldown if units else 30.0
            b.progress = max(0.0, min(1.0, 1.0 - left / cd))
            b.status, b.status_col = f"{int(left + 0.99)} s", Theme.TEXT_DIM
            b.enabled, b.reason = False, "Knife is recharging"

    def _refresh_remote(self, b: ActionButton, units) -> None:
        """REMOTE CHARGE: a target mode on any ground vehicle (own or enemy)."""
        b.name, b.glyph = "REMOTE CHARGE", "sabotage"
        if any(u.remote_id is not None for u in units):
            b.status, b.status_col = "SET", Theme.AMBER
        else:
            b.status = "TARGET"

    def _refresh_detonate(self, b: ActionButton, units) -> None:
        """DETONATE: set off the remote charge (within sniper range)."""
        world = self.game.world
        b.name, b.glyph = "DETONATE", "sabotage"
        rem = [u for u in units if u.remote_id is not None]
        if not rem:
            b.enabled, b.reason = False, "No remote charge set"
            b.status = "NO CHARGE"
            return
        near = [r for r in world.remote_charges_of(units[0].owner) if r["in_range"]
                and any(r["mutant"] == u.id for u in rem)]
        if near:
            b.status, b.status_col = "IN RANGE", Theme.GOOD
        else:
            b.status, b.status_col = "OUT OF RANGE", Theme.WARN
            b.enabled, b.reason = False, "Out of range - move closer"

    def _refresh_sell_unit(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.glyph = "sell"
        ok = [u for u in units if world.can_sell_unit(u.id)[0]]
        value = sum(world.unit_sell_value(u.id) for u in ok)
        confirm = bool(ok) and self._confirming("sell_unit", ok)
        b.name = "CONFIRM?" if confirm else "SELL"
        b.active = confirm
        b.status, b.status_col = f"+{value} OIL", Theme.GOOD
        b.enabled = bool(ok)
        if not ok:
            b.reason = world.can_sell_unit(units[0].id)[1] if units else "Nothing to sell"

    def _refresh_sell(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.glyph = "sell"
        if not units:
            b.name = "SELL"
            return
        st = world.ability_state(units[0].id).get("sell", {})
        confirm = bool(st.get("can")) and self._confirming("sell", units)
        site = (not units[0].complete and units[0].build_progress <= 0.0)
        b.name = "CONFIRM?" if confirm else ("CANCEL" if site else "SELL")
        b.active = confirm
        # everything the sale credits: the building plus its refunded queue /
        # research / bought missile (the tooltip itemises it)
        total = int(st.get("value", 0)) + int(st.get("refund", 0))
        b.status, b.status_col = f"+{total} OIL", Theme.GOOD
        b.enabled = bool(st.get("can"))
        b.reason = st.get("reason", "")

    def _refresh_power(self, b: ActionButton, units) -> None:
        b.glyph = "power"
        if not units:
            b.name = "DISABLE"
            return
        bld = units[0]
        if bld.enabled:
            b.name = "DISABLE"
            b.status, b.status_col = f"ON  {bld.defn.power} EN", Theme.TEXT_DIM
        else:
            b.name = "ENABLE"
            b.status, b.status_col = "OFF", Theme.BAD

    def _refresh_evacuate(self, b: ActionButton, units) -> None:
        """EVACUATE: the garrison of a fortified ruin gets out (section 22)."""
        b.name, b.glyph = "EVACUATE", "unload"
        if units:
            n = len(units[0].passengers)
            b.status, b.status_col = f"{n}/{units[0].defn.garrison} INSIDE", Theme.TEXT_DIM
            b.enabled = n > 0
        else:
            b.enabled = False

    def _refresh_detect(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.name, b.glyph = "DETECTOR", "recon"
        if not units:
            return
        st = world.ability_state(units[0].id).get("detect", {})
        b.enabled = bool(st.get("ready"))
        b.reason = st.get("reason", "")
        cd, total = float(st.get("cooldown", 0.0)), float(st.get("total", 0.0)) or 1.0
        if b.enabled:
            b.status, b.status_col = "READY", Theme.GOOD
        elif cd > 0:
            b.status, b.status_col = f"{int(math.ceil(cd))} s", Theme.AMBER
            b.progress = max(0.0, min(1.0, 1.0 - cd / total))
        else:
            b.status, b.status_col = (b.reason or "OFFLINE").upper(), Theme.BAD

    def _refresh_recon(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.name, b.glyph = "RECON", "recon"
        if not units:
            return
        st = world.ability_state(units[0].id).get("recon", {})
        b.enabled = bool(st.get("ready"))
        b.reason = st.get("reason", "")
        cd, total = float(st.get("cooldown", 0.0)), float(st.get("total", 0.0)) or 1.0
        if b.enabled:
            b.status, b.status_col = "READY", Theme.GOOD
        elif cd > 0:
            b.status, b.status_col = f"{int(math.ceil(cd))} s", Theme.AMBER
            b.progress = max(0.0, min(1.0, 1.0 - cd / total))
        else:
            b.status, b.status_col = (b.reason or "OFFLINE").upper(), Theme.BAD

    def _refresh_buy_missile(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.name, b.glyph = "BUY MISSILE", "missile"
        st = world.missile_state(units[0].id) if units else {}
        if not st:
            b.enabled, b.reason = False, "No launcher selected"
            return
        b.cost = int(st.get("cost", 0))
        b.enabled = bool(st.get("can_buy"))
        b.reason = self._missile_reason(st.get("buy_reason", ""), st)
        if st.get("loading"):
            b.status, b.status_col = f"LOAD {int(st.get('progress', 0.0) * 100)}%", Theme.AMBER
            b.progress = float(st.get("progress", 0.0))
            if st.get("halted"):
                b.status, b.status_col = "HALTED", Theme.BAD
        elif st.get("ready"):
            b.status, b.status_col = "LOADED", Theme.GOOD
        else:
            b.affordable = self.game.world.players[self.game.pid].oil >= b.cost
            b.status = f"{b.cost} OIL"
            b.status_col = Theme.AMBER if b.affordable else Theme.BAD

    @staticmethod
    def _missile_reason(reason: str, st: dict) -> str:
        """Player-facing wording of a missile refusal from the simulation."""
        if reason.startswith("Needs"):
            return f"Not enough oil ({int(st.get('cost', 0))} needed)"
        if reason.startswith("Loading"):
            return (f"A missile is loading ({format_clock(st.get('left', 0.0))} left)"
                    + (" - halted" if st.get("halted") else ""))
        if reason == "Missile ready":
            return "A missile is already loaded - launch it first"
        return reason

    def _refresh_launch(self, b: ActionButton, units) -> None:
        world = self.game.world
        b.name, b.glyph = "LAUNCH", "launch"
        st = world.missile_state(units[0].id) if units else {}
        if not st:
            b.enabled, b.reason = False, "No launcher selected"
            return
        b.enabled = bool(st.get("can_launch"))
        b.reason = self._missile_reason(st.get("launch_reason", ""), st)
        b.active = self.game.input.target_mode == "launch"
        if st.get("ready"):
            b.status, b.status_col = "READY", Theme.GOOD
        elif st.get("loading"):
            b.status = format_clock(st.get("left", 0.0))
            b.status_col = Theme.BAD if st.get("halted") else Theme.AMBER
            b.progress = float(st.get("progress", 0.0))
        elif st.get("in_flight"):
            b.status, b.status_col = "IN FLIGHT", Theme.AMBER_GLOW
        else:
            b.status, b.status_col = "NO MISSILE", Theme.TEXT_DIM

    def _click_ability(self, b: ActionButton, button: int) -> None:
        game = self.game
        world = game.world
        inp = game.input
        snd = getattr(game, "sound", None)
        units = self._ability_units(b.role)
        self._refresh_ability(b)
        if button == 3:
            if b.role == "designate":
                # right-click: cancel the target mode and switch AUTO DESIGNATE (a
                # sniper / Recon Outpost designates enemies in reach by itself) on / off
                if inp.target_mode == b.role:
                    inp.cancel_target_mode()
                if units:
                    on = not all(u.auto_designate for u in units)
                    world.cmd_auto_designate([u.id for u in units], on)
                    self.notify("Auto designate " + ("ON" if on else "OFF"), "info")
                    if snd:
                        snd.play("click", 0.6)
            elif b.role in TARGET_ABILITIES and inp.target_mode == b.role:
                inp.cancel_target_mode()
            elif b.role in ("sell", "sell_unit"):
                self._confirm = None
            elif b.role == "buy_missile" and units:
                # right-click cancels a loading missile (full refund)
                if world.cmd_cancel_missile(units[0].id) and snd:
                    snd.play("click", 0.6)
            return
        if not units:
            return

        def refuse(msg: str) -> None:
            self.notify(msg, "warn")
            if snd:
                snd.play("error")

        live = self._designating(units) if b.role == "designate" else []
        if b.role == "designate" and live and len(live) == len(units) \
                and inp.target_mode != "designate":
            # the same button again: LASER OFF
            for u in live:
                world.cmd_clear_designation(u.id)
        elif b.role in TARGET_ABILITIES:
            if inp.target_mode == b.role:
                inp.cancel_target_mode()
            elif not inp.begin_target(b.role):
                if b.role not in ("recon", "launch"):   # these explain themselves
                    refuse(b.reason or {"salvo": "Salvo not ready"}.get(b.role, "Not available"))
                elif snd:
                    snd.play("error")
                return
        elif b.role == "mode":
            ids = [u.id for u in units]
            new = "bomber" if all(u.heli_mode == "transport" for u in units) else "transport"
            ok = [i for i in ids if world.can_set_heli_mode(i, new)[0]]
            if not ok:
                refuse(world.can_set_heli_mode(ids[0], new)[1] or "Cannot switch mode")
                return
            world.cmd_set_heli_mode(ok, new)
        elif b.role == "td":
            ids = [u.id for u in units]
            new = not all(u.td for u in units)
            ok = [i for i in ids if world.can_td_mode(i, new)[0]]
            if not ok:
                refuse(world.can_td_mode(ids[0], new)[1] or "Cannot switch mode")
                return
            world.cmd_td_mode(ok, new)
        elif b.role == "unload":
            carrying = [u for u in units if u.has_cargo]
            if not carrying:
                refuse(b.reason or "Nothing on board")
                return
            for u in [u for u in units if getattr(u, "deck", None) is not None]:
                world.cmd_unload_here([u.id])       # a Corvette's tank (section 69)
            for u in carrying:
                if getattr(u.defn, "boat_transport", False):
                    # a transport boat unloads only at a shore (section 52)
                    world.cmd_unload_here([u.id])
                    continue
                # a Patrol Jeep lets them out where it is; an Atlas lands there
                world.cmd_unload([u.id], u.x, u.y)
        elif b.role == "fire_mark":
            ok = [u.id for u in units if world.artillery_can_fire_at_mark(u.id)[0]]
            if not ok:
                refuse(b.reason or "Cannot fire at a mark")
                return
            world.cmd_fire_at_mark(ok)
        elif b.role == "clear_mark":
            live = [u.id for u in units if world.mark_of(u.id) is not None]
            if not live:
                refuse("No artillery mark set")
                return
            for i in live:
                world.cmd_clear_mark(i)
        elif b.role == "rearm":
            if not b.enabled:
                refuse(b.reason or "Not available")
                return
            world.cmd_rearm([u.id for u in units], back=True)    # (ships: cmd_mine_reload)
        elif b.role == "home":
            world.cmd_land([u.id for u in units])
        elif b.role == "fortify":
            deployed = all(u.fortify_state in ("deploying", "fortified") for u in units)
            world.cmd_fortify([u.id for u in units], not deployed)
        elif b.role == "smoke":
            if not b.enabled or not world.cmd_smoke([u.id for u in units]):
                refuse(b.reason or "No smoke now")
                return
        elif b.role == "mine":
            if not b.enabled or not world.cmd_lay_mine([u.id for u in units]):
                refuse(b.reason or "Cannot lay a mine now")
                return
        elif b.role == "dive":
            if not b.enabled or not world.cmd_dive([u.id for u in units]):
                refuse(b.reason or "Cannot change now")
                return
        elif b.role == "shipmode":
            mixed = all(u.tank_mode == "mixed" for u in units)
            if not world.cmd_tank_mode([u.id for u in units], "transport" if mixed else "mixed"):
                refuse(b.reason or "Cannot change the mode now")
        elif b.role == "module":
            aux = all(u.ship_module == "aux" for u in units)
            if not world.cmd_ship_module([u.id for u in units], "mining" if aux else "aux"):
                refuse(b.reason or "Cannot change the module now")
        elif b.role == "deliver_uranium":
            ids = [u.id for u in units if getattr(u, "uranium", 0)]
            if not b.enabled or not ids or not world.cmd_deliver_uranium(ids):
                refuse(b.reason or "Not carrying uranium")
                return
        elif b.role == "tanker":
            on = not all(u.tanker for u in units)
            if not world.cmd_tanker([u.id for u in units], on):
                refuse(b.reason or "Cannot change the mode now")
                return
        elif b.role == "dig":
            dug = all(u.dig_state in ("dug", "digging") for u in units)
            if not world.cmd_dig([u.id for u in units], not dug):
                refuse("Needs sand or dirt" if not dug else "Already climbing out")
                return
        elif b.role == "knife":
            if not b.enabled or not world.cmd_knife([u.id for u in units]):
                refuse(b.reason or "No soldiers nearby")
                return
        elif b.role == "detonate":
            if not b.enabled or not world.cmd_detonate([u.id for u in units]):
                refuse(b.reason or "Out of range - move closer")
                return
        elif b.role == "stance":
            vals = {u.stance for u in units}
            nxt = None if len(vals) == 1 else "normal"       # one value: cycle; mixed: reset
            world.cmd_stance([u.id for u in units], nxt)
            new = {u.stance for u in units}
            self.notify({"offense": "Offense: units chase enemies far longer",
                         "defense": "Defense: units hold their post",
                         "normal": "Normal stance"}.get(new.pop() if len(new) == 1 else "normal", ""))
        elif b.role == "auto_attack":
            on = not all(u.gs_auto for u in units)
            world.cmd_gunship_auto([u.id for u in units], on)
            self.notify("Auto attack: it also shoots on its way out" if on else
                        "Auto attack off: it opens fire in the battle zone", "info")
        elif b.role == "fire_on_sight":
            on = not all(u.fire_on_sight for u in units)
            world.cmd_fire_on_sight([u.id for u in units], on)
            self.notify("Fire on sight" if on else "Holding fire until ordered - stays hidden",
                        "info")
        elif b.role == "shell":
            new = "blast" if all(u.shell == "long" for u in units) else "long"
            world.cmd_set_shell([u.id for u in units], new)
            self.notify("Long-range shells: +50% range, 15% less damage, no blast"
                        if new == "long" else "Blast shells: +15% blast damage, +10% blast radius", "info")
        elif b.role == "stop_fire":
            on = not all(u.hold_fire for u in units)
            world.cmd_hold_fire([u.id for u in units], on)
            self.notify("Holding fire" if on else "Fire at will", "info")
        elif b.role == "launch_designated":
            if not b.enabled:
                refuse(b.reason or "No designated target")
                return
            world.cmd_launch_at_designation(units[0].id)
        elif b.role == "power":
            bld = units[0]
            world.cmd_set_enabled(bld.id, not bld.enabled)
        elif b.role == "detect":
            if not world.cmd_detect(units[0].id):
                refuse(b.reason or "Not ready")
                return
        elif b.role == "evacuate":
            if not world.cmd_evacuate(units[0].id):
                refuse("Nobody inside")
                return
        elif b.role == "buy_missile":
            if not b.enabled:
                refuse(b.reason or "Cannot buy a missile")
                return
            world.cmd_buy_missile(units[0].id)
        elif b.role in ("sell", "sell_unit"):
            if not b.enabled:
                refuse(b.reason or "Cannot sell")
                return
            sellable = units if b.role == "sell" else \
                [u for u in units if world.can_sell_unit(u.id)[0]]
            if not self._confirming(b.role, sellable):
                # first click: the button asks for a confirming second click
                self._confirm = (b.role, tuple(sorted(u.id for u in sellable)),
                                 self.time + data.SELL_CONFIRM_TIME)
            else:
                self._confirm = None
                for u in sellable:
                    if b.role == "sell":
                        world.cmd_sell(u.id)
                    else:
                        world.cmd_sell_unit(u.id)
            self._refresh_ability(b)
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
        if b.kind == "research":
            bld = self._subj
            if button == 3:
                if b.state == "active":
                    world.cmd_cancel_research(bld.id)
                    if snd:
                        snd.play("click", 0.6)
                return
            if b.state == "available":
                world.cmd_research(bld.id, b.role)      # refusals come as events
                if snd:
                    snd.play("click", 0.6)
            else:
                self.notify({"active": "Researching - right-click to cancel",
                             "done": "Already researched"}.get(b.state, b.reason
                                                               or "Not available"),
                            "info" if b.state in ("active", "done") else "warn")
                if snd and b.state in ("locked", "busy"):
                    snd.play("error")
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
            n = data.QUEUE_BATCH if shift else 1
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
            if mods & pygame.KMOD_ALT:
                return False
            if mods & pygame.KMOD_CTRL:
                return self._ctrl_build_key(ev.key)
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
                inp = self.game.input
                if ev.button == 1 and inp.target_mode in MINIMAP_TARGET_MODES:
                    # area targets (recon, attack-move, mark, scanner, salvo)
                    inp.apply_target(wx, wy, minimap=True, keep=shift)
                elif ev.button == 1:
                    self._minimap_drag = True
                    self.game.camera.center_on(wx, wy)
                elif ev.button == 3 and inp.target_mode:
                    inp.cancel_target_mode()
                elif ev.button == 3:
                    inp.command_at(wx, wy, force_move=self.game.app.ctrl_held(), minimap=True)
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

    def _ctrl_build_key(self, key: int) -> bool:
        """Ctrl + a build-menu hotkey: choose (or switch to) that building
        while queueing placements with Ctrl held (E2).  Any other Ctrl key -
        Ctrl+digit control groups in particular - is left to the input."""
        if key not in BUTTON_KEYS:
            return False
        self._refresh_buttons()
        idx = BUTTON_KEYS.index(key)
        for b in self.buttons:
            if b.index == idx and b.kind == "build":
                if not b.active:              # the same key again keeps placing
                    self._click_button(b, 1, False)
                return True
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

    def notifications_pos(self, view_rect: pygame.Rect, banner=False) -> Tuple[int, int]:
        """Top-left corner of the message stack: just below the storm banner
        while a storm warning or storm is on (the banner and long messages
        such as the storm-start one would overlap otherwise), else the
        top-left corner of the view.  ``banner``: :meth:`storm_banner`'s
        result when the caller has it."""
        if banner is False:
            banner = self.storm_banner(view_rect)
        y = view_rect.y + 10 if banner is None else banner[0].bottom + 6
        return view_rect.x + 12, y

    def draw_notifications(self, surf: pygame.Surface, view_rect: pygame.Rect) -> None:
        banner = self.storm_banner(view_rect)
        self.notifications.draw(surf, *self.notifications_pos(view_rect, banner))
        if banner is not None:
            self._draw_storm_banner(surf, banner)
        if self.time < self.missile_alert_until and int(self.time * 3) % 3 != 2:
            # an enemy cruise missile is in the air: a flashing banner, top centre
            img = text("MISSILE LAUNCH DETECTED", 22, Theme.BAD, bold=True, shadow=True)
            band = pygame.Rect(0, 0, img.get_width() + 36, img.get_height() + 12)
            band.center = (view_rect.centerx, view_rect.y + int(view_rect.h * 0.24))
            surf.blit(_overlay(band.size, (20, 4, 2, 170)), band.topleft)
            pygame.draw.rect(surf, Theme.BAD, band, 2)
            surf.blit(img, img.get_rect(center=band.center))

    def storm_banner(self, view_rect: pygame.Rect):
        """``(band, label, size, colour)`` of the storm banner, top centre:
        "SANDSTORM 1:43" while it rages, "SANDSTORM IN 0:25" during the
        warning (section 27); None in clear weather.  The band is returned
        during the warning's off-flash too (the message stack below it must
        not jump), the drawing skips it."""
        info = self.storm_info()
        state = info["state"]
        if state == "storm":
            label = f"SANDSTORM  {_mmss(info['remaining'])}"
            size, col = 20, STORM_COL
        elif state == "warning" and info.get("eta") is not None:
            label = f"SANDSTORM IN {_mmss(info['eta'])}"
            size, col = 16, STORM_COL
        else:
            return None
        img = text(label, size, col, bold=True, shadow=True)
        band = pygame.Rect(0, 0, img.get_width() + 30, img.get_height() + 8)
        band.midtop = (view_rect.centerx, view_rect.y + 8)
        return band, label, size, col

    def _draw_storm_banner(self, surf: pygame.Surface, banner) -> None:
        """Draw :meth:`storm_banner`'s band (the warning flashes)."""
        band, label, size, col = banner
        if label.startswith("SANDSTORM IN") and int(self.time * 2) % 2:
            return
        img = text(label, size, col, bold=True, shadow=True)
        surf.blit(_overlay(band.size, STORM_BG), band.topleft)
        pygame.draw.rect(surf, col, band, 1)
        surf.blit(img, img.get_rect(center=band.center))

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
                cost = f"Cost: {b.cost} oil" + (" per segment" if getattr(d, "wall", False)
                                                 else "")
                lines.append((cost, Theme.AMBER if b.affordable else Theme.BAD))
                if self._crane_menu() and d.water_mode in ("shore", "partial", "dual"):
                    # section 72: what the support ship's crane does with it
                    note = {"shore": "Crane: built from the water next to the shore",
                            "partial": f"Crane: from the water next to it; {d.naval_cost} oil "
                                       "partly in the water",
                            "dual": "Crane: built in the water"}[d.water_mode]
                    lines.append((note, Theme.TEXT_DIM))
                pw = f"+{d.power}" if d.power > 0 else str(d.power)
                lines.append((f"Energy: {pw}  |  Size: {d.footprint[0]}x{d.footprint[1]}", Theme.TEXT_DIM))
                lines.append((d.description, Theme.TEXT))
                if not b.enabled:
                    lines.append((b.reason, Theme.BAD))
                elif not b.affordable:
                    lines.append(("Insufficient oil", Theme.BAD))
                elif getattr(d, "wall", False):
                    lines.append((f"Click or [{b.hotkey_name}], then press and drag a line on "
                                  "the map (Shift: keep drawing)", Theme.TEXT_DIM))
                    lines.append(("Ctrl+drag: add to build queue", Theme.TEXT_DIM))
                else:
                    lines.append((f"Click or [{b.hotkey_name}], then place on the map", Theme.TEXT_DIM))
                    lines.append(("Ctrl+click: add to build queue", Theme.TEXT_DIM))
            elif b.kind == "train":
                d = data.unit_def(b.faction, b.role)
                lines.append((f"Cost: {d.cost} oil  |  Time: {d.build_time:.0f}s",
                              Theme.AMBER if b.affordable else Theme.BAD))
                lines.append((f"Weapon: {weapon_text(d)}", Theme.TEXT_DIM))
                lines.append((f"Armour: {d.armor}", Theme.TEXT_DIM))
                lines.append((d.description, Theme.TEXT))
                water_line = self.water_train_line(d)
                if water_line:
                    lines.append((water_line, Theme.AMBER))
                if not b.enabled:
                    lines.append((b.reason, Theme.BAD))
                else:
                    lines.append((f"Left-click [{b.hotkey_name}]: queue one", Theme.TEXT_DIM))
                    lines.append((f"Shift-click: queue {data.QUEUE_BATCH} (max {data.MAX_QUEUE})",
                                  Theme.TEXT_DIM))
                    lines.append(("Right-click: cancel (refund)", Theme.TEXT_DIM))
            elif b.kind == "research":
                up = data.upgrade_def(b.faction, b.role)
                lines.append((f"Cost: {up.cost} oil  |  Time: {up.time:.0f}s",
                              Theme.AMBER if b.affordable else Theme.BAD))
                lines.append((up.description, Theme.TEXT))
                if b.state == "done":
                    lines.append(("Researched", Theme.GOOD))
                elif b.state == "active":
                    lines.append((f"Researching {int((b.progress or 0.0) * 100)}%", Theme.AMBER))
                    lines.append(("Right-click: cancel (full refund)", Theme.TEXT_DIM))
                elif b.state == "busy":
                    lines.append((b.reason or "Busy", Theme.AMBER))
                    lines.append(("Wait until the current research finishes", Theme.TEXT_DIM))
                elif b.state == "locked":
                    lines.append((b.reason or "Not available", Theme.BAD))
                else:
                    if not b.affordable:
                        lines.append(("Insufficient oil", Theme.BAD))
                    lines.append((f"Click [{b.hotkey_name}]: research (one at a time)",
                                  Theme.TEXT_DIM))
            elif b.kind == "ability":
                title = self._ability_tooltip(b, lines)
                draw_tooltip(surf, (self.rect.x, b.rect.centery), [ln for ln in lines if ln[0]],
                             280, title)
                return
            else:
                lines.append((f"{b.count} selected", Theme.TEXT))
                lines.append(("Click: select only these. Right-click: deselect", Theme.TEXT_DIM))
            title = b.name
            if b.kind == "build":
                title = data.building_def(b.faction, b.role).name      # never shortened
            elif b.kind == "train":
                title = data.unit_def(b.faction, b.role).name
            draw_tooltip(surf, (self.rect.x, b.rect.centery), lines, 270, title)
        elif self.hover_area == "energy":
            pr, co = player.power_produced, player.power_consumed
            lines = [(f"Produced: {pr}", Theme.GOOD), (f"Consumed: {co}", Theme.WARN)]
            bonus = int(getattr(player, "energy_bonus", 0) or 0)
            if bonus > 0:
                # section 46: delivered uranium (permanent, part of "Produced")
                n = int(getattr(player, "uranium_loads", 0) or 0)
                lines.insert(1, (f"Uranium: +{bonus} ({n} load{'s' if n != 1 else ''})",
                                 Theme.GOOD))
            off = [x for x in world.buildings_of(self.game.pid)
                   if x.complete and not getattr(x, "enabled", True)]
            if off:
                lines.append((f"{len(off)} building{'s' if len(off) != 1 else ''} disabled "
                              "(no energy used)", Theme.TEXT_DIM))
            if player.low_power:
                lines.append(("LOW POWER: production in energy consumers, research and "
                              "repairs at half speed, "
                              "towers that need energy offline. Build power plants or "
                              "disable buildings!", Theme.BAD))
            draw_tooltip(surf, (self.rect.x, self.energy_rect.centery), lines, 260, "Energy")
        elif self.hover_area == "minimap":
            if self.storm_info()["state"] == "storm":
                lines = [("A sandstorm disturbs every radar: the minimap shows nothing "
                          "until it is over.", Theme.TEXT),
                         (self.radar_hint(), STORM_COL)]
            else:
                lines = [(f"The minimap needs radar: a completed, powered "
                          f"{self._radar_name()}.", Theme.TEXT),
                         (self.radar_hint(), Theme.AMBER)]
            draw_tooltip(surf, (self.rect.x, self.minimap_rect.centery), lines, 260,
                         "No signal")
        elif self.hover_area == "oil":
            cap = int(self.game.world.oil_capacity(self.game.pid))
            lines = [("Oil pays for buildings and units. Plant oil rigs on oil fields; "
                      "harvesters bring the oil to a refinery.", Theme.TEXT),
                     (f"Storage limit {cap:,}: main building 2500, refinery 2000, oil "
                      "reservoir 1000. Harvesters wait when it is full.", Theme.AMBER)]
            draw_tooltip(surf, (self.rect.x, self.oil_rect.centery), lines, 260,
                         f"Oil: {int(player.oil)}")

    def _ability_tooltip(self, b: ActionButton, lines: list) -> str:
        """Tooltip lines of a command button; returns the title."""
        key = f"[{b.hotkey_name}] " if b.hotkey_name else ""
        T, D = Theme.TEXT, Theme.TEXT_DIM
        cancel = "Right-click or Esc cancels."
        if b.role == "salvo":
            sd = data.SalvoDef()
            units = self._ability_units("salvo")
            if units and units[0].defn.salvo is not None:
                sd = units[0].defn.salvo
            w = data.WEAPONS[sd.weapon]
            lines.append((f"{sd.count} rockets on a ground area: {w.damage} damage each, "
                          f"heavy splash. Ground targets only.", T))
            lines.append((f"Range {sd.range:g} tiles (drives closer if needed), "
                          f"reload {sd.reload:g} s", D))
            lines.append((f"{key}then left-click the target area. {cancel}", D))
            if not b.count and b.reason:
                lines.append((b.reason, Theme.BAD))
            return "Rocket Salvo"
        if b.role == "attack":
            units = self._ability_units("attack")
            if units and units[0].kind == "building":
                lines.append(("Left-click an enemy in range: the tower fires at it.", T))
            else:
                lines.append(("Force attack: left-click anything - an enemy, a neutral "
                              "object, even your own units or buildings (friendly fire) - or "
                              "a spot on the ground. The units close in until it is in range "
                              "and keep firing until it is destroyed or you give a new order "
                              "(S stops).", T))
                if any(u.heli_mode == "bomber" for u in units if u.defn.bomb_load is not None):
                    lines.append(("Bombers fly a bomb run on the target / spot.", T))
                if any(u.defn.can_ram and not u.weapons for u in units):
                    lines.append(("Bulldozers ram buildings with their blade"
                                  + (" (and light vehicles with armour plating)."
                                     if any(u.plated for u in units) else "."), T))
                if any(self.game.world.is_artillery(u) for u in units):
                    lines.append(("Fortified artillery: click into a sniper mark to bombard "
                                  "it.", T))
                if any(u.ammo_max > 0 for u in units):
                    lines.append(("Helicopters with limited ammo rearm at a heliport on "
                                  "their own.", D))
            lines.append((f"{key}{cancel} Shift keeps the mode.", D))
            if b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Attack"
        if b.role == "mode":
            lines.append(("Bomber: right-click an enemy, or ATTACK [A] + click a spot, for a "
                          "bomb run (6 bombs in a line), then rearm at a heliport.", T))
            lines.append(("Transport: one vehicle or up to 8 infantry. Right-click an own "
                          "vehicle or infantry to land next to it and load; right-click the "
                          "ground to land there and unload.", T))
            lines.append(("The mode is switched on a heliport pad (LAND [L]), also with "
                          "bombs still loaded.", D))
            lines.append((f"{key}switches the mode.", D))
            if b.reason:
                lines.append((b.reason, Theme.WARN))
            return f"Mode: {b.name.title()}"
        if b.role == "gun_run":
            lines.append(("Both machine cannons empty their magazines along a line; the "
                          "rounds go through armour, but do little to buildings.", T))
            lines.append(("Hold the left button to set the middle of the line and move the "
                          "mouse to turn it; let go to order.", T))
            lines.append(("One load: afterwards it reloads at the airfield (200 oil).", D))
            lines.append((f"{key}then draw the line. {cancel}", D))
            return "Gun Run"
        if b.role == "barrels":
            lines.append(("Drops all 8 fire barrels along a line: burning ground for "
                          "soldiers and vehicles, little damage to buildings. The Napalm "
                          "upgrade makes the fire stronger.", T))
            lines.append(("Hold the left button to set the middle of the line and move the "
                          "mouse to turn it; let go to order.", T))
            lines.append(("One load: afterwards it reloads at the airfield (200 oil).", D))
            lines.append((f"{key}then draw the line. {cancel}", D))
            return "Fire Barrels"
        if b.role == "paradrop":
            lines.append(("Fly over the spot you click: the soldiers on board jump one after "
                          "the other and float down, the helicopter does not land and flies "
                          "back.", T))
            lines.append(("A vehicle cannot be dropped - UNLOAD lands the helicopter.", T))
            lines.append((f"{key}then left-click the map. {cancel}", D))
            return "Paradrop"
        if b.role == "td":
            lines.append(("Rocket racks: 10 tank rockets for ground targets only - no chin "
                          "gun, no heat-seeking missiles, no scanner drop, and no fire "
                          "at aircraft.", T))
            lines.append(("At a target designated by an own sniper the rockets do 20 % more "
                          "damage and reach 50 % further.", T))
            lines.append(("Switch on a heliport pad (LAND [L]); the helicopter reloads there.",
                          D))
            lines.append((f"{key}switches the mode.", D))
            if b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Tank Destroyer" if b.name == "ROCKETS" else "Tank Destroyer Mode"
        if b.role == "unload":
            units = self._ability_units("unload")
            jeeps = [u for u in units if getattr(u.defn, "ground_transport", False)]
            boats = [u for u in units if getattr(u.defn, "boat_transport", False)]
            if boats and len(boats) == len(units):
                lines.append(("Put everyone ashore here - the boat must touch a shore.", T))
                lines.append(("Alt+right-click land: UNLOAD AT - sail to the nearest shore "
                              "and unload there.", D))
            elif jeeps and len(jeeps) == len(units) and all(
                    getattr(u.defn, "fortify_seat", False) for u in jeeps):
                lines.append(("The soldier on the mortar team's seat gets out beside it.", T))
            elif jeeps and len(jeeps) == len(units):
                lines.append(("Let the passengers out here, around the jeep.", T))
                lines.append(("Right-click the ground just drives there with the passengers "
                              "on board.", D))
            else:
                lines.append(("Land right here and set the vehicle down / let the passengers "
                              "out. A right-click on the ground just flies there with the "
                              "cargo on board.", T))
                lines.append(("Alt+right-click the ground: UNLOAD AT - fly there and set "
                              "down.", D))
            lines.append((key.strip(), D))
            return "Unload"
        if b.role == "home":
            lines.append(("Fly back to the airfield / heliport, refuel, reload and stay there "
                          "until ordered out again. An airfield also repairs, for oil.", T))
            lines.append((key.strip(), D))
            return "Return home"
        if b.role == "land" and any(u.defn.gunship is not None
                                    for u in self._ability_units("land")):
            lines.append(("Land in the open near the spot you click: it needs a free, flat "
                          "strip 4 tiles long. A loaded harvester or tanker right-clicked on "
                          "the plane fills its tanks; ammunition is only loaded at the "
                          "airfield. Clicking the own airfield returns there.", T))
            lines.append((f"{key}then left-click the map. {cancel}", D))
            return "Land"
        if b.role == "land":
            lines.append(("Land on the ground at the spot you click and stay there, for "
                          "example to sit out a sandstorm: a helicopter that is already down "
                          "is not forced to land by the storm. Clicking an own heliport lands "
                          "on its pad instead (reloads there; one helicopter per pad, the "
                          "others queue). Any new order lifts off again.", T))
            lines.append((f"{key}then left-click the map. {cancel}", D))
            if b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Land"
        if b.role == "fortify":
            units = self._ability_units("fortify")
            mults = sorted({float(getattr(u.defn.fortify, "range_mult", 1.5)) for u in units
                            if u.defn.fortify is not None}) or [1.5]
            rng = " / ".join(f"{m:g}x" for m in mults)
            lines.append((f"Deploy / undeploy (3 s each way). Fortified: cannot move, {rng} "
                          "range, half damage from machine guns.", T))
            fd = next((u.defn.fortify for u in units
                       if getattr(u.defn.fortify, "min_range", 0) > 0), None)
            if fd is not None:
                lines.append((f"Artillery: {fd.range_mult:g}x range, a {fd.min_range:g}-tile "
                              "dead zone around it while fortified; bombards sniper marks "
                              "from between the mark's rings (FIRE AT MARK) - "
                              f"{fd.mark_range_mult:g}x range, 25% tighter spread.", T))
            lines.append((key.strip(), D))
            return "Fortify"
        if b.role == "shell":
            lines.append(("Blast shells (default): 15 % more blast damage, 10 % wider blast.", T))
            lines.append(("Long-range shells: 50 % more range, 15 % less damage, no blast; "
                          "more precise at a sniper mark, and 3x the mark reach.", T))
            lines.append((f"{key}switches the shell type.", D))
            return "Artillery Shells"
        if b.role == "stop_fire":
            lines.append(("Toggle: while ON (lit) the units fire at nothing - no targets of "
                          "their own, no shots back, no barrage into a mark (it pauses). "
                          "Press again to fire at will: a paused barrage goes on if the "
                          "mark still exists.", T))
            lines.append(("An ATTACK or FIRE AT MARK order switches it off.", D))
            lines.append((key.strip(), D))
            return "Stop Firing"
        if b.role == "designate":
            units = self._ability_units("designate")
            rng = self.game.world.ability_state(units[0].id).get("designate", {}).get(
                "range", 0.0) if units else 0.0
            lines.append(("Laser-designate one enemy vehicle, ship or aircraft (no infantry, not "
                          "buildings) for your cruise missile: a red dot marks it - its owner "
                          "sees it too - and it stays visible to you. LAUNCH at it (or "
                          "TARGET DESIGNATED at the launcher) for a homing missile.", T))
            lines.append(((f"Range {rng / TILE:.0f} tiles. " if rng else "")
                          + "The sniper holds its fire and follows the target when it gets "
                          "out of range (moving can reveal it). It ends when you clear it, "
                          "give a new order, either dies or a missile hits.", D))
            lines.append(("Right-click switches AUTO DESIGNATE: an idle sniper or fortified "
                          "Recon Outpost picks the most valuable enemy in reach by itself "
                          "(it never chases).", D))
            if b.name == "LASER OFF":
                lines.append((f"{key}clears the designation.", D))
            else:
                lines.append((f"{key}then left-click an enemy unit. {cancel}", D))
            return "Designate Target"
        if b.role == "mark":
            lines.append(("Mark a spot within the sniper's sight. The mark stays until the "
                          "sniper places a new one, you clear it or the sniper dies. "
                          "Fortified artillery standing between its rings can bombard it "
                          "(FIRE AT MARK). Marking does not reveal the sniper.", T))
            lines.append((f"{key}then left-click the spot. {cancel}", D))
            return "Artillery Mark"
        if b.role == "clear_mark":
            lines.append(("Remove this sniper's artillery mark; artillery bombarding it "
                          "stops.", T))
            lines.append((key.strip(), D))
            if not b.enabled and b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Clear Mark"
        if b.role == "fire_mark":
            lines.append(("Bombard the nearest own sniper mark: shells land scattered over "
                          "the marked area and hit everything there (own units too) until "
                          "you stop or the mark is gone.", T))
            lines.append(("The artillery must be fortified and stand between the mark's "
                          "two rings. Also: ATTACK [A] + click into the mark, or right-click "
                          "the mark.", D))
            lines.append((key.strip(), D))
            if not b.enabled and b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Fire at Mark"
        if b.role == "scanner":
            lines.append(("Fly to a spot and drop a recon scanner box: it reveals the area "
                          "for 4 minutes, also in water. One box per helicopter, reloaded on a heliport.", T))
            lines.append((f"{key}then left-click the spot. {cancel}", D))
            if b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Drop Scanner"
        if b.role == "repair":
            units = self._ability_units("repair")
            if any(u.can_fix_buildings for u in units):
                lines.append(("Bulldozers: left-click a damaged own building - repaired for "
                              "a little oil (a full repair costs 35% of the price).", T))
            if any(u.defn.can_field_repair for u in units):
                lines.append(("Engineers: left-click a damaged own vehicle - repaired for "
                              "free, slower than a repair station.", T))
            lines.append((f"{key}Also: right-click the target. {cancel}", D))
            return "Repair"
        if b.role == "smoke":
            sd = next((u.defn.smoke for u in self._ability_units("smoke")), None) or data.SmokeDef()
            lines.append((f"A smoke cloud ({sd.radius:g} tiles) around the tank for "
                          f"{sd.duration:.0f} s: {sd.miss * 100:.0f}% of the enemy shots into it or "
                          "out of it miss, and enemy ground units inside see only half as "
                          "far. Your own side is not affected.", T))
            lines.append((f"{key}Reloads in {sd.reload:.0f} s.", D))
            return "Smoke"
        if b.role == "mine" and any(u.defn.land_mines for u in self._ability_units("mine")):
            lines.append(("Lays a land mine where the Minelayer stands. The enemy cannot see it; it "
                          "blows up under the first enemy vehicle or soldier and hurts every ground "
                          "unit around it, your own too. The detector of a main building or dock "
                          "shows enemy mines for a while.", T))
            lines.append((f"{key}Armed after {data.MINE_ARM_TIME:.0f} s, at least one tile between two "
                          f"mines. RELOAD at a repair station: {data.LAND_MINE_RELOAD_COST} oil per "
                          "mine.", D))
            return "Lay mine"
        if b.role == "mine":
            lines.append(("The Corvette lays a sea mine where it floats: up to 3 per ship, one "
                          "at a time. Mines are invisible to the enemy, blow up under any "
                          "enemy ship that comes close (U-Boats too) and hurt every ship in "
                          "the blast. Radar detection (a Main Dock or main building detector) "
                          "shows enemy mines for a while.", T))
            lines.append((f"{key}Needs the Sea Mines upgrade (Main Dock) and the Mining "
                          f"module. RELOAD at the Main Dock: {data.MINE_RELOAD_COST} oil per "
                          "mine (it waits while the oil is short).", D))
            return "Lay mine"
        if b.role == "module":
            lines.append(("Corvette module. MINING: lays sea mines (reloaded at the Main Dock "
                          f"for {data.MINE_RELOAD_COST} oil each). AUXILIARY: no mines, but it "
                          "takes a Longbow Rocket Tank (vertical launcher: AA rockets, and "
                          "rockets at sniper-designated air and ground targets) or a Bastion "
                          "Tank (a second gun turret) on its stern. Right-click the corvette "
                          "with the tank while it lies at a shore; UNLOAD at a shore or "
                          "Alt+right-click land. The tank is lost if the corvette sinks.", T))
            lines.append((f"{key}Switch at a Main Dock (back to Mining with an empty deck).", D))
            return "Corvette module"
        if b.role == "dive":
            lines.append(("The U-Boat dives (2 s, no firing meanwhile) and stays down: hidden, "
                          "out of reach of ships, only a recon scanner box or a sea mine "
                          "finds it. Its first torpedo is fired submerged, then it comes up "
                          "(2 s) and keeps firing on the surface.", T))
            lines.append((f"{key}Press again to surface.", D))
            return "Dive / surface"
        if b.role == "shipmode":
            lines.append(("Support ship mode. TANKER: carries up to 1000 oil from Sea Oil Rigs "
                          "and cannot build. CONSTRUCTOR: no oil, but its crane builds Sea Oil "
                          "Rigs, Cannon Towers in the water (+300 oil) and Concrete Sea Walls, "
                          "repairs own buildings and repairs own ships near it for a little "
                          "oil.", T))
            lines.append((f"{key}Switch at a Main Dock (Constructor: unload the oil first).", D))
            return "Support ship mode"
        if b.role == "deliver_uranium":
            lines.append((f"Bring the uranium to the nearest own main building or power plant: "
                          f"+{int(data.URANIUM_ENERGY)} energy for good (it stacks). A loaded "
                          f"bulldozer is slower; if it is lost the crate drops (it radiates).",
                          T))
            lines.append((f"{key}Also: right-click the building.", D))
            return "Deliver uranium"
        if b.role == "tanker":
            lines.append((f"Change into a small oil tanker: carries {int(data.tanker_def('coalition').cargo_capacity)} oil to a refinery, "
                          "loads at your oil rigs or pumps up to 10% of an oil field. It cannot build in this mode and "
                          "bursts into flames if destroyed with oil on board.", T))
            lines.append((f"{key}Right-click an oil rig or an oil field, then the refinery. Press again "
                          "to build again.", D))
            return "Tanker mode"
        if b.role == "dig":
            lines.append(("Dig into sand or dirt: hidden from sensors, crawls very slowly "
                          "without giving itself away and regenerates while still.", T))
            lines.append((f"{key}Press again to climb out.", D))
            return "Dig in"
        if b.role == "knife":
            lines.append(("Rush the nearest visible enemy soldiers and kill up to 5 in a "
                          "row, very fast. 30 s to recharge. Afterwards it is uncovered "
                          "for 3 s.", T))
            lines.append((f"{key}Needs soldiers within 7 tiles.", D))
            return "Knife rush"
        if b.role == "remote":
            lines.append(("Left-click any ground vehicle, enemy or own: the mutant walks "
                          "next to it and sets a remote charge. Only one at a time.", T))
            lines.append((f"{key}Also: right-click an enemy vehicle. {cancel}", D))
            return "Remote charge"
        if b.role == "detonate":
            lines.append(("Set off the remote charge. The mutant must be within sniper "
                          "range (the ring around the charged vehicle).", T))
            lines.append((f"{key}Heavy damage to the vehicle, some to its surroundings.", D))
            return "Detonate"
        if b.role == "sabotage":
            lines.append(("Left-click an enemy building: the engineer walks there and plants "
                          "a charge (5 s next to it) that destroys it. The main building "
                          "only loses 40% of its health.", T))
            lines.append((f"{key}Also: right-click the building. {cancel}", D))
            return "Sabotage"
        if b.role in ("sell", "sell_unit"):
            if b.role == "sell":
                lines.append((f"Sell this building for {int(data.SELL_RATIO * 100)}% of the "
                              "price paid. Its production queue is refunded.", T))
                bld = self._ability_units("sell")
                st = self.game.world.ability_state(bld[0].id).get("sell", {}) if bld else {}
                if st.get("refund"):
                    what = "missile" if bld[0].missile_state else "queue / research"
                    lines.append((f"Building +{int(st.get('value', 0))} oil, refunded {what} "
                                  f"+{int(st['refund'])} oil", Theme.GOOD))
                if bld and bld[0].defn.free_unit:
                    lines.append(("While its free unit lives, that unit's value is kept "
                                  "out of the refund.", D))
            else:
                lines.append((f"Sell the unit on the repair pad for "
                              f"{int(data.UNIT_SELL_RATIO * 100)}% of the price paid "
                              "(a free unit is worth nothing).", T))
            if b.active:
                lines.append((f"Click again to sell ({b.status.lower()}).", Theme.AMBER_GLOW))
            else:
                lines.append((f"{key}Click twice to confirm.", D))
            if b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Sell"
        if b.role == "evacuate":
            lines.append(("Everybody inside gets out around the building. The empty ruin "
                          "is neutral again and anyone can take it.", T))
            lines.append((f"{key}Infantry: right-click a free ruin (flag) to move in.", D))
            return "Evacuate"
        if b.role == "power":
            if b.name == "DISABLE":
                lines.append(("Switch the building off: it uses no energy but does nothing "
                              "(no production, research, firing, radar or repairs).", T))
            else:
                bld = self._ability_units("power")
                use = -int(bld[0].defn.power) if bld else 0
                lines.append((f"Switch the building on again: it draws {use} energy and "
                              "resumes its work.", T))
            lines.append((key.strip(), D))
            return "Disable" if b.name == "DISABLE" else "Enable"
        if b.role in ("buy_missile", "launch"):
            units = self._ability_units(b.role)
            st = self.game.world.missile_state(units[0].id) if units else {}
            md = getattr(units[0].defn, "missile", None) if units else None
            md = md or data.MissileDef()
            w = data.WEAPONS[md.weapon]
            if b.role == "buy_missile":
                lines.append((f"Buy one cruise missile for {md.cost} oil. It loads for "
                              f"{format_clock(md.load_time)} (paused while the launcher is "
                              "unpowered or disabled). One missile at a time.", T))
                if st.get("loading"):
                    lines.append(("Right-click: cancel loading (full refund)", D))
                lines.append((key.strip(), D))
            else:
                lines.append((f"Strike any spot of the map you can SEE right now: "
                              f"{w.damage} damage at the centre, blast "
                              f"{w.splash / TILE:g} tiles. Destroys a power plant, heliport or "
                              "repair station in one hit; the main building survives.", T))
                lines.append(("The missile cannot be shot down. The enemy is warned of the "
                              "launch.", D))
                lines.append((f"{key}then left-click the target (map or minimap) and click "
                              f"again (or Enter) to confirm. {cancel}", D))
                lines.append(("A click on a unit your sniper DESIGNATES (red laser dot) fires "
                              "a homing missile that follows it.", D))
            if st.get("loading"):
                lines.append((f"Loading {int(st.get('progress', 0.0) * 100)}% - "
                              f"{format_clock(st.get('left', 0.0))} left"
                              + (" (halted)" if st.get("halted") else ""),
                              Theme.BAD if st.get("halted") else Theme.AMBER))
            if not b.enabled and b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Buy Missile" if b.role == "buy_missile" else "Launch Missile"
        if b.role == "launch_designated":
            units = self._ability_units(b.role)
            st = self.game.world.missile_state(units[0].id) if units else {}
            ds = st.get("designations") or []
            lines.append(("Launch the missile at the unit your sniper designates (the red "
                          "laser dot): a HOMING missile that tracks the unit while the "
                          "designation lasts. If the designation ends in flight it flies on "
                          "to the last designated position.", T))
            if ds:
                names = sorted({self._uname(d["target_pid"], d["role"]) for d in ds})
                lines.append(("Designated: " + ", ".join(names)
                              + (" (the one nearest to the launcher)" if len(ds) > 1 else ""),
                              Theme.AMBER))
            lines.append((key.strip(), D))
            if not b.enabled and b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Target Designated"
        if b.role == "detect":
            units = self._ability_units("detect")
            dd = getattr(units[0].defn, "detector", None) if units else None
            if dd is not None:
                lines.append((f"Uncovers every hidden unit (snipers, mutants) within "
                              f"{dd.radius:.1f} tiles for {dd.duration:g} s. Reload "
                              f"{dd.cooldown / 60:.1f} min.", T))
            lines.append((key.strip(), D))
            if b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Detector"
        if b.role == "recon":
            units = self._ability_units("recon")
            rd = getattr(units[0].defn, "recon", None) if units else None
            if rd is not None:
                lines.append((f"Reveal any spot of the map ({rd.radius:g} tiles) for "
                              f"{rd.duration:g} s. Reload {rd.cooldown / 60:g} min.", T))
            lines.append((f"{key}then left-click the map or the minimap. {cancel}", D))
            if b.reason:
                lines.append((b.reason, Theme.WARN))
            return "Recon"
        units = self._ability_units("rearm")
        if units and all(u.defn.gunship is not None for u in units):
            lines.append(("Return to the airfield, refuel, reload and repair, then fly back to "
                          "the battle zone.", T))
            lines.append(("RETURN HOME instead stays at the airfield.", D))
            lines.append((key.strip(), D))
            return "Reload"
        what = "ammunition, bombs and the scanner box" if any(
            u.defn.scanner is not None for u in units) else "ammunition and bombs"
        lines.append((f"Fly back to the nearest heliport, reload {what}, then return to "
                      "where you left off.", T))
        lines.append(("LAND instead sets the helicopter down on a heliport pad and keeps "
                      "it there.", D))
        lines.append((key.strip(), D))
        if not b.enabled and b.reason:
            lines.append((b.reason, Theme.WARN))
        return "Reload"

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
        if self.storm_info()["state"] == "storm":
            surf.blit(_overlay(r.size, (200, 150, 80, 70)), r.topleft)   # sand in the static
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
        info = self.storm_info()
        if info["state"] == "storm":
            # section 27: the sandstorm jams the radar - and says for how long
            flicker = STORM_COL if int(self.time * 9) % 11 else (150, 110, 60)
            blit_text(surf, "SANDSTORM", (plate.centerx + 8, plate.y + 19), 20, flicker,
                      bold=True, anchor="center")
            hint = fit_text(f"Radar jammed - {_mmss(info['remaining'])}", plate.w - 16, 12)
            blit_text(surf, hint, (plate.centerx, plate.y + 45), 12, STORM_COL,
                      anchor="center", shadow=False)
        else:
            flicker = (255, 92, 60) if int(self.time * 9) % 11 else (150, 60, 44)
            blit_text(surf, "NO SIGNAL", (plate.centerx + 8, plate.y + 19), 20, flicker,
                      bold=True, anchor="center")
            hint = fit_text(self.radar_hint(), plate.w - 16, 12)
            blit_text(surf, hint, (plate.centerx, plate.y + 45), 12, Theme.AMBER,
                      anchor="center", shadow=False)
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
        self._draw_minimap_uranium(surf, ox, oy, k)
        self._draw_minimap_fire_and_missiles(surf, ox, oy, k)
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

    #: minimap colours of a standing bridge (deck, outline) and of the stubs
    #: of a fallen one (section 32)
    MM_BRIDGE = (196, 186, 160)
    #: a high bridge (ships pass under, section 48) a little brighter
    MM_BRIDGE_HIGH = (226, 218, 194)
    MM_BRIDGE_EDGE = (34, 30, 26)
    MM_BRIDGE_DOWN = (150, 64, 48)

    def _draw_minimap_bridges(self, surf, ox: float, oy: float, k: float) -> None:
        """Bridges the player has explored, as last seen (the renderer's
        memory): a light deck line over the water; a fallen one only as two
        reddish stubs at its banks."""
        game = self.game
        world = game.world
        if not getattr(world, "bridges", None):
            return
        renderer = getattr(game, "renderer", None)
        if renderer is not None and hasattr(renderer, "bridge_looks"):
            looks = renderer.bridge_looks(game.pid)
        else:
            looks = {b["id"]: (b["state"],) for b in world.bridges
                     if world.bridge_seen(b, game.pid)}
        defs = world.map.bridges
        for bid, look in looks.items():
            bd = defs[bid]
            # the centre line of the deck, from bank to bank
            a, b = [(ox + x * TILE * k, oy + y * TILE * k) for x, y in bd.axis(0.5)]
            thick = max(1, int(round(TILE * k * bd.width * 0.8)))
            down = look[-1] == "destroyed" if len(look) >= 4 else look[0] == "destroyed"
            if down:
                st = max(1.5, 0.6 * TILE * k)
                for p, q in ((a, b), (b, a)):
                    dx, dy = q[0] - p[0], q[1] - p[1]
                    d = max(1e-6, math.hypot(dx, dy))
                    e = (p[0] + dx / d * st, p[1] + dy / d * st)
                    pygame.draw.line(surf, self.MM_BRIDGE_DOWN, p, e, thick)
                continue
            pygame.draw.line(surf, self.MM_BRIDGE_EDGE, a, b, thick + 2)
            pygame.draw.line(surf, self.MM_BRIDGE_HIGH if getattr(bd, "high", False)
                             else self.MM_BRIDGE, a, b, thick)

    def _draw_minimap_uranium(self, surf, ox: float, oy: float, k: float) -> None:
        """Section 46: seen uranium crates as blinking yellow-green dots and
        the player's own uranium carriers ringed (the landmarks, railways and
        radiation zones are part of the cached minimap base; held ones show
        through the owner's building dot)."""
        world = self.game.world
        pid = self.game.pid
        on = int(self.time * 3) % 2 == 0
        for c in getattr(world, "uranium_drops", None) or ():
            try:
                if not world.tile_visible(pid, int(c["x"] // TILE), int(c["y"] // TILE)):
                    continue
            except (AttributeError, IndexError, TypeError):
                continue
            x, y = int(ox + c["x"] * k), int(oy + c["y"] * k)
            surf.fill((10, 10, 8), (x - 2, y - 2, 5, 5))
            surf.fill((236, 206, 46) if on else (170, 255, 70), (x - 1, y - 1, 3, 3))
        for u in world.units_of(pid) if hasattr(world, "units_of") else ():
            if getattr(u, "uranium", 0):
                pygame.draw.circle(surf, (190, 230, 60), (int(ox + u.x * k), int(oy + u.y * k)),
                                   4, 1)

    def _draw_minimap_fire_and_missiles(self, surf, ox: float, oy: float, k: float) -> None:
        """Visible burning fields, the player's missiles in flight and the
        cruise missile target preview / lock on the minimap."""
        game = self.game
        world = game.world
        pid = game.pid
        m = world.map
        flick = 0.5 + 0.5 * math.sin(self.time * 11.0)
        self._draw_minimap_bridges(surf, ox, oy, k)
        for b in getattr(world, "barrels", ()):
            # loose oil barrels the player has seen: small amber dots
            if world.barrel_seen(b, pid):
                pygame.draw.rect(surf, (20, 14, 8), (int(ox + b["x"] * k) - 1,
                                                     int(oy + b["y"] * k) - 1, 3, 3))
                pygame.draw.rect(surf, (255, 176, 40), (int(ox + b["x"] * k) - 1,
                                                        int(oy + b["y"] * k) - 1, 2, 2))
        for f in getattr(world, "fires", ()):
            tx, ty = int(f["x"] // TILE), int(f["y"] // TILE)
            if not m.in_bounds(tx, ty) or not world.tile_visible(pid, tx, ty):
                continue
            rad = max(1, int(f["radius"] * k))
            pygame.draw.circle(surf, (255, int(110 + 80 * flick), 30),
                               (int(ox + f["x"] * k), int(oy + f["y"] * k)), rad)
        marks = getattr(world, "missile_marks", None)
        if marks is not None:
            for mk in marks(pid):
                if mk.get("flying"):
                    continue            # (the flight marker is drawn below)
                fade = max(0.0, min(1.0, float(mk["left"]) / 3.0))
                pygame.draw.circle(surf, (int(120 + 135 * fade), int(40 + 30 * fade), 30),
                                   (int(ox + mk["x"] * k), int(oy + mk["y"] * k)),
                                   max(3, int(mk["radius"] * k)), 1)
        inflight = getattr(world, "missiles_in_flight", None)
        if inflight is not None:
            for p in inflight(pid):
                tx, ty = int(ox + p.tx * k), int(oy + p.ty * k)
                px, py = int(ox + p.x * k), int(oy + p.y * k)
                pygame.draw.line(surf, (255, 140, 60), (px, py), (tx, ty), 1)
                pygame.draw.circle(surf, (255, 240, 200), (px, py), 2)
                pygame.draw.circle(surf, (255, 70, 40), (tx, ty), 4 + int(3 * flick), 1)
        inp = game.input
        if inp.target_mode != "launch":
            return
        radius = inp.missile_radius()
        lock = inp.missile_lock
        if lock is not None:
            c = (int(ox + lock[0] * k), int(oy + lock[1] * k))
            rad = max(4, int(radius * k))
            pygame.draw.circle(surf, (255, 60, 40), c, rad + int(2 * flick), 2)
            pygame.draw.line(surf, (255, 60, 40), (c[0] - rad - 3, c[1]), (c[0] + rad + 3, c[1]))
            pygame.draw.line(surf, (255, 60, 40), (c[0], c[1] - rad - 3), (c[0], c[1] + rad + 3))
        pos = game.app.mouse_pos
        if self.minimap_rect.collidepoint(pos):
            wx, wy = self._minimap_world(pos)
            ok = inp.missile_target_ok(wx, wy)
            col = (255, 200, 80) if ok else (255, 50, 40)
            pygame.draw.circle(surf, col, (int(pos[0]), int(pos[1])), max(4, int(radius * k)), 1)

    # -- oil / energy ---------------------------------------------------------
    def _draw_oil(self, surf: pygame.Surface) -> None:
        r = self.oil_rect
        surf.blit(self._drum, (r.x + 8, r.y + 2))
        val = int(round(self.oil_shown or 0))
        col = Theme.AMBER_GLOW
        if self._oil_flash > 0:
            col = (170, 255, 150) if self._oil_dir > 0 else (255, 140, 110)
        world = self.game.world
        cap = int(world.oil_capacity(self.game.pid))
        full = cap > 0 and val >= cap
        if full:
            col = Theme.AMBER
        # "current / max": the capacity in a smaller type on the same line
        mx = text(f"/ {cap:,}", 13, Theme.BAD if full else Theme.TEXT_DIM, False)
        base = r.centery + 5
        surf.blit(mx, mx.get_rect(midright=(r.right - 10, base - 2)))
        blit_text(surf, f"{val:,}", (r.right - 14 - mx.get_width(), base), 22, col, bold=True,
                  anchor="midright")

    def _draw_energy(self, surf: pygame.Surface) -> None:
        r = self.energy_rect
        p = self.game.world.players[self.game.pid]
        pr, co = int(p.power_produced), int(p.power_consumed)
        low = p.low_power
        flash = low and int(self.time * 3) % 2 == 0
        surf.blit(self._bolt, (r.x + 10, r.y + 5))
        if int(getattr(p, "energy_bonus", 0) or 0) > 0:
            # section 46: a small trefoil next to the bolt - delivered uranium
            _draw_glyph(surf, "uranium_badge", (r.x + 30, r.y + 29), Theme.GOOD)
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
                     "Middle-drag / arrows: scroll", "Ctrl+1-9: groups (+Shift: add)   H: home"]
            y = r.y + 46
            for ln in lines:
                if y > r.bottom - 18:
                    break
                blit_text(surf, ln, (r.x + 14, y), 13, Theme.TEXT_DIM, shadow=False)
                y += 20
            return
        if (mode == "build" and self._compact_build()) or (mode == "multi"
                                                           and self._multi_compact) \
                or (mode == "produce" and self._produce_compact):
            ents = subj if isinstance(subj, list) else [subj]
            e = ents[0]
            right = r.right - 8
            if self.ability_buttons and self.ability_buttons[0].rect.y < r.y + HEADER_COMPACT_H:
                right = self.ability_buttons[0].rect.x - 6    # commands share the header
            if mode == "build" and len(ents) == 1 and self._draw_compact_queue(surf, e, right):
                return
            surf.blit(safe_icon(sp, e.faction, e.role, (50, 33)), (r.x + 6, r.y + 4))
            x, w = r.x + 62, right - r.x - 62
            name = (getattr(e, "display_name", e.defn.name) if len(ents) == 1
                    else f"{len(ents)} units selected")
            size = next((sz for sz in (15, 13, 12, 11, 10)
                         if text(name, sz, Theme.AMBER, True).get_width() <= w), None)
            if size is not None:
                blit_text(surf, name, (x, r.y + 3 + (15 - size) // 2), size, Theme.AMBER,
                          bold=True)
            else:
                # a narrow header (commands beside it): squeeze before cutting
                surf.blit(_squeezed_label(name, w, Theme.AMBER, 10, True, 0.75), (x, r.y + 6))
            hp = sum(u.hp for u in ents) / max(1.0, sum(u.max_hp for u in ents))
            self._draw_hp(surf, x, r.y + 24, w, hp)
            return
        if mode in ("build", "multi"):
            ents = subj
            e = ents[0]
            icon = safe_icon(sp, e.faction, e.role, (76, 50))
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
        icon = safe_icon(sp, e.faction, e.role, (76, 50))
        surf.blit(icon, (r.x + 6, r.y + 6))
        if getattr(e, "med_active", False):
            _med_badge(surf, r.x + 72, r.y + 14)        # section 15: a MedVehicle
        self._entity_lines(surf, e, r.x + 88, r.y + 6, r.right - 8)
        if mode in ("building", "unit"):
            self._draw_details(surf, e, r.x + 10, r.y + self._header_h() + 8)

    def build_status(self, e) -> Optional[Tuple[str, int]]:
        """(site name, queued sites) of an own bulldozer that is constructing
        (section 12), else None."""
        world = self.game.world
        if e.kind != "unit" or e.owner != self.game.pid or not hasattr(world, "build_plan"):
            return None
        plan = world.build_plan(e.id)
        site = world.get(plan[0]) if plan else None
        return (site.defn.name, len(plan) - 1) if site is not None else None

    def _draw_compact_queue(self, surf, e, right) -> bool:
        """Compact construction-menu header of a constructing bulldozer: the
        status "Building X" and "Queue: n" take the place of the icon (small
        windows have no status line)."""
        st = self.build_status(e)
        if st is None:
            return False
        r = self.ctx_rect
        x, w = r.x + 8, right - r.x - 8
        label = f"Building {st[0]}"
        size, bold = next(((sz, b) for sz, b in ((12, True), (11, True), (11, False), (10, False))
                           if text(label, sz, Theme.AMBER, b).get_width() <= w), (10, False))
        blit_text(surf, fit_text(label, w, size, bold), (x, r.y + 4 + (12 - size)), size,
                  Theme.AMBER, bold=bold)
        q = f"Queue: {st[1]}"
        blit_text(surf, q, (x, r.y + 21), 11, Theme.TEXT, shadow=False)
        qx = x + text(q, 11, Theme.TEXT).get_width() + 8
        self._draw_hp(surf, qx, r.y + 25, max(10, right - qx), e.hp_ratio())
        return True

    def _entity_lines(self, surf, e, x, y, right) -> None:
        world = self.game.world
        pid = self.game.pid
        w = right - x
        name = getattr(e, "display_name", e.defn.name)     # "MedVehicle" (section 15)
        size = next((sz for sz in (15, 13, 12)
                     if text(name, sz, Theme.AMBER, True).get_width() <= w), 13)
        blit_text(surf, fit_text(name, w, size, True), (x, y - 2 + (15 - size) // 2), size,
                  Theme.AMBER, bold=True)
        owner = world.players[e.owner]
        fname = data.FACTIONS[owner.faction].name
        if e.owner == pid:
            tag = fname
        elif len(world.players) > 2:
            # free-for-all (section 26): which of the enemies it belongs to
            tag = f"Enemy - {getattr(owner, 'label', fname)} ({fname})"
        else:
            tag = f"Enemy - {fname}"
        blit_text(surf, fit_text(tag, w, 11), (x, y + 16), 11, owner.color, shadow=False)
        self._draw_hp(surf, x, y + 33, w, e.hp_ratio())
        blit_text(surf, f"{int(math.ceil(e.hp))}/{int(e.max_hp)}", (right, y + 43), 10,
                  Theme.TEXT_DIM, anchor="topright", shadow=False)
        status = e.status_text() if hasattr(e, "status_text") else ""
        st = self.build_status(e)
        if st is not None:              # section 12: the bulldozer's build queue
            status = f"Building {st[0]} - Queue: {st[1]}"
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
            bottom = min(bottom, self._ability_top - 4)
        world = self.game.world
        lines: List[Tuple[str, tuple]] = []
        if e.kind == "unit":
            d = e.defn
            if not d.is_object:
                if getattr(e, "heli_mode", "") == "transport" and not d.weapons:
                    # (a heavy helicopter in transport mode carries no bombs)
                    cap = getattr(d, "troop_capacity", 0)
                    wpn = f"Unarmed (transport: 1 vehicle or {cap} infantry)" if cap \
                        else "Unarmed (transport)"
                else:
                    # the weapons it carries now (a Hawk's tank rockets replace its chin gun)
                    cur = tuple(w.id for w in e.weapons
                                if not w.surface_only or getattr(e, "deck_rocket", False))
                    wpn = weapon_text(d, cur)
                lines.append((f"Weapon: {wpn}", Theme.TEXT))
                lines.append((f"Armour: {d.armor}  |  Speed: {int(d.speed)}", Theme.TEXT_DIM))
                if e.owner == self.game.pid:
                    lines.extend((t, Theme.AMBER) for t in _fire_traits(tuple(w.id for w in e.weapons)))
            lines.extend(self._ability_lines(e))
            if d.can_harvest:
                frac = e.cargo / max(1, d.cargo_capacity)
                lines.append((f"Cargo: {int(e.cargo)} / {d.cargo_capacity}", Theme.AMBER))
                lines.append(("bar", frac))
                fid = getattr(e, "field_id", None)
                if fid is not None and e.owner == self.game.pid:
                    # section 14: scooping a shallow field directly (half speed)
                    info = world.field_info(fid) if hasattr(world, "field_info") else {}
                    lines.append(("Shallow field: collecting directly (half speed)",
                                  Theme.TEXT_DIM))
                    if info and info.get("surface_left", 0.0) > 0:
                        lines.append((f"Surface oil left: {int(info['surface_left']):,}",
                                      Theme.TEXT_DIM))
                    elif info:
                        lines.append((info.get("note", ""), Theme.WARN))
            vet = getattr(e, "veterancy", 0)
            if vet:
                lines.append(("Veteran " + "*" * vet, Theme.AMBER_GLOW))
        else:
            d = e.defn
            if e.plan:
                lines.append(("Blueprint: waits for a bulldozer", Theme.AMBER))
                lines.append(("Enemies cannot see it yet", Theme.TEXT_DIM))
            elif not e.complete:
                lines.append((f"Construction: {int(e.build_progress * 100)}%", Theme.AMBER))
                lines.append(("bar", e.build_progress))
                dozers = [u for u in world.units_of(e.owner) if u.builds and
                          (getattr(u, "build_id", None) == e.id
                           or e.id in getattr(u, "build_queue", ()))]
                if e.owner == self.game.pid and not dozers:
                    lines.append(("Paused - right-click it with a bulldozer to resume", Theme.WARN))
            else:
                pw = f"+{d.power}" if d.power > 0 else str(d.power)
                # a rig's output: next to the energy, a small window has no line to spare
                pumps = f"Pumps {world.pump_rate(e):g} oil/s" if e.owner == self.game.pid \
                    and e.role in ("oil_rig", "sea_oil_rig") and e.field_id is not None \
                    and hasattr(world, "pump_rate") else ""
                if not getattr(e, "enabled", True):
                    lines.append(("DISABLED - uses no energy, does nothing", Theme.BAD))
                else:
                    lines.append((f"Energy: {pw}" + (f" | {pumps}" if pumps else ""),
                                  Theme.GOOD if d.power > 0 else Theme.TEXT_DIM))
                    pumps = ""
                if e.role in ("oil_rig", "sea_oil_rig") and e.field_id is not None:
                    try:
                        f = world.map.field_by_id(e.field_id)
                        lines.append((f"Field reserve: {int(f.reserve)}", Theme.AMBER))
                        kind = "Offshore field" if getattr(f, "offshore", False) else \
                            "Deep field" if getattr(f, "deep", False) else ""
                        if getattr(f, "rich", False):       # section 109: both in one line
                            kind = (f"Rich {(kind or 'Oil field').lower()}: "
                                    f"+{data.RICH_FIELD_PUMP_MULT - 1:.0%} pumping")
                        if kind:
                            lines.append((kind, Theme.AMBER_GLOW))
                    except (IndexError, AttributeError):
                        pass
                    lines.append(("bar", e.stored_oil / max(1, d.storage)))
                    if pumps:
                        lines.append((pumps, Theme.TEXT_DIM))
                if d.weapons:
                    wpn = ", ".join(data.WEAPONS[w].name for w in d.weapons)
                    targets = _target_kinds(d.weapons)
                    lines.append((f"Weapon: {wpn}{targets}", Theme.TEXT))
                    if d.needs_power_to_fire and not e.powered and e.enabled:
                        lines.append(("OFFLINE - not enough energy", Theme.BAD))
                lines.extend(self._building_lines(e))
            if e.hp < e.max_hp - 1e-6 and e.owner == self.game.pid and e.complete \
                    and any(u.can_fix_buildings for u in world.units_of(e.owner)):
                fixers = [u for u in world.units_of(e.owner)
                          if u.order == "repair_building" and u.fix_id == e.id]
                if fixers:
                    lines.append((f"Being repaired ({len(fixers)} bulldozer"
                                  f"{'s' if len(fixers) != 1 else ''})", Theme.GOOD))
                else:
                    lines.append(("Damaged - right-click it with a bulldozer to repair",
                                  Theme.TEXT_DIM))
        rows: List[Tuple[str, tuple]] = []
        for item, col in lines:
            if item in ("bar", "seats"):
                rows.append((item, col))
            else:
                rows.extend((ln, col) for ln in wrap_text(item, r.w - 22, 13))
        # the role description comes last and gives way to the state lines:
        # as many whole sentences as fit below them, none if not even one does
        used = sum(14 if item == "bar" else 21 if item == "seats" else 17
                   for item, _ in rows)
        rows.extend((ln, Theme.TEXT_DIM) for ln in
                    description_rows(e.defn.description, r.w - 22, bottom - y - used))
        for i, (item, col) in enumerate(rows):
            if item == "bar":
                if y + 10 > bottom:
                    break
                pygame.draw.rect(surf, (8, 8, 7), (x, y + 1, r.w - 24, 8))
                pygame.draw.rect(surf, Theme.AMBER_DIM, (x + 1, y + 2, int((r.w - 26) * max(0.0, min(1.0, col))), 6))
                y += 14
                continue
            if item == "seats":
                if y + 19 > bottom:
                    break
                self._draw_seats(surf, x, y, r.w - 24, *col)
                y += 21
                continue
            if y + 16 > bottom:
                return
            if i + 1 < len(rows) and y + 17 + (10 if rows[i + 1][0] == "bar" else 16) > bottom:
                # the text goes on below the panel: end the last line visibly
                item = fit_text(item.rstrip(" .,") + " ...", r.w - 22, 13)
            blit_text(surf, item, (x, y), 13, col, shadow=False)
            y += 17

    def _draw_seats(self, surf, x: int, y: int, w: int, faction: str, roles, cap: int) -> None:
        """Passenger seats of a Patrol Jeep (section 15): a small icon per
        rider, an empty slot per free seat, then the riders' names."""
        sp = self.game.sprites
        cx = x
        for i in range(max(cap, len(roles))):
            slot = pygame.Rect(cx, y, 28, 19)
            pygame.draw.rect(surf, (58, 54, 46), slot)
            if i < len(roles):
                surf.blit(safe_icon(sp, faction, roles[i], (26, 17)), (cx + 1, y + 1))
                pygame.draw.rect(surf, Theme.AMBER_DIM, slot, 1)
            else:
                pygame.draw.rect(surf, (70, 66, 58), slot, 1)
            cx += 31
        names = []
        for role in roles:
            try:
                names.append(data.unit_def(faction, role).name)
            except KeyError:
                names.append(str(role))
        label = ", ".join(names) if names else "empty"
        room = x + w - cx - 2
        if room > 20:
            blit_text(surf, fit_text(label, room, 11), (cx + 2, y + 3), 11,
                      Theme.AMBER_GLOW if names else Theme.TEXT_DIM, shadow=False)

    def _boat_lines(self, u, ps: dict) -> List[Tuple[str, object]]:
        """Transport boat (section 52): vehicles / infantry on board, slots."""
        lines: List[Tuple[str, object]] = []
        veh = int(ps.get("vehicles", 0) or 0)
        inf = int(ps.get("infantry", 0) or 0)
        slots = int(ps.get("slots", 0) or 0)
        cap = int(ps.get("capacity", 0) or 0)
        vcap = int(ps.get("vehicle_capacity", 0) or 0)
        vs = int(ps.get("vehicle_slots", 4) or 4)
        lines.append((f"CARGO {veh} veh + {inf} inf / {slots}/{cap} slots",
                      Theme.AMBER_GLOW if slots else Theme.TEXT_DIM))
        lines.append(("bar", slots / cap if cap else 0.0))
        own = u.owner == self.game.pid
        if ps.get("loading"):
            bd = ps.get("boarding", 0) or 0
            waiting = bd if isinstance(bd, int) else len(bd)
            lines.append((f"Loading at the shore ({waiting} to come)" if waiting
                          else "Loading at the shore", Theme.AMBER))
        elif slots == 0 and own:
            lines.append((f"Right-click it with ground units to board ({vcap} vehicles "
                          f"or {cap} infantry; a vehicle takes {vs} slots)", Theme.TEXT_DIM))
        if slots and own:
            lines.append(("UNLOAD (U) at a shore, Alt+right-click land to unload there",
                          Theme.TEXT_DIM))
            if not ps.get("shore"):
                lines.append(("Not at a shore", Theme.WARN))
        return lines

    def _jeep_lines(self, u, st: dict) -> List[Tuple[str, object]]:
        """Patrol Jeep (section 15): passengers and the MedVehicle state."""
        lines: List[Tuple[str, object]] = []
        ps = st.get("passengers")
        if ps and ps.get("boat"):
            return self._boat_lines(u, ps)
        if ps:
            cnt, cap = int(ps.get("count", 0) or 0), int(ps.get("capacity", 0) or 0)
            seat = getattr(u.defn, "fortify_seat", False)
            roles = list(ps.get("roles", ()) or ())
            if seat:
                # Mortar Team (section 76): one seat, only while fortified
                try:
                    who = data.unit_def(u.faction, roles[0]).name if roles else "empty"
                except (KeyError, IndexError):
                    who = "empty"
                lines.append((f"Seat: {who}", Theme.AMBER_GLOW if cnt else Theme.TEXT_DIM))
            else:
                lines.append((f"Passengers {cnt}/{cap}", Theme.AMBER_GLOW if cnt else Theme.TEXT_DIM))
            lines.append(("seats", (u.faction, roles, cap)))
            if ps.get("loading"):
                bd = ps.get("boarding", 0) or 0
                waiting = bd if isinstance(bd, int) else len(bd)
                lines.append((f"Waiting for passengers ({waiting} to come)" if waiting
                              else "Waiting for passengers", Theme.AMBER))
            elif cnt == 0 and u.owner == self.game.pid:
                if seat:
                    lines.append(("Fortified: right-click it with a soldier - he shoots, "
                                  "a medic heals, an engineer repairs"
                                  if getattr(u, "fortify_state", "") == "fortified"
                                  else "Fortify it (F) to take a soldier on its seat",
                                  Theme.TEXT_DIM))
                else:
                    lines.append(("Right-click it with infantry to board (2 seats)",
                                  Theme.TEXT_DIM))
            if cnt and u.owner == self.game.pid:
                lines.append(("UNLOAD (U): the rider gets out" if seat
                              else "UNLOAD (U): out around the jeep", Theme.TEXT_DIM))
        mv = st.get("med_vehicle")
        if mv:
            if mv.get("active"):
                n = len(mv.get("targets", ()) or ())
                mx = int(mv.get("max_targets", 5) or 5)
                rate = float(mv.get("rate", 0.0) or 0.0)
                if n:
                    lines.append((f"MedVehicle: healing {n}/{mx} soldiers "
                                  f"({rate:.0f} hp/s each)", Theme.GOOD))
                else:
                    lines.append((f"MedVehicle - heals up to {mx} soldiers "
                                  f"within {mv.get('range', 96) / TILE:g} tiles", Theme.GOOD))
            elif int(mv.get("medics", 0) or 0) > 0 and mv.get("reason"):
                lines.append((mv["reason"], Theme.WARN))
        mj = st.get("mortar_jeep")
        if mj:
            if mj.get("active"):
                lines.append(("Mortar Jeep - lobs mortar grenades (3 - 9.5 tiles) without "
                              "fortifying; stand still to fire", Theme.GOOD))
            elif mj.get("team") and mj.get("reason"):
                lines.append((mj["reason"], Theme.WARN))
        op = st.get("outpost")
        if op:
            if op.get("active"):
                if op.get("ready"):
                    lines.append(("Recon Outpost - fortified" + (", hidden" if op.get("hidden")
                                  else ", spotted"), Theme.GOOD))
                    lines.append((f"Marks targets up to {op.get('mark_range', 0) / TILE:.3g} "
                                  f"tiles, sees 20% further, senses within "
                                  f"{op.get('blip_radius', 0) / TILE:g} tiles", Theme.TEXT_DIM))
                else:
                    lines.append((f"Recon Outpost - uncovers hidden units within "
                                  f"{op.get('detect_radius', 0) / TILE:g} tiles", Theme.GOOD))
                    lines.append(("FORTIFY (F): hidden, long-range marks, 2 more seats "
                                  "shoot out of it", Theme.TEXT_DIM))
            elif int(op.get("snipers", 0) or 0) > 0 and op.get("reason"):
                lines.append((op["reason"], Theme.WARN))
        return lines

    def _ability_lines(self, u) -> List[Tuple[str, object]]:
        """Selection-info lines for a unit's abilities and special states."""
        world = self.game.world
        st = world.ability_state(u.id) if hasattr(world, "ability_state") else {}
        lines: List[Tuple[str, object]] = []
        d = u.defn
        if "module" in getattr(d, "abilities", ()):
            # section 69: the Corvette's module and the tank on its stern
            dk = getattr(u, "deck", None)
            txt = "Module: Auxiliary" if u.ship_module == "aux" else "Module: Mining"
            if dk is not None:
                txt += f" - {dk.defn.name} on the stern"
            elif u.ship_module == "aux":
                txt += " - deck empty"
            lines.append((txt, Theme.AMBER))
        if getattr(d, "crane", False) and getattr(d, "naval", False):
            if u.tank_mode == "mixed":
                lines.append(("Mode: Constructor - crane builds, repairs ships near it",
                              Theme.AMBER))
            else:
                lines.append((f"Mode: Tanker - oil {int(u.cargo)} / {u.tank_capacity}",
                              Theme.AMBER))
        if not u.is_air and getattr(u, "carried_by", None) is None and hasattr(u, "in_fire") \
                and u.in_fire(world):
            slow = data.FIRE_SLOW.get(u.defn.armor)
            lines.append(("IN FIRE - taking damage" + (f", slowed to {int(slow * 100)}%"
                                                         if slow else ""), Theme.BAD))
        sg = st.get("storm")
        if sg:
            # section 27: held on the ground by the sandstorm
            lines.append((("Emergency landing - " if sg.get("landing") else "Grounded - ")
                          + f"sandstorm {_mmss(sg.get('left', 0.0))}", STORM_COL))
            if sg.get("passengers"):
                lines.append(("UNLOAD lets the passengers out here", Theme.TEXT_DIM))
        lt = st.get("lifetime")
        if lt:
            lines.append((f"Scanning: {int(math.ceil(lt.get('left', 0.0)))} s left", Theme.AMBER))
            lines.append(("bar", lt.get("left", 0.0) / max(1.0, lt.get("total", 1.0))))
        gs = st.get("gunship")
        if gs:
            lines.extend(_gunship_lines(dict(gs, bomber=st.get("bomber"))))
        am = st.get("ammo")
        if am:
            a, m = am.get("ammo", 0), am.get("max", 0)
            lines.append((f"Ammo {a}/{m}", Theme.TEXT if a > m * 0.25 else
                          (Theme.WARN if a else Theme.BAD)))
            lines.append(("bar", a / max(1, m)))
        fl = st.get("flares")                  # a helicopter's (section 102)
        if fl:
            txt = f"Flares {fl['left']}/{fl['max']}"
            if fl["left"] < fl["max"]:
                txt += f" - next in {int(math.ceil(fl['next']))} s"
            lines.append((txt, Theme.TEXT if fl["left"] else Theme.WARN))
        ms = st.get("missiles")
        if ms:
            n = ms.get("left", 0)
            lines.append((f"Heat-seeking missiles {n}/{ms.get('max', 0)}",
                          Theme.TEXT if n else Theme.WARN))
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
            cap = int(hs.get("capacity", 0) or 0)
            npass = int(hs.get("passengers", 0) or 0)
            if hs.get("carrying"):
                try:
                    name = data.unit_def(u.faction, hs["carrying"]).name
                except KeyError:
                    name = str(hs["carrying"])
                hp = hs.get("carried_hp")
                hp_txt = f" ({int(hp * 100)}%)" if hp is not None else ""
                lines.append((f"Carrying: {name}{hp_txt}", Theme.AMBER_GLOW))
            elif hs.get("mode") == "transport" and cap and npass:
                lines.append((f"Passengers {npass}/{cap}", Theme.AMBER_GLOW))
            elif hs.get("mode") == "transport":
                lines.append((f"Empty - 1 vehicle or {cap} infantry" if cap
                              else "Cargo hook empty", Theme.TEXT_DIM))
            cs = hs.get("carry_state", "")
            if cs:
                waiting = int(hs.get("boarding", 0) or 0)
                lines.append(({"to_unit": "Flying to pick up",
                               "to_drop": "Flying to the drop zone",
                               "landing": "Landing",
                               "loading": (f"Landed - boarding ({waiting} to come)" if waiting
                                           else "Landed - loading"),
                               "unloading": "Landed - unloading"}.get(cs, ""),
                              Theme.AMBER))
            if hs.get("mode") == "bomber":
                bombs, mx = hs.get("bombs", 0), hs.get("max_bombs", 0)
                lines.append((f"Bombs: {bombs}/{mx}", Theme.TEXT if bombs else Theme.WARN))
            if hs.get("rearm_state") == "reloading":
                lines.append((f"Reloading {int(hs.get('reload', 0.0) * 100)}%", Theme.AMBER))
                lines.append(("bar", hs.get("reload", 0.0)))
            elif hs.get("rearm_state") == "no_pad":
                lines.append(("No heliport to rearm", Theme.BAD))
            if "can_switch" in hs:
                if hs.get("can_switch"):
                    lines.append(("On the heliport - mode switch possible (G)", Theme.GOOD))
                else:
                    pad = self._bname(self.game.pid, "heliport", "Heliport")
                    lines.append((hs.get("switch_reason") or f"Land on a {pad} to switch mode",
                                  Theme.TEXT_DIM))
        if getattr(u.defn, "ground_transport", False) or st.get("med_vehicle") or st.get("outpost"):
            lines.extend(self._jeep_lines(u, st))
        ld = st.get("land")
        if ld:
            if ld.get("landed") and not hs:
                lines.append(("Landed on the heliport", Theme.GOOD))
            elif ld.get("queue_pos") is not None:
                lines.append((f"Landing queue #{ld['queue_pos'] + 1}", Theme.AMBER))
            elif ld.get("state") == "to_pad":
                lines.append(("Flying to the heliport", Theme.AMBER))
            elif ld.get("state") == "no_pad" and not hs:
                lines.append(("No heliport to land on", Theme.BAD))
            if am and am.get("state") == "reloading" and not hs:
                lines.append((f"Rearming {int(am.get('reload', 0.0) * 100)}%", Theme.AMBER))
                lines.append(("bar", am.get("reload", 0.0)))
        sc = st.get("scanner")
        if sc and sc.get("unlocked"):
            if sc.get("count"):
                lines.append((f"Scanner box: {sc['count']}/{sc.get('max', 1)} (C)", Theme.GOOD))
            else:
                lines.append(("Scanner box: empty - reload on a heliport", Theme.WARN))
        ft = st.get("fortify")
        if ft:
            state = ft.get("state", "")
            if state in ("deploying", "undeploying"):
                word = "Deploying" if state == "deploying" else "Undeploying"
                lines.append((f"{word} {int(ft.get('progress', 0.0) * 100)}%", Theme.AMBER))
                lines.append(("bar", ft.get("progress", 0.0)))
            elif ft.get("fortified"):
                rm = float(getattr(u.defn.fortify, "range_mult", 1.5) or 1.5)
                lines.append((f"Fortified: {rm:g}x range, cannot move", Theme.GOOD))
                mn = float(ft.get("min_range", 0.0) or 0.0)
                if mn > 0:
                    lines.append((f"Dead zone: {mn / TILE:g} tiles around it", Theme.TEXT_DIM))
            else:
                lines.append(("Mobile - F to fortify", Theme.TEXT_DIM))
        hf = st.get("hold_fire")
        if hf and hf.get("on"):
            lines.append(("Holding fire (W: fire at will)" if not hf.get("paused")
                          else "Holding fire - barrage paused (W)", Theme.WARN))
        bb = st.get("bombard")
        if bb:
            if bb.get("mark") is not None and hf and hf.get("on"):
                pass
            elif bb.get("mark") is not None:
                lines.append(("Bombarding the mark", Theme.AMBER_GLOW))
            elif bb.get("marks"):
                if bb.get("can"):
                    lines.append(("Mark in range - fire with T", Theme.GOOD))
                else:
                    lines.append((bb.get("reason") or "Cannot reach a mark", Theme.TEXT_DIM))
        tr = st.get("trophy")
        if tr and tr.get("unlocked"):
            if tr.get("ready"):
                lines.append(("Trophy system ready", Theme.GOOD))
            elif tr.get("cooldown", 0.0) > 0:
                lines.append((f"Trophy reloading {tr['cooldown']:.1f} s", Theme.AMBER))
            else:
                lines.append(("Trophy system: fortify to arm", Theme.TEXT_DIM))
        sl = st.get("stealth")
        if sl:
            if sl.get("hidden"):
                lines.append(("Hidden from the enemy", Theme.GOOD))
            else:
                rv = sl.get("reveal", 0.0)
                lines.append((f"Revealed ({rv:.0f} s)" if rv > 0 else "Revealed - moving",
                              Theme.WARN))
        dg = st.get("designate")
        if dg:
            if dg.get("active"):
                t = world.get(dg.get("target")) if dg.get("target") is not None else None
                who = t.defn.name if t is not None else "target"
                lines.append((f"Designating {who}" + (" - following" if dg.get("following")
                                                      else ""), Theme.BAD))
            else:
                lines.append(("No designation (D)", Theme.TEXT_DIM))
        mk = st.get("mark")
        if mk:
            if mk.get("active"):
                lines.append(("Artillery mark set - stays until cleared (X)", Theme.AMBER))
            else:
                lines.append(("No artillery mark (M)", Theme.TEXT_DIM))
        sb = st.get("sabotage")
        if sb and sb.get("target") is not None:
            if sb.get("planting"):
                lines.append((f"Planting charge {int(sb.get('progress', 0.0) * 100)}%",
                              Theme.WARN))
                lines.append(("bar", sb.get("progress", 0.0)))
            else:
                lines.append(("Moving to sabotage", Theme.AMBER))
        fr = st.get("field_repair")
        if fr and fr.get("target") is not None:
            v = world.get(fr["target"])
            if fr.get("state") == "repairing" and v is not None:
                lines.append((f"Repairing {v.defn.name}: {int(v.hp_ratio() * 100)}%",
                              Theme.GOOD))
                lines.append(("bar", v.hp_ratio()))
            else:
                lines.append(("Moving to repair", Theme.AMBER))
        dz = st.get("dozer")
        if dz:
            b = world.get(dz.get("fix_id")) if dz.get("fix_id") is not None else None
            if dz.get("state") == "repair_building" and b is not None:
                if dz.get("fix_state") == "repairing":
                    lines.append((f"Repairing {b.defn.name}: {int(b.hp_ratio() * 100)}%",
                                  Theme.GOOD))
                    lines.append(("bar", b.hp_ratio()))
                else:
                    lines.append((f"Driving to repair the {b.defn.name}", Theme.AMBER))
            if dz.get("queued"):
                lines.append((f"Segments queued: {dz['queued']}", Theme.AMBER))
            if dz.get("ram") is not None:
                t = world.get(dz["ram"])
                if t is not None:
                    lines.append((f"Ramming: {t.defn.name} {int(t.hp_ratio() * 100)}%",
                                  Theme.WARN))
                    lines.append(("bar", t.hp_ratio()))
            if dz.get("plated"):
                lines.append(("Armour plating: -40% damage, rams light vehicles",
                              Theme.GOOD))
        rp = st.get("repair")
        if rp and rp.get("state") == "repairing":
            lines.append((f"Repairing: {int(u.hp_ratio() * 100)}%", Theme.GOOD))
            lines.append(("bar", u.hp_ratio()))
        elif rp and rp.get("state") == "parked":
            lines.append(("Parked on the repair pad", Theme.GOOD))
        elif rp and rp.get("state"):
            text_, col = {"waiting": ("Waiting for the repair pad", Theme.AMBER),
                          "no_oil": ("Repair paused - no oil", Theme.BAD),
                          "no_power": ("Repair paused - no power", Theme.BAD)}.get(
                rp["state"], ("Heading to repair", Theme.AMBER))
            lines.append((text_, col))
        sl_ = st.get("sell")
        if sl_ and sl_.get("can"):
            lines.append((f"Can be sold here: +{sl_.get('value', 0)} oil (Del)", Theme.GOOD))
        return lines

    def _building_lines(self, b) -> List[Tuple[str, object]]:
        """Selection-info lines of the content-update buildings."""
        world = self.game.world
        d = b.defn
        own = b.owner == self.game.pid
        st = world.ability_state(b.id) if own and hasattr(world, "ability_state") else {}
        lines: List[Tuple[str, object]] = []
        if getattr(d, "garrison", 0) > 0:
            n = len(b.passengers)
            lines.append((f"Garrison {n}/{d.garrison}" if own else
                          f"Held by the enemy ({n} inside)", Theme.AMBER if own else Theme.BAD))
            lines.append(("bar", n / max(1, d.garrison)))
            if own and n:
                lines.append(("They shoot out with their own weapons. EVACUATE (Q) lets "
                              "them out; if the building falls they get out hurt.",
                              Theme.TEXT_DIM))
            info = (world.landmark_info(b.id) if hasattr(world, "landmark_info")
                    and b.role.startswith("garrison_") else None)
            if info is not None:
                # an old-world landmark (section 46): its holder bonus and stock
                if info.get("bonus"):
                    lines.append((("Bonus: " if own else "Holder bonus: ") + info["bonus"],
                                  Theme.GOOD if own else Theme.TEXT_DIM))
                if info.get("uranium") is not None:
                    left = int(info["uranium"])
                    lines.append((f"Uranium: {left} of {int(data.URANIUM_PER_SITE)} loads left"
                                  + (" - send a bulldozer" if left and own else ""),
                                  Theme.AMBER if left else Theme.TEXT_DIM))
                if info.get("loot"):
                    lines.append((f"Loot cache: {int(info['loot'])} oil", Theme.AMBER))
        if getattr(d, "provides_radar", False):
            if own:
                on = world.has_radar(b.owner)
                if not on and getattr(b, "jammed", False):
                    lines.append(("Radar jammed by the sandstorm "
                                  f"({_mmss(self.storm_info()['remaining'])})", Theme.BAD))
                else:
                    lines.append(("Radar online - minimap active" if on else
                                  "Radar offline" + (" - disabled" if not b.enabled
                                                     else " - not enough energy"),
                                  Theme.GOOD if on else Theme.BAD))
        rc = st.get("recon")
        if rc:
            if rc.get("ready"):
                lines.append(("Recon ready (R)", Theme.GOOD))
            elif rc.get("reason") == "Sandstorm":
                lines.append(("Recon blind - sandstorm", Theme.BAD))
            elif rc.get("cooldown", 0.0) > 0:
                lines.append((f"Recon reloading {int(math.ceil(rc['cooldown']))} s",
                              Theme.AMBER))
                lines.append(("bar", 1.0 - rc["cooldown"] / max(1.0, rc.get("total", 1.0))))
        if getattr(d, "repair_rate", 0) > 0:
            lines.append((f"Repairs {d.repair_rate:g} hp/s (vehicles, helicopters)",
                          Theme.TEXT))
            u = world.get(b.docked_id) if b.docked_id is not None else None
            if u is not None and getattr(u, "repair_state", "") == "parked":
                lines.append((f"Parked: {u.defn.name} - select it to sell", Theme.AMBER))
            elif u is not None:
                lines.append((f"Repairing: {u.defn.name} {int(u.hp_ratio() * 100)}%",
                              Theme.AMBER))
                lines.append(("bar", u.hp_ratio()))
            elif own:
                lines.append(("Right-click it with damaged vehicles", Theme.TEXT_DIM))
        if getattr(d, "rearms_aircraft", False):
            u = world.get(b.docked_id) if b.docked_id is not None else None
            if u is not None and getattr(u, "rearm_state", "") == "reloading":
                lines.append((f"Rearming: {u.defn.name} {int(u.reload * 100)}%", Theme.AMBER))
                lines.append(("bar", u.reload))
            elif u is not None:
                lines.append((f"Landed: {u.defn.name}", Theme.AMBER))
            pad = st.get("pad")
            if pad and pad.get("queue"):
                n = len(pad["queue"])
                lines.append((f"Landing queue: {n} helicopter{'s' if n != 1 else ''}",
                              Theme.AMBER))
        if getattr(b, "burn_t", 0.0) > 0.0:
            # visible to anyone looking at the rig, not just its owner
            lines.append((f"ON FIRE: {int(math.ceil(b.burn_t))} s - no pumping, burning down",
                          Theme.BAD))
        ms = st.get("missile")
        if ms:
            dmg, rad = int(ms.get("damage", 0)), float(ms.get("radius", 0.0)) / TILE
            if ms.get("ready"):
                lines.append(("MISSILE READY - launch it (N)", Theme.GOOD))
            elif ms.get("loading"):
                prog = float(ms.get("progress", 0.0))
                left = format_clock(ms.get("left", 0.0))
                if ms.get("halted"):
                    why = "disabled" if not b.enabled else "not enough energy"
                    lines.append((f"Loading halted ({why}): {int(prog * 100)}%, {left} left",
                                  Theme.BAD))
                else:
                    lines.append((f"Loading missile {int(prog * 100)}% - {left} left",
                                  Theme.AMBER))
                lines.append(("bar", prog))
            else:
                lines.append((f"No missile - buy one for {int(ms.get('cost', 0))} oil (B)",
                              Theme.TEXT_DIM))
            if ms.get("in_flight"):
                n = int(ms["in_flight"])
                lines.append((f"{n} missile{'s' if n != 1 else ''} in flight", Theme.AMBER_GLOW))
            lines.append((f"Blast: {dmg} damage, {rad:g} tiles, only visible targets",
                          Theme.TEXT_DIM))
        rs = st.get("research")
        if rs and rs.get("active"):
            name = self._upgrade_name(rs["active"])
            halted = " - halted" if rs.get("halted") else ""
            lines.append((f"Research: {name} {int(rs.get('progress', 0.0) * 100)}%{halted}",
                          Theme.WARN if halted else Theme.AMBER))
            lines.append(("bar", rs.get("progress", 0.0)))
        return lines

    def _draw_done_upgrade(self, surf, b: ActionButton) -> None:
        """A researched upgrade is just a small icon with a check mark - no
        name, no cost: only upgrades that are still to buy show text."""
        r = b.rect
        surf.blit(_overlay(r.size, (14, 13, 11, 235)), r.topleft)
        side = max(14, int(min(r.w, r.h) * 0.62))
        icon = upgrade_icon(b.role, b.faction, (side, side))
        surf.blit(icon, icon.get_rect(center=r.center))
        c = (r.right - 9, r.bottom - 9)
        pts = [(c[0] - 4, c[1]), (c[0] - 1, c[1] + 3), (c[0] + 4, c[1] - 4)]
        pygame.draw.lines(surf, (10, 20, 8), False, pts, 4)
        pygame.draw.lines(surf, Theme.GOOD, False, pts, 2)
        hovered = b is self.hover_button
        pygame.draw.rect(surf, Theme.AMBER if hovered else (70, 66, 58), r, 1)

    def _draw_button(self, surf, b: ActionButton) -> None:
        r = b.rect
        sp = self.game.sprites
        if b.kind == "research" and b.state == "done":
            self._draw_done_upgrade(surf, b)
            return
        if b.kind == "research":
            icon = upgrade_icon(b.role, b.faction, (r.w, r.h))
        else:
            icon = safe_icon(sp, b.faction, b.role, (r.w, r.h))
        hovered = b is self.hover_button
        off = 1 if b is self._pressed else 0
        surf.blit(icon, (r.x, r.y + off))
        if not b.enabled and b.state != "done":
            alpha = 100 if b.reason == "Queue is full" or b.state == "busy" else 170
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
        elif r.h < 32 and b.kind in ("build", "train", "research"):
            # tiny window: name and cost share the strip (locked: no cost);
            # the hotkey is in the tooltip
            cost_col = Theme.AMBER if b.affordable else Theme.BAD
            cw = 0
            if b.enabled:
                cimg = text(str(b.cost), 11, cost_col, True)
                cw = cimg.get_width() + 6
                surf.blit(cimg, cimg.get_rect(midright=(r.right - 3, r.bottom - 8)))
            name = _label_fit(b.name, r.w - 8 - cw)
            if name:
                blit_text(surf, name[0], (r.x + 4, r.bottom - 8), name[1], name_col,
                          anchor="midleft", shadow=False)
            else:
                img = _squeezed_label(b.name, r.w - 8 - cw, name_col)
                surf.blit(img, img.get_rect(midleft=(r.x + 4, r.bottom - 8)))
            if b.count:
                blit_text(surf, str(b.count), (r.right - 4, r.y), 13, Theme.AMBER_GLOW,
                          bold=True, anchor="topright")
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
            if b.kind == "research" and b.state == "done":
                cost_img = text("DONE", 11, Theme.GOOD, True)
            elif short and not b.enabled and b.kind in ("build", "research"):
                cost_img = text(_lock_word(b), 11, (200, 190, 170), True)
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
            if b.count and short:
                # no room below the badge: the count sits beside it, clear of the name
                blit_text(surf, str(b.count), (cr.x - 3, cr.centery), 16, Theme.AMBER_GLOW,
                          bold=True, anchor="midright")
            elif b.count:
                blit_text(surf, str(b.count), (r.right - 6, cr.bottom + 1), 20, Theme.AMBER_GLOW,
                          bold=True, anchor="topright")
        if not b.enabled and b.kind in ("build", "research") and r.h >= 48 \
                and b.state != "done":
            blit_text(surf, _lock_word(b), (r.centerx, r.centery - 1), 13, (200, 190, 170),
                      bold=True, anchor="center")
        if b.kind == "research" and b.state == "done":
            # researched: a green check mark over the picture
            c = (r.right - 14, r.bottom - 30)
            pts = [(c[0] - 7, c[1]), (c[0] - 2, c[1] + 5), (c[0] + 7, c[1] - 6)]
            pygame.draw.lines(surf, (10, 20, 8), False, pts, 6)
            pygame.draw.lines(surf, Theme.GOOD, False, pts, 3)
        if b.kind == "research" and b.state == "active" and b.progress is not None:
            blit_text(surf, f"{int(b.progress * 100)}%", (r.centerx, r.centery - 4), 14,
                      Theme.AMBER_GLOW, bold=True, anchor="center")
        if b.active:
            pulse = int(160 + 90 * math.sin(self.time * 8))
            pygame.draw.rect(surf, (pulse, int(pulse * 0.75), 40), r, 2)
            if r.h < 32:
                pass                             # the pulsing frame says it
            elif r.h >= 44:
                blit_text(surf, "PLACING", (r.centerx, r.centery - 1), 13, Theme.AMBER_GLOW,
                          bold=True, anchor="center")
            else:
                # short button: between the hotkey badge and the cost badge
                left = r.x + (21 if b.hotkey_name else 4)
                right = r.right - 13 - text(str(b.cost), 12, Theme.AMBER, True).get_width()
                size = next((sz for sz in (11, 10, 9)
                             if text("PLACING", sz, Theme.AMBER_GLOW, True).get_width()
                             <= right - left), 0)
                if size:                         # (no room: the pulsing frame says it)
                    blit_text(surf, "PLACING", ((left + right) // 2, r.y + 10), size,
                              Theme.AMBER_GLOW, bold=True, anchor="center")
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
        if r.h < 40 and not wide and r.w < 90:
            # slim and narrow (several rows in a small window): glyph over the name,
            # the state is in the tooltip
            _draw_glyph(surf, b.glyph, (rr.centerx, rr.y + 11), col)
            blit_text(surf, fit_text(b.name, r.w - 6, 10, True), (rr.centerx, rr.y + 26), 10,
                      Theme.TEXT if not dim else Theme.TEXT_DISABLED, bold=True,
                      anchor="center", shadow=False)
        elif r.h < 40:
            # slim header button: glyph left, name and state stacked beside it
            _draw_glyph(surf, b.glyph, (rr.x + 13, rr.centery + 1), col)
            x = rr.x + 26
            avail = rr.right - x - 3
            key_w = 0
            if b.hotkey_name:
                key_w = max(14, text(b.hotkey_name, 9, Theme.AMBER, True).get_width() + 5)
            nw = avail - key_w - 2
            size = next((sz for sz in (11, 10, 9)
                         if text(b.name, sz, Theme.TEXT, True).get_width() <= nw), 9)
            # a name a little too long ("FIRE AT MARK") is narrowed, not cut
            img = _squeezed_label(b.name, nw, Theme.TEXT if not dim else Theme.TEXT_DISABLED,
                                  size, True, 0.8)
            surf.blit(img, (x, rr.y + 3 + (11 - size) // 2))
            st, sz = _fit_status(b.status, avail)
            blit_text(surf, st, (x, rr.y + 18), min(sz, 10), b.status_col, bold=True, shadow=False)
            wide = False
        elif wide:
            _draw_glyph(surf, b.glyph, (rr.x + 16, rr.centery + 5), col)   # below the key badge
            x = rr.x + 31
            avail = rr.right - x - 4
            size = next((sz for sz in (12, 11, 10)
                         if text(b.name, sz, Theme.TEXT, True).get_width() <= avail), 10)
            if text(b.name, size, Theme.TEXT, True).get_width() <= avail:
                blit_text(surf, b.name, (x, rr.y + 6), size,
                          Theme.TEXT if not dim else Theme.TEXT_DISABLED, bold=True, shadow=False)
            else:
                # a name a little too long ("FIRE AT MARK") is narrowed, not cut
                surf.blit(_squeezed_label(b.name, avail,
                                          Theme.TEXT if not dim else Theme.TEXT_DISABLED,
                                          size, True, 0.8), (x, rr.y + 6))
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
            gx = rr.centerx - (5 if b.hotkey_name and r.w < 76 else 0)    # clear of the key
            _draw_glyph(surf, b.glyph, (gx, rr.y + 14), col)
            size = next((sz for sz in (11, 10, 9)
                         if text(b.name, sz, Theme.TEXT, True).get_width() <= r.w - 6), 9)
            # a name a little too long ("CLEAR MARK") is narrowed, not cut
            img = _squeezed_label(b.name, r.w - 6, Theme.TEXT if not dim else Theme.TEXT_DISABLED,
                                  size, True, 0.8)
            surf.blit(img, img.get_rect(center=(rr.centerx, rr.y + 29)))
            st, sz = _fit_status(b.status, r.w - 6)
            blit_text(surf, st, (rr.centerx, rr.y + 40), sz, b.status_col, bold=True,
                      anchor="center", shadow=False)
        key = b.hotkey_name
        if key:
            kw = max(14, text(key, 9 if len(key) > 1 else 10, Theme.AMBER, True).get_width() + 5)
            kr = pygame.Rect((rr.x + 3) if wide else (rr.right - 3 - kw), rr.y + 3, kw, 14)
            pygame.draw.rect(surf, (10, 9, 8), kr)
            pygame.draw.rect(surf, Theme.AMBER_DIM, kr, 1)
            blit_text(surf, key, kr.center, 9 if len(key) > 1 else 10, Theme.AMBER, bold=True,
                      anchor="center", shadow=False)
        if b.active:
            pulse = int(160 + 90 * math.sin(self.time * 8))
            pygame.draw.rect(surf, (pulse, int(pulse * 0.75), 40), rr, 2)
        elif b is self.hover_button and b.enabled:
            pygame.draw.rect(surf, Theme.AMBER, rr, 2)
        else:
            pygame.draw.rect(surf, (6, 6, 5), rr, 1)

    def _strip_y(self) -> int:
        """Top of the queue / research strip under the production buttons."""
        bottom = (self._ability_top - 6) if self.ability_buttons else self.ctx_rect.bottom - 6
        return bottom - PRODUCE_STRIP_H + 6

    def _draw_research_strip(self, surf, bld) -> None:
        """Research progress of a building that only researches (science center)."""
        r = self.ctx_rect
        world = self.game.world
        st = world.research_state(bld.id) or {}
        y = self._strip_y()
        blit_text(surf, "RESEARCH", (r.x + 8, y + 2), 10, Theme.AMBER_DIM, bold=True, shadow=False)
        opts = st.get("options", [])
        done = sum(1 for o in opts if o.get("state") == "done")
        blit_text(surf, f"{done}/{len(opts)} done", (r.right - 8, y + 2), 10, Theme.TEXT_DIM,
                  anchor="topright", shadow=False)
        bar = pygame.Rect(r.x + 8, y + 28, r.w - 16, 9)
        if st.get("active"):
            prog = float(st.get("progress", 0.0))
            halted = st.get("halted")
            name = self._upgrade_name(st["active"])
            label = f"{name}  {int(prog * 100)}%"
            if halted:
                label += "  HALTED" if not bld.enabled else "  HALTED - LOW POWER"
            blit_text(surf, fit_text(label, r.w - 16, 12, True), (r.x + 8, y + 13), 12,
                      Theme.BAD if halted else Theme.AMBER, bold=True, shadow=False)
            pygame.draw.rect(surf, (8, 8, 7), bar)
            pygame.draw.rect(surf, Theme.AMBER if not halted else (150, 60, 50),
                             (bar.x + 1, bar.y + 1, int((bar.w - 2) * prog), bar.h - 2))
            pygame.draw.rect(surf, (90, 84, 74), bar, 1)
        else:
            idle = "All upgrades researched" if opts and done == len(opts) else \
                "Idle - click an upgrade to research it"
            blit_text(surf, fit_text(idle, r.w - 16, 12), (r.x + 8, y + 15), 12, Theme.TEXT_DIM,
                      shadow=False)

    def _draw_queue(self, surf, bld) -> None:
        r = self.ctx_rect
        q = bld.queue
        y = self._strip_y()
        blit_text(surf, "QUEUE", (r.x + 8, y + 2), 10, Theme.AMBER_DIM, bold=True, shadow=False)
        x = r.x + 8
        n = data.MAX_QUEUE
        gap = 4 if n <= 5 else 2
        # all slots share one row: shrink the cells so a long queue still fits
        cw = max(14, min(40, (r.w - 16 - gap * (n - 1)) // n))
        sz = (cw, 26)
        blit_text(surf, f"{len(q)}/{n}", (r.x + 52, y + 2), 10,
                  Theme.AMBER if len(q) >= n else Theme.TEXT_DIM, shadow=False)
        for i in range(n):
            cell = pygame.Rect(x + i * (sz[0] + gap), y + 14, sz[0], sz[1])
            if i < len(q):
                surf.blit(safe_icon(self.game.sprites, bld.faction, q[i]["role"], sz), cell)
                if i == 0:
                    pr = float(q[0].get("progress", 0.0))
                    pygame.draw.rect(surf, (0, 0, 0), (cell.x, cell.bottom - 3, cell.w, 3))
                    pygame.draw.rect(surf, Theme.AMBER, (cell.x, cell.bottom - 3, int(cell.w * pr), 3))
                    pygame.draw.rect(surf, Theme.AMBER, cell, 1)
                else:
                    pygame.draw.rect(surf, (6, 6, 5), cell, 1)
            else:
                pygame.draw.rect(surf, (30, 28, 25), cell, 1)
        right = r.right - 8
        if bld.rally:
            blit_text(surf, "Rally set", (right, y + 2), 10, Theme.TEXT_DIM, anchor="topright",
                      shadow=False)
            right -= text("Rally set", 10, Theme.TEXT_DIM).get_width() + 8
        if self._produce_compact and q:
            # the compact header has no status line: "Producing X n%" goes here
            x0 = r.x + 52 + text(f"{len(q)}/{n}", 10, Theme.TEXT_DIM).get_width() + 10
            status = bld.status_text()
            if status and right - x0 > 30:
                blit_text(surf, fit_text(status, right - x0, 10), (x0, y + 2), 10, Theme.AMBER,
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
            if subj.defn.produces:
                self._draw_queue(surf, subj)
            else:
                self._draw_research_strip(surf, subj)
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
        compact, cols, gap = self._build_spec(1)
        top = self.ctx_rect.y + (HEADER_COMPACT_H if compact else HEADER_H) + 4
        menu = data.construction_menu(faction)
        rects = self._grid(len(menu), top,
                           self.ctx_rect.bottom - 6 - (0 if compact else self._ability_area_h(1)),
                           min_h=34 if gap >= 6 else 32, cols=cols, gap=gap)
        if rects:
            sizes.add(rects[0].size)
        top = self.ctx_rect.y + HEADER_H + 4
        producers = {(len(d.produces) + len(d.researches), d.can_disable or d.sellable)
                     for d in data.BUILDINGS.values() if d.produces}
        for n, row in sorted(producers):
            bottom = self.ctx_rect.bottom - 6 - (self._ability_area_h(1) if row else 0)
            cols = self._produce_cols(n, top, bottom - PRODUCE_STRIP_H)
            rects = self._grid(n, top, bottom - PRODUCE_STRIP_H, cols=cols)
            if rects:
                sizes.add(rects[0].size)
        sp = self.game.sprites
        for size in sizes:
            for role in menu:
                safe_icon(sp, faction, role, size)
            for role in data.faction_units(faction):
                safe_icon(sp, faction, role, size)
        # multi-selection type buttons (2 or 3 columns, smaller cells); the
        # faction's own units plus its legacy units from old saves
        def units_of(fid: str) -> Tuple[str, ...]:
            legacy = tuple(r for r in data.LEGACY_UNIT_ROLES.get(fid, ())
                           if r in data.UNIT_ROLES)
            return data.faction_units(fid) + legacy

        top = self.ctx_rect.y + self._header_h() + 4
        for n, cols in ((2, 2), (4, 2), (6, 3), (9, 3)):
            rects = self._grid(n, top, self.ctx_rect.bottom - 6, max_h=62, cols=cols, min_h=34)
            for role in units_of(faction):
                safe_icon(sp, faction, role, rects[0].size)
        for role in units_of(faction):
            safe_icon(sp, faction, role, (40, 26))
        # header pictures for anything that can be selected, enemies included
        for fid in data.FACTION_IDS:
            for role in units_of(fid):
                safe_icon(sp, fid, role, (76, 50))
            for role in data.faction_buildings(fid):
                safe_icon(sp, fid, role, (76, 50))


_MM_FOG_TABLE = bytes([255, 120, 0, 0] + [0] * 252)  # unexplored, explored, -, visible
