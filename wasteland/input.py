"""Map-view mouse / keyboard control for the game scene.

:class:`InputController` owns the selection, control groups, building
placement mode, the selection drag box, command markers and decides which
context cursor is shown. It talks to the simulation only through the World
query and ``cmd_*`` API.

Mouse:
    * left click - select one unit or one building (buildings are always
      selected individually; enemy entities can be selected for inspection)
    * left drag - box-select own units (never buildings); Shift adds
    * Shift + click - add / remove an own unit
    * double click - select all own on-screen units of that type
    * right click - ``cmd_smart`` for selected own units, rally point for a
      selected own producing building; cancels placement mode.
      Ctrl + right click: plain move (e.g. a loaded bomber or a carrying
      transport helicopter that should just fly somewhere).
      Alt + right click with only carrying transport helicopters selected:
      UNLOAD AT - fly there and set down ("unload" cursor; open water known
      to the player shows "invalid" and orders nothing; section 47)
    * middle drag - pan (handled together with the camera)
    * target modes (after an ability button / hotkey of the sidebar): left
      click picks the target, Shift + left click keeps the mode, right click /
      Esc cancels.  ``"salvo"`` (rocket trucks fire at an area), ``"attack"``
      (enemy = attack, ground = attack-move, bombers: bomb run), ``"repair"``
      (bulldozers: own damaged building, engineers: own damaged vehicle),
      ``"sabotage"`` (engineers: enemy building), ``"mark"`` (snipers:
      artillery mark), ``"scanner"`` (helicopters drop a recon scanner),
      ``"recon"`` (com station reveals an area) and ``"launch"`` (cruise
      missile launcher: the first left click locks a VISIBLE target, a
      second click there - or Enter - launches).  The area modes also work
      on the minimap (:data:`MINIMAP_TARGET_MODES`).
    * flamethrowers right-clicking an enemy oil rig set it on fire
      ("ignite" cursor); units with a minimum range (catapult trucks) show
      their range rings and a "too close" hint
    * wall placement (a bulldozer's wall button): press on the first tile,
      drag, release - a straight, snapped line of wall segments is queued

Keys: ``S`` stop, ``H`` / ``Space`` jump to the main building, ``Ctrl+1..9``
store a control group, ``1..9`` recall it (twice quickly: centre on it),
``Shift+1..9`` add it to the selected units, ``Esc`` cancel a box drag /
placement / targeting.  Ability hotkeys live in :mod:`wasteland.hud`.

Invariant: a building or an enemy entity is only ever selected on its own;
every way of changing the selection keeps that (see
:meth:`InputController.enforce_selection_rules`).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import pygame

from . import data, gunship
from .entities import gap
from .mapgen import OIL, SCENERY_GROUND, SCENERY_NAMES, SCENERY_SPEED, WATER
from .settings import TILE
from .ui_widgets import Theme, text

#: edge-scroll cursor names by (dx, dy) direction
SCROLL_CURSORS = {(0, -1): "scroll_n", (1, -1): "scroll_ne", (1, 0): "scroll_e",
                  (1, 1): "scroll_se", (0, 1): "scroll_s", (-1, 1): "scroll_sw",
                  (-1, 0): "scroll_w", (-1, -1): "scroll_nw"}

#: every cursor shape :func:`draw_cursor` knows
CURSORS = ("arrow", "select", "move", "attack", "harvest", "build", "heal", "invalid",
           "rally", "pan", "repair", "pickup", "unload", "bomb", "salvo", "attack_move", "land",
           "repair_building", "field_repair", "sabotage", "mark", "recon", "scanner",
           "missile", "missile_off", "ignite", "force_attack", "attack_ground", "bombard",
           "ram", "designate", "collect", "take_uranium", "deliver_uranium") + \
    tuple(SCROLL_CURSORS.values())

#: ``World.smart_action`` results shown with their own cursor / command marker
SMART_CURSORS = ("bomb", "pickup", "unload", "repair", "land", "harvest", "build",
                 "repair_building", "heal", "field_repair", "sabotage", "attack", "bombard",
                 "ram")

#: ability target modes of :attr:`InputController.target_mode`
TARGET_MODES = ("salvo", "attack", "repair", "sabotage", "mark", "scanner", "recon", "launch",
                "designate", "patrol", "remote", "land", "gun_run", "barrels", "paradrop")
#: section 89: attack runs of the Fire Bomber - press sets the middle of the line, moving
#: the mouse with the button held turns it, letting go gives the order
RUN_MODES = {"gun_run": "guns", "barrels": "barrels"}
#: px (screen) the mouse must leave the pressed point before it turns the line
RUN_TURN_PX = 14
#: target modes that also accept a left click on the minimap (area targets)
MINIMAP_TARGET_MODES = ("salvo", "attack", "mark", "scanner", "recon", "launch", "patrol",
                        "paradrop")
#: cursor of each target mode (``"attack"`` / ``"repair"`` / ``"launch"`` pick
#: theirs per target: ``"launch"`` is ``"missile_off"`` over spots not visible)
TARGET_CURSORS = {"salvo": "salvo", "attack": "attack_ground", "repair": "repair_building",
                  "sabotage": "sabotage", "mark": "mark", "scanner": "scanner",
                  "recon": "recon", "launch": "missile", "designate": "designate",
                  "patrol": "attack_move", "remote": "sabotage", "land": "land",
                  "gun_run": "attack_ground", "barrels": "bomb", "paradrop": "unload"}
#: seconds a cruise missile target lock waits for its confirming click
MISSILE_LOCK_TIME = 5.0

DRAG_THRESHOLD = 5          # px before a left press becomes a box drag
DOUBLE_CLICK_TIME = 0.35    # s
GROUP_DOUBLE_TAP = 0.45     # s: pressing a group key twice centres the camera
MARKER_TIME = 0.7           # s a command marker stays visible
QUEUE_ROUTE_COLOR = (242, 196, 84)    # bulldozer build queue: route line and order badges

_MARK_COLORS = {"move": (110, 240, 120), "attack": (250, 80, 60), "rally": (242, 172, 52),
                "harvest": (242, 172, 52), "build": (250, 210, 70), "heal": (120, 230, 255),
                "repair": (190, 230, 90), "pickup": (110, 210, 255), "unload": (110, 210, 255),
                "bomb": (255, 120, 40), "salvo": (255, 90, 40), "attack_move": (255, 140, 60),
                "land": (110, 210, 255), "repair_building": (190, 230, 90),
                "field_repair": (190, 230, 90), "sabotage": (255, 70, 40),
                "mark": (255, 214, 70), "recon": (120, 230, 255), "scanner": (120, 230, 255),
                "ignite": (255, 120, 40), "launch": (255, 60, 40),
                "force_attack": (255, 196, 40), "attack_ground": (255, 90, 50),
                "bombard": (255, 120, 50), "ram": (255, 150, 60), "designate": (255, 50, 40),
                "collect": (242, 172, 52),
                "take_uranium": (190, 230, 60), "deliver_uranium": (190, 230, 60),
                "patrol": (120, 200, 255), "gun_run": (255, 190, 70),
                "barrels": (255, 120, 40), "paradrop": (110, 210, 255)}
#: section 46: the uranium cursors (``World.smart_action`` aliases them to
#: "collect" / "unload"; :meth:`InputController._uranium_kind` tells them apart)
URANIUM_CURSORS = ("take_uranium", "deliver_uranium")
#: colour of patrol routes
PATROL_COLOR = (120, 200, 255)
#: :meth:`World.attack_action` result -> ATTACK-mode cursor (section 13)
ATTACK_CURSORS = {"attack": "attack", "force_attack": "force_attack",
                  "attack_ground": "attack_ground", "bomb": "bomb", "ram": "ram",
                  "bombard": "bombard"}
#: section 32: ATTACK mode on a standing bridge (``"attack_bridge"``): a
#: neutral target, the yellow force-attack cursor
BRIDGE_ATTACK_CURSOR = "force_attack"
#: section 32: bridge work actions (``World.smart_action`` / the REPAIR mode)
#: -> the cursor they show and the command marker they leave
BRIDGE_WORK_CURSORS = {"rebuild_bridge": "build", "repair_bridge": "repair_building"}
#: section 48: the hover plate line telling a bridge's height (naval units
#: will pass under a high bridge; a standing low one blocks them)
BRIDGE_HIGH_TEXT = "High bridge - ships pass under"
BRIDGE_LOW_TEXT = "Low bridge - blocks ships"
BRIDGE_LOW_DOWN_TEXT = "Low bridge - fallen, ships can pass"
#: section 48: the hover plate of an offshore oil field
OFFSHORE_FIELD_TEXT = "Offshore oil field - needs a Sea Oil Rig (Main Dock + Support Ship)"
#: section 109: title and extra line of a rich oil field
RICH_FIELD_TITLE = "Rich oil field"
RICH_FIELD_NOTE = f"rigs pump {data.RICH_FIELD_PUMP_MULT - 1.0:.0%} faster here"
#: section 109: the hover plate of slow ground, e.g. "Dead forest: ground units 25% slower"
SCENERY_TEXT = {k: f"{name.capitalize()}: ground units {1.0 - SCENERY_SPEED[k]:.0%} slower"
                for k, name in SCENERY_NAMES.items()}


# ---------------------------------------------------------------------------
# cursors
# ---------------------------------------------------------------------------

_cursor_cache: Dict[str, Tuple[pygame.Surface, Tuple[int, int]]] = {}


def _outlined_poly(s, pts, fill, outline=(10, 10, 10), w=2) -> None:
    pygame.draw.polygon(s, outline, pts, 0)
    # shrink: draw fill polygon then outline on top
    pygame.draw.polygon(s, fill, pts, 0)
    pygame.draw.polygon(s, outline, pts, w)


def _make_cursor(kind: str) -> Tuple[pygame.Surface, Tuple[int, int]]:
    S = 34
    s = pygame.Surface((S, S), pygame.SRCALPHA)
    c = S // 2
    dark = (12, 10, 8)
    if kind in ("arrow", "select"):
        pts = [(2, 2), (2, 24), (8, 18), (12, 28), (16, 26), (12, 17), (20, 17)]
        fill = (238, 226, 196) if kind == "arrow" else (150, 250, 160)
        _outlined_poly(s, pts, fill, dark, 2)
        pygame.draw.line(s, (255, 255, 255), (4, 6), (4, 19), 1)
        if kind == "select":
            pygame.draw.circle(s, (150, 250, 160), (25, 25), 6, 2)
        return s, (2, 2)
    if kind == "move":
        col = (110, 240, 120)
        for ang in (0, 90, 180, 270):
            a = math.radians(ang)
            ux, uy = math.cos(a), math.sin(a)
            px, py = -uy, ux
            tip = (c + ux * 5, c + uy * 5)
            base = (c + ux * 14, c + uy * 14)
            pts = [tip, (base[0] + px * 6, base[1] + py * 6), (base[0] - px * 6, base[1] - py * 6)]
            pygame.draw.polygon(s, dark, [(x + 1, y + 1) for x, y in pts])
            pygame.draw.polygon(s, col, pts)
            pygame.draw.polygon(s, dark, pts, 1)
        pygame.draw.circle(s, dark, (c, c), 3)
        pygame.draw.circle(s, col, (c, c), 2)
        return s, (c, c)
    if kind == "attack":
        col = (255, 70, 50)
        pygame.draw.circle(s, dark, (c, c), 12, 4)
        pygame.draw.circle(s, col, (c, c), 12, 2)
        for ang in (0, 90, 180, 270):
            a = math.radians(ang)
            p0 = (c + math.cos(a) * 6, c + math.sin(a) * 6)
            p1 = (c + math.cos(a) * 16, c + math.sin(a) * 16)
            pygame.draw.line(s, dark, p0, p1, 4)
            pygame.draw.line(s, col, p0, p1, 2)
        pygame.draw.circle(s, col, (c, c), 2)
        return s, (c, c)
    if kind == "harvest":
        col = (242, 172, 52)
        drop = [(c, c - 13)]
        for i in range(13):
            a = math.pi * i / 12
            drop.append((c + math.cos(a) * 8, c + 3 + math.sin(a) * 8))
        drop.append((c - 8, c + 3))
        pygame.draw.polygon(s, dark, [(x + 1, y + 1) for x, y in drop])
        pygame.draw.polygon(s, col, drop)
        pygame.draw.polygon(s, dark, drop, 2)
        pygame.draw.line(s, (255, 236, 180), (c - 3, c), (c - 3, c + 5), 2)
        return s, (c, c)
    if kind == "collect":
        # the oil drop of HARVEST, with a plus badge: fetch a loose oil barrel
        col = (242, 172, 52)
        drop = [(c - 3, c - 13)]
        for i in range(13):
            a = math.pi * i / 12
            drop.append((c - 3 + math.cos(a) * 8, c + 3 + math.sin(a) * 8))
        drop.append((c - 11, c + 3))
        pygame.draw.polygon(s, dark, [(x + 1, y + 1) for x, y in drop])
        pygame.draw.polygon(s, col, drop)
        pygame.draw.polygon(s, dark, drop, 2)
        pygame.draw.line(s, (255, 236, 180), (c - 6, c), (c - 6, c + 5), 2)
        bx, by = c + 9, c + 9
        pygame.draw.circle(s, dark, (bx, by), 7)
        pygame.draw.circle(s, (120, 220, 110), (bx, by), 5)
        pygame.draw.line(s, dark, (bx - 3, by), (bx + 3, by), 2)
        pygame.draw.line(s, dark, (bx, by - 3), (bx, by + 3), 2)
        return s, (c, c)
    if kind in ("take_uranium", "deliver_uranium"):
        # section 46: the radiation trefoil with an arrow (up: load the
        # uranium; with a lightning bolt: deliver it for energy)
        col = (236, 206, 46)
        tc = (c - 4, c - 2)
        pygame.draw.circle(s, dark, tc, 12)
        pygame.draw.circle(s, col, tc, 10)
        for k in range(3):
            a0 = math.radians(-90 + k * 120 - 30)
            a1 = math.radians(-90 + k * 120 + 30)
            pts = [(tc[0] + math.cos(a0) * 3, tc[1] + math.sin(a0) * 3)]
            for j in range(5):
                a = a0 + (a1 - a0) * j / 4
                pts.append((tc[0] + math.cos(a) * 8.5, tc[1] + math.sin(a) * 8.5))
            pts.append((tc[0] + math.cos(a1) * 3, tc[1] + math.sin(a1) * 3))
            pygame.draw.polygon(s, dark, pts)
        pygame.draw.circle(s, dark, tc, 2)
        bx, by = c + 10, c + 9
        green = (190, 230, 60)
        if kind == "take_uranium":
            pts = [(bx, by - 8), (bx - 6, by), (bx - 2, by), (bx - 2, by + 7), (bx + 2, by + 7),
                   (bx + 2, by), (bx + 6, by)]
        else:
            pts = [(bx + 2, by - 9), (bx - 5, by + 1), (bx - 1, by + 1), (bx - 3, by + 9),
                   (bx + 5, by - 2), (bx + 1, by - 2)]
        _outlined_poly(s, pts, green, dark, 1)
        return s, (c, c)
    if kind == "build":
        col = (250, 210, 70)
        r = pygame.Rect(c - 11, c - 11, 22, 22)
        for (a, b) in (((r.left, r.top + 7), (r.left, r.top)), ((r.left, r.top), (r.left + 7, r.top)),
                       ((r.right, r.top + 7), (r.right, r.top)), ((r.right, r.top), (r.right - 7, r.top)),
                       ((r.left, r.bottom - 7), (r.left, r.bottom)),
                       ((r.left, r.bottom), (r.left + 7, r.bottom)),
                       ((r.right, r.bottom - 7), (r.right, r.bottom)),
                       ((r.right, r.bottom), (r.right - 7, r.bottom))):
            pygame.draw.line(s, dark, a, b, 5)
            pygame.draw.line(s, col, a, b, 3)
        # hammer
        pygame.draw.line(s, dark, (c - 4, c + 5), (c + 4, c - 3), 5)
        pygame.draw.line(s, (200, 150, 90), (c - 4, c + 5), (c + 4, c - 3), 3)
        head = [(c + 1, c - 8), (c + 8, c - 1), (c + 6, c + 1), (c - 1, c - 6)]
        pygame.draw.polygon(s, dark, head, 0)
        pygame.draw.polygon(s, (200, 200, 205), [(x, y) for x, y in head], 0)
        pygame.draw.polygon(s, dark, head, 1)
        return s, (c, c)
    if kind == "heal":
        col = (240, 240, 240)
        pygame.draw.circle(s, dark, (c, c), 12)
        pygame.draw.circle(s, (60, 170, 90), (c, c), 11)
        for rr in (pygame.Rect(c - 3, c - 8, 6, 16), pygame.Rect(c - 8, c - 3, 16, 6)):
            pygame.draw.rect(s, col, rr)
        pygame.draw.circle(s, dark, (c, c), 12, 1)
        return s, (c, c)
    if kind == "invalid":
        col = (240, 60, 45)
        pygame.draw.circle(s, dark, (c, c), 12, 5)
        pygame.draw.circle(s, col, (c, c), 11, 3)
        a = (c - 8, c + 8)
        b = (c + 8, c - 8)
        pygame.draw.line(s, dark, a, b, 5)
        pygame.draw.line(s, col, a, b, 3)
        return s, (c, c)
    if kind == "rally":
        col = (242, 172, 52)
        pygame.draw.line(s, dark, (c - 4, c + 12), (c - 4, c - 12), 4)
        pygame.draw.line(s, (230, 230, 220), (c - 4, c + 12), (c - 4, c - 12), 2)
        flag = [(c - 3, c - 12), (c + 11, c - 7), (c - 3, c - 2)]
        pygame.draw.polygon(s, col, flag)
        pygame.draw.polygon(s, dark, flag, 1)
        pygame.draw.ellipse(s, dark, (c - 10, c + 9, 12, 6), 2)
        return s, (c - 4, c + 12)
    if kind == "pan":
        col = (238, 226, 196)
        for ang in (0, 90, 180, 270):
            a = math.radians(ang)
            ux, uy = math.cos(a), math.sin(a)
            px, py = -uy, ux
            tip = (c + ux * 15, c + uy * 15)
            base = (c + ux * 8, c + uy * 8)
            pts = [tip, (base[0] + px * 6, base[1] + py * 6), (base[0] - px * 6, base[1] - py * 6)]
            pygame.draw.polygon(s, col, pts)
            pygame.draw.polygon(s, dark, pts, 1)
        pygame.draw.circle(s, col, (c, c), 4)
        pygame.draw.circle(s, dark, (c, c), 4, 1)
        return s, (c, c)
    if kind == "repair":
        # a wrench
        col = (190, 230, 90)
        a, b = (c - 9, c + 9), (c + 5, c - 5)
        pygame.draw.line(s, dark, a, b, 8)
        pygame.draw.line(s, col, a, b, 4)
        pygame.draw.circle(s, dark, (c + 7, c - 7), 8)
        pygame.draw.circle(s, col, (c + 7, c - 7), 6)
        pygame.draw.polygon(s, (0, 0, 0, 0), [(c + 7, c - 7), (c + 15, c - 11), (c + 11, c - 15)])
        jaw = [(c + 7, c - 7), (c + 16, c - 10), (c + 10, c - 16)]
        pygame.draw.polygon(s, (0, 0, 0, 0), jaw)
        pygame.draw.line(s, dark, jaw[1], jaw[0], 1)
        pygame.draw.line(s, dark, jaw[2], jaw[0], 1)
        pygame.draw.circle(s, dark, (c - 9, c + 9), 3)
        return s, (c, c)
    if kind in ("pickup", "unload"):
        # hook on a cable with an arrow (up = lift, down = set down)
        col = (110, 210, 255)
        pygame.draw.line(s, dark, (c - 5, 1), (c - 5, c + 2), 4)
        pygame.draw.line(s, (220, 220, 225), (c - 5, 1), (c - 5, c + 2), 2)
        hook = pygame.Rect(c - 12, c - 2, 13, 13)
        pygame.draw.arc(s, dark, hook.inflate(2, 2), math.pi, 2 * math.pi, 5)
        pygame.draw.arc(s, col, hook, math.pi, 2 * math.pi, 3)
        ax = c + 9
        if kind == "pickup":
            pts = [(ax, c - 12), (ax - 6, c - 4), (ax - 2, c - 4), (ax - 2, c + 6), (ax + 2, c + 6),
                   (ax + 2, c - 4), (ax + 6, c - 4)]
        else:
            pts = [(ax, c + 10), (ax - 6, c + 2), (ax - 2, c + 2), (ax - 2, c - 8), (ax + 2, c - 8),
                   (ax + 2, c + 2), (ax + 6, c + 2)]
            pygame.draw.line(s, dark, (c - 14, c + 14), (c + 14, c + 14), 4)
            pygame.draw.line(s, col, (c - 13, c + 14), (c + 13, c + 14), 2)
        _outlined_poly(s, pts, col, dark, 1)
        return s, (c - 5, c + 8)
    if kind == "bomb":
        # target ring with a falling bomb
        col = (255, 120, 40)
        pygame.draw.ellipse(s, dark, (c - 14, c + 4, 28, 12), 4)
        pygame.draw.ellipse(s, col, (c - 13, c + 5, 26, 10), 2)
        body = pygame.Rect(c - 5, c - 14, 10, 16)
        fins = [(c, c - 12), (c - 6, c - 17), (c + 6, c - 17)]
        pygame.draw.polygon(s, dark, fins)
        pygame.draw.ellipse(s, dark, body.inflate(2, 2))
        pygame.draw.ellipse(s, (70, 70, 64), body)
        pygame.draw.line(s, (170, 170, 160), (body.x + 3, body.y + 4), (body.x + 3, body.y + 10), 2)
        pygame.draw.line(s, col, (c, c + 4), (c, c + 14), 2)
        pygame.draw.line(s, col, (c - 5, c + 10), (c + 5, c + 10), 2)
        return s, (c, c + 10)
    if kind == "salvo":
        # artillery crosshair with four inward arrows
        col = (255, 90, 40)
        pygame.draw.circle(s, dark, (c, c), 14, 4)
        pygame.draw.circle(s, col, (c, c), 14, 2)
        pygame.draw.circle(s, dark, (c, c), 6, 3)
        pygame.draw.circle(s, (255, 220, 120), (c, c), 6, 1)
        for ang in (45, 135, 225, 315):
            a = math.radians(ang)
            ux, uy = math.cos(a), math.sin(a)
            p0, p1 = (c + ux * 9, c + uy * 9), (c + ux * 17, c + uy * 17)
            pygame.draw.line(s, dark, p0, p1, 4)
            pygame.draw.line(s, col, p0, p1, 2)
        pygame.draw.circle(s, (255, 240, 200), (c, c), 1)
        return s, (c, c)
    if kind in ("missile", "missile_off"):
        # cruise missile target: a big square reticle with corner brackets;
        # red with a bar when the spot is not visible (cannot be targeted)
        col = (255, 196, 60) if kind == "missile" else (250, 60, 45)
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x0, y0 = c + sx * 15, c + sy * 15
            for w, cc in ((4, dark), (2, col)):
                pygame.draw.line(s, cc, (x0, y0), (x0 - sx * 7, y0), w)
                pygame.draw.line(s, cc, (x0, y0), (x0, y0 - sy * 7), w)
        pygame.draw.circle(s, dark, (c, c), 7, 4)
        pygame.draw.circle(s, col, (c, c), 7, 2)
        for ang in (0, 90, 180, 270):
            a = math.radians(ang)
            p0, p1 = (c + math.cos(a) * 3, c + math.sin(a) * 3), \
                (c + math.cos(a) * 11, c + math.sin(a) * 11)
            pygame.draw.line(s, col, p0, p1, 1)
        if kind == "missile_off":
            pygame.draw.line(s, dark, (c - 12, c + 12), (c + 12, c - 12), 5)
            pygame.draw.line(s, col, (c - 12, c + 12), (c + 12, c - 12), 3)
        else:
            pygame.draw.circle(s, (255, 80, 40), (c, c), 2)
        return s, (c, c)
    if kind in ("force_attack", "attack_ground"):
        # force attack (section 13): an amber crosshair with a warning sign over
        # an own / neutral target (friendly fire), a red crosshair over a
        # ground target cross on the floor for a plain ground point
        col = (255, 196, 40) if kind == "force_attack" else (255, 80, 50)
        if kind == "attack_ground":
            box = pygame.Rect(c - 11, c + 2, 22, 10)
            pygame.draw.ellipse(s, dark, box.inflate(2, 2), 3)
            pygame.draw.ellipse(s, (255, 150, 90), box, 1)
            pygame.draw.line(s, dark, (c - 5, c + 4), (c + 5, c + 10), 3)
            pygame.draw.line(s, dark, (c - 5, c + 10), (c + 5, c + 4), 3)
            pygame.draw.line(s, col, (c - 4, c + 5), (c + 4, c + 9), 1)
            pygame.draw.line(s, col, (c - 4, c + 9), (c + 4, c + 5), 1)
        pygame.draw.circle(s, dark, (c, c), 12, 4)
        pygame.draw.circle(s, col, (c, c), 12, 2)
        for ang in (0, 90, 180, 270):
            a = math.radians(ang)
            p0 = (c + math.cos(a) * 6, c + math.sin(a) * 6)
            p1 = (c + math.cos(a) * 16, c + math.sin(a) * 16)
            pygame.draw.line(s, dark, p0, p1, 4)
            pygame.draw.line(s, col, p0, p1, 2)
        pygame.draw.circle(s, col, (c, c), 2)
        if kind == "force_attack":
            tri = [(c + 10, c + 4), (c + 3, c + 16), (c + 17, c + 16)]
            _outlined_poly(s, tri, (255, 210, 60), dark, 1)
            pygame.draw.line(s, dark, (c + 10, c + 8), (c + 10, c + 12), 2)
            pygame.draw.circle(s, dark, (c + 10, c + 14), 1)
        return s, (c, c)
    if kind == "bombard":
        # artillery on a sniper mark: a dashed mark ring, the crosshair and
        # shells landing scattered over the area
        col = (255, 120, 50)
        for i in range(0, 16, 2):
            a0, a1 = i * math.pi / 8, (i + 1) * math.pi / 8
            p0 = (c + math.cos(a0) * 14, c + math.sin(a0) * 14)
            p1 = (c + math.cos(a1) * 14, c + math.sin(a1) * 14)
            pygame.draw.line(s, dark, p0, p1, 4)
            pygame.draw.line(s, col, p0, p1, 2)
        for ang in (0, 90, 180, 270):
            a = math.radians(ang)
            p0 = (c + math.cos(a) * 3, c + math.sin(a) * 3)
            p1 = (c + math.cos(a) * 9, c + math.sin(a) * 9)
            pygame.draw.line(s, dark, p0, p1, 3)
            pygame.draw.line(s, (255, 214, 70), p0, p1, 1)
        for dx, dy in ((-7, -6), (6, -3), (-2, 8), (8, 7)):
            pygame.draw.circle(s, dark, (c + dx, c + dy), 3)
            pygame.draw.circle(s, (255, 200, 90), (c + dx, c + dy), 2)
        return s, (c, c)
    if kind == "ram":
        # the bulldozer blade hitting a wall: a thick blade with impact lines
        col = (255, 110, 50)
        blade = pygame.Rect(c - 13, c - 2, 18, 8)
        pygame.draw.rect(s, dark, blade.inflate(4, 4), border_radius=2)
        pygame.draw.rect(s, (226, 182, 60), blade, border_radius=2)
        pygame.draw.line(s, (120, 96, 40), (blade.left + 2, blade.bottom - 2),
                         (blade.right - 2, blade.bottom - 2), 2)
        pygame.draw.line(s, dark, (c - 6, c + 6), (c - 6, c + 13), 4)
        pygame.draw.line(s, (170, 170, 170), (c - 6, c + 6), (c - 6, c + 13), 2)
        wall = pygame.Rect(c + 8, c - 12, 6, 22)
        pygame.draw.rect(s, dark, wall.inflate(2, 2))
        pygame.draw.rect(s, (150, 140, 128), wall)
        for y in (c - 6, c + 1):
            pygame.draw.line(s, dark, (wall.left, y), (wall.right, y), 1)
        for a in (-0.7, 0.0, 0.7):
            p0 = (c + 6 + math.cos(a + math.pi) * 2, c + 2 + math.sin(a + math.pi) * 2)
            p1 = (c + 6 + math.cos(a + math.pi) * 9, c - 9 + math.sin(a) * 5)
            pygame.draw.line(s, dark, p0, p1, 3)
            pygame.draw.line(s, col, p0, p1, 1)
        return s, (c, c)
    if kind == "ignite":
        # a flame inside the attack ring: set an oil rig on fire
        col = (255, 120, 40)
        pygame.draw.circle(s, dark, (c, c), 13, 4)
        pygame.draw.circle(s, col, (c, c), 13, 2)
        pts = [(c - 7, c + 8), (c - 8, c), (c - 4, c - 4), (c - 2, c + 1), (c + 1, c - 11),
               (c + 4, c - 3), (c + 6, c - 6), (c + 8, c + 1), (c + 7, c + 8)]
        _outlined_poly(s, pts, (250, 130, 40), dark, 1)
        pygame.draw.polygon(s, (255, 226, 120), [(c - 3, c + 7), (c - 2, c + 1), (c + 1, c - 4),
                                                 (c + 4, c + 2), (c + 4, c + 7)])
        return s, (c, c)
    if kind == "attack_move":
        # the attack crosshair in orange with a small move arrow (attack-move)
        col = (255, 140, 50)
        pygame.draw.circle(s, dark, (c, c), 10, 4)
        pygame.draw.circle(s, col, (c, c), 10, 2)
        for ang in (0, 90, 180, 270):
            a = math.radians(ang)
            p0 = (c + math.cos(a) * 5, c + math.sin(a) * 5)
            p1 = (c + math.cos(a) * 13, c + math.sin(a) * 13)
            pygame.draw.line(s, dark, p0, p1, 4)
            pygame.draw.line(s, col, p0, p1, 2)
        pts = [(c + 16, c + 9), (c + 9, c + 16), (c + 11, c + 11)]
        tail = ((c + 6, c + 6), (c + 11, c + 11))
        pygame.draw.line(s, dark, *tail, 4)
        pygame.draw.line(s, (110, 240, 120), *tail, 2)
        _outlined_poly(s, [(c + 16, c + 16), pts[0], pts[1]], (110, 240, 120), dark, 1)
        return s, (c, c)
    if kind == "land":
        # heliport sign: an "H" in a ring with a down arrow
        col = (110, 210, 255)
        pygame.draw.circle(s, dark, (c, c + 2), 12, 4)
        pygame.draw.circle(s, col, (c, c + 2), 12, 2)
        for x in (c - 5, c + 5):
            pygame.draw.line(s, dark, (x, c - 4), (x, c + 8), 4)
            pygame.draw.line(s, col, (x, c - 4), (x, c + 8), 2)
        pygame.draw.line(s, dark, (c - 5, c + 2), (c + 5, c + 2), 4)
        pygame.draw.line(s, col, (c - 5, c + 2), (c + 5, c + 2), 2)
        _outlined_poly(s, [(c, c - 11), (c - 5, c - 16), (c + 5, c - 16)], col, dark, 1)
        return s, (c, c + 2)
    if kind in ("repair_building", "field_repair"):
        # the repair wrench with a small building (bulldozer) or wheel (engineer)
        img, hot = _make_cursor("repair")
        s.blit(img, (0, 0))
        col = (250, 210, 70)
        if kind == "repair_building":
            body = pygame.Rect(c - 15, c + 4, 12, 9)
            pygame.draw.rect(s, dark, body.inflate(2, 2))
            pygame.draw.rect(s, col, body)
            pygame.draw.polygon(s, dark, [(c - 16, c + 5), (c - 9, c - 2), (c - 2, c + 5)])
            pygame.draw.polygon(s, col, [(c - 14, c + 4), (c - 9, c), (c - 4, c + 4)])
            pygame.draw.rect(s, dark, (c - 11, c + 8, 4, 5))
        else:
            pygame.draw.circle(s, dark, (c - 9, c + 9), 7)
            pygame.draw.circle(s, col, (c - 9, c + 9), 6, 3)
            pygame.draw.circle(s, dark, (c - 9, c + 9), 2)
        return s, hot
    if kind == "sabotage":
        # a bundle of dynamite with a burning fuse
        for i, x in enumerate((c - 8, c - 2, c + 4)):
            r = pygame.Rect(x, c - 6, 6, 18)
            pygame.draw.rect(s, dark, r.inflate(2, 2), border_radius=2)
            pygame.draw.rect(s, (210, 40, 30) if i != 1 else (235, 60, 40), r, border_radius=2)
        pygame.draw.line(s, dark, (c - 9, c + 4), (c + 10, c + 4), 3)
        pygame.draw.line(s, (60, 50, 40), (c - 9, c + 4), (c + 10, c + 4), 1)
        pygame.draw.lines(s, (230, 220, 200), False, [(c + 1, c - 7), (c + 3, c - 11),
                                                       (c + 8, c - 12)], 2)
        pygame.draw.circle(s, (255, 230, 90), (c + 10, c - 13), 3)
        pygame.draw.circle(s, (255, 120, 40), (c + 10, c - 13), 2)
        return s, (c, c + 2)
    if kind == "mark":
        # a diamond reticle in a ring (artillery mark)
        col = (255, 214, 70)
        pygame.draw.circle(s, dark, (c, c), 14, 3)
        for i in range(0, 16, 2):
            a0, a1 = i * math.pi / 8, (i + 1) * math.pi / 8
            pygame.draw.line(s, col, (c + math.cos(a0) * 13, c + math.sin(a0) * 13),
                             (c + math.cos(a1) * 13, c + math.sin(a1) * 13), 2)
        dia = [(c, c - 7), (c + 7, c), (c, c + 7), (c - 7, c)]
        pygame.draw.polygon(s, dark, dia, 4)
        pygame.draw.polygon(s, col, dia, 2)
        pygame.draw.circle(s, (255, 90, 40), (c, c), 2)
        return s, (c, c)
    if kind == "designate":
        # a laser crosshair with a red dot in its centre (sniper designation)
        col = (255, 60, 50)
        pygame.draw.circle(s, dark, (c, c), 13, 4)
        pygame.draw.circle(s, col, (c, c), 12, 2)
        for ang in (0, 90, 180, 270):
            a = math.radians(ang)
            p0 = (c + math.cos(a) * 6, c + math.sin(a) * 6)
            p1 = (c + math.cos(a) * 16, c + math.sin(a) * 16)
            pygame.draw.line(s, dark, p0, p1, 4)
            pygame.draw.line(s, (255, 220, 210), p0, p1, 2)
        pygame.draw.circle(s, dark, (c, c), 5)
        pygame.draw.circle(s, (255, 30, 20), (c, c), 4)
        pygame.draw.circle(s, (255, 210, 190), (c - 1, c - 1), 1)
        return s, (c, c)
    if kind == "recon":
        # radar ring with sweep arcs (com station recon)
        col = (120, 230, 255)
        pygame.draw.circle(s, dark, (c, c), 14, 3)
        pygame.draw.circle(s, col, (c, c), 13, 1)
        for rr in (5, 9):
            box = pygame.Rect(c - rr, c - rr, 2 * rr, 2 * rr)
            pygame.draw.arc(s, dark, box.inflate(2, 2), -0.4, 1.4, 4)
            pygame.draw.arc(s, col, box, -0.4, 1.4, 2)
        pygame.draw.line(s, dark, (c, c), (c + 11, c - 6), 3)
        pygame.draw.line(s, (200, 255, 230), (c, c), (c + 11, c - 6), 1)
        pygame.draw.circle(s, (200, 255, 230), (c, c), 2)
        return s, (c, c)
    if kind == "scanner":
        # a box with an antenna and a down arrow (recon scanner drop)
        col = (120, 230, 255)
        box = pygame.Rect(c - 7, c + 1, 14, 10)
        pygame.draw.rect(s, dark, box.inflate(2, 2))
        pygame.draw.rect(s, (150, 140, 110), box)
        pygame.draw.line(s, dark, (c + 3, c + 1), (c + 6, c - 8), 3)
        pygame.draw.line(s, (220, 220, 210), (c + 3, c + 1), (c + 6, c - 8), 1)
        pygame.draw.circle(s, (255, 80, 60), (c + 6, c - 9), 2)
        pygame.draw.ellipse(s, dark, (c - 13, c + 10, 26, 8), 3)
        pygame.draw.ellipse(s, col, (c - 12, c + 11, 24, 6), 1)
        _outlined_poly(s, [(c - 8, c - 2), (c - 13, c - 8), (c - 10, c - 8), (c - 10, c - 14),
                           (c - 6, c - 14), (c - 6, c - 8), (c - 3, c - 8)], col, dark, 1)
        return s, (c, c + 14)
    if kind.startswith("scroll_"):
        # a big arrow pointing in the scroll direction; the hotspot is its tip
        d = next((k for k, v in SCROLL_CURSORS.items() if v == kind), (1, 0))
        n = math.hypot(*d)
        ux, uy = d[0] / n, d[1] / n
        px, py = -uy, ux
        tip = (c + ux * 15, c + uy * 15)
        neck = (c + ux * 3, c + uy * 3)
        tail = (c - ux * 13, c - uy * 13)
        pts = [tip, (neck[0] + px * 10, neck[1] + py * 10), (neck[0] + px * 4, neck[1] + py * 4),
               (tail[0] + px * 4, tail[1] + py * 4), (tail[0] - px * 4, tail[1] - py * 4),
               (neck[0] - px * 4, neck[1] - py * 4), (neck[0] - px * 10, neck[1] - py * 10)]
        _outlined_poly(s, pts, (250, 210, 70), dark, 2)
        return s, (int(round(tip[0])), int(round(tip[1])))
    return _make_cursor("arrow")


def cursor_image(kind: str) -> Tuple[pygame.Surface, Tuple[int, int]]:
    """Cached ``(surface, hotspot)`` of a cursor shape."""
    img = _cursor_cache.get(kind)
    if img is None:
        img = _make_cursor(kind if kind in CURSORS else "arrow")
        _cursor_cache[kind] = img
    return img


def draw_cursor(surf: pygame.Surface, kind: str, pos, t: float = 0.0) -> None:
    """Draw the cursor ``kind`` with its hotspot at ``pos``.

    Attack / invalid cursors pulse slightly (``t`` = seconds).
    """
    img, (hx, hy) = cursor_image(kind)
    if kind in ("attack", "move", "bomb", "salvo", "attack_move", "sabotage", "force_attack",
                "attack_ground", "bombard", "ram") and t:
        k = 1.0 + 0.08 * math.sin(t * 9.0)
        w = int(img.get_width() * k)
        img = pygame.transform.smoothscale(img, (w, w))
        hx, hy = int(hx * k), int(hy * k)
    surf.blit(img, (int(pos[0]) - hx, int(pos[1]) - hy))


def _dashed_circle(surf: pygame.Surface, col, center, radius: float, segments: int = 64) -> None:
    """Dashed ring (``col`` may carry an alpha: drawn through a temporary layer)."""
    cx, cy = center
    vr = surf.get_clip()
    box = pygame.Rect(int(cx - radius - 2), int(cy - radius - 2), int(2 * radius + 4),
                      int(2 * radius + 4))
    if not box.colliderect(vr):
        return
    # the layer only covers the visible part of the ring: a big ring (artillery
    # mark range, high ground) would otherwise allocate and blend a surface of
    # thousands of pixels square every frame
    clip = box.clip(vr)
    if len(col) < 4 or col[3] >= 255:
        layer, ox, oy = surf, cx, cy               # opaque: draw straight onto the screen
    else:
        layer = pygame.Surface(clip.size, pygame.SRCALPHA)
        ox, oy = cx - clip.x, cy - clip.y
    lw, lh = layer.get_size() if layer is not surf else (0, 0)
    for i in range(0, segments, 2):
        a0 = 2 * math.pi * i / segments
        a1 = 2 * math.pi * (i + 1) / segments
        p0 = (ox + math.cos(a0) * radius, oy + math.sin(a0) * radius)
        p1 = (ox + math.cos(a1) * radius, oy + math.sin(a1) * radius)
        if layer is not surf and (max(p0[0], p1[0]) < -2 or min(p0[0], p1[0]) > lw + 2
                                  or max(p0[1], p1[1]) < -2 or min(p0[1], p1[1]) > lh + 2):
            continue                                # dash off screen
        pygame.draw.line(layer, col, p0, p1, 2)
    if layer is not surf:
        surf.blit(layer, clip.topleft)


def _elev_ring(surf: pygame.Surface, col, center, rng: float, e, extra: float = 0.0) -> None:
    """High ground (section 45): a fainter, finer ring at ``e``'s range
    ``rng`` times its high-ground factor against level-0 ground (nothing
    when ``e`` does not stand above the lowest ground)."""
    fn = getattr(e, "elev_top_mult", None)
    k = fn() if fn is not None else 1.0
    if rng > 0 and k > 1.0:
        _dashed_circle(surf, col, center, rng * k + extra, 128)


def _dashed_line(surf: pygame.Surface, col, a, b, dash: int = 8, width: int = 2) -> None:
    ax, ay = a
    bx, by = b
    d = math.hypot(bx - ax, by - ay)
    if d < 1:
        return
    ux, uy = (bx - ax) / d, (by - ay) / d
    t = 0.0
    while t < d:
        t1 = min(d, t + dash)
        pygame.draw.line(surf, col, (ax + ux * t, ay + uy * t), (ax + ux * t1, ay + uy * t1),
                         width)
        t += dash * 2


# ---------------------------------------------------------------------------
# controller
# ---------------------------------------------------------------------------

class InputController:
    """Selection, commands and placement for the human player of ``game``.

    ``game`` must provide ``world``, ``pid``, ``camera``, ``app`` (with
    ``mouse_pos``, ``shift_held()``, ``ctrl_held()``) and ``notify(text, kind)``;
    ``game.sound`` (optional) is used for UI feedback.
    """

    def __init__(self, game):
        self.game = game
        self.selection: Set[int] = set()
        self.groups: Dict[int, List[int]] = {}
        self.placement_role: Optional[str] = None
        self.placement_tile: Optional[Tuple[int, int]] = None
        #: ability targeting in progress (one of :data:`TARGET_MODES`), or None
        self.target_mode: Optional[str] = None
        #: patrol route being set up (world points; Shift+click adds one, a plain
        #: click or Enter / right-click starts the patrol)
        self.patrol_points: List[Tuple[float, float]] = []
        self._apply_keep = False
        #: wall placement: first tile of the line being dragged (None: no drag)
        self.wall_start: Optional[Tuple[int, int]] = None
        #: section 89: the pressed middle of an attack run's line (world, screen)
        self.run_start: Optional[Tuple[float, float]] = None
        self._wall_shift = False
        self._wall_ctrl = False
        #: a Ctrl + click queued a building: placement ends when Ctrl is released
        self.queue_placing = False
        self._hover_still = 0.0            # s the mouse rested on the same map tile
        self._hover_tile: Optional[Tuple[int, int]] = None
        self.hover_id: Optional[int] = None
        self.markers: List[list] = []        # [wx, wy, kind, age]
        self.time = 0.0
        self._press: Optional[Tuple[int, int]] = None      # screen pos of a left press
        self._press_world: Optional[Tuple[float, float]] = None   # same point in the world
        self._press_shift = False
        self.drag_rect: Optional[pygame.Rect] = None
        #: cruise missile target waiting for its confirming click: (wx, wy, deadline)
        self.missile_lock: Optional[Tuple[float, float, float]] = None
        #: section 14: the designated unit a missile lock follows (homing missile)
        self.missile_lock_target: Optional[int] = None
        self._target_minimap = False         # the target click came from the minimap
        self._last_click: Tuple[float, Optional[int]] = (-10.0, None)
        self._last_group: Tuple[Optional[int], float] = (None, -10.0)

    # ------------------------------------------------------------------
    # convenience
    # ------------------------------------------------------------------
    @property
    def world(self):
        return self.game.world

    @property
    def pid(self) -> int:
        return self.game.pid

    @property
    def camera(self):
        return self.game.camera

    def entities(self) -> List[object]:
        """Selected alive entities (stable id order)."""
        w = self.world
        out = []
        for i in sorted(self.selection):
            e = w.get(i)
            if e is not None and e.alive:
                out.append(e)
        return out

    def own_units(self) -> List[object]:
        """Selected alive units owned by the human player."""
        return [e for e in self.entities() if e.kind == "unit" and e.owner == self.pid]

    def own_unit_ids(self) -> List[int]:
        return [e.id for e in self.own_units()]

    def selected_building(self):
        """The single selected building (any owner), or None."""
        ents = self.entities()
        if len(ents) == 1 and ents[0].kind == "building":
            return ents[0]
        return None

    def selected_dozers(self) -> List[object]:
        return [u for u in self.own_units() if u.builds]

    def prune(self) -> None:
        """Drop dead / vanished entities from the selection and groups."""
        w = self.world
        dead = [i for i in self.selection if (w.get(i) is None or not w.get(i).alive)]
        for i in dead:
            self.selection.discard(i)
        if dead:
            for k in list(self.groups):
                # a vehicle hanging under a helicopter is off the map for now,
                # but it stays in its control groups
                self.groups[k] = [i for i in self.groups[k]
                                  if w.get(i) is not None or self._carried(i)]
        # enemies that disappeared into the fog cannot stay selected
        for e in self.entities():
            if e.owner != self.pid and not w.is_visible_to(e, self.pid):
                self.selection.discard(e.id)
        self.enforce_selection_rules()
        if self.placement_role and not self.selected_dozers():
            self.cancel_placement()
        if self.target_mode and not self.target_actors():
            self.cancel_target_mode()

    def _carried(self, uid: int) -> bool:
        carrier_of = getattr(self.world, "carrier_of", None)
        return carrier_of is not None and carrier_of(uid) is not None

    def enforce_selection_rules(self) -> None:
        """Buildings and enemy entities are only ever selected on their own.

        A selection of several entities may only hold own units; if anything
        else slipped in, the own units are kept (or, if there are none, the
        first entity alone).
        """
        ents = self.entities()
        if len(ents) <= 1:
            return
        units = [e for e in ents if e.kind == "unit" and e.owner == self.pid]
        if len(units) == len(ents):
            return
        self.selection = {e.id for e in units} if units else {ents[0].id}

    # ------------------------------------------------------------------
    # selection
    # ------------------------------------------------------------------
    def clear_selection(self) -> None:
        self.selection.clear()

    def _mixed_selection(self) -> bool:
        """Does the current selection hold a building or a foreign entity?"""
        return any(x.kind == "building" or x.owner != self.pid for x in self.entities())

    def select_ids(self, ids, add: bool = False) -> None:
        """Select ``ids`` (``add``: extend the selection).

        The single-selection rule for buildings and enemies is kept: adding
        to such a selection, or adding a building / enemy to anything,
        replaces the selection instead.
        """
        ids = [int(i) for i in ids]
        if add:
            w = self.world
            new = [w.get(i) for i in ids]
            if self._mixed_selection() or any(
                    e is not None and (e.kind != "unit" or e.owner != self.pid) for e in new):
                add = False
        if not add:
            self.selection.clear()
        self.selection.update(ids)
        self.enforce_selection_rules()
        self.cancel_placement()

    def click_select(self, e, shift: bool) -> None:
        """Selection rules for clicking entity ``e`` (or empty ground)."""
        if e is None:
            if not shift:
                self.selection.clear()
            return
        own_unit = e.kind == "unit" and e.owner == self.pid
        if not own_unit:
            # buildings and enemy entities are always selected individually
            self.selection = {e.id}
            return
        if shift:
            if self._mixed_selection():
                self.selection.clear()
            if e.id in self.selection:
                self.selection.discard(e.id)
            else:
                self.selection.add(e.id)
        else:
            self.selection = {e.id}

    def select_same_type_on_screen(self, e, add: bool = False) -> None:
        """Double click: all own units of ``e``'s role inside the view.

        ``add`` (Shift + double click) keeps the current selection and adds
        them to it - unless that selection holds a building or an enemy,
        which is never merged with units.
        """
        rect = self.camera.world_rect()
        units = self.world.units_in_rect(rect, self.pid)
        ids = {u.id for u in units if u.role == e.role} | {e.id}
        if add and not self._mixed_selection():
            self.selection |= ids
        else:
            self.selection = ids

    def box_select(self, screen_rect: pygame.Rect, shift: bool) -> None:
        """Box-select own units inside a rectangle given in screen pixels."""
        r = pygame.Rect(screen_rect)
        r.normalize()
        x0, y0 = self.camera.screen_to_world(r.x, r.y)
        self.box_select_world((x0, y0, r.w, r.h), shift)

    def box_select_world(self, world_rect, shift: bool) -> None:
        """Box-select own units inside a rectangle given in world pixels."""
        units = self.world.units_in_rect(world_rect, self.pid)
        ids = {u.id for u in units}
        if shift:
            if self._mixed_selection():
                self.selection.clear()
            self.selection |= ids
        else:
            self.selection = ids

    # ------------------------------------------------------------------
    # commands
    # ------------------------------------------------------------------
    def _add_marker(self, wx: float, wy: float, kind: str) -> None:
        self.markers.append([wx, wy, kind, 0.0])
        if len(self.markers) > 12:
            self.markers.pop(0)

    def command_at(self, wx: float, wy: float, force_move: bool = False,
                   minimap: bool = False) -> bool:
        """Right-click at world point: smart command / rally point.

        ``force_move`` (Ctrl + right click) always issues a plain move.  A
        ``minimap`` right-click (move cursor) never starts a bomb run: a
        bomber selection just flies there.
        """
        w = self.world
        ids = self.own_unit_ids()
        if ids and not minimap:
            ua = self.unload_at_kind(wx, wy)
            if ua:
                if ua == "unload":
                    w.cmd_unload(ids, wx, wy)
                    self._add_marker(wx, wy, "unload")
                    self._ui_sound()
                return True
        if ids:
            if minimap and not force_move:
                force_move = w.smart_action(ids, wx, wy) == "bomb"
            if force_move:
                w.cmd_move(ids, wx, wy)
                self._add_marker(wx, wy, "move")
                self._ui_sound()
                return True
            target = w.entity_at(wx, wy, visible_to=self.pid)
            kind = self._command_kind(target, wx, wy)
            if self._dozers_fix(target):
                w.cmd_repair_building(ids, target.id)
            else:
                w.cmd_smart(ids, wx, wy)
            br = self._bridge_work_at(wx, wy) if target is None else None
            if br is not None and kind in ("build", "repair_building"):
                # section 32: bulldozers sent to rebuild / repair a bridge
                cx, cy = w.bridge_centre(br["id"])
                self._add_marker(cx, cy, kind)
            elif target is not None and (kind in SMART_CURSORS or kind == "ignite") \
                    and kind not in ("unload", "bomb"):
                self._add_marker(target.x, target.y, kind)
            elif kind in ("bomb", "unload", "pickup", "bombard"):
                self._add_marker(wx, wy, kind)
            elif kind == "collect":
                b = w.barrel_at(wx, wy, self.pid)
                b = b or w.wreck_at(wx, wy, self.pid)
                self._add_marker(b["x"] if b else wx, b["y"] if b else wy, "collect")
            elif kind in URANIUM_CURSORS:
                c = w.uranium_at(wx, wy, self.pid) if target is None else None
                mx, my = (target.x, target.y) if target is not None else (
                    (c["x"], c["y"]) if c is not None else (wx, wy))
                self._add_marker(mx, my, kind)
            else:
                self._add_marker(wx, wy, "move")
            self._ui_sound()
            return True
        b = self.selected_building()
        if b is not None and b.owner == self.pid and not minimap:
            enemy = self._tower_target(b, wx, wy)
            if enemy is not None:
                # an own armed building (tower) takes an enemy in its range
                w.cmd_attack([b.id], enemy.id)
                self._add_marker(enemy.x, enemy.y, "attack")
                self._ui_sound()
                return True
        if b is not None and b.owner == self.pid and b.defn.produces:
            w.cmd_set_rally(b.id, wx, wy)
            self._add_marker(wx, wy, "rally")
            self._ui_sound()
            return True
        return False

    def stop(self) -> None:
        ids = self.own_unit_ids()
        if ids:
            self.world.cmd_stop(ids)

    # ------------------------------------------------------------------
    # ability targeting (salvo, attack, repair, sabotage, mark, scanner, recon)
    # ------------------------------------------------------------------
    def salvo_trucks(self, ready_only: bool = False) -> List[object]:
        """Selected own rocket trucks (only those that can fire now)."""
        w = self.world
        trucks = [u for u in self.own_units() if u.defn.salvo is not None]
        if ready_only:
            trucks = [u for u in trucks if w.can_salvo(u.id)[0]]
        return trucks

    @staticmethod
    def can_attack_now(u) -> bool:
        """Can unit ``u`` carry out an ATTACK order (weapons, a bulldozer's
        blade, or a bomber-mode heavy helicopter without cargo)?"""
        d = u.defn
        if d.is_object:
            return False
        if u.weapons or getattr(d, "can_ram", False):
            return True
        return (d.bomb_load is not None and u.heli_mode == "bomber"
                and not getattr(u, "has_cargo", u.carried is not None))

    def own_armed_building(self):
        """The selected own completed armed building (tower), or None."""
        b = self.selected_building()
        if b is not None and b.owner == self.pid and b.complete and b.weapons:
            return b
        return None

    def own_command_building(self, ability: str):
        """The selected own completed building with ``BuildingDef.<ability>``."""
        b = self.selected_building()
        if (b is not None and b.owner == self.pid and b.complete
                and getattr(b.defn, ability, None) is not None):
            return b
        return None

    def target_actors(self, mode: Optional[str] = None) -> List[object]:
        """The selected own entities a target mode acts with (empty: the mode
        is not available for the current selection)."""
        mode = mode or self.target_mode
        units = self.own_units()
        if mode == "salvo":
            return self.salvo_trucks(ready_only=True)
        if mode == "attack":
            att = [u for u in units if self.can_attack_now(u)]
            if att:
                return att
            b = self.own_armed_building()
            return [b] if b is not None and not units else []
        if mode == "repair":
            return [u for u in units if u.can_fix_buildings or u.defn.can_field_repair]
        if mode == "sabotage":
            return [u for u in units if u.defn.can_sabotage]
        if mode == "remote":
            return [u for u in units if u.defn.remote_charge is not None]
        if mode == "mark":
            return [u for u in units if u.defn.can_mark]
        if mode == "scanner":
            return [u for u in units if u.defn.scanner is not None and u.scanners > 0
                    and getattr(u, "carried_by", None) is None]
        if mode == "recon":
            b = self.own_command_building("recon")
            return [b] if b is not None else []
        if mode == "launch":
            b = self.own_command_building("missile")
            return [b] if b is not None else []
        if mode == "designate":
            # snipers, and fortified Recon Outposts (section 34)
            return [u for u in units if self.world.designator(u)
                    and getattr(u, "carried_by", None) is None]
        if mode == "patrol":
            return [u for u in units if self.can_patrol(u)]
        if mode == "land":
            return [u for u in units if u.is_air and "land" in u.defn.abilities
                    and not u.has_cargo and getattr(u, "carried_by", None) is None]
        if mode in RUN_MODES:
            return [u for u in units if u.defn.bomber is not None]
        if mode == "paradrop":
            return [u for u in units if self.can_paradrop(u)]
        return []

    @staticmethod
    def can_paradrop(u) -> bool:
        """A flying transport with infantry on board (section 89)."""
        return bool(u.defn.flying and u.defn.can_transport and u.passengers)

    @staticmethod
    def can_patrol(u) -> bool:
        """Mobile units patrol; bulldozers (builders), scanner boxes and
        cargo do not."""
        return (not u.immobile and not u.defn.is_object and not u.defn.can_build
                and u.defn.gunship is None          # (a gunship circles a point instead)
                and getattr(u, "carried_by", None) is None)

    def begin_target(self, mode: str) -> bool:
        """Enter target mode ``mode`` (needs selected entities that can use it)."""
        if mode == "salvo":
            return self.begin_salvo()
        if mode not in TARGET_MODES or not self.target_actors(mode):
            return False
        if mode == "recon":
            ok, reason = self.world.can_recon(self.target_actors(mode)[0].id)
            if not ok:
                self.game.notify(reason or "Recon not ready", "warn")
                return False
        if mode == "scanner" and getattr(self.world, "storm_active", False):
            self.game.notify("Sandstorm - no recon", "warn")     # (section 27)
            return False
        if mode == "launch":
            ok, reason = self.world.can_launch_missile(self.target_actors(mode)[0].id)
            if not ok:
                if reason.startswith("Loading"):
                    reason = f"Missile not ready ({reason.lower()})"
                elif reason == "Disabled":
                    reason = "The launcher is disabled"
                self.game.notify(reason or "No missile ready", "warn")
                return False
        self.cancel_placement()
        self.cancel_drag()
        self.target_mode = mode
        self.missile_lock = None
        self.missile_lock_target = None
        return True

    def begin_salvo(self) -> bool:
        """Enter salvo targeting (needs a selected rocket truck that is ready)."""
        if not self.salvo_trucks(ready_only=True):
            return False
        self.cancel_placement()
        self.cancel_drag()
        self.target_mode = "salvo"
        return True

    def cancel_target_mode(self) -> None:
        self.target_mode = None
        self.run_start = None
        self.patrol_points = []
        self.missile_lock = None
        self.missile_lock_target = None

    def fire_salvo(self, wx: float, wy: float) -> int:
        """Left click in salvo targeting: the ready trucks fire at (wx, wy)."""
        ids = [u.id for u in self.salvo_trucks(ready_only=True)]
        n = self.world.cmd_salvo(ids, wx, wy) if ids else 0
        if n:
            self._add_marker(wx, wy, "salvo")
            self._ui_sound()
        else:
            self.game.notify("No rocket truck ready", "warn")
        return n

    def apply_target(self, wx: float, wy: float, minimap: bool = False,
                     keep: bool = False) -> bool:
        """Left click at world point (wx, wy) in the current target mode.

        Issues the command, then leaves the mode unless ``keep`` (Shift) and
        the mode can still be used.  ``minimap`` clicks only work for the
        area modes (:data:`MINIMAP_TARGET_MODES`).  Returns True if a command
        was given.
        """
        mode = self.target_mode
        if mode is None or (minimap and mode not in MINIMAP_TARGET_MODES):
            return False
        handler = {"salvo": self.fire_salvo, "attack": self._target_attack,
                   "repair": self._target_repair, "sabotage": self._target_sabotage,
                   "mark": self._target_mark, "scanner": self._target_scanner,
                   "recon": self._target_recon, "launch": self._target_launch,
                   "designate": self._target_designate, "patrol": self._target_patrol,
                   "remote": self._target_remote, "land": self._target_land,
                   "gun_run": self._target_run, "barrels": self._target_run,
                   "paradrop": self._target_paradrop}[mode]
        self._target_minimap = minimap
        self._apply_keep = keep
        res = handler(wx, wy)
        if res is None:
            return False                # a missile target locked: waits for the confirm
        ok = bool(res)
        if not ok:
            snd = getattr(self.game, "sound", None)
            if snd is not None:
                snd.play("error")
        if not (keep and self.target_actors(mode)) and (ok or mode == "salvo"):
            self.cancel_target_mode()
        return ok

    def _target_entity(self, wx: float, wy: float):
        return self.world.entity_at(wx, wy, visible_to=self.pid)

    def _tower_target(self, b, wx: float, wy: float):
        """Enemy under (wx, wy) that the armed building ``b`` can shoot now."""
        if b is None or not b.complete or not b.weapons:
            return None
        t = self._target_entity(wx, wy)
        if t is None or self.world.allied(t.owner, self.pid) or not b.can_attack(t):
            return None
        return t if gap(b, t) <= b.range_vs(t) else None

    def ignites(self, units, target, force: bool = False) -> bool:
        """Would attacking ``target`` with ``units`` set an oil rig on fire
        (a flamethrower / catapult on a completed enemy rig - with ``force``
        (ATTACK command) any rig - that is not burning yet)?"""
        if (target is None or target.kind != "building"
                or (not force and self.world.allied(target.owner, self.pid))
                or target.role != "oil_rig" or not target.complete
                or getattr(target, "burning", False)):
            return False
        return any(any(getattr(w, "ignites", False) for w in u.weapons) and u.can_attack(target)
                   for u in units)

    def attack_action(self, wx: float, wy: float) -> str:
        """What a left click in ATTACK mode at (wx, wy) does (section 13):
        ``World.attack_action`` for the selected units (or the selected own
        tower) - ``"attack"``, ``"force_attack"``, ``"attack_ground"``,
        ``"bomb"``, ``"ram"``, ``"bombard"`` or ``""`` (nothing can)."""
        ids = [u.id for u in self.target_actors("attack")]
        if not ids:
            return ""
        return self.world.attack_action(ids, wx, wy) or ""

    def attack_cursor(self, wx: float, wy: float) -> str:
        """Cursor of the ATTACK mode (force attack) at (wx, wy): attack /
        ignite / force_attack (own or neutral target) / attack_ground / bomb /
        ram / bombard / invalid."""
        act = self.attack_action(wx, wy)
        if act in ("attack", "force_attack") and self.ignites(
                self.own_units(), self._target_entity(wx, wy), force=True):
            return "ignite"
        if act == "attack_bridge":
            return BRIDGE_ATTACK_CURSOR
        return ATTACK_CURSORS.get(act, "invalid")

    def _target_attack(self, wx: float, wy: float) -> bool:
        w = self.world
        acts = self.target_actors("attack")
        if not acts:
            return False
        ids = [a.id for a in acts]
        t = self._target_entity(wx, wy)
        act = w.cmd_attack_at(ids, wx, wy)
        if not act:
            units = self.own_units()
            if not units:
                self.game.notify("No target in range there", "warn")
            # units: the world explains the refusal (cannot_move notice)
            return False
        if act in ("attack", "force_attack", "ram") and t is not None:
            kind = "attack" if act == "attack" else act
            if act in ("attack", "force_attack") and self.ignites(self.own_units(), t, force=True):
                kind = "ignite"
            self._add_marker(t.x, t.y, kind)
        elif act == "bombard":
            m = w.mark_at(self.pid, wx, wy)
            self._add_marker(m["x"] if m else wx, m["y"] if m else wy, "bombard")
        elif act == "attack_bridge":
            br = w.bridge_at(wx, wy, self.pid)
            cx, cy = w.bridge_centre(br["id"]) if br is not None else (wx, wy)
            self._add_marker(cx, cy, "force_attack")
        else:
            self._add_marker(wx, wy, "bomb" if act == "bomb" else "attack_ground")
        self._ui_sound()
        return True

    def _artillery_between(self, wx: float, wy: float, rings: dict) -> int:
        """Own fortified artillery whose centre is between the mark ``rings``
        around (wx, wy) - those could bombard a mark placed there."""
        w = self.world
        inner, outer = rings.get("inner", 0.0), rings.get("outer", 0.0)
        return sum(1 for u in w.units_of(self.pid)
                   if w.is_artillery(u) and u.fortified
                   and inner <= math.hypot(u.x - wx, u.y - wy) <= outer)

    def _bombard_count(self, wx: float, wy: float) -> int:
        """Selected artillery that would bombard the own mark at (wx, wy)."""
        w = self.world
        m = w.mark_at(self.pid, wx, wy)
        if m is None:
            return 0
        return sum(1 for u in self.own_units()
                   if w.is_artillery(u) and w.artillery_can_fire_at_mark(u.id, m["id"])[0])

    def repair_cursor(self, wx: float, wy: float) -> str:
        """Cursor of the REPAIR mode: building (bulldozers) / vehicle
        (engineers) / bridge (bulldozers: repair, or "build" to rebuild)."""
        kind, _ = self._repair_plan(self._target_entity(wx, wy), wx, wy)
        return BRIDGE_WORK_CURSORS.get(kind, kind) or "invalid"

    def _bridge_work_at(self, wx: float, wy: float) -> Optional[dict]:
        """The seen bridge under (wx, wy) a bulldozer could work on
        (destroyed: rebuild, damaged: repair), or None (section 32)."""
        w = self.world
        if not getattr(w, "bridges", None):
            return None
        br = w.bridge_at(wx, wy, self.pid)
        return br if w.bridge_needs_work(br) else None

    def _repair_plan(self, t, wx: Optional[float] = None,
                     wy: Optional[float] = None) -> Tuple[str, List[int]]:
        """(``"repair_building"`` | ``"field_repair"`` | ``"rebuild_bridge"`` |
        ``"repair_bridge"`` | "", unit ids) for target ``t`` (None: the
        ground at (wx, wy), maybe a bridge)."""
        w = self.world
        if t is None and wx is not None and wy is not None:
            br = self._bridge_work_at(wx, wy)
            if br is not None:
                ids = [u.id for u in self.target_actors("repair") if w.can_work_bridge(u)]
                if ids:
                    return ("rebuild_bridge" if br["state"] == "destroyed"
                            else "repair_bridge"), ids
            return "", []
        if t is None or t.owner != self.pid:
            return "", []
        units = self.target_actors("repair")
        if t.kind == "building" and t.hp < t.max_hp - 1e-6:
            ids = [u.id for u in units if w.building_repairable(t, u)]
            if ids:
                return "repair_building", ids
        if t.kind == "unit":
            ids = [u.id for u in units if w.field_repairable(t, u)]
            if ids:
                return "field_repair", ids
        return "", []

    def _target_repair(self, wx: float, wy: float) -> bool:
        w = self.world
        t = self._target_entity(wx, wy)
        kind, ids = self._repair_plan(t, wx, wy)
        n = 0
        if kind in BRIDGE_WORK_CURSORS:
            br = self._bridge_work_at(wx, wy)
            if br is not None and not w.bridge_needs_work(w.bridge(br["id"])):
                # last seen needing work, fixed since in the fog: the
                # dozers drive there (the order looks the same, nothing leaks)
                w.cmd_move(ids, wx, wy)
                n = len(ids)
            else:
                n = w.cmd_rebuild_bridge(ids, br["id"]) if br is not None else 0
            if n:
                cx, cy = w.bridge_centre(br["id"])
                self._add_marker(cx, cy, BRIDGE_WORK_CURSORS[kind])
                self._ui_sound()
                return True
            return False
        if kind == "repair_building":
            n = w.cmd_repair_building(ids, t.id)
        elif kind == "field_repair":
            n = w.cmd_field_repair(ids, t.id)
        if not n:
            units = self.target_actors("repair")
            what = ("a damaged building" if any(u.can_fix_buildings for u in units)
                    else "")
            if any(u.defn.can_field_repair for u in units):
                what = (what + " or vehicle") if what else "a damaged vehicle"
            self.game.notify(f"Click {what or 'a damaged target'} of yours", "warn")
            return False
        self._add_marker(t.x, t.y, kind)
        self._ui_sound()
        return True

    def sabotage_target(self, wx: float, wy: float):
        """Visible enemy building under (wx, wy) the engineers can sabotage."""
        t = self._target_entity(wx, wy)
        if t is not None and t.kind == "building" and self.world.hostile(t.owner, self.pid):
            return t
        return None

    def _target_sabotage(self, wx: float, wy: float) -> bool:
        t = self.sabotage_target(wx, wy)
        ids = [u.id for u in self.target_actors("sabotage")]
        n = self.world.cmd_sabotage(ids, t.id) if t is not None and ids else 0
        if not n:
            self.game.notify("Click an enemy building", "warn")
            return False
        self._add_marker(t.x, t.y, "sabotage")
        self._ui_sound()
        return True

    def remote_target(self, wx: float, wy: float):
        """Visible ground vehicle (any owner) under (wx, wy) a mutant can rig."""
        t = self._target_entity(wx, wy)
        if (t is not None and t.kind == "unit" and not t.is_infantry and not t.is_air
                and not t.defn.is_object and t.carried_by is None):
            return t
        return None

    def _target_remote(self, wx: float, wy: float) -> bool:
        t = self.remote_target(wx, wy)
        ids = [u.id for u in self.target_actors("remote")]
        n = self.world.cmd_remote_charge(ids, t.id) if t is not None and ids else 0
        if not n:
            self.game.notify("Click a ground vehicle", "warn")
            return False
        self._add_marker(t.x, t.y, "sabotage")
        self._ui_sound()
        return True

    def mark_sniper(self, wx: float, wy: float) -> Tuple[Optional[object], str]:
        """(sniper that can mark (wx, wy) - the nearest - or None, refusal reason)."""
        w = self.world
        best, reason = None, "No sniper"
        bestd = 1e18
        for u in self.target_actors("mark"):
            ok, why = w.can_mark(u.id, wx, wy)
            d = math.hypot(u.x - wx, u.y - wy)
            if ok and d < bestd:
                best, bestd = u, d
            elif not ok and best is None:
                reason = why
        return best, ("" if best is not None else reason)

    def _target_mark(self, wx: float, wy: float) -> bool:
        u, reason = self.mark_sniper(wx, wy)
        if u is None or not self.world.cmd_mark(u.id, wx, wy):
            self.game.notify(reason or "Cannot mark there", "warn")
            return False
        self._add_marker(wx, wy, "mark")
        self._ui_sound()
        return True

    def designate_target(self, wx: float, wy: float):
        """(target unit under (wx, wy) or None, refusal reason, snipers that can
        designate it) for the DESIGNATE target mode (section 14)."""
        w = self.world
        snipers = self.target_actors("designate")
        t = self._target_entity(wx, wy)
        if not snipers:
            return None, "No sniper", []
        if t is None:
            return None, "Click an enemy vehicle, soldier or aircraft", []
        ok, reason = [], ""
        for u in snipers:
            can, why = w.can_designate(u.id, t.id)
            if can:
                ok.append(u)
            elif not reason:
                reason = why
        return (t if ok else None), ("" if ok else reason or "Cannot designate"), ok

    def _target_patrol(self, wx: float, wy: float) -> bool:
        """Left click in PATROL mode: a point of the route.  Shift keeps
        adding points; a plain click is the last one and starts the patrol."""
        from .entities import PATROL_MAX_POINTS
        if len(self.patrol_points) >= PATROL_MAX_POINTS - 1:
            self.game.notify("The patrol route is full", "warn")
            self._apply_keep = False
        else:
            self.patrol_points.append(self.world.clamp_point(wx, wy))
        if self._apply_keep:
            self._ui_sound()
            self.game.notify(f"Patrol point {len(self.patrol_points)} set - Shift+click "
                             "for more, click or right-click to start", "info")
            return True
        return self.commit_patrol() > 0

    def commit_patrol(self) -> int:
        """Send the selected units on the patrol route set so far."""
        pts = list(self.patrol_points)
        self.patrol_points = []
        ids = [u.id for u in self.target_actors("patrol")]
        n = self.world.cmd_patrol(ids, pts) if ids and pts else 0
        if n:
            for x, y in pts:
                self._add_marker(x, y, "patrol")
            self._ui_sound()
            self.game.notify(f"Patrol: {n} unit{'s' if n != 1 else ''}, {len(pts)} point"
                             f"{'s' if len(pts) != 1 else ''}", "info")
        return n

    def _target_designate(self, wx: float, wy: float) -> bool:
        """Left click in DESIGNATE mode: the snipers in range designate the
        enemy unit there (the others keep what they do)."""
        t, reason, snipers = self.designate_target(wx, wy)
        if t is None:
            self.game.notify(reason or "Cannot designate", "warn")
            return False
        n = sum(1 for u in snipers if self.world.cmd_designate(u.id, t.id))
        if not n:
            return False
        self._add_marker(t.x, t.y, "designate")
        self._ui_sound()
        return True

    # -- attack runs of the Fire Bomber (section 89) ------------------------------
    def run_angle(self, pos=None) -> Optional[float]:
        """Direction (rad) the held mouse gives the line being set; None while it is still
        on the pressed point (each plane then comes from where it is)."""
        if self.run_start is None:
            return None
        pos = pos if pos is not None else self.game.app.mouse_pos
        sx, sy = self.camera.ground_to_screen(*self.run_start)
        if math.hypot(pos[0] - sx, pos[1] - sy) < RUN_TURN_PX:
            return None
        wx, wy = self.camera.screen_to_ground(*pos)
        return math.atan2(wy - self.run_start[1], wx - self.run_start[0])

    def finish_run(self, pos, keep: bool = False) -> bool:
        """The button is let go: order the run along the line."""
        start, angle = self.run_start, self.run_angle(pos)
        if start is None:
            return False
        self._run_angle = angle
        ok = self.apply_target(start[0], start[1], keep=keep)
        self._run_angle = None
        self.run_start = None
        return ok

    def _target_run(self, wx: float, wy: float) -> bool:
        acts = self.target_actors()
        if not acts:
            return False
        mode = self.target_mode
        n = self.world.cmd_bomber_run([u.id for u in acts], RUN_MODES[mode], wx, wy,
                                      getattr(self, "_run_angle", None))
        if n:
            self._add_marker(wx, wy, mode)
            self._ui_sound()
        return bool(n)

    def _target_paradrop(self, wx: float, wy: float) -> bool:
        n = self.world.cmd_paradrop([u.id for u in self.target_actors("paradrop")], wx, wy)
        if n:
            self._add_marker(wx, wy, "paradrop")
            self._ui_sound()
        return bool(n)

    def _draw_run_line(self, surf: pygame.Surface, pos, acts) -> list:
        """The line of a GUN RUN / BARRELS order: strip, direction arrow and strike
        marks; returns the label lines."""
        cam, mode = self.camera, self.target_mode
        kind = RUN_MODES[mode]
        col = _MARK_COLORS[mode]
        cx, cy = self.run_start or cam.screen_to_ground(*pos)
        angle = self.run_angle(pos)
        if angle is None:
            u = acts[0]
            angle = math.atan2(cy - u.y, cx - u.x)
        b = acts[0].defn.bomber
        c, s = math.cos(angle), math.sin(angle)
        half = b.length_px(kind) / 2.0
        wide = (b.gun_gap + 8.0) if kind == "guns" else data.WEAPONS[b.barrel].splash

        def at(p, q):
            return cam.ground_to_screen(cx + p * c - q * s, cy + p * s + q * c)

        area = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        for k in range(len(acts)):
            side = ((k + 1) // 2) * (1 if k % 2 else -1) * b.lane * TILE
            strip = [at(-half, side - wide), at(half, side - wide), at(half, side + wide),
                     at(-half, side + wide)]
            pygame.draw.polygon(area, col + (46,), strip)
            pygame.draw.polygon(area, col + (190,), strip, 2)
            if kind == "guns":
                for q in (-b.gun_gap, b.gun_gap):
                    for i in range(16):
                        x, y = at(-half + 2 * half * i / 15.0, side + q)
                        pygame.draw.circle(area, col + (230,), (int(x), int(y)), 2)
            else:
                for i in range(b.barrels):
                    x, y = at(-half + i * b.spacing * TILE, side)
                    pygame.draw.circle(area, col + (230,), (int(x), int(y)), 5, 2)
            tip, tail = at(half + 34, side), at(half + 6, side)
            pygame.draw.line(area, col + (240,), tail, tip, 3)
            pygame.draw.polygon(area, col + (240,), [at(half + 46, side), at(half + 30, side - 9),
                                                     at(half + 30, side + 9)])
            pygame.draw.line(area, col + (110,), at(-half - 70, side), at(-half, side), 1)
        surf.blit(area, (0, 0))
        left = sum(u.ammo if kind == "guns" else u.bombs for u in acts)
        what = f"{left} rounds" if kind == "guns" else f"{left} barrels"
        if self.run_start is None:
            hint = "hold the button and move to turn the line"
        else:
            hint = "move to turn, release to order"
        return [("GUN RUN" if kind == "guns" else "FIRE BARRELS", 13, col, True),
                (what if left else "empty - reload first", 11,
                 Theme.TEXT_DIM if left else Theme.BAD, False),
                (hint, 11, Theme.TEXT_DIM, False)]

    def _target_land(self, wx: float, wy: float) -> bool:
        """LAND: a click on an own heliport lands on its pad; anywhere else the
        helicopters set down on the free ground nearest the click (section 36)."""
        ids = [u.id for u in self.target_actors("land")]
        if not ids:
            return False
        t = self._target_entity(wx, wy)
        if (t is not None and t.kind == "building" and t.owner == self.pid
                and self.world.rearm_pad_usable(t, self.pid)):
            n = self.world.cmd_land(ids, t.id)
        else:
            n = self.world.cmd_land_at(ids, wx, wy)
        if not n:
            return False
        self._add_marker(wx, wy, "land")
        self._ui_sound()
        return True

    def _strip_preview(self, plane, wx: float, wy: float):
        """The strip LAND would use (looked up again per tile and twice a second)."""
        key = (plane.id, int(wx // TILE), int(wy // TILE), self.world.tick // 15)
        if getattr(self, "_strip_key", None) != key:
            self._strip_key = key
            self._strip_seen = gunship.find_strip(self.world, plane, wx, wy)
        return self._strip_seen

    def _target_scanner(self, wx: float, wy: float) -> bool:
        ids = [u.id for u in self.target_actors("scanner")]
        if not ids or not self.world.cmd_drop_scanner(ids, wx, wy):
            self.game.notify("No scanner box loaded - land on a heliport", "warn")
            return False
        self._add_marker(wx, wy, "scanner")
        self._ui_sound()
        return True

    def _target_recon(self, wx: float, wy: float) -> bool:
        acts = self.target_actors("recon")
        if not acts or not self.world.cmd_recon(acts[0].id, wx, wy):
            return False
        self._add_marker(wx, wy, "recon")
        self._ui_sound()
        return True

    # -- cruise missile ------------------------------------------------------
    def missile_radius(self) -> float:
        """Blast radius (px) of the selected launcher's missile."""
        b = self.own_command_building("missile")
        md = getattr(b.defn, "missile", None) if b is not None else None
        return (md or data.MissileDef()).radius_px

    def missile_target_ok(self, wx: float, wy: float) -> bool:
        """May the player aim a cruise missile at (wx, wy)?  Only at a spot
        that is visible right now (not fogged, not just explored)."""
        return bool(self.world.can_target_missile(self.pid, wx, wy))

    def _target_launch(self, wx: float, wy: float) -> Optional[bool]:
        """Left click in LAUNCH mode: lock a visible target (returns None), or
        - clicking the locked spot again - launch (True / False)."""
        acts = self.target_actors("launch")
        if not acts:
            return False
        desig = self.world.designated_at(self.pid, wx, wy)
        if desig is not None:
            # section 14: a unit an own sniper designates - a homing missile
            if self.missile_lock is not None and self.missile_lock_target == desig.id:
                return self.launch_locked()
            self.missile_lock = (float(desig.x), float(desig.y), self.time + MISSILE_LOCK_TIME)
            self.missile_lock_target = desig.id
            snd = getattr(self.game, "sound", None)
            if snd is not None:
                snd.play("lock")
            return None
        if not self.missile_target_ok(wx, wy):
            self.missile_lock = None
            self.missile_lock_target = None
            self.game.notify("Target must be visible", "warn")
            return False
        lock = self.missile_lock
        tol = 1.5 * TILE
        if self._target_minimap:
            scale = getattr(getattr(self.game, "hud", None), "mm_scale", 0.0) or 0.0
            if scale > 0:
                tol = max(tol, 8.0 / scale)        # 8 minimap pixels
        if lock is not None and math.hypot(wx - lock[0], wy - lock[1]) <= tol:
            return self.launch_locked()
        self.missile_lock = (float(wx), float(wy), self.time + MISSILE_LOCK_TIME)
        self.missile_lock_target = None
        snd = getattr(self.game, "sound", None)
        if snd is not None:
            snd.play("lock")
        return None

    def launch_locked(self) -> bool:
        """Fire the missile at the locked target (the confirming click / Enter)."""
        lock = self.missile_lock
        acts = self.target_actors("launch")
        tid = self.missile_lock_target
        self.missile_lock = None
        self.missile_lock_target = None
        if lock is None or not acts:
            return False
        x, y, _ = lock
        if tid is not None and self.world.is_designated(tid, self.pid):
            ok = self.world.cmd_launch_missile(acts[0].id, x, y, target_id=tid)
        else:
            ok = self.world.cmd_launch_missile(acts[0].id, x, y)
        if not ok:
            return False                # refused: the world explains (cannot_build)
        self._add_marker(x, y, "launch")
        self._ui_sound()
        return True

    def missile_preview(self, wx: float, wy: float) -> dict:
        """What a missile at (wx, wy) would do to the VISIBLE enemies there:
        ``{"destroys": [names], "damages": [(name, fraction of max hp)]}``
        (buildings: footprint distance, splash falloff, warhead factors)."""
        w = self.world
        b = self.own_command_building("missile")
        md = getattr(b.defn, "missile", None) if b is not None else None
        wp = data.WEAPONS[(md or data.MissileDef()).weapon]
        out = {"destroys": [], "damages": [], "units": 0}
        if wp.splash <= 0:
            return out
        falloff = getattr(wp, "splash_falloff", 1.0)
        for e in w.entities_in_radius(wx, wy, wp.splash):
            if not e.alive or w.allied(e.owner, self.pid) or not w.is_visible_to(e, self.pid):
                continue
            if e.kind == "unit" and (e.is_air or e.defn.is_object):
                continue
            if e.kind == "building":
                x0, y0, x1, y1 = e.rect_px()
                d = math.hypot(max(x0 - wx, 0.0, wx - x1), max(y0 - wy, 0.0, wy - y1))
            else:
                d = math.hypot(e.x - wx, e.y - wy)
            if d > wp.splash:
                continue
            dmg = wp.damage * max(0.0, 1.0 - falloff * d / wp.splash) \
                * w.warhead_factor(wp.warhead, e)
            if e.kind == "unit":
                out["units"] += 1
                continue
            if dmg >= e.hp:
                out["destroys"].append(e.defn.name)
            elif dmg > 0:
                out["damages"].append((e.defn.name, dmg / max(1.0, e.max_hp)))
        return out

    def target_cursor(self, wx: float, wy: float) -> str:
        """Cursor for the current target mode at world point (wx, wy)."""
        mode = self.target_mode
        if mode == "launch":
            return "missile" if (self.missile_target_ok(wx, wy)
                                 or self.world.designated_at(self.pid, wx, wy) is not None) \
                else "missile_off"
        if mode == "attack":
            return self.attack_cursor(wx, wy)
        if mode == "repair":
            return self.repair_cursor(wx, wy)
        if mode == "sabotage":
            return "sabotage" if self.sabotage_target(wx, wy) is not None else "invalid"
        if mode == "remote":
            return "sabotage" if self.remote_target(wx, wy) is not None else "invalid"
        if mode == "mark":
            return "mark" if self.mark_sniper(wx, wy)[0] is not None else "invalid"
        if mode == "designate":
            return "designate" if self.designate_target(wx, wy)[0] is not None else "invalid"
        if mode == "recon":
            return "recon" if self.world.map.in_bounds(int(wx // TILE), int(wy // TILE)) \
                else "invalid"
        return TARGET_CURSORS.get(mode, "arrow")

    def go_home(self) -> None:
        """Centre the camera on the main building (or any own building/unit).
        With several main buildings (section 14) pressing it again cycles
        through them."""
        w = self.world
        bs = w.buildings_of(self.pid)
        main = sorted((b for b in bs if b.role == "main_building"), key=lambda b: b.id)
        cam = self.camera
        last = getattr(self, "_home_last", None)
        if len(main) > 1 and last is not None and (cam.x, cam.y) == last[1:]:
            at = next((i for i, b in enumerate(main) if b.id == last[0]), None)
            if at is not None:
                main = main[at + 1:] + main[:at + 1]
        target = (main or bs or w.units_of(self.pid) or [None])[0]
        if target is not None:
            cam.center_on(target.x, target.y)
            self._home_last = (target.id, cam.x, cam.y)

    def _ui_sound(self) -> None:
        snd = getattr(self.game, "sound", None)
        if snd is not None:
            snd.play("click", 0.6)

    # ------------------------------------------------------------------
    # control groups
    # ------------------------------------------------------------------
    def store_group(self, n: int, add: bool = False) -> None:
        """Ctrl+n: the selection becomes control group ``n``; ``add``
        (Ctrl+Shift+n) keeps the group's members and adds the selection.
        A unit is only ever in one group: it leaves its old one."""
        ids = self.own_unit_ids()
        if not ids:
            b = self.selected_building()
            ids = [b.id] if b is not None and b.owner == self.pid else []
        if not ids:
            return
        moved = set(ids)
        for k in list(self.groups):
            if k != n:
                self.groups[k] = [i for i in self.groups[k] if i not in moved]
                if not self.groups[k]:
                    del self.groups[k]
        if add:
            w = self.world
            old = [i for i in self.groups.get(n, [])
                   if w.get(i) is not None or self._carried(i)]
            self.groups[n] = old + [i for i in ids if i not in old]
            self.game.notify(f"Group {n}: {len(self.groups[n])} units", "info")
            return
        self.groups[n] = list(ids)
        self.game.notify(f"Group {n} assigned ({len(ids)})", "info")

    def recall_group(self, n: int, shift: bool = False) -> None:
        """Select control group ``n``; ``shift`` adds it to the selection.

        Adding follows the same rules as Shift+click: a group holding a
        building, or a current selection holding a building / enemy, is
        never merged - the group replaces the selection instead.
        """
        w = self.world
        ids = [i for i in self.groups.get(n, [])
               if w.get(i) is not None and w.get(i).alive and w.get(i).owner == self.pid]
        if not ids:
            return
        last_n, last_t = self._last_group
        if not shift and last_n == n and self.time - last_t < GROUP_DOUBLE_TAP \
                and set(ids) == self.selection:
            ents = [self.world.get(i) for i in ids]
            cx = sum(e.x for e in ents) / len(ents)
            cy = sum(e.y for e in ents) / len(ents)
            self.camera.center_on(cx, cy)
        self.select_ids(ids, add=shift)
        self._last_group = (n, self.time)

    # ------------------------------------------------------------------
    # placement mode
    # ------------------------------------------------------------------
    def begin_placement(self, role: str) -> bool:
        """Enter placement mode for ``role`` (needs a selected own bulldozer)."""
        w = self.world
        if not self.selected_dozers():
            return False
        ok, reason = w.can_build_role(self.pid, role)
        if not ok:
            self.game.notify(reason, "warn")
            return False
        p = w.players[self.pid]
        if p.oil < data.building_def(p.faction, role).cost:
            self.game.notify("Insufficient oil", "warn")
            snd = getattr(self.game, "sound", None)
            if snd is not None:
                snd.play("error")
            return False
        self.placement_role = role
        self.target_mode = None
        self._update_placement_tile(self.game.app.mouse_pos)
        return True

    def cancel_placement(self) -> None:
        self.placement_role = None
        self.placement_tile = None
        self.wall_start = None
        self.queue_placing = False

    def _ctrl(self, ev=None) -> bool:
        """Is Ctrl held (on the event's modifiers or the keyboard state)?"""
        return bool(getattr(ev, "mod", 0) & pygame.KMOD_CTRL) or self.game.app.ctrl_held()

    # -- wall lines (press, drag, release) ----------------------------------
    def wall_mode(self) -> bool:
        """Is the placement a drag-placed wall line?"""
        if not self.placement_role:
            return False
        faction = self.world.players[self.pid].faction
        return bool(getattr(data.building_def(faction, self.placement_role), "wall", False))

    def wall_cells(self) -> List[Tuple[int, int]]:
        """Tiles of the wall line being dragged (or the single tile under the
        mouse before the press)."""
        if self.placement_tile is None:
            return []
        if self.wall_start is None:
            return [self.placement_tile]
        (x0, y0), (x1, y1) = self.wall_start, self.placement_tile
        return self.world.wall_line(x0, y0, x1, y1)

    def wall_info(self) -> Optional[dict]:
        """The wall ghost: ``{"faction", "role", "segments": [(tx, ty, problem)],
        "cost" (per segment), "total" (oil for the valid ones), "valid" (count),
        "affordable" (count the oil pays for), "dragging"}``; None outside wall
        placement."""
        if not self.wall_mode() or self.placement_tile is None:
            return None
        w = self.world
        p = w.players[self.pid]
        dozers = self.selected_dozers()
        segs = w.wall_plan(self.pid, self.wall_cells(), dozers[0] if dozers else None,
                           self.placement_role)
        cost = data.building_def(p.faction, self.placement_role).cost
        valid = sum(1 for s in segs if not s[2])
        afford = int(p.oil // cost) if cost > 0 else valid
        return {"faction": p.faction, "role": self.placement_role, "segments": segs,
                "cost": cost, "total": valid * cost, "valid": valid,
                "affordable": min(valid, afford), "dragging": self.wall_start is not None}

    def start_wall(self, pos, shift: bool = False, ctrl: bool = False) -> None:
        """Left press in wall placement: the line starts at the tile under ``pos``."""
        self._update_placement_tile(pos)
        if self.placement_tile is not None:
            self.wall_start = self.placement_tile
            self._wall_shift = shift
            self._wall_ctrl = ctrl

    def finish_wall(self, pos, shift: bool = False, ctrl: bool = False) -> int:
        """Left release: queue the dragged line for the selected bulldozers
        (Ctrl: append it to their build queue).  Returns the number of
        segments placed."""
        self._update_placement_tile(pos)
        cells = self.wall_cells()
        self.wall_start = None
        dozers = self.selected_dozers()
        if not cells or not dozers:
            self.cancel_placement()
            return 0
        queue = ctrl or self._wall_ctrl
        self._wall_ctrl = False
        n = self.world.cmd_build_wall([u.id for u in dozers], cells, queue=queue,
                                      role=self.placement_role)
        if n:
            mx, my = cells[len(cells) // 2]
            self._add_marker((mx + 0.5) * TILE, (my + 0.5) * TILE, "build")
            self._ui_sound()
            if queue:
                self.queue_placing = True     # Ctrl: keep queueing until it is released
            elif not (shift or self._wall_shift):
                self.cancel_placement()   # Shift: keep drawing walls
        return n

    def _footprint(self, role: str) -> Tuple[int, int]:
        faction = self.world.players[self.pid].faction
        return data.building_def(faction, role).footprint

    def _update_placement_tile(self, pos) -> None:
        if not self.placement_role:
            return
        w_, h_ = self._footprint(self.placement_role)
        wx, wy = self.camera.screen_to_ground(*pos)
        tx = int(math.floor(wx / TILE - w_ / 2.0 + 0.5))
        ty = int(math.floor(wy / TILE - h_ / 2.0 + 0.5))
        if self.placement_role in ("oil_rig", "sea_oil_rig"):
            snap = self._snap_to_oil_field(wx, wy, tx, ty, w_, h_)
            if snap is not None:
                tx, ty = snap
        self.placement_tile = (tx, ty)

    def _snap_to_oil_field(self, wx: float, wy: float, tx: int, ty: int,
                           fw: int, fh: int) -> Optional[Tuple[int, int]]:
        """Nearest valid oil-rig origin on the field under the mouse / ghost.

        Oil fields are irregular, so the footprint centred on the mouse is
        often only partly on oil. If the mouse tile or any tile of that
        footprint belongs to a field, the ghost snaps to the valid origin of
        that field whose centre is closest to the mouse. ``None`` (free
        placement) if there is no such field or no valid spot on it.
        """
        m = self.world.map
        sea = self.placement_role == "sea_oil_rig"
        at = m.offshore_at if sea else m.field_at
        field = at(int(wx // TILE), int(wy // TILE))
        if field is None:
            for j in range(fh):
                for i in range(fw):
                    field = at(tx + i, ty + j)
                    if field is not None:
                        break
                if field is not None:
                    break
        if field is None:
            return None
        tiles = set(map(tuple, field.tiles))
        best, best_d = None, None
        for (ox, oy) in tiles:
            if not all((ox + i, oy + j) in tiles for j in range(fh) for i in range(fw)):
                continue
            if not self.world.can_place(self.pid, self.placement_role or "oil_rig", ox, oy):
                continue
            d = ((ox + fw / 2.0) * TILE - wx) ** 2 + ((oy + fh / 2.0) * TILE - wy) ** 2
            if best_d is None or d < best_d or (d == best_d and (ox, oy) < best):
                best, best_d = (ox, oy), d
        return best

    def _tile_ok(self, role: str, x: int, y: int) -> bool:
        w = self.world
        m = w.map
        if not m.in_bounds(x, y):
            return False
        wm = data.building_def(data.FACTION_IDS[0], role).water_mode
        if role == "sea_oil_rig":
            return m.tile(x, y) == WATER and m.offshore_at(x, y) is not None
        if wm in ("shore", "partial") and m.tile(x, y) == WATER:
            return w.npf.terrain_passable(x, y)         # harbor / refinery may stand in the water
        if wm == "dual":
            # section 72: a crane puts the cannon tower / oil depot on water tiles, a
            # bulldozer on land tiles
            b = self._placement_builder(role)
            wet = b is not None and bool(b.defn.naval)
            if (m.tile(x, y) == WATER) != wet:
                return False
            if wet:
                return w.npf.terrain_passable(x, y) and m.bridge_at(x, y) is None
        if role == "oil_rig":
            # oil tiles are closed to driving units (section 37), but a rig is built
            # right on them: judge the terrain, not the walking block
            return m.tile(x, y) == OIL and w.pf.terrain_passable(x, y)
        if not w.ground_passable(x, y):
            return False
        return m.buildable(x, y)

    def _builders_for(self, role: str, tx: Optional[int] = None,
                      ty: Optional[int] = None) -> list:
        """The selected builders that construct ``role`` at (tx, ty): support ships for a
        sea building, or (the cannon tower / oil depot, "dual") where the tile is water;
        bulldozers for the rest; all selected ones when none of the kind is there (the
        placement check then names the reason)."""
        ds = self.selected_dozers()
        wm = data.building_def(self.world.players[self.pid].faction, role).water_mode
        if wm == "dual" and tx is not None:
            sea = self.world.map.in_bounds(tx, ty) and self.world.map.tile(tx, ty) == WATER
        else:
            sea = wm == "sea"
        return [u for u in ds if bool(u.defn.naval) == sea] or ds

    def _placement_builder(self, role: str):
        """The selected builder that would construct ``role`` at the ghost (None:
        nobody selected)."""
        tx, ty = self.placement_tile if self.placement_tile is not None else (None, None)
        ds = self._builders_for(role, tx, ty)
        return ds[0] if ds else None

    def placement_info(self) -> Optional[dict]:
        """Ghost description for ``WorldRenderer.draw(placement=...)`` (None for
        wall lines: :meth:`draw_overlay` draws their ghost)."""
        if not self.placement_role or self.placement_tile is None or self.wall_mode():
            return None
        role = self.placement_role
        tx, ty = self.placement_tile
        faction = self.world.players[self.pid].faction
        fw, fh = self._footprint(role)
        valid = self.world.can_place(self.pid, role, tx, ty,
                                     builder=self._placement_builder(role))
        tiles = [(tx + i, ty + j, self._tile_ok(role, tx + i, ty + j))
                 for j in range(fh) for i in range(fw)]
        return {"faction": faction, "role": role, "tx": tx, "ty": ty, "valid": valid,
                "tiles": tiles}

    def queue_dozer(self, cx: float, cy: float, dozers=None):
        """Selected bulldozer a Ctrl + click at world (cx, cy) queues for: the
        one with the shortest build plan, then the one whose plan (or itself)
        ends nearest."""
        w = self.world
        best, best_key = None, None
        for u in (self.selected_dozers() if dozers is None else dozers):
            plan = w.build_plan(u.id)
            last = w.get(plan[-1]) if plan else u
            key = (len(plan), (last.x - cx) ** 2 + (last.y - cy) ** 2)
            if best_key is None or key < best_key:
                best, best_key = u, key
        return best

    def try_place(self, queue: bool = False) -> bool:
        """Left click in placement mode: build with the nearest selected dozer.

        ``queue`` (Ctrl held): add the site to a bulldozer's build queue
        (section 12) and stay in placement mode until Ctrl is released.
        """
        if not self.placement_role or self.placement_tile is None:
            return False
        dozers = self.selected_dozers()
        if not dozers:
            self.cancel_placement()
            return False
        tx, ty = self.placement_tile
        dozers = self._builders_for(self.placement_role, tx, ty)
        fw, fh = self._footprint(self.placement_role)
        cx, cy = (tx + fw / 2.0) * TILE, (ty + fh / 2.0) * TILE
        if queue:
            dozer = self.queue_dozer(cx, cy, dozers)
        else:
            dozer = min(dozers, key=lambda u: (u.x - cx) ** 2 + (u.y - cy) ** 2)
        ok = self.world.cmd_build(dozer.id, self.placement_role, tx, ty, queue=queue)
        if ok:
            self._add_marker(cx, cy, "build")
            if queue:
                self.queue_placing = True     # Ctrl: keep queueing until it is released
            else:
                self.cancel_placement()
        return ok

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def handle_event(self, ev) -> bool:
        """Map-view mouse and hotkeys. Returns True if consumed."""
        app = self.game.app
        vr = self.camera.view_rect
        if ev.type == pygame.MOUSEBUTTONDOWN:
            if ev.button == 2 and vr.collidepoint(ev.pos):
                self.camera.start_drag(ev.pos)
                return True
            if ev.button == 1 and vr.collidepoint(ev.pos):
                if self.placement_role:
                    if self.wall_mode():
                        self.start_wall(ev.pos, app.shift_held(), self._ctrl(ev))
                        return True
                    self._update_placement_tile(ev.pos)
                    self.try_place(queue=self._ctrl(ev))
                    return True
                if self.target_mode in RUN_MODES:
                    self.run_start = self.world.clamp_point(
                        *self.camera.screen_to_ground(*ev.pos))
                    return True
                if self.target_mode:
                    # Shift: keep the mode (e.g. aim with the remaining trucks)
                    self.apply_target(*self.camera.screen_to_ground(*ev.pos),
                                      keep=app.shift_held())
                    return True
                self._press = (int(ev.pos[0]), int(ev.pos[1]))
                self._press_world = self.camera.screen_to_world(*ev.pos)
                self._press_shift = app.shift_held()
                self.drag_rect = None
                return True
            if ev.button == 3 and vr.collidepoint(ev.pos):
                if self.placement_role:
                    self.cancel_placement()
                    return True
                if self.target_mode:
                    if self.target_mode == "patrol" and self.patrol_points:
                        self.commit_patrol()        # right-click: start what is set
                    self.cancel_target_mode()
                    return True
                wx, wy = self.camera.screen_to_ground(*ev.pos)
                self.command_at(wx, wy, force_move=app.ctrl_held())
                return True
            return False
        if ev.type == pygame.MOUSEMOTION:
            if self.camera.dragging:
                self.camera.drag_to(ev.pos)
            self._update_drag(ev.pos)
            self._update_placement_tile(ev.pos)
            return False
        if ev.type == pygame.MOUSEBUTTONUP:
            if ev.button == 2 and self.camera.dragging:
                self.camera.end_drag()
                return True
            if ev.button == 1 and self.run_start is not None:
                self.finish_run(ev.pos, app.shift_held())
                return True
            if ev.button == 1 and self.wall_start is not None:
                self.finish_wall(ev.pos, app.shift_held(), self._ctrl(ev))
                return True
            if ev.button == 1 and self._press is not None:
                shift = self._press_shift or app.shift_held()
                self._update_drag(ev.pos)
                box = self._drag_world_rect(ev.pos)
                if self.drag_rect is not None and box is not None and box[2] * box[3] > 4:
                    self.box_select_world(box, shift)
                else:
                    # the press point is kept in (flat) view coordinates for
                    # the drag box; a click picks the ground drawn there
                    self._click_world(self.camera.view_to_ground(*self._press_world), shift)
                self.cancel_drag()
                return True
            return False
        if ev.type == pygame.KEYDOWN:
            return self._key(ev)
        return False

    # -- left-button box drag (anchored in the world) --------------------
    def _clamped_view_pos(self, pos) -> Tuple[int, int]:
        vr = self.camera.view_rect
        return (min(max(int(pos[0]), vr.left), vr.right - 1),
                min(max(int(pos[1]), vr.top), vr.bottom - 1))

    def _drag_world_rect(self, pos) -> Optional[Tuple[float, float, float, float]]:
        """World rect between the press point and the (view-clamped) mouse."""
        if self._press_world is None:
            return None
        ax, ay = self._press_world
        bx, by = self.camera.screen_to_world(*self._clamped_view_pos(pos))
        return (min(ax, bx), min(ay, by), abs(bx - ax), abs(by - ay))

    def _update_drag(self, pos) -> None:
        """Rebuild the on-screen drag box for the mouse at ``pos``.

        The press point is stored in world coordinates, so the box keeps its
        anchor while the camera edge- or keyboard-scrolls during the drag.
        """
        if self._press_world is None:
            return
        ax, ay = self.camera.world_to_screen(*self._press_world)
        x, y = self._clamped_view_pos(pos)
        if self.drag_rect is None and abs(x - ax) + abs(y - ay) <= DRAG_THRESHOLD:
            return
        vr = self.camera.view_rect
        r = pygame.Rect(min(ax, x), min(ay, y), abs(x - ax), abs(y - ay))
        self.drag_rect = r.clip(vr) if r.colliderect(vr) else pygame.Rect(x, y, 0, 0)

    def cancel_drag(self) -> bool:
        """Abort a left-button press / box drag; returns True if one was active."""
        active = self._press is not None
        self._press = None
        self._press_world = None
        self.drag_rect = None
        return active

    def reset_pointer(self) -> None:
        """Forget every mouse-button state (the button-up may never arrive)."""
        self.cancel_drag()
        self.camera.end_drag()
        self.wall_start = None
        self.run_start = None

    def pointer_busy(self) -> bool:
        """Does a map-view mouse interaction wait for its button release (box
        drag, wall drag, middle-button pan)?  The release then goes here even
        over the sidebar."""
        return (self._press is not None or self.wall_start is not None
                or self.run_start is not None or self.camera.dragging)

    def _click(self, pos, shift: bool) -> None:
        self._click_world(self.camera.screen_to_ground(*pos), shift)

    def _click_world(self, world_pos, shift: bool) -> None:
        wx, wy = world_pos
        e = self.world.entity_at(wx, wy, visible_to=self.pid)
        last_t, last_id = self._last_click
        if (e is not None and e.kind == "unit" and e.owner == self.pid and last_id == e.id
                and self.time - last_t < DOUBLE_CLICK_TIME):
            self.select_same_type_on_screen(e, add=shift)
            self._last_click = (-10.0, None)
            return
        self.click_select(e, shift)
        self._last_click = (self.time, e.id if e is not None else None)

    def _key(self, ev) -> bool:
        k = ev.key
        mods = getattr(ev, "mod", 0)
        ctrl = bool(mods & pygame.KMOD_CTRL) or self.game.app.ctrl_held()
        shift = bool(mods & pygame.KMOD_SHIFT) or self.game.app.shift_held()
        if pygame.K_1 <= k <= pygame.K_9:
            n = k - pygame.K_0
            if ctrl:
                self.store_group(n, add=shift)
            else:
                self.recall_group(n, shift)
            return True
        if k == pygame.K_s and self.own_units():
            self.stop()
            return True
        if k in (pygame.K_h, pygame.K_SPACE):
            self.go_home()
            return True
        if k in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.target_mode == "patrol":
            if self.patrol_points:
                self.commit_patrol()
            self.cancel_target_mode()
            return True
        if k in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.target_mode == "launch" \
                and self.missile_lock is not None:
            # Enter confirms the locked cruise missile target
            if self.launch_locked():
                self.cancel_target_mode()
            else:
                snd = getattr(self.game, "sound", None)
                if snd is not None:
                    snd.play("error")
            return True
        if k == pygame.K_ESCAPE and self.cancelable():
            # Esc cancels a box drag / placement / targeting before it opens the menu
            self.cancel_all()
            return True
        return False

    def cancelable(self) -> bool:
        """Is there a placement / targeting / box drag that Esc would cancel?"""
        return bool(self.placement_role or self.target_mode or self._press is not None)

    def cancel_all(self) -> None:
        """Esc: cancel a box drag, building / wall placement and targeting."""
        self.cancel_drag()
        self.cancel_placement()
        self.cancel_target_mode()

    # ------------------------------------------------------------------
    # per frame
    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        self.time += dt
        self.prune()
        pos = self.game.app.mouse_pos
        if self.camera.view_rect.collidepoint(pos):
            wx, wy = self.camera.screen_to_ground(*pos)
            e = self.world.entity_at(wx, wy, visible_to=self.pid)
            self.hover_id = e.id if e is not None else None
            tile = (int(wx // TILE), int(wy // TILE))
            if tile == self._hover_tile:
                self._hover_still += dt
            else:
                self._hover_tile, self._hover_still = tile, 0.0
        else:
            self.hover_id = None
            self._hover_tile, self._hover_still = None, 0.0
        self._update_drag(pos)
        if self.queue_placing and self.wall_start is None and not self.game.app.ctrl_held():
            self.cancel_placement()           # Ctrl released after queueing: done
        self._update_placement_tile(pos)
        for m in self.markers:
            m[3] += dt
        self.markers = [m for m in self.markers if m[3] < MARKER_TIME]
        if self.missile_lock is not None and self.time > self.missile_lock[2]:
            self.missile_lock = None          # the confirming click did not come
            self.missile_lock_target = None
        if self.missile_lock is not None and self.missile_lock_target is not None:
            # a lock on a designated unit moves with it (or drops with the designation)
            t = self.world.get(self.missile_lock_target)
            if t is None or not self.world.is_designated(t.id, self.pid):
                self.missile_lock = None
                self.missile_lock_target = None
            else:
                self.missile_lock = (float(t.x), float(t.y), self.missile_lock[2])

    def _dozers_fix(self, target) -> bool:
        """Do the selected (undamaged) bulldozers repair the damaged own building
        ``target`` on a right click?  Takes precedence over parking a single
        bulldozer on a damaged repair station's pad."""
        if (target is None or target.kind != "building" or target.owner != self.pid
                or target.hp >= target.max_hp - 1e-6):
            return False
        units = self.own_units()
        if units and self._uranium_kind(units, target, target.x, target.y):
            return False        # section 46: taking / delivering uranium wins
        return bool(units) and all(
            u.can_fix_buildings and u.hp >= u.max_hp - 1e-6
            and self.world.building_repairable(target, u) for u in units)

    def _uranium_kind(self, units, target, wx: float, wy: float) -> str:
        """Section 46: ``"deliver_uranium"`` when a selected bulldozer carries
        uranium and ``target`` is an own finished main building / power
        plant, ``"take_uranium"`` when a selected bulldozer may load uranium
        at the nuclear plant (free site or own-held building) or the seen
        crate at (wx, wy), else ""."""
        w = self.world
        if not hasattr(w, "can_take_uranium"):
            return ""
        dozers = [u for u in units if u.role == "bulldozer"]
        if not dozers:
            return ""
        if (target is not None and any(getattr(u, "uranium", 0) for u in dozers)
                and w.uranium_target_ok(target, self.pid)):
            return "deliver_uranium"
        crate = w.uranium_at(wx, wy, self.pid)
        if crate is not None:
            if any(w.can_take_uranium(u, drop=crate["id"])[0] for u in dozers):
                return "take_uranium"
            return ""
        st = None
        if target is not None and target.kind == "building" and target.role == "garrison_nuclear":
            st = w.site_of_building(target.id)
        elif target is None:
            st = w.site_at(wx, wy, self.pid)        # (as this player knows it)
        if st is not None and st.get("landmark") is not None and st["kind"] == "nuclear":
            if any(w.can_take_uranium(u, sid=st["id"], known=True)[0] for u in dozers):
                return "take_uranium"
        return ""

    def _smart_attack_kind(self, units, target, wx: float, wy: float) -> str:
        """Right-click "attack" refined for its cursor (section 13):
        ``"bombard"`` (fortified artillery into an own sniper mark),
        ``"ram"`` (only bulldozers act: ramming a building / light vehicle)
        or "" (a plain attack)."""
        w = self.world
        if target is None or target.owner != self.pid:
            if (any(u.immobile and w.is_artillery(u) for u in units)
                    and w.mark_at(self.pid, wx, wy) is not None):
                return "bombard"
        if target is not None and target.owner != self.pid:
            actors = [u for u in units if u.can_attack(target) or w.can_ram(u, target)]
            if actors and all(getattr(u.defn, "can_ram", False) and not u.weapons
                              for u in actors):
                return "ram"
        return ""

    def _ground_passable_as_known(self, tx: int, ty: int, wx: float, wy: float) -> bool:
        """Is tile (tx, ty) passable for ground units as this player knows
        it?  A bridge deck counts as the player last saw it (section 32: a
        deck that fell or was rebuilt in the fog must not change the cursor)."""
        w = self.world
        if getattr(w, "bridges", None):
            br = w.bridge_at(wx, wy, self.pid)
            if br is not None:
                return br["state"] != "destroyed"
        return w.map.ground_passable(tx, ty)

    def _ship_passable_as_known(self, tx: int, ty: int, wx: float, wy: float) -> bool:
        """Can a ship be at tile (tx, ty) as this player knows it: open water,
        under a HIGH bridge or where a bridge fell; not on land or under a
        standing LOW bridge (as the player last saw the deck)."""
        w = self.world
        m = w.map
        if not m.in_bounds(tx, ty):
            return False
        if getattr(w, "bridges", None):
            br = w.bridge_at(wx, wy, self.pid)
            if br is not None:
                bid = br.get("id")
                high = bool(m.bridges[bid].high) if isinstance(bid, int) and \
                    0 <= bid < len(m.bridges) else False
                return br["state"] == "destroyed" or high
        return not m.ship_blocked(tx, ty)

    def _command_kind(self, target, wx: float, wy: float) -> str:
        """What a right click at (wx, wy) on ``target`` would do.

        The simulation decides (``World.smart_action``: bomb, pickup, unload,
        repair, harvest, build, heal, attack or move); a plain move shows
        "select" over own entities and "invalid" on terrain the selected
        ground units cannot reach.
        """
        units = self.own_units()
        if units and not self.game.app.ctrl_held():
            if self._dozers_fix(target):
                return "repair_building"
            act = self.world.smart_action([u.id for u in units], wx, wy)
            if act == "attack":
                if self.ignites(units, target):
                    return "ignite"
                special = self._smart_attack_kind(units, target, wx, wy)
                if special:
                    return special
            if act == "harvest" and (self.world.barrel_at(wx, wy, self.pid) is not None or (
                    target is None and self.world.wreck_at(wx, wy, self.pid) is not None
                    and any(u.defn.scavenges for u in units))):
                return "collect"            # a loose oil barrel: oil drop with a plus
            if act in ("collect", "unload"):
                ura = self._uranium_kind(units, target, wx, wy)
                if ura:
                    return ura              # section 46: the trefoil cursors
            if act in BRIDGE_WORK_CURSORS:
                return BRIDGE_WORK_CURSORS[act]
            if act in SMART_CURSORS:
                return act
        if target is None or self.game.app.ctrl_held():
            if units and not any(u.is_air for u in units):
                tx, ty = int(wx // TILE), int(wy // TILE)
                m = self.world.map
                p = self.world.players[self.pid]
                explored = (not m.in_bounds(tx, ty)) or p.explored[ty * m.width + tx]
                if explored:
                    # ships sail on water, the others drive / walk on land: the
                    # spot is a move if any selected unit can get there
                    ships = any(u.defn.naval for u in units)
                    ground = any(not u.defn.naval for u in units)
                    if not ((ground and self._ground_passable_as_known(tx, ty, wx, wy))
                            or (ships and self._ship_passable_as_known(tx, ty, wx, wy))):
                        return "invalid"
            return "move"
        if target.owner != self.pid:
            return "move"
        return "select"

    def unload_at_units(self) -> List[object]:
        """The selection when it is only flying transports with cargo (the
        Alt + right-click UNLOAD AT order, section 47), else []."""
        units = self.own_units()
        if units and all((((u.defn.flying and u.defn.can_transport)
                           or getattr(u.defn, "boat_transport", False))   # section 52
                          and u.has_cargo)
                         or getattr(u, "deck", None) is not None          # section 69
                         for u in units):
            return units
        return []

    def unload_at_kind(self, wx: float, wy: float) -> str:
        """Alt + right-click UNLOAD AT at (wx, wy): "unload" (land, or ground
        the player has not explored), "invalid" (water / cliff / a bridge
        deck as the player knows it) or "" (Alt not held, or the selection
        is not only carrying transport helicopters)."""
        alt = getattr(self.game.app, "alt_held", None)
        if alt is None or not alt() or not self.unload_at_units():
            return ""
        m = self.world.map
        tx, ty = int(wx // TILE), int(wy // TILE)
        if not m.in_bounds(tx, ty):
            return "invalid"
        if not self.world.players[self.pid].explored[ty * m.width + tx]:
            return "unload"
        if not m.ground_passable(tx, ty) or m.bridge_at(tx, ty) is not None:
            return "invalid"
        return "unload"

    def cursor_kind(self, pos) -> str:
        """Context cursor for the mouse at screen ``pos`` in the map view."""
        if self.camera.dragging:
            return "pan"
        if not self.camera.view_rect.collidepoint(pos):
            return "arrow"
        if self.placement_role:
            if self.wall_mode():
                info = self.wall_info()
                return "build" if info and info["valid"] else "invalid"
            info = self.placement_info()
            return "build" if info and info["valid"] else "invalid"
        if self.target_mode:
            return self.target_cursor(*self.camera.screen_to_ground(*pos))
        if self._press is not None:
            return "arrow"
        wx, wy = self.camera.screen_to_ground(*pos)
        ua = self.unload_at_kind(wx, wy)
        if ua:
            return ua
        target = self.world.entity_at(wx, wy, visible_to=self.pid)
        if self.own_units():
            return self._command_kind(target, wx, wy)
        b = self.selected_building()
        if b is not None and b.owner == self.pid and self._tower_target(b, wx, wy) is not None:
            return "attack"
        if target is not None:
            return "select"
        if b is not None and b.owner == self.pid and b.defn.produces and b.complete:
            return "rally"
        return "arrow"

    # ------------------------------------------------------------------
    # drawing
    # ------------------------------------------------------------------
    def draw_overlay(self, surf: pygame.Surface) -> None:
        """Command markers (expanding rings / chevrons), the target-mode
        previews, the wall line ghost and the oil-field hover label."""
        if self.target_mode == "salvo":
            self._draw_salvo_preview(surf)
        elif self.target_mode == "launch":
            self._draw_launch_preview(surf)
        elif self.target_mode:
            self._draw_target_preview(surf)
        if not self.placement_role and self.target_mode in (None, "attack"):
            self._draw_min_range(surf)
        self._draw_build_queue(surf)
        self._draw_patrol(surf)
        if not self.placement_role and not self.target_mode and self._press is None:
            self._draw_transport_preview(surf)
        if self.wall_mode():
            self._draw_wall_ghost(surf)
        elif self.placement_role == "oil_rig" or (
                not self.placement_role and not self.target_mode and self._press is None
                and self.hover_id is None and self._hover_still > 0.45):
            if self.placement_role or not (self._draw_barrel_label(surf)
                                           or self._draw_bridge_label(surf)
                                           or self._draw_landmark_label(surf)
                                           or self._draw_fire_label(surf)):
                if not self._draw_field_label(surf) and not self.placement_role:
                    self._draw_scenery_label(surf)
        if not self.markers:
            return
        cam = self.camera
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        for wx, wy, kind, age in self.markers:
            sx, sy = cam.ground_to_screen(wx, wy)
            t = age / MARKER_TIME
            col = _MARK_COLORS.get(kind, (220, 220, 220))
            r = int(4 + 12 * (1.0 - t))
            w = 2 if t < 0.6 else 1
            pygame.draw.ellipse(surf, col, (sx - r, sy - r * 0.6, r * 2, r * 1.2), w)
            if kind in ("move", "rally"):
                d = int(10 * (1.0 - t)) + 3
                for ang in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):
                    ux, uy = math.cos(ang), math.sin(ang) * 0.6
                    tip = (sx + ux * d, sy + uy * d)
                    pygame.draw.line(surf, col, tip, (tip[0] + ux * 5 - uy * 4, tip[1] + uy * 5 + ux * 3), 2)
                    pygame.draw.line(surf, col, tip, (tip[0] + ux * 5 + uy * 4, tip[1] + uy * 5 - ux * 3), 2)
            elif kind in ("attack", "bomb", "salvo", "attack_move", "sabotage", "mark", "ignite",
                          "launch", "force_attack", "attack_ground", "bombard", "ram"):
                pygame.draw.line(surf, col, (sx - r, sy), (sx + r, sy), 1)
                pygame.draw.line(surf, col, (sx, sy - r), (sx, sy + r), 1)
            elif kind in ("pickup", "unload"):
                up = 1 if kind == "pickup" else -1      # arrow: lift / set down
                tip = (sx, sy - 6 * up)
                pygame.draw.line(surf, col, (sx, sy - 6), (sx, sy + 6), 2)
                pygame.draw.line(surf, col, tip, (sx - 4, tip[1] + 4 * up), 2)
                pygame.draw.line(surf, col, tip, (sx + 4, tip[1] + 4 * up), 2)
        surf.set_clip(old)

    # -- bulldozer build queue (section 12) ----------------------------------
    def build_queue_routes(self) -> List[Tuple[object, List[object]]]:
        """``[(dozer, [site, ...])]`` for the selected own bulldozers that are
        constructing: the current site first, then the queued ones in order."""
        w = self.world
        out = []
        for u in self.selected_dozers():
            sites = [w.get(i) for i in w.build_plan(u.id)]
            sites = [b for b in sites if b is not None]
            if sites:
                out.append((u, sites))
        return out

    def _draw_patrol(self, surf: pygame.Surface) -> None:
        """Patrol routes: dashed loop through the points of every selected
        patrolling unit (numbered), and the route being set up (PATROL mode)."""
        cam = self.camera
        units = [u for u in self.own_units() if u.order == "patrol" and len(u.patrol_pts) > 1]
        pending = self.patrol_points if self.target_mode == "patrol" else []
        if not units and not pending:
            return
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        dark = (14, 18, 24)

        def route(pts, loop: bool, numbers: bool, skip_first: bool) -> None:
            sp = [cam.ground_to_screen(x, y) for x, y in pts]
            seg = list(zip(sp, sp[1:] + ([sp[0]] if loop else [])))
            for a, b in seg:
                _dashed_line(surf, dark, (a[0] + 1, a[1] + 1), (b[0] + 1, b[1] + 1), 6, 1)
                _dashed_line(surf, PATROL_COLOR, a, b, 6, 1)
            if numbers:
                for n, (sx, sy) in enumerate(sp, 1):
                    if skip_first and n == 1:
                        continue
                    k = n - 1 if skip_first else n
                    img = text(str(k), 12, dark, True)
                    r = max(8, img.get_width() // 2 + 4)
                    pygame.draw.circle(surf, dark, (int(sx), int(sy)), r + 1)
                    pygame.draw.circle(surf, PATROL_COLOR, (int(sx), int(sy)), r)
                    surf.blit(img, img.get_rect(center=(int(sx), int(sy) + 1)))

        shown = set()
        for u in units[:12]:
            key = tuple((round(x), round(y)) for x, y in u.patrol_pts[1:])
            route(u.patrol_pts, True, key not in shown, True)
            shown.add(key)
        if pending:
            acts = self.target_actors("patrol")
            if acts:
                cx = sum(u.x for u in acts) / len(acts)
                cy = sum(u.y for u in acts) / len(acts)
                route([(cx, cy)] + list(pending), False, True, True)
        surf.set_clip(old)

    def group_labels(self) -> Dict[int, str]:
        """``{id: "2"}``: the control group number of every selected own
        entity that is in a group (empty while nothing is selected); the
        renderer shows them at the corner of the selection brackets."""
        if not self.groups or not self.selection:
            return {}
        mine: Dict[int, List[int]] = {}
        for n in sorted(self.groups):
            for i in self.groups[n]:
                mine.setdefault(i, []).append(n)
        return {e.id: ",".join(str(n) for n in mine[e.id][:3])
                for e in self.entities() if e.owner == self.pid and e.id in mine}

    def _draw_build_queue(self, surf: pygame.Surface) -> None:
        """Dashed route from each selected bulldozer through its construction
        sites, every site tagged with its place in the order (1, 2, 3 ...);
        while placing with Ctrl held, a "queue #n" label at the cursor."""
        cam = self.camera
        routes = self.build_queue_routes()
        if routes:
            old = surf.get_clip()
            surf.set_clip(cam.view_rect)
            labelled = {}
            for u, sites in routes:
                pts = [cam.ground_to_screen(u.x, u.y)]
                pts += [cam.ground_to_screen(b.x, b.y) for b in sites]
                for a, b in zip(pts, pts[1:]):
                    _dashed_line(surf, (20, 16, 10), (a[0] + 1, a[1] + 1),
                                 (b[0] + 1, b[1] + 1), 6, 1)
                    _dashed_line(surf, QUEUE_ROUTE_COLOR, a, b, 6, 1)
                for n, b in enumerate(sites, 1):
                    labelled.setdefault(b.id, (n, pts[n]))
            for n, (sx, sy) in labelled.values():
                img = text(str(n), 13, (20, 16, 10), True)
                r = max(9, img.get_width() // 2 + 5)
                pygame.draw.circle(surf, (20, 16, 10), (int(sx), int(sy)), r + 1)
                pygame.draw.circle(surf, QUEUE_ROUTE_COLOR if n > 1 else Theme.GOOD,
                                   (int(sx), int(sy)), r)
                surf.blit(img, img.get_rect(center=(int(sx), int(sy) + 1)))
            surf.set_clip(old)
        if (self.placement_role and not self.wall_mode() and self.placement_tile is not None
                and self.game.app.ctrl_held() and self.selected_dozers()):
            pos = self.game.app.mouse_pos
            if cam.view_rect.collidepoint(pos):
                tx, ty = self.placement_tile
                fw, fh = self._footprint(self.placement_role)
                dz = self.queue_dozer((tx + fw / 2.0) * TILE, (ty + fh / 2.0) * TILE)
                n = len(self.world.build_plan(dz.id)) + 1 if dz is not None else 1
                self._plate(surf, pos, [(f"Build queue #{n}", 12, QUEUE_ROUTE_COLOR, True)],
                            below=26)

    # -- heavy helicopter transport (section 13) --------------------------------
    def _draw_transport_preview(self, surf: pygame.Surface) -> None:
        """Right-click preview of selected transports: BOARD / "LAND & LOAD" over
        own cargo.  Open ground shows nothing: a loaded transport just moves
        there (unloading is the UNLOAD button)."""
        units = self.own_units()
        helis = [u for u in units if u.defn.can_transport and u.heli_mode == "transport"]
        cam = self.camera
        pos = self.game.app.mouse_pos
        if not cam.view_rect.collidepoint(pos) or self.game.app.ctrl_held():
            return
        if not helis:
            self._draw_jeep_preview(surf, units, pos)
            return
        w = self.world
        wx, wy = cam.screen_to_ground(*pos)
        target = self._target_entity(wx, wy)
        act = w.smart_action([u.id for u in units], wx, wy)
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        col = _MARK_COLORS["unload"]
        if act == "pickup" and target is not None and target.owner == self.pid:
            if target.kind == "unit" and target.defn.can_transport:
                inf = [u for u in units if u.is_infantry]
                lines = [("BOARD", 13, col, True),
                         (f"{len(inf)} infantry walk to the landed helicopter", 11,
                          Theme.TEXT_DIM, False)]
            else:
                what = ("infantry" if target.is_infantry else target.defn.name)
                lines = [("LAND & LOAD", 13, col, True),
                         (f"lands next to the {what}", 11, Theme.TEXT_DIM, False)]
            self._plate(surf, pos, lines, below=22)
        surf.set_clip(old)

    def _draw_jeep_preview(self, surf: pygame.Surface, units, pos) -> None:
        """Patrol Jeep boarding (section 15): "BOARD" when infantry hover an
        own jeep with free seats, "LOAD" when a jeep hovers own infantry."""
        if not units:
            return
        w = self.world
        wx, wy = self.camera.screen_to_ground(*pos)
        target = self._target_entity(wx, wy)
        if target is None or target.owner != self.pid or target.kind != "unit":
            return
        if w.smart_action([u.id for u in units], wx, wy) != "pickup":
            return
        col = _MARK_COLORS["pickup"]
        if "module" in getattr(target.defn, "abilities", ()):
            # section 69: a Longbow / Bastion onto a Corvette's stern
            why = w.deck_reason(target, units[0]) if hasattr(w, "deck_reason") else "-"
            ok = [u for u in units if hasattr(w, "deck_reason") and not w.deck_reason(target, u)]
            if ok and w.boat_shore(target) is None:
                why = "Move the corvette to a shore first"
            lines = [("BOARD", 13, col, True),
                     ((f"{ok[0].defn.name} drives onto the stern" if not why else why), 11,
                      Theme.TEXT_DIM if not why else Theme.WARN, False)]
        elif getattr(target.defn, "boat_transport", False):
            # transport boat (section 52): ground units board at the shore
            can = getattr(w, "boat_can_load", None)
            on = [u for u in units if can is not None and can(target, u)]
            veh = sum(1 for u in on if not u.is_infantry)
            lines = [("BOARD", 13, col, True),
                     (f"{veh} vehicle{'s' if veh != 1 else ''} + {len(on) - veh} infantry "
                      f"- the boat comes to the shore", 11, Theme.TEXT_DIM, False),
                     (f"{int(getattr(target, 'cargo_room', 0) or 0)} slots free "
                      f"(a vehicle takes {data.BOAT_VEHICLE_SLOTS})", 11, Theme.TEXT_DIM,
                      False)]
        elif getattr(target.defn, "ground_transport", False):
            # engineers on a damaged jeep repair it first (World._smart_plan)
            fr = getattr(w, "field_repairable", None)
            rep = [u for u in units if u.is_infantry and fr is not None
                   and fr(target, u)]
            inf = [u for u in units if u.is_infantry and u not in rep]
            free = max(0, int(getattr(target, "cargo_room", 0) or 0))
            n = min(len(inf), free)
            lines = [("BOARD", 13, col, True),
                     (f"{n} of {len(inf)} infantry get in ({free} seat"
                      f"{'s' if free != 1 else ''} free)", 11, Theme.TEXT_DIM, False)]
            if rep:
                lines.append((f"{len(rep)} engineer{'s' if len(rep) != 1 else ''}"
                              f" repair it first", 11, Theme.TEXT_DIM, False))
        elif any(getattr(u.defn, "boat_transport", False) for u in units):
            lines = [("LOAD", 13, col, True),
                     ("the boat sails to the nearest shore - they get in there", 11,
                      Theme.TEXT_DIM, False)]
        elif target.is_infantry and any(getattr(u.defn, "ground_transport", False)
                                        for u in units):
            lines = [("LOAD", 13, col, True),
                     ("the jeep stops - the infantry walk over and get in", 11,
                      Theme.TEXT_DIM, False)]
        else:
            return
        old = surf.get_clip()
        surf.set_clip(self.camera.view_rect)
        self._plate(surf, pos, lines, below=22)
        surf.set_clip(old)

    # -- target previews ------------------------------------------------------
    def _plate(self, surf: pygame.Surface, pos, lines, below: int = 18) -> None:
        """Dark label plate with text ``lines`` [(text, size, colour, bold)]
        centred below screen point ``pos``."""
        imgs = [text(t, sz, col, bold) for t, sz, col, bold in lines]
        if not imgs:
            return
        bw = max(img.get_width() for img in imgs) + 10
        bh = sum(img.get_height() for img in imgs) + 4
        vr = self.camera.view_rect
        x = min(max(int(pos[0]) - bw // 2, vr.x + 2), vr.right - bw - 2)
        y = int(pos[1]) + below
        if y + bh > vr.bottom - 2:
            y = int(pos[1]) - below - bh
        plate = pygame.Surface((bw, bh), pygame.SRCALPHA)
        plate.fill((10, 8, 6, 170))
        surf.blit(plate, (x, y))
        y += 2
        for img in imgs:
            surf.blit(img, img.get_rect(midtop=(x + bw // 2, y)))
            y += img.get_height()

    def _area(self, surf: pygame.Surface, pos, radius: float, col, ok: bool = True) -> None:
        """Translucent target circle (``radius`` px) at screen ``pos``."""
        r = max(4, int(radius))
        if not ok:
            col = (250, 70, 50)
        pulse = 0.5 + 0.5 * math.sin(self.time * 5.0)
        area = pygame.Surface((2 * r + 6, 2 * r + 6), pygame.SRCALPHA)
        c = (r + 3, r + 3)
        pygame.draw.circle(area, col + (int(26 + 26 * pulse),), c, r)
        pygame.draw.circle(area, (12, 10, 8, 190), c, r + 1, 3)
        pygame.draw.circle(area, col + (230,), c, r, 2)
        surf.blit(area, (int(pos[0]) - c[0], int(pos[1]) - c[1]))

    def _draw_target_preview(self, surf: pygame.Surface) -> None:
        """Range rings, the affected area and a label for the target modes."""
        cam = self.camera
        pos = self.game.app.mouse_pos
        mode = self.target_mode
        acts = self.target_actors()
        if not acts or not cam.view_rect.collidepoint(pos):
            return
        w = self.world
        wx, wy = cam.screen_to_ground(*pos)
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        lines = []
        dim = Theme.TEXT_DIM
        if mode == "attack":
            kind = self.target_cursor(wx, wy)
            b = self.own_armed_building()
            if b is not None and not self.own_units():
                rng = max((b.weapon_range(wp) for wp in b.weapons), default=0.0)
                c = cam.ground_to_screen(b.x, b.y)
                _dashed_circle(surf, (255, 110, 70, 110), c, rng + b.w * TILE / 2.0)
                _elev_ring(surf, (255, 110, 70, 60), c, rng, b, b.w * TILE / 2.0)
            t = self._target_entity(wx, wy)
            if kind == "force_attack" and t is None and self.attack_action(wx, wy) \
                    == "attack_bridge":
                kind = "attack_bridge"
            label = {"attack": "ATTACK", "bomb": "BOMB RUN", "ignite": "IGNITE",
                     "attack_bridge": "ATTACK BRIDGE",
                     "force_attack": "FORCE ATTACK", "attack_ground": "FIRE AT GROUND",
                     "ram": "RAM", "bombard": "BOMBARD MARK",
                     "invalid": ("OUT OF RANGE" if b is not None and not self.own_units()
                                 else "CANNOT ATTACK")}.get(kind, "ATTACK")
            col = {"invalid": Theme.BAD, "force_attack": (255, 206, 70),
                   "bombard": (255, 170, 80)}.get(kind, (255, 150, 90))
            lines.append((label, 13, col, True))
            if kind == "force_attack":
                own = t is not None and t.owner == self.pid
                lines.append(("friendly fire!" if own else "attack the neutral target", 11,
                              Theme.WARN if own else dim, False))
            elif kind == "attack_ground":
                lines.append(("keeps firing at the spot (S stops)", 11, dim, False))
            elif kind == "attack_bridge":
                br = w.bridge_at(wx, wy, self.pid)
                if br is not None:
                    lines.append((f"hp {int(br['hp'])}/{int(br['max_hp'])} - units keep "
                                  "shelling it until it falls", 11, dim, False))
                lines.append(("only explosives hurt it - units on it die when it falls", 11,
                              Theme.WARN, False))
            elif kind == "ignite":
                lines.append(("set the oil rig on fire", 11, dim, False))
            elif kind == "ram":
                lines.append(("demolish it with the blade", 11, dim, False))
            elif kind == "bombard":
                n = self._bombard_count(wx, wy)
                lines.append((f"{n} artillery shelling the area until stopped", 11,
                              Theme.GOOD if n else Theme.WARN, False))
            elif kind == "bomb" and t is None:
                lines.append(("bomb the spot", 11, dim, False))
        elif mode == "mark":
            u, reason = self.mark_sniper(wx, wy)
            for s_ in acts:
                rng_fn = getattr(w, "mark_range_px", None)     # (halved in a sandstorm)
                _dashed_circle(surf, (255, 214, 70, 110), cam.ground_to_screen(s_.x, s_.y),
                               rng_fn(s_) if rng_fn is not None else s_.sight_px)
            md = acts[0].defn.mark
            rings = w.mark_rings({"pid": self.pid, "x": wx, "y": wy, "radius": md.radius_px})
            if u is not None and rings.get("outer", 0.0) > 0:
                # where the artillery must stand: between the two rings
                c = pos
                _dashed_circle(surf, (255, 170, 80, 120), c, rings["outer"], 96)
                if getattr(w, "levels", None) is not None:
                    # section 45: artillery 1 / 2 levels above reaches farther
                    for ro in rings.get("outer_levels") or ():
                        if ro > rings["outer"]:
                            _dashed_circle(surf, (255, 170, 80, 55), c, ro, 128)
                if rings.get("inner", 0.0) > 0:
                    _dashed_circle(surf, (255, 80, 60, 140), c, rings["inner"], 40)
            self._area(surf, pos, md.radius_px, (255, 214, 70), u is not None)
            lines.append(("ARTILLERY MARK", 13, (255, 214, 90), True))
            if u is None:
                lines.append((reason or "Out of sight", 11, Theme.BAD, False))
            else:
                n = self._artillery_between(wx, wy, rings)
                lines.append(("stays until replaced or cleared", 11, dim, False))
                lines.append((f"{n} fortified artillery between the rings"
                              if n else "no fortified artillery between the rings", 11,
                              Theme.GOOD if n else dim, False))
        elif mode == "designate":
            t, reason, ok = self.designate_target(wx, wy)
            for s_ in acts:
                rng = w.designate_range(s_)
                c = cam.ground_to_screen(s_.x, s_.y)
                _dashed_circle(surf, (255, 70, 55, 120), c, rng)
                _elev_ring(surf, (255, 70, 55, 60), c, rng, s_)
            lines.append(("DESIGNATE TARGET", 13, (255, 90, 70), True))
            if t is None:
                lines.append((reason, 11, Theme.BAD, False))
            else:
                lines.append((f"laser on the {t.defn.name} - missile homes in", 11, dim, False))
                if len(ok) < len(acts):
                    lines.append((f"{len(ok)} of {len(acts)} snipers in range", 11,
                                  Theme.WARN, False))
        elif mode in RUN_MODES:
            lines.extend(self._draw_run_line(surf, pos, acts))
        elif mode == "paradrop":
            troops = sum(len(u.passengers) for u in acts)
            u = acts[0]
            a = math.atan2(wy - u.y, wx - u.x)
            sp = data.CHUTE_SPACING * TILE
            k = (len(u.passengers) - 1) / 2.0
            for i in range(len(u.passengers)):
                q = (i - k) * sp
                x, y = cam.ground_to_screen(wx + math.cos(a) * q, wy + math.sin(a) * q)
                pygame.draw.circle(surf, (110, 210, 255), (int(x), int(y)), 6, 2)
            lines.append((f"PARADROP  {troops} soldiers", 13, (130, 215, 255), True))
            lines.append(("they jump in a fly-by, no landing", 11, dim, False))
            if any(v.carried is not None for v in acts):
                lines.append(("the vehicle stays on board", 11, Theme.WARN, False))
        elif mode == "land":
            t = self._target_entity(wx, wy)
            pad = (t is not None and t.kind == "building" and t.owner == self.pid
                   and w.rearm_pad_usable(t, self.pid))
            plane = next((u for u in acts if u.defn.gunship is not None), None)
            if plane is not None and not pad:
                strip = self._strip_preview(plane, wx, wy)
                if strip is None:
                    lines.append(("NO ROOM FOR A PLANE", 13, Theme.BAD, True))
                    lines.append(("needs a free, flat strip", 11, dim, False))
                else:
                    a, b = cam.ground_to_screen(*strip[:2]), cam.ground_to_screen(*strip[2:])
                    _dashed_line(surf, (110, 210, 255), a, b)
                    pygame.draw.circle(surf, (110, 210, 255), (int(b[0]), int(b[1])), 9, 2)
                    lines.append(("LAND ON THIS STRIP", 13, (130, 215, 255), True))
                    lines.append(("fuel only by tanker, no ammo", 11, dim, False))
                return lines
            self._area(surf, pos, 1.2 * TILE, (110, 210, 255),
                       w.map.in_bounds(int(wx // TILE), int(wy // TILE)))
            lines.append(("LAND ON THE PAD" if pad else "LAND HERE", 13, (130, 215, 255), True))
        elif mode == "recon":
            rd = acts[0].defn.recon
            self._area(surf, pos, rd.radius_px, (120, 230, 255),
                       w.map.in_bounds(int(wx // TILE), int(wy // TILE)))
            lines.append((f"RECON  reveal for {rd.duration:g} s", 13, (140, 230, 255), True))
        elif mode == "scanner":
            heli = min(acts, key=lambda u: (u.x - wx) ** 2 + (u.y - wy) ** 2)
            role = heli.defn.scanner.role
            try:
                sd = data.unit_def(heli.faction, role)
                radius, life = sd.sight_px, sd.lifetime
            except KeyError:
                radius, life = 7 * TILE, 240.0
            _dashed_line(surf, (120, 230, 255), cam.ground_to_screen(heli.x, heli.y,
                                                                   getattr(heli, "z", 0.0)), pos)
            self._area(surf, pos, radius, (120, 230, 255))
            lines.append((f"DROP SCANNER  reveals {life / 60.0:g} min", 13, (140, 230, 255),
                          True))
        elif mode == "repair":
            plan, _ids = self._repair_plan(self._target_entity(wx, wy), wx, wy)
            kind = self.repair_cursor(wx, wy)
            lines.append(({"repair_building": "REPAIR BUILDING", "field_repair":
                           "REPAIR VEHICLE", "rebuild_bridge": "REBUILD BRIDGE",
                           "repair_bridge": "REPAIR BRIDGE"}.get(plan or kind, "REPAIR"), 13,
                          (190, 230, 90), True))
            if plan in BRIDGE_WORK_CURSORS:
                lines.append((self._bridge_cost_text(self._bridge_work_at(wx, wy)), 11, dim,
                              False))
            elif kind == "invalid":
                lines.append(("click a damaged own building / vehicle", 11, dim, False))
        elif mode == "sabotage":
            ok = self.sabotage_target(wx, wy) is not None
            lines.append(("SABOTAGE", 13, (255, 110, 80), True))
            if not ok:
                lines.append(("click an enemy building", 11, dim, False))
        self._plate(surf, pos, lines)
        surf.set_clip(old)

    # -- cruise missile ----------------------------------------------------------
    def _missile_area(self, surf: pygame.Surface, pos, radius: float, ok: bool,
                      locked: bool = False) -> None:
        """The blast circle of a cruise missile at screen ``pos``: falloff
        rings and a crosshair; red where the target is not allowed."""
        r = max(6, int(radius))
        col = (255, 170, 50) if ok else (250, 55, 40)
        if locked:
            col = (255, 70, 40)
        pulse = 0.5 + 0.5 * math.sin(self.time * (9.0 if locked else 5.0))
        size = 2 * r + 24
        area = pygame.Surface((size, size), pygame.SRCALPHA)
        c = (size // 2, size // 2)
        pygame.draw.circle(area, col + (int(30 + (40 if locked else 22) * pulse),), c, r)
        pygame.draw.circle(area, col + (int(40 + 30 * pulse),), c, max(3, r // 2))
        pygame.draw.circle(area, (12, 10, 8, 200), c, r + 1, 4)
        pygame.draw.circle(area, col + (240,), c, r, 2)
        pygame.draw.circle(area, col + (150,), c, max(3, r // 2), 1)
        gap_ = 6
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a = (c[0] + dx * gap_, c[1] + dy * gap_)
            b = (c[0] + dx * (r + 10), c[1] + dy * (r + 10))
            pygame.draw.line(area, (12, 10, 8, 200), a, b, 4)
            pygame.draw.line(area, col + (235,), a, b, 2)
        if not ok:
            # hatching over a fogged / dark spot
            for k in range(-r, r, 9):
                pygame.draw.line(area, col + (90,), (c[0] + k, c[1] + r), (c[0] + k + r, c[1]), 1)
        if locked:
            rr = r + 4 + int(4 * pulse)
            box = pygame.Rect(c[0] - rr, c[1] - rr, 2 * rr, 2 * rr)
            for i in range(4):
                a0 = math.radians(90 * i + 20 + self.time * 60)
                pygame.draw.arc(area, col + (255,), box, a0, a0 + math.radians(50), 3)
        surf.blit(area, (int(pos[0]) - c[0], int(pos[1]) - c[1]))

    def _draw_launch_preview(self, surf: pygame.Surface) -> None:
        """LAUNCH targeting: blast preview at the mouse (red over spots that
        are not visible), the locked target and what the blast would do."""
        acts = self.target_actors("launch")
        if not acts:
            return
        cam = self.camera
        pos = self.game.app.mouse_pos
        radius = self.missile_radius()
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        lock = self.missile_lock
        b = acts[0]
        near_lock = False
        inside = cam.view_rect.collidepoint(pos)
        wx = wy = 0.0
        desig = None
        if inside:
            wx, wy = cam.screen_to_ground(*pos)
            desig = self.world.designated_at(self.pid, wx, wy)
            near_lock = lock is not None and (
                (desig is not None and desig.id == self.missile_lock_target)
                or (desig is None and math.hypot(wx - lock[0], wy - lock[1]) <= 1.5 * TILE))
        if lock is not None:
            lp = cam.ground_to_screen(lock[0], lock[1])
            _dashed_line(surf, (255, 90, 60), cam.ground_to_screen(b.x, b.y), lp, 10)
            self._missile_area(surf, lp, radius, True, locked=True)
            left = max(0.0, lock[2] - self.time)
            if not near_lock:
                self._plate(surf, lp, [("HOMING - TARGET LOCKED" if self.missile_lock_target
                                        is not None else "TARGET LOCKED", 13, (255, 90, 60),
                                        True),
                                       ("click it again or Enter: LAUNCH", 11, Theme.AMBER,
                                        False),
                                       (f"right-click / Esc: cancel  ({int(math.ceil(left))} s)",
                                        11, Theme.TEXT_DIM, False)], below=int(radius) + 14)
        if inside:
            ok = desig is not None or self.missile_target_ok(wx, wy)
            if not near_lock:
                self._missile_area(surf, pos, radius, ok)
            lines = [("HOMING MISSILE" if desig is not None else "CRUISE MISSILE", 13,
                      (255, 180, 80) if ok else Theme.BAD, True)]
            if desig is not None:
                lines.append((f"follows the designated {desig.defn.name}", 11, (255, 90, 60),
                              True))
            if not ok:
                lines.append(("Target must be visible", 12, Theme.BAD, True))
            else:
                pv = self.missile_preview(wx, wy)
                if pv["destroys"]:
                    names = pv["destroys"]
                    more = f" +{len(names) - 2}" if len(names) > 2 else ""
                    lines.append(("Destroys: " + ", ".join(names[:2]) + more, 11, Theme.GOOD,
                                  True))
                for name, frac in pv["damages"][:2]:
                    lines.append((f"{name}: -{int(min(1.0, frac) * 100)}% hp", 11, Theme.AMBER,
                                  False))
                if pv["units"]:
                    n = pv["units"]
                    lines.append((f"{n} enemy unit{'s' if n != 1 else ''} in the blast", 11,
                                  Theme.TEXT_DIM, False))
                lines.append(("click again or Enter: LAUNCH" if near_lock
                              else "click: lock the target", 11,
                              Theme.AMBER_GLOW if near_lock else Theme.TEXT_DIM, near_lock))
            self._plate(surf, pos, lines, below=int(radius) + 14)
        surf.set_clip(old)

    # -- minimum range (catapult trucks) ------------------------------------------
    def _draw_min_range(self, surf: pygame.Surface) -> None:
        """Range rings of selected units with a minimum range (catapult trucks)
        while aiming at an enemy, and a hint when the target is too close."""
        units = [u for u in self.own_units() if getattr(u, "has_min_range", False)]
        cam = self.camera
        pos = self.game.app.mouse_pos
        if not units or not cam.view_rect.collidepoint(pos):
            return
        wx, wy = cam.screen_to_ground(*pos)
        t = self._target_entity(wx, wy)
        target = t if t is not None and self.world.hostile(t.owner, self.pid) else None
        if target is None and self.target_mode != "attack":
            return
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        for u in units[:8]:
            mn = u.ground_min_range()
            c = cam.ground_to_screen(u.x, u.y)
            _dashed_circle(surf, (250, 190, 60, 110), c, u.max_range())
            _elev_ring(surf, (250, 190, 60, 55), c, u.max_range(), u)
            if mn > 0:
                _dashed_circle(surf, (250, 70, 50, 170), c, mn, 40)
        if target is not None:
            able = [u for u in units if u.can_attack(target)]
            close = [u for u in able if gap(u, target) < u.min_range_vs(target)]
            lines = []
            if not able:
                lines.append(("GROUND TARGETS ONLY", 13, Theme.BAD, True))
            elif len(close) == len(able):
                m = max(u.min_range_vs(target) for u in close) / TILE
                lines.append(("TOO CLOSE", 13, Theme.WARN, True))
                if all(u.immobile for u in close):
                    lines.append((f"inside the {m:g}-tile dead zone - cannot fire", 11,
                                  Theme.TEXT_DIM, False))
                else:
                    lines.append((f"minimum range {m:g} tiles - backs off first", 11,
                                  Theme.TEXT_DIM, False))
            if lines:
                # above the cursor, clear of the (nearby) trucks' attack plate
                self._plate(surf, (pos[0], pos[1] - 44 - 17 * len(lines)), lines, below=0)
        surf.set_clip(old)

    # -- burning ground ---------------------------------------------------------
    def _draw_fire_label(self, surf: pygame.Surface) -> bool:
        """"Burning ground" label for a visible fire under the resting mouse.
        Returns True if one was drawn."""
        cam = self.camera
        pos = self.game.app.mouse_pos
        w = self.world
        if not cam.view_rect.collidepoint(pos) or not getattr(w, "fires", None):
            return False
        wx, wy = cam.screen_to_ground(*pos)
        tx, ty = int(wx // TILE), int(wy // TILE)
        if not w.map.in_bounds(tx, ty) or not w.tile_visible(self.pid, tx, ty):
            return False
        fires = w.fires_near(wx, wy, 0.0)
        if not fires:
            return False
        left = max(f["until"] for f in fires) - w.time
        rig = any(f.get("kind") == "rig" for f in fires)
        lines = [("Burning oil rig" if rig else "Burning ground", 13, (255, 150, 60), True),
                 (f"{int(math.ceil(max(0.0, left)))} s left - hurts every ground unit", 11,
                  Theme.TEXT_DIM, False),
                 ("heavy armour is slowed; units path around it", 11, Theme.TEXT_DIM, False)]
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        self._plate(surf, pos, lines, below=26)
        surf.set_clip(old)
        return True

    # -- wall line ghost --------------------------------------------------------
    def _wall_sprite(self, faction: str, role: str):
        """(surface, anchor) of the wall ghost sprite, or None (no model yet)."""
        key = (faction, role)
        cache = self.__dict__.setdefault("_wall_sprites", {})
        if key not in cache:
            sp = getattr(self.game, "sprites", None)
            try:
                cache[key] = sp.ghost(faction, role) if sp is not None else None
            except Exception:           # the model is not there yet: plain blocks
                cache[key] = None
        return cache[key]

    def _draw_wall_ghost(self, surf: pygame.Surface) -> None:
        """Wall line ghost: one tile per segment (green = OK, red = blocked,
        amber = more than the oil pays for) and the total cost."""
        info = self.wall_info()
        if info is None:
            return
        cam = self.camera
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        sprite = self._wall_sprite(info["faction"], info["role"])
        ok_n = 0
        pts = []
        tint = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
        for tx, ty, prob in info["segments"]:
            sx, sy = cam.ground_to_screen(tx * TILE, ty * TILE)
            if not prob:
                ok_n += 1
            col = ((90, 240, 110) if ok_n <= info["affordable"] else (250, 190, 60)) \
                if not prob else (250, 70, 50)
            tint.fill(col + (70,))
            surf.blit(tint, (sx, sy))
            if not prob:
                pts.append((sx + TILE // 2, sy + TILE // 2))
                if sprite is not None:
                    img, (gx, gy) = sprite
                    surf.blit(img, (sx + gx, sy + gy))
                else:
                    block = pygame.Rect(sx + 5, sy + 5, TILE - 10, TILE - 10)
                    pygame.draw.rect(surf, (150, 146, 136), block)
                    pygame.draw.rect(surf, (70, 66, 60), block, 2)
            else:
                pygame.draw.line(surf, col, (sx + 8, sy + 8), (sx + TILE - 8, sy + TILE - 8), 2)
                pygame.draw.line(surf, col, (sx + TILE - 8, sy + 8), (sx + 8, sy + TILE - 8), 2)
            pygame.draw.rect(surf, col, (sx, sy, TILE, TILE), 1)
        if len(pts) > 1:
            pygame.draw.lines(surf, (230, 226, 210), False, pts, 1)
        n, bad = info["valid"], len(info["segments"]) - info["valid"]
        pos = self.game.app.mouse_pos
        cost_col = Theme.AMBER if info["affordable"] >= n else Theme.BAD
        lines = [(f"WALL  {n} x {info['cost']} = {info['total']} oil", 13, cost_col, True)]
        if bad:
            lines.append((f"{bad} segment{'s' if bad != 1 else ''} blocked", 11, Theme.BAD, False))
        if info["affordable"] < n:
            lines.append((f"oil for {info['affordable']} only", 11, Theme.BAD, False))
        if not info["dragging"]:
            lines.append(("press and drag to draw a line", 11, Theme.TEXT_DIM, False))
        self._plate(surf, pos, lines, below=22)
        surf.set_clip(old)

    # -- oil field label --------------------------------------------------------
    def _draw_barrel_label(self, surf: pygame.Surface) -> bool:
        """"Oil barrel +640" plate over a seen loose barrel under the mouse (a
        harvester drives there and takes it on a right-click)."""
        cam = self.camera
        pos = self.game.app.mouse_pos
        if not cam.view_rect.collidepoint(pos):
            return False
        wx, wy = cam.screen_to_ground(*pos)
        b = self.world.barrel_at(wx, wy, self.pid)
        if b is None:
            return False
        harv = any(self.world.takes_barrels(u) for u in self.own_units())
        lines = [(f"Oil barrel  +{int(b['oil'])}", 13, Theme.AMBER_GLOW, True),
                 ("Right-click to collect it (unload at a refinery)" if harv
                  else "Send a harvester or a tanker (bulldozer, G: 100 per trip)", 11,
                  Theme.GOOD if harv else Theme.TEXT_DIM, False),
                 ("Explodes when hit!", 11, Theme.WARN, False)]
        self._plate(surf, pos, lines, below=22)
        return True

    def _draw_landmark_label(self, surf: pygame.Surface) -> bool:
        """Hover plate over a free, explored old-world landmark (section 46)
        or a seen uranium crate: its name and capacity, the holder's bonus,
        the loot cache / uranium left (as last seen) and the radiation
        warning."""
        cam = self.camera
        pos = self.game.app.mouse_pos
        w = self.world
        if not hasattr(w, "landmark_info") or not cam.view_rect.collidepoint(pos):
            return False
        wx, wy = cam.screen_to_ground(*pos)
        dozers = [u for u in self.own_units() if u.role == "bulldozer"]
        dim = Theme.TEXT_DIM
        crate = w.uranium_at(wx, wy, self.pid)
        if crate is not None:
            lines = [("Uranium crate", 13, Theme.AMBER_GLOW, True),
                     ("Right-click with a bulldozer to pick it up" if dozers else
                      "A bulldozer can pick it up: +200 energy at the main building",
                      11, Theme.GOOD if dozers else dim, False),
                     ("Radiates: hurts units right next to it", 11, Theme.WARN, False)]
            self._plate(surf, pos, lines, below=22)
            return True
        st = w.site_at(wx, wy, self.pid)           # (free as this player knows it)
        if st is None or st.get("landmark") is None:
            return False
        m = w.map
        p = w.players[self.pid]
        cx, cy = st["tx"] + st["w"] // 2, st["ty"] + st["h"] // 2
        if not p.explored[cy * m.width + cx]:
            return False
        info = w.landmark_info(sid=st["id"])
        if info is None:
            return False
        known = w.site_known(st, self.pid)
        cap = info.get("capacity") or w.site_capacity(st)
        lines = [(info["name"], 13, Theme.AMBER_GLOW, True),
                 (f"Free - holds {cap} infantry (right-click with infantry)", 11, dim, False)]
        if info["kind"] == "nuclear":
            lines.append((f"Bulldozers fetch its uranium: +{int(data.URANIUM_ENERGY)} energy "
                          "per load", 11, Theme.GOOD, False))
        elif info.get("bonus"):
            lines.append((info["bonus"], 11, Theme.GOOD, False))
        visible = w.tile_visible(self.pid, cx, cy)
        if info["kind"] == "military":
            loot = known["loot"]
            lines.append((f"Loot cache: {int(loot)} oil for the first to take it" if loot
                          else "Looted", 11, Theme.AMBER if loot else dim, False))
        elif info["kind"] == "nuclear":
            if visible:
                left = int(info.get("uranium") or 0)
                cap_u = int(data.URANIUM_PER_SITE)
                lines.append((f"Uranium: {left} of {cap_u} loads left"
                              + (" - right-click with a bulldozer" if left else ""), 11,
                              Theme.AMBER if left else dim, False))
            else:
                lines.append(("Uranium: unknown", 11, dim, False))
            lines.append(("RADIATION hurts units nearby (not aircraft or Sand Mutants)", 11,
                          Theme.WARN, False))
            lines.append(("Nothing can be built in the zone", 11, Theme.WARN, False))
        self._plate(surf, pos, lines, below=22)
        return True

    def _bridge_cost_text(self, br: Optional[dict]) -> str:
        """"rebuild: 320 oil" / "repair: about 40 oil" for a bridge a
        bulldozer could work on (paid as the work goes on)."""
        w = self.world
        if br is None:
            return ""
        full = w.bridge_rebuild_cost(br["id"])
        if br["state"] == "destroyed":
            left = full * (1.0 - float(br.get("progress", 0.0)))
            return f"rebuild: {int(round(left))} oil, paid as the work goes on"
        miss = 1.0 - br["hp"] / max(1.0, br["max_hp"])
        cost = full * data.BRIDGE_REPAIR_COST * miss
        return f"repair: about {max(1, int(round(cost)))} oil"

    def _bridge_look(self, br: dict) -> tuple:
        """The look of ``br`` the player last saw (view memory: a bridge that
        fell under the fog still shows standing)."""
        ren = getattr(self.game, "renderer", None)
        if ren is not None and hasattr(ren, "bridge_looks"):
            look = ren.bridge_looks(self.pid).get(br["id"])
            if look is not None:
                return look
        st = br["state"]
        return (st, br["hp"] / max(1.0, br["max_hp"]), float(br.get("progress", 0.0)), st)

    def _draw_bridge_label(self, surf: pygame.Surface) -> bool:
        """Hover plate over a seen bridge (section 32): its state (hp, fallen,
        rebuild progress, as last seen), what a bulldozer would do (with the
        oil cost) and that explosives can bring it down."""
        cam = self.camera
        pos = self.game.app.mouse_pos
        w = self.world
        if not getattr(w, "bridges", None) or not cam.view_rect.collidepoint(pos):
            return False
        wx, wy = cam.screen_to_ground(*pos)
        br = w.bridge_at(wx, wy, self.pid)
        if br is None:
            return False
        _look, ratio, prog, live = self._bridge_look(br)
        dozers = [u for u in self.own_units() if w.can_work_bridge(u)]
        dim = Theme.TEXT_DIM
        if live == "destroyed":
            head = "Destroyed bridge" + (f"  rebuilt {int(prog * 100)}%" if prog > 0 else "")
            lines = [(head, 13, Theme.BAD, True),
                     ("Impassable" if dozers else "Impassable - a bulldozer can rebuild it",
                      11, dim, False)]
        else:
            mx = br["max_hp"]
            head = f"Bridge  {int(round(ratio * mx))}/{int(mx)}"
            col = Theme.AMBER_GLOW if ratio >= 0.999 else (Theme.WARN if ratio > 0.33
                                                            else Theme.BAD)
            if live == "collapsing":
                head, col = "Bridge collapsing!", Theme.BAD
            lines = [(head, 13, col, True)]
        lines.append((self._bridge_height_text(br, live), 11, Theme.TEXT, False))
        # ``br`` is the bridge as this player knows it (World.bridge_known:
        # last seen under the fog), so nothing here reads the live deck
        if w.bridge_needs_work(br):
            what = "rebuild" if br["state"] == "destroyed" else "repair"
            cost = self._bridge_cost_text(br)
            if dozers:
                lines.append((f"Right-click with the bulldozer to {what} ({cost})", 11,
                              Theme.GOOD, False))
            else:
                lines.append((f"Bulldozer: right-click to {what} ({cost})", 11, dim, False))
        if live != "destroyed":
            lines.append(("Explosives can destroy it (A + click)", 11, Theme.WARN, False))
        self._plate(surf, pos, lines, below=22)
        return True

    def _bridge_height_text(self, br: dict, live: str) -> str:
        """Section 48: "High bridge - ships pass under" / "Low bridge -
        blocks ships" (a fallen low deck: the waterway is open)."""
        try:
            high = bool(self.world.map.bridges[int(br["id"])].high)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            high = False
        if high:
            return BRIDGE_HIGH_TEXT
        return BRIDGE_LOW_DOWN_TEXT if live == "destroyed" else BRIDGE_LOW_TEXT

    def _draw_offshore_label(self, surf: pygame.Surface, field, pos) -> None:
        """Section 48: the plate of an offshore oil field (no rig, no
        harvester can use it until naval units come)."""
        lines = [(OFFSHORE_FIELD_TEXT, 13, Theme.AMBER, True),
                 (f"Reserve {int(field.reserve):,}", 11, Theme.TEXT_DIM, False)]
        if getattr(field, "rich", False):
            lines.append((f"{RICH_FIELD_TITLE}: {RICH_FIELD_NOTE}", 11, Theme.AMBER_GLOW, False))
        old = surf.get_clip()
        surf.set_clip(self.camera.view_rect)
        self._plate(surf, pos, lines, below=26)
        surf.set_clip(old)

    def _draw_scenery_label(self, surf: pygame.Surface) -> bool:
        """Section 109: the plate of explored dunes, dead forests and wreck fields."""
        cam = self.camera
        pos = self.game.app.mouse_pos
        m = self.world.map
        if not cam.view_rect.collidepoint(pos):
            return False
        wx, wy = cam.screen_to_ground(*pos)
        tx, ty = int(wx // TILE), int(wy // TILE)
        if not m.in_bounds(tx, ty) or m.tile(tx, ty) not in SCENERY_GROUND:
            return False                    # (a road built over it)
        i = ty * m.width + tx
        line = SCENERY_TEXT.get(m.scenery[i])
        if line is None or m.rail[i] or not self.world.players[self.pid].explored[i]:
            return False
        ren = getattr(self.game, "renderer", None)
        if ren is not None and hasattr(ren, "remembered_buildings") and any(
                b.tx <= tx < b.tx + b.w and b.ty <= ty < b.ty + b.h
                for b in ren.remembered_buildings(self.pid)):
            return False                    # an enemy building seen here before
        self._plate(surf, pos, [(line, 11, Theme.TEXT, False)], below=22)
        return True

    def _draw_field_label(self, surf: pygame.Surface) -> bool:
        """"Deep field" / "Oil field" label for the explored oil field under the
        mouse (hover, and while placing an oil rig); False without one there."""
        cam = self.camera
        pos = self.game.app.mouse_pos
        if not cam.view_rect.collidepoint(pos):
            return False
        w = self.world
        m = w.map
        wx, wy = cam.screen_to_ground(*pos)
        tx, ty = int(wx // TILE), int(wy // TILE)
        if not m.in_bounds(tx, ty):
            return False
        field = m.field_at(tx, ty)
        if field is None and self.placement_role == "oil_rig" and self.placement_tile:
            px, py = self.placement_tile
            field = m.field_at(px, py) or m.field_at(px + 1, py + 1)
        if field is None and hasattr(m, "offshore_at"):
            off = m.offshore_at(tx, ty)
            if off is None and self.placement_role == "oil_rig" and self.placement_tile:
                px, py = self.placement_tile
                off = m.offshore_at(px, py) or m.offshore_at(px + 1, py + 1)
            if off is not None and w.players[self.pid].explored[ty * m.width + tx]:
                self._draw_offshore_label(surf, off, pos)
                return True
            return False
        if field is None or not w.players[self.pid].explored[ty * m.width + tx]:
            return False
        deep = bool(getattr(field, "deep", False))
        rich = bool(getattr(field, "rich", False))      # (section 109)
        lines = [(RICH_FIELD_TITLE if rich else "Deep field" if deep else "Shallow field", 13,
                  Theme.AMBER_GLOW if deep or rich else Theme.AMBER, True),
                 (f"Reserve {int(field.reserve):,}", 11, Theme.TEXT_DIM, False)]
        if rich:
            lines.append((RICH_FIELD_NOTE, 11, Theme.AMBER_GLOW, False))
        # section 14: can harvesters scoop it directly (shallow, surface oil left)?
        note_fn = getattr(w, "oil_field_note", None)
        note = note_fn(field.id) if note_fn is not None else ""
        if note:
            depleted = "depleted" in note.lower() or field.reserve <= 0
            lines.append((note, 11, Theme.WARN if depleted else
                          (Theme.TEXT_DIM if deep else Theme.GOOD), not deep))
            info = w.field_info(field.id) if hasattr(w, "field_info") else {}
            if not deep and info.get("surface_left", 0.0) > 0:
                lines.append((f"Surface oil left {int(info['surface_left']):,}"
                              + (f"  |  {info['harvesters']} harvester"
                                 f"{'s' if info['harvesters'] != 1 else ''}"
                                 if info.get("harvesters") else ""), 11, Theme.TEXT_DIM,
                              False))
        if deep:
            lines.append(("rigs pump +60% with the drill upgrade" if not w.has_upgrade(
                self.pid, "drill_improvement") else "drill upgrade: +60% oil", 11,
                Theme.TEXT_DIM, False))
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        self._plate(surf, pos, lines, below=26)
        surf.set_clip(old)
        return True

    def _draw_salvo_preview(self, surf: pygame.Surface) -> None:
        """Salvo targeting: the impact area at the mouse, range rings and aim lines."""
        cam = self.camera
        pos = self.game.app.mouse_pos
        trucks = self.salvo_trucks(ready_only=True)
        if not trucks or not cam.view_rect.collidepoint(pos):
            return
        sd = trucks[0].defn.salvo
        wx, wy = cam.screen_to_ground(*pos)
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        out = 0
        rings: List[Tuple[float, float, bool]] = []
        segs = max(24, int(math.pi * sd.range_px / 7) * 2)       # ~7 px dashes
        for u in trucks:
            ux, uy = cam.ground_to_screen(u.x, u.y)
            ok = math.hypot(u.x - wx, u.y - wy) <= sd.range_px
            out += not ok
            col = (120, 230, 110) if ok else (250, 190, 60)
            # trucks standing together share one range ring
            if not any(k == ok and math.hypot(ux - rx, uy - ry) < 2 * TILE for rx, ry, k in rings):
                rings.append((ux, uy, ok))
                _dashed_circle(surf, col + (90,), (ux, uy), sd.range_px, segs)
            _dashed_line(surf, col, (ux, uy), pos, 9)
        widen = getattr(self.world, "salvo_scatter_px", None)    # (wider in a sandstorm)
        r = int(widen(sd) if widen is not None else sd.scatter_px)
        pulse = 0.5 + 0.5 * math.sin(self.time * 6.0)
        area = pygame.Surface((2 * r + 6, 2 * r + 6), pygame.SRCALPHA)
        c = (r + 3, r + 3)
        pygame.draw.circle(area, (255, 80, 30, int(36 + 34 * pulse)), c, r)
        pygame.draw.circle(area, (20, 8, 4, 200), c, r + 1, 3)
        pygame.draw.circle(area, (255, 130, 50, 235), c, r, 2)
        pygame.draw.circle(area, (255, 150, 60, 120), c, max(4, int(r * (0.35 + 0.6 * pulse))), 1)
        # where the rockets may come down
        for i in range(sd.count):
            a = i * 2.399963 + self.time * 0.6
            k = math.sqrt((i + 0.5) / sd.count) * (r - 3)
            pygame.draw.circle(area, (255, 220, 140, 210),
                               (int(c[0] + math.cos(a) * k), int(c[1] + math.sin(a) * k)), 2)
        surf.blit(area, (pos[0] - c[0], pos[1] - c[1]))
        n = len(trucks)
        label = f"SALVO  {n} x {sd.count} rockets" if n > 1 else f"SALVO  {sd.count} rockets"
        lines = [text(label, 13, (255, 170, 90), True)]
        if out:
            lines.append(text("out of range - trucks move in", 11, Theme.WARN))
        bw = max(img.get_width() for img in lines) + 10
        bh = sum(img.get_height() for img in lines) + 4
        plate = pygame.Surface((bw, bh), pygame.SRCALPHA)
        plate.fill((10, 8, 6, 160))
        y = pos[1] + r + 6
        surf.blit(plate, (pos[0] - bw // 2, y))
        y += 2
        for img in lines:
            surf.blit(img, img.get_rect(midtop=(pos[0], y)))
            y += img.get_height()
        surf.set_clip(old)
