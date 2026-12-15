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
      selected own producing building; cancels placement mode
    * middle drag - pan (handled together with the camera)

Keys: ``S`` stop, ``H`` / ``Space`` jump to the main building, ``Ctrl+1..9``
store a control group, ``1..9`` recall it (twice quickly: centre on it),
``Shift+1..9`` add it to the selected units, ``Esc`` cancel a box drag /
placement.

Invariant: a building or an enemy entity is only ever selected on its own;
every way of changing the selection keeps that (see
:meth:`InputController.enforce_selection_rules`).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import pygame

from . import data
from .mapgen import OIL
from .settings import TILE

#: edge-scroll cursor names by (dx, dy) direction
SCROLL_CURSORS = {(0, -1): "scroll_n", (1, -1): "scroll_ne", (1, 0): "scroll_e",
                  (1, 1): "scroll_se", (0, 1): "scroll_s", (-1, 1): "scroll_sw",
                  (-1, 0): "scroll_w", (-1, -1): "scroll_nw"}

#: every cursor shape :func:`draw_cursor` knows
CURSORS = ("arrow", "select", "move", "attack", "harvest", "build", "heal", "invalid",
           "rally", "pan") + tuple(SCROLL_CURSORS.values())

DRAG_THRESHOLD = 5          # px before a left press becomes a box drag
DOUBLE_CLICK_TIME = 0.35    # s
GROUP_DOUBLE_TAP = 0.45     # s: pressing a group key twice centres the camera
MARKER_TIME = 0.7           # s a command marker stays visible

_MARK_COLORS = {"move": (110, 240, 120), "attack": (250, 80, 60), "rally": (242, 172, 52),
                "harvest": (242, 172, 52), "build": (250, 210, 70), "heal": (120, 230, 255)}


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
    if kind in ("attack", "move") and t:
        k = 1.0 + 0.08 * math.sin(t * 9.0)
        w = int(img.get_width() * k)
        img = pygame.transform.smoothscale(img, (w, w))
        hx, hy = int(hx * k), int(hy * k)
    surf.blit(img, (int(pos[0]) - hx, int(pos[1]) - hy))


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
        self.hover_id: Optional[int] = None
        self.markers: List[list] = []        # [wx, wy, kind, age]
        self.time = 0.0
        self._press: Optional[Tuple[int, int]] = None      # screen pos of a left press
        self._press_world: Optional[Tuple[float, float]] = None   # same point in the world
        self._press_shift = False
        self.drag_rect: Optional[pygame.Rect] = None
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
        return [u for u in self.own_units() if u.defn.can_build]

    def prune(self) -> None:
        """Drop dead / vanished entities from the selection and groups."""
        w = self.world
        dead = [i for i in self.selection if (w.get(i) is None or not w.get(i).alive)]
        for i in dead:
            self.selection.discard(i)
        if dead:
            for k in list(self.groups):
                self.groups[k] = [i for i in self.groups[k] if w.get(i) is not None]
        # enemies that disappeared into the fog cannot stay selected
        for e in self.entities():
            if e.owner != self.pid and not w.is_visible_to(e, self.pid):
                self.selection.discard(e.id)
        self.enforce_selection_rules()
        if self.placement_role and not self.selected_dozers():
            self.cancel_placement()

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

    def select_same_type_on_screen(self, e) -> None:
        """Double click: all own units of ``e``'s role inside the view."""
        rect = self.camera.world_rect()
        units = self.world.units_in_rect(rect, self.pid)
        self.selection = {u.id for u in units if u.role == e.role} | {e.id}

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

    def command_at(self, wx: float, wy: float) -> bool:
        """Right-click at world point: smart command / rally point."""
        w = self.world
        ids = self.own_unit_ids()
        if ids:
            target = w.entity_at(wx, wy, visible_to=self.pid)
            kind = self._command_kind(target, wx, wy)
            w.cmd_smart(ids, wx, wy)
            if target is not None and kind in ("attack", "harvest", "build", "heal"):
                self._add_marker(target.x, target.y, kind)
            else:
                self._add_marker(wx, wy, "move")
            self._ui_sound()
            return True
        b = self.selected_building()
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

    def go_home(self) -> None:
        """Centre the camera on the main building (or any own building/unit)."""
        w = self.world
        bs = w.buildings_of(self.pid)
        main = [b for b in bs if b.role == "main_building"]
        target = (main or bs or w.units_of(self.pid) or [None])[0]
        if target is not None:
            self.camera.center_on(target.x, target.y)

    def _ui_sound(self) -> None:
        snd = getattr(self.game, "sound", None)
        if snd is not None:
            snd.play("click", 0.6)

    # ------------------------------------------------------------------
    # control groups
    # ------------------------------------------------------------------
    def store_group(self, n: int) -> None:
        ids = self.own_unit_ids()
        if not ids:
            b = self.selected_building()
            ids = [b.id] if b is not None and b.owner == self.pid else []
        if ids:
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
        self._update_placement_tile(self.game.app.mouse_pos)
        return True

    def cancel_placement(self) -> None:
        self.placement_role = None
        self.placement_tile = None

    def _footprint(self, role: str) -> Tuple[int, int]:
        faction = self.world.players[self.pid].faction
        return data.building_def(faction, role).footprint

    def _update_placement_tile(self, pos) -> None:
        if not self.placement_role:
            return
        w_, h_ = self._footprint(self.placement_role)
        wx, wy = self.camera.screen_to_world(*pos)
        tx = int(math.floor(wx / TILE - w_ / 2.0 + 0.5))
        ty = int(math.floor(wy / TILE - h_ / 2.0 + 0.5))
        if self.placement_role == "oil_rig":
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
        field = m.field_at(int(wx // TILE), int(wy // TILE))
        if field is None:
            for j in range(fh):
                for i in range(fw):
                    field = m.field_at(tx + i, ty + j)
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
            if not self.world.can_place(self.pid, "oil_rig", ox, oy):
                continue
            d = ((ox + fw / 2.0) * TILE - wx) ** 2 + ((oy + fh / 2.0) * TILE - wy) ** 2
            if best_d is None or d < best_d or (d == best_d and (ox, oy) < best):
                best, best_d = (ox, oy), d
        return best

    def _tile_ok(self, role: str, x: int, y: int) -> bool:
        w = self.world
        m = w.map
        if not m.in_bounds(x, y) or not w.ground_passable(x, y):
            return False
        if role == "oil_rig":
            return m.tile(x, y) == OIL
        return m.buildable(x, y)

    def placement_info(self) -> Optional[dict]:
        """Ghost description for ``WorldRenderer.draw(placement=...)``."""
        if not self.placement_role or self.placement_tile is None:
            return None
        role = self.placement_role
        tx, ty = self.placement_tile
        faction = self.world.players[self.pid].faction
        fw, fh = self._footprint(role)
        valid = self.world.can_place(self.pid, role, tx, ty)
        tiles = [(tx + i, ty + j, self._tile_ok(role, tx + i, ty + j))
                 for j in range(fh) for i in range(fw)]
        return {"faction": faction, "role": role, "tx": tx, "ty": ty, "valid": valid,
                "tiles": tiles}

    def try_place(self) -> bool:
        """Left click in placement mode: build with the nearest selected dozer."""
        if not self.placement_role or self.placement_tile is None:
            return False
        dozers = self.selected_dozers()
        if not dozers:
            self.cancel_placement()
            return False
        tx, ty = self.placement_tile
        fw, fh = self._footprint(self.placement_role)
        cx, cy = (tx + fw / 2.0) * TILE, (ty + fh / 2.0) * TILE
        dozer = min(dozers, key=lambda u: (u.x - cx) ** 2 + (u.y - cy) ** 2)
        ok = self.world.cmd_build(dozer.id, self.placement_role, tx, ty)
        if ok:
            self._add_marker(cx, cy, "build")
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
                    self._update_placement_tile(ev.pos)
                    self.try_place()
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
                wx, wy = self.camera.screen_to_world(*ev.pos)
                self.command_at(wx, wy)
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
            if ev.button == 1 and self._press is not None:
                shift = self._press_shift or app.shift_held()
                self._update_drag(ev.pos)
                box = self._drag_world_rect(ev.pos)
                if self.drag_rect is not None and box is not None and box[2] * box[3] > 4:
                    self.box_select_world(box, shift)
                else:
                    self._click_world(self._press_world, shift)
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

    def _click(self, pos, shift: bool) -> None:
        self._click_world(self.camera.screen_to_world(*pos), shift)

    def _click_world(self, world_pos, shift: bool) -> None:
        wx, wy = world_pos
        e = self.world.entity_at(wx, wy, visible_to=self.pid)
        last_t, last_id = self._last_click
        if (e is not None and e.kind == "unit" and e.owner == self.pid and last_id == e.id
                and self.time - last_t < DOUBLE_CLICK_TIME):
            self.select_same_type_on_screen(e)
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
                self.store_group(n)
            else:
                self.recall_group(n, shift)
            return True
        if k == pygame.K_s and self.own_units():
            self.stop()
            return True
        if k in (pygame.K_h, pygame.K_SPACE):
            self.go_home()
            return True
        if k == pygame.K_ESCAPE and (self.placement_role or self._press is not None):
            # Esc cancels a box drag / placement before it opens the menu
            self.cancel_drag()
            self.cancel_placement()
            return True
        return False

    # ------------------------------------------------------------------
    # per frame
    # ------------------------------------------------------------------
    def update(self, dt: float) -> None:
        self.time += dt
        self.prune()
        pos = self.game.app.mouse_pos
        if self.camera.view_rect.collidepoint(pos):
            wx, wy = self.camera.screen_to_world(*pos)
            e = self.world.entity_at(wx, wy, visible_to=self.pid)
            self.hover_id = e.id if e is not None else None
        else:
            self.hover_id = None
        self._update_drag(pos)
        self._update_placement_tile(pos)
        for m in self.markers:
            m[3] += dt
        self.markers = [m for m in self.markers if m[3] < MARKER_TIME]

    def _command_kind(self, target, wx: float, wy: float) -> str:
        """What a right click at (wx, wy) on ``target`` would do."""
        units = self.own_units()
        if target is None:
            if units and not any(u.is_air for u in units):
                tx, ty = int(wx // TILE), int(wy // TILE)
                m = self.world.map
                p = self.world.players[self.pid]
                explored = (not m.in_bounds(tx, ty)) or p.explored[ty * m.width + tx]
                if explored and not m.ground_passable(tx, ty):
                    return "invalid"
            return "move"
        if target.owner != self.pid:
            return "attack" if any(u.can_attack(target) for u in units) else "move"
        if target.kind == "building":
            if target.role == "oil_rig" and target.complete and \
                    any(u.defn.can_harvest for u in units):
                return "harvest"
            if target.role == "refinery" and target.complete and \
                    any(u.defn.can_harvest and u.cargo > 0 for u in units):
                return "harvest"
            if not target.complete and any(u.defn.can_build for u in units):
                return "build"
            return "select"
        if target.is_infantry and target.hp < target.max_hp and \
                any(u.defn.can_heal and u.id != target.id for u in units):
            return "heal"
        return "select"

    def cursor_kind(self, pos) -> str:
        """Context cursor for the mouse at screen ``pos`` in the map view."""
        if self.camera.dragging:
            return "pan"
        if not self.camera.view_rect.collidepoint(pos):
            return "arrow"
        if self.placement_role:
            info = self.placement_info()
            return "build" if info and info["valid"] else "invalid"
        if self._press is not None:
            return "arrow"
        wx, wy = self.camera.screen_to_world(*pos)
        target = self.world.entity_at(wx, wy, visible_to=self.pid)
        if self.own_units():
            return self._command_kind(target, wx, wy)
        b = self.selected_building()
        if target is not None:
            return "select"
        if b is not None and b.owner == self.pid and b.defn.produces and b.complete:
            return "rally"
        return "arrow"

    # ------------------------------------------------------------------
    # drawing
    # ------------------------------------------------------------------
    def draw_overlay(self, surf: pygame.Surface) -> None:
        """Command markers (expanding rings / chevrons) in the map view."""
        if not self.markers:
            return
        cam = self.camera
        old = surf.get_clip()
        surf.set_clip(cam.view_rect)
        for wx, wy, kind, age in self.markers:
            sx, sy = cam.world_to_screen(wx, wy)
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
            elif kind == "attack":
                pygame.draw.line(surf, col, (sx - r, sy), (sx + r, sy), 1)
                pygame.draw.line(surf, col, (sx, sy - r), (sx, sy + r), 1)
        surf.set_clip(old)
