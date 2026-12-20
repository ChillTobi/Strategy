"""Camera: which part of the battlefield is shown in the map view.

``x, y`` are the world-pixel coordinates of the top-left corner of the view;
``view_rect`` is the screen rectangle of the map view (left of the sidebar).

Scrolling (see :meth:`Camera.update`):

* edge scrolling - the mouse within ``edge_margin`` px of the window border
  (only while the window has mouse focus and ``edge_scroll`` is enabled);
* middle mouse button held: grab-and-pan (the map follows the mouse);
* keyboard: arrow keys always; W / D always; **S scrolls down only when no
  own unit is selected** - with units selected S is the *stop* hotkey - and
  **A scrolls left only when nothing that can attack is selected** - A is
  then the *attack* hotkey.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Optional, Tuple

import pygame

from .settings import HEIGHT_SCALE

#: how far (px) the camera may show beyond the map border
OVERSCROLL = 0


def _setting_num(settings, name: str, default: float) -> float:
    """Numeric user setting, ``default`` if missing or not a finite number."""
    v = getattr(settings, name, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return default
    return float(v)


class Camera:
    """2D camera over a ``map_px_w`` x ``map_px_h`` world."""

    def __init__(self, x: float, y: float, view_rect, map_px_w: int, map_px_h: int):
        self.view_rect = pygame.Rect(view_rect)
        self.map_px_w = int(map_px_w)
        self.map_px_h = int(map_px_h)
        self.x = float(x)
        self.y = float(y)
        self._drag_anchor: Optional[Tuple[int, int]] = None
        self._drag_cam: Tuple[float, float] = (0.0, 0.0)
        #: plateaus (section 44): ``GameMap.project`` / ``unproject`` of the
        #: map shown (set by the game scene; None = a flat map, identity)
        self.project: Optional[Callable[[float, float], Tuple[float, float]]] = None
        self.unproject: Optional[Callable[[float, float], Tuple[float, float]]] = None
        self.clamp()

    def set_map(self, game_map) -> None:
        """Use ``game_map``'s plateau projection (section 44) for the ground
        conversions; a flat map (or None) keeps them the identity."""
        if game_map is not None and getattr(game_map, "has_levels", False):
            self.project, self.unproject = game_map.project, game_map.unproject
        else:
            self.project = self.unproject = None

    # ------------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------------
    def set_view_rect(self, rect) -> None:
        """Resize the view (keeps the same world point in the centre)."""
        cx, cy = self.center
        self.view_rect = pygame.Rect(rect)
        self.center_on(cx, cy)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.view_rect.w / 2.0, self.y + self.view_rect.h / 2.0)

    def clamp(self) -> None:
        """Keep the view on the map (centred if the map is smaller than the view)."""
        vw, vh = self.view_rect.w, self.view_rect.h
        if self.map_px_w <= vw:
            self.x = (self.map_px_w - vw) / 2.0
        else:
            self.x = min(max(self.x, -OVERSCROLL), self.map_px_w - vw + OVERSCROLL)
        if self.map_px_h <= vh:
            self.y = (self.map_px_h - vh) / 2.0
        else:
            self.y = min(max(self.y, -OVERSCROLL), self.map_px_h - vh + OVERSCROLL)

    def center_on(self, wx: float, wy: float) -> None:
        """Centre the view on the world point (wx, wy)."""
        self.x = wx - self.view_rect.w / 2.0
        self.y = wy - self.view_rect.h / 2.0
        self.clamp()

    def move(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy
        self.clamp()

    def world_to_screen(self, wx: float, wy: float, z: float = 0.0) -> Tuple[int, int]:
        return (int(wx - self.x + self.view_rect.x),
                int(wy - z * HEIGHT_SCALE - self.y + self.view_rect.y))

    def screen_to_world(self, sx: float, sy: float) -> Tuple[float, float]:
        """Screen px -> *view* coordinates: the flat world point drawn there
        when nothing were raised (drag boxes, ``World.units_in_rect``)."""
        return (sx - self.view_rect.x + self.x, sy - self.view_rect.y + self.y)

    def view_to_ground(self, vx: float, vy: float) -> Tuple[float, float]:
        """View coordinates -> the ground point drawn there (a plateau top
        is drawn raised; a cliff face gives its foot)."""
        f = self.unproject
        return f(vx, vy) if f is not None else (vx, vy)

    def screen_to_ground(self, sx: float, sy: float) -> Tuple[float, float]:
        """Screen px -> the ground point (world px) under it: what clicks,
        hovering, placement and every world command use."""
        vx, vy = self.screen_to_world(sx, sy)
        f = self.unproject
        return f(vx, vy) if f is not None else (vx, vy)

    def ground_to_screen(self, wx: float, wy: float, z: float = 0.0) -> Tuple[int, int]:
        """Screen px of the ground point (wx, wy) (``z`` above it), raised
        with its plateau - :meth:`world_to_screen` for things on the ground."""
        f = self.project
        if f is not None:
            wx, wy = f(wx, wy)
        return self.world_to_screen(wx, wy, z)

    def world_rect(self) -> pygame.Rect:
        """The visible area in world pixels."""
        return pygame.Rect(int(self.x), int(self.y), self.view_rect.w, self.view_rect.h)

    # ------------------------------------------------------------------
    # middle-mouse grab-and-pan
    # ------------------------------------------------------------------
    @property
    def dragging(self) -> bool:
        return self._drag_anchor is not None

    def start_drag(self, pos) -> None:
        self._drag_anchor = (int(pos[0]), int(pos[1]))
        self._drag_cam = (self.x, self.y)

    def drag_to(self, pos) -> None:
        if self._drag_anchor is None:
            return
        ax, ay = self._drag_anchor
        self.x = self._drag_cam[0] - (pos[0] - ax)
        self.y = self._drag_cam[1] - (pos[1] - ay)
        self.clamp()

    def end_drag(self) -> None:
        self._drag_anchor = None

    # ------------------------------------------------------------------
    # per-frame scrolling
    # ------------------------------------------------------------------
    @staticmethod
    def edge_direction(mouse_pos, window_size, margin: int) -> Tuple[int, int]:
        """(-1/0/1, -1/0/1) scroll direction for a mouse near the window edge."""
        mx, my = mouse_pos
        w, h = window_size
        dx = -1 if mx < margin else (1 if mx >= w - margin else 0)
        dy = -1 if my < margin else (1 if my >= h - margin else 0)
        return dx, dy

    def update(self, dt: float, settings, mouse_pos=None, window_size=None,
               focused: bool = False, keys: Iterable[int] = (), s_scrolls: bool = True,
               a_scrolls: bool = True) -> Tuple[int, int]:
        """Apply edge / keyboard scrolling for ``dt`` seconds.

        ``keys`` are the currently held key codes; ``s_scrolls`` tells whether
        S scrolls (False while own units are selected - S is then *stop*),
        ``a_scrolls`` whether A scrolls (False while something that can attack
        is selected - A is then *attack*).  Returns the edge-scroll direction
        (for the cursor).
        """
        speed = _setting_num(settings, "scroll_speed", 900.0)
        dx = dy = 0.0
        edge = (0, 0)
        if (mouse_pos is not None and window_size is not None and focused
                and getattr(settings, "edge_scroll", True) and not self.dragging):
            edge = self.edge_direction(mouse_pos, window_size,
                                       int(_setting_num(settings, "edge_margin", 12.0)))
            dx += edge[0]
            dy += edge[1]
        keys = set(keys)
        if pygame.K_LEFT in keys or (a_scrolls and pygame.K_a in keys):
            dx -= 1
        if pygame.K_RIGHT in keys or pygame.K_d in keys:
            dx += 1
        if pygame.K_UP in keys or pygame.K_w in keys:
            dy -= 1
        if pygame.K_DOWN in keys or (s_scrolls and pygame.K_s in keys):
            dy += 1
        dx = max(-1.0, min(1.0, dx))
        dy = max(-1.0, min(1.0, dy))
        if dx or dy:
            if dx and dy:
                dx *= 0.7071
                dy *= 0.7071
            self.move(dx * speed * dt, dy * speed * dt)
        return edge
