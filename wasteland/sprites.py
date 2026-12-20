"""SpriteBank: cached pre-rendered rotations of every 3D model, plus icons.

Every unit body, turret and shadow is rendered at ``ROTATIONS`` (32) yaw
angles by the software renderer in :mod:`wasteland.render3d`; buildings are
rendered once per look ("complete", "construct", "damaged"); concrete wall
segments once per set of joins (:meth:`SpriteBank.wall`). Everything is
rendered lazily on first use and cached; :meth:`SpriteBank.warmup`
pre-renders it all (about 3-4 s for both factions).

All sprite getters return ``(surface, (ax, ay))``: blit the surface at the
entity's projected screen position plus the anchor offset. The projected
position is the unit centre (at its altitude) for units and the footprint
top-left corner for buildings.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import pygame

from . import data, models
from .render3d import LIGHT, Model, mix, render, render_shadow
from .settings import HEIGHT_SCALE, TILE

Sprite = Tuple[pygame.Surface, Tuple[int, int]]

_TWO_PI = 2.0 * math.pi
BUILDING_STATES = ("complete", "construct", "damaged")


def _fin(sprite: Sprite) -> Sprite:
    """Convert a finished sprite to the display's pixel format (faster blits)."""
    surf, anchor = sprite
    if pygame.display.get_surface() is not None:
        try:
            surf = surf.convert_alpha()
        except pygame.error:
            pass
    return surf, anchor


def bridge_origin(bd) -> Tuple[float, float]:
    """World px of the top-left corner of the sprite box of bridge ``bd``
    (:class:`wasteland.mapgen.Bridge`): its deck plus one abutment tile on
    each bank (:func:`models.bridge_model` footprint coordinates)."""
    tx, ty, _w, _h = bd.rect_tiles()
    if bd.horizontal:
        return (tx - 1) * TILE, ty * TILE
    return tx * TILE, (ty - 1) * TILE


def outlined(sprite: Sprite, alpha: int = 120) -> Sprite:
    """Add a soft 1 px dark outline around a sprite (readability on busy ground)."""
    surf, (ax, ay) = sprite
    w, h = surf.get_size()
    sil = surf.copy()
    sil.fill((14, 12, 10, 0), special_flags=pygame.BLEND_RGBA_MAX)
    sil.fill((14, 12, 10, 255), special_flags=pygame.BLEND_RGBA_MIN)
    sil.fill((255, 255, 255, alpha), special_flags=pygame.BLEND_RGBA_MULT)
    out = pygame.Surface((w + 2, h + 2), pygame.SRCALPHA)
    for dx, dy in ((0, 1), (2, 1), (1, 0), (1, 2)):
        out.blit(sil, (dx, dy))
    out.blit(surf, (1, 1))
    return out, (ax - 1, ay - 1)


def _turret_roles() -> set:
    out = set()
    for (f, role), u in data.UNITS.items():
        if any(data.WEAPONS[w].turret for w in u.weapons):
            out.add(role)
    return out


class SpriteBank:
    """Pre-rendered, cached sprites for all units, buildings and icons."""

    ROTATIONS = 32
    ROTOR_FRAMES = 12
    #: wall joins pre-rendered by the warmup (lone, ends and straight runs in
    #: the 8 drag directions); corners / junctions render on first use
    WARM_WALL_MASKS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 0x11, 0x22, 0x44, 0x88)
    WRECK_ROTATIONS = 8
    ICON_SIZE = (96, 64)

    def __init__(self):
        self._unit_sprites: Dict[tuple, List[Optional[Sprite]]] = {}
        self._building_sprites: Dict[tuple, Sprite] = {}
        self._icons: Dict[tuple, pygame.Surface] = {}
        self._rotors: Dict[tuple, List[pygame.Surface]] = {}
        self._ghosts: Dict[tuple, Sprite] = {}
        self._wreck_models: Dict[tuple, Model] = {}
        self._tops: Dict[tuple, float] = {}
        self._turret_roles = _turret_roles()
        self._combo_models: Dict[tuple, Optional[Tuple[str, Model]]] = {}
        self._wall_sprites: Dict[tuple, Sprite] = {}
        self._filtered: Dict[tuple, Tuple[pygame.Surface, pygame.Surface]] = {}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @classmethod
    def rot_index(cls, angle: float, n: Optional[int] = None) -> int:
        """Index of the pre-rendered rotation closest to ``angle``."""
        n = n or cls.ROTATIONS
        return int(round(angle / _TWO_PI * n)) % n

    @staticmethod
    def team_color(faction: str, color=None) -> Tuple[int, int, int]:
        """Trim colour: the player's ``color`` (section 26) or the faction's."""
        return tuple(color) if color is not None else data.FACTIONS[faction].color

    @staticmethod
    def _tk(key: tuple, faction: str, color) -> tuple:
        """Cache key of a team-coloured sprite: the colour is appended only
        when it differs from the faction's own (a duel keeps the old keys)."""
        if color is None:
            return key
        color = tuple(color)
        f = data.FACTIONS.get(faction)
        if f is not None and color == tuple(f.color):
            return key
        return key + (color,)

    def _cached_rot(self, key: tuple, idx: int, n: int, make: Callable[[float], Sprite]) -> Sprite:
        lst = self._unit_sprites.get(key)
        if lst is None:
            lst = [None] * n
            self._unit_sprites[key] = lst
        spr = lst[idx]
        if spr is None:
            spr = _fin(make(idx * _TWO_PI / n))
            lst[idx] = spr
        return spr

    # ------------------------------------------------------------------
    # units
    # ------------------------------------------------------------------
    def _variant(self, faction: str, role: str, variant: str) -> Optional[Tuple[str, Model]]:
        """Resolve ``"base+extra+..."`` to (normalised name, model) or None.

        ``base`` is one of ``UnitModel.variants`` (or empty for the normal
        body), the extras are names of ``UnitModel.extras`` added to it (e.g.
        ``"fortified+trophy"``, ``"+scanner"``). Unknown names are ignored.
        """
        key = (faction, role, variant)
        if key in self._combo_models:
            return self._combo_models[key]
        um = models.unit_model(faction, role)
        base, _, rest = variant.partition("+")
        if base not in um.variants:
            base = ""
        extras = sorted({e for e in rest.split("+") if e in um.extras}) if rest else []
        res: Optional[Tuple[str, Model]] = None
        if base or extras:
            name = base + "".join("+" + e for e in extras)
            model = um.variants[base] if base else um.body
            if extras:
                model = Model([model] + [um.extras[e] for e in extras])
            res = (name, model)
        self._combo_models[key] = res
        return res

    def unit_body(self, faction: str, role: str, angle: float, frame: int = 0,
                  variant: str = "", color=None) -> Sprite:
        """Body sprite. ``frame`` 1/2 are infantry stride poses (0 = standing);
        ``variant`` picks an alternative body (``"empty"``: a heavy helicopter
        without its bomb load; ``"fortified"`` / ``"deploy"``: a fortified /
        deploying cannon truck or heavy) plus optional add-ons joined with
        ``"+"`` (``"fortified+trophy"``, ``"+scanner"``); unknown variants give
        the normal body.  ``color``: the owner's trim colour (default: the
        faction's)."""
        um = models.unit_model(faction, role)
        if frame and um.walk:
            model = um.walk[(frame - 1) % len(um.walk)]
        else:
            frame = 0
            model = um.body
        res = self._variant(faction, role, variant) if variant and frame == 0 else None
        if res is not None:
            variant, model = res
        else:
            variant = ""
        col = self.team_color(faction, color)
        key = ("body", faction, role, frame) if not variant else ("body", faction, role, variant)
        key = self._tk(key, faction, color)
        return self._cached_rot(key, self.rot_index(angle),
                                self.ROTATIONS, lambda a: outlined(render(model, a, col)))

    def unit_turret(self, faction: str, role: str, angle: float,
                    body_angle: Optional[float] = None, variant: str = "",
                    color=None) -> Optional[Sprite]:
        """Turret sprite (or None for units without a turret).

        The anchor is relative to the unit centre. If ``body_angle`` is given
        the turret mount offset (rotated with the hull) is included, so the
        turret sits exactly on its ring; otherwise it is centred. ``variant``
        picks one of ``UnitModel.turret_variants`` (the catapult's arm
        poses); unknown variants give the normal turret.
        """
        um = models.unit_model(faction, role)
        if um.turret is None:
            return None
        col = self.team_color(faction, color)
        model = um.turret_variants.get(variant) if variant else None
        if model is None:
            model, key = um.turret, ("turret", faction, role)
        else:
            key = ("turret", faction, role, variant)
        key = self._tk(key, faction, color)
        surf, (ax, ay) = self._cached_rot(key, self.rot_index(angle), self.ROTATIONS,
                                          lambda a: render(model, a, col))
        if body_angle is not None:
            ox, oy = self.turret_offset(faction, role, body_angle)
            return surf, (ax + ox, ay + oy)
        return surf, (ax, ay)

    def turret_offset(self, faction: str, role: str, body_angle: float) -> Tuple[int, int]:
        """Screen offset of the turret pivot from the unit centre."""
        um = models.unit_model(faction, role)
        mx, my = um.turret_mount
        if not mx and not my:
            return (0, 0)
        # snap to the same rotation as the body sprite to keep them aligned
        a = self.rot_index(body_angle) * _TWO_PI / self.ROTATIONS
        c, s = math.cos(a), math.sin(a)
        return (int(round(mx * c - my * s)), int(round(mx * s + my * c)))

    #: shadow opacity of ground units / rotorcraft fuselage, and of the
    #: rotor disc's shadow (a spinning rotor only half-blocks the light)
    SHADOW_ALPHA = 90
    AIR_SHADOW_ALPHA = 105
    ROTOR_SHADOW_ALPHA = 48

    def unit_shadow(self, faction: str, role: str, angle: float) -> Sprite:
        """Soft ground shadow (body + turret, + rotor disc for rotorcraft).

        Anchor relative to the ground point; for aircraft the view adds the
        altitude offset on top.
        """
        um = models.unit_model(faction, role)

        def make(a: float) -> Sprite:
            m = Model([um.body])
            if um.turret is not None:
                mx, my = um.turret_mount
                m.add(um.turret.move(mx, my))
            if um.rotor is None:
                return render_shadow(m, a, alpha=self.SHADOW_ALPHA)
            return self._rotor_shadow(render_shadow(m, a, alpha=self.AIR_SHADOW_ALPHA),
                                      um.rotors, a)
        return self._cached_rot(("shadow", faction, role), self.rot_index(angle),
                                self.ROTATIONS, make)

    def _rotor_shadow(self, body: Sprite, rotors, a: float) -> Sprite:
        """Add the soft disc shadows of spinning rotors to a fuselage shadow.

        ``rotors`` is one ``(x, y, z, radius, blades)`` hub or a list of them;
        overlapping discs (tandem rotors) do not darken each other.
        """
        if rotors and not isinstance(rotors[0], (tuple, list)):
            rotors = [rotors]
        c, s = math.cos(a), math.sin(a)
        sx, sy = -LIGHT[0] / LIGHT[2], -LIGHT[1] / LIGHT[2]
        discs = []
        for rx, ry, rz, radius, _blades in rotors:
            # the disc is horizontal: its shadow is a circle at the projected hub
            discs.append((rx * c - ry * s + rz * sx, rx * s + ry * c + rz * sy,
                          int(round(radius))))
        bs, (bx, by) = body
        x0 = min([bx] + [int(math.floor(hx)) - r - 2 for hx, _hy, r in discs])
        y0 = min([by] + [int(math.floor(hy)) - r - 2 for _hx, hy, r in discs])
        x1 = max([bx + bs.get_width()] + [int(math.ceil(hx)) + r + 2 for hx, _hy, r in discs])
        y1 = max([by + bs.get_height()] + [int(math.ceil(hy)) + r + 2 for _hx, hy, r in discs])
        w, h = x1 - x0, y1 - y0
        # union of the discs in one layer (BLEND_RGBA_MAX), blurred, then the body
        layer = pygame.Surface((w, h), pygame.SRCALPHA)
        for hx, hy, r in discs:
            pygame.draw.circle(layer, (8, 10, 6, self.ROTOR_SHADOW_ALPHA),
                               (int(round(hx)) - x0, int(round(hy)) - y0), r)
        layer = pygame.transform.smoothscale(
            pygame.transform.smoothscale(layer, (max(1, w // 2), max(1, h // 2))), (w, h))
        out = pygame.Surface((w, h), pygame.SRCALPHA)
        out.blit(bs, (bx - x0, by - y0))
        out.blit(layer, (0, 0))
        return out, (x0, y0)

    def rotor(self, faction: str, role: str, angle: float, phase: float) -> Optional[Sprite]:
        """Animated translucent rotor disc + blurred blades (main rotor).

        ``phase`` is any increasing animation time (e.g. ``unit.anim``); the
        anchor is relative to the unit's projected screen position (already
        including altitude) and includes the rotor hub offset.
        """
        um = models.unit_model(faction, role)
        if um.rotor is None:
            return None
        return self._rotor_sprite(faction, role, um.rotor, angle, phase)

    def rotors(self, faction: str, role: str, angle: float, phase: float) -> List[Sprite]:
        """Every rotor of a helicopter (tandem rotors: rear one last, it is higher)."""
        um = models.unit_model(faction, role)
        return [self._rotor_sprite(faction, role, r, angle, phase) for r in um.rotors]

    def _rotor_sprite(self, faction: str, role: str, rotor: tuple, angle: float,
                      phase: float) -> Sprite:
        rx, ry, rz, radius, blades = rotor
        key = (faction, role, radius, abs(blades))
        frames = self._rotors.get(key)
        if frames is None:
            frames = [_fin((self._make_rotor_frame(radius, abs(blades), i), (0, 0)))[0]
                      for i in range(self.ROTOR_FRAMES)]
            self._rotors[key] = frames
        idx = int(phase * 40.0) % self.ROTOR_FRAMES
        if blades < 0:          # counter-rotating
            idx = (self.ROTOR_FRAMES - 1 - idx + self.ROTOR_FRAMES // 2) % self.ROTOR_FRAMES
        surf = frames[idx]
        a = self.rot_index(angle) * _TWO_PI / self.ROTATIONS
        c, s = math.cos(a), math.sin(a)
        hx = rx * c - ry * s
        hy = rx * s + ry * c - rz * HEIGHT_SCALE
        half = surf.get_width() // 2
        return surf, (int(round(hx)) - half, int(round(hy)) - half)

    def unit_top(self, faction: str, role: str) -> float:
        """Height (world px) of the top of a unit's body (cargo sling point)."""
        key = ("top", faction, role)
        top = self._tops.get(key)
        if top is None:
            top = models.unit_model(faction, role).body.bounds()[5]
            self._tops[key] = top
        return top

    def hook_offset(self, faction: str, role: str, angle: float) -> Tuple[float, float, float]:
        """Rotated (dx, dy, z) of the cargo hook below a transport helicopter."""
        hx, hy, hz = models.unit_model(faction, role).hook
        a = self.rot_index(angle) * _TWO_PI / self.ROTATIONS
        c, s = math.cos(a), math.sin(a)
        return (hx * c - hy * s, hx * s + hy * c, hz)

    def _make_rotor_frame(self, radius: float, blades: int, frame: int) -> pygame.Surface:
        r = int(radius)
        size = 2 * r + 4
        c = size // 2
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(surf, (20, 22, 22, 38), (c, c), r)
        pygame.draw.circle(surf, (210, 210, 200, 40), (c, c), r, 1)
        sym = _TWO_PI / blades
        base = frame / self.ROTOR_FRAMES * sym
        layer = pygame.Surface((size, size), pygame.SRCALPHA)
        for trail, alpha, width in ((0.42, 34, 3), (0.26, 60, 3), (0.12, 100, 2), (0.0, 175, 2)):
            layer.fill((0, 0, 0, 0))
            for b in range(blades):
                a = base + b * sym - trail
                ex = c + math.cos(a) * r
                ey = c + math.sin(a) * r
                pygame.draw.line(layer, (24, 24, 24, alpha), (c, c), (ex, ey), width)
            surf.blit(layer, (0, 0))
        pygame.draw.circle(surf, (40, 40, 40, 230), (c, c), 2)
        return surf

    def wreck(self, faction: str, role: str, angle: float) -> Sprite:
        """Charred hulk of a destroyed vehicle (8 rotations, lazily rendered)."""
        key = (faction, role)
        m = self._wreck_models.get(key)
        if m is None:
            um = models.unit_model(faction, role)
            m = Model()
            for p in um.body.parts:
                if not p.fragile:
                    m.add(p.copy(color=mix(p.color if not p.team else (90, 80, 70),
                                           (30, 27, 24), 0.62),
                                 team=False, emissive=False, shine=0.0))
            if um.turret is not None:
                mx, my = um.turret_mount
                t = um.turret.rot_z(0.7).move(mx, my)
                for p in t.parts:
                    m.add(p.copy(color=mix(p.color, (30, 27, 24), 0.62), team=False,
                                 shine=0.0))
            m = m.scale(1.0, 1.0, 0.85)
            self._wreck_models[key] = m
        return self._cached_rot(("wreck", faction, role),
                                self.rot_index(angle, self.WRECK_ROTATIONS),
                                self.WRECK_ROTATIONS, lambda a: render(m, a, None))

    # ------------------------------------------------------------------
    # buildings
    # ------------------------------------------------------------------
    def _building_model(self, faction: str, role: str, state: str) -> Model:
        bm = models.building_model(faction, role)
        if state not in BUILDING_STATES:
            state = "complete"
        return getattr(bm, state)

    def building(self, faction: str, role: str, state: str = "complete", color=None) -> Sprite:
        """Building sprite; anchor relative to the footprint top-left corner."""
        if state not in BUILDING_STATES:
            state = "complete"
        key = self._tk(("b", faction, role, state), faction, color)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render(self._building_model(faction, role, state), 0.0,
                              self.team_color(faction, color)))
            self._building_sprites[key] = spr
        return spr

    #: team colour of an unoccupied (neutral) garrison building: light grey, no team
    NEUTRAL_COLOR = (206, 204, 196)

    def neutral_building(self, faction: str, role: str) -> Sprite:
        """The same model with a neutral grey banner: a free fortified ruin (section 22)."""
        key = ("n", faction, role)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render(self._building_model(faction, role, "complete"), 0.0,
                              self.NEUTRAL_COLOR))
            self._building_sprites[key] = spr
        return spr

    def building_shadow(self, faction: str, role: str, state: str = "complete") -> Sprite:
        """Soft ground shadow of a building (anchor relative to footprint top-left)."""
        if state not in BUILDING_STATES:
            state = "complete"
        key = ("s", faction, role, state)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render_shadow(self._building_model(faction, role, state), 0.0, alpha=100))
            self._building_sprites[key] = spr
        return spr

    def building_turret(self, faction: str, role: str, angle: float,
                        color=None) -> Optional[Sprite]:
        """Rotating gun of main_building / light_tower; anchor relative to the
        projected (ground) building centre."""
        bm = models.building_model(faction, role)
        if bm.turret is None:
            return None
        col = self.team_color(faction, color)
        key = self._tk(("bturret", faction, role), faction, color)
        surf, (ax, ay) = self._cached_rot(key, self.rot_index(angle),
                                          self.ROTATIONS, lambda a: render(bm.turret, a, col))
        w, h = bm.footprint
        mx, my = bm.turret_mount
        return surf, (ax + int(round(mx - w * TILE / 2)), ay + int(round(my - h * TILE / 2)))

    def building_spinner(self, faction: str, role: str, angle: float,
                         color=None) -> Optional[Sprite]:
        """Turning radar antenna of a com station (None for other buildings);
        anchor relative to the projected (ground) building centre."""
        bm = models.building_model(faction, role)
        if bm.spinner is None:
            return None
        col = self.team_color(faction, color)
        key = self._tk(("spinner", faction, role), faction, color)
        surf, (ax, ay) = self._cached_rot(key, self.rot_index(angle),
                                          self.ROTATIONS, lambda a: render(bm.spinner, a, col))
        w, h = bm.footprint
        mx, my = bm.spinner_mount
        return surf, (ax + int(round(mx - w * TILE / 2)), ay + int(round(my - h * TILE / 2)))

    def building_overlay(self, faction: str, role: str, stage: str,
                         color=None) -> Optional[Sprite]:
        """A moving part drawn over the building sprite (the missile
        launcher's erector + missile in ``stage``, see
        ``models.LAUNCHER_STAGES``); anchor relative to the footprint top-left.
        None if the building has no such stage."""
        bm = models.building_model(faction, role)
        m = bm.overlays.get(stage)
        if m is None:
            return None
        key = self._tk(("o", faction, role, stage), faction, color)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render(m, 0.0, self.team_color(faction, color)))
            self._building_sprites[key] = spr
        return spr

    def building_overlay_shadow(self, faction: str, role: str, stage: str) -> Optional[Sprite]:
        """Ground shadow of :meth:`building_overlay` (an upright missile casts
        a long one)."""
        bm = models.building_model(faction, role)
        m = bm.overlays.get(stage)
        if m is None:
            return None
        key = ("os", faction, role, stage)
        spr = self._building_sprites.get(key)
        if spr is None:
            spr = _fin(render_shadow(m, 0.0, alpha=100))
            self._building_sprites[key] = spr
        return spr

    def building_fire_points(self, faction: str, role: str) -> List[Tuple[float, float, float]]:
        """(x, y, z) spots in footprint coordinates where a burning oil rig
        shows its flames (empty for other buildings)."""
        return list(models.building_model(faction, role).fire_points)

    def building_tool_points(self, faction: str, role: str) -> List[Tuple[float, float, float]]:
        """(x, y, z) tips of the repair rigs in footprint coordinates."""
        return list(models.building_model(faction, role).tool_points)

    def building_emitters(self, faction: str, role: str) -> List[Tuple[float, float, float, str]]:
        """Ambient (x, y, z, kind) emitters in footprint coordinates; kind is
        "smoke", "steam" or "flame"."""
        return list(models.building_model(faction, role).emitters)

    def building_height(self, faction: str, role: str) -> float:
        return models.building_model(faction, role).height

    # -- concrete walls (one look per set of joins) ---------------------------
    def wall(self, faction: str, mask: int, state: str = "complete", color=None) -> Sprite:
        """Wall segment joined toward the neighbours of ``mask``
        (``models.wall_mask``); anchor relative to the tile's top-left."""
        if state not in BUILDING_STATES:
            state = "complete"
        key = self._tk(("w", faction, int(mask) & 0xFF, state), faction, color)
        spr = self._wall_sprites.get(key)
        if spr is None:
            spr = _fin(render(models.wall_model(faction, mask, state), 0.0,
                              self.team_color(faction, color)))
            self._wall_sprites[key] = spr
        return spr

    def wall_shadow(self, faction: str, mask: int, state: str = "complete") -> Sprite:
        if state not in BUILDING_STATES:
            state = "complete"
        key = ("ws", faction, int(mask) & 0xFF, state)
        spr = self._wall_sprites.get(key)
        if spr is None:
            spr = _fin(render_shadow(models.wall_model(faction, mask, state), 0.0, alpha=100))
            self._wall_sprites[key] = spr
        return spr

    # -- bridges (section 32) --------------------------------------------------
    @staticmethod
    def _bridge_key(n_water: int, width: int, state: str, variant: int,
                    horizontal: bool, high: bool = False) -> tuple:
        if state not in models.BRIDGE_STATES:
            state = "intact"
        # intact / rebuild looks do not depend on the variant (fewer renders);
        # only a standing deck has a high look (section 42)
        v = int(variant) & 1 if state in ("damaged", "destroyed") else 0
        return (max(1, int(n_water)), 2 if int(width) >= 2 else 1, state, v, bool(horizontal),
                models.bridge_high_look(high, state))

    def bridge(self, n_water: int, width: int = 1, state: str = "intact", variant: int = 0,
               horizontal: bool = True, high: bool = False) -> Sprite:
        """Bridge deck sprite (:func:`models.bridge_model`); anchor relative
        to the top-left corner of the box including one abutment tile per
        bank.  ``high``: the tall look of a bridge ships pass under."""
        key = ("br",) + self._bridge_key(n_water, width, state, variant, horizontal, high)
        spr = self._wall_sprites.get(key)
        if spr is None:
            spr = _fin(render(models.bridge_model(*key[1:]), 0.0))
            self._wall_sprites[key] = spr
        return spr

    def bridge_shadow(self, n_water: int, width: int = 1, state: str = "intact",
                      variant: int = 0, horizontal: bool = True, high: bool = False) -> Sprite:
        key = ("brs",) + self._bridge_key(n_water, width, state, variant, horizontal, high)
        spr = self._wall_sprites.get(key)
        if spr is None:
            # cast onto the water surface (z = models.bridge_water_z), not
            # onto the deck's own ground plane: a high deck's shadow falls
            # far off to the side
            wl = models.bridge_water_z(key[6], key[3])
            mdl = models.bridge_model(*key[1:]).move(0, 0, -wl)
            surf, (ax, ay) = render_shadow(mdl, 0.0, alpha=110)
            spr = _fin((surf, (ax, ay + int(round(-wl * HEIGHT_SCALE)))))
            self._wall_sprites[key] = spr
        return spr

    def warm_bridges(self, bridges, states: Iterable[str] = ("intact", "destroyed")) -> int:
        """Pre-render the sprites of the map's ``bridges`` (mapgen.Bridge)
        in ``states``; returns the number of distinct looks."""
        seen = set()
        for bd in bridges:
            hi = bool(getattr(bd, "high", False))
            for st in states:
                k = self._bridge_key(bd.span, bd.width, st, bd.id, bd.horizontal, hi)
                if k in seen:
                    continue
                seen.add(k)
                self.bridge(bd.span, bd.width, st, bd.id, bd.horizontal, hi)
                self.bridge_shadow(bd.span, bd.width, st, bd.id, bd.horizontal, hi)
        return len(seen)

    def wall_ghost(self, faction: str, mask: int) -> Sprite:
        """Translucent wall segment for the drag-placement preview."""
        return self.translucent(self.wall(faction, mask, "complete"), 150)

    # -- filtered copies (disabled buildings, hidden snipers) ------------------
    def _filtered_copy(self, surf: pygame.Surface, key: tuple, rgba) -> pygame.Surface:
        hit = self._filtered.get(key)
        if hit is None or hit[0] is not surf:
            out = surf.copy()
            out.fill(rgba, special_flags=pygame.BLEND_RGBA_MULT)
            if len(self._filtered) > 4096:
                self._filtered.clear()
            hit = (surf, out)
            self._filtered[key] = hit
        return hit[1]

    def dimmed(self, sprite: Sprite, factor: float = 0.5) -> Sprite:
        """Darkened copy of a (cached) sprite: switched-off buildings."""
        surf, anchor = sprite
        f = max(0, min(255, int(255 * factor)))
        return self._filtered_copy(surf, ("dim", id(surf), f), (f, f, f, 255)), anchor

    def translucent(self, sprite: Sprite, alpha: int = 110) -> Sprite:
        """Semi-transparent copy of a (cached) sprite: an own hidden sniper."""
        surf, anchor = sprite
        a = max(0, min(255, int(alpha)))
        return self._filtered_copy(surf, ("alpha", id(surf), a), (255, 255, 255, a)), anchor

    def ghost(self, faction: str, role: str) -> Sprite:
        """Translucent complete-building sprite for the placement preview."""
        key = (faction, role)
        g = self._ghosts.get(key)
        if g is None:
            surf, anchor = self.building(faction, role, "complete")
            s2 = surf.copy()
            s2.fill((255, 255, 255, 150), special_flags=pygame.BLEND_RGBA_MULT)
            g = (s2, anchor)
            self._ghosts[key] = g
        return g

    # ------------------------------------------------------------------
    # icons
    # ------------------------------------------------------------------
    def icon(self, faction: str, role: str, size: Tuple[int, int] = (96, 64)) -> pygame.Surface:
        """Sidebar button picture: lit model render on a dark gradient plate."""
        size = (int(size[0]), int(size[1]))
        key = (faction, role, size)
        ic = self._icons.get(key)
        if ic is None:
            ic = _fin((self._make_icon(faction, role, size), (0, 0)))[0]
            self._icons[key] = ic
        return ic

    def _icon_model(self, faction: str, role: str) -> Tuple[Model, float]:
        if (faction, role) in data.UNITS:
            um = models.unit_model(faction, role)
            m = Model([um.body])
            yaw = 2.45
            if um.turret is not None:
                mx, my = um.turret_mount
                # a dedicated pose reads better in the small picture (catapult)
                m.add(um.turret_variants.get("icon", um.turret).move(mx, my))
            return m, yaw
        bdef = data.BUILDINGS.get((faction, role))
        if getattr(bdef, "wall", False):
            # a short wall corner reads better than one straight segment
            e, s_, w_, n = (1 << models.WALL_DIRS.index(d)
                            for d in ((1, 0), (0, 1), (-1, 0), (0, -1)))
            m = Model([models.wall_model(faction, e | s_)])
            m.add(models.wall_model(faction, e | w_).move(TILE, 0))
            m.add(models.wall_model(faction, w_).move(2 * TILE, 0))
            m.add(models.wall_model(faction, n).move(0, TILE))
            return m, 0.0
        bm = models.building_model(faction, role)
        m = Model([bm.complete])
        if "ready" in bm.overlays:
            m.add(bm.overlays["ready"])        # the launcher with its missile up
        if bm.turret is not None:
            mx, my = bm.turret_mount
            m.add(bm.turret.rot_z(2.3).move(mx, my))
        if bm.spinner is not None:
            mx, my = bm.spinner_mount
            m.add(bm.spinner.rot_z(0.5).move(mx, my))
        return m, 0.0

    def _make_icon(self, faction: str, role: str, size: Tuple[int, int]) -> pygame.Surface:
        w, h = size
        plate = pygame.Surface(size, pygame.SRCALPHA)
        top, bot = (58, 55, 50), (20, 19, 18)
        tint = data.FACTIONS.get(faction).dark if faction in data.FACTIONS else (40, 40, 40)
        for y in range(h):
            t = y / max(1, h - 1)
            col = mix(top, bot, t)
            col = mix(col, tint, 0.12 * (1 - t))
            pygame.draw.line(plate, col + (255,), (0, y), (w - 1, y))
        # soft spotlight behind the model
        gw, gh = max(4, w // 4), max(4, h // 4)
        glow = pygame.Surface((gw, gh), pygame.SRCALPHA)
        for i in range(8, 0, -1):
            rw, rh = gw * i / 8.0, gh * 0.8 * i / 8.0
            pygame.draw.ellipse(glow, (255, 236, 200, int(10 * (9 - i))),
                                (gw / 2 - rw / 2, gh * 0.58 - rh / 2, rw, rh))
        plate.blit(pygame.transform.smoothscale(glow, size), (0, 0))
        model, yaw = self._icon_model(faction, role)
        surf1, a1 = render(model, yaw, self.team_color(faction), ss=1, outline=False)
        bw, bh = surf1.get_size()
        scale = min((w - 10) / max(1, bw - 4), (h - 10) / max(1, bh - 4), 6.0)
        surf, anchor = render(model, yaw, self.team_color(faction), scale=scale, ss=2)
        shadow, sa = render_shadow(model, yaw, scale=scale, alpha=110)
        sw, sh = surf.get_size()
        ox = (w - sw) // 2 - anchor[0]
        oy = (h - sh) // 2 - anchor[1]
        plate.blit(shadow, (ox + sa[0], oy + sa[1]))
        plate.blit(surf, (ox + anchor[0], oy + anchor[1]))
        # bevelled frame
        pygame.draw.line(plate, (96, 90, 80), (0, 0), (w - 1, 0))
        pygame.draw.line(plate, (96, 90, 80), (0, 0), (0, h - 1))
        pygame.draw.line(plate, (10, 10, 10), (0, h - 1), (w - 1, h - 1))
        pygame.draw.line(plate, (10, 10, 10), (w - 1, 0), (w - 1, h - 1))
        pygame.draw.line(plate, data.FACTIONS[faction].color, (1, h - 2), (w // 4, h - 2))
        return plate

    # ------------------------------------------------------------------
    # warmup
    # ------------------------------------------------------------------
    def warmup(self, factions: Optional[Iterable[str]] = None,
               progress_cb: Optional[Callable[[float], None]] = None) -> None:
        """Pre-render everything for ``factions`` (default: all).

        ``progress_cb(fraction)`` is called regularly with a value in 0..1.
        """
        facs = list(factions) if factions else list(data.FACTION_IDS)
        jobs: List[Callable[[], object]] = []
        n = self.ROTATIONS
        for f in facs:
            # only what the faction can field (+ legacy units of old saves);
            # the other faction's content renders on demand if ever needed
            legacy = data.LEGACY_UNIT_ROLES.get(f, ())
            for role in data.UNIT_ROLES:
                if not (data.unit_available(f, role) or role in legacy):
                    continue
                um = models.unit_model(f, role)
                frames = [0] + ([1, 2] if um.walk else [])
                for i in range(n):
                    a = i * _TWO_PI / n
                    for fr in frames:
                        jobs.append(lambda f=f, r=role, a=a, fr=fr: self.unit_body(f, r, a, fr))
                    for var in um.variants:
                        if var in um.lazy_variants:
                            continue        # short transitions render on demand
                        jobs.append(lambda f=f, r=role, a=a, v=var:
                                    self.unit_body(f, r, a, 0, v))
                    jobs.append(lambda f=f, r=role, a=a: self.unit_shadow(f, r, a))
                    if um.turret is not None:
                        jobs.append(lambda f=f, r=role, a=a: self.unit_turret(f, r, a))
                    for var in um.turret_variants:
                        if var not in um.lazy_variants:
                            jobs.append(lambda f=f, r=role, a=a, v=var:
                                        self.unit_turret(f, r, a, variant=v))
                if um.rotor is not None:
                    jobs.append(lambda f=f, r=role: self.rotors(f, r, 0.0, 0.0))
                jobs.append(lambda f=f, r=role: self.icon(f, r, self.ICON_SIZE))
            for role in data.BUILDING_ROLES:
                if not data.building_available(f, role):
                    continue
                for st in BUILDING_STATES:
                    jobs.append(lambda f=f, r=role, st=st: self.building(f, r, st))
                    jobs.append(lambda f=f, r=role, st=st: self.building_shadow(f, r, st))
                bm = models.building_model(f, role)
                for stage in bm.overlays:
                    jobs.append(lambda f=f, r=role, st=stage: self.building_overlay(f, r, st))
                    jobs.append(lambda f=f, r=role, st=stage:
                                self.building_overlay_shadow(f, r, st))
                if bm.turret is not None:
                    for i in range(n):
                        a = i * _TWO_PI / n
                        jobs.append(lambda f=f, r=role, a=a: self.building_turret(f, r, a))
                if bm.spinner is not None:
                    for i in range(n):
                        a = i * _TWO_PI / n
                        jobs.append(lambda f=f, r=role, a=a: self.building_spinner(f, r, a))
                jobs.append(lambda f=f, r=role: self.icon(f, r, self.ICON_SIZE))
            for mask in self.WARM_WALL_MASKS:
                for st in BUILDING_STATES:
                    jobs.append(lambda f=f, mk=mask, st=st: self.wall(f, mk, st))
                    jobs.append(lambda f=f, mk=mask, st=st: self.wall_shadow(f, mk, st))
        total = len(jobs)
        step = max(1, total // 100)
        for i, job in enumerate(jobs):
            job()
            if progress_cb is not None and (i % step == 0 or i == total - 1):
                progress_cb((i + 1) / total)

    def warm_colors(self, pairs: Iterable[Tuple[str, Tuple[int, int, int]]],
                    progress_cb: Optional[Callable[[float], None]] = None) -> None:
        """Pre-render the team-coloured sprites of extra player colours
        (section 26): for each ``(faction, colour)`` the unit bodies / walk
        frames / variants / turrets, the buildings with their overlays, guns
        and antennas, and the walls.  Shadows, rotors, wrecks and icons do not
        depend on the colour and are shared.  Already cached sprites cost
        nothing, so calling it again for the same colours is cheap."""
        jobs: List[Callable[[], object]] = []
        n = self.ROTATIONS
        for f, col in pairs:
            if f not in data.FACTIONS or col is None:
                continue
            col = tuple(col)
            if col == tuple(data.FACTIONS[f].color):
                continue                    # the faction's own: warmup() covers it
            legacy = data.LEGACY_UNIT_ROLES.get(f, ())
            for role in data.UNIT_ROLES:
                if not (data.unit_available(f, role) or role in legacy):
                    continue
                um = models.unit_model(f, role)
                frames = [0] + ([1, 2] if um.walk else [])
                for i in range(n):
                    a = i * _TWO_PI / n
                    for fr in frames:
                        jobs.append(lambda f=f, r=role, a=a, fr=fr, c=col:
                                    self.unit_body(f, r, a, fr, color=c))
                    for var in um.variants:
                        if var not in um.lazy_variants:
                            jobs.append(lambda f=f, r=role, a=a, v=var, c=col:
                                        self.unit_body(f, r, a, 0, v, color=c))
                    if um.turret is not None:
                        jobs.append(lambda f=f, r=role, a=a, c=col:
                                    self.unit_turret(f, r, a, color=c))
                    for var in um.turret_variants:
                        if var not in um.lazy_variants:
                            jobs.append(lambda f=f, r=role, a=a, v=var, c=col:
                                        self.unit_turret(f, r, a, variant=v, color=c))
            for role in data.BUILDING_ROLES:
                if not data.building_available(f, role):
                    continue
                for st in BUILDING_STATES:
                    jobs.append(lambda f=f, r=role, st=st, c=col: self.building(f, r, st, c))
                bm = models.building_model(f, role)
                for stage in bm.overlays:
                    jobs.append(lambda f=f, r=role, st=stage, c=col:
                                self.building_overlay(f, r, st, color=c))
                for i in range(n):
                    a = i * _TWO_PI / n
                    if bm.turret is not None:
                        jobs.append(lambda f=f, r=role, a=a, c=col:
                                    self.building_turret(f, r, a, color=c))
                    if bm.spinner is not None:
                        jobs.append(lambda f=f, r=role, a=a, c=col:
                                    self.building_spinner(f, r, a, color=c))
            for mask in self.WARM_WALL_MASKS:
                for st in BUILDING_STATES:
                    jobs.append(lambda f=f, mk=mask, st=st, c=col: self.wall(f, mk, st, c))
        total = len(jobs)
        step = max(1, total // 100)
        for i, job in enumerate(jobs):
            job()
            if progress_cb is not None and (i % step == 0 or i == total - 1):
                progress_cb((i + 1) / total)
        if progress_cb is not None and not total:
            progress_cb(1.0)
