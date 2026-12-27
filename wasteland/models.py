"""3D model definitions for every unit and building of both factions.

Every ``f"{faction}_{role}"`` of :mod:`wasteland.data` has a model built from
:mod:`wasteland.render3d` primitives.

* Unit models face ``+x`` with their origin at the ground centre. Turrets
  are separate models whose pivot is at (0, 0) (the height of the turret is
  part of the model); ``turret_mount`` is the pivot position in body space.
* Building models use footprint coordinates: origin at the top-left
  (north-west) corner of the footprint, ``x`` in ``[0, w*TILE]``, ``y`` in
  ``[0, h*TILE]``; the "front" (doors) faces south (+y), towards the viewer.

Coalition = clean military (olive drab, khaki, grey concrete, rounded domes,
angular armour, blue trim). Raiders = welded scrap (rust, mismatched plates,
spikes, exhaust stacks, red trim). Team colour is marked with ``team=True``
and substituted at render time (``data.FACTIONS[f].color``).

Public API::

    unit_model(faction, role)     -> UnitModel     (cached)
    building_model(faction, role) -> BuildingModel (cached)
    model_key(faction, role)      -> "faction_role"
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

from . import data
from .render3d import (Model, Part, beam, box, box_at, cone, cyl_between, cylinder,
                       dome, frustum, hull, mix, prism_x, prism_y, prism_z, tapered_box)
from .settings import HEIGHT_SCALE, TILE

__all__ = ["UnitModel", "BuildingModel", "CraneModel", "CraneSlide", "unit_model", "building_model", "model_key",
           "palette", "wall_model", "wall_mask", "WALL_DIRS", "WALL_EW", "CATAPULT_POSES",
           "LAUNCHER_STAGES", "launcher_stage", "bridge_model", "BRIDGE_STATES",
           "OLD_WORLD", "landmark_scenery", "landmark_emitters", "sea_mine_model",
           "SEA_RIG_LEGS", "AIRFIELD_LIGHTS"]


# ---------------------------------------------------------------------------
# containers
# ---------------------------------------------------------------------------

@dataclass
class UnitModel:
    """3D description of a unit.

    ``turret_mount`` is the turret pivot in body space (x forward).
    ``rotor`` is ``(x, y, z, radius, blades)`` of the main rotor hub
    (helicopters only). ``walk`` holds two stride poses for infantry.
    ``muzzle`` is the (forward distance, height) of the main gun muzzle.
    ``extra_rotors`` are further rotor hubs (tandem helicopters); a negative
    blade count marks a counter-rotating rotor. ``variants`` are alternative
    body models by name (e.g. ``"empty"``: a bomber without its bomb load).
    ``hook`` is the (x, y, z) point a carried vehicle hangs from.
    ``extras`` are optional add-on parts by name (``"trophy"``: the trophy
    launcher, ``"scanner"``: a helicopter's scanner box), rendered together
    with the body (see :meth:`SpriteBank.unit_body`, ``variant="base+extra"``).
    ``waterline`` (ships) is the hull outline at the water line.
    ``lazy_variants`` are not pre-rendered by the warmup (short transitions).
    ``turret_variants`` are alternative turret models by name (the catapult
    truck's throwing arm: ``"empty"``, ``"fired"``, ``"return"``); names in
    ``lazy_variants`` are rendered on demand here too.
    """
    body: Model
    turret: Optional[Model] = None
    turret_mount: Tuple[float, float] = (0.0, 0.0)
    rotor: Optional[Tuple[float, float, float, float, int]] = None
    walk: Optional[List[Model]] = None
    muzzle: Tuple[float, float] = (8.0, 6.0)
    extra_rotors: List[Tuple[float, float, float, float, int]] = field(default_factory=list)
    variants: Dict[str, Model] = field(default_factory=dict)
    hook: Tuple[float, float, float] = (0.0, 0.0, 2.0)
    extras: Dict[str, Model] = field(default_factory=dict)
    lazy_variants: Tuple[str, ...] = ()
    turret_variants: Dict[str, Model] = field(default_factory=dict)
    #: ships (section 57): the hull outline at the water line, (x, y) in body
    #: space, convex - the view hugs it with foam and casts the bow wave from it
    waterline: Optional[List[Tuple[float, float]]] = None
    #: propeller aircraft (section 75): ``(x, y, z, radius)`` of every propeller, facing
    #: forward; the view draws them spinning (:meth:`SpriteBank.prop`)
    props: List[Tuple[float, float, float, float]] = field(default_factory=list)
    #: a support ship's slewing deck crane (section 95): drawn by the view on the
    #: pedestal of the ``"crane"`` variant (Constructor mode)
    crane: Optional["CraneModel"] = None

    @property
    def rotors(self) -> List[Tuple[float, float, float, float, int]]:
        """Every rotor hub (main rotor first)."""
        return ([self.rotor] if self.rotor is not None else []) + list(self.extra_rotors)


@dataclass
class BuildingModel:
    """3D description of a building in its three looks.

    ``turret_mount`` is the turret pivot (x, y) in footprint coordinates;
    ``emitters`` are (x, y, z, kind) ambient emitter points in footprint
    coordinates; kind is "smoke" (dark), "steam" (light) or "flame".
    ``spinner`` is a continuously turning part (radar antenna) pivoting at
    ``spinner_mount``; ``tool_points`` are the (x, y, z) tips of repair rigs
    (welding sparks / beams while a unit is repaired on the pad).
    ``overlays`` are named stages of a moving part in footprint coordinates,
    drawn over the building sprite (the launcher's erector + missile, see
    ``LAUNCHER_STAGES``); ``fire_points`` are (x, y, z) spots where a burning
    oil rig shows its flames.
    """
    complete: Model
    construct: Model
    damaged: Model
    footprint: Tuple[int, int]
    height: float
    turret: Optional[Model] = None
    turret_mount: Optional[Tuple[float, float]] = None
    emitters: List[Tuple[float, float, float, str]] = field(default_factory=list)
    muzzle: Tuple[float, float] = (12.0, 30.0)
    spinner: Optional[Model] = None
    spinner_mount: Optional[Tuple[float, float]] = None
    tool_points: List[Tuple[float, float, float]] = field(default_factory=list)
    overlays: Dict[str, Model] = field(default_factory=dict)
    fire_points: List[Tuple[float, float, float]] = field(default_factory=list)
    #: the Main Dock's slewing repair crane (section 95), drawn by the view on its mast
    crane: Optional["CraneModel"] = None


@dataclass
class CraneSlide:
    """A part that travels along a crane's boom (section 95): ``model`` at its inner
    stop, moved out by ``share`` of the extension.  ``over``: it rides on the boom
    (a trolley saddle, drawn over the top) instead of sliding out of it (a
    telescopic section, drawn under it).  ``shade`` is a plain stand-in whose
    shadow is cast (None: the model's own)."""
    model: Model
    share: float
    over: bool = False
    shade: Optional[Model] = None


@dataclass
class CraneModel:
    """A slewing repair crane on a building or a ship's deck (section 95, view only).

    ``top`` is the rotating superstructure (house, cab, counterweight, boom), its
    slewing axis at (0, 0) and the boom along ``+x`` - rendered per rotation like a
    turret (``rotations`` headings) and drawn on ``mount`` ((x, y) in footprint /
    body coordinates; the pedestal below it belongs to the building / body model).
    ``slides`` are the parts that travel along the boom (:class:`CraneSlide`: a
    jib's trolley, the sections of a telescopic boom), the innermost section first.
    The hook hangs on its cable from the outermost slide: at the radius ``reach0``
    and the height ``tip_z0`` all the way in, ``reach1`` / ``tip_z1`` all the way
    out.  ``hook`` is the hook block, its origin where the cable ends.  ``park`` is
    the parked boom angle (a building: on the map; a ship: from its bow), ``lamp``
    the (x, y, z) of the beacon on the top, ``slew`` the top slewing speed in
    rad / s and ``gate`` the heading error (rad) under which the boom runs out
    (a telescopic boom swings round short and reaches out when it points there).
    ``outline`` is the alpha of the soft dark outline of its sprites (ships have
    one, buildings do not) and ``shade`` a plain stand-in of the top for its shadow.
    """
    top: Model
    mount: Tuple[float, float]
    slides: List[CraneSlide]
    hook: Model
    reach0: float
    reach1: float
    tip_z0: float
    tip_z1: float
    park: float = 0.0
    lamp: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    slew: float = 1.2
    gate: float = 9.0
    rotations: int = 96
    outline: int = 0
    shade: Optional[Model] = None
    #: how far the hook block reaches below the end of its cable
    hook_len: float = field(init=False, default=0.0)
    #: indices of the slides drawn under / over the top
    under: Tuple[int, ...] = field(init=False, default=())
    over: Tuple[int, ...] = field(init=False, default=())

    def __post_init__(self):
        self.hook_len = max(0.0, -self.hook.bounds()[2])
        self.under = tuple(i for i, sl in enumerate(self.slides) if not sl.over)
        self.over = tuple(i for i, sl in enumerate(self.slides) if sl.over)


def model_key(faction: str, role: str) -> str:
    return f"{faction}_{role}"


# ---------------------------------------------------------------------------
# palettes
# ---------------------------------------------------------------------------

_PALETTES = {
    "coalition": dict(
        main=(100, 108, 66), main2=(124, 130, 86), dark=(66, 72, 46), khaki=(166, 152, 108),
        sand=(186, 170, 122), metal=(86, 90, 92), metal2=(118, 122, 124), gun=(50, 52, 54),
        tire=(36, 36, 38), glass=(80, 130, 160), concrete=(158, 156, 146),
        concrete2=(128, 126, 118), concrete3=(100, 98, 92), roof=(114, 120, 90),
        white=(228, 228, 220), red=(205, 40, 34), skin=(204, 156, 116), pants=(88, 96, 60),
        helmet=(92, 102, 60), hazard=(222, 178, 40), black=(34, 34, 34),
        light=(255, 244, 196), wood=(150, 120, 80), bag=(170, 156, 112), rust=(132, 84, 56),
        accent=(160, 166, 120), cloth=(104, 110, 76), rust2=(110, 74, 50),
        rust3=(150, 100, 64), plate=(120, 124, 112), bone=(226, 220, 200),
        blue=(84, 100, 112), olive=(102, 108, 70),
    ),
    "raiders": dict(
        main=(146, 78, 42), main2=(120, 88, 60), dark=(80, 50, 34), khaki=(156, 132, 94),
        sand=(172, 142, 98), metal=(108, 102, 94), metal2=(136, 128, 112), gun=(54, 50, 48),
        tire=(34, 32, 30), glass=(110, 140, 112), concrete=(134, 124, 108),
        concrete2=(108, 100, 88), concrete3=(86, 78, 70), roof=(126, 102, 72),
        white=(218, 210, 188), red=(180, 44, 32), skin=(190, 136, 100), pants=(92, 76, 56),
        helmet=(120, 100, 70), hazard=(206, 164, 50), black=(32, 30, 28),
        light=(255, 222, 150), wood=(128, 96, 62), bag=(150, 128, 92), rust=(156, 74, 36),
        accent=(166, 104, 56), rust2=(118, 60, 32), rust3=(176, 108, 56),
        plate=(130, 122, 104), bone=(224, 214, 186), blue=(84, 100, 112),
        olive=(102, 104, 70), cloth=(116, 96, 66),
    ),
}


def palette(faction: str) -> SimpleNamespace:
    """Material colours of a faction (attribute access)."""
    return SimpleNamespace(**_PALETTES[faction])


# ---------------------------------------------------------------------------
# reusable sub-assemblies
# ---------------------------------------------------------------------------

def _wheel(x, y, r, w, P, n=12, hub=True) -> List[Part]:
    """Wheel with axis along y centred at (x, y), touching the ground: a tyre with a
    bevelled shoulder, a painted rim and a hub cap (section 105)."""
    s = 1 if y > 0 else -1
    parts = [cyl_between((x, y - s * w / 2, r), (x, y + s * w * 0.3, r), r, n, P.tire)]
    if hub:
        parts.append(cyl_between((x, y + s * w * 0.3, r), (x, y + s * w / 2, r), r, n,
                                 mix(P.tire, P.metal2, 0.22), r1=r * 0.78, outline=False))
        yo = y + s * w / 2
        parts.append(cyl_between((x, yo, r), (x, yo + s * 0.3, r), r * 0.58, 8, P.metal2,
                                 outline=False))
        parts.append(cyl_between((x, yo + s * 0.3, r), (x, yo + s * 0.7, r), r * 0.24, 5, P.gun,
                                 outline=False))
    return parts


def _track(x0, x1, yc, w, h, P, wheels=4) -> List[Part]:
    """Side track (section 105): a rounded band with bright cleats where it climbs at both
    ends, road wheels with hubs and a raised sprocket / idler."""
    k = h / 2.0
    prof = [(x0, h * 0.62), (x0 + k * 0.35, h * 0.25), (x0 + k * 1.1, 0.0), (x1 - k * 1.1, 0.0),
            (x1 - k * 0.35, h * 0.25), (x1, h * 0.62), (x1 - k * 0.3, h * 0.92), (x1 - k * 0.8, h),
            (x0 + k * 0.8, h), (x0 + k * 0.3, h * 0.92)]
    parts = [prism_y(prof, yc - w / 2, yc + w / 2, P.tire)]
    s = 1 if yc > 0 else -1
    yo = yc + s * w / 2
    cleat = mix(P.tire, P.metal2, 0.55)
    for a, b in ((prof[1], prof[2]), (prof[0], prof[1]), (prof[9], prof[0]),
                 (prof[3], prof[4]), (prof[4], prof[5]), (prof[5], prof[6])):
        cx, cz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        out = 0.3 if cx > (x0 + x1) / 2 else -0.3
        parts.append(beam((cx + out, yc - w / 2, cz), (cx + out, yc + w / 2, cz), 0.55, 0.55,
                          cleat, outline=False))
    for i in range(wheels):
        x = x0 + h * 0.75 + (x1 - x0 - h * 1.5) * i / max(1, wheels - 1)
        parts.append(cyl_between((x, yo, h * 0.4), (x, yo + s * 0.4, h * 0.4), h * 0.33, 8,
                                 P.metal2, outline=False))
        parts.append(cyl_between((x, yo + s * 0.4, h * 0.4), (x, yo + s * 0.6, h * 0.4),
                                 h * 0.12, 5, P.gun, outline=False))
    return parts


#: brighter, dusty paint for the ground vehicles (section 105): the buildings' palette leaves
#: a hull this small nearly black
_VEHICLE_PAINT = {
    "coalition": dict(main=(134, 142, 88), main2=(162, 164, 112), dark=(94, 100, 64),
                      metal=(108, 112, 114), metal2=(152, 156, 156), gun=(70, 72, 74),
                      tire=(56, 54, 50), plate=(150, 154, 138), olive=(120, 126, 78),
                      dust=(176, 158, 112), stow=(178, 160, 114)),
    "raiders": dict(main=(178, 100, 58), main2=(150, 114, 78), dark=(108, 70, 48),
                    rust=(182, 98, 54), rust2=(142, 82, 50), rust3=(204, 134, 74),
                    metal=(126, 118, 108), metal2=(166, 156, 138), gun=(72, 66, 62),
                    tire=(54, 50, 46), plate=(158, 148, 124), olive=(122, 124, 84),
                    blue=(98, 118, 132), dust=(182, 152, 106), stow=(170, 142, 98)),
}


#: rebuilt in section 105: many parts, so the warmup renders only every 4th heading
DETAILED_VEHICLES = frozenset((
    "bulldozer", "harvester", "buggy", "patrol_jeep", "cannon_truck", "aa_jeep", "ifv", "heavy",
    "rocket_truck", "catapult_truck", "flame_tank", "light_tank", "minelayer", "scavenger",
    "light_heli", "heavy_heli", "gunship", "bomber"))            # section 106


def _paint(P, f: str) -> SimpleNamespace:
    """The palette with the ground vehicles' own colours."""
    q = SimpleNamespace(**vars(P))
    vars(q).update(_VEHICLE_PAINT[f])
    return q


def _plan(sections, color, **kw) -> Part:
    """An armoured body: eight-cornered plans stacked upwards.  A section is ``(z, back,
    front, half width, (dx, dy) front corner cut, (dx, dy) rear corner cut)``."""
    v = []
    for z, xb, xf, hw, (fx, fy), (bx, by) in sections:
        v += [(xf, -hw + fy, z), (xf, hw - fy, z), (xf - fx, hw, z), (xb + bx, hw, z),
              (xb, hw - by, z), (xb, -hw + by, z), (xb + bx, -hw, z), (xf - fx, -hw, z)]
    n = 8
    f = [tuple(range(n)), tuple(range(len(v) - n, len(v)))]
    f += [(k * n + i, k * n + (i + 1) % n, k * n + n + (i + 1) % n, k * n + n + i)
          for k in range(len(sections) - 1) for i in range(n)]
    return Part(v, f, color, **kw)


def _cham(x0, y0, z0, x1, y1, z1, color, c=0.7, **kw) -> Part:
    """A box with cut corners and a bevelled top edge."""
    hw, yc = (y1 - y0) / 2.0, (y0 + y1) / 2.0
    c = min(c, (x1 - x0) * 0.3, hw * 0.6, (z1 - z0) * 0.6)
    k = (c, c)
    return _plan([(z0, x0, x1, hw, k, k), (z1 - c, x0, x1, hw, k, k),
                  (z1, x0 + c, x1 - c, hw - c, k, k)], color, **kw).move(0.0, yc, 0.0)


def _grille(x0, y0, x1, y1, z, P, n=3) -> List[Part]:
    """Engine deck louvres: a dark well with bright slats across it."""
    parts = [box_at(x0, y0, z, x1, y1, z + 0.25, P.gun, outline=False)]
    for i in range(n):
        x = x0 + (x1 - x0) * (i + 0.5) / n
        parts.append(box_at(x - 0.3, y0 + 0.3, z + 0.25, x + 0.3, y1 - 0.3, z + 0.55, P.metal2,
                            outline=False))
    return parts


def _hatch(x, y, z, r, color, P) -> List[Part]:
    """A round hatch: ring, lid and periscope."""
    return [cylinder(r, 0.5, 10, P.dark, x=x, y=y, z=z, outline=False),
            cylinder(r * 0.78, 0.4, 10, color, x=x, y=y, z=z + 0.5, outline=False),
            box_at(x + r * 0.75, y - 0.5, z + 0.5, x + r * 0.75 + 0.6, y + 0.5, z + 1.1, P.glass,
                   shine=0.8, outline=False)]


def _lamps(x, ys, z, P, r=0.75) -> List[Part]:
    """Headlights facing forward."""
    parts = []
    for y in ys:
        parts.append(cyl_between((x - 0.5, y, z), (x, y, z), r, 7, P.gun, outline=False))
        parts.append(cyl_between((x, y, z), (x + 0.25, y, z), r * 0.75, 7, P.light, emissive=True,
                                 outline=False))
    return parts


def _mirrors(x, hw, z, P) -> List[Part]:
    return [box_at(x - 0.3, min(s * hw, s * (hw + 1.0)), z, x + 0.3, max(s * hw, s * (hw + 1.0)),
                   z + 1.7, P.gun, outline=False) for s in (-1, 1)]


def _stack(x, y, z, h, P, r=0.7) -> List[Part]:
    """An exhaust pipe with a heat shield and a sooty mouth."""
    return [cylinder(r, h, 7, P.gun, x=x, y=y, z=z, outline=False),
            cylinder(r * 1.35, h * 0.45, 7, P.metal2, x=x, y=y, z=z + h * 0.2, outline=False),
            cylinder(r * 1.15, 0.6, 7, P.black, x=x, y=y, z=z + h, outline=False)]


def _roll(x, y0, y1, z, r, color) -> Part:
    """A rolled tarpaulin / camouflage net lying across."""
    return cyl_between((x, y0, z), (x, y1, z), r, 7, color, outline=False)


def _cab(m: Model, P, body, x0: float, x1: float, hw: float, z0: float, zh: float, z1: float,
         snub: float = 1.6) -> None:
    """A truck cab: nose with rounded corners, a raked windscreen in a frame, side windows and
    a team-coloured roof.  ``zh``: height of the bonnet line."""
    k0, k1 = (1.0, 1.0), (0.6, 0.6)
    m.add(_plan([(z0, x0, x1, hw, k0, (0.2, 0.2)), (zh - 0.8, x0, x1, hw, k0, (0.2, 0.2)),
                 (zh, x0, x1 - snub * 0.6, hw - 0.2, k0, (0.2, 0.2))], body))
    xw = x1 - snub
    m.add(_plan([(zh, x0, xw, hw - 0.35, k1, (0.2, 0.2)),
                 (z1 - 0.5, x0, xw - 1.7, hw - 0.7, k1, (0.2, 0.2))], P.glass, shine=0.8))
    for s in (-1, 1):                               # pillars
        m.add(beam((xw - 0.15, s * (hw - 0.75), zh), (xw - 1.75, s * (hw - 1.0), z1 - 0.5),
                   0.6, 0.6, body, outline=False))
        m.add(beam((x0 + (xw - x0) * 0.42, s * (hw - 0.3), zh),
                   (x0 + (xw - x0) * 0.36, s * (hw - 0.62), z1 - 0.5), 0.9, 0.4, body,
                   outline=False))
    m.add(box_at(x0 - 0.05, -hw + 0.3, zh, x0 + 1.2, hw - 0.3, z1 - 0.5, body))
    m.add(_plan([(z1 - 0.5, x0 - 0.1, xw - 1.4, hw - 0.4, k1, (0.3, 0.3)),
                 (z1 + 0.3, x0 + 0.3, xw - 1.8, hw - 0.9, k1, (0.3, 0.3))], (0, 0, 0), team=True))


def _spike(p0, p1, r, color) -> Part:
    return cyl_between(p0, p1, r, 5, color, r1=0.0)


def _glass_panel(p0, p1, width, P, thick=0.35) -> Part:
    """Thin glass slab along the segment p0 -> p1 (width across y)."""
    return beam(p0, p1, width, thick, P.glass, shine=0.9)


def _banded_cylinder(x, y, z, r, bands, n=12) -> List[Part]:
    """Vertical cylinder stacked from ``bands`` = [(height, color, team), ...]."""
    parts = []
    for h, col, team in bands:
        parts.append(cylinder(r, h, n, col, x=x, y=y, z=z, team=team))
        z += h
    return parts


def _sandbags(x0, y0, x1, y1, P, layers=2, size=4.0) -> List[Part]:
    """A low wall of sandbags between two ground points."""
    parts = []
    length = math.hypot(x1 - x0, y1 - y0)
    n = max(1, int(length / size))
    ang = math.atan2(y1 - y0, x1 - x0)
    for layer in range(layers):
        off = 0.5 if layer % 2 else 0.0
        for i in range(n - (1 if layer % 2 else 0)):
            t = (i + 0.5 + off) / n
            cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            bag = tapered_box(size * 0.95, 2.6, size * 0.8, 2.0, 1.6, P.bag,
                              z=layer * 1.6).rot_z(ang).move(cx, cy)
            parts.append(bag)
    return parts


def _flag(x, y, z_base, height, P, size=(8, 5), fragile=True) -> List[Part]:
    """Flag pole with a team-coloured flag pointing east."""
    w, h = size
    return [cylinder(0.5, height, 5, P.metal2, x=x, y=y, z=z_base, fragile=fragile),
            box_at(x + 0.5, y - 0.3, z_base + height - h - 0.5, x + 0.5 + w, y + 0.3,
                   z_base + height - 0.5, (0, 0, 0), team=True, fragile=fragile)]


def _dish(r, rim_col, face_col, feed_col) -> Model:
    """Parabolic dish facing +z (shallow bowl + lighter face + feed horn), base at 0."""
    m = Model()
    m.add(frustum(r * 0.2, r, r * 0.35, 12, rim_col))
    m.add(cylinder(r * 0.86, 0.2, 12, face_col, z=r * 0.35))
    for a in (0.0, 2.1, 4.2):
        m.add(cyl_between((r * 0.8 * math.cos(a), r * 0.8 * math.sin(a), r * 0.4),
                          (0.0, 0.0, r * 0.85), 0.18, 4, feed_col))
    m.add(cylinder(0.6, 0.8, 6, feed_col, z=r * 0.85))
    return m


def _barrel(x, y, z, P, color=None, r=1.8, h=4.5) -> List[Part]:
    col = color or P.rust
    return [cylinder(r, h, 8, col, x=x, y=y, z=z),
            cylinder(r * 0.85, 0.3, 8, mix(col, (20, 20, 20), 0.4), x=x, y=y, z=z + h)]


def _crate(x, y, z, s, P, color=None) -> Part:
    return box(s, s, s * 0.8, color or P.wood, x=x, y=y, z=z)


def _skull(x, y, z, s, P) -> List[Part]:
    """A bone-white skull emblem facing south (+y), base centre at (x, y, z)."""
    b = P.bone
    d = (40, 30, 26)
    return [
        box_at(x - s * 0.5, y - s * 0.3, z + s * 0.35, x + s * 0.5, y + s * 0.3, z + s * 1.1, b),
        box_at(x - s * 0.32, y - s * 0.25, z, x + s * 0.32, y + s * 0.25, z + s * 0.35, b),
        box_at(x - s * 0.36, y + s * 0.3, z + s * 0.55, x - s * 0.08, y + s * 0.38,
               z + s * 0.85, d),
        box_at(x + s * 0.08, y + s * 0.3, z + s * 0.55, x + s * 0.36, y + s * 0.38,
               z + s * 0.85, d),
        box_at(x - s * 0.06, y + s * 0.25, z + s * 0.08, x + s * 0.06, y + s * 0.33,
               z + s * 0.3, d),
    ]


# ---------------------------------------------------------------------------
# infantry
# ---------------------------------------------------------------------------

#: cloth and gear of the foot soldiers (sections 103, 104): lighter than the vehicles' paint
#: and set apart from each other, so that a figure 18 px tall still shows legs, vest and head
_TROOPS = {
    "coalition": dict(coat=(160, 166, 106), coat2=(134, 140, 88), vest=(92, 92, 64),
                      pants=(206, 190, 144), boots=(108, 84, 60), helmet=(124, 134, 84),
                      pouch=(160, 144, 102), gun=(58, 60, 64), wood=(142, 98, 58),
                      skin=(236, 186, 146), hair=(84, 58, 40)),
    "raiders": dict(coat=(150, 100, 62), coat2=(122, 80, 52), vest=(104, 68, 46),
                    pants=(200, 174, 132), boots=(104, 74, 54), helmet=(136, 112, 78),
                    pouch=(170, 136, 88), gun=(70, 66, 64), wood=(156, 104, 60),
                    skin=(224, 168, 126), hair=(58, 42, 34)),
}
_STEEL = (186, 190, 192)


def _loft(rings, color, n: int = 7, y: float = 0.0, **kw) -> Part:
    """A rounded body: ellipses ``(x, z, rx, ry)`` stacked upwards."""
    v = [(x + rx * math.cos(math.tau * (i + 0.5) / n), y + ry * math.sin(math.tau * (i + 0.5) / n), z)
         for x, z, rx, ry in rings for i in range(n)]
    f = [tuple(range(n)), tuple(range(len(v) - n, len(v)))]
    f += [(k * n + i, k * n + (i + 1) % n, k * n + n + (i + 1) % n, k * n + n + i)
          for k in range(len(rings) - 1) for i in range(n)]
    return Part(v, f, color, **kw)


def _limb(p0, p1, r0: float, r1: float, color, **kw) -> Part:
    """A tapering arm or leg segment with round ends."""
    ax = [p1[i] - p0[i] for i in range(3)]
    ln = math.sqrt(sum(c * c for c in ax)) or 1.0
    u = [c / ln for c in ax]
    ref = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
    e = [u[1] * ref[2] - u[2] * ref[1], u[2] * ref[0] - u[0] * ref[2], u[0] * ref[1] - u[1] * ref[0]]
    el = math.sqrt(sum(c * c for c in e))
    e = [c / el for c in e]
    g = [u[1] * e[2] - u[2] * e[1], u[2] * e[0] - u[0] * e[2], u[0] * e[1] - u[1] * e[0]]
    n = 5
    v = []
    for t, r in ((-0.4 * r0, 0.75 * r0), (ln * 0.12, r0), (ln + 0.4 * r1, 0.8 * r1)):
        for i in range(n):
            co, si = r * math.cos(math.tau * i / n), r * math.sin(math.tau * i / n)
            v.append(tuple(p0[k] + u[k] * t + e[k] * co + g[k] * si for k in range(3)))
    f = [tuple(range(n)), tuple(range(2 * n, 3 * n))]
    f += [(k * n + i, k * n + (i + 1) % n, k * n + n + (i + 1) % n, k * n + n + i)
          for k in range(2) for i in range(n)]
    return Part(v, f, color, **kw)


def _boot(m: Model, x: float, y: float, z: float, C) -> None:
    m.add(hull([(x + dx, y + dy, z + dz) for dx, w, dz in ((-0.8, 0.6, 0.0), (1.7, 0.45, 0.0),
                                                           (-0.7, 0.6, 1.5), (0.6, 0.55, 1.5),
                                                           (1.6, 0.4, 0.6))
                for dy in (-w, w)], C.boots))


def _leg(m: Model, s: int, swing: float, hip: float, C) -> None:
    """Thigh, shin and boot; ``swing`` > 0 strides ahead, < 0 trails with the heel raised."""
    fx = math.sin(swing) * hip * 0.95 + (0.0 if swing else 0.5 if s < 0 else -0.6)
    lift = 1.5 if swing < 0 else 0.0
    knee = (fx * 0.5 + (1.0 if swing > 0 else 1.3 if swing < 0 else 0.35),
            s * (1.0 if swing else 1.2), hip * 0.53)
    m.add(_limb((0.0, s * 0.85, hip), knee, 1.15, 0.85, C.pants))
    m.add(_limb(knee, (fx, s * (1.0 if swing else 1.45), 1.3 + lift), 0.85, 0.62, C.pants))
    _boot(m, fx, s * (1.0 if swing else 1.45), lift, C)


def _kneeling_legs(m: Model, hip: float, C) -> None:
    """Left foot planted ahead, right knee and shin on the ground."""
    m.add(_limb((0.0, -0.9, hip), (3.2, -1.2, 4.1), 1.15, 0.9, C.pants))
    m.add(_limb((3.2, -1.2, 4.1), (2.9, -1.2, 1.2), 0.85, 0.65, C.pants))
    _boot(m, 2.8, -1.2, 0.0, C)
    m.add(_limb((0.0, 0.9, hip), (0.8, 1.3, 1.0), 1.15, 0.9, C.pants))
    m.add(_limb((0.8, 1.3, 0.95), (-2.6, 1.3, 0.8), 0.8, 0.65, C.pants))
    m.add(_limb((-3.0, 1.3, 1.5), (-3.2, 1.3, 0.55), 0.55, 0.5, C.boots))


def _arm(m: Model, shoulder, hand, C, sleeve, bend) -> None:
    """Shoulder to hand over an elbow that hangs off the straight line by ``bend``; the upper
    arm wears the owner's colour."""
    el = tuple((shoulder[i] + hand[i]) / 2.0 + bend[i] for i in range(3))
    m.add(_limb(shoulder, el, 0.92, 0.72, (0, 0, 0), team=True))
    m.add(_limb(el, hand, 0.7, 0.52, sleeve))
    m.add(_loft([(hand[0], hand[2] - 0.45, 0.55, 0.5), (hand[0], hand[2] + 0.4, 0.55, 0.5)],
                C.skin, 5, hand[1]))


def _humanoid(f, P, kind: str, stride: float = 0.0, kneel: bool = False,
              aim: bool = False) -> Model:
    """Infantry figure facing +x (sections 103, 104), about seven heads tall and made of
    rounded parts.  ``stride`` swings the legs (radians); ``kneel`` puts it on one knee (the
    sniper's stance); ``aim``: weapon at the shoulder, leaning into it; otherwise the weapon
    is carried slantwise across the body."""
    coal = f == "coalition"
    C = SimpleNamespace(**_TROOPS[f])
    if kind == "flame":                     # heavy fire-proof coat
        C.coat, C.coat2, C.vest = (182, 154, 106), (150, 122, 82), (112, 88, 62)
    elif kind == "medic":
        C.vest = (232, 230, 220)
    elif kind == "engineer":
        C.vest = (232, 146, 48) if coal else (124, 92, 66)
    m = Model()
    hip = 4.4 if kneel else 7.2
    if kneel:
        _kneeling_legs(m, hip, C)
    else:
        for s in (-1, 1):
            _leg(m, s, (0.34 if s < 0 else -0.2) if aim else -s * stride, hip, C)
    top = hip + 5.0                         # base of the neck
    lean = 0.9 if aim else 0.7 if stride else 0.15
    # trunk: seat, jacket with a waist and a rounded chest, vest over it
    m.add(_loft([(0.0, hip - 0.9, 0.9, 1.4), (0.0, hip + 0.2, 1.25, 1.75),
                 (lean * 0.15, hip + 1.3, 1.1, 1.5)], C.coat2))
    m.add(_loft([(lean * 0.2, hip + 1.2, 1.05, 1.45), (lean * 0.6, hip + 3.1, 1.4, 1.95),
                 (lean * 0.9, hip + 4.3, 1.2, 1.9), (lean, top, 0.65, 0.9)], C.coat, 10))
    m.add(_loft([(lean * 0.2 + 0.2, hip + 1.4, 1.1, 1.35), (lean * 0.6 + 0.25, hip + 3.0, 1.45, 1.6),
                 (lean * 0.9 + 0.2, hip + 4.1, 1.2, 1.3)], C.vest))
    m.add(_loft([(lean * 0.15, hip + 0.8, 1.25, 1.62), (lean * 0.15, hip + 1.35, 1.2, 1.58)],
                C.boots))                                                       # belt
    if kind == "medic":
        m.add(box_at(1.5 + lean * 0.6, -0.3, hip + 2.1, 1.95 + lean * 0.6, 0.3, hip + 3.9, P.red))
        m.add(box_at(1.5 + lean * 0.6, -0.9, hip + 2.7, 1.95 + lean * 0.6, 0.9, hip + 3.3, P.red))
    elif kind == "engineer" and coal:
        m.add(_loft([(lean * 0.45 + 0.2, hip + 2.2, 1.5, 1.72), (lean * 0.5 + 0.2, hip + 2.7, 1.52, 1.75)],
                    (246, 242, 190)))                                           # reflective band
    elif kind in ("soldier", "rocket", "mortar") and not coal:                  # bandolier
        m.add(beam((1.5 + lean, -1.3, hip + 4.1), (1.45, 1.2, hip + 1.4), 0.4, 0.7, (214, 170, 70)))
    elif kind in ("soldier", "rocket", "mortar"):
        for y in (-0.75, 0.75):                                                 # pouches
            m.add(_loft([(1.4, hip + 1.4, 0.45, 0.55), (1.5, hip + 2.5, 0.45, 0.5)], C.pouch, 6, y))
    # neck and head, a little ahead of the shoulders
    hx = lean + 0.35
    m.add(_loft([(lean, top - 0.3, 0.62, 0.62), (hx - 0.05, top + 0.9, 0.55, 0.55)], C.skin, 6))
    m.add(_loft([(hx + 0.25, top + 0.5, 0.45, 0.4), (hx + 0.15, top + 1.0, 0.95, 0.75),
                 (hx, top + 1.9, 1.2, 1.02),
                 (hx - 0.1, top + 2.75, 0.9, 0.8)], C.skin, 8))
    m.add(box_at(hx + 1.0, -0.17, top + 1.4, hx + 1.4, 0.17, top + 1.9, C.skin))        # nose
    _headgear(m, P, C, kind, coal, hx, top)
    _back_load(m, P, C, kind, coal, hip, top)
    # weapon and arms
    sleeve = C.skin if not coal and kind in ("soldier", "rocket", "mortar", "mortar_crew") else C.coat
    if not coal and kind not in ("medic", "engineer", "flame", "sniper"):
        m.add(_loft([(lean, top - 1.2, 1.1, 0.95), (lean, top - 0.5, 0.95, 0.8),
                     (lean, top, 0.4, 0.35)], P.plate, 6, -2.25))               # scrap shoulder plate
    right, left = _weapon(m, P, C, kind, coal, hip, top, lean, stride, aim, kneel)
    sz = top - 0.75
    _arm(m, (lean * 0.95, 1.95, sz), right, C, sleeve, (-0.7, 0.75, -0.75))
    _arm(m, (lean * 0.95, -1.95, sz), left, C, sleeve, (0.0, -0.6, -0.8))
    # (edge lines would turn parts this small black: the sprite gets one outline instead)
    for q in m.parts:
        q.outline = False
    return m


def _headgear(m: Model, P, C, kind: str, coal: bool, hx: float, top: float) -> None:
    """Helmet, hard hat, hood, bandana ...: what tells the trades apart; the face stays free."""
    z = top + 2.05
    if kind == "sniper":
        cloth = mix(C.coat, C.coat2, 0.5) if coal else C.coat2
        m.add(_loft([(hx - 0.95, top + 0.1, 0.85, 1.35), (hx - 0.85, top + 1.6, 0.9, 1.3),
                     (hx - 0.75, top + 2.3, 0.9, 1.25)], cloth))
        m.add(_loft([(hx - 0.2, top + 2.3, 1.38, 1.27), (hx - 0.2, top + 2.65, 1.34, 1.24)],
                    (0, 0, 0), team=True))
        m.add(_loft([(hx - 0.2, top + 2.65, 1.3, 1.2), (hx - 0.25, top + 3.25, 1.0, 0.95),
                     (hx - 0.35, top + 3.6, 0.45, 0.45)], cloth))
        return
    if kind == "flame":                             # hooded, with a respirator
        m.add(_loft([(hx - 0.8, top + 0.3, 0.85, 1.25), (hx - 0.6, top + 1.8, 0.95, 1.22),
                     (hx - 0.55, top + 2.3, 0.95, 1.2)], C.coat))
        m.add(_loft([(hx - 0.1, top + 2.3, 1.3, 1.18), (hx - 0.1, top + 2.7, 1.24, 1.14)],
                    (0, 0, 0), team=True))
        m.add(_loft([(hx - 0.1, top + 2.7, 1.2, 1.1), (hx - 0.15, top + 3.2, 0.95, 0.9),
                     (hx - 0.2, top + 3.5, 0.45, 0.45)], C.coat))
        m.add(cyl_between((hx + 0.8, 0.0, top + 1.1), (hx + 1.9, 0.0, top + 0.7), 0.5, 6, C.gun))
        for y in (-0.45, 0.45):
            m.add(cyl_between((hx + 0.85, y, top + 1.9), (hx + 1.15, y, top + 1.9), 0.38, 6,
                              (214, 164, 80), shine=0.8))
        return
    if coal:
        hcol = {"medic": (240, 238, 230), "engineer": (242, 194, 44)}.get(kind, C.helmet)
        cx = hx - 0.2
        m.add(_loft([(cx - 0.75, z - 0.6, 0.75, 1.25), (cx - 0.6, z + 0.1, 0.85, 1.28)], hcol))
        band = {} if kind == "medic" else dict(team=True)
        m.add(_loft([(cx, z + 0.1, 1.48, 1.34), (cx, z + 0.45, 1.44, 1.31)],
                    hcol if kind == "medic" else (0, 0, 0), 10, **band))
        m.add(_loft([(cx, z + 0.45, 1.36, 1.24), (cx - 0.02, z + 1.05, 1.1, 1.02),
                     (cx - 0.05, z + 1.5, 0.5, 0.5)], hcol, 10))
        if kind == "engineer":                      # the hard hat's peak
            m.add(_loft([(cx + 1.75, z + 0.1, 0.75, 1.0), (cx + 1.7, z + 0.3, 0.7, 0.95)], hcol))
        if kind == "medic":
            m.add(box_at(cx - 0.8, -0.25, z + 1.5, cx + 0.7, 0.25, z + 1.65, P.red))
            m.add(box_at(cx - 0.3, -0.75, z + 1.5, cx + 0.2, 0.75, z + 1.65, P.red))
        return
    # Raiders: hair, a head scarf with a knot, goggles
    m.add(_loft([(hx - 0.8, top + 0.9, 0.55, 0.95), (hx - 0.65, top + 2.15, 0.7, 1.05)], C.hair))
    m.add(_loft([(hx - 0.1, top + 2.6, 1.14, 1.0), (hx - 0.15, top + 3.0, 0.85, 0.8),
                 (hx - 0.2, top + 3.3, 0.35, 0.35)], C.hair))
    band = dict(color=(232, 226, 206)) if kind == "medic" else dict(color=(0, 0, 0), team=True)
    m.add(_loft([(hx - 0.1, top + 2.15, 1.28, 1.12), (hx - 0.1, top + 2.6, 1.2, 1.06)], n=8, **band))
    m.add(_limb((hx - 1.2, 0.3, top + 2.3), (hx - 2.1, 0.6, top + 1.0), 0.4, 0.25, **band))
    if kind == "engineer":                          # welding mask flipped up
        m.add(_loft([(hx + 0.2, top + 2.8, 1.15, 1.05), (hx + 0.5, top + 3.9, 0.9, 0.85)],
                    (104, 106, 106)))
        m.add(box_at(hx + 1.2, -0.55, top + 3.1, hx + 1.55, 0.55, top + 3.6, (96, 200, 140), shine=0.6))
    elif kind == "soldier":                         # a mohawk
        m.add(hull([(hx + x, y, top + h) for x, h in ((-1.3, 2.4), (0.8, 2.9), (0.5, 3.9), (-0.9, 3.8))
                    for y in (-0.28, 0.28)], C.hair))


def _back_load(m: Model, P, C, kind: str, coal: bool, hip: float, top: float) -> None:
    """What the trade carries on its back."""
    if kind == "medic":
        m.add(_loft([(-1.9, hip + 1.2, 0.9, 1.35), (-2.0, hip + 2.6, 1.1, 1.5),
                     (-1.8, top - 0.3, 0.8, 1.2)], (240, 238, 230)))
        m.add(box_at(-3.25, -0.3, hip + 1.7, -2.9, 0.3, hip + 3.7, P.red))
        m.add(box_at(-3.25, -0.95, hip + 2.4, -2.9, 0.95, hip + 3.0, P.red))
    elif kind == "engineer":                        # tool bag, gas bottle, a big wrench
        m.add(_loft([(-1.9, hip + 1.2, 0.9, 1.4), (-1.9, hip + 2.8, 1.0, 1.45),
                     (-1.7, top - 0.6, 0.7, 1.1)], C.pouch))
        m.add(_limb((-2.9, -0.7, hip + 1.2), (-2.9, -0.7, top - 0.3), 0.6, 0.6,
                    P.main2 if coal else P.rust3))
        m.add(_limb((-2.6, 0.8, hip + 1.6), (-3.0, 1.1, top + 1.2), 0.3, 0.3, _STEEL))
        m.add(cyl_between((-3.0, 0.7, top + 1.6), (-3.0, 1.6, top + 1.6), 0.7, 6, _STEEL))
    elif kind == "sniper":                          # a camouflage cape with rag tufts
        cape = mix(C.coat, C.coat2, 0.4)
        m.add(_loft([(-1.3, hip - 1.6, 1.3, 2.0), (-1.0, hip + 1.5, 1.4, 2.05),
                     (-0.6, top - 1.0, 1.2, 2.0), (-0.3, top + 0.1, 0.7, 1.1)], cape))
        for i, (y, z) in enumerate(((-1.2, hip - 0.4), (0.9, hip + 1.0), (-0.5, hip + 2.4),
                                    (1.3, hip + 3.2), (0.2, hip - 1.2))):
            m.add(_limb((-2.2, y, z + 0.5), (-2.9, y * 1.1, z - 0.6), 0.55, 0.25,
                        C.pouch if i % 2 else C.vest))
    elif kind == "flame":
        for y in (-0.95, 0.95):
            m.add(_limb((-2.4, y, hip + 0.9), (-2.4, y, top - 0.1), 0.92, 0.92,
                        (122, 118, 106) if not coal else P.main2))
            m.add(cylinder(1.0, 0.7, 8, (0, 0, 0), x=-2.4, y=y, z=hip + 2.4, team=True))
        m.add(_limb((-3.6, 0.0, hip + 1.6), (-3.6, 0.0, top - 0.8), 0.5, 0.5, P.hazard))
        m.add(_limb((-2.0, 1.4, hip + 0.8), (0.6, 2.2, hip + 0.9), 0.28, 0.28, P.black))
    elif kind == "rocket":
        m.add(_loft([(-1.8, hip + 1.2, 0.8, 1.3), (-1.8, top - 0.8, 0.7, 1.1)], C.pouch))
        for y in (-1.0, 0.0):                       # spare rockets
            m.add(_limb((-2.1, y, hip + 1.6), (-2.4, y, top + 0.6), 0.45, 0.45, C.coat2))
            m.add(cyl_between((-2.4, y, top + 0.6), (-2.6, y, top + 2.0), 0.6, 6, (210, 92, 50),
                              r1=0.1))
    elif kind == "mortar":                          # the tube over the shoulder, the baseplate
        m.add(cyl_between((-4.0, 0.9, hip + 0.4), (1.2, -1.2, top + 2.4), 0.95, 8, (172, 176, 170)))
        m.add(cyl_between((-2.6, 0.0, hip + 2.2), (-2.0, 0.0, hip + 2.4), 1.7, 10, (112, 116, 112)))
    else:
        m.add(_loft([(-1.7, hip + 1.4, 0.8, 1.25), (-1.8, hip + 2.8, 1.0, 1.35),
                     (-1.6, top - 0.7, 0.7, 1.05)], C.pouch if coal else C.vest))
        m.add(_limb((-1.8, -1.2, top - 0.5), (-1.8, 1.2, top - 0.5), 0.6, 0.6,
                    C.coat2 if coal else (172, 70, 46)))                        # bedroll


def _weapon(m: Model, P, C, kind: str, coal: bool, hip: float, top: float, lean: float,
            stride: float, aim: bool, kneel: bool):
    """The weapon in its carrying or firing position; returns the (right, left) hand."""
    def line(p, q):
        """Points along the gun from the butt ``p`` towards ``q``: (distance, drop below)."""
        ax = [q[i] - p[i] for i in range(3)]
        ln = math.sqrt(sum(c * c for c in ax))
        return lambda t, dz=0.0: (p[0] + ax[0] * t / ln, p[1] + ax[1] * t / ln,
                                  p[2] + ax[2] * t / ln + dz)
    if kind == "rocket":                            # tube on the right shoulder
        z, y = top + 0.75, 1.75
        tube = (128, 142, 88) if coal else (172, 94, 54)
        at = line((-4.6, y, z), (4.4, y, z)) if aim else line((-4.4, y + 0.3, z - 1.2), (4.2, y - 0.3, z + 1.2))
        m.add(cyl_between(at(0.0), at(9.0), 0.85, 8, tube))
        m.add(cyl_between(at(-0.9), at(0.0), 1.3, 8, (76, 76, 74), r1=0.85))
        m.add(cyl_between(at(3.0), at(4.0), 0.97, 8, (0, 0, 0), team=True))
        if coal:
            m.add(cyl_between(at(9.0), at(9.8), 1.1, 8, (76, 76, 74)))
            m.add(box_at(at(6.2)[0], 0.5, at(6.2)[2], at(7.4)[0], 1.0, at(6.2)[2] + 1.1, C.gun))
        else:
            m.add(cyl_between(at(9.0), at(10.0), 0.75, 8, (110, 112, 96), r1=1.1))
            m.add(cyl_between(at(10.0), at(11.6), 1.1, 8, (210, 92, 50), r1=0.12))
        return at(6.4, -1.3), at(7.8, -1.0)
    if kind == "medic":
        if aim:
            hand = (4.0, 0.2, top - 0.9)
            m.add(beam((3.8, 0.2, top - 0.3), (5.3, 0.2, top - 0.3), 0.45, 0.6, C.gun))
            return hand, (3.7, -0.2, top - 1.1)
        sw = stride * 2.2                           # kit in one hand, the other arm swings
        right = (0.5 + sw, 2.6, hip + 0.6)
        m.add(_loft([(right[0], right[2] - 2.9, 1.3, 0.6), (right[0], right[2] - 0.8, 1.2, 0.55)],
                    (240, 238, 230), 8, right[1] + 0.1))
        m.add(box_at(right[0] - 0.25, right[1] + 0.6, right[2] - 2.6, right[0] + 0.25, right[1] + 0.85,
                     right[2] - 1.1, P.red))
        m.add(box_at(right[0] - 0.75, right[1] + 0.6, right[2] - 2.1, right[0] + 0.75, right[1] + 0.85,
                     right[2] - 1.6, P.red))
        return right, (0.7 - sw, -2.5, hip + 0.4)
    if kind == "mortar_crew":                       # a shell ready for the tube
        m.add(_limb((2.9, 0.0, hip + 2.6), (3.5, 0.0, hip + 4.1), 0.62, 0.3, (150, 154, 104)))
        return (2.7, 0.7, hip + 2.9), (2.7, -0.7, hip + 2.9)
    if kind == "flame":                             # at the hip, always ready
        z = hip + 2.5
        at = line((-0.2, 1.5, z), (7.4, 0.9, z + (0.0 if aim else -0.5)))
        m.add(cyl_between(at(0.0), at(5.6), 0.4, 6, C.gun))
        m.add(cyl_between(at(2.6), at(5.2), 0.65, 8, P.metal if coal else P.rust3))
        m.add(cyl_between(at(5.6), at(7.0), 0.45, 8, _STEEL, r1=0.75))
        tip = at(6.8, -1.1)
        m.add(box(0.5, 0.5, 0.45, (255, 150, 40), x=tip[0], y=tip[1], z=tip[2], emissive=True))
        return at(1.0, -0.4), at(3.6, -0.5)
    long = kind == "sniper"
    if aim or (long and kneel):                     # at the shoulder, eye behind the sight
        z = top + (0.35 if not long else 0.1)
        at = line((lean + 0.5, 1.05, z - 0.15), (lean + 7.0, 0.7, z))
    else:                                           # low ready, slantwise across the body
        at = line((lean + 0.4, 2.0, top - 1.0), (lean + 4.2, -1.5, hip + (0.6 if long else 1.2)))
    ln = {"soldier": 5.9, "sniper": 7.0}.get(kind, 4.4)
    m.add(beam(at(-0.4, -0.25), at(1.4), 0.6, 1.0, C.gun if coal and not long else C.wood))
    m.add(beam(at(1.2), at(ln * 0.55), 0.7, 0.95, C.gun))
    m.add(beam(at(ln * 0.5), at(ln * 0.75), 0.65, 0.75, C.coat2 if coal else C.wood))
    m.add(beam(at(ln * 0.7, 0.1), at(ln, 0.1), 0.4, 0.45, C.gun))
    if long:
        m.add(cyl_between(at(1.6, 0.85), at(4.0, 0.85), 0.36, 6, (44, 46, 50)))
        m.add(cyl_between(at(4.0, 0.85), at(4.5, 0.85), 0.5, 6, (90, 130, 150), shine=0.6))
    else:
        m.add(beam(at(2.1, -0.4), at(2.4 if coal else 2.9, -1.7), 0.5, 0.65, (44, 44, 46)))
    return at(1.5, -0.7), at(ln * 0.62, -0.6)


def _mortar_deployed(f, P, crew: bool = True, sandbags: bool = True, raise_t: float = 1.0
                     ) -> Model:
    """The set-up mortar of a fortified Mortar Team (facing +x): sandbag horseshoe, baseplate,
    bipod and the tube raised ``raise_t`` of the way, the kneeling loader behind it."""
    coal = f == "coalition"
    m = Model()
    bag = (150, 132, 96) if coal else (128, 108, 78)
    bag2 = mix(bag, (60, 52, 40), 0.35)
    if sandbags:
        for i, (x0, y0, x1, y1) in enumerate(((-6.6, -7.2, -4.4, 7.2), (-6.6, -7.2, 4.5, -5.0),
                                              (-6.6, 5.0, 4.5, 7.2))):
            m.add(box_at(x0, y0, 0.0, x1, y1, 2.2, bag if i % 2 else bag2))
            m.add(box_at(x0 + 0.3, y0 + 0.3, 2.2, x1 - 0.3, y1 - 0.3, 3.4, bag2 if i % 2 else bag))
    px = 4.2
    steel = (168, 172, 166)
    m.add(cylinder(3.0, 0.8, 10, (96, 100, 96), x=px, y=0.0, z=0.0))
    m.add(cylinder(1.5, 0.5, 8, steel, x=px, y=0.0, z=0.8))
    ang = math.radians(35.0 + 38.0 * raise_t)
    ln = 7.6
    top = (px + math.cos(ang) * ln, 0.0, 1.0 + math.sin(ang) * ln)
    m.add(cyl_between((px, 0.0, 1.0), top, 1.25, 8, steel))
    m.add(cyl_between((top[0] - math.cos(ang) * 0.9, 0.0, top[2] - math.sin(ang) * 0.9),
                      (top[0] + math.cos(ang) * 0.25, 0.0, top[2] + math.sin(ang) * 0.25),
                      1.55, 8, (70, 74, 70)))
    mid = (px + math.cos(ang) * ln * 0.62, 0.0, 1.0 + math.sin(ang) * ln * 0.62)
    for sg in (-1, 1):
        m.add(beam(mid, (mid[0] + 2.4, sg * 3.1, 0.3), 0.8, 0.8, steel))
    m.add(box_at(mid[0] - 0.5, 0.9, mid[2] - 0.2, mid[0] + 0.5, 1.9, mid[2] + 1.0, P.black))
    if sandbags:
        m.add(box_at(-5.0, -0.9, 3.4, -2.6, 1.9, 4.4, (0, 0, 0), team=True))
        m.add(box_at(-3.2, 2.6, 0.0, -0.6, 4.6, 1.8, P.main2 if coal else P.rust3))
        m.add(box_at(-3.0, 2.8, 1.8, -0.8, 4.4, 2.1, P.hazard if coal else P.rust))
    if crew:
        m.add(_humanoid(f, P, "mortar_crew", kneel=True).move(-1.4, -2.4, 0.0))
    return m


def _mortar_seat(f, P) -> Model:
    """The soldier seated in a fortified Mortar Team: kneeling by the sandbags, rifle ready."""
    return _humanoid(f, P, "soldier", kneel=True).move(-0.8, 3.6, 0.0)


_INFANTRY_SCALE = 1.3  # figures slightly larger than life for readability


#: how a soldier stands while it shoots: the variant ``aim`` (kneeling or braced)
_AIM_KNEEL = {"rocket"}


def _infantry(f, P, kind) -> UnitModel:
    k = _INFANTRY_SCALE
    # the sniper kneels when standing still (its usual, hidden firing stance)
    body = _humanoid(f, P, kind, kneel=kind == "sniper").scale(k)
    walk = [_humanoid(f, P, kind, 0.5).scale(k), _humanoid(f, P, kind, -0.5).scale(k)]
    mx, mz = {"soldier": (7.3, 12.6), "rocket": (5.2, 10.2), "medic": (5.4, 11.9),
              "engineer": (5.8, 12.6), "sniper": (7.6, 9.5), "flame": (6.9, 9.7)}[kind]
    variants = {}
    if kind != "sniper":
        variants["aim"] = _humanoid(f, P, kind, kneel=kind in _AIM_KNEEL, aim=True).scale(k)
    return UnitModel(body=body, walk=walk, muzzle=(mx * k, mz * k), variants=variants,
                     lazy_variants=("aim",))


# -- Sand Mutant (section 94) ---------------------------------------------------

_MUT_SKIN = (164, 158, 112)         # sallow, sand-grey hide
_MUT_SKIN2 = (132, 122, 84)
_MUT_CLOAK = (204, 168, 112)        # sun-bleached rags, close to the sand
_MUT_CLOAK2 = (166, 132, 84)
_MUT_EYE = (255, 186, 60)


def _mutant_head(m: Model, P, x: float, z: float) -> None:
    """Heavy-jawed head at (x, 0, z): horns, glowing goggles, a filter mask, team head wrap."""
    m.add(hull([(x + dx, y, z + dz) for dx, w, dz in ((-1.5, 1.2, 0.2), (1.2, 1.1, 0.0),
                                                      (-1.6, 1.4, 1.9), (1.4, 1.35, 1.8),
                                                      (-0.9, 0.9, 3.1), (0.8, 0.9, 2.9))
                for y in (-w, w)], _MUT_SKIN, outline=False))
    m.add(box_at(x - 1.7, -1.45, z + 1.9, x + 0.5, 1.45, z + 2.7, (0, 0, 0), team=True,
                 outline=False))
    for s in (-1, 1):
        m.add(_part_flat(cyl_between((x - 0.5, s * 1.1, z + 2.3), (x - 0.7, s * 2.5, z + 3.3),
                                     0.62, 5, P.bone, r1=0.45)))
        m.add(_part_flat(_spike((x - 0.7, s * 2.5, z + 3.2), (x + 0.5, s * 2.9, z + 5.4), 0.5,
                                P.bone)))
        m.add(box_at(x + 1.2, s * 0.75 - 0.5, z + 1.25, x + 1.85, s * 0.75 + 0.5, z + 2.1,
                     _MUT_EYE, emissive=True, outline=False))
    m.add(box_at(x + 0.9, -0.8, z - 0.1, x + 2.1, 0.8, z + 0.9, (74, 66, 54), outline=False))


def _part_flat(p: Part) -> Part:
    """``p`` without edge lines (small details turn black with them)."""
    p.outline = False
    return p


def _mutant_rifle(m: Model, P, x: float, y: float, z: float, pitch: float = 0.0) -> None:
    """The crude heavy rifle: rag-wrapped barrel, drum magazine, scrap muzzle brake."""
    def at(d, h=0.0):
        return (x + d, y, z + h + d * pitch)
    m.add(_part_flat(beam(at(-3.0), at(1.4), 1.0, 1.5, P.wood)))
    m.add(_part_flat(beam(at(1.0, 0.1), at(7.0, 0.1), 0.8, 0.9, (78, 74, 70))))
    m.add(_part_flat(beam(at(3.0, 0.1), at(4.9, 0.1), 1.15, 1.25, _MUT_CLOAK2)))
    m.add(_part_flat(beam(at(6.6, 0.1), at(8.0, 0.1), 1.4, 1.3, P.rust3)))
    m.add(_part_flat(cyl_between((x + 1.6, y - 0.7, z - 1.0 + 1.6 * pitch),
                                 (x + 1.6, y + 0.7, z - 1.0 + 1.6 * pitch), 1.15, 7, P.rust)))


def _mutant_figure(P, stride: float = 0.0) -> Model:
    """The Sand Mutant upright, facing +x: a hunched hulk in a ragged desert cloak, one arm
    swollen and grown with bone spurs."""
    m = Model()
    hip = 5.2
    for s, swing in ((-1, stride), (1, -stride)):
        dx = math.sin(swing) * hip
        knee = (0.9 + dx * 0.55, s * 1.7, 2.9)
        foot = (dx, s * 1.8, 0.6)
        m.add(_part_flat(beam((-0.3, s * 1.4, hip + 0.4), knee, 2.1, 2.2, P.pants)))
        m.add(_part_flat(beam(knee, foot, 1.5, 1.6, _MUT_CLOAK2)))
        m.add(box_at(dx - 1.1, s * 1.8 - 1.0, 0.0, dx + 1.8, s * 1.8 + 1.0, 1.2, (70, 54, 40),
                     outline=False))
    # barrel chest leaning forward
    m.add(hull([(x, y, z) for x, w, z in ((-1.5, 1.9, hip), (1.4, 1.9, hip),
                                          (-1.8, 3.0, hip + 4.4), (2.2, 2.7, hip + 3.8),
                                          (-0.6, 2.3, hip + 5.6), (1.6, 2.0, hip + 5.2))
                for y in (-w, w)], _MUT_SKIN))
    m.add(box_at(-1.7, -2.1, hip - 0.1, 1.6, 2.1, hip + 1.0, (92, 66, 42), outline=False))
    m.add(_part_flat(beam((1.9, -2.2, hip + 4.4), (1.5, 1.7, hip + 0.8), 0.9, 0.5, P.rust3)))
    # ragged cloak over the back, three torn tails
    m.add(hull([(-1.2, -2.9, hip + 5.0), (-1.2, 2.9, hip + 5.0), (0.2, -2.0, hip + 5.9),
                (0.2, 2.0, hip + 5.9), (-3.4, -2.7, hip + 3.2), (-3.4, 2.7, hip + 3.2),
                (-2.8, -2.6, hip + 0.2), (-2.8, 2.6, hip + 0.2)], _MUT_CLOAK))
    for i, y in enumerate((-1.9, 0.0, 1.9)):
        m.add(hull([(-2.5, y - 0.95, hip + 0.6), (-2.5, y + 0.95, hip + 0.6),
                    (-3.3, y - 0.9, hip + 0.8), (-3.3, y + 0.9, hip + 0.8),
                    (-3.6 - stride * (i - 1), y, hip - (3.0, 3.8, 2.4)[i])],
                   _MUT_CLOAK2 if i % 2 else _MUT_CLOAK, outline=False))
    m.add(box_at(-4.3, -1.3, hip + 1.6, -3.2, 1.3, hip + 3.4, P.rust, outline=False))   # charges
    m.add(box_at(-4.5, -0.4, hip + 2.2, -4.2, 0.4, hip + 2.9, (255, 80, 50), emissive=True,
                 outline=False))
    top = hip + 4.9
    # the swollen arm (-y) with bone spurs and a team-coloured band
    m.add(_part_flat(dome(2.0, 1.8, 8, 2, _MUT_SKIN2, x=0.0, y=-3.3, z=top - 1.0)))
    m.add(_part_flat(beam((0.1, -3.5, top - 0.4), (1.7, -3.4, top - 3.2), 2.0, 2.0, _MUT_SKIN2)))
    m.add(_part_flat(beam((1.6, -3.4, top - 3.0), (4.4, -0.6, top - 3.0), 1.8, 1.8, _MUT_SKIN)))
    m.add(box_at(-1.2, -4.75, top - 1.7, 1.5, -2.6, top - 0.8, (0, 0, 0), team=True,
                 outline=False))
    for x, z1 in ((-0.9, 2.6), (0.5, 2.3)):
        m.add(_part_flat(_spike((x, -3.6, top + 0.4), (x - 0.5, -4.8, top + z1), 0.6, P.bone)))
    # the other arm on the grip, a scrap shoulder plate
    m.add(_part_flat(beam((0.0, 2.9, top - 0.3), (0.9, 3.0, top - 2.9), 1.4, 1.4, _MUT_SKIN)))
    m.add(_part_flat(beam((0.9, 3.0, top - 2.8), (2.2, 1.7, top - 3.0), 1.3, 1.3, _MUT_SKIN)))
    m.add(box_at(-1.3, 2.2, top - 0.5, 1.3, 4.0, top + 0.5, P.plate, outline=False))
    _mutant_head(m, P, 1.7, top + 0.1)
    _mutant_rifle(m, P, 0.6, 1.4, top - 2.9)
    return m


def _mutant_prone(P, reach: float = 0.0) -> Model:
    """Dug in: flat in its scrape under a sand-strewn cloak - only the horned head, the
    shoulders, the elbows and the rifle on the lip stick out.  ``reach`` (-1..1) moves the
    elbows for the crawl."""
    m = Model()
    # the cloak: from the shoulders down into the sand
    m.add(hull([(2.2, -2.9, 0.3), (2.2, 2.9, 0.3), (1.6, -1.9, 2.9), (1.6, 1.9, 2.9),
                (-1.6, -3.3, 0.0), (-1.6, 3.3, 0.0), (-1.8, 0.0, 3.0), (-6.8, -2.0, 0.0),
                (-6.8, 2.0, 0.0), (-5.6, 0.0, 1.3)], _MUT_CLOAK, outline=False))
    for x, y, r, h in ((-0.4, -1.6, 1.2, 3.2), (-2.8, 1.0, 1.4, 2.8), (-4.4, -0.8, 1.2, 2.0)):
        m.add(_part_flat(hull([(x - r, y, h - 1.2), (x + r, y, h - 1.0), (x, y - r * 0.8, h - 1.1),
                               (x, y + r * 0.8, h - 1.1), (x, y, h + 0.1)],
                              _MUT_CLOAK2)))
    m.add(box_at(-0.7, -2.2, 2.2, 0.3, 2.2, 3.15, (0, 0, 0), team=True, outline=False))
    for s in (-1, 1):
        d = reach * s * 1.3
        m.add(_part_flat(beam((1.4, s * 2.6, 1.6), (3.4 + d, s * 3.5, 0.6), 1.6, 1.5,
                              _MUT_SKIN2 if s < 0 else _MUT_SKIN)))
        m.add(_part_flat(beam((3.4 + d, s * 3.5, 0.7), (6.0 + d * 0.6, s * 1.2, 1.1), 1.3, 1.3,
                              _MUT_SKIN)))
    for x in (0.0, 1.3):
        m.add(_part_flat(_spike((x, -2.4, 2.0), (x - 0.7, -3.7, 3.9), 0.6, P.bone)))
    _mutant_head(m, P, 3.0, 1.2)
    _mutant_rifle(m, P, 5.2, 1.3, 1.5, 0.03)
    return _sunk(m, 0.0)


def _sunk(model: Model, depth: float) -> Model:
    """``model`` lowered by ``depth`` and cut off at the ground (a figure half in the sand)."""
    out = Model()
    for p in model.move(0.0, 0.0, -depth).parts:
        zs = [v[2] for v in p.verts]
        if max(zs) <= 0.15:
            continue
        if min(zs) >= 0.0:
            out.add(p)
            continue
        pts = [v for v in p.verts if v[2] >= 0.0]
        for face in p.faces:
            for i, a in enumerate(face):
                va, vb = p.verts[a], p.verts[face[(i + 1) % len(face)]]
                if va[2] * vb[2] < 0.0:
                    t = va[2] / (va[2] - vb[2])
                    pts.append((va[0] + (vb[0] - va[0]) * t, va[1] + (vb[1] - va[1]) * t, 0.0))
        out.add(hull(pts, p.color, team=p.team, shine=p.shine, emissive=p.emissive,
                     outline=p.outline))
    return out


def _sand_mutant(f, P) -> UnitModel:
    """Sand Mutant (section 94).  Variants: ``dug`` (lying in its scrape), ``crawl1`` /
    ``crawl2`` (moving dug in), ``dig1`` / ``dig2`` (knee / waist deep while it digs)."""
    k = 1.15
    stand = _mutant_figure(P)
    return UnitModel(body=stand.scale(k),
                     walk=[_mutant_figure(P, s).scale(k) for s in (0.5, -0.5)],
                     muzzle=(8.6 * k, 7.3 * k),
                     variants={"dug": _mutant_prone(P).scale(k),
                               "crawl1": _mutant_prone(P, 1.0).scale(k),
                               "crawl2": _mutant_prone(P, -1.0).scale(k),
                               "dig1": _sunk(stand, 3.0).scale(k),
                               "dig2": _sunk(stand, 6.4).scale(k)},
                     lazy_variants=("crawl1", "crawl2", "dig1", "dig2"))


def _mortar_team(f, P) -> UnitModel:
    """Mortar Team (section 75): tube slung over the shoulder on the move; ``deploy`` while it
    sets up, ``fortified`` with the mortar raised behind sandbags; the ``riders1`` extra is the
    soldier seated beside the tube."""
    k = _INFANTRY_SCALE
    body = _humanoid(f, P, "mortar").scale(k)
    walk = [_humanoid(f, P, "mortar", 0.5).scale(k), _humanoid(f, P, "mortar", -0.5).scale(k)]
    deploy = Model([_mortar_deployed(f, P, crew=False, sandbags=False, raise_t=0.4),
                    _humanoid(f, P, "mortar_crew").move(-3.0, -2.0, 0.0)]).scale(k)
    fort = _mortar_deployed(f, P).scale(k)
    return UnitModel(body=body, walk=walk, muzzle=(6.0 * k, 9.0 * k),
                     variants={"deploy": deploy, "fortified": fort},
                     extras={"riders1": _mortar_seat(f, P).scale(k)},
                     lazy_variants=("deploy",))


# ---------------------------------------------------------------------------
# vehicles
# ---------------------------------------------------------------------------

def _bulldozer(f, P) -> UnitModel:
    coal = f == "coalition"
    P = _paint(P, f)
    m = Model()
    body = P.main if coal else P.rust
    blade = P.hazard if coal else P.rust3
    for yc in (-6.4, 6.4):
        m.add(_track(-10.5, 7.5, yc, 4.2, 5.2, P, 4))
    m.add(box_at(-9.5, -4.3, 2.5, 6.8, 4.3, 5.6, P.dark))
    for s in (-1, 1):                               # fenders with a tool box
        m.add(_cham(-10.6, s * 6.5 - 2.3, 5.3, 6.4, s * 6.5 + 2.3, 6.1, body, 0.6))
        m.add(_cham(-0.4, s * 6.4 - 1.5, 6.1, 3.6, s * 6.4 + 1.5, 7.7, P.stow, 0.4))
    # engine hood: rounded, with louvred sides, a grille and lamps
    m.add(prism_x([(-3.6, 5.6), (3.6, 5.6), (3.6, 8.0), (2.5, 9.2), (-2.5, 9.2), (-3.6, 8.0)],
                  -1.4, 7.0, body))
    m.add(prism_x([(-3.0, 4.2), (3.0, 4.2), (3.0, 7.9), (2.1, 8.8), (-2.1, 8.8), (-3.0, 7.9)],
                  7.0, 7.7, P.gun))
    for z in (5.0, 6.2, 7.4):
        m.add(box_at(7.7, -2.6, z, 7.95, 2.6, z + 0.5, P.metal2, outline=False))
    for s in (-1, 1):
        for x in (1.0, 2.6, 4.2):
            m.add(box_at(x, s * 3.7 - 0.15, 6.2, x + 0.8, s * 3.7 + 0.15, 8.0, P.gun, outline=False))
    # cab: window band under a team-coloured roof, a seat for the light to catch
    m.add(_cham(-9.2, -4.0, 5.6, -1.4, 4.0, 8.8, body, 0.5))
    m.add(_plan([(8.8, -8.8, -1.8, 3.7, (0.5, 0.5), (0.5, 0.5)),
                 (13.4, -8.4, -2.6, 3.4, (0.5, 0.5), (0.5, 0.5))], P.glass, shine=0.8))
    for px, qx in ((-8.7, -8.3), (-5.0, -5.2), (-1.9, -2.7)):
        for s in (-1, 1):
            m.add(beam((px, s * 3.65, 8.8), (qx, s * 3.35, 13.4), 0.75, 0.75, body, outline=False))
    m.add(_plan([(13.4, -9.4, -1.4, 4.4, (0.8, 0.8), (0.8, 0.8)),
                 (14.4, -9.4, -1.4, 4.4, (0.8, 0.8), (0.8, 0.8)),
                 (15.0, -8.7, -2.1, 3.7, (0.8, 0.8), (0.8, 0.8))], (0, 0, 0), team=True))
    m.add(box(1.2, 1.2, 0.9, (255, 176, 60), x=-7.2, y=0.0, z=15.0, emissive=True))    # beacon
    m.add(_stack(3.2, -1.6, 9.2, 4.4, P))
    if coal:
        m.add(cylinder(0.9, 1.5, 8, P.metal, x=3.4, y=1.5, z=9.2, outline=False))        # air filter
        m.add(cylinder(1.2, 0.5, 8, P.metal2, x=3.4, y=1.5, z=10.7, outline=False))
    else:
        m.add(_stack(3.2, 1.6, 9.2, 3.0, P))
        m.add(box_at(-7, -4.5, 6, -3, -4.1, 8.4, P.plate))
    # hydraulic rams and push arms, a curved blade
    for s in (-1, 1):
        m.add(beam((-2.0, s * 8.9, 2.8), (10.4, s * 8.6, 2.6), 0.9, 1.5, P.metal))
        m.add(cyl_between((6.9, s * 2.3, 6.4), (8.8, s * 2.6, 6.0), 0.75, 7, P.gun, outline=False))
        m.add(cyl_between((8.8, s * 2.6, 6.0), (10.9, s * 2.9, 5.6), 0.42, 6, (214, 218, 220),
                          outline=False))
    m.add(prism_y([(11.0, 0.3), (12.3, 0.3), (11.6, 2.6), (10.4, 2.8)], -9.2, 9.2, blade))
    m.add(prism_y([(10.4, 2.8), (11.6, 2.6), (11.6, 5.4), (10.4, 5.4)], -9.2, 9.2, blade))
    m.add(prism_y([(10.4, 5.4), (11.6, 5.4), (12.7, 7.9), (11.6, 8.3)], -9.2, 9.2, blade))
    m.add(prism_y([(12.3, 0.0), (13.4, 0.0), (12.6, 1.4), (11.9, 1.4)], -9.4, 9.4, P.metal2))
    for s in (-1, 1):
        m.add(prism_y([(10.4, 0.4), (12.9, 0.4), (12.7, 8.0), (10.9, 8.2)], s * 9.4 - 0.3,
                      s * 9.4 + 0.3, mix(blade, P.gun, 0.35)))
    if coal:
        for y in (-7.4, -3.8, -0.2, 3.4, 7.0):
            m.add(beam((11.75, y - 0.7, 3.0), (11.75, y + 0.7, 5.2), 0.3, 1.0, P.black,
                       outline=False))
    else:
        for y in (-7.0, -2.5, 2.5, 7.0):
            m.add(_spike((12.4, y, 6.6), (15.2, y, 6.9), 0.7, P.metal2))
    return UnitModel(body=m, muzzle=(12.0, 4.0), extras={"plates": _dozer_plates(P, coal)})


_ARMOUR_STEEL = (176, 178, 170)


def _dozer_plates(P, coal: bool) -> Model:
    """Welded armour of a bulldozer with the Raiders' heavy armor upgrade
    (section 13, ``Unit.plated``), in bright steel so that it reads at a
    glance from above: sloped wing plates over the tracks that widen the
    silhouette, a steel frame round the (still team-coloured) roof, a
    riveted glacis plate on the hood, slotted cab plates and a doubled blade
    with a row of welded teeth."""
    m = Model()
    steel = _ARMOUR_STEEL
    dark = P.gun
    rivet = P.black
    for s in (-1, 1):
        # sloped wing plates: from the fender edge out and down over the tracks
        m.add(box_at(-11.6, min(s * 4.2, s * 9.0), 5.8, 8.6, max(s * 4.2, s * 9.0), 7.0,
                     steel))
        m.add(prism_x([(s * 9.0, 7.0), (s * 10.6, 4.6), (s * 10.6, 3.6), (s * 9.0, 5.8)],
                      -11.6, 8.6, steel))
        for x in (-9.6, -5.4, -1.2, 3.0, 7.0):            # rivet rows on the wings
            m.add(box_at(x, s * 5.6 - 0.35, 7.0, x + 0.7, s * 5.6 + 0.35, 7.4, rivet))
            m.add(box_at(x, s * 8.4 - 0.35, 7.0, x + 0.7, s * 8.4 + 0.35, 7.4, rivet))
        # cab side plates with a vision slit
        cy0, cy1 = (3.9, 4.6) if s > 0 else (-4.6, -3.9)
        m.add(box_at(-8.9, cy0, 8.0, -1.0, cy1, 10.6, steel))
        m.add(box_at(-8.9, cy0, 11.6, -1.0, cy1, 13.6, steel))
    # steel frame round the roof: the team colour stays visible inside it
    for y0, y1 in ((-5.0, -3.4), (3.4, 5.0)):
        m.add(box_at(-9.8, y0, 14.6, -0.2, y1, 15.8, steel))
    for x0, x1 in ((-9.8, -8.4), (-1.6, -0.2)):
        m.add(box_at(x0, -3.4, 14.6, x1, 3.4, 15.8, steel))
    # front cab cage
    m.add(box_at(-1.2, -4.0, 8.0, -0.4, 4.0, 10.8, steel))
    m.add(box_at(-1.2, -4.0, 11.8, -0.4, 4.0, 13.6, steel))
    # riveted glacis plate over the hood
    m.add(prism_y([(0.0, 8.4), (6.0, 8.4), (8.0, 6.4), (8.0, 5.6), (6.0, 7.6), (0.0, 7.6)],
                  -4.8, 4.8, steel))
    for x in (1.0, 3.4, 5.6):
        for y in (-3.8, 3.2):
            m.add(box_at(x, y, 8.4, x + 0.6, y + 0.6, 8.9, rivet))
    # a doubled blade face with welded ribs and a row of steel teeth on top
    m.add(box_at(13.0, -10.2, 0.4, 14.0, 10.2, 7.4, steel))
    for y in (-8.0, -3.0, 2.0, 7.0):
        m.add(box_at(13.9, y, 0.8, 14.5, y + 1.0, 6.8, dark))
    for y in (-9.0, -5.4, -1.8, 1.8, 5.4, 9.0):
        m.add(_spike((13.4, y, 7.2), (17.2, y, 7.6), 0.9, steel))
    if not coal:
        m.add(box_at(13.0, -10.4, 7.2, 14.2, 10.4, 7.9, P.rust3))
    return m


def _harvester(f, P) -> UnitModel:
    coal = f == "coalition"
    P = _paint(P, f)
    m = Model()
    tank = (164, 168, 162) if coal else P.rust2
    cab = P.main if coal else P.rust
    m.add(box_at(-14.5, -3.6, 2.4, 14.0, 3.6, 4.6, P.gun))
    for x in (10.2, -4.0, -10.4):
        for y in (-6.4, 6.4):
            m.add(_wheel(x, y, 3.2, 2.9, P))
    for s in (-1, 1):                               # rounded mudguards, side tank, ladder
        for x, r in ((-4.0, 4.0), (-10.4, 4.0)):
            m.add(prism_y([(x - r, 5.0), (x - r + 1.2, 6.9), (x + r - 1.2, 6.9), (x + r, 5.0),
                           (x + r - 0.6, 5.0), (x + r - 1.5, 6.4), (x - r + 1.5, 6.4),
                           (x - r + 0.6, 5.0)][:4], s * 6.4 - 1.6, s * 6.4 + 1.6, P.dark))
        m.add(cyl_between((1.0, s * 5.4, 3.8), (6.0, s * 5.4, 3.8), 1.5, 9, P.metal2))
    # cab over a bonnet with a bright radiator
    _cab(m, P, cab, 7.2, 15.4, 6.0, 4.0, 8.6, 13.4)
    m.add(box_at(15.35, -3.0, 5.0, 15.65, 3.0, 7.6, P.gun, outline=False))
    for y in (-2.0, -0.7, 0.6, 1.9):
        m.add(box_at(15.6, y - 0.2, 5.2, 15.9, y + 0.3, 7.4, P.metal2, outline=False))
    m.add(_lamps(15.6, (-4.4, 4.4), 6.2, P, 0.9))
    m.add(_cham(14.8, -5.8, 2.8, 16.2, 5.8, 4.6, P.metal2, 0.4))                    # bumper
    m.add(_mirrors(13.0, 5.9, 9.6, P))
    if not coal:
        for y in (-4.0, 0.0, 4.0):
            m.add(_spike((16.1, y, 3.8), (18.0, y, 3.9), 0.6, P.metal2))
    m.add(_stack(6.6, -5.2, 5.0, 9.6, P, 0.6))
    # oil tank: polished shell with seams, team bands and domed ends
    cz, r = 11.0, 6.0
    lite = mix(tank, (255, 255, 255), 0.12)
    for x0, x1, col, team in ((-13.4, -10.6, tank, False), (-10.6, -9.2, (0, 0, 0), True),
                              (-9.2, -4.2, lite, False), (-4.2, 0.8, tank, False),
                              (0.8, 2.2, (0, 0, 0), True), (2.2, 5.4, lite, False)):
        m.add(cyl_between((x0, 0, cz), (x1, 0, cz), r, 14, col, team=team, shine=0.25,
                          outline=False))
    m.add(cyl_between((5.4, 0, cz), (6.7, 0, cz), r, 14, tank, r1=3.6))
    m.add(cyl_between((-14.7, 0, cz), (-13.4, 0, cz), 3.6, 14, tank, r1=r))
    for x in (-12.0, 3.4):                          # saddles
        m.add(prism_x([(-5.0, 4.6), (5.0, 4.6), (4.4, 7.0), (-4.4, 7.0)], x - 0.9, x + 0.9, P.gun))
    # catwalk with hatches along the top, ladder and hose at the back
    zt = cz + r - 0.25
    m.add(box_at(-12.6, -1.3, zt, 4.6, 1.3, zt + 0.5, P.metal, outline=False))
    for x in (-10.4, -4.4, 2.0):
        m.add(cylinder(1.25, 0.8, 9, P.metal2, x=x, y=0, z=zt + 0.5, outline=False))
        m.add(cylinder(0.8, 0.4, 9, P.gun, x=x, y=0, z=zt + 1.3, outline=False))
    for y in (2.4, 4.0):
        m.add(beam((-14.9, y, 4.6), (-14.4, y * 0.7, 15.6), 0.35, 0.35, P.metal2, outline=False))
    m.add(cyl_between((-15.2, -2.0, 7.4), (-15.2, -2.0, 3.0), 0.8, 6, P.black))
    if not coal:                                    # welded patches
        m.add(cyl_between((-8.4, 0, cz), (-5.6, 0, cz), r + 0.12, 14, P.rust3, outline=False))
        m.add(box_at(-3.0, -5.5, 13.4, 0.2, -3.4, 15.6, P.plate))
    return UnitModel(body=m, muzzle=(15.0, 5.0))


def _buggy(f, P) -> UnitModel:
    coal = f == "coalition"
    P = _paint(P, f)
    m = Model()
    body = P.khaki if coal else P.rust
    # boat-shaped floor pan with a pointed nose
    m.add(_plan([(2.2, -7.6, 8.4, 2.6, (2.0, 0.8), (0.8, 0.8)),
                 (4.0, -8.2, 9.6, 3.8, (3.4, 1.9), (0.8, 0.8)),
                 (5.4, -7.0, 7.8, 3.4, (3.4, 1.4), (0.8, 0.8))], body))
    for x, r in ((5.6, 3.2), (-5.2, 3.7)):          # bigger at the back
        for y in (-5.5, 5.5):
            m.add(_wheel(x, y, r, 2.9, P))
            m.add(beam((x - 1.4, y * 0.5, 4.6), (x, y * 0.8, r), 0.5, 0.5, P.metal2, outline=False))
    m.add(prism_y([(3.0, 5.4), (7.4, 5.4), (6.8, 6.1), (3.0, 6.7)], -2.9, 2.9, (0, 0, 0), team=True))
    m.add(_lamps(8.6, (-1.9, 1.9), 6.0, P, 0.8))
    # driver in a bucket seat behind a wheel
    m.add(_cham(-3.4, -2.9, 5.0, -2.0, -0.5, 8.4, P.dark, 0.4))
    m.add(_loft([(-1.4, 5.2, 0.9, 1.0), (-1.2, 7.0, 0.95, 1.15), (-1.0, 8.2, 0.5, 0.6)], P.cloth, 6,
                -1.7))
    m.add(_loft([(-0.8, 8.2, 0.7, 0.7), (-0.8, 9.5, 0.7, 0.7)], P.skin, 6, -1.7))
    m.add(dome(1.05, 0.9, 6, 1, P.helmet if coal else (0, 0, 0), x=-0.9, y=-1.7, z=9.5,
               team=not coal))
    m.add(_limb((-1.0, -2.6, 7.6), (1.3, -2.1, 7.2), 0.4, 0.35, P.skin))
    m.add(cyl_between((1.3, -1.7, 6.5), (1.6, -1.7, 7.9), 0.9, 7, P.black, outline=False))
    # open engine: block, cylinder heads, pipes
    m.add(_cham(-8.6, -2.2, 5.2, -4.8, 2.2, 7.0, P.metal, 0.5))
    for s in (-1, 1):
        m.add(beam((-8.2, s * 1.4, 7.3), (-5.2, s * 1.4, 7.3), 1.1, 1.0, P.metal2, outline=False))
    cage = P.metal2 if coal else mix(P.rust3, P.gun, 0.35)
    for x0, x1 in ((-4.2, -3.6), (3.0, 1.4)):       # roll cage
        for s in (-1, 1):
            m.add(beam((x0, s * 3.5, 5.0), (x1, s * 2.8, 10.0), 0.6, 0.6, cage, outline=False))
    for s in (-1, 1):
        m.add(beam((-3.6, s * 2.8, 10.0), (1.4, s * 2.8, 10.0), 0.6, 0.6, cage, outline=False))
        m.add(beam((-3.6, s * 2.8, 9.8), (-7.8, s * 2.4, 6.0), 0.5, 0.5, cage, outline=False))
    for x in (-3.6, 1.4):
        m.add(beam((x, -2.8, 10.0), (x, 2.8, 10.0), 0.6, 0.6, cage, outline=False))
    if coal:
        m.add(cyl_between((-8.6, 0, 5.0), (-8.6, 0, 7.4), 2.2, 10, P.tire))  # spare wheel
    else:
        for y in (-1.8, 1.8):
            m.add(cyl_between((-7.6, y, 7.6), (-8.8, y * 1.2, 11.6), 0.6, 6, P.metal2))
        for y in (-2.4, 0.0, 2.4):
            m.add(_spike((9.0, y, 3.8), (12.4, y, 3.8), 0.6, P.metal2))
        m.add(box_at(-3.4, 3.7, 3.0, 2.6, 4.1, 5.4, P.plate))
        m.add(box_at(-2.0, -4.1, 3.0, 3.0, -3.7, 5.2, P.blue))
    # MG turret on the cage
    t = Model()
    t.add(cylinder(1.3, 0.8, 8, P.gun, z=10.2))
    t.add(_cham(-1.8, -0.9, 11.0, 1.8, 0.9, 12.5, P.metal2, 0.3))
    t.add(cyl_between((1.8, 0.0, 11.8), (7.4, 0.0, 11.8), 0.45, 6, P.gun))
    t.add(cyl_between((2.2, 0.0, 11.8), (4.6, 0.0, 11.8), 0.7, 6, P.metal, outline=False))
    t.add(box_at(-0.8, 0.9, 10.9, 0.8, 2.0, 11.9, P.olive))                 # ammo box
    shield = P.main if coal else P.plate
    for s in (-1, 1):                               # split gun shield
        t.add(beam((1.0, s * 1.35, 10.6), (0.7, s * 1.5, 13.0), 0.4, 1.7, shield))
    return UnitModel(body=m, turret=t, turret_mount=(-1.0, 0.0), muzzle=(7.4, 11.8))


def _jeep_rider(P, coal: bool, x: float, y: float) -> Model:
    """A soldier sitting on the patrol jeep's rear bench (passenger figure)."""
    m = Model()
    m.add(box_at(x - 1.0, y - 1.1, 4.4, x + 0.9, y + 1.1, 7.6, P.pants if coal else P.cloth))
    m.add(box_at(x - 0.6, y - 0.8, 7.6, x + 0.7, y + 0.8, 8.6, P.skin))
    m.add(dome(1.05, 0.95, 6, 1, P.helmet if coal else P.rust3, x=x + 0.05, y=y, z=8.6))
    return m


def _jeep_medic(P) -> Model:
    """MedVehicle markings: white panels with red crosses on the bonnet, both
    sides and the tailgate, and a red / white light bar on the windscreen."""
    m = Model()
    white, red = (236, 236, 230), (214, 34, 30)
    # bonnet: a white panel (covers the team panel) with a big red cross
    m.add(box_at(3.8, -3.5, 7.0, 10.0, 3.5, 7.55, white))
    m.add(box_at(5.9, -0.7, 7.55, 8.1, 0.7, 7.85, red))
    m.add(box_at(6.3, -2.3, 7.55, 7.7, 2.3, 7.85, red))
    # both sides of the tub between the wheels
    for s in (-1, 1):
        y0, y1 = (4.6, 4.95) if s > 0 else (-4.95, -4.6)
        m.add(box_at(-2.4, y0, 3.6, 2.8, y1, 6.9, white))
        yc0, yc1 = (4.95, 5.2) if s > 0 else (-5.2, -4.95)
        m.add(box_at(-0.3, yc0, 3.9, 0.7, yc1, 6.6, red))
        m.add(box_at(-1.6, yc0, 4.75, 2.0, yc1, 5.75, red))
    # tailgate
    m.add(box_at(-10.4, -2.8, 3.8, -10.0, 2.8, 6.9, white))
    m.add(box_at(-10.65, -0.5, 4.0, -10.4, 0.5, 6.7, red))
    m.add(box_at(-10.65, -1.8, 4.85, -10.4, 1.8, 5.85, red))
    # white canvas canopy over the rear bench (stretcher cover), red cross on top
    for s in (-1, 1):
        m.add(beam((-9.8, s * 4.3, 7.0), (-9.8, s * 4.3, 11.2), 0.6, 0.6, (160, 160, 150)))
    m.add(box_at(-10.3, -4.7, 11.2, -3.2, 4.7, 11.9, white))
    m.add(box_at(-7.4, -2.6, 11.9, -5.8, 2.6, 12.15, red))
    m.add(box_at(-9.2, -0.8, 11.9, -4.0, 0.8, 12.15, red))
    # light bar on the windscreen frame
    m.add(box_at(2.1, -2.6, 11.0, 2.9, 2.6, 11.5, white))
    m.add(box_at(2.1, -2.5, 11.5, 2.9, -1.1, 12.2, (255, 60, 50), emissive=True))
    m.add(box_at(2.1, 1.1, 11.5, 2.9, 2.5, 12.2, (255, 250, 240), emissive=True))
    return m


def _jeep_outpost(P) -> Model:
    """Recon Outpost add-ons (section 34): a tall radio mast with a dish and a
    sensor box on the rear tub, plus camouflage netting over the bench."""
    m = Model()
    m.add(box_at(-10.2, -4.9, 6.0, -3.6, 4.9, 7.0, (150, 134, 92)))        # camo netting
    m.add(box_at(-8.4, -1.4, 6.5, -5.6, 1.4, 9.2, P.dark))                 # sensor box
    m.add(cyl_between((-7.0, 3.2, 6.5), (-7.0, 3.2, 19.0), 0.45, 6, P.metal2))  # mast
    m.add(cyl_between((-7.0, 3.2, 16.6), (-7.0, 3.2, 19.6), 2.6, 10, (205, 205, 196)))  # dish
    m.add(cyl_between((-7.0, -3.2, 6.5), (-7.0, -3.2, 15.0), 0.3, 6, P.metal2))  # whip
    m.add(box_at(-8.0, -0.6, 9.2, -6.0, 0.6, 9.9, (214, 34, 30)))          # red beacon
    return m


def _jeep_mg_post(P) -> Model:
    """The bare swivel post of the jeep's turret once the pintle gun is gone (Mortar Jeep)."""
    t = Model()
    t.add(cylinder(1.4, 0.7, 8, P.gun, z=11.0))
    return t


def _jeep_mortar(P, coal: bool) -> Model:
    """Mortar Jeep add-on (section 75): a baseplate with the tube raised on the rear bed and
    the mortar team's ammunition crate."""
    steel = (168, 172, 166)
    m = Model()
    m.add(cylinder(3.2, 0.8, 10, (96, 100, 96), x=-6.0, y=0.0, z=5.6))
    m.add(cylinder(1.6, 0.6, 8, steel, x=-6.0, y=0.0, z=6.4))
    top = (-6.0 + math.cos(math.radians(68)) * 9.0, 0.0, 6.8 + math.sin(math.radians(68)) * 9.0)
    m.add(cyl_between((-6.0, 0.0, 6.8), top, 1.9, 8, steel))
    m.add(cyl_between((top[0] - 0.4, 0.0, top[2] - 1.0), (top[0] + 0.1, 0.0, top[2] + 0.3),
                      2.5, 8, (60, 64, 60)))
    for sg in (-1, 1):
        m.add(beam((-4.0, 0.0, 12.5), (-1.6, sg * 3.4, 5.8), 0.8, 0.8, steel))
    m.add(box_at(-9.8, 2.2, 5.6, -7.6, 4.2, 7.6, P.main2 if coal else P.rust3))
    m.add(box_at(-9.6, 2.4, 7.6, -7.8, 4.0, 8.0, P.hazard if coal else P.rust))
    return m


def _patrol_jeep(f, P) -> UnitModel:
    """Patrol Jeep: an open, boxy military jeep (flat bonnet, flat fenders,
    fold-up windscreen, roll bar) with a pintle machine gun behind the
    front seats and a rear bench for two soldiers.  Extras: ``riders1`` /
    ``riders2`` (passengers on the bench) and ``medic`` (MedVehicle markings).
    """
    coal = f == "coalition"
    P = _paint(P, f)
    m = Model()
    body = P.main if coal else P.rust
    trim = P.dark if coal else P.rust2
    m.add(box_at(-10.0, -3.6, 2.0, 10.6, 3.6, 3.4, P.gun))                 # chassis
    for x in (6.8, -5.6):
        for y in (-5.6, 5.6):
            m.add(_wheel(x, y, 3.1, 2.4, P))
    # bonnet with a crease and latches, slotted grille and headlights
    m.add(prism_x([(-3.7, 3.4), (3.7, 3.4), (3.7, 6.4), (3.0, 7.0), (-3.0, 7.0), (-3.7, 6.4)],
                  3.0, 10.4, body))
    m.add(prism_x([(-3.6, 3.4), (3.6, 3.4), (3.6, 6.4), (3.0, 6.9), (-3.0, 6.9), (-3.6, 6.4)],
                  10.4, 11.0, mix(body, (255, 255, 255), 0.12)))
    for y in (-1.8, -1.1, -0.4, 0.3, 1.0, 1.7):
        m.add(box_at(10.95, y - 0.17, 3.9, 11.15, y + 0.23, 6.3, P.black, outline=False))
    m.add(_lamps(11.2, (-2.85, 2.85), 5.4, P, 0.85))
    m.add(_cham(11.0, -4.8, 2.4, 11.8, 4.8, 3.6, P.metal2, 0.3))           # bumper
    m.add(box_at(5.4, -1.6, 7.0, 8.6, 1.6, 7.35, (0, 0, 0), team=True))   # team mark
    for s in (-1, 1):                               # fenders bent over the wheels
        ya, yb = sorted((s * 3.8, s * 6.9))
        for x0, x1 in ((3.4, 10.4), (-9.0, -2.2)):
            m.add(prism_y([(x0, 5.2), (x1, 5.0), (x1 - 0.8, 6.4), (x0 + 0.6, 6.6)], ya, yb, body))
    # open tub: floor, sides cut low at the seats, tailgate
    m.add(box_at(-10.0, -4.4, 3.4, 3.0, 4.4, 4.4, trim))
    for s in (-1, 1):
        ya, yb = sorted((s * 3.8, s * 4.6))
        m.add(box_at(-10.0, ya, 3.4, -2.8, yb, 7.0, body))
        m.add(prism_y([(-2.8, 3.4), (3.0, 3.4), (3.0, 7.0), (2.0, 7.0), (0.8, 5.4), (-2.8, 5.4)],
                      ya, yb, body))
    m.add(box_at(-10.0, -4.6, 3.4, -9.2, 4.6, 7.0, body))
    # team stripes along the tub sides (behind the front wheels)
    for s in (-1, 1):
        ya, yb = sorted((s * 4.6, s * 4.85))
        m.add(box_at(-9.6, ya, 6.0, -2.9, yb, 6.8, (0, 0, 0), team=True))
        m.add(cyl_between((-1.8, s * 4.7, 4.3), (1.6, s * 4.7, 4.3), 0.3, 5, P.metal2,
                          outline=False))                                  # shovel / step
    # fold-up windscreen, two panes
    for y in (-3.9, 0.0, 3.9):
        m.add(beam((3.0, y, 7.0), (2.5, y, 11.0), 0.5, 0.5, body, outline=False))
    m.add(beam((2.5, -4.1, 11.0), (2.5, 4.1, 11.0), 0.55, 0.55, body, outline=False))
    for y in (-1.95, 1.95):
        m.add(_glass_panel((2.95, y, 7.2), (2.55, y, 10.7), 3.3, P, 0.3))
    # front seats + driver, rear bench
    for y in (-2.1, 2.1):
        m.add(box_at(-1.6, y - 1.3, 4.4, 0.6, y + 1.3, 5.8, P.black))
        m.add(box_at(-2.0, y - 1.3, 5.8, -1.4, y + 1.3, 8.0, P.black))
    m.add(box_at(-0.8, -3.0, 5.8, 0.8, -1.2, 8.8, P.pants if coal else P.cloth))
    m.add(box_at(-0.3, -2.7, 8.8, 0.9, -1.5, 9.8, P.skin))
    m.add(dome(1.05, 0.95, 6, 1, P.helmet if coal else P.rust3, x=0.2, y=-2.1, z=9.8))
    m.add(beam((1.0, -2.6, 8.2), (2.2, -2.1, 7.9), 0.4, 0.4, P.skin))     # arms on the wheel
    m.add(cyl_between((2.1, -2.1, 7.2), (2.3, -2.1, 8.4), 1.0, 8, P.black))  # steering wheel
    m.add(box_at(-8.8, -3.8, 4.4, -5.2, 3.8, 5.6, P.black))
    m.add(box_at(-9.4, -3.8, 5.6, -8.8, 3.8, 7.6, P.black))
    # roll bar behind the front seats, pintle post for the MG
    for s in (-1, 1):       # team-painted hoop: the jeep's tell from above
        m.add(beam((-3.6, s * 4.2, 7.0), (-3.6, s * 3.6, 11.6), 0.9, 0.9, (0, 0, 0),
                   team=True))
    m.add(beam((-3.6, -3.6, 11.6), (-3.6, 3.6, 11.6), 0.9, 0.9, (0, 0, 0), team=True))
    m.add(cylinder(0.55, 6.6, 6, P.metal, x=-3.6, y=0.0, z=4.4))
    # stowage: jerry cans + spare wheel, whip antenna
    if coal:
        for y in (-3.2, -1.6):
            m.add(box_at(-11.2, y - 0.7, 3.6, -10.0, y + 0.7, 6.4, P.olive))
        m.add(cyl_between((-10.0, 2.2, 5.0), (-11.6, 2.2, 5.0), 2.2, 10, P.tire))
        m.add(cylinder(0.22, 9.0, 4, P.gun, x=-9.2, y=-4.0, z=7.0, fragile=True))
    else:
        m.add(box_at(-11.0, -3.6, 3.4, -10.0, 3.6, 5.8, P.plate))
        for y in (-3.0, 3.0):
            m.add(_spike((11.4, y, 3.1), (14.0, y, 3.1), 0.6, P.metal2))
        m.add(cylinder(0.7, 4.2, 6, P.metal2, x=-8.0, y=3.6, z=7.0))
    # pintle machine gun with a gun shield (turret, pivot on the post)
    t = Model()
    t.add(cylinder(1.4, 0.7, 8, P.gun, z=11.0))
    t.add(box_at(-1.8, -0.9, 11.7, 2.2, 0.9, 13.0, P.metal2))
    t.add(cyl_between((2.2, 0.0, 12.5), (8.6, 0.0, 12.5), 0.6, 6, P.metal))
    t.add(cyl_between((7.2, 0.0, 12.5), (8.9, 0.0, 12.5), 0.8, 6, P.gun))  # flash hider
    t.add(box_at(-0.6, 0.9, 11.4, 1.2, 2.3, 12.6, P.olive if coal else P.dark))  # ammo can
    t.add(box_at(-2.6, -0.3, 12.0, -1.8, 0.3, 12.8, P.dark))               # grips
    shield = P.khaki if coal else P.plate
    t.add(box_at(1.4, -2.3, 11.4, 1.9, 2.3, 14.2, shield))
    t.add(box_at(1.35, -0.5, 12.2, 1.95, 0.5, 13.0, P.black))             # sight slot
    return UnitModel(body=m, turret=t, turret_mount=(-3.6, 0.0), muzzle=(8.9, 12.5),
                     extras={"riders1": _jeep_rider(P, coal, -7.0, -1.9),
                             "riders2": Model([_jeep_rider(P, coal, -7.0, -1.9),
                                               _jeep_rider(P, coal, -7.0, 1.9)]),
                             "medic": _jeep_medic(P),
                             "outpost": _jeep_outpost(P),
                             "mortar": _jeep_mortar(P, coal)},
                     turret_variants={"mortar": _jeep_mg_post(P)},
                     lazy_variants=())


def _cannon_truck(f, P) -> UnitModel:
    coal = f == "coalition"
    P = _paint(P, f)
    m = Model()
    body = P.main if coal else P.rust
    bed = P.main2 if coal else P.plate
    m.add(box_at(-12.0, -3.6, 2.2, 11.8, 3.6, 4.0, P.gun))
    for x in (8.4, -2.8, -9.0):
        for y in (-5.8, 5.8):
            m.add(_wheel(x, y, 3.1, 2.7, P))
    # boat hull: belly, belt line, sloped shoulders; a dusty lower edge
    m.add(_plan([(3.4, -12.2, 11.0, 4.6, (2.0, 1.2), (1.0, 1.0)),
                 (4.8, -12.6, 13.0, 5.4, (3.0, 2.0), (1.2, 1.2))], mix(body, P.dust, 0.45)))
    m.add(_plan([(4.8, -12.6, 13.0, 5.4, (3.0, 2.0), (1.2, 1.2)),
                 (6.6, -12.6, 13.4, 5.8, (3.4, 2.2), (1.4, 1.4)),
                 (9.6, -11.6, 8.4, 4.6, (2.0, 1.4), (1.4, 1.4))], body))
    for s in (-1, 1):                               # wheel arches
        for x in (8.4, -2.8, -9.0):
            m.add(prism_y([(x - 3.5, 5.0), (x - 2.2, 6.7), (x + 2.2, 6.7), (x + 3.5, 5.0)],
                          s * 5.9 - 1.0, s * 5.9 + 1.0, bed))
    # raised crew compartment with armoured windows
    m.add(_plan([(8.4, 3.2, 10.4, 4.4, (1.6, 1.2), (0.4, 0.4)),
                 (11.9, 3.2, 8.4, 3.7, (1.2, 1.0), (0.4, 0.4))], body))
    for y in (-1.7, 1.7):
        m.add(_glass_panel((8.75, y, 11.4), (10.05, y, 9.2), 2.6, P))
    for s in (-1, 1):
        m.add(box_at(5.2, s * 4.15 - 0.2, 9.6, 7.4, s * 4.15 + 0.2, 11.0, P.glass, shine=0.8,
                     outline=False))
    m.add(_plan([(11.9, 3.0, 8.6, 3.9, (1.2, 1.0), (0.4, 0.4)),
                 (12.7, 3.4, 8.0, 3.4, (1.2, 1.0), (0.4, 0.4))], (0, 0, 0), team=True))
    m.add(_lamps(13.4, (-3.0, 3.0), 6.0, P, 0.85))
    m.add(_cham(12.8, -3.4, 3.4, 14.0, 3.4, 4.8, P.metal2, 0.3))
    for s in (-1, 1):                               # team stripes on the sides
        m.add(beam((-7.6, s * 5.75, 7.3), (1.4, s * 5.75, 7.3), 0.4, 1.5, (0, 0, 0), team=True))
    m.add(_grille(-11.0, -2.6, -8.2, 2.6, 9.6, P))
    m.add(_stack(4.0, -4.6, 8.6, 4.6 if coal else 7.0, P, 0.6))
    if not coal:
        m.add(box_at(-12.4, 5.0, 4.5, -7.0, 5.5, 8.5, P.rust3))
        m.add(box_at(-2.0, -6.0, 4.4, 2.6, -5.5, 8.0, P.blue))
        for y in (-3.2, 3.2):
            m.add(_spike((14.0, y, 4.6), (16.6, y, 4.6), 0.6, P.metal2))
    else:
        m.add(_roll(-12.4, -3.6, 3.6, 8.4, 1.1, P.stow))
    # turret
    t = Model()
    tc = P.main if coal else P.rust3
    t.add(cylinder(3.7, 1.0, 12, P.gun, z=9.6))
    if coal:
        t.add(_plan([(10.6, -4.8, 3.9, 3.6, (2.4, 1.6), (1.2, 1.0)),
                     (12.0, -4.8, 4.2, 3.8, (2.4, 1.6), (1.2, 1.0)),
                     (13.8, -3.8, 2.6, 2.8, (1.6, 1.2), (1.0, 0.8))], tc))
    else:
        t.add(_cham(-4.2, -3.4, 10.6, 3.2, 3.4, 13.8, tc, 0.8))
        t.add(beam((3.0, 0.0, 10.6), (4.4, 0.0, 13.4), 0.6, 6.8, P.plate))
    t.add(box_at(-3.4, -2.2, 13.8, -1.2, 2.2, 14.3, (0, 0, 0), team=True))
    t.add(_hatch(0.6, 1.2, 13.8, 1.15, P.main2, P))
    t.add(_roll(-5.4, -2.6, 2.6, 12.0, 0.9, P.stow))
    t.add(_cham(3.4, -1.3, 10.9, 5.8, 1.3, 13.1, P.metal, 0.5))
    t.add(cyl_between((5.6, 0, 12.0), (14.6, 0, 12.0), 0.72, 8, P.gun))
    t.add(cyl_between((8.6, 0, 12.0), (10.6, 0, 12.0), 1.05, 8, P.metal, outline=False))
    t.add(cyl_between((14.4, 0, 12.0), (16.0, 0, 12.0), 1.15, 8, P.gun))
    t.add(cylinder(0.2, 6.0, 4, P.gun, x=-3.8, y=-2.6, z=12.8, fragile=True, outline=False))
    variants = {k: Model([m, _truck_outriggers(P, coal, d)])
                for k, d in (("deploy", 0.5), ("fortified", 1.0))}
    return UnitModel(body=m, turret=t, turret_mount=(-4.0, 0.0), muzzle=(16.0, 12.0),
                     variants=variants, lazy_variants=("deploy",),
                     extras={"trophy": _trophy(P, coal, -10.6, 3.2, 9.6)})


def _truck_outriggers(P, coal: bool, d: float) -> Model:
    """Fortified cannon truck: four stabiliser legs swung out onto pads and a
    recoil spade dug in behind (``d`` = how far deployed, 0..1)."""
    m = Model()
    leg = P.hazard if coal else P.rust3
    pad = P.gun if coal else P.metal
    reach = 4.6 + 6.6 * d
    foot = 4.2 - 3.6 * d
    for x in (6.2, -11.2):
        for s in (-1, 1):
            m.add(beam((x, s * 4.4, 4.8), (x, s * reach, foot + 1.6), 1.8, 1.4, leg))
            m.add(cyl_between((x, s * reach, foot + 2.6), (x, s * reach, foot), 0.9, 6, P.metal2))
            m.add(box_at(x - 2.0, s * reach - 2.0, foot - 0.6, x + 2.0, s * reach + 2.0, foot,
                         pad))
            if not coal:
                m.add(_spike((x, s * reach, foot), (x, s * reach, max(0.0, foot - 0.4)), 0.4,
                             P.metal2))
    # recoil spade at the tail, earth heaped behind it once dug in
    tip = (-15.6 + 0.8 * (1 - d), 0.0, 0.3 + 2.6 * (1 - d))
    m.add(beam((-12.6, 0.0, 3.8), tip, 8.6 if coal else 7.6, 0.8, P.gun if coal else P.rust2))
    if coal:
        m.add(beam((-12.7, 0.0, 3.9), (-13.4, 0.0, 2.9), 8.8, 0.85, P.hazard))
    else:
        for y in (-3.0, 0.0, 3.0):
            m.add(_spike((tip[0], y, tip[2] + 0.4), (tip[0] - 1.6, y, max(0.0, tip[2] - 0.6)),
                         0.5, P.metal2))
    if d >= 1.0:
        m.add(hull([(-15.0, -4.8, 0.0), (-15.0, 4.8, 0.0), (-19.0, -4.0, 0.0),
                    (-19.0, 4.0, 0.0), (-16.0, -3.6, 2.0), (-16.0, 3.6, 2.0)], P.sand))
    return m


def _trophy(P, coal: bool, x: float, y: float, z: float) -> Model:
    """Trophy system: a small rocket-intercept launcher with its radar panels,
    mounted at (x, y, z) of the hull (shown once the upgrade is researched)."""
    t = Model()
    t.add(cylinder(1.5, 0.7, 8, P.gun, z=0.0))
    t.add(box_at(-1.3, -1.1, 0.7, 1.1, 1.1, 2.3, P.dark if coal else P.rust2))
    for yy in (-0.6, 0.6):
        t.add(cyl_between((-0.8, yy, 2.0), (2.0, yy, 3.4), 0.5, 6, P.metal2))
        t.add(cylinder(0.3, 0.2, 6, P.black).rot_y(-1.1).move(2.1, yy, 3.4))
    panel = (70, 78, 74) if coal else P.plate
    for s in (-1, 1):
        t.add(beam((-1.6, s * 1.3, 1.0), (-1.9, s * 1.5, 3.6), 1.8, 0.3, panel))
    t.add(box(0.8, 0.8, 0.5, (120, 255, 140), x=-1.4, z=2.3, emissive=True))
    return t.move(x, y, z)


def _aa_jeep(f, P) -> UnitModel:
    coal = f == "coalition"
    P = _paint(P, f)
    m = Model()
    body = P.main if coal else P.rust
    m.add(box_at(-9.2, -3.4, 2.2, 9.6, 3.4, 3.6, P.gun))
    for x in (6.2, -5.6):
        for y in (-5.8, 5.8):
            m.add(_wheel(x, y, 3.1, 2.6, P))
    # rounded nose and a flat pick-up bed with rails
    m.add(_plan([(3.2, 2.6, 10.4, 4.4, (1.4, 1.4), (0.2, 0.2)),
                 (6.0, 2.6, 10.6, 4.5, (1.4, 1.4), (0.2, 0.2)),
                 (7.0, 2.6, 9.6, 3.9, (1.2, 1.2), (0.2, 0.2))], body))
    m.add(box_at(-9.4, -4.5, 3.6, 2.6, 4.5, 7.0, body))
    m.add(box_at(-9.0, -4.0, 6.95, 2.4, 4.0, 7.1, P.dark, outline=False))
    for s in (-1, 1):
        for x0, x1 in ((2.8, 9.6), (-9.2, -2.0)):   # flared wheel arches
            m.add(prism_y([(x0, 5.0), (x0 + 1.2, 6.7), (x1 - 1.2, 6.7), (x1, 5.0)],
                          s * 5.6 - 1.2, s * 5.6 + 1.2, mix(body, P.dust, 0.35)))
    m.add(box_at(4.2, -2.6, 6.95, 9.0, 2.6, 7.4, (0, 0, 0), team=True))
    m.add(box_at(10.5, -2.6, 3.8, 10.8, 2.6, 6.2, P.gun, outline=False))
    for y in (-1.6, 0.0, 1.6):
        m.add(box_at(10.75, y - 0.25, 4.0, 11.0, y + 0.25, 6.0, P.metal2, outline=False))
    m.add(_lamps(10.7, (-3.4, 3.4), 5.4, P, 0.8))
    m.add(_cham(10.4, -4.7, 2.6, 11.5, 4.7, 3.9, P.metal2, 0.3))
    # windscreen, seat and driver
    for y in (-3.9, 3.9):
        m.add(beam((3.6, y, 7.0), (2.8, y, 10.6), 0.55, 0.55, body, outline=False))
    m.add(beam((2.8, -3.9, 10.6), (2.8, 3.9, 10.6), 0.5, 0.5, body, outline=False))
    m.add(_glass_panel((3.6, 0, 7.1), (2.85, 0, 10.4), 7.2, P, 0.3))
    m.add(_cham(-0.8, -3.4, 7.0, 0.0, -1.0, 9.6, P.dark, 0.3))
    m.add(_loft([(0.8, 7.0, 0.8, 1.0), (0.9, 8.6, 0.9, 1.1), (1.0, 9.6, 0.5, 0.6)], P.cloth, 6,
                -2.2))
    m.add(_loft([(1.1, 9.6, 0.7, 0.7), (1.1, 10.8, 0.7, 0.7)], P.skin, 6, -2.2))
    m.add(dome(1.0, 0.9, 6, 1, P.helmet if coal else P.cloth, x=1.0, y=-2.2, z=10.8))
    if coal:
        m.add(cyl_between((-9.8, 0, 3.8), (-9.8, 0, 6.6), 2.0, 10, P.tire))
        m.add(cylinder(0.25, 7.0, 4, P.gun, x=-8.4, y=4.0, z=7.0, fragile=True))
    else:
        m.add(_stack(-8.6, -3.4, 7.0, 4.0, P))
        m.add(box_at(-9.0, 4.5, 3.4, -1.8, 4.9, 6.6, P.plate))
        for y in (-3.4, 3.4):
            m.add(_spike((11.2, y, 3.3), (13.4, y, 3.4), 0.6, P.metal2))
        m.add(_crate(-8.0, 3.0, 7.0, 2.0, P, P.olive))
    # twin-barrel AA turret with an open gunner's seat and ring sight
    t = Model()
    tc = P.main2 if coal else P.rust3
    t.add(cylinder(3.3, 0.9, 12, P.gun, z=7.0))
    for s in (-1, 1):                               # side plates, sloped
        t.add(prism_y([(-2.8, 7.9), (2.4, 7.9), (1.6, 11.2), (-1.4, 11.6)], s * 2.3 - 0.3,
                      s * 2.3 + 0.3, tc))
        t.add(cyl_between((-0.8, s * 2.7, 9.2), (-0.8, s * 4.3, 9.2), 1.5, 9, P.olive))   # drums
        t.add(cyl_between((-0.4, s * 1.1, 9.2), (3.0, s * 1.1, 10.7), 0.85, 7, P.metal))
        t.add(cyl_between((3.0, s * 1.1, 10.7), (9.0, s * 1.1, 13.6), 0.45, 6, P.gun))
        t.add(cyl_between((8.8, s * 1.1, 13.5), (9.8, s * 1.1, 14.0), 0.72, 6, P.metal2,
                          outline=False))
    t.add(box_at(-2.4, -2.0, 7.9, 0.2, 2.0, 9.0, P.dark))
    t.add(beam((-2.7, 0.0, 9.0), (-2.2, 0.0, 12.0), 0.6, 4.4, (0, 0, 0), team=True))
    if coal:
        t.add(cylinder(0.35, 2.2, 4, P.gun, x=-1.8, y=0, z=11.4))
        t.add(frustum(0.6, 2.0, 0.8, 8, P.metal2, x=-1.8, y=0, z=13.4))
    return UnitModel(body=m, turret=t, turret_mount=(-4.2, 0.0), muzzle=(9.8, 14.0))


def _ifv(f, P) -> UnitModel:
    """Coalition infantry fighting vehicle: a low tracked hull with a sloped
    front, a troop compartment with side firing ports and a rear hatch, a
    turret with a machine cannon and a twin rocket pod (anti-air / anti-armour).
    Only the Coalition builds it; the Raiders model is the same hull."""
    P = _paint(P, "coalition")
    m = Model()
    for yc in (-6.5, 6.5):
        m.add(_track(-12.5, 12.5, yc, 4.0, 5.4, P, 5))
    m.add(box_at(-11.5, -4.5, 2.0, 10.6, 4.5, 5.4, P.dark))              # lower hull
    # upper hull: long glacis, sloped shoulders, a bevelled roof edge
    m.add(prism_y([(-12.0, 5.4), (10.0, 5.4), (12.6, 6.6), (12.2, 7.1), (5.2, 9.0),
                   (-11.6, 9.0), (-12.4, 7.4)], -6.0, 6.0, P.main))
    for s in (-1, 1):
        m.add(prism_x([(s * 6.0, 5.4), (s * 8.9, 5.4), (s * 8.9, 6.6), (s * 6.0, 8.8)], -12.0, 7.6,
                      P.main))
        m.add(prism_y([(7.6, 5.4), (12.2, 5.6), (12.2, 6.3), (7.6, 7.6)],
                      min(s * 6.0, s * 8.9), max(s * 6.0, s * 8.9), mix(P.main, P.dust, 0.3)))
        for x in (-11.6, -6.9, -2.2, 2.5):                               # skirt plates
            m.add(box_at(x, s * 9.35 - 0.2, 3.2, x + 4.3, s * 9.35 + 0.2, 6.2, P.main2))
        for x in (-9.0, -5.4, -1.8):                                     # vision blocks
            m.add(box_at(x - 0.8, s * 6.9 - 0.4, 7.9, x + 0.8, s * 6.9 + 0.4, 8.9, P.glass,
                         shine=0.7, outline=False))
    m.add(_lamps(12.4, (-5.0, 5.0), 7.4, P, 0.8))
    m.add(box_at(7.4, -4.4, 8.0, 9.4, 4.4, 8.6, (0, 0, 0), team=True))   # team mark
    m.add(box_at(-12.9, -4.0, 2.8, -12.2, 4.0, 7.2, P.main2))            # rear ramp
    m.add(_grille(2.6, 2.4, 6.0, 5.4, 8.9, P))                           # engine at the front
    m.add(_hatch(4.4, -3.4, 8.9, 1.2, P.main2, P))                       # driver
    for y in (-2.6, 2.6):                                                # troop hatches
        m.add(_cham(-10.8, y - 2.2, 9.0, -6.6, y + 2.2, 9.6, P.main2, 0.4))
    # turret
    t = Model()
    t.add(cylinder(4.6, 1.0, 12, P.dark, z=8.6))
    t.add(_plan([(9.6, -4.6, 5.2, 4.2, (3.4, 2.2), (1.4, 1.2)),
                 (11.0, -4.8, 5.4, 4.5, (3.4, 2.2), (1.4, 1.2)),
                 (12.8, -3.8, 3.4, 3.4, (2.4, 1.6), (1.2, 1.0))], mix(P.main, P.main2, 0.6)))
    t.add(_hatch(-1.4, 1.5, 12.8, 1.3, P.main2, P))
    t.add(_cham(-0.4, -2.4, 12.8, 1.6, -0.6, 14.2, P.dark, 0.4))         # sight head
    t.add(box_at(1.55, -2.1, 13.1, 1.75, -0.9, 13.9, P.glass, shine=1.0, outline=False))
    t.add(box_at(-3.8, -1.6, 12.8, -2.9, 2.8, 13.3, (0, 0, 0), team=True))
    t.add(_roll(-5.4, -3.0, 3.0, 11.2, 0.9, P.stow))
    # side-mounted rocket launcher: a 2x2 pod on a bracket on the left of the turret
    t.add(box_at(-2.0, -5.2, 10.4, 0.2, -4.3, 12.4, P.dark))              # bracket
    t.add(_cham(-2.4, -8.8, 10.6, 5.6, -5.0, 14.8, P.main2, 0.6))         # launcher box
    t.add(box_at(-0.2, -8.9, 10.7, 0.5, -4.9, 14.6, P.dark, outline=False))
    for yy, zz in ((-7.8, 11.8), (-6.0, 11.8), (-7.8, 13.6), (-6.0, 13.6)):
        t.add(cyl_between((5.5, yy, zz), (5.9, yy, zz), 0.8, 8, P.black, outline=False))
        t.add(cyl_between((5.9, yy, zz), (7.0, yy, zz), 0.55, 7, (222, 92, 56), r1=0.15,
                          outline=False))                                 # warheads
    t.add(box_at(-2.8, -8.4, 11.0, -2.4, -5.4, 14.4, P.hazard))           # blast plate
    # the cannon: an autocannon with a sleeve and a slotted muzzle brake
    t.add(_cham(4.0, -1.6, 9.9, 6.6, 1.6, 12.4, P.metal, 0.5))            # gun mantlet
    t.add(cyl_between((6.4, 0, 11.2), (11.6, 0, 11.2), 0.95, 8, P.metal))
    t.add(cyl_between((11.6, 0, 11.2), (15.4, 0, 11.2), 0.6, 8, P.gun))
    t.add(cyl_between((15.4, 0, 11.2), (17.0, 0, 11.2), 1.0, 8, P.gun))
    t.add(_cham(0.6, 4.3, 10.0, 4.2, 5.6, 12.0, P.stow, 0.3))             # ammo bin
    return UnitModel(body=m, turret=t, turret_mount=(-0.5, 0.0), muzzle=(17.0, 11.2))


def _heavy(f, P) -> UnitModel:
    coal = f == "coalition"
    P = _paint(P, f)
    m = Model()
    if coal:
        for yc in (-7.3, 7.3):
            m.add(_track(-14.5, 14.5, yc, 4.8, 6.0, P, 6))
        m.add(box_at(-13.5, -4.9, 2.0, 12.6, 4.9, 6.0, P.dark))
        # low wide hull: long glacis, sponsons, rear deck a step higher
        m.add(prism_y([(-14.2, 6.0), (12.4, 6.0), (15.4, 7.0), (15.0, 7.6), (7.0, 9.8),
                       (-13.4, 9.8), (-14.6, 8.4)], -7.0, 7.0, P.main))
        for s in (-1, 1):
            y0, y1 = sorted((s * 7.0, s * 10.0))
            m.add(prism_y([(-14.0, 6.0), (14.2, 6.0), (14.8, 7.0), (7.0, 9.2), (-13.6, 9.2)],
                          y0, y1, P.main))
            for i, x in enumerate((-13.6, -8.2, -2.8, 2.6, 8.0)):        # skirt armour
                m.add(prism_y([(x, 3.4), (x + 5.0, 3.4), (x + 5.0, 7.0), (x, 7.0)],
                              s * 10.6 - 0.25, s * 10.6 + 0.25,
                              mix(P.main2, P.dust, 0.5 if i % 2 else 0.2)))
            m.add(_cham(-12.8, s * 8.5 - 1.3, 9.2, -5.4, s * 8.5 + 1.3, 10.8, P.stow, 0.4))
        for y in (-3.6, 3.6):                                            # engine deck
            m.add(_grille(-13.0, y - 2.4, -9.4, y + 2.4, 9.8, P))
        m.add(_hatch(7.0, 0.0, 9.4, 1.4, P.main2, P))                    # driver
        m.add(_lamps(14.4, (-6.0, 6.0), 8.2, P, 0.9))
        for s in (-1, 1):                                                # team marks, tow hooks
            m.add(box_at(8.4, s * 7.4 - 1.9, 9.0, 10.6, s * 7.4 + 1.9, 9.6, (0, 0, 0), team=True))
            m.add(box_at(14.6, s * 3.6 - 0.5, 5.4, 15.8, s * 3.6 + 0.5, 6.4, P.metal2,
                         outline=False))
        # turret: arrow-shaped cheeks, bustle rack with stowage
        t = Model()
        t.add(cylinder(5.6, 0.8, 14, P.dark, z=9.8))
        t.add(_plan([(10.6, -7.0, 7.0, 6.0, (6.4, 3.2), (1.6, 1.2)),
                     (11.8, -7.4, 7.6, 6.5, (6.8, 3.6), (1.6, 1.2)),
                     (14.6, -6.4, 4.4, 5.2, (4.6, 2.6), (1.4, 1.0))], mix(P.main, P.main2, 0.6)))
        t.add(_cham(-9.6, -5.0, 11.4, -7.2, 5.0, 13.6, P.stow, 0.5))
        for y in (-3.4, 0.0, 3.4):
            t.add(box_at(-9.85, y - 0.25, 11.2, -9.6, y + 0.25, 13.8, P.gun, outline=False))
        t.add(box_at(-6.0, -3.8, 14.6, -3.6, 3.8, 15.1, (0, 0, 0), team=True))
        t.add(_hatch(-1.2, 2.6, 14.6, 1.6, P.main2, P))                  # commander
        t.add(_hatch(-1.2, -2.4, 14.6, 1.3, P.main2, P))                 # loader
        t.add(cyl_between((-0.6, -2.4, 16.6), (3.4, -2.4, 16.8), 0.35, 6, P.gun, outline=False))
        t.add(box_at(-1.4, -2.8, 15.5, 0.4, -2.0, 17.0, P.metal, outline=False))     # roof MG
        t.add(_cham(2.2, 1.6, 14.4, 4.0, 3.4, 15.8, P.dark, 0.4))        # gunner's sight
        t.add(box_at(3.95, 1.9, 14.7, 4.15, 3.1, 15.5, P.glass, shine=1.0, outline=False))
        for s in (-1, 1):                                                # smoke dischargers
            for k in (0.0, 1.1):
                t.add(cyl_between((2.4 - k, s * (5.6 + k * 0.3), 13.0),
                                  (3.4 - k, s * (6.4 + k * 0.3), 14.2), 0.42, 6, P.gun,
                                  outline=False))
        t.add(_cham(6.0, -1.9, 10.9, 9.0, 1.9, 13.7, P.metal, 0.6))      # mantlet
        t.add(cyl_between((8.8, 0, 12.4), (14.6, 0, 12.4), 1.1, 9, P.metal))        # sleeve
        t.add(cyl_between((14.6, 0, 12.4), (16.8, 0, 12.4), 1.45, 9, P.gun))        # evacuator
        t.add(cyl_between((16.8, 0, 12.4), (22.4, 0, 12.4), 0.85, 9, P.gun))
        t.add(cyl_between((22.2, 0, 12.4), (23.6, 0, 12.4), 1.15, 9, P.gun))
        t.add(cylinder(0.22, 8.0, 4, P.gun, x=-5.8, y=-4.4, z=14.2, fragile=True, outline=False))
        variants = {k: Model([m, _tank_dug_in(P, True, d)])
                    for k, d in (("deploy", 0.5), ("fortified", 1.0))}
        return UnitModel(body=m, turret=t, turret_mount=(-1.0, 0.0), muzzle=(23.6, 12.4),
                         variants=variants, lazy_variants=("deploy",),
                         extras={"trophy": _trophy(P, True, -11.6, 6.6, 10.6)})
    # raiders scrap crawler: a hull welded from odd plates round a mining crawler
    for yc in (-7.3, 7.3):
        m.add(_track(-14.5, 14.0, yc, 5.0, 6.4, P, 5))
    m.add(box_at(-13.5, -4.8, 2.0, 12.6, 4.8, 6.4, P.rust2))
    m.add(prism_y([(-14.0, 6.4), (11.6, 6.4), (8.4, 10.0), (-13.0, 10.0)], -7.0, 7.0, P.rust))
    for s in (-1, 1):                               # side plates of different steel, overlapping
        cols = (P.rust3, P.blue, P.rust) if s < 0 else (P.plate, P.rust, P.rust3)
        for (x0, x1), col, z1 in zip(((-14.2, -6.4), (-6.2, 1.6), (1.8, 10.0)), cols,
                                     (9.4, 8.8, 9.8)):
            m.add(prism_x([(s * 7.0, 6.4), (s * 10.4, 6.4), (s * 10.4, z1 - 1.4),
                           (s * 9.0, z1), (s * 7.0, z1)], x0, x1, col))
            m.add(box_at(x0 + 0.4, s * 10.75 - 0.25, 3.4, x1 - 0.6, s * 10.75 + 0.25, 6.6,
                         mix(col, P.dust, 0.4)))
            for x in (x0 + 1.0, x1 - 1.2):          # rivets
                m.add(box(0.6, 0.6, 0.35, P.gun, x=x, y=s * 8.4, z=z1, outline=False))
    # plough-shaped nose with a slotted grate
    m.add(prism_y([(11.6, 5.4), (15.6, 6.0), (14.6, 7.6), (8.4, 10.0)], -10.2, 10.2, P.plate))
    for y in (-7.8, -3.9, 0.0, 3.9, 7.8):
        m.add(beam((14.9, y, 8.0), (8.9, y, 10.35), 0.7, 0.55, P.rust2, outline=False))
    for y in (-8.5, -3.0, 3.0, 8.5):
        m.add(_spike((14.6, y, 6.6), (18.2, y, 6.9), 0.8, P.metal2))
    m.add(_lamps(13.0, (-5.9, 5.9), 9.0, P, 1.0))
    m.add(_grille(-12.6, -4.6, -8.2, 4.6, 10.0, P, 4))
    for y in (-6.5, 6.5):
        m.add(_stack(-12.0, y, 9.4, 9.0, P, 0.95))
    for s in (-1, 1):
        m.add(box_at(4.6, s * 8.2 - 1.9, 9.8, 8.6, s * 8.2 + 1.9, 10.5, (0, 0, 0), team=True))
    m.add(cylinder(2.3, 1.2, 10, P.tire, x=-4.6, y=8.0, z=8.8))           # spare tyre, chain, crate
    m.add(cylinder(1.1, 0.2, 8, P.gun, x=-4.6, y=8.0, z=10.0, outline=False))
    m.add(_crate(-10.6, -8.2, 9.4, 2.4, P))
    t = Model()
    t.add(cylinder(4.7, 1.0, 12, P.gun, z=10.0))
    t.add(_plan([(11.0, -5.2, 4.4, 3.0, (1.2, 1.0), (0.8, 0.8)),
                 (15.4, -4.6, 3.0, 2.7, (1.0, 0.8), (0.8, 0.8))], P.rust3))
    t.add(beam((4.5, 0.0, 11.0), (4.0, 0.0, 14.8), 0.5, 5.0, P.plate))
    t.add(box_at(4.3, -1.4, 13.2, 4.7, 1.4, 13.9, P.black, outline=False))           # slit
    t.add(_hatch(-1.6, 0.0, 15.4, 1.5, P.metal2, P))
    for s in (-1, 1):                               # rocket boxes with a scrap lid
        y0, y1 = (3.0, 7.6) if s > 0 else (-7.6, -3.0)
        t.add(_cham(-4.4, y0, 11.4, 5.0, y1, 16.0, (0, 0, 0), 0.5, team=True))
        t.add(box_at(-3.6, y0 + 0.7, 16.0, 3.8, y1 - 0.7, 16.5, P.rust2 if s > 0 else P.blue))
        for x in (-2.8, 2.4):                       # straps
            t.add(box_at(x, y0 - 0.1, 11.3, x + 0.7, y1 + 0.1, 15.6, P.gun, outline=False))
        for yy in (y0 + 1.25, y1 - 1.25):
            for zz in (12.7, 14.7):
                t.add(cyl_between((4.9, yy, zz), (5.3, yy, zz), 0.9, 8, P.black, outline=False))
                t.add(cyl_between((5.3, yy, zz), (6.0, yy, zz), 0.55, 6, (222, 150, 62), r1=0.15,
                                  outline=False))
    variants = {k: Model([m, _tank_dug_in(P, False, d)])
                for k, d in (("deploy", 0.5), ("fortified", 1.0))}
    return UnitModel(body=m, turret=t, turret_mount=(-2.0, 0.0), muzzle=(6.0, 14.0),
                     variants=variants, lazy_variants=("deploy",),
                     extras={"trophy": _trophy(P, False, -10.4, 0.0, 10.0),
                             "plates": _crawler_blade(P)})


def _crawler_blade(P) -> Model:
    """The dozer blade welded to the front of a Raiders Scrap Crawler (upgrade
    "Dozer Blade", ``Unit.plated``): a bright steel blade on two push arms
    with a row of welded teeth."""
    m = Model()
    steel = _ARMOUR_STEEL
    for s in (-1, 1):
        m.add(beam((11.0, s * 7.2, 3.6), (16.0, s * 7.8, 3.2), 1.3, 1.5, P.gun))
    m.add(prism_y([(15.6, 0.4), (17.6, 0.4), (17.0, 5.4), (15.6, 6.0)], -10.4, 10.4, steel))
    m.add(prism_y([(15.6, 6.0), (17.0, 5.4), (18.0, 8.6), (16.6, 9.0)], -10.4, 10.4, steel))
    for y in (-8.5, -4.2, 0.0, 4.2, 8.5):
        m.add(_spike((17.8, y, 1.0), (19.8, y, 1.2), 0.7, P.metal2))
    return m


def _tank_dug_in(P, coal: bool, d: float) -> Model:
    """Fortified heavy: hydraulic spades driven into the ground at the rear
    corners and (``d`` = 1) a dug-in berm in front - sandbags on an earth
    wall (Coalition) or a scrap plough with tyres (Raiders)."""
    m = Model()
    col = P.hazard if coal else P.rust3
    for s in (-1, 1):
        y = s * (10.4 if coal else 10.6)
        tip = (-15.6 - 1.0 * d, y + s * 2.6 * d, 4.4 - 4.1 * d)
        m.add(beam((-12.4, s * 9.6, 5.6), tip, 1.2, 1.2, P.gun))
        m.add(beam(tip, (tip[0] - 0.4, tip[1], tip[2] + 2.4), 3.6, 0.7, col))
    if coal:
        lip = 0.4 + 1.4 * (1 - d)
        m.add(prism_y([(14.6, lip + 4.6), (15.6, lip + 4.4), (16.4, lip), (15.0, lip)],
                      -9.8, 9.8, P.main2))                       # dozer blade lowered
        m.add(prism_y([(15.8, lip + 0.2), (16.6, lip), (16.6, lip + 0.6), (15.8, lip + 0.9)],
                      -9.9, 9.9, P.hazard))
        if d >= 1.0:
            m.add(hull([(16.0, -11.5, 0.0), (16.0, 11.5, 0.0), (21.0, -10.0, 0.0),
                        (21.0, 10.0, 0.0), (17.2, -10.0, 4.0), (17.2, 10.0, 4.0)], P.sand))
            for bag in _sandbags(17.6, -9.5, 17.6, 9.5, P, layers=1, size=4.2):
                m.add(bag.move(0.0, 0.0, 3.8))
    else:
        lip = 0.3 + 1.8 * (1 - d)
        m.add(prism_y([(14.2, lip + 6.2), (15.4, lip + 6.0), (17.4, lip), (15.4, lip)],
                      -10.6, 10.6, P.rust2))                     # scrap plough
        for y in (-7.0, -2.3, 2.3, 7.0):
            m.add(_spike((16.8, y, lip + 1.0), (19.6, y, max(0.0, lip - 0.4)), 0.7, P.metal2))
        if d >= 1.0:
            for y in (-7.5, 7.5):
                m.add(cylinder(3.2, 2.0, 10, P.tire, x=19.8, y=y))
                m.add(cylinder(3.2, 2.0, 10, P.tire, x=19.8, y=y, z=2.0))
                m.add(cylinder(1.6, 0.2, 8, (24, 22, 20), x=19.8, y=y, z=4.0))
            m.add(hull([(17.0, -4.6, 0.0), (17.0, 4.6, 0.0), (21.0, -4.0, 0.0),
                        (21.0, 4.0, 0.0), (18.0, -3.6, 2.6), (18.0, 3.6, 2.6)], P.sand))
    return m


#: fresh, sun-bleached paint for the aircraft (section 106)
_AIRCRAFT_PAINT = {
    "coalition": dict(main=(132, 142, 90), main2=(158, 162, 112), dark=(98, 106, 68),
                      metal=(116, 122, 124), metal2=(164, 168, 166), gun=(74, 76, 78),
                      plate=(150, 154, 138), glass=(104, 158, 190), skin_=(150, 156, 136)),
    "raiders": dict(main=(178, 100, 58), main2=(150, 114, 78), dark=(108, 70, 48),
                    rust=(188, 100, 56), rust2=(146, 84, 52), rust3=(210, 140, 78),
                    metal=(132, 124, 112), metal2=(172, 162, 142), gun=(76, 70, 66),
                    plate=(166, 156, 132), glass=(138, 172, 144), skin_=(168, 158, 136),
                    blue=(104, 126, 142)),
}


def _air_paint(P, f: str) -> SimpleNamespace:
    """The palette with the aircraft's own colours."""
    q = SimpleNamespace(**vars(P))
    vars(q).update(_AIRCRAFT_PAINT[f])
    return q


def _tube(secs, color, n: int = 10, **kw) -> Part:
    """A rounded fuselage piece along x: cross-sections ``(x, half width, z0, z1)`` with x
    ascending."""
    v = []
    for x, hw, z0, z1 in secs:
        zc, h = (z0 + z1) / 2.0, (z1 - z0) / 2.0
        for i in range(n):
            a = math.tau * (i + 0.5) / n
            c, s = math.cos(a), math.sin(a)
            v.append((x, hw * math.copysign(abs(c) ** 0.8, c), zc + h * math.copysign(abs(s) ** 0.8, s)))
    f = [tuple(range(n)), tuple(range(len(v) - n, len(v)))]
    f += [(k * n + i, k * n + (i + 1) % n, k * n + n + (i + 1) % n, k * n + n + i)
          for k in range(len(secs) - 1) for i in range(n)]
    return Part(v, f, color, **kw)


def _skids(m: Model, P, y: float, x0: float, x1: float, feet, yb: float, zb: float, r=0.42) -> None:
    """Landing skids with upturned toes and curved cross tubes."""
    for s in (-1, 1):
        m.add(cyl_between((x0, s * y, 0.5), (x1, s * y, 0.5), r, 6, P.metal, outline=False))
        m.add(cyl_between((x1, s * y, 0.5), (x1 + 1.6, s * y, 1.6), r, 6, P.metal, outline=False))
        for x in feet:
            m.add(cyl_between((x, s * y, 0.7), (x, s * yb, zb), r * 0.8, 5, P.gun, outline=False))


def _light_heli(f, P) -> UnitModel:
    """The Hawk (Coalition: a heavy, armoured attack helicopter with a stepped two-seat
    cockpit, two big turbines, wheels and missiles under its stub wings) and the Vulture (Raiders: a welded cabin, a bare engine block, a truss tail)."""
    coal = f == "coalition"
    P = _air_paint(P, f)
    m = Model()
    zt = 6.8     # shoulder of the lower fuselage: the canopy and the engines sit on it
    seam = mix(P.main if coal else P.rust, (24, 24, 24), 0.42)
    if coal:
        # broad armoured hull in three bays: snout, crew tub, engine bay
        k1 = (0.1, 0.1)
        m.add(_plan([(2.4, 7.6, 11.6, 3.0, (1.6, 1.6), k1), (4.2, 7.6, 14.2, 3.9, (3.0, 2.4), k1),
                     (6.0, 7.6, 13.6, 3.7, (3.0, 2.3), k1), (zt, 7.6, 12.6, 3.2, (2.6, 2.0), k1)],
                    P.main))
        m.add(_plan([(1.7, -1.0, 7.6, 3.9, k1, k1), (3.4, -1.0, 7.6, 4.9, k1, k1),
                     (5.8, -1.0, 7.6, 4.9, k1, k1), (zt, -1.0, 7.6, 4.3, k1, k1)], P.main2))
        m.add(_plan([(2.2, -6.6, -1.0, 3.6, k1, (1.6, 1.2)), (3.8, -8.4, -1.0, 4.7, k1, (2.4, 2.0)),
                     (5.8, -8.4, -1.0, 4.7, k1, (2.4, 2.0)), (zt, -8.0, -1.0, 4.1, k1, (2.2, 1.8))],
                    P.main))
        # stepped tandem cockpit: gunner in front, pilot above and behind, armoured sills
        m.add(_plan([(zt, 7.3, 12.0, 2.7, (2.2, 1.6), k1), (8.9, 7.3, 10.2, 1.9, (1.4, 1.0), k1)],
                    P.glass, shine=1.0))
        m.add(_plan([(zt, 2.4, 7.2, 3.3, (0.6, 0.6), k1), (8.6, 2.4, 7.2, 3.1, (0.6, 0.6), k1)],
                    P.main))
        m.add(_plan([(8.6, 2.6, 7.4, 2.8, (1.6, 1.2), k1), (10.8, 2.6, 5.4, 1.9, (0.9, 0.7), k1)],
                    P.glass, shine=1.0))
        m.add(box_at(2.6, -1.6, 10.8, 5.0, 1.6, 11.3, P.main2))
        for s in (-1, 1):
            m.add(beam((11.8, s * 1.0, 7.1), (9.9, s * 0.8, 9.0), 0.4, 0.4, P.dark, outline=False))
            m.add(beam((7.3, s * 1.4, 8.8), (5.4, s * 1.1, 10.9), 0.4, 0.4, P.dark, outline=False))
        # engine deck with a broad mast fairing, two big turbines hung outside it
        m.add(_plan([(zt, -7.4, 2.2, 2.6, k1, (1.4, 1.0)), (9.6, -6.4, 2.2, 2.2, k1, (1.6, 1.0)),
                     (10.8, -3.6, 1.8, 1.6, (0.4, 0.4), (1.0, 0.6))], P.main2))
        m.add(_grille(-5.6, -1.0, -3.8, 1.0, 10.2, P, 2))
        for s in (-1, 1):
            m.add(cyl_between((-6.4, s * 4.4, 8.7), (0.8, s * 4.4, 8.7), 1.8, 10, P.main,
                              outline=False))
            m.add(cyl_between((-3.4, s * 4.4, 8.7), (-2.9, s * 4.4, 8.7), 1.88, 10, seam,
                              outline=False))
            m.add(cyl_between((0.8, s * 4.4, 8.7), (2.0, s * 4.4, 8.7), 1.8, 10, P.metal2, r1=1.5))
            m.add(cyl_between((2.0, s * 4.4, 8.7), (2.2, s * 4.4, 8.7), 1.1, 8, P.black,
                              outline=False))
            m.add(cyl_between((-8.6, s * 5.0, 9.0), (-6.4, s * 4.4, 8.7), 1.25, 8, P.gun, r1=1.6))
        # thick tail boom, team band, stabilator, broad swept fin, tail rotor
        m.add(_tube([(-13.0, 2.0, 5.8, 9.3), (-7.8, 2.9, 4.0, 9.2)], P.main, 10, outline=False))
        m.add(_tube([(-15.8, 1.75, 6.4, 9.4), (-13.0, 2.1, 5.7, 9.4)], (0, 0, 0), 10, team=True))
        m.add(_tube([(-22.4, 1.1, 7.6, 9.4), (-15.8, 1.7, 6.4, 9.3)], P.main, 10, outline=False))
        for s in (-1, 1):
            m.add(prism_z([(-18.0, s * 1.4), (-18.8, s * 6.2), (-21.4, s * 6.2),
                           (-21.6, s * 1.2)], 7.8, 8.5, P.main2))
        m.add(prism_y([(-19.4, 9.4), (-23.4, 8.0), (-25.4, 14.6), (-22.8, 14.6)], -0.6, 0.6,
                      (0, 0, 0), team=True))
        m.add(cyl_between((-23.4, 0.7, 11.4), (-23.4, 1.2, 11.4), 0.9, 6, P.gun, outline=False))
        for a in (0.5, 0.5 + math.pi / 2):
            dx, dz = 3.0 * math.cos(a), 3.0 * math.sin(a)
            m.add(beam((-23.4 - dx, 1.3, 11.4 - dz), (-23.4 + dx, 1.3, 11.4 + dz), 0.7, 0.25,
                       P.metal2, outline=False))
        # rotor mast with a heavy hub
        m.add(cylinder(1.1, 1.4, 8, P.metal, x=1.0, z=10.8))
        m.add(cylinder(2.1, 1.0, 10, P.gun, x=1.0, z=12.0))
        m.add(cylinder(1.0, 0.5, 8, P.metal2, x=1.0, z=13.0, outline=False))
        # what tank destroyer mode takes off: the chin gun and the four air-to-air missiles
        chin = Model()
        chin.add(cylinder(1.8, 1.3, 8, P.gun, x=9.2, z=1.0))
        chin.add(cyl_between((10.2, 0, 1.7), (13.6, 0, 1.7), 0.55, 6, P.metal, outline=False))
        chin.add(cyl_between((13.0, 0, 1.7), (14.2, 0, 1.7), 0.8, 6, P.gun, outline=False))
        # sensor turret on the snout, armour plates, stencils, stub wings with end rails
        m.add(cyl_between((13.6, 0, 5.0), (14.8, 0, 5.0), 1.2, 8, P.gun))
        m.add(cyl_between((14.8, 0, 5.0), (15.0, 0, 5.0), 0.8, 8, P.glass, shine=1.0,
                          outline=False))
        for s in (-1, 1):
            m.add(box_at(2.6, s * 4.95 - 0.15, 3.5, 7.0, s * 4.95 + 0.15, 5.8, P.main,
                         outline=False))                                     # crew armour
            m.add(box_at(-0.2, s * 4.95 - 0.1, 5.0, 1.8, s * 4.95 + 0.1, 5.6, P.hazard,
                         outline=False))
            m.add(prism_z([(3.4, s * 5.1), (2.6, s * 9.0), (-1.2, s * 9.0), (-2.0, s * 5.1)],
                          5.2, 6.0, P.main2))
            m.add(box_at(-1.4, s * 9.2 - 0.4, 4.9, 2.8, s * 9.2 + 0.4, 6.3, P.dark))
            for y in (6.4, 8.4):
                chin.add(cyl_between((-2.4, s * y, 4.2), (4.0, s * y, 4.2), 0.55, 6, P.white,
                                     outline=False))
                chin.add(cyl_between((4.0, s * y, 4.2), (5.2, s * y, 4.2), 0.55, 6, P.red, r1=0.15,
                                     outline=False))
                chin.add(box_at(-2.4, s * y - 1.0, 4.1, -1.2, s * y + 1.0, 4.3, P.metal2,
                                outline=False))
            # main wheels on splayed legs
            m.add(cyl_between((4.4, s * 4.2, 3.2), (4.0, s * 5.8, 1.5), 0.6, 6, P.metal,
                              outline=False))
            m.add(cyl_between((4.0, s * 5.4, 1.5), (4.0, s * 6.6, 1.5), 1.5, 9, P.tire))
        m.add(cyl_between((-17.6, 0, 1.4), (-16.8, 0, 6.8), 0.45, 6, P.metal, outline=False))
        m.add(cyl_between((-17.6, -0.5, 1.1), (-17.6, 0.5, 1.1), 1.1, 8, P.tire))
        return UnitModel(body=Model([m, chin]), rotor=(1.0, 0.0, 13.4, 17.0, 4),
                         muzzle=(14.0, 2.0),
                         variants={"td": Model([m, _td_pods(P, 0.5, 7.4, 3.4)])},
                         extras={"scanner": _scanner_pod(P, True, 0.5, -5.2, 5.0)})
    rng = random.Random(6106)
    # lower cabin welded from plates of three colours
    m.add(_plan([(2.0, 4.0, 10.8, 2.8, (1.6, 1.2), (0.1, 0.1)),
                 (4.2, 4.0, 12.6, 3.9, (2.6, 2.0), (0.1, 0.1)),
                 (zt, 4.0, 12.8, 3.9, (3.4, 2.2), (0.1, 0.1))], P.rust))
    m.add(_plan([(2.0, -2.0, 4.0, 3.2, (0.1, 0.1), (0.1, 0.1)),
                 (4.0, -2.0, 4.0, 4.0, (0.1, 0.1), (0.1, 0.1)),
                 (zt, -2.0, 4.0, 4.0, (0.1, 0.1), (0.1, 0.1))], P.skin_))
    m.add(_plan([(2.8, -6.0, -2.0, 2.4, (0.1, 0.1), (1.0, 0.8)),
                 (4.4, -6.8, -2.0, 3.6, (0.1, 0.1), (1.4, 1.2)),
                 (zt, -6.8, -2.0, 3.6, (0.1, 0.1), (1.4, 1.2))], P.rust2))
    for s in (-1, 1):                    # patch, rivets, a painted fang mouth
        m.add(box_at(-1.4, s * 4.0 - 0.12, 3.6, 1.0, s * 4.0 + 0.12, 5.8, P.blue if s > 0
                     else P.rust3, outline=False))
        m.add(hull([(6.4, s * 4.0, 3.0), (10.2, s * 3.5, 3.4), (10.2, s * 3.75, 4.6),
                    (6.4, s * 4.1, 4.2)], (150, 34, 28), outline=False))
        for k in range(3):
            m.add(box_at(6.9 + k * 1.1, s * 4.05 - 0.14, 3.7, 7.4 + k * 1.1, s * 4.05 + 0.14, 4.4,
                         P.bone, outline=False))
    # canopy: a greenhouse of odd panes
    m.add(_plan([(zt, 3.4, 12.4, 3.6, (3.2, 2.0), (0.2, 0.2)),
                 (8.6, 3.4, 11.2, 3.3, (2.8, 1.8), (0.2, 0.2)),
                 (10.2, 3.8, 8.6, 2.3, (1.4, 0.9), (0.2, 0.2))], P.glass, shine=0.9))
    for s in (-1, 1):
        m.add(beam((12.2, s * 0.9, 7.0), (8.6, s * 0.7, 10.3), 0.45, 0.45, P.rust2, outline=False))
        m.add(beam((7.4, s * 3.65, zt), (6.4, s * 2.3, 10.3), 0.45, 0.45, P.rust2, outline=False))
    m.add(box_at(3.8, -2.2, 10.2, 7.0, 2.2, 10.7, P.rust3))
    # the bare engine: block, cooling fins, team cowl, stacks, belt drums
    m.add(_cham(-5.8, -2.8, zt, 3.0, 2.8, 9.0, P.gun, 0.5))
    m.add(_cham(-4.0, -3.2, 9.0, 0.4, 3.2, 10.2, (0, 0, 0), 0.6, team=True))
    for k in range(4):
        m.add(box_at(-3.8 + k * 1.1, -3.4, 7.2, -3.3 + k * 1.1, 3.4, 8.7, P.metal2, outline=False))
    for y in (-1.5, 1.5):
        m.add(_stack(-5.0, y, 9.0, 3.8, P, 0.7))
        m.add(cyl_between((1.4, y - 0.8, 9.9), (1.4, y + 0.8, 9.9), 0.8, 7, P.rust3, outline=False))
    m.add(_barrel(-4.6, -3.9, 4.0, P, P.olive, r=0.9, h=2.4))
    # truss tail boom with diagonals, a scrap fin, tail rotor
    rails = [((-1.7, 4.8), (-0.5, 7.0)), ((1.7, 4.8), (0.5, 7.0)), ((0.0, 9.0), (0.0, 8.6))]

    def on(i, t):
        (ya, za), (yb, zb) = rails[i]
        return (-6.6 - 14.6 * t, ya + (yb - ya) * t, za + (zb - za) * t)
    for i in range(3):
        m.add(beam(on(i, 0.0), on(i, 1.0), 0.6, 0.6, P.rust3, outline=False))
    for k in range(5):
        a, b = k / 5.0, (k + 1) / 5.0
        for i in (0, 1):
            m.add(beam(on(i, a), on(2, b), 0.32, 0.32, P.metal, outline=False))
        m.add(beam(on(0, b), on(1, b), 0.32, 0.32, P.metal, outline=False))
    m.add(prism_y([(-20.4, 7.0), (-23.0, 5.8), (-24.0, 13.6), (-21.6, 12.4)], -0.4, 0.4,
                  (0, 0, 0), team=True))
    m.add(box_at(-20.4, -3.6, 8.7, -18.4, 3.6, 9.1, _rusty(rng, P.rust)))
    m.add(cyl_between((-22.2, 0.5, 10.4), (-22.2, 0.9, 10.4), 0.7, 6, P.gun, outline=False))
    m.add(beam((-24.8, 1.0, 9.4), (-19.6, 1.0, 11.4), 0.6, 0.2, P.metal2, outline=False))
    m.add(cylinder(0.9, 2.2, 6, P.metal, x=0.0, z=10.2))
    m.add(cylinder(1.5, 1.0, 8, P.gun, x=0.0, z=12.4))
    chin = Model()                       # the chin gun (gone in tank destroyer mode)
    chin.add(box_at(8.0, -1.1, 0.8, 10.6, 1.1, 2.0, P.gun))
    chin.add(cyl_between((10.6, 0, 1.6), (14.6, 0, 1.6), 0.45, 6, P.metal, outline=False))
    for y in (-1.2, 1.2):
        m.add(_spike((12.8, y, 5.2), (15.6, y, 5.2), 0.5, P.bone))
    _skids(m, P, 4.7, -5.4, 8.6, (-3.0, 6.0), 3.2, 2.4, r=0.5)
    return UnitModel(body=Model([m, chin]), rotor=(0.0, 0.0, 13.6, 15.5, 2), muzzle=(14.6, 1.7),
                     extras={"scanner": _scanner_pod(P, False, 1.0, -5.6, 5.4)})


def _td_pods(P, x: float, y: float, z: float) -> Model:
    """The Hawk's tank rockets (tank destroyer mode, section 33): a
    fat rocket pod on a pylon at each side, red-tipped rockets sticking out."""
    m = Model()
    for s in (-1, 1):
        yy = s * y
        m.add(box_at(x - 1.0, min(s * 3.6, yy), z + 0.6, x + 1.0, max(s * 3.6, yy), z + 1.2,
                     P.dark))                                                       # pylon arm
        m.add(cyl_between((x - 5.0, yy, z), (x + 5.0, yy, z), 1.9, 8, P.gun))         # pod
        m.add(cyl_between((x - 5.4, yy, z), (x - 5.0, yy, z), 1.5, 8, P.dark))
        for dy, dz in ((-0.8, 0.7), (0.8, 0.7), (-0.8, -0.7), (0.8, -0.7)):
            m.add(cyl_between((x + 5.0, yy + dy, z + dz), (x + 7.0, yy + dy, z + dz),
                              0.55, 6, (214, 58, 40)))                              # warheads
    return m


def _scanner_pod(P, coal: bool, x: float, y: float, z: float) -> Model:
    """Recon scanner box slung below a helicopter's side (upgrade "recon_drop");
    (x, y, z) is the hard point it hangs from."""
    m = Model()
    m.add(beam((x, y * 0.75, z), (x, y, z - 1.2), 0.6, 0.6, P.gun))
    col = P.main2 if coal else P.rust3
    m.add(box_at(x - 2.2, y - 1.6, z - 4.4, x + 2.2, y + 1.6, z - 1.2, col))
    m.add(box_at(x - 2.3, y - 1.7, z - 3.2, x + 2.3, y + 1.7, z - 2.5, P.hazard))
    m.add(cylinder(0.2, 2.2, 4, P.metal2, x=x - 1.4, y=y, z=z - 1.2))
    return m


# -- content update: rocket truck + heavy helicopter --------------------------

def _launcher_box(P, coal: bool, z_base: float, elev: float = 0.3) -> Model:
    """Rotating 8-tube rocket launcher (pivot 0, 0) elevated by ``elev``."""
    t = Model()
    yoke = P.dark if coal else P.rust2
    t.add(cylinder(3.6, 1.0, 10, P.gun, z=z_base))
    for s in (-1, 1):
        y0, y1 = (3.0, 4.6) if s > 0 else (-4.6, -3.0)
        t.add(box_at(-2.2, y0, z_base + 1.0, 2.2, y1, z_base + 4.6, yoke))
    zp = z_base + 4.2                         # elevation axis height
    box_parts = Model()
    if coal:
        box_parts.add(box_at(-7.4, -4.4, -0.2, 6.6, 4.4, 6.2, P.main))
        box_parts.add(box_at(-7.6, -4.6, 2.0, -3.6, 4.6, 3.6, (0, 0, 0), team=True))
        box_parts.add(box_at(-7.4, -4.0, 6.2, 4.6, 4.0, 6.7, P.main2))   # lid
        # front face: 2 x 4 tube mouths with red caps on two of them
        for row, z in enumerate((1.6, 4.4)):
            for i, y in enumerate((-3.15, -1.05, 1.05, 3.15)):
                col = P.red if (row + i) % 3 == 0 else P.black
                box_parts.add(cyl_between((6.5, y, z), (7.3, y, z), 0.95, 6, col))
        box_parts.add(box_at(-7.9, -2.2, 0.6, -7.4, 2.2, 5.2, P.metal))   # rear hatch
    else:
        # welded rack of mismatched pipes strapped to a frame
        lengths = (13.0, 11.5, 14.0, 12.4, 12.0, 14.2, 11.0, 13.4)
        cols = (P.metal, P.rust, P.metal2, P.rust3, P.rust2, P.metal, P.plate, P.rust)
        k = 0
        for z in (1.4, 4.2):
            for y in (-3.3, -1.1, 1.1, 3.3):
                ln = lengths[k]
                box_parts.add(cyl_between((7.0 - ln, y, z), (7.0, y, z), 1.05, 6, cols[k]))
                box_parts.add(cyl_between((7.0, y, z), (7.35, y, z), 0.8, 6, P.black))
                k += 1
        for x in (-4.0, 3.0):
            box_parts.add(box_at(x, -4.6, 0.0, x + 1.2, 4.6, 5.8, P.gun))   # straps
        box_parts.add(box_at(-6.6, -4.7, 0.6, -5.0, 4.7, 5.0, (0, 0, 0), team=True))
        box_parts.add(_spike((-6.0, -4.2, 5.6), (-7.4, -4.8, 8.2), 0.5, P.metal2))
    t.add(box_parts.rot_y(elev).move(0.0, 0.0, zp))
    return t


def _rocket_tank(P) -> UnitModel:
    """Coalition Longbow Rocket Tank (section 35): a medium tracked hull with a swivelling
    turret that carries ONE big rocket on an elevated rail, two side stowage boxes and
    an AA sensor mast.  Fortified it digs in like the other tanks."""
    P = _paint(P, "coalition")
    m = Model()
    for yc in (-6.4, 6.4):
        m.add(_track(-13.0, 13.0, yc, 4.2, 5.4, P, 5))
    m.add(box_at(-12.0, -4.3, 2.0, 11.4, 4.3, 5.4, P.dark))
    m.add(prism_y([(-12.8, 5.4), (11.2, 5.4), (13.8, 6.3), (13.4, 6.9), (6.4, 8.6), (-12.0, 8.6),
                   (-13.2, 7.4)], -6.2, 6.2, P.main))
    for s in (-1, 1):
        y0, y1 = sorted((s * 6.2, s * 9.0))
        m.add(prism_y([(-12.6, 5.4), (12.6, 5.4), (13.0, 6.2), (6.4, 8.1), (-12.2, 8.1)], y0, y1,
                      P.main))
        for i, x in enumerate((-12.4, -6.2, 0.0, 6.2)):                  # skirts
            m.add(box_at(x, s * 9.35 - 0.2, 3.2, x + 5.8, s * 9.35 + 0.2, 6.2,
                         mix(P.main2, P.dust, 0.5 if i % 2 else 0.2)))
        m.add(_cham(-10.6, s * 7.7 - 1.2, 8.1, -3.0, s * 7.7 + 1.2, 10.2, P.stow, 0.4))
        m.add(box_at(8.0, s * 6.4 - 1.8, 7.9, 10.0, s * 6.4 + 1.8, 8.5, (0, 0, 0), team=True))
    m.add(_grille(-12.0, -3.6, -8.4, 3.6, 8.6, P))                       # engine deck
    m.add(_hatch(6.8, 0.0, 8.3, 1.3, P.main2, P))
    m.add(_lamps(13.0, (-5.4, 5.4), 7.4, P, 0.85))
    t = Model()
    t.add(cylinder(5.0, 0.8, 12, P.dark, z=8.6))
    t.add(_plan([(9.4, -6.8, 5.8, 5.4, (4.6, 2.6), (1.4, 1.2)),
                 (10.6, -7.0, 6.2, 5.8, (4.8, 2.8), (1.4, 1.2)),
                 (13.0, -6.0, 4.2, 4.4, (3.4, 1.8), (1.2, 1.0))], mix(P.main, P.main2, 0.6)))
    t.add(box_at(-5.6, -4.0, 13.0, -3.4, 4.0, 13.5, (0, 0, 0), team=True))
    t.add(_hatch(2.0, 3.3, 12.9, 1.0, P.main2, P))
    # the rocket on its launch rail: white body, bands, a red nose, tail fins and a nozzle
    for s in (-1, 1):
        t.add(box_at(-6.0, s * 2.6 - 0.5, 13.4, 9.0, s * 2.6 + 0.5, 14.2, P.metal))
        for x in (-3.0, 2.0, 7.0):                                       # saddle clamps
            t.add(beam((x, s * 2.6, 14.1), (x, s * 1.9, 15.6), 0.8, 0.5, P.gun, outline=False))
    t.add(box_at(-6.0, -1.4, 13.6, 4.0, 1.4, 14.1, P.dark))              # cradle
    rocket = Model()
    white = (206, 208, 200)
    for x0, x1, col in ((-5.2, -3.6, P.hazard), (-3.6, 3.6, white), (3.6, 4.6, P.gun),
                        (4.6, 10.4, white)):
        rocket.add(cyl_between((x0, 0, 16.2), (x1, 0, 16.2), 2.1, 12, col, shine=0.2, outline=False))
    rocket.add(cyl_between((-6.4, 0, 16.2), (-5.2, 0, 16.2), 1.7, 10, P.gun, r1=1.3))      # nozzle
    rocket.add(cyl_between((10.4, 0, 16.2), (13.6, 0, 16.2), 2.1, 12, P.red, r1=1.3, outline=False))
    rocket.add(cyl_between((13.6, 0, 16.2), (16.4, 0, 16.2), 1.3, 12, P.red, r1=0.1, outline=False))
    for s in (-1, 1):
        rocket.add(prism_z([(-5.4, s * 2.0), (-2.4, s * 2.0), (-4.4, s * 4.4), (-5.4, s * 4.4)][::s],
                      16.0, 16.4, P.metal2))
    rocket.add(prism_y([(-5.4, 18.2), (-2.4, 18.2), (-4.4, 20.6), (-5.4, 20.6)], -0.2, 0.2, P.metal2))
    t.add(cylinder(0.25, 9.0, 4, P.gun, x=-5.0, y=-4.2, z=12.8, fragile=True, outline=False))
    t.add(_cham(1.2, -4.6, 12.4, 3.2, -3.0, 14.2, P.dark, 0.3))          # AA sensor
    t.add(box_at(3.15, -4.3, 12.8, 3.35, -3.3, 13.8, P.glass, shine=1.0, outline=False))
    variants = {k: Model([m, _tank_dug_in(P, True, d)])
                for k, d in (("deploy", 0.5), ("fortified", 1.0))}
    # "empty": the bare rail while the next rocket is loaded (section 112)
    return UnitModel(body=m, turret=Model([t, rocket]), turret_mount=(-0.5, 0.0),
                     muzzle=(16.4, 16.2), variants=variants, turret_variants={"empty": t},
                     lazy_variants=("deploy", "empty"))


def _rocket_truck(f, P) -> UnitModel:
    coal = f == "coalition"
    m = Model()
    if coal:
        return _rocket_tank(P)
    # raiders "screamer": pickup with a welded pipe rack
    P = _paint(P, f)
    body = P.rust
    m.add(box_at(-13.0, -3.8, 2.4, 12.4, 3.8, 4.0, P.gun))
    for x in (8.4, -7.8):
        for y in (-5.6, 5.6):
            m.add(_wheel(x, y, 3.4, 3.0, P))
    # old pickup: rounded bonnet with a scoop, separate cab
    m.add(_plan([(3.8, 6.0, 13.4, 4.2, (1.4, 1.2), (0.2, 0.2)),
                 (6.6, 6.0, 13.8, 4.3, (1.6, 1.4), (0.2, 0.2)),
                 (7.8, 6.0, 12.6, 3.6, (1.4, 1.2), (0.2, 0.2))], body))
    m.add(box_at(8.0, -1.5, 7.8, 12.0, 1.5, 8.5, P.plate))
    _cab(m, P, body, 1.8, 7.6, 4.8, 4.0, 7.8, 11.4, 0.8)
    for s in (-1, 1):                               # bulging arches
        m.add(prism_y([(4.4, 5.0), (6.0, 7.3), (10.8, 7.3), (12.4, 5.0)], s * 5.4 - 1.3,
                      s * 5.4 + 1.3, P.rust3 if s > 0 else body))
    m.add(box_at(13.6, -2.4, 4.2, 13.95, 2.4, 6.6, P.gun, outline=False))
    m.add(_lamps(13.8, (-3.3, 3.3), 5.8, P, 0.95))
    m.add(cyl_between((14.2, -4.8, 3.8), (14.2, 4.8, 3.8), 0.6, 6, P.metal2))
    # open bed with uneven side walls
    m.add(box_at(-13.2, -5.0, 4.0, 1.7, 5.0, 5.0, P.rust2))
    m.add(box_at(-13.2, -5.4, 4.6, -5.4, -4.7, 8.2, P.plate))
    m.add(box_at(-5.2, -5.5, 4.4, 1.6, -4.8, 7.4, P.rust3))
    m.add(box_at(-13.2, 4.7, 4.6, -3.0, 5.4, 7.4, P.blue))
    m.add(box_at(-2.8, 4.8, 4.4, 1.6, 5.5, 8.0, P.rust))
    m.add(box_at(-13.6, -4.4, 5.0, -12.8, 4.4, 7.0, P.rust3))
    for y in (-3.0, 0.0, 3.0):
        m.add(_spike((14.6, y, 3.8), (17.0, y, 4.0), 0.6, P.metal2))
    m.add(_stack(1.0, -4.2, 7.4, 6.4, P, 0.8))
    m.add(_barrel(-11.4, 3.0, 5.0, P, P.olive, 1.4, 3.4))
    return UnitModel(body=m, turret=_launcher_box(P, False, 5.0), turret_mount=(-5.4, 0.0),
                     muzzle=(8.0, 13.0))


def _bomb(x, y, z, P, coal: bool, length: float = 5.6, r: float = 1.25) -> List[Part]:
    """A finned bomb lying along x (nose +x), lowest point at z."""
    col = (66, 70, 64) if coal else (58, 56, 52)
    zc = z + r
    x0, x1 = x - length / 2, x + length / 2
    # tail cone, body and nose are one convex hull (cheap to render)
    rings = ((x0, r * 0.55), (x0 + 1.0, r), (x1 - 1.4, r), (x1, 0.35))
    pts = [(rx, y + rr * math.cos(k * math.pi / 3), zc + rr * math.sin(k * math.pi / 3))
           for rx, rr in rings for k in range(6)]
    parts = [hull(pts, col),
             box_at(x0 - 0.2, y - r * 1.3, zc - 0.15, x0 + 1.0, y + r * 1.3, zc + 0.15, P.gun),
             box_at(x1 - 2.4, y - r - 0.05, zc - 0.5, x1 - 2.0, y + r + 0.05, zc + 0.5,
                    P.hazard if coal else P.red)]
    return parts


def _heavy_heli(f, P) -> UnitModel:
    coal = f == "coalition"
    m = Model()
    bombs = Model()
    if coal:
        # tandem-rotor transport: a rounded, camouflaged fuselage and a tall rear pylon
        P = _air_paint(P, f)
        body, body2 = P.main, P.main2
        seam = mix(body, (24, 24, 24), 0.42)
        S = lambda x, k=1.0: (x, 4.9 * k, 2.2, 13.2)                      # noqa: E731
        for x0, x1, col in ((-18.0, -12.6, body), (-12.6, -8.0, body2), (-4.6, 2.4, body),
                            (2.4, 7.6, body2), (7.6, 14.0, body)):
            m.add(_tube([S(x0), S(x1)], col, 12, outline=False))
        m.add(_tube([S(-8.0, 1.02), S(-4.6, 1.02)], (0, 0, 0), 12, team=True))
        # tail: upswept ramp under a tapering roof
        m.add(_tube([(-23.4, 3.6, 7.4, 13.0), (-18.0, 4.8, 2.4, 13.2)], body, 12, outline=False))
        for k in range(3):
            x = -19.4 - k * 1.5
            z = 3.3 + k * 1.45
            m.add(beam((x, -2.6, z), (x, 2.6, z), 0.5, 0.4, P.metal2, outline=False))
        # nose: belly, framed cockpit glazing, roof
        m.add(_tube([(14.0, 4.9, 2.3, 8.6), (17.8, 4.0, 2.7, 8.4), (20.2, 2.4, 3.8, 7.6),
                     (21.2, 0.9, 5.0, 6.6)], body, 12, outline=False))
        m.add(_plan([(8.7, 14.0, 19.6, 4.3, (2.6, 1.9), (0.1, 0.1)),
                     (10.6, 14.0, 18.2, 3.9, (2.2, 1.7), (0.1, 0.1)),
                     (12.2, 14.0, 16.0, 3.0, (0.8, 1.0), (0.1, 0.1))], P.glass, shine=1.0))
        for y in (-1.5, 0.0, 1.5):
            m.add(beam((19.5, y, 8.8), (16.0, y * 0.8, 12.3), 0.35, 0.35, P.dark, outline=False))
        for s in (-1, 1):
            m.add(beam((16.4, s * 4.35, 8.8), (15.4, s * 3.0, 12.2), 0.4, 0.4, P.dark,
                       outline=False))
        m.add(_cham(12.0, -2.9, 13.2, 17.6, 2.9, 15.0, body2, 0.9))
        m.add(cylinder(1.0, 1.4, 7, P.metal, x=15.0, z=15.0))
        m.add(cylinder(1.8, 0.5, 8, P.gun, x=15.0, z=16.2, outline=False))
        # the rear pylon: a tall streamlined tower with a team panel
        m.add(_plan([(13.2, -22.6, -9.6, 3.3, (2.4, 1.6), (0.8, 1.0)),
                     (16.8, -22.2, -12.4, 2.9, (2.0, 1.4), (0.8, 1.0))], body))
        m.add(_plan([(16.8, -22.2, -12.4, 2.95, (2.0, 1.4), (0.8, 1.0)),
                     (18.4, -22.0, -13.6, 2.8, (1.8, 1.4), (0.8, 1.0))], (0, 0, 0), team=True))
        m.add(_plan([(18.4, -22.0, -13.6, 2.7, (1.8, 1.4), (0.8, 1.0)),
                     (20.4, -21.4, -14.8, 2.2, (1.4, 1.2), (0.8, 0.8))], body2))
        m.add(cylinder(1.1, 1.4, 7, P.metal, x=-17.0, z=20.4))
        m.add(cylinder(1.8, 0.5, 8, P.gun, x=-17.0, z=21.4, outline=False))
        # turbines on the pylon flanks: intake ring, cowl, hot exhaust
        for s in (-1, 1):
            m.add(cyl_between((-19.6, s * 4.9, 15.4), (-13.4, s * 4.9, 15.4), 1.75, 10, P.metal2,
                              outline=False))
            m.add(cyl_between((-13.4, s * 4.9, 15.4), (-12.4, s * 4.9, 15.4), 1.75, 10, body,
                              r1=1.4))
            m.add(cyl_between((-12.4, s * 4.9, 15.4), (-12.1, s * 4.9, 15.4), 1.0, 8, P.black,
                              outline=False))
            m.add(cyl_between((-21.6, s * 5.0, 15.4), (-19.6, s * 4.9, 15.4), 1.1, 8, P.gun,
                              r1=1.5))
            m.add(box_at(-17.4, s * 4.9 - 1.0, 17.1, -15.0, s * 4.9 + 1.0, 17.4, P.gun,
                         outline=False))
        # portholes, crew door, seams
        for s in (-1, 1):
            for x in (-14.8, -11.4, -2.6, 1.0, 4.4):
                m.add(cyl_between((x, s * 4.6, 8.9), (x, s * 5.0, 8.9), 0.9, 8, P.dark,
                                  outline=False))
                m.add(cyl_between((x, s * 5.0, 8.9), (x, s * 5.1, 8.9), 0.62, 8, P.glass,
                                  shine=0.8, outline=False))
            m.add(box_at(8.6, s * 4.9 - 0.1, 3.6, 11.8, s * 4.9 + 0.1, 10.4, seam, outline=False))
            m.add(box_at(9.0, s * 5.02 - 0.1, 4.0, 11.4, s * 5.02 + 0.1, 10.0, body2,
                         outline=False))
            m.add(box_at(9.5, s * 5.14 - 0.06, 7.6, 10.9, s * 5.14 + 0.06, 9.2, P.glass, shine=0.8,
                         outline=False))
        # side sponsons with bomb racks, landing gear
        for s in (-1, 1):
            m.add(_plan([(2.2, -12.0, 6.6, 1.0, (1.4, 0.6), (1.4, 0.6)),
                         (3.4, -12.8, 7.8, 1.5, (1.8, 0.8), (1.8, 0.8)),
                         (5.4, -12.4, 7.2, 1.3, (1.8, 0.8), (1.8, 0.8)),
                         (6.2, -11.0, 5.6, 0.7, (1.0, 0.4), (1.0, 0.4))], body2).move(0, s * 6.4, 0))
            m.add(prism_z([(3.4, s * 7.9), (2.6, s * 9.1), (-9.0, s * 9.1), (-10.0, s * 7.9)],
                          4.4, 5.0, P.dark))
            m.add(box_at(-10.6, s * 9.6 - 0.5, 3.2, 4.6, s * 9.6 + 0.5, 4.6, P.gun))      # rack
            for x in (-9.0, 4.0):
                m.add(_wheel(x, s * 5.4, 1.3, 1.2, P, 8, hub=False))
            for x in (-8.0, -2.6, 2.8):
                bombs.add(_bomb(x, s * 9.6, 0.4, P, True, 5.4, 1.4))
        m.add(box_at(-3.0, -1.6, 1.4, 1.6, 1.6, 2.2, P.gun))             # winch
        m.add(_cham(-7.0, -1.0, 13.3, 11.0, 1.0, 14.2, P.metal2, 0.4))    # drive shaft tunnel
        for x in (-3.0, 1.5, 6.0):
            m.add(box_at(x, -1.15, 13.3, x + 0.5, 1.15, 14.35, P.gun, outline=False))
        m.add(cyl_between((8.8, 2.4, 12.6), (8.0, 2.8, 16.0), 0.18, 4, P.black, outline=False,
                          fragile=True))
        rotor = (15.0, 0.0, 16.4, 16.0, 3)
        extra = [(-17.0, 0.0, 21.6, 16.0, -3)]
        hook = (-0.7, 0.0, 1.4)
    else:
        # bulky welded cargo copter, big single rotor, truss tail, chained bombs
        m.add(box_at(-12.0, -5.6, 2.4, 11.0, 5.6, 12.8, P.rust))
        m.add(box_at(-12.4, -5.9, 4.0, -4.0, -5.6, 11.0, P.plate))
        m.add(box_at(2.0, 5.6, 3.4, 9.0, 5.95, 10.4, P.blue))
        m.add(box_at(-6.0, -6.0, 6.0, 2.0, 6.0, 10.6, (0, 0, 0), team=True))
        m.add(hull([(11.0, -5.6, 2.4), (11.0, 5.6, 2.4), (11.0, -5.6, 12.8), (11.0, 5.6, 12.8),
                    (17.6, -3.0, 2.8), (17.6, 3.0, 2.8), (18.6, -2.4, 7.4), (18.6, 2.4, 7.4)],
                   P.rust2))
        m.add(hull([(11.0, -5.2, 12.8), (11.0, 5.2, 12.8), (18.6, -2.4, 7.4),
                    (18.6, 2.4, 7.4), (13.0, -4.0, 12.2), (13.0, 4.0, 12.2)],
                   P.glass, shine=0.8))
        for y in (-2.0, 2.0):
            m.add(_spike((17.8, y, 4.0), (21.6, y, 4.2), 0.6, P.metal2))
        # engine box + exhausts + rotor mast
        m.add(box_at(-8.0, -3.6, 12.8, 6.0, 3.6, 16.6, P.metal))
        m.add(box_at(-7.0, -3.8, 16.6, 3.0, 3.8, 17.2, P.rust3))
        for y in (-2.4, 2.4):
            m.add(cyl_between((-8.0, y, 15.0), (-13.4, y * 1.4, 16.4), 1.0, 6, P.gun))
        m.add(cylinder(1.1, 2.4, 6, P.gun, x=0.0, z=17.2))
        m.add(cylinder(1.8, 1.0, 8, P.dark, x=0.0, z=19.6))
        # truss tail boom + fin + tail rotor
        for y0, z0 in ((-1.6, 5.0), (1.6, 5.0), (0.0, 11.0)):
            m.add(beam((-12.0, y0, z0), (-29.0, y0 * 0.25, 9.0 + (z0 - 7.0) * 0.25), 0.8, 0.8,
                       P.rust2))
        for x in (-16.0, -20.5, -25.0):
            m.add(beam((x, -1.2, 6.4), (x, 0.0, 10.2), 0.5, 0.5, P.gun))
        m.add(box_at(-31.0, -0.5, 7.4, -28.0, 0.5, 16.0, (0, 0, 0), team=True))
        m.add(cyl_between((-29.6, 0.6, 12.6), (-29.6, 1.0, 12.6), 3.0, 10, P.metal2))
        # skids, outriggers with dangling bombs, cargo hook
        for s in (-1, 1):
            m.add(beam((-10.0, s * 5.8, 0.5), (10.0, s * 5.8, 0.5), 0.9, 0.9, P.metal))
            for x in (-7.0, 6.0):
                m.add(beam((x, s * 5.8, 0.7), (x, s * 5.0, 2.6), 0.6, 0.6, P.gun))
            m.add(beam((-8.0, s * 5.6, 8.6), (6.0, s * 9.8, 8.6), 0.9, 0.9, P.rust3))
            m.add(beam((-8.0, s * 9.8, 8.6), (6.0, s * 9.8, 8.6), 0.9, 0.9, P.gun))
            for x in (-6.0, -0.5, 5.0):
                bombs.add(cyl_between((x, s * 9.8, 8.2), (x, s * 9.8, 4.0), 0.25, 4, P.black))
                bombs.add(_bomb(x, s * 9.8, 1.2, P, False, 5.0, 1.3))
        m.add(cyl_between((0.0, 0.0, 2.4), (0.0, 0.0, 1.2), 0.3, 4, P.black))
        m.add(box_at(-0.8, -0.5, 0.2, 0.8, 0.5, 1.2, P.metal2))
        rotor = (0.0, 0.0, 20.8, 20.0, 4)
        extra = []
        hook = (0.0, 0.0, 0.6)
    loaded = Model([m, bombs])
    return UnitModel(body=loaded, rotor=rotor, extra_rotors=extra, muzzle=(0.0, 0.0),
                     variants={"empty": m}, hook=hook)


def _gunship(f, P) -> UnitModel:
    """Gunship (sections 74, 75): a classic heavy propeller aircraft (no vertical take-off):
    a rounded fuselage with a glazed nose, a tapered high wing with flaps and four long
    engine nacelles, a swept fin with a low tailplane, gear sponsons, and the cannon and the
    gatling sticking out of the flank that faces the circle's centre (starboard).  Patchwork
    of bare metal and rust.  The spinning propellers (``props``) are drawn by the view."""
    coal = f == "coalition"
    P = _air_paint(P, f)
    rng = random.Random(7401)
    m = Model()
    skin = P.skin_
    skin2 = P.main if coal else P.rust
    belly = mix(skin, (30, 30, 30), 0.35)
    seam = mix(skin, (24, 24, 24), 0.45)

    def ring(x, hw, z0, z1):
        """Octagonal fuselage cross-section."""
        h = z1 - z0
        return [(x, s * hw * k, z0 + h * t) for s in (-1, 1)
                for k, t in ((0.45, 0.0), (1.0, 0.3), (1.0, 0.65), (0.5, 1.0))]
    secs = [(-34.0, 0.7, 9.0, 11.4), (-21.0, 3.2, 5.4, 12.0), (-12.0, 4.9, 3.0, 12.6),
            (-3.0, 5.0, 2.8, 12.8), (8.0, 5.0, 2.8, 12.8), (15.0, 4.6, 3.0, 12.4),
            (20.0, 3.4, 3.8, 10.4), (24.5, 1.2, 5.2, 7.8)]
    cols = [skin2, skin, skin, skin, skin2, skin, skin2]
    for a, b, c in zip(secs, secs[1:], cols):
        m.add(_tube((a, b), c, 12, outline=False))
        if a[0] > -30.0 and b[0] < 20.5:                       # riveted frame at the joint
            m.add(_tube(((b[0] - 0.15, b[1] + 0.06, b[2], b[3] + 0.08),
                         (b[0] + 0.15, b[1] + 0.06, b[2], b[3] + 0.08)), seam, 12, outline=False))
    # cockpit glazing wrapped round the nose, black radome tip
    m.add(hull([(15.4, -3.9, 9.2), (15.4, 3.9, 9.2), (15.2, -2.6, 13.4), (15.2, 2.6, 13.4),
                (20.4, -2.7, 8.4), (20.4, 2.7, 8.4), (18.6, -1.9, 12.0), (18.6, 1.9, 12.0)],
               P.glass, shine=1.0))
    m.add(box_at(15.0, -0.3, 12.0, 19.0, 0.3, 13.5, seam, outline=False))
    m.add(cyl_between((23.8, 0, 6.5), (25.6, 0, 6.4), 1.3, 6, P.black, r1=0.5))
    # team band round the rear fuselage
    m.add(hull(ring(-17.5, 4.1, 4.2, 12.6) + ring(-14.0, 4.75, 3.4, 12.8), (0, 0, 0), team=True))
    # tail: low tapered tailplane with elevators, tall swept fin with the team's rudder
    for s in (-1, 1):
        m.add(prism_z([(-26.5, s * 0.8), (-29.0, s * 12.0), (-33.0, s * 12.0), (-34.5, s * 0.8)],
                      10.4, 11.3, skin2))
        m.add(prism_z([(-32.0, s * 2.0), (-31.8, s * 11.4), (-33.0, s * 11.6),
                       (-34.3, s * 2.0)], 11.3, 11.5, seam, outline=False))
    m.add(hull([(-22.5, -0.6, 11.6), (-22.5, 0.6, 11.6), (-34.6, -0.6, 11.0),
                (-34.6, 0.6, 11.0), (-31.5, -0.5, 23.0), (-31.5, 0.5, 23.0),
                (-35.4, -0.5, 23.0), (-35.4, 0.5, 23.0)], skin))
    m.add(hull([(-32.4, -0.75, 12.0), (-32.4, 0.75, 12.0), (-34.8, -0.75, 12.0),
                (-34.8, 0.75, 12.0), (-33.2, -0.65, 22.4), (-33.2, 0.65, 22.4),
                (-35.5, -0.65, 22.4), (-35.5, 0.65, 22.4)], (0, 0, 0), team=True))
    # wing: straight centre section, tapered outer panels, flaps, ailerons, team tips
    zt = 13.6
    m.add(prism_z([(7.5, -13.0), (7.5, 13.0), (-4.5, 13.0), (-4.5, -13.0)], 12.2, zt, skin))
    for s in (-1, 1):
        m.add(prism_z([(7.5, s * 13.0), (4.6, s * 29.5), (3.4, s * 30.5), (-1.6, s * 30.5),
                       (-4.5, s * 13.0)], 12.2, zt, skin2))
        m.add(prism_z([(5.1, s * 26.6), (4.6, s * 29.5), (3.4, s * 30.5), (-1.6, s * 30.5),
                       (-2.2, s * 26.6)], zt, zt + 0.25, (0, 0, 0), team=True))
        m.add(prism_z([(-2.4, s * 5.4), (-2.4, s * 13.0), (-4.5, s * 13.0), (-4.5, s * 5.4)],
                      zt, zt + 0.2, mix(skin, (30, 30, 30), 0.25), outline=False))     # flap
        m.add(prism_z([(-1.0, s * 14.5), (-0.2, s * 26.0), (-2.3, s * 26.0),
                       (-4.2, s * 14.5)], zt, zt + 0.2, mix(skin2, (30, 30, 30), 0.3),
                      outline=False))                                                # aileron
        m.add(box_at(-4.4, s * 13.0 - 0.25, zt, 7.4, s * 13.0 + 0.25, zt + 0.25, seam,
                     outline=False))
        for y, xa, xb in ((8.0, -2.2, 7.2), (17.0, -1.6, 6.4), (24.0, -0.4, 5.0)):  # ribs
            m.add(box_at(xa, s * y - 0.12, zt, xb, s * y + 0.12, zt + 0.12, seam, outline=False))
        m.add(prism_z([(5.6, s * 13.4), (5.9, s * 13.4), (3.4, s * 26.4), (3.1, s * 26.4)],
                      zt, zt + 0.12, seam, outline=False))                           # spar
        m.add(prism_z([(7.5, s * 13.0), (4.9, s * 26.6), (4.3, s * 26.6), (6.9, s * 13.0)],
                      zt, zt + 0.1, mix(skin2, P.white, 0.35), outline=False))       # leading edge
        m.add(cylinder(0.4, 0.4, 6, P.red if s < 0 else (70, 200, 90), x=3.6, y=s * 29.6,
                       z=zt + 0.25, emissive=True, outline=False))                   # lights
        # odd replacement panels and a walkway
        for _ in range(1 if coal else 3):
            y = s * rng.uniform(14.5, 23.0)
            x = rng.uniform(0.4, 2.6)
            m.add(box_at(x, min(y, y + s * 2.8), zt, x + 2.4, max(y, y + s * 2.8), zt + 0.25,
                         P.plate if coal else _rusty(rng, P.rust3), outline=False))
        m.add(box_at(0.2, min(s * 1.4, s * 6.4), zt, 1.0, max(s * 1.4, s * 6.4), zt + 0.2,
                     P.hazard, outline=False))
    # four nacelles hung on the leading edge, with exhaust soot over the wing
    props = []
    for hy in (-20.5, -10.5, 10.5, 20.5):
        lx = 1.0 if abs(hy) < 15 else 0.0
        m.add(prism_z([(lx, hy - 0.8), (lx, hy + 0.8), (-3.4, hy + 0.5), (-3.4, hy - 0.5)],
                      zt, zt + 0.3, _NV_SOOT, outline=False))
        m.add(hull([(0.0, hy - 1.3, 11.4), (0.0, hy + 1.3, 11.4), (0.0, hy - 1.0, 14.4),
                    (0.0, hy + 1.0, 14.4), (12.0, hy - 1.9, 10.6), (12.0, hy + 1.9, 10.6),
                    (12.0, hy - 1.9, 13.6), (12.0, hy + 1.9, 13.6), (11.6, hy - 1.0, 14.9),
                    (11.6, hy + 1.0, 14.9)], P.metal2 if coal or abs(hy) < 15 else P.rust3))
        m.add(cyl_between((12.0, hy, 12.6), (12.9, hy, 12.6), 1.9, 8, P.gun))
        m.add(cyl_between((12.9, hy, 12.6), (14.8, hy, 12.6), 1.0, 6, P.hazard, r1=0.3))
        props.append((13.2, hy, 12.6, 6.2))
    # gear sponsons with half-hidden wheels, nose wheel
    for s in (-1, 1):
        m.add(hull([(-8.0, s * 4.4, 2.2), (4.0, s * 4.4, 2.2), (-5.5, s * 6.4, 2.6),
                    (2.0, s * 6.4, 2.6), (-7.0, s * 4.8, 6.0), (3.0, s * 4.8, 6.0),
                    (-5.0, s * 6.2, 5.2), (1.6, s * 6.2, 5.2)], belly))
        for x in (-3.8, 0.4):
            m.add(cyl_between((x, s * 5.0, 1.5), (x, s * 6.0, 1.5), 1.5, 8, P.tire))
    m.add(cyl_between((17.0, -0.8, 1.3), (17.0, 0.8, 1.3), 1.3, 8, P.tire))
    m.add(beam((17.0, 0, 1.3), (17.0, 0, 4.4), 0.8, 0.8, P.gun))
    # starboard battery: the long side cannon aft, the gatling forward, in black gun ports
    m.add(box_at(-11.6, 4.0, 5.2, -7.6, 5.4, 9.4, P.black))
    m.add(cyl_between((-9.6, 4.6, 7.2), (-9.6, 13.4, 6.2), 0.85, 6, P.gun))
    m.add(cyl_between((-9.6, 12.4, 6.3), (-9.6, 14.6, 6.1), 1.25, 6, P.black))
    m.add(box_at(9.4, 4.0, 5.4, 12.8, 5.4, 8.8, P.black))
    for dx, dz in ((-0.6, 0.0), (0.6, 0.0), (0.0, 0.9)):
        m.add(cyl_between((11.1 + dx, 4.8, 6.6 + dz), (11.1 + dx, 10.6, 6.0 + dz), 0.45, 4,
                          P.metal2, outline=False))
    m.add(cyl_between((11.1, 9.4, 6.4), (11.1, 10.2, 6.3), 1.2, 6, P.gun))
    # crew windows, sensor blister, whip antenna, welded plates on the back
    for s in (-1, 1):
        for x in (3.4, 6.0):
            m.add(box_at(x, s * 5.0 - 0.1, 8.0, x + 1.2, s * 5.0 + 0.1, 9.2, P.glass, shine=0.6,
                         outline=False))
    m.add(dome(1.5, 1.2, 8, 2, P.white, x=-9.0, y=0.0, z=12.6))
    m.add(cyl_between((-6.4, 0, 12.8), (-7.4, 0, 16.4), 0.2, 4, P.black, outline=False,
                      fragile=True))
    if not coal:
        m.add(box_at(9.0, -2.2, 12.7, 13.2, 1.4, 13.1, _rusty(rng, P.rust3), outline=False))
        m.add(box_at(-20.0, -1.4, 12.0, -18.2, 1.4, 12.4, P.plate, outline=False))
    # shark mouth on the nose
    for s in (-1, 1):
        m.add(hull([(16.6, s * 4.3, 4.6), (21.4, s * 3.0, 5.2), (16.6, s * 4.4, 6.2),
                    (21.4, s * 3.1, 6.2)], (150, 34, 28), outline=False))
        for k in range(3):
            x = 17.2 + k * 1.5
            y = s * (4.45 - k * 0.42)
            m.add(box_at(x, y - 0.12, 5.6, x + 0.7, y + 0.12, 6.4, P.bone, outline=False))
    return UnitModel(body=m, muzzle=(14.0, 6.2), props=props)


def _bomber(f, P) -> UnitModel:
    """Fire Bomber (section 89): a stubby twin-engine bomber - glazed bomb-aimer's nose, low
    straight wing with two big radials, twin fins, an open bomb bay with fire barrels, and a
    machine cannon under each wing root.  The propellers (``props``) are drawn by the view."""
    coal = f == "coalition"
    P = _air_paint(P, f)
    rng = random.Random(8602)
    m = Model()
    skin = P.skin_ if coal else (172, 150, 116)
    skin2 = P.main if coal else P.rust
    belly = mix(skin, (30, 30, 30), 0.4)
    seam = mix(skin, (24, 24, 24), 0.45)

    def ring(x, hw, z0, z1):
        h = z1 - z0
        return [(x, s * hw * k, z0 + h * t) for s in (-1, 1)
                for k, t in ((0.5, 0.0), (1.0, 0.3), (1.0, 0.65), (0.5, 1.0))]
    secs = [(-22.0, 0.7, 7.6, 9.6), (-13.0, 2.3, 5.0, 10.4), (-5.0, 3.5, 3.2, 11.0),
            (6.0, 3.5, 3.0, 11.0), (12.0, 3.0, 3.4, 10.0), (17.0, 1.5, 4.6, 7.6)]
    for a, b, c in zip(secs, secs[1:], (skin2, skin, skin, skin2, skin)):
        m.add(_tube((a, b), c, 12, outline=False))
        if a[0] > -30.0 and b[0] < 20.5:                       # riveted frame at the joint
            m.add(_tube(((b[0] - 0.15, b[1] + 0.06, b[2], b[3] + 0.08),
                         (b[0] + 0.15, b[1] + 0.06, b[2], b[3] + 0.08)), seam, 12, outline=False))
    # glazed nose and a raised cockpit canopy
    m.add(hull([(14.0, -2.3, 4.6), (14.0, 2.3, 4.6), (14.0, -2.0, 8.6), (14.0, 2.0, 8.6),
                (18.4, -0.9, 5.2), (18.4, 0.9, 5.2), (18.0, -0.7, 7.2), (18.0, 0.7, 7.2)],
               P.glass, shine=1.0))
    m.add(box_at(14.6, -0.25, 7.6, 17.6, 0.25, 8.4, seam, outline=False))
    m.add(hull([(3.6, -2.0, 10.8), (3.6, 2.0, 10.8), (10.0, -1.7, 10.2), (10.0, 1.7, 10.2),
                (4.6, -1.4, 13.2), (4.6, 1.4, 13.2), (7.8, -1.3, 12.9), (7.8, 1.3, 12.9)],
               P.glass, shine=1.0))
    m.add(box_at(5.9, -1.5, 12.8, 6.5, 1.5, 13.3, seam, outline=False))
    # team band round the tail
    m.add(hull(ring(-11.6, 2.6, 4.8, 10.6) + ring(-8.6, 3.05, 4.1, 10.9), (0, 0, 0), team=True))
    # tailplane with two fins, team rudders
    m.add(prism_z([(-17.0, -8.6), (-17.0, 8.6), (-21.6, 8.6), (-21.6, -8.6)], 9.2, 10.0, skin2))
    for s in (-1, 1):
        m.add(hull([(-16.4, s * 8.2, 8.0), (-16.4, s * 9.0, 8.0), (-22.6, s * 8.2, 8.0),
                    (-22.6, s * 9.0, 8.0), (-18.6, s * 8.3, 15.6), (-18.6, s * 8.9, 15.6),
                    (-22.6, s * 8.3, 15.6), (-22.6, s * 8.9, 15.6)], skin))
        m.add(hull([(-20.8, s * 8.0, 8.4), (-20.8, s * 9.2, 8.4), (-22.9, s * 8.0, 8.4),
                    (-22.9, s * 9.2, 8.4), (-21.4, s * 8.1, 15.2), (-21.4, s * 9.1, 15.2),
                    (-22.9, s * 8.1, 15.2), (-22.9, s * 9.1, 15.2)], (0, 0, 0), team=True))
    # the wing: low and broad, clipped team tips, flaps, odd replacement panels
    zt = 7.6
    m.add(prism_z([(6.4, -9.0), (6.4, 9.0), (-3.6, 9.0), (-3.6, -9.0)], 6.2, zt, skin))
    props = []
    for s in (-1, 1):
        m.add(prism_z([(6.4, s * 9.0), (3.8, s * 22.4), (2.6, s * 23.4), (-1.6, s * 23.4),
                       (-3.6, s * 9.0)], 6.2, zt, skin2))
        m.add(prism_z([(4.3, s * 19.8), (3.8, s * 22.4), (2.6, s * 23.4), (-1.6, s * 23.4),
                       (-2.1, s * 19.8)], zt, zt + 0.25, (0, 0, 0), team=True))
        m.add(prism_z([(-1.4, s * 11.0), (-0.6, s * 19.2), (-2.2, s * 19.2),
                       (-3.4, s * 11.0)], zt, zt + 0.2, mix(skin2, (30, 30, 30), 0.3),
                      outline=False))
        for _ in range(1 if coal else 2):
            y, x = s * rng.uniform(13.5, 17.5), rng.uniform(0.2, 1.8)
            m.add(box_at(x, min(y, y + s * 2.4), zt, x + 2.2, max(y, y + s * 2.4), zt + 0.25,
                         P.plate if coal else _rusty(rng, P.rust3), outline=False))
        for y, xa, xb in ((12.4, -3.0, 5.6), (15.6, -0.6, 4.9), (19.0, -0.2, 4.2)):  # ribs
            m.add(box_at(xa, s * y - 0.12, zt, xb, s * y + 0.12, zt + 0.12, seam, outline=False))
        m.add(prism_z([(6.4, s * 12.4), (4.4, s * 19.8), (3.8, s * 19.8), (5.2, s * 12.4)],
                      zt, zt + 0.1, mix(skin2, P.white, 0.35), outline=False))       # leading edge
        # engine nacelle, radial cowling, spinner, soot over the wing
        hy = s * 9.4
        m.add(prism_z([(0.0, hy - 1.0), (0.0, hy + 1.0), (-4.0, hy + 0.6), (-4.0, hy - 0.6)],
                      zt, zt + 0.3, _NV_SOOT, outline=False))
        m.add(hull([(-3.0, hy - 1.2, 6.0), (-3.0, hy + 1.2, 6.0), (-3.0, hy - 0.9, 8.8),
                    (-3.0, hy + 0.9, 8.8), (9.0, hy - 2.5, 5.2), (9.0, hy + 2.5, 5.2),
                    (9.0, hy - 2.3, 9.4), (9.0, hy + 2.3, 9.4)],
                   P.metal2 if coal else P.rust3))
        m.add(cyl_between((8.6, hy, 7.4), (11.4, hy, 7.4), 2.9, 10, P.gun))
        m.add(cyl_between((11.4, hy, 7.4), (13.0, hy, 7.4), 1.2, 6, P.hazard, r1=0.3))
        props.append((12.2, hy, 7.4, 7.0))
        # machine cannon under the wing root
        m.add(box_at(-1.0, min(s * 4.2, s * 5.8), 4.4, 5.0, max(s * 4.2, s * 5.8), 6.4, P.gun))
        m.add(cyl_between((5.0, s * 5.0, 5.4), (13.4, s * 5.0, 5.2), 0.6, 6, P.black))
        m.add(cyl_between((12.4, s * 5.0, 5.2), (14.0, s * 5.0, 5.2), 0.95, 6, P.gun))
        # main wheels below the nacelles
        m.add(beam((1.0, hy, 1.6), (1.0, hy, 5.4), 0.8, 0.8, P.gun))
        m.add(cyl_between((1.0, hy - 0.8, 1.7), (1.0, hy + 0.8, 1.7), 1.7, 8, P.tire))
        # red-hot barrels in the bay, seen from the side
        for x in (-4.4, -1.6, 1.2):
            m.add(cyl_between((x, s * 2.0, 3.0), (x + 2.2, s * 2.0, 3.0), 1.1, 6,
                              (176, 62, 34)))
    m.add(box_at(-5.0, -3.0, 3.6, 4.0, 3.0, 4.2, belly, outline=False))
    m.add(cyl_between((-20.0, -0.4, 1.4), (-20.0, 0.4, 1.4), 1.0, 6, P.tire))
    m.add(beam((-20.0, 0, 1.4), (-20.0, 0, 8.0), 0.6, 0.6, P.gun))
    m.add(cyl_between((-2.0, 0, 11.0), (-3.0, 0, 14.0), 0.2, 4, P.black, outline=False,
                      fragile=True))
    if not coal:
        m.add(box_at(-6.6, -1.6, 10.7, -3.6, 1.2, 11.2, _rusty(rng, P.rust3), outline=False))
        for s in (-1, 1):                       # painted flames on the nose
            for k in range(3):
                x = 8.6 + k * 1.7
                m.add(hull([(x, s * 3.25 - 0.1, 4.6), (x + 1.4, s * 3.1, 4.6),
                            (x - 1.6, s * 3.35, 7.4), (x + 0.4, s * 3.2, 5.6)],
                           (226, 120, 36), outline=False))
    return UnitModel(body=m, muzzle=(14.0, 5.2), props=props)


def _recon_scanner(f, P) -> UnitModel:
    """Dropped recon scanner box: a small crate with a sensor mast (the view
    adds the blinking beacon and the radar ring)."""
    coal = f == "coalition"
    m = Model()
    if coal:
        m.add(box_at(-4.0, -3.4, 0.0, 4.0, 3.4, 4.6, P.main2))
        for x in (-4.1, 3.5):                                   # corner frames
            m.add(box_at(x, -3.5, 0.0, x + 0.6, 3.5, 4.7, P.dark))
        m.add(box_at(-4.05, -3.45, 2.0, 4.05, 3.45, 2.8, (0, 0, 0), team=True))
        m.add(box_at(-2.8, -2.6, 4.6, 2.8, 2.6, 5.0, P.dark))
        m.add(_glass_panel((-3.2, -1.6, 5.6), (-0.6, -1.6, 7.4), 2.8, P))  # solar panel
        m.add(cylinder(1.5, 1.0, 8, P.gun, x=1.6, y=0.8, z=5.0))
        m.add(dome(1.5, 1.4, 8, 2, P.white, x=1.6, y=0.8, z=6.0))
        m.add(cylinder(0.22, 7.0, 4, P.metal2, x=-2.8, y=2.4, z=5.0))
        m.add(box(0.7, 0.7, 0.7, (255, 80, 60), x=-2.8, y=2.4, z=12.0, emissive=True))
        # parachute harness straps
        for y in (-3.5, 3.5):
            m.add(box_at(-0.4, y - 0.1, 0.0, 0.4, y + 0.1, 4.7, P.khaki))
        return UnitModel(body=m, muzzle=(0.0, 6.0))
    # raiders junk scanner: a cut-down drum on a pallet, car aerial and hubcap dish
    m.add(box_at(-4.4, -3.6, 0.0, 4.4, 3.6, 0.9, P.wood))
    m.add(cylinder(3.0, 5.4, 10, P.rust, z=0.9))
    m.add(cylinder(3.1, 0.6, 10, (0, 0, 0), z=3.0, team=True))
    m.add(cylinder(2.6, 0.3, 10, P.metal, z=6.3))
    m.add(box_at(-1.2, -4.0, 1.0, 1.4, -3.0, 4.4, P.blue))                # patch plate
    m.add(cyl_between((0.5, 0.0, 6.6), (2.4, 0.6, 8.6), 0.3, 4, P.gun))
    m.add(Model([frustum(0.3, 2.1, 0.6, 10, P.metal2)]).rot_y(-0.6).move(2.4, 0.6, 8.6))
    m.add(cyl_between((-1.0, -1.0, 6.6), (-2.0, -1.6, 13.4), 0.18, 4, P.metal2))
    m.add(box(0.8, 0.8, 0.8, (255, 120, 40), x=-2.0, y=-1.6, z=13.4, emissive=True))
    m.add(box_at(-4.6, 1.8, 0.9, -3.6, 3.2, 3.8, P.black))                 # car battery
    return UnitModel(body=m, muzzle=(0.0, 6.0))


# -- faction update: catapult truck (Raiders "Barrel Slinger") ----------------

#: throwing-arm poses: rot_y of the arm (built pointing backwards, -x) about
#: its axle; positive tips the cup down, negative swings it up and over
CATAPULT_POSES = {"": 0.26, "empty": 0.26, "return": -0.8, "fired": -1.83, "icon": -0.5}
#: axle of the throwing arm in turret space
CATAPULT_AXLE = (1.5, 0.0, 12.5)


def _fire_barrel(x: float, y: float, z: float, P, lit: bool = True) -> List[Part]:
    """A burning oil barrel lying across (axis along y), lowest point at z."""
    r = 1.55
    red = (150, 46, 30)
    parts = [cyl_between((x, y - 1.8, z + r), (x, y + 1.8, z + r), r, 8, red)]
    for yy in (-1.0, 1.0):
        parts.append(cyl_between((x, y + yy - 0.15, z + r), (x, y + yy + 0.15, z + r), r + 0.12,
                                 8, P.black))
    if lit:      # a burning rag stuffed into the bung
        parts.append(box(1.0, 1.0, 0.9, (255, 150, 40), x=x, y=y + 0.6, z=z + 2 * r - 0.1,
                         emissive=True))
        parts.append(box(0.6, 0.6, 0.6, (255, 226, 120), x=x, y=y + 0.6, z=z + 2 * r + 0.7,
                         emissive=True))
    return parts


def _sling_arm(P, coal: bool, pose: str) -> Model:
    """The catapult's throwing arm (axle at the origin) in one of
    ``CATAPULT_POSES``; the cup holds a lit barrel in the cocked, loaded
    pose ``""`` (and in the raised sidebar-icon pose)."""
    arm = Model()
    wood = P.metal if coal else P.rust2
    arm.add(beam((3.0, 0.0, 0.0), (-9.4, 0.0, 0.0), 1.5, 1.7, wood))
    arm.add(beam((-1.0, 0.0, 0.95), (-7.6, 0.0, 0.95), 0.5, 0.4, P.metal2))    # flange
    arm.add(box_at(-4.6, -0.9, -0.9, -3.2, 0.9, 0.9, (0, 0, 0), team=True))
    arm.add(box_at(2.0, -1.3, -1.6, 4.2, 1.3, 1.4, P.gun))                    # butt weight
    # the cup: an open basket (cut-down drum) at the end of the arm
    arm.add(frustum(1.7, 2.5, 1.7, 8, P.metal if coal else P.rust3, x=-10.6, z=-0.6))
    arm.add(cylinder(2.55, 0.3, 8, P.gun, x=-10.6, z=1.0))
    if pose in ("", "icon"):
        arm.add(_fire_barrel(-10.6, 0.0, 0.4, P))
    return arm.rot_y(CATAPULT_POSES[pose]).move(*CATAPULT_AXLE)


def _catapult_turret(P, coal: bool, pose: str) -> Model:
    """Turntable with the A-frames, torsion bundle, stop bar and winch, plus
    the throwing arm in ``pose`` (pivot 0, 0)."""
    t = Model()
    z0 = 5.6
    t.add(cylinder(4.6, 1.0, 10, P.gun, z=z0))
    t.add(cylinder(4.8, 0.4, 10, P.dark if coal else P.rust2, z=z0 + 0.6))
    ax, _ay, az = CATAPULT_AXLE
    frame = P.main if coal else P.rust
    for y in (-2.6, 2.6):
        t.add(beam((-2.0, y, z0 + 1.0), (ax, y, az + 0.6), 1.2, 1.2, frame))
        t.add(beam((4.0, y, z0 + 1.0), (ax, y, az + 0.6), 1.2, 1.2, frame))
        t.add(beam((4.4, y, z0 + 1.0), (2.8, y, 16.5), 0.9, 0.9, P.gun))      # stop posts
    # torsion bundle (twisted rope / leaf springs) round the axle
    t.add(cyl_between((ax, -2.2, az), (ax, 2.2, az), 1.7, 8,
                      (120, 98, 64) if not coal else P.khaki))
    t.add(cyl_between((ax, -3.3, az), (ax, 3.3, az), 0.5, 6, P.metal2))
    # padded stop bar the arm slams into (Raiders: an old tyre)
    t.add(beam((2.8, -2.8, 16.5), (2.8, 2.8, 16.5), 1.0, 1.0, P.gun))
    if coal:
        t.add(box_at(2.4, -1.6, 16.0, 3.4, 1.6, 17.4, P.black))
    else:
        t.add(cyl_between((2.4, 0.0, 15.2), (3.4, 0.0, 15.2), 1.9, 10, P.tire))
    # winch at the back with its cable to the cocked arm
    t.add(box_at(-4.6, -1.6, z0 + 1.0, -2.6, 1.6, z0 + 3.0, P.gun))
    t.add(cyl_between((-3.6, -1.9, z0 + 3.2), (-3.6, 1.9, z0 + 3.2), 1.0, 8, P.metal))
    if pose in ("", "empty"):
        t.add(cyl_between((-3.6, 0.0, z0 + 3.6), (-8.0, 0.0, 10.4), 0.2, 4, P.black))
    t.add(_sling_arm(P, coal, pose))
    return t


def _catapult_truck(f, P) -> UnitModel:
    coal = f == "coalition"
    P = _paint(P, f)
    m = Model()
    body = P.main if coal else P.rust
    m.add(box_at(-13.6, -3.8, 2.2, 13.0, 3.8, 4.2, P.gun))
    for x in (9.0, -4.6, -10.6):
        for y in (-6.0, 6.0):
            m.add(_wheel(x, y, 3.2, 2.8, P))
    # cab with a slatted windscreen guard and a radiator between round lamps
    _cab(m, P, body, 6.0, 14.0, 5.0, 4.0, 8.0, 12.4)
    for s in (-1, 1):
        m.add(prism_y([(5.4, 5.0), (6.8, 6.9), (11.2, 6.9), (12.6, 5.0)], s * 5.8 - 1.2,
                      s * 5.8 + 1.2, P.rust3 if not coal else P.main2))
    for z, x in ((9.0, 12.2), (10.4, 11.7)):
        m.add(beam((x, -4.4, z), (x, 4.4, z), 0.5, 0.5, P.gun, outline=False))
    m.add(box_at(13.95, -2.2, 4.8, 14.2, 2.2, 7.2, P.gun, outline=False))
    m.add(_lamps(14.2, (-3.3, 3.3), 6.6, P, 0.85))
    m.add(_cham(13.6, -5.2, 3.0, 14.8, 5.2, 4.8, P.metal2, 0.3))              # bumper
    # plank deck with uneven side plates
    m.add(box_at(-13.9, -5.4, 4.2, 5.6, 5.4, 5.6, P.rust2 if not coal else P.main2))
    for i, y in enumerate((-4.4, -2.2, 0.0, 2.2, 4.4)):
        m.add(box_at(-13.6, y - 0.95, 5.6, -10.8, y + 0.95, 5.85, mix(P.wood, P.dust, 0.2 * (i % 3)),
                     outline=False))
    m.add(box_at(-13.9, -5.8, 5.0, -7.2, -5.3, 7.6, P.plate))
    m.add(box_at(-7.0, -5.8, 4.8, -1.0, -5.3, 7.0, P.rust3 if not coal else P.main))
    m.add(box_at(-11.0, 5.3, 5.0, 0.0, 5.8, 7.0, P.blue if not coal else P.dark))
    m.add(box_at(-14.2, -4.6, 4.4, -13.6, 4.6, 6.8, P.rust3 if not coal else P.hazard))
    # rack of spare barrels behind the cab
    for y, col in ((-3.0, (150, 46, 30)), (0.0, P.olive), (3.0, (150, 46, 30))):
        m.add(_barrel(3.5, y, 5.6, P, col, 1.4, 3.6))
    m.add(box_at(1.6, -4.6, 7.2, 2.1, 4.6, 7.8, P.gun))                       # strap
    # rear stabiliser jacks (brace the truck for the throw)
    for s in (-1, 1):
        m.add(beam((-12.0, s * 5.0, 4.8), (-12.6, s * 7.4, 0.8), 1.1, 1.1, P.gun))
        m.add(box_at(-13.6, s * 7.4 - 1.0, 0.0, -11.6, s * 7.4 + 1.0, 0.8, P.metal))
    m.add(_stack(5.2, -4.4, 5.6, 11.6, P, 0.8))                                # exhaust
    if coal:
        m.add(cylinder(0.6, 4.0, 6, P.gun, x=6.6, y=4.2, z=12.2))
    else:
        for y in (-3.2, 0.0, 3.2):
            m.add(_spike((14.4, y, 4.8), (17.0, y, 5.0), 0.6, P.metal2))
        m.add(_skull(12.8, 4.9, 6.6, 2.2, P))
    variants = {pose: _catapult_turret(P, coal, pose) for pose in CATAPULT_POSES if pose}
    return UnitModel(body=m, turret=_catapult_turret(P, coal, ""), turret_mount=(-6.0, 0.0),
                     muzzle=(-3.4, 22.0), turret_variants=variants,
                     lazy_variants=tuple(variants))


def _flame_tank(f, P) -> UnitModel:
    """Raiders' Flame Tank (section 39): a light tracked hull with a fuel tank on the back and a
    turret whose long nozzle spits the flame."""
    P = _paint(P, f)
    red = (186, 62, 40)
    m = Model()
    for yc in (-7.0, 7.0):
        m.add(_track(-13.0, 13.0, yc, 4.4, 5.4, P, 5))
    m.add(box_at(-12.0, -4.75, 1.8, 11.4, 4.75, 5.4, P.rust2))
    m.add(prism_y([(-13.0, 5.4), (11.4, 5.4), (14.0, 6.4), (7.4, 8.6), (-12.4, 8.6)], -6.4, 6.4,
                  P.rust))
    for s in (-1, 1):                               # fenders from odd plates
        cols = (P.rust3, P.rust, P.blue) if s < 0 else (P.rust, P.plate, P.rust3)
        for (x0, x1), col in zip(((-13.0, -5.0), (-4.8, 3.2), (3.4, 11.4)), cols):
            m.add(prism_x([(s * 6.4, 5.4), (s * 9.2, 5.4), (s * 9.2, 6.8), (s * 8.2, 7.8),
                           (s * 6.4, 7.8)], x0, x1, col))
        m.add(prism_y([(11.4, 5.4), (13.6, 4.6), (11.4, 7.2)], min(s * 6.4, s * 9.2),
                      max(s * 6.4, s * 9.2), P.rust2))
        m.add(box_at(5.0, s * 5.0 - 1.4, 8.4, 8.2, s * 5.0 + 1.4, 9.0, (0, 0, 0), team=True))
    m.add(_lamps(12.4, (-4.6, 4.6), 7.9, P, 0.9))
    m.add(_hatch(6.6, 0.0, 8.5, 1.3, P.metal2, P))
    # pressure bottles lying in a cradle on the rear deck, valves and hoses
    for y, col in ((-4.0, red), (0.0, P.olive), (4.0, red)):
        m.add(cyl_between((-11.6, y, 10.7), (-6.4, y, 10.7), 1.85, 11, col, shine=0.25))
        m.add(cyl_between((-6.4, y, 10.7), (-5.5, y, 10.7), 1.85, 11, col, r1=0.8, outline=False))
        m.add(cyl_between((-9.6, y, 10.7), (-8.8, y, 10.7), 1.95, 11, P.hazard, outline=False))
        m.add(box_at(-5.6, y - 0.4, 10.3, -4.8, y + 0.4, 11.1, P.metal2, outline=False))
    for x in (-10.8, -7.4):
        m.add(box_at(x - 0.4, -5.6, 8.6, x + 0.4, 5.6, 9.4, P.gun))
    m.add(_stack(-12.2, -7.2, 7.6, 6.0, P, 0.8))
    for y in (-3.0, 0.0, 3.0):
        m.add(_spike((13.2, y, 6.0), (15.8, y, 6.1), 0.6, P.metal2))
    t = Model()
    t.add(cylinder(4.2, 0.9, 12, P.gun, z=8.6))
    t.add(_plan([(9.4, -4.4, 3.6, 3.2, (1.6, 1.2), (1.0, 0.8)),
                 (11.0, -4.6, 3.9, 3.5, (1.6, 1.2), (1.0, 0.8)),
                 (13.0, -3.6, 2.4, 2.6, (1.2, 0.8), (0.8, 0.6))], P.rust3))
    t.add(_hatch(-1.0, 0.0, 13.0, 1.4, P.metal2, P))
    t.add(box_at(3.2, -1.9, 9.6, 4.6, 1.9, 12.6, P.plate))                    # heat shield
    t.add(cyl_between((4.4, 0, 11.0), (12.8, 0, 11.0), 0.65, 8, P.gun))       # nozzle
    t.add(cyl_between((5.6, 0, 11.0), (10.4, 0, 11.0), 1.05, 8, P.metal2, outline=False))
    t.add(cyl_between((12.6, 0, 11.0), (14.6, 0, 11.0), 0.8, 8, (52, 46, 44), r1=1.4))
    t.add(cyl_between((-2.0, 3.0, 10.4), (6.4, 1.4, 10.2), 0.35, 5, P.black, outline=False))  # hose
    t.add(cylinder(0.6, 1.3, 6, (255, 150, 40), x=13.4, y=1.7, z=11.6, emissive=True,
                   outline=False))                                            # pilot flame
    return UnitModel(body=m, turret=t, turret_mount=(0.0, 0.0), muzzle=(14.8, 11.0))


def _minelayer(f, P) -> UnitModel:
    """The Coalition's Minelayer (section 132): an armoured truck with two racks of land mines
    on its bed and a chute with a plough at the back."""
    coal = f == "coalition"
    P = _paint(P, f)
    body = P.main if coal else P.rust
    side = mix(body, (0, 0, 0), 0.18)
    m = Model()
    m.add(box_at(-13.0, -3.8, 2.2, 13.0, 3.8, 4.4, P.gun))
    for x in (8.8, -3.6, -9.8):
        for y in (-6.0, 6.0):
            m.add(_wheel(x, y, 3.2, 2.8, P))
    _cab(m, P, body, 5.4, 14.0, 5.6, 4.2, 8.2, 12.6)
    m.add(_lamps(14.1, (-4.0, 4.0), 6.4, P, 0.85))
    m.add(_cham(13.6, -5.4, 3.0, 14.8, 5.4, 4.8, P.metal2, 0.3))
    # bed with low armoured sides and hazard corners
    m.add(box_at(-13.2, -6.2, 4.6, 4.8, 6.2, 6.0, side))
    for s in (-1, 1):
        m.add(prism_y([(-12.4, 6.0), (4.4, 6.0), (3.4, 8.6), (-11.4, 8.6)], s * 6.0 - 0.5,
                      s * 6.0 + 0.5, body))
        m.add(box_at(-12.6, s * 6.0 - 0.7, 6.0, -10.8, s * 6.0 + 0.7, 7.4, P.hazard, outline=False))
        m.add(box_at(1.0, s * 6.1 - 0.7, 6.6, 3.6, s * 6.1 + 0.7, 8.0, (0, 0, 0), team=True))
    # mines: two rows of discs standing in racks
    disc, plate = (104, 112, 86), (150, 156, 126)
    for y in (-3.0, 3.0):
        m.add(box_at(-9.6, y - 2.6, 6.0, 3.6, y + 2.6, 6.8, P.gun, outline=False))
        for k in range(5):
            x = -8.6 + k * 2.7
            m.add(cyl_between((x, y, 9.0), (x + 1.3, y, 9.0), 2.4, 11, disc))
            m.add(cyl_between((x + 1.3, y, 9.0), (x + 1.7, y, 9.0), 1.3, 9, plate, outline=False))
        m.add(beam((-9.4, y, 11.7), (3.4, y, 11.7), 0.5, 0.5, P.metal2, outline=False))
    # chute and plough
    m.add(prism_y([(-9.8, 7.6), (-9.8, 6.4), (-16.0, 1.4), (-16.6, 2.4)], -2.4, 2.4, P.metal2))
    for s in (-1, 1):
        m.add(prism_y([(-9.8, 9.0), (-9.8, 6.4), (-16.0, 1.4), (-16.6, 3.8)], s * 2.7 - 0.3,
                      s * 2.7 + 0.3, P.hazard))
        m.add(prism_x([(s * 1.0, 0.3), (s * 4.6, 0.3), (s * 4.6, 2.6), (s * 1.0, 1.8)], -14.6, -13.8,
                      P.metal))
    m.add(cyl_between((-13.4, 0, 3.4), (-12.8, 0, 3.4), 2.0, 11, disc))            # one on its way
    m.add(_stack(4.6, -4.8, 6.0, 7.6, P, 0.6))
    m.add(cylinder(0.9, 1.0, 8, (255, 170, 50), x=8.6, y=2.6, z=12.6, emissive=True, outline=False))
    return UnitModel(body=m, muzzle=(-15.0, 2.0))


def _scavenger(f, P) -> UnitModel:
    """The Raiders' Scavenger (section 132): a patched truck with a claw crane over its nose,
    a small tank and a heap of scrap on the bed."""
    coal = f == "coalition"
    P = _paint(P, f)
    body = P.main if coal else P.rust
    red = (168, 58, 38)
    m = Model()
    m.add(box_at(-13.4, -3.8, 2.2, 12.0, 3.8, 4.4, P.gun))
    for x, r in ((7.8, 3.2), (-4.4, 3.5), (-10.4, 3.5)):
        for y in (-6.0, 6.0):
            m.add(_wheel(x, y, r, 3.0, P))
    _cab(m, P, body, 3.4, 11.6, 5.4, 4.2, 8.0, 12.0)
    m.add(_lamps(11.8, (-3.8, 3.8), 6.2, P, 0.85))
    for y in (-3.4, 0.0, 3.4):
        m.add(_spike((11.8, y, 4.4), (14.4, y, 4.2), 0.7, P.metal2))
    # bed with odd side plates
    m.add(box_at(-13.6, -6.2, 4.6, 2.8, 6.2, 5.8, P.rust2 if not coal else P.main2))
    for s, cols in ((-1, (P.plate, P.rust3)), (1, (P.blue, P.plate))):
        m.add(box_at(-13.4, s * 6.0 - 0.5, 5.8, -5.8, s * 6.0 + 0.5, 8.6, cols[0]))
        m.add(box_at(-5.6, s * 6.0 - 0.5, 5.8, 1.6, s * 6.0 + 0.5, 7.8, cols[1]))
        m.add(box_at(-3.6, s * 6.3 - 0.4, 6.0, -0.6, s * 6.3 + 0.4, 7.4, (0, 0, 0), team=True))
    # tank across the back
    m.add(cyl_between((-11.0, -5.0, 9.4), (-11.0, 5.0, 9.4), 2.9, 12, red, shine=0.25))
    for y in (-2.6, 2.6):
        m.add(cyl_between((-11.0, y - 0.4, 9.4), (-11.0, y + 0.4, 9.4), 3.05, 12, P.metal2,
                          outline=False))
    m.add(cylinder(0.9, 0.8, 8, P.metal2, x=-11.0, y=0, z=12.2, outline=False))
    # scrap heap: plates, a wheel, a pipe, a barrel
    m.add(prism_y([(-7.8, 5.8), (-1.6, 5.8), (-3.2, 9.0), (-6.6, 8.2)], 0.8, 4.8, P.metal))
    m.add(cyl_between((-6.8, 3.6, 8.8), (-5.4, 3.0, 9.4), 2.1, 10, P.tire))
    m.add(beam((-8.0, 1.4, 7.0), (-1.0, 4.6, 9.6), 0.8, 0.8, P.rust3))
    m.add(prism_y([(-4.6, 6.0), (-1.4, 6.6), (-1.8, 9.8), (-3.8, 9.2)], 3.2, 3.8, P.blue))
    # crane: post behind the cab, boom over the roof, claw on a cable
    m.add(cylinder(2.0, 3.2, 10, P.gun, x=-2.0, y=-2.6, z=5.8))
    m.add(box_at(-3.2, -3.8, 9.0, -0.8, -1.4, 13.4, P.hazard))
    boom0, elbow, tip = (-2.0, -2.6, 13.0), (5.6, -1.2, 18.2), (13.6, 0.0, 14.6)
    m.add(beam(boom0, elbow, 1.5, 1.5, P.hazard))
    m.add(beam(elbow, tip, 1.2, 1.2, P.hazard))
    m.add(cyl_between((-0.6, -2.4, 10.4), (3.8, -1.6, 15.8), 0.5, 6, P.metal2, outline=False))
    m.add(cyl_between(tip, (13.8, 0.0, 9.6), 0.3, 5, P.black, outline=False))
    m.add(cylinder(1.1, 1.2, 8, P.gun, x=13.8, y=0.0, z=8.6))
    for k in range(3):
        a = k * math.tau / 3 + 0.5
        cx, cy = 13.8 + math.cos(a) * 2.4, math.sin(a) * 2.4
        m.add(beam((13.8, 0.0, 8.8), (cx, cy, 7.2), 0.7, 0.7, P.metal2))
        m.add(beam((cx, cy, 7.2), (13.8 + math.cos(a) * 1.0, math.sin(a) * 1.0, 5.0), 0.6, 0.6,
                   P.metal2))
    m.add(_stack(2.4, 4.8, 5.8, 7.6, P, 0.8))
    return UnitModel(body=m, muzzle=(13.8, 6.0))


def _light_tank(f, P) -> UnitModel:
    """Raiders' light tank (section 117): a short tracked hull under welded scrap, a round
    turret with a stubby autocannon in a cooling jacket and its shell drum on the side."""
    P = _paint(P, f)
    brass = (214, 170, 78)
    m = Model()
    for yc in (-6.6, 6.6):
        m.add(_track(-12.0, 12.0, yc, 4.4, 5.4, P, 4))
    m.add(box_at(-11.0, -4.4, 1.8, 10.6, 4.4, 5.4, P.rust2))
    # hull: steep patched nose, flat deck, engine box at the back
    m.add(prism_y([(-12.0, 5.4), (10.6, 5.4), (13.0, 6.2), (8.0, 8.8), (-11.4, 8.8)], -6.0, 6.0,
                  P.rust))
    m.add(prism_y([(8.7, 8.7), (13.2, 6.4), (13.5, 6.9), (9.0, 9.2)], -5.0, 0.6, P.plate))
    m.add(prism_y([(9.2, 8.5), (13.2, 6.4), (13.5, 6.9), (9.5, 9.0)], 1.2, 5.0, P.blue))
    for s in (-1, 1):                               # side skirts from odd plates, a gap for the wheels
        cols = (P.rust3, P.plate, P.rust) if s < 0 else (P.blue, P.rust3, P.rust)
        for (x0, x1), col in zip(((-12.0, -4.6), (-4.4, 2.8), (3.0, 10.6)), cols):
            m.add(prism_x([(s * 6.0, 5.4), (s * 8.9, 5.4), (s * 8.9, 6.6), (s * 7.8, 8.0),
                           (s * 6.0, 8.0)], x0, x1, col))
        m.add(box_at(-9.6, s * 9.1 - 0.2, 3.0, -1.0, s * 9.1 + 0.2, 6.0, mix(cols[0], P.dust, 0.3)))
        m.add(box_at(4.8, s * 7.4 - 1.3, 8.0, 8.4, s * 7.4 + 1.3, 8.6, (0, 0, 0), team=True))
    m.add(_lamps(12.0, (-4.2, 4.2), 7.8, P, 0.9))
    m.add(_cham(-11.4, -4.8, 8.8, -6.6, 4.8, 10.4, P.rust2, 0.5))          # engine box
    m.add(_grille(-11.0, -3.0, -7.2, 3.0, 10.4, P, 4))
    for y in (-5.6, 5.6):
        m.add(_stack(-11.2, y, 8.0, 5.6, P, 0.75))
    for y in (-2.6, 2.6):
        m.add(_spike((12.6, y, 5.8), (15.2, y, 5.9), 0.6, P.metal2))
    t = Model()
    t.add(cylinder(4.9, 0.9, 14, P.gun, z=8.8))
    t.add(cylinder(4.8, 2.6, 14, P.rust3, z=9.7))                          # round cast turret
    t.add(cylinder(3.9, 1.1, 14, P.rust, z=12.3))
    t.add(_hatch(-1.6, 1.0, 13.4, 1.4, P.metal2, P))
    t.add(box_at(-4.9, -2.0, 10.4, -4.1, 2.0, 12.2, (0, 0, 0), team=True))
    t.add(_cham(3.4, -2.2, 9.8, 6.2, 2.2, 13.0, P.plate, 0.5))             # mantlet
    t.add(cyl_between((6.0, 0, 11.4), (11.4, 0, 11.4), 1.45, 10, P.metal2))  # cooling jacket
    for x in (7.2, 8.8, 10.4):
        t.add(cyl_between((x, 0, 11.4), (x + 0.5, 0, 11.4), 1.6, 10, P.gun, outline=False))
    t.add(cyl_between((11.4, 0, 11.4), (16.4, 0, 11.4), 0.9, 8, P.gun))
    t.add(cyl_between((16.2, 0, 11.4), (18.6, 0, 11.4), 1.45, 8, P.metal))  # muzzle brake
    t.add(cyl_between((17.0, 0, 11.4), (17.6, 0, 11.4), 1.6, 8, P.black, outline=False))
    # shell drum on the left, brass shells showing, and the feed chute
    t.add(cyl_between((0.0, -6.6, 11.2), (4.0, -6.6, 11.2), 2.3, 12, P.olive))
    t.add(cyl_between((4.0, -6.6, 11.2), (4.3, -6.6, 11.2), 1.8, 12, P.black, outline=False))
    for a in range(6):
        y, z = -6.6 + 1.2 * math.cos(a * math.pi / 3), 11.2 + 1.2 * math.sin(a * math.pi / 3)
        t.add(cyl_between((4.2, y, z), (4.9, y, z), 0.42, 6, brass, r1=0.15, outline=False))
    t.add(beam((2.0, -5.0, 12.6), (3.8, -1.8, 12.6), 1.6, 0.8, P.gun))
    t.add(_roll(-5.6, -2.6, 2.6, 10.0, 0.8, P.stow))
    return UnitModel(body=m, turret=t, turret_mount=(-0.5, 0.0), muzzle=(18.6, 11.4))


_NV_BOOT = (150, 58, 46)            # Coalition antifouling red under the boot-top
_NV_BOOT_TOP = (56, 56, 60)         # the black boot-top stripe
_NV_FOUL = (92, 66, 46)             # Raiders: fouled, rust-black bottom
_NV_SOOT = (30, 28, 26)
_NV_LIFEBOAT = (222, 112, 42)
_NV_RAFT = (226, 222, 210)
_NV_RUST = (158, 84, 46)
_NV_RUST_DK = (82, 46, 30)
_NV_NONSKID = (104, 110, 110)
_NV_GREY = (152, 162, 166)          # Coalition haze grey
_NV_GREY2 = (178, 186, 186)
_NV_GREY3 = (112, 120, 126)
_NV_TYRE = (30, 30, 30)


#: weathered but readable paint for the ships (section 106)
_SHIP_PAINT = {
    "coalition": dict(main=(134, 144, 92), main2=(160, 164, 114), dark=(86, 92, 78),
                      metal=(122, 130, 134), metal2=(172, 178, 176), gun=(78, 82, 86),
                      black=(48, 48, 50), glass=(110, 170, 204), concrete=(190, 190, 176),
                      olive=(124, 130, 82), plate=(154, 158, 144)),
    "raiders": dict(main=(178, 100, 58), dark=(104, 72, 54), rust=(192, 104, 58),
                    rust2=(156, 88, 54), rust3=(212, 142, 80), metal=(136, 128, 116),
                    metal2=(178, 168, 148), gun=(80, 74, 70), black=(48, 44, 42),
                    glass=(150, 188, 164), plate=(172, 162, 138), olive=(124, 126, 84),
                    blue=(104, 128, 146), wood=(164, 128, 86)),
}


def _ship_paint(P, f: str) -> SimpleNamespace:
    """The palette with the ships' own colours."""
    q = SimpleNamespace(**vars(P))
    vars(q).update(_SHIP_PAINT[f])
    return q


class _Hull:
    """A ship hull built from convex pieces: the antifouling boot, the main hull
    aft of ``xq`` and a raised forecastle (``rise``) tapering to a raked bow at
    ``xb``.  The sides flare from ``half_wl`` at the water line (z = 0) to
    ``half`` at the deck (``zd``).  ``side`` / ``streak`` / ``plate`` hug the
    flat midbody side (``xs`` + 1 .. ``xf``)."""

    def __init__(self, m: Model, *, xs, xq, xf, xb, half, zd, rise, hullc, deckc, bootc,
                 fdeckc=None, wl=1.5, boot_top=_NV_BOOT_TOP, transom=0.9, nose=0.55,
                 blunt=False):
        self.m, self.xs, self.xq, self.xf, self.xb = m, xs, xq, xf, xb
        self.half, self.zd, self.rise, self.wl = half, zd, rise, wl
        self.hw = half * 0.84
        hw, tw = self.hw, transom
        xm = xf + (xb - xf) * 0.55

        def ring(z, hh, rake):
            """Outline at height z (half beam hh); the stem rakes forward with z."""
            st = xs + 0.6 - rake * 0.4
            if blunt:
                return [(st, -hh * tw), (xb - 1.4 + rake, -hh), (xb - 0.6 + rake, -hh * nose),
                        (xb - 0.6 + rake, hh * nose), (xb - 1.4 + rake, hh), (st, hh * tw)]
            return [(st, -hh * tw), (xf, -hh), (xm + rake * 0.3, -hh * 0.62),
                    (xb - 3.4 + rake, 0.0), (xm + rake * 0.3, hh * 0.62), (xf, hh), (st, hh * tw)]

        def lift(pts, z):
            return [(x, y, z) for x, y in pts]
        self.outline = ring(0.0, hw, 0.0)          # what the view's foam hugs
        z1, z2 = wl * 0.55, wl
        r1 = ring(z1, self.y_at(z1), 0.2)
        r2 = ring(z2, self.y_at(z2), 0.4)
        m.add(hull(lift(self.outline, 0.0) + lift(r1, z1), bootc))
        m.add(hull(lift(r1, z1) + lift(r2, z2), boot_top))
        if blunt:
            top = ring(zd, half, 1.4)
            m.add(hull(lift(r2, z2) + lift(top, zd), hullc))
            ins = [(x + (0.6 if x < 0 else -0.6), y * (half - 0.6) / half) for x, y in top]
            m.add(prism_z(ins, zd, zd + 0.3, deckc))
            self.fz = self.dz = zd + 0.3
            return
        ywl = self.y_at(wl)
        # main hull aft of the forecastle (flat sheer)
        m.add(hull([(xs + 0.4, -ywl * tw, wl), (xq, -ywl, wl), (xq, ywl, wl),
                    (xs + 0.4, ywl * tw, wl), (xs - 0.4, -half * tw, zd), (xq, -half, zd),
                    (xq, half, zd), (xs - 0.4, half * tw, zd)], hullc))
        # forecastle: raised, flared, raked stem
        fz = zd + rise
        bow_hw = half * nose
        m.add(hull([(xq, -ywl, wl), (xf, -ywl, wl), (xm, -ywl * 0.6, wl),
                    (xb - 3.0, 0.0, wl), (xm, ywl * 0.6, wl), (xf, ywl, wl), (xq, ywl, wl),
                    (xq, -half, fz), (xf, -half, fz), (xm + 1.0, -bow_hw * 1.25, fz),
                    (xb, 0.0, fz), (xm + 1.0, bow_hw * 1.25, fz), (xf, half, fz),
                    (xq, half, fz)], hullc))
        ins = 0.6
        m.add(prism_z([(xs + 0.2, -(half * tw - ins)), (xq, -(half - ins)), (xq, half - ins),
                       (xs + 0.2, half * tw - ins)], zd, zd + 0.3, deckc))
        m.add(prism_z([(xq, -(half - ins)), (xf, -(half - ins)),
                       (xm + 1.0, -(bow_hw * 1.25 - ins)), (xb - 1.6, 0.0),
                       (xm + 1.0, bow_hw * 1.25 - ins), (xf, half - ins), (xq, half - ins)],
                      fz, fz + 0.3, fdeckc or deckc))
        self.fz = fz + 0.3
        self.dz = zd + 0.3

    def y_at(self, z: float) -> float:
        """Half beam of the flat midbody at height ``z``."""
        return self.hw + (self.half - self.hw) * max(0.0, min(1.0, z / self.zd))

    def side(self, x0, x1, z0, z1, s, color, out=0.08, th=0.16, **kw) -> None:
        """A thin plate lying on the side ``s`` (-1 port / +1 starboard)."""
        y0, y1 = self.y_at(z0) + out, self.y_at(z1) + out
        pts = []
        for x in (x0, x1):
            for (y, z) in ((y0, z0), (y1, z1)):
                pts += [(x, s * y, z), (x, s * (y + th), z)]
        self.m.add(hull(pts, color, outline=False, **kw))

    def streak(self, x, s, ztop, length, color, w=0.9) -> None:
        self.side(x, x + w, max(0.05, ztop - length), ztop, s, color, out=0.1)

    def rail(self, x0, x1, s, z, color, posts=3, y=None, h=1.5) -> None:
        """Deck railing along a side: a top rail and a few posts."""
        yy = s * ((self.half - 0.5) if y is None else y)
        self.m.add(beam((x0, yy, z + h), (x1, yy, z + h), 0.3, 0.3, color, outline=False,
                        fragile=True))
        for i in range(posts):
            x = x0 + (x1 - x0) * (i + 0.5) / posts
            self.m.add(beam((x, yy, z), (x, yy, z + h), 0.25, 0.25, color, outline=False,
                            fragile=True))


def _weather(H: _Hull, rng, coal: bool, n: int, x0: float, x1: float) -> None:
    """Rust streaks running down the hull sides from the deck edge / scuppers."""
    for s in (-1, 1):
        for _ in range(n):
            x = rng.uniform(x0, x1)
            ln = rng.uniform(0.35, 0.8) * (H.zd - H.wl)
            col = mix(_NV_RUST, _NV_RUST_DK, rng.uniform(0.0, 0.6)) if not coal else \
                mix(_NV_RUST, (110, 108, 100), rng.uniform(0.3, 0.6))
            H.streak(x, s, H.zd - 0.1, ln, col, w=rng.uniform(0.5, 1.1))


def _plating(H: _Hull, rng, coal: bool, base, x0: float, x1: float) -> None:
    """Plating: a seam along the midbody; the Raiders weld on odd patch plates."""
    seam = mix(base, (20, 20, 20), 0.35)
    zc = H.wl + (H.zd - H.wl) * 0.5
    for s in (-1, 1):
        H.side(x0, x1, zc, zc + 0.3, s, seam, out=0.05, th=0.08)
        if coal:
            continue
        x = x0 + rng.uniform(0, 3)
        while x < x1 - 3:
            w = rng.uniform(2.5, 5.5)
            z0 = rng.uniform(H.wl + 0.2, zc)
            z1 = min(H.zd - 0.3, z0 + rng.uniform(1.4, 2.6))
            H.side(x, min(x1, x + w), z0, z1, s, _rusty(rng, base), out=0.18, th=0.2)
            x += w + rng.uniform(1.5, 5.0)


def _lifeboat(m: Model, x: float, y: float, z: float, col, ln: float = 3.6) -> None:
    m.add(hull([(x - ln / 2, y - 0.9, z), (x + ln / 2, y - 0.6, z), (x + ln / 2, y + 0.6, z),
                (x - ln / 2, y + 0.9, z), (x - ln / 2 + 0.3, y - 0.8, z + 1.3),
                (x + ln / 2 - 0.4, y - 0.4, z + 1.3), (x + ln / 2 - 0.4, y + 0.4, z + 1.3),
                (x - ln / 2 + 0.3, y + 0.8, z + 1.3)], col, fragile=True))


def _funnel(m: Model, x: float, y: float, z: float, r: float, h: float, col, coal: bool,
            team_band: bool = True) -> None:
    """A funnel with a team band and a sooty top."""
    m.add(frustum(r, r * 0.9, h, 8, col, x=x, y=y, z=z))
    if team_band:
        m.add(frustum(r * 0.92, r * 0.9, h * 0.18, 8, (0, 0, 0), x=x, y=y, z=z + h * 0.55,
                      team=True))
    m.add(frustum(r * 0.9, r * 0.86, h * 0.2, 8, _NV_SOOT, x=x, y=y, z=z + h))
    m.add(cylinder(r * 0.55, 0.15, 6, (12, 12, 12), x=x, y=y, z=z + h * 1.2, outline=False))


def _sooty(m: Model, x: float, y: float, z: float, r: float, h: float, col) -> None:
    """A Raider's exhaust stack: a pipe with a black, burnt top."""
    m.add(cylinder(r, h, 6, col, x=x, y=y, z=z))
    m.add(cylinder(r * 1.05, h * 0.25, 6, _NV_SOOT, x=x, y=y, z=z + h * 0.8))


def _tyres(H: _Hull, xs: List[float], z: float) -> None:
    """Old tyres hung over the side as fenders (Raiders)."""
    for s in (-1, 1):
        for x in xs:
            y = s * (H.y_at(z) + 0.5)
            H.m.add(cyl_between((x, y - 0.35 * s, z), (x, y + 0.35 * s, z), 0.9, 6, _NV_TYRE,
                                fragile=True))


# ---------------------------------------------------------------------------
# slewing repair cranes (section 95): the Main Dock's tower crane, the support
# ship's telescopic deck crane
# ---------------------------------------------------------------------------

def _hook_block(P, coal: bool, s: float = 1.0) -> Model:
    """A crane's hook block: sheave housing with a hazard band and the hook below
    (origin: where the cable ends)."""
    m = Model()
    body = P.hazard if coal else P.rust3
    m.add(box_at(-1.3 * s, -1.0 * s, -2.6 * s, 1.3 * s, 1.0 * s, 0.0, body))
    m.add(box_at(-1.4 * s, -1.1 * s, -1.6 * s, 1.4 * s, 1.1 * s, -1.0 * s, P.black,
                 outline=False))
    m.add(cylinder(0.55 * s, 1.5 * s, 6, P.gun, z=-4.1 * s))
    m.add(box_at(-0.3 * s, -1.2 * s, -4.4 * s, 0.9 * s, 1.2 * s, -3.7 * s, P.gun))
    return m


#: the Main Dock's crane: mast centre in footprint coordinates and the height of
#: its slewing ring
DOCK_CRANE_MOUNT = (48.0, 50.0)
DOCK_CRANE_Z = 29.0
#: its jib: the length of the fixed outer jib from the mast, how far the inner jib
#: slides out of it, and the parked heading (over the repair berth, inside the quay)
DOCK_JIB = 55.0
DOCK_JIB_OUT = 40.0
DOCK_CRANE_PARK = math.radians(42.0)
#: pixel fit of the jib's slim chords (0.9 px): the top sits this much above the
#: mast's ring and ``DOCK_JIB_OFF`` beside the slewing axis, so that the chords of
#: a jib along the screen's rows or columns fall on whole pixels - straddling two
#: each, they washed out from hazard yellow to olive at those headings
DOCK_CRANE_LIFT = 0.5 / HEIGHT_SCALE
DOCK_JIB_OFF = 0.5


def _dock_crane_mast(m: Model, P, coal: bool, rng) -> None:
    """The fixed part of the Main Dock's crane: a concrete foot, a lattice mast with
    a ladder and the slewing ring (part of the building model)."""
    cx, cy = DOCK_CRANE_MOUNT
    zq, zt = 2.6, DOCK_CRANE_Z
    post = P.hazard if coal else P.rust3
    brace = mix(post, (30, 26, 20), 0.35)
    m.add(box_at(cx - 6.0, cy - 6.0, zq, cx + 6.0, cy + 6.0, zq + 1.4,
                 P.concrete2 if coal else P.concrete3))
    for k in range(4):                                         # warning corners
        sx, sy = (-1, 1, 1, -1)[k], (-1, -1, 1, 1)[k]
        m.add(box_at(cx + sx * 6.0 - 1.2, cy + sy * 6.0 - 1.2, zq + 1.4, cx + sx * 6.0 + 1.2,
                     cy + sy * 6.0 + 1.2, zq + 1.6, P.hazard if k % 2 == 0 else P.black,
                     outline=False))
    h = 3.4
    corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
    for x, y in corners:
        m.add(box_at(cx + x - 0.7, cy + y - 0.7, zq + 1.4, cx + x + 0.7, cy + y + 0.7, zt - 1.2,
                     post if coal else _rusty(rng, post)))
    n = 4
    for i in range(n):
        z0 = zq + 1.4 + (zt - 2.6 - zq) * i / n
        z1 = zq + 1.4 + (zt - 2.6 - zq) * (i + 1) / n
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            if (i + k) % 2:
                a, b = b, a
            m.add(beam((cx + a[0], cy + a[1], z0), (cx + b[0], cy + b[1], z1), 0.55, 0.55, brace,
                       outline=False))
            m.add(beam((cx + a[0], cy + a[1], z1), (cx + b[0], cy + b[1], z1), 0.5, 0.5, brace,
                       outline=False))
    m.add(box_at(cx - 0.5, cy + h + 0.5, zq + 1.4, cx + 0.5, cy + h + 0.9, zt - 1.2,   # ladder
                 P.metal2, outline=False))
    m.add(box_at(cx - 4.4, cy - 4.4, zt - 1.2, cx + 4.4, cy + 4.4, zt - 0.5, P.dark))
    m.add(cylinder(4.0, 0.5, 12, P.gun, x=cx, y=cy, z=zt - 0.5))


def _lattice(m: Model, xa: float, xb: float, half: float, zb: float, za: float, ze: float,
             n: int, chord, brace, w: float = 0.9, top=None) -> None:
    """A triangular lattice girder along +x from ``xa`` to ``xb``: two bottom chords
    at ``zb`` (``half`` apart from the middle), a top chord falling from ``za`` to
    ``ze`` and ``n`` bays of diagonals."""
    for sy in (-1, 1):
        m.add(beam((xa, sy * half, zb), (xb, sy * half, zb), w, w, chord, outline=False))
    m.add(beam((xa, 0.0, za), (xb, 0.0, ze), w, w, top or chord, outline=False))
    for i in range(n):
        x0 = xa + (xb - xa) * i / n
        x1 = xa + (xb - xa) * (i + 1) / n
        xm = (x0 + x1) / 2
        zm = za + (ze - za) * (xm - xa) / (xb - xa)
        for sy in (-1, 1):
            m.add(beam((x0, sy * half, zb), (xm, 0.0, zm), 0.5, 0.5, brace, outline=False))
            m.add(beam((xm, 0.0, zm), (x1, sy * half, zb), 0.5, 0.5, brace, outline=False))
        m.add(beam((x1, -half, zb), (x1, half, zb), 0.5, 0.5, brace, outline=False))


def _dock_crane(f, P) -> CraneModel:
    """The Main Dock's repair crane (section 95): a tower crane top - machinery
    house, counter-jib with its ballast, cab, tower head with tie rods and a lattice
    jib with a telescopic outer length: the trolley runs out, the inner jib slides
    out of the outer one under it, and the hook comes down over the ship.
    Coalition: clean hazard-yellow steel, a white inner jib with a red tip;
    Raiders: a rusty jib with barrier stripes and a bright top chord, a salvaged
    yellow inner jib with a bare-metal tip, oil-drum ballast, sheet roofs."""
    coal = f == "coalition"
    rng = random.Random(5751 if coal else 5752)
    z0 = DOCK_CRANE_Z + DOCK_CRANE_LIFT
    jc = P.hazard if coal else P.rust3
    jd = mix(jc, (30, 26, 20), 0.4)
    jt = jc if coal else mix(P.rust3, (255, 226, 170), 0.45)      # top chord (Raiders: lit edge)
    t = Model()
    sh = Model()                                                  # plain stand-in for the shadow
    t.add(cylinder(4.2, 1.0 + DOCK_CRANE_LIFT, 12, P.dark, z=DOCK_CRANE_Z))     # turntable
    t.add(box_at(-17.5, -2.7, z0 + 1.0, 5.0, 2.7, z0 + 1.8, P.metal if coal else P.rust2))
    sh.add(box_at(-17.5, -3.3, z0 - 1.0, 5.0, 3.3, z0 + 5.6, P.dark))
    # machinery house on the counter-jib
    house = P.white if coal else P.rust
    t.add(box_at(-11.5, -3.1, z0 + 1.8, -3.5, 3.1, z0 + 5.6, house))
    t.add(box_at(-11.7, -3.25, z0 + 3.2, -3.3, 3.25, z0 + 4.2, (0, 0, 0), team=True,
                 outline=False))
    if coal:
        t.add(box_at(-11.0, -2.6, z0 + 5.6, -4.0, 2.6, z0 + 6.0, P.concrete2))
        t.add(cylinder(0.8, 0.7, 6, P.metal2, x=-9.0, y=-1.2, z=z0 + 6.0))
    else:
        for i in range(4):                                                      # sheet roof
            x = -11.9 + i * 2.2
            t.add(box_at(x, -3.5, z0 + 5.6, x + 1.5, 3.5, z0 + 6.1, _rusty(rng, P.rust)))
        t.add(cylinder(0.5, 2.6, 5, P.gun, x=-10.0, y=2.0, z=z0 + 6.1))         # exhaust
    # ballast at the tail
    if coal:
        for i in range(3):
            x = -17.6 + i * 1.9
            t.add(box_at(x, -3.3, z0 - 1.4, x + 1.6, 3.3, z0 + 3.6,
                         P.concrete if i % 2 == 0 else P.concrete2))
    else:
        for (x, c) in ((-17.4, P.red), (-14.6, P.blue)):
            t.add(cyl_between((x + 1.2, -3.4, z0 + 0.4), (x + 1.2, 3.4, z0 + 0.4), 1.5, 8,
                              _rusty(rng, c)))
        t.add(cyl_between((-14.8, -3.0, z0 + 2.8), (-14.8, 3.0, z0 + 2.8), 1.4, 8,
                          _rusty(rng, P.olive)))
    # cab slung beside the mast, glazed to the front
    cabc = P.white if coal else P.metal
    t.add(box_at(0.5, 2.9, z0 - 2.0, 6.0, 6.8, z0 + 2.0, cabc))
    t.add(box_at(6.0, 3.3, z0 - 0.6, 6.3, 6.4, z0 + 1.5, P.glass, shine=0.9, outline=False))
    t.add(box_at(2.6, 6.8, z0 - 0.4, 5.6, 7.05, z0 + 1.5, P.glass, shine=0.6, outline=False))
    t.add(box_at(0.3, 2.7, z0 + 2.0, 6.3, 7.0, z0 + 2.4, P.hazard))
    sh.add(box_at(0.5, 2.9, z0 - 2.0, 6.0, 6.8, z0 + 2.0, P.dark))
    # tower head and tie rods
    apex = (0.0, 0.0, z0 + 12.5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            t.add(beam((sx * 2.6, sy * 2.2, z0 + 1.8), apex, 0.8, 0.8, jc, outline=False))
    t.add(box_at(-0.8, -0.8, z0 + 11.8, 0.8, 0.8, z0 + 13.2, jc))
    # the outer jib (fixed): two bottom chords, a top chord, lattice diagonals
    x0, x1 = 3.0, DOCK_JIB
    zb = z0 + 1.6
    zr, ze = zb + 3.6, zb + 2.9                    # top chord height at the root / the end
    half = 2.0
    _lattice(t, x0, x1, half, zb, zr, ze, 9, jc, jd, top=jt)
    sh.add(box_at(x0, -half, zb, x1, half, zb + 0.6, P.dark))
    for k, xh in enumerate((x0 + 10.0, x0 + 31.0)):  # warning bands (Raiders: off a road barrier)
        if coal and k == 0:
            continue
        t.add(box_at(xh - 1.4, -half - 0.5, zb - 0.45, xh + 1.4, half + 0.5, zb + 0.6,
                     P.black if coal else P.hazard))
        t.add(box_at(xh - 0.45, -half - 0.55, zb - 0.5, xh + 0.45, half + 0.55, zb + 0.65,
                     P.hazard if coal else P.black, outline=False))
    # the collar the inner jib slides through
    t.add(box_at(x1 - 1.0, -half - 0.5, zb - 0.6, x1 + 0.6, half + 0.5, zb + 0.4,
                 P.dark if coal else P.gun))
    for sy in (-1, 1):
        t.add(beam((x1 - 0.2, sy * (half + 0.2), zb), (x1 - 0.2, 0.0, ze + 0.4), 0.7, 0.7,
                   P.dark if coal else P.gun, outline=False))
    rod = P.gun
    for xr in (27.0, x1 - 3.0):
        zc = zr + (ze - zr) * (xr - x0) / (x1 - x0)
        t.add(cyl_between(apex, (xr, 0.0, zc), 0.28, 4, rod, outline=False))
    for sy in (-1, 1):
        t.add(cyl_between(apex, (-16.0, sy * 2.4, z0 + 1.8), 0.28, 4, rod, outline=False))
    # the inner jib: a slimmer lattice that slides out of the outer one
    inner = Model()
    ic = P.white if coal else P.hazard
    idk = mix(ic, (30, 26, 20), 0.45)
    xa, xb = DOCK_JIB - 44.0, DOCK_JIB + 3.0
    _lattice(inner, xa, xb, 1.15, zb + 0.35, zb + 2.5, zb + 2.2, 8, ic, idk, w=0.8)
    inner.add(box_at(xb - 0.3, -1.9, zb - 0.3, xb + 1.3, 1.9, zb + 2.9,
                     P.red if coal else mix(P.metal2, (255, 255, 255), 0.35)))
    inner_sh = Model([box_at(xa, -1.2, zb + 0.3, xb + 1.3, 1.2, zb + 0.9, P.dark)])
    # the trolley: a saddle over the jib (cheeks outside the chords, a bridge with
    # the hoist drum over the top chord), so it shows from above
    tr = Model()
    r0, r1 = 11.0, DOCK_JIB + DOCK_JIB_OUT
    trc = P.red if coal else P.hazard
    for sy in (-1, 1):
        tr.add(box_at(r0 - 2.3, sy * 3.3 - 0.6, zb - 1.9, r0 + 2.3, sy * 3.3 + 0.6, zb + 4.2,
                      P.dark if coal else P.gun))
    tr.add(box_at(r0 - 1.8, -3.9, zb + 4.2, r0 + 1.8, 3.9, zb + 5.0, trc))
    tr.add(cyl_between((r0, -1.6, zb + 5.7), (r0, 1.6, zb + 5.7), 0.9, 6, P.gun))
    # (see DOCK_JIB_OFF)
    t, sh, inner, inner_sh, tr = (x.move(0.0, DOCK_JIB_OFF)
                                  for x in (t, sh, inner, inner_sh, tr))
    return CraneModel(top=t, mount=DOCK_CRANE_MOUNT,
                      slides=[CraneSlide(inner, DOCK_JIB_OUT / (r1 - r0), shade=inner_sh),
                              CraneSlide(tr, 1.0, over=True)],
                      hook=_hook_block(P, coal, 1.25), reach0=r0, reach1=r1,
                      tip_z0=zb - 1.9, tip_z1=zb - 1.9, park=DOCK_CRANE_PARK,
                      lamp=(0.0, 0.0, z0 + 13.6), slew=1.1, gate=1.1, rotations=192,
                      shade=sh)


#: the support ship's deck crane: pedestal position in body space and its height
#: above the deck
DECK_CRANE_MOUNT = (6.6, 0.0)
DECK_CRANE_H = 6.2
#: how far each of its three inner boom sections runs out of the one around it
DECK_BOOM_STEP = 10.6


def _deck_crane(f, P, zp: float) -> CraneModel:
    """The support ship's deck crane (section 95): a slewing house with a cab, a
    counterweight and an A-frame on the pedestal (top at ``zp``) and a four-section
    telescopic boom, stowed along the catwalk and run out over the work.
    Coalition: hazard yellow and white sections with dark collars, a red head;
    Raiders: rust, bare metal and a salvaged yellow section, a bright head."""
    coal = f == "coalition"
    rng = random.Random(5761 if coal else 5762)
    bc = P.hazard if coal else P.rust3
    lite = mix(P.metal2, (255, 250, 235), 0.4)
    t = Model()
    t.add(cylinder(2.1, 0.7, 8, P.dark if coal else P.gun, z=zp))
    t.add(box_at(-2.9, -2.1, zp + 0.7, 1.5, 2.1, zp + 3.5, bc if coal else _rusty(rng, P.rust)))
    t.add(box_at(-4.6, -1.9, zp + 0.5, -2.9, 1.9, zp + 3.0, P.dark if coal else P.gun))  # ballast
    t.add(box_at(1.5, 0.3, zp + 1.6, 1.75, 1.9, zp + 3.1, P.glass, shine=0.9, outline=False))
    t.add(box_at(-0.4, 2.1, zp + 1.7, 1.2, 2.3, zp + 3.1, P.glass, shine=0.6, outline=False))
    t.add(box_at(-2.6, -2.25, zp + 1.5, -0.6, -2.1, zp + 2.5, (0, 0, 0), team=True,
                 outline=False))
    # roof: hazard stripes (Coalition) / a rusty sheet with one barrier board
    t.add(box_at(-2.7, -1.9, zp + 3.5, 1.3, 1.9, zp + 3.8, bc if coal else P.metal2))
    for x in ((-2.4, -0.9) if coal else (-1.8,)):
        t.add(box_at(x, -1.95, zp + 3.8, x + 0.7, 1.95, zp + 3.9, P.black if coal else P.hazard,
                     outline=False))
    # telescopic boom along (ca, 0, sa) from the hinge behind the cab
    e = math.radians(10.0)
    ca, sa = math.cos(e), math.sin(e)
    hx, hz = -0.6, zp + 3.9

    def at(s_: float, dz: float = 0.0):
        return (hx + s_ * ca, 0.0, hz + s_ * sa + dz)

    def collar(m_: Model, s_: float, w: float, col) -> None:
        p0, p1 = at(s_ - 0.9), at(s_)
        m_.add(beam(p0, p1, w, w, col, outline=False))

    # A-frame over the house and its pendant to the boom, the luffing ram
    apex = (-2.6, 0.0, zp + 7.0)
    for sy in (-1, 1):
        t.add(beam((-3.2, sy * 1.7, zp + 3.5), apex, 0.5, 0.5, P.dark if coal else P.gun,
                   outline=False))
    # (two pendants to the boom's flanks near its root: one along the middle would
    # lie over the whole boom and blacken it whenever it points up or down the screen)
    px_, _, pz_ = at(3.6, 0.2)
    for sy in (-1, 1):
        t.add(cyl_between(apex, (px_, sy * 1.1, pz_), 0.2, 4, P.gun, outline=False))
    t.add(cyl_between((1.3, 0.0, zp + 1.6), at(6.5, -0.8), 0.45, 5, P.metal2, outline=False))
    # sections: the outer one on the top, three sliding out of it
    cols = ((bc, P.white, bc, P.white) if coal else
            (mix(P.rust3, (255, 214, 150), 0.4), lite, P.hazard, lite))
    wid = (2.3, 1.8, 1.4, 1.05)
    step = DECK_BOOM_STEP
    t.add(beam(at(0.0), at(12.6), wid[0], wid[0] - 0.2, cols[0]))
    collar(t, 12.6, wid[0] + 0.25, P.black if coal else P.gun)
    secs = []
    for k in (1, 2, 3):
        s0, s1 = 0.8 * k, 12.6 + 0.9 * k
        # (no dark edges: a section this slim would be all edge at 1x)
        mk = Model([beam(at(s0), at(s1), wid[k], wid[k] - 0.1, cols[k], outline=False)])
        if k < 3:
            collar(mk, s1, wid[k] + 0.25, P.black if coal else P.gun)
        secs.append(mk)
    tip = at(12.6 + 0.9 * 3)
    secs[2].add(box_at(tip[0] - 1.0, -1.0, tip[2] - 1.1, tip[0] + 0.8, 1.0, tip[2] + 0.8,
                       P.red if coal else P.hazard))
    ext = 3 * step
    return CraneModel(top=t, mount=DECK_CRANE_MOUNT,
                      slides=[CraneSlide(secs[2], 1.0), CraneSlide(secs[1], 2.0 / 3.0),
                              CraneSlide(secs[0], 1.0 / 3.0)],
                      hook=_hook_block(P, coal, 0.8), reach0=tip[0], reach1=tip[0] + ext * ca,
                      tip_z0=tip[2] - 1.1, tip_z1=tip[2] - 1.1 + ext * sa, park=math.pi,
                      lamp=(-2.6, 0.0, zp + 7.4), slew=1.7, gate=0.45, rotations=96,
                      outline=110)


def _oil_tanker(f, P) -> UnitModel:
    """Oil tanker (section 57): a long flat-decked hull with a flared, raised
    forecastle, a stern accommodation block with a bridge and wings, funnel,
    lifeboats, a cargo pipe run with a catwalk, tank hatches, a manifold with
    the deck crane and an anchor windlass.  Raiders: a rusty slop barge with
    welded patch plates, tyre fenders, a corrugated shack and a sooty stack."""
    coal = f == "coalition"
    P = _ship_paint(P, f)
    rng = random.Random(5701 if coal else 5702)
    m = Model()
    hullc = (92, 104, 114) if coal else P.rust2
    deckc = (176, 92, 68) if coal else (150, 122, 90)      # red oxide / bleached planks
    H = _Hull(m, xs=-18.0, xq=10.0, xf=12.0, xb=23.0, half=8.2, zd=4.6, rise=1.2, nose=0.42,
              hullc=hullc, deckc=deckc, bootc=_NV_BOOT if coal else _NV_FOUL,
              boot_top=_NV_BOOT_TOP if coal else (52, 44, 36))
    _plating(H, rng, coal, hullc, -16.0, 11.0)
    _weather(H, rng, coal, 3 if coal else 6, -15.0, 10.0)
    # team stripe along the sheer
    for s in (-1, 1):
        H.side(-17.0, 10.0, H.zd - 0.9, H.zd - 0.3, s, (0, 0, 0), out=0.12, th=0.1, team=True)
    dz = H.dz
    # hawse pipes / anchors with rust running down
    for s in (-1, 1):
        H.side(10.4, 11.6, H.zd + 0.2, H.zd + 1.0, s, P.black, out=0.12)
        H.streak(10.6, s, H.zd + 0.2, 3.2, _NV_RUST)
    # windlass + bow mast on the forecastle
    for s in (-1, 1):
        m.add(cylinder(0.8, 1.0, 6, P.dark, x=13.6, y=s * 2.2, z=H.fz))
    m.add(cyl_between((17.0, 0, H.fz), (17.0, 0, H.fz + 6.0), 0.25, 4, P.metal2, fragile=True))
    # cargo deck: pipe run, catwalk, hatches, manifold
    pipe = (206, 204, 192) if coal else P.metal2
    for x in (-8.4, -4.0, 0.0, 5.0, 9.4):                      # tank bulkhead seams
        m.add(box_at(x, -7.2, dz, x + 0.35, 7.2, dz + 0.06, mix(deckc, (24, 22, 20), 0.4),
                     outline=False))
    for s in (-1, 1):                                          # painted deck edge
        m.add(box_at(-8.4, s * 7.2 - 0.25, dz, 10.0, s * 7.2 + 0.25, dz + 0.1,
                     P.white if coal else P.hazard, outline=False))
    for y in (-1.6, 1.6):
        m.add(cyl_between((-8.0, y, dz + 0.5), (9.6, y, dz + 0.5), 0.45, 5, pipe,
                          outline=False))
    m.add(beam((-8.0, 0.0, dz + 1.8), (9.6, 0.0, dz + 1.8), 1.2, 0.3, P.hazard if coal
               else P.rust3))
    for x in (-6.5, -2.0, 2.5, 7.0):
        m.add(beam((x, 0.0, dz), (x, 0.0, dz + 1.8), 0.4, 0.4, P.dark, outline=False))
        if coal or x != 2.5:
            for s in (-1, 1):
                m.add(cylinder(0.9, 0.7, 8, P.metal2 if coal else _rusty(rng, P.rust),
                               x=x + 1.4, y=s * 4.6, z=dz))
    # manifold: cross pipes and valves amidships
    m.add(cyl_between((1.2, -6.8, dz + 0.6), (1.2, 6.8, dz + 0.6), 0.4, 5, pipe, outline=False))
    for s in (-1, 1):
        m.add(cylinder(0.6, 0.6, 6, P.red if coal else P.hazard, x=1.2, y=s * 6.0, z=dz + 0.6))
    # Raiders: mismatched scrap tanks welded onto the deck
    if not coal:
        for (cx, cy, r, col) in ((-4.0, -4.2, 1.8, P.blue), (5.0, 4.2, 2.0, P.rust3),
                                 (8.0, -4.6, 1.5, P.metal)):
            m.add(cyl_between((cx - 2.2, cy, dz + r), (cx + 2.2, cy, dz + r), r, 8, col))
        m.add(_barrel(-7.2, 5.6, dz, P, P.olive, r=1.1, h=2.4))
        m.add(_barrel(-7.0, 3.4, dz, P, r=1.1, h=2.4))
    # deck crane (section 95): in Constructor mode (variant "crane", section 69) the
    # pedestal on the centreline carries the slewing crane the view draws
    # (``UnitModel.crane``); in Tanker mode a low, capped pedestal stub
    craneb = P.hazard if coal else P.rust3
    px, py = DECK_CRANE_MOUNT
    crane = Model()
    crane.add(cylinder(2.2, 0.8, 8, P.dark if coal else P.rust2, x=px, y=py, z=dz))
    crane.add(cylinder(1.5, DECK_CRANE_H - 0.8, 8, craneb, x=px, y=py, z=dz + 0.8))
    crane.add(cylinder(1.9, 0.6, 8, P.dark if coal else P.gun, x=px, y=py,
                       z=dz + DECK_CRANE_H - 0.6))
    # (Constructor) welding gear and a spare-parts rack by the rail
    crane.add(box_at(3.0, -6.8, dz, 5.0, -5.4, dz + 1.6, P.dark))
    crane.add(cylinder(0.5, 1.8, 6, P.red if coal else P.hazard, x=4.4, y=-6.2, z=dz))
    crane.add(box_at(6.0, -6.9, dz, 9.0, -5.3, dz + 0.5, (150, 62, 42) if coal else P.metal))
    crane.add(box_at(6.2, -6.7, dz + 0.5, 8.8, -5.5, dz + 0.9, P.metal2, outline=False))
    m.add(cylinder(1.6, 2.4, 8, P.dark if coal else P.rust2, x=px, y=py, z=dz))
    m.add(cylinder(1.2, 0.3, 8, P.hazard, x=px, y=py, z=dz + 2.4, outline=False))
    # accommodation block + bridge
    sup = P.white if coal else P.rust3
    sup2 = mix(sup, P.concrete, 0.4) if coal else P.plate
    m.add(box_at(-17.2, -6.2, dz, -9.0, 6.2, dz + 4.0, sup2))
    m.add(box_at(-16.6, -5.2, dz + 4.0, -9.6, 5.2, dz + 7.5, sup))
    m.add(box_at(-15.6, -7.4, dz + 7.5, -9.4, 7.4, dz + 8.0, P.dark))                 # wings
    m.add(box_at(-15.0, -4.8, dz + 8.0, -9.8, 4.8, dz + 10.75, sup))
    m.add(box_at(-9.9, -4.4, dz + 8.75, -9.7, 4.4, dz + 10.0, P.glass, shine=0.9))      # windows
    for s in (-1, 1):
        m.add(box_at(-14.6, s * 4.8 - 0.1, dz + 8.75, -10.4, s * 4.8 + 0.1, dz + 10.0, P.glass,
                     shine=0.6, outline=False))
    for y in (-3.0, -1.0, 1.0, 3.0):                                          # portholes
        m.add(box_at(-9.1, y - 0.4, dz + 1.75, -8.9, y + 0.4, dz + 2.75, P.dark, outline=False))
    m.add(box_at(-15.4, -5.2, dz + 10.75, -9.4, 5.2, dz + 11.25, mix(sup, P.concrete3, 0.45)))
    if not coal:   # corrugated sheet shack roof
        for i in range(4):
            y = -4.4 + i * 2.6
            m.add(box_at(-15.6, y, dz + 11.25, -9.2, y + 1.4, dz + 11.75, _rusty(rng, P.rust)))
    # mast with radar
    m.add(cyl_between((-12.0, 0, dz + 11.25), (-12.0, 0, dz + 17.5), 0.3, 4, P.metal2,
                      fragile=True))
    m.add(box_at(-12.4, -2.0, dz + 15.75, -11.6, 2.0, dz + 16.25, P.metal2, fragile=True))
    m.add(cylinder(0.8, 0.6, 6, P.white if coal else P.metal, x=-13.4, y=0, z=dz + 11.25))
    # lifeboats on their davits
    for s in (-1, 1):
        _lifeboat(m, -12.6, s * 6.9, dz + 4.25, _NV_LIFEBOAT if coal else _rusty(rng, P.hazard))
        m.add(beam((-14.2, s * 6.0, dz + 4.0), (-14.2, s * 7.0, dz + 6.5), 0.3, 0.3, P.dark,
                   outline=False))
    # funnel
    if coal:
        _funnel(m, -16.0, 0.0, dz + 4.0, 1.8, 7.0, sup, coal)
    else:
        _sooty(m, -16.2, -1.6, dz + 4.0, 1.0, 8.0, P.metal)
        _sooty(m, -16.0, 1.8, dz + 4.0, 0.8, 6.4, P.rust3)
        m.add(cylinder(1.6, 0.5, 6, (0, 0, 0), x=-16.0, y=1.8, z=dz + 7.5, team=True))
        _tyres(H, [-11.0, -3.0, 5.0], H.zd - 1.2)
    # bridge roof fittings, ladders, doors, deck machinery (section 106)
    m.add(box_at(-11.4, -4.4, dz + 11.25, -10.0, -3.2, dz + 12.2, P.metal2))
    m.add(cyl_between((-10.6, 3.2, dz + 11.25), (-10.6, 3.2, dz + 12.4), 0.5, 6, P.light,
                      emissive=True, outline=False))
    for s in (-1, 1):
        m.add(box_at(-13.4, s * 5.2 - 0.1, dz + 4.3, -12.2, s * 5.2 + 0.1, dz + 6.8, P.dark,
                     outline=False))
        for k in range(3):                                              # deck house windows
            m.add(box_at(-16.4 + k * 2.2, s * 6.2 - 0.1, dz + 1.8, -15.2 + k * 2.2,
                         s * 6.2 + 0.1, dz + 2.9, P.glass, shine=0.7, outline=False))
        if coal or s > 0:
            m.add(cylinder(0.7, 1.1, 7, P.hazard, x=9.0, y=s * 6.6, z=dz, outline=False))  # vents
        m.add(cyl_between((14.6, s * 2.2, H.fz + 0.4), (19.4, s * 0.8, H.fz + 0.4), 0.22, 4,
                          P.black, outline=False))                      # anchor chains
    m.add(box_at(-9.4, -5.8, dz + 4.0, -9.0, 5.8, dz + 4.9, P.white if coal else P.plate,
                 outline=False))
    # stern bollards + aft rail
    for s in (-1, 1):
        m.add(cylinder(0.55, 1.0, 6, P.dark, x=-17.4, y=s * 4.0, z=dz))
        H.rail(-8.0, 9.6, s, dz, P.metal2 if coal else P.rust3, posts=3)
    return UnitModel(body=m, muzzle=(20.0, 6.0), waterline=H.outline,
                     variants={"crane": Model([m, crane])},
                     crane=_deck_crane(f, P, dz + DECK_CRANE_H),
                     extras={"trophy": _trophy(P, coal, -12.8, -3.2, dz + 11.25)})


#: the Corvette's hull: twice stretched by 20% on request (1.2 * 1.2)
CORVETTE_LENGTH = 1.44
#: ... and 30% longer again (section 112), all of it free deck at the stern for the module
#: (model units before the stretch; the hull was 35 long)
CORVETTE_AFT = 10.5


def _corvette(f, P) -> UnitModel:
    """The Corvette (section 57): a lean haze-grey patrol hull with a raised
    forecastle and the gun turret on it, an angular bridge block with a mast,
    radar and funnel, life-raft canisters, a mine rail at the stern and a
    hull number; light rust streaks only."""
    coal = f == "coalition"
    P = _ship_paint(P, f)
    rng = random.Random(5711)
    m = Model()
    hullc = _NV_GREY if coal else P.rust2
    A = CORVETTE_AFT
    H = _Hull(m, xs=-14.5 - A, xq=5.0, xf=8.0, xb=20.5, half=6.6, zd=4.2, rise=1.0,
              hullc=hullc, deckc=_NV_NONSKID, bootc=_NV_BOOT, nose=0.5)
    _plating(H, rng, coal, hullc, -13.0 - A, 4.0)
    _weather(H, rng, coal, 3, -12.0 - A, 4.0)
    dz = H.dz
    for s in (-1, 1):
        H.side(-13.6 - A, 4.6, H.zd - 0.8, H.zd - 0.3, s, (0, 0, 0), out=0.12, th=0.1, team=True)
        # hull number: two white digits near the bow
        H.side(6.0, 6.5, 1.8, 3.4, s, P.white, out=0.12)
        H.side(6.9, 7.6, 1.8, 3.4, s, P.white, out=0.12)
        H.side(7.4, 8.4, H.zd + 0.2, H.zd + 0.9, s, P.black, out=0.12)              # hawse
        H.streak(7.6, s, H.zd + 0.2, 2.4, mix(_NV_RUST, _NV_GREY, 0.4))
    # bridge block: angled faces (stealthy), bridge windows, wings
    sup = (206, 212, 208) if coal else P.rust3
    m.add(tapered_box(10.0, 9.6, 9.0, 8.4, 3.4, sup, x=-4.0, z=dz))
    m.add(tapered_box(7.6, 8.0, 6.0, 6.8, 2.8, sup, x=-2.8, z=dz + 3.4, dx=-0.4))
    m.add(box_at(0.4, -3.4, dz + 4.4, 0.6, 3.4, dz + 5.6, P.glass, shine=0.9, outline=False))
    m.add(box_at(-6.2, -4.8, dz + 6.2, -0.4, 4.8, dz + 6.6, _NV_GREY2))
    # mast: tripod, yard and a radar bar
    m.add(cyl_between((-4.0, 0, dz + 6.6), (-4.0, 0, dz + 13.0), 0.35, 4, _NV_GREY2))
    for s in (-1, 1):
        m.add(cyl_between((-5.6, s * 2.4, dz + 6.6), (-4.0, 0, dz + 11.0), 0.2, 4, _NV_GREY2,
                          outline=False))
    m.add(box_at(-4.3, -2.2, dz + 11.0, -3.7, 2.2, dz + 11.3, P.dark, fragile=True))
    m.add(box_at(-4.6, -1.6, dz + 13.0, -3.4, 1.6, dz + 13.6, P.dark, fragile=True))
    m.add(dome(0.9, 0.9, 6, 2, P.white, x=-6.0, y=0, z=dz + 6.6))
    # lit bridge side windows, deckhouse doors, roof sensors (section 106)
    for s in (-1, 1):
        m.add(box_at(-3.4, s * 3.75 - 0.1, dz + 4.5, -0.6, s * 3.75 + 0.1, dz + 5.5, P.glass,
                     shine=0.8, outline=False))
        m.add(box_at(-7.4, s * 4.6 - 0.1, dz + 0.4, -6.4, s * 4.6 + 0.1, dz + 2.6, P.dark,
                     outline=False))
        m.add(cylinder(0.55, 1.0, 6, P.dark, x=-1.2, y=s * 3.8, z=dz + 6.6, outline=False))
        m.add(cyl_between((-1.2, s * 3.8, dz + 7.6), (0.6, s * 3.8, dz + 7.8), 0.2, 4, P.black,
                          outline=False))                               # wing machine guns
        m.add(box_at(2.6, s * 3.4 - 0.8, dz, 4.2, s * 3.4 + 0.8, dz + 1.3, _NV_GREY3))
    m.add(cylinder(1.5, 0.12, 10, P.white, x=7.0, y=0.0, z=H.fz, outline=False))
    # funnel aft of the bridge
    _funnel(m, -10.0, 0.0, dz, 1.6, 4.6, sup, coal)
    # life-raft canisters, aft deckhouse with a small gun mount
    for s in (-1, 1):
        for x in (-8.2, -7.0):
            m.add(cyl_between((x, s * 5.0, dz + 0.6), (x + 0.9, s * 5.0, dz + 0.6), 0.55, 6,
                              _NV_RAFT, fragile=True))
        H.rail(-14.0 - A, -10.0, s, dz, _NV_GREY2, posts=5)
        H.rail(5.5, 14.0, s, H.fz, _NV_GREY2, posts=2, y=4.8)
    # the stern (section 69): the small aft gun and the mines on their rails in the
    # Mining module; a vertical launcher (Longbow aboard) or a second turret
    # (Bastion aboard) in the Auxiliary module
    aft = Model()
    aft.add(box_at(-13.0, -3.0, dz, -11.6, 3.0, dz + 1.6, sup))
    aft.add(cylinder(1.0, 1.0, 6, P.gun, x=-12.3, y=0, z=dz + 1.6))
    aft.add(cyl_between((-12.3, 0, dz + 2.2), (-15.0, 0, dz + 2.4), 0.2, 4, P.gun))
    for s in (-1, 1):
        aft.add(beam((-14.4 - A, s * 3.8, dz + 0.3), (-13.4, s * 3.8, dz + 0.3), 0.5, 0.3, P.dark,
                     outline=False))
        for x in (-13.6 - A, -11.4 - A, -9.2 - A):              # mines waiting on the rails
            aft.add(dome(0.8, 0.8, 6, 2, P.black, x=x, y=s * 3.8, z=dz + 0.4))
    # vertical launcher: an armoured box with 2 x 4 cell hatches and blast vents
    vls = Model()
    vls.add(box_at(-14.2, -3.4, dz, -10.2, 3.4, dz + 2.6, _NV_GREY3))
    vls.add(box_at(-14.0, -3.2, dz + 2.6, -10.4, 3.2, dz + 2.9, sup))
    vls_rockets = Model()               # gone while the launcher reloads (section 112)
    for x in (-13.1, -11.3):
        for y in (-1.6, 1.6):
            vls.add(cylinder(0.85, 0.15, 8, P.black, x=x, y=y, z=dz + 2.9, outline=False))
            vls_rockets.add(cylinder(0.7, 0.8, 8, (206, 208, 200), x=x, y=y, z=dz + 3.05,
                                     outline=False))
            vls_rockets.add(cyl_between((x, y, dz + 3.85), (x, y, dz + 5.0), 0.7, 8, P.red,
                                        r1=0.1, outline=False))
    vls.add(box_at(-14.3, -3.5, dz + 1.0, -14.1, 3.5, dz + 1.8, P.hazard, outline=False))
    vls.add(box_at(-10.4, -1.0, dz + 2.9, -10.0, 1.0, dz + 3.3, (0, 0, 0), team=True))
    # second gun turret (the Bastion's cannon), facing aft
    t2 = Model()
    t2.add(cylinder(2.4, 1.2, 10, _NV_GREY3, x=-12.2, y=0.0, z=dz))
    t2.add(hull([(-14.4, -2.2, dz + 1.2), (-14.4, 2.2, dz + 1.2), (-10.2, -1.8, dz + 1.2),
                 (-10.2, 1.8, dz + 1.2), (-14.0, -1.8, dz + 3.6), (-14.0, 1.8, dz + 3.6),
                 (-10.8, -1.4, dz + 3.4), (-10.8, 1.4, dz + 3.4)], _NV_GREY2))
    t2.add(box_at(-11.4, -1.0, dz + 3.4, -10.6, 1.0, dz + 3.7, (0, 0, 0), team=True))
    t2.add(cyl_between((-14.2, 0, dz + 2.4), (-19.2, 0, dz + 2.7), 0.5, 6, P.gun))
    t2.add(cyl_between((-18.6, 0, dz + 2.65), (-19.6, 0, dz + 2.75), 0.7, 6, P.gun))
    # windlass on the forecastle, breakwater, painted deck edge and gun arc
    for s in (-1, 1):
        m.add(cylinder(0.6, 0.7, 6, P.dark, x=14.2, y=s * 1.6, z=H.fz))
        m.add(cyl_between((14.6, s * 1.6, H.fz + 0.2), (17.6, s * 0.7, H.fz + 0.2), 0.2, 4,
                          P.black, outline=False))                      # anchor chains
        m.add(beam((13.2, s * 0.2, H.fz + 0.5), (11.6, s * 4.0, H.fz + 0.5), 0.4, 1.0,
                   _NV_GREY2, outline=False))
        m.add(box_at(5.2, s * 5.7 - 0.2, H.fz, 8.0, s * 5.7 + 0.2, H.fz + 0.08, P.white,
                     outline=False))
        m.add(box_at(-14.4 - A, s * 5.3 - 0.2, dz, 4.8, s * 5.3 + 0.2, dz + 0.08, P.white,
                     outline=False))
    m.add(cylinder(3.7, 0.06, 12, P.hazard, x=11.0, y=0.0, z=H.fz, outline=False))
    m.add(cylinder(3.3, 0.08, 12, _NV_NONSKID, x=11.0, y=0.0, z=H.fz, outline=False))
    # team panel on the bridge roof
    m.add(box_at(-2.6, -2.4, dz + 6.6, -0.9, 2.4, dz + 6.8, (0, 0, 0), team=True))
    # gun turret: angular shield and a single long barrel
    t = Model()
    tz = H.fz
    tc = _NV_GREY2 if coal else P.rust3
    t.add(cylinder(2.8, 0.8, 10, _NV_GREY3, z=tz))
    t.add(hull([(-2.6, -2.4, tz + 0.8), (-2.6, 2.4, tz + 0.8), (2.4, -1.8, tz + 0.8),
                (2.4, 1.8, tz + 0.8), (3.4, 0.0, tz + 0.8), (-2.4, -2.0, tz + 3.4),
                (-2.4, 2.0, tz + 3.4), (1.6, -1.2, tz + 3.2), (1.6, 1.2, tz + 3.2),
                (2.4, 0.0, tz + 2.6)], tc))
    t.add(box_at(-2.5, -1.2, tz + 3.3, -1.2, 1.2, tz + 3.6, (0, 0, 0), team=True))
    t.add(cyl_between((2.4, 0, tz + 1.9), (9.0, 0, tz + 2.3), 0.45, 6, P.gun))
    t.add(cyl_between((8.2, 0, tz + 2.25), (9.4, 0, tz + 2.35), 0.62, 6, P.gun))
    # longer hull (user requests): stretch the body and its outline along the ship's axis
    # only; the turret keeps its size, mount and muzzle move with the hull
    L = CORVETTE_LENGTH
    x0 = (A - 6.0) * 0.5 * L            # the middle of the longer hull stays on the unit
    m.add(cylinder(4.6, 0.06, 14, P.hazard, x=-18.6, y=0.0, z=dz, outline=False))
    m.add(cylinder(4.2, 0.08, 14, _NV_NONSKID, x=-18.6, y=0.0, z=dz, outline=False))

    def ship(*parts):
        return Model(list(parts)).scale(L, 1.0, 1.0).move(x0, 0.0, 0.0)

    def module(part, k):
        """A module on the free aft deck, ``k`` times as large (not stretched)."""
        return part.move(12.2, 0.0, -dz).scale(k, k, k).move(-18.6 * L + x0, 0.0, dz)
    hull_ = ship(m)
    launcher = Model([hull_, module(vls, 1.5)])
    trophy = _trophy(P, coal, -6.2 * L + x0, 3.4, dz + 6.6)
    return UnitModel(body=ship(m, aft), turret=t,
                     turret_mount=(11.0 * L + x0, 0.0),
                     muzzle=(20.4 * L + x0, tz + 2.35),
                     waterline=[(x * L + x0, y) for x, y in H.outline],
                     variants={"vls": Model([launcher, module(vls_rockets, 1.5)]),
                               "vls_empty": launcher,
                               "turret2": Model([hull_, module(t2, 1.5)])},
                     lazy_variants=("vls_empty",),
                     extras={"trophy": trophy})


#: the U-Boat is 30 % larger than first built (user request)
U_BOAT_SCALE = 1.3


def _u_boat(f, P) -> UnitModel:
    """The U-Boat (section 57): a long, low cigar hull awash, a flat deck casing
    with limber holes, a streamlined conning tower with periscope and snorkel,
    a deck gun, diving planes, a cross-shaped stern with rudder and a welded,
    rust-streaked skin.  Variant ``sub`` (submerged; the view draws the dark
    hull under the water): only the periscope and the snorkel head."""
    coal = f == "coalition"
    P = _ship_paint(P, f)
    rng = random.Random(5721)
    m = Model()
    skin = P.metal if coal else (134, 126, 116)
    skin2 = mix(skin, (30, 28, 26), 0.22)
    x0, x1 = -16.5, 21.0
    # pressure hull: an elongated octagon section, tapering at both ends
    sec = [(0.0, 3.0), (1.2, 4.2), (2.6, 4.4), (3.4, 3.6), (3.9, 1.8)]

    def ring(x, k, zk=1.0):
        return [(x, s * w * k, z * zk) for (z, w) in sec for s in (-1, 1)]
    for a, b, c in ((-11.0, -3.6, skin), (-3.6, 4.4, mix(skin, P.white, 0.10)),
                    (4.4, 12.0, skin)):                        # three welded sections
        m.add(hull(ring(a, 0.95 if a < -10 else 1.0) + ring(b, 1.0), c, outline=False))
    m.add(hull(ring(12.0, 1.0) + ring(17.0, 0.7, 0.92) + [(x1, 0.0, 0.3), (x1 - 0.4, 0.0, 2.2),
                                                         (x1 - 1.6, 0.0, 3.0)], skin))
    m.add(hull(ring(-11.0, 0.95) + ring(-14.5, 0.55, 0.8) + [(x0, 0.0, 0.4),
                                                            (x0, 0.0, 2.2)], skin2))
    # water line outline for the view (the hull at z = 0)
    outline = [(x0 + 0.4, -1.4), (-11.0, -2.9), (12.0, -3.0), (17.0, -2.0), (x1 - 0.6, 0.0),
               (17.0, 2.0), (12.0, 3.0), (-11.0, 2.9), (x0 + 0.4, 1.4)]
    # deck casing with limber holes
    m.add(box_at(-12.0, -1.7, 3.8, 15.0, 1.7, 4.4, mix(skin, P.wood, 0.25) if coal
                 else (178, 140, 94)))
    for s in (-1, 1):
        for i in range(9):
            x = -10.0 + i * 2.6
            m.add(box_at(x, s * 1.72 - 0.06, 3.9, x + 1.2, s * 1.72 + 0.06, 4.2, _NV_SOOT,
                         outline=False))
    # plank seams, saddle tanks and a shark's mouth on the bow
    for i in range(9):
        x = -10.6 + i * 2.8
        m.add(box_at(x, -1.6, 4.4, x + 0.3, 1.6, 4.46, _NV_SOOT, outline=False))
    for s in (-1, 1):
        m.add(hull([(-9.0, s * 3.8, 1.0), (9.0, s * 3.8, 1.0), (-7.0, s * 5.3, 1.4),
                    (7.0, s * 5.3, 1.4), (-8.0, s * 3.9, 3.0), (8.0, s * 3.9, 3.0),
                    (-6.6, s * 5.0, 2.6), (6.6, s * 5.0, 2.6)], P.rust2 if not coal else skin2))
        m.add(hull([(15.4, s * 3.5, 0.9), (19.6, s * 1.5, 0.9), (15.4, s * 3.6, 2.1),
                    (19.6, s * 1.6, 1.9)], (150, 34, 28), outline=False))
        for k in range(3):
            x, y = 15.8 + k * 1.3, s * (3.6 - k * 0.6)
            m.add(box_at(x, y - 0.12, 1.5, x + 0.6, y + 0.12, 2.2, P.bone, outline=False))
    # welded patches and rust streaks on the skin
    for s in (-1, 1):
        for _ in range(4 if not coal else 1):
            x = rng.uniform(-10.0, 10.0)
            m.add(box_at(x, s * 4.3, 1.6, x + rng.uniform(1.6, 3.4), s * 4.45, 3.0,
                         mix(_rusty(rng, P.rust), skin, 0.45) if not coal else P.metal2,
                         outline=False))
        for _ in range(5):
            x = rng.uniform(-10.0, 11.0)
            m.add(box_at(x, s * 4.42, rng.uniform(1.0, 2.0), x + 0.6, s * 4.52, 3.3,
                         mix(_NV_RUST, _NV_RUST_DK, rng.uniform(0, 0.6)), outline=False))
        m.add(box_at(-6.0, s * 4.46, 2.6, 6.0, s * 4.56, 3.0, (0, 0, 0), team=True,
                     outline=False))
    # bow diving planes, stern cross with rudder and planes, prop guard
    for s in (-1, 1):
        m.add(box_at(13.0, s * 3.2, 2.4, 15.0, s * 5.4, 2.7, skin2))
        m.add(box_at(-16.4, s * 1.0, 1.6, -14.0, s * 4.6, 1.9, skin2))
    m.add(box_at(-16.8, -0.25, 0.2, -14.0, 0.25, 4.4, skin2))
    m.add(cyl_between((x0 - 0.6, 0, 1.2), (x0 + 0.2, 0, 1.2), 1.2, 6, P.dark))
    # conning tower: rounded front, tapering aft, open bridge on top
    tower = P.rust if not coal else P.metal2
    m.add(hull([(-5.0, -1.0, 4.4), (-5.0, 1.0, 4.4), (1.0, -2.4, 4.4), (1.0, 2.4, 4.4),
                (3.4, -1.4, 4.4), (3.4, 1.4, 4.4), (4.2, 0.0, 4.4),
                (-4.2, -0.9, 10.6), (-4.2, 0.9, 10.6), (0.8, -2.1, 11.0), (0.8, 2.1, 11.0),
                (2.8, -1.2, 11.0), (2.8, 1.2, 11.0), (3.4, 0.0, 11.0)], tower))
    m.add(box_at(-2.6, -1.4, 10.8, 2.0, 1.4, 11.1, _NV_SOOT, outline=False))        # cockpit
    m.add(box_at(-0.4, -2.3, 10.2, 3.0, 2.3, 10.5, mix(tower, P.metal, 0.5)))       # rim
    for s in (-1, 1):
        m.add(box_at(-1.0, s * 2.05, 8.2, 1.6, s * 2.25, 9.2, (0, 0, 0), team=True,
                     outline=False))
        for k in range(3):
            x = -3.6 + k * 2.0 + rng.uniform(0, 0.6)
            m.add(box_at(x, s * (1.9 + 0.1), 4.6, x + 0.5, s * (2.0 + 0.1),
                         rng.uniform(7.0, 10.2), mix(_NV_RUST_DK, tower, 0.3),
                         outline=False))
    # periscope + snorkel + antenna
    m.add(cyl_between((1.0, 0.3, 11.0), (1.0, 0.3, 16.6), 0.3, 6, P.metal2, fragile=True))
    m.add(box_at(0.6, -0.1, 16.0, 1.8, 0.7, 16.6, P.black))
    m.add(cyl_between((-1.6, -0.4, 11.0), (-1.6, -0.4, 14.8), 0.45, 6, P.dark))
    m.add(box_at(-2.2, -1.0, 14.8, -1.0, 0.2, 15.4, P.dark))
    m.add(cyl_between((-3.6, 0.4, 10.6), (-3.6, 0.4, 14.4), 0.12, 4, P.metal2, outline=False,
                      fragile=True))
    # deck gun forward of the tower (scrap mount)
    m.add(cylinder(1.0, 1.2, 6, P.gun, x=7.0, y=0, z=4.4))
    m.add(box_at(6.2, -0.9, 5.6, 8.0, 0.9, 6.8, P.rust3 if not coal else P.metal2))
    m.add(cyl_between((8.0, 0, 6.2), (12.6, 0, 6.6), 0.32, 5, P.gun))
    # handrail round the casing, a jumping wire from the bow to the tower, tube doors
    for s in (-1, 1):
        m.add(beam((-10.0, s * 1.6, 5.6), (-6.4, s * 1.6, 5.6), 0.2, 0.2, P.metal2, outline=False))
        for x in (-10.0, -8.2, -6.4):
            m.add(beam((x, s * 1.6, 4.4), (x, s * 1.6, 5.6), 0.2, 0.2, P.metal2, outline=False))
        m.add(cylinder(0.75, 0.12, 8, P.black, x=17.4, y=s * 1.1, z=3.2, outline=False))
    m.add(cyl_between((19.4, 0, 3.0), (2.8, 0, 11.6), 0.12, 4, P.gun, outline=False))
    # torpedo loading hatch + a hazard plate
    m.add(box_at(9.6, -1.0, 4.4, 11.6, 1.0, 4.7, P.metal2 if coal else (120, 96, 70)))
    m.add(box_at(-9.0, -0.8, 4.4, -7.6, 0.8, 4.7, P.dark))
    # the submerged look: periscope + snorkel head over the water
    sub = Model([cyl_between((1.0, 0.3, 0.0), (1.0, 0.3, 6.0), 0.3, 6, P.metal2),
                 box_at(0.6, -0.1, 5.4, 1.8, 0.7, 6.0, P.black),
                 cyl_between((-1.6, -0.4, 0.0), (-1.6, -0.4, 3.6), 0.45, 6, P.dark),
                 box_at(-2.2, -1.0, 3.6, -1.0, 0.2, 4.2, P.dark),
                 box_at(-1.9, -0.3, 2.0, -1.3, 0.3, 2.4, (0, 0, 0), team=True),
                 box_at(-3.0, -1.0, 0.0, 2.6, 1.0, 0.4, mix(skin, (20, 40, 46), 0.5),
                        outline=False)])
    # a vertical rocket tube aft of the tower (section 82: the deck rocket), only once it is
    # fitted; the rocket's nose looks out of it while it is loaded (section 112)
    tube = Model([cylinder(1.3, 1.8, 8, P.gun, x=-6.0, y=0, z=4.4),
                  cylinder(1.0, 0.1, 8, P.black, x=-6.0, y=0, z=6.2, outline=False)])
    nose = Model([cylinder(0.85, 1.0, 8, (206, 208, 200), x=-6.0, y=0, z=6.3, outline=False),
                  cyl_between((-6.0, 0, 7.3), (-6.0, 0, 8.9), 0.85, 8, P.red, r1=0.1,
                              outline=False)])
    # 30 % larger than first built (user request)
    S = U_BOAT_SCALE
    return UnitModel(body=m.scale(S, S, S), muzzle=(20.0 * S, 3.4 * S),
                     waterline=[(x * S, y * S) for x, y in outline],
                     variants={"sub": sub.scale(S, S, S)}, lazy_variants=("sub",),
                     extras={"tube": tube.scale(S, S, S),
                             "rocket": Model([tube, nose]).scale(S, S, S)})


def _speed_boat(f, P) -> UnitModel:
    """The Raiders' Speed Boat (section 83): a short, low planing hull with a
    sharp bow, an open cockpit behind a raked windscreen and a roll bar, two
    big outboard engines with exhaust stacks at the stern and a small auto
    cannon turret on the foredeck."""
    coal = f == "coalition"
    P = _ship_paint(P, f)
    rng = random.Random(5741)
    m = Model()
    hullc = _NV_GREY if coal else P.rust2
    H = _Hull(m, xs=-10.5, xq=2.0, xf=4.5, xb=13.5, half=4.4, zd=2.8, rise=0.6,
              hullc=hullc, deckc=_NV_NONSKID if coal else (158, 124, 86),
              bootc=_NV_BOOT if coal else _NV_FOUL, nose=0.4)
    _weather(H, rng, coal, 2, -9.0, 3.0)
    dz = H.dz
    for s in (-1, 1):
        H.side(-9.6, 3.6, H.zd - 0.8, H.zd - 0.25, s, (0, 0, 0), out=0.12, th=0.1, team=True)
    # spray chines, planked deck and a painted shark nose
    for s in (-1, 1):
        H.side(-9.8, 3.8, 0.9, 1.25, s, P.white if coal else P.bone, out=0.3, th=0.25)
        for k in range(3):
            m.add(hull([(6.0 + k * 1.8, s * (3.9 - k * 0.75), 1.7),
                        (7.2 + k * 1.8, s * (3.45 - k * 0.75), 1.7),
                        (6.6 + k * 1.8, s * (3.75 - k * 0.75), 2.6),
                        (6.6 + k * 1.8, s * (3.95 - k * 0.75), 2.6)], P.bone, outline=False))
    for y in (-2.4, -1.2, 0.0, 1.2, 2.4):
        m.add(box_at(-9.6, y - 0.08, dz, 1.6, y + 0.08, dz + 0.05, P.dark, outline=False))
    # cockpit: moulded coaming, wrap-round windscreen, seats, wheel, roll bar with lamps
    cab = _NV_GREY2 if coal else P.rust3
    m.add(_plan([(dz, -6.6, -0.2, 3.1, (1.6, 1.0), (0.5, 0.5)),
                 (dz + 1.5, -6.4, -0.8, 2.8, (1.4, 0.9), (0.5, 0.5))], cab))
    m.add(box_at(-5.8, -2.1, dz + 1.5, -2.0, 2.1, dz + 1.6, P.black, outline=False))
    m.add(_plan([(dz + 1.5, -2.0, -0.8, 2.7, (0.9, 0.9), (0.1, 0.1)),
                 (dz + 3.0, -2.4, -1.6, 2.1, (0.5, 0.6), (0.1, 0.1))], P.glass, shine=0.9))
    for s in (-1, 1):
        m.add(_cham(-4.9, s * 1.1 - 0.7, dz + 1.6, -3.6, s * 1.1 + 0.7, dz + 2.7,
                    (150, 50, 40) if not coal else P.dark, 0.25))
        m.add(cyl_between((-6.2, s * 2.7, dz), (-6.2, s * 2.3, dz + 3.9), 0.28, 5, P.metal2,
                          outline=False))
        m.add(cylinder(0.5, 0.5, 6, P.light, x=-6.2, y=s * 1.4, z=dz + 4.2, emissive=True,
                       outline=False))
    m.add(cyl_between((-6.2, -2.3, dz + 3.95), (-6.2, 2.3, dz + 3.95), 0.3, 5, P.metal2,
                      outline=False))
    m.add(cyl_between((-6.2, 0.0, dz + 4.0), (-7.2, 0.0, dz + 7.0), 0.12, 4, P.black,
                      outline=False, fragile=True))
    # fuel drums and a spare tyre abaft the seats
    m.add(cyl_between((-8.0, -2.9, dz + 0.8), (-8.0, -0.6, dz + 0.8), 0.8, 8, P.olive))
    m.add(cylinder(1.1, 0.6, 9, _NV_TYRE, x=-8.0, y=1.8, z=dz))
    # two big outboard engines: leg, cowling with a stripe, exhaust pipes
    for s in (-1, 1):
        m.add(box_at(-11.6, s * 2.0 - 0.5, 0.2, -10.5, s * 2.0 + 0.5, dz + 0.4, P.gun))
        m.add(_cham(-12.6, s * 2.0 - 1.25, dz + 0.4, -9.6, s * 2.0 + 1.25, dz + 2.6,
                    (190, 48, 36), 0.6))
        m.add(box_at(-12.2, s * 2.0 - 0.25, dz + 2.6, -10.0, s * 2.0 + 0.25, dz + 2.7, P.white,
                     outline=False))
        m.add(cyl_between((-9.4, s * 3.5, dz + 0.4), (-11.8, s * 3.7, dz + 1.6), 0.4, 6, P.metal2,
                          outline=False))
    m.add(cylinder(0.4, 0.7, 6, P.dark, x=10.6, y=0.0, z=H.fz, outline=False))        # bitts
    # the auto cannon turret on the foredeck
    tz = H.fz
    t = Model()
    t.add(cylinder(2.1, 0.6, 9, P.gun, z=tz))
    t.add(_plan([(tz + 0.6, -1.8, 1.7, 1.6, (0.7, 0.7), (0.4, 0.4)),
                 (tz + 2.2, -1.5, 0.9, 1.2, (0.5, 0.5), (0.4, 0.4))],
                _NV_GREY3 if coal else P.rust))
    t.add(box_at(-1.4, -0.9, tz + 2.2, -0.2, 0.9, tz + 2.45, (0, 0, 0), team=True))
    t.add(cylinder(0.7, 0.9, 7, P.olive, x=-0.6, y=1.8, z=tz + 0.8, outline=False))
    t.add(cyl_between((1.3, 0, tz + 1.4), (6.2, 0, tz + 1.6), 0.28, 5, P.gun))
    t.add(cyl_between((5.4, 0, tz + 1.58), (6.4, 0, tz + 1.62), 0.42, 5, P.gun))
    return UnitModel(body=m, turret=t, turret_mount=(6.2, 0.0), muzzle=(12.6, tz + 1.6),
                     waterline=H.outline)


def _landing_craft(f, P) -> UnitModel:
    """Transport boat (sections 52, 57): a flat-bottomed hull with high, ribbed
    side walls round an open well deck (anti-skid grid, tie-downs), a raised
    bow ramp with hazard chevrons and chains, a stern wheelhouse with windows,
    mast and exhausts, a searchlight and radar on its roof (unarmed since section
    69).  Raiders: rust,
    patch plates and tyre fenders.  Extras ``load1`` .. ``load3``: tarped
    vehicles, crates and troops on deck."""
    coal = f == "coalition"
    P = _ship_paint(P, f)
    rng = random.Random(5731 if coal else 5732)
    m = Model()
    hullc = (118, 128, 94) if coal else P.rust2
    side = P.main if coal else P.rust
    deck = (118, 118, 108) if coal else mix(P.wood, P.rust3, 0.3)
    H = _Hull(m, xs=-19.5, xq=15.0, xf=15.0, xb=16.0, half=8.8, zd=4.4, rise=0.0,
              hullc=hullc, deckc=deck, bootc=_NV_BOOT if coal else _NV_FOUL,
              boot_top=_NV_BOOT_TOP if coal else (52, 44, 36), transom=0.98, nose=0.8,
              blunt=True)
    _plating(H, rng, coal, hullc, -18.0, 13.0)
    _weather(H, rng, coal, 3 if coal else 6, -18.0, 13.0)
    for s in (-1, 1):
        H.side(-18.8, 14.0, 2.4, 2.9, s, (0, 0, 0), out=0.14, th=0.1, team=True)
    dz = H.dz
    # anti-skid grid on the well deck
    grid = mix(deck, (20, 20, 20), 0.14)
    for x in (-6.0, 4.0):
        m.add(box_at(x, -6.8, dz, x + 0.3, 6.8, dz + 0.06, grid, outline=False))
    for y in (-3.4, 3.4):
        m.add(box_at(-12.6, y - 0.15, dz, 14.4, y + 0.15, dz + 0.06, grid, outline=False))
    for s in (-1, 1):                                          # painted vehicle lanes
        for k in range(5):
            x = -11.6 + k * 5.2
            m.add(box_at(x, s * 5.6 - 0.25, dz, x + 3.4, s * 5.6 + 0.25, dz + 0.08,
                         P.white if coal else P.hazard, outline=False))
    for x in (-9.0, 1.0, 11.0):                                # tie-down rings
        for y in (-1.6, 1.6):
            m.add(cylinder(0.5, 0.1, 6, P.black, x=x, y=y, z=dz, outline=False))
    m.add(box_at(-4.0, -1.0, dz, -2.0, 1.0, dz + 0.1, (0, 0, 0), team=True, outline=False))
    # side walls with outside ribs and a rubbing strake
    for s_ in (-1, 1):
        ya, yb = sorted((s_ * 7.0, s_ * 8.8))
        m.add(box_at(-19.5, ya, dz, 16.0, yb, 8.2, side))
        m.add(box_at(-19.5, ya - (0.1 if s_ < 0 else 0), 8.2, 16.0, yb + (0.1 if s_ > 0 else 0),
                     8.7, mix(side, P.white, 0.3) if coal else P.metal2))
        for k in range(6):                                     # chevrons on the wall top
            x = -11.0 + k * 4.6
            m.add(box_at(x, ya + 0.1, 8.7, x + 2.0, yb - 0.1, 8.8, P.hazard, outline=False))
        yo = s_ * 8.85
        for x in (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0):
            m.add(box_at(x, min(yo, yo + s_ * 0.3), dz + 0.4, x + 0.6, max(yo, yo + s_ * 0.3),
                         8.2, mix(side, (20, 20, 20), 0.2), outline=False))
        m.add(box_at(-19.5, min(yo, yo + s_ * 0.5), 5.0, 16.0, max(yo, yo + s_ * 0.5), 5.6,
                     P.dark))
        for x in (-12.0, -4.0, 4.0, 12.0):                                       # inner ribs
            m.add(box_at(x - 0.4, s_ * 6.6 - 0.4, dz + 0.4, x + 0.4, s_ * 6.6 + 0.4, 7.6,
                         P.metal2))
        if not coal:
            for _ in range(3):
                x = rng.uniform(-17.0, 12.0)
                m.add(box_at(x, min(yo, yo + s_ * 0.2), rng.uniform(5.8, 6.4),
                             x + rng.uniform(2.0, 4.0), max(yo, yo + s_ * 0.2), 7.9,
                             _rusty(rng, P.rust), outline=False))
        for _ in range(3):
            x = rng.uniform(-16.0, 13.0)
            m.add(box_at(x, min(yo, yo + s_ * 0.25), 5.6, x + 0.6, max(yo, yo + s_ * 0.25),
                         rng.uniform(6.8, 8.2), mix(_NV_RUST, _NV_RUST_DK, 0.4),
                         outline=False))
    if not coal:
        _tyres(H, [-14.0, -2.0, 9.0], 5.2)
    # bow ramp (raised), ribs, hazard chevrons, chains
    rampc = P.metal2 if coal else P.plate
    m.add(box_at(15.0, -7.4, dz, 16.8, 7.4, 10.6, rampc))
    for y in (-5.0, -2.0, 1.0, 4.0):
        m.add(box_at(16.8, y, 5.0, 17.2, y + 1.4, 10.2, mix(rampc, (20, 20, 20), 0.15)))
    for k, y in enumerate((-6.6, -3.6, -0.6, 2.4, 5.4)):
        m.add(box_at(16.8, y, 9.6, 17.25, y + 1.2, 10.4, P.hazard if k % 2 == 0 else P.black,
                     outline=False))
    for y in (-6.0, 6.0):
        m.add(beam((15.6, y, 10.6), (13.0, y * 1.1, 8.7), 0.4, 0.4, P.gun, outline=False))
        m.add(cylinder(0.8, 1.0, 6, P.dark, x=13.0, y=y * 1.1, z=8.2))
    # stern wheelhouse with windows all round
    wh = P.concrete if coal else P.rust3
    m.add(box_at(-19.0, -6.6, dz, -13.0, 6.6, 12.0, wh))
    m.add(box_at(-19.4, -7.0, 12.0, -12.6, 7.0, 12.8, P.dark))
    m.add(box_at(-13.05, -5.6, 9.4, -12.9, 5.6, 11.2, P.glass, shine=0.9))
    for s in (-1, 1):
        m.add(box_at(-18.0, s * 6.6 - 0.1, 9.6, -13.8, s * 6.6 + 0.1, 11.2, P.glass, shine=0.6,
                     outline=False))
        m.add(box_at(-14.0, s * 3.6 - 0.8, dz, -13.0, s * 3.6 + 0.8, 7.8, P.dark))   # door
        _sooty(m, -18.4, s * 5.6, 12.8, 0.6, 3.0, P.metal2 if coal else P.metal)
    m.add(box_at(-18.0, -2.0, 12.8, -16.0, 2.0, 13.6, (0, 0, 0), team=True))
    m.add(cyl_between((-17.0, 3.4, 12.8), (-17.0, 3.4, 18.0), 0.2, 4, P.metal2, fragile=True))
    m.add(box_at(-17.3, 2.0, 16.8, -16.7, 4.8, 17.1, P.dark, fragile=True))
    if coal:
        for s in (-1, 1):
            m.add(cyl_between((-12.6, s * 5.6, 12.9), (-12.6, s * 5.6, 13.6), 0.45, 6, _NV_RAFT))
    # wheelhouse: a lighter roof panel, railing, life rings, a door light (section 106)
    m.add(box_at(-18.6, -6.2, 12.8, -13.4, 6.2, 12.95, mix(wh, P.white, 0.25), outline=False))
    for s in (-1, 1):
        m.add(cyl_between((-12.95, s * 1.4, 7.4), (-12.75, s * 1.4, 7.4), 0.85, 8,
                          (226, 110, 40), outline=False))
        m.add(cyl_between((-12.75, s * 1.4, 7.4), (-12.7, s * 1.4, 7.4), 0.4, 8, wh,
                          outline=False))
    # planks and scuffed tracks in the well deck
    for k in range(9):
        x = -11.4 + k * 2.9
        m.add(box_at(x, -5.2, dz + 0.02, x + 0.22, 5.2, dz + 0.07, mix(deck, (24, 24, 24), 0.3),
                     outline=False))
    for y in (-3.9, -1.5, 1.5, 3.9):
        m.add(box_at(-10.0, y - 0.35, dz + 0.07, 13.8, y + 0.35, dz + 0.1,
                     mix(deck, (40, 34, 28), 0.35), outline=False))
    # searchlight and a radar dome on the wheelhouse roof (unarmed since section 69)
    m.add(cylinder(2.0, 0.6, 10, P.metal2 if coal else P.rust2, x=-15.6, y=0.0, z=12.8))
    m.add(cylinder(0.9, 1.4, 8, P.dark, x=-14.6, y=-0.8, z=13.4))
    m.add(box_at(-13.9, -1.5, 14.0, -13.6, -0.1, 14.6, P.light if coal else P.glass,
                 emissive=True, fragile=True))
    m.add(dome(1.2, 1.2, 8, 2, P.white if coal else P.metal, x=-16.4, y=1.0, z=13.4))
    # kedge anchor winch at the stern
    m.add(cylinder(0.9, 1.0, 6, P.dark, x=-19.0, y=-7.6, z=dz))
    # deck cargo (extras): tarped vehicles, crates, troops
    tarp = (96, 104, 70) if coal else (130, 108, 74)
    crate = P.olive if coal else P.rust

    def tarped(x0, y0, x1, y1, h, col):
        return [hull([(x0, y0, dz), (x1, y0, dz), (x1, y1, dz), (x0, y1, dz),
                      (x0 + 0.8, y0 + 0.6, dz + h), (x1 - 0.8, y0 + 0.6, dz + h),
                      (x1 - 0.8, y1 - 0.6, dz + h), (x0 + 0.8, y1 - 0.6, dz + h)], col),
                box_at(x0 + 1.2, y0 - 0.05, dz + h * 0.3, x0 + 1.8, y1 + 0.05, dz + h + 0.05,
                       mix(col, (20, 20, 20), 0.35), outline=False),
                box_at(x1 - 1.8, y0 - 0.05, dz + h * 0.3, x1 - 1.2, y1 + 0.05, dz + h + 0.05,
                       mix(col, (20, 20, 20), 0.35), outline=False)]

    def troops(x0, y0, n):
        out = []
        for i in range(n):
            x, y = x0 + (i % 3) * 1.6, y0 + (i // 3) * 1.6
            out.append(cylinder(0.55, 1.6, 6, P.pants if coal else P.cloth, x=x, y=y, z=dz))
            out.append(dome(0.5, 0.5, 6, 2, P.helmet, x=x, y=y, z=dz + 1.6))
        return out
    load1 = Model(tarped(4.0, -5.8, 13.4, -0.6, 4.0, tarp)
                  + [box_at(4.6, -6.0, dz, 5.6, -0.4, dz + 0.3, P.dark, outline=False)])
    load2 = Model([load1] + tarped(4.0, 0.6, 13.4, 5.8, 4.4, mix(tarp, P.khaki, 0.3))
                  + [box_at(-6.0, -5.6, dz, -1.0, -1.6, dz + 3.0, crate),
                     box_at(-5.6, -5.2, dz + 3.0, -1.4, -2.0, dz + 3.3, P.dark),
                     box_at(-1.0, -5.6, dz, 2.6, -2.4, dz + 2.4, P.khaki if coal else P.plate)])
    load3 = Model([load2] + tarped(-6.4, 0.6, 2.6, 5.8, 3.8, tarp)
                  + troops(-11.4, -4.6, 6) + troops(-11.4, 1.8, 3))
    return UnitModel(body=m, muzzle=(16.0, 10.0),
                     extras={"load1": load1, "load2": load2, "load3": load3,
                             "trophy": _trophy(P, coal, -17.4, -4.2, 12.8)},
                     waterline=H.outline)


_NV_FOAM_C = (168, 196, 192)
_NV_SAND = (184, 154, 106)
#: the Sea Oil Rig's legs (footprint px): the view / foam rings use them
SEA_RIG_LEGS = ((10.0, 10.0), (54.0, 10.0), (10.0, 54.0), (54.0, 54.0))


def _foam_ring(x: float, y: float, r: float) -> Part:
    """A flat ring of foam round a pile standing in the water (kept as it is in
    the damaged look, never in a shadow)."""
    return cylinder(r, 0.05, 10, _NV_FOAM_C, x=x, y=y, z=0.0, emissive=True, layer=-1,
                    outline=False, tag="foam")


def _sand_drift(m: Model, rng, x: float, y: float, rx: float, ry: float, z: float) -> None:
    """A low drift of sand blown onto a slab."""
    pts = []
    for k in range(7):
        a = k * math.tau / 7 + rng.uniform(-0.2, 0.2)
        pts.append((x + math.cos(a) * rx * rng.uniform(0.7, 1.0),
                    y + math.sin(a) * ry * rng.uniform(0.7, 1.0), z))
    pts.append((x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), z + rng.uniform(0.5, 0.9)))
    m.add(hull(pts, mix(_NV_SAND, (150, 124, 86), rng.uniform(0.0, 0.4)), outline=False))


def _container(m: Model, rng, x0, y0, x1, y1, z, col, coal: bool) -> None:
    """A shipping container (long axis along x) with ribbed sides and doors."""
    h = 5.6
    m.add(box_at(x0, y0, z, x1, y1, z + h, col))
    rib = mix(col, (20, 20, 20), 0.3)
    n = int((x1 - x0) / 2.2)
    for i in range(1, n):
        x = x0 + (x1 - x0) * i / n
        m.add(box_at(x - 0.25, y1, z + 0.4, x + 0.25, y1 + 0.15, z + h - 0.4, rib, outline=False))
    m.add(box_at(x1, y0 + 0.5, z + 0.4, x1 + 0.15, y1 - 0.5, z + h - 0.4, rib, outline=False))
    if not coal and rng.random() < 0.7:
        x = rng.uniform(x0, x1 - 3)
        m.add(box_at(x, y1, z + rng.uniform(0.4, 2.0), x + rng.uniform(1.5, 3.0), y1 + 0.2,
                     z + h - 0.3, _rusty(rng, _NV_RUST), outline=False))


def _harbor(f, P):
    """Harbor (3 x 3 tiles, section 57): a weathered concrete quay with chevron
    kerbs, bollards and tyre fenders, sand drifting onto it, a warehouse with a
    corrugated roof and roller door, stacked containers, the lattice mast of the
    slewing repair crane in the middle of the yard (its top turns: ``crane``,
    section 95), a repair berth with a boat on keel blocks, plate stacks and gas
    bottles, fuel drums; the cannon turret on its plinth.  Raiders: rust, patch
    panels and scrap.  The view adds the
    water's foam, the fenders' shade and the sand spilling onto the land round
    the quay (``sprites.waterfront_decal``)."""
    coal = f == "coalition"
    rng = random.Random(5741 if coal else 5742)
    m = Model()
    slab = mix(P.concrete, _NV_SAND, 0.12) if coal else mix(P.concrete2, _NV_SAND, 0.12)
    zq = 2.6
    m.add(box_at(1, 1, 0, 95, 95, zq, slab))                                     # quay slab
    for _ in range(9):                                                            # worn patches
        x, y = rng.uniform(4, 80), rng.uniform(44, 86)
        m.add(box_at(x, y, zq, x + rng.uniform(5, 14), y + rng.uniform(3, 8), zq + 0.04,
                     mix(slab, (70, 66, 60) if rng.random() < 0.6 else P.concrete, 0.3),
                     outline=False))
    for x in (32.0, 64.0):                                                        # joints
        m.add(box_at(x, 1, zq, x + 0.4, 95, zq + 0.05, mix(slab, (30, 30, 30), 0.4),
                     outline=False))
    # slip rails of the repair berth, a painted lorry lane and oil stains
    for y in (64.0, 76.0):
        for d in (-0.9, 0.5):
            m.add(box_at(58, y + d, zq, 92, y + d + 0.5, zq + 0.12, P.dark, outline=False))
    for k in range(5):
        m.add(box_at(48.6, 59 + k * 7, zq, 49.6, 63 + k * 7, zq + 0.08, P.hazard,
                     outline=False))
    for _ in range(5):
        m.add(cylinder(rng.uniform(1.2, 2.8), 0.05, 8, mix(slab, (30, 26, 22), 0.4),
                       x=rng.uniform(28, 86), y=rng.uniform(46, 90), z=zq, outline=False))
    # chevron kerbs on the quay edges
    for k in range(12):
        col = P.hazard if k % 2 == 0 else P.black
        x = 1 + k * 94 / 12
        for y0 in (1.0, 93.6):
            m.add(box_at(x, y0, zq, x + 94 / 12, y0 + 1.4, zq + 0.9, col))
    for x0 in (1.0, 93.6):
        m.add(box_at(x0, 2.4, zq, x0 + 1.4, 93.6, zq + 0.9, P.concrete))
    # tyre fenders on the quay faces, bollards on top
    for x in (10, 24, 38, 52, 66, 80):
        m.add(cyl_between((x, 95.0, 1.3), (x, 95.8, 1.3), 1.2, 8, _NV_TYRE))
        m.add(cylinder(1.1, 1.8, 6, P.dark, x=x + 6, y=92.4, z=zq))
        m.add(cylinder(1.4, 0.4, 6, P.dark, x=x + 6, y=92.4, z=zq + 1.8))
    for y in (14, 34, 54, 74):
        for x, xa in ((0.2, 1.0), (95.0, 95.8)):
            m.add(cyl_between((x, y, 1.3), (xa, y, 1.3), 1.2, 8, _NV_TYRE))
    # rust stains bleeding from the bollards over the south face
    for x in (16, 44, 72, 86):
        m.add(box_at(x, 95.02, 0.2, x + 0.9, 95.15, zq, mix(_NV_RUST, slab, 0.4),
                     outline=False))
    # sand blown onto the quay
    for (x, y, rx, ry) in ((6, 48, 5, 3), (90, 60, 4, 6), (46, 90, 7, 2.5), (5, 88, 4, 4),
                           (88, 10, 5, 3)):
        _sand_drift(m, rng, x, y, rx, ry, zq)
    # warehouse: walls, corrugated roof, roller door, windows, team band
    wall = P.concrete if coal else P.rust3
    m.add(box_at(8, 8, zq, 56, 40, 15, wall))
    m.add(box_at(8.4, 8.4, zq, 55.6, 40.05, 5.0, P.main if coal else P.rust))
    roof = P.roof if coal else P.rust2
    for i in range(10):                                                           # ridges
        y = 7.0 + i * 3.4
        m.add(prism_x([(y, 15.0), (y + 3.4, 15.0), (y + 1.7, 16.4)], 7.0, 57.0,
                      roof if (coal or i % 3) else _rusty(rng, P.rust),
                      tag="roof" if i in (3, 7) else ""))
    m.add(box_at(8, 39.8, 7.0, 56, 40.4, 9.2, (0, 0, 0), team=True))
    for x in (12, 42, 50):
        m.add(box_at(x, 40, 10.0, x + 4, 40.6, 13.2, P.glass, shine=0.9))
    m.add(box_at(22, 40, zq, 38, 40.8, 12.0, P.metal))                           # roller door
    for k in range(6):
        m.add(box_at(22, 40.8, zq + 1.2 + k * 1.5, 38, 41.0, zq + 1.5 + k * 1.5,
                      mix(P.metal, (20, 20, 20), 0.25), outline=False))
    m.add(box_at(21, 40, 12.0, 39, 41.4, 12.8, P.hazard))
    if not coal:
        for _ in range(5):
            x, z = rng.uniform(9, 50), rng.uniform(4, 11)
            m.add(box_at(x, 40.05, z, x + rng.uniform(3, 6), 40.35, z + rng.uniform(2, 4),
                         _rusty(rng, P.rust), outline=False))
    for x in (12.0, 28.0, 36.0):                                                  # skylights
        m.add(box_at(x, 31.6, 16.0, x + 5.6, 35.0, 16.7, P.glass, shine=0.9, outline=False))
    m.add(box_at(23.6, 7.4, 16.3, 26.4, 40.4, 16.8, (0, 0, 0), team=True, outline=False))
    for x in (14.0, 30.0, 46.0):                                                  # roof vents
        m.add(cylinder(1.2, 1.4, 6, P.metal2, x=x, y=16, z=15.6))
    # detector mast + dish on the roof
    m.add(cyl_between((48, 22, 16.0), (48, 22, 25.0), 0.6, 4, P.metal2))
    for s in (-1, 1):
        m.add(cyl_between((48 + s * 3, 22, 16.0), (48, 22, 22.0), 0.3, 4, P.metal2,
                          outline=False))
    m.add(box_at(43, 20, 25.0, 53, 24, 25.8, P.dark))
    m.add(dome(5.0, 2.6, 10, 2, P.white, x=20, y=26, z=16.0))
    # container stacks
    cols = ((150, 62, 42), (56, 92, 120), (92, 110, 70), (196, 186, 160), (170, 112, 40))
    k = 0
    for (x0, y0, n) in ((6, 48, 2), (6, 56, 1), (6, 66, 2), (26, 70, 1), (26, 48, 1)):
        for lv in range(n):
            col = cols[k % len(cols)] if coal else _rusty(rng, cols[k % len(cols)])
            _container(m, rng, x0, y0, x0 + 16, y0 + 6.4, zq + lv * 5.6, col, coal)
            k += 1
    # fuel drums by the lane
    for (x, y, c) in ((44, 80, P.red), (47, 82, P.blue), (44, 84, P.olive), (48, 86, P.red)):
        m.add(_barrel(x, y, zq, P, c, r=1.3, h=3.0))
    # the repair crane's mast in the middle of the yard (its top: ``crane``)
    _dock_crane_mast(m, P, coal, rng)
    # repair berth: a boat on keel blocks between the slip rails, a hull plate being
    # fitted, plate stacks, gas bottles and a parts container
    hc = (150, 62, 42) if coal else _rusty(rng, P.rust)
    for x in (62.0, 70.0, 78.0):
        m.add(box_at(x, 66.5, zq, x + 1.6, 73.5, zq + 1.3, P.wood))
    bx0, by = 59.0, 70.0
    prof = [(bx0, by - 3.4), (bx0 + 15.0, by - 3.4), (bx0 + 22.0, by), (bx0 + 15.0, by + 3.4),
            (bx0, by + 3.4)]
    m.add(prism_z(prof, zq + 1.3, zq + 2.6, _NV_BOOT if coal else _NV_FOUL))
    m.add(prism_z(prof, zq + 2.6, zq + 4.6, (70, 76, 80) if coal else P.rust2))
    m.add(prism_z([(bx0 + 1.2, by - 2.4), (bx0 + 14.6, by - 2.4), (bx0 + 19.6, by),
                   (bx0 + 14.6, by + 2.4), (bx0 + 1.2, by + 2.4)], zq + 4.6, zq + 4.75, hc,
                  outline=False))
    m.add(box_at(bx0 + 1.6, by - 2.0, zq + 4.7, bx0 + 5.6, by + 2.0, zq + 7.0,
                 P.white if coal else P.rust3))
    m.add(box_at(bx0 + 5.6, by - 1.6, zq + 5.6, bx0 + 5.8, by + 1.6, zq + 6.6, P.glass,
                 shine=0.8, outline=False))
    m.add(box_at(bx0 + 8.0, by + 3.5, zq + 2.2, bx0 + 12.6, by + 3.75, zq + 4.4,       # new plate
                 (176, 86, 52), outline=False))
    for (x, y, n_) in ((84.0, 82.0, 4), (74.0, 84.0, 3), (62.0, 56.0, 3)):
        for i in range(n_):
            m.add(box_at(x - i * 0.3, y, zq + i * 0.5, x + 7.0 - i * 0.3, y + 5.0, zq + 0.5 + i * 0.5,
                         (150, 62, 42) if (coal and i == n_ - 1) else
                         (P.metal2 if coal else _rusty(rng, P.rust)), outline=(i == n_ - 1)))
    for (x, y, c) in ((66.0, 84.0, P.red), (68.2, 84.6, P.blue), (66.8, 86.6, P.red)):
        m.add(cylinder(0.8, 3.4, 6, c if coal else _rusty(rng, c), x=x, y=y, z=zq))
    _container(m, rng, 72.0, 52.0, 88.0, 58.4, zq, (56, 92, 120) if coal else (150, 62, 42),
               coal)
    m.add(_flag(90, 6, zq, 22, P, (8, 5)))
    if not coal:
        m.add(_skull(60, 44, zq, 4, P))
        m.add(_barrel(64, 44, zq, P), _barrel(66, 41, zq, P, P.blue))
    # cannon turret on a plinth
    m.add(cylinder(9.4, 3.0, 14, P.concrete2 if coal else P.concrete, x=76, y=24, z=zq))
    m.add(cylinder(9.6, 0.5, 14, P.hazard, x=76, y=24, z=zq + 3.0))
    m.add(cylinder(8.7, 0.12, 14, mix(P.concrete3, P.dark, 0.35), x=76, y=24, z=zq + 3.5,
                   outline=False))
    for k in range(8):                                                            # bolts
        a = k * math.tau / 8
        m.add(cylinder(0.5, 0.3, 4, P.metal2, x=76 + math.cos(a) * 8.0,
                       y=24 + math.sin(a) * 8.0, z=zq + 3.6, outline=False))
    z0 = zq + 3.6
    t = Model()
    t.add(cylinder(7.0, 1.2, 12, P.dark, z=z0))
    t.add(hull([(6.0, -3.6, z0 + 1.2), (6.0, 3.6, z0 + 1.2), (-6.6, -5.6, z0 + 1.2),
                (-6.6, 5.6, z0 + 1.2), (4.6, -2.8, z0 + 5.6), (4.6, 2.8, z0 + 5.6),
                (-5.8, -4.4, z0 + 5.8), (-5.8, 4.4, z0 + 5.8)], P.main if coal else P.rust))
    t.add(box_at(-5.6, -3.6, z0 + 5.9, -2.6, 3.6, z0 + 6.5, (0, 0, 0), team=True))
    t.add(cyl_between((5.0, 0, z0 + 3.2), (24.0, 0, z0 + 3.2), 1.2, 8, P.gun))
    t.add(cyl_between((11.0, 0, z0 + 3.2), (13.0, 0, z0 + 3.2), 1.7, 8, P.gun))
    t.add(box_at(24.0, -1.8, z0 + 1.8, 26.4, 1.8, z0 + 4.6, P.gun))
    return m, t, (76.0, 24.0), [], 33.0, dict(crane=_dock_crane(f, P))


def _sea_oil_rig(f, P):
    """Sea oil rig (2 x 2 tiles, section 57): a platform on four braced legs
    standing in rings of foam, a boat landing with a ladder, a grated deck with
    railings, the derrick, an accommodation block, a pedestal crane, an oil
    tank, a lifeboat capsule, a helideck (Coalition) or a scrap pad (Raiders)
    and a flare boom with its flame.  Rust streaks run down the legs."""
    coal = f == "coalition"
    rng = random.Random(5751 if coal else 5752)
    m = Model()
    leg = P.metal2 if coal else P.rust3
    brace = P.dark if coal else P.rust2
    for (x, y) in SEA_RIG_LEGS:
        m.add(_foam_ring(x, y, 4.8))
        m.add(cylinder(3.0, 12.0, 8, leg, x=x, y=y, z=0.0))
        m.add(cylinder(3.3, 1.2, 8, P.hazard, x=x, y=y, z=0.3))                 # splash zone
        m.add(cylinder(3.15, 1.6, 8, mix(_NV_RUST, _NV_RUST_DK, 0.3), x=x, y=y, z=1.5,
                       outline=False))
        for k in range(2 if coal else 4):
            a = rng.uniform(0.3, 2.8)
            px, py = x + math.cos(a) * 3.05, y + math.sin(a) * 3.05
            m.add(box_at(px - 0.4, py, rng.uniform(2.5, 5.0), px + 0.4, py + 0.12,
                         rng.uniform(9.0, 11.5), mix(_NV_RUST, _NV_RUST_DK, rng.random()),
                         outline=False))
    legs = SEA_RIG_LEGS
    for i, j in ((0, 1), (1, 3), (3, 2), (2, 0)):
        (ax, ay), (bx, by) = legs[i], legs[j]
        m.add(beam((ax, ay, 4.0), (bx, by, 4.0), 1.2, 1.2, brace))
        m.add(beam((ax, ay, 4.0), (bx, by, 11.0), 0.8, 0.8, brace, outline=False))
        m.add(beam((bx, by, 4.0), (ax, ay, 11.0), 0.8, 0.8, brace, outline=False))
    # boat landing on the south side with a ladder up to the deck
    m.add(box_at(22, 58, 3.0, 40, 63, 3.8, P.metal if coal else P.wood))
    for x in (22.5, 39.5):
        m.add(cyl_between((x, 62.5, 0.0), (x, 62.5, 3.0), 0.5, 6, brace))
        m.add(_foam_ring(x, 62.5, 1.6))
    m.add(beam((30, 60.5, 3.8), (30, 59.0, 12.0), 1.2, 0.3, P.hazard, outline=False))
    # main deck with grated edges and railings
    deckc = P.concrete2 if coal else P.wood
    m.add(box_at(4, 4, 12.0, 60, 60, 14.2, deckc))
    m.add(box_at(4, 4, 14.2, 60, 60, 14.25, mix(deckc, (30, 30, 30), 0.15), outline=False))
    for (x0, y0, x1, y1) in ((4, 4, 60, 4.6), (4, 59.4, 60, 60), (4, 4, 4.6, 60),
                             (59.4, 4, 60, 60)):
        m.add(box_at(x0, y0, 15.8, x1, y1, 16.2, P.hazard if coal else P.rust3, outline=False,
                     fragile=True))
    for x in (4.3, 18.0, 32.0, 46.0, 59.7):
        m.add(box_at(x - 0.2, 59.5, 14.2, x + 0.2, 59.9, 15.8, P.dark, outline=False))
    if not coal:
        for _ in range(5):                                                   # patch plates
            x, y = rng.uniform(6, 50), rng.uniform(6, 50)
            m.add(box_at(x, y, 14.2, x + rng.uniform(4, 9), y + rng.uniform(3, 7), 14.4,
                         _rusty(rng, P.rust), outline=False))
    # derrick
    base = [(14, 14), (30, 14), (30, 30), (14, 30)]
    top = [(20, 20), (24, 20), (24, 24), (20, 24)]
    dc = P.metal2 if coal else P.rust2
    for (bx, by), (tx, ty) in zip(base, top):
        for k in range(4):                                     # red and white bands
            p0, p1 = k / 4.0, (k + 1) / 4.0
            m.add(beam((bx + (tx - bx) * p0, by + (ty - by) * p0, 14.2 + 31.8 * p0),
                       (bx + (tx - bx) * p1, by + (ty - by) * p1, 14.2 + 31.8 * p1), 1.2, 1.2,
                       ((196, 58, 46) if k % 2 == 0 else P.white) if coal
                       else (dc if k % 2 == 0 else P.hazard)))
    for z in (22.0, 30.0, 38.0):
        k = (46.0 - z) / 31.8
        lo, hi = 22 - 8 * k, 22 + 8 * k
        for (a, b) in (((lo, lo), (hi, lo)), ((hi, lo), (hi, hi)), ((hi, hi), (lo, hi)),
                       ((lo, hi), (lo, lo))):
            m.add(beam((a[0], a[1], z), (b[0], b[1], z), 0.7, 0.7, P.metal, outline=False))
    m.add(box_at(19, 19, 46.0, 25, 25, 48.0, P.dark))
    m.add(box_at(12, 12, 14.2, 32, 32, 15.4, P.dark))                          # drill floor
    # accommodation module + team band
    m.add(box_at(18, 36, 14.2, 34, 56, 24.0, P.concrete if coal else P.rust3))
    m.add(box_at(17, 35, 24.0, 35, 57, 25.2, P.roof if coal else P.rust2, tag="roof"))
    m.add(box_at(18, 55.9, 18.0, 34, 56.5, 20.4, (0, 0, 0), team=True))
    for x in (20.0, 25.0, 30.0):
        m.add(box_at(x, 56, 21.0, x + 2.6, 56.4, 23.0, P.glass, shine=0.8, outline=False))
    m.add(box_at(26, 56, 14.2, 29, 56.4, 18.6, P.dark, outline=False))
    # lifeboat capsule on the module's side
    m.add(hull([(10, 50, 14.2), (16, 50, 14.2), (10, 54.4, 14.2), (16, 54.4, 14.2),
                (10.6, 50.6, 17.0), (15.4, 50.6, 17.0), (10.6, 53.8, 17.0),
                (15.4, 53.8, 17.0)], _NV_LIFEBOAT if coal else _rusty(rng, P.hazard)))
    # oil tank + pipes
    m.add(cylinder(5.0, 8.0, 10, P.metal2 if coal else P.rust, x=46, y=46, z=14.2))
    m.add(cylinder(5.2, 1.0, 10, (0, 0, 0), x=46, y=46, z=17.6, team=True))
    m.add(dome(5.0, 1.6, 10, 2, P.metal2 if coal else P.rust, x=46, y=46, z=22.2))
    m.add(cyl_between((30, 22, 15.4), (41, 44, 15.4), 0.7, 6, P.metal, outline=False))
    m.add(cyl_between((41, 46, 15.0), (41, 46, 2.0), 0.7, 6, P.metal, outline=False))   # riser
    # pedestal crane
    m.add(cylinder(1.6, 7.0, 8, P.hazard if coal else P.rust3, x=54, y=30, z=14.2))
    m.add(box_at(52, 28, 21.2, 57, 32.4, 23.2, P.dark))
    m.add(beam((54, 30, 22.4), (40, 30, 30.0), 1.0, 1.0, P.hazard if coal else P.rust3))
    m.add(cyl_between((40, 30, 30.0), (40, 30, 20.0), 0.15, 4, P.black, outline=False))
    # helideck (Coalition) / scrap pad (Raiders) over the north-east corner
    if coal:
        m.add(cylinder(9.0, 1.0, 10, P.dark, x=48, y=14, z=16.2))
        m.add(cylinder(8.0, 0.1, 10, P.hazard, x=48, y=14, z=17.2, outline=False))
        m.add(cylinder(7.2, 0.12, 10, (70, 76, 70), x=48, y=14, z=17.2, outline=False))
        for (x0, y0, x1, y1) in ((45, 10.5, 46.4, 17.5), (49.6, 10.5, 51, 17.5),
                                 (46.4, 13.3, 49.6, 14.7)):
            m.add(box_at(x0, y0, 17.32, x1, y1, 17.4, P.white, outline=False))
        for (x, y) in ((40, 6), (56, 6), (40, 22), (56, 22)):
            m.add(beam((x, y, 14.2), (48 + (x - 48) * 0.6, 14 + (y - 14) * 0.6, 16.2), 0.7,
                       0.7, P.metal, outline=False))
    else:
        m.add(box_at(40, 6, 14.2, 57, 21, 15.4, P.plate))
        m.add(box_at(41, 7, 15.4, 50, 13, 15.6, _rusty(rng, P.rust), outline=False))
        m.add(_barrel(54, 18, 15.4, P), _barrel(52, 20, 15.4, P, P.blue))
    # flare boom off the north-west corner with the burner
    m.add(beam((6, 8, 14.2), (1.0, 1.0, 34.0), 1.0, 1.0, P.metal if coal else P.rust2))
    m.add(beam((10, 4, 14.2), (1.0, 1.0, 34.0), 0.7, 0.7, P.metal if coal else P.rust2,
               outline=False))
    m.add(cylinder(1.2, 2.0, 6, _NV_SOOT, x=1.0, y=1.0, z=34.0))
    m.add(_flag(55, 58, 16.2, 16, P, (7, 4)))
    return m, None, None, [(1.0, 1.0, 36.4, "flame")], 48.0, dict(
        fire_points=[(1.0, 1.0, 35.0), (30.0, 46.0, 24.0), (22.0, 22.0, 46.0),
                     (46.0, 46.0, 22.0)])


def sea_mine_model() -> Model:
    """A sea mine (section 57): a rusty, riveted sphere half out of the water with
    contact horns and a lifting eye; z = 0 is the water line."""
    rng = random.Random(5761)
    m = Model()
    body = (92, 84, 74)
    m.add(dome(4.4, 4.0, 10, 3, body, z=0.0))
    m.add(cylinder(4.5, 0.5, 10, mix(_NV_RUST, body, 0.3), z=1.0, outline=False))   # seam
    for k in range(5):
        a = k * math.tau / 5 + 0.3
        x, y = math.cos(a) * 2.8, math.sin(a) * 2.8
        m.add(cyl_between((x, y, 2.6), (x * 1.55, y * 1.55, 4.4), 0.45, 4, (44, 42, 40)))
        m.add(box_at(x * 1.55 - 0.5, y * 1.55 - 0.5, 4.2, x * 1.55 + 0.5, y * 1.55 + 0.5, 4.8,
                     (150, 140, 120), outline=False))
    m.add(cyl_between((0, 0, 4.0), (0, 0, 5.4), 0.3, 4, (44, 42, 40)))
    for _ in range(4):
        a = rng.uniform(0, math.tau)
        m.add(box_at(math.cos(a) * 3.8, math.sin(a) * 3.8 - 0.1, 0.4, math.cos(a) * 3.8 + 0.6,
                     math.sin(a) * 3.8 + 0.1, rng.uniform(1.6, 2.6), _NV_RUST, outline=False))
    return m


_UNIT_BUILDERS = {
    "oil_tanker": _oil_tanker,
    "corvette": _corvette,
    "u_boat": _u_boat,


    "landing_craft": _landing_craft,
    "speed_boat": _speed_boat,
    "flame_tank": _flame_tank,
    "light_tank": _light_tank,
    "minelayer": _minelayer,
    "scavenger": _scavenger,
    "bulldozer": _bulldozer,
    "harvester": _harvester,
    "soldier": lambda f, P: _infantry(f, P, "soldier"),
    "rocket_soldier": lambda f, P: _infantry(f, P, "rocket"),
    "mortar_team": _mortar_team,
    "medic": lambda f, P: _infantry(f, P, "medic"),
    "buggy": _buggy,
    "patrol_jeep": _patrol_jeep,
    "ifv": _ifv,
    "cannon_truck": _cannon_truck,
    "aa_jeep": _aa_jeep,
    "heavy": _heavy,
    "light_heli": _light_heli,
    "rocket_truck": _rocket_truck,
    "heavy_heli": _heavy_heli,
    "gunship": _gunship,
    "bomber": _bomber,
    "sniper": lambda f, P: _infantry(f, P, "sniper"),
    "engineer": lambda f, P: _infantry(f, P, "engineer"),
    "recon_scanner": _recon_scanner,
    "flamethrower": lambda f, P: _infantry(f, P, "flame"),
    "sand_mutant": _sand_mutant,
    "catapult_truck": _catapult_truck,
}


# ---------------------------------------------------------------------------
# buildings
# ---------------------------------------------------------------------------

T = TILE


def _hq_turret(f, P, z0) -> Model:
    """Rotating twin machine cannon of the main building (pivot at 0, 0)."""
    coal = f == "coalition"
    t = Model()
    t.add(cylinder(5.2, 2.0, 12, P.dark, z=z0))
    if coal:
        t.add(hull([(5.0, -3.8, z0 + 2), (5.0, 3.8, z0 + 2), (-5.0, -4.6, z0 + 2),
                    (-5.0, 4.6, z0 + 2), (3.6, -3.0, z0 + 6.4), (3.6, 3.0, z0 + 6.4),
                    (-4.4, -3.8, z0 + 6.6), (-4.4, 3.8, z0 + 6.6)], P.main))
        t.add(box_at(-4.0, -2.0, z0 + 6.6, -1.0, 2.0, z0 + 7.2, (0, 0, 0), team=True))
    else:
        t.add(box_at(-5.0, -4.2, z0 + 2, 3.6, 4.2, z0 + 6.6, P.rust3))
        t.add(beam((3.6, -4.6, z0 + 2), (5.2, -4.6, z0 + 7.4), 0.6, 9.2, P.plate))
        t.add(box_at(-4.4, -2.0, z0 + 6.6, -1.4, 2.0, z0 + 7.2, (0, 0, 0), team=True))
        t.add(_spike((-4.0, -4.2, z0 + 6.6), (-4.6, -4.6, z0 + 9.0), 0.5, P.metal2))
    for y in (-1.5, 1.5):
        t.add(cyl_between((5.2, y, z0 + 4.2), (16.0, y, z0 + 4.2), 0.7, 6, P.gun))
        t.add(cyl_between((16.0, y, z0 + 4.2), (17.4, y, z0 + 4.2), 0.95, 6, P.gun))
    t.add(box_at(-1.0, 4.2 if coal else 4.2, z0 + 2.4, 2.0, 6.0, z0 + 4.8, P.gun))
    return t


def _main_building(f, P):
    W, D = 3 * T, 3 * T
    m = Model()
    if f == "coalition":
        m.add(tapered_box(92, 92, 86, 86, 4, P.concrete2, x=48, y=48))
        m.add(tapered_box(80, 74, 72, 66, 20, P.concrete, x=48, y=50, z=4))
        m.add(box_at(13, 18, 24, 83, 82, 25.5, P.concrete2, tag="roof"))
        # entrance porch with blast door
        m.add(box_at(32, 80, 4, 64, 91, 17, P.concrete))
        m.add(box_at(31, 79, 17, 65, 92, 18.4, P.concrete2))
        m.add(box_at(36, 91, 4, 60, 91.6, 14, P.metal))
        m.add(box_at(47.6, 91.6, 4, 48.4, 91.9, 14, P.dark))
        m.add(box_at(35, 91, 14.6, 61, 91.8, 16.6, (0, 0, 0), team=True))
        for i in range(6):
            m.add(box_at(33 + i * 5.2, 91.8, 1.0, 35.6 + i * 5.2, 92.6, 4.0, P.hazard))
        # command tower
        m.add(box_at(18, 22, 25.5, 50, 50, 37, P.concrete))
        m.add(box_at(19, 50, 30, 49, 50.6, 34, P.glass, shine=0.9))
        m.add(box_at(17, 21, 37, 51, 51, 38.5, P.concrete2, tag="roof"))
        m.add(box_at(17, 51, 26.5, 51, 52, 29.5, (0, 0, 0), team=True))
        # radar dish + antennas (fragile)
        m.add(cylinder(1.2, 5.0, 6, P.metal, x=40, y=30, z=38.5, fragile=True))
        m.add(frustum(1.6, 7.0, 2.4, 10, P.white, fragile=True)
              .rot_y(0.9).move(40, 30, 44.2))
        m.add(cylinder(0.4, 14, 4, P.metal2, x=22, y=25, z=38.5, fragile=True))
        m.add(cylinder(0.4, 10, 4, P.metal2, x=26, y=24, z=38.5, fragile=True))
        # roof details: panel seams, team chevron emblem, vents
        for x in (54, 66):
            m.add(box_at(x, 19, 25.5, x + 0.8, 81, 25.8, P.concrete3))
        m.add(box_at(51, 44, 25.5, 82, 44.8, 25.8, P.concrete3))
        m.add(box_at(56, 22, 25.5, 80, 28, 26.3, (0, 0, 0), team=True))
        m.add(beam((58, 32, 25.9), (66, 40, 25.9), 2.6, 0.5, (0, 0, 0), team=True))
        m.add(beam((66, 40, 25.9), (74, 32, 25.9), 2.6, 0.5, (0, 0, 0), team=True))
        # armoured olive corner bunkers with gun slits
        for bx0 in (6, 74):
            m.add(tapered_box(18, 16, 14, 12, 9, P.main, x=bx0 + 8, y=82, z=4))
            m.add(box_at(bx0 + 2.5, 89.6, 9.0, bx0 + 13.5, 90.2, 10.4, P.black))
            m.add(box_at(bx0 + 3, 78, 13, bx0 + 13, 86, 13.8, P.main2))
        m.add(box_at(18, 58, 25.5, 30, 70, 28.5, P.metal))
        m.add(box_at(20, 60, 28.5, 28, 68, 29.2, P.dark))
        m.add(box_at(34, 60, 25.5, 42, 66, 27.5, P.metal2))
        m.add(dome(5, 3.5, 10, 2, P.concrete2, x=47, y=72, z=25.5))
        # turret ring (pivot on the roof)
        m.add(cylinder(7.5, 2.0, 12, P.concrete2, x=66, y=62, z=25.5))
        # sandbags + flag
        m.add(_sandbags(26, 93, 31, 86, P, size=3.5))
        m.add(_sandbags(65, 86, 70, 93, P, size=3.5))
        m.add(_flag(8, 60, 4, 24, P, (9, 6)))
        m.add(box_at(4, 20, 4, 12, 48, 8, P.main2))          # side armour skirts
        m.add(box_at(84, 20, 4, 92, 48, 8, P.main2))
        for x, y in ((8, 8), (88, 8)):
            m.add(cylinder(1.0, 3.0, 6, P.metal, x=x, y=y, z=4))
            m.add(box_at(x - 1, y - 1, 7.0, x + 1, y + 1, 8.0, P.light, emissive=True,
                         fragile=True))
        turret = _hq_turret(f, P, 27.5)
        return m, turret, (66.0, 62.0), [], 52.0
    # raiders stronghold
    m.add(tapered_box(92, 92, 88, 88, 3, P.concrete3, x=48, y=48))
    m.add(box_at(18, 22, 3, 78, 76, 26, P.rust2))
    m.add(box_at(17, 21, 26, 79, 77, 27.4, P.rust, tag="roof"))
    # leaning armour plates on the front wall
    for i, x in enumerate(range(20, 76, 9)):
        col = (P.plate, P.rust3, P.metal, P.olive)[i % 4]
        m.add(beam((x + 4, 80.5, 3.0), (x + 4, 76.6, 21.0 - (i % 3) * 2.5), 8.2, 1.0, col))
    # gate
    m.add(box_at(37, 79, 3, 59, 84, 16, P.dark))
    m.add(box_at(35, 78, 16, 61, 85, 18, P.metal))
    for x in (38.5, 43.0, 47.5, 52.0, 56.5):
        m.add(_spike((x, 84.6, 4.0), (x, 88.6, 4.0), 0.7, P.metal2))
    m.add(_skull(48, 85.2, 18.4, 7, P))
    # containers stacked around the keep
    m.add(box_at(4, 6, 3, 34, 20, 15, P.blue))
    m.add(box_at(6, 20, 3, 18, 50, 13, P.olive))
    m.add(box_at(78, 44, 3, 92, 76, 14, P.rust3))
    m.add(box_at(62, 6, 3, 92, 20, 12, P.metal))
    # upper level + watchtower
    m.add(box_at(24, 28, 27.4, 54, 52, 37, P.plate))
    m.add(box_at(23, 27, 37, 55, 53, 38.2, P.rust2, tag="roof"))
    m.add(box_at(25, 52, 30, 53, 52.6, 33, P.glass, shine=0.5))
    for x, y in ((30, 32), (40, 32), (30, 46), (40, 46)):
        m.add(beam((x, y, 38.2), (x + (35 - x) * 0.2, y + (39 - y) * 0.2, 50), 1.0, 1.0,
                   P.wood, fragile=True))
    m.add(box_at(28, 30, 50, 42, 48, 51.2, P.wood, fragile=True))
    m.add(tapered_box(16, 20, 3, 6, 5, P.rust, x=35, y=39, z=51.2, fragile=True))
    # smoke stacks
    for x, y in ((66, 32), (72, 38)):
        m.add(cylinder(2.6, 22, 8, P.gun, x=x, y=y, z=27.4))
        m.add(cylinder(3.2, 1.6, 8, P.rust2, x=x, y=y, z=49.4))
    # roof edge spikes and banners
    for x in (19, 30, 41, 52, 63, 77):
        m.add(_spike((x, 76.5, 27.4), (x, 79.0, 32.0), 0.8, P.metal2))
    m.add(box_at(22, 80.6, 8, 29, 81.2, 24, (0, 0, 0), team=True))
    m.add(box_at(67, 80.6, 8, 74, 81.2, 24, (0, 0, 0), team=True))
    m.add(_flag(35, 39, 56.2, 10, P, (8, 5)))
    m.add(_barrel(10, 60, 3, P), _barrel(13, 64, 3, P, P.blue), _barrel(84, 84, 3, P))
    m.add(cylinder(8.0, 2.0, 10, P.tire, x=62, y=60, z=27.4))
    turret = _hq_turret(f, P, 29.4)
    return m, turret, (62.0, 60.0), [(66, 32, 51.0, "smoke"), (72, 38, 51.0, "smoke")], 56.0


def _power_plant(f, P):
    m = Model()
    if f == "coalition":
        m.add(box_at(2, 2, 0, 62, 62, 2, P.concrete2))
        # turbine hall
        m.add(box_at(5, 32, 2, 38, 58, 15, P.concrete))
        m.add(box_at(4, 31, 15, 39, 59, 16.4, P.concrete2, tag="roof"))
        m.add(box_at(10, 58, 2, 22, 58.6, 11, P.metal))
        m.add(box_at(24, 58, 9, 37, 58.8, 13, (0, 0, 0), team=True))
        for x in (10, 18, 26):
            m.add(box_at(x, 38, 16.4, x + 5, 44, 18.4, P.metal2))
        m.add(cylinder(1.6, 12, 8, P.metal, x=33, y=36, z=16.4))
        # cooling tower: hyperboloid from stacked frustums
        cx, cy = 42, 22
        rings = [(0, 15.5), (8, 12.6), (14, 10.6), (19, 9.8), (22, 10.0), (26, 10.8)]
        cols = [P.concrete, (0, 0, 0), P.concrete, P.concrete, P.concrete]
        for i in range(len(rings) - 1):
            z0, r0 = rings[i]
            z1, r1 = rings[i + 1]
            m.add(frustum(r0, r1, z1 - z0, 14, cols[i], x=cx, y=cy, z=2 + z0, team=i == 1))
        m.add(cylinder(10.0, 0.3, 14, P.black, x=cx, y=cy, z=28))
        # transformers with insulators
        m.add(box_at(44, 44, 2, 60, 58, 9, P.metal))
        for x in (47, 52, 57):
            m.add(cylinder(0.9, 4.0, 6, P.white, x=x, y=51, z=9))
            m.add(box_at(x - 1.4, 49.6, 13, x + 1.4, 52.4, 13.8, P.gun))
        m.add(box_at(43, 43, 2, 61, 44, 6, P.hazard))
        m.add(box_at(46, 58, 4, 58, 58.6, 6, P.light, emissive=True))
        m.add(_flag(5, 6, 2, 18, P, (7, 4)))
        return m, None, None, [(cx, cy, 30.0, "steam")], 30.0
    # raiders scrap generator
    m.add(box_at(3, 3, 0, 61, 61, 1.5, P.concrete3))
    m.add(box_at(6, 30, 1.5, 32, 54, 13, P.metal))
    for i in range(4):
        m.add(box_at(8 + i * 6, 34, 13, 12 + i * 6, 50, 16, P.rust2))
    m.add(box_at(32, 33, 1.5, 34, 51, 11, P.dark))           # radiator
    m.add(box_at(5, 54, 1.5, 33, 56, 9, P.rust3))
    # team tarp roof on poles
    for x, y in ((6, 28), (32, 28), (6, 56), (32, 56)):
        m.add(beam((x, y, 1.5), (x, y, 21), 1.0, 1.0, P.wood))
    m.add(prism_x([(26, 21), (42, 21), (34, 26)], 4, 34, (0, 0, 0), team=True))
    # exhaust stacks
    for x, y, h in ((14, 14, 36), (25, 12, 42)):
        m.add(cylinder(2.8, h, 8, P.gun, x=x, y=y, z=1.5))
        m.add(cylinder(3.4, 1.4, 8, P.rust, x=x, y=y, z=1.5 + h * 0.5))
        m.add(cylinder(3.4, 2.0, 8, P.rust2, x=x, y=y, z=1.5 + h))
    m.add(beam((14, 14, 22), (25, 12, 24), 1.2, 1.2, P.metal))
    # fuel tank + drums
    m.add(cyl_between((38, 14, 6.5), (58, 14, 6.5), 5.5, 12, P.rust))
    m.add(cyl_between((44, 14, 6.6), (47, 14, 6.6), 5.6, 12, (0, 0, 0), team=True))
    m.add(box_at(40, 10, 1.5, 42, 18, 3, P.gun), box_at(54, 10, 1.5, 56, 18, 3, P.gun))
    for x, y, c in ((42, 34, P.blue), (47, 36, P.rust), (43, 40, P.olive), (52, 32, P.rust3)):
        m.add(_barrel(x, y, 1.5, P, c))
    m.add(_crate(54, 52, 1.5, 6, P), _crate(48, 54, 1.5, 4, P, P.olive))
    m.add(box_at(36, 46, 1.5, 40, 60, 4, P.metal2))
    m.add(cylinder(1.2, 3, 6, P.light, x=58, y=44, z=1.5, emissive=True))
    return m, None, None, [(14, 14, 39.0, "smoke"), (25, 12, 45.0, "smoke")], 46.0


def _refinery(f, P):
    m = Model()
    if f == "coalition":
        m.add(box_at(2, 2, 0, 94, 62, 2, P.concrete2))
        m.add(_banded_cylinder(16, 20, 2, 11, [(9, P.white, False), (3, (0, 0, 0), True),
                                              (6, P.white, False)], 14))
        m.add(dome(11, 4, 14, 2, P.white, x=16, y=20, z=20))
        m.add(_banded_cylinder(40, 16, 2, 8.5, [(6, P.khaki, False), (2.5, (0, 0, 0), True),
                                               (5, P.khaki, False)], 12))
        m.add(dome(8.5, 3, 12, 2, P.khaki, x=40, y=16, z=15.5))
        # distillation column with rings
        segs = []
        for i in range(5):
            segs += [(6.5, P.metal2, False), (1.2, P.metal, False)]
        m.add(_banded_cylinder(58, 18, 2, 3.4, segs, 10))
        m.add(cone(3.4, 3, 10, P.metal, x=58, y=18, z=2 + 7.7 * 5))
        m.add(cylinder(0.3, 6, 4, P.metal2, x=58, y=18, z=43.5, fragile=True))
        # pipes
        m.add(cyl_between((27, 20, 6), (36, 18, 6), 1.2, 6, P.metal))
        m.add(cyl_between((48.5, 16, 8), (54.6, 17, 8), 1.2, 6, P.metal))
        m.add(cyl_between((61.4, 18, 10), (72, 18, 10), 1.2, 6, P.metal))
        m.add(beam((72, 18, 10), (72, 40, 10), 2.4, 2.4, P.metal))
        for x in (66, 70):
            m.add(beam((x, 18, 2), (x, 18, 8.8), 1, 1, P.gun))
        # docking pad with loading arm
        m.add(box_at(60, 38, 2, 92, 61, 2.6, P.concrete))
        m.add(box_at(61, 39, 2.6, 91, 40, 2.9, P.hazard))
        m.add(box_at(61, 59, 2.6, 91, 60, 2.9, P.hazard))
        m.add(box_at(74, 47, 2.6, 78, 52, 2.9, P.white))
        m.add(cylinder(1.6, 12, 8, P.metal, x=64, y=42, z=2.6))
        m.add(beam((64, 42, 14), (78, 50, 13), 1.4, 1.4, P.hazard))
        m.add(cyl_between((78, 50, 13), (78, 50, 7), 0.6, 6, P.black))
        # control building
        m.add(box_at(76, 6, 2, 92, 28, 13, P.concrete))
        m.add(box_at(75, 5, 13, 93, 29, 14.2, P.concrete2, tag="roof"))
        m.add(box_at(78, 28, 7, 90, 28.6, 10, P.glass, shine=0.8))
        m.add(box_at(80, 28, 2, 85, 28.6, 6.5, P.metal))
        m.add(box_at(77, 7, 14.2, 91, 12, 14.8, (0, 0, 0), team=True))
        # flare stack
        m.add(cylinder(1.2, 26, 6, P.metal, x=8, y=52, z=2))
        m.add(cylinder(1.6, 1.2, 6, P.dark, x=8, y=52, z=28))
        m.add(box_at(14, 44, 2, 34, 56, 6, P.metal))
        m.add(box_at(14, 56, 2, 34, 56.6, 5, (0, 0, 0), team=True))
        return m, None, None, [(8, 52, 29.2, "flame")], 44.0
    # raiders crude refinery
    m.add(box_at(3, 3, 0, 93, 61, 1.5, P.concrete3))
    m.add(_banded_cylinder(16, 20, 1.5, 11, [(6, P.rust, False), (4, P.rust3, False),
                                            (3, (0, 0, 0), True), (5, P.rust2, False)], 12))
    m.add(cone(11, 4, 12, P.metal, x=16, y=20, z=19.5))
    m.add(_banded_cylinder(38, 14, 1.5, 7.5, [(5, P.blue, False), (6, P.rust, False)], 10))
    m.add(cylinder(7.5, 0.8, 10, P.metal, x=38, y=14, z=12.5))
    # crooked column of barrels
    z = 1.5
    for i, (r, h, col) in enumerate(((4.4, 8, P.metal), (3.6, 7, P.rust2), (4.0, 6, P.rust3),
                                     (3.2, 7, P.metal), (2.8, 6, P.rust))):
        m.add(cylinder(r, h, 8, col, x=58 + (i % 2) * 0.6, y=18, z=z))
        z += h
    m.add(cylinder(0.5, 6, 4, P.metal2, x=58.6, y=18, z=z, fragile=True))
    m.add(cyl_between((27, 20, 6), (31, 16, 6), 1.4, 6, P.rust2))
    m.add(cyl_between((45.5, 14, 8), (54, 17, 9), 1.4, 6, P.metal))
    m.add(cyl_between((62, 18, 12), (72, 22, 12), 1.4, 6, P.rust2))
    m.add(beam((72, 22, 12), (72, 40, 12), 2.2, 2.2, P.rust))
    m.add(beam((72, 22, 1.5), (72, 22, 10.8), 1.2, 1.2, P.wood))
    # steel plate pad
    for i, (x0, y0, x1, y1) in enumerate(((60, 38, 76, 50), (76, 38, 92, 49), (60, 50, 75, 61),
                                          (75, 49, 92, 61))):
        m.add(box_at(x0, y0, 1.5, x1, y1, 2.2 + (i % 2) * 0.3,
                     (P.metal, P.plate, P.metal2, P.rust3)[i]))
    m.add(box_at(73, 46, 2.6, 79, 53, 2.9, (0, 0, 0), team=True))
    m.add(beam((64, 40, 2.2), (64, 40, 14), 1.4, 1.4, P.rust))
    m.add(beam((64, 40, 14), (77, 50, 12), 1.2, 1.2, P.rust))
    m.add(cyl_between((77, 50, 12), (77, 50, 6), 0.6, 6, P.black))
    # shack
    m.add(box_at(76, 6, 1.5, 92, 26, 11, P.olive))
    m.add(prism_x([(4, 11), (28, 11), (16, 15)], 75, 93, P.rust2))
    m.add(box_at(80, 26, 1.5, 85, 26.6, 7, P.dark))
    m.add(box_at(86, 26, 6, 91, 26.6, 9, P.glass))
    m.add(box_at(76, 26, 9, 92, 26.8, 11, (0, 0, 0), team=True))
    # flare pit
    m.add(cylinder(5, 3, 8, P.metal, x=10, y=50, z=1.5))
    m.add(cylinder(4, 0.4, 8, P.light, x=10, y=50, z=4.5, emissive=True))
    m.add(_barrel(24, 50, 1.5, P), _barrel(28, 54, 1.5, P, P.blue), _barrel(22, 56, 1.5, P))
    m.add(_skull(42, 54, 1.5, 5, P))
    return m, None, None, [(10, 50, 5.0, "flame")], 40.0


def _oil_rig(f, P):
    m = Model()
    if f == "coalition":
        m.add(box_at(6, 22, 0, 58, 42, 1.5, P.concrete2))
        m.add(box_at(10, 26, 1.5, 54, 38, 3, P.metal))
        # samson post A-frame
        for y in (27.5, 36.5):
            m.add(beam((24, y, 3), (31, 32 + (y - 32) * 0.25, 22), 1.4, 1.4, P.gun))
            m.add(beam((38, y, 3), (31, 32 + (y - 32) * 0.25, 22), 1.4, 1.4, P.gun))
        # walking beam (team colour) + horse head
        m.add(box_at(14, 30.5, 22, 49, 33.5, 25, (0, 0, 0), team=True))
        m.add(prism_y([(49, 25.5), (49, 18.5), (52, 17), (54.5, 20), (54.5, 26), (51.5, 28)],
                      30.2, 33.8, P.main))
        m.add(cylinder(0.4, 15, 4, P.metal2, x=53.6, y=32, z=3))   # polished rod
        m.add(cylinder(2.4, 4.0, 8, P.dark, x=53.6, y=32, z=1.5))
        # cranks, counterweights, gearbox, motor
        m.add(box_at(14, 29, 3, 22, 35, 10, P.main))
        for y0, y1 in ((26.2, 28.6), (35.4, 37.8)):
            m.add(box_at(12, y0, 6, 22, y1, 14, P.metal2))
            m.add(beam((17, (y0 + y1) / 2, 12), (15, (y0 + y1) / 2, 22), 1.0, 1.0, P.gun))
        m.add(box_at(4, 28, 1.5, 11, 36, 7, P.main2))
        # storage tank with team band
        m.add(_banded_cylinder(18, 50, 0.0, 7, [(6, P.khaki, False), (2, (0, 0, 0), True),
                                               (4, P.khaki, False)], 12))
        m.add(dome(7, 2.5, 12, 2, P.khaki, x=18, y=50, z=12))
        m.add(cyl_between((25, 50, 3), (52, 36, 2.8), 0.8, 6, P.metal))
        m.add(_flag(56, 10, 0, 18, P, (6, 4)))
        m.add(box_at(40, 48, 0, 56, 58, 4, P.metal))
        m.add(box_at(41, 49, 4, 55, 57, 4.6, P.dark))
        return m, None, None, [], 28.0, dict(
            fire_points=[(53.6, 32.0, 4.0), (30.0, 32.0, 8.0), (18.0, 50.0, 13.0),
                         (46.0, 53.0, 5.0)])
    # raiders derrick tower
    m.add(box_at(8, 8, 0, 56, 56, 2, P.wood))
    base = [(12, 12), (52, 12), (52, 52), (12, 52)]
    top = [(28, 28), (36, 28), (36, 36), (28, 36)]
    H = 58
    for (bx, by), (tx, ty) in zip(base, top):
        m.add(beam((bx, by, 2), (tx, ty, H), 1.6, 1.6, P.rust2))
    for lvl in (0.25, 0.5, 0.75):
        z = 2 + (H - 2) * lvl
        pts = [(bx + (tx - bx) * lvl, by + (ty - by) * lvl) for (bx, by), (tx, ty) in zip(base, top)]
        for i in range(4):
            a, b = pts[i], pts[(i + 1) % 4]
            m.add(beam((a[0], a[1], z), (b[0], b[1], z), 1.0, 1.0, P.rust, fragile=lvl > 0.6))
    for i in (0, 1, 3):    # diagonal braces (north side left open for the view)
        (bx, by), (tx, ty) = base[i], top[i]
        (bx2, by2), (tx2, ty2) = base[(i + 1) % 4], top[(i + 1) % 4]
        l0, l1 = 0.25, 0.5
        p0 = (bx + (tx - bx) * l0, by + (ty - by) * l0, 2 + (H - 2) * l0)
        p1 = (bx2 + (tx2 - bx2) * l1, by2 + (ty2 - by2) * l1, 2 + (H - 2) * l1)
        m.add(beam(p0, p1, 0.8, 0.8, P.metal, fragile=True))
    m.add(box_at(26, 26, H, 38, 38, H + 2, (0, 0, 0), team=True))
    m.add(box_at(29, 29, H + 2, 35, 35, H + 5, P.metal))
    m.add(cylinder(1.4, 14, 6, P.metal2, x=32, y=32, z=2))
    m.add(box_at(18, 40, 2, 30, 52, 8, P.rust3))                 # draw works
    m.add(cylinder(2.5, 5, 8, P.black, x=40, y=46, z=2))
    m.add(_barrel(50, 58, 0, P), _barrel(54, 54, 0, P, P.blue), _barrel(46, 58, 0, P, P.olive))
    m.add(_flag(32, 32, H + 5, 9, P, (7, 4)))
    m.add(cyl_between((6, 46, 2), (18, 46, 2), 1.0, 6, P.metal))
    return m, None, None, [], H + 12.0, dict(
        fire_points=[(32.0, 32.0, 6.0), (32.0, 32.0, 24.0), (40.0, 46.0, 7.0),
                     (24.0, 46.0, 9.0), (50.0, 56.0, 5.0)])


def _barracks(f, P):
    m = Model()
    if f == "coalition":
        m.add(box_at(2, 2, 0, 62, 62, 1.5, P.concrete2))
        # quonset hut (half cylinder along y), door facing south
        cx, r = 30, 17
        prof = [(cx + r * math.cos(math.pi * i / 9), 1.5 + r * math.sin(math.pi * i / 9))
                for i in range(10)]
        m.add(prism_y(prof, 6, 44, P.main))
        top_x0 = cx + r * math.cos(math.pi * 5 / 9)
        top_x1 = cx + r * math.cos(math.pi * 4 / 9)
        top_z = 1.5 + r * math.sin(math.pi * 4 / 9)
        m.add(box_at(top_x0 + 0.3, 6, top_z, top_x1 - 0.3, 44, top_z + 0.5, (0, 0, 0), team=True))
        m.add(prism_y([(p[0] * 0.92 + cx * 0.08, min(p[1], 1.5 + r * 0.92)) for p in prof],
                      44, 45, P.main2))
        m.add(box_at(25, 45, 1.5, 35, 45.6, 11, P.dark))
        m.add(box_at(24, 45, 11, 36, 45.8, 13, (0, 0, 0), team=True))
        m.add(box_at(16, 45, 6, 21, 45.6, 9.5, P.glass, shine=0.8))
        m.add(box_at(39, 45, 6, 44, 45.6, 9.5, P.glass, shine=0.8))
        m.add(cylinder(1.2, 5, 6, P.metal, x=30, y=10, z=18.4))
        # sandbags + crates + flag
        m.add(_sandbags(4, 50, 22, 58, P))
        m.add(_sandbags(40, 58, 60, 50, P))
        m.add(_crate(54, 12, 1.5, 6, P), _crate(56, 20, 1.5, 5, P, P.main2))
        m.add(_flag(56, 36, 1.5, 22, P, (8, 5)))
        return m, None, None, [], 26.0
    # raiders camp: team tents + scrap walls + fire barrel
    m.add(box_at(3, 3, 0, 61, 61, 1.2, P.concrete3))
    m.add(prism_x([(6, 1.2), (30, 1.2), (18, 17)], 6, 36, (0, 0, 0), team=True))
    m.add(prism_x([(17, 17), (19, 17), (18, 17.6)], 5, 37, P.wood))
    m.add(box_at(16, 29.4, 1.2, 25, 30, 9, P.dark))
    m.add(prism_y([(38, 1.2), (60, 1.2), (49, 15)], 10, 40, P.khaki))
    m.add(prism_y([(44, 8), (54, 8), (49, 15)], 40, 40.6, (0, 0, 0), team=True))
    m.add(box_at(45, 40, 1.2, 53, 40.5, 7, P.dark))
    for i, (x0, y0, x1, y1) in enumerate(((4, 44, 20, 46), (22, 50, 36, 52), (4, 56, 14, 58))):
        m.add(box_at(x0, y0, 1.2, x1, y1, 9 - i * 1.5, (P.plate, P.rust, P.blue)[i]))
    m.add(cylinder(2.4, 5, 8, P.rust2, x=44, y=50, z=1.2))
    m.add(cylinder(2.0, 0.5, 8, P.light, x=44, y=50, z=6.2, emissive=True))
    m.add(cylinder(0.6, 20, 5, P.wood, x=58, y=56, z=1.2))
    m.add(_skull(58, 56, 21.2, 3.5, P))
    m.add(_barrel(54, 48, 1.2, P, P.olive), _crate(10, 51, 1.2, 4, P))
    m.add(_flag(36, 6, 1.2, 22, P, (8, 5)))
    return m, None, [(44, 50, 7.0, "flame")], 26.0


def _light_tower(f, P):
    m = Model()
    H = 44
    if f == "coalition":
        for x, y in ((5, 5), (27, 5), (27, 27), (5, 27)):
            m.add(box(4, 4, 2, P.concrete2, x=x, y=y))
            m.add(beam((x, y, 2), (16 + (x - 16) * 0.45, 16 + (y - 16) * 0.45, H), 1.5, 1.5,
                       P.metal))
        for lvl in (0.3, 0.65):
            z = 2 + (H - 2) * lvl
            k = 1 - 0.55 * lvl
            a = 16 - 11 * k
            b = 16 + 11 * k
            for (x0, y0), (x1, y1) in (((a, a), (b, a)), ((b, a), (b, b)), ((b, b), (a, b)),
                                       ((a, b), (a, a))):
                m.add(beam((x0, y0, z), (x1, y1, z), 0.9, 0.9, P.metal2))
        m.add(box_at(7, 7, H, 25, 25, H + 2, P.main))
        m.add(box_at(7, 25, H - 1, 25, 25.6, H + 3, (0, 0, 0), team=True))
        for x, y in ((7.5, 7.5), (24.5, 7.5), (24.5, 24.5), (7.5, 24.5)):
            m.add(cylinder(0.35, 3.5, 4, P.gun, x=x, y=y, z=H + 2))
        m.add(cyl_between((12, 26, 2), (12, 26, H), 0.6, 4, P.gun))   # ladder hint
    else:
        for x, y in ((6, 6), (26, 6), (26, 26), (6, 26)):
            m.add(box(3.4, 3.4, 1.0, P.concrete3, x=x, y=y))
            m.add(beam((x, y, 1.0), (16 + (x - 16) * 0.6, 16 + (y - 16) * 0.6, H), 1.8, 1.8,
                       P.wood))
        for lvl, col in ((0.25, P.rust), (0.55, P.wood), (0.8, P.rust2)):
            z = H * lvl
            k = 1 - 0.4 * lvl
            a = 16 - 10 * k
            b = 16 + 10 * k
            for (x0, y0), (x1, y1) in (((a, a), (b, a)), ((b, a), (b, b)), ((b, b), (a, b)),
                                       ((a, b), (a, a))):
                m.add(beam((x0, y0, z), (x1, y1, z), 1.0, 1.0, col))
        m.add(beam((7, 25, 3), (24, 25, 30), 0.8, 0.8, P.metal, fragile=True))
        m.add(box_at(6, 6, H, 26, 26, H + 2, P.plate))
        m.add(box_at(6, 26, H - 2, 26, 26.6, H + 2.5, (0, 0, 0), team=True))
        m.add(_flag(7, 7, H + 2, 12, P, (6, 4)))
        m.add(_barrel(24, 4, 0, P))
    t = Model()
    z0 = H + 2
    t.add(cylinder(3.6, 1.2, 10, P.dark, z=z0))
    t.add(box_at(-3, -2.4, z0 + 1.2, 3, 2.4, z0 + 4.2, P.main if f == "coalition" else P.rust3))
    t.add(cyl_between((3, 0.8, z0 + 2.8), (11, 0.8, z0 + 2.8), 0.5, 6, P.gun))
    # search light drum + glowing lens
    t.add(cyl_between((-2.6, -3.6, z0 + 5.2), (2.6, -3.6, z0 + 5.2), 2.4, 10, P.metal2))
    t.add(cyl_between((2.6, -3.6, z0 + 5.2), (3.0, -3.6, z0 + 5.2), 2.0, 10, P.light,
                      emissive=True))
    t.add(box_at(-1, -4.4, z0 + 1.2, 1, -2.8, z0 + 3.0, P.gun))
    t.add(box_at(-2.8, -1.6, z0 + 4.2, -0.6, 1.6, z0 + 4.7, (0, 0, 0), team=True))
    return m, t, (16.0, 16.0), [], H + 10.0


def _vehicle_factory(f, P):
    m = Model()
    if f == "coalition":
        m.add(box_at(2, 2, 0, 94, 94, 2, P.concrete2))
        prof = [(6, 2), (70, 2), (70, 20), (64, 29), (54, 34), (38, 35.5), (22, 34), (12, 29),
                (6, 20)]
        m.add(prism_y(prof, 8, 70, P.main))
        m.add(prism_y([(36, 35.4), (40, 35.4), (40, 35.9), (36, 35.9)], 8, 70, (0, 0, 0),
                      team=True))
        m.add(prism_y([(p[0] * 0.97 + 38 * 0.03, p[1] * 0.97) for p in prof], 70, 71,
                      P.main2))
        # big door with hazard frame
        m.add(box_at(16, 71, 2, 60, 71.6, 24, P.dark))
        m.add(box_at(16.5, 71.6, 2, 59.5, 71.9, 23.5, P.metal))
        for i in range(11):
            m.add(box_at(16 + i * 4, 71.6, 24, 20 + i * 4, 72.4, 26,
                         P.hazard if i % 2 == 0 else P.black))
        m.add(box_at(26, 71, 27, 50, 72.2, 31, (0, 0, 0), team=True))
        # apron with yellow lines
        m.add(box_at(14, 71, 2, 62, 93, 2.5, P.concrete))
        for x in (17, 57):
            m.add(box_at(x, 74, 2.5, x + 2, 92, 2.8, P.hazard))
        # annex
        m.add(box_at(72, 40, 2, 92, 70, 16, P.concrete))
        m.add(box_at(71, 39, 16, 93, 71, 17.4, P.concrete2, tag="roof"))
        m.add(box_at(76, 70, 7, 88, 70.6, 11, P.glass, shine=0.8))
        m.add(box_at(74, 46, 17.4, 90, 54, 18.0, (0, 0, 0), team=True))
        m.add(box_at(76, 58, 17.4, 82, 64, 20, P.metal2))
        # tower crane (fragile jib)
        m.add(box_at(80, 10, 2, 90, 20, 4, P.concrete))
        for x, y in ((82, 12), (88, 12), (88, 18), (82, 18)):
            m.add(beam((x, y, 4), (x, y, 46), 1.0, 1.0, P.hazard))
        for z in (12, 22, 32, 42):
            m.add(beam((82, 18, z), (88, 18, z), 0.7, 0.7, P.hazard))
            m.add(beam((88, 12, z), (88, 18, z), 0.7, 0.7, P.hazard))
        m.add(box_at(80, 10, 46, 90, 20, 49, P.hazard))
        m.add(beam((40, 15, 50), (94, 15, 50), 2.0, 2.0, P.hazard, fragile=True))
        m.add(box_at(88, 11, 50, 95, 19, 54, P.concrete2, fragile=True))
        m.add(cyl_between((52, 15, 49), (52, 15, 30), 0.3, 4, P.black, fragile=True))
        m.add(box_at(49, 12, 26, 55, 18, 30, P.wood, fragile=True))
        return m, None, None, [], 54.0
    # raiders chop shop
    m.add(box_at(3, 3, 0, 93, 93, 1.5, P.concrete3))
    m.add(box_at(6, 14, 1.5, 58, 70, 22, P.rust2))
    m.add(prism_x([(12, 22), (72, 22), (42, 34)], 4, 60, P.rust))
    m.add(prism_x([(40, 33.9), (44, 33.9), (42, 34.6)], 4, 60, (0, 0, 0), team=True))
    for i, x0 in enumerate((8, 22, 36)):
        m.add(box_at(x0, 70, 3 + i * 4, x0 + 12, 70.6, 13 + i * 3, (P.plate, P.blue, P.olive)[i]))
    m.add(box_at(16, 70, 1.5, 44, 70.4, 19, P.dark))
    m.add(box_at(14, 70, 19, 46, 71.2, 22, (0, 0, 0), team=True))
    m.add(box_at(58, 30, 1.5, 88, 62, 15, P.blue))
    m.add(prism_y([(58, 15), (88, 15), (88, 18), (58, 21)], 29, 63, P.metal))
    m.add(box_at(64, 62, 1.5, 80, 62.4, 12, P.dark))
    # A-frame scrap crane with hanging wreck
    m.add(beam((62, 8, 1.5), (74, 14, 34), 1.6, 1.6, P.rust3))
    m.add(beam((86, 8, 1.5), (74, 14, 34), 1.6, 1.6, P.rust3))
    m.add(beam((74, 22, 1.5), (74, 14, 34), 1.6, 1.6, P.rust3))
    m.add(beam((74, 14, 34), (54, 14, 38), 1.4, 1.4, P.rust, fragile=True))
    m.add(cyl_between((56, 14, 37), (56, 14, 24), 0.3, 4, P.black, fragile=True))
    m.add(box_at(50, 9, 17, 62, 19, 24, P.olive, fragile=True))
    # tire stacks + wrecks + skull sign
    for x, y in ((8, 80), (14, 84), (84, 80)):
        for k in range(3):
            m.add(cylinder(3, 1.6, 8, P.tire, x=x, y=y, z=1.5 + k * 1.6))
    m.add(box_at(66, 74, 1.5, 86, 86, 6, P.rust).rot_z(0.3, 76, 80))
    m.add(box_at(70, 76, 6, 80, 84, 9, P.rust2).rot_z(0.3, 76, 80))
    m.add(_skull(30, 71.2, 22.5, 6, P))
    m.add(_barrel(48, 82, 1.5, P), _barrel(52, 86, 1.5, P, P.blue))
    m.add(_flag(90, 66, 1.5, 22, P, (6, 4)))
    return m, None, None, [], 48.0


def _heliport(f, P):
    m = Model()
    cx, cy, R = 28, 34, 25
    octo = [(cx + R * math.cos(math.pi / 8 + i * math.pi / 4),
             cy + R * math.sin(math.pi / 8 + i * math.pi / 4)) for i in range(8)]
    if f == "coalition":
        m.add(prism_z(octo, 0, 3, P.concrete))
        circle = [(cx + 18 * math.cos(i * math.pi / 8), cy + 18 * math.sin(i * math.pi / 8))
                  for i in range(16)]
        for i in range(16):
            a, b = circle[i], circle[(i + 1) % 16]
            m.add(beam((a[0], a[1], 3.15), (b[0], b[1], 3.15), 1.6, 0.3, P.hazard))
        m.add(box_at(cx - 8, cy - 9, 3, cx - 5, cy + 9, 3.4, P.white))
        m.add(box_at(cx + 5, cy - 9, 3, cx + 8, cy + 9, 3.4, P.white))
        m.add(box_at(cx - 5, cy - 1.5, 3, cx + 5, cy + 1.5, 3.4, P.white))
        for x, y in octo:
            m.add(box(1.6, 1.6, 1.0, P.light, x=x + (cx - x) * 0.06, y=y + (cy - y) * 0.06, z=3,
                      emissive=True, fragile=True))
        # control hut
        m.add(box_at(48, 2, 0, 62, 18, 11, P.concrete))
        m.add(box_at(47, 1, 11, 63, 19, 12.4, P.concrete2, tag="roof"))
        m.add(box_at(49, 18, 6, 61, 18.6, 9.5, P.glass, shine=0.8))
        m.add(box_at(48, 18, 1, 52, 18.6, 5.5, P.metal))
        m.add(box_at(47, 18, 10, 63, 19, 11, (0, 0, 0), team=True))
        m.add(cylinder(0.4, 10, 4, P.metal2, x=59, y=5, z=12.4, fragile=True))
        # windsock (team colour)
        m.add(cylinder(0.4, 16, 4, P.metal2, x=58, y=58, z=0, fragile=True))
        m.add(cyl_between((58.4, 58, 15), (64, 59, 14), 1.3, 6, (0, 0, 0), r1=0.6, team=True,
                          fragile=True))
        m.add(_banded_cylinder(56, 34, 0, 4, [(4, P.khaki, False), (1.5, (0, 0, 0), True),
                                             (2, P.khaki, False)], 10))
        return m, None, None, [], 26.0
    # raiders rotor pad made of steel plates
    m.add(prism_z(octo, 0, 1.6, P.concrete3))
    plates = [(6, 12, 28, 34, P.metal), (28, 12, 50, 33, P.plate), (6, 34, 27, 56, P.rust3),
              (27, 33, 50, 56, P.metal2)]
    for x0, y0, x1, y1, col in plates:
        m.add(box_at(x0, y0, 1.6, x1, y1, 2.4, col))
    m.add(box_at(cx - 8, cy - 9, 2.4, cx - 5, cy + 9, 2.8, (0, 0, 0), team=True))
    m.add(box_at(cx + 5, cy - 9, 2.4, cx + 8, cy + 9, 2.8, (0, 0, 0), team=True))
    m.add(box_at(cx - 5, cy - 1.5, 2.4, cx + 5, cy + 1.5, 2.8, (0, 0, 0), team=True))
    for x, y in octo[::2]:
        m.add(_barrel(x + (cx - x) * 0.05, y + (cy - y) * 0.05, 0, P, P.hazard, 1.3, 3.0))
    m.add(box_at(50, 2, 0, 62, 16, 10, P.blue))
    m.add(prism_y([(49, 10), (63, 10), (63, 12), (49, 14)], 1, 17, P.rust))
    m.add(box_at(52, 16, 0, 56, 16.5, 6, P.dark))
    m.add(cylinder(0.4, 15, 4, P.wood, x=60, y=58, z=0, fragile=True))
    m.add(cyl_between((60.4, 58, 14), (65, 59, 13), 1.2, 6, (0, 0, 0), r1=0.5, team=True,
                      fragile=True))
    m.add(_crate(58, 40, 0, 5, P), _barrel(57, 48, 0, P))
    return m, None, None, [], 24.0


# -- content update: towers, com station, repair station ----------------------

#: runway edge lights and threshold lights of the airfield (footprint px, z): the view
#: lights them in turn, west to east, while the airfield has power
AIRFIELD_LIGHTS = tuple((x, y) for x in (10.0, 30.0, 50.0, 70.0, 90.0, 110.0, 130.0, 150.0)
                        for y in (16.6, 47.4))


def _arch(x0, x1, z0, h, n=8):
    """(x, z) profile of a round barrel roof."""
    cx, r = (x0 + x1) / 2.0, (x1 - x0) / 2.0
    return [(cx - math.cos(math.pi * k / n) * r, z0 + math.sin(math.pi * k / n) * h)
            for k in range(n + 1)]


def _airfield(f, P):
    """Airfield (sections 74, 75): a 5 x 4 tile field on cracked concrete - an asphalt runway
    with threshold bars, dashes, tyre marks and edge lights, yellow taxi lines curving to five
    numbered-off parking spots, three round-roofed hangars, a control tower with a glazed cab
    and a turning radar, a wind sock, a fuel dump and scrap.  Take-off rolls west -> east."""
    m = Model()
    coal = f == "coalition"
    rng = random.Random(7411 if coal else 7412)
    slab = mix(P.concrete2, _NV_SAND, 0.18)
    asph = (62, 63, 64) if coal else (66, 61, 57)
    apron = mix(P.concrete, _NV_SAND, 0.12) if coal else mix(P.concrete, _NV_SAND, 0.05)

    def flat(x0, y0, x1, y1, z, col, th=0.06, **kw):
        m.add(box_at(x0, y0, z, x1, y1, z + th, col, outline=False, **kw))
    m.add(box_at(0, 0, 0, 160, 128, 1.4, slab))
    for x in range(20, 160, 20):                                    # slab joints
        flat(x, 0.5, x + 0.5, 17, 1.4, mix(slab, (30, 30, 30), 0.3))
    for _ in range(7):                                              # sand blown onto the edges
        _sand_drift(m, rng, rng.choice((9.0, 151.0, rng.uniform(20, 110))),
                    rng.choice((5.0, 11.0, 52.0)), rng.uniform(4, 8), rng.uniform(1.5, 3), 1.4)
    # runway: asphalt, repaired patches, edge lines, thresholds, centre dashes, tyre marks
    m.add(box_at(4, 18, 1.4, 156, 46, 1.8, asph))
    z = 1.8
    for _ in range(9 if not coal else 5):
        x, y = rng.uniform(26, 126), rng.uniform(20, 38)
        flat(x, y, x + rng.uniform(5, 13), y + rng.uniform(3, 7), z,
             mix(asph, (24, 24, 24) if rng.random() < 0.6 else P.concrete, 0.25))
    for y in (19.2, 44.0):
        flat(5, y, 155, y + 0.9, z + 0.06, P.white)
    for x0 in (7.0, 143.0):
        for k in range(6):
            y = 21.4 + k * 3.8
            flat(x0, y, x0 + 9.0, y + 1.9, z + 0.06, P.white)
    for x in range(34, 128, 14):
        flat(x, 31.4, x + 8, 32.7, z + 0.06, P.white)
    for x0, sgn in ((20.0, 1), (140.0, -1)):                         # rubber where they touch down
        for _ in range(8):
            y = rng.choice((28.0, 36.0)) + rng.uniform(-1.6, 1.6)
            a = x0 + sgn * rng.uniform(0, 8)
            b = a + sgn * rng.uniform(10, 26)
            flat(min(a, b), y, max(a, b), y + 0.7, z + 0.12, mix(asph, (18, 18, 18), 0.7))
    for x, y in AIRFIELD_LIGHTS:
        m.add(cylinder(0.8, 0.9, 6, P.dark, x=x, y=y, z=1.4, outline=False))
        flat(x - 0.4, y - 0.4, x + 0.4, y + 0.4, 2.3, P.light, 0.3, emissive=True)
    # apron with joints, oil stains; taxiways; yellow lead-in lines to the spots
    m.add(box_at(4, 56, 1.4, 156, 111, 1.8, apron))
    for x in (12.0, 148.0):
        m.add(box_at(x - 8, 46, 1.4, x + 8, 56, 1.75, apron))
    joint = mix(apron, (40, 40, 40), 0.22)
    for x in range(16, 156, 14):
        flat(x, 56.5, x + 0.4, 110.5, z, joint)
    for y in (70, 84, 98):
        flat(4.5, y, 155.5, y + 0.4, z, joint)
    for _ in range(9):
        x, y = rng.uniform(12, 145), rng.uniform(62, 104)
        m.add(cylinder(rng.uniform(1.4, 3.4), 0.05, 8, mix(apron, (30, 26, 22), 0.35), x=x, y=y,
                       z=z + 0.02, outline=False))
    line = P.hazard
    flat(12, 63.0, 148, 64.0, z + 0.1, line)
    for x in (12.0, 148.0):
        flat(x - 0.5, 40.0, x + 0.5, 64.0, z + 0.1, line)
        flat(x - 7, 49.0, x + 7, 49.8, z + 0.1, line)               # holding position
        for k in range(5):
            flat(x - 7 + k * 3.0, 50.8, x - 5.4 + k * 3.0, 51.6, z + 0.1, line)
    for i, cx in enumerate((20.8, 50.4, 80.0, 109.6, 139.2)):        # five parking spots
        flat(cx - 0.5, 64, cx + 0.5, 101, z + 0.1, line)
        flat(cx - 4.5, 100, cx + 4.5, 101, z + 0.1, line)
        for sx in (-1, 1):                                          # corner brackets
            for yy, sy in ((74.0, 1), (106.0, -1)):
                x = cx + sx * 12.6
                flat(min(x, x - sx * 5), yy - 0.45, max(x, x - sx * 5), yy + 0.45, z + 0.1,
                     P.white)
                flat(x - 0.45, min(yy, yy + sy * 5), x + 0.45, max(yy, yy + sy * 5), z + 0.1,
                     P.white)
        for k in range(i + 1):                                      # spot number as tally marks
            flat(cx + 4.0 + k * 1.6, 76, cx + 4.8 + k * 1.6, 79.4, z + 0.1, (0, 0, 0),
                 team=True)
    # control tower: tapered shaft, balcony, eight-sided glazed cab, aerials (radar: spinner)
    tx, ty = 131.0, 9.0
    wall = P.concrete if coal else P.rust3
    m.add(box_at(118, 4, 1.4, 146, 15, 8.0, wall))
    m.add(box_at(117.4, 3.4, 8.0, 146.6, 15.6, 9.0, P.roof if coal else P.rust2))
    for x in (120.5, 140.5):
        m.add(box_at(x, 15, 3.6, x + 3.4, 15.3, 6.4, P.glass, shine=0.7, outline=False))
    m.add(tapered_box(11, 10, 8.6, 8.0, 16.0, mix(wall, P.white, 0.25), x=tx, y=ty, z=9.0))
    m.add(box_at(tx - 4.6, ty + 4.2, 13.0, tx + 4.6, ty + 4.9, 15.4, (0, 0, 0), team=True))
    m.add(frustum(6.0, 8.2, 2.0, 8, P.dark, x=tx, y=ty, z=25.0))
    m.add(frustum(6.4, 7.6, 5.0, 8, P.glass, x=tx, y=ty, z=27.0, shine=1.0))
    for k in range(8):
        a = (k + 0.5) * math.tau / 8
        c, s = math.cos(a), math.sin(a)
        m.add(beam((tx + c * 6.5, ty + s * 6.5, 27.0), (tx + c * 7.7, ty + s * 7.7, 32.0), 0.7,
                   0.7, P.dark, outline=False))
    m.add(cylinder(8.6, 1.2, 8, P.main if coal else P.rust, x=tx, y=ty, z=32.0, tag="roof"))
    m.add(cylinder(5.6, 0.5, 8, mix(P.main if coal else P.rust, P.white, 0.25), x=tx, y=ty,
                   z=33.2, outline=False))
    m.add(cyl_between((tx + 5, ty, 33), (tx + 5, ty, 43), 0.3, 4, P.metal2, fragile=True))
    zs = 33.7
    spin = Model()
    spin.add(cylinder(0.9, 1.8, 6, P.gun, z=zs))
    for zz in (zs + 1.8, zs + 3.2, zs + 4.6):
        spin.add(box_at(-0.5, -5.4, zz, 0.5, 5.4, zz + 0.7, P.metal2))
    spin.add(box_at(-1.4, -1.0, zs + 1.8, -0.5, 1.0, zs + 5.0, (0, 0, 0), team=True))
    # wind sock, sandbagged light mast and a scrapped tail fin on the north strip
    m.add(cyl_between((96, 9, 1.4), (96, 9, 15.0), 0.4, 4, P.metal2, fragile=True))
    for k in range(4):
        m.add(cyl_between((96.4 + k * 2.4, 9 + k * 0.3, 14.2 - k * 0.5),
                          (98.8 + k * 2.4, 9.3 + k * 0.3, 13.7 - k * 0.5), 1.5 - k * 0.22, 6,
                          P.red if k % 2 == 0 else P.white, fragile=True))
    for x in (10.0, 70.0):
        m.add(cyl_between((x, 7, 1.4), (x, 7, 14.0), 0.5, 4, P.metal))
        m.add(box_at(x - 2.6, 6.6, 13.4, x + 2.6, 8.0, 15.0, P.dark))
        m.add(box_at(x - 2.2, 8.0, 13.7, x + 2.2, 8.3, 14.7, P.light, emissive=True,
                     outline=False))
    if coal:
        _container(m, rng, 28, 5, 44, 11.4, 1.4, (92, 110, 70), coal)
        m.add(_crate(50, 8, 1.4, 4.0, P))
    else:
        m.add(cyl_between((26, 9, 4.0), (46, 9, 4.6), 3.2, 8, P.metal, r1=1.6))   # hulk
        m.add(hull([(41, 8.6, 6.0), (41, 9.4, 6.0), (47, 8.6, 6.0), (47, 9.4, 6.0),
                    (46, 8.6, 13.0), (46, 9.4, 13.0), (49, 8.6, 13.0), (49, 9.4, 13.0)],
                   _rusty(rng, P.rust)))
        m.add(box_at(31, 9.8, 1.4, 36, 15.4, 2.2, P.metal2))
        m.add(_barrel(54, 8, 1.4, P), _barrel(57, 10, 1.4, P, P.blue))
    # three round-roofed hangars along the south edge
    for i, x0 in enumerate((6.0, 42.0, 78.0)):
        x1 = x0 + 33.0
        roof = (P.roof if coal else (P.rust, P.metal, P.rust3)[i])
        m.add(prism_y(_arch(x0, x1, 1.4, 11.5), 113.0, 126.5, roof, tag="roof"))
        rib = mix(roof, (24, 24, 24), 0.3)
        for y in (112.6, 117.0, 121.4, 125.8):
            m.add(prism_y(_arch(x0 - 0.4, x1 + 0.4, 1.4, 12.0), y, y + 0.8, rib, outline=False))
        cx = (x0 + x1) / 2.0
        m.add(prism_y(_arch(x0 + 1.5, x1 - 1.5, 1.4, 10.4), 126.5, 126.8,
                      mix(roof, P.dark, 0.5), outline=False))
        m.add(box_at(cx - 8, 126.8, 1.4, cx + 8, 127.2, 8.2, P.metal2, outline=False))
        for k in range(5):
            m.add(box_at(cx - 8 + k * 3.7, 127.2, 1.4, cx - 7.5 + k * 3.7, 127.4, 8.2, P.dark,
                         outline=False))
        m.add(box_at(cx - 8, 126.8, 8.2, cx + 8, 127.5, 9.8, (0, 0, 0), team=True))
        m.add(box_at(cx - 3.0, 117.9, 12.9, cx + 3.0, 121.0, 13.4, P.glass, shine=0.8,
                     outline=False))                                   # skylight
        if not coal:
            for _ in range(2):
                y = rng.uniform(114, 122)
                m.add(box_at(cx + rng.uniform(-6, 2), y, 12.4, cx + rng.uniform(3, 6), y + 2.6,
                             13.1, _rusty(rng, P.rust3), outline=False))
    # fuel dump in the corner: two tanks in a bund, pipes, a bowser truck
    m.add(box_at(115, 114, 1.4, 157, 127, 2.0, mix(slab, (30, 28, 26), 0.35)))
    for (x0, y0, x1, y1) in ((115, 114, 157, 115), (115, 126, 157, 127), (115, 114, 116, 127),
                             (156, 114, 157, 127)):
        m.add(box_at(x0, y0, 2.0, x1, y1, 3.4, P.concrete, outline=False))
    tank = P.white if coal else P.metal2
    for x in (140.0, 150.4):
        m.add(cylinder(4.6, 7.4, 12, tank, x=x, y=120.5, z=2.0))
        m.add(cylinder(4.7, 1.2, 12, P.red if coal else P.rust, x=x, y=120.5, z=5.6,
                       outline=False))
        m.add(dome(4.6, 1.4, 12, 2, mix(tank, P.concrete3, 0.25), x=x, y=120.5, z=9.4))
    m.add(cyl_between((134, 124.6, 3.0), (150, 124.6, 3.0), 0.5, 5, P.hazard, outline=False))
    m.add(box_at(118, 118, 3.0, 128, 123, 4.0, P.dark))                 # bowser
    for x in (120.5, 126.0, 130.5):
        m.add(cyl_between((x, 122.8, 3.0), (x, 123.6, 3.0), 1.2, 6, P.tire))
    m.add(cyl_between((118, 120.5, 6.0), (127, 120.5, 6.0), 2.2, 8,
                      P.main2 if coal else _rusty(rng, P.hazard)))
    m.add(box_at(128, 118, 3.0, 132.4, 123, 7.4, P.main if coal else P.rust))
    m.add(box_at(132.4, 118.6, 5.0, 132.6, 122.4, 7.0, P.glass, outline=False))
    return m, None, None, [], 46.0, dict(spinner=spin, spinner_mount=(tx, ty))


def _cannon_tower(f, P):
    m = Model()
    if f == "coalition":
        # squat concrete casemate with a long-barrel turret
        m.add(tapered_box(31, 31, 28, 28, 2.5, P.concrete2, x=16, y=16))
        m.add(tapered_box(27, 27, 22, 22, 15, P.concrete, x=16, y=16, z=2.5))
        m.add(box_at(4.6, 4.6, 17.5, 27.4, 27.4, 18.8, P.concrete2, tag="roof"))
        m.add(box_at(7.0, 26.6, 11.6, 25.0, 27.6, 13.6, (0, 0, 0), team=True))
        m.add(box_at(9.0, 27.2, 5.0, 23.0, 28.0, 6.6, P.black))           # gun slit
        m.add(box_at(13.0, 27.8, 2.5, 19.0, 28.6, 4.6, P.metal))          # hatch
        for x in (5.0, 27.0):
            m.add(box_at(x - 1.0, 28.2, 0.0, x + 1.0, 30.6, 2.0, P.hazard))
        m.add(_sandbags(2.5, 30.5, 9.0, 30.5, P, 1, 3.2))
        m.add(_sandbags(23.0, 30.5, 29.5, 30.5, P, 1, 3.2))
        m.add(cylinder(8.6, 1.4, 12, P.concrete2, x=16, y=16, z=18.8))
        m.add(cylinder(0.3, 9, 4, P.metal2, x=6.5, y=7.0, z=18.8, fragile=True))
        z0 = 20.2
        t = Model()
        t.add(cylinder(6.8, 1.0, 12, P.dark, z=z0))
        t.add(hull([(6.4, -3.6, z0 + 1), (6.4, 3.6, z0 + 1), (1.0, -6.4, z0 + 1),
                    (1.0, 6.4, z0 + 1), (-7.4, -5.6, z0 + 1), (-7.4, 5.6, z0 + 1),
                    (5.2, -2.8, z0 + 5.6), (5.2, 2.8, z0 + 5.6), (0.0, -5.2, z0 + 6.4),
                    (0.0, 5.2, z0 + 6.4), (-6.8, -4.6, z0 + 6.0), (-6.8, 4.6, z0 + 6.0)],
                   P.main))
        t.add(box_at(-6.4, -3.8, z0 + 6.1, -3.0, 3.8, z0 + 6.7, (0, 0, 0), team=True))
        t.add(cylinder(1.6, 1.2, 8, P.main2, x=-1.6, y=-2.6, z=z0 + 6.2))
        t.add(box_at(5.6, -2.2, z0 + 1.6, 8.0, 2.2, z0 + 4.8, P.dark))     # mantlet
        t.add(cyl_between((8.0, 0, z0 + 3.2), (22.0, 0, z0 + 3.2), 1.0, 8, P.gun))
        t.add(cyl_between((12.0, 0, z0 + 3.2), (14.0, 0, z0 + 3.2), 1.35, 8, P.gun))
        t.add(box_at(22.0, -1.5, z0 + 2.0, 24.0, 1.5, z0 + 4.4, P.gun))   # muzzle brake
        return m, t, (16.0, 16.0), [], z0 + 7.0
    # raiders "thumper": tower of welded oil drums with a crude thick gun
    m.add(box_at(1.5, 1.5, 0, 30.5, 30.5, 1.4, P.concrete3))
    for (x, y), col in zip(((9.5, 9.5), (22.5, 9.5), (9.5, 22.5), (22.5, 22.5)),
                           (P.rust, P.blue, P.rust3, P.olive)):
        m.add(cylinder(6.2, 9.0, 10, col, x=x, y=y, z=1.4))
        m.add(cylinder(6.3, 1.0, 10, mix(col, (20, 20, 20), 0.4), x=x, y=y, z=5.4))
    for y in (9.5, 22.5):
        m.add(box_at(4.0, y - 1.2, 10.4, 28.0, y + 1.2, 11.4, P.gun))     # welded girders
    m.add(box_at(8.0, 8.0, 10.4, 24.0, 24.0, 11.6, P.plate))
    m.add(cylinder(8.0, 6.6, 12, P.rust2, x=16, y=16, z=11.6))
    m.add(cylinder(8.1, 1.8, 12, (0, 0, 0), x=16, y=16, z=13.8, team=True))
    m.add(cylinder(7.0, 1.0, 12, P.metal, x=16, y=16, z=18.2, tag="roof"))
    m.add(prism_x([(29.4, 1.4), (30.6, 1.4), (27.6, 10.0), (26.4, 10.0)], 12.0, 20.0,
                  P.plate))                                             # leaning plate
    for x, y in ((7.0, 26.0), (25.0, 26.0), (16.0, 24.2)):
        m.add(_spike((x, y, 10.8 if x != 16.0 else 18.0), (x, y + 4.0, 13.0 if x != 16.0
                                                           else 20.6), 0.6, P.metal2))
    m.add(_skull(16.0, 30.8, 3.0, 4.0, P))
    z0 = 19.2
    t = Model()
    t.add(cylinder(5.6, 1.2, 10, P.gun, z=z0))
    t.add(box_at(-6.4, -4.8, z0 + 1.2, 4.0, 4.8, z0 + 6.6, P.rust3))
    t.add(beam((4.0, -5.0, z0 + 1.2), (5.6, -5.0, z0 + 7.6), 0.6, 10.4, P.plate))
    t.add(box_at(-6.0, -2.2, z0 + 6.6, -2.0, 2.2, z0 + 7.3, (0, 0, 0), team=True))
    t.add(box_at(-9.6, -3.2, z0 + 1.6, -6.4, 3.2, z0 + 5.4, P.metal))     # counterweight
    t.add(cyl_between((5.0, 0, z0 + 3.8), (17.0, 0, z0 + 4.0), 1.9, 8, P.gun))
    t.add(cyl_between((15.4, 0, z0 + 4.0), (17.6, 0, z0 + 4.0), 2.4, 8, P.black))
    t.add(cyl_between((8.0, 0, z0 + 3.9), (9.4, 0, z0 + 3.9), 2.2, 8, P.rust2))
    t.add(_spike((-4.0, 4.8, z0 + 6.0), (-5.0, 6.4, z0 + 9.0), 0.5, P.metal2))
    return m, t, (16.0, 16.0), [], z0 + 8.0


def _flak_turret(f, P, z0: float) -> Model:
    """Rotating multi-barrel flak gun (pivot 0, 0), barrels elevated ~35 deg."""
    coal = f == "coalition"
    t = Model()
    el = 0.62
    ce, se = math.cos(el), math.sin(el)
    if coal:
        t.add(cylinder(6.2, 1.4, 12, P.dark, z=z0))
        t.add(box_at(-4.6, -3.4, z0 + 1.4, 3.0, 3.4, z0 + 5.6, P.main))
        t.add(box_at(-4.4, -2.0, z0 + 5.6, -1.4, 2.0, z0 + 6.2, (0, 0, 0), team=True))
        for s in (-1, 1):
            t.add(box_at(-3.6, s * 3.4 if s > 0 else -6.2, z0 + 1.8, 2.0,
                         6.2 if s > 0 else -3.4, z0 + 6.4, P.main2))   # ammo magazines
            y = s * 2.0
            p0 = (1.6, y, z0 + 4.4)
            p1 = (1.6 + 14.0 * ce, y, z0 + 4.4 + 14.0 * se)
            t.add(cyl_between(p0, p1, 0.6, 6, P.gun))
            t.add(cyl_between(p1, (p1[0] + 1.6 * ce, y, p1[2] + 1.6 * se), 0.95, 6, P.gun))
            t.add(cyl_between((p0[0] + 1.0, y, p0[2] + 0.7),
                              (p0[0] + 4.6 * ce + 1.0, y, p0[2] + 4.6 * se + 0.7), 1.0, 6,
                              P.dark))
        t.add(cylinder(0.3, 3.0, 4, P.gun, x=-3.2, y=-1.6, z=z0 + 5.6))
        t.add(frustum(0.6, 2.2, 0.8, 8, P.metal2, x=-3.2, y=-1.6, z=z0 + 8.6))
        return t
    t.add(cylinder(5.8, 1.4, 10, P.gun, z=z0))
    t.add(box_at(-4.4, -4.0, z0 + 1.4, 2.6, 4.0, z0 + 5.4, P.rust3))
    t.add(beam((2.6, -4.6, z0 + 1.4), (4.0, -4.6, z0 + 7.4), 0.6, 9.2, P.plate))
    t.add(box_at(-4.2, -2.2, z0 + 5.4, -1.2, 2.2, z0 + 6.0, (0, 0, 0), team=True))
    for s in (-1, 1):
        t.add(cylinder(1.8, 3.2, 8, (P.rust, P.blue)[s > 0], x=-2.4, y=s * 5.6, z=z0 + 1.6))
    cols = (P.metal, P.rust2, P.metal2, P.rust, P.metal, P.rust3)
    k = 0
    for zz in (3.6, 5.6):
        for y in (-2.2, 0.0, 2.2):
            ln = 12.0 + (k % 3) * 1.4
            p0 = (1.0, y, z0 + zz)
            p1 = (1.0 + ln * ce, y, z0 + zz + ln * se)
            t.add(cyl_between(p0, p1, 0.75, 6, cols[k]))
            k += 1
    for d in (3.0, 9.0):
        t.add(box_at(1.0 + d * ce - 0.5, -3.2, z0 + 3.0 + d * se, 1.0 + d * ce + 0.5, 3.2,
                     z0 + 6.6 + d * se, P.gun))                     # pipe clamps
    t.add(_spike((-4.0, -4.0, z0 + 5.2), (-5.4, -4.8, z0 + 8.0), 0.5, P.metal2))
    return t


def _flak_tower(f, P):
    m = Model()
    if f == "coalition":
        # round concrete tower with a parapet ring
        m.add(cylinder(14.6, 2.4, 14, P.concrete2, x=16, y=16))
        m.add(frustum(12.6, 10.6, 22.0, 14, P.concrete, x=16, y=16, z=2.4))
        m.add(frustum(11.1, 10.9, 2.6, 14, (0, 0, 0), x=16, y=16, z=17.0, team=True))
        m.add(cylinder(12.4, 2.8, 14, P.concrete2, x=16, y=16, z=24.4))
        m.add(cylinder(10.0, 0.2, 14, P.concrete3, x=16, y=16, z=27.2))
        m.add(box_at(13.0, 27.6, 2.4, 19.0, 28.6, 10.0, P.metal))         # door
        m.add(box_at(12.4, 27.4, 10.0, 19.6, 28.8, 10.8, P.concrete2))
        for a in (0.8, 2.6, 4.4):
            m.add(box_at(16 + 11.4 * math.cos(a) - 1.2, 16 + 11.4 * math.sin(a) - 0.3, 14.0,
                         16 + 11.4 * math.cos(a) + 1.2, 16 + 11.4 * math.sin(a) + 0.3, 15.2,
                         P.black))                                    # vision slits
        m.add(box(1.2, 1.2, 1.0, P.red, x=26.0, y=10.0, z=27.2, emissive=True, fragile=True))
        z0 = 27.4
    else:
        # junk scaffold tower with a plate platform
        for x, y in ((4, 4), (28, 4), (28, 28), (4, 28)):
            m.add(box(3.6, 3.6, 1.2, P.concrete3, x=x, y=y))
            m.add(beam((x, y, 1.2), (16 + (x - 16) * 0.62, 16 + (y - 16) * 0.62, 24.0), 1.8,
                       1.8, P.rust2))
        for lvl, col in ((0.3, P.wood), (0.65, P.rust)):
            z = 1.2 + 22.8 * lvl
            k = 1 - 0.38 * lvl
            a, b = 16 - 12 * k, 16 + 12 * k
            for (x0, y0), (x1, y1) in (((a, a), (b, a)), ((b, a), (b, b)), ((b, b), (a, b)),
                                       ((a, b), (a, a))):
                m.add(beam((x0, y0, z), (x1, y1, z), 1.0, 1.0, col))
        m.add(beam((6.0, 26.0, 2.0), (25.0, 26.0, 16.0), 0.8, 0.8, P.metal, fragile=True))
        m.add(box_at(5.0, 5.0, 24.0, 27.0, 27.0, 26.2, P.plate))
        m.add(box_at(5.0, 27.0, 22.0, 27.0, 27.6, 26.6, (0, 0, 0), team=True))
        for x in (6.0, 26.0):
            m.add(beam((x, 6.0, 26.2), (x, 26.0, 26.2), 0.7, 0.7, P.metal2))
        m.add(_barrel(25.0, 26.0, 0, P, P.olive, 1.6, 4.0))
        m.add(_barrel(6.5, 3.5, 0, P))
        z0 = 26.2
    return m, _flak_turret(f, P, z0), (16.0, 16.0), [], z0 + 12.0


def _com_station(f, P):
    m = Model()
    if f == "coalition":
        m.add(box_at(2, 2, 0, 62, 62, 1.5, P.concrete2))
        # bunker with sloped walls and a blast door
        m.add(tapered_box(40, 30, 35, 25, 13, P.concrete, x=24, y=42, z=1.5))
        m.add(box_at(6.0, 29.0, 14.5, 42.0, 55.0, 15.8, P.concrete2, tag="roof"))
        m.add(box_at(17.0, 56.6, 1.5, 27.0, 57.4, 10.0, P.metal))
        m.add(box_at(16.4, 56.4, 10.0, 27.6, 57.6, 11.0, P.concrete2))
        m.add(box_at(30.0, 55.4, 6.0, 40.0, 56.4, 9.0, P.glass, shine=0.9))
        m.add(box_at(5.4, 55.6, 11.4, 42.6, 56.2, 13.0, (0, 0, 0), team=True))
        # fixed satellite dish and a radome on the roof
        m.add(cylinder(1.4, 3.4, 6, P.metal, x=15, y=37, z=15.8))
        m.add(_dish(8.0, P.white, (176, 180, 178), P.gun).rot_x(-0.75).rot_z(-0.5)
              .move(15, 37, 19.8))
        m.add(cylinder(4.6, 2.0, 10, P.concrete2, x=33, y=46, z=15.8))
        m.add(dome(4.4, 4.0, 10, 2, P.white, x=33, y=46, z=17.8))
        for x, h in ((38.0, 12.0), (40.0, 8.0)):
            m.add(cylinder(0.3, h, 4, P.metal2, x=x, y=32.0, z=15.8, fragile=True))
        # lattice mast (radar on top: the spinner)
        cx, cy, H = 50.0, 20.0, 44.0
        base = [(44.0, 14.0), (56.0, 14.0), (56.0, 26.0), (44.0, 26.0)]
        for x, y in base:
            m.add(box(3.0, 3.0, 2.0, P.concrete2, x=x, y=y, z=1.5))
            m.add(beam((x, y, 3.5), (cx + (x - cx) * 0.25, cy + (y - cy) * 0.25, H), 1.1,
                       1.1, P.metal))
        for lvl in (0.25, 0.5, 0.75):
            z = 3.5 + (H - 3.5) * lvl
            k = 1.0 - 0.75 * lvl
            pts = [(cx + (x - cx) * k, cy + (y - cy) * k) for x, y in base]
            for i in range(4):
                a, b = pts[i], pts[(i + 1) % 4]
                m.add(beam((a[0], a[1], z), (b[0], b[1], z), 0.7, 0.7, P.metal2))
        m.add(box_at(cx - 3.0, cy - 3.0, H, cx + 3.0, cy + 3.0, H + 1.4, P.main))
        m.add(box_at(cx - 3.1, cy + 2.9, H - 1.0, cx + 3.1, cy + 3.3, H + 1.4, (0, 0, 0),
                     team=True))
        m.add(cylinder(0.9, 2.2, 6, P.gun, x=cx, y=cy, z=H + 1.4))
        # generator + cable, beacon lamps
        m.add(box_at(46.0, 38.0, 1.5, 58.0, 50.0, 7.0, P.main))
        m.add(box_at(47.0, 39.0, 7.0, 57.0, 49.0, 7.6, P.dark))
        m.add(box_at(46.0, 50.0, 3.0, 58.0, 50.6, 4.4, P.hazard))
        m.add(cyl_between((44.0, 44.0, 2.4), (39.0, 44.0, 2.4), 0.7, 6, P.black))
        m.add(box(1.4, 1.4, 1.0, P.red, x=44.6, y=15.0, z=3.5, emissive=True, fragile=True))
        m.add(_flag(58, 58, 1.5, 16, P, (6, 4)))
        spinner = Model()
        zs = H + 3.6
        spinner.add(box_at(-1.2, -1.2, zs - 0.4, 1.2, 1.2, zs + 1.6, P.gun))
        # curved radar reflector (three slats tilted back) on a boom
        for k, (y0, y1) in enumerate(((-10.0, -3.4), (-3.4, 3.4), (3.4, 10.0))):
            xo = 1.4 if k == 1 else 0.0
            slat = box_at(xo, y0, 0.0, 1.0 + xo, y1, 7.0, P.white)
            spinner.add(slat.rot_y(-0.35).move(0.2, 0.0, zs + 1.2))
        spinner.add(box_at(0.0, -0.6, zs + 3.6, 6.0, 0.6, zs + 4.4, P.gun))
        spinner.add(box_at(5.0, -1.0, zs + 3.2, 6.6, 1.0, zs + 4.8, P.dark))
        spinner.add(box_at(-2.6, -3.0, zs + 0.6, -0.8, 3.0, zs + 2.4, (0, 0, 0), team=True))
        return m, None, None, [], H + 10.0, dict(spinner=spinner, spinner_mount=(cx, cy))
    # raiders "junk radio": shack, crooked antenna mast, bent satellite dish
    m.add(box_at(2, 2, 0, 62, 62, 1.2, P.concrete3))
    m.add(box_at(6.0, 30.0, 1.2, 36.0, 56.0, 12.0, P.wood))
    m.add(box_at(5.6, 41.0, 3.0, 6.0, 53.0, 10.0, P.plate))
    m.add(box_at(22.0, 55.6, 7.0, 34.0, 56.4, 12.0, P.blue))
    m.add(prism_x([(28.0, 12.0), (58.0, 12.0), (58.0, 13.2), (28.0, 16.6)], 4.0, 38.0, P.rust))
    for i, x in enumerate((7.0, 12.5, 18.0, 23.5, 29.0, 34.5)):
        m.add(prism_x([(28.0, 16.6), (58.0, 13.2), (58.0, 13.5), (28.0, 16.9)], x, x + 0.9,
                      P.rust2 if i % 2 else P.rust3))                     # corrugation
    m.add(prism_x([(36.0, 15.9), (50.0, 14.3), (50.0, 14.6), (36.0, 16.2)], 14.0, 26.0,
                  (0, 0, 0), team=True))                                  # painted tarp
    m.add(prism_x([(46.0, 14.8), (54.0, 13.9), (54.0, 14.2), (46.0, 15.1)], 28.0, 36.0,
                  P.blue))
    m.add(box_at(10.0, 56.0, 1.2, 17.0, 56.6, 9.6, P.dark))              # door
    m.add(box_at(24.0, 56.0, 3.0, 32.0, 56.6, 6.4, P.glass, shine=0.5))
    # loudspeaker horns on the roof
    for x, a in ((12.0, 0.5), (28.0, -0.4)):
        m.add(cylinder(0.5, 3.0, 4, P.gun, x=x, y=36.0, z=14.6))
        m.add(cyl_between((x, 36.0, 17.6), (x + 3.0 * math.sin(a), 39.6, 18.6), 0.6, 8,
                          P.metal2, r1=2.2))
    # crooked pipe mast with yagi cross bars
    mx, my = 48.0, 18.0
    segs = [(mx, my, 1.2), (mx + 1.5, my - 0.5, 18.0), (mx - 0.5, my + 0.5, 33.0),
            (mx + 0.8, my, 44.0)]
    for a, b in zip(segs, segs[1:]):
        m.add(cyl_between(a, b, 0.9, 6, P.rust2))
    for z, ln, col in ((16.0, 7.0, P.metal), (24.0, 9.0, P.rust3), (31.0, 6.0, P.metal2),
                       (38.0, 8.0, P.rust)):
        m.add(beam((mx - ln / 2, my, z), (mx + ln / 2, my + 0.6, z + 0.6), 0.6, 0.6, col))
    for ex, ey in ((40.0, 8.0), (58.0, 10.0), (56.0, 28.0)):
        m.add(beam((mx, my, 30.0), (ex, ey, 1.2), 0.3, 0.3, P.black, fragile=True))
    m.add(box_at(43.0, 13.0, 1.2, 53.0, 23.0, 3.2, P.metal))
    # bent satellite dish on a crate stack
    m.add(_crate(48.0, 44.0, 1.2, 9.0, P))
    m.add(_crate(48.0, 44.0, 8.4, 6.0, P, P.olive))
    m.add(cylinder(0.8, 3.0, 6, P.gun, x=48.0, y=44.0, z=13.2))
    rim = []
    for i in range(10):
        a = 2 * math.pi * i / 10
        rr = 8.0 * (0.82 if i in (3, 4) else 1.0)
        rim.append((rr * math.cos(a), rr * math.sin(a), 3.2 + (1.4 if i == 7 else 0.0)))
    dish = hull(rim + [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0)], P.white)
    m.add(Model([dish]).rot_y(-0.8).rot_z(0.9).move(48.0, 44.0, 16.6))
    m.add(cyl_between((48.0, 44.0, 17.0), (51.6, 47.4, 22.0), 0.3, 4, P.metal2))
    m.add(_barrel(56.0, 56.0, 1.2, P, P.blue), _barrel(40.0, 58.0, 1.2, P))
    m.add(box_at(38.0, 28.0, 1.2, 44.0, 34.0, 5.0, P.black))              # car batteries
    m.add(box_at(38.4, 28.4, 5.0, 40.0, 30.0, 5.8, P.red))
    m.add(cylinder(1.0, 2.0, 6, P.light, x=mx + 0.8, y=my, z=44.0, emissive=True,
                   fragile=True))
    spinner = Model()
    zs = 46.0
    spinner.add(cylinder(0.7, 1.6, 6, P.gun, z=zs))
    for y in (-6.0, 6.0):
        spinner.add(box_at(-0.6, y - 0.4, zs + 1.6, 0.6, y + 0.4, zs + 6.0, P.rust3))
    for z in (zs + 1.6, zs + 3.8, zs + 6.0):
        spinner.add(box_at(-0.5, -6.4, z - 0.35, 0.5, 6.4, z + 0.35, P.metal2))
    spinner.add(box_at(-0.3, -3.0, zs + 1.6, 0.3, -2.4, zs + 6.0, P.metal))
    spinner.add(box_at(-0.3, 2.4, zs + 1.6, 0.3, 3.0, zs + 6.0, P.metal))
    spinner.add(box_at(-0.7, -1.2, zs + 4.2, 0.7, 1.2, zs + 5.6, (0, 0, 0), team=True))
    return m, None, None, [], 52.0, dict(spinner=spinner, spinner_mount=(mx + 0.8, my))


def _pad_border(x0, y0, x1, y1, z, P, c1, c2, n: int = 10, w: float = 1.6) -> List[Part]:
    """Striped (alternating colour) frame around a rectangular pad."""
    parts = []
    for i in range(n):
        xa = x0 + (x1 - x0) * i / n
        xb = x0 + (x1 - x0) * (i + 1) / n
        col = c1 if i % 2 == 0 else c2
        parts.append(box_at(xa, y0, z, xb, y0 + w, z + 0.3, col))
        parts.append(box_at(xa, y1 - w, z, xb, y1, z + 0.3, col))
    m = max(2, n * 2 // 3)
    for i in range(m):
        ya = y0 + w + (y1 - y0 - 2 * w) * i / m
        yb = y0 + w + (y1 - y0 - 2 * w) * (i + 1) / m
        col = c2 if i % 2 == 0 else c1
        parts.append(box_at(x0, ya, z, x0 + w, yb, z + 0.3, col))
        parts.append(box_at(x1 - w, ya, z, x1, yb, z + 0.3, col))
    return parts


def _repair_rig(x, y, side: int, P, coal: bool) -> Tuple[List[Part], Tuple[float, float, float]]:
    """Articulated repair arm at (x, y) reaching toward the pad centre
    (``side`` -1 = west rig pointing east). Returns (parts, tool tip)."""
    arm = P.hazard if coal else P.rust3
    parts = [cylinder(2.6, 1.6, 8, P.dark if coal else P.gun, x=x, y=y, z=1.5),
             cylinder(1.3, 8.4, 6, P.metal, x=x, y=y, z=3.1)]
    elbow = (x - side * 6.0, y - 2.0, 14.0)
    tip = (x - side * 12.0, y - 2.0, 8.0)
    parts.append(beam((x, y, 10.6), elbow, 1.5, 1.5, arm))
    parts.append(beam(elbow, tip, 1.1, 1.1, arm))
    parts.append(box_at(elbow[0] - 1.0, elbow[1] - 1.0, elbow[2] - 1.0, elbow[0] + 1.0,
                        elbow[1] + 1.0, elbow[2] + 1.0, P.gun))
    parts.append(cyl_between(tip, (tip[0] - side * 1.4, tip[1], tip[2] - 1.6), 0.5, 6, P.black))
    tool = (tip[0] - side * 1.6, tip[1], tip[2] - 1.8)
    return parts, tool


def _repair_station(f, P):
    m = Model()
    W, D = 3 * T, 3 * T
    if f == "coalition":
        m.add(box_at(2, 2, 0, W - 2, D - 2, 1.5, P.concrete2))
        # workshop along the north row
        m.add(box_at(4.0, 3.0, 1.5, 92.0, 28.0, 17.0, P.concrete))
        m.add(prism_x([(2.0, 17.0), (29.4, 17.0), (29.4, 18.4), (15.7, 22.0), (2.0, 18.4)],
                      3.0, 93.0, P.roof, tag="roof"))
        m.add(box_at(3.4, 28.0, 13.0, 92.6, 28.8, 15.4, (0, 0, 0), team=True))
        for x0 in (10.0, 38.0, 66.0):
            m.add(box_at(x0, 28.0, 1.5, x0 + 20.0, 28.6, 12.0, P.dark))        # bay
            for i in range(5):
                m.add(box_at(x0 + 0.5, 28.6, 9.8 + i * 0.5, x0 + 19.5, 28.9, 10.1 + i * 0.5,
                             P.metal2))                                       # rolled door
            m.add(box_at(x0 - 1.2, 28.0, 1.5, x0, 29.4, 12.6, P.hazard))
            m.add(box_at(x0 + 20.0, 28.0, 1.5, x0 + 21.2, 29.4, 12.6, P.hazard))
        for x in (18.0, 48.0, 78.0):
            m.add(box_at(x - 3.0, 9.0, 18.4, x + 3.0, 14.0, 22.6, P.metal2))   # roof vents
            m.add(box_at(x - 3.4, 8.6, 22.6, x + 3.4, 14.4, 23.2, P.gun))
        m.add(box_at(30.0, 19.0, 18.6, 66.0, 22.0, 20.4, P.glass, shine=0.7))  # skylight
        # striped concrete apron (the repair pad)
        m.add(box_at(4.0, 32.0, 1.5, 92.0, 94.0, 1.9, P.concrete))
        m.add(_pad_border(4.0, 32.0, 92.0, 94.0, 1.9, P, P.hazard, P.black, 14, 1.8))
        cx, cy = 48.0, 64.0
        for x0, y0, x1, y1 in ((30, 46, 66, 47.4), (30, 80.6, 66, 82), (30, 46, 31.4, 82),
                               (64.6, 46, 66, 82)):
            m.add(box_at(x0, y0, 1.9, x1, y1, 2.2, P.white))
        m.add(box_at(cx - 6.0, cy - 1.4, 1.9, cx + 6.0, cy + 1.4, 2.2, (0, 0, 0), team=True))
        m.add(box_at(cx - 1.4, cy - 6.0, 1.9, cx + 1.4, cy + 6.0, 2.2, (0, 0, 0), team=True))
        for x, y in ((8.0, 36.0), (88.0, 36.0), (8.0, 90.0), (88.0, 90.0)):
            m.add(box(1.8, 1.8, 1.2, P.light, x=x, y=y, z=1.9, emissive=True, fragile=True))
        # repair rigs left and right of the pad
        tools = []
        for side, x in ((-1, 12.0), (1, 84.0)):
            parts, tool = _repair_rig(x, 66.0, side, P, True)
            m.add(parts)
            tools.append(tool)
        m.add(box_at(10.0, 84.0, 1.9, 18.0, 90.0, 6.0, P.main))               # tool chests
        m.add(box_at(78.0, 84.0, 1.9, 86.0, 90.0, 6.0, P.main))
        # jib crane: post at the workshop corner, arm over the north of the pad
        m.add(cylinder(1.8, 30.0, 8, P.hazard, x=88.0, y=33.0, z=1.5))
        m.add(cylinder(3.0, 1.5, 8, P.gun, x=88.0, y=33.0, z=1.5))
        m.add(beam((89.5, 33.0, 31.0), (36.0, 40.0, 31.0), 2.2, 2.2, P.hazard, fragile=True))
        m.add(beam((88.0, 33.0, 24.0), (72.0, 35.0, 30.2), 1.0, 1.0, P.gun, fragile=True))
        m.add(box_at(37.0, 37.6, 29.0, 43.0, 42.4, 30.0, P.gun, fragile=True))
        m.add(cyl_between((40.0, 40.0, 29.0), (40.0, 40.0, 20.0), 0.3, 4, P.black,
                          fragile=True))
        m.add(box_at(38.4, 38.8, 17.6, 41.6, 41.2, 20.0, P.hazard, fragile=True))
        m.add(_flag(3.0, 30.0, 1.5, 22, P, (6, 4)))
        return m, None, None, [], 34.0, dict(tool_points=tools)
    # raiders "grease pit": scrap lean-to, oily dirt pad with an inspection pit
    dirt = (98, 82, 62)
    m.add(box_at(2, 2, 0, W - 2, D - 2, 1.2, dirt))
    # lean-to: tall back wall of corrugated scrap, slanted roof on wooden posts
    for i, (x0, x1) in enumerate(((3.0, 24.0), (24.0, 47.0), (47.0, 70.0), (70.0, 93.0))):
        m.add(box_at(x0, 3.0, 1.2, x1, 6.0, 20.0 - (i % 2) * 1.5,
                     (P.rust, P.plate, P.rust2, P.blue)[i]))
    for x in (5.0, 35.0, 62.0, 91.0):
        m.add(beam((x, 29.0, 1.2), (x, 29.0, 14.6), 1.3, 1.3, P.wood))
    m.add(prism_x([(3.0, 19.6), (6.0, 20.6), (31.0, 15.6), (31.0, 14.4)], 2.0, 94.0, P.rust,
                  tag="roof"))
    for i, x in enumerate(range(6, 92, 8)):
        m.add(prism_x([(6.0, 20.7), (31.0, 15.7), (31.0, 16.0), (6.0, 21.0)], x, x + 1.0,
                      P.rust2 if i % 2 else P.rust3))                     # corrugation
    m.add(prism_x([(10.0, 19.95), (20.0, 17.95), (20.0, 18.25), (10.0, 20.25)], 30.0, 54.0,
                  (0, 0, 0), team=True))
    m.add(prism_x([(8.0, 20.35), (18.0, 18.35), (18.0, 18.65), (8.0, 20.65)], 66.0, 80.0,
                  P.plate))
    # workbench, engine block hoist and tyres in the shelter
    m.add(box_at(10.0, 8.0, 1.2, 30.0, 14.0, 6.4, P.wood))
    m.add(box_at(40.0, 10.0, 1.2, 50.0, 18.0, 7.0, P.gun))
    for k in range(3):
        m.add(cylinder(3.0, 1.6, 8, P.tire, x=80.0, y=14.0, z=1.2 + k * 1.6))
    # oily dirt pad with steel rails and an inspection pit
    for x, y, r in ((24.0, 52.0, 6.0), (70.0, 76.0, 7.0), (44.0, 88.0, 5.0), (80.0, 44.0, 4.0)):
        pts = [(x + r * math.cos(a) * (0.7 + 0.3 * math.sin(a * 3)),
                y + r * 0.8 * math.sin(a)) for a in [i * math.pi / 5 for i in range(10)]]
        m.add(prism_z(pts, 1.2, 1.35, (58, 48, 38)))
    m.add(box_at(38.0, 44.0, 1.2, 58.0, 86.0, 1.3, (44, 38, 32)))          # the pit
    for y in (50.0, 58.0, 66.0, 74.0, 82.0):
        m.add(box_at(38.4, y, 1.3, 57.6, y + 0.8, 1.4, (62, 56, 48)))     # pit planks
    for x in (35.0, 58.0):
        m.add(box_at(x, 40.0, 1.2, x + 3.0, 90.0, 2.4, P.metal))           # rails
    for y in (40.0, 87.0):
        m.add(box_at(35.0, y, 1.2, 61.0, y + 3.0, 2.0, P.plate))
    for x, y in ((8.0, 36.0), (88.0, 36.0), (8.0, 90.0), (88.0, 90.0)):
        m.add(box_at(x - 3.0, y - 2.0, 1.2, x + 3.0, y + 2.0, 1.6, (0, 0, 0), team=True))
    tools = []
    for side, x in ((-1, 12.0), (1, 84.0)):
        parts, tool = _repair_rig(x, 66.0, side, P, False)
        m.add(parts)
        tools.append(tool)
    # gas bottles and junk at the pad edges
    for x, y, col in ((6.0, 50.0, P.red), (9.0, 52.0, P.blue), (88.0, 82.0, P.red)):
        m.add(cylinder(1.5, 7.0, 8, col, x=x, y=y, z=1.2))
        m.add(dome(1.5, 1.0, 8, 1, col, x=x, y=y, z=8.2))
    m.add(_barrel(90.0, 52.0, 1.2, P, P.olive), _barrel(6.0, 84.0, 1.2, P))
    m.add(_crate(14.0, 88.0, 1.2, 5.0, P))
    # hook crane: pipe derrick with a boom and a chain hook over the pad
    m.add(beam((86.0, 30.0, 1.2), (82.0, 36.0, 32.0), 1.8, 1.8, P.rust3))
    m.add(beam((94.0, 36.0, 1.2), (82.0, 36.0, 32.0), 1.6, 1.6, P.rust3))
    m.add(beam((84.0, 33.0, 30.0), (38.0, 42.0, 34.0), 1.6, 1.6, P.rust, fragile=True))
    m.add(cyl_between((40.0, 41.6, 33.0), (40.0, 41.6, 21.0), 0.35, 4, P.black, fragile=True))
    m.add(box_at(38.6, 40.4, 18.6, 41.4, 42.8, 21.0, P.metal2, fragile=True))
    m.add(_barrel(90.0, 40.0, 1.2, P, P.rust2, 2.2, 5.0))                  # counterweight
    m.add(_skull(48.0, 31.0, 15.0, 4.0, P))
    return m, None, None, [], 36.0, dict(tool_points=tools)


# -- feature update 3: concrete wall, science center ----------------------------

#: neighbour offsets of a wall segment, bit ``i`` of a link mask = WALL_DIRS[i]
#: (index * 45 degrees, atan2 convention: 0 = east, 2 = south)
WALL_DIRS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
#: the look used for ``building_model(f, "concrete_wall")`` (icon, ghost): a
#: straight east-west run
WALL_EW = 0b00010001


def wall_mask(links) -> int:
    """Bit mask of the joins a wall segment draws toward linked neighbours.

    ``links`` are (dx, dy) offsets of neighbouring own wall segments (see
    ``World.wall_links``). A diagonal join is dropped when one of the two
    orthogonal neighbours it passes is linked as well: the segments then
    already connect through that neighbour (no thick triangles in corners).
    """
    ls = {(int(dx), int(dy)) for dx, dy in links}
    mask = 0
    for i, (dx, dy) in enumerate(WALL_DIRS):
        if (dx, dy) not in ls:
            continue
        if dx and dy and ((dx, 0) in ls or (0, dy) in ls):
            continue
        mask |= 1 << i
    return mask


def _wall_arm(P, coal: bool, ln: float, state: str, idx: int) -> List[Part]:
    """One half-join of a wall segment along +x from its centre (0, 0) to the
    tile edge / corner (``ln``); ``idx`` (direction) varies the scrap and the
    damage."""
    parts: List[Part] = []
    primer = (150, 146, 136)
    if state == "construct":
        if coal:
            parts.append(box_at(0, -4.8, 0, ln, 4.8, 1.0, P.concrete3))
            parts.append(box_at(0, -3.4, 1.0, ln, 3.4, 4.6, primer))
            for y0 in (-4.3, 3.4):
                parts.append(box_at(0.4, y0, 1.0, ln - 0.4, y0 + 0.9, 6.0, P.wood))
            for x in (ln * 0.3, ln * 0.75):
                for y in (-1.6, 1.6):
                    parts.append(cylinder(0.3, 6.0, 4, P.rust, x=x, y=y, z=4.6))
        else:
            parts.append(box_at(0, -4.0, 0, ln, 4.0, 1.0, P.concrete3))
            parts.append(box_at(0, -2.6, 1.0, ln * 0.7, 2.6, 5.4, mix(P.rust, primer, 0.4)))
            parts.append(beam((ln * 0.55, 3.2, 1.0), (ln * 0.9, 1.0, 6.6), 3.0, 0.5, P.plate))
        return parts
    broken = state == "damaged"
    a = ln * (0.25 + 0.08 * (idx % 3))
    b = a + ln * 0.3
    if coal:
        parts.append(box_at(0, -4.8, 0, ln, 4.8, 1.0, P.concrete3))
        spans = ((0, a, 11.6), (a, b, 7.0), (b, ln, 11.6)) if broken else ((0, ln, 11.6),)
        for x0, x1, top in spans:
            parts.append(box_at(x0, -3.4, 1.0, x1, 3.4, top, P.concrete))
            if top > 10:
                parts.append(box_at(x0, -4.0, top, x1, 4.0, top + 1.2, P.concrete2, tag="roof"))
                parts.append(box_at(x0, -0.8, top + 1.2, x1, 0.8, top + 1.5, (0, 0, 0),
                                    team=True))
        parts.append(box_at(ln - 0.5, -3.5, 1.0, ln, 3.5, 11.6, P.concrete3))   # joint
        parts.append(box_at(ln * 0.42, 3.4, 3.0, ln * 0.42 + 1.4, 3.55, 10.5, P.concrete2))
        return parts
    plates = (P.rust2, P.plate, P.metal, P.rust3, P.olive, P.blue)
    c1, c2, c3 = (plates[idx % 6], plates[(idx + 2) % 6], plates[(idx + 4) % 6])
    parts.append(box_at(0, -4.0, 0, ln, 4.0, 1.0, P.concrete3))
    spans = ((0, a, 10.6), (a, b, 6.4), (b, ln, 10.6)) if broken else ((0, ln, 10.6),)
    for x0, x1, top in spans:
        parts.append(box_at(x0, -2.6, 1.0, x1, 2.6, top, c1))
        if top > 10:
            parts.append(box_at(x0, -0.9, top, x1, 0.9, top + 0.8, P.gun))
    parts.append(box_at(0, -2.7, 8.4, ln, 2.7, 9.2, (0, 0, 0), team=True))
    parts.append(box_at(ln * 0.12, 2.6, 2.2, ln * 0.68, 3.1, 8.8, c2))
    parts.append(box_at(ln * 0.4, -3.1, 3.2, ln * 0.94, -2.6, 9.6, c3))
    parts.append(box_at(ln - 1.0, -3.2, 1.0, ln, 3.2, 11.0, P.gun))        # welded rib
    for x in (ln * 0.3, ln * 0.78):
        if broken and a <= x <= b:
            continue
        parts.append(_spike((x, 0.0, 11.3), (x + 0.8, 0.0, 15.6), 0.85, P.metal2))
    return parts


def _wall_post(P, coal: bool, state: str) -> List[Part]:
    """Pillar at the centre of a wall segment (ends, corners, junctions)."""
    if state == "construct":
        if coal:
            out = [box(10.0, 10.0, 4.0, (150, 146, 136))]
            for x in (-3.2, 3.2):
                for y in (-3.2, 3.2):
                    out.append(cylinder(0.3, 8.0, 4, P.rust, x=x, y=y, z=4.0))
            return out
        return [cylinder(4.2, 5.0, 10, P.rust2), cylinder(4.2, 0.4, 10, P.metal, z=5.0)]
    dark = state == "damaged"
    if coal:
        h = 11.0 if dark else 14.6
        out = [box(10.6, 10.6, h, P.concrete2),
               box(11.8, 11.8, 1.2, P.concrete, z=h, tag="roof"),
               box(4.2, 4.2, 0.3, (0, 0, 0), z=h + 1.2, team=True),
               box(10.7, 10.7, 1.4, P.hazard, z=1.0)]
        if not dark:
            out.append(box(1.2, 1.2, 0.8, P.light, x=3.8, y=3.8, z=h + 1.2, emissive=True,
                           fragile=True))
        return out
    lower, upper = P.rust, P.blue
    out = [cylinder(4.4, 6.6, 10, lower), cylinder(4.5, 0.5, 10, P.rust2, z=6.4)]
    if not dark:
        out += [cylinder(4.2, 6.0, 10, upper, z=6.9), cylinder(4.3, 0.5, 10, P.rust2, z=12.4)]
        for a in (0.4, 2.5, 4.6):
            out.append(_spike((2.6 * math.cos(a), 2.6 * math.sin(a), 12.9),
                              (3.4 * math.cos(a), 3.4 * math.sin(a), 17.0), 0.6, P.metal2))
        out.append(box_at(-4.7, -1.4, 7.4, -4.3, 1.4, 11.6, (0, 0, 0), team=True))
    else:
        out.append(cylinder(4.2, 3.0, 10, upper, z=6.9).rot_y(0.5, 0.0, 6.9).move(1.0, 0, 0))
    return out


_CHAR_MIX = 0.38
_wall_cache: Dict[Tuple, Model] = {}

#: the Concrete Sea Wall (section 69): weathered blocks, wet dark foot, algae
_SEA_CONC = (150, 146, 134)
_SEA_CONC2 = (118, 114, 104)
_SEA_WET = (70, 74, 70)
_SEA_ALGAE = (74, 96, 70)


def _sea_wall_arm(P, coal: bool, ln: float, state: str, idx: int) -> List[Part]:
    """One half-join of a sea wall segment along +x: a rubble foot of tumbled
    concrete blocks in the water, stacked blocks above it and a capping beam
    with the team stripe (Raiders: scrap plates bolted on)."""
    rng = random.Random(idx * 7 + (11 if coal else 5) + len(state))
    parts: List[Part] = []
    # rubble foot (wet, wider than the wall)
    parts.append(box_at(0, -6.2, 0, ln, 6.2, 1.2, _SEA_WET, outline=False))
    n = max(2, int(ln / 4.5))
    for i in range(n):
        x = (i + 0.5) * ln / n
        for side in (-1, 1):
            sz = rng.uniform(1.4, 2.2)
            y = side * rng.uniform(4.0, 5.4)
            parts.append(box_at(x - sz, y - sz * 0.8, 0.0, x + sz, y + sz * 0.8,
                                1.0 + sz, mix(_SEA_CONC2, _SEA_WET, rng.uniform(0.2, 0.6)))
                         .rot_z(rng.uniform(-0.5, 0.5), x, y))
    if state == "construct":
        parts.append(box_at(0, -3.6, 1.2, ln * 0.7, 3.6, 4.2, _SEA_CONC2))
        parts.append(box_at(ln * 0.3, -1.0, 4.2, ln * 0.5, 1.0, 9.0, P.hazard))
        return parts
    broken = state == "damaged"
    top = 6.2 if broken else 9.4
    # two courses of blocks with joints
    for k, (z0, z1) in enumerate(((1.2, 5.0), (5.0, top))):
        off = 0.0 if k == 0 else ln / (2 * n)
        xs = [0.0] + [min(ln, off + j * ln / n) for j in range(1, n + 1)]
        for a, b in zip(xs, xs[1:]):
            if b - a < 0.6:
                continue
            col = mix(_SEA_CONC, _SEA_CONC2, rng.uniform(0.0, 0.6))
            parts.append(box_at(a + 0.15, -3.6 + 0.2 * k, z0, b - 0.15, 3.6 - 0.2 * k, z1, col))
    parts.append(box_at(0, -3.75, 1.2, ln, 3.75, 2.6, _SEA_ALGAE, outline=False))   # algae line
    if not broken:
        parts.append(box_at(0, -3.8, top, ln, 3.8, top + 1.0, _SEA_CONC, tag="roof"))
        parts.append(box_at(0, -0.8, top + 1.0, ln, 0.8, top + 1.3, (0, 0, 0), team=True))
    if not coal:
        c = (P.rust2, P.plate, P.rust3)[idx % 3]
        parts.append(box_at(ln * 0.2, 3.5, 2.6, ln * 0.7, 3.9, top - 0.6, c))
        parts.append(box_at(ln * 0.35, -3.9, 3.0, ln * 0.9, -3.5, top - 1.0, P.rust))
    return parts


def _sea_wall_post(P, coal: bool, state: str) -> List[Part]:
    """Block pier at the centre of a sea wall segment (ends, corners, junctions)."""
    out = [box(13.0, 13.0, 1.2, _SEA_WET, outline=False)]
    if state == "construct":
        out.append(box(9.0, 9.0, 4.0, _SEA_CONC2, z=1.2))
        return out
    h = 7.0 if state == "damaged" else 11.4
    out += [box(9.6, 9.6, h, _SEA_CONC2, z=1.2),
            box(10.4, 10.4, 1.4, _SEA_ALGAE, z=1.2, outline=False),
            box(10.6, 10.6, 1.0, _SEA_CONC, z=1.2 + h, tag="roof"),
            box(3.6, 3.6, 0.3, (0, 0, 0), z=2.2 + h, team=True)]
    if coal and state != "damaged":
        out.append(box(1.0, 1.0, 0.8, P.light, x=3.4, y=3.4, z=2.2 + h, emissive=True,
                       fragile=True))
    return out


def wall_model(faction: str, mask: int, state: str = "complete", sea: bool = False) -> Model:
    """3D model of one concrete-wall segment (footprint coordinates, 1x1)
    joined toward the neighbours in ``mask`` (see :func:`wall_mask`).

    Straight runs (two opposite joins) are seamless panels; ends, corners,
    junctions and lone segments get a pillar. ``state`` is "complete",
    "construct" or "damaged" (darker, broken caps, rubble).
    """
    if state not in ("complete", "construct", "damaged"):
        state = "complete"
    mask = int(mask) & 0xFF
    key = (faction, mask, state, sea) if sea else (faction, mask, state)
    m = _wall_cache.get(key)
    if m is not None:
        return m
    P = _building_paint(palette(faction), faction)
    coal = faction == "coalition"
    dirs = [i for i in range(8) if mask >> i & 1]
    straight = len(dirs) == 2 and dirs[1] - dirs[0] == 4
    arms = [(i, T / 2 * (math.sqrt(2.0) if i % 2 else 1.0)) for i in dirs]
    if not arms:
        arms = [(0, 9.0), (4, 9.0)]          # a lone segment: a short block
    arm_fn, post_fn = (_sea_wall_arm, _sea_wall_post) if sea else (_wall_arm, _wall_post)
    m = Model()
    for i, ln in arms:
        m.add(Model(arm_fn(P, coal, ln, state, i)).rot_z(i * math.pi / 4).move(T / 2, T / 2))
    if not straight or not dirs:
        m.add(Model(post_fn(P, coal, state)).move(T / 2, T / 2))
    if state == "damaged":
        rng = random.Random(mask * 31 + (7 if coal else 3))
        out = Model()
        for p in m.parts:
            col = (90, 84, 76) if p.team else p.color
            out.add(p.copy(color=mix(col, _CHAR, _CHAR_MIX * rng.uniform(0.7, 1.2)),
                           team=p.team and rng.random() < 0.5, emissive=False))
        for _ in range(3):
            x, y = rng.uniform(8, 24), rng.uniform(18, 27)
            sz = rng.uniform(1.4, 2.4)
            pts = [(x + rng.uniform(-sz, sz), y + rng.uniform(-sz, sz), 0.0) for _ in range(4)]
            pts.append((x, y, sz))
            out.add(hull(pts, mix(P.concrete3, _CHAR, 0.3)))
        m = out
    _wall_cache[key] = m
    return m


# ---------------------------------------------------------------------------
# bridges (ARCHITECTURE.md section 32)
# ---------------------------------------------------------------------------

#: looks of a bridge sprite: standing, damaged (sagging, charred), fallen
#: (stubs, pier stumps, rubble) and three stages of a rebuild (scaffolding)
BRIDGE_STATES = ("intact", "damaged", "destroyed", "rebuild1", "rebuild2", "rebuild3")
_BR_CONC = (158, 148, 130)              # weathered concrete, grey-brown
_BR_CONC2 = (116, 106, 92)
_BR_ASPH = (90, 86, 78)
_BR_ASPH_LT = (112, 104, 90)              # newer patch plates
_BR_ASPH_DK = (60, 58, 55)
_BR_STEEL = (98, 70, 54)                # rusted steel
_BR_RUST = (132, 70, 40)
_BR_RUST_LT = (166, 94, 48)             # fresh orange rust
_BR_RUST_DK = (70, 42, 30)              # streaks and pitting
_BR_CHAR = (40, 36, 32)
_BR_LANE = (186, 172, 134)
_BR_HAZARD = (196, 160, 52)
#: a cosmetic hole through the deck: the dark water far below (section 55)
_BR_HOLE = (22, 34, 36)
_BR_SAND = (184, 154, 106)              # drifted sand (the terrain's sand)
_BR_SAND2 = (164, 136, 94)
_BR_EARTH = (126, 102, 76)
_BR_STONE = (128, 120, 108)
#: water line below the deck top (px of z); the deck top is z = 0 so units
#: drawn on the ground stand on it
_BR_WL = -7.0
BRIDGE_WATER_Z = _BR_WL
#: section 48: the water line under a standing HIGH bridge (ships pass
#: under it): far below the deck, so the deck stands on tall pillars and
#: arches and casts its shadow well off to the side
_BR_WL_HIGH = -34.0
BRIDGE_WATER_Z_HIGH = _BR_WL_HIGH
_BR_PONTOON = (104, 64, 42)
_BR_ARCH = (146, 64, 38)
_BR_PONTOON_TOP = (130, 86, 54)
#: section 55: the land end of the sprite box (px along the span) that
#: :meth:`sprites.SpriteBank.bridge` dissolves into the approach road decal
BRIDGE_END_FADE = 16
#: Part.tag of the flat land-end parts (thin road layer, sand) the sprite
#: renders separately and dissolves at the box ends
BRIDGE_LAND_TAG = "bridge_land"
#: Part.tag of the bank embankments (no shadow cast onto the far water)
BRIDGE_BANK_TAG = "bridge_bank"
_bridge_cache: Dict[tuple, Model] = {}


def bridge_high_look(high: bool, state: str) -> bool:
    """Does a bridge of height ``high`` in ``state`` use the high look?  Only a
    standing deck (intact / damaged): a fallen deck and the rebuild stages
    look the same for both heights (section 48)."""
    return bool(high) and state in ("intact", "damaged")


def bridge_water_z(high: bool = False, state: str = "intact") -> float:
    """z of the water line under the deck of a bridge model (deck top z = 0)."""
    return _BR_WL_HIGH if bridge_high_look(high, state) else _BR_WL


def _rusty(rng, base=_BR_RUST) -> Tuple[int, int, int]:
    """A rust colour near ``base``: browner, oranger or darker at random."""
    r = rng.random()
    if r < 0.3:
        return mix(base, _BR_RUST_LT, rng.uniform(0.2, 0.6))
    if r < 0.55:
        return mix(base, _BR_RUST_DK, rng.uniform(0.2, 0.5))
    return mix(base, _BR_STEEL, rng.uniform(0.0, 0.4))


def bridge_model(n_water: int, width_tiles: int = 1, state: str = "intact", seed: int = 0,
                 horizontal: bool = True, high: bool = False,
                 slant: Optional[Tuple[float, int, int]] = None) -> Model:
    """3D model of a bridge across ``n_water`` water tiles, ``width_tiles``
    (1 or 2) lanes wide, in ``state`` (:data:`BRIDGE_STATES`; damaged:
    sagging charred middle, more holes and railing gaps, destroyed: broken
    stubs with bent girders and rebar on both banks, pier stumps and debris
    in the water, ``rebuildK``: the stubs grown back K/4 of the way over
    scaffolding).

    Section 55: an old, rusty bridge - rust-brown girders, railings and
    pontoons with streaks, weathered concrete, patched and cracked asphalt,
    missing railing sections, a few cosmetic holes in the deck (the water
    shows through; units still cross), sagging curb pieces and sand drifted
    onto the deck.  Each bank has an earth and stone embankment sloping
    into the water beside a bank wall; on the land tile the deck is a thin
    road layer whose outer end the sprite dissolves into the approach road
    decal (:data:`BRIDGE_END_FADE`).  The wear is the same in every state
    of one ``seed`` (holes stay where they were when the deck gets hit).

    ``high`` (section 48, ships pass under): the standing deck rides high
    over the water (z = :data:`BRIDGE_WATER_Z_HIGH`) on tall paired pillars
    with steel arches between them; a low bridge sits just above the water
    (z = :data:`BRIDGE_WATER_Z`) on squat pontoon piers.  The fallen and
    rebuild looks are the same for both.

    Footprint coordinates: one abutment tile per bank is included, the
    origin is the top-left corner of the box ``(n_water + 2) x width_tiles``
    tiles (E-W, ``horizontal``) or ``width_tiles x (n_water + 2)`` (N-S).
    The deck top is z = 0, everything under it is below ground (water at
    z = :data:`BRIDGE_WATER_Z` = -7, or :data:`BRIDGE_WATER_Z_HIGH` = -34
    under a high deck).  ``slant`` (section 128): the angle of the
    bridge (degrees clockwise from east) and the skew of its two ends, which run along the
    shore like its piers; the origin is then its middle.  Cached."""
    n = max(1, int(n_water))
    wt = 2 if int(width_tiles) >= 2 else 1
    if state not in BRIDGE_STATES:
        state = "intact"
    high = bridge_high_look(high, state)
    key = (n, wt, state, int(seed) & 7, bool(horizontal), high, slant)
    m = _bridge_cache.get(key)
    if m is not None:
        return m
    rng = random.Random(n * 131 + wt * 17 + (int(seed) & 7) * 7 + BRIDGE_STATES.index(state))
    # the wear (holes, missing railings, patches, sand) of this bridge: the
    # same in every state
    wr = random.Random(9173 + n * 131 + wt * 17 + (int(seed) & 7) * 7919)
    L = (n + 2) * T
    ws, we = T, L - T                       # the water span
    D = wt * T / 2.0 - 3.0                  # half deck width
    WL = _BR_WL_HIGH if high else _BR_WL
    LAND = 10.0                             # the curbs and railings start this far inland
    parts: List[Part] = []

    def streaks(x0, x1, y, z0, z1, k=0.12):
        """Rust running down a south-facing face at ``y`` (x0..x1, z0..z1)."""
        x = x0 + wr.uniform(1, 5)
        while x < x1 - 1:
            if wr.random() < 0.55:
                ln = (z1 - z0) * wr.uniform(0.5, 1.0)
                parts.append(box_at(x, y, z1 - ln, x + wr.uniform(0.6, 1.4), y + k, z1,
                                    mix(_BR_RUST_DK, _BR_RUST, wr.uniform(0.0, 0.6)),
                                    outline=False))
            x += wr.uniform(3.0, 7.0)

    def deck(x0, x1, sag=0.0, broken=False):
        """A deck stretch over the water: concrete slab, asphalt in plates,
        broken curbs."""
        if x1 - x0 < 0.5:
            return
        parts.append(box_at(x0, -D, -3.0 - sag, x1, D, 0.0 - sag, _BR_CONC2))
        streaks(x0, x1, D + 0.02, -3.0 - sag, -0.1 - sag)
        col = mix(_BR_ASPH, _BR_CHAR, 0.45) if broken else _BR_ASPH
        parts.append(box_at(x0, -D + 2, -0.1 - sag, x1, D - 2, 0.25 - sag, col))
        if not broken:                      # patched plates of a different age
            for _ in range(int((x1 - x0) / 14)):
                pw, pd = wr.uniform(4, 10), wr.uniform(3, D - 3)
                px = wr.uniform(x0 + 1, max(x0 + 1.5, x1 - pw - 1))
                py = wr.uniform(-D + 2.5, D - 2.5 - pd)
                pc = mix(_BR_ASPH, _BR_ASPH_LT if wr.random() < 0.6 else _BR_ASPH_DK,
                         wr.uniform(0.3, 0.6))
                prof = [(px + wr.uniform(0, 1.5), py + wr.uniform(0, 1.2)),
                        (px + pw - wr.uniform(0, 1.5), py + wr.uniform(0, 1.2)),
                        (px + pw, py + pd * wr.uniform(0.4, 0.7)),
                        (px + pw - wr.uniform(0, 1.5), py + pd - wr.uniform(0, 1.2)),
                        (px + wr.uniform(0, 1.5), py + pd - wr.uniform(0, 1.2)),
                        (px, py + pd * wr.uniform(0.3, 0.6))]
                parts.append(prism_z(prof, 0.25 - sag, 0.29 - sag, pc, outline=False))
        if not broken:                      # dashed centre line, worn away in places
            x = x0 + 4
            while x < x1 - 6:
                if wr.random() < 0.7:
                    parts.append(box_at(x, -0.5, 0.30 - sag, x + wr.uniform(3, 5), 0.5,
                                        0.34 - sag, mix(_BR_LANE, _BR_ASPH, wr.uniform(0, .5)),
                                        outline=False))
                x += 12
        for sgn in (-1, 1):                 # curbs, chipped and interrupted
            y0, y1 = (-D, -D + 2) if sgn < 0 else (D - 2, D)
            x = x0
            while x < x1 - 0.5:
                xe = min(x1, x + wr.uniform(8, 20))
                if wr.random() < 0.82 or xe - x < 3:
                    top = 1.6 - (wr.uniform(0.3, 0.9) if wr.random() < 0.25 else 0.0)
                    parts.append(box_at(x, y0, -0.1 - sag, xe, y1, top - sag,
                                        mix(_BR_CONC, _BR_CONC2, wr.uniform(0, 0.4))))
                x = xe + (wr.uniform(1.0, 2.5) if wr.random() < 0.3 else 0.0)

    def rail(x0, x1, gaps=()):
        """Rusty railings; sections are missing, posts bent, a loose end sags."""
        if x1 - x0 < 3:
            return
        for sgn in (-1, 1):
            y = sgn * (D - 1.0)
            # wear gaps of this side (the same in every state)
            own = list(gaps)
            if wr.random() < 0.8 and x1 - x0 > 30:
                g = wr.uniform(x0 + 8, x1 - 14)
                own.append((g, g + wr.uniform(6, 12)))
            x = x0 + 2
            while x < x1 - 1:
                if not any(a <= x <= b for a, b in own):
                    col = _rusty(wr, _BR_STEEL)
                    if wr.random() < 0.12:      # a bent post
                        parts.append(beam((x, y, 1.6), (x + wr.uniform(-1.5, 1.5),
                                                        y + sgn * wr.uniform(1.0, 2.2), 3.6),
                                          1.0, 1.0, col))
                    else:
                        parts.append(box_at(x - 0.5, y - 0.5, 1.6, x + 0.5, y + 0.5, 4.4, col))
                x += 7
            segs = [(x0, x1)]
            for a, b in own:
                segs = [s2 for s1 in segs
                        for s2 in ((s1[0], min(s1[1], a)), (max(s1[0], b), s1[1]))
                        if s2[1] - s2[0] > 2]
            for a, b in segs:
                xa = a
                while xa < b - 0.5:            # the top rail in rust-mottled lengths
                    xb = min(b, xa + wr.uniform(6, 14))
                    parts.append(box_at(xa, y - 0.6, 3.8, xb, y + 0.6, 4.6, _rusty(wr)))
                    xa = xb
            for a, b in own:                    # a loose end sags into the gap
                if a > x0 + 4 and wr.random() < 0.6:
                    parts.append(beam((a, y, 4.2), (a + min(6.0, (b - a) * 0.8),
                                                    y + sgn * 1.2, wr.uniform(0.8, 2.2)),
                                      1.1, 1.1, _rusty(wr)))

    def holes(x0, x1, count, skip=None, hr=None):
        """Cosmetic holes in the deck (dark water below, a jagged rim, bent
        rebar) and riveted steel plates over older ones; none in ``skip``
        (x range).  ``hr``: the random stream (default: this bridge's own
        hole stream, so the holes stay put in every state)."""
        if x1 - x0 < 8:
            return
        if hr is None:
            hr = random.Random(4242 + n * 131 + wt * 17 + (int(seed) & 7) * 7919)
        for i in range(count):
            x = hr.uniform(x0 + 4, x1 - 4)
            y = hr.uniform(-D + 6.0, D - 6.0)
            r = hr.uniform(2.8, 4.6) * (1.0 if wt == 1 else 1.25)
            got: List[Part] = []
            if i % 3 == 2:                  # patched with a rusty plate
                got.append(box_at(x - r - 1, y - r, 0.26, x + r + 1, y + r, 0.62,
                                  mix(_rusty(hr, _BR_STEEL), _BR_ASPH_DK, 0.35)))
            else:
                k = 7
                prof = [(x + math.cos(2 * math.pi * j / k) * r * hr.uniform(0.75, 1.15),
                         y + math.sin(2 * math.pi * j / k) * r * hr.uniform(0.7, 1.0))
                        for j in range(k)]
                got.append(prism_z(prof, 0.26, 0.36, _BR_HOLE, outline=False))
                for j in range(0, k, 2):     # broken rim chunks
                    px, py = prof[j]
                    got.append(hull([(px - 0.9, py - 0.9, 0.37), (px + 0.9, py - 0.7, 0.37),
                                     (px, py + 0.9, 0.37), (px, py, 1.0)],
                                    mix(_BR_CONC2, _BR_ASPH, 0.5)))
                for _ in range(2):          # rebar bent into the hole
                    a = hr.uniform(0, 2 * math.pi)
                    px, py = x + math.cos(a) * r, y + math.sin(a) * r * 0.9
                    got.append(beam((px, py, 0.5), (x + (px - x) * 0.3, y + (py - y) * 0.3,
                                                    0.45), 0.45, 0.45, _BR_RUST_DK,
                                    outline=False))
            if skip is None or not (skip[0] - r - 2 < x < skip[1] + r + 2):
                parts.extend(got)

    def cracks(x0, x1, count):
        for _ in range(count):
            x = wr.uniform(x0 + 2, x1 - 2)
            y = wr.uniform(-D + 3, D - 3)
            a = wr.uniform(-1.2, 1.2) + (math.pi / 2 if wr.random() < 0.5 else 0.0)
            ln = wr.uniform(4, 9)
            pts = [(x, y)]
            for _s in range(2):
                a += wr.uniform(-0.6, 0.6)
                x2 = pts[-1][0] + math.cos(a) * ln / 2
                y2 = max(-D + 2.5, min(D - 2.5, pts[-1][1] + math.sin(a) * ln / 2))
                pts.append((x2, y2))
            for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
                parts.append(beam((xa, ya, 0.4), (xb, yb, 0.4), 0.5, 0.05, (36, 34, 32),
                                  outline=False))

    def sand_drift(xc, yc, rx, ry, h, tag=""):
        """A low dune of drifted sand on the deck or the bank."""
        k = 7
        prof = [(xc + math.cos(2 * math.pi * j / k) * rx * wr.uniform(0.7, 1.1),
                 yc + math.sin(2 * math.pi * j / k) * ry * wr.uniform(0.7, 1.1))
                for j in range(k)]
        parts.append(prism_z(prof, 0.42, 0.55, mix(_BR_SAND, _BR_SAND2, wr.uniform(0, 0.5)),
                             outline=False, tag=tag))
        parts.append(hull([(px + (xc - px) * 0.35, py + (yc - py) * 0.35, 0.55) for px, py in prof]
                          + [(xc + wr.uniform(-1, 1), yc, 0.55 + h)], _BR_SAND, tag=tag))

    def bank(edge, sgn):
        """A bank at the shore line x = ``edge``; the water lies towards
        ``sgn``: an earth embankment and riprap sloping into the water on
        both sides of the deck, sand drifts on the land end of the deck."""
        inner = edge - sgn * LAND           # where the deck slab and curbs begin
        # a rusty steel expansion joint across the slab's land end
        j0, j1 = sorted((inner, inner + sgn * 2.2))
        parts.append(box_at(j0, -D + 2, 0.25, j1, D - 2, 0.42, _rusty(wr, _BR_STEEL)))
        for side in (-1, 1):
            y_in, y_out = side * (D - 1.0), side * (D + wr.uniform(5.0, 7.0))
            # the earth embankment: ground level inland, down into the water
            parts.append(hull([(edge - sgn * 14, y_in, 0.0), (edge - sgn * 14, y_out, -0.4),
                               (edge - sgn * 4, y_in, -1.0), (edge - sgn * 4, y_out * 1.05, -1.5),
                               (edge + sgn * 3, y_in, WL + 0.5),
                               (edge + sgn * 4, y_out * 0.95, WL - 0.5),
                               (edge - sgn * 14, y_in, -1.5)],
                              mix(_BR_EARTH, _BR_SAND, wr.uniform(0.3, 0.6)), outline=False,
                              tag=BRIDGE_BANK_TAG))
            for _ in range(3 + wt):         # riprap stones at the waterline
                x = edge + sgn * wr.uniform(-3.0, 4.5)
                y = side * wr.uniform(D + 0.5, D + 6.5)
                s = wr.uniform(1.4, 2.4)
                z0 = -1.0 + (WL + 1.0) * max(0.0, min(1.0, (sgn * (x - edge) + 4.0) / 8.0))
                parts.append(hull([(x - s, y - s * 0.8, z0 - 1.5), (x + s, y - s, z0 - 1.5),
                                   (x + s * 0.8, y + s, z0 - 1.5), (x - s, y + s * 0.7, z0 - 1.5),
                                   (x + wr.uniform(-.5, .5), y + wr.uniform(-.5, .5), z0 + s * 0.6)],
                                  mix(_BR_STONE, _BR_EARTH, wr.uniform(0.0, 0.5)),
                                  tag=BRIDGE_BANK_TAG))
        # sand drifted against the slab's land end (on the approach road:
        # the sprite dissolves it towards the box end)
        for _ in range(2 + wt):
            rx = wr.uniform(3.0, 6.0)
            xc = inner - sgn * (rx * 1.15 + wr.uniform(0.0, 4.0))
            yc = wr.uniform(-D + 2.0, D - 2.0)
            sand_drift(xc, yc, rx, wr.uniform(2.5, 4.0), wr.uniform(0.3, 0.9), BRIDGE_LAND_TAG)

    def bank_wall(edge, sgn):
        """The concrete wall at the shore the deck rests on (stained).  On the
        south bank of a N-S deck (the far bank, water towards -x) the wall
        leans back under the deck by more than its projected depth, so its
        land-side face turns away from the viewer and nothing of it shows
        over the bank below the deck end."""
        def wall(xa, xb, zb, zt, y, layer=0):
            x0, x1 = sorted((xa, xb))
            south = sgn < 0 and not horizontal
            if slant is not None:           # (the land lies south of this end)
                south = sgn * slant[0] < 0
            if not south:
                parts.append(box_at(x0, -y, zb, x1, y, zt, _BR_CONC, layer=layer))
                streaks(x0, x1, y + 0.02, zb + 0.5, zt - 0.3, 0.1)
                return
            back = (zt - zb) * HEIGHT_SCALE + 0.6
            if slant is not None:
                back *= -1.42 * sgn
            parts.append(hull([(x0, -y, zt), (x1, -y, zt), (x0, y, zt), (x1, y, zt),
                               (x0 - back, -y, zb), (x1 - back, -y, zb),
                               (x0 - back, y, zb), (x1 - back, y, zb)], _BR_CONC, layer=layer))
        wall(edge - sgn * 8, edge + sgn * 3, WL, -0.8, D + 1)
        if high:                            # a tall wall drops to the far water
            wall(edge - sgn * 2, edge + sgn * 4, WL, -2.5, D, layer=-1)

    def girders(x0, x1):
        if high:                            # a deep steel box girder
            parts.append(box_at(x0, -D + 2, -9.0, x1, D - 2, -3.0, _BR_STEEL, layer=-1))
            return
        parts.append(box_at(x0, -D + 3, -6.0, x1, D - 3, -3.0, _BR_STEEL))

    foam = (190, 196, 176)

    def tall_pier(x):
        """High bridge (section 48): a cap beam under the deck sticking out
        past both edges on two tall columns standing in the water."""
        parts.append(box_at(x - 3, -D - 5, -12.0, x + 3, D + 5, -8.0, _BR_CONC2, layer=-1))
        for y in (-D - 2.5, D + 2.5):
            parts.append(box_at(x - 2.5, y - 2.5, WL - 2, x + 2.5, y + 2.5, -11.5, _BR_CONC,
                                layer=-1))
            if wr.random() < 0.7:           # rust run down from the cap
                parts.append(box_at(x - wr.uniform(0.5, 2.0), y + 2.52, -11.5 - wr.uniform(6, 16),
                                    x + wr.uniform(0.0, 1.0), y + 2.62, -11.6, _BR_RUST_DK,
                                    layer=-1, outline=False))
            parts.append(box_at(x - 3.5, y - 3.5, WL - 2, x + 3.5, y + 3.5, WL + 2.5,
                                mix(_BR_CONC2, (60, 80, 70), 0.5), layer=-1))
            parts.append(box_at(x - 5, y - 5, WL - 0.2, x + 5, y + 5, WL + 0.1, foam,
                                layer=-2))

    def arches(supports):
        """High bridge: a rusty steel arch under each side of the deck
        between neighbouring supports (the water shows through under it)."""
        top = -9.0
        for a, b in zip(supports, supports[1:]):
            foot = WL + 3.0
            segs = 6
            for y in (-D + 3.0, D - 3.0):
                pts = [(a + (b - a) * i / segs, y,
                        foot + (top - foot) * math.sin(math.pi * i / segs))
                       for i in range(segs + 1)]
                for p0, p1 in zip(pts, pts[1:]):
                    parts.append(beam(p0, p1, 2.4, 2.4, _rusty(wr), layer=-1))
                for i in (1, segs - 1):         # spandrel posts up to the girder
                    x, _y, z = pts[i]
                    parts.append(box_at(x - 0.7, y - 0.7, z, x + 0.7, y + 0.7, -9.0,
                                        _BR_STEEL, layer=-1))

    def through_arch(x0, x1, gap=None):
        """High bridge: a rust-red steel arch over each side of the deck from
        shore to shore, hangers down to the curbs (``gap``: a broken stretch
        of a damaged deck, its arch pieces fallen); some hangers are gone."""
        peak = 13.0 + min(9.0, (x1 - x0) / T * 2.0)
        segs = max(6, int((x1 - x0) / 9))
        crown = [(x0 + (x1 - x0) * i / segs, 1.0 + (peak - 1.0) * math.sin(math.pi * i / segs))
                 for i in range(1, segs)]
        for i, (x, z) in enumerate(crown):
            # wind bracing across the deck near the crown (reads from any side)
            if z > 0.72 * peak and i % 2 == (len(crown) // 2) % 2 \
                    and not (gap is not None and gap[0] < x < gap[1]):
                parts.append(beam((x, -D + 1.0, z), (x, D - 1.0, z), 1.8, 1.8, _rusty(wr, _BR_ARCH),
                                  layer=1))
        for y in (-D + 1.0, D - 1.0):
            pts = [(x0 + (x1 - x0) * i / segs, y,
                    1.0 + (peak - 1.0) * math.sin(math.pi * i / segs)) for i in range(segs + 1)]
            for p0, p1 in zip(pts, pts[1:]):
                if gap is not None and gap[0] < (p0[0] + p1[0]) / 2 < gap[1]:
                    continue
                parts.append(beam(p0, p1, 2.6, 2.6, _rusty(wr, _BR_ARCH), layer=1))
            for x, _y, z in pts[1:-1]:
                if gap is not None and gap[0] < x < gap[1]:
                    continue
                if wr.random() < 0.2:           # a hanger rusted through
                    continue
                parts.append(box_at(x - 0.5, y - 0.5, 1.6, x + 0.5, y + 0.5, z, _rusty(wr, _BR_STEEL),
                                    layer=1))

    def pontoon(x):
        """Low bridge (section 48): a squat rusty float just under the deck."""
        parts.append(box_at(x - 6, -D - 2, WL - 1.5, x + 6, D + 2, WL + 2.0, _rusty(wr, _BR_PONTOON)))
        streaks(x - 6, x + 6, D + 2.02, WL + 0.2, WL + 1.9, 0.1)
        parts.append(box_at(x - 5, -D - 1, WL + 2.0, x + 5, D + 1, WL + 2.6,
                            _rusty(wr, _BR_PONTOON_TOP)))
        parts.append(box_at(x - 7.5, -D - 3.5, WL - 0.2, x + 7.5, D + 3.5, WL + 0.1, foam,
                            layer=-1))

    def pier(x, broken=False):
        if broken:      # two shattered column stumps just out of the water
            for y in (-D + 4, D - 4):
                if rng.random() < 0.25:
                    continue
                top = WL + rng.uniform(0.8, 2.6)
                parts.append(hull([(x - 2.5, y - 2.5, WL - 2), (x + 2.5, y - 2.5, WL - 2),
                                   (x + 2.5, y + 2.5, WL - 2), (x - 2.5, y + 2.5, WL - 2),
                                   (x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), top),
                                   (x + rng.uniform(-2, 2), y + rng.uniform(-2, 2), top - 0.8)],
                                  mix(_BR_CONC2, _BR_CHAR, 0.45)))
                parts.append(hull([(x - 3.5, y - 3, WL + 0.1), (x + 3, y - 3.5, WL + 0.1),
                                   (x + 3.5, y + 3, WL + 0.1), (x - 3, y + 3.5, WL + 0.1),
                                   (x, y, WL - 0.2)], (128, 146, 134), layer=-1, outline=False))
            return
        parts.append(box_at(x - 3, -D + 1, WL - 3, x + 3, D - 1, -6.0, _BR_CONC2))
        parts.append(box_at(x - 4, -D, WL - 3, x + 4, D, WL + 0.5,
                            mix(_BR_CONC2, (60, 80, 70), 0.4)))
        parts.append(box_at(x - 5, -D - 1, WL - 0.2, x + 5, D + 1, WL + 0.1, (190, 196, 176),
                            layer=-1))

    def rubble(x0, x1):
        """Debris in the water: concrete lumps, tilted deck slabs, a twisted
        girder and railing lengths sticking out."""
        for _ in range(max(2, int((x1 - x0) / 5))):
            x, y = rng.uniform(x0, x1), rng.uniform(-D - 4, D + 4)
            sz = rng.uniform(2.5, 5.5)
            pts = [(x + rng.uniform(-sz, sz), y + rng.uniform(-sz, sz), WL - 1) for _ in range(4)]
            pts.append((x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), WL + rng.uniform(0.5, 3.0)))
            parts.append(hull(pts, mix(_BR_CONC2, _BR_CHAR, rng.uniform(0.1, 0.5))))
        for _ in range(max(1, int((x1 - x0) / 22))):  # a slab sticking out at an angle
            x, y = rng.uniform(x0 + 4, x1 - 4), rng.uniform(-D + 3, D - 3)
            w2, d2 = rng.uniform(3, 5), rng.uniform(3, 5)
            up = rng.uniform(2.0, 3.5)
            parts.append(hull([(x - w2, y - d2, WL - 1), (x + w2, y - d2, WL - 1),
                               (x - w2, y + d2, WL - 1), (x + w2, y + d2, WL - 1),
                               (x + w2, y - d2, WL + up), (x + w2, y + d2, WL + up - 0.6),
                               (x + w2 - 1.2, y - d2, WL + up), (x + w2 - 1.2, y + d2, WL + up - 0.6)],
                              mix(_BR_ASPH, _BR_CHAR, 0.3)))
        for _ in range(2):                  # twisted steel in the water
            x, y = rng.uniform(x0, x1), rng.uniform(-D, D)
            a = rng.uniform(0, math.pi)
            ln = rng.uniform(6, 10)
            parts.append(beam((x, y, WL - 0.5), (x + math.cos(a) * ln, y + math.sin(a) * ln * 0.5,
                                                 WL + rng.uniform(1.0, 3.0)),
                              1.4, 1.0, _rusty(rng)))

    def stub_end(x, sgn):
        """Jagged broken end of a deck stub at x, pointing along sgn: the
        slab breaks off, bent girders and rebar stick out over the gap, a
        torn railing hangs down to the water."""
        parts.append(hull([(x, -D, -3), (x, D, -3), (x, -D, 0), (x, D, 0),
                           (x + sgn * rng.uniform(4, 7), rng.uniform(-D + 2, -2), -6),
                           (x + sgn * rng.uniform(3, 6), rng.uniform(2, D - 2), -5)],
                          _BR_CONC2))
        for y in (-D + 3.0, D - 3.0):       # girders bent down towards the water
            if rng.random() < 0.15:
                continue
            mid = (x + sgn * rng.uniform(5, 8), y + rng.uniform(-2.0, 2.0), -3.0)
            tip = (mid[0] + sgn * rng.uniform(4, 7), mid[1] + rng.uniform(-4, 4),
                   WL + rng.uniform(-0.5, 1.0))
            parts.append(beam((x - sgn * 1.0, y, -2.5), mid, 2.6, 2.0, _rusty(rng, _BR_RUST)))
            parts.append(beam(mid, tip, 2.4, 1.8, _rusty(rng, _BR_RUST)))
        for _ in range(3 + wt * 2):         # rebar out of the broken edge
            y = rng.uniform(-D + 2, D - 2)
            parts.append(beam((x - sgn * 0.5, y, rng.uniform(-2.0, -0.5)),
                              (x + sgn * rng.uniform(2.5, 5.0), y + rng.uniform(-2, 2),
                               rng.uniform(-3.5, 1.2)), 0.5, 0.5, _BR_RUST_DK, outline=False))
        y = rng.choice((-1, 1)) * (D - 1.0)  # a railing length torn down
        parts.append(beam((x - sgn * 2.0, y, 4.2), (x + sgn * rng.uniform(1.5, 3.5), y,
                                                     WL + 1.0), 1.0, 1.0, _rusty(rng)))

    piers = [ws + T * k for k in range(1, n)]
    bank(ws, 1)
    bank(we, -1)
    bank_wall(ws, 1)
    bank_wall(we, -1)

    gap = None

    def standing_supports():
        if high:
            arches([ws + 2] + piers + [we - 2])
            through_arch(ws - 4, we + 4, gap)
            for p in piers:
                tall_pier(p)
        else:
            for p in piers:
                pontoon(p)

    def wear(x0, x1, extra=0, skip=None):
        """Cosmetic wear of a standing deck over the water ``x0..x1``
        (``skip``: the broken stretch of a damaged deck)."""
        holes(x0, x1, min(4, 1 + n // 2), skip)
        if extra:                           # fresh shell holes
            holes(x0, x1, extra + n // 2, skip, rng)
        cracks(x0, x1, 2 + n + extra)
        for _ in range(1 + n // 2):         # sand blown against the curbs
            sand_drift(wr.uniform(x0 + 4, x1 - 4), wr.choice((-1, 1)) * (D - 4.0),
                       wr.uniform(3.0, 6.0), 1.6, wr.uniform(0.2, 0.5))

    def sagging_edge(x0, x1):
        """A curb piece broken off and hanging over the side."""
        x = wr.uniform(x0 + 4, x1 - 8)
        sgn = wr.choice((-1, 1))
        y0 = sgn * (D - 2.0)
        parts.append(hull([(x, y0, -0.2), (x + 5, y0, -0.2), (x, y0, 1.0), (x + 5, y0, 1.0),
                           (x + 0.5, y0 + sgn * 3.0, -3.0), (x + 4.5, y0 + sgn * 3.0, -2.2)],
                          mix(_BR_CONC, _BR_CONC2, 0.5)))

    land_lo, land_hi = ws - LAND, we + LAND
    if slant is not None:                   # the asphalt darkens towards the road it meets
        for x, s in ((land_lo, 1), (land_hi, -1)):
            for i in range(7):
                x0, x1 = sorted((x + s * i * 4, x + s * (i * 4 + 4)))
                parts.append(box_at(x0, -D + 2, 0.25, x1, D - 2, 0.27,
                                    mix(_BR_ASPH, (0, 0, 0), 0.40 * (1.0 - i / 7.0)), outline=False))
    if state == "intact":
        deck(land_lo, land_hi)
        girders(ws - 2, we + 2)
        rail(land_lo + 4, land_hi - 4)
        standing_supports()
        wear(ws, we)
        if n >= 2:
            sagging_edge(ws, we)
    elif state == "damaged":
        mid = (ws + we) / 2 + rng.uniform(-0.25, 0.25) * max(0, n - 2) * T
        hw = min(9.0, (we - ws) / 2 - 2)
        deck(land_lo, mid - hw)
        deck(mid + hw, land_hi)
        deck(mid - hw, mid + hw, sag=2.4, broken=True)
        girders(ws - 2, we + 2)
        g2 = ws + rng.uniform(0.15, 0.7) * (we - ws)
        rail(land_lo + 4, land_hi - 4, gaps=((mid - hw - 5, mid + hw + 1), (g2, g2 + 7)))
        gap = (mid - hw - 3, mid + hw + 3)
        standing_supports()
        wear(ws, we, 2, skip=(mid - hw, mid + hw))
        sagging_edge(ws, we)
        for _ in range(3 + n):              # scorched, broken asphalt
            x = rng.uniform(ws + 4, we - 4)
            y = rng.uniform(-D + 4, D - 4)
            r = rng.uniform(2.5, 4.5)
            if mid - hw - r < x < mid + hw + r:
                continue
            parts.append(box_at(x - r, y - r * 0.9, 0.62, x + r, y + r * 0.9, 0.66,
                                mix(_BR_CHAR, _BR_ASPH, rng.uniform(0.0, 0.3)), outline=False))
        for _ in range(2):                  # chunks knocked off onto the deck
            x = rng.uniform(ws + 4, we - 4)
            y = rng.uniform(-D + 4, D - 4)
            if mid - hw - 3 < x < mid + hw + 3:
                continue
            parts.append(hull([(x - 2, y - 2, 0.7), (x + 2, y - 1, 0.7), (x, y + 2, 0.7),
                               (x, y, 2.4)], _BR_CONC2))
    else:   # destroyed and the rebuild stages: stubs on both banks
        k = 0 if state == "destroyed" else int(state[-1])
        reach = max(9.0, (we - ws) * 0.22)  # the stubs (the same in every fallen look)
        a0, b0 = ws + wr.uniform(9.0, reach), we - wr.uniform(9.0, reach)
        if a0 > b0:
            a0 = b0 = (ws + we) / 2
        half = (b0 - a0) / 2.0
        a, b = a0 + half * k / 4.0, b0 - half * k / 4.0
        deck(land_lo, a0)
        deck(b0, land_hi)
        rail(land_lo + 4, a0 - 3)
        rail(b0 + 3, land_hi - 4)
        if k:
            # new deck (bare concrete, no lanes yet) on steel scaffolding
            for x0, x1 in ((a0, a), (b, b0)):
                if x1 - x0 < 0.5:
                    continue
                parts.append(box_at(x0, -D, -3.0, x1, D, -0.2, mix(_BR_CONC, _BR_CONC2, 0.3)))
                x = x0 + 3
                while x < x1 - 1:
                    for y in (-D + 2, D - 2):
                        parts.append(box_at(x - 0.6, y - 0.6, WL - 1, x + 0.6, y + 0.6, -3.0,
                                            _BR_STEEL))
                    parts.append(box_at(x - 0.5, -D + 2, -5.0, x + 0.5, D - 2, -4.0, _BR_STEEL))
                    x += 8
                # hazard rails along the open edges
                for y in (-D + 1, D - 1):
                    parts.append(box_at(x0, y - 0.5, 2.5, x1, y + 0.5, 3.3, _BR_HAZARD))
            for x in (a, b):
                parts.append(box_at(x - 1, -D, -3.0, x + 1, D, 0.2, _BR_HAZARD))
        else:
            stub_end(a, 1)
            stub_end(b, -1)
        for p in piers:
            pier(p, broken=not (a0 <= p <= a or b <= p <= b0) or k == 0)
        if k < 3:
            rubble(ws + 4, we - 4)
    m = Model(parts)
    if slant is not None:
        angle, s0, s1 = slant
        if abs(s1 - s0) * D > 0.8 * (we - ws):      # (too short to turn its ends apart)
            s0 = s1 = 0

        def shift(x, y):
            f = max(0.0, min(1.0, (x - ws) / (we - ws)))
            return x + y * (s0 + (s1 - s0) * f)
        if s0 or s1:
            m = Model([p._with_verts([(shift(x, y), y, z) for x, y, z in p.verts]) for p in m.parts])
        m = m.move(-L / 2.0, 0).rot_z(math.radians(angle))
    elif horizontal:
        m = m.move(0, wt * T / 2.0)
    else:
        m = m.rot_z(math.pi / 2).move(wt * T / 2.0, 0)
    _bridge_cache[key] = m
    return m


def _concrete_wall(f, P):
    m = wall_model(f, WALL_EW, "complete")
    extra = dict(construct=wall_model(f, WALL_EW, "construct"),
                 damaged=wall_model(f, WALL_EW, "damaged"))
    return m, None, None, [], 15.0, extra


def _sea_wall(f, P):
    """Concrete Sea Wall (section 69): concrete blocks on a rubble foot in the water."""
    m = wall_model(f, WALL_EW, "complete", sea=True)
    extra = dict(construct=wall_model(f, WALL_EW, "construct", sea=True),
                 damaged=wall_model(f, WALL_EW, "damaged", sea=True))
    return m, None, None, [], 12.0, extra


def _oil_reservoir(f, P):
    """Two upright oil tanks on a bund (2 x 1 tiles), light plating."""
    m = Model()
    shell = P.metal if f == "coalition" else P.metal2
    m.add(box_at(1, 1, 0, 63, 31, 1.5, P.concrete2))
    for cx in (18, 46):
        for part in _banded_cylinder(cx, 16, 1.5, 11.0, [(3.0, shell, False), (2.4, (0, 0, 0), True),
                                                         (6.6, shell, False)], n=14):
            m.add(part)
        m.add(cylinder(11.6, 0.8, 14, P.concrete2, x=cx, y=16, z=13.5))
        m.add(dome(10.6, 3.2, 14, 3, shell, x=cx, y=16, z=14.3))               # domed roof
        m.add(cylinder(2.2, 2.0, 8, P.metal, x=cx, y=16, z=17.3))
        m.add(cylinder(11.4, 0.5, 14, P.hazard, x=cx, y=16, z=1.5))            # hazard foot band
        m.add(box_at(cx - 3, 3.0, 1.5, cx + 3, 5.0, 5.0, P.dark))              # inlet valve housing
        m.add(cylinder(1.4, 1.0, 8, (170, 40, 30), x=cx, y=4.0, z=5.0))        # red valve wheel
        m.add(box_at(cx + 7, 26, 1.5, cx + 9, 28, 12.5, P.hazard))        # ladder rail
    m.add(beam((18, 16, 4.0), (46, 16, 4.0), 1.6, 1.6, P.dark))              # pipe between
    m.add(beam((18, 16, 14.2), (46, 16, 14.2), 1.0, 0.5, P.metal))           # roof catwalk
    m.add(beam((18, 26, 3.0), (46, 26, 3.0), 1.1, 1.1, P.dark))              # lower manifold
    m.add(box_at(30, 20, 1.5, 34, 28, 3.0, P.dark))                          # pipe saddle
    m.add(box_at(1, 1, 1.5, 63, 2.5, 3.2, P.concrete))                       # bund wall (front)
    m.add(box_at(1, 29.5, 1.5, 63, 31, 3.2, P.concrete))
    m.add(box_at(27, 5, 1.5, 37, 9, 4.5, P.metal))                           # pump box
    return m, None, None, [], 16.0, {}


def _science_center(f, P):
    m = Model()
    if f == "coalition":
        m.add(box_at(2, 2, 0, 94, 94, 1.5, P.concrete2))
        # main laboratory block with a glazed front
        m.add(box_at(8, 42, 1.5, 60, 86, 17, P.concrete))
        m.add(box_at(7, 41, 17, 61, 87, 18.4, P.roof, tag="roof"))
        m.add(box_at(8.4, 42.4, 1.5, 59.6, 85.6, 4.0, P.main))             # olive plinth
        m.add(box_at(20, 86, 0.0, 42, 94, 0.6, P.concrete3))                # front path
        m.add(box_at(10, 86, 6.5, 58, 86.6, 12.5, P.glass, shine=0.9))
        for x in (22, 34, 46):
            m.add(box_at(x, 86, 6.5, x + 0.8, 86.8, 12.5, P.concrete2))
        m.add(box_at(26, 86, 1.5, 36, 86.8, 6.0, P.metal))                # door
        m.add(box_at(24, 86, 13.5, 38, 91, 14.6, P.concrete2))              # canopy
        m.add(box_at(7, 86.6, 14.8, 61, 87.2, 16.6, (0, 0, 0), team=True))
        for i in range(5):
            m.add(box_at(25 + i * 2.6, 91.0, 0.2, 26.4 + i * 2.6, 93.0, 1.6, P.hazard))
        # roof: small observatory dome + cooling units + panels
        m.add(cylinder(7.5, 2.0, 12, P.concrete2, x=21, y=55, z=18.4))
        m.add(dome(7.2, 6.4, 12, 3, P.white, x=21, y=55, z=20.4))
        m.add(beam((21, 49.5, 26.6), (21, 60.5, 26.6), 2.0, 0.4, P.metal))
        for x in (38, 49):
            m.add(box_at(x, 46, 18.4, x + 9, 56, 22.4, P.metal))
            m.add(cylinder(3.4, 0.6, 10, P.dark, x=x + 4.5, y=51, z=22.4))
            m.add(cylinder(0.6, 0.9, 6, P.metal2, x=x + 4.5, y=51, z=22.4))
        for x in (36, 44, 52):
            m.add(beam((x, 64, 19.0), (x + 6, 64, 22.0), 14.0, 0.4, (52, 66, 92), shine=0.6))
            m.add(beam((x + 3, 57.2, 19.2), (x + 3, 57.2, 20.4), 0.5, 0.5, P.metal))
        # research dome (big, with an observation slit) behind the lab
        m.add(cylinder(15.0, 12.0, 16, P.concrete, x=72, y=30, z=1.5))
        m.add(cylinder(15.6, 1.2, 16, P.concrete2, x=72, y=30, z=13.5))
        m.add(dome(14.6, 13.0, 16, 4, P.white, x=72, y=30, z=14.7))
        m.add(beam((63.5, 32.0, 24.5), (80.0, 32.0, 24.5), 3.0, 1.0, P.dark))
        m.add(box_at(56.6, 22, 2, 57.2, 38, 11, (0, 0, 0), team=True))
        m.add(cylinder(15.3, 1.6, 16, P.main, x=72, y=30, z=1.5))
        m.add(box_at(66, 44.5, 1.5, 78, 45.4, 9.0, P.metal))               # dome door
        # glass-roofed lab wing (greenhouse) on the east side
        m.add(box_at(66, 56, 1.5, 90, 88, 7.0, P.concrete))
        m.add(hull([(66, 56, 7.0), (90, 56, 7.0), (66, 88, 7.0), (90, 88, 7.0),
                    (66, 56, 15.0), (90, 56, 15.0)], P.glass, shine=1.0))
        for x in (72, 78, 84):
            m.add(beam((x, 56, 15.0), (x, 88, 7.0), 0.6, 0.6, P.white))
        # walkway between the dome and the lab, gas tanks, flag
        m.add(box_at(58, 44, 8, 66, 50, 12, P.concrete2))
        for x, y in ((86, 12), (86, 22)):
            m.add(cylinder(3.4, 12, 10, P.white, x=x, y=y, z=1.5))
            m.add(dome(3.4, 2.0, 10, 2, P.white, x=x, y=y, z=13.5))
            m.add(cylinder(3.5, 1.2, 10, (0, 0, 0), x=x, y=y, z=9.0, team=True))
        m.add(cyl_between((82.6, 17, 6.0), (78.0, 22.0, 6.0), 0.8, 6, P.metal))
        m.add(_flag(12, 34, 1.5, 22, P, (8, 5)))
        # antenna tower (the spinner on top turns while powered)
        cx, cy, H = 40.0, 20.0, 30.0
        for x, y in ((35.0, 15.0), (45.0, 15.0), (45.0, 25.0), (35.0, 25.0)):
            m.add(beam((x, y, 1.5), (cx + (x - cx) * 0.3, cy + (y - cy) * 0.3, H), 1.0, 1.0,
                       P.metal))
        for lvl in (0.33, 0.66):
            z = 1.5 + (H - 1.5) * lvl
            k = 1.0 - 0.7 * lvl
            q = [(cx - 5 * k, cy - 5 * k), (cx + 5 * k, cy - 5 * k), (cx + 5 * k, cy + 5 * k),
                 (cx - 5 * k, cy + 5 * k)]
            for i in range(4):
                m.add(beam((q[i][0], q[i][1], z), (q[(i + 1) % 4][0], q[(i + 1) % 4][1], z),
                           0.6, 0.6, P.metal2))
        m.add(box_at(cx - 2.2, cy - 2.2, H, cx + 2.2, cy + 2.2, H + 1.2, P.main))
        m.add(box(1.2, 1.2, 1.0, P.red, x=12, y=86, z=17, emissive=True, fragile=True))
        spinner = Model()
        zs = H + 1.2
        spinner.add(cylinder(0.8, 2.0, 6, P.gun, z=zs))
        spinner.add(_dish(5.0, P.white, (180, 184, 182), P.gun).rot_y(-1.1).move(0.6, 0, zs + 3.0))
        spinner.add(box_at(-2.8, -1.0, zs + 1.0, -1.2, 1.0, zs + 3.0, (0, 0, 0), team=True))
        return m, None, None, [(53.5, 51.0, 23.5, "steam"), (42.5, 51.0, 23.5, "steam")], \
            44.0, dict(spinner=spinner, spinner_mount=(cx, cy))
    # raiders "tinker lab": tin shed, a dome made of a cut fuel tank, a tesla
    # coil, glowing vats and junk antennas
    m.add(box_at(2, 2, 0, 94, 94, 1.2, P.concrete3))
    m.add(box_at(6, 46, 1.2, 56, 86, 15.0, P.wood))
    m.add(box_at(5.6, 52, 3.0, 6.0, 80, 12.0, P.plate))
    m.add(prism_x([(44.0, 15.0), (88.0, 15.0), (88.0, 16.2), (44.0, 21.0)], 4.0, 58.0, P.rust))
    for i, x in enumerate(range(7, 56, 6)):
        m.add(prism_x([(44.0, 21.0), (88.0, 16.2), (88.0, 16.5), (44.0, 21.3)], x, x + 1.0,
                      P.rust2 if i % 2 else P.rust3))
    m.add(prism_x([(54.0, 20.1), (74.0, 17.9), (74.0, 18.2), (54.0, 20.4)], 12.0, 30.0,
                  (0, 0, 0), team=True))
    m.add(prism_x([(62.0, 19.2), (80.0, 17.2), (80.0, 17.5), (62.0, 19.5)], 36.0, 48.0, P.blue))
    m.add(box_at(14, 86, 1.2, 24, 86.6, 11.0, P.dark))                    # door
    m.add(box_at(30, 86, 5.0, 50, 86.6, 10.0, P.glass, shine=0.5))
    m.add(box_at(4, 86.6, 11.6, 58, 87.2, 13.4, (0, 0, 0), team=True))
    m.add(_skull(19, 87.0, 11.4, 4.0, P))
    # the dome: half of an old fuel tank with patch plates and a hatch
    m.add(cylinder(15.0, 4.0, 14, P.metal, x=72, y=30, z=1.2))
    m.add(dome(15.0, 15.0, 14, 4, P.rust, x=72, y=30, z=5.2))
    for a, col in ((0.4, P.plate), (2.2, P.blue), (3.9, P.rust3)):
        x, y = 72 + 9.0 * math.cos(a), 30 + 9.0 * math.sin(a)
        m.add(box(6.0, 6.0, 1.0, col, x=x, y=y, z=14.6).rot_y(0.0))
    m.add(box_at(66, 44.0, 1.2, 78, 45.0, 10.0, P.dark))
    m.add(cyl_between((72, 30, 20.2), (80, 26, 30.0), 1.2, 6, P.gun))           # telescope
    m.add(cyl_between((80, 26, 30.0), (82, 25, 32.0), 1.8, 8, P.metal2))
    # tesla coil tower
    tx, ty = 18.0, 20.0
    m.add(box_at(tx - 6, ty - 6, 1.2, tx + 6, ty + 6, 4.0, P.metal))
    m.add(_banded_cylinder(tx, ty, 4.0, 3.2, [(3.0, (150, 96, 52), False),
                                              (1.0, P.gun, False),
                                              (3.0, (150, 96, 52), False),
                                              (1.0, P.gun, False),
                                              (3.0, (150, 96, 52), False),
                                              (1.0, (0, 0, 0), True),
                                              (3.0, (150, 96, 52), False)], 10))
    m.add(cylinder(1.0, 6.0, 6, P.metal2, x=tx, y=ty, z=19.0))
    m.add(dome(4.4, 2.6, 10, 2, P.metal2, x=tx, y=ty, z=25.0).rot_x(math.pi, ty, 25.0))
    m.add(dome(4.4, 2.6, 10, 2, P.metal2, x=tx, y=ty, z=25.0))
    m.add(dome(1.6, 1.4, 8, 2, (170, 220, 255), x=tx, y=ty, z=27.6, emissive=True))
    # glowing vats + pipes
    for x, y in ((44.0, 18.0), (54.0, 26.0)):
        m.add(cylinder(4.0, 8.0, 10, P.metal, x=x, y=y, z=1.2))
        m.add(cylinder(3.6, 0.4, 10, (120, 255, 110), x=x, y=y, z=9.2, emissive=True))
        m.add(cylinder(4.2, 0.8, 10, P.rust2, x=x, y=y, z=4.0))
    m.add(cyl_between((48.0, 18.0, 6.0), (58.0, 30.0, 6.0), 0.8, 6, P.gun))
    m.add(cyl_between((25.0, 22.0, 3.0), (40.0, 18.0, 3.0), 0.6, 6, P.black))
    # junk antenna on the shed roof (the spinner: a turning propeller vane)
    m.add(cylinder(0.7, 12.0, 6, P.rust2, x=46.0, y=60.0, z=18.0))
    m.add(_barrel(86, 86, 1.2, P, P.blue), _barrel(88, 78, 1.2, P), _crate(84, 64, 1.2, 6, P))
    m.add(_barrel(10, 40, 1.2, P, P.olive))
    m.add(_flag(56, 46, 15.0, 14, P, (7, 4)))
    spinner = Model()
    zs = 30.0
    spinner.add(cylinder(0.9, 1.4, 6, P.gun, z=zs))
    for a in (0.0, 2 * math.pi / 3, 4 * math.pi / 3):
        ex, ey = 5.4 * math.cos(a), 5.4 * math.sin(a)
        spinner.add(beam((0.0, 0.0, zs + 0.8), (ex, ey, zs + 0.8), 0.4, 0.4, P.metal2))
        spinner.add(dome(1.3, 1.2, 6, 2, P.rust3, x=ex, y=ey, z=zs + 0.2))
    spinner.add(box_at(-1.2, -0.4, zs + 1.4, 1.2, 0.4, zs + 3.0, (0, 0, 0), team=True))
    return m, None, None, [(18.0, 20.0, 29.0, "spark"), (70.0, 30.0, 21.0, "smoke")], 40.0, \
        dict(spinner=spinner, spinner_mount=(46.0, 60.0))


# -- faction update: cruise missile launcher (Coalition) ----------------------

#: erector pitch (radians up from lying flat) per overlay stage of the
#: launcher: "idle" (no missile), "load0".."load4" (the missile on the
#: erector, raised further as it loads) and "ready" (upright, doors open)
LAUNCHER_STAGES = {"idle": 0.0, "load0": 0.0, "load1": 0.3, "load2": 0.6, "load3": 0.9,
                   "load4": 1.2, "ready": math.pi / 2,
                   # after a launch the empty erector stays up, then sinks (section 112)
                   "fired": math.pi / 2, "lower2": 1.05, "lower1": 0.5}


def launcher_stage(state: str, progress: float) -> str:
    """Overlay stage of a missile launcher from its ``missile_state`` /
    ``missile_progress``: the erector rises while the missile loads."""
    if state == "ready":
        return "ready"
    if state == "loading":
        return "load%d" % max(0, min(4, int(progress * 5.0)))
    return "idle"


#: hinge of the erector in footprint coordinates (it lies along -x from here)
LAUNCHER_HINGE = (50.0, 38.0, 4.0)
#: length of the missile on the erector
MISSILE_LENGTH = 33.0


def _cruise_missile(P, coal: bool) -> Model:
    """A cruise missile lying along -x (nozzle at x=0, nose at -length),
    axis at height 0."""
    m = Model()
    L = MISSILE_LENGTH
    r = 2.2
    body = P.white if coal else P.metal2
    m.add(cyl_between((-1.0, 0, 0), (0.6, 0, 0), r * 0.7, 8, P.gun, r1=r * 0.85))   # nozzle
    m.add(cyl_between((-L * 0.8, 0, 0), (-1.0, 0, 0), r, 10, body))
    m.add(cyl_between((-L * 0.8, 0, 0), (-L, 0, 0), r, 10, P.gun if coal else P.rust, r1=0.3))
    m.add(cyl_between((-L * 0.62, 0, 0), (-L * 0.56, 0, 0), r + 0.08, 10, (0, 0, 0),
                      team=True))
    m.add(cyl_between((-L * 0.3, 0, 0), (-L * 0.27, 0, 0), r + 0.06, 10, P.hazard))
    for a in (0.785, 2.356, 3.927, 5.498):                 # tail fins
        c, s_ = math.cos(a), math.sin(a)
        m.add(beam((-1.2, c * r, s_ * r), (-3.4, c * (r + 2.6), s_ * (r + 2.6)), 0.3, 2.6,
                   P.gun, double=True))
    for side in (-1, 1):                                   # folded wings
        m.add(beam((-L * 0.42, side * r, 0.0), (-L * 0.5, side * (r + 3.6), 0.0), 2.4, 0.3,
                   body))
    return m


def _launcher_overlay(P, coal: bool, stage: str) -> Model:
    """Erector (+ missile) and the pit doors of a launcher in ``stage``, in
    footprint coordinates (drawn over the building sprite)."""
    hx, hy, hz = LAUNCHER_HINGE
    frame = P.main if coal else P.rust
    e = Model()
    for y in (-4.2, 4.2):                                  # rails
        e.add(beam((0.0, y, 0.6), (-36.0, y, 0.6), 1.4, 1.8, frame))
    for x in (-2.0, -12.0, -22.0, -32.0):                  # cross members + saddles
        e.add(beam((x, -4.2, 0.6), (x, 4.2, 0.6), 1.0, 1.2, P.gun))
        e.add(box_at(x - 0.8, -2.6, 1.2, x + 0.8, 2.6, 2.0, P.dark))
    e.add(box_at(-36.8, -5.0, 0.0, -35.2, 5.0, 2.2, P.hazard))        # end plate
    e.add(box_at(-1.0, -4.9, -0.4, 1.0, 4.9, 2.6, P.gun))             # hinge block
    if stage.startswith("load") or stage == "ready":
        e.add(_cruise_missile(P, coal).move(-1.2, 0.0, 4.4))
    if stage == "ready":
        for y in (-4.6, 4.6):
            e.add(box(0.9, 0.9, 0.9, (255, 60, 40), x=-35.6, y=y, z=1.6, emissive=True))
    pitch = LAUNCHER_STAGES.get(stage, 0.0)
    out = Model()
    out.add(e.rot_y(-pitch).move(hx, hy, hz))
    # hydraulic rams from the pad to the erector (only while raised)
    if pitch > 0.05:
        c, s_ = math.cos(pitch), math.sin(pitch)
        for y in (hy - 2.4, hy + 2.4):
            out.add(cyl_between((hx - 12.0, y, 1.6), (hx - 14.0 * c, y, hz + 14.0 * s_ + 0.6),
                                0.9, 6, P.metal2))
    # pit doors in front of the hinge: closed until the missile stands up
    door = P.concrete3 if coal else P.rust2
    x0, x1 = hx - 1.0, hx + 9.6
    if stage in ("ready", "fired"):
        for y0, y1 in ((hy - 6.6, hy - 5.8), (hy + 5.8, hy + 6.6)):
            out.add(box_at(x0, y0, 1.4, x1, y1, 8.4, door))
    else:
        out.add(box_at(x0, hy - 5.6, 1.4, x1, hy - 0.1, 2.0, door))
        out.add(box_at(x0, hy + 0.1, 1.4, x1, hy + 5.6, 2.0, door))
        out.add(box_at(hx + 3.8, hy - 5.6, 2.0, hx + 4.6, hy + 5.6, 2.2, P.hazard))
    return out


def _missile_launcher(f, P):
    """2x2 launch pad: control bunker (back left), propellant tanks (back
    right), a flame pit with doors and the erector (an overlay: it rises with
    the missile, see ``LAUNCHER_STAGES``)."""
    coal = f == "coalition"
    m = Model()
    hx, hy, _hz = LAUNCHER_HINGE
    m.add(box_at(1, 1, 0, 63, 63, 1.2, P.concrete2 if coal else P.concrete3, layer=-1))
    for i in range(7):                                     # hazard stripes, front edge
        m.add(box_at(4 + i * 8, 59.5, 1.2, 8 + i * 8, 62.0, 1.5, P.hazard if i % 2 else P.black))
    # flame pit (dark) + its rim under the doors
    m.add(box_at(hx - 1.2, hy - 6.0, 1.2, hx + 9.8, hy + 6.0, 1.3, (26, 24, 22)))
    m.add(box_at(hx - 2.0, hy - 7.0, 1.2, hx + 10.6, hy - 6.0, 1.9, P.metal))
    m.add(box_at(hx - 2.0, hy + 6.0, 1.2, hx + 10.6, hy + 7.0, 1.9, P.metal))
    # trestles the lying erector rests on + the hinge mount
    for x in (hx - 14.0, hx - 30.0):
        m.add(box_at(x - 1.0, hy - 5.0, 1.2, x + 1.0, hy + 5.0, 4.0, P.gun))
    m.add(box_at(hx - 1.5, hy - 6.0, 1.2, hx + 1.5, hy + 6.0, 3.6, P.metal))
    # control bunker with a sloped armour front, door, dish and a team stripe
    bunker = P.concrete if coal else P.rust
    m.add(box_at(4, 4, 1.2, 28, 18, 11.0, bunker))
    m.add(prism_x([(18.0, 1.2), (23.0, 1.2), (18.0, 8.0)], 4, 28, bunker))
    m.add(box_at(3.5, 3.5, 11.0, 28.5, 18.5, 12.2, P.concrete2 if coal else P.rust2, tag="roof"))
    m.add(box_at(3.5, 18.3, 9.4, 28.5, 18.8, 11.0, (0, 0, 0), team=True))
    m.add(box_at(7, 20.5, 1.2, 12, 22.5, 5.0, P.dark))                     # door
    m.add(box_at(14, 18.3, 6.0, 26, 18.6, 8.0, P.glass, shine=0.8))
    m.add(cylinder(0.35, 12, 4, P.metal2, x=6, y=6, z=12.2, fragile=True))
    m.add(box(1.0, 1.0, 1.0, P.red, x=6, y=6, z=24.2, emissive=True, fragile=True))
    m.add(_dish(3.2, P.metal2, P.white, P.gun).rot_y(-0.7).move(20, 10, 12.4))
    # propellant tanks (back right) with their hoses to the pit: upright and squat, so
    # that nobody takes them for missiles lying on the pad (section 112)
    tank = P.main if coal else P.metal
    m.add(box_at(33, 3.0, 1.2, 62.5, 23.0, 2.4, P.gun))
    for x, y in ((40.5, 8.5), (54.5, 8.5), (40.5, 18.0), (54.5, 18.0)):
        m.add(cylinder(4.3, 6.0, 12, tank, x=x, y=y, z=2.4))
        m.add(cylinder(4.4, 1.0, 12, P.hazard, x=x, y=y, z=5.4, outline=False))
        m.add(dome(4.3, 1.8, 12, 2, tank, x=x, y=y, z=8.4))
        m.add(cylinder(0.9, 0.8, 6, P.metal2, x=x, y=y, z=10.0, outline=False))
    m.add(cyl_between((40.5, 13.2, 9.0), (54.5, 13.2, 9.0), 0.6, 6, P.metal2))
    m.add(cyl_between((58.0, 23.0, 3.0), (hx + 6.0, hy - 7.0, 1.8), 0.7, 6, P.black))
    m.add(cyl_between((40.0, 23.0, 3.0), (hx - 14.0, hy - 5.0, 3.0), 0.7, 6, P.black))
    # spare missile crate (front left) and a floodlight mast
    m.add(box_at(5, 46, 1.2, 33, 54, 6.2, P.main2 if coal else P.plate))
    m.add(box_at(18.4, 46, 6.2, 19.6, 54, 6.5, P.hazard))
    m.add(box_at(5.2, 54.0, 3.0, 32.8, 54.2, 4.0, (0, 0, 0), team=True))
    m.add(cylinder(0.5, 16, 4, P.metal2, x=40, y=56, z=1.2, fragile=True))
    m.add(box_at(38.4, 55.0, 17.2, 41.6, 57.0, 19.0, P.light, emissive=True, fragile=True))
    overlays = {st: _launcher_overlay(P, coal, st) for st in LAUNCHER_STAGES}
    return m, None, None, [(60.0, 13.5, 11.0, "steam")], 30.0, dict(overlays=overlays)

def _norm_building(res):
    """Normalise builder results to (model, turret, mount, emitters, height, extras)."""
    if len(res) == 4:      # (model, turret, emitters, height) -> no mount
        m, t, em, h = res
        return m, t, None, em, h, {}
    if len(res) == 5:
        return tuple(res) + ({},)
    return res


def _garrison(floors: int, size: Optional[Tuple[int, int]] = None):
    """A fortified ruin that infantry can occupy (neutral sites, section 22):
    concrete shell with firing slits, sandbags, a parapet and a team banner.
    ``size``: footprint (default by ``floors``; placeholder looks of the
    old-world landmarks, section 46, until they get their own models)."""
    def build(f, P):
        w, h = size or {1: (2, 2), 2: (3, 2), 3: (3, 3)}[floors]
        W, H = 32.0 * w, 32.0 * h
        wall = mix(P.concrete, P.dark, 0.18)
        m = Model()
        m.add(box_at(1, 1, 0, W - 1, H - 1, 1.2, P.concrete3))
        z = 1.2
        for fl in range(floors):
            z1 = z + 15.0
            m.add(box_at(5, 5, z, W - 5, H - 5, z1, wall))
            # firing slits: front and right faces
            n = max(2, w * 2 - 1)
            for i in range(n):
                x = 8 + i * (W - 16) / n
                m.add(box_at(x, H - 5.4, z + 6.0, x + 4.0, H - 4.6, z + 10.5, (14, 14, 12)))
            for j in range(max(1, h * 2 - 2)):
                y = 9 + j * (H - 18) / max(1, h * 2 - 2)
                m.add(box_at(W - 5.4, y, z + 6.0, W - 4.6, y + 4.0, z + 10.5, (14, 14, 12)))
            # a band of exposed rebar-grey where the shell is cracked
            m.add(box_at(5, 5, z1 - 1.0, W - 5, H - 5, z1, P.concrete2))
            z = z1
        m.add(box_at(3, 3, z, W - 3, H - 3, z + 1.6, mix(P.concrete2, P.roof, 0.4), tag="roof"))
        m.add(box_at(3, 3, z + 1.6, W - 3, 5, z + 4.0, P.concrete2))      # parapet
        m.add(box_at(3, H - 5, z + 1.6, W - 3, H - 3, z + 4.0, P.concrete2))
        # sandbagged roof edge, hatch and aerial: reads as a fortified position from above
        sandr = mix(P.khaki, P.cloth, 0.4)
        for i in range(int((W - 6) // 7)):
            m.add(box_at(4 + i * 7, 4, z + 4.0, 10 + i * 7, 8, z + 7.0, sandr))
            m.add(box_at(4 + i * 7, H - 8, z + 4.0, 10 + i * 7, H - 4, z + 7.0, sandr))
        for j in range(int((H - 6) // 7)):
            m.add(box_at(4, 4 + j * 7, z + 4.0, 8, 10 + j * 7, z + 7.0, sandr))
            m.add(box_at(W - 8, 4 + j * 7, z + 4.0, W - 4, 10 + j * 7, z + 7.0, sandr))
        # broken-off corner of the top floor, rebar and rubble heaps around the base
        m.add(box_at(W - 14, 3, z + 1.6, W - 3, 13, z + 6.5, P.dark))          # collapsed corner void
        for k in range(4):
            m.add(beam((W - 12 + k * 2.6, 6, z + 1.6), (W - 11 + k * 2.6, 7, z + 10.5 + (k % 2) * 2.5),
                       0.35, 0.35, (70, 52, 40)))                                # bent rebar
        m.add(box_at(0, 0, 0, 7, 6, 3.4, P.concrete2))
        m.add(box_at(W - 6, H - 5, 0, W + 1, H, 2.6, P.concrete2))
        m.add(box_at(2, H - 7, 0, 8, H - 1, 2.0, P.concrete3))
        for fl in range(floors):                                                 # dark window frames + crack
            zf = 1.2 + fl * 15.0
            m.add(box_at(5, H * 0.3, zf + 4.0, 5.5, H * 0.3 + 5.0, zf + 11.0, (12, 12, 10)))
            m.add(box_at(5, H * 0.3 - 0.6, zf + 3.4, 5.6, H * 0.3 + 5.6, zf + 4.0, P.concrete2))
            m.add(box_at(W * 0.55, 5, zf + 2.0, W * 0.55 + 0.9, 5.4, zf + 14.0, P.dark))   # crack
        m.add(box_at(W / 2 - 6, H / 2 - 5, z + 1.6, W / 2 + 6, H / 2 + 5, z + 5.0, P.dark))
        m.add(box_at(W / 2 - 4, H / 2 - 3, z + 5.0, W / 2 + 4, H / 2 + 3, z + 5.6, P.metal))
        # sandbag wall along the front
        sand = mix(P.khaki, P.cloth, 0.4)
        for i in range(int((W - 8) // 6)):
            m.add(box_at(4 + i * 6, H - 3.2, 1.2, 9.4 + i * 6, H + 0.8, 4.4, sand))
        # flagpole with the owner's banner
        m.add(beam((W - 8, 8, z + 1.6), (W - 8, 8, z + 17.0), 0.7, 0.7, P.metal))
        m.add(box_at(W - 8, 8.0, z + 11.0, W - 8.6 + 9.0, 8.5, z + 16.4, (0, 0, 0), team=True))
        return m, None, None, [], z + 17.0, {}
    return build


# ---------------------------------------------------------------------------
# old-world landmarks (ARCHITECTURE.md section 46): the garrison cores and the
# baked scenery of each compound
# ---------------------------------------------------------------------------

#: pre-war materials: both factions see the same old-world buildings (only the
#: banner shows the holder's colour)
OLD_WORLD = SimpleNamespace(
    concrete=(158, 152, 140), concrete2=(128, 123, 114), concrete3=(98, 94, 88),
    cream=(196, 184, 156), brick=(150, 92, 70), brick2=(120, 74, 58),
    roof=(110, 104, 96), tar=(56, 54, 52), glass=(54, 78, 86), glass2=(86, 118, 126),
    metal=(110, 112, 110), metal2=(140, 140, 134), rust=(132, 80, 52), rust2=(104, 64, 44),
    olive=(92, 98, 64), olive2=(70, 76, 50), khaki=(160, 146, 104), sand=(170, 154, 112),
    white=(214, 210, 198), red=(168, 44, 36), yellow=(214, 176, 40), black=(30, 30, 30),
    dark=(20, 18, 17), light=(255, 240, 190), wood=(120, 92, 62))
_OW = OLD_WORLD


def _ow_slits(m: Model, x0: float, x1: float, y: float, z0: float, z1: float, n: int) -> None:
    for i in range(n):
        x = x0 + (i + 0.5) * (x1 - x0) / n
        m.add(box_at(x - 2, y - 0.4, z0, x + 2, y + 0.4, z1, _OW.dark))


def _ow_windows(m: Model, x0: float, x1: float, y: float, z: float, floors: int, fh: float,
                col, broken: float, rng: random.Random) -> None:
    for f in range(floors):
        zz = z + f * fh + fh * 0.35
        x = x0 + 3
        while x + 4 < x1 - 2:
            c = col if rng.random() > broken else (12, 10, 10)
            m.add(box_at(x, y - 0.35, zz, x + 3.6, y + 0.35, zz + fh * 0.4, c))
            x += 6.5


def _ow_rubble(m: Model, x0: float, y0: float, x1: float, y1: float, n: int, seed: int,
               col=None) -> None:
    rng = random.Random(seed)
    col = col or _OW.concrete3
    for _ in range(n):
        x = rng.uniform(x0, x1)
        y = rng.uniform(y0, y1)
        s = rng.uniform(1.2, 2.8)
        pts = [(x + rng.uniform(-s, s), y + rng.uniform(-s, s), 0.0) for _ in range(4)]
        pts.append((x, y, s))
        m.add(hull(pts, mix(col, _OW.dark, rng.uniform(0, 0.4))))


def _ow_banner(m: Model, x: float, y: float, z: float, P=None) -> None:
    """The holder's banner (team colour; neutral grey while free) on a pole
    with a cloth streamer in the holder faction's colours (``P``)."""
    m.add(beam((x, y, z), (x, y, z + 16), 0.7, 0.7, _OW.metal))
    m.add(box_at(x, y, z + 10, x + 9, y + 0.5, z + 15.4, (0, 0, 0), team=True))
    if P is not None:
        m.add(box_at(x, y, z + 7.4, x + 5, y + 0.5, z + 9.6, P.cloth))
        m.add(box_at(x - 0.9, y - 0.9, z + 16, x + 0.9, y + 0.9, z + 17.2, P.main))


def _lm_military(f, P):
    """3x3 command bunker: sloped blast walls, sandbagged roof, radar, a
    camouflage net and the gun position of the base (section 46)."""
    W = H = 3 * T
    m = Model()
    m.add(box_at(1, 1, 0, W - 1, H - 1, 1.2, _OW.concrete3))
    m.add(tapered_box(W - 12, H - 12, W - 24, H - 24, 18, _OW.olive, x=W / 2, y=H / 2, z=1.2))
    for i in range(7):                     # formwork joints on the front slope, moss and rust
        x = 14.0 + i * 11.3
        if abs(x - W / 2) > 11:
            m.add(beam((x, H - 5.9, 1.3), (W / 2 + (x - W / 2) * 0.86, H - 11.9, 19.0), 0.5, 0.3,
                       _OW.olive2, outline=False))
    for s in (-1, 1):                      # sandbag nests beside the door
        for k in range(3):
            for j in range(2):
                m.add(box_at(W / 2 + s * (17 + k * 5) - 2.3, H - 4.6, 1.2 + j * 2.0,
                             W / 2 + s * (17 + k * 5) + 2.3, H - 1.6, 3.1 + j * 2.0, _OW.khaki))
    m.add(box_at(14, 14, 19.2, W - 14, H - 14, 26, _OW.concrete2, tag="roof"))
    m.add(box_at(16, 16, 26, W - 16, H - 16, 27, _OW.concrete, tag="roof"))
    _ow_slits(m, 22, W - 22, H - 14.2, 21, 24, 4)
    # blast door in the south face under a hazard lintel
    m.add(box_at(W / 2 - 9, H - 8, 1.2, W / 2 + 9, H - 5, 13, _OW.metal))
    m.add(box_at(W / 2 - 7, H - 8.4, 1.2, W / 2 + 7, H - 7.8, 11, _OW.rust2))
    m.add(box_at(W / 2 - 9, H - 9, 13, W / 2 + 9, H - 3, 15, _OW.yellow))
    # radar mast and dish
    m.add(cylinder(1.2, 14, 6, _OW.metal, x=W - 24, y=24, z=27))
    m.add(frustum(7, 2, 3, 10, _OW.metal2, x=W - 24, y=24, z=40, fragile=True))
    # sandbags along the roof edge
    for i in range(6):
        m.add(box_at(15 + i * 11, 15, 27, 23 + i * 11, 19, 30, _OW.khaki))
    # the mounted gun (base_mg): a twin barrel on a ring mount
    m.add(cylinder(5, 3, 8, _OW.metal, x=W / 2 + 8, y=H / 2 + 8, z=27))
    for dy in (-1.6, 1.6):
        m.add(beam((W / 2 + 8, H / 2 + 8 + dy, 31.5), (W / 2 + 8, H / 2 + 22 + dy, 31.5),
                   1.1, 1.1, _OW.dark))
    # camouflage net draped over the west wall
    m.add(prism_y([(8, 1.2), (8, 22), (40, 28)], 10, 50, _OW.olive, double=True, fragile=True))
    _ow_banner(m, 18, 22, 27, P)
    return m, None, None, [], 46.0, {}


def _lm_hospital(f, P):
    """4x3 three-storey clinic: cream concrete, rows of windows, a red cross
    and a helipad on the roof, an ambulance canopy, one collapsed corner."""
    W, H = 4 * T, 3 * T
    rng = random.Random(7)
    m = Model()
    m.add(box_at(1, 1, 0, W - 1, H - 1, 1.0, _OW.concrete2))
    fh = 11.0
    m.add(box_at(6, 6, 1, W - 6, H - 16, 1 + 3 * fh, _OW.cream))
    m.add(box_at(5, 5, 1 + 3 * fh, W - 5, H - 15, 3 + 3 * fh, _OW.concrete2, tag="roof"))
    _ow_windows(m, 6, W - 6, H - 16, 1, 3, fh, _OW.glass, 0.3, rng)
    for fl in range(1, 3):                                 # floor bands
        m.add(box_at(6, H - 16.4, 1 + fl * fh, W - 6, H - 15.8, 2 + fl * fh, _OW.white))
    z = 3 + 3 * fh
    cx, cy = W * 0.32, (H - 16) / 2 + 3
    m.add(box_at(cx - 9, cy - 3, z, cx + 9, cy + 3, z + 0.4, _OW.white))
    m.add(box_at(cx - 3, cy - 9, z, cx + 3, cy + 9, z + 0.4, _OW.white))
    m.add(box_at(cx - 7.5, cy - 1.8, z + 0.4, cx + 7.5, cy + 1.8, z + 0.8, _OW.red))
    m.add(box_at(cx - 1.8, cy - 7.5, z + 0.4, cx + 1.8, cy + 7.5, z + 0.8, _OW.red))
    hx, hy = W * 0.72, (H - 16) / 2 + 3
    m.add(cylinder(12, 0.5, 12, _OW.tar, x=hx, y=hy, z=z))
    m.add(box_at(hx - 4.5, hy - 6, z + 0.5, hx - 2.5, hy + 6, z + 0.9, _OW.yellow))
    m.add(box_at(hx + 2.5, hy - 6, z + 0.5, hx + 4.5, hy + 6, z + 0.9, _OW.yellow))
    m.add(box_at(hx - 2.5, hy - 1, z + 0.5, hx + 2.5, hy + 1, z + 0.9, _OW.yellow))
    # entrance canopy with a red band
    m.add(box_at(W / 2 - 18, H - 16, 12, W / 2 + 18, H - 4, 14, _OW.white))
    m.add(box_at(W / 2 - 18, H - 4.6, 12.5, W / 2 + 18, H - 4, 13.8, _OW.red))
    for x in (W / 2 - 16, W / 2 + 16):
        m.add(beam((x, H - 5, 1), (x, H - 5, 12), 1.2, 1.2, _OW.metal))
    m.add(box_at(W / 2 - 8, H - 16.5, 1, W / 2 + 8, H - 15.8, 10, _OW.glass2, shine=0.4))
    # collapsed corner and rubble (it is an old-world ruin)
    m.add(hull([(W - 20, H - 16, 1), (W - 6, H - 16, 1), (W - 6, H - 30, 1), (W - 6, H - 16, 14),
                (W - 14, H - 16, 6)], _OW.concrete3))
    _ow_rubble(m, W - 22, H - 15, W - 4, H - 3, 6, 3)
    _ow_banner(m, 10, 10, z, P)
    return m, None, None, [], z + 16, {}


def _lm_airport(f, P):
    """4x2 airport terminal: a long glass front under a curved roof, a broken
    jet bridge and a faded sign."""
    W, H = 4 * T, 2 * T
    m = Model()
    m.add(box_at(1, 1, 0, W - 1, H - 1, 1, _OW.concrete2))
    m.add(box_at(5, 8, 1, W - 5, H - 8, 18, _OW.concrete))
    m.add(box_at(5, H - 8.6, 3, W - 5, H - 8, 16, _OW.glass, shine=0.6))
    for x in range(8, int(W - 5), 10):
        m.add(box_at(x, H - 9, 3, x + 1.2, H - 7.6, 16, _OW.metal2))
    prof = [(4, 18), (10, 22), (20, 24.5), (32, 25.5), (44, 24.5), (54, 22), (60, 18)]
    m.add(prism_x(prof, 3, W - 3, _OW.metal2, tag="roof"))
    m.add(box_at(W - 30, H - 8, 9, W - 22, H + 3, 15, _OW.metal, fragile=True))
    m.add(box_at(W - 24, H + 1, 1, W - 22, H + 3, 9, _OW.metal))
    m.add(box_at(W / 2 - 20, H - 8.8, 18.5, W / 2 + 20, H - 8.2, 22, _OW.white))
    m.add(box_at(W / 2 - 17, H - 9.0, 19.3, W / 2 - 2, H - 8.7, 21.2, (60, 82, 120)))
    _ow_banner(m, 10, 12, 25.5, P)
    return m, None, None, [], 42.0, {}


def _lm_station(f, P):
    """4x2 brick station hall: gabled roof, a clock tower and the platform
    canopy over the track side."""
    W, H = 4 * T, 2 * T
    rng = random.Random(4)
    m = Model()
    m.add(box_at(1, 1, 0, W - 1, H - 1, 1, _OW.concrete2))
    m.add(box_at(6, 8, 1, W - 6, H - 6, 16, _OW.brick))
    _ow_windows(m, 6, W - 6, H - 6, 1, 1, 15, _OW.dark, 0.2, rng)
    m.add(prism_x([(6, 16), (H / 2 + 1, 26), (H - 4, 16)], 4, W - 4, (132, 72, 54), tag="roof"))
    m.add(box_at(4, H / 2, 25.4, W - 4, H / 2 + 2, 26.4, _OW.roof))              # ridge
    tx = W / 2
    m.add(box_at(tx - 8, 10, 1, tx + 8, 26, 40, _OW.brick2))
    m.add(box_at(tx - 8.5, 9.5, 36, tx + 8.5, 26.5, 40, _OW.cream))
    m.add(box_at(tx - 4.5, 26, 30, tx + 4.5, 26.6, 37, _OW.white))          # clock face
    m.add(box_at(tx - 0.4, 26.6, 33, tx + 0.4, 26.9, 36.5, _OW.black))
    m.add(tapered_box(18, 18, 2, 2, 10, _OW.roof, x=tx, y=18, z=40))
    # platform canopy along the south side (over the platform tiles)
    m.add(box_at(4, H - 6, 13, W - 4, H + 3, 14.4, _OW.metal2))
    for x in range(10, int(W - 4), 26):
        m.add(beam((x, H + 1.5, 1), (x, H + 1.5, 13), 1.0, 1.0, _OW.metal))
    _ow_banner(m, 12, 12, 26, P)
    return m, None, None, [], 56.0, {}


def _lm_nuclear(f, P):
    """3x3 reactor containment: a concrete drum under a cracked dome
    (``dome`` with n <= 12: a finer one costs a quarter second to build), a
    hazard band, an annex with a trefoil door sign."""
    W = H = 3 * T
    m = Model()
    m.add(box_at(1, 1, 0, W - 1, H - 1, 1.2, _OW.concrete3))
    cx, cy = W / 2, H / 2
    m.add(cylinder(36, 26, 12, _OW.concrete, x=cx, y=cy, z=1.2))
    m.add(cylinder(36.4, 2, 12, _OW.yellow, x=cx, y=cy, z=6))
    m.add(dome(36, 18, 12, 3, _OW.concrete2, x=cx, y=cy, z=27.2, tag="roof"))
    m.add(box_at(cx - 14, cy - 8, 39, cx - 2, cy + 4, 44.5, _OW.dark))      # breach
    m.add(box_at(cx - 14, H - 10, 1.2, cx + 14, H - 2, 14, _OW.concrete2))
    m.add(box_at(cx - 6, H - 2.4, 1.2, cx + 6, H - 1.8, 10, _OW.metal))
    m.add(box_at(cx - 4, H - 1.8, 10.5, cx + 4, H - 1.4, 13.8, _OW.yellow))
    m.add(box_at(cx - 1.2, H - 1.4, 11.4, cx + 1.2, H - 1.2, 13, _OW.black))
    _ow_banner(m, 10, 10, 1.2, P)
    return m, None, None, [], 46.0, {}


#: where the cracked dome of the reactor vents (footprint px, z)
REACTOR_BREACH = (40.0, 46.0, 45.0)


# -- scenery (one combined model per compound, baked into the terrain) ---------

def _ow_cooling_tower(tiles: int, cracked: bool = True) -> Model:
    s = tiles * T
    m = Model()
    c = s / 2
    r0 = s / 2 - 2
    hk = tiles / 3.0
    rings = [(0, r0), (14, r0 * 0.82), (26, r0 * 0.68), (36, r0 * 0.62), (44, r0 * 0.63),
             (52, r0 * 0.69)]
    rings = [(z * (0.55 + 0.45 * hk), r) for z, r in rings]
    for i in range(len(rings) - 1):
        z0, a = rings[i]
        z1, b = rings[i + 1]
        m.add(frustum(a, b, z1 - z0, 12, _OW.concrete if i != 4 else _OW.concrete2,
                      x=c, y=c, z=z0))
    zt, rt = rings[-1]
    m.add(cylinder(rt - 1.6, 0.3, 12, (70, 66, 60), x=c, y=c, z=zt))
    m.add(cylinder(rt - 4, 0.4, 12, (40, 38, 36), x=c, y=c, z=zt))
    if cracked:
        m.add(box_at(c - 6, c + r0 * 0.6, zt * 0.38, c + 2, c + r0 * 0.66, zt * 0.76, _OW.dark))
    return m


def _ow_turbine_hall(w: int, h: int) -> Model:
    W, H = w * T, h * T
    m = Model()
    top = 14 + 4 * h
    m.add(box_at(3, 3, 0, W - 3, H - 3, top, _OW.concrete2))
    m.add(prism_x([(2, top), (H / 2, top + 5), (H - 2, top)], 2, W - 2, _OW.metal, tag="roof"))
    for x in range(10, int(W - 6), 14):
        m.add(box_at(x, H - 3.4, 4, x + 6, H - 2.8, top - 6, _OW.dark))
    m.add(cylinder(3, top + 10, 8, _OW.concrete3, x=W - 12, y=H / 2, z=0))
    m.add(cylinder(3.4, 3, 8, _OW.red, x=W - 12, y=H / 2, z=top + 6))
    return m


def _ow_hangar(w: int, h: int, seed: int) -> Model:
    """Quonset hangar, door facing south."""
    W, H = w * T, h * T
    m = Model()
    rise = min(30.0, W * 0.32)
    prof = [(W / 2 - math.cos(math.pi * k / 8) * (W / 2 - 3), math.sin(math.pi * k / 8) * rise)
            for k in range(9)]
    m.add(prism_y(prof, 4, H - 4, _OW.metal2, tag="roof"))
    for k in range(1, int(H // 12)):
        m.add(prism_y([(x, z + 0.4) for x, z in prof], 4 + k * 12 - 0.6, 4 + k * 12 + 0.6,
                      _OW.metal))
    m.add(box_at(14, H - 4.4, 0, W - 14, H - 3.6, rise * 0.65, _OW.dark))      # open door
    if seed % 2:
        m.add(box_at(W - 22, H - 6, 0, W - 10, H + 2, 3, _OW.rust))           # fallen panel
    return m


def _ow_control_tower() -> Model:
    m = Model()
    m.add(box_at(8, 8, 0, 24, 24, 58, _OW.concrete))
    m.add(tapered_box(26, 26, 30, 30, 9, _OW.glass, x=16, y=16, z=58, shine=0.6))
    m.add(box_at(0, 0, 67, 32, 32, 69, _OW.metal))
    m.add(beam((16, 16, 69), (16, 16, 80), 0.6, 0.6, _OW.metal2))
    return m


def _ow_airliner(seed: int) -> Model:
    """A broken airliner (fuselage, one wing, the tail), 3x2 tiles."""
    m = Model()
    m.add(cyl_between((6, 30, 6), (58, 30, 6), 6, 10, _OW.white))
    m.add(cyl_between((63, 32, 5), (90, 35, 5), 6, 10, _OW.white))
    m.add(cone(6, 6, 10, _OW.white, x=90, y=35, z=5).rot_y(math.pi / 2, cx=90, cz=5))
    m.add(hull([(30, 30, 4), (44, 30, 4), (36, 2, 1.5), (30, 2, 1.5),
                (30, 30, 5), (44, 30, 5), (36, 2, 2.3), (30, 2, 2.3)], _OW.metal2))
    m.add(box_at(4, 28.5, 6, 9, 31.5, 22, _OW.red))                              # tail fin
    m.add(box_at(14, 35.8, 8, 56, 36.2, 9.5, _OW.dark))                          # windows
    m.add(box_at(6, 35.9, 4.5, 58, 36.3, 5.5, (60, 82, 120)))                    # cheat line
    _ow_rubble(m, 54, 24, 66, 46, 7, 9 + seed % 3, _OW.metal)
    return m


def _ow_wall(horizontal: bool, broken: bool, seed: int) -> Model:
    """One tile of pre-war blast wall (four T-wall panels), or its rubble."""
    rng = random.Random(seed)
    m = Model()
    if broken:
        _ow_rubble(m, 4, 8, T - 4, T - 8, 4, seed)
    else:
        for j in range(4):
            x0 = j * 8 + 0.6
            hgt = 17 - (rng.uniform(0, 7) if rng.random() < 0.2 else 0)
            m.add(box_at(x0, 11, 0, x0 + 7.2, 21, 2.5, _OW.concrete2))
            m.add(box_at(x0, 14, 2.5, x0 + 7.2, 18, hgt, _OW.concrete))
    if not horizontal:
        m = m.rot_z(math.pi / 2, cx=T / 2, cy=T / 2)
    return m


def _ow_watchtower() -> Model:
    m = Model()
    for x, y in ((6, 6), (26, 6), (6, 26), (26, 26)):
        m.add(beam((x, y, 0), (x, y, 32), 1.4, 1.4, _OW.metal))
    m.add(box_at(3, 3, 32, 29, 29, 34, _OW.wood))
    m.add(box_at(3, 3, 34, 29, 5, 39, _OW.khaki), box_at(3, 27, 34, 29, 29, 39, _OW.khaki))
    m.add(tapered_box(26, 26, 8, 8, 5, _OW.rust2, x=16, y=16, z=39))
    return m


def _ow_wagon(length: float, col, tipped: bool = False) -> Model:
    """A rusty goods wagon ``length`` px long along x (one tile wide)."""
    W = length
    m = Model()
    m.add(box_at(3, 9, 2, W - 3, T - 9, 4, _OW.dark))
    for x in (8, W - 8):
        m.add(cyl_between((x, 9, 2.5), (x, T - 9, 2.5), 2.5, 8, _OW.black))
    m.add(box_at(2, 7, 4, W - 2, T - 7, 18, col))
    m.add(box_at(2, 6.6, 18, W - 2, T - 6.6, 19.4, mix(col, _OW.metal, 0.35)))
    m.add(box_at(4, T / 2 - 1, 19.4, W - 4, T / 2 + 1, 20.2, mix(col, _OW.dark, 0.4)))
    for x in range(6, int(W - 4), 8):
        m.add(box_at(x, T - 7.2, 4, x + 1, T - 6.8, 18, mix(col, _OW.dark, 0.3)))
    if tipped:
        m = m.rot_x(0.3, cy=T - 7, cz=0)
    return m


def _place(dst: Model, src: Model, x0: float, y0: float, w: float, h: float,
           turn: int = 0) -> None:
    """Add ``src`` (built in a ``w`` x ``h`` px box at the origin) at
    (x0, y0), turned ``turn`` half turns about its box centre."""
    if turn % 2:
        src = src.rot_z(math.pi, cx=w / 2, cy=h / 2)
    dst.add(*src.move(x0, y0).parts)


def landmark_scenery(kind: str, w: int, h: int, blocks, orient: int = 0,
                     style: int = 0) -> Model:
    """One combined model of a landmark compound's scenery (everything but
    the core, which is the garrison building ``"garrison_" + kind``): blast
    walls and watchtowers, hangars, the control tower, an airliner wreck,
    goods wagons, the cooling tower and turbine hall.  ``blocks`` are the
    compound's impassable scenery rects in compound-local tiles (``w`` x
    ``h``, see :func:`mapgen.landmark_layout`); the model uses compound-local
    px (origin: the compound's north-west corner).  Baked into the terrain
    chunks with its shadow (``TerrainRenderer._landmark_sprite``)."""
    m = Model()
    rng = random.Random(style * 7919 + 13)
    half = orient % 4 == 2
    for (bx, by, bw, bh) in blocks:
        X, Y, BW, BH = bx * T, by * T, bw * T, bh * T
        if kind == "military":
            if bw == 1 and bh == 1:
                corner = bx in (0, w - 1) and by in (0, h - 1)
                if corner:
                    _place(m, _ow_watchtower(), X, Y, T, T)
                else:
                    horiz = by in (0, h - 1)
                    _place(m, _ow_wall(horiz, rng.random() < 0.14, rng.randrange(1 << 16)),
                           X, Y, T, T)
            else:
                _place(m, _ow_hangar(bw, bh, style), X, Y, BW, BH)
        elif kind == "airport":
            if bw == 1 and bh == 1:
                _place(m, _ow_control_tower(), X, Y, T, T)
            elif bw == bh:
                _place(m, _ow_hangar(bw, bh, style), X, Y, BW, BH, 1 if half else 0)
            else:
                _place(m, _ow_airliner(style), X, Y, BW, BH, 1 if half else 0)
        elif kind == "station":
            n = max(bw, bh)
            run = Model()
            cols = (_OW.rust, _OW.olive2, _OW.rust2)
            seg = n * T / 2.0
            for k in range(2):
                wg = _ow_wagon(seg - 2, cols[(style + k) % 3], tipped=(k == 1 and style % 3 == 0))
                run.add(*wg.move(k * seg + 1, 0).parts)
            if bh > bw:                        # a north-south siding
                run = run.rot_z(math.pi / 2, cx=T / 2, cy=T / 2)
            _place(m, run, X, Y, BW, BH)
        elif kind == "nuclear":
            if bw == bh:
                _place(m, _ow_cooling_tower(bw), X, Y, BW, BH)
            else:
                _place(m, _ow_turbine_hall(bw, bh), X, Y, BW, BH)
    return m


def landmark_emitters(kind: str, w: int, h: int, blocks, site) -> List[Tuple[float, float, float, str]]:
    """Ambient emitters of a landmark, compound-local px ``(x, y, z, kind)``:
    thick steam (``"steam_big"``) over the nuclear plant's cooling tower and
    a thin plume (``"steam"``) from the reactor's
    cracked dome (``site``: the core rect in compound-local tiles)."""
    out: List[Tuple[float, float, float, str]] = []
    if kind != "nuclear":
        return out
    for (bx, by, bw, bh) in blocks:
        if bw == bh:
            hk = bw / 3.0
            out.append(((bx + bw / 2) * T, (by + bh / 2) * T, 52 * (0.55 + 0.45 * hk),
                        "steam_big"))
    sx, sy = site[0], site[1]
    out.append((sx * T + REACTOR_BREACH[0], sy * T + REACTOR_BREACH[1], REACTOR_BREACH[2],
                "steam"))
    return out


_BUILDING_BUILDERS = {
    "harbor": _harbor,
    "sea_oil_rig": _sea_oil_rig,
    "main_building": _main_building,
    "power_plant": _power_plant,
    "refinery": _refinery,
    "oil_rig": _oil_rig,
    "barracks": _barracks,
    "light_tower": _light_tower,
    "vehicle_factory": _vehicle_factory,
    "heliport": _heliport,
    "airfield": _airfield,
    "com_station": _com_station,
    "repair_station": _repair_station,
    "cannon_tower": _cannon_tower,
    "flak_tower": _flak_tower,
    "concrete_wall": _concrete_wall,
    "sea_wall": _sea_wall,
    "science_center": _science_center,
    "oil_reservoir": _oil_reservoir,
    "missile_launcher": _missile_launcher,
    "garrison_low": _garrison(1),
    "garrison_mid": _garrison(2),
    "garrison_high": _garrison(3),
    # old-world landmarks (section 46): pre-war palette, the same for both factions
    "garrison_military": _lm_military,
    "garrison_station": _lm_station,
    "garrison_airport": _lm_airport,
    "garrison_hospital": _lm_hospital,
    "garrison_nuclear": _lm_nuclear,
}


# ---------------------------------------------------------------------------
# construction site + damaged looks (generic transforms)
# ---------------------------------------------------------------------------

_CHAR = (34, 30, 27)


def make_construction(model: Model, w: int, h: int, height: float, P,
                      seed: int = 0) -> Model:
    """Foundation + low partial structure in primer grey + scaffolding."""
    rng = random.Random(seed)
    W, D = w * T, h * T
    out = Model()
    out.add(box_at(1.5, 1.5, 0, W - 1.5, D - 1.5, 1.2, P.concrete2))
    height = min(height, model.bounds()[5])
    cut = max(4.0, height * 0.28)
    primer = (150, 146, 136)
    for p in model.parts:
        b = p.bounds()
        if p.fragile or p.emissive or b[2] >= cut or p.layer < 0:
            continue
        if not p.outline and min(b[3] - b[0], b[4] - b[1], b[5] - b[2]) < 0.1:
            continue                                  # the paint comes last (section 106)
        q = p.clamp_z(cut) if b[5] > cut else p
        out.add(q.copy(color=mix(p.color if not p.team else (120, 120, 120), primer, 0.55),
                       team=False, shine=0.0))
    # scaffold around the structure bounds
    mb = model.bounds()
    x0 = max(2.5, mb[0] + 1.5)
    y0 = max(2.5, mb[1] + 1.5)
    x1 = min(W - 2.5, mb[3] - 1.5)
    y1 = min(D - 2.5, mb[4] - 1.5)
    sh = min(height * 0.7, cut + 16)
    pole = (176, 150, 92)
    nx = max(2, int((x1 - x0) / 16) + 1)
    ny = max(2, int((y1 - y0) / 16) + 1)
    xs = [x0 + (x1 - x0) * i / (nx - 1) for i in range(nx)]
    ys = [y0 + (y1 - y0) * i / (ny - 1) for i in range(ny)]
    perim = ([(x, y0) for x in xs] + [(x, y1) for x in xs] +
             [(x0, y) for y in ys[1:-1]] + [(x1, y) for y in ys[1:-1]])
    for x, y in perim:
        out.add(beam((x, y, 1.2), (x, y, sh), 0.9, 0.9, pole))
    for z in (sh * 0.5, sh):
        for yy in (y0, y1):
            out.add(beam((x0, yy, z), (x1, yy, z), 0.8, 0.8, pole))
        for xx in (x0, x1):
            out.add(beam((xx, y0, z), (xx, y1, z), 0.8, 0.8, pole))
    # planks on the south side + diagonal braces
    out.add(box_at(x0, y1 - 2.5, sh * 0.5 + 0.4, x1, y1 - 0.5, sh * 0.5 + 1.0, P.wood))
    out.add(beam((xs[0], y1, 1.2), (xs[1], y1, sh * 0.5), 0.6, 0.6, pole))
    # building material piles
    for _ in range(2):
        cx = rng.uniform(4, W - 8)
        cy = D - rng.uniform(4, 7)
        out.add(_crate(cx, cy, 1.2, 3.5, P, (150, 120, 80)))
    out.add(beam((W * 0.15, D - 3, 2.0), (W * 0.45, D - 3, 2.0), 1.6, 1.6, P.metal2))
    out.add(beam((W * 0.15, D - 4.8, 2.0), (W * 0.45, D - 4.8, 2.0), 1.6, 1.6, P.metal2))
    out.add(beam((W * 0.15, D - 3.9, 3.5), (W * 0.45, D - 3.9, 3.5), 1.6, 1.6, P.metal2))
    return out


def make_damaged(model: Model, w: int, h: int, P, seed: int = 0) -> Model:
    """Darkened, charred version with missing fragile parts, holes and rubble."""
    rng = random.Random(seed)
    W, D = w * T, h * T
    out = Model()
    roofs = []
    for p in model.parts:
        if p.tag == "foam":
            out.add(p)                  # foam round piles in the water (section 57)
            continue
        if p.fragile and rng.random() < 0.7:
            continue
        col = (90, 84, 76) if p.team else p.color
        if p.emissive:
            col = (40, 36, 32)
        dark = mix(col, _CHAR, rng.uniform(0.25, 0.55))
        q = p.copy(color=dark, team=p.team and rng.random() < 0.5, emissive=False,
                   shine=p.shine * 0.3)
        if q.team:
            q = q.copy(color=dark, team=False)
        out.add(q)
        if p.tag == "roof":
            b = p.bounds()                  # only where the roof is level: no holes in mid-air
            top = [v for v in p.verts if v[2] > b[5] - 0.5]
            xs, ys = [v[0] for v in top], [v[1] for v in top]
            if max(xs) - min(xs) >= 9 and max(ys) - min(ys) >= 7:
                roofs.append((min(xs), min(ys), b[5], max(xs), max(ys), b[5]))
    # scorched holes on flat roofs
    for b in roofs:
        for _ in range(2):
            hw = rng.uniform(4, 8)
            hd = rng.uniform(3, 6)
            cx = rng.uniform(b[0] + hw, max(b[0] + hw, b[3] - hw))
            cy = rng.uniform(b[1] + hd, max(b[1] + hd, b[4] - hd))
            out.add(box_at(cx - hw, cy - hd, b[5], cx + hw, cy + hd, b[5] + 0.25, (18, 16, 14)))
    # rubble chunks along the south and east edges
    for _ in range(7):
        x = rng.uniform(3, W - 3)
        y = rng.uniform(D * 0.65, D - 2.5) if rng.random() < 0.7 else rng.uniform(3, D - 3)
        s = rng.uniform(1.5, 3.2)
        pts = [(x + rng.uniform(-s, s), y + rng.uniform(-s, s), 0.0) for _ in range(4)]
        pts.append((x + rng.uniform(-s, s) * 0.4, y + rng.uniform(-s, s) * 0.4, s * 1.1))
        out.add(hull(pts, mix(P.concrete3, _CHAR, rng.uniform(0.0, 0.5))))
    return out


# ---------------------------------------------------------------------------
# building finish (section 106): paint, weathered slabs, roof fittings, windows
# ---------------------------------------------------------------------------

#: sunlit paint for the buildings (section 106); the base palette stays with the infantry,
#: the bridges and the scenery
_BUILDING_PAINT = {
    "coalition": dict(main=(126, 138, 86), main2=(152, 160, 108), dark=(82, 88, 62),
                      metal=(110, 116, 120), metal2=(150, 156, 158), gun=(66, 70, 74),
                      concrete=(184, 180, 166), concrete2=(156, 152, 140),
                      concrete3=(126, 122, 112), roof=(140, 142, 118), glass=(96, 156, 192),
                      khaki=(190, 174, 126), olive=(122, 128, 84), white=(236, 236, 228),
                      plate=(146, 150, 136), tire=(50, 48, 46), wood=(170, 136, 92)),
    "raiders": dict(main=(174, 98, 56), main2=(148, 112, 78), dark=(92, 62, 46),
                    rust=(184, 98, 54), rust2=(148, 84, 50), rust3=(206, 134, 74),
                    metal=(130, 122, 112), metal2=(166, 156, 138), gun=(70, 64, 60),
                    concrete=(162, 148, 126), concrete2=(138, 126, 108),
                    concrete3=(122, 106, 86), roof=(152, 126, 92), glass=(136, 170, 142),
                    plate=(160, 150, 126), blue=(100, 124, 144), olive=(122, 124, 82),
                    khaki=(186, 160, 114), wood=(156, 118, 78), tire=(50, 46, 42)),
}


def _building_paint(P, f: str) -> SimpleNamespace:
    """The palette with the buildings' own colours."""
    q = SimpleNamespace(**vars(P))
    vars(q).update(_BUILDING_PAINT[f])
    return q


_WARM = (255, 214, 132)             # a lit window
#: buildings with a look of their own: only smoothed, not dressed
_UNDRESSED = frozenset(("harbor", "sea_oil_rig", "airfield", "concrete_wall", "sea_wall"))
_NO_FITTINGS = frozenset(("cannon_tower", "flak_tower", "light_tower", "missile_launcher",
                          "garrison_hospital", "garrison_military"))


def _box_bounds(p: Part):
    """Bounds of an axis-parallel box part, else None."""
    if len(p.verts) != 8:
        return None
    b = p.bounds()
    for v in p.verts:
        for k in range(3):
            if min(abs(v[k] - b[k]), abs(v[k] - b[k + 3])) > 1e-6:
                return None
    return b


def _meets(r, rects, gap: float = 0.0) -> bool:
    return any(r[0] < q[2] + gap and r[2] > q[0] - gap and r[1] < q[3] + gap
               and r[3] > q[1] - gap for q in rects)


def _flat(m: Model, x0, y0, x1, y1, z, col, th: float = 0.06) -> None:
    """Paint on a level surface."""
    m.add(box_at(x0, y0, z, x1, y1, z + th, col, outline=False))


def _drift(m: Model, rng, x: float, y: float, rx: float, ry: float, z: float) -> None:
    """:func:`_sand_drift` with its faces given (many of them: no hull to work out)."""
    v = []
    for k in range(7):
        a, r = k * math.tau / 7, rng.uniform(0.72, 1.0)
        v.append((x + math.cos(a) * rx * r, y + math.sin(a) * ry * r, z))
    v.append((x + rng.uniform(-1, 1) * 0.2 * rx, y + rng.uniform(-1, 1) * 0.2 * ry,
              z + rng.uniform(0.5, 0.9)))
    m.add(Part(v, [tuple(range(7))] + [(k, (k + 1) % 7, 7) for k in range(7)],
               mix(_NV_SAND, (150, 124, 86), rng.uniform(0.0, 0.4)), outline=False))


def _dress_ground(m: Model, parts, rng, coal: bool, W: float, D: float) -> None:
    """Joints, cracks, oil stains and blown sand on a building's slab."""
    for p in parts:
        b = p.bounds()
        if b[2] > 0.01 or b[5] > 4.2 or (b[3] - b[0]) * (b[4] - b[1]) < 0.5 * W * D:
            continue
        z = b[5]
        n0 = len(m.parts)
        top = [v for v in p.verts if v[2] > z - 0.01]
        x0, x1 = min(v[0] for v in top), max(v[0] for v in top)
        y0, y1 = min(v[1] for v in top), max(v[1] for v in top)
        joint = mix(p.color, (34, 30, 26), 0.32)
        step = 16.0 if coal else 23.0
        x = x0 + step
        while x < x1 - 4:
            _flat(m, x, y0, x + 0.4, y1, z, joint)
            x += step
        y = y0 + step
        while y < y1 - 4:
            _flat(m, x0, y, x1, y + 0.4, z, joint)
            y += step
        for _ in range(3 if W > 40 else 1):                              # replaced / worn bays
            x, y = rng.uniform(x0, x1 - 12), rng.uniform(y0, y1 - 9)
            _flat(m, x, y, x + rng.uniform(6, 12), y + rng.uniform(4, 9), z,
                  mix(p.color, rng.choice(((60, 54, 48), (214, 200, 170))), 0.16), 0.05)
        for _ in range(4 if W > 40 else 1):                              # cracks
            x, y = rng.uniform(x0 + 5, x1 - 9), rng.uniform(y0 + 5, y1 - 6)
            for _k in range(3):
                nx = min(x1, max(x0, x + rng.uniform(-3, 5)))
                ny = min(y1, max(y0, y + rng.uniform(1, 4)))
                m.add(beam((x, y, z + 0.03), (nx, ny, z + 0.03), 0.4, 0.06, joint, outline=False))
                x, y = nx, ny
        for _ in range(4 if W > 40 else 1):                              # oil and rust stains
            r = rng.uniform(1.6, 3.6)
            m.add(cylinder(r, 0.06, 8, mix(p.color, (48, 36, 28), 0.34),
                           x=rng.uniform(x0 + 5, x1 - 5), y=rng.uniform(y0 + 5, y1 - 5), z=z,
                           outline=False))
        busy = [(q[0], q[1], q[3], q[4]) for q in (o.bounds() for o in parts if o is not p)
                if q[2] < z + 1.2]
        for _ in range(16 if W > 40 else 5):                             # sand against the edges
            rx, ry = rng.uniform(3, 8), rng.uniform(1.4, 3.0)
            if rng.random() < 0.4:
                rx, ry = ry, rx
                x, y = rng.choice((x0 + rx, x1 - rx)), rng.uniform(y0 + ry, y1 - ry)
            else:
                x, y = rng.uniform(x0 + rx, x1 - rx), rng.choice((y0 + ry, y1 - ry))
            if not _meets((x - rx, y - ry, x + rx, y + ry), busy, 0.3):
                _drift(m, rng, x, y, rx, ry, z)
                busy.append((x - rx, y - ry, x + rx, y + ry))
        for q in [p] + m.parts[n0:]:          # the ground is drawn before all that stands on it
            q.layer = -1
        return


def _roof_item(kind: str, x: float, y: float, z: float, P, coal: bool, rng) -> List[Part]:
    """One roof fitting, centred at (x, y)."""
    if kind == "ac":
        return [_cham(x - 3.4, y - 2.6, z, x + 3.4, y + 2.6, z + 2.8, P.metal2, 0.4),
                cylinder(1.9, 0.12, 9, P.gun, x=x, y=y, z=z + 2.8, outline=False),
                box_at(x - 1.8, y - 0.2, z + 2.92, x + 1.8, y + 0.2, z + 3.05, P.metal2,
                       outline=False),
                box_at(x - 2.8, y + 2.6, z + 0.6, x + 2.8, y + 2.7, z + 1.8, P.gun,
                       outline=False)]
    if kind == "vent":
        return [cylinder(0.9, 2.2, 7, P.metal, x=x, y=y, z=z),
                cylinder(1.5, 0.7, 8, P.metal2, x=x, y=y, z=z + 2.2)]
    if kind == "duct":
        return [_cham(x - 6.0, y - 1.1, z + 0.4, x + 6.0, y + 1.1, z + 2.2, P.metal2, 0.3),
                box_at(x - 2.2, y - 1.2, z + 0.3, x - 1.8, y + 1.2, z + 2.3, P.gun, outline=False),
                box_at(x + 2.0, y - 1.2, z + 0.3, x + 2.4, y + 1.2, z + 2.3, P.gun, outline=False)]
    if kind == "sky":
        lit = rng.random() < 0.4
        return [box_at(x - 4.4, y - 2.6, z, x + 4.4, y + 2.6, z + 0.9, P.dark),
                box_at(x - 3.8, y - 2.0, z + 0.9, x + 3.8, y + 2.0, z + 1.1,
                       _WARM if lit else P.glass, shine=0.0 if lit else 0.8, emissive=lit,
                       outline=False),
                box_at(x - 0.25, y - 2.0, z + 1.1, x + 0.25, y + 2.0, z + 1.3, P.dark,
                       outline=False)]
    if kind == "hatch":
        return [box_at(x - 1.8, y - 1.8, z, x + 1.8, y + 1.8, z + 1.0, P.dark),
                box_at(x - 1.4, y - 1.4, z + 1.0, x + 1.4, y + 1.4, z + 1.3, P.metal2,
                       outline=False)]
    if kind == "plate":                    # a welded-on sheet, weighed down with a tyre
        return [box_at(x - 4.4, y - 3.0, z, x + 4.4, y + 3.0, z + 0.4,
                       rng.choice((P.plate, P.blue, P.rust3, P.olive))),
                cylinder(1.5, 0.8, 8, P.tire, x=x + 2.0, y=y + 0.8, z=z + 0.4),
                cylinder(0.7, 0.1, 6, P.black, x=x + 2.0, y=y + 0.8, z=z + 1.2, outline=False)]
    if kind == "tyre":
        return [cylinder(1.9, 0.9, 9, P.tire, x=x, y=y, z=z),
                cylinder(0.9, 0.1, 7, P.black, x=x, y=y, z=z + 0.9, outline=False)]
    # "tarp": a stretched canvas over supplies
    return [_plan([(z, x - 4.6, x + 4.6, 3.0, (0.8, 0.8), (0.8, 0.8)),
                   (z + 2.0, x - 3.4, x + 3.4, 1.9, (0.8, 0.8), (0.8, 0.8))],
                  P.khaki if not coal else P.olive).move(0.0, y, 0.0),
            box_at(x - 1.0, y - 3.05, z + 0.02, x - 0.6, y + 3.05, z + 0.3, P.dark,
                   outline=False)]


def _dress_roof(m: Model, b, col, parts, rng, P, coal: bool, fittings: bool) -> None:
    """Panel seams, repairs, a parapet and fittings on a flat roof (``b``: its bounds)."""
    x0, y0, _z, x1, y1, z = b
    busy = [(q[0], q[1], q[3], q[4]) for q in (o.bounds() for o in parts)
            if q[2] < z + 3.4 and q[5] > z + 0.08
            and q[0] < x1 and q[3] > x0 and q[1] < y1 and q[4] > y0]
    if any((min(q[2], x1) - max(q[0], x0)) * (min(q[3], y1) - max(q[1], y0))
           > 0.6 * (x1 - x0) * (y1 - y0) for q in busy):
        return                                                       # something stands on it
    seam = mix(col, (30, 26, 22), 0.24)
    along_x = x1 - x0 >= y1 - y0
    n = max(2, int(((x1 - x0) if along_x else (y1 - y0)) / 9.0))
    for i in range(1, n):
        if along_x:
            x = x0 + (x1 - x0) * i / n
            _flat(m, x - 0.2, y0, x + 0.2, y1, z, seam)
        else:
            y = y0 + (y1 - y0) * i / n
            _flat(m, x0, y - 0.2, x1, y + 0.2, z, seam)
    for _ in range(max(1, int((x1 - x0) * (y1 - y0) / 500))):          # patched and faded areas
        w, d = rng.uniform(4, 9), rng.uniform(3, 6)
        if x1 - x0 < w + 4 or y1 - y0 < d + 4:
            continue
        x, y = rng.uniform(x0 + 1.5, x1 - w - 1.5), rng.uniform(y0 + 1.5, y1 - d - 1.5)
        _flat(m, x, y, x + w, y + d, z,
              mix(col, rng.choice(((52, 46, 40), (222, 206, 176))), 0.2) if coal
              else mix(_rusty(rng, col), col, 0.4), 0.05)
    rim = mix(col, (240, 232, 212), 0.24)                              # parapet
    for r in ((x0, y0, x1, y0 + 1.1), (x0, y1 - 1.1, x1, y1),
              (x0, y0 + 1.1, x0 + 1.1, y1 - 1.1), (x1 - 1.1, y0 + 1.1, x1, y1 - 1.1)):
        if not _meets(r, busy, 0.05):
            m.add(box_at(r[0], r[1], z, r[2], r[3], z + 1.0, rim, outline=False))
            busy.append(r)
    if not fittings:
        return
    kinds = ("ac", "vent", "duct", "sky", "hatch", "vent") if coal else \
        ("plate", "tyre", "vent", "tarp", "sky", "plate")
    size = dict(ac=(3.6, 2.9), vent=(1.7, 1.7), duct=(6.2, 1.4), sky=(4.6, 2.8), hatch=(2.0, 2.0),
                plate=(4.6, 3.2), tyre=(2.1, 2.1), tarp=(4.8, 3.2))
    want, k0 = min(6, 1 + int((x1 - x0) * (y1 - y0) / 420)), rng.randrange(6)
    placed = 0
    for t in range(want * 5):
        kind = kinds[(k0 + placed) % 6]
        hx, hy = size[kind]
        if x1 - x0 < 2 * hx + 4 or y1 - y0 < 2 * hy + 4:
            placed += t % 5 == 4
            continue
        x, y = rng.uniform(x0 + hx + 1.8, x1 - hx - 1.8), rng.uniform(y0 + hy + 1.8, y1 - hy - 1.8)
        if _meets((x - hx, y - hy, x + hx, y + hy), busy, 0.7):
            continue
        m.add(_roof_item(kind, x, y, z, P, coal, rng))
        busy.append((x - hx, y - hy, x + hx, y + hy))
        placed += 1
        if placed >= want:
            break


def _dress_wall(m: Model, b, col, parts, rng, P, coal: bool, windows: bool) -> None:
    """Joints, a damp foot, rain streaks and framed windows on a south wall."""
    x0, _y, z0, x1, y, z1 = b
    busy = [(q[0], q[2], q[3], q[5]) for q in (o.bounds() for o in parts)
            if q[1] < y + 2.0 and q[4] > y + 0.03
            and q[0] < x1 and q[3] > x0 and q[2] < z1 and q[5] > z0]
    if any((min(q[2], x1) - max(q[0], x0)) * (min(q[3], z1) - max(q[1], z0))
           > 0.6 * (x1 - x0) * (z1 - z0) for q in busy):
        return

    def paint(xa, za, xb, zb, c):
        m.add(box_at(xa, y, za, xb, y + 0.05, zb, c, outline=False))
    paint(x0, z0, x1, z0 + 1.5, mix(col, (54, 42, 32), 0.34))
    n = max(1, int((x1 - x0) / 9.0))
    for i in range(1, n):
        x = x0 + (x1 - x0) * i / n
        paint(x - 0.2, z0, x + 0.2, z1, mix(col, (30, 26, 22), 0.28))
    for _ in range(max(2, int((x1 - x0) / 7))):
        x = rng.uniform(x0 + 0.5, x1 - 1.6)
        paint(x, z1 - rng.uniform(0.25, 0.6) * (z1 - z0), x + rng.uniform(0.5, 1.1), z1,
              mix(col, (70, 48, 32), 0.26))
    if not windows or z1 - z0 < 9:
        return
    zw = z0 + (z1 - z0) * 0.42
    x = x0 + 2.4
    while x + 4.4 < x1 - 1.6:
        if not _meets((x, zw - 0.4, x + 4.4, zw + 3.8), busy, 0.5):
            r = rng.random()
            m.add(box_at(x, y, zw - 0.4, x + 4.4, y + 0.35, zw + 3.6,
                         mix(col, (244, 236, 216), 0.35) if coal else P.dark, outline=False))
            if not coal and r > 0.66:                                  # boarded up
                for k in range(3):
                    m.add(box_at(x + 0.2, y + 0.35, zw + k * 1.2, x + 4.2, y + 0.6,
                                 zw + 0.9 + k * 1.2, P.wood, outline=False))
            else:
                lit = r < 0.36
                m.add(box_at(x + 0.6, y + 0.35, zw + 0.2, x + 3.8, y + 0.5, zw + 3.0,
                             _WARM if lit else mix(P.glass, (30, 40, 50), 0.35), emissive=lit,
                             shine=0.0 if lit else 0.6, outline=False))
        x += 7.4


def _slope(m: Model, x0, x1, a, b, col, lift: float = 0.04, th: float = 0.3, **kw) -> None:
    """A sheet lying on a pitched roof between the points a and b, ``(y, z)`` each."""
    m.add(prism_x([(a[0], a[1] + lift), (b[0], b[1] + lift), (b[0], b[1] + lift + th),
                   (a[0], a[1] + lift + th)], x0, x1, col, outline=False, **kw))


def _pt(a, b, t: float):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _pitched(m: Model, rng, x0, x1, eave, ridge, col, P, step: float, patches: int,
             tin: bool = True) -> None:
    """Corrugation (or tile courses) and odd sheets on one roof slope."""
    if tin:
        x = x0 + step * 0.5
        while x < x1 - 1:
            _slope(m, x, x + 0.7, eave, ridge, mix(col, (30, 22, 16), 0.24))
            _slope(m, x + 0.7, x + 1.3, eave, ridge, mix(col, (255, 232, 200), 0.22))
            x += step
    else:
        for k in range(1, 7):
            _slope(m, x0, x1, _pt(eave, ridge, k / 7.0 - 0.02), _pt(eave, ridge, k / 7.0 + 0.02),
                   mix(col, (30, 22, 16), 0.26))
    for _ in range(patches):
        w, t = rng.uniform(5, 10), rng.uniform(0.08, 0.6)
        x = rng.uniform(x0 + 1, x1 - w - 1)
        _slope(m, x, x + w, _pt(eave, ridge, t), _pt(eave, ridge, t + rng.uniform(0.18, 0.3)),
               rng.choice((P.plate, P.blue, P.rust3, P.metal2)) if tin
               else mix(col, (40, 26, 20), rng.uniform(0.2, 0.7)), 0.36, 0.25)


def _arch_ribs(m: Model, prof, ys, col, w: float = 1.1) -> None:
    """Raised ribs over a barrel vault with the profile ``(x, z)``."""
    for y in ys:
        for (xa, za), (xb, zb) in zip(prof, prof[1:]):
            nx, nz = zb - za, xa - xb
            ln = math.hypot(nx, nz) or 1.0
            if nz < 0:
                nx, nz = -nx, -nz
            nx, nz = nx / ln * 0.35, nz / ln * 0.35
            m.add(beam((xa + nx, y, za + nz), (xb + nx, y, zb + nz), w, 0.6, col, outline=False))


def _role_details(m: Model, f: str, role: str, P) -> None:
    """Hand-placed fittings of single buildings (section 106)."""
    coal = f == "coalition"
    rng = random.Random(sum(map(ord, f + role)) + 61)
    if role == "vehicle_factory" and coal:
        prof = [(6, 20), (12, 29), (22, 34), (38, 35.5), (54, 34), (64, 29), (70, 20)]
        _arch_ribs(m, prof, (12.0, 24.0, 36.0, 48.0, 60.0), mix(P.main, (30, 32, 20), 0.28))
        for y in (15.0, 27.0, 39.0, 51.0):                            # skylight strips
            for a, b in ((prof[2], prof[3]), (prof[3], prof[4])):
                p, q = _pt(a, b, 0.3), _pt(a, b, 0.62)
                m.add(prism_y([(p[0], p[1] + 0.1), (q[0], q[1] + 0.1), (q[0], q[1] + 0.6),
                               (p[0], p[1] + 0.6)], y, y + 6.0,
                              _WARM if y == 39.0 else P.glass, shine=0.7, outline=False))
        for k in range(6):                                            # rolled door slats
            m.add(box_at(16.8, 71.9, 5.0 + k * 3.0, 59.2, 72.0, 5.5 + k * 3.0, P.gun,
                         outline=False))
        for x in (31.0, 41.0):
            m.add(box_at(x, 71.9, 15.0, x + 4.0, 72.05, 18.0, _WARM, emissive=True, outline=False))
        m.add(_crate(68.0, 80.0, 2.0, 5.0, P), _crate(75.0, 82.0, 2.0, 6.0, P, P.olive))
        for x, c in ((84.0, P.red), (88.0, P.olive), (86.0, P.hazard)):
            m.add(_barrel(x, 84.0 + (x % 3), 2.0, P, c))
        for k in range(3):                                            # track links laid out
            m.add(box_at(66.0 + k * 3.2, 89.0, 2.0, 68.4 + k * 3.2, 91.6, 2.8, P.tire))
        m.add(cyl_between((4.6, 40.0, 4.6), (4.6, 62.0, 4.6), 1.2, 7, P.metal2, outline=False))
    elif role == "vehicle_factory":
        for eave, ridge, n in (((72, 22), (42, 34), 4), ((12, 22), (42, 34), 3)):
            _pitched(m, rng, 4, 60, eave, ridge, P.rust, P, 6.4, n)
        for x in (12.0, 50.0):                                        # ridge ventilators
            m.add(cylinder(2.2, 2.6, 8, P.metal, x=x, y=42.0, z=34.2))
            m.add(cylinder(3.0, 0.8, 8, P.metal2, x=x, y=42.0, z=36.8))
        for k in range(5):                                            # shed roof corrugation
            x = 60.0 + k * 5.8
            m.add(prism_y([(x, 20.65 - k * 0.58), (x + 0.8, 20.57 - k * 0.58),
                           (x + 0.8, 20.95 - k * 0.58), (x, 21.05 - k * 0.58)], 29.0, 63.0,
                          mix(P.metal, (30, 26, 22), 0.3), outline=False))
        m.add(box_at(20.0, 70.4, 2.0, 40.0, 70.6, 12.0, (255, 176, 84), emissive=True,
                     outline=False))                                 # welding glow in the hall
        m.add(box_at(29.0, 70.6, 2.0, 30.4, 70.8, 12.0, P.dark, outline=False))
        m.add(_crate(60.0, 84.0, 1.5, 5.0, P, P.olive))
        for x, y in ((26.0, 80.0), (33.0, 86.0)):                     # a stripped engine, axles
            m.add(_cham(x - 3, y - 2, 1.5, x + 3, y + 2, 4.6, P.metal, 0.4))
            m.add(cylinder(0.8, 1.2, 6, P.gun, x=x - 1, y=y, z=4.6))
    elif role == "barracks" and coal:
        prof = [(30 + 17 * math.cos(math.pi * i / 9), 1.5 + 17 * math.sin(math.pi * i / 9))
                for i in range(10)][::-1]
        _arch_ribs(m, prof[1:9], (9.0, 16.5, 24.0, 31.5, 39.0), mix(P.main, (30, 32, 20), 0.3),
                   0.9)
        for y in (12.0, 27.0):                                        # roof windows
            a, b = _pt(prof[6], prof[7], 0.2), _pt(prof[6], prof[7], 0.8)
            m.add(prism_y([(a[0], a[1] + 0.2), (b[0], b[1] + 0.2), (b[0], b[1] + 0.8),
                           (a[0], a[1] + 0.8)], y, y + 3.6, _WARM, outline=False))
        m.add(box_at(27.0, 45.6, 0.06 + 1.5, 33.0, 61.0, 1.7, mix(P.concrete, P.white, 0.2),
                     outline=False))                                 # path
        for x in (8.0, 50.0):
            m.add(cylinder(0.4, 9.0, 5, P.metal, x=x, y=46.0, z=1.5))
            m.add(box_at(x - 1.0, 45.4, 10.5, x + 1.0, 46.8, 11.3, P.light, emissive=True,
                         fragile=True))
        m.add(_barrel(8.0, 12.0, 1.5, P, P.olive), _barrel(8.4, 17.0, 1.5, P))
    elif role == "barracks":
        for x in (10.0, 15.0, 21.0, 26.0):                            # canvas seams, patches
            _slope(m, 6, 36, _pt((30, 1.2), (18, 17), (x - 6) / 24.0),
                   _pt((30, 1.2), (18, 17), (x - 6) / 24.0 + 0.03), (120, 30, 24))
        _slope(m, 28, 33, (25, 7.8), (21, 13.05), P.khaki, 0.36)
        for k in range(5):                                            # guy ropes and pegs
            x = 8.0 + k * 6.5
            m.add(beam((x, 30.0, 1.4), (x, 34.0, 1.3), 0.3, 0.2, P.bone, outline=False))
        for y in (14.0, 22.0, 30.0):
            for (xa, xb) in ((38, 49), (60, 49)):
                m.add(prism_y([(xa, 1.25), (xb, 15.05), (xb, 15.4), (xa, 1.6)], y, y + 0.8,
                              mix(P.khaki, (60, 44, 28), 0.4), outline=False))
        for a in range(5):                                            # fire ring stones
            m.add(cylinder(0.8, 0.8, 5, P.concrete3, x=44 + 4.2 * math.cos(a * 1.25),
                           y=50 + 4.2 * math.sin(a * 1.25), z=1.26, outline=False))
        m.add(box_at(30.0, 41.0, 1.3, 38.0, 43.4, 2.8, P.wood))       # bench
    elif role == "repair_station" and coal:
        eave, ridge = (29.4, 18.4), (15.7, 22.0)
        _pitched(m, rng, 3, 93, eave, ridge, P.roof, P, 9.0, 0)
        for x in (10.0, 40.0, 70.0):
            m.add(box_at(x + 6.0, 28.9, 5.0, x + 12.0, 29.0, 8.4, _WARM, emissive=True,
                         outline=False))                             # light behind the doors
        for x in (22.0, 40.0, 57.0, 74.0):                            # apron joints, tyre marks
            _flat(m, x, 34.2, x + 0.4, 91.8, 1.9, mix(P.concrete, (40, 36, 30), 0.26))
        for y in (44.0, 84.0):
            _flat(m, 6.2, y, 89.8, y + 0.4, 1.9, mix(P.concrete, (40, 36, 30), 0.26))
        for x in (37.0, 56.0):
            for y0, y1 in ((34.0, 45.8), (47.6, 80.4), (82.2, 92.0)):
                _flat(m, x, y0, x + 2.6, y1, 1.9, mix(P.concrete, (40, 36, 32), 0.4), 0.05)
        for x, y, r in ((44.0, 72.0, 3.2), (54.0, 55.0, 2.4), (26.0, 76.0, 3.0), (71.0, 52.0, 2.6)):
            m.add(cylinder(r, 0.06, 8, mix(P.concrete, (40, 30, 24), 0.42), x=x, y=y, z=1.9,
                           outline=False))
        for x, c in ((22.0, P.red), (25.4, P.hazard), (70.0, P.olive), (73.4, P.red)):
            m.add(_barrel(x, 88.0, 1.9, P, c, r=1.3, h=3.2))
        for k in range(3):
            m.add(cylinder(2.4, 1.2, 9, P.tire, x=30.6, y=87.6, z=1.9 + k * 1.2))
    elif role == "main_building" and coal:
        # buttresses, a lit window band, parapet, roof plant
        for x in (22.0, 74.0):
            m.add(hull([(x - 1.5, 85.6, 4), (x + 1.5, 85.6, 4), (x - 1.5, 87.4, 4),
                        (x + 1.5, 87.4, 4), (x - 1.3, 82.6, 21), (x + 1.3, 82.6, 21)], P.concrete2))
        for x in (27.0, 67.0):
            m.add(box_at(x - 2.4, 84.6, 13.6, x + 2.4, 85.6, 17.0, P.dark, outline=False))
            m.add(box_at(x - 1.9, 85.6, 14.0, x + 1.9, 85.7, 16.6, _WARM, emissive=True,
                         outline=False))
        for k in range(5):
            m.add(box_at(36.6, 91.6, 5.2 + k * 1.8, 47.4, 91.75, 5.6 + k * 1.8, P.gun,
                         outline=False))
            m.add(box_at(48.6, 91.6, 5.2 + k * 1.8, 59.4, 91.75, 5.6 + k * 1.8, P.gun,
                         outline=False))
        m.add(cylinder(9.0, 0.4, 16, mix(P.concrete2, (40, 36, 30), 0.35), x=66, y=62, z=25.5))
        for x in (33.5, 62.5):
            m.add(box_at(x - 0.9, 91.9, 14.2, x + 0.9, 92.6, 15.8, P.light, emissive=True,
                         fragile=True, outline=False))
    elif role == "main_building":
        m.add(cylinder(9.6, 0.5, 14, mix(P.rust, (30, 22, 16), 0.4), x=62, y=60, z=27.4))
        for x0, x1, z in ((4, 34, 15.0), (62, 92, 12.0)):             # container roof ribs
            for k in range(7):
                x = x0 + 2.4 + k * 4.0
                _flat(m, x, 6.4, x + 1.4, 19.6, z, mix(P.metal, (30, 26, 22), 0.35))
        for x in (26.0, 70.0):                                        # torches at the gate
            m.add(cylinder(0.5, 9.0, 5, P.wood, x=x + 1.0, y=87.0, z=3.0))
            m.add(dome(1.3, 2.4, 6, 2, (255, 150, 50), x=x + 1.0, y=87.0, z=12.0, emissive=True,
                       fragile=True))
    elif role == "power_plant" and coal:
        for a in range(8):                                            # cooling tower ribs
            t = math.pi * (a + 0.5) / 8
            m.add(beam((42 + 15.7 * math.cos(t), 22 + 15.7 * math.sin(t), 2.0),
                       (42 + 12.8 * math.cos(t), 22 + 12.8 * math.sin(t), 9.8), 0.5, 0.5,
                       P.concrete3, outline=False))
        for x in (47.0, 57.0):                                        # power lines, warning plate
            m.add(cyl_between((x, 51.0, 13.6), (36.0, 48.0, 17.2), 0.2, 4, P.black,
                              outline=False, fragile=True))
        m.add(box_at(12.0, 58.6, 5.0, 15.0, 58.75, 8.0, P.hazard, outline=False))
    elif role == "refinery" and coal:
        for cx, cy, r, z in ((16, 20, 11, 20.0), (40, 16, 8.5, 15.5)):  # ladders, rail rings
            m.add(box_at(cx - 0.9, cy + r, 2.0, cx + 0.9, cy + r + 0.6, z, P.hazard, outline=False))
        for k in range(4):
            y = 45.0 + k * 3.0
            m.add(box_at(15.0, y, 6.0, 33.0, y + 0.6, 6.3, P.gun, outline=False))
        for y in (32.0, 35.0):                                        # pipe rack along the yard
            m.add(cyl_between((6.0, y, 4.4), (56.0, y, 4.4), 0.8, 6,
                              P.metal2 if y == 32.0 else P.khaki, outline=False))
        for x in (10.0, 26.0, 42.0, 54.0):
            m.add(box_at(x, 30.8, 2.0, x + 1.0, 36.2, 3.6, P.gun))
        m.add(cylinder(1.4, 0.6, 8, P.red, x=30.0, y=32.0, z=5.2, outline=False))
        for x in (40.0, 45.0, 50.0):
            m.add(_barrel(x, 54.0 + (x % 4), 2.0, P, P.blue if x == 45.0 else P.red))
    elif role == "refinery":
        for y in (33.0, 36.0):
            m.add(cyl_between((8.0, y, 4.0), (56.0, y, 4.0), 0.9, 6,
                              P.rust3 if y == 33.0 else P.metal2, outline=False))
        for x in (12.0, 30.0, 48.0):
            m.add(box_at(x, 31.6, 1.5, x + 1.2, 37.4, 3.1, P.wood))
        _pitched(m, rng, 75, 93, (28, 11), (16, 15), P.rust2, P, 4.2, 1)
        m.add(box_at(34.0, 42.0, 1.5, 48.0, 49.0, 5.5, P.metal))      # settling vat
        m.add(box_at(35.0, 43.0, 5.5, 47.0, 48.0, 5.6, (34, 26, 20), shine=0.5, outline=False))
    elif role == "power_plant":
        for x in range(6, 33, 5):                                     # canvas folds
            _slope(m, x, x + 0.6, (42, 21), (34, 26), (120, 28, 22))
        for k in range(4):
            m.add(cyl_between((9.0 + k * 6, 50.0, 14.6), (9.0 + k * 6, 53.6, 11.0), 0.8, 6,
                              P.metal2, outline=False))
        m.add(cyl_between((33.6, 42.0, 9.0), (43.0, 20.0, 5.0), 0.6, 6, P.black, outline=False))
        for x in (50.0, 55.0):                                        # battery bank
            m.add(box_at(x, 24.0, 1.5, x + 4.0, 28.0, 4.6, P.black))
            m.add(box_at(x + 0.6, 25.0, 4.6, x + 1.6, 26.0, 5.2, P.red, outline=False))
    elif role == "science_center" and not coal:
        for x, y in ((70.0, 60.0), (78.0, 58.0)):                     # specimen tanks
            m.add(cylinder(2.6, 1.4, 9, P.gun, x=x, y=y, z=1.2))
            m.add(cylinder(2.2, 5.0, 9, (120, 230, 140), x=x, y=y, z=2.6, shine=0.8,
                           outline=False))
            m.add(cylinder(2.6, 1.0, 9, P.metal2, x=x, y=y, z=7.6))
        m.add(box_at(62.0, 72.0, 1.2, 76.0, 80.0, 5.0, P.wood))       # work bench
        m.add(box_at(64.0, 74.0, 5.0, 68.0, 77.0, 7.0, P.metal2))
        m.add(cylinder(0.8, 1.4, 6, (120, 255, 110), x=72.0, y=76.0, z=5.0, emissive=True))
    elif role == "heliport":
        for a in range(4):                                            # joints and rotor wash
            t = a * math.pi / 2
            m.add(beam((28 + 19.5 * math.cos(t), 34 + 19.5 * math.sin(t), 3.03),
                       (28 + 22.6 * math.cos(t), 34 + 22.6 * math.sin(t), 3.03), 0.5, 0.06,
                       mix(P.concrete, (40, 36, 30), 0.4), outline=False))
        for x, y, r in ((28.0, 25.0, 2.4), (24.0, 41.0, 1.8), (34.0, 39.0, 2.0)):
            m.add(cylinder(r, 0.06, 8, mix(P.concrete, (40, 34, 28), 0.3), x=x, y=y, z=3.0,
                           outline=False))
        m.add(cyl_between((52.0, 34.0, 1.0), (50.0, 40.0, 1.0), 0.5, 6, P.black, outline=False))
        m.add(_crate(57.0, 45.0, 0.0, 4.5, P, P.olive), _barrel(57.0, 24.0, 0.0, P, P.red))
    elif role == "garrison_station":
        roof = (150, 82, 60)
        _pitched(m, rng, 4, 124, (60, 16), (33, 26), roof, P, 9, 5, tin=False)
        _pitched(m, rng, 4, 124, (6, 16), (33, 26), roof, P, 9, 3, tin=False)
        for x in (26.0, 98.0):                                        # chimneys, a hole
            m.add(box_at(x, 38.0, 22.0, x + 5.0, 42.0, 31.0, _OW.brick2))
            m.add(box_at(x - 0.5, 37.5, 31.0, x + 5.5, 42.5, 32.0, _OW.concrete))
        _slope(m, 78, 90, _pt((60, 16), (33, 26), 0.34), _pt((60, 16), (33, 26), 0.66), _OW.dark,
               0.7, 0.1)
        for k in range(3):                                            # bare rafters in it
            _slope(m, 80.0 + k * 3.4, 80.9 + k * 3.4, _pt((60, 16), (33, 26), 0.34),
                   _pt((60, 16), (33, 26), 0.66), _OW.wood, 0.82, 0.2)
        for x in range(8, 124, 8):                                    # canopy sheets
            _flat(m, x, 58.2, x + 0.6, 66.8, 14.4, _OW.concrete3)
    elif role == "garrison_airport":
        prof = [(60, 18), (54, 22), (44, 24.5), (32, 25.5), (20, 24.5), (10, 22)]
        for x in range(9, 124, 10):                                   # standing seams
            for a, b in zip(prof, prof[1:]):
                _slope(m, x, x + 0.8, a, b, mix(_OW.metal2, (40, 40, 40), 0.4))
        for x in (24, 44, 74, 94):                                    # roof lights, one smashed
            _slope(m, x, x + 7, _pt(prof[2], prof[3], 0.1), _pt(prof[2], prof[3], 0.9),
                   _OW.dark if x == 74 else _OW.glass2, 0.4, 0.2)
        for x0, x1, i in ((52, 62, 1), (104, 112, 2), (12, 20, 3)):   # rust
            _slope(m, x0, x1, _pt(prof[i], prof[i + 1], 0.1), _pt(prof[i], prof[i + 1], 0.8),
                   mix(_OW.rust, _OW.metal2, 0.35), 0.36, 0.12)
    elif role == "garrison_nuclear":
        cx = cy = 48.0
        for a in range(10):                                           # buttresses of the drum
            t = math.tau * (a + 0.5) / 10
            if math.sin(t) > 0.85:
                continue
            m.add(beam((cx + 36.6 * math.cos(t), cy + 36.6 * math.sin(t), 1.2),
                       (cx + 36.6 * math.cos(t), cy + 36.6 * math.sin(t), 27.0), 2.4, 1.6,
                       _OW.concrete2, outline=False))
        for a in range(12):                                           # dome seams, rain streaks
            t = math.tau * a / 12
            p = [(cx + 36.2 * math.cos(q) * math.cos(t), cy + 36.2 * math.cos(q) * math.sin(t),
                  27.2 + 18.2 * math.sin(q)) for q in (0.02, 0.52, 1.05)]
            for u, v in zip(p, p[1:]):
                m.add(beam(u, v, 0.7, 0.5, mix(_OW.concrete2, (36, 32, 28), 0.4), outline=False))
        for x in (18.0, 74.0):                                        # hazard drums
            for k in range(2):
                m.add(_barrel(x + k * 3.4, 90.0, 1.2, P, _OW.yellow, r=1.4, h=3.6))


def _dress(m: Model, f: str, role: str, P, w: int, h: int) -> None:
    """The common finish of the buildings; what is there stays where it is."""
    for p in m.parts:
        if len(p.faces) >= 20 and not p.emissive:
            p.outline = False                         # round shapes without facet lines
    if role in _UNDRESSED:
        return
    parts = list(m.parts)
    coal = f == "coalition"
    old = role.startswith("garrison_")
    rng = random.Random(sum(map(ord, f + role)) * 7 + 106)
    _role_details(m, f, role, P)
    if role != "heliport":
        _dress_ground(m, parts, rng, coal or old, w * T, h * T)
    parts = list(m.parts)
    for p in parts:
        if p.team or p.emissive or p.fragile or p.shine:
            continue
        b = _box_bounds(p)
        if b is None:
            continue
        lx, ly, lz = b[3] - b[0], b[4] - b[1], b[5] - b[2]
        if b[5] >= 8 and min(lx, ly) >= 12 and lx * ly >= 200:
            _dress_roof(m, b, p.color, [q for q in parts if q is not p], rng, P, coal or old,
                        role not in _NO_FITTINGS)
        if lz >= 7 and lx >= 12 and ly >= 6 and role not in (
                "garrison_hospital", "garrison_station", "garrison_airport"):
            _dress_wall(m, b, p.color, [q for q in parts if q is not p], rng, P, coal or old,
                        not old)


# ---------------------------------------------------------------------------
# public cached accessors
# ---------------------------------------------------------------------------

_unit_cache: Dict[Tuple[str, str], UnitModel] = {}
_building_cache: Dict[Tuple[str, str], BuildingModel] = {}


def unit_model(faction: str, role: str) -> UnitModel:
    """The (cached) 3D model of a unit."""
    key = (faction, role)
    um = _unit_cache.get(key)
    if um is None:
        um = _UNIT_BUILDERS[role](faction, palette(faction))
        _unit_cache[key] = um
    return um


def building_model(faction: str, role: str) -> BuildingModel:
    """The (cached) 3D models of a building: complete, construction site, damaged."""
    key = (faction, role)
    bm = _building_cache.get(key)
    if bm is None:
        P = _building_paint(palette(faction), faction)
        m, turret, mount, emitters, height, extra = _norm_building(
            _BUILDING_BUILDERS[role](faction, P))
        w, h = data.building_def(faction, role).footprint
        _dress(m, faction, role, P, w, h)
        seed = sum(map(ord, faction + role))
        bm = BuildingModel(
            complete=m,
            construct=extra.get("construct") or make_construction(m, w, h, height, P, seed),
            damaged=extra.get("damaged") or make_damaged(m, w, h, P, seed),
            footprint=(w, h), height=height, turret=turret, turret_mount=mount,
            emitters=list(emitters), spinner=extra.get("spinner"),
            spinner_mount=extra.get("spinner_mount"),
            tool_points=list(extra.get("tool_points", ())),
            overlays=dict(extra.get("overlays", {})),
            fire_points=list(extra.get("fire_points", ())),
            crane=extra.get("crane"))
        _building_cache[key] = bm
    return bm
