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
from .settings import TILE

__all__ = ["UnitModel", "BuildingModel", "unit_model", "building_model", "model_key",
           "palette"]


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
    """
    body: Model
    turret: Optional[Model] = None
    turret_mount: Tuple[float, float] = (0.0, 0.0)
    rotor: Optional[Tuple[float, float, float, float, int]] = None
    walk: Optional[List[Model]] = None
    muzzle: Tuple[float, float] = (8.0, 6.0)


@dataclass
class BuildingModel:
    """3D description of a building in its three looks.

    ``turret_mount`` is the turret pivot (x, y) in footprint coordinates;
    ``emitters`` are (x, y, z, kind) ambient emitter points in footprint
    coordinates; kind is "smoke" (dark), "steam" (light) or "flame".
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

def _wheel(x, y, r, w, P, n=10, hub=True) -> List[Part]:
    """Wheel with axis along y centred at (x, y), touching the ground."""
    parts = [cyl_between((x, y - w / 2, r), (x, y + w / 2, r), r, n, P.tire)]
    if hub:
        s = 1 if y > 0 else -1
        yo = y + s * w / 2
        parts.append(cyl_between((x, yo, r), (x, yo + s * 0.35, r), r * 0.5, 6, P.metal2))
    return parts


def _track(x0, x1, yc, w, h, P, wheels=4) -> List[Part]:
    """Side track (tread band with outer road wheels)."""
    prof = [(x0, h * 0.5), (x0 + h * 0.45, 0.0), (x1 - h * 0.45, 0.0), (x1, h * 0.5),
            (x1 - h * 0.2, h), (x0 + h * 0.2, h)]
    parts = [prism_y(prof, yc - w / 2, yc + w / 2, P.tire)]
    s = 1 if yc > 0 else -1
    yo = yc + s * w / 2
    for i in range(wheels):
        x = x0 + h * 0.6 + (x1 - x0 - h * 1.2) * i / max(1, wheels - 1)
        parts.append(cyl_between((x, yo, h * 0.45), (x, yo + s * 0.4, h * 0.45), h * 0.32, 8,
                                 P.metal))
    return parts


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

def _humanoid(f, P, kind: str, stride: float = 0.0) -> Model:
    """Generic infantry figure facing +x. ``stride`` swings the legs (radians)."""
    coal = f == "coalition"
    m = Model()
    hip = 5.6
    uni = P.main if coal else P.main2
    pants = P.pants
    boots = P.black
    for side, swing in ((-1, stride), (1, -stride)):
        y0, y1 = (-2.1, -0.5) if side < 0 else (0.5, 2.1)
        leg = box_at(-0.8, y0, 1.2, 0.8, y1, hip, pants)
        boot = box_at(-0.9, y0 - 0.05, 0.0, 1.3, y1 + 0.05, 1.2, boots)
        if swing:
            leg = leg.rot_y(swing, 0.0, hip)
            boot = boot.rot_y(swing, 0.0, hip)
        m.add(leg, boot)
    # torso + belt
    m.add(box_at(-1.3, -2.3, hip, 1.3, 2.3, hip + 0.9, P.dark))
    if coal:
        m.add(tapered_box(2.8, 4.8, 2.6, 4.4, 3.6, uni, z=hip + 0.9))
    else:
        m.add(tapered_box(2.6, 4.6, 2.6, 4.6, 3.6, (100, 72, 46), z=hip + 0.9))   # leather vest
    top = hip + 4.5
    # shoulders (team colour pads)
    for s in (-1, 1):
        m.add(box_at(-1.1, s * 2.2 if s > 0 else -3.1, top - 1.3, 1.1,
                     3.1 if s > 0 else -2.2, top, (0, 0, 0), team=True))
    # arms holding the weapon forward
    arm_col = uni if coal else P.skin
    m.add(beam((0.2, -2.7, top - 0.8), (2.6, -1.4, top - 2.2), 1.1, 1.1, arm_col))
    m.add(beam((0.2, 2.7, top - 0.8), (2.4, 1.6, top - 2.0), 1.1, 1.1, arm_col))
    # backpack
    if kind == "medic":
        m.add(box_at(-3.0, -1.7, hip + 0.8, -1.3, 1.7, top + 0.2, P.white))
        m.add(box_at(-2.75, -0.35, top + 0.2, -1.55, 0.35, top + 0.45, P.red))
        m.add(box_at(-2.5, -1.2, top + 0.2, -1.8, 1.2, top + 0.45, P.red))
    else:
        m.add(box_at(-2.6, -1.6, hip + 1.2, -1.3, 1.6, top - 0.3, P.dark if coal else P.cloth))
    # neck + head
    m.add(box_at(-0.6, -0.6, top, 0.6, 0.6, top + 0.5, P.skin))
    head = hull([(x, y, z) for x in (-1.1, 1.1) for y in (-1.0, 1.0) for z in (top + 0.5, top + 2.4)]
                + [(1.35, 0, top + 1.4), (0, 0, top + 2.7)], P.skin)
    m.add(head)
    htop = top + 1.6
    if coal:
        hcol = P.white if kind == "medic" else P.helmet
        m.add(dome(1.75, 1.5, 8, 2, hcol, z=htop))
        m.add(box_at(-1.9, -1.9, htop - 0.15, 1.9, 1.9, htop + 0.05, hcol))
        if kind == "medic":
            m.add(box_at(-0.9, -0.25, htop + 1.5, 0.9, 0.25, htop + 1.7, P.red))
            m.add(box_at(-0.25, -0.9, htop + 1.5, 0.25, 0.9, htop + 1.7, P.red))
        else:
            m.add(box_at(-0.3, -1.4, htop + 1.45, 0.3, 1.4, htop + 1.65, (0, 0, 0), team=True))
    else:
        # bandana (team) + mohawk / goggles
        m.add(box_at(-1.2, -1.1, top + 1.7, 1.2, 1.1, top + 2.3,
                     P.white if kind == "medic" else (0, 0, 0), team=kind != "medic"))
        if kind == "medic":
            m.add(box_at(0.2, -0.3, top + 2.3, 0.8, 0.3, top + 2.6, P.red))
        else:
            m.add(box_at(-1.0, -0.35, top + 2.4, 1.0, 0.35, top + 3.6, P.dark))
        m.add(box_at(1.05, -0.9, top + 1.2, 1.3, 0.9, top + 1.6, (40, 40, 40), shine=0.6))
        # spiked shoulder pad
        m.add(_spike((0.0, -2.8, top), (0.0, -3.4, top + 2.0), 0.5, P.metal2))
    # weapon
    if kind == "soldier":
        m.add(beam((-0.4, 1.5, top - 2.0), (5.8, 1.2, top - 2.3), 0.8, 1.0, P.gun))
        m.add(box_at(1.4, 1.0, top - 3.4, 2.0, 1.6, top - 2.4, P.gun))  # magazine
    elif kind == "rocket":
        tube = P.main2 if coal else P.rust
        m.add(cyl_between((-4.6, 2.0, top + 0.4), (4.2, 2.0, top + 0.9), 1.15, 8, tube))
        m.add(cyl_between((4.2, 2.0, top + 0.9), (5.0, 2.0, top + 0.95), 1.3, 8, (0, 0, 0),
                          team=True))
        if coal:
            m.add(cyl_between((-5.2, 2.0, top + 0.37), (-4.6, 2.0, top + 0.4), 1.3, 8, P.gun))
        else:
            m.add(cyl_between((5.0, 2.0, top + 0.95), (7.0, 2.0, top + 1.0), 0.9, 6, P.metal2,
                              r1=0.0))
        m.add(box_at(0.6, 1.5, top - 1.6, 1.4, 2.4, top - 0.2, P.gun))  # grip
    elif kind == "medic":
        m.add(box_at(1.2, 1.4, top - 3.6, 3.0, 2.8, top - 2.0, P.white))  # med kit
        m.add(box_at(1.7, 2.8, top - 3.1, 2.5, 2.95, top - 2.5, P.red))
    return m


_INFANTRY_SCALE = 1.2   # figures slightly larger than life for readability


def _infantry(f, P, kind) -> UnitModel:
    k = _INFANTRY_SCALE
    body = _humanoid(f, P, kind).scale(k)
    walk = [_humanoid(f, P, kind, 0.45).scale(k), _humanoid(f, P, kind, -0.45).scale(k)]
    mx, mz = {"soldier": (6.0, 7.6), "rocket": (6.0, 11.0), "medic": (2.0, 7.0)}[kind]
    return UnitModel(body=body, walk=walk, muzzle=(mx * k, mz * k))


# ---------------------------------------------------------------------------
# vehicles
# ---------------------------------------------------------------------------

def _bulldozer(f, P) -> UnitModel:
    coal = f == "coalition"
    m = Model()
    body = P.main if coal else P.rust
    blade = P.hazard if coal else P.rust3
    for yc in (-6.4, 6.4):
        m.add(_track(-10.5, 7.5, yc, 4.2, 5.0, P, 4))
    m.add(box_at(-9.5, -4.3, 2.5, 6.0, 4.3, 8.0, body))
    # engine hood (sloped front)
    m.add(prism_y([(0.0, 8.0), (6.0, 8.0), (7.6, 6.2), (7.6, 4.0), (6.0, 4.0)],
                  -4.0, 4.0, body))
    # fenders over the tracks
    for s in (-1, 1):
        m.add(box_at(-11, s * 4.3 if s > 0 else -8.8, 5.0, 8,
                     8.8 if s > 0 else -4.3, 5.8, P.dark if coal else P.rust2))
    # cab (ROPS) with glass and a team-coloured roof
    m.add(box_at(-8.5, -3.8, 8.0, -1.2, 3.8, 13.2, P.glass, shine=0.8))
    for px in (-8.3, -1.6):
        for py in (-3.7, 3.7):
            m.add(beam((px, py, 8.0), (px, py, 14.2), 0.8, 0.8, P.gun))
    m.add(box_at(-9.2, -4.4, 14.0, -0.8, 4.4, 15.0, (0, 0, 0), team=True))
    # exhaust
    m.add(cylinder(0.7, 6.5, 6, P.gun, x=3.5, y=-2.4, z=8.0))
    if not coal:
        m.add(cylinder(0.8, 5.0, 6, P.metal, x=3.5, y=2.4, z=8.0))
        m.add(box_at(-7, -4.6, 6, -3, -4.3, 8, P.plate))
        m.add(box_at(1, 4.3, 3.5, 5, 4.6, 6.5, P.rust3))
    else:
        m.add(box_at(-9.6, -4.4, 6.0, 6.0, -4.3, 6.8, P.hazard))
        m.add(box_at(-9.6, 4.3, 6.0, 6.0, 4.4, 6.8, P.hazard))
    # push arms + blade
    for s in (-1, 1):
        m.add(beam((4.0, s * 7.2, 3.2), (10.4, s * 7.2, 2.6), 1.2, 1.4, P.gun))
    m.add(prism_y([(10.2, 0.2), (12.2, 0.2), (11.6, 4.2), (10.2, 4.6)], -9.6, 9.6, blade))
    m.add(prism_y([(10.2, 4.6), (11.6, 4.2), (12.6, 7.6), (11.4, 7.9)], -9.6, 9.6, blade))
    m.add(prism_y([(12.2, 0.2), (13.2, 0.0), (13.0, 1.0), (12.0, 1.4)], -9.8, 9.8, P.metal2))
    if coal:
        for i, y in enumerate((-7.5, -3.0, 1.5, 6.0)):
            m.add(beam((11.95, y, 4.4), (12.95, y + 1.5, 7.0), 1.0, 0.3, P.black))
    else:
        for y in (-7.0, -2.5, 2.5, 7.0):
            m.add(_spike((12.4, y, 6.0), (15.2, y, 6.3), 0.7, P.metal2))
    return UnitModel(body=m, muzzle=(12.0, 4.0))


def _harvester(f, P) -> UnitModel:
    coal = f == "coalition"
    m = Model()
    tank = P.metal if coal else P.rust2
    cab = P.main if coal else P.rust
    m.add(box_at(-14.5, -5.0, 2.4, 14.5, 5.0, 4.6, P.gun))
    for x in (10.2, -4.0, -10.0):
        for y in (-6.4, 6.4):
            m.add(_wheel(x, y, 3.2, 2.9, P))
    # mudguards
    for x0, x1 in ((6.6, 13.8), (-13.6, -0.4)):
        for s in (-1, 1):
            m.add(box_at(x0, 5.0 if s > 0 else -8.0, 6.4, x1, 8.0 if s > 0 else -5.0, 7.0,
                         P.dark))
    # cab
    m.add(prism_y([(7.2, 4.6), (14.8, 4.6), (15.4, 7.8), (13.4, 8.6), (12.0, 13.0), (7.2, 13.0)],
                  -6.0, 6.0, cab))
    m.add(_glass_panel((12.15, 0, 12.8), (13.3, 0, 8.9), 10.6, P))
    m.add(box_at(7.0, -6.2, 13.0, 12.2, 6.2, 13.8, (0, 0, 0), team=True))
    m.add(box_at(15.0, -5.2, 4.2, 15.9, 5.2, 6.4, P.metal2))  # bumper
    if not coal:
        for y in (-4.0, 0.0, 4.0):
            m.add(_spike((15.9, y, 5.3), (18.0, y, 5.3), 0.6, P.metal2))
        m.add(cylinder(0.8, 8.0, 6, P.gun, x=7.8, y=-5.0, z=8.0))
    else:
        m.add(cylinder(0.7, 7.0, 6, P.gun, x=7.8, y=-5.0, z=8.0))
    # oil tank, built from segments along x (team bands)
    cz, r = 11.0, 6.2
    segs = [(-14.2, -10.5, tank, False), (-10.5, -9.0, (0, 0, 0), True),
            (-9.0, 1.0, tank, False), (1.0, 2.5, (0, 0, 0), True), (2.5, 6.0, tank, False)]
    for x0, x1, col, team in segs:
        m.add(cyl_between((x0, 0, cz), (x1, 0, cz), r, 12, col, team=team))
    m.add(cyl_between((6.0, 0, cz), (6.8, 0, cz), r, 12, P.metal2, r1=4.0))
    m.add(cyl_between((-15.0, 0, cz), (-14.2, 0, cz), 4.0, 12, P.metal2, r1=r))
    # cradle, hatch, hose
    m.add(box_at(-13, -4.5, 4.6, -11, 4.5, 6.0, P.gun), box_at(2.8, -4.5, 4.6, 4.8, 4.5, 6.0, P.gun))
    m.add(cylinder(1.7, 1.2, 8, P.metal2, x=-4.0, y=0, z=cz + r - 0.3))
    m.add(cyl_between((-15.2, 2.0, 7.0), (-15.2, 2.0, 3.0), 1.0, 6, P.black))
    if not coal:
        m.add(box_at(-7, -5.6, 14.0, -2, -1.5, 17.0, P.plate))  # welded patch
        m.add(box_at(-13, 1.8, 12.5, -9.5, 5.2, 15.8, P.rust3))
    return UnitModel(body=m, muzzle=(15.0, 5.0))


def _buggy(f, P) -> UnitModel:
    coal = f == "coalition"
    m = Model()
    body = P.khaki if coal else P.rust
    m.add(prism_y([(-8.0, 2.4), (7.4, 2.4), (9.6, 3.8), (7.6, 5.4), (-6.8, 5.4), (-8.6, 4.6)],
                  -4.0, 4.0, body))
    for x in (5.6, -5.2):
        for y in (-5.4, 5.4):
            m.add(_wheel(x, y, 3.3, 2.8, P))
    # hood team panel
    m.add(box_at(3.4, -3.2, 5.4, 7.4, 3.2, 5.9, (0, 0, 0), team=True))
    # seats + driver
    m.add(box_at(-3.2, -3.0, 5.4, -0.8, -0.6, 7.6, P.dark))
    m.add(box_at(-1.6, -2.6, 7.6, 0.2, -1.0, 9.2, P.skin))
    m.add(dome(1.1, 1.0, 6, 1, P.helmet if coal else (0, 0, 0), x=-0.7, y=-1.8, z=9.2,
               team=not coal))
    # engine at the rear
    m.add(box_at(-8.4, -2.6, 5.4, -4.6, 2.6, 7.6, P.metal))
    # roll cage
    cage = P.gun
    for x0, x1 in ((-4.2, -3.6), (2.4, 1.6)):
        for s in (-1, 1):
            m.add(beam((x0, s * 3.6, 5.4), (x1, s * 3.0, 10.0), 0.7, 0.7, cage))
    for s in (-1, 1):
        m.add(beam((-3.6, s * 3.0, 10.0), (1.6, s * 3.0, 10.0), 0.7, 0.7, cage))
    for x in (-3.6, 1.6):
        m.add(beam((x, -3.0, 10.0), (x, 3.0, 10.0), 0.7, 0.7, cage))
    if coal:
        m.add(cyl_between((-8.6, 0, 5.0), (-8.6, 0, 7.4), 2.2, 10, P.tire))  # spare wheel
    else:
        for y in (-1.8, 1.8):
            m.add(cylinder(0.7, 5.0, 6, P.metal2, x=-7.6, y=y, z=7.6))
        for y in (-3.0, 0.0, 3.0):
            m.add(_spike((9.4, y, 3.8), (12.4, y, 3.8), 0.6, P.metal2))
        m.add(box_at(-6.6, 4.0, 3.0, -1.0, 4.4, 5.0, P.plate))
    # MG turret on the cage
    t = Model()
    t.add(cylinder(1.3, 0.8, 8, P.gun, z=10.2))
    t.add(box_at(-1.6, -0.9, 11.0, 1.8, 0.9, 12.4, P.metal))
    t.add(cyl_between((1.8, 0.0, 11.8), (7.4, 0.0, 11.8), 0.45, 6, P.gun))
    t.add(box_at(-0.8, 0.9, 10.9, 0.8, 2.0, 11.9, P.dark))  # ammo box
    if coal:
        t.add(box_at(1.0, -1.8, 10.6, 1.5, 1.8, 13.0, P.main))   # gun shield
    else:
        t.add(box_at(1.0, -1.6, 10.6, 1.5, 1.6, 12.8, P.plate))
    return UnitModel(body=m, turret=t, turret_mount=(-1.0, 0.0), muzzle=(7.4, 11.8))


def _cannon_truck(f, P) -> UnitModel:
    coal = f == "coalition"
    m = Model()
    body = P.main if coal else P.rust
    bed = P.main2 if coal else P.plate
    m.add(box_at(-12.5, -4.6, 2.2, 12.5, 4.6, 4.0, P.gun))
    for x in (8.6, -3.8, -9.0):
        for y in (-5.8, 5.8):
            m.add(_wheel(x, y, 3.0, 2.7, P))
    m.add(prism_y([(5.0, 4.0), (12.6, 4.0), (13.4, 7.2), (11.2, 8.2), (10.0, 12.0), (5.0, 12.0)],
                  -5.2, 5.2, body))
    m.add(_glass_panel((10.15, 0, 11.8), (11.15, 0, 8.4), 9.0, P))
    m.add(box_at(13.2, -4.6, 3.6, 14.0, 4.6, 5.8, P.metal2))
    # armoured bed (tapered)
    m.add(tapered_box(17.0, 12.4, 15.6, 10.6, 5.0, bed, x=-3.8, z=4.0))
    m.add(box_at(-11.8, -4.8, 9.0, 4.2, 4.8, 9.6, P.dark))
    # team stripes on the cab roof and bed sides
    m.add(box_at(5.0, -5.3, 12.0, 9.6, 5.3, 12.7, (0, 0, 0), team=True))
    for s in (-1, 1):
        y0 = 6.1 if s > 0 else -6.5
        m.add(box_at(-10.0, y0, 5.2, 1.0, y0 + 0.4, 7.0, (0, 0, 0), team=True))
    if not coal:
        m.add(box_at(-12.6, 5.0, 4.5, -7.0, 5.5, 8.5, P.rust3))
        m.add(box_at(-2.0, -6.0, 4.4, 2.6, -5.5, 8.0, P.blue))
        m.add(cylinder(0.8, 6.0, 6, P.gun, x=6.0, y=-4.0, z=12.0))
        for y in (-3.2, 3.2):
            m.add(_spike((14.0, y, 4.6), (16.6, y, 4.6), 0.6, P.metal2))
    else:
        m.add(cylinder(0.6, 4.0, 6, P.gun, x=6.0, y=-4.0, z=12.0))
    # turret
    t = Model()
    tc = P.main if coal else P.rust3
    t.add(cylinder(3.6, 1.0, 10, P.gun, z=9.6))
    if coal:
        t.add(hull([(3.8, -2.4, 10.6), (3.8, 2.4, 10.6), (-4.2, -3.6, 10.6), (-4.2, 3.6, 10.6),
                    (2.6, -2.0, 13.6), (2.6, 2.0, 13.6), (-3.8, -3.0, 13.8), (-3.8, 3.0, 13.8)],
                   tc))
        t.add(box_at(-3.0, -2.0, 13.8, -0.4, 2.0, 14.4, (0, 0, 0), team=True))
    else:
        t.add(box_at(-4.0, -3.4, 10.6, 3.0, 3.4, 13.8, tc))
        t.add(beam((3.0, -3.4, 10.6), (4.4, -3.4, 13.4), 0.6, 6.8, P.plate))
        t.add(box_at(-3.6, -2.0, 13.8, -1.0, 2.0, 14.4, (0, 0, 0), team=True))
    t.add(box_at(3.6 if coal else 4.2, -1.2, 11.0, 5.6, 1.2, 13.0, P.gun))
    t.add(cyl_between((5.6, 0, 12.0), (14.6, 0, 12.0), 0.8, 8, P.gun))
    t.add(box_at(14.6, -1.1, 11.2, 16.0, 1.1, 12.8, P.gun))
    return UnitModel(body=m, turret=t, turret_mount=(-4.0, 0.0), muzzle=(16.0, 12.0))


def _aa_jeep(f, P) -> UnitModel:
    coal = f == "coalition"
    m = Model()
    body = P.main if coal else P.rust
    m.add(prism_y([(-9.4, 2.5), (9.0, 2.5), (10.4, 4.4), (10.0, 6.6), (3.6, 7.0), (-9.4, 7.0)],
                  -4.6, 4.6, body))
    for x in (6.2, -5.6):
        for y in (-5.8, 5.8):
            m.add(_wheel(x, y, 2.9, 2.6, P))
    m.add(box_at(4.0, -3.4, 6.95, 9.4, 3.4, 7.4, (0, 0, 0), team=True))
    m.add(_glass_panel((3.2, 0, 10.4), (3.8, 0, 7.0), 8.6, P, 0.4))
    m.add(box_at(10.2, -4.4, 3.0, 11.0, 4.4, 5.4, P.metal2))
    # seat + driver
    m.add(box_at(-0.4, -3.6, 7.0, 2.0, -1.0, 8.6, P.dark))
    m.add(box_at(0.4, -3.0, 8.6, 1.8, -1.6, 10.0, P.skin))
    m.add(dome(1.0, 0.9, 6, 1, P.helmet if coal else P.cloth, x=1.1, y=-2.3, z=10.0))
    if coal:
        m.add(cyl_between((-9.8, 0, 3.8), (-9.8, 0, 6.6), 2.0, 10, P.tire))
        m.add(cylinder(0.25, 7.0, 4, P.gun, x=-8.4, y=4.0, z=7.0, fragile=True))
    else:
        m.add(cylinder(0.8, 4.4, 6, P.metal2, x=-8.6, y=-3.0, z=7.0))
        m.add(box_at(-9.0, 4.6, 3.2, -2.0, 5.0, 6.0, P.plate))
        for y in (-3.4, 3.4):
            m.add(_spike((10.6, y, 5.0), (13.2, y, 5.2), 0.6, P.metal2))
    # twin-barrel AA turret
    t = Model()
    tc = P.main2 if coal else P.rust3
    t.add(cylinder(3.3, 0.9, 10, P.gun, z=7.0))
    t.add(box_at(-2.6, -2.2, 7.9, 1.8, 2.2, 10.8, tc))
    for s in (-1, 1):
        t.add(cylinder(1.4, 2.6, 8, P.dark, x=-0.6, y=s * 3.4, z=8.4))   # ammo drums
        t.add(cyl_between((1.8, s * 1.1, 10.0), (9.0, s * 1.1, 13.6), 0.5, 6, P.gun))
        t.add(cyl_between((9.0, s * 1.1, 13.6), (9.8, s * 1.1, 14.0), 0.7, 6, P.gun))
    t.add(box_at(-2.4, -2.3, 10.8, 0.6, 2.3, 11.4, (0, 0, 0), team=True))
    if coal:
        t.add(cylinder(0.35, 2.2, 4, P.gun, x=-1.8, y=0, z=11.4))
        t.add(frustum(0.6, 2.0, 0.8, 8, P.metal2, x=-1.8, y=0, z=13.4))
    return UnitModel(body=m, turret=t, turret_mount=(-4.2, 0.0), muzzle=(9.8, 14.0))


def _heavy(f, P) -> UnitModel:
    coal = f == "coalition"
    m = Model()
    if coal:
        for yc in (-7.6, 7.6):
            m.add(_track(-14.5, 14.5, yc, 5.0, 6.0, P, 5))
        m.add(box_at(-13.5, -5.1, 2.0, 13.5, 5.1, 6.0, P.dark))
        m.add(prism_y([(-14.0, 6.0), (13.0, 6.0), (15.6, 7.4), (11.4, 9.8), (-13.4, 9.8),
                       (-14.6, 8.0)], -10.2, 10.2, P.main))
        m.add(box_at(-13.4, -3.0, 9.8, -10.0, 3.0, 10.6, P.metal))      # engine deck
        for s in (-1, 1):
            m.add(box_at(-12.0, s * 8.0 if s > 0 else -9.6, 9.8, -2.0,
                         9.6 if s > 0 else -8.0, 10.6, P.main2))       # stowage boxes
        m.add(box_at(9.0, -9.0, 9.0, 11.0, 9.0, 9.6, (0, 0, 0), team=True))
        # turret
        t = Model()
        t.add(cylinder(5.4, 0.8, 12, P.dark, z=9.8))
        t.add(hull([(7.0, -3.4, 10.6), (7.0, 3.4, 10.6), (2.0, -6.6, 10.6), (2.0, 6.6, 10.6),
                    (-7.4, -5.6, 10.6), (-7.4, 5.6, 10.6), (6.0, -2.8, 14.0), (6.0, 2.8, 14.0),
                    (1.0, -5.6, 14.8), (1.0, 5.6, 14.8), (-6.6, -4.8, 14.4),
                    (-6.6, 4.8, 14.4)], P.main))
        t.add(box_at(-6.4, -4.2, 14.5, -3.6, 4.2, 15.1, (0, 0, 0), team=True))
        t.add(cylinder(1.6, 1.4, 8, P.main2, x=-1.6, y=2.8, z=14.5))
        t.add(cylinder(1.7, 0.4, 8, P.dark, x=-1.6, y=2.8, z=15.9))
        t.add(box_at(6.6, -2.0, 11.0, 8.6, 2.0, 13.8, P.dark))           # mantlet
        t.add(cyl_between((8.6, 0, 12.4), (22.0, 0, 12.4), 0.9, 8, P.gun))
        t.add(cyl_between((16.0, 0, 12.4), (17.6, 0, 12.4), 1.25, 8, P.gun))
        t.add(box_at(22.0, -1.3, 11.4, 23.6, 1.3, 13.4, P.gun))
        t.add(cylinder(0.25, 8.0, 4, P.gun, x=-5.4, y=-3.4, z=14.4, fragile=True))
        return UnitModel(body=m, turret=t, turret_mount=(-1.0, 0.0), muzzle=(23.6, 12.4))
    # raiders scrap crawler
    for yc in (-7.8, 7.8):
        m.add(_track(-14.5, 14.0, yc, 5.2, 6.4, P, 5))
    m.add(box_at(-13.5, -5.2, 2.0, 13.0, 5.2, 6.4, P.rust2))
    m.add(box_at(-14.0, -10.4, 6.4, 11.0, 10.4, 10.0, P.rust))
    m.add(prism_y([(11.0, 6.4), (15.0, 6.4), (11.0, 10.0)], -10.4, 10.4, P.plate))
    m.add(box_at(-10, -10.8, 6.0, -2.0, -10.4, 9.6, P.blue))       # mismatched plates
    m.add(box_at(2.0, 10.4, 6.0, 9.0, 10.8, 9.4, P.rust3))
    m.add(box_at(-13.0, -8.0, 10.0, -7.0, -2.0, 11.4, P.metal))
    for y in (-8.5, -3.0, 3.0, 8.5):
        m.add(_spike((14.0, y, 7.4), (18.2, y, 7.6), 0.8, P.metal2))
    for y in (-6.5, 6.5):
        m.add(cylinder(1.0, 9.0, 6, P.gun, x=-12.0, y=y, z=10.0))
        m.add(cylinder(1.3, 0.8, 6, P.black, x=-12.0, y=y, z=19.0))
    m.add(box_at(5.0, -10.5, 10.0, 9.0, -6.0, 10.6, (0, 0, 0), team=True))
    m.add(box_at(5.0, 6.0, 10.0, 9.0, 10.5, 10.6, (0, 0, 0), team=True))
    t = Model()
    t.add(cylinder(4.6, 1.0, 10, P.gun, z=10.0))
    t.add(box_at(-5.0, -3.0, 11.0, 4.0, 3.0, 15.4, P.rust3))
    t.add(beam((4.0, -3.0, 11.0), (5.6, -3.0, 14.8), 0.5, 6.0, P.plate))
    t.add(box_at(-4.0, -2.0, 15.4, 0.0, 2.0, 16.0, P.metal))
    for s in (-1, 1):
        y0, y1 = (3.0, 7.6) if s > 0 else (-7.6, -3.0)
        t.add(box_at(-4.4, y0, 11.4, 5.0, y1, 16.0, (0, 0, 0), team=True))
        t.add(box_at(-4.4, y0, 16.0, 4.0, y1, 16.5, P.rust2))
        for yy in (y0 + 1.15, y1 - 1.15):
            for zz in (12.6, 14.8):
                t.add(cyl_between((5.0, yy, zz), (5.6, yy, zz), 0.85, 6, P.black))
    return UnitModel(body=m, turret=t, turret_mount=(-2.0, 0.0), muzzle=(6.0, 14.0))


def _light_heli(f, P) -> UnitModel:
    coal = f == "coalition"
    m = Model()
    body = P.main if coal else P.rust
    zt = 7.0     # top of the lower fuselage
    if coal:
        m.add(hull([(12.4, 0, 4.6), (10.0, -2.6, 2.8), (10.0, 2.6, 2.8), (10.4, -2.8, zt),
                    (10.4, 2.8, zt), (3.0, -3.8, 2.2), (3.0, 3.8, 2.2), (3.0, -3.8, zt),
                    (3.0, 3.8, zt), (-5.0, -3.0, 3.4), (-5.0, 3.0, 3.4), (-5.0, -3.0, zt),
                    (-5.0, 3.0, zt), (-7.0, -1.8, 5.0), (-7.0, 1.8, 5.0), (-7.0, -1.8, zt),
                    (-7.0, 1.8, zt), (12.8, 0, zt)], body))
        m.add(hull([(12.8, 0, zt), (10.4, -2.8, zt), (10.4, 2.8, zt), (3.0, -3.6, zt),
                    (3.0, 3.6, zt), (4.0, -2.8, 10.2), (4.0, 2.8, 10.2), (8.2, -1.8, 9.4),
                    (8.2, 1.8, 9.4)], P.glass, shine=1.0))
        m.add(hull([(3.0, -3.6, zt), (3.0, 3.6, zt), (-6.0, -2.6, zt), (-6.0, 2.6, zt),
                    (2.6, -2.6, 10.4), (2.6, 2.6, 10.4), (-5.0, -1.8, 9.4), (-5.0, 1.8, 9.4)],
                   P.main2))
        m.add(cyl_between((-6.0, 0, 7.6), (-21.0, 0, 8.4), 1.6, 8, body, r1=0.8))
        m.add(cyl_between((-12.0, 0, 7.92), (-15.0, 0, 8.08), 1.65, 8, (0, 0, 0), team=True))
        m.add(prism_y([(-19.4, 8.0), (-22.0, 8.0), (-23.2, 13.0), (-21.4, 13.0)], -0.4, 0.4,
                      (0, 0, 0), team=True))
        m.add(box_at(-18.6, -4.0, 8.4, -16.6, 4.0, 8.9, body))
        m.add(cyl_between((-21.6, 0.5, 10.6), (-21.6, 0.9, 10.6), 2.6, 10, P.metal2))
        m.add(cylinder(0.9, 2.0, 6, P.gun, x=1.0, z=10.2))
        m.add(cylinder(1.4, 1.0, 8, P.dark, x=1.0, z=12.2))
        m.add(box_at(7.6, -1.0, 1.4, 10.0, 1.0, 2.8, P.gun))
        m.add(cyl_between((10.0, 0, 2.0), (14.0, 0, 2.0), 0.4, 6, P.gun))
        for s in (-1, 1):
            m.add(beam((-5.0, s * 4.4, 0.4), (9.0, s * 4.4, 0.4), 0.7, 0.7, P.gun))
            m.add(beam((9.0, s * 4.4, 0.4), (10.2, s * 4.4, 1.2), 0.7, 0.7, P.gun))
            for x in (-2.5, 5.5):
                m.add(beam((x, s * 4.4, 0.6), (x, s * 3.0, 2.6), 0.6, 0.6, P.gun))
            m.add(box_at(-1.0, s * 3.8 if s > 0 else -6.0, 5.0, 2.0,
                         6.0 if s > 0 else -3.8, 5.6, P.dark))           # stub wings
        return UnitModel(body=m, rotor=(1.0, 0.0, 13.2, 16.0, 4), muzzle=(14.0, 2.0))
    # raiders "vulture": boxy welded cabin, open truss tail, spikes
    m.add(hull([(11.0, -2.0, 2.4), (11.0, 2.0, 2.4), (12.6, -1.6, zt), (12.6, 1.6, zt),
                (4.0, -3.8, 2.0), (4.0, 3.8, 2.0), (4.0, -4.0, zt), (4.0, 4.0, zt),
                (-6.0, -3.4, 2.8), (-6.0, 3.4, 2.8), (-6.0, -3.4, zt), (-6.0, 3.4, zt)], body))
    m.add(hull([(12.6, -1.6, zt), (12.6, 1.6, zt), (4.0, -3.8, zt), (4.0, 3.8, zt),
                (5.0, -3.0, 10.4), (5.0, 3.0, 10.4), (9.4, -2.0, 9.6), (9.4, 2.0, 9.6)],
               P.glass, shine=0.8))
    m.add(box_at(-6.0, -3.6, zt, 4.0, 3.6, 10.6, P.plate))
    m.add(box_at(-4.0, -3.9, zt + 0.5, 0.0, 3.9, 10.0, (0, 0, 0), team=True))
    for y in (-1.6, 1.6):
        m.add(cylinder(0.8, 3.6, 6, P.gun, x=-5.0, y=y, z=10.6))
    # truss tail boom
    for y0, z0 in ((-1.2, 5.0), (1.2, 5.0), (0.0, 9.0)):
        m.add(beam((-6.0, y0, z0), (-21.0, y0 * 0.3, 7.6 + (z0 - 7.0) * 0.3), 0.7, 0.7, P.rust2))
    for x in (-10.0, -14.0, -18.0):
        m.add(beam((x, -1.0, 5.6), (x, 0.0, 8.6), 0.5, 0.5, P.gun))
    m.add(box_at(-23.4, -0.4, 6.4, -20.6, 0.4, 13.0, (0, 0, 0), team=True))
    m.add(cyl_between((-22.0, 0.5, 10.6), (-22.0, 0.9, 10.6), 2.6, 10, P.metal2))
    m.add(cylinder(0.9, 2.0, 6, P.gun, x=0.0, z=10.6))
    m.add(cylinder(1.4, 1.0, 8, P.dark, x=0.0, z=12.6))
    m.add(box_at(8.4, -1.0, 1.0, 10.8, 1.0, 2.4, P.gun))
    m.add(cyl_between((10.8, 0, 1.7), (14.6, 0, 1.7), 0.45, 6, P.gun))
    for y in (-1.2, 1.2):
        m.add(_spike((12.6, y, 4.4), (15.4, y, 4.4), 0.5, P.metal2))
    for s in (-1, 1):
        m.add(beam((-5.0, s * 4.6, 0.4), (9.0, s * 4.6, 0.4), 0.8, 0.8, P.metal))
        for x in (-3.0, 6.0):
            m.add(beam((x, s * 4.6, 0.6), (x, s * 3.4, 2.4), 0.6, 0.6, P.gun))
    return UnitModel(body=m, rotor=(0.0, 0.0, 13.6, 15.5, 2), muzzle=(14.6, 1.7))


_UNIT_BUILDERS = {
    "bulldozer": _bulldozer,
    "harvester": _harvester,
    "soldier": lambda f, P: _infantry(f, P, "soldier"),
    "rocket_soldier": lambda f, P: _infantry(f, P, "rocket"),
    "medic": lambda f, P: _infantry(f, P, "medic"),
    "buggy": _buggy,
    "cannon_truck": _cannon_truck,
    "aa_jeep": _aa_jeep,
    "heavy": _heavy,
    "light_heli": _light_heli,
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
        return m, None, None, [], 28.0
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
    return m, None, None, [], H + 12.0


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


def _norm_building(res):
    """Normalise builder results to (model, turret, mount, emitters, height)."""
    if len(res) == 4:      # (model, turret, emitters, height) -> no mount
        m, t, em, h = res
        return m, t, None, em, h
    return res


_BUILDING_BUILDERS = {
    "main_building": _main_building,
    "power_plant": _power_plant,
    "refinery": _refinery,
    "oil_rig": _oil_rig,
    "barracks": _barracks,
    "light_tower": _light_tower,
    "vehicle_factory": _vehicle_factory,
    "heliport": _heliport,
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
            roofs.append(p.bounds())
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
        P = palette(faction)
        m, turret, mount, emitters, height = _norm_building(_BUILDING_BUILDERS[role](faction, P))
        w, h = data.building_def(faction, role).footprint
        seed = sum(map(ord, faction + role))
        bm = BuildingModel(
            complete=m,
            construct=make_construction(m, w, h, height, P, seed),
            damaged=make_damaged(m, w, h, P, seed),
            footprint=(w, h), height=height, turret=turret, turret_mount=mount,
            emitters=list(emitters))
        _building_cache[key] = bm
    return bm
