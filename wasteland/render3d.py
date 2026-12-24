"""Tiny flat-shaded software 3D renderer.

Models are built from convex *parts* (boxes, cylinders, cones, prisms,
convex hulls ...) in model space: units are world pixels, ``+x`` east
(the "front" of a unit model), ``+y`` south, ``+z`` up.

Rendering rotates a model about the z axis (yaw), projects it with the
game's oblique top-down projection ``(x, y, z) -> (x, y - z*HEIGHT_SCALE)``,
culls back faces, orders the parts with a separating-plane painter's
algorithm, shades every face (Lambert key light + fill light + ambient,
optional specular, slight edge darkening) and draws the polygons at 2x
supersampling before smooth-scaling down for anti-aliasing.

Public API::

    Part, Model                     geometry containers (immutable-ish)
    box, box_at, cylinder, frustum, cone, dome, tapered_box,
    prism_x, prism_y, prism_z, wedge, hull, poly,
    cyl_between, beam                primitives returning a Part
    render(model, yaw, ...)   -> (Surface, (ax, ay))
    render_shadow(model, yaw, ...) -> (Surface, (ax, ay))

The returned anchor ``(ax, ay)`` is the offset to add to the screen position
of the model origin to obtain the blit position of the surface.
"""
from __future__ import annotations

import heapq
import math
from typing import Iterable, List, Optional, Sequence, Tuple

import pygame

from .settings import HEIGHT_SCALE, LIGHT_DIR

Vec3 = Tuple[float, float, float]
Color = Tuple[int, int, int]

__all__ = [
    "Part", "Model", "box", "box_at", "cylinder", "frustum", "cone", "dome",
    "tapered_box", "prism_x", "prism_y", "prism_z", "wedge", "hull", "poly",
    "cyl_between", "beam", "render", "render_shadow", "shade", "mix",
    "convex_hull_2d",
]


# ---------------------------------------------------------------------------
# small vector helpers
# ---------------------------------------------------------------------------

def _norm(v: Sequence[float]) -> Vec3:
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
    return (v[0] / ln, v[1] / ln, v[2] / ln)


def _sub(a, b) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def mix(c1: Sequence[int], c2: Sequence[int], t: float) -> Color:
    """Linear blend of two RGB colours (t=0 -> c1, t=1 -> c2)."""
    return (int(c1[0] + (c2[0] - c1[0]) * t), int(c1[1] + (c2[1] - c1[1]) * t),
            int(c1[2] + (c2[2] - c1[2]) * t))


def shade(c: Sequence[int], f: float) -> Color:
    """Multiply an RGB colour by ``f`` (clamped to 0..255)."""
    return (max(0, min(255, int(c[0] * f))), max(0, min(255, int(c[1] * f))),
            max(0, min(255, int(c[2] * f))))


# lighting setup -------------------------------------------------------------
LIGHT: Vec3 = _norm(LIGHT_DIR)
FILL: Vec3 = _norm((-0.5, 0.7, 0.5))          # soft fill from the south-west
VIEW: Vec3 = _norm((0.0, HEIGHT_SCALE, 1.0))   # towards the viewer (south-above)
HALF: Vec3 = _norm((LIGHT[0] + VIEW[0], LIGHT[1] + VIEW[1], LIGHT[2] + VIEW[2]))
AMBIENT = 0.34
DIFFUSE = 0.62
FILL_K = 0.30
EDGE_DARKEN = 0.62


# ---------------------------------------------------------------------------
# geometry containers
# ---------------------------------------------------------------------------

class Part:
    """A convex polyhedron (or a flat polygon set) with material settings.

    ``verts`` is a list of (x, y, z) tuples; ``faces`` a list of index
    tuples. Winding does not matter: normals are oriented outwards using the
    part centroid when the model is compiled.

    Material flags:
      * ``team``     - colour replaced by the render-time team colour
      * ``shine``    - specular strength (0..1) for glass / polished metal
      * ``emissive`` - unlit (lamps, flames, lenses)
      * ``double``   - faces are drawn from both sides (thin plates)
      * ``fragile``  - removed with some probability in the damaged look
      * ``layer``    - parts of a lower layer are always drawn first
        (ground decals / pads)
    """

    __slots__ = ("verts", "faces", "color", "team", "shine", "emissive", "double",
                 "fragile", "layer", "outline", "tag")

    def __init__(self, verts, faces, color: Sequence[int] = (128, 128, 128), *,
                 team: bool = False, shine: float = 0.0, emissive: bool = False,
                 double: bool = False, fragile: bool = False, layer: int = 0,
                 outline: bool = True, tag: str = ""):
        self.verts: List[Vec3] = [(float(x), float(y), float(z)) for x, y, z in verts]
        self.faces: List[Tuple[int, ...]] = [tuple(f) for f in faces]
        self.color: Color = tuple(int(c) for c in color[:3])  # type: ignore[assignment]
        self.team = team
        self.shine = shine
        self.emissive = emissive
        self.double = double
        self.fragile = fragile
        self.layer = layer
        self.outline = outline
        self.tag = tag

    # -- copying / material ------------------------------------------------
    def _with_verts(self, verts) -> "Part":
        p = Part.__new__(Part)
        p.verts = list(verts)
        p.faces = self.faces
        p.color = self.color
        p.team = self.team
        p.shine = self.shine
        p.emissive = self.emissive
        p.double = self.double
        p.fragile = self.fragile
        p.layer = self.layer
        p.outline = self.outline
        p.tag = self.tag
        return p

    def copy(self, **kw) -> "Part":
        """Copy with some material attributes changed (``color=..., team=...``)."""
        p = self._with_verts(self.verts)
        for k, v in kw.items():
            if k == "color":
                v = tuple(int(c) for c in v[:3])
            setattr(p, k, v)
        return p

    # -- transforms (all return a new Part) ----------------------------------
    def move(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> "Part":
        return self._with_verts([(x + dx, y + dy, z + dz) for x, y, z in self.verts])

    def scale(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> "Part":
        sy = sx if sy is None else sy
        sz = sx if sz is None else sz
        return self._with_verts([(x * sx, y * sy, z * sz) for x, y, z in self.verts])

    def rot_z(self, a: float, cx: float = 0.0, cy: float = 0.0) -> "Part":
        c, s = math.cos(a), math.sin(a)
        return self._with_verts([(cx + (x - cx) * c - (y - cy) * s,
                                  cy + (x - cx) * s + (y - cy) * c, z)
                                 for x, y, z in self.verts])

    def rot_y(self, a: float, cx: float = 0.0, cz: float = 0.0) -> "Part":
        """Rotate about an axis parallel to y. Positive ``a`` tips +x upwards."""
        c, s = math.cos(a), math.sin(a)
        return self._with_verts([(cx + (x - cx) * c - (z - cz) * s, y,
                                  cz + (x - cx) * s + (z - cz) * c)
                                 for x, y, z in self.verts])

    def rot_x(self, a: float, cy: float = 0.0, cz: float = 0.0) -> "Part":
        """Rotate about an axis parallel to x. Positive ``a`` tips +y upwards."""
        c, s = math.cos(a), math.sin(a)
        return self._with_verts([(x, cy + (y - cy) * c - (z - cz) * s,
                                  cz + (y - cy) * s + (z - cz) * c)
                                 for x, y, z in self.verts])

    def clamp_z(self, zmax: float) -> "Part":
        """Flatten every vertex above ``zmax`` down to ``zmax`` (cheap 'cut')."""
        return self._with_verts([(x, y, min(z, zmax)) for x, y, z in self.verts])

    def bounds(self) -> Tuple[float, float, float, float, float, float]:
        xs = [v[0] for v in self.verts]
        ys = [v[1] for v in self.verts]
        zs = [v[2] for v in self.verts]
        return min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)


class Model:
    """An ordered collection of parts. Transforms return new models."""

    def __init__(self, parts: Iterable = ()):
        self.parts: List[Part] = []
        self._compiled = None
        self.add(*parts)

    def add(self, *items) -> "Model":
        """Append parts, lists of parts or other models (flattened). Returns self."""
        for it in items:
            if it is None:
                continue
            if isinstance(it, Part):
                self.parts.append(it)
            elif isinstance(it, Model):
                self.parts.extend(it.parts)
            else:
                self.add(*it)
        self._compiled = None
        return self

    def _map(self, fn) -> "Model":
        return Model(fn(p) for p in self.parts)

    def move(self, dx=0.0, dy=0.0, dz=0.0) -> "Model":
        return self._map(lambda p: p.move(dx, dy, dz))

    def rot_z(self, a, cx=0.0, cy=0.0) -> "Model":
        return self._map(lambda p: p.rot_z(a, cx, cy))

    def rot_y(self, a, cx=0.0, cz=0.0) -> "Model":
        return self._map(lambda p: p.rot_y(a, cx, cz))

    def rot_x(self, a, cy=0.0, cz=0.0) -> "Model":
        return self._map(lambda p: p.rot_x(a, cy, cz))

    def scale(self, sx, sy=None, sz=None) -> "Model":
        return self._map(lambda p: p.scale(sx, sy, sz))

    def mirror_y(self) -> "Model":
        """Mirror across the xz plane (y -> -y)."""
        return self._map(lambda p: p.scale(1.0, -1.0, 1.0))

    def bounds(self) -> Tuple[float, float, float, float, float, float]:
        if not self.parts:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        bs = [p.bounds() for p in self.parts]
        return (min(b[0] for b in bs), min(b[1] for b in bs), min(b[2] for b in bs),
                max(b[3] for b in bs), max(b[4] for b in bs), max(b[5] for b in bs))

    def __len__(self) -> int:
        return len(self.parts)

    def compiled(self) -> "_Compiled":
        """Pre-computed normals and separating planes (cached)."""
        if self._compiled is None:
            self._compiled = _Compiled(self.parts)
        return self._compiled


# ---------------------------------------------------------------------------
# compilation: normals + pairwise separating planes
# ---------------------------------------------------------------------------

_SEP_EPS = 0.06


class _CPart:
    __slots__ = ("verts", "faces", "color", "team", "shine", "emissive", "double",
                 "outline", "layer", "centroid", "aabb", "planes")


class _Compiled:
    """Render-ready form of a model."""

    def __init__(self, parts: List[Part]):
        self.parts: List[_CPart] = []
        for p in parts:
            cp = self._compile_part(p)
            if cp is not None:
                self.parts.append(cp)
        self._seps: Optional[List[Tuple[int, int, float, float, float]]] = None

    @staticmethod
    def _compile_part(p: Part) -> Optional[_CPart]:
        verts = p.verts
        if not verts:
            return None
        n = len(verts)
        cx = sum(v[0] for v in verts) / n
        cy = sum(v[1] for v in verts) / n
        cz = sum(v[2] for v in verts) / n
        faces = []
        planes = []
        double = p.double
        for f in p.faces:
            if len(f) < 3:
                continue
            # Newell normal (robust for slightly non-planar polygons)
            nx = ny = nz = 0.0
            fx = fy = fz = 0.0
            m = len(f)
            for i in range(m):
                ax, ay, az = verts[f[i]]
                bx, by, bz = verts[f[(i + 1) % m]]
                nx += (ay - by) * (az + bz)
                ny += (az - bz) * (ax + bx)
                nz += (ax - bx) * (ay + by)
                fx += ax
                fy += ay
                fz += az
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            if ln < 1e-6:
                continue  # degenerate (collapsed) face
            nx, ny, nz = nx / ln, ny / ln, nz / ln
            fx, fy, fz = fx / m, fy / m, fz / m
            out = (fx - cx) * nx + (fy - cy) * ny + (fz - cz) * nz
            if abs(out) < 1e-4:
                # flat part: face upwards / towards the viewer, draw both sides
                double = True
                if nz < -1e-6 or (abs(nz) <= 1e-6 and ny < 0):
                    nx, ny, nz = -nx, -ny, -nz
            elif out < 0:
                nx, ny, nz = -nx, -ny, -nz
            faces.append((f, nx, ny, nz, fz))
            planes.append((nx, ny, nz, nx * fx + ny * fy + nz * fz))
        if not faces:
            return None
        cp = _CPart()
        cp.verts = verts
        cp.faces = faces
        cp.color = p.color
        cp.team = p.team
        cp.shine = p.shine
        cp.emissive = p.emissive
        cp.double = double
        cp.outline = p.outline
        cp.layer = p.layer
        cp.centroid = (cx, cy, cz)
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        zs = [v[2] for v in verts]
        cp.aabb = (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))
        cp.planes = planes
        return cp

    @property
    def seps(self) -> List[Tuple[int, int, float, float, float]]:
        """Separating planes, found on first use: shadows never need them (section 105)."""
        if self._seps is None:
            self._seps = []
            self._find_separators()
        return self._seps

    def _find_separators(self) -> None:
        parts = self.parts
        eps = _SEP_EPS
        seps = self._seps
        for i in range(len(parts)):
            a = parts[i]
            ab = a.aabb
            for j in range(i + 1, len(parts)):
                b = parts[j]
                if a.layer != b.layer:
                    continue  # layers are ordered explicitly
                bb = b.aabb
                sep = None
                # axis aligned separation first (cheap, very common)
                if bb[0] >= ab[3] - eps:
                    sep = (1.0, 0.0, 0.0)
                elif ab[0] >= bb[3] - eps:
                    sep = (-1.0, 0.0, 0.0)
                elif bb[1] >= ab[4] - eps:
                    sep = (0.0, 1.0, 0.0)
                elif ab[1] >= bb[4] - eps:
                    sep = (0.0, -1.0, 0.0)
                elif bb[2] >= ab[5] - eps:
                    sep = (0.0, 0.0, 1.0)
                elif ab[2] >= bb[5] - eps:
                    sep = (0.0, 0.0, -1.0)
                else:
                    sep = self._face_separator(a, b)
                    if sep is None:
                        s2 = self._face_separator(b, a)
                        if s2 is not None:
                            sep = (-s2[0], -s2[1], -s2[2])
                if sep is not None:
                    seps.append((i, j, sep[0], sep[1], sep[2]))

    @staticmethod
    def _face_separator(a: _CPart, b: _CPart):
        """A face plane of ``a`` with all of ``b`` on its outer side."""
        if a.double:
            return None
        bv = b.verts
        for nx, ny, nz, d in a.planes:
            lim = d - _SEP_EPS
            for x, y, z in bv:
                if nx * x + ny * y + nz * z < lim:
                    break
            else:
                return (nx, ny, nz)
        return None


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------

def poly(verts, faces, color=(128, 128, 128), **kw) -> Part:
    """Explicit polyhedron (or flat polygon set) from vertices and faces."""
    return Part(verts, faces, color, **kw)


def box_at(x0, y0, z0, x1, y1, z1, color=(128, 128, 128), **kw) -> Part:
    """Axis-aligned box from min corner to max corner."""
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return Part(v, f, color, **kw)


def box(w, d, h, color=(128, 128, 128), x=0.0, y=0.0, z=0.0, **kw) -> Part:
    """Box ``w`` (x) by ``d`` (y) by ``h`` (z) centred on (x, y), base at z."""
    return box_at(x - w / 2, y - d / 2, z, x + w / 2, y + d / 2, z + h, color, **kw)


def tapered_box(w0, d0, w1, d1, h, color=(128, 128, 128), x=0.0, y=0.0, z=0.0,
                dx=0.0, dy=0.0, **kw) -> Part:
    """Frustum box: bottom ``w0 x d0``, top ``w1 x d1`` shifted by (dx, dy)."""
    v = [(x - w0 / 2, y - d0 / 2, z), (x + w0 / 2, y - d0 / 2, z),
         (x + w0 / 2, y + d0 / 2, z), (x - w0 / 2, y + d0 / 2, z),
         (x + dx - w1 / 2, y + dy - d1 / 2, z + h), (x + dx + w1 / 2, y + dy - d1 / 2, z + h),
         (x + dx + w1 / 2, y + dy + d1 / 2, z + h), (x + dx - w1 / 2, y + dy + d1 / 2, z + h)]
    f = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return Part(v, f, color, **kw)


def frustum(r0, r1, h, n=8, color=(128, 128, 128), x=0.0, y=0.0, z=0.0,
            phase=None, **kw) -> Part:
    """Vertical truncated cone (r1 == 0 gives a cone, r0 == r1 a cylinder)."""
    if phase is None:
        phase = math.pi / n
    ring0 = [(x + r0 * math.cos(phase + 2 * math.pi * i / n),
              y + r0 * math.sin(phase + 2 * math.pi * i / n), z) for i in range(n)]
    if r1 <= 1e-6:
        v = ring0 + [(x, y, z + h)]
        f = [tuple(range(n))] + [(i, (i + 1) % n, n) for i in range(n)]
        return Part(v, f, color, **kw)
    ring1 = [(x + r1 * math.cos(phase + 2 * math.pi * i / n),
              y + r1 * math.sin(phase + 2 * math.pi * i / n), z + h) for i in range(n)]
    v = ring0 + ring1
    f = [tuple(range(n)), tuple(range(n, 2 * n))]
    f += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return Part(v, f, color, **kw)


def cylinder(r, h, n=8, color=(128, 128, 128), x=0.0, y=0.0, z=0.0, **kw) -> Part:
    """Vertical cylinder (axis z) with ``n`` sides, base at z."""
    return frustum(r, r, h, n, color, x, y, z, **kw)


def cone(r, h, n=8, color=(128, 128, 128), x=0.0, y=0.0, z=0.0, **kw) -> Part:
    """Vertical cone, base at z."""
    return frustum(r, 0.0, h, n, color, x, y, z, **kw)


def dome(r, h, n=10, rings=3, color=(128, 128, 128), x=0.0, y=0.0, z=0.0, **kw) -> Part:
    """Hemispherical cap of radius ``r`` and height ``h`` (convex)."""
    pts = []
    for k in range(rings):
        t = k / rings * (math.pi / 2)
        rr = r * math.cos(t)
        zz = z + h * math.sin(t)
        for i in range(n):
            a = math.pi / n * (k % 2) + 2 * math.pi * i / n
            pts.append((x + rr * math.cos(a), y + rr * math.sin(a), zz))
    pts.append((x, y, z + h))
    return hull(pts, color, **kw)


def prism_y(profile_xz, y0, y1, color=(128, 128, 128), **kw) -> Part:
    """Extrude a convex (x, z) profile along y from ``y0`` to ``y1``.

    Ideal for side profiles of vehicle hulls, wheels (circle profile) and
    sloped roofs.
    """
    n = len(profile_xz)
    v = [(px, y0, pz) for px, pz in profile_xz] + [(px, y1, pz) for px, pz in profile_xz]
    f = [tuple(range(n)), tuple(range(n, 2 * n))]
    f += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return Part(v, f, color, **kw)


def prism_x(profile_yz, x0, x1, color=(128, 128, 128), **kw) -> Part:
    """Extrude a convex (y, z) profile along x (front profiles, arched roofs)."""
    n = len(profile_yz)
    v = [(x0, py, pz) for py, pz in profile_yz] + [(x1, py, pz) for py, pz in profile_yz]
    f = [tuple(range(n)), tuple(range(n, 2 * n))]
    f += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return Part(v, f, color, **kw)


def prism_z(profile_xy, z0, z1, color=(128, 128, 128), **kw) -> Part:
    """Extrude a convex top-down (x, y) outline upwards from z0 to z1."""
    n = len(profile_xy)
    v = [(px, py, z0) for px, py in profile_xy] + [(px, py, z1) for px, py in profile_xy]
    f = [tuple(range(n)), tuple(range(n, 2 * n))]
    f += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return Part(v, f, color, **kw)


def wedge(w, d, h, color=(128, 128, 128), x=0.0, y=0.0, z=0.0, rise="+x", **kw) -> Part:
    """Right-triangle ramp; the high side is at ``rise`` ('+x','-x','+y','-y')."""
    x0, x1, y0, y1 = x - w / 2, x + w / 2, y - d / 2, y + d / 2
    if rise in ("+x", "-x"):
        hx = x1 if rise == "+x" else x0
        lx = x0 if rise == "+x" else x1
        return prism_y([(lx, z), (hx, z), (hx, z + h)], y0, y1, color, **kw)
    hy = y1 if rise == "+y" else y0
    ly = y0 if rise == "+y" else y1
    return prism_x([(ly, z), (hy, z), (hy, z + h)], x0, x1, color, **kw)


def hull(points, color=(128, 128, 128), **kw) -> Part:
    """Convex hull of 3D points (brute force; fine for <= ~30 points)."""
    pts: List[Vec3] = []
    for p in points:
        p = (float(p[0]), float(p[1]), float(p[2]))
        if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) + abs(p[2] - q[2]) > 1e-6 for q in pts):
            pts.append(p)
    n = len(pts)
    eps = 1e-5 * (1.0 + max(abs(c) for p in pts for c in p))
    faces = []
    planes = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                nrm = _cross(_sub(pts[j], pts[i]), _sub(pts[k], pts[i]))
                ln = math.sqrt(_dot(nrm, nrm))
                if ln < 1e-9:
                    continue
                nrm = (nrm[0] / ln, nrm[1] / ln, nrm[2] / ln)
                d = _dot(nrm, pts[i])
                pos = neg = False
                for p in pts:
                    s = _dot(nrm, p) - d
                    if s > eps:
                        pos = True
                    elif s < -eps:
                        neg = True
                    if pos and neg:
                        break
                if pos and neg:
                    continue
                if pos:
                    nrm = (-nrm[0], -nrm[1], -nrm[2])
                    d = -d
                if any(_dot(nrm, q[0]) > 1 - 1e-6 and abs(q[1] - d) < eps * 4 for q in planes):
                    continue
                planes.append((nrm, d))
                on = [idx for idx, p in enumerate(pts) if abs(_dot(nrm, p) - d) <= eps * 4]
                # order the coplanar points around their centroid
                cx = sum(pts[t][0] for t in on) / len(on)
                cy = sum(pts[t][1] for t in on) / len(on)
                cz = sum(pts[t][2] for t in on) / len(on)
                ref = _sub(pts[on[0]], (cx, cy, cz))
                u = _norm(ref)
                vv = _cross(nrm, u)
                on.sort(key=lambda t: math.atan2(_dot(_sub(pts[t], (cx, cy, cz)), vv),
                                                 _dot(_sub(pts[t], (cx, cy, cz)), u)))
                faces.append(tuple(on))
    return Part(pts, faces, color, **kw)


def cyl_between(p0, p1, r, n=8, color=(128, 128, 128), r1=None, **kw) -> Part:
    """Cylinder (or tapered tube if ``r1`` given) between two 3D points."""
    r1 = r if r1 is None else r1
    ax = _sub(p1, p0)
    u = _norm(ax)
    ref = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
    a = _norm(_cross(u, ref))
    b = _cross(u, a)
    v = []
    for (pc, rr) in ((p0, r), (p1, r1)):
        for i in range(n):
            t = 2 * math.pi * i / n + math.pi / n
            ca, sa = math.cos(t) * rr, math.sin(t) * rr
            v.append((pc[0] + a[0] * ca + b[0] * sa, pc[1] + a[1] * ca + b[1] * sa,
                      pc[2] + a[2] * ca + b[2] * sa))
    f = [tuple(range(n)), tuple(range(n, 2 * n))]
    f += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return Part(v, f, color, **kw)


def beam(p0, p1, w, h=None, color=(128, 128, 128), **kw) -> Part:
    """Square-section beam between two points (width ``w``, height ``h``)."""
    h = w if h is None else h
    ax = _sub(p1, p0)
    u = _norm(ax)
    ref = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
    a = _norm(_cross(u, ref))      # horizontal-ish side vector
    b = _cross(a, u)               # up-ish vector
    v = []
    for pc in (p0, p1):
        for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            v.append((pc[0] + a[0] * sa * w / 2 + b[0] * sb * h / 2,
                      pc[1] + a[1] * sa * w / 2 + b[1] * sb * h / 2,
                      pc[2] + a[2] * sa * w / 2 + b[2] * sb * h / 2))
    f = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return Part(v, f, color, **kw)


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def _project_parts(comp: _Compiled, yaw: float, scale: float):
    ca, sa = math.cos(yaw), math.sin(yaw)
    k = HEIGHT_SCALE
    projs = []
    for cp in comp.parts:
        projs.append([((x * ca - y * sa) * scale, ((x * sa + y * ca) - z * k) * scale)
                      for x, y, z in cp.verts])
    return projs


def _hulls_overlap(a, b, eps: float = 0.05) -> bool:
    """Do two convex outlines (counter-clockwise) really overlap on the screen?"""
    for p, q in ((a, b), (b, a)):
        x0, y0 = p[-1]
        for x1, y1 in p:
            nx, ny = y1 - y0, x0 - x1               # outward normal of the edge
            lim = nx * x0 + ny * y0 - eps * (abs(nx) + abs(ny))
            if all(nx * x + ny * y >= lim for x, y in q):
                return False
            x0, y0 = x1, y1
    return True


def _order_parts(comp: _Compiled, projs, yaw: float) -> List[int]:
    """Painter's order (back to front) using precomputed separating planes."""
    k = HEIGHT_SCALE
    sa, ca = math.sin(yaw), math.cos(yaw)
    dx, dy, dz = k * sa, k * ca, 1.0     # view direction in model space
    parts = comp.parts
    n = len(parts)
    boxes = []
    for pts in projs:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    succ: List[List[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for i, j, nx, ny, nz in comp.seps:
        bi, bj = boxes[i], boxes[j]
        if bi[2] <= bj[0] or bj[2] <= bi[0] or bi[3] <= bj[1] or bj[3] <= bi[1]:
            continue
        s = nx * dx + ny * dy + nz * dz
        if s > 1e-6:
            succ[i].append(j)
            indeg[j] += 1
        elif s < -1e-6:
            succ[j].append(i)
            indeg[i] += 1
    depth = [(cp.layer, cp.centroid[0] * dx + cp.centroid[1] * dy + cp.centroid[2] * dz)
             for cp in parts]
    heap = [(depth[i], i) for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    order: List[int] = []
    done = [False] * n
    pruned = False
    while len(order) < n:
        if not heap and not pruned:
            # a cycle: most hang on pairs whose boxes overlap but whose outlines do not
            # (section 105) - forget those constraints and go on
            pruned = True
            hulls = {i: convex_hull_2d(projs[i]) for i in range(n) if not done[i]}
            for i in hulls:
                keep = []
                for j in succ[i]:
                    if done[j] or _hulls_overlap(hulls[i], hulls[j]):
                        keep.append(j)
                    else:
                        indeg[j] -= 1
                succ[i] = keep
            heap = [(depth[i], i) for i in hulls if indeg[i] == 0]
            heapq.heapify(heap)
        if not heap:
            # a true cycle: break it at the farthest remaining part
            rest = min((depth[i], i) for i in range(n) if not done[i])
            heap.append(rest)
            indeg[rest[1]] = 0
        _, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = True
        order.append(i)
        for j in succ[i]:
            indeg[j] -= 1
            if indeg[j] == 0 and not done[j]:
                heapq.heappush(heap, (depth[j], j))
    return order


def render(model: Model, yaw: float = 0.0, team_color: Optional[Sequence[int]] = None,
           scale: float = 1.0, ss: int = 2, outline: bool = True, pad: int = 2,
           tint: Optional[Tuple[Sequence[int], float]] = None, gain: float = 1.0
           ) -> Tuple[pygame.Surface, Tuple[int, int]]:
    """Render a model rotated by ``yaw`` (radians, about z).

    Returns ``(surface, (ax, ay))``: blit the surface at the projected screen
    position of the model origin plus the anchor. ``scale`` magnifies the
    model (icons), ``ss`` is the supersampling factor and ``tint`` an
    optional ``(rgb, amount)`` blend applied to every face colour; ``gain``
    brightens the light (foot soldiers).
    """
    comp = model.compiled()
    if not comp.parts:
        return pygame.Surface((1, 1), pygame.SRCALPHA), (0, 0)
    projs = _project_parts(comp, yaw, scale)
    minx = min(p[0] for pts in projs for p in pts)
    miny = min(p[1] for pts in projs for p in pts)
    maxx = max(p[0] for pts in projs for p in pts)
    maxy = max(p[1] for pts in projs for p in pts)
    ox = math.floor(minx) - pad
    oy = math.floor(miny) - pad
    w = int(math.ceil(maxx)) - ox + pad
    h = int(math.ceil(maxy)) - oy + pad
    big = pygame.Surface((w * ss, h * ss), pygame.SRCALPHA)
    order = _order_parts(comp, projs, yaw)

    ca, sa = math.cos(yaw), math.sin(yaw)
    k = HEIGHT_SCALE

    def to_model(v):  # rotate a world-space direction into model space (R(-yaw))
        return (v[0] * ca + v[1] * sa, -v[0] * sa + v[1] * ca, v[2])

    lx, ly, lz = to_model(LIGHT)
    fx, fy, fz = to_model(FILL)
    hx, hy, hz = to_model(HALF)
    dx, dy, dz = k * sa, k * ca, 1.0
    team = tuple(team_color) if team_color is not None else None
    draw_poly = pygame.draw.polygon
    for idx in order:
        cp = comp.parts[idx]
        pts2 = [((px - ox) * ss, (py - oy) * ss) for px, py in projs[idx]]
        base = team if (cp.team and team is not None) else cp.color
        if tint is not None:
            base = mix(base, tint[0], tint[1])
        face_list = cp.faces
        if len(face_list) > 1 and cp.double:
            face_list = sorted(face_list, key=lambda f: f[4])
        for f, nx, ny, nz, fzc in face_list:
            vis = nx * dx + ny * dy + nz * dz
            if vis <= 1e-4:
                if not cp.double:
                    continue
                nx, ny, nz = -nx, -ny, -nz
            if cp.emissive:
                col = base
            else:
                inten = AMBIENT
                dl = nx * lx + ny * ly + nz * lz
                if dl > 0:
                    inten += DIFFUSE * dl
                df = nx * fx + ny * fy + nz * fz
                if df > 0:
                    inten += FILL_K * df
                # cheap contact occlusion: faces near the ground are darker
                inten *= (0.80 + 0.20 * min(1.0, max(0.0, fzc) / 9.0)) * gain
                spec = 0.0
                if cp.shine:
                    dh = nx * hx + ny * hy + nz * hz
                    if dh > 0:
                        spec = cp.shine * 255 * dh ** 24
                col = (min(255, int(base[0] * inten + spec)),
                       min(255, int(base[1] * inten + spec)),
                       min(255, int(base[2] * inten + spec)))
            fp = [pts2[i] for i in f]
            draw_poly(big, col, fp)
            if outline and cp.outline:
                draw_poly(big, (int(col[0] * EDGE_DARKEN), int(col[1] * EDGE_DARKEN),
                                int(col[2] * EDGE_DARKEN)), fp, 1)
    if ss > 1:
        surf = pygame.transform.smoothscale(big, (w, h))
    else:
        surf = big
    return surf, (ox, oy)


def convex_hull_2d(points) -> List[Tuple[float, float]]:
    """Monotone-chain convex hull of 2D points (counter-clockwise)."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def render_shadow(model: Model, yaw: float = 0.0, scale: float = 1.0, alpha: int = 95,
                  blur: bool = True, pad: int = 3) -> Tuple[pygame.Surface, Tuple[int, int]]:
    """Soft ground shadow: every part's silhouette projected along LIGHT_DIR.

    The anchor is relative to the ground position of the model origin.
    """
    comp = model.compiled()
    if not comp.parts:
        return pygame.Surface((1, 1), pygame.SRCALPHA), (0, 0)
    ca, sa = math.cos(yaw), math.sin(yaw)
    sx = -LIGHT[0] / LIGHT[2]
    sy = -LIGHT[1] / LIGHT[2]
    polys = []
    tiny = 2.2 if len(comp.parts) > 24 else 0.0     # details: lost in the soft shadow anyway
    for cp in comp.parts:
        if cp.emissive and cp.layer < 0:
            continue
        b = cp.aabb
        size = (b[3] - b[0], b[4] - b[1], b[5] - b[2])
        if max(size) < tiny or (tiny and min(size) < 0.12):   # ... and so is flat paint
            continue
        pts = [(round(((x * ca - y * sa) + z * sx) * scale, 1),
                round(((x * sa + y * ca) + z * sy) * scale, 1)) for x, y, z in cp.verts]
        polys.append(convex_hull_2d(pts))
    allp = [p for pl in polys for p in pl]
    minx = math.floor(min(p[0] for p in allp)) - pad
    miny = math.floor(min(p[1] for p in allp)) - pad
    w = int(math.ceil(max(p[0] for p in allp))) - minx + pad
    h = int(math.ceil(max(p[1] for p in allp))) - miny + pad
    if blur:
        w += w % 2
        h += h % 2
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    col = (8, 10, 6, alpha)
    for pl in polys:
        if len(pl) >= 3:
            pygame.draw.polygon(surf, col, [(x - minx, y - miny) for x, y in pl])
    if blur and w >= 4 and h >= 4:
        small = pygame.transform.smoothscale(surf, (w // 2, h // 2))
        surf = pygame.transform.smoothscale(small, (w, h))
    return surf, (minx, miny)
