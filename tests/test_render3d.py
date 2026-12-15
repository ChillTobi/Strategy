"""Tests for the software 3D renderer (wasteland.render3d)."""
import math

import pygame
import pytest

from wasteland import render3d as r3
from wasteland.settings import HEIGHT_SCALE


@pytest.fixture(scope="module", autouse=True)
def _pg():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield


def _opaque_bbox(surf):
    r = surf.get_bounding_rect(min_alpha=40)
    return r


def test_box_geometry_and_outward_normals():
    b = r3.box(10, 6, 4, (100, 100, 100))
    assert len(b.verts) == 8 and len(b.faces) == 6
    assert b.bounds() == (-5, -3, 0, 5, 3, 4)
    comp = r3.Model([b]).compiled()
    normals = {(round(nx, 3), round(ny, 3), round(nz, 3)) for _, nx, ny, nz, _ in comp.parts[0].faces}
    assert (0.0, 0.0, 1.0) in normals and (0.0, 0.0, -1.0) in normals
    assert (1.0, 0.0, 0.0) in normals and (0.0, 1.0, 0.0) in normals


def test_primitive_face_counts():
    assert len(r3.cylinder(3, 5, 8).faces) == 10
    assert len(r3.cone(3, 5, 6).faces) == 7
    assert len(r3.prism_y([(0, 0), (4, 0), (4, 3)], -1, 1).faces) == 5
    cube = r3.hull([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)] + [(0.5, 0.5, 0.5)])
    assert len(cube.faces) == 6
    assert all(len(f) == 4 for f in cube.faces)
    tube = r3.cyl_between((0, 0, 0), (10, 0, 3), 1.0, 6)
    assert len(tube.verts) == 12
    bm = r3.beam((0, 0, 0), (0, 0, 10), 1.0)
    assert abs(bm.bounds()[5] - 10) < 1e-6


def test_transforms():
    p = r3.Part([(1, 0, 0)], [], (1, 1, 1))
    q = p.rot_z(math.pi / 2)
    assert q.verts[0][0] == pytest.approx(0, abs=1e-9) and q.verts[0][1] == pytest.approx(1)
    q = p.rot_y(math.pi / 2)
    assert q.verts[0][2] == pytest.approx(1)          # +x tips upwards
    q = p.move(1, 2, 3).scale(2)
    assert q.verts[0] == (4.0, 4.0, 6.0)
    m = r3.Model([r3.box(2, 2, 2)]).move(10, 0, 0)
    assert m.bounds()[0] == pytest.approx(9)


def test_render_size_and_anchor():
    m = r3.Model([r3.box(20, 10, 8, (150, 150, 150))])
    surf, (ax, ay) = r3.render(m, 0.0)
    bb = _opaque_bbox(surf)
    # footprint 20 wide, 10 deep + 8*HEIGHT_SCALE tall on screen
    assert abs(bb.w - 20) <= 2
    assert abs(bb.h - (10 + 8 * HEIGHT_SCALE)) <= 2
    # the model origin (ground centre) maps to -anchor inside the surface
    ox, oy = -ax, -ay
    assert bb.left - 1 <= ox - 10 <= bb.left + 1
    assert bb.bottom - 1 <= oy + 5 <= bb.bottom + 1


def test_render_rotation_changes_shape():
    m = r3.Model([r3.box(30, 6, 4)])
    s0, _ = r3.render(m, 0.0)
    s1, _ = r3.render(m, math.pi / 2)
    assert _opaque_bbox(s0).w > _opaque_bbox(s0).h
    assert _opaque_bbox(s1).h > _opaque_bbox(s1).w


def test_painter_order_front_part_wins():
    # a tall grey tower with a small red box attached to its south (+y) face
    tower = r3.box_at(-5, -5, 0, 5, 5, 40, (120, 120, 120))
    door = r3.box_at(-2, 5, 0, 2, 7, 6, (255, 0, 0), outline=False)
    for parts in ([tower, door], [door, tower]):      # insertion order must not matter
        surf, (ax, ay) = r3.render(r3.Model(parts), 0.0)
        # front face of the door: world (0, 7, 3) -> screen (0, 7 - 3*k)
        px = int(0 - ax)
        py = int(7 - 3 * HEIGHT_SCALE - ay)
        c = surf.get_at((px, py))
        assert c.r > 2 * c.g and c.r > 60, c
    # seen from the north the door is hidden behind the tower
    surf, (ax, ay) = r3.render(r3.Model([tower, door]), math.pi)
    # door now at y = -7 (north), its top would be at screen y ~ -7 - 6*k
    c = surf.get_at((int(-ax), int(-5 - 20 * HEIGHT_SCALE - ay)))
    assert not (c.r > 2 * c.g and c.r > 60)


def test_backface_culling_and_lighting():
    m = r3.Model([r3.box(20, 20, 10, (200, 200, 200), outline=False)])
    surf, (ax, ay) = r3.render(m, 0.0)
    top = surf.get_at((int(-ax), int(-10 * HEIGHT_SCALE - ay)))
    front = surf.get_at((int(-ax), int(10 - 5 * HEIGHT_SCALE - ay)))
    # the top is lit by the key light and brighter than the south wall
    assert top.r > front.r
    assert front.a == 255 and top.a == 255


def test_team_colour_substitution():
    part = r3.box(10, 10, 2, (10, 10, 10), team=True, outline=False)
    surf, (ax, ay) = r3.render(r3.Model([part]), 0.0, team_color=(0, 0, 255))
    c = surf.get_at((int(-ax), int(-1.5 - ay)))
    assert c.b > 100 and c.r < 40


def test_emissive_and_tint():
    p = r3.box(10, 10, 4, (250, 240, 100), emissive=True, outline=False)
    surf, (ax, ay) = r3.render(r3.Model([p]), 0.0)
    c = surf.get_at((int(-ax), int(-3 - ay)))
    assert c.r >= 240 and c.g >= 230
    surf, (ax, ay) = r3.render(r3.Model([p]), 0.0, tint=((0, 0, 0), 1.0))
    c = surf.get_at((int(-ax), int(-3 - ay)))
    assert c.r < 10


def test_scale_magnifies():
    m = r3.Model([r3.box(10, 10, 5)])
    s1, _ = r3.render(m, 0.3)
    s4, _ = r3.render(m, 0.3, scale=4.0)
    assert _opaque_bbox(s4).w == pytest.approx(_opaque_bbox(s1).w * 4, rel=0.2)


def test_shadow_cast_to_south_east():
    pole = r3.Model([r3.box(2, 2, 40)])
    surf, (ax, ay) = r3.render_shadow(pole, 0.0, blur=False)
    bb = surf.get_bounding_rect(min_alpha=1)
    # ground point is at -anchor; the shadow extends towards +x, +y
    gx, gy = -ax, -ay
    assert bb.right > gx + 15 and bb.bottom > gy + 15
    assert bb.left >= gx - 3 and bb.top >= gy - 3
    soft, _ = r3.render_shadow(pole, 0.0)
    assert soft.get_at(soft.get_bounding_rect(min_alpha=1).center).a < 255


def test_empty_model_renders():
    surf, anchor = r3.render(r3.Model(), 0.0)
    assert surf.get_size() == (1, 1)
    surf, anchor = r3.render_shadow(r3.Model(), 0.0)
    assert surf.get_size() == (1, 1)


def test_convex_hull_2d():
    pts = [(0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (1, 3)]
    h = r3.convex_hull_2d(pts)
    assert sorted(h) == [(0, 0), (0, 4), (4, 0), (4, 4)]
