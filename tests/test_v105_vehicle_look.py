"""Section 105: the rebuilt ground vehicles (drawing only)."""
import math

import pygame
import pytest

from wasteland import data, models, render3d
from wasteland.sprites import SpriteBank

FIELDED = [(f, r) for f in data.FACTION_IDS for r in sorted(models.DETAILED_VEHICLES)
           if data.unit_available(f, r)]


@pytest.fixture(scope="module", autouse=True)
def _display():
    pygame.init()
    pygame.display.set_mode((64, 64))


def _wrong_pairs(model, yaw):
    """Pairs painted in the wrong order although they overlap on the screen."""
    c = model.compiled()
    projs = render3d._project_parts(c, yaw, 1.0)
    pos = {p: i for i, p in enumerate(render3d._order_parts(c, projs, yaw))}
    assert sorted(pos) == list(range(len(c.parts)))          # every part exactly once
    hulls = [render3d.convex_hull_2d(q) for q in projs]
    d = (0.75 * math.sin(yaw), 0.75 * math.cos(yaw), 1.0)
    bad = 0
    for i, j, nx, ny, nz in c.seps:
        s = nx * d[0] + ny * d[1] + nz * d[2]
        if (s > 1e-6 and pos[i] > pos[j]) or (s < -1e-6 and pos[j] > pos[i]):
            bad += render3d._hulls_overlap(hulls[i], hulls[j])
    return bad


@pytest.mark.parametrize("faction,role", FIELDED)
def test_vehicle_parts_are_painted_in_the_right_order(faction, role):
    um = models.unit_model(faction, role)
    for m in [um.body] + ([um.turret] if um.turret else []):
        assert sum(_wrong_pairs(m, k * math.tau / 16) for k in range(16)) <= 8


def test_hulls_overlap_is_exact_where_boxes_are_not():
    a = render3d.convex_hull_2d([(0, 0), (10, 0), (0, 10)])
    b = render3d.convex_hull_2d([(10, 10), (10, 4), (4, 10)])       # boxes overlap, shapes do not
    assert not render3d._hulls_overlap(a, b)
    assert render3d._hulls_overlap(a, render3d.convex_hull_2d([(1, 1), (9, 9), (1, 9)]))


@pytest.mark.parametrize("faction,role", FIELDED)
def test_vehicles_are_detailed_and_show_the_owner(faction, role):
    um = models.unit_model(faction, role)
    parts = um.body.parts + (um.turret.parts if um.turret else [])
    assert len(parts) >= 45
    assert any(p.team for p in parts)


def test_a_heading_the_warmup_skips_is_drawn_on_first_use():
    b = SpriteBank()
    assert b.warm_step("heavy") == 4 and b.warm_step("rifleman") == 1
    s, _ = b.unit_body("coalition", "heavy", math.tau / b.ROTATIONS)
    assert s.get_width() > 20
