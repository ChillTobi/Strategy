"""Section 106: the rebuilt aircraft, ships and buildings (drawing only)."""
import math

import pygame
import pytest

from wasteland import data, models, render3d
from wasteland.sprites import BUILDING_STATES, SpriteBank

AIR = [(f, r) for f in data.FACTION_IDS for r in ("light_heli", "heavy_heli", "gunship", "bomber")
       if data.unit_available(f, r)]
BUILDINGS = [(f, r) for f in data.FACTION_IDS for r in data.BUILDING_ROLES
             if data.building_available(f, r)]


@pytest.fixture(scope="module", autouse=True)
def _display():
    pygame.init()
    pygame.display.set_mode((64, 64))


@pytest.mark.parametrize("faction,role", AIR)
def test_aircraft_are_detailed_and_show_the_owner(faction, role):
    um = models.unit_model(faction, role)
    assert len(um.body.parts) >= 40
    assert any(p.team for p in um.body.parts)
    assert SpriteBank.warm_step(role) == 4


def test_the_hawk_is_broader_than_the_vulture():
    def width(f):
        b = models.unit_model(f, "light_heli").body.bounds()
        return b[4] - b[1]
    assert width("coalition") > width("raiders")


@pytest.mark.parametrize("faction,role", BUILDINGS)
def test_buildings_stay_on_their_ground_and_show_the_owner(faction, role):
    bm = models.building_model(faction, role)
    w, h = data.building_def(faction, role).footprint
    b = bm.complete.bounds()
    assert b[0] >= -9 and b[1] >= -9 and b[3] <= w * 32 + 9 and b[4] <= h * 32 + 9
    parts = bm.complete.parts + (bm.turret.parts if bm.turret else [])
    assert any(p.team for p in parts)


def test_the_finish_is_the_same_every_time():
    a = models.building_model("raiders", "barracks").complete
    models._building_cache.clear()
    b = models.building_model("raiders", "barracks").complete
    assert [(p.color, p.verts) for p in a.parts] == [(p.color, p.verts) for p in b.parts]


@pytest.mark.parametrize("faction,role", [x for x in BUILDINGS if x[1] in (
    "main_building", "vehicle_factory", "refinery", "garrison_mid", "garrison_nuclear")])
def test_slab_paint_lies_under_the_building(faction, role):
    parts = models.building_model(faction, role).complete.parts
    ground = [p for p in parts if p.layer < 0]
    assert len(ground) > 10
    assert max(p.bounds()[5] for p in ground) < 6.0


def test_every_building_state_renders():
    b = SpriteBank()
    for f, r in BUILDINGS:
        for st in BUILDING_STATES:
            assert b.building(f, r, st)[0].get_width() > 20


def test_flat_paint_casts_no_shadow():
    """Seams and stains are left out of the soft shadow (and cost no time there)."""
    m = render3d.Model()
    for i in range(30):
        m.add(render3d.box_at(i, 0, 0, i + 0.9, 20, 10, (90, 90, 90)))
    plain = pygame.image.tobytes(render3d.render_shadow(m)[0], "RGBA")
    m2 = render3d.Model()
    m2.add(*m.parts)
    m2.add(render3d.box_at(-60, 0, 0, -30, 20, 0.06, (40, 40, 40)))
    assert pygame.image.tobytes(render3d.render_shadow(m2)[0], "RGBA") == plain
