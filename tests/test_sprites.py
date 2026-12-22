"""Tests for 3D models (wasteland.models) and the SpriteBank (wasteland.sprites)."""
import math
import time

import pygame
import pytest

from wasteland import data, models
from wasteland.settings import TILE
from wasteland.sprites import SpriteBank


@pytest.fixture(scope="module", autouse=True)
def _pg():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield


@pytest.fixture(scope="module")
def bank():
    return SpriteBank()


TURRET_ROLES = {"buggy", "cannon_truck", "aa_jeep", "heavy", "rocket_truck", "catapult_truck",
                "patrol_jeep", "ifv", "flame_tank", "corvette", "landing_craft", "speed_boat"}
ROTOR_ROLES = {"light_heli", "heavy_heli"}   # the gunship is a classic plane: no rotor
TURRET_BUILDINGS = {"main_building", "light_tower", "cannon_tower", "flak_tower", "harbor"}


@pytest.mark.parametrize("faction", data.FACTION_IDS)
@pytest.mark.parametrize("role", data.UNIT_ROLES)
def test_unit_models_exist_and_fit_radius(faction, role):
    um = models.unit_model(faction, role)
    assert len(um.body) > 5
    x0, y0, z0, x1, y1, z1 = um.body.bounds()
    r = data.unit_def(faction, role).radius
    assert z0 >= -0.01
    reach = max(abs(x0), abs(x1), abs(y0), abs(y1))
    assert r * 0.6 <= reach <= r * 2.0, (reach, r)
    assert (um.turret is not None) == (role in TURRET_ROLES)
    assert (um.rotor is not None) == (role in ROTOR_ROLES)
    if data.unit_def(faction, role).is_infantry:
        assert um.walk and len(um.walk) == 2
    # team colour must be present somewhere on every unit
    parts = list(um.body.parts) + (list(um.turret.parts) if um.turret else [])
    assert any(p.team for p in parts)


@pytest.mark.parametrize("faction", data.FACTION_IDS)
@pytest.mark.parametrize("role", data.BUILDING_ROLES)
def test_building_models_fit_footprint(faction, role):
    bm = models.building_model(faction, role)
    w, h = data.building_def(faction, role).footprint
    assert bm.footprint == (w, h)
    for state in ("complete", "construct", "damaged"):
        m = getattr(bm, state)
        assert len(m) > 3
        x0, y0, z0, x1, y1, z1 = m.bounds()
        assert x0 >= -3 and y0 >= -3 and z0 >= -0.01, (state, m.bounds())
        assert x1 <= w * TILE + 3 and y1 <= h * TILE + 3, (state, m.bounds())
    assert any(p.team for p in bm.complete.parts)
    # the construction site is lower than the finished building
    assert bm.construct.bounds()[5] < bm.complete.bounds()[5] + 0.01
    assert (bm.turret is not None) == (role in TURRET_BUILDINGS)


def test_factions_look_different():
    for role in data.UNIT_ROLES + data.BUILDING_ROLES:
        if role in data.UNIT_ROLES:
            a, b = models.unit_model("coalition", role).body, models.unit_model("raiders", role).body
        else:
            a = models.building_model("coalition", role).complete
            b = models.building_model("raiders", role).complete
        cols_a = {p.color for p in a.parts}
        cols_b = {p.color for p in b.parts}
        assert cols_a != cols_b


def test_unit_sprites_and_caching(bank):
    s, anchor = bank.unit_body("coalition", "heavy", 0.0)
    assert isinstance(s, pygame.Surface) and s.get_width() > 20
    # anchor puts the model centre inside the sprite
    assert -s.get_width() < anchor[0] < 0 and -s.get_height() < anchor[1] < 0
    s2, _ = bank.unit_body("coalition", "heavy", 0.05)     # same rotation slot
    assert s2 is s
    s3, _ = bank.unit_body("coalition", "heavy", math.pi / 2)
    assert s3 is not s
    assert bank.rot_index(-0.01) == 0 and bank.rot_index(math.pi) == 16
    walk, _ = bank.unit_body("raiders", "soldier", 1.0, frame=1)
    stand, _ = bank.unit_body("raiders", "soldier", 1.0, frame=0)
    assert walk is not stand
    sh, sa = bank.unit_shadow("raiders", "buggy", 0.3)
    assert sh.get_at(sh.get_bounding_rect(min_alpha=1).center).a < 200


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_heli_shadow_has_rotor_disc_and_is_visible(bank, faction):
    """UI-9: rotorcraft shadows are dark enough to see and include the disc
    swept by the rotor, so they read as a helicopter's shadow."""
    um = models.unit_model(faction, "light_heli")
    radius = um.rotor[3]
    sh, (ax, ay) = bank.unit_shadow(faction, "light_heli", 0.0)
    rect = sh.get_bounding_rect(min_alpha=1)
    assert rect.w >= 2 * radius - 2 and rect.h >= 2 * radius - 2
    alphas = [sh.get_at((x, y)).a for y in range(sh.get_height()) for x in range(sh.get_width())]
    assert max(alphas) >= 100                                   # fuselage
    # the rotor disc: a soft, lighter shadow wider than the fuselage
    assert sum(1 for a in alphas if 25 <= a <= 70) > radius * radius
    ground, _ = bank.unit_shadow(faction, "buggy", 0.0)
    assert max(alphas) > max(ground.get_at((x, y)).a for y in range(ground.get_height())
                             for x in range(ground.get_width())) - 1


def test_turrets(bank):
    assert bank.unit_turret("coalition", "soldier", 0.0) is None
    t, (ax, ay) = bank.unit_turret("coalition", "cannon_truck", 0.0)
    t2, (bx, by) = bank.unit_turret("coalition", "cannon_truck", 0.0, body_angle=0.0)
    mx, my = models.unit_model("coalition", "cannon_truck").turret_mount
    assert t is t2 and (bx - ax, by - ay) == (round(mx), round(my))
    _, (cx, cy) = bank.unit_turret("coalition", "cannon_truck", 0.0, body_angle=math.pi / 2)
    assert (cx - ax, cy - ay) == (round(-my), round(mx))
    for f in data.FACTION_IDS:
        assert bank.building_turret(f, "main_building", 1.0) is not None
        assert bank.building_turret(f, "light_tower", 1.0) is not None
        assert bank.building_turret(f, "barracks", 1.0) is None


def test_buildings_rotor_icon_ghost_wreck(bank):
    for st in ("complete", "construct", "damaged"):
        s, (ax, ay) = bank.building("raiders", "refinery", st)
        assert s.get_width() >= 3 * TILE - 8
        # buildings rise above their footprint, never far beside it
        assert -4 <= ax <= 4 and ay < 0
        sh, _ = bank.building_shadow("raiders", "refinery", st)
        assert sh.get_width() > 0
    assert bank.building("coalition", "oil_rig", "bogus")[0] is bank.building("coalition", "oil_rig")[0]
    rot = bank.rotor("coalition", "light_heli", 0.0, 0.0)
    assert rot is not None and rot[0].get_width() > 25
    assert bank.rotor("coalition", "buggy", 0.0, 0.0) is None
    ic = bank.icon("raiders", "heavy")
    assert ic.get_size() == (96, 64)
    assert bank.icon("raiders", "heavy") is ic
    assert bank.icon("coalition", "heliport", (48, 32)).get_size() == (48, 32)
    g, _ = bank.ghost("coalition", "barracks")
    c, _ = bank.building("coalition", "barracks")
    assert g.get_size() == c.get_size()
    w, _ = bank.wreck("coalition", "heavy", 1.0)
    assert w.get_width() > 10
    em = bank.building_emitters("coalition", "power_plant")
    assert em and len(em[0]) == 4


def test_warmup_is_fast_and_reports_progress():
    b = SpriteBank()
    seen = []
    t = time.perf_counter()
    b.warmup(progress_cb=seen.append)
    elapsed = time.perf_counter() - t
    assert elapsed < 6.0, elapsed
    assert seen and seen[-1] == pytest.approx(1.0)
    assert all(b2 >= a for a, b2 in zip(seen, seen[1:]))
    # everything is cached afterwards
    s, _ = b.unit_body("raiders", "light_heli", 2.0)
    assert b.unit_body("raiders", "light_heli", 2.0)[0] is s
