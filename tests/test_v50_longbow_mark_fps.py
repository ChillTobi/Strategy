"""Longbow Rocket Tank range / designated damage, and the dashed range ring
(the mark preview's rings) only drawing its visible part (docs section 49 / 50)."""
import os

import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from wasteland import data
from wasteland.settings import SIM_DT, TILE
from test_v29_rocket_tank_ammo import T, arena, run


def test_longbow_reaches_20_percent_farther_mobile_and_fortified():
    d = data.unit_def("coalition", "rocket_truck")
    ground = data.WEAPONS["tank_rocket"]
    aa = data.WEAPONS["tank_rocket_aa"]
    assert ground.range == pytest.approx(8.0 * 1.2)                  # tiles
    assert aa.range == pytest.approx(8.0 * 1.2)
    assert aa.range * d.fortify.range_mult > 8.0 * 1.5               # fortified: more range too
    # the sniper-mark reach stays where it was (about 14.4 tiles)
    assert ground.range * d.fortify.mark_range_mult == pytest.approx(8.0 * 1.8)
    assert "25%" in d.description


def test_longbow_rocket_does_25_percent_more_to_a_designated_target():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    sn = w.spawn_unit(0, "sniper", T(24), T(22))
    foe = w.spawn_unit(1, "heavy", t.x + 6 * TILE, t.y)
    foe.hold_fire = True
    assert w.cmd_designate(sn.id, foe.id) in (True, 1)
    shots = []
    for _ in range(int(6 / SIM_DT)):
        w.update(SIM_DT)
        shots += [p for p in w.projectiles if p.shooter_id == t.id and p not in shots]
        if shots:
            break
    assert shots
    base = data.WEAPONS["tank_rocket"].damage * t.damage_for(data.WEAPONS["tank_rocket"])
    assert shots[0].damage == pytest.approx(base * data.LONGBOW_DESIGNATED_DAMAGE)
    assert data.LONGBOW_DESIGNATED_DAMAGE == 1.25 and data.TD_DESIGNATED_DAMAGE == 1.2


def test_huge_dashed_ring_draws_only_its_visible_part():
    from wasteland.input import _dashed_circle
    pygame.init()
    surf = pygame.Surface((400, 300))
    surf.fill((0, 0, 0))
    # a ring far bigger than the screen whose edge crosses it
    _dashed_circle(surf, (255, 170, 80, 120), (200, 1650), 1500, 256)
    lit = sum(1 for x in range(0, 400, 2) for y in range(0, 300)
              if surf.get_at((x, y))[0] > 0)
    assert lit > 20                       # the visible dashes are there
    surf.fill((0, 0, 0))
    _dashed_circle(surf, (255, 170, 80), (200, 150), 60)          # opaque: straight on the screen
    assert any(surf.get_at((260, y))[0] > 0 for y in range(140, 161))
