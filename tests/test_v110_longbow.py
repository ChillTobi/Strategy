"""Longbow: 12 tiles against aircraft, sight equal to its range (docs section 110)."""
import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from wasteland import data
from wasteland.settings import TILE
from test_v29_rocket_tank_ammo import T, arena, run


def test_longbow_sees_exactly_as_far_as_it_shoots():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    assert t.max_range() / TILE == pytest.approx(9.6)
    assert t.sight_tiles == pytest.approx(9.6)
    w.cmd_fortify([t.id], True)
    run(w, 3.5)
    assert t.fortified and t.max_range() / TILE == pytest.approx(12.0)
    assert t.sight_tiles == pytest.approx(12.0)


@pytest.mark.parametrize("tiles,hit", [(11.5, True), (12.8, False)])
def test_fortified_longbow_hits_aircraft_up_to_12_tiles(tiles, hit):
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    w.cmd_fortify([t.id], True)
    run(w, 3.5)
    foe = w.spawn_unit(1, "light_heli", t.x + tiles * TILE, t.y)
    foe.hold_fire = True
    hp = foe.hp
    run(w, 4.0)
    assert (foe.hp < hp or not foe.alive) == hit


def test_other_units_keep_their_sight():
    w = arena()
    crawler = w.spawn_unit(1, "heavy", T(40), T(40))
    assert crawler.sight_tiles == pytest.approx(8.45 * data.SIGHT_RANGE_MARGIN)
    assert data.unit_def("raiders", "rocket_truck").sight == 9
