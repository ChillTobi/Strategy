"""Longbow: 10 tiles, 15 fortified against aircraft, sight 5 % more than its range (docs section 110)."""
import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from wasteland.settings import TILE
from test_v29_rocket_tank_ammo import T, arena, run


def test_longbow_sees_5_percent_farther_than_it_shoots():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    assert t.max_range() / TILE == pytest.approx(10.0)
    assert t.sight_tiles == pytest.approx(10.0 * 1.05)
    w.cmd_fortify([t.id], True)
    run(w, 3.5)
    assert t.fortified and t.max_range() / TILE == pytest.approx(15.0)
    assert t.sight_tiles == pytest.approx(15.0 * 1.05)


@pytest.mark.parametrize("tiles,hit", [(14.5, True), (15.8, False)])
def test_fortified_longbow_hits_aircraft_up_to_15_tiles(tiles, hit):
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    w.cmd_fortify([t.id], True)
    run(w, 3.5)
    foe = w.spawn_unit(1, "light_heli", t.x + tiles * TILE, t.y)
    foe.hold_fire = True
    hp = foe.hp
    run(w, 4.0)
    assert (foe.hp < hp or not foe.alive) == hit
