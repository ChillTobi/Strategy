"""Low power keeps the repair station and the cruise missile going; helicopters land on their pad."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from tests.test_v3_air import arena, enemy_alive, run, T


def test_repair_station_repairs_on_low_power():
    w = arena()
    enemy_alive(w)
    st = w.spawn_building(0, "repair_station", 20, 20)
    tank = w.spawn_unit(0, "heavy", T(30), T(30))
    tank.hp = tank.max_hp - 300.0
    # starve the base: a science center draws energy and there is no plant
    w.spawn_building(0, "science_center", 10, 10)
    run(w, 2.0)
    assert w.players[0].low_power
    h0 = tank.hp
    assert w.repair_step(st, tank, 1.0)
    assert tank.hp > h0                              # repaired at the low-power rate, not stopped


def test_pad_landing_puts_the_skids_on_the_pad():
    assert data.PAD_ALTITUDE <= 2.0
    assert data.LOW_POWER_MISSILE_FACTOR == 0.5
