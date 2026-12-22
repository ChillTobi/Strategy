"""Section 83: the Rust Raiders' Speed Boat."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data, sound
from wasteland.settings import SIM_DT, TILE
from tests.test_v51_corvette_uboat_mines import _sea, _ship, _world


def test_speed_boat_definition():
    sb = data.unit_def("raiders", "speed_boat")
    assert sb.available and not data.unit_def("coalition", "speed_boat").available
    assert sb.naval and sb.armor == "medium" and sb.name == "Speed Boat"
    assert tuple(sb.weapons) == tuple(data.unit_def("coalition", "ifv").weapons[:1]) == \
        ("ifv_cannon",)
    assert "speed_boat" in data.building_def("raiders", "harbor").produces
    assert "speed_boat" not in data.building_def("coalition", "harbor").produces
    others = [d for (fac, r), d in data.UNITS.items() if d.naval and r != "speed_boat"]
    assert others and all(sb.speed > 1.5 * d.speed for d in others)     # by far the fastest ship
    assert sound._loop_of(sb, "speed_boat") == sound.SPEEDBOAT_LOOP      # its own fast engine
    assert sound.SPEEDBOAT_LOOP in sound.BURST_LOOPS and sound.SPEEDBOAT_LOOP in sound._recipes()


def test_speed_boat_outruns_a_corvette_and_shoots_ships_and_aircraft():
    w = _world("raiders")
    a, b = _sea(w, 2, r=6)
    boat = _ship(w, "speed_boat", 0, *a)
    slow = _ship(w, "u_boat", 0, a[0], a[1] + 2)
    x0 = boat.x
    w.cmd_move([boat.id, slow.id], boat.x + 5 * TILE, boat.y)
    for _ in range(int(2.5 / SIM_DT)):
        w.update(SIM_DT)
    assert boat.x - x0 > 1.5 * (slow.x - x0) > 0
    w.cmd_stop([boat.id, slow.id])
    tanker = _ship(w, "oil_tanker", 1, *b)
    heli = w.spawn_unit(1, "light_heli", boat.x + 3 * TILE, boat.y - 2 * TILE)
    heli.hold_fire = True
    assert boat.can_attack(tanker) and boat.can_attack(heli)
    hp = heli.hp
    for _ in range(int(6 / SIM_DT)):
        w.update(SIM_DT)
    assert not heli.alive or heli.hp < hp


def test_raiders_prices_set_by_hand():
    want = {"heavy": 1500, "flame_tank": 1200, "aa_jeep": 600, "rocket_truck": 700, "buggy": 300}
    for role, cost in want.items():
        assert data.unit_def("raiders", role).cost == cost, role
    assert data.unit_def("coalition", "heavy").cost == 1600
    assert data.unit_def("coalition", "rocket_truck").cost == 1000
