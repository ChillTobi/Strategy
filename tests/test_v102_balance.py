"""Section 102: faster Vulture with flares, tougher Hawk, stronger Coalition light tower."""
import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from wasteland.settings import SIM_DT
from wasteland.world import World
from tests.test_v3_air import arena, run, T


def test_numbers():
    v = data.unit_def("raiders", "light_heli")
    h = data.unit_def("coalition", "light_heli")
    assert (v.ammo, v.hp, v.flares, h.ammo, h.hp, h.flares) == (48, 187, 1, 40, 242, 0)
    assert abs(v.speed - 170 * 1.1 * 1.2) < 1e-6 and h.speed == 170
    gun = data.WEAPONS["hawk_cannon"]
    assert gun.warhead == "autocannon" and abs(gun.damage - 9 * 1.1) < 1e-6
    assert not data.WEAPONS["tower_mg"].targets_air
    c = data.building_def("coalition", "light_tower")
    r = data.building_def("raiders", "light_tower")
    assert (c.cost, c.hp, r.cost, r.hp) == (450, 650, 320, 450)


def _under_fire(upgrade):
    w = arena()
    v = w.spawn_unit(1, "light_heli", T(20), T(20))
    v.hold_fire = True
    if upgrade:
        w.complete_research(1, "flares")
    ifv = w.spawn_unit(0, "ifv", T(24), T(20))
    ifv.weapons = [x for x in ifv.weapons if x.id == "ifv_rocket"]
    ifv.cooldowns = [0.0] * len(ifv.weapons)
    hits = []
    for _ in range(int(7 / SIM_DT)):
        w.update(SIM_DT)
        hits += [e for e in w.drain_events() if e.get("type") == "flare"]
    return w, v, ifv, hits


def test_no_flares_without_the_upgrade():
    _w, v, _ifv, hits = _under_fire(False)
    assert not hits and v.flares_max == 0


def test_the_vulture_throws_a_flare_reloads_it_and_keeps_it_in_a_save():
    w, v, ifv, hits = _under_fire(True)
    assert hits and hits[0]["id"] == v.id and v.flares_max == 1
    ifv.weapons, ifv.cooldowns = [], []
    v.gs_flares, v.gs_flare_t = 0, 12.0
    x = World.from_dict(json.loads(json.dumps(w.to_dict()))).get(v.id)
    assert (x.gs_flares, x.flares_max) == (0, 1)
    run(w, 13)
    assert v.gs_flares == 1


def test_only_the_ifv_rocket_hits_aircraft():
    assert not data.WEAPONS["ifv_cannon"].targets_air and data.WEAPONS["ifv_rocket"].targets_air
    w = arena()
    ifv = w.spawn_unit(0, "ifv", T(20), T(20))
    heli = w.spawn_unit(1, "light_heli", T(24), T(20))
    heli.hold_fire = True
    shots = []
    for _ in range(int(9 / SIM_DT)):
        w.update(SIM_DT)
        shots += [e["weapon"] for e in w.drain_events() if e.get("type") == "shot"
                  and e.get("weapon", "").startswith("ifv")]
    assert ifv.can_attack(heli) and shots and set(shots) == {"ifv_rocket"}


@pytest.mark.parametrize("what,rocket", [("heavy", True), ("buggy", True),
                                         ("power_plant", True), ("soldier", False)])
def test_the_ifv_rocket_fires_at_vehicles_and_buildings_not_soldiers(what, rocket):
    w = arena()
    ifv = w.spawn_unit(0, "ifv", T(20), T(20))
    if what == "power_plant":
        foe = w.spawn_building(1, what, 23, 20)
    else:
        foe = w.spawn_unit(1, what, T(23), T(20))
        foe.hold_fire = True
    w.cmd_attack([ifv.id], foe.id)
    shots = set()
    for _ in range(int(5 / SIM_DT)):
        w.update(SIM_DT)
        shots |= {e.get("weapon") for e in w.drain_events() if e.get("type") == "shot"
                  and e.get("id") == ifv.id}
    assert "ifv_cannon" in shots and ("ifv_rocket" in shots) == rocket
