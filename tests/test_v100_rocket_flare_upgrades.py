"""Section 100: the U-Boat's deck rocket and the planes' flares are upgrades."""
import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data, gunship
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World
from tests.test_v3_air import arena, run, T
from tests.test_v89_bomber_hawk_paradrop import base
from tests.test_v51_corvette_uboat_mines import _sea, _ship, _world


def test_definitions():
    r, f = data.upgrade_def("raiders", "deck_rocket"), data.upgrade_def("raiders", "flares")
    assert r.available and r.researched_at == "science_center"
    assert f.available and f.researched_at == "airfield"
    assert "flares" in data.building_def("raiders", "airfield").researches
    assert not {"deck_rocket", "flares"} & set(data.faction_upgrades("coalition"))
    assert data.unit_def("raiders", "gunship").gunship.flares == 2
    assert data.unit_def("raiders", "bomber").gunship.flares == 1


def test_no_deck_rocket_before_the_upgrade():
    w = _world("raiders")
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 0, *a)
    tank = w.spawn_unit(1, "heavy", sub.x + 9 * TILE, sub.y)
    w.cmd_dive([sub.id])
    for _ in range(int(3 / SIM_DT)):
        w.update(SIM_DT)
    assert sub.sub_state == "surf" and not sub.can_attack(tank)
    w.complete_research(0, "deck_rocket")
    assert sub.can_attack(tank)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.get(sub.id).deck_rocket


def _rockets(role, upgrade):
    """(flare events, plane) after 7 s in front of an IFV's rockets."""
    w = arena()
    _af, b = base(w)
    b2 = w.spawn_unit(1, role, T(20), T(20))
    if upgrade:
        w.complete_research(1, "flares")
    ifv = w.spawn_unit(0, "ifv", T(24), T(20))
    ifv.weapons = [x for x in ifv.weapons if x.id == "ifv_rocket"]
    ifv.cooldowns = [0.0] * len(ifv.weapons)
    b2.gs_state, b2.z = gunship.AIR, float(data.HELI_ALTITUDE)
    b2.gs_orbit = (ifv.x, ifv.y)
    b2.hold_fire = True
    hits = []
    for _ in range(int(7 / SIM_DT)):
        w.update(SIM_DT)
        hits += [e for e in w.drain_events() if e.get("type") == "flare"]
    return hits, b2


@pytest.mark.parametrize("role", ["gunship", "bomber"])
def test_flares_only_with_the_upgrade(role):
    hits, plane = _rockets(role, False)
    assert not hits and plane.flares_max == 0 and plane.hp < plane.max_hp
    hits, plane = _rockets(role, True)
    assert hits and plane.flares_max == plane.defn.gunship.flares


def test_the_airfield_researches_flares_and_a_save_keeps_the_charges():
    w = arena()
    af, b = base(w, oil=20000)
    w.spawn_building(1, "power_plant", 2, 2)
    w.spawn_building(1, "power_plant", 2, 6)
    assert w.cmd_research(af.id, "flares")
    run(w, 43)
    assert w.has_upgrade(1, "flares") and (b.gs_flares, b.flares_max) == (1, 1)
    b2 = w.spawn_unit(1, "bomber", af.x, af.y)
    assert b2.gs_flares == 1                        # built afterwards: fitted too
    b.gs_flares, b.gs_flare_t = 0, 12.0
    x = World.from_dict(json.loads(json.dumps(w.to_dict()))).get(b.id)
    assert (x.gs_flares, x.flares_max, x.gs_flare_t) == (0, 1, 12.0)
    run(w, 13)
    assert b.gs_flares == 1


def test_an_older_save_has_no_flares_without_the_upgrade():
    w = arena()
    _af, b = base(w)
    d = json.loads(json.dumps(w.to_dict()))
    for e in d["entities"]:
        if e.get("id") == b.id:
            e.pop("flares_max")
            e["gs_flares"] = 2
    x = World.from_dict(d).get(b.id)
    assert x.gs_flares == 0 and x.flares_max == 0
