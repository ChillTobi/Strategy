"""Section 96: the Main Dock's idle cannon points away from the dock, to the water."""
import json
import math

import pytest

from test_v45_naval import _harbor_spot, _run, _world
from wasteland.mapgen import WATER
from wasteland.world import World

OUTWARD = (0.0, -math.pi / 4, -math.pi / 2)


def _dock(fac="coalition", complete=True):
    w = _world(fac)
    return w, w.spawn_building(0, "harbor", *_harbor_spot(w, w.map.sea_fields[0]),
                               complete=complete)


@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_a_new_dock_points_its_cannon_outside(fac):
    w, hb = _dock(fac, complete=False)
    assert hb.rest_angle in OUTWARD and hb.turret_angle == hb.rest_angle


@pytest.mark.parametrize("side,ang", [("north", -math.pi / 2), ("east", 0.0),
                                      ("both", -math.pi / 4), ("south", -math.pi / 4)])
def test_it_prefers_the_water(side, ang, monkeypatch):
    w, hb = _dock()

    def tile(x, y):
        n, e = y < hb.ty, x >= hb.tx + hb.w
        wet = {"north": n and not e, "east": e and not n, "both": n and e,
               "south": y >= hb.ty + hb.h}[side]
        return WATER if wet else WATER + 1000
    monkeypatch.setattr(w.map, "tile", tile)
    monkeypatch.setattr(w.map, "in_bounds", lambda x, y: True)
    assert w.dock_rest_angle(hb) == ang


def test_after_a_fight_it_turns_back_and_the_save_keeps_it():
    w, hb = _dock()
    hb.turret_angle = hb.rest_angle + math.pi - 0.1       # it shot across its own yard
    _run(w, 0.5)
    assert abs(hb.turret_angle - hb.rest_angle) > 0.5     # it swings, it does not jump
    _run(w, 3)
    assert math.isclose(math.cos(hb.turret_angle - hb.rest_angle), 1.0, abs_tol=1e-6)
    d = json.loads(json.dumps(w.to_dict()))
    get = lambda x: next(e for e in x.entities.values() if e.role == "harbor")
    assert get(World.from_dict(d)).rest_angle == hb.rest_angle
    for e in d["entities"]:
        e.pop("rest_angle", None)                         # an older save
    assert get(World.from_dict(d)).rest_angle == hb.rest_angle
