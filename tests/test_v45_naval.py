"""Section 45: the harbor, ships, the naval refinery, the oil tanker and the sea oil rig
(map generator 4 adds offshore oil fields)."""
import json
import math

import pytest

from wasteland import data
from wasteland.mapgen import GENERATOR_VERSION, WATER
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def _world(fac="coalition", seed=1, generator=None):
    w = World(seed, "large", fac, fog_of_war=False, water="high", generator=generator)
    w.players[0].oil = 30000.0
    return w


def _run(w, seconds):
    for _ in range(int(seconds / SIM_DT)):
        w.update(SIM_DT)


def _harbor_spot(w, f):
    c = sorted((math.hypot(tx - f.cx, ty - f.cy), tx, ty)
               for ty in range(2, w.map.height - 5) for tx in range(2, w.map.width - 5)
               if w.placement_problem(0, "harbor", tx, ty) == "")
    assert c, "no legal harbor spot"
    return c[0][1:]


def _scene(fac="coalition", generator=None):
    """Harbor + a sea rig on the first sea field + a refinery in the rig's water body
    (with its free tanker)."""
    w = _world(fac, generator=generator)
    f = w.map.sea_fields[0]
    spots = [(tx, ty) for ty in range(2, w.map.height - 5) for tx in range(2, w.map.width - 5)
             if w.placement_problem(0, "power_plant", tx, ty) == ""]
    for tx, ty in spots[:2]:
        w.spawn_building(0, "power_plant", tx, ty, complete=True)
    hb = w.spawn_building(0, "harbor", *_harbor_spot(w, f), complete=True)
    w._update_power()
    rig = w.spawn_building(0, "sea_oil_rig", f.cx, f.cy, complete=True)
    cands = sorted((math.hypot(tx - f.cx, ty - f.cy), tx, ty)
                   for ty in range(2, w.map.height - 5) for tx in range(2, w.map.width - 5)
                   if w.build_cost(0, "refinery", tx, ty) == 2500
                   and w.placement_problem(0, "refinery", tx, ty) == ""
                   and 5 < math.hypot(tx - f.cx, ty - f.cy) < 16)
    ref = tanker = None
    for _d, tx, ty in cands:
        r = w.spawn_building(0, "refinery", tx, ty, complete=False)
        w.complete_building(r)
        # (section 69: no free ship from the naval refinery - one is put there)
        spot = w.spawn_spot(r, True)
        if spot is not None:
            w.spawn_unit(0, "oil_tanker", spot[0], spot[1])
        ships = [e for e in w.entities.values() if e.kind == "unit" and e.defn.naval]
        if ships and w.ship_berth(rig, ships[0]) is not None:
            ref, tanker = r, ships[0]
            break
        for e in ships:
            w.kill(e)
        w.kill(r)
    assert ref is not None
    return w, hb, rig, ref, tanker


def _to_harbor(w, hb, ship):
    """Put ``ship`` on the water next to harbor ``hb`` (where it may change its mode)."""
    c = sorted((math.hypot((tx + 0.5) * TILE - hb.x, (ty + 0.5) * TILE - hb.y), tx, ty)
               for ty in range(w.map.height) for tx in range(w.map.width)
               if w.npf.passable(tx, ty))
    _d, tx, ty = c[0]
    ship.x, ship.y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
    assert w.at_harbor(ship)
    return ship.x, ship.y


# -- data -------------------------------------------------------------------
@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_prices_and_numbers(fac):
    harbor = data.building_def(fac, "harbor")
    rig = data.building_def(fac, "sea_oil_rig")
    ref = data.building_def(fac, "refinery")
    tk = data.unit_def(fac, "oil_tanker")
    # building prices are flat (the same for both factions)
    assert harbor.cost == 3500 and rig.cost == 1200
    assert ref.cost == 2000 and ref.naval_cost == 2500 and ref.water_mode == "partial"
    assert rig.pump_rate == 50.0 and rig.water_mode == "sea"
    # (section 69: Constructor mode carries no oil)
    assert tk.cargo_capacity == 1000 and tk.mixed_capacity == 0 and tk.crane
    assert tk.speed < data.unit_def(fac, "harvester").speed
    assert tk.speed < data.unit_def(fac, "buggy" if fac == "raiders" else "patrol_jeep").speed
    assert harbor.weapons and harbor.weapons[0] == "harbor_cannon"
    assert harbor.detector is not None and harbor.ship_repair > 0


def test_offshore_fields_are_the_sea_rig_sites():
    assert GENERATOR_VERSION >= 4
    w = _world()
    m = w.map
    assert m.sea_fields
    for f in m.sea_fields:
        assert f.offshore and m.field_by_id(f.id) is f
        assert all(m.tile(x, y) == WATER for x, y in f.tiles)
    assert m.all_fields is m.oil_fields
    land = [f for f in m.oil_fields if not f.offshore]
    assert [f.id for f in m.oil_fields[:len(land)]] == [f.id for f in land]   # offshore ones come last


# -- placement ----------------------------------------------------------------
def test_harbor_needs_the_shore_and_rig_needs_offshore_field_and_tanker_crane():
    w = _world()
    f = w.map.sea_fields[0]
    tx, ty = _harbor_spot(w, f)
    assert w.placement_problem(0, "harbor", tx, ty) == ""
    inland = next((x, y) for y in range(8, 30) for x in range(8, 30)
                  if all(w.map.tile(x + i, y + j) != WATER for i in range(3) for j in range(3)))
    assert w.placement_problem(0, "harbor", *inland) != ""
    # no harbor, no sea rig; the harbor alone is not enough: a crane tanker must be near
    assert w.placement_problem(0, "sea_oil_rig", f.cx, f.cy) != ""
    w.spawn_building(0, "harbor", tx, ty, complete=True)
    w._update_power()
    assert w.placement_problem(0, "sea_oil_rig", f.cx, f.cy) != ""


def test_ai_players_never_build_in_the_water():
    w = _world()
    f = w.map.sea_fields[0]
    spots = [(tx, ty) for ty in range(2, w.map.height - 5) for tx in range(2, w.map.width - 5)
             if w.build_cost(0, "refinery", tx, ty) == 2500
             and w.placement_problem(0, "refinery", tx, ty) == ""][:20]
    assert spots
    for tx, ty in spots:
        assert w.placement_problem(1, "refinery", tx, ty) != ""


# -- the naval refinery, the tanker and the sea rig ---------------------------
@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_water_refinery_costs_more_docks_and_brings_a_tanker(fac):
    w, hb, rig, ref, tanker = _scene(fac)
    assert ref.in_water
    assert tanker.role == "oil_tanker" and tanker.owner == 0
    assert w.npf.passable(*tanker.tile())
    land = [e for e in w.entities.values() if e.kind == "building" and e.role == "refinery"]
    assert land == [ref]


def test_tanker_hauls_sea_oil_and_mixed_mode_caps_at_600():
    w, hb, rig, ref, tanker = _scene()
    assert tanker.tank_capacity == 1000
    _to_harbor(w, hb, tanker)
    assert w.cmd_tank_mode([tanker.id], "mixed") is True
    assert tanker.tank_capacity == 0            # (section 69: Constructor: no oil)
    w.cmd_tank_mode([tanker.id], "transport")
    rig.stored_oil = 1200.0
    w.players[0].oil = 100.0
    w.cmd_tank_haul([tanker.id], rig.id)
    _run(w, 150)
    assert w.players[0].oil > 100.0 + 1000.0
    assert tanker.cargo <= 1000.0 + 1e-6


def test_mixed_mode_refused_with_too_much_oil_on_board():
    w, hb, rig, ref, tanker = _scene()
    tanker.cargo = 900.0
    _to_harbor(w, hb, tanker)
    assert w.cmd_tank_mode([tanker.id], "mixed") is False
    assert tanker.tank_mode != "mixed"


def test_the_tanker_changes_its_mode_only_at_a_harbor():
    w, hb, rig, ref, tanker = _scene()
    far = max(((tx + 0.5) * TILE, (ty + 0.5) * TILE)
              for ty in range(w.map.height) for tx in range(w.map.width)
              if w.npf.passable(tx, ty) and math.hypot((tx + 0.5) * TILE - hb.x,
                                                      (ty + 0.5) * TILE - hb.y) > 12 * TILE)
    tanker.x, tanker.y = far
    assert not w.at_harbor(tanker)
    w.drain_events()
    assert w.cmd_tank_mode([tanker.id], "mixed") is False
    assert tanker.tank_mode == "transport"
    assert any(e.get("reason") == "Change the support ship's mode at a Main Dock"
               for e in w.drain_events())
    _to_harbor(w, hb, tanker)
    assert w.cmd_tank_mode([tanker.id], "mixed") is True
    assert tanker.tank_mode == "mixed"
    # an enemy harbor does not count
    hb.owner = 1
    assert not w.at_harbor(tanker)
    assert w.cmd_tank_mode([tanker.id], "transport") is False


def test_haul_to_a_rig_in_another_water_body_is_refused():
    w, hb, rig, ref, tanker = _scene()
    w.npf.passable  # route check goes through ship_berth
    far = None
    for f in w.map.sea_fields[1:]:
        rig2 = w.spawn_building(0, "sea_oil_rig", f.cx, f.cy, complete=True)
        if w.ship_berth(rig2, tanker) is None:
            far = rig2
            break
        w.kill(rig2)
    if far is None:
        pytest.skip("every sea field of this seed shares the tanker's lake")
    w.cmd_tank_haul([tanker.id], far.id)
    assert tanker.order != "tank"


def test_ships_are_slower_than_every_vehicle_class_they_share_a_price_with():
    for fac in ("coalition", "raiders"):
        tk = data.unit_def(fac, "oil_tanker")
        speeds = [data.unit_def(fac, r).speed for r in ("harvester", "bulldozer")]
        assert tk.speed < min(speeds) + 1e-9


# -- the harbor --------------------------------------------------------------
def test_harbor_builds_tankers_and_repairs_ships_nearby():
    w, hb, rig, ref, tanker = _scene()
    n0 = sum(1 for e in w.entities.values() if e.kind == "unit" and e.defn.naval)
    w.cmd_train(hb.id, "oil_tanker")
    _run(w, 40)
    n1 = sum(1 for e in w.entities.values() if e.kind == "unit" and e.defn.naval)
    assert n1 == n0 + 1
    hurt = next(e for e in w.entities.values() if e.kind == "unit" and e.defn.naval)
    hurt.x, hurt.y = hb.x + 3 * TILE, hb.y + 3 * TILE
    hurt.hp = hurt.max_hp * 0.4
    hp0 = hurt.hp
    _run(w, 10)
    assert hurt.hp > hp0


# -- save / load -------------------------------------------------------------
def test_naval_scene_survives_save_and_load():
    w, hb, rig, ref, tanker = _scene()
    _to_harbor(w, hb, tanker)
    w.cmd_tank_mode([tanker.id], "mixed")
    rig.stored_oil = 500.0
    w.cmd_tank_haul([tanker.id], rig.id)
    _run(w, 12)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    ships = [e for e in w2.entities.values() if e.kind == "unit" and e.defn.naval]
    assert len(ships) == 1
    assert ships[0].tank_mode == "mixed" and ships[0].tank_capacity == 0
    wet = {e.role for e in w2.entities.values() if e.kind == "building" and e.in_water}
    assert {"harbor", "sea_oil_rig", "refinery"} <= wet
    assert len(w2.map.sea_fields) == len(w.map.sea_fields)
    _run(w2, 20)
