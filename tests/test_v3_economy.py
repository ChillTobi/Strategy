"""Feature update 3, part 1: economy and buildings (ARCHITECTURE.md section 10).

Start units, power changes, harvester production, bulldozer building
repairs, disable / sell buildings, selling units on the repair station,
concrete walls, the research framework with the 150mm cannon, drill
improvement (deep oil fields) and medic training upgrades, plus save-game
compatibility.
"""
import json
import math
import random

import pytest

from wasteland import data
from wasteland.mapgen import DIRT, OIL, GameMap, _Generator, mark_deep_fields
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def arena(fog=False, seed=11, size="small"):
    """Empty world (no start entities) whose terrain is flattened to DIRT."""
    w = World(seed, size, fog_of_war=fog, _empty=True)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond():
            return True
    return False


def collect(w, seconds, cond=None):
    evs = []
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        evs += w.drain_events()
        if cond is not None and cond():
            break
    return evs


def of(evs, etype):
    return [e for e in evs if e["type"] == etype]


def T(t):
    return t * TILE + TILE / 2


def disarm(*units):
    for u in units:
        u.weapons, u.cooldowns = [], []


def base(w, pid=0, *roles):
    """Main building (+40) plus finished buildings in a row below it."""
    out = [w.spawn_building(pid, "main_building", 3, 3)]
    x = 3
    for role in roles:
        fw, fh = data.building_def(w.players[pid].faction, role).footprint
        out.append(w.spawn_building(pid, role, x, 9))
        x += fw + 1
    w.update(SIM_DT)
    return out


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_new_roles_are_fully_defined_for_both_factions(faction):
    other = data.other_faction(faction)
    for role in ("sniper", "engineer", "recon_scanner"):
        d = data.unit_def(faction, role)
        assert d.name and d.name != data.unit_def(other, role).name and d.description
        assert all(r in data.ALL_BUILDING_ROLES for r in d.produced_at + d.prereqs)
        assert all(w in data.WEAPONS for w in d.weapons)
    for role in ("concrete_wall", "science_center"):
        d = data.building_def(faction, role)
        assert d.name and d.name != data.building_def(other, role).name and d.description
        assert all(r in data.ALL_BUILDING_ROLES for r in d.prereqs)
        assert role in data._CONSTRUCTION_ORDER
    for uid in data.UPGRADE_IDS:
        u = data.upgrade_def(faction, uid)
        assert u.name and u.cost > 0 and u.time > 0 and u.description
        assert "{" not in u.description
        # the faction update made upgrades faction specific (napalm: Raiders only)
        assert (uid in data.building_def(faction, u.researched_at).researches) == u.available
        assert all(r in data.ALL_BUILDING_ROLES for r in u.requires)
        assert all(r == "*" or r in data.ALL_UNIT_ROLES or r in data.ALL_BUILDING_ROLES
                   for r in u.roles)
    # descriptions name the faction's buildings
    for d in list(data.UNITS.values()) + list(data.BUILDINGS.values()):
        assert "{" not in d.description, d


def test_roles_waiting_for_models_are_hidden_from_the_renderer_lists():
    for role in data.PENDING_MODEL_ROLES:
        assert role not in data.UNIT_ROLES and role not in data.BUILDING_ROLES
        assert role not in data.CONSTRUCTION_MENU
        assert role in data.ALL_UNIT_ROLES or role in data.ALL_BUILDING_ROLES
    for b in data.BUILDINGS.values():
        assert not set(b.produces) & set(data.PENDING_MODEL_ROLES)
    assert set(data.UNIT_ROLES) | set(data.PENDING_MODEL_ROLES) >= set(data.ALL_UNIT_ROLES)


def test_balance_numbers_of_the_request():
    c = "coalition"
    assert data.WEAPONS["heli_mg"].targets_air and data.WEAPONS["heli_mg"].targets_ground
    assert data.unit_def(c, "light_heli").ammo == 40
    # sniper: ~2x the soldier's range, one shot kills a soldier, weak vs armour
    rifle, sr = data.WEAPONS["rifle"], data.WEAPONS["sniper_rifle"]
    assert sr.range >= 1.9 * rifle.range and not sr.targets_air
    for f in data.FACTION_IDS:
        sniper = data.unit_def(f, "sniper")
        for victim in data.FACTION_IDS:
            sol = data.unit_def(victim, "soldier")
            assert sr.damage * sniper.damage_mult >= sol.hp
    assert data.damage_multiplier("sniper", "heavy") < 0.1
    # medic / engineer sidearm: 40 % of the rifle
    side = data.WEAPONS["sidearm"]
    assert side.damage / side.cooldown == pytest.approx(0.4 * rifle.damage / rifle.cooldown)
    for role in ("medic", "engineer"):
        assert data.unit_def(c, role).weapons == ("sidearm",)
    # engineer field repair: a quarter of the repair station
    assert data.unit_def(c, "engineer").field_repair_rate == pytest.approx(
        data.building_def(c, "repair_station").repair_rate / 4)
    # crushers
    for role in ("bulldozer", "harvester", "heavy", "cannon_truck", "rocket_truck"):
        assert data.unit_def(c, role).crushes
    for role in ("buggy", "aa_jeep", "soldier", "light_heli"):
        assert not data.unit_def(c, role).crushes
    # fortify: both trucks / tanks, only the cannon truck strikes sniper marks
    # (v8 balance tweaks, section 14: 3x -> 4.5x)
    assert data.unit_def(c, "cannon_truck").fortify.mark_range_mult == 4.5
    assert data.unit_def(c, "heavy").fortify.mark_range_mult == 0.0
    assert data.unit_def(c, "heavy").fortify.deploy_time == 3.0
    # energy
    for role, power in (("main_building", 40), ("barracks", 0), ("light_tower", 0)):
        assert data.building_def(c, role).power == power
    assert not data.building_def(c, "light_tower").needs_power_to_fire
    assert data.building_def(c, "concrete_wall").cost == 30
    assert data.building_def(c, "science_center").prereqs == ("vehicle_factory",)
    assert data.building_def(c, "com_station").recon.cooldown == 120.0


def test_factory_name_and_harvester_only_in_the_factory():
    assert data.building_def("coalition", "vehicle_factory").name == "Factory"
    assert data.building_def("raiders", "vehicle_factory").name == "Chop Shop"
    for f in data.FACTION_IDS:
        assert data.unit_def(f, "harvester").produced_at == ("vehicle_factory",)
        assert "harvester" not in data.building_def(f, "main_building").produces
        assert "harvester" in data.building_def(f, "vehicle_factory").produces
        assert data.building_def(f, "refinery").free_unit == "harvester"
    assert "Requires Factory" in data.building_def("coalition", "repair_station").description
    assert "Requires Chop Shop" in data.building_def("raiders", "repair_station").description
    w = arena()
    hq, = base(w)
    assert not w.cmd_train(hq.id, "harvester")
    ok, reason = w.can_produce(0, "harvester")
    assert not ok and reason == "Requires Factory"
    w.players[0].oil = 5000
    fac = w.spawn_building(0, "vehicle_factory", 20, 3)
    assert w.cmd_train(fac.id, "harvester")


# ---------------------------------------------------------------------------
# start state and energy
# ---------------------------------------------------------------------------

def test_every_player_starts_with_a_bulldozer_and_a_buggy():
    w = World(3, "small", human_faction="raiders")
    for p in w.players:
        roles = sorted(u.role for u in w.units_of(p.id))
        # section 15: start units per faction (the Coalition's "buggy" is the
        # Patrol Jeep)
        assert roles == sorted(data.start_units(p.faction))
        assert roles == (["buggy", "bulldozer"] if p.faction == "raiders"
                         else ["bulldozer", "patrol_jeep"])
        hq = next(b for b in w.buildings_of(p.id))
        for u in w.units_of(p.id):
            assert w.ground_passable(*u.tile())
            assert math.hypot(u.x - hq.x, u.y - hq.y) < 4 * TILE
        a, b = w.units_of(p.id)
        assert math.hypot(a.x - b.x, a.y - b.y) > 10      # two different spots


def test_barracks_and_light_tower_need_no_energy():
    w = arena()
    base(w, 0, "barracks", "light_tower")
    p = w.players[0]
    assert p.power_produced == 40 and p.power_consumed == 0
    assert not w.can_disable(w.buildings_of(0)[1].id)


# ---------------------------------------------------------------------------
# disable
# ---------------------------------------------------------------------------

def test_disable_button_only_on_energy_consumers():
    w = arena()
    hq, plant, bar, fac = base(w, 0, "power_plant", "barracks", "vehicle_factory")
    assert [w.can_disable(b.id) for b in (hq, plant, bar, fac)] == [False, False, False, True]
    assert not w.cmd_set_enabled(plant.id, False) and plant.enabled
    assert w.ability_state(fac.id)["power"] == {"can_disable": True, "enabled": True}


def test_disabled_building_draws_no_energy_and_does_nothing():
    w = arena()
    hq, fac, rig_dummy = base(w, 0, "vehicle_factory", "power_plant")
    p = w.players[0]
    p.oil = 5000
    assert p.power_consumed == 40
    assert w.cmd_train(fac.id, "patrol_jeep")       # Coalition: no buggy (section 15)
    run(w, 1.0)
    prog = fac.queue[0]["progress"]
    w.drain_events()
    assert w.cmd_set_enabled(fac.id, False)
    assert p.power_consumed == 0 and not fac.enabled
    ev = of(w.drain_events(), "building_toggled")
    assert ev == [{"type": "building_toggled", "pid": 0, "id": fac.id,
                   "role": "vehicle_factory", "enabled": False}]
    run(w, 2.0)
    assert fac.queue[0]["progress"] == prog              # production paused
    assert fac.status_text() == "Disabled"
    w.cmd_set_enabled(fac.id, True)
    run(w, 0.5)
    assert fac.queue[0]["progress"] > prog and p.power_consumed == 40


def test_disabled_tower_stops_firing_and_radar_goes_offline():
    w = arena()
    hq, plant, cs = base(w, 0, "power_plant", "com_station")
    tower = w.spawn_building(0, "cannon_tower", 20, 20)
    enemy = w.spawn_unit(1, "buggy", T(20), T(23))
    disarm(enemy)
    w.update(SIM_DT)
    assert w.has_radar(0) and cs.radar_active
    w.cmd_set_enabled(tower.id, False)
    w.cmd_set_enabled(cs.id, False)
    run(w, 3.0)
    assert enemy.hp == enemy.max_hp
    assert not w.has_radar(0) and not cs.radar_active
    w.cmd_set_enabled(tower.id, True)
    assert run_until(w, lambda: enemy.hp < enemy.max_hp, 4.0)


def test_disabled_rig_does_not_pump_and_refinery_takes_no_oil():
    w = arena()
    base(w, 0, "power_plant")
    f = next(f for f in w.map.oil_fields if f.rig_spots)
    rig = w.spawn_building(0, "oil_rig", *f.rig_spots[0])
    run(w, 1.0)
    stored = rig.stored_oil
    assert stored > 0
    w.cmd_set_enabled(rig.id, False)
    run(w, 1.0)
    assert rig.stored_oil == stored
    ref = w.spawn_building(0, "refinery", 20, 20)
    assert w.nearest_refinery(0, ref.x, ref.y) is ref
    w.cmd_set_enabled(ref.id, False)
    assert w.nearest_refinery(0, ref.x, ref.y) is None


def test_disabled_state_is_saved():
    w = arena()
    hq, fac = base(w, 0, "vehicle_factory")
    w.cmd_set_enabled(fac.id, False)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert not w2.get(fac.id).enabled
    w2.update(SIM_DT)
    assert w2.players[0].power_consumed == 0


# ---------------------------------------------------------------------------
# sell buildings
# ---------------------------------------------------------------------------

def test_sell_refunds_80_percent_and_removes_the_building():
    w = arena()
    hq, plant, fac = base(w, 0, "power_plant", "vehicle_factory")
    p = w.players[0]
    p.oil = 1000
    price = data.building_def("coalition", "vehicle_factory").cost
    assert w.sell_value(fac.id) == int(round(price * data.SELL_RATIO)) == 1600
    assert w.can_sell(fac.id) == (True, "")
    assert w.ability_state(fac.id)["sell"] == {"can": True, "value": 1600, "reason": "",
                                              "refund": 0}
    tiles = fac.tiles()
    assert w.cmd_sell(fac.id) == 1600
    assert p.oil == 2600 and w.get(fac.id) is None
    assert all(w.ground_passable(x, y) for x, y in tiles)
    assert all(w.building_grid[y * w.map.width + x] == 0 for x, y in tiles)
    evs = w.drain_events()
    sold = of(evs, "sold")
    assert sold == [{"type": "sold", "pid": 0, "id": fac.id, "kind": "building",
                     "role": "vehicle_factory", "x": fac.x, "y": fac.y, "amount": 1600,
                     "refund": 0}]
    assert not of(evs, "destroyed")
    assert p.stats["buildings_lost"] == 0


def test_main_building_cannot_be_sold():
    w = arena()
    hq, = base(w)
    ok, reason = w.can_sell(hq.id)
    assert not ok and "cannot be sold" in reason
    assert w.cmd_sell(hq.id) == 0 and w.get(hq.id) is hq
    assert of(w.drain_events(), "cannot_build")


def test_sell_refunds_the_queue_and_a_construction_site():
    w = arena()
    hq, fac = base(w, 0, "vehicle_factory")
    p = w.players[0]
    p.oil = 5000
    w.cmd_train(fac.id, "patrol_jeep")             # Coalition: no buggy (section 15)
    w.cmd_train(fac.id, "cannon_truck")
    run(w, 1.0)
    queued = sum(q["cost"] for q in fac.queue)
    oil = p.oil
    w.cmd_sell(fac.id)
    assert p.oil == pytest.approx(oil + 1600 + queued)
    assert of(w.drain_events(), "production_refund")
    # a site was prepaid: 80 % of its price back, whatever the progress
    dz = w.spawn_unit(0, "bulldozer", T(20), T(20))
    assert w.cmd_build(dz.id, "power_plant", 22, 18)
    site = w.get(w.layout_grid(0)[18 * w.map.width + 22])
    run(w, 2.0)
    assert not site.complete and site.build_progress > 0
    oil = p.oil
    assert w.cmd_sell(site.id) == 240
    assert p.oil == oil + 240
    run(w, 0.5)
    assert dz.order == "idle"


def test_selling_a_repair_station_releases_the_unit_on_its_pad():
    w = arena()
    hq, plant, st = base(w, 0, "power_plant", "repair_station")
    w.players[0].oil = 5000
    truck = w.spawn_unit(0, "cannon_truck", T(20), T(20))
    truck.hp = 100
    w.cmd_repair([truck.id], st.id)
    assert run_until(w, lambda: truck.repair_state == "repairing", 30)
    w.cmd_sell(st.id)
    run(w, 0.5)
    assert truck.order == "idle" and truck.dock_id is None


# ---------------------------------------------------------------------------
# selling units on the repair station
# ---------------------------------------------------------------------------

def test_full_health_unit_parks_on_the_repair_pad_and_is_sold():
    w = arena()
    hq, plant, st = base(w, 0, "power_plant", "repair_station")
    p = w.players[0]
    p.oil = 0
    truck = w.spawn_unit(0, "cannon_truck", T(20), T(20))
    ok, reason = w.can_sell_unit(truck.id)
    assert not ok and reason == "Park it on a Repair Depot to sell it"
    px, py = st.pad_point()
    assert w.smart_action([truck.id], px, py) == "repair"
    w.cmd_smart([truck.id], px, py)
    assert truck.order == "repair" and truck.repair_park
    assert run_until(w, lambda: truck.repair_state == "parked", 30)
    run(w, 3.0)
    assert truck.parked and truck.order == "repair"        # stays there
    assert truck.status_text() == "Parked on the repair pad"
    st_ab = w.ability_state(truck.id)["sell"]
    value = int(round(data.unit_def("coalition", "cannon_truck").cost * data.UNIT_SELL_RATIO))
    assert st_ab == {"can": True, "value": value, "reason": ""}
    w.drain_events()
    assert w.cmd_sell_unit(truck.id) == value == 720
    assert p.oil == 720 and w.get(truck.id) is None and st.docked_id is None
    ev = of(w.drain_events(), "sold")
    assert ev and ev[0]["kind"] == "unit" and ev[0]["role"] == "cannon_truck"
    assert p.stats["units_lost"] == 0


def test_damaged_unit_on_the_pad_sells_for_the_flat_price():
    w = arena()
    hq, plant, st = base(w, 0, "power_plant", "repair_station")
    w.players[0].oil = 0                       # no oil: the repair halts on the pad
    buggy = w.spawn_unit(0, "buggy", T(20), T(20))
    buggy.hp = 20
    w.cmd_repair([buggy.id], st.id)
    assert run_until(w, lambda: buggy.repair_state == "no_oil", 30)
    assert w.can_sell_unit(buggy.id)[0]
    assert w.cmd_sell_unit(buggy.id) == int(round(buggy.defn.cost * 0.8))


def test_parked_unit_makes_room_for_a_damaged_one():
    w = arena()
    hq, plant, st = base(w, 0, "power_plant", "repair_station")
    w.players[0].oil = 5000
    parked = w.spawn_unit(0, "buggy", T(20), T(20))
    assert w.cmd_repair([parked.id], st.id, park=True) == 1
    assert run_until(w, lambda: parked.repair_state == "parked", 30)
    hurt = w.spawn_unit(0, "cannon_truck", T(22), T(22))
    hurt.hp = 100
    w.cmd_repair([hurt.id], st.id)
    assert run_until(w, lambda: hurt.repair_state == "repairing", 30)
    assert parked.order != "repair" and parked.dock_id is None


def test_groups_of_undamaged_units_still_gather_beside_the_station():
    w = arena()
    hq, plant, st = base(w, 0, "power_plant", "repair_station")
    a = w.spawn_unit(0, "buggy", T(20), T(20))
    b = w.spawn_unit(0, "buggy", T(21), T(20))
    w.cmd_smart([a.id, b.id], *st.pad_point())
    assert a.order == "move" and b.order == "move"
    assert not w.cmd_repair([a.id], st.id)            # undamaged, not parking


def test_carrying_or_infantry_units_cannot_be_sold():
    w = arena()
    hq, plant, st = base(w, 0, "power_plant", "repair_station")
    sol = w.spawn_unit(0, "soldier", T(20), T(20))
    assert w.can_sell_unit(sol.id) == (False, "Only vehicles and helicopters can be sold")
    heli = w.spawn_unit(0, "heavy_heli", T(20), T(24))
    truck = w.spawn_unit(0, "buggy", T(22), T(24))
    w.lift(heli, truck)
    assert w.can_sell_unit(heli.id) == (False, "Unload the vehicle first")


# ---------------------------------------------------------------------------
# bulldozer repairs buildings
# ---------------------------------------------------------------------------

def test_bulldozer_repairs_a_building_for_oil():
    w = arena()
    hq, plant = base(w, 0, "power_plant")
    p = w.players[0]
    p.oil = 1000
    plant.hp = 100
    dz = w.spawn_unit(0, "bulldozer", T(20), T(20))
    assert w.smart_action([dz.id], plant.x, plant.y) == "repair_building"
    w.cmd_smart([dz.id], plant.x, plant.y)
    assert dz.order == "repair_building" and dz.fix_id == plant.id
    evs = collect(w, 60, lambda: plant.hp >= plant.max_hp)
    assert plant.hp == plant.max_hp
    run(w, 0.5)
    assert dz.order == "idle"
    assert of(evs, "building_repaired")[0]["id"] == plant.id
    # a full repair costs BUILDING_REPAIR_COST of the price: 600 of 700 hp here
    price = data.building_def("coalition", "power_plant").cost
    expected = price * data.BUILDING_REPAIR_COST * (plant.max_hp - 100) / plant.max_hp
    assert 1000 - p.oil == pytest.approx(expected, rel=1e-6)
    assert expected < price * data.BUILDING_REPAIR_COST


def test_building_repair_rate_scales_with_size_and_dozers_stack():
    w = arena()
    hq, fac = base(w, 0, "vehicle_factory")
    w.players[0].oil = 10000
    dz = w.spawn_unit(0, "bulldozer", T(20), T(20))
    assert w.building_repair_rate(fac, dz) == pytest.approx(25.0 * 1.5)
    tower = w.spawn_building(0, "light_tower", 30, 30)
    assert w.building_repair_rate(tower, dz) == pytest.approx(25.0)
    fac.hp = fac.max_hp * 0.3
    dz2 = w.spawn_unit(0, "bulldozer", T(21), T(20))
    assert w.cmd_repair_building([dz.id, dz2.id], fac.id) == 2
    assert run_until(w, lambda: dz.fix_state == dz2.fix_state == "repairing", 30)
    hp0 = fac.hp
    run(w, 1.0)
    assert fac.hp - hp0 == pytest.approx(2 * 25.0 * 1.5, rel=0.05)


def test_building_repair_stops_when_the_oil_runs_out():
    w = arena()
    hq, plant = base(w, 0, "power_plant")
    p = w.players[0]
    p.oil = 20
    plant.hp = 100
    dz = w.spawn_unit(0, "bulldozer", T(8), T(13))
    w.cmd_repair_building([dz.id], plant.id)
    evs = collect(w, 40, lambda: dz.order == "idle")
    assert dz.order == "idle" and p.oil == pytest.approx(0.0, abs=1e-6)
    assert 100 < plant.hp < plant.max_hp
    assert of(evs, "insufficient_oil")


def test_repair_building_refused_for_full_sites_and_enemies():
    w = arena()
    hq, plant = base(w, 0, "power_plant")
    dz = w.spawn_unit(0, "bulldozer", T(20), T(20))
    assert w.cmd_repair_building([dz.id], plant.id) == 0          # undamaged
    enemy = w.spawn_building(1, "power_plant", 30, 30)
    enemy.hp = 10
    assert w.cmd_repair_building([dz.id], enemy.id) == 0
    site = w.spawn_building(0, "barracks", 20, 3, complete=False)
    assert w.smart_action([dz.id], site.x, site.y) == "build"
    # the main building has a nominal price for repairs
    hq.hp = hq.max_hp - 300
    assert w.building_repair_cost(hq) > 0


# ---------------------------------------------------------------------------
# concrete walls
# ---------------------------------------------------------------------------

def test_wall_line_snaps_to_eight_directions():
    wl = World.wall_line
    assert wl(5, 5, 5, 5) == [(5, 5)]
    assert wl(5, 5, 9, 6) == [(5, 5), (6, 5), (7, 5), (8, 5), (9, 5)]
    assert wl(5, 5, 4, 1) == [(5, 5), (5, 4), (5, 3), (5, 2), (5, 1)]
    assert wl(5, 5, 10, 8) == [(5 + i, 5 + i) for i in range(5)]
    assert wl(5, 5, 2, 8) == [(5 - i, 5 + i) for i in range(4)]
    assert len(wl(0, 0, 100, 0)) == data.WALL_MAX_SEGMENTS


def test_wall_line_is_placed_paid_and_built_segment_by_segment():
    w = arena()
    base(w)
    p = w.players[0]
    p.oil = 1000
    dz = w.spawn_unit(0, "bulldozer", T(20), T(25))
    cells = World.wall_line(15, 20, 24, 20)
    plan = w.wall_plan(0, cells, dz)
    assert len(plan) == 10 and all(prob == "" for _x, _y, prob in plan)
    w.drain_events()
    assert w.cmd_build_wall([dz.id], cells) == 10
    assert p.oil == 1000 - 10 * 30
    ev = of(w.drain_events(), "wall_placed")
    assert len(ev) == 1 and ev[0]["count"] == 10 and ev[0]["cost"] == 300
    walls = [w.get(i) for i in ev[0]["ids"]]
    assert all(b.role == "concrete_wall" and not b.complete for b in walls)
    # blueprints block nothing yet (section 130)
    assert all(b.plan for b in walls) and all(w.ground_passable(x, 20) for x in range(15, 25))
    assert dz.order == "build" and len(dz.build_queue) == 9
    assert run_until(w, lambda: all(b.complete for b in walls), 120)
    run(w, 0.5)
    assert dz.order == "idle" and dz.build_queue == []
    # connected drawing
    assert w.wall_links(walls[0]) == [(1, 0)]
    assert sorted(w.wall_links(walls[4])) == [(-1, 0), (1, 0)]


def test_wall_skips_invalid_segments_and_stops_without_oil():
    w = arena()
    base(w)
    p = w.players[0]
    w.spawn_building(0, "power_plant", 18, 20)          # blocks two cells of the line
    p.oil = 4 * 30 + 10
    dz = w.spawn_unit(0, "bulldozer", T(20), T(25))
    cells = World.wall_line(14, 20, 25, 20)
    plan = w.wall_plan(0, cells, dz)
    assert [prob for x, _y, prob in plan if x in (18, 19)] == ["Blocked by a building"] * 2
    w.drain_events()
    assert w.cmd_build_wall([dz.id], cells) == 4
    assert of(w.drain_events(), "insufficient_oil")
    assert p.oil == 10


def test_a_group_of_dozers_spreads_over_the_wall_line():
    w = arena()
    base(w)
    w.players[0].oil = 1000
    d1 = w.spawn_unit(0, "bulldozer", T(15), T(24))
    d2 = w.spawn_unit(0, "bulldozer", T(24), T(24))
    cells = World.wall_line(14, 20, 25, 20)
    assert w.cmd_build_wall([d1.id, d2.id], cells) == 12
    assert d1.build_id != d2.build_id
    walls = [w.get(i) for i in [d1.build_id] + d1.build_queue]
    assert len(walls) == 12
    assert run_until(w, lambda: all(b.complete for b in walls), 60)


def test_walls_block_paths_and_free_them_when_destroyed():
    w = arena()
    base(w)
    w.players[0].oil = 1000
    for y in range(0, w.map.height):
        w.spawn_building(0, "concrete_wall", 30, y)
    a, b = w.pf.component(20, 24), w.pf.component(40, 24)      # off the arena oil fields
    assert a and b and a != b
    wall = w.get(w.layout_grid(0)[20 * w.map.width + 30])
    w.kill(wall)
    assert w.pf.component(20, 24) == w.pf.component(40, 24)


def test_moving_units_repath_around_a_new_wall():
    w = arena()
    base(w)
    w.players[0].oil = 1000
    buggy = w.spawn_unit(1, "buggy", T(10), T(30))
    disarm(buggy)
    w.cmd_move([buggy.id], T(40), T(30))
    run(w, 0.2)
    assert buggy.path
    dz = w.spawn_unit(0, "bulldozer", T(25), T(36))
    w.cmd_build_wall([dz.id], World.wall_line(25, 22, 25, 38))
    for b in w.buildings_of(0):
        w.begin_construction(b)
    assert buggy.path_pending           # re-pathing around the new wall
    assert run_until(w, lambda: buggy.order == "idle", 40)
    assert math.hypot(buggy.x - T(40), buggy.y - T(30)) < TILE


def test_walls_are_not_auto_targeted_and_do_not_keep_a_player_alive():
    w = arena()
    w.spawn_building(1, "main_building", 50, 50)
    wall = w.spawn_building(0, "concrete_wall", 20, 20)
    tank = w.spawn_unit(1, "heavy", T(20), T(23))
    run(w, 3.0)
    assert wall.hp == wall.max_hp                       # ignored by auto-targeting
    assert w.players[0].defeated and w.winner == 1      # walls do not count
    w2 = arena()
    wall = w2.spawn_building(0, "concrete_wall", 20, 20)
    tank = w2.spawn_unit(1, "heavy", T(20), T(23))
    w2.cmd_attack([tank.id], wall.id)                   # explicit orders work
    assert run_until(w2, lambda: wall.hp < wall.max_hp, 5.0)


def test_wall_cannot_be_built_without_a_main_building():
    w = arena()
    dz = w.spawn_unit(0, "bulldozer", T(20), T(25))
    w.players[0].oil = 1000
    assert w.cmd_build_wall([dz.id], [(20, 20)]) == 0
    assert of(w.drain_events(), "cannot_build")


# ---------------------------------------------------------------------------
# research
# ---------------------------------------------------------------------------

def science(w, pid=0):
    bs = base(w, pid, "power_plant", "vehicle_factory", "science_center", "barracks")
    return bs[3]


def test_research_is_paid_progresses_and_completes():
    w = arena()
    sc = science(w)
    p = w.players[0]
    p.oil = 5000
    up = data.upgrade_def("coalition", "cannon_150mm")
    st = w.research_state(sc.id)
    assert [o["id"] for o in st["options"]] == list(sc.defn.researches)
    assert all(o["state"] == "available" for o in st["options"])
    w.drain_events()
    assert w.cmd_research(sc.id, "cannon_150mm")
    assert p.oil == 5000 - up.cost
    assert of(w.drain_events(), "research_started")
    assert w.research_state(sc.id)["active"] == "cannon_150mm"
    # one research at a time per building
    assert not w.cmd_research(sc.id, "drill_improvement")
    assert w.can_research(sc.id, "drill_improvement")[1].startswith("Busy researching")
    run(w, up.time / 2)
    assert sc.research["progress"] == pytest.approx(0.5, abs=0.02)
    assert sc.status_text().startswith("Researching 150mm Cannon")
    evs = collect(w, up.time / 2 + 1)
    done = of(evs, "research_complete")
    assert done == [{"type": "research_complete", "pid": 0, "id": sc.id,
                     "upgrade": "cannon_150mm", "name": "150mm Cannon"}]
    assert w.has_upgrade(0, "cannon_150mm") and sc.research is None
    assert w.can_research(sc.id, "cannon_150mm") == (False, "Already researched")
    states = {o["id"]: o["state"] for o in w.research_state(sc.id)["options"]}
    assert states["cannon_150mm"] == "done"


def test_cancelled_research_is_refunded():
    w = arena()
    sc = science(w)
    p = w.players[0]
    p.oil = 5000
    w.cmd_research(sc.id, "trophy_system")
    run(w, 5.0)
    w.drain_events()
    w.cmd_cancel_research(sc.id)
    assert p.oil == 5000 and sc.research is None
    assert of(w.drain_events(), "research_cancelled")[0]["upgrade"] == "trophy_system"


def test_research_halts_while_disabled_or_low_power():
    w = arena()
    sc = science(w)
    w.players[0].oil = 5000
    w.cmd_research(sc.id, "drill_improvement")
    run(w, 1.0)
    prog = sc.research["progress"]
    w.cmd_set_enabled(sc.id, False)
    run(w, 2.0)
    assert sc.research["progress"] == prog
    w.cmd_set_enabled(sc.id, True)
    w.spawn_building(0, "heliport", 30, 30)            # -30: 140 used, 140 made
    w.spawn_building(0, "com_station", 34, 30)         # -40: low power
    w.update(SIM_DT)
    assert w.players[0].low_power
    prog = sc.research["progress"]
    run(w, 2.0)
    assert sc.research["progress"] == prog
    assert w.research_state(sc.id)["halted"]
    assert "halted" in sc.status_text()


def test_destroyed_or_sold_research_building_refunds():
    w = arena()
    sc = science(w)
    p = w.players[0]
    p.oil = 5000
    up = data.upgrade_def("coalition", "recon_drop")
    w.cmd_research(sc.id, "recon_drop")
    run(w, up.time / 4)
    prog = sc.research["progress"]
    oil = p.oil
    w.kill(sc)
    assert p.oil == pytest.approx(oil + up.cost * (1 - prog), rel=1e-6)
    sc = w.spawn_building(0, "science_center", 40, 40)
    p.oil = 5000
    w.cmd_research(sc.id, "recon_drop")
    run(w, 3.0)
    oil = p.oil
    assert w.cmd_sell(sc.id) == round(sc.paid * data.SELL_RATIO) == 2400
    assert p.oil == oil + up.cost + 2400          # research refunded in full


def test_same_upgrade_is_not_researched_twice_at_once():
    w = arena()
    sc = science(w)
    sc2 = w.spawn_building(0, "science_center", 40, 40)
    w.players[0].oil = 10000
    assert w.cmd_research(sc.id, "drill_improvement")
    ok, reason = w.can_research(sc2.id, "drill_improvement")
    assert not ok and reason == "Being researched elsewhere"
    assert w.can_research(sc2.id, "medic_training") == (False, "Not available here")


def test_medic_training_is_bought_in_the_barracks_and_needs_a_science_center():
    w = arena()
    hq, bar = base(w, 0, "barracks")
    w.players[0].oil = 5000
    st = w.research_state(bar.id)
    assert [o["id"] for o in st["options"]] == ["medic_training", "special_forces"]
    assert st["options"][0]["state"] == "locked"
    assert st["options"][0]["reason"] == "Requires Science Center"
    assert not w.cmd_research(bar.id, "medic_training")
    w.spawn_building(0, "science_center", 30, 30)
    assert w.cmd_research(bar.id, "medic_training")
    # the barracks (no energy) researches even on low power
    w.spawn_building(0, "heliport", 40, 40)
    w.update(SIM_DT)
    assert w.players[0].low_power
    run(w, data.upgrade_def("coalition", "medic_training").time + 1)
    assert w.has_upgrade(0, "medic_training")


def test_research_state_is_saved_and_old_saves_have_no_upgrades():
    w = arena()
    sc = science(w)
    w.players[0].oil = 5000
    w.cmd_research(sc.id, "cannon_150mm")
    run(w, 3.0)
    w.complete_research(0, "drill_improvement")
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    sc2 = w2.get(sc.id)
    assert sc2.research == sc.research
    assert w2.players[0].upgrades == ["drill_improvement"]


# ---------------------------------------------------------------------------
# upgrade effects
# ---------------------------------------------------------------------------

def test_150mm_cannon_boosts_damage_and_range():
    w = arena()
    w.spawn_building(1, "main_building", 50, 50)
    truck = w.spawn_unit(0, "cannon_truck", T(10), T(10))
    buggy = w.spawn_unit(0, "buggy", T(12), T(10))
    tower = w.spawn_building(0, "cannon_tower", 20, 20)
    r0, d0 = truck.max_range(), truck.damage_mult
    w.complete_research(0, "cannon_150mm")
    up = data.upgrade_def("coalition", "cannon_150mm")
    assert truck.max_range() == pytest.approx(r0 * up.range_mult)
    assert truck.damage_mult == pytest.approx(d0 * up.damage_mult)
    assert tower.upgrade_range == up.range_mult and tower.upgrade_damage == up.damage_mult
    assert buggy.upgrade_range == 1.0 and buggy.upgrade_damage == 1.0
    new = w.spawn_unit(0, "heavy", T(14), T(10))          # later units too
    assert new.upgrade_damage == up.damage_mult
    enemy = w.spawn_unit(1, "cannon_truck", T(14), T(14))
    assert enemy.upgrade_damage == 1.0                    # per player
    # the extra range is used: a target at 6.5 tiles (base range 6) is shot
    target = w.spawn_unit(1, "heavy", truck.x + 6.6 * TILE, truck.y)
    disarm(target, enemy)
    assert run_until(w, lambda: target.hp < target.max_hp, 5.0)


def test_upgrades_survive_save_and_load():
    w = arena()
    truck = w.spawn_unit(0, "cannon_truck", T(10), T(10))
    w.complete_research(0, "cannon_150mm")
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    t2 = w2.get(truck.id)
    assert t2.max_range() == pytest.approx(truck.max_range())
    assert t2.upgrade_damage == truck.upgrade_damage


def test_deep_fields_are_deterministic_fair_and_do_not_change_the_map():
    for seed in (1, 7, 42):
        m = GameMap.generate(seed, "medium")
        plain = GameMap(m.width, m.height, seed)
        plain.num_players = 2
        _Generator(plain, random.Random(seed), 2).run()
        assert bytes(plain.tiles) == bytes(m.tiles)
        assert [f.tiles for f in plain.oil_fields] == [f.tiles for f in m.oil_fields]
        deep = [f.deep for f in m.oil_fields]
        assert deep == [f.deep for f in GameMap.generate(seed, "medium").oil_fields]
        assert 0.3 <= sum(deep) / len(deep) <= 0.7
        # of the two fields closest to every start exactly one is deep
        for sx, sy in m.start_positions:
            home = sorted(m.oil_fields,
                          key=lambda f: (f.cx - sx - 1.5) ** 2 + (f.cy - sy - 1.5) ** 2)[:2]
            assert sum(f.deep for f in home) == 1
        mark_deep_fields(m)
        assert [f.deep for f in m.oil_fields] == deep
        # the flag comes back with a loaded map
        assert [f.deep for f in GameMap.from_dict(m.to_dict()).oil_fields] == deep


def test_drill_improvement_pumps_more_on_deep_fields_only():
    w = arena()
    fields = [f for f in w.map.oil_fields if f.rig_spots]
    deep = next(f for f in fields if f.deep)
    flat = next(f for f in fields if not f.deep)
    r1 = w.spawn_building(0, "oil_rig", *deep.rig_spots[0])
    r2 = w.spawn_building(0, "oil_rig", *flat.rig_spots[0])
    base_rate = r1.defn.pump_rate
    assert w.pump_rate(r1) == w.pump_rate(r2) == base_rate
    w.complete_research(0, "drill_improvement")
    assert w.pump_rate(r1) == pytest.approx(base_rate * 1.6)
    assert w.pump_rate(r2) == base_rate
    run(w, 2.0)
    assert r1.stored_oil == pytest.approx(r2.stored_oil * 1.6, rel=0.02)


def test_medic_training_heals_more_and_faster():
    w = arena()
    medic = w.spawn_unit(0, "medic", T(10), T(10))
    sol = w.spawn_unit(0, "soldier", T(11), T(10))
    sol.hp = 10
    assert run_until(w, lambda: medic.healing, 5.0)
    hp0 = sol.hp
    run(w, 1.0)
    normal = sol.hp - hp0
    assert normal == pytest.approx(medic.defn.heal_rate, rel=0.05)
    w.complete_research(0, "medic_training")
    hp0 = sol.hp
    run(w, 1.0)
    up = data.upgrade_def("coalition", "medic_training")
    assert sol.hp - hp0 == pytest.approx(normal * up.heal_mult * up.heal_speed_mult, rel=0.05)


def test_medics_heal_first_and_shoot_when_nobody_needs_them():
    w = arena()
    w.spawn_building(1, "main_building", 50, 50)
    medic = w.spawn_unit(0, "medic", T(10), T(10))
    sol = w.spawn_unit(0, "soldier", T(11), T(10))
    disarm(sol)
    sol.hp = 20
    enemy = w.spawn_unit(1, "soldier", T(13), T(10))
    disarm(enemy)
    run(w, 1.0)
    assert medic.order == "heal" and enemy.hp == enemy.max_hp
    sol.hp = sol.max_hp
    assert run_until(w, lambda: enemy.hp < enemy.max_hp, 5.0)


# ---------------------------------------------------------------------------
# save-game compatibility
# ---------------------------------------------------------------------------

NEW_UNIT_KEYS = ("repair_park", "build_queue", "fix_id", "fix_state", "ammo", "attack_pos",
                 "rearm_return", "scanners", "scanner_target", "fortify_state", "fortify_t",
                 "trophy_cd", "hidden", "reveal_t", "still_pos", "sabotage_id", "sabotage_t",
                 "life_t")
NEW_BUILDING_KEYS = ("enabled", "paid", "research", "recon_cd", "pad_queue")


def test_save_without_the_new_fields_loads_with_defaults():
    w = World(5, "small")
    run(w, 1.0)
    heli = w.spawn_unit(0, "light_heli", T(10), T(10))
    d = json.loads(json.dumps(w.to_dict()))
    for ed in d["entities"]:
        for k in NEW_UNIT_KEYS + NEW_BUILDING_KEYS:
            ed.pop(k, None)
    for pd in d["players"]:
        pd.pop("upgrades")
    d.pop("reveals")
    d.pop("marks")
    w2 = World.from_dict(d)
    assert w2.players[0].upgrades == [] and w2.reveals == [] and w2.marks == []
    h2 = w2.get(heli.id)
    assert h2.ammo == h2.ammo_max == 40 and h2.fortify_state == "" and h2.build_queue == []
    hq = next(b for b in w2.buildings_of(0))
    assert hq.enabled and hq.research is None and hq.paid == 0 and hq.pad_queue == []
    run(w2, 2.0)                    # and it plays on
    # round trip of the new state
    w2.reveals.append({"pid": 0, "x": 10.0, "y": 20.0, "radius": 64.0, "until": 99.0,
                       "kind": "recon"})
    w3 = World.from_dict(json.loads(json.dumps(w2.to_dict())))
    assert w3.reveals == w2.reveals


def test_save_with_content_waiting_for_models_passes_validation(tmp_path, monkeypatch):
    from wasteland import saveload
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    w = arena()
    base(w)
    w.spawn_building(0, "concrete_wall", 20, 20)
    w.spawn_building(0, "science_center", 30, 30)
    w.spawn_unit(0, "sniper", T(10), T(20))
    w.spawn_unit(1, "engineer", T(12), T(20))
    path = saveload.save_game(str(tmp_path / "v3.sav"), w, [])
    w2, _ais, _meta = saveload.load_game(path)
    assert sorted(e.role for e in w2.entities.values()) == sorted(
        e.role for e in w.entities.values())
