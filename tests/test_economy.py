"""Construction, power, production and the oil economy."""
import math

import pytest

from wasteland import data
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond():
            return True
    return False


@pytest.fixture
def world():
    return World(3, "small", fog_of_war=False)


def hq_of(w, pid=0):
    return next(b for b in w.buildings_of(pid) if b.role == "main_building")


def dozer_of(w, pid=0):
    return next(u for u in w.units_of(pid) if u.role == "bulldozer")


def find_spot(w, role, pid=0, min_r=1):
    hq = hq_of(w, pid)
    for r in range(min_r, 20):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                if w.can_place(pid, role, hq.tx + dx, hq.ty + dy):
                    return hq.tx + dx, hq.ty + dy
    raise AssertionError("no spot")


def rig_spot(w, pid=0):
    hq = hq_of(w, pid)
    fields = sorted(w.map.oil_fields, key=lambda f: math.hypot(f.cx - hq.tx, f.cy - hq.ty))
    for f in fields:
        for s in f.rig_spots:
            if w.can_place(pid, "oil_rig", *s):
                return s
    raise AssertionError("no rig spot")


def build(w, role, pid=0):
    """Order the dozer to build ``role`` and run until it is complete."""
    s = find_spot(w, role, pid) if role != "oil_rig" else rig_spot(w, pid)
    assert w.cmd_build(dozer_of(w, pid).id, role, *s)
    site = w.get(w.layout_grid(0)[s[1] * w.map.width + s[0]])
    assert run_until(w, lambda: site.complete, 120)
    return site


# ---------------------------------------------------------------------------
# start state / placement
# ---------------------------------------------------------------------------

def test_start_state(world):
    for p in world.players:
        assert p.oil == data.STARTING_OIL
        roles = sorted(e.role for e in world.entities.values() if e.owner == p.id)
        # feature update 3: every player also starts with a buggy (section 15:
        # the Coalition's is the Patrol Jeep)
        light = "patrol_jeep" if p.faction == "coalition" else "buggy"
        assert roles == sorted(["bulldozer", "main_building", light])
        hq = hq_of(world, p.id)
        assert (hq.tx, hq.ty) == tuple(world.map.start_positions[p.id]) and hq.complete
    assert world.players[0].faction == "coalition" and not world.players[0].is_ai
    assert world.players[1].faction == "raiders" and world.players[1].is_ai


def test_placement_rules(world):
    hq = hq_of(world)
    assert not world.can_place(0, "power_plant", hq.tx, hq.ty)              # on the HQ
    assert not world.can_place(0, "power_plant", -1, 0)                     # out of bounds
    assert not world.can_place(0, "power_plant", world.map.width - 1, 5)
    s = find_spot(world, "power_plant")
    assert world.can_place(0, "power_plant", *s)
    # oil rig: only on 2x2 OIL of one field
    assert not world.can_place(0, "oil_rig", *s)
    rs = rig_spot(world)
    assert world.can_place(0, "oil_rig", *rs)
    for (x, y) in [(rs[0] + dx, rs[1] + dy) for dx in (0, 1) for dy in (0, 1)]:
        assert world.map.tile(x, y) == OIL
    # normal buildings can't go on oil
    assert not world.can_place(0, "power_plant", *rs)
    # depleted fields can't take a rig
    world.map.field_at(*rs).reserve = 0
    assert not world.can_place(0, "oil_rig", *rs)


def test_build_prerequisites(world):
    assert world.can_build_role(0, "power_plant") == (True, "")
    ok, reason = world.can_build_role(0, "vehicle_factory")
    assert not ok and "Barracks" in reason
    assert not world.can_build_role(0, "heliport")[0]
    # v8 (section 14, R9): bulldozers can build another main building
    assert world.can_build_role(0, "main_building") == (True, "")
    for role in ("power_plant", "refinery", "oil_rig", "barracks", "light_tower"):
        assert world.can_build_role(0, role)[0], role
    # incomplete barracks don't count
    s = find_spot(world, "barracks")
    assert world.cmd_build(dozer_of(world).id, "barracks", *s)
    assert not world.can_build_role(0, "vehicle_factory")[0]
    site = world.get(world.layout_grid(0)[s[1] * world.map.width + s[0]])
    assert run_until(world, lambda: site.complete, 60)
    assert world.can_build_role(0, "vehicle_factory")[0]
    assert world.can_build_role(0, "heliport")[0]


def test_nothing_buildable_without_main_building(world):
    s = find_spot(world, "power_plant")
    world.kill(hq_of(world))
    for role in data.CONSTRUCTION_MENU:
        ok, reason = world.can_build_role(0, role)
        if role == "main_building":
            assert ok       # v8 (section 14): a new one can always be built
            continue
        if role == "airfield":
            continue        # Raiders only (section 74): the Coalition cannot build it at all
        assert not ok and "Command Center" in reason
    oil = world.players[0].oil
    assert not world.cmd_build(dozer_of(world).id, "power_plant", *s)
    assert world.players[0].oil == oil
    assert any(e["type"] == "cannot_build" for e in world.drain_events())


def test_cmd_build_pays_and_rejects_bad_requests(world):
    p = world.players[0]
    dz = dozer_of(world)
    s = find_spot(world, "power_plant")
    assert not world.cmd_build(dz.id, "oil_rig", *s)          # not on oil
    assert p.oil == data.STARTING_OIL
    p.oil = 100
    assert not world.cmd_build(dz.id, "power_plant", *s)
    assert any(e["type"] == "insufficient_oil" for e in world.drain_events())
    p.oil = 1000
    assert world.cmd_build(dz.id, "power_plant", *s)
    cost = data.building_def("coalition", "power_plant").cost
    assert p.oil == 1000 - cost
    site = world.get(world.layout_grid(0)[s[1] * world.map.width + s[0]])
    assert not site.complete and site.build_progress == 0
    assert site.hp == pytest.approx(site.max_hp * 0.1)
    assert dz.order == "build" and dz.build_id == site.id
    ev = world.drain_events()
    assert {"type": "building_placed", "pid": 0, "id": site.id, "role": "power_plant"} in ev
    # only bulldozers construct
    hv = world.spawn_unit(0, "soldier", dz.x, dz.y)
    s2 = find_spot(world, "barracks")
    assert not world.cmd_build(hv.id, "barracks", *s2)


# ---------------------------------------------------------------------------
# construction + power
# ---------------------------------------------------------------------------

def test_construction_completes_and_power_updates(world):
    p = world.players[0]
    assert p.power_produced == 40 and p.power_consumed == 0
    s = find_spot(world, "power_plant")
    world.cmd_build(dozer_of(world).id, "power_plant", *s)
    site = world.get(world.layout_grid(0)[s[1] * world.map.width + s[0]])
    run(world, 1.0)
    assert p.power_produced == 40           # construction sites give/consume nothing
    hp_mid = None
    assert run_until(world, lambda: site.build_progress > 0.5, 30)
    hp_mid = site.hp
    assert site.max_hp * 0.1 < hp_mid < site.max_hp
    assert run_until(world, lambda: site.complete, 30)
    assert site.hp == pytest.approx(site.max_hp)
    world.update(SIM_DT)
    assert p.power_produced == 140
    ev = world.drain_events()
    assert any(e["type"] == "building_complete" and e["id"] == site.id for e in ev)
    assert p.stats["buildings_built"] == 1
    assert dozer_of(world).order == "idle"


def test_two_dozers_build_faster(world):
    def build_time(n_dozers):
        w = World(3, "small", fog_of_war=False)
        dz = dozer_of(w)
        extra = [w.spawn_unit(0, "bulldozer", dz.x + 20 * i, dz.y) for i in range(1, n_dozers)]
        s = find_spot(w, "barracks", min_r=4)
        assert w.cmd_build(dz.id, "barracks", *s)
        site = w.get(w.layout_grid(0)[s[1] * w.map.width + s[0]])
        w.cmd_resume_build([e.id for e in extra], site.id)
        t0 = w.time
        assert run_until(w, lambda: site.complete, 60)
        return w.time - t0
    one = build_time(1)
    two = build_time(2)
    assert two < one * 0.75


def test_dozer_stops_when_ordered_away_and_resumes(world):
    dz = dozer_of(world)
    s = find_spot(world, "barracks")
    world.cmd_build(dz.id, "barracks", *s)
    site = world.get(world.layout_grid(0)[s[1] * world.map.width + s[0]])
    assert run_until(world, lambda: site.build_progress > 0.2, 30)
    world.cmd_move([dz.id], dz.x + 6 * TILE, dz.y)
    prog = site.build_progress
    run(world, 2.0)
    assert site.build_progress == prog
    world.cmd_smart([dz.id], site.x, site.y)          # right-click on own site
    assert dz.order == "build"
    assert run_until(world, lambda: site.complete, 60)


def test_low_power_event_and_flags(world):
    build(world, "barracks")              # 40 - 0 (needs no energy since update 3)
    p = world.players[0]
    assert not p.low_power
    world.spawn_building(0, "vehicle_factory", *find_spot(world, "vehicle_factory"))  # -40
    world.update(SIM_DT)
    assert not p.low_power
    world.spawn_building(0, "heliport", *find_spot(world, "heliport"))    # -30
    world.drain_events()
    world.update(SIM_DT)
    assert p.low_power and p.power_ratio < 1.0
    assert any(e["type"] == "low_power" and e["pid"] == 0 for e in world.drain_events())
    assert all(not b.powered for b in world.buildings_of(0))
    world.update(SIM_DT)
    assert not any(e["type"] == "low_power" for e in world.drain_events())


# ---------------------------------------------------------------------------
# production
# ---------------------------------------------------------------------------

def test_training_costs_refunds_and_queue_limit(world):
    p = world.players[0]
    bar = build(world, "barracks")
    p.oil = 10000
    assert world.can_produce(0, "soldier") == (True, "")
    assert not world.can_produce(0, "buggy")[0]
    assert not world.cmd_train(bar.id, "buggy")
    cost = data.unit_def("coalition", "soldier").cost
    for i in range(data.MAX_QUEUE):
        assert world.cmd_train(bar.id, "soldier")
    assert not world.cmd_train(bar.id, "soldier")
    assert len(bar.queue) == data.MAX_QUEUE
    assert p.oil == 10000 - cost * data.MAX_QUEUE
    world.cmd_cancel_train(bar.id)
    assert p.oil == 10000 - cost * (data.MAX_QUEUE - 1)
    world.cmd_cancel_train(bar.id, 0)
    assert len(bar.queue) == data.MAX_QUEUE - 2
    p.oil = 50
    assert not world.cmd_train(bar.id, "soldier")
    assert any(e["type"] == "insufficient_oil" for e in world.drain_events())


def test_unit_trained_spawns_and_goes_to_rally(world):
    p = world.players[0]
    bar = build(world, "barracks")
    world.cmd_set_rally(bar.id, bar.x + 5 * TILE, bar.y + 5 * TILE)
    world.drain_events()
    assert world.cmd_train(bar.id, "soldier")
    build_time = data.unit_def("coalition", "soldier").build_time
    run(world, build_time + 0.2)
    ev = [e for e in world.drain_events() if e["type"] == "unit_ready"]
    assert len(ev) == 1 and ev[0]["role"] == "soldier"
    sol = world.get(ev[0]["id"])
    assert sol.order == "move"
    assert run_until(world, lambda: sol.order == "idle", 20)
    assert math.hypot(sol.x - bar.rally[0], sol.y - bar.rally[1]) < TILE
    assert p.stats["units_built"] == 1


def test_low_power_halves_production_speed_of_energy_consumers_only(world):
    p = world.players[0]
    bar = build(world, "barracks")
    fac = world.spawn_building(0, "vehicle_factory", *find_spot(world, "vehicle_factory"))
    hq = hq_of(world)
    world.update(SIM_DT)
    assert not p.low_power
    p.oil = 50000

    def progress():
        world.cmd_train(bar.id, "soldier")
        world.cmd_train(fac.id, "patrol_jeep")      # Coalition: no buggy (section 15)
        world.cmd_train(hq.id, "bulldozer")
        run(world, 1.0)
        out = (bar.queue[0]["progress"], fac.queue[0]["progress"], hq.queue[0]["progress"])
        world.cmd_cancel_train(bar.id)
        world.cmd_cancel_train(fac.id)
        world.cmd_cancel_train(hq.id)
        return out

    normal = progress()
    world.spawn_building(0, "heliport", *find_spot(world, "heliport"))
    world.spawn_building(0, "science_center", *find_spot(world, "science_center"))
    world.update(SIM_DT)
    assert p.low_power
    low = progress()
    # the factory consumes energy: half speed
    assert low[1] == pytest.approx(normal[1] * data.LOW_POWER_PRODUCTION_FACTOR, rel=0.05)
    # the barracks and the main building need no energy (A10): full speed
    assert low[0] == pytest.approx(normal[0], rel=0.05)
    assert low[2] == pytest.approx(normal[2], rel=0.05)


def test_training_does_not_need_main_building(world):
    bar = build(world, "barracks")
    world.kill(hq_of(world))
    assert world.can_produce(0, "soldier")[0]
    assert world.cmd_train(bar.id, "medic")


def test_helicopter_spawns_on_pad_in_the_air(world):
    world.players[0].oil = 20000
    build(world, "power_plant")
    build(world, "barracks")
    pad = build(world, "heliport")
    assert world.cmd_train(pad.id, "light_heli")
    run(world, data.unit_def("coalition", "light_heli").build_time + 0.2)
    helis = [u for u in world.units_of(0) if u.role == "light_heli"]
    assert len(helis) == 1 and helis[0].z == data.HELI_ALTITUDE
    assert math.hypot(helis[0].x - pad.x, helis[0].y - pad.y) < 3 * TILE


def test_vehicle_factory_builds_vehicles(world):
    world.players[0].oil = 20000
    build(world, "power_plant")
    build(world, "barracks")
    fac = build(world, "vehicle_factory")
    build(world, "com_station")                      # the artillery needs it (G1)
    before = {u.id for u in world.units_of(0)}       # bulldozer + start jeep
    # section 15: the Coalition builds the Patrol Jeep instead of the buggy
    # (the flak truck is Raiders only: the Coalition has no aa_jeep)
    assert not world.cmd_train(fac.id, "aa_jeep")
    for role in ("patrol_jeep", "cannon_truck", "rocket_truck", "harvester"):
        assert world.cmd_train(fac.id, role)
    assert run_until(world, lambda: not fac.queue, 80)
    roles = sorted(u.role for u in world.units_of(0) if u.id not in before)
    assert roles == ["cannon_truck", "harvester", "patrol_jeep", "rocket_truck"]
    for u in world.units_of(0):
        assert world.ground_passable(int(u.x // TILE), int(u.y // TILE))


# ---------------------------------------------------------------------------
# oil
# ---------------------------------------------------------------------------

def test_refinery_harvester_and_oil_income(world):
    p = world.players[0]
    p.oil = 10000
    ref = build(world, "refinery")
    harvesters = [u for u in world.units_of(0) if u.role == "harvester"]
    assert len(harvesters) == 1
    hv = harvesters[0]
    rig = build(world, "oil_rig")
    assert rig.field_id is not None
    field = world.map.oil_fields[rig.field_id]
    reserve0 = field.reserve
    # (the harvester may have scooped the field while the rig was being built; it delivers
    # that load first and then works the finished rig)
    p.oil = 100.0                      # (income stops at the storage limit)
    assert run_until(world, lambda: hv.rig_id == rig.id, 90)
    run(world, 5.0)
    assert field.reserve < reserve0
    assert hv.order == "harvest" and hv.rig_id == rig.id
    p.oil = 100.0
    oil_before = p.oil
    world.drain_events()
    assert run_until(world, lambda: p.oil > oil_before, 150)
    delivered = []
    assert run_until(world, lambda: any(e["type"] == "oil_delivered" for e in
                                         (delivered.extend(world.drain_events()) or delivered)),
                     30)
    ev = next(e for e in delivered if e["type"] == "oil_delivered")
    assert ev["amount"] == pytest.approx(hv.defn.cargo_capacity)
    assert p.stats["oil_harvested"] >= hv.defn.cargo_capacity
    assert ref.docked_id in (None, hv.id)


def test_ai_income_multiplier(world):
    world.difficulty = "hard"
    world.players[0].oil = world.players[1].oil = 0.0     # room in the storage
    got = world.deliver_oil(1, 100)
    assert got == pytest.approx(100 * data.AI_INCOME_MULT["hard"])
    assert world.deliver_oil(0, 100) == 100


def test_only_one_harvester_docks_at_a_time(world):
    p = world.players[0]
    p.oil = 10000
    build(world, "refinery")
    rig = build(world, "oil_rig")
    rig.stored_oil = rig.defn.storage
    hv2 = world.spawn_unit(0, "harvester", rig.dock[0] + 3 * TILE, rig.dock[1])
    world.cmd_harvest([hv2.id], rig.id)
    loaders = 0
    for _ in range(int(30 / SIM_DT)):
        world.update(SIM_DT)
        n = sum(1 for u in world.units_of(0)
                if u.role == "harvester" and u.harvest_state == "loading")
        loaders = max(loaders, n)
        assert n <= 1
    assert loaders == 1
    assert all(u.cargo > 0 for u in world.units_of(0) if u.role == "harvester")


def test_field_depletion(world):
    p = world.players[0]
    p.oil = 10000
    rig = build(world, "oil_rig")
    field = world.map.oil_fields[rig.field_id]
    field.reserve = 10
    world.drain_events()
    run(world, 3.0)
    assert field.reserve == 0
    assert rig.stored_oil == pytest.approx(10, abs=1e-6) or rig.stored_oil > 0
    ev = [e for e in world.drain_events() if e["type"] == "field_depleted"]
    assert ev == [{"type": "field_depleted", "field_id": field.id}]


def test_harvester_moves_on_from_dry_rig(world):
    p = world.players[0]
    p.oil = 20000
    build(world, "refinery")
    rig = build(world, "oil_rig")
    hv = next(u for u in world.units_of(0) if u.role == "harvester")
    # dry up the field and empty the rig: the harvester must give it up
    world.map.oil_fields[rig.field_id].reserve = 0
    rig.stored_oil = 0
    assert run_until(world, lambda: hv.rig_id != rig.id or hv.order != "harvest", 10)
    # (v8, section 14: or it scoops another shallow field directly)
    assert hv.harvest_state in ("", "to_refinery", "waiting", "unloading", "to_field",
                                "scooping")


def test_right_click_rig_with_harvester(world):
    p = world.players[0]
    p.oil = 20000
    rig = build(world, "oil_rig")
    hv = world.spawn_unit(0, "harvester", hq_of(world).x, hq_of(world).y + 3 * TILE)
    world.cmd_smart([hv.id], rig.x, rig.y)
    assert hv.order == "harvest" and hv.rig_id == rig.id
