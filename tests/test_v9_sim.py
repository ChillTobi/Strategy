"""Patrol Jeep and MedVehicle (ARCHITECTURE.md section 15) - simulation side.

P1 the buggy is Raiders only (legacy Coalition buggies of old saves keep
working); P2 start units per faction (Coalition: bulldozer + Patrol Jeep,
Raiders: bulldozer + Dune Buggy); P3 the Patrol Jeep (Coalition factory, MG,
carries 2 infantry, boarding / unloading / bail-out); P4 the MedVehicle (2
medics on board + Advanced Medic Training: heals up to 5 infantry at once);
P6 the rest keeps working (no crushing, selling, saves).
"""
import json
import math

import pytest

from wasteland import data, saveload
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def arena(faction="coalition", seed=11):
    """Empty flat world; the human player (0) plays ``faction``.  Generator 2:
    a reloaded save regenerates the map (no plateaus or landmarks under it)."""
    w = World(seed, "small", human_faction=faction, fog_of_war=False, _empty=True, generator=2)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def T(t):
    return t * TILE + TILE / 2


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond():
            return True
    return False


def of(evs, etype):
    return [e for e in evs if e["type"] == etype]


def keep_alive(w):
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)


def roundtrip(w):
    return World.from_dict(json.loads(json.dumps(w.to_dict())))


def jeep_with(w, roles, x=T(20), y=T(20)):
    """A Coalition Patrol Jeep with ``roles`` already on board."""
    j = w.spawn_unit(0, "patrol_jeep", x, y)
    for i, r in enumerate(roles):
        p = w.spawn_unit(0, r, x + 20 + 8 * i, y + 20)
        w.board(j, p)
    return j


MEDIC_RATE = (data.unit_def("coalition", "medic").heal_rate
              * data.upgrade_def("coalition", "medic_training").heal_mult
              * data.upgrade_def("coalition", "medic_training").heal_speed_mult)


# ---------------------------------------------------------------------------
# P1 / P3 data: the buggy is Raiders only, the Patrol Jeep Coalition only
# ---------------------------------------------------------------------------

def test_buggy_is_raiders_only_and_the_patrol_jeep_coalition_only():
    assert not data.unit_available("coalition", "buggy")
    assert data.unit_available("raiders", "buggy")
    assert data.unit_available("coalition", "patrol_jeep")
    assert not data.unit_available("raiders", "patrol_jeep")
    cf = data.building_def("coalition", "vehicle_factory").produces
    rf = data.building_def("raiders", "vehicle_factory").produces
    assert "buggy" not in cf and "patrol_jeep" in cf
    assert "buggy" in rf and "patrol_jeep" not in rf
    assert "buggy" in data.LEGACY_UNIT_ROLES["coalition"]       # old saves stay renderable
    # the Raiders' Dune Buggy is unchanged
    rb = data.unit_def("raiders", "buggy")
    assert rb.name == "Dune Buggy" and rb.weapons == ("buggy_mg",) and rb.troop_capacity == 0
    assert rb.cost == 250 and rb.hp == round(180 * 0.85)     # 250 since section 130


def test_patrol_jeep_stats():
    d = data.unit_def("coalition", "patrol_jeep")
    assert d.name == "Patrol Jeep" and d.category == "vehicle" and d.armor == "light"
    assert d.cost == 350 and d.hp == 220 and d.speed == 112
    assert d.speed < data.unit_def("raiders", "buggy").speed
    assert d.speed < data.unit_def("coalition", "buggy").speed
    assert d.produced_at == ("vehicle_factory",) and d.prereqs == ()
    mg = data.WEAPONS[d.weapons[0]]
    assert mg.warhead == "mg" and mg.turret and mg.targets_ground
    assert d.troop_capacity == 2 and d.ground_transport and not d.can_transport
    assert not d.crushes and d.repairable and d.carryable
    assert d.med_vehicle is not None and d.med_vehicle.max_targets == 5
    assert d.med_vehicle.range == 3.0 and d.med_vehicle.medics == 2
    # the Atlas stays an air transport
    a = data.unit_def("coalition", "heavy_heli")
    assert a.can_transport and not a.ground_transport and a.troop_capacity == 10


def test_factory_locks_per_faction():
    w = arena("coalition")
    keep_alive(w)
    w.spawn_building(0, "main_building", 3, 3)
    w.spawn_building(0, "barracks", 3, 9)
    fac = w.spawn_building(0, "vehicle_factory", 7, 9)
    w.spawn_building(1, "main_building", 40, 3)
    w.spawn_building(1, "barracks", 40, 9)
    rfac = w.spawn_building(1, "vehicle_factory", 44, 9)
    w.update(SIM_DT)
    w.players[0].oil = w.players[1].oil = 5000
    assert w.can_produce(0, "buggy") == (False, "Not available to the Iron Coalition")
    assert not w.cmd_train(fac.id, "buggy")
    assert w.can_produce(1, "patrol_jeep") == (False, "Not available to the Rust Raiders")
    assert not w.cmd_train(rfac.id, "patrol_jeep")
    # the Patrol Jeep needs nothing beyond the factory, the Raiders keep their buggy
    assert w.can_produce(0, "patrol_jeep") == (True, "")
    assert w.can_produce(1, "buggy") == (True, "")
    assert w.cmd_train(fac.id, "patrol_jeep") and w.cmd_train(rfac.id, "buggy")
    evs = []
    assert run_until(w, lambda: len(of(evs, "unit_ready")) >= 2
                     or evs.extend(w.drain_events()), 30)
    ready = {(e["pid"], e["role"]) for e in of(evs, "unit_ready")}
    assert ready == {(0, "patrol_jeep"), (1, "buggy")}


# ---------------------------------------------------------------------------
# P2 start units per faction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("human", ["coalition", "raiders"])
def test_start_units_per_faction(human):
    assert data.start_units("coalition") == ("bulldozer", "patrol_jeep")
    assert data.start_units("raiders") == ("bulldozer", "buggy")
    w = World(3, "small", human_faction=human)
    for p in w.players:
        roles = sorted(u.role for u in w.units_of(p.id))
        assert roles == sorted(data.START_UNITS[p.faction])
        assert ("patrol_jeep" if p.faction == "coalition" else "buggy") in roles
        for u in w.units_of(p.id):
            assert w.ground_passable(*u.tile())


# ---------------------------------------------------------------------------
# P3 boarding, capacity, unloading
# ---------------------------------------------------------------------------

def test_infantry_right_click_boards_the_jeep_capacity_two():
    w = arena()
    keep_alive(w)
    j = w.spawn_unit(0, "patrol_jeep", T(20), T(20))
    men = [w.spawn_unit(0, r, T(26) + 6 * i, T(24))
           for i, r in enumerate(("soldier", "rocket_soldier", "engineer"))]
    ids = [m.id for m in men]
    assert w.smart_action(ids, j.x, j.y) == "pickup"
    w.drain_events()
    w.cmd_smart(ids, j.x, j.y)
    boarding = [m for m in men if m.order == "board"]
    assert len(boarding) == 2 and all(m.board_id == j.id for m in boarding)
    assert j.order == "pickup" and not j.moving
    assert run_until(w, lambda: len(j.passengers) == 2, 20)
    evs = w.drain_events()
    assert all(e.get("ground") and e.get("infantry") for e in of(evs, "pickup"))
    inside = [m for m in men if m.carried_by == j.id]
    assert len(inside) == 2
    for m in inside:
        assert w.get(m.id) is None and w.carrier_of(m.id) is j     # off the map
    # full: the third is refused
    third = next(m for m in men if m not in inside)
    assert w.cmd_board([third.id], j.id) == 0
    assert of(w.drain_events(), "cannot_move")[0]["reason"] == "No room on board"
    run(w, 0.5)
    assert j.order == "idle"
    st = w.ability_state(j.id)["passengers"]
    assert st["count"] == 2 and st["capacity"] == 2 and st["can_unload"]
    assert sorted(st["roles"]) == sorted(m.role for m in inside)
    assert j.status_text() == "Idle - 2/2 on board"


def test_jeep_right_click_on_own_infantry_loads_it_and_never_vehicles():
    w = arena()
    keep_alive(w)
    j = w.spawn_unit(0, "patrol_jeep", T(20), T(20))
    medic = w.spawn_unit(0, "medic", T(25), T(22))
    sniper = w.spawn_unit(0, "sniper", T(24), T(18))
    buggy = w.spawn_unit(0, "buggy", T(17), T(20))        # a legacy Coalition buggy
    assert w.smart_action([j.id], medic.x, medic.y) == "pickup"
    assert w.smart_action([j.id], buggy.x, buggy.y) == "move"
    assert not w.can_load(j, buggy) and w.cmd_load([j.id], [buggy.id]) == 0
    other = w.spawn_unit(0, "patrol_jeep", T(30), T(30))
    assert not w.can_load(j, other) and w.smart_action([buggy.id], j.x, j.y) == "move"
    w.cmd_smart([j.id], medic.x, medic.y)
    assert j.order == "pickup" and medic.order == "board"
    assert run_until(w, lambda: medic.carried_by == j.id, 15)
    assert w.cmd_load([j.id], [sniper.id]) == 1
    assert run_until(w, lambda: sniper.carried_by == j.id, 15)
    assert sorted(p.role for p in j.passengers) == ["medic", "sniper"]
    assert buggy.alive and w.get(buggy.id) is buggy


def test_passengers_ride_along_do_not_shoot_and_unload_around_the_jeep():
    w = arena()
    keep_alive(w)
    j = jeep_with(w, ["soldier", "rocket_soldier"])
    men = list(j.passengers)
    # with passengers a right-click on the ground is a plain move (no unload)
    assert w.smart_action([j.id], T(40), T(20)) == "move"
    w.cmd_smart([j.id], T(40), T(20))
    assert j.order == "move"
    enemy = w.spawn_unit(1, "soldier", T(32), T(24))
    enemy.weapons, enemy.cooldowns = [], []
    shooters = set()
    for _ in range(int(3 / SIM_DT)):
        w.update(SIM_DT)
        shooters |= {e.get("id") for e in of(w.drain_events(), "shot")}
    assert not shooters & {m.id for m in men}
    assert len(j.passengers) == 2
    assert all(math.hypot(m.x - j.x, m.y - j.y) < 1.0 for m in men)
    w.kill(enemy)
    run_until(w, lambda: j.order == "idle", 20)
    # UNLOAD: out around the jeep where it stands (the point is ignored)
    w.drain_events()
    w.cmd_unload([j.id], T(5), T(5))
    evs = w.drain_events()
    assert not j.passengers and j.alive
    u = of(evs, "unload")
    assert u and u[0]["count"] == 2 and u[0]["ground"] and not u[0].get("bailout")
    for m in men:
        assert w.get(m.id) is m and m.carried_by is None and m.order == "idle"
        assert math.hypot(m.x - j.x, m.y - j.y) < 2.5 * TILE
        assert w.ground_passable(*m.tile())
    # the UNLOAD-here helper: nothing on board -> nothing to do
    assert w.cmd_unload_here([j.id]) == 0


def test_moving_jeep_unloads_where_it_is_and_keeps_going():
    w = arena()
    keep_alive(w)
    j = jeep_with(w, ["soldier"])
    w.cmd_move([j.id], T(40), T(20))
    run(w, 1.0)
    assert j.moving
    assert w.cmd_unload_here([j.id]) == 1
    assert not j.passengers and j.order == "move"


def test_bail_out_when_the_jeep_is_destroyed():
    w = arena()
    keep_alive(w)
    j = jeep_with(w, ["soldier", "medic"])
    men = list(j.passengers)
    for m in men:
        m.hp = 40.0
    lost0 = w.players[0].stats["units_lost"]
    w.drain_events()
    w.damage(j, 99999, 1, None)
    evs = w.drain_events()
    assert not j.alive
    assert w.players[0].stats["units_lost"] == lost0 + 1        # only the jeep
    assert [e["id"] for e in of(evs, "destroyed")] == [j.id]
    bail = of(evs, "unload")
    assert len(bail) == 1 and bail[0]["bailout"] and bail[0]["count"] == 2
    for m in men:
        assert m.alive and w.get(m.id) is m and m.carried_by is None
        assert m.hp == pytest.approx(20.0)
        assert w.ground_passable(*m.tile())
        assert math.hypot(m.x - j.x, m.y - j.y) < 3 * TILE
    # they fight on
    run(w, 0.5)
    assert all(m.alive and m.order in ("idle", "heal") for m in men)


def test_bail_out_from_a_jeep_dying_in_fire_lands_on_free_walkable_tiles():
    w = arena()
    keep_alive(w)
    j = jeep_with(w, ["soldier", "soldier"])
    men = list(j.passengers)
    w.add_fire(1, j.x, j.y, data.BARREL_FIRE)
    w.update(SIM_DT)
    w.damage(j, 99999, 1, None)
    for m in men:
        assert m.alive and w.get(m.id) is m
        assert not w.is_burning(m.x, m.y)
        assert w.ground_passable(*m.tile())
    a, b = men
    assert math.hypot(a.x - b.x, a.y - b.y) > 4


def test_atlas_passengers_still_die_and_a_carried_jeep_takes_its_riders_along():
    w = arena()
    keep_alive(w)
    j = jeep_with(w, ["soldier"])
    rider = j.passengers[0]
    h = w.spawn_unit(0, "heavy_heli", T(20), T(26))
    h.heli_mode, h.bombs = "transport", 0
    w.lift(h, j)
    assert h.carried is j
    w.damage(h, 99999, 1, None)
    assert not h.alive and not j.alive and not rider.alive


def test_jeep_with_passengers_cannot_be_sold():
    w = arena()
    keep_alive(w)
    j = jeep_with(w, ["engineer"])
    assert w.can_sell_unit(j.id) == (False, "Unload the passengers first")
    assert w.ability_state(j.id)["sell"]["reason"] == "Unload the passengers first"
    assert w.cmd_sell_unit(j.id) == 0 and j.alive and len(j.passengers) == 1


def test_jeep_does_not_crush_infantry_and_is_repaired_by_engineers():
    w = arena()
    keep_alive(w)
    j = w.spawn_unit(0, "patrol_jeep", T(10), T(20), angle=0.0)
    foe = w.spawn_unit(1, "soldier", T(14), T(20))
    foe.weapons, foe.cooldowns = [], []
    j.weapons, j.cooldowns = [], []
    w.cmd_move([j.id], T(20), T(20))
    run(w, 4.0)
    assert foe.alive and not of(w.drain_events(), "crush")
    j.hp = 100
    eng = w.spawn_unit(0, "engineer", j.x + 20, j.y)
    w.cmd_smart([eng.id], j.x, j.y)
    assert eng.order == "field_repair"
    assert run_until(w, lambda: j.hp > 110, 10)


# ---------------------------------------------------------------------------
# P4 MedVehicle
# ---------------------------------------------------------------------------

def test_medvehicle_needs_exactly_two_medics_and_the_upgrade():
    w = arena()
    keep_alive(w)
    j = w.spawn_unit(0, "patrol_jeep", T(20), T(20))       # built BEFORE the research
    m1 = w.spawn_unit(0, "medic", T(24), T(22))
    m2 = w.spawn_unit(0, "medic", T(25), T(18))
    sol = w.spawn_unit(0, "soldier", T(26), T(20))
    w.board(j, m1)
    w.board(j, sol)
    w.complete_research(0, "medic_training")
    run(w, 0.2)
    st = w.med_vehicle_state(j.id)
    assert not st["active"] and not j.med_active and st["medics"] == 1
    assert st["reason"] == "MedVehicle: needs 2 medics on board (1/2)"
    assert j.display_name == "Patrol Jeep"
    # a second jeep: two medics, no upgrade for the Raiders-free test world yet
    w2 = arena()
    keep_alive(w2)
    j2 = jeep_with(w2, ["medic", "medic"])
    run(w2, 0.2)
    st2 = w2.ability_state(j2.id)["med_vehicle"]
    assert not st2["active"] and st2["medics"] == 2 and not st2["upgrade"]
    assert st2["reason"] == "MedVehicle: needs Advanced Medic Training"
    assert w2.unit_name(j2.id) == "Patrol Jeep"
    # the research completes: the jeep built before it becomes a MedVehicle at once
    w2.drain_events()
    w2.complete_research(0, "medic_training")
    w2.update(SIM_DT)
    assert j2.med_active and j2.display_name == "MedVehicle"
    assert w2.unit_name(j2.id) == "MedVehicle"
    ev = of(w2.drain_events(), "med_vehicle")
    assert ev and ev[-1]["active"] and ev[-1]["id"] == j2.id
    st2 = w2.med_vehicle_state(j2.id)
    assert st2["active"] and st2["reason"] == "" and st2["rate"] == pytest.approx(MEDIC_RATE)
    assert w2.med_vehicles(0) == [j2]
    # first world: swap the soldier for the second medic
    w.cmd_unload([j.id], 0, 0)
    w.board(j, m1)
    w.board(j, m2)
    run(w, 0.1)
    assert j.med_active


def test_medvehicle_heals_five_most_damaged_infantry_never_vehicles():
    w = arena()
    keep_alive(w)
    w.complete_research(0, "medic_training")
    j = jeep_with(w, ["medic", "medic"])
    j.weapons, j.cooldowns = [], []
    run(w, 0.1)
    assert j.med_active
    hurt = []
    for i in range(7):
        s = w.spawn_unit(0, "soldier", j.x - 40 + 13 * i, j.y + 30)
        s.hp = 10.0 + 5 * i
        hurt.append(s)
    far = w.spawn_unit(0, "soldier", j.x + 5 * TILE, j.y)
    far.hp = 5.0
    tank = w.spawn_unit(0, "aa_jeep", j.x - 30, j.y - 30)
    tank.hp = 50.0
    heli = w.spawn_unit(0, "light_heli", j.x, j.y - 20)
    heli.hp = 50.0
    foe = w.spawn_unit(1, "soldier", j.x + 30, j.y - 30)
    foe.weapons, foe.cooldowns = [], []
    foe.hp = 10.0
    j.hp = 100.0
    before = [s.hp for s in hurt]
    w.drain_events()
    j.med_t = 0.0                   # choose the patients on the next tick
    w.update(SIM_DT)
    w.update(SIM_DT)
    # the five most damaged, each at the trained medic rate
    healed = [s for s, b in zip(hurt, before) if s.hp > b]
    assert healed == hurt[:5]
    assert len(j.med_targets) == 5 and set(j.med_targets) == {s.id for s in hurt[:5]}
    for s, b in zip(hurt[:5], before):
        assert s.hp == pytest.approx(b + MEDIC_RATE * 2 * SIM_DT)
    assert far.hp == 5.0 and tank.hp == 50.0 and heli.hp == 50.0 and foe.hp == 10.0
    assert j.hp == 100.0
    assert w.med_heal_targets(0) == {s.id: j.id for s in hurt[:5]}
    evs = w.drain_events()
    pulse = of(evs, "med_heal")
    assert len(pulse) == 1 and pulse[0]["count"] == 5
    # it heals while moving and works its way through the others
    w.cmd_move([j.id], j.x + TILE, j.y)
    run(w, 3.0)
    assert all(s.hp > b for s, b in zip(hurt, before))
    assert len(of(w.drain_events(), "med_heal")) <= 4          # throttled
    assert j.status_text().startswith("MedVehicle")


def test_medics_inside_a_plain_jeep_do_not_heal():
    w = arena()
    keep_alive(w)
    w.complete_research(0, "medic_training")
    j = jeep_with(w, ["medic", "soldier"])
    s = w.spawn_unit(0, "soldier", j.x + 15, j.y + 15)
    s.hp = 20.0
    run(w, 2.0)
    assert not j.med_active and s.hp == 20.0


def test_medvehicle_reverts_when_a_medic_leaves_or_bails_out():
    w = arena()
    keep_alive(w)
    w.complete_research(0, "medic_training")
    j = jeep_with(w, ["medic", "medic"])
    run(w, 0.1)
    assert j.med_active
    w.drain_events()
    w.cmd_unload([j.id], j.x, j.y)
    w.update(SIM_DT)
    assert not j.med_active and j.display_name == "Patrol Jeep" and j.med_targets == []
    ev = of(w.drain_events(), "med_vehicle")
    assert ev and not ev[-1]["active"]
    # back in: active again; the jeep destroyed: the medics bail out and heal alone
    medics = [e for e in w.units_of(0) if e.role == "medic"]
    for m in medics:
        w.board(j, m)
    run(w, 0.1)
    assert j.med_active
    w.damage(j, 99999, 1, None)
    assert all(m.alive and w.get(m.id) is m for m in medics)


def test_save_load_round_trip_with_passengers_and_medvehicle():
    w = arena()
    keep_alive(w)
    w.complete_research(0, "medic_training")
    j = jeep_with(w, ["medic", "medic"])
    s = w.spawn_unit(0, "soldier", j.x + 20, j.y)
    s.hp = 20.0
    j2 = w.spawn_unit(0, "patrol_jeep", T(30), T(30))
    boarder = w.spawn_unit(0, "soldier", T(36), T(34))
    w.cmd_board([boarder.id], j2.id)
    run(w, 0.5)
    assert j.med_active and j2.order == "pickup"
    w2 = roundtrip(w)
    saveload.validate_world(w2)
    a = w2.get(j.id)
    assert a.med_active and [p.role for p in a.passengers] == ["medic", "medic"]
    assert all(p.carried_by == a.id for p in a.passengers)
    assert a.display_name == "MedVehicle" and w2.carrier_of(a.passengers[0].id) is a
    b = w2.get(j2.id)
    assert b.order == "pickup" and b.load_ids == [boarder.id]
    assert run_until(w2, lambda: len(b.passengers) == 1, 15)
    s2 = w2.get(s.id)
    s2.hp = hp0 = 20.0
    run(w2, 0.5)
    assert s2.hp > hp0
    # through the real save files too
    path = saveload.save_game(1, w2)
    w3, _ais, _meta = saveload.load_game(path)
    assert w3.get(j.id).med_active and len(w3.get(j2.id).passengers) == 1


def test_old_save_with_a_coalition_buggy_and_without_the_new_fields_loads():
    w = arena()
    keep_alive(w)
    buggy = w.spawn_unit(0, "buggy", T(20), T(20))
    jeep = w.spawn_unit(0, "patrol_jeep", T(24), T(20))
    foe = w.spawn_unit(1, "soldier", T(24), T(24))
    d = w.to_dict()
    for ed in d["entities"]:
        for k in ("med_active", "med_targets", "med_t", "med_pulse_t"):
            ed.pop(k, None)
    w2 = World.from_dict(json.loads(json.dumps(d)))
    saveload.validate_world(w2)
    b2 = w2.get(buggy.id)
    assert b2.role == "buggy" and b2.faction == "coalition" and b2.defn.name == "Scout Buggy"
    assert not w2.get(jeep.id).med_active
    # the legacy buggy still fights and moves
    assert run_until(w2, lambda: w2.get(foe.id) is None, 20)
    w2.cmd_move([b2.id], T(30), T(30))
    assert run_until(w2, lambda: math.hypot(b2.x - T(30), b2.y - T(30)) < TILE, 20)


# ---------------------------------------------------------------------------
# review fixes: deferred bail-out, upgrades of riders in a carried jeep,
# carrier_of for riders of a carried jeep
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("wid", ["heavy_bomb", "fire_barrel"])
def test_bailed_out_riders_are_not_hit_again_by_the_killing_blast(wid):
    from wasteland.entities import Projectile
    w = arena()
    j = jeep_with(w, ["soldier", "medic"])
    men = list(j.passengers)
    full = [m.hp for m in men]
    j.hp = 1
    wd = data.WEAPONS[wid]
    p = Projectile(j.x, j.y, 0.0, wd, 1, j, j.x, j.y, 0.0, wd.damage, None)
    w.projectile_impact(p, j)
    assert not j.alive
    for m, hp in zip(men, full):
        assert m.alive and m.hp == pytest.approx(hp * (1.0 - data.BAIL_OUT_HP_LOSS))
        assert not w.is_burning(m.x, m.y)          # not dropped into its fire
    run(w, 3.0)
    assert all(m.alive for m in men)


def test_riders_of_a_jeep_in_an_atlas_sling_keep_their_upgrades():
    w = arena()
    keep_alive(w)
    w.players[0].upgrades.append("medic_training")
    w._apply_all_upgrades()
    j = jeep_with(w, ["medic", "medic"])
    trained = j.passengers[0].upgrade_heal
    assert trained > 1.0
    a = w.spawn_unit(0, "heavy_heli", T(30), T(30))
    a.heli_mode = "transport"
    a.bombs = 0
    assert w.can_lift(a, j)
    w.lift(a, j)
    assert w.carrier_of(j.passengers[0].id) is j     # rider of a carried jeep
    w2 = roundtrip(w)
    A = w2.get(a.id)
    J = A.carried
    assert [p.upgrade_heal for p in J.passengers] == pytest.approx([trained] * 2)
    w2.set_down(A, w2.drop_spot(A.x, A.y, J))
    w2.unload_here(J)
    meds = [e for e in w2.entities.values() if e.role == "medic"]
    assert len(meds) == 2 and all(m.upgrade_heal == pytest.approx(trained) for m in meds)
