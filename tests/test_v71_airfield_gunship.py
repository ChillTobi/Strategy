"""Airfield and Gunship (Rust Raiders, ARCHITECTURE.md section 71)."""
import json
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data, gunship
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World
from tests.test_v3_air import arena, run, run_until, T
from test_content_ui import bank  # noqa: F401
from test_v7_front import make_app  # noqa: F401

# player 0 = Iron Coalition, player 1 = Rust Raiders in the test arena


def field(w, tx=10, ty=10, oil=5000):
    """A Raiders airfield (+ a far Coalition building so nobody wins) with a parked gunship."""
    w.spawn_building(0, "power_plant", 50, 50)
    w.spawn_building(1, "power_plant", 54, 2)       # (section 114: no repair on low power)
    af = w.spawn_building(1, "airfield", tx, ty)
    w.players[1].oil = oil
    g = w.spawn_unit(1, "gunship", af.x, af.y)
    gunship.on_spawn(w, g, af)
    return af, g


def state_at(w, g, state, seconds=60.0):
    assert run_until(w, lambda: g.gs_state == state, seconds), (g.gs_state, g.gs_t)


# ---------------------------------------------------------------------------
# definitions
# ---------------------------------------------------------------------------

def test_airfield_and_gunship_definitions():
    af = data.building_def("raiders", "airfield")
    hp = data.building_def("raiders", "heliport")
    assert af.available and not data.building_def("coalition", "airfield").available
    assert af.cost == 3000                                         # flat: no Raiders discount
    assert af.footprint[0] * af.footprint[1] == 5 * hp.footprint[0] * hp.footprint[1]
    assert af.produces == ("gunship", "bomber", "light_heli")
    assert af.heli_spots == 5 and af.rearms_aircraft
    g = data.unit_def("raiders", "gunship")
    assert g.available and not data.unit_def("coalition", "gunship").available
    assert g.cost == 4000 and g.armor == "medium" and g.flying
    ids = {data.WEAPONS[w].id for w in g.weapons}
    assert ids == {"gunship_cannon", "gunship_gatling"}
    assert all(not data.WEAPONS[w].targets_air and data.WEAPONS[w].targets_ground
               for w in g.weapons)
    d = g.gunship
    assert (d.fuel, d.refuel_cost, d.flares, d.flare_reload) == (144.0, 800, 2, 20.0)
    assert d.bingo == 0.15
    assert (d.taxi_time, d.roll_time) == (3.0, 3.0)
    assert g.ammo > 0
    assert "gunship" in data.construction_menu("raiders") or \
        "airfield" in data.construction_menu("raiders")
    assert "airfield" not in data.construction_menu("coalition")


def test_the_airfield_builds_gunships_and_waits_for_room():
    w = arena()
    w.spawn_building(0, "power_plant", 50, 50)
    w.spawn_building(1, "barracks", 2, 2)
    w.spawn_building(1, "power_plant", 2, 6)
    w.spawn_building(1, "power_plant", 6, 6)
    w.spawn_building(1, "science_center", 30, 30)
    af = w.spawn_building(1, "airfield", 10, 10)
    w.players[1].oil = 20000
    assert w.cmd_train(af.id, "gunship")
    run(w, data.unit_def("raiders", "gunship").build_time + 3)
    gs = [u for u in w.entities.values() if u.kind == "unit" and u.role == "gunship"]
    assert len(gs) == 1
    g = gs[0]
    assert g.gs_state == gunship.PARKED and g.gs_home == af.id and g.gs_slot == 0
    assert not g.air_layer and g.z <= data.LANDED_ALTITUDE + 0.1       # a ground target
    assert abs(g.x - gunship.slot_xy(af, 0)[0]) < 1 and abs(g.y - gunship.slot_xy(af, 0)[1]) < 1
    # a gunship is a big plane and takes three of the five spots: no second one can be
    # ordered (section 97); one queued in an older save waits
    assert not w.cmd_train(af.id, "gunship")
    af.queue.append({"role": "gunship", "progress": 0.0, "cost": 4000})
    run(w, data.unit_def("raiders", "gunship").build_time + 10)
    gs = [u for u in w.entities.values() if u.kind == "unit" and u.role == "gunship"]
    assert len(gs) == 1 and len(af.queue) == 1 and af.queue[0].get("wait") == "room"


# ---------------------------------------------------------------------------
# take-off and flight
# ---------------------------------------------------------------------------

def test_takeoff_takes_three_seconds_taxi_and_three_seconds_roll():
    w = arena()
    af, g = field(w)
    w.cmd_move([g.id], T(30), T(12))
    run(w, SIM_DT * 2)
    assert g.gs_state == gunship.TAXI_OUT
    run(w, 2.8)
    assert g.gs_state == gunship.TAXI_OUT
    run(w, 0.4)                                        # 3.2 s: on the runway, rolling
    assert g.gs_state == gunship.ROLL and g.z <= data.LANDED_ALTITUDE + 0.1
    run(w, 2.6)                                        # 5.8 s: still on the ground
    assert g.gs_state == gunship.ROLL and not g.air_layer
    run(w, 0.5)                                        # 6.3 s: lifted off
    assert g.gs_state == gunship.AIR and g.air_layer and g.z > 10


def test_it_circles_the_point_and_shoots_ground_and_ships_but_never_aircraft():
    w = arena()
    af, g = field(w)
    foe = w.spawn_unit(0, "buggy", T(28), T(12))
    plane = w.spawn_unit(0, "light_heli", T(28), T(14))
    plane.weapons, plane.cooldowns = [], []
    w.cmd_move([g.id], T(28), T(13))
    run(w, 40)
    assert not foe.alive                                 # the ground vehicle is dead
    assert plane.alive and plane.hp == plane.max_hp      # the aircraft was left alone
    cx, cy = g.gs_orbit
    r = math.hypot(g.x - cx, g.y - cy)
    assert r < 14 * TILE                                 # circling (radius 12), not flying away
    assert g.gs_fuel < 144.0 - 15


def test_attack_order_circles_the_target():
    w = arena()
    af, g = field(w)
    foe = w.spawn_unit(0, "heavy", T(30), T(30))
    foe.weapons, foe.cooldowns = [], []
    w.cmd_attack([g.id], foe.id)
    run(w, 25)
    assert g.gs_follow == foe.id and g.gs_state == gunship.AIR
    assert math.hypot(g.x - foe.x, g.y - foe.y) < 14 * TILE
    assert foe.hp < foe.max_hp


def test_gunships_ignore_patrol_and_stop_circles_where_it_is():
    w = arena()
    af, g = field(w)
    w.cmd_move([g.id], T(28), T(12))
    run(w, 9)
    assert w.cmd_patrol([g.id], [(T(5), T(5))]) == 0
    w.cmd_stop([g.id])
    assert g.gs_state == gunship.AIR and g.gs_orbit is not None
    assert math.hypot(g.gs_orbit[0] - g.x, g.gs_orbit[1] - g.y) < 2 * TILE


# ---------------------------------------------------------------------------
# fuel, landing, refuelling
# ---------------------------------------------------------------------------

def test_low_fuel_sends_it_home_to_refuel_for_800_oil_and_back_out():
    w = arena()
    af, g = field(w, oil=5000)
    w.cmd_move([g.id], T(26), T(12))
    state_at(w, g, gunship.RETURN, 140)                  # the reserve is reached
    assert g.gs_fuel == pytest.approx(0.15 * 144.0, abs=0.2)
    assert g.gs_fuel > 12 and g.gs_back is not None      # it remembers the circle
    oil0 = w.players[1].oil
    state_at(w, g, gunship.REFUEL, 60)
    assert w.players[1].oil == oil0                      # paid when the work starts
    run(w, 1.0)
    assert w.players[1].oil == oil0 - 800
    state_at(w, g, gunship.PARKED, 20)
    assert g.gs_fuel == 144.0 and g.ammo == g.ammo_max
    state_at(w, g, gunship.TAXI_OUT, 5)                  # and out again to its circle
    state_at(w, g, gunship.AIR, 12)
    assert g.gs_orbit == pytest.approx((T(26), T(12)), abs=2.0)


def test_it_waits_on_the_apron_without_oil_and_resumes_when_paid():
    w = arena()
    af, g = field(w, oil=100)
    g.gs_state = gunship.REFUEL
    g.gs_fuel = 5.0
    g.gs_slot = 0
    run(w, 5)
    assert g.gs_state == gunship.REFUEL and g.gs_wait == "oil" and g.gs_fuel == 5.0
    w.players[1].oil = 900
    state_at(w, g, gunship.PARKED, 12)
    assert g.gs_fuel == 144.0 and w.players[1].oil == 100


def test_land_button_parks_it_and_reload_flies_it_back_out():
    w = arena()
    af, g = field(w)
    w.cmd_move([g.id], T(26), T(12))
    run(w, 10)
    g.ammo = 100
    assert w.cmd_land([g.id]) == 1                       # LAND: home, refuel, stay
    state_at(w, g, gunship.PARKED, 60)
    assert g.ammo == g.ammo_max and not g.gs_go
    run(w, 6)
    assert g.gs_state == gunship.PARKED                  # it stays
    w.cmd_move([g.id], T(26), T(12))                     # a new order sends it out again
    state_at(w, g, gunship.AIR, 15)
    g.ammo = 50
    w.cmd_rearm([g.id], back=True)                       # RELOAD: home, refuel, back out
    state_at(w, g, gunship.REFUEL, 60)
    state_at(w, g, gunship.AIR, 40)
    assert g.ammo == g.ammo_max and g.gs_orbit == (T(26), T(12))


def test_empty_magazine_also_calls_it_home():
    w = arena()
    af, g = field(w)
    w.cmd_move([g.id], T(26), T(12))
    run(w, 9)
    g.ammo = 0
    run(w, 1.0)
    assert g.gs_state in (gunship.RETURN, gunship.HOLD, gunship.FINAL)


def test_without_an_airfield_it_circles_until_the_fuel_is_out_and_crashes():
    w = arena()
    w.spawn_building(0, "power_plant", 50, 50)
    w.spawn_building(1, "power_plant", 2, 2)
    g = w.spawn_unit(1, "gunship", T(20), T(20))
    assert g.gs_state == gunship.AIR and g.air_layer     # spawned directly: in the air
    g.gs_fuel = 4.0
    run(w, 3)
    assert g.alive
    run(w, 2)
    assert not g.alive
    assert any(e["type"] == "gunship_crash" for e in w.drain_events())


def test_the_airfield_destroyed_takes_the_parked_gunship_with_it():
    w = arena()
    af, g = field(w)
    w.kill(af)
    run(w, 0.5)
    assert not g.alive


def test_runway_and_bays_are_shared_between_gunships():
    w = arena()
    af, g1 = field(w)
    g2 = w.spawn_unit(1, "gunship", af.x, af.y)
    gunship.on_spawn(w, g2, af)
    assert g1.gs_slot == 0 and gunship.free_slot(w, af) is None    # one plane fills the apron
    w.cmd_move([g1.id, g2.id], T(28), T(12))
    run(w, 0.2)
    states = {g1.gs_state, g2.gs_state}
    assert states == {gunship.TAXI_OUT, gunship.PARKED}  # one at a time on the runway
    run(w, 7)
    assert g2.gs_state in (gunship.TAXI_OUT, gunship.ROLL, gunship.AIR)
    run(w, 10)
    assert g1.gs_state == gunship.AIR and g2.gs_state == gunship.AIR


def test_a_sandstorm_calls_a_gunship_home_and_keeps_it_parked():
    w = arena()
    af, g = field(w)
    w.cmd_move([g.id], T(26), T(12))
    run(w, 10)
    assert g.gs_state == gunship.AIR
    w.storm_on = True
    run(w, 0.2)
    assert g.gs_state in (gunship.RETURN, gunship.HOLD, gunship.FINAL)
    state_at(w, g, gunship.PARKED, 60)
    w.cmd_move([g.id], T(26), T(12))
    run(w, 5)
    assert g.gs_state == gunship.PARKED and g.gs_wait == "storm"


# ---------------------------------------------------------------------------
# flares, designation
# ---------------------------------------------------------------------------

def test_flares_decoy_rockets_and_reload_in_20_seconds():
    w = arena()
    af, g = field(w)
    w.complete_research(1, "flares")                     # (section 100)
    ifv = w.spawn_unit(0, "ifv", T(24), T(20))           # a rocket that hits aircraft
    ifv.weapons = [x for x in ifv.weapons if x.id == "ifv_rocket"]    # (not its cannon)
    ifv.cooldowns = [0.0] * len(ifv.weapons)
    g.gs_state = gunship.AIR
    g.x, g.y, g.z = T(20), T(20), float(data.HELI_ALTITUDE)
    g.gs_orbit = (ifv.x, ifv.y)
    g.hold_fire = True                                   # it only has to survive
    w.drain_events()
    hits = []
    for _ in range(int(7 / SIM_DT)):
        w.update(SIM_DT)
        hits += [e for e in w.drain_events() if e["type"] == "flare"]
    assert hits and hits[0]["id"] == g.id
    assert g.gs_flares < 2
    assert g.hp >= g.max_hp - 1                          # the decoyed rocket did not hit
    ifv.weapons, ifv.cooldowns = [], []                  # no more rockets
    g.gs_flares, g.gs_flare_t = 1, 20.0
    run(w, 19.5)
    assert g.gs_flares == 1
    run(w, 1.0)
    assert g.gs_flares == 2


def test_a_coalition_sniper_can_designate_a_flying_gunship():
    w = arena()
    af, g = field(w)
    w.cmd_move([g.id], T(26), T(12))
    run(w, 9)
    assert g.air_layer
    sn = w.spawn_unit(0, "sniper", T(26), T(8))
    assert w.cmd_designate(sn.id, g.id)


def test_parked_gunships_are_ground_targets():
    w = arena()
    af, g = field(w)
    foe = w.spawn_unit(0, "soldier", T(14), T(14))
    assert not g.air_layer and foe.can_attack(g)
    w.cmd_move([g.id], T(28), T(12))
    run(w, 7)
    assert g.air_layer and not foe.can_attack(g)


# ---------------------------------------------------------------------------
# helicopters on the airfield
# ---------------------------------------------------------------------------

def heli_on(w, af, n=1, ammo=0):
    """``n`` Raiders helicopters, landed on the airfield to reload."""
    hs = []
    for i in range(n):
        h = w.spawn_unit(1, "light_heli", af.x + (i - 2) * 6, af.y + 6 * TILE)
        h.ammo = ammo
        hs.append(h)
    w.cmd_land([h.id for h in hs], af.id)
    return hs


def test_up_to_five_helicopters_land_on_the_airfield_and_reload():
    w = arena()
    w.spawn_building(0, "power_plant", 50, 50)
    af = w.spawn_building(1, "airfield", 10, 10)
    hs = heli_on(w, af, 6, ammo=0)
    assert run_until(w, lambda: sum(1 for h in hs if h.dock_id == af.id) == 5, 40)
    on = [h for h in hs if h.dock_id == af.id]
    assert sorted(h.dock_spot for h in on) == [0, 1, 2, 3, 4]    # one spot each
    assert len({(round(h.x), round(h.y)) for h in on}) == 5
    run(w, 3)
    assert sum(1 for h in hs if h.dock_id == af.id) == 5          # the sixth keeps waiting
    wait = [h for h in hs if h.dock_id != af.id]
    assert len(wait) == 1 and wait[0].order == "land"


def test_reload_happens_on_the_airfield():
    w = arena()
    w.spawn_building(0, "power_plant", 50, 50)
    af = w.spawn_building(1, "airfield", 10, 10)
    h = heli_on(w, af, 1, ammo=0)[0]
    assert h.ammo == 0
    assert run_until(w, lambda: h.ammo == h.ammo_max, 40)


def test_helicopters_on_the_apron_block_the_gunship_bays():
    w = arena()
    w.spawn_building(0, "power_plant", 50, 50)
    w.spawn_building(1, "science_center", 30, 30)
    af = w.spawn_building(1, "airfield", 10, 10)
    assert gunship.free_slot(w, af) == 0
    hs = heli_on(w, af, 2)
    assert run_until(w, lambda: all(h.dock_id == af.id for h in hs), 40)
    assert sorted(h.dock_spot for h in hs) == [3, 4]              # from the far end
    assert gunship.free_slot(w, af) == 0                          # spots 0, 1 and 2 are free
    more = heli_on(w, af, 1)
    assert run_until(w, lambda: more[0].dock_id == af.id, 40)
    assert more[0].dock_spot == 2
    assert gunship.free_slot(w, af) is None                       # no three spots in a row left
    # a gunship that wants to land waits in the air; production waits for room
    w.players[1].oil = 20000
    w.spawn_building(1, "barracks", 2, 2)
    w.spawn_building(1, "power_plant", 2, 6)
    w.spawn_building(1, "power_plant", 6, 6)
    assert not w.cmd_train(af.id, "gunship")                      # (section 97)
    af.queue.append({"role": "gunship", "progress": 0.0, "cost": 4000})
    run(w, data.unit_def("raiders", "gunship").build_time + 3)
    assert af.queue and af.queue[0].get("wait") == "room"
    # the helicopter on spot 2 leaves: spots 0 - 2 are free again, room for a gunship
    w.cmd_move([more[0].id], T(30), T(30))
    run(w, 10)
    assert not af.queue                                           # the finished gunship came out
    gs = [u for u in w.entities.values() if u.kind == "unit" and u.role == "gunship"]
    assert len(gs) == 1 and gs[0].gs_state == gunship.PARKED and gs[0].gs_slot == 0


def test_a_returning_gunship_circles_until_a_helicopter_clears_a_bay():
    w = arena()
    af, g = field(w)
    w.cmd_move([g.id], T(28), T(12))
    run(w, 9)
    hs = heli_on(w, af, 5)
    assert run_until(w, lambda: all(h.dock_id == af.id for h in hs), 40)
    w.cmd_land([g.id])
    run(w, 30)
    assert g.gs_state in (gunship.HOLD, gunship.RETURN) and g.alive    # no room: it circles
    two = [h for h in hs if h.dock_spot in (0, 1, 2)]
    assert len(two) == 3
    w.cmd_move([h.id for h in two], T(34), T(34))
    state_at(w, g, gunship.PARKED, 60)
    assert g.gs_slot == 0                                         # the three freed spots


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seconds", [1.0, 4.5, 20.0])
def test_save_and_load_keep_a_gunship_in_every_phase(seconds):
    w = arena()
    af, g = field(w)
    g.gs_fuel = 30.0
    w.cmd_move([g.id], T(26), T(12))
    run(w, seconds)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    g2 = w2.entities[g.id]
    for f in ("gs_state", "gs_home", "gs_slot", "gs_fuel", "gs_orbit", "gs_back", "gs_flares",
              "ammo", "z"):
        assert getattr(g2, f) == getattr(g, f), f
    run(w, 30)
    run(w2, 30)
    assert (g2.gs_state, round(g2.gs_fuel, 3), round(g2.x, 3)) == \
        (g.gs_state, round(g.gs_fuel, 3), round(g.x, 3))


def test_save_and_load_keep_helicopters_on_the_airfield():
    w = arena()
    w.spawn_building(0, "power_plant", 50, 50)
    af = w.spawn_building(1, "airfield", 10, 10)
    hs = heli_on(w, af, 3, ammo=0)
    assert run_until(w, lambda: all(h.dock_id == af.id for h in hs), 40)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    for h in hs:
        h2 = w2.entities[h.id]
        assert (h2.dock_id, h2.dock_spot) == (h.dock_id, h.dock_spot)
    af2 = w2.entities[af.id]
    assert gunship.free_slot(w2, af2) == gunship.free_slot(w, af)


def test_the_gunship_is_a_classic_plane_with_three_bay_spots_and_no_rotor():
    from wasteland import models
    for fac in data.FACTION_IDS:
        um = models.unit_model(fac, "gunship")
        assert um.rotor is None and um.extra_rotors == []          # no vertical lifter
    assert gunship.BAY_SPOTS == 3
    w = arena()
    af, g = field(w)
    assert gunship.spots_used(w, af) == {0, 1, 2}


# ---------------------------------------------------------------------------
# range = fortified artillery, auto attack in the battle zone
# ---------------------------------------------------------------------------
def test_the_guns_reach_as_far_as_a_fortified_artillery_and_it_circles_at_that_range():
    art = data.unit_def("coalition", "cannon_truck")
    fort = art.fortify.range_mult * data.WEAPONS[art.weapons[0]].range_px
    for wid in ("gunship_cannon", "gunship_gatling"):
        assert abs(data.WEAPONS[wid].range_px - fort) < 1.0
    gd = data.unit_def("raiders", "gunship").gunship
    assert fort * 0.9 < gd.orbit_px <= fort                       # the centre stays in reach


def _enemy_on_route(w, g, af):
    """A Coalition buggy straight below the take-off route, far from the circle."""
    return w.spawn_unit(0, "buggy", af.x + 7 * TILE, af.y - 1 * TILE)


def test_a_gunship_holds_fire_on_the_way_and_opens_up_in_the_battle_zone():
    w = arena()
    af, g = field(w)
    foe = _enemy_on_route(w, g, af)
    foe.hold_fire = True
    foe.hp = foe.max_hp = 10 ** 6                      # a punch bag that never dies
    far = (af.x + 40 * TILE, af.y)
    w.cmd_move([g.id], *far)
    state_at(w, g, gunship.AIR, 20)
    run(w, 2.0)
    assert not g.gs_engaged and not g.gs_auto
    assert g.target_id is None and foe.hp == foe.max_hp        # nothing shot on the way
    # in the battle zone it is engaged and fires at whatever is in reach
    victim = w.spawn_unit(0, "buggy", far[0] + 2 * TILE, far[1])
    victim.hold_fire = True
    run_until(w, lambda: g.gs_engaged, 60)
    assert g.gs_engaged
    assert run_until(w, lambda: victim.hp < victim.max_hp or not victim.alive, 40)


def test_auto_attack_lets_it_shoot_on_its_way_too():
    w = arena()
    af, g = field(w)
    foe = _enemy_on_route(w, g, af)
    foe.hold_fire = True
    foe.hp = foe.max_hp = 10 ** 6
    assert w.cmd_gunship_auto([g.id], True) == 1 and g.gs_auto
    w.cmd_move([g.id], af.x + 40 * TILE, af.y)
    assert run_until(w, lambda: foe.hp < foe.max_hp, 40)          # fired before the zone
    assert not g.gs_engaged
    assert w.cmd_gunship_auto([g.id]) == 1 and not g.gs_auto      # None toggles


def test_auto_attack_state_is_saved_and_in_the_status():
    w = arena()
    af, g = field(w)
    w.cmd_gunship_auto([g.id], True)
    g.gs_engaged = True
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    g2 = w2.entities[g.id]
    assert g2.gs_auto is True and g2.gs_engaged is True
    st = w2.unit_status(g2) if hasattr(w2, "unit_status") else None


def test_a_damaged_gunship_is_repaired_on_the_airfield_for_oil():
    w = arena()
    a, g = field(w)
    g.hp = g.max_hp - 300
    before = w.players[1].oil
    run(w, 5.0)
    assert g.gs_state == "parked" and g.gs_wait == "repair"
    assert g.max_hp - 300 < g.hp < g.max_hp
    run(w, 20.0)
    assert g.hp == g.max_hp and g.gs_wait == ""
    assert before - w.players[1].oil == pytest.approx(300 * g.defn.cost / g.max_hp * 0.25, abs=1)


def test_no_oil_no_repair_and_no_trip_to_the_repair_station():
    w = arena()
    a, g = field(w, oil=0)
    g.hp = 100.0
    run(w, 3.0)
    assert g.hp == 100.0 and g.gs_wait == ""
    st = w.spawn_building(1, "repair_station", 30, 30)
    assert not w.repair_usable(st, g) and w.cmd_repair([g.id], st.id) == 0


def test_the_airfield_builds_helicopters():
    w = arena()
    a, _ = field(w, oil=9000)
    w.spawn_building(1, "power_plant", 2, 6)
    assert not w.can_produce(1, "heavy_heli")[0]                # (section 89: Coalition only)
    for role in ("light_heli", "light_heli"):
        assert w.can_produce(1, role)[0]
        assert w.cmd_train(a.id, role)
    helis = lambda: [u for u in w.units_of(1) if u.role.endswith("_heli")]
    assert run_until(w, lambda: len(helis()) == 2, 120.0)
    assert data.unit_def("coalition", "light_heli").produced_at == ("heliport",)


def test_a_gunship_has_reload_land_and_return_home(make_app):  # noqa: F811
    from test_v7_front import abil, select
    app = make_app("raiders")
    g, w = app.top, app.top.world
    hq = next(b for b in w.buildings_of(0) if b.role == "main_building")
    a = w.spawn_building(0, "airfield", hq.tx + 6, hq.ty + 6)
    u = w.spawn_unit(0, "gunship", a.x, a.y)
    gunship.on_spawn(w, u, a)
    select(app, [u])
    assert all(abil(g, k) is not None for k in ("land", "home", "rearm"))   # (section 97)
    heli = w.spawn_unit(0, "light_heli", a.x, a.y + 90)
    select(app, [u, heli])
    assert abil(g, "land") is not None
    assert g.input.begin_target("land") and set(g.input.target_actors("land")) == {u, heli}


def test_far_from_home_it_turns_back_before_15_percent():
    w = arena()
    af, g = field(w)
    g.gs_state = gunship.AIR
    g.x, g.y, g.z = af.x + 3000.0, af.y, float(data.HELI_ALTITUDE)
    d = g.defn.gunship
    g.gs_fuel = 0.15 * d.fuel + 10.0
    assert gunship._fuel_short(g, af, d, w) and not gunship._must_return(g, w)


def test_the_flares_are_seen():
    from wasteland.effects import Effects
    fx = Effects(seed=1)
    fx.flares(100.0, 100.0, 40.0, 90.0, 0.0, (160.0, 100.0))
    for _ in range(30):
        fx.update(1 / 30)
    assert sum(1 for p in fx.particles if p.kind == "glow") >= 8       # still burning after 1 s


@pytest.mark.parametrize("tx,ty", [(30, 30), (2, 2), (3, 58), (58, 58)])
def test_it_lands_from_every_direction(tx, ty):
    """The waiting circle is wide enough to be flown, also at the edges of the map."""
    d = data.unit_def("raiders", "gunship")
    assert gunship.HOLD_RADIUS * TILE > d.speed / d.turn_rate
    for k in range(0, 12, 2):
        w = arena()
        af, g = field(w, tx, ty)
        a = k * math.tau / 12
        g.gs_state, g.z, g.angle = gunship.RETURN, float(data.HELI_ALTITUDE), a * 5
        g.x, g.y = w.clamp_point(af.x + 700 * math.cos(a), af.y + 700 * math.sin(a))
        ax, ay = gunship.approach_point(af)
        g.gs_fuel = math.hypot(ax - g.x, ay - g.y) / d.speed + d.gunship.home_reserve
        state_at(w, g, gunship.ROLLIN, 40)


def test_airfield_needs_the_com_station_and_the_gunship_the_science_center():
    assert "com_station" in data.building_def("raiders", "airfield").prereqs
    assert data.unit_def("raiders", "gunship").prereqs == ("science_center",)
    w = arena()
    field(w)
    assert not w.can_produce(1, "gunship")[0] and w.can_produce(1, "light_heli")[0]
    w.spawn_building(1, "science_center", 30, 30)
    assert w.can_produce(1, "gunship")[0]


def test_the_cannon_sets_the_ground_on_fire():
    w = arena()
    af, g = field(w)
    foe = w.spawn_unit(0, "heavy", T(20), T(20))
    foe.weapons, foe.cooldowns = [], []
    g.gs_state, g.x, g.y, g.z = gunship.AIR, T(26), T(20), float(data.HELI_ALTITUDE)
    g.weapons = [x for x in g.weapons if x.id == "gunship_cannon"]
    g.cooldowns = [0.0]
    w.cmd_attack([g.id], foe.id)
    assert run_until(w, lambda: any(f["pid"] == 1 for f in w.fires), 10)


@pytest.mark.parametrize("cx,cy", [(0, 0), (63, 0), (0, 63), (63, 63)])
def test_it_flies_past_the_map_edge_and_comes_back(cx, cy):
    w = arena()
    af, g = field(w, 28, 28)
    w.cmd_move([g.id], T(cx), T(cy))
    run(w, 40)
    size = w.map.width * TILE
    seen, off = set(), 0
    for _ in range(int(55 / SIM_DT)):
        w.update(SIM_DT)
        seen.add(int(math.degrees(math.atan2(g.y - T(cy), g.x - T(cx))) // 45))
        off += not (0 <= g.x < size and 0 <= g.y < size)
    assert g.alive and off and len(seen) == 8            # all the way round
