"""Balance tweaks (ARCHITECTURE.md section 14) - simulation side.

R1 fortified artillery range 2.1x; R2 shells into a mark 25 % more precise
from up to 4.5x the range; R3 STOP FIRING (hold fire); R4 heavy tank /
rocket truck / Hawk reactions to nearby enemies; R5 / R11 harvesters scoop
shallow oil fields directly (slow, only the surface 30 %); R7 / R8 the
Raiders have no artillery and no Trophy System; R9 bulldozers build main
buildings; R10 the refinery costs 2000; R12 sniper target designation for
the homing cruise missile.  Save games and old saves.
"""
import json
import math

import pytest

from wasteland import data
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import (DEEP_FIELD_NOTE, DESIGNATE_RANGE_REASON, SHALLOW_FIELD_NOTE,
                             SURFACE_DEPLETED_NOTE, World)

from test_v7_artillery import T, arena, disarm, fortified, keep_alive, run, run_until


def farena(faction):
    """``arena`` with the human player on ``faction``."""
    w = World(11, "small", human_faction=faction, fog_of_war=False, _empty=True)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def reload(w):
    return World.from_dict(json.loads(json.dumps(w.to_dict())))


def shots_by(w, uid, seconds):
    n = 0
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        n += sum(1 for e in w.drain_events() if e["type"] == "shot" and e.get("id") == uid)
    return n


# ---------------------------------------------------------------------------
# R1 / R2: artillery range and precision
# ---------------------------------------------------------------------------

def test_fortified_artillery_reaches_2_1x_and_the_heavy_tank_stays_at_1_5x():
    w = arena()
    keep_alive(w)
    art = fortified(w, "cannon_truck", T(10), T(10))
    hv = fortified(w, "heavy", T(10), T(30))
    rng = data.WEAPONS["truck_cannon"].range_px
    assert art.ground_range() == pytest.approx(rng * 2.1)
    assert art.ground_min_range() == pytest.approx(4 * TILE)      # dead zone unchanged
    hw = data.WEAPONS[data.unit_def("coalition", "heavy").weapons[0]]
    assert hv.ground_range() == pytest.approx(hw.range_px * 1.5)


def test_mark_shells_scatter_25_percent_less_and_reach_4_5x():
    w = arena()
    keep_alive(w)
    sn = w.spawn_unit(0, "sniper", T(48), T(30))
    rng = data.WEAPONS["truck_cannon"].range_px
    # 4 x the normal range: beyond the old 3x reach, inside the new 4.5x
    art = fortified(w, "cannon_truck", T(48) - 4 * rng, T(30))
    assert w.cmd_mark(sn.id, T(48), T(30))
    m = w.mark_of(sn.id)
    assert w.artillery_can_fire_at_mark(art.id, m["id"]) == (True, "")
    f = art.defn.fortify
    reach = art.mark_range(art.weapons[0])
    d = math.hypot(m["x"] - art.x, m["y"] - art.y)
    limit = m["radius"] * (1 + f.mark_scatter * d / reach) * 0.75
    w.projectiles.clear()
    far = 0.0
    for _ in range(300):
        w.fire_at_point(art, art.weapons[0], m["x"], m["y"], m)
    for p in w.projectiles:
        far = max(far, math.hypot(p.tx - m["x"], p.ty - m["y"]))
    assert far <= limit + 1e-6
    assert far > 0.85 * limit           # and it still scatters over that circle


# ---------------------------------------------------------------------------
# R3: STOP FIRING
# ---------------------------------------------------------------------------

def test_hold_fire_stops_all_fire_and_resumes_when_switched_off():
    w = arena()
    keep_alive(w)
    art = w.spawn_unit(0, "cannon_truck", T(10), T(10))
    buggy = w.spawn_unit(0, "buggy", T(10), T(40))
    assert w.cmd_hold_fire([art.id, buggy.id], True) == 1      # artillery / heavy only
    assert art.hold_fire and w.ability_state(art.id)["hold_fire"]["on"]
    assert "hold_fire" not in w.ability_state(buggy.id)
    assert art.status_text() == "Holding fire"
    enemy = w.spawn_unit(1, "buggy", T(14), T(10))
    disarm(enemy)
    w.drain_events()
    assert shots_by(w, art.id, 4.0) == 0 and art.target_id is None
    # toggled off: it fires again on its own
    assert w.cmd_hold_fire([art.id], None) == 1 and not art.hold_fire
    assert shots_by(w, art.id, 4.0) > 0


def test_an_attack_order_ends_hold_fire_and_a_paused_barrage_continues():
    w = arena()
    keep_alive(w)
    enemy = w.spawn_unit(1, "buggy", T(14), T(10))
    disarm(enemy)
    art = w.spawn_unit(0, "cannon_truck", T(10), T(10))
    w.cmd_hold_fire([art.id], True)
    assert w.cmd_attack([art.id], enemy.id) == 1
    assert not art.hold_fire and art.order == "attack"
    # a barrage is paused by STOP FIRING and goes on afterwards
    sn = w.spawn_unit(0, "sniper", T(40), T(30))
    rng = data.WEAPONS["truck_cannon"].range_px
    truck = fortified(w, "cannon_truck", T(40) - 2.5 * rng, T(30))
    assert w.cmd_mark(sn.id, T(40), T(30))
    assert w.cmd_fire_at_mark([truck.id]) == 1
    assert w.cmd_hold_fire([truck.id], True) == 1
    assert truck.order == "bombard"
    assert w.ability_state(truck.id)["hold_fire"]["paused"] == "bombard"
    assert truck.status_text() == "Fortified - holding fire"
    w.drain_events()
    assert shots_by(w, truck.id, 5.0) == 0
    # saved and loaded (old saves: off)
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    assert w2.get(truck.id).hold_fire
    for ed in d["entities"]:
        ed.pop("hold_fire", None)
    assert not World.from_dict(d).get(truck.id).hold_fire
    w.cmd_hold_fire([truck.id], False)
    assert shots_by(w, truck.id, 5.0) > 0 and truck.order == "bombard"


# ---------------------------------------------------------------------------
# R4: reactions of the heavy tank, the rocket truck and the Hawk
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("faction", ["coalition", "raiders"])
@pytest.mark.parametrize("role", ["heavy", "rocket_truck"])
def test_an_armoured_threat_is_engaged_before_harmless_infantry(faction, role):
    w = farena(faction)
    keep_alive(w)
    u = w.spawn_unit(0, role, T(30), T(30))
    soldiers = [w.spawn_unit(1, "soldier", T(33), T(29 + k)) for k in range(3)]
    disarm(*soldiers)
    threat = w.spawn_unit(1, role, T(30), T(30) + 5.5 * TILE)
    assert w.target_score(u, threat) < min(w.target_score(u, s) for s in soldiers)
    assert run_until(w, lambda: u.target_id == threat.id, 1.5)
    run(w, 3.0)
    assert u.target_id == threat.id         # no flip-flopping back to the soldiers


def test_an_auto_target_gives_way_to_an_attacker_in_range():
    w = arena()
    keep_alive(w)
    u = w.spawn_unit(0, "rocket_truck", T(30), T(30))
    s = w.spawn_unit(1, "soldier", T(33), T(30))
    disarm(s)
    run(w, 1.0)
    assert u.target_id == s.id and u.auto_target
    att = w.spawn_unit(1, "buggy", T(30), T(36))
    w.damage(u, 1.0, 1, att.id)
    assert u.target_id == att.id


def test_the_hawk_does_not_empty_its_magazine_into_armour_or_buildings():
    w = arena()
    keep_alive(w)
    # the Vulture Copter (Raiders) against the Coalition's heavy tank (heavy armour)
    hawk = w.spawn_unit(1, "light_heli", T(30), T(30))
    tank = w.spawn_unit(0, "heavy", T(33), T(30))
    disarm(tank)
    ref = w.spawn_building(0, "refinery", 26, 33)
    w.drain_events()
    assert shots_by(w, hawk.id, 5.0) == 0
    assert hawk.ammo == hawk.ammo_max and hawk.order == "idle"
    # an explicit order still does
    assert w.cmd_attack([hawk.id], tank.id) == 1
    assert shots_by(w, hawk.id, 3.0) > 0
    assert ref.alive


def test_a_flying_hawk_fires_at_targets_ahead_on_a_move_order():
    w = arena()
    keep_alive(w)
    hawk = w.spawn_unit(0, "light_heli", T(10), T(30))
    for k in range(3):
        b = w.spawn_unit(1, "buggy", T(18 + 4 * k), T(31))
        disarm(b)
    w.cmd_move([hawk.id], T(40), T(30))
    w.drain_events()
    assert shots_by(w, hawk.id, 6.0) > 0
    assert hawk.order in ("move", "idle")


@pytest.mark.parametrize("role", ["heavy", "rocket_truck"])
def test_a_unit_returns_to_its_post_after_the_target_is_gone(role):
    w = arena()
    keep_alive(w)
    u = w.spawn_unit(0, role, T(30), T(30))
    post = (u.x, u.y)
    e = w.spawn_unit(1, "soldier", T(30) + 4 * TILE, T(30))
    disarm(e)
    e.hp = e.max_hp = 1e5                    # (the Bastion's machine gun would kill it at once)
    run(w, 0.8)
    assert u.target_id == e.id
    w.cmd_move([e.id], T(58), T(30))         # it flees out of sight
    run(w, 25.0)
    assert u.order == "idle"
    assert math.hypot(u.x - post[0], u.y - post[1]) < 1.5 * TILE


# ---------------------------------------------------------------------------
# R5 / R11: harvesting shallow fields directly
# ---------------------------------------------------------------------------

def _fields(w):
    deep = next(f for f in w.map.oil_fields if f.deep)
    shallow = min((f for f in w.map.oil_fields if not f.deep),
                  key=lambda f: math.hypot(f.cx - deep.cx, f.cy - deep.cy))
    return shallow, deep


def _refinery_near(w, f):
    for dy in range(-12, 13):
        for dx in range(-12, 13):
            tx, ty = f.cx + dx, f.cy + dy
            if w.can_place(0, "refinery", tx, ty):
                ref = w.spawn_building(0, "refinery", tx, ty, complete=False)
                w.complete_building(ref)
                return ref
    raise AssertionError("no room for a refinery")


def test_harvesters_scoop_shallow_fields_at_half_the_rig_rate():
    w = arena()
    keep_alive(w)
    w.spawn_building(0, "main_building", 2, 2)
    shallow, deep = _fields(w)
    assert w.oil_field_note(shallow.id) == SHALLOW_FIELD_NOTE
    assert w.oil_field_note(deep.id) == DEEP_FIELD_NOTE
    ref = _refinery_near(w, shallow)
    hv = w.get(ref.free_unit_id)
    # right-click on the shallow field
    tx, ty = shallow.tiles[0]
    x, y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
    assert w.smart_action([hv.id], x, y) == "harvest"
    w.cmd_smart([hv.id], x, y)
    assert hv.order == "harvest" and hv.field_id == shallow.id
    assert run_until(w, lambda: hv.harvest_state == "scooping", 40)
    r0, c0 = shallow.reserve, hv.cargo
    run(w, 2.0)
    loaded = hv.cargo - c0
    assert loaded == pytest.approx(2.0 * data.HARVEST_LOAD_RATE * 0.5, rel=0.05)
    assert shallow.reserve == pytest.approx(r0 - loaded)
    assert w.field_info(shallow.id)["harvesters"] == 1
    # deep fields need a rig
    assert w.cmd_harvest_field([hv.id], deep.id) == 0
    assert any(e["type"] == "cannot_move" and e["reason"] == DEEP_FIELD_NOTE
               for e in w.drain_events())
    # saved (and old saves load)
    w2 = reload(w)
    h2 = w2.get(hv.id)
    assert h2.field_id == shallow.id and h2.harvest_state == "scooping"
    assert w2.map.oil_fields[shallow.id].capacity == shallow.capacity
    d = json.loads(json.dumps(w.to_dict()))
    d["map"].pop("capacities")
    assert World.from_dict(d).map.oil_fields[shallow.id].capacity == data.OIL_FIELD_RESERVE


def test_only_the_surface_30_percent_can_be_scooped():
    w = arena()
    keep_alive(w)
    w.spawn_building(0, "main_building", 2, 2)
    shallow, _deep = _fields(w)
    _refinery_near(w, shallow)
    hv = next(u for u in w.units_of(0) if u.role == "harvester")
    floor = shallow.capacity * (1 - data.SURFACE_OIL_SHARE)
    shallow.reserve = floor + 30.0
    assert w.cmd_harvest_field([hv.id], shallow.id) == 1
    assert run_until(w, lambda: shallow.reserve <= floor + 1e-6, 60)
    run(w, 2.0)
    assert shallow.reserve == pytest.approx(floor)
    assert hv.cargo == pytest.approx(30.0, abs=1e-3) or hv.harvest_state != "scooping"
    assert w.oil_field_note(shallow.id) == SURFACE_DEPLETED_NOTE
    assert not w.field_scoopable(shallow.id) and w.field_for(hv) is not shallow
    # a rig still pumps the rest
    assert w.can_place(0, "oil_rig", *shallow.tiles[0]) or any(
        w.can_place(0, "oil_rig", tx, ty) for tx, ty in shallow.tiles)


def test_idle_harvesters_prefer_a_rig_and_fall_back_to_a_shallow_field():
    w = arena()
    keep_alive(w)
    w.spawn_building(0, "main_building", 2, 2)
    shallow, _deep = _fields(w)
    _refinery_near(w, shallow)
    hv = next(u for u in w.units_of(0) if u.role == "harvester")
    hv.clear_orders(w)
    w.harvester_seek_work(hv)
    assert hv.field_id is not None and hv.field_auto and hv.harvest_state == "to_field"


# ---------------------------------------------------------------------------
# R7 / R8: no artillery and no Trophy System for the Raiders
# ---------------------------------------------------------------------------

def test_the_raiders_have_no_artillery_and_no_trophy_system():
    w = World(3, "small", human_faction="raiders", fog_of_war=False, _empty=True)
    p = w.players[0]
    assert p.faction == "raiders"
    w.spawn_building(0, "vehicle_factory", 10, 10)
    w.spawn_building(0, "com_station", 16, 10)
    sc = w.spawn_building(0, "science_center", 22, 10)
    ok, reason = w.can_produce(0, "cannon_truck")
    assert not ok and reason == "Not available to the Rust Raiders"
    assert "cannon_truck" not in data.building_def("raiders", "vehicle_factory").produces
    assert "trophy_system" not in data.building_def("raiders", "science_center").researches
    assert not w.can_research(sc.id, "trophy_system")[0]
    assert data.unit_def("raiders", "heavy").trophy is None
    assert data.unit_def("coalition", "heavy").trophy is not None
    # old Raiders saves: legacy trucks still work, a researched Trophy System
    # is dropped
    truck = w.spawn_unit(0, "cannon_truck", T(30), T(30))
    d = json.loads(json.dumps(w.to_dict()))
    d["players"][0]["upgrades"] = ["trophy_system", "cannon_150mm", "dozer_blade"]
    w2 = World.from_dict(d)
    assert w2.players[0].upgrades == ["dozer_blade"]
    t2 = w2.get(truck.id)
    assert w2.cmd_fortify([t2.id], True) == 1
    run(w2, 3.5)
    assert t2.fortified


# ---------------------------------------------------------------------------
# R9 / R10: main buildings by bulldozer, the refinery costs 2000
# ---------------------------------------------------------------------------

def test_bulldozers_build_main_buildings_and_losing_one_of_two_is_no_defeat():
    w = arena()
    w.spawn_building(1, "power_plant", 58, 58)
    hq = w.spawn_building(0, "main_building", 4, 4)
    assert hq.paid == 0                       # the start one was free
    d = data.building_def("coalition", "main_building")
    assert (d.cost, d.build_time) == (4000, 45)
    assert data.building_def("raiders", "main_building").cost == 4000
    assert "main_building" in data.construction_menu("coalition")
    dozer = w.spawn_unit(0, "bulldozer", T(20), T(20))
    p = w.players[0]
    p.oil = 5000
    assert w.cmd_build(dozer.id, "main_building", 20, 22)
    assert p.oil == 1000
    site = w.get(w.layout_grid(0)[22 * w.map.width + 20])
    assert run_until(w, lambda: site.complete, 60)
    assert not w.can_sell(site.id)[0]
    w.kill(hq)
    run(w, 1.0)
    assert not p.defeated and w.has_main_building(0)
    assert w.can_build_role(0, "power_plant")[0]
    # without any main building the bulldozer may still rebuild one
    w.kill(site)
    run(w, 0.5)
    assert w.can_build_role(0, "main_building") == (True, "")
    assert not w.can_build_role(0, "power_plant")[0]
    assert w.construction_problem(0, "main_building") == ""


def test_the_refinery_costs_2000_and_sells_for_1600():
    w = arena()
    keep_alive(w)
    d = data.building_def("raiders", "refinery")
    assert d.cost == data.building_def("coalition", "refinery").cost == 2000
    assert d.free_unit == "harvester"
    ref = w.spawn_building(0, "refinery", 20, 20)
    assert w.sell_value(ref.id) == 1600


# ---------------------------------------------------------------------------
# R12: sniper designation and the homing cruise missile
# ---------------------------------------------------------------------------

def _designation_setup(fog=True, dist=12):
    w = arena(fog=fog)
    keep_alive(w)
    sn = w.spawn_unit(0, "sniper", T(20), T(30))
    tank = w.spawn_unit(1, "heavy", T(20) + dist * TILE, T(30))
    disarm(tank)
    run(w, 1.0)                 # (the fog is updated a few times a second)
    return w, sn, tank


def test_a_sniper_designates_a_unit_within_1_2x_its_range():
    w, sn, tank = _designation_setup(fog=False)
    assert w.designate_range(sn) == pytest.approx(13.5 * TILE * 1.2)
    heli = w.spawn_unit(1, "light_heli", T(24), T(30))
    hq = w.spawn_building(1, "power_plant", 26, 26)
    assert w.can_designate(sn.id, heli.id)[0]        # aircraft too (section 62), no buildings
    assert not w.can_designate(sn.id, hq.id)[0]
    far = w.spawn_unit(1, "buggy", T(20) + 22 * TILE, T(34))
    assert w.can_designate(sn.id, far.id) == (False, DESIGNATE_RANGE_REASON)
    w.drain_events()
    assert w.cmd_designate(sn.id, tank.id)
    ev = [e for e in w.drain_events() if e["type"] == "mark"]
    assert ev and ev[0]["designate"] and ev[0]["target"] == tank.id
    assert sn.order == "designate"
    assert w.designations(0) == [{"sniper": sn.id, "pid": 0, "target": tank.id,
                                  "target_pid": 1, "role": "heavy", "x": tank.x, "y": tank.y}]
    assert w.designations_seen_by(1) and not w.designations(1)
    st = w.ability_state(sn.id)["designate"]
    assert st["active"] and st["target"] == tank.id
    # it does not shoot and stays hidden
    run(w, 3.0)
    assert sn.hidden and sn.target_id is None
    # a new designation replaces the old one; a new order ends it
    assert w.cmd_designate(sn.id, far.id) is False
    w.cmd_move([sn.id], T(18), T(30))
    assert sn.order == "move" and not w.designations(0)


def test_the_designated_target_is_visible_and_followed():
    w, sn, tank = _designation_setup(fog=True, dist=15)
    w.spawn_unit(0, "soldier", T(20) + 13 * TILE, T(30))      # a spotter
    run(w, 0.5)
    assert w.is_visible_to(tank, 0)
    assert w.cmd_designate(sn.id, tank.id)
    spotter = next(u for u in w.units_of(0) if u.role == "soldier")
    w.kill(spotter)
    run(w, 0.5)
    assert w.is_visible_to(tank, 0)             # beyond the sniper's sight, still seen
    w.cmd_move([tank.id], T(58), T(30))
    run(w, 8.0)
    assert sn.order == "designate" and sn.x > T(24)        # it follows
    assert run_until(w, lambda: w.designations(0) and math.hypot(
        tank.x - sn.x, tank.y - sn.y) <= w.designate_range(sn) + 2 * TILE, 40)
    w.kill(tank)
    run(w, 0.2)
    assert sn.order == "idle" and not w.designations()


def _launcher(w):
    b = w.spawn_building(0, "missile_launcher", 4, 26)
    b.missile_state = "ready"
    return b


def test_a_homing_cruise_missile_tracks_the_designated_unit():
    w, sn, tank = _designation_setup(fog=True)
    tank.weapons, tank.cooldowns = [], []
    b = _launcher(w)
    assert w.cmd_designate(sn.id, tank.id)
    assert w.missile_state(b.id)["can_launch_designated"]
    w.drain_events()
    assert w.cmd_launch_at_designation(b.id)
    ev = [e for e in w.drain_events() if e["type"] == "missile_launched"][0]
    assert ev["homing"] and ev["target"] == tank.id
    p = w.missiles_in_flight(0)[0]
    assert p.track_id == tank.id
    w.cmd_move([tank.id], tank.x, T(45))       # it drives away
    hp0 = tank.hp
    assert run_until(w, lambda: not w.missiles_in_flight(0), 10)
    assert tank.hp < hp0 - 300 or not tank.alive
    # the hit ends the designation
    assert sn.order == "idle" and not w.designations()


def test_a_missile_whose_designation_ends_flies_to_the_last_position():
    w, sn, tank = _designation_setup(fog=True)
    b = _launcher(w)
    assert w.cmd_designate(sn.id, tank.id)
    # clicking the designated unit in LAUNCH target mode = homing as well
    assert w.cmd_launch_missile(b.id, tank.x, tank.y)
    p = w.missiles_in_flight(0)[0]
    assert p.track_id == tank.id
    w.cmd_move([tank.id], T(20) + 15 * TILE, T(50))
    run(w, 0.3)
    last = (tank.x, tank.y)
    assert w.cmd_clear_designation(sn.id)
    # saved mid-flight (old saves without the fields load too)
    d = json.loads(json.dumps(w.to_dict()))
    for pd in d["projectiles"]:
        pd.pop("track_id"), pd.pop("track_pid")
    assert World.from_dict(d).missiles_in_flight(0)[0].track_id is None
    run(w, 0.1)
    assert p.track_id is None and (p.tx, p.ty) == pytest.approx(last, abs=40)
    assert run_until(w, lambda: not w.missiles_in_flight(0), 10)
    assert math.hypot(p.x - last[0], p.y - last[1]) < 40


def test_designations_are_saved():
    w, sn, tank = _designation_setup(fog=True)
    assert w.cmd_designate(sn.id, tank.id)
    w2 = reload(w)
    s2 = w2.get(sn.id)
    assert s2.order == "designate" and s2.designate_id == tank.id
    assert w2.is_designated(tank.id, 0) and w2.is_visible_to(w2.get(tank.id), 0)
    d = json.loads(json.dumps(w.to_dict()))
    for ed in d["entities"]:
        ed.pop("designate_id", None), ed.pop("designate_pos", None)
    w3 = World.from_dict(d)
    w3.update(SIM_DT)
    assert w3.get(sn.id).order == "idle" and not w3.designations()
