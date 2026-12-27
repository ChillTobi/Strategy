"""Rocket Tank, Hollow Point, Uranium Ammunition, Advanced Artillery Shells and the
defence-cannon nerf (docs/ARCHITECTURE.md section 35)."""
import json

import pytest

from wasteland import data
from wasteland.mapgen import DIRT
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def arena(faction="coalition", seed=11):
    w = World(seed, "small", human_faction=faction, fog_of_war=False, _empty=True)
    for i in range(len(w.map.tiles)):
        w.map.tiles[i] = DIRT
    w.refresh_terrain()
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)
    w.update(SIM_DT)
    return w


def T(t):
    return t * TILE + TILE / 2


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


# ---------------------------------------------------------------- rocket tank
def test_coalition_rocket_tank_data():
    d = data.unit_def("coalition", "rocket_truck")
    h = data.unit_def("coalition", "heavy")
    assert d.name == "Longbow Rocket Tank" and d.armor == "medium"
    assert d.speed == h.speed and d.salvo is None and not d.can_salvo
    assert d.weapons == ("tank_rocket", "tank_rocket_dz_air") and "com_station" in d.prereqs and d.cost == 1200
    w = data.WEAPONS["tank_rocket"]
    assert w.targets_ground and not w.targets_air
    assert w.damage > data.WEAPONS["guided_rocket"].damage
    assert w.cooldown > data.WEAPONS["guided_rocket"].cooldown       # a higher reload time
    f = d.fortify
    assert f.range_mult == 1.5 and f.fortified_weapons == ("tank_rocket_aa", "tank_rocket_dz_ground")
    aa = data.WEAPONS["tank_rocket_aa"]
    assert aa.targets_air and not aa.targets_ground
    r = data.unit_def("raiders", "rocket_truck")
    assert r.name == "Screamer Truck" and r.salvo is not None          # unchanged


def test_fortified_rocket_tank_shoots_only_air_with_more_range():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    assert [x.id for x in t.weapons] == ["tank_rocket", "tank_rocket_dz_air"]
    w.cmd_fortify([t.id], True)
    run(w, 3.5)
    assert t.fortified and [x.id for x in t.weapons] == ["tank_rocket_aa", "tank_rocket_dz_ground"]
    assert t.range_mult == pytest.approx(1.5)
    foe = w.spawn_unit(1, "soldier", t.x + 5 * TILE, t.y)
    foe.hold_fire = True
    hp = foe.hp
    run(w, 6.0)
    assert foe.hp == hp                                   # no ground fire while fortified
    w.cmd_fortify([t.id], False)
    run(w, 3.5)
    assert t.fortify_state == "" and [x.id for x in t.weapons] == ["tank_rocket", "tank_rocket_dz_air"]


def test_rocket_tank_fires_at_a_ground_target_slowly():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    foe = w.spawn_unit(1, "heavy", t.x + 6 * TILE, t.y)
    foe.hold_fire = True
    shots = []
    for _ in range(int(12 / SIM_DT)):
        w.update(SIM_DT)
        shots += [e for e in w.drain_events() if e["type"] == "shot" and e["id"] == t.id]
    assert foe.hp < foe.max_hp
    assert 2 <= len(shots) <= 4          # reload 4.5 s: about 3 rockets in 12 s


def test_rocket_tank_designated_target_range_and_damage():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    sn = w.spawn_unit(0, "sniper", T(24), T(22))
    far = w.spawn_unit(1, "heavy", t.x + 10.5 * TILE, t.y)       # beyond 8 tiles, within 12
    far.hold_fire = True
    run(w, 3.0)
    assert far.hp == far.max_hp
    assert w.cmd_designate(sn.id, far.id) in (True, 1)
    assert t.td_designated(w, far)
    assert t.reach_vs(w, far) == pytest.approx(t.range_vs(far) * data.TD_DESIGNATED_RANGE)


def test_rocket_tank_bombards_a_sniper_mark_while_mobile_not_fortified():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    sn = w.spawn_unit(0, "sniper", T(21), T(21))
    assert w.is_artillery(t)
    assert w.cmd_mark(sn.id, T(20), T(30))
    ok, why = w.artillery_can_fire_at_mark(t.id)
    assert ok, why
    w.cmd_fortify([t.id], True)
    run(w, 3.5)
    ok, why = w.artillery_can_fire_at_mark(t.id)
    assert not ok and not w.is_artillery(t)               # fortified = air only
    w.cmd_fortify([t.id], False)
    run(w, 3.5)
    foe = w.spawn_unit(1, "soldier", T(20), T(30))
    foe.hold_fire = True
    assert w.cmd_fire_at_mark([t.id]) == 1
    run(w, 8.0)
    assert foe.hp < foe.max_hp or not foe.alive


# ----------------------------------------------------------------- upgrades
def test_hollow_point_is_raiders_only_and_costs_1500_90s():
    u = data.upgrade_def("raiders", "hollow_point")
    assert u.cost == 1500 and u.time == 90.0 and u.available
    assert u.roles == ("heavy",) and u.researched_at == "science_center"
    assert not data.upgrade_available("coalition", "hollow_point")
    assert "hollow_point" in data.building_def("raiders", "science_center").researches
    assert "hollow_point" not in data.building_def("coalition", "science_center").researches
    assert not data.upgrade_available("raiders", "cannon_150mm")


def _crawler_hit(w, target_role):
    """Damage a Raiders heavy tank (player 0) does with a 100-point hit to an enemy ``target_role``."""
    atk = w.spawn_unit(0, "heavy", T(20), T(20))
    tgt = w.spawn_unit(1, target_role, atk.x + 3 * TILE, atk.y)
    tgt.hold_fire = True
    w.damage(tgt, 100.0, 0, atk.id)
    return tgt.max_hp - tgt.hp


def test_hollow_point_more_damage_to_heavy_none_to_light():
    out = {}
    for role in ("heavy", "ifv", "patrol_jeep"):
        w = arena("raiders")
        w.players[0].upgrades.append("hollow_point")
        w._apply_all_upgrades()
        out[role] = (_crawler_hit(w, role), _crawler_hit(arena("raiders"), role))
    assert out["heavy"][0] == pytest.approx(out["heavy"][1] * 1.4)
    assert out["ifv"][0] == pytest.approx(out["ifv"][1] * 1.15)
    assert out["patrol_jeep"][0] == pytest.approx(out["patrol_jeep"][1])


def test_uranium_ammunition_adds_ten_percent_to_mg_and_cannon_only():
    u = data.upgrade_def("raiders", "uranium_ammo")
    assert u.available and not data.upgrade_available("coalition", "uranium_ammo")
    w = arena("raiders")
    s = w.spawn_unit(0, "soldier", T(10), T(10))
    h = w.spawn_unit(0, "heavy", T(12), T(10))
    mg = data.WEAPONS[s.defn.weapons[0]]
    pods = data.WEAPONS[h.defn.weapons[0]]
    assert mg.warhead in ("mg", "autocannon", "cannon") and pods.warhead == "rocket"
    d0 = (s.damage_for(mg), h.damage_for(pods))
    w.players[0].upgrades.append("uranium_ammo")
    w._apply_all_upgrades()
    assert s.damage_for(mg) == pytest.approx(d0[0] * 1.1)
    assert h.damage_for(pods) == pytest.approx(d0[1])      # rocket pods: not a gun


def test_defence_cannons_are_poor_against_infantry():
    w = arena("coalition")
    tw = w.spawn_building(0, "cannon_tower", 20, 20)
    tw.complete = True
    sol = w.spawn_unit(1, "soldier", tw.x + 4 * TILE, tw.y)
    tank = w.spawn_unit(1, "heavy", tw.x - 4 * TILE, tw.y)
    for e in (sol, tank):
        e.hold_fire = True
        e.hp = e.max_hp = 1e9
    wpn = data.WEAPONS["tower_cannon"]
    for _ in range(200):
        w.fire(tw, wpn, sol)
        w.fire(tw, wpn, tank)
    inf = [p for p in w.projectiles if p.tx > tw.x]
    tnk = [p for p in w.projectiles if p.tx < tw.x]
    assert len(inf) >= 150 and len(tnk) >= 150
    off = sum(1 for p in inf if abs(p.tx - sol.x) > 1 or abs(p.ty - sol.y) > 1) / len(inf)
    assert 0.2 <= off <= 0.4                               # about 30 % land beside the soldier
    assert all(abs(p.tx - tank.x) <= 1 and abs(p.ty - tank.y) <= 1 for p in tnk)
    assert max(p.damage for p in inf) == pytest.approx(wpn.damage * tw.damage_mult * 0.9)
    assert max(p.damage for p in tnk) == pytest.approx(wpn.damage * tw.damage_mult)


# ------------------------------------------------------------------ shells
def test_advanced_shells_is_coalition_only_and_needs_research_to_switch():
    assert data.upgrade_available("coalition", "advanced_shells")
    assert not data.upgrade_available("raiders", "advanced_shells")
    w = arena()
    a = w.spawn_unit(0, "cannon_truck", T(20), T(20))
    assert w.cmd_set_shell([a.id], "long") == 0 and a.shell == "blast"
    ok, why = w.can_set_shell(a.id, "long")
    assert not ok and "Advanced Artillery Shells" in why
    w.players[0].upgrades.append("advanced_shells")
    w._apply_all_upgrades()
    assert w.cmd_set_shell([a.id], "long") == 1 and a.shell == "long"
    assert any(e["type"] == "shell_mode" for e in w.drain_events())


def test_long_shells_range_damage_blast_and_mark_reach():
    w = arena()
    a = w.spawn_unit(0, "cannon_truck", T(20), T(20))
    w.players[0].upgrades.append("advanced_shells")
    w._apply_all_upgrades()
    gw = data.WEAPONS[a.defn.weapons[0]]
    r0 = a.weapon_range(gw)
    m0 = a.mark_range(gw)
    d0 = a.damage_for(gw)
    w.cmd_set_shell([a.id], "long")
    assert a.weapon_range(gw) == pytest.approx(r0 * 1.5)
    assert a.damage_for(gw) == pytest.approx(d0 * 0.85)
    assert a.mark_range(gw) == pytest.approx(m0 * 3.0)
    i0, o0 = w._artillery_rings(0, a.defn, 40.0, False)
    i1, o1 = w._artillery_rings(0, a.defn, 40.0, True)
    assert o1 == pytest.approx(o0 * 3.0) and i1 <= i0 * 1.05
    # no blast: the projectile of a long shell has splash 0, blast shells carry +15 %
    foe = w.spawn_unit(1, "heavy", a.x + 5 * TILE, a.y)
    w.fire(a, gw, foe)
    assert w.projectiles[-1].splash == 0.0
    w.cmd_set_shell([a.id], "blast")
    w.fire(a, gw, foe)
    assert w.projectiles[-1].blast_mult == pytest.approx(1.15)
    assert w.projectiles[-1].splash == pytest.approx(gw.splash * 1.10)       # section 101


def test_save_load_keeps_shell_fortified_tank_and_upgrades():
    w = arena()
    a = w.spawn_unit(0, "cannon_truck", T(20), T(20))
    t = w.spawn_unit(0, "rocket_truck", T(24), T(20))
    w.players[0].upgrades.append("advanced_shells")
    w._apply_all_upgrades()
    w.cmd_set_shell([a.id], "long")
    w.cmd_fortify([t.id], True)
    run(w, 3.5)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    a2, t2 = w2.get(a.id), w2.get(t.id)
    assert a2.shell == "long" and a2.shell_long
    assert t2.fortified and [x.id for x in t2.weapons] == ["tank_rocket_aa", "tank_rocket_dz_ground"]


# ------------------------------------------------- rig under construction
def test_harvesters_scoop_a_field_while_its_rig_is_under_construction():
    from test_v8_sim import _fields, _refinery_near
    from test_v7_artillery import arena as arena8, keep_alive, run_until
    w = arena8()
    keep_alive(w)
    w.spawn_building(0, "main_building", 2, 2)
    shallow, deep = _fields(w)
    ref = _refinery_near(w, shallow)
    hv = w.get(ref.free_unit_id)
    tx, ty = shallow.tiles[0]
    site = w.spawn_building(0, "oil_rig", tx, ty, complete=False)
    assert w.field_rig(shallow.id) is None and w.field_rig(shallow.id, 0) is site   # (a blueprint)
    assert w.begin_construction(site) == ""
    assert w.field_rig(shallow.id) is site and not site.complete
    # a rig site does not block direct harvesting of a shallow field
    assert w.field_problem(shallow.id, hv) == "" and w.field_scoopable(shallow.id, hv)
    assert w.cmd_harvest_field([hv.id], shallow.id) == 1
    assert hv.order == "harvest" and hv.field_id == shallow.id
    assert run_until(w, lambda: hv.harvest_state == "scooping", 60)
    c0 = hv.cargo
    for _ in range(int(2 / SIM_DT)):
        w.update(SIM_DT)
    assert hv.cargo > c0
    # a finished rig does block it (harvest at the rig instead); deep fields still need a rig
    site.complete = True
    assert w.field_problem(shallow.id, hv) == "Oil field has a rig"
    assert w.cmd_harvest_field([hv.id], deep.id) == 0


# ----------------------------------------------------------- RELOAD button
def test_cmd_rearm_flies_to_the_heliport_and_back_to_the_post():
    w = arena("coalition")
    pad = w.spawn_building(0, "heliport", 10, 10)
    hawk = w.spawn_unit(0, "light_heli", T(30), T(30))
    hawk.ammo = 3
    assert hawk.needs_rearm(w)
    post = (hawk.x, hawk.y)
    w.cmd_rearm([hawk.id], back=True)
    assert hawk.order == "rearm" and hawk.rearm_return == post
    for _ in range(int(120 / SIM_DT)):
        w.update(SIM_DT)
        if hawk.ammo == hawk.ammo_max and hawk.order != "rearm":
            break
    assert hawk.ammo == hawk.ammo_max            # reloaded on the pad
    for _ in range(int(40 / SIM_DT)):
        w.update(SIM_DT)
    assert abs(hawk.x - post[0]) < 2 * TILE and abs(hawk.y - post[1]) < 2 * TILE   # back at its post
    # a full helicopter ignores the order
    w.cmd_rearm([hawk.id], back=True)
    assert hawk.order != "rearm"


# ------------------------------------------------- LAND on open ground
def test_land_sets_a_helicopter_down_on_the_ground_and_a_new_order_lifts_off():
    w = arena("coalition")
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    assert w.cmd_land_at([hawk.id], T(26), T(20)) == 1
    assert hawk.order == "land" and hawk.rearm_state == "field"
    assert abs(hawk.land_pos[0] - T(26)) < TILE and abs(hawk.land_pos[1] - T(20)) < TILE
    run(w, 15)
    assert hawk.field_landed and hawk.field_down
    assert hawk.z <= data.LANDED_ALTITUDE + 0.6 and not hawk.air_layer      # a ground target
    assert abs(hawk.x - hawk.land_pos[0]) < 1 and abs(hawk.y - hawk.land_pos[1]) < 1
    assert w.ability_state(hawk.id)["land"]["field_down"]
    # saved
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    h2 = w2.get(hawk.id)
    assert h2.field_landed and h2.order == "land" and h2.rearm_state == "field"
    # a new order lifts off again
    w.cmd_move([hawk.id], T(10), T(10))
    run(w, 6)
    assert not hawk.field_landed and hawk.z > data.LANDED_ALTITUDE + 5 and hawk.air_layer


def test_two_helicopters_land_side_by_side_not_on_top_of_each_other():
    w = arena("coalition")
    a = w.spawn_unit(0, "light_heli", T(20), T(20))
    b = w.spawn_unit(0, "light_heli", T(21), T(20))
    assert w.cmd_land_at([a.id, b.id], T(26), T(20)) == 2
    assert ((a.land_pos[0] - b.land_pos[0]) ** 2 + (a.land_pos[1] - b.land_pos[1]) ** 2) ** .5 \
        >= TILE


def test_helicopters_already_down_are_left_alone_when_a_sandstorm_hits():
    w = arena("coalition")
    w.storm_on = False
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    other = w.spawn_unit(0, "light_heli", T(30), T(30))
    w.cmd_land_at([hawk.id], T(24), T(20))
    run(w, 15)
    assert hawk.field_down
    w._storm_begin()
    assert hawk.storm_grounded and hawk.storm_spot is None       # no forced-landing roll
    assert other.storm_grounded and other.storm_spot is not None  # the airborne one must come down
    assert hawk.order == "land" and hawk.rearm_state == "field"
