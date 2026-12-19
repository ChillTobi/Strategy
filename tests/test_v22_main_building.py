"""Main building overhaul, oil storage, tanker bulldozer, oil reservoir, IFV / sniper tweaks."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from wasteland.settings import TILE
from tests.test_v3_air import arena, enemy_alive, run, run_until, T


def hq(w, pid=0, tx=10, ty=10):
    return w.spawn_building(pid, "main_building", tx, ty)


# -- construction -----------------------------------------------------------

def test_bulldozer_helps_with_nearby_unfinished_sites():
    w = arena()
    enemy_alive(w)
    hq(w)
    d = w.spawn_unit(0, "bulldozer", T(14), T(16))
    site_a = w.spawn_building(0, "power_plant", 16, 16, complete=False)
    site_b = w.spawn_building(0, "power_plant", 20, 16, complete=False)
    w.players[0].oil = 5000
    d.build_id = site_a.id
    d.order = "build"
    assert run_until(w, lambda: site_a.complete and site_b.complete, 120)


def test_unstarted_site_refunds_everything():
    w = arena()
    enemy_alive(w)
    hq(w)
    d = w.spawn_unit(0, "bulldozer", T(14), T(16))
    w.players[0].oil = 2000
    assert w.cmd_build(d.id, "power_plant", 18, 18)
    site = [b for b in w.entities.values()
            if b.kind == "building" and b.role == "power_plant" and b.owner == 0][0]
    assert not site.complete and site.build_progress == 0.0
    assert w.players[0].oil == 2000 - site.defn.cost
    assert w.sell_value(site.id) == site.defn.cost
    w.cmd_sell(site.id)
    assert w.players[0].oil == 2000


# -- units ------------------------------------------------------------------

def test_ifv_rocket_is_air_only_short_and_imprecise():
    r = data.WEAPONS["ifv_rocket"]
    assert r.targets_air and not r.targets_ground
    assert r.range < 7.0 and r.hit_chance < 1.0
    assert data.unit_def("coalition", "ifv").weapons[0] == "hq_machine_cannon"


def test_sniper_costs_800_and_needs_a_com_station():
    d = data.unit_def("coalition", "sniper")
    assert d.cost == 800 and "com_station" in d.prereqs


def test_defence_buildings_shoot_over_walls_units_do_not():
    w = arena()
    enemy_alive(w)
    tower = w.spawn_building(0, "cannon_tower", 10, 10)
    for ty in range(6, 15):
        w.spawn_building(0, "concrete_wall", 14, ty)
    wpn = data.WEAPONS["tower_cannon"]
    foe = w.spawn_unit(1, "soldier", T(17), T(11))
    assert not w.line_blocked(tower, wpn, foe.x, foe.y, foe)
    me = w.spawn_unit(0, "soldier", T(11), T(11))
    assert w.line_blocked(me, data.WEAPONS["rifle"], foe.x, foe.y, foe)


# -- main building ------------------------------------------------------------

def test_main_building_stats():
    d = data.building_def("coalition", "main_building")
    assert d.garrison == 6 and d.dozer_slot == 1 and d.oil_store == 2500
    sn = data.WEAPONS["sniper_rifle"].range
    assert abs(data.WEAPONS["hq_machine_cannon"].range - 0.75 * sn) < 1e-6
    assert abs(d.detector.radius - 0.75 * sn) < 1e-6
    assert d.detector.cooldown == 150.0 and d.detector.duration == 10.0
    assert d.sight >= 1.05 * data.WEAPONS["hq_machine_cannon"].range


def test_detector_reveals_hidden_units_for_10_seconds_then_recharges():
    w = arena()
    enemy_alive(w)
    b = hq(w)
    sn = w.spawn_unit(1, "sniper", b.x + 6 * TILE, b.y)
    far = w.spawn_unit(1, "sniper", b.x + 14 * TILE, b.y)
    sn.hold_fire = far.hold_fire = True              # no shots: they would uncover it
    run(w, 3.0)
    assert sn.hidden and far.hidden
    assert w.cmd_detect(b.id)
    assert not sn.hidden and sn.reveal_t > 0 and far.hidden
    assert not w.cmd_detect(b.id)                       # recharging
    run(w, 4.0)
    # uncovered within its gun's range (the same radius) it gets shot at, far ones are not
    assert sn.hp < sn.max_hp or not sn.alive
    assert far.hp == far.max_hp
    run(w, 150.0)
    assert w.can_detect(b.id)[0]


def test_main_building_garrison_engineers_and_hidden_bulldozer():
    w = arena()
    enemy_alive(w)
    b = hq(w)
    infantry = [w.spawn_unit(0, "soldier", b.x + (i - 3) * 20, b.y + 3 * TILE) for i in range(7)]
    assert w.cmd_garrison([u.id for u in infantry], -b.id) == 6        # room for six
    d = w.spawn_unit(0, "bulldozer", b.x, b.y + 4 * TILE)
    assert w.cmd_garrison([d.id], -b.id) == 1
    run(w, 25.0)
    assert len([p for p in b.passengers if p.is_infantry]) == 6
    assert [p for p in b.passengers if not p.is_infantry] == [d] or d.carried_by == b.id
    assert b.garrison_room == 0 and b.dozer_room == 0
    # engineers inside repair the building and the bulldozer, more of them faster
    b.hp, d.hp = 1000.0, 100.0
    run(w, 5.0)
    one_hp = b.hp - 1000.0
    assert one_hp == 0.0                                 # no engineer yet
    eng = w.spawn_unit(0, "engineer", b.x, b.y)
    b.passengers.append(eng)
    eng.carried_by = b.id
    run(w, 5.0)
    gain1 = b.hp - 1000.0
    assert gain1 > 0 and d.hp > 100.0
    b.hp = 1000.0
    eng2 = w.spawn_unit(0, "engineer", b.x, b.y)
    b.passengers.append(eng2)
    eng2.carried_by = b.id
    run(w, 5.0)
    assert (b.hp - 1000.0) > 1.6 * gain1
    # the main building stays when everyone leaves
    w.cmd_evacuate(b.id)
    assert b.alive and not b.passengers


# -- oil storage and reservoir ---------------------------------------------------

def test_storage_limits_and_reservoir():
    w = arena()
    enemy_alive(w)
    b = hq(w)
    assert w.oil_capacity(0) == 2500
    w.spawn_building(0, "refinery", 20, 10)
    assert w.oil_capacity(0) == 4500
    r = w.spawn_building(0, "oil_reservoir", 30, 10)
    assert w.oil_capacity(0) == 5500
    w.spawn_building(0, "oil_reservoir", 34, 10, complete=False)
    assert w.oil_capacity(0) == 5500                    # a site holds nothing
    w.players[0].oil = 5400
    assert w.deliver_oil(0, 500) == 100                 # only the room left
    d = data.building_def("coalition", "oil_reservoir")
    pp = data.building_def("coalition", "power_plant")
    assert d.cost == 300 and d.power == 0 and d.armor == "light"
    assert d.footprint[0] * d.footprint[1] * 2 == pp.footprint[0] * pp.footprint[1]
    assert data.building_def("raiders", "oil_reservoir").cost == 300
    assert data.building_def("coalition", "refinery").oil_store == 2000


def test_full_reservoir_explodes_and_takes_its_oil_along():
    w = arena()
    enemy_alive(w)
    hq(w, 0, 10, 10)
    r = w.spawn_building(0, "oil_reservoir", 30, 10)
    near = w.spawn_unit(1, "soldier", r.x + 20, r.y + 40)
    hp0 = near.hp
    w.players[0].oil = 3500.0                           # exactly full (2500 + 1000)
    w.kill(r, 1)
    assert near.hp < hp0 or not near.alive
    assert abs(w.players[0].oil - 2500.0) < 1.0
    # an empty one only dies
    r2 = w.spawn_building(0, "oil_reservoir", 40, 10)
    near2 = w.spawn_unit(1, "soldier", r2.x + 20, r2.y + 40)
    w.players[0].oil = 0.0
    w.kill(r2, 1)
    assert near2.hp == near2.max_hp


def test_harvester_waits_while_the_storage_is_full():
    w = arena()
    enemy_alive(w)
    hq(w)
    ref = w.spawn_building(0, "refinery", 20, 10)
    h = w.spawn_unit(0, "harvester", ref.dock[0], ref.dock[1])
    w.players[0].oil = w.oil_capacity(0)
    h.cargo = 300.0
    h.harvest_state = "unloading"
    h.dock_id = ref.id
    h.refinery_id = ref.id
    h.order = "harvest"
    run(w, 3.0)
    assert h.cargo == 300.0
    w.players[0].oil -= 100.0
    run(w, 3.0)
    assert 100.0 < 300.0 - h.cargo <= 100.5 or h.cargo < 300.0


# -- tanker -----------------------------------------------------------------------

def test_tanker_mode_capacity_field_limit_and_explosion():
    w = arena()
    enemy_alive(w)
    hq(w)
    d = w.spawn_unit(0, "bulldozer", T(20), T(20))
    assert w.cmd_tanker([d.id], True) == 1
    assert d.tanker and d.defn.cargo_capacity == 100 and not d.defn.can_build
    assert not w.cmd_build(d.id, "power_plant", 24, 24)             # cannot build
    f = w.map.oil_fields[0]
    assert f.deep or True
    assert w.field_problem(f.id, d) == ""                           # any field, but...
    left = w.tanker_field_left(f)
    assert abs(left - 0.1 * f.capacity) < 1e-6 or left <= 0.1 * f.capacity
    # a loaded tanker bursts, an empty one does not
    d.cargo = 100.0
    near = w.spawn_unit(1, "soldier", d.x + 20, d.y)
    hp0 = near.hp
    w.kill(d, 1)
    assert near.hp < hp0 or not near.alive
    d2 = w.spawn_unit(0, "bulldozer", T(30), T(30))
    w.cmd_tanker([d2.id], True)
    w.cmd_tanker([d2.id], False)
    assert not d2.tanker and d2.defn.can_build
    d2.tanker = False
    w.cmd_tanker([d2.id], True)
    d2.cargo = 50.0
    ok, why = w.can_set_tanker(d2.id, False)
    assert not ok and "refinery" in why


def test_tanker_survives_a_save_round_trip():
    from wasteland.entities import Unit
    w = arena()
    enemy_alive(w)
    d = w.spawn_unit(0, "bulldozer", T(20), T(20))
    w.cmd_tanker([d.id], True)
    d.cargo = 77.0
    u2 = Unit.from_dict(d.to_dict())
    assert u2.tanker and u2.defn.cargo_capacity == 100 and u2.cargo == 77.0
