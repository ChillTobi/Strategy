"""Section 75: the Coalition Mortar Team and Special Force Training."""
import math

from wasteland import data, saveload
from wasteland.mapgen import DIRT
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def arena(seed=11):
    w = World(seed, "small", human_faction="coalition", fog_of_war=False, _empty=True)
    for i in range(len(w.map.tiles)):
        w.map.tiles[i] = DIRT
    w.refresh_terrain()
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)
    w.update(SIM_DT)
    return w


def T(t):
    return t * TILE + TILE / 2


def run(w, s):
    for _ in range(int(round(s / SIM_DT))):
        w.update(SIM_DT)


def fortified_team(w, x=20, y=20):
    m = w.spawn_unit(0, "mortar_team", T(x), T(y))
    w.cmd_fortify([m.id], True)
    run(w, 3.2)
    assert m.fortify_state == "fortified"
    return m


def research(w, pid, uid):
    w.players[pid].upgrades.append(uid)
    w._apply_all_upgrades()


def test_data():
    d = data.unit_def("coalition", "mortar_team")
    assert d.available and d.category == "infantry" and d.produced_at == ("barracks",)
    assert d.cost == 250 and d.hp == 120 > data.unit_def("coalition", "soldier").hp
    assert d.prereqs == ("vehicle_factory",) and d.weapons == () and d.troop_capacity == 1
    assert not data.unit_def("raiders", "mortar_team").available
    wd = data.WEAPONS["mortar_grenade"]
    assert wd.indirect and not wd.targets_air and wd.min_range == 3.0 and wd.range == 9.5
    assert wd.scatter == 0.5 * TILE and wd.cooldown == 4.0 and wd.damage == 45


def test_cannot_shoot_while_mobile():
    w = arena()
    m = w.spawn_unit(0, "mortar_team", T(20), T(20))
    foe = w.spawn_unit(1, "soldier", T(20) + 5 * TILE, T(20))
    hp0 = foe.hp
    run(w, 6.0)
    assert not m.weapons and foe.hp == hp0


def test_fortified_fires_a_lobbed_grenade():
    w = arena()
    m = fortified_team(w)
    assert [x.id for x in m.weapons] == ["mortar_grenade"]
    foe = w.spawn_unit(1, "soldier", m.x + 6 * TILE, m.y)
    foe.hold_fire = True
    foe.hp = foe.max_hp = 4000
    seen = False
    for _ in range(int(6.0 / SIM_DT)):
        w.update(SIM_DT)
        seen = seen or any(p.weapon_id == "mortar_grenade" for p in w.projectiles)
    assert seen and foe.hp < 4000


def test_scatter_is_within_half_a_tile_and_deterministic():
    def landings(seed):
        w = arena(seed)
        out = []
        for _ in range(60):
            x, y = w.scatter_point(T(30), T(30), data.MORTAR_SCATTER_PX)
            out.append((round(x, 6), round(y, 6)))
        return out
    a, b = landings(5), landings(5)
    assert a == b and a != landings(6)
    for x, y in a:
        assert math.hypot(x - T(30), y - T(30)) <= 0.5 * TILE + 1e-6
    assert max(math.hypot(x - T(30), y - T(30)) for x, y in a) > 0.3 * TILE


def test_shell_targets_scattered_point_not_the_unit():
    w = arena()
    m = fortified_team(w)
    foe = w.spawn_unit(1, "soldier", m.x + 7 * TILE, m.y)
    foe.hold_fire = True
    wd = data.WEAPONS["mortar_grenade"]
    for _ in range(25):
        w.projectiles.clear()
        w.fire(m, wd, foe)
        p = w.projectiles[-1]
        assert math.hypot(p.tx - foe.x, p.ty - foe.y) <= 0.5 * TILE + 1e-6


def test_hits_enemies_in_range_and_respects_min_range():
    w = arena()
    m = fortified_team(w)
    near = w.spawn_unit(1, "soldier", m.x + 1.5 * TILE, m.y)
    far = w.spawn_unit(1, "soldier", m.x + 7 * TILE, m.y)
    far.hold_fire = near.hold_fire = True
    far.hp = far.max_hp = 4000
    run(w, 10.0)
    assert far.hp < 4000                     # shelled
    assert near.hp == near.max_hp            # inside the dead zone


def test_cannot_target_aircraft():
    w = arena()
    m = fortified_team(w)
    heli = w.spawn_unit(1, "light_heli", m.x + 4 * TILE, m.y)
    assert not m.can_attack(heli)


def test_seat_holds_one_soldier_who_shoots():
    w = arena()
    m = fortified_team(w)
    s1 = w.spawn_unit(0, "soldier", m.x + TILE, m.y)
    s2 = w.spawn_unit(0, "soldier", m.x + TILE, m.y + TILE)
    assert w.can_load(m, s1)
    w.board(m, s1)
    assert not w.can_load(m, s2) and m.cargo_room == 0
    other = w.spawn_unit(0, "mortar_team", T(25), T(25))
    assert not w.can_load(m, other)
    foe = w.spawn_unit(1, "bulldozer", m.x + 3 * TILE, m.y)
    foe.hold_fire = True
    hp0 = foe.hp
    run(w, 4.0)
    assert foe.hp < hp0 and s1.last_fire > 0


def test_mobile_team_has_no_seat():
    w = arena()
    m = w.spawn_unit(0, "mortar_team", T(20), T(20))
    s1 = w.spawn_unit(0, "soldier", m.x + TILE, m.y)
    assert not w.can_load(m, s1)


def test_medic_seat_heals_the_team():
    w = arena()
    m = fortified_team(w)
    med = w.spawn_unit(0, "medic", m.x + TILE, m.y)
    w.board(m, med)
    m.hp = 40
    run(w, 3.0)
    assert m.hp > 60


def test_engineer_seat_repairs_the_team():
    w = arena()
    m = fortified_team(w)
    eng = w.spawn_unit(0, "engineer", m.x + TILE, m.y)
    w.board(m, eng)
    m.hp = 40
    run(w, 2.0)
    assert m.hp > 50


def test_rider_gets_out_when_the_team_folds_up():
    w = arena()
    m = fortified_team(w)
    s1 = w.spawn_unit(0, "soldier", m.x + TILE, m.y)
    w.board(m, s1)
    w.cmd_fortify([m.id], False)
    run(w, 0.5)
    assert not m.passengers and s1.id in w.entities and s1.carried_by is None
    assert math.hypot(s1.x - m.x, s1.y - m.y) < 3 * TILE


def test_rider_gets_out_when_the_team_dies():
    w = arena()
    m = fortified_team(w)
    s1 = w.spawn_unit(0, "soldier", m.x + TILE, m.y)
    w.board(m, s1)
    w.kill(m, 1, None, blast=False)
    w.update(SIM_DT)
    assert s1.alive and s1.id in w.entities and not m.passengers


def test_right_click_boards_a_fortified_team():
    w = arena()
    m = fortified_team(w)
    s1 = w.spawn_unit(0, "soldier", m.x + 2 * TILE, m.y)
    assert w.cmd_board([s1.id], m.id) == 1
    run(w, 6.0)
    assert [p.id for p in m.passengers] == [s1.id]


def test_save_load_round_trip_with_a_seated_soldier():
    w = arena()
    m = fortified_team(w)
    s1 = w.spawn_unit(0, "soldier", m.x + TILE, m.y)
    w.board(m, s1)
    d = m.to_dict()
    from wasteland.entities import Unit
    m2 = Unit.from_dict(d)
    assert m2.fortify_state == "fortified" and [x.id for x in m2.weapons] == ["mortar_grenade"]
    assert [p.role for p in m2.passengers] == ["soldier"] and m2.passengers[0].carried_by == m2.id


def test_special_force_training_effects():
    w = arena()
    sol = w.spawn_unit(0, "soldier", T(20), T(20))
    m = fortified_team(w, 30, 30)
    s_up = data.upgrade_def("coalition", "special_forces")
    assert s_up.cost == 2500 and s_up.researched_at == "barracks" and s_up.name == "Special Force Training"
    for r in ("soldier", "mortar_team", "medic", "engineer", "sniper", "rocket_soldier"):
        assert r in s_up.roles
    r0, sp0 = sol.range_vs(m), sol.defn.speed * sol.upgrade_speed
    mr0 = m.weapon_range(m.weapons[0])
    research(w, 0, "special_forces")
    assert math.isclose(sol.range_vs(m) / r0, 1.1) and math.isclose(sol.upgrade_speed, 1.1)
    assert math.isclose(m.weapon_range(m.weapons[0]) / mr0, 1.1)
    # moves 10 % further in the same time
    w2 = arena()
    a = w2.spawn_unit(0, "soldier", T(10), T(10))
    research(w2, 0, "special_forces")
    b = w2.spawn_unit(0, "soldier", T(10), T(14))
    c = arena()
    q = c.spawn_unit(0, "soldier", T(10), T(10))
    for ww, u in ((w2, a), (c, q)):
        ww.cmd_move([u.id], T(40), u.y)
        run(ww, 3.0)
    assert math.isclose((a.x - T(10)) / (q.x - T(10)), 1.1, rel_tol=0.03)


def test_menus_and_raiders():
    b = data.building_def("coalition", "barracks")
    assert "mortar_team" in b.produces and "special_forces" in b.researches
    sc = data.building_def("coalition", "science_center")
    assert "special_forces" not in sc.researches
    up = data.upgrade_def("coalition", "special_forces")
    assert (up.researched_at, up.requires, up.cost) == ("barracks", ("com_station",), 2500)
    assert data.upgrade_available("coalition", "special_forces")
    assert not data.upgrade_available("raiders", "special_forces")
    assert "Not available" in data.upgrade_def("raiders", "special_forces").description
    w = arena()
    w.players[0].oil = 5000
    w.players[1].oil = 5000
    cs = w.spawn_building(0, "barracks", 20, 10)
    assert not w.can_research(cs.id, "special_forces")[0]          # needs a Com Station
    w.spawn_building(0, "com_station", 10, 10)
    assert w.can_research(cs.id, "special_forces")[0]
    w.players[1].faction = "raiders"
    rs = w.spawn_building(1, "barracks", 40, 10)
    w.spawn_building(1, "com_station", 40, 20)
    assert not w.can_research(rs.id, "special_forces")[0]


def jeep_with(w, role="mortar_team", x=20, y=20):
    j = w.spawn_unit(0, "patrol_jeep", T(x), T(y))
    p = w.spawn_unit(0, role, T(x + 1), T(y))
    w.board(j, p)
    return j, p


def depot(w):
    b = w.spawn_building(0, "repair_station", 10, 40)
    b.complete = True
    return b


def test_mortar_team_takes_both_jeep_seats():
    w = arena()
    j, _ = jeep_with(w)
    assert j.cargo_room == 0
    s1 = w.spawn_unit(0, "soldier", j.x + TILE, j.y)
    assert not w.can_load(j, s1)
    j2 = w.spawn_unit(0, "patrol_jeep", T(30), T(30))
    w.board(j2, w.spawn_unit(0, "soldier", T(31), T(30)))
    assert not w.can_load(j2, w.spawn_unit(0, "mortar_team", T(32), T(30)))


def test_mortar_jeep_needs_depot_and_a_team_in_both_seats():
    w = arena()
    j, p = jeep_with(w)
    run(w, 0.2)
    assert not j.mortar_active and [x.id for x in j.weapons] == ["jeep_mg"]
    dep = depot(w)
    run(w, 0.2)
    assert j.mortar_active and [x.id for x in j.weapons] == ["mortar_grenade"]
    assert j.display_name == "Mortar Jeep"
    w.kill(dep)
    run(w, 0.2)
    assert not j.mortar_active and [x.id for x in j.weapons] == ["jeep_mg"]
    assert j.passengers == [p]
    # one soldier + one medic is no mortar crew
    w2 = arena()
    depot(w2)
    j2 = w2.spawn_unit(0, "patrol_jeep", T(20), T(20))
    w2.board(j2, w2.spawn_unit(0, "soldier", T(21), T(20)))
    run(w2, 0.2)
    assert not j2.mortar_active


def test_mortar_jeep_fires_without_fortifying_and_scatters():
    w = arena()
    depot(w)
    j, _ = jeep_with(w)
    foe = w.spawn_unit(1, "soldier", j.x + 6 * TILE, j.y)
    foe.hold_fire = True
    foe.hp = foe.max_hp = 4000
    assert j.fortify_state == ""
    wd = data.WEAPONS["mortar_grenade"]
    run(w, 0.2)
    for _ in range(20):
        w.projectiles.clear()
        w.fire(j, wd, foe)
        pr = w.projectiles[-1]
        assert math.hypot(pr.tx - foe.x, pr.ty - foe.y) <= 0.5 * TILE + 1e-6
    run(w, 8.0)
    assert foe.hp < 4000
    near = w.spawn_unit(1, "bulldozer", j.x + TILE, j.y + TILE)
    assert j.min_range_vs(near) == 3 * TILE
    heli = w.spawn_unit(1, "light_heli", j.x + 4 * TILE, j.y)
    assert not j.can_attack(heli)


def test_mortar_jeep_special_force_range_and_save_load():
    w = arena()
    depot(w)
    j, _ = jeep_with(w)
    run(w, 0.2)
    foe = w.spawn_unit(1, "soldier", j.x + 8 * TILE, j.y)
    r0 = j.range_vs(foe)
    research(w, 0, "special_forces")
    assert math.isclose(j.range_vs(foe) / r0, 1.1)
    assert j.upgrade_speed == 1.0
    from wasteland.entities import Unit
    j2 = Unit.from_dict(j.to_dict())
    assert j2.mortar_active and [x.id for x in j2.weapons] == ["mortar_grenade"]
    assert [p.role for p in j2.passengers] == ["mortar_team"]


def test_mortar_team_leaves_the_jeep_normally():
    w = arena()
    depot(w)
    j, p = jeep_with(w)
    run(w, 0.2)
    w.cmd_unload_here([j.id])
    run(w, 0.2)
    assert not j.passengers and p.id in w.entities and not j.mortar_active
