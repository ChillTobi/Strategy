"""Section 38: the Bastion Tank has one infantry seat: a gunner, or an engineer who repairs it."""
from wasteland import data
from wasteland.mapgen import DIRT
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def arena():
    w = World(11, "small", human_faction="coalition", fog_of_war=False, _empty=True)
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


def tank_with(w, role, x=20, y=20):
    t = w.spawn_unit(0, "heavy", T(x), T(y))
    p = w.spawn_unit(0, role, T(x + 1), T(y))
    w.board(t, p)
    return t, p


def test_only_the_coalition_bastion_has_a_seat():
    assert data.unit_def("coalition", "heavy").troop_capacity == 1
    assert data.unit_def("coalition", "heavy").crew_seat
    assert data.unit_def("raiders", "heavy").troop_capacity == 0


def test_only_one_infantry_fits():
    w = arena()
    t, _ = tank_with(w, "soldier")
    other = w.spawn_unit(0, "soldier", T(21), T(22))
    assert not w.can_load(t, other)
    assert t.cargo_room == 0


def test_a_soldier_shoots_out_of_the_tank():
    w = arena()
    t, p = tank_with(w, "soldier")
    t.hold_fire = False
    foe = w.spawn_unit(1, "bulldozer", t.x + 3 * TILE, t.y)
    hp0 = foe.hp
    run(w, 4.0)
    assert foe.hp < hp0


def test_tank_holding_fire_keeps_the_rider_quiet():
    w = arena()
    t, p = tank_with(w, "soldier")
    t.hold_fire = True
    foe = w.spawn_unit(1, "bulldozer", t.x + 3 * TILE, t.y)
    foe.hold_fire = True
    hp0 = foe.hp
    t.weapons = []
    run(w, 4.0)
    assert foe.hp == hp0


def test_an_engineer_repairs_the_tank():
    w = arena()
    t, p = tank_with(w, "engineer")
    t.hp = t.max_hp * 0.5
    run(w, 10.0)
    assert t.hp > t.max_hp * 0.5 + 40
    t.hp = t.max_hp - 1
    run(w, 3.0)
    assert t.hp <= t.max_hp


def test_a_medic_gives_no_benefit():
    w = arena()
    t, p = tank_with(w, "medic")
    t.hp = t.max_hp * 0.5
    foe = w.spawn_unit(1, "bulldozer", t.x + 3 * TILE, t.y)
    foe.hold_fire = True
    t.hold_fire = False
    t.weapons = []
    hp0, fhp = t.hp, foe.hp
    run(w, 6.0)
    assert t.hp == hp0 and foe.hp == fhp


def test_engineer_right_click_boards_a_damaged_tank_with_a_free_seat():
    w = arena()
    t = w.spawn_unit(0, "heavy", T(20), T(20))
    t.hp = t.max_hp * 0.5
    e = w.spawn_unit(0, "engineer", T(23), T(20))
    plan = w._smart_plan([e], t, t.x, t.y)
    assert e in plan.get("board", []) and e not in plan.get("field_repair", [])
    w.cmd_smart([e.id], t.x, t.y)
    run(w, 8.0)
    assert len(t.passengers) == 1
    t.hp = t.max_hp * 0.5
    e2 = w.spawn_unit(0, "engineer", T(24), T(22))          # the seat is taken: repair from outside
    plan2 = w._smart_plan([e2], t, t.x, t.y)
    assert e2 in plan2.get("field_repair", [])
