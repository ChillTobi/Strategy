"""Aircraft can be designated; the Longbow shoots designated targets in both modes
(fortified also ground units); ships' long shells reach only +50 % at a mark."""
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


def _heli(w, x, y):
    h = w.spawn_unit(1, "light_heli", x, y)
    h.hold_fire = True
    return h


def test_a_sniper_can_designate_an_aircraft():
    w = arena()
    sn = w.spawn_unit(0, "sniper", T(20), T(20))
    h = _heli(w, T(24), T(20))
    ok, why = w.can_designate(sn.id, h.id)
    assert ok, why
    assert w.cmd_designate(sn.id, h.id)
    assert w.is_designated(h.id, 0)


def test_longbow_mobile_hits_only_a_designated_aircraft():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    sn = w.spawn_unit(0, "sniper", T(22), T(22))
    h = _heli(w, T(20) + 5 * TILE, T(20))
    assert not t.can_attack(h)
    assert w.cmd_designate(sn.id, h.id)
    assert t.can_attack(h) and t.range_vs(h) > 0
    assert any(t.weapon_hits(x, h) for x in t.weapons)
    foe = w.spawn_unit(1, "heavy", T(20) + 5 * TILE, T(24))       # a plain ground target
    assert t.can_attack(foe)


def test_fortified_longbow_hits_a_designated_ground_unit_only():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    w.cmd_fortify([t.id], True)
    run(w, 3.5)
    assert t.fortified
    sn = w.spawn_unit(0, "sniper", T(22), T(22))
    foe = w.spawn_unit(1, "heavy", t.x + 6 * TILE, t.y)
    foe.hold_fire = True
    assert not t.can_attack(foe)
    hp = foe.hp
    run(w, 6.0)
    assert foe.hp == hp                                  # undesignated: still no ground fire
    assert w.cmd_designate(sn.id, foe.id)
    assert t.can_attack(foe)
    run(w, 10.0)
    assert foe.hp < hp                                   # designated: the rocket hits
    # air targets still work fortified
    h = _heli(w, t.x + 4 * TILE, t.y)
    assert t.can_attack(h)


def test_designated_only_weapons_do_not_change_the_longbows_normal_stats():
    w = arena()
    t = w.spawn_unit(0, "rocket_truck", T(20), T(20))
    assert t.ground_range() == data.WEAPONS["tank_rocket"].range_px * t.range_mult
    w.cmd_fortify([t.id], True)
    run(w, 3.5)
    assert t.fortified and t.ground_range() == 0.0        # no free ground fire while fortified
    assert not w.marks_artillery(t) if hasattr(w, "marks_artillery") else True


def test_ship_long_shells_reach_only_150_percent_at_a_mark():
    w = arena()
    corvette = data.unit_def("coalition", "corvette")
    r1 = w._artillery_rings(0, corvette, 0.0, long_shell=False)[1]
    r2 = w._artillery_rings(0, corvette, 0.0, long_shell=True)[1]
    assert abs(r2 / r1 - data.SHIP_LONG_MARK_RANGE) < 1e-6
    truck = data.unit_def("coalition", "cannon_truck")
    a1 = w._artillery_rings(0, truck, 0.0, long_shell=False)[1]
    a2 = w._artillery_rings(0, truck, 0.0, long_shell=True)[1]
    assert abs(a2 / a1 - data.SHELL_LONG_MARK_RANGE) < 1e-6
