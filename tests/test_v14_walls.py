"""Walls stop direct fire; artillery, rocket trucks and catapults shoot over them."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from wasteland.settings import TILE
from tests.test_v3_air import arena, enemy_alive, run, T


def walled(role_a, role_b, a_pid=0, dist=5):
    """Shooter at tile (10,20), target `dist` tiles east, a wall column between."""
    w = arena()
    enemy_alive(w)
    a = w.spawn_unit(a_pid, role_a, T(10), T(20))
    b = w.spawn_unit(1 - a_pid, role_b, T(10 + dist), T(20))
    for y in range(17, 24):
        w.spawn_building(0, "concrete_wall", 12, y)
    return w, a, b


def test_only_lobbed_weapons_are_indirect():
    ind = {k for k, v in data.WEAPONS.items() if v.indirect}
    assert {"truck_cannon", "guided_rocket", "salvo_rocket", "fire_barrel",
            "heavy_bomb", "cruise_missile"} <= ind
    for k in ("rifle", "buggy_mg", "heavy_cannon", "rocket_launcher", "tower_cannon",
              "rocket_pods", "sniper_rifle", "flamethrower"):
        assert not data.WEAPONS[k].indirect


def test_soldier_cannot_shoot_through_a_wall():
    w, a, b = walled("soldier", "soldier", dist=4)
    assert w.find_target(a) is None
    w.cmd_attack([a.id], b.id)
    run(w, 3.0)
    assert b.hp == b.max_hp
    assert not w.wall_between(a.x, a.y, a.x, T(30), (a.id,))


def test_soldier_shoots_when_there_is_no_wall():
    w = arena()
    enemy_alive(w)
    a = w.spawn_unit(0, "soldier", T(10), T(20))
    b = w.spawn_unit(1, "soldier", T(14), T(20))
    assert w.find_target(a) is b
    w.cmd_attack([a.id], b.id)
    run(w, 3.0)
    assert b.hp < b.max_hp


def test_heavy_tank_is_blocked_but_artillery_and_rocket_truck_are_not():
    w, tank, tgt = walled("heavy", "soldier", dist=6)
    run(w, 3.0)
    assert tgt.hp == tgt.max_hp and w.find_target(tank) is None
    w2, art, tgt2 = walled("cannon_truck", "soldier", dist=6)
    assert w2.find_target(art) is tgt2
    w2.cmd_attack([art.id], tgt2.id)
    run(w2, 4.0)
    assert tgt2.hp < tgt2.max_hp
    w3, rt, tgt3 = walled("rocket_truck", "heavy", dist=6)
    assert w3.find_target(rt) is tgt3


def test_air_units_and_air_targets_ignore_walls():
    w, heli, tgt = walled("light_heli", "soldier", dist=5)
    assert w.find_target(heli) is tgt
    w2, aa, plane = walled("aa_jeep", "light_heli", dist=5)
    assert w2.find_target(aa) is plane


def test_a_destroyed_wall_opens_the_line():
    w, a, b = walled("soldier", "soldier", dist=4)
    assert w.find_target(a) is None
    for e in list(w.entities.values()):
        if getattr(e, "role", "") == "concrete_wall":
            e.hp = 0
            w.damage(e, 1, None, None)
    run(w, 0.5)
    assert w.find_target(a) is b


def test_walls_survive_save_and_load():
    w, a, b = walled("soldier", "soldier", dist=4)
    w2 = type(w).from_dict(w.to_dict())
    a2 = w2.get(a.id)
    assert w2.find_target(a2) is None
