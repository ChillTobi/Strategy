"""Section 118: the Bastion Tank rams light vehicles and fires a roof machine gun at its own targets and lays smoke."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from wasteland.world import World
from tests.test_v3_air import arena, T, run, run_until


def world():
    w = arena()
    w.players[1].faction = "raiders"
    return w


def quiet(u, hp=None):
    u.weapons, u.cooldowns = [], []
    if hp:
        u.hp = u.max_hp = float(hp)
    return u


def test_only_the_bastion_has_them():
    b, s = data.unit_def("coalition", "heavy"), data.unit_def("raiders", "heavy")
    assert b.ram_light > 0 and b.smoke.miss == pytest.approx(0.4)
    assert s.ram_light == 0 and s.smoke is None


@pytest.mark.parametrize("role", ["buggy", "aa_jeep", "catapult_truck"])
def test_it_rams_light_vehicles_in_its_way(role):
    w = world()
    t = quiet(w.spawn_unit(0, "heavy", T(20), T(20)))
    v = quiet(w.spawn_unit(1, role, T(23), T(20)))
    w.cmd_move([t.id], T(30), T(20))
    assert run_until(w, lambda: not v.alive, 14)
    assert t.hp == t.max_hp


def test_it_does_not_ram_heavier_or_own_vehicles_or_when_standing():
    w = world()
    t = quiet(w.spawn_unit(0, "heavy", T(20), T(20)))
    v = quiet(w.spawn_unit(1, "light_tank", T(23), T(20)))
    own = quiet(w.spawn_unit(0, "patrol_jeep", T(26), T(20)))
    w.cmd_move([t.id], T(30), T(20))
    run(w, 14)
    assert v.hp == v.max_hp and own.hp == own.max_hp
    b = quiet(w.spawn_unit(1, "buggy", t.x + 26, t.y))
    run(w, 3)
    assert b.hp == b.max_hp


def hits(smoke, n=300, air=False, inside="target"):
    w = world()
    t = quiet(w.spawn_unit(0, "heavy", T(20), T(20)), 1e6)
    foe = w.spawn_unit(1, "light_heli" if air else "soldier", T(24), T(20))
    if smoke:
        assert w.cmd_smoke([t.id]) == 1
        if inside == "shooter":
            w.smokes[0]["x"], w.smokes[0]["y"] = foe.x + T(2) - 16, foe.y
    wp = data.WEAPONS["rifle"]
    for _ in range(n):
        w.fire(foe, wp, t)
    ps = list(w.projectiles)
    return sum(p.target_id == t.id for p in ps) / len(ps)


def test_smoke_spoils_forty_percent_of_the_enemy_shots():
    assert hits(False) == 1.0
    assert hits(True) == pytest.approx(0.6, abs=0.08)
    assert hits(True, air=True) == pytest.approx(0.6, abs=0.08)
    assert hits(True, inside="shooter") == pytest.approx(0.6, abs=0.08)


def test_missed_shots_do_no_damage():
    w = world()
    t = quiet(w.spawn_unit(0, "heavy", T(20), T(20)), 1e6)
    foe = w.spawn_unit(1, "soldier", T(23), T(20))
    w.cmd_smoke([t.id])
    w.smokes[0]["miss"] = 1.0
    w.cmd_attack([foe.id], t.id)
    run(w, 5)
    assert t.hp == t.max_hp


def test_the_own_side_shoots_and_sees_through_it():
    w = world()
    t = w.spawn_unit(0, "heavy", T(20), T(20))
    foe = quiet(w.spawn_unit(1, "soldier", T(21), T(20)), 1e6)
    before = foe.sight_tiles
    w.cmd_smoke([t.id])
    run(w, 0.1)
    assert foe.sight_tiles == pytest.approx(before / 2) and t.smoked == 1.0
    w.projectiles.clear()
    for _ in range(50):
        w.fire(t, data.WEAPONS["rifle"], foe)
    assert all(p.target_id == foe.id for p in w.projectiles)


def test_duration_reload_and_save():
    w = world()
    t = quiet(w.spawn_unit(0, "heavy", T(20), T(20)))
    foe = quiet(w.spawn_unit(1, "soldier", T(21), T(20)), 1e6)
    assert w.cmd_smoke([t.id]) == 1 and w.cmd_smoke([t.id]) == 0
    run(w, 1)
    w2 = World.from_dict(w.to_dict())
    assert w2.smokes == w.smokes and w2.get(t.id).smoke_cd == t.smoke_cd
    run(w, data.SmokeDef().duration)
    assert not w.smokes and foe.smoked == 1.0
    assert not w.can_smoke(t)[0]
    run(w, data.SmokeDef().reload - data.SmokeDef().duration)
    assert w.can_smoke(t)[0]


def shots(w, secs):
    out = set()
    for _ in range(int(secs * 30)):
        w.update(1 / 30)
        for e in w.drain_events():
            if e["type"] == "shot":
                near = min((u for u in w.entities.values() if u.owner == 1),
                           key=lambda u: abs(u.x - e["tx"]) + abs(u.y - e["ty"]))
                out.add((e["weapon"], near.role))
    return out


def test_the_machine_gun_fires_at_infantry_while_the_cannon_fights_a_tank():
    w = world()
    t = w.spawn_unit(0, "heavy", T(20), T(20))
    tank = quiet(w.spawn_unit(1, "light_tank", T(26), T(20)), 1e6)
    quiet(w.spawn_unit(1, "soldier", T(20), T(24)), 1e6)
    w.cmd_attack([t.id], tank.id)
    assert shots(w, 6) == {("heavy_cannon", "light_tank"), ("bastion_mg", "soldier")}


def test_both_guns_fire_at_a_light_vehicle_and_only_the_cannon_at_a_tank():
    for role, n in (("buggy", 2), ("light_tank", 1)):
        w = world()
        t = w.spawn_unit(0, "heavy", T(20), T(20))
        v = quiet(w.spawn_unit(1, role, T(23), T(20)), 1e6)
        w.cmd_attack([t.id], v.id)
        assert len(shots(w, 6)) == n


def test_stop_firing_silences_the_machine_gun():
    w = world()
    t = w.spawn_unit(0, "heavy", T(20), T(20))
    quiet(w.spawn_unit(1, "soldier", T(23), T(20)), 1e6)
    w.cmd_hold_fire([t.id], True)
    run(w, 1)
    w.drain_events()
    assert not shots(w, 3)
