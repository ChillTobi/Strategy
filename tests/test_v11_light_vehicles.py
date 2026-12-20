"""Buggy / Patrol Jeep vs air, their speeds, and the Coalition without a flak truck."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from tests.test_v3_air import arena, enemy_alive, run, T


def test_buggy_and_patrol_jeep_machine_guns_never_shoot_aircraft():
    for faction, role in (("raiders", "buggy"), ("coalition", "patrol_jeep")):
        d = data.unit_def(faction, role)
        assert d.weapons and not any(data.WEAPONS[w].targets_air for w in d.weapons)
    w = arena()
    enemy_alive(w)
    jeep = w.spawn_unit(0, "patrol_jeep", T(20), T(20))
    hawk = w.spawn_unit(1, "light_heli", T(22), T(20))
    hawk.hold_fire = True
    run(w, 3.0)
    assert hawk.hp == hawk.max_hp and jeep.target_id != hawk.id


def test_light_tower_never_shoots_aircraft_but_hits_ground():
    w = arena()
    enemy_alive(w)
    tower = w.spawn_building(0, "light_tower", 20, 20)
    hawk = w.spawn_unit(1, "light_heli", T(22), T(20))
    hawk.hold_fire = True
    run(w, 3.0)
    assert hawk.hp == hawk.max_hp
    foe = w.spawn_unit(1, "soldier", T(22), T(22))
    run(w, 3.0)
    assert foe.hp < foe.max_hp or not foe.alive


def test_scrap_crawler_cannot_fortify_but_bastion_tank_can():
    assert not data.unit_def("raiders", "heavy").can_fortify
    assert "fortify" not in data.unit_def("raiders", "heavy").abilities
    assert data.unit_def("coalition", "heavy").can_fortify


def test_buggy_is_20_percent_faster_than_the_jeep():
    buggy = data.unit_def("raiders", "buggy").speed
    jeep = data.unit_def("coalition", "patrol_jeep").speed
    assert abs(buggy / jeep - 1.2) < 0.01


def test_flak_truck_is_raiders_only():
    w = arena()
    ok, reason = w.can_produce(0, "aa_jeep") if w.players[0].faction == "coalition" \
        else w.can_produce(1, "aa_jeep")
    assert not ok and "Not available" in reason
    assert "aa_jeep" not in data.faction_units("coalition")
    assert "aa_jeep" in data.faction_units("raiders")
