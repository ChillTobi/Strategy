"""Buggy / Patrol Jeep vs air, their speeds, and the Coalition without a flak truck."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from tests.test_v3_air import arena, enemy_alive, run, T


def test_buggy_and_patrol_jeep_machine_guns_shoot_aircraft():
    for faction, role in (("raiders", "buggy"), ("coalition", "patrol_jeep")):
        d = data.unit_def(faction, role)
        assert d.weapons and any(data.WEAPONS[w].targets_air for w in d.weapons)
    w = arena()
    enemy_alive(w)
    jeep = w.spawn_unit(0, "patrol_jeep", T(20), T(20))
    hawk = w.spawn_unit(1, "light_heli", T(22), T(20))
    run(w, 3.0)
    assert hawk.hp < hawk.max_hp and jeep.target_id == hawk.id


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
