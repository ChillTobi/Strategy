"""Coalition IFV: medium armour, machine cannon + 4 s anti-air / anti-armour rocket, 5 infantry."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from tests.test_v3_air import arena, enemy_alive, run, T


def test_ifv_stats_and_availability():
    d = data.unit_def("coalition", "ifv")
    assert d.armor == "medium" and d.troop_capacity == 5 and d.ground_transport
    assert d.produced_at == ("vehicle_factory",) and d.prereqs == ()
    assert d.weapons == ("ifv_cannon", "ifv_rocket")
    rocket = data.WEAPONS["ifv_rocket"]
    # anti-air only, short range, not precise (section 24)
    assert rocket.cooldown == 4.0 and rocket.targets_air and rocket.targets_ground and rocket.spares_infantry
    assert rocket.range < 7.0 and rocket.hit_chance < 1.0
    assert data.unit_available("coalition", "ifv")
    assert not data.unit_available("raiders", "ifv")
    assert "ifv" in data.UNIT_ROLES


def test_ifv_carries_five_and_refuses_the_sixth():
    w = arena()
    enemy_alive(w)
    ifv = w.spawn_unit(0, "ifv", T(20), T(20))
    inf = [w.spawn_unit(0, "soldier", T(20) + 6 * i, T(24)) for i in range(6)]
    assert w.cmd_board([u.id for u in inf], ifv.id) == 5
    run(w, 25.0)
    assert len(ifv.passengers) == 5


def test_ifv_rocket_hits_a_helicopter():
    w = arena()
    enemy_alive(w)
    ifv = w.spawn_unit(0, "ifv", T(20), T(20))
    heli = w.spawn_unit(1, "light_heli", T(24), T(20))
    run(w, 6.0)
    assert heli.hp < heli.max_hp


def test_the_coalition_factory_builds_the_ifv_and_the_raiders_do_not():
    assert "ifv" in data.building_def("coalition", "vehicle_factory").produces
    assert "ifv" not in data.building_def("raiders", "vehicle_factory").produces
