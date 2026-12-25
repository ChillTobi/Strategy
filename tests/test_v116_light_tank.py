"""Section 116: the Rust Raiders' light tank with its explosive autocannon."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from tests.test_v3_air import arena, T, run, run_until


def raiders():
    w = arena()
    w.players[1].faction = "raiders"
    return w


def test_definition():
    d = data.unit_def("raiders", "light_tank")
    assert d.available and d.armor == "medium" and d.crushes
    assert not data.unit_def("coalition", "light_tank").available
    assert "light_tank" in data.building_def("raiders", "vehicle_factory").produces
    assert "light_tank" not in data.building_def("coalition", "vehicle_factory").produces
    g, ifv = data.WEAPONS["shell_cannon"], data.WEAPONS["ifv_cannon"]
    assert g.range_px == ifv.range_px
    assert g.projectile == "shell" and not g.homing and g.splash > 0 and not g.targets_air


def test_the_shells_burst_among_a_group():
    w = raiders()
    t = w.spawn_unit(1, "light_tank", T(20), T(20))
    men = [w.spawn_unit(0, "medic", T(25), T(20) + 12 * i) for i in range(2)]
    for m in men:
        m.weapons, m.cooldowns, m.hp, m.max_hp = [], [], 9999.0, 9999.0
    w.cmd_attack([t.id], men[0].id)
    assert run_until(w, lambda: all(m.hp < 9999.0 for m in men), 6)


def test_it_does_not_shoot_at_aircraft():
    w = raiders()
    t = w.spawn_unit(1, "light_tank", T(20), T(20))
    h = w.spawn_unit(0, "light_heli", T(23), T(20))
    assert not t.can_attack(h)


def test_uranium_ammunition_helps_it():
    w = raiders()
    t = w.spawn_unit(1, "light_tank", T(20), T(20))
    before = t.damage_for(t.weapons[0])
    w.complete_research(1, "uranium_ammo")
    assert abs(t.damage_for(t.weapons[0]) / before - 1.1) < 1e-6


def test_the_effects_muzzle_is_the_models():
    from wasteland import effects, models
    um = models.unit_model("raiders", "light_tank")
    assert effects._MUZZLE["shell_cannon"][:2] == um.muzzle
