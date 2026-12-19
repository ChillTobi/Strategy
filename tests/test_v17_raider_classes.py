"""Raiders' armour classes (Scrap Crawler, Guzzler, Barrel Slinger) and the Torcher's flame immunity."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from wasteland.settings import TILE
from tests.test_v3_air import arena, enemy_alive, run, T


def test_raider_armour_classes():
    assert data.unit_def("raiders", "heavy").armor == "medium"       # Scrap Crawler
    assert data.unit_def("raiders", "harvester").armor == "medium"   # Guzzler
    assert data.unit_def("raiders", "catapult_truck").armor == "light"  # Barrel Slinger
    assert data.unit_def("raiders", "rocket_truck").armor == "medium"   # Screamer Truck
    assert data.unit_def("raiders", "bulldozer").armor == "medium"
    # the Coalition's own units are unchanged
    assert data.unit_def("coalition", "heavy").armor == "heavy"
    assert data.unit_def("coalition", "harvester").armor == "heavy"


def test_torcher_is_immune_to_flame_and_other_units_are_not():
    assert data.unit_def("raiders", "flamethrower").immune_warheads == ("flame",)
    assert data.unit_def("coalition", "soldier").immune_warheads == ()
    w = arena()
    enemy_alive(w)
    torcher = w.spawn_unit(1, "flamethrower", T(20), T(20))
    soldier = w.spawn_unit(1, "soldier", T(20), T(20))
    assert w.warhead_factor("flame", torcher) == 0.0
    assert w.warhead_factor("flame", soldier) > 0.0
    # a burning patch on top of both: only the soldier takes damage
    w.fires.append(dict(id=999, x=T(20), y=T(20), radius=2.0, intensity=1.0,
                        until=w.time + 10.0, pid=0, source=None))
    t_hp, s_hp = torcher.hp, soldier.hp
    run(w, 2.0)
    assert torcher.hp == t_hp
    assert soldier.hp < s_hp
