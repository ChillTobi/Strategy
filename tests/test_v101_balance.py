"""Section 101: six small balance changes."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data, sound
from wasteland.settings import TILE
from tests.test_v29_rocket_tank_ammo import T, arena


def test_numbers():
    assert data.unit_def("raiders", "sand_mutant").dig.speed_mult == pytest.approx(0.12 * 1.1)
    assert data.unit_def("raiders", "flame_tank").armor == "medium"
    assert data.unit_def("raiders", "aa_jeep").armor == "light"
    assert data.WEAPONS["aa_cannon"].range == pytest.approx(7.0 * 1.1)
    assert data.WEAPONS["fire_barrel"].range == pytest.approx(11.0 * 1.1)


def test_speed_boat_gun_is_ten_percent_above_the_ifvs():
    boat, ifv = data.WEAPONS["boat_cannon"], data.WEAPONS["ifv_cannon"]
    assert data.unit_def("raiders", "speed_boat").weapons == ("boat_cannon",)
    assert (ifv.damage, ifv.range) == (12, 6.5)
    assert boat.damage == pytest.approx(ifv.damage * 1.1)
    assert boat.range == pytest.approx(ifv.range * 1.1)
    assert (boat.cooldown, boat.warhead) == (ifv.cooldown, ifv.warhead)
    assert boat.targets_air and not ifv.targets_air     # section 102: the IFV's rocket only
    assert sound._WEAPON_SOUND["boat_cannon"] == sound._WEAPON_SOUND["ifv_cannon"]


@pytest.mark.parametrize("role", ["cannon_truck", "corvette"])
def test_blast_shells_have_a_wider_blast_only_with_the_upgrade(role):
    w = arena()
    gun = w.spawn_unit(0, role, T(20), T(20))
    foe = w.spawn_unit(1, "heavy", gun.x + 5 * TILE, gun.y)
    wp = data.WEAPONS[gun.defn.weapons[0]]
    mark = {"id": 1, "x": foe.x, "y": foe.y, "radius": 32.0}
    shots = (lambda: w.fire(gun, wp, foe),                          # at a target
             lambda: w.fire_at_point(gun, wp, foe.x, foe.y),        # force attack on the ground
             lambda: w.fire_at_point(gun, wp, foe.x, foe.y, mark))  # at a sniper mark

    def splashes():
        out = []
        for shoot in shots:
            shoot()
            p = w.projectiles[-1]
            out.append(wp.splash if p.splash is None else p.splash)
        return out

    base = splashes()
    assert base[:2] == [wp.splash] * 2
    w.players[0].upgrades.append("advanced_shells")
    assert splashes() == pytest.approx([b * 1.1 for b in base])
    gun.shell = "long"
    assert splashes() == [0.0] * 3
