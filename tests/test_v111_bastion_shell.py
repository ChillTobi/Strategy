"""Bastion Tank: a faster shell without a blast (docs section 111)."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest

from wasteland import data
from tests.test_v3_air import arena, enemy_alive, run, T


def test_bastion_shell_hits_only_its_target_and_flies_50_percent_faster():
    wd = data.WEAPONS["heavy_cannon"]
    assert wd.splash == 0 and wd.projectile_speed == pytest.approx(460 * 1.5)
    w = arena()
    enemy_alive(w)
    tank = w.spawn_unit(0, "heavy", T(10), T(20))
    foe = w.spawn_unit(1, "harvester", T(15), T(20))
    near = w.spawn_unit(1, "medic", foe.x, foe.y + foe.defn.radius + 6)
    near.weapons, near.cooldowns = [], []
    hp, hp_near = foe.hp, near.hp
    w.fire(tank, wd, foe)
    tank.cooldowns = [30.0] * len(tank.cooldowns)
    assert w.projectiles[0].speed == pytest.approx(690)
    run(w, 1.0)
    assert foe.hp < hp and near.hp == hp_near
