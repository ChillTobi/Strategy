"""Unguided cannon shells, invisible scanner boxes, sniper mark OR designation."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from wasteland.settings import TILE
from tests.test_v3_air import arena, enemy_alive, run, T


def test_cannon_weapons_are_unguided_with_a_blast():
    for wid in ("truck_cannon", "tower_cannon"):
        w = data.WEAPONS[wid]
        assert not w.homing and w.splash > 0
    assert not data.WEAPONS["heavy_cannon"].homing          # (no blast since section 111)
    assert data.WEAPONS["truck_cannon"].splash > data.WEAPONS["tower_cannon"].splash


def test_shell_misses_a_target_that_drives_away_but_hits_a_standing_one():
    w = arena()
    enemy_alive(w)
    tank = w.spawn_unit(0, "heavy", T(10), T(20))
    still = w.spawn_unit(1, "heavy", T(15), T(20))
    w.cmd_attack([tank.id], still.id)
    run(w, 3.0)
    assert still.hp < still.max_hp                      # a standing target is hit

    w2 = arena()
    enemy_alive(w2)
    tank2 = w2.spawn_unit(0, "heavy", T(10), T(20))
    fast = w2.spawn_unit(1, "buggy", T(15), T(20))
    w2.fire(tank2, data.WEAPONS["heavy_cannon"], fast)  # shell aimed where it is now
    tank2.cooldowns = [30.0] * len(tank2.cooldowns)     # (no second shot meanwhile)
    fast.x += 3 * TILE                                  # ... and it is gone at impact
    hp0 = fast.hp
    run(w2, 1.0)
    assert fast.hp == hp0


def test_sniper_marks_or_designates_not_both():
    w = arena()
    enemy_alive(w)
    sn = w.spawn_unit(0, "sniper", T(10), T(20))
    foe = w.spawn_unit(1, "heavy", T(16), T(20))     # (a soldier would be shot dead)
    run(w, 0.5)
    assert w.can_designate(sn.id, foe.id)[0], w.can_designate(sn.id, foe.id)
    assert w.cmd_mark(sn.id, T(18), T(22))
    assert any(m["sniper"] == sn.id for m in w.marks)
    assert w.cmd_designate(sn.id, foe.id)
    assert sn.order == "designate"
    assert not any(m["sniper"] == sn.id for m in w.marks)      # the mark is gone
    assert w.cmd_mark(sn.id, T(18), T(22))
    assert sn.order != "designate"                             # the designation ended
