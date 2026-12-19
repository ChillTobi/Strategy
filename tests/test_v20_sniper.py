"""Sniper: shot gap (a quick second shot reveals it) and its range ring."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from tests.test_v3_air import arena, enemy_alive, run, T


def test_sniper_stealth_def_has_a_five_second_shot_gap():
    sd = data.unit_def("coalition", "sniper").stealth
    assert sd.shot_gap == 5.0


def test_a_sniper_that_waits_five_seconds_stays_hidden_and_a_quick_shot_reveals():
    w = arena()
    enemy_alive(w)
    sn = w.spawn_unit(0, "sniper", T(10), T(20))
    run(w, 2.0)
    assert sn.hidden
    sn.shot_fired(w)                       # first shot after a long rest: still hidden
    assert sn.hidden
    run(w, 5.5)
    sn.shot_fired(w)                       # 5.5 s later: still hidden
    assert sn.hidden
    run(w, 3.0)
    sn.shot_fired(w)                       # only 3 s after the last one: revealed
    assert not sn.hidden and sn.reveal_t > 0.0


def test_a_designated_unit_is_seen_in_the_fog_while_in_range():
    w = arena()
    enemy_alive(w)
    w.fog_of_war = True
    sn = w.spawn_unit(0, "sniper", T(10), T(20))
    foe = w.spawn_unit(1, "soldier", T(10), T(28))
    w.players[0].visible[:] = bytearray([1] * len(w.players[0].visible))
    assert w.cmd_designate(sn.id, foe.id)
    w.players[0].visible[:] = bytearray(len(w.players[0].visible))      # the fog closes
    assert w.is_visible_to(foe, 0)                                       # still reconned
    other = w.spawn_unit(1, "soldier", T(14), T(28))
    assert not w.is_visible_to(other, 0)


def test_the_missile_mark_stays_three_seconds_after_the_impact():
    from tests.test_v4_factions import missile_base
    w, lau = missile_base()
    w.players[0].oil = 20000.0
    assert w.cmd_buy_missile(lau.id)
    lau.missile_state, lau.missile_progress = "ready", 1.0
    tx, ty = T(30), T(30)
    for u in list(w.entities.values()):
        pass
    w.players[0].visible[:] = bytearray([1] * len(w.players[0].visible))
    assert w.cmd_launch_missile(lau.id, tx, ty)
    marks = w.missile_marks(0)
    assert len(marks) == 1 and marks[0]["flying"]
    t0 = w.time
    while w.missiles_in_flight(0) and w.time - t0 < 120:
        w.update(1 / 30)
    assert not w.missiles_in_flight(0)
    marks = w.missile_marks(0)
    assert len(marks) == 1 and not marks[0]["flying"] and 2.5 < marks[0]["left"] <= 3.0
    t1 = w.time
    while w.time - t1 < 3.2:
        w.update(1 / 30)
    assert w.missile_marks(0) == []
