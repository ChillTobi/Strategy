"""AUTO DESIGNATE: snipers and fortified Recon Outposts pick a designation target
by themselves (right-click on the DESIGNATE button toggles it)."""
import json

from wasteland import data
from wasteland.settings import SIM_DT, TILE
from tests.test_v28_outpost import arena, fortify, outpost, run, T


def test_an_idle_sniper_designates_the_most_valuable_enemy_in_reach():
    w = arena()
    sn = w.spawn_unit(0, "sniper", T(20), T(20))
    sn.fire_on_sight = False                             # (it would shoot the soldier dead)
    cheap = w.spawn_unit(1, "soldier", T(20), T(26))
    rich = w.spawn_unit(1, "heavy", T(23), T(26))
    for e in (cheap, rich):
        e.hold_fire = True
    run(w, 3)
    assert not w.is_designated(rich.id, 0)               # off by default
    assert w.cmd_auto_designate([sn.id], True) == 1
    assert w.ability_state(sn.id)["designate"]["auto"]
    run(w, 2)
    assert w.is_designated(rich.id, 0) and not w.is_designated(cheap.id, 0)
    assert sn.order == "designate" and sn.designate_auto
    # the target leaves the reach: the designation is dropped, the sniper does not chase
    x0, y0 = sn.x, sn.y
    rich.x, rich.y = T(58), T(10)
    run(w, 2)
    assert not w.is_designated(rich.id, 0) and (sn.x, sn.y) == (x0, y0)
    assert w.is_designated(cheap.id, 0)                  # and picks the next one


def test_off_again_and_manual_designations_still_follow():
    w = arena()
    sn = w.spawn_unit(0, "sniper", T(20), T(20))
    foe = w.spawn_unit(1, "heavy", T(20), T(27))
    foe.hold_fire = True
    w.cmd_auto_designate([sn.id], True)
    run(w, 2)
    assert w.is_designated(foe.id, 0)
    assert w.cmd_auto_designate([sn.id], False) == 1
    assert not w.is_designated(foe.id, 0) and sn.order == "idle"
    run(w, 3)
    assert not w.is_designated(foe.id, 0)
    assert w.cmd_designate(sn.id, foe.id) and not sn.designate_auto     # manual: follows


def test_a_sniper_with_a_mark_does_not_auto_designate():
    w = arena()
    sn = w.spawn_unit(0, "sniper", T(20), T(20))
    foe = w.spawn_unit(1, "heavy", T(20), T(27))
    foe.hold_fire = True
    assert w.cmd_mark(sn.id, T(24), T(24)) in (True, 1)
    w.cmd_auto_designate([sn.id], True)
    run(w, 3)
    assert not w.is_designated(foe.id, 0) and w.mark_of(sn.id) is not None


def test_a_fortified_recon_outpost_auto_designates_and_stays():
    w = arena()
    j = outpost(w)
    foe = w.spawn_unit(1, "heavy", T(20), T(32))
    foe.hold_fire = True
    assert w.cmd_auto_designate([j.id], True) == 1
    run(w, 1)
    assert not w.is_designated(foe.id, 0)               # not fortified yet
    fortify(w, j)
    run(w, 2)
    assert w.is_designated(foe.id, 0)
    x0, y0 = j.x, j.y
    foe.x, foe.y = T(58), T(58)
    run(w, 1)
    assert not w.is_designated(foe.id, 0) and (j.x, j.y) == (x0, y0)


def test_non_designators_cannot_switch_it_and_it_is_saved():
    w = arena()
    sol = w.spawn_unit(0, "soldier", T(20), T(20))
    assert w.cmd_auto_designate([sol.id], True) == 0
    sn = w.spawn_unit(0, "sniper", T(20), T(20))
    w.cmd_auto_designate([sn.id], True)
    d = sn.to_dict()
    from wasteland.entities import Unit
    u = Unit.from_dict(json.loads(json.dumps(d)))
    assert u.auto_designate is True and u.designate_auto is False
    old = dict(d)
    old.pop("auto_designate"), old.pop("designate_auto")
    u2 = Unit.from_dict(old)
    assert u2.auto_designate is False
