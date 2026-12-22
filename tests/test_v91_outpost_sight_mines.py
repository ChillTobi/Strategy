"""section 91: the fortified Recon Outpost's sight, the sea mines' proximity fuse."""
import pytest

from test_v51_corvette_uboat_mines import _mine_world, _run, _sea, _ship
from wasteland import data
from wasteland.settings import TILE
from wasteland.world import World


def test_a_fortified_outpost_sees_20_percent_further_than_it_marks():
    w = World(11, "small")
    hq = w.buildings_of(0)[0]
    j = w.spawn_unit(0, "patrol_jeep", hq.x + 5 * TILE, hq.y + 4 * TILE)
    assert j.sight_tiles == 8
    j.outpost_active = True
    assert j.sight_tiles == 8                               # not fortified yet
    j.fortify_state = "fortified"
    assert w.mark_range_px(j) == w.designate_range(j) == pytest.approx(19.44 * TILE)
    s = w.spawn_unit(0, "sniper", j.x, j.y + TILE)
    assert w.designate_range(j) == pytest.approx(1.2 * w.designate_range(s))
    assert w.sight_px_of(j) == pytest.approx(1.2 * w.mark_range_px(j))
    w.storm_on = True                                       # the storm halves both alike
    assert w.sight_tiles_of(j) == pytest.approx(j.sight_tiles / 2)


@pytest.mark.parametrize("gap, trips", [(1.9, True), (2.2, False)])
def test_a_mine_goes_off_near_an_enemy_ship(gap, trips):
    w = _mine_world()
    a, = _sea(w, 1)
    foe = _ship(w, "u_boat", 1, *a)
    w.mines.append({"id": 1, "owner": 0, "x": foe.x - foe.radius - gap * TILE, "y": foe.y,
                    "t0": w.time - 60.0, "ship": 0, "rev": {}})
    hp = foe.hp
    w._update_mines()
    assert (not w.mines) == trips and (foe.hp < hp - 0.5 * data.MINE_DAMAGE) == trips


def test_neither_outpost_nor_sniper_finds_a_submerged_u_boat():
    w = _mine_world()
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 1, *a)
    j = w.spawn_unit(0, "patrol_jeep", sub.x + 3 * TILE, sub.y)
    j.outpost_active, j.fortify_state = True, "fortified"
    w.outposts = lambda pid, ready=False: [j]           # (no crew needed for this)
    sn = w.spawn_unit(0, "sniper", sub.x, sub.y + 3 * TILE)
    w._update_visibility() if hasattr(w, "_update_visibility") else None
    assert sub.hidden and not w.is_visible_to(sub, 0) and w.outpost_blips(0) == []
    assert not w.can_designate(sn.id, sub.id)[0] and not w.can_designate(j.id, sub.id)[0]
    sub.hidden = False                                  # surfaced: found like any other ship
    assert w.is_visible_to(sub, 0) or w.outpost_blips(0)


def test_a_surfaced_u_boat_can_be_designated_until_it_dives():
    w = _mine_world()
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 1, *a)
    sn = w.spawn_unit(0, "sniper", sub.x, sub.y + 3 * TILE)
    assert w.designate_range(sn) == pytest.approx(16.2 * TILE)
    sub.sub_state = "surf"
    _run(w, 0.3)
    assert w.cmd_designate(sn.id, sub.id)
    _run(w, 0.3)
    assert w.is_designated(sub.id, 0)
    sub.sub_state = "sub"
    _run(w, 0.3)
    assert not w.is_designated(sub.id, 0)
