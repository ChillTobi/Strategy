"""section 92: infantry costs, the Atlas' 10 seats, infantry cannot be designated."""
from test_v51_corvette_uboat_mines import _run
from wasteland import data
from wasteland.settings import TILE
from wasteland.world import DESIGNATE_TARGET_REASON, World


def test_costs_and_atlas_seats():
    cost = {r: data.unit_def("coalition", r).cost for r in ("rocket_soldier", "mortar_team", "engineer")}
    assert cost == {"rocket_soldier": 200, "mortar_team": 250, "engineer": 250}
    atlas = data.unit_def("coalition", "heavy_heli")
    assert atlas.troop_capacity == 10 and "10 infantry" in atlas.description


def test_ten_soldiers_board_the_atlas():
    w = World(11, "small", fog_of_war=False)
    hq = w.buildings_of(0)[0]
    a = w.spawn_unit(0, "heavy_heli", hq.x + 6 * TILE, hq.y)
    a.heli_mode = "transport"
    men = [w.spawn_unit(0, "soldier", a.x + (i % 4 - 2) * 14, a.y + 40 + i // 4 * 14) for i in range(11)]
    w.cmd_load([a.id], [m.id for m in men])
    _run(w, 40)
    assert len(a.passengers) == 10


def test_infantry_cannot_be_designated():
    w = World(11, "small", fog_of_war=False)
    hq = w.buildings_of(0)[0]
    sn = w.spawn_unit(0, "sniper", hq.x + 5 * TILE, hq.y)
    man = w.spawn_unit(1, "engineer", sn.x + 4 * TILE, sn.y)
    assert w.can_designate(sn.id, man.id) == (False, DESIGNATE_TARGET_REASON)
    assert not w.try_auto_designate(sn)
    car = w.spawn_unit(1, "buggy", sn.x + 5 * TILE, sn.y)
    assert w.can_designate(sn.id, car.id)[0] and w.try_auto_designate(sn)
