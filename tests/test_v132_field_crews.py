"""The Coalition's Minelayer and the Raiders' Scavenger (docs/ARCHITECTURE.md section 132)."""
import json

import pytest

from test_v3_economy import T, arena, base, disarm, run, run_until
from wasteland import data
from wasteland.settings import TILE
from wasteland.world import World


def layer(w, x=20, y=20):
    return w.spawn_unit(0, "minelayer", T(x), T(y))


def lay(w, u, n=1):
    for i in range(n):
        if i:
            u.x += 2 * TILE
            run(w, 1.6)
        assert w.cmd_lay_mine([u.id]) == 1


def still(u):
    disarm(u)
    return u


def test_who_can_build_them():
    for role, own, other in (("minelayer", "coalition", "raiders"), ("scavenger", "raiders", "coalition")):
        assert data.unit_available(own, role) and not data.unit_available(other, role)
        assert role in data.building_def(own, "vehicle_factory").produces
        assert role not in data.building_def(other, "vehicle_factory").produces
    assert data.unit_def("coalition", "minelayer").cost == 800
    assert data.unit_def("raiders", "scavenger").cost == 600


@pytest.mark.parametrize("pid,role", ((0, "minelayer"), (1, "scavenger")))
def test_they_need_a_repair_station(pid, role):
    w = arena()
    base(w, pid, "power_plant", "barracks", "vehicle_factory")
    vf = next(b for b in w.buildings_of(pid) if b.role == "vehicle_factory")
    w.players[pid].oil = 5000.0
    assert not w.cmd_train(vf.id, role)
    w.spawn_building(pid, "repair_station", 40, 40)
    assert w.cmd_train(vf.id, role)


def test_six_mines_with_a_gap_and_a_pause():
    w = arena()
    u = layer(w)
    assert u.mines == 6
    lay(w, u)
    assert not w.can_lay_mine(u)[0]                     # the pause
    run(w, 1.6)
    assert "close" in w.can_lay_mine(u)[1]              # same spot
    u.x += 2 * TILE
    run(w, .1)
    lay(w, u, 5)
    assert u.mines == 0 and len(w.mines) == 6 and "RELOAD" in w.can_lay_mine(u)[1]
    m = w.mines[0]
    assert w.mine_visible_to(m, 0) and not w.mine_visible_to(m, 1)


def test_a_mine_blows_under_an_enemy_only_and_hurts_all_around():
    w = arena()
    u = layer(w)
    lay(w, u)
    run(w, 2.5)
    assert len(w.mines) == 1                            # its own layer stands on it
    u.x += 12 * TILE
    w.spawn_unit(1, "light_heli", T(20), T(20))
    run(w, 1.0)
    assert len(w.mines) == 1                            # nor does an aircraft set it off
    mate = still(w.spawn_unit(0, "heavy", T(21), T(20)))
    foe = still(w.spawn_unit(1, "buggy", T(20), T(20)))
    run(w, .2)
    assert not w.mines and not foe.alive and mate.hp < mate.max_hp


def test_a_soldier_sets_it_off_and_it_needs_time_to_arm():
    w = arena()
    u = layer(w)
    lay(w, u)
    u.x += 12 * TILE
    s = still(w.spawn_unit(1, "soldier", T(20), T(20)))
    run(w, 1.5)
    assert s.alive
    run(w, 1.0)
    assert not s.alive and not w.mines


def test_reload_at_the_repair_station_costs_oil_and_it_comes_back():
    w = arena()
    base(w, 0, "power_plant", "repair_station")
    u = layer(w, 14, 14)
    lay(w, u, 2)
    home = (u.x, u.y)
    w.players[0].oil = 1000.0
    w.cmd_rearm([u.id], back=True)
    assert u.order == "repair"
    assert run_until(w, lambda: u.mines == 6, 40)
    assert w.players[0].oil == pytest.approx(1000 - 2 * data.LAND_MINE_RELOAD_COST)
    run(w, 12)
    assert u.order == "idle" and abs(u.x - home[0]) + abs(u.y - home[1]) < 2 * TILE


def test_no_oil_no_mines_but_the_pad_is_freed():
    w = arena()
    base(w, 0, "power_plant", "repair_station")
    u = layer(w, 14, 14)
    lay(w, u)
    w.players[0].oil = 0.0
    w.cmd_rearm([u.id], back=True)
    run(w, 60)
    assert u.mines == 5 and u.order != "repair"


def test_the_detector_shows_land_mines():
    w = arena()
    hq = w.spawn_building(1, "main_building", 18, 22)
    u = layer(w)
    lay(w, u)
    assert w.cmd_detect(hq.id)
    assert w.mine_visible_to(w.mines[0], 1)


def scrap(w, role="heavy", x=26, y=20, pid=0):
    u = w.spawn_unit(pid, role, T(x), T(y))
    w.kill(u, 1 - pid)
    return w.wrecks[-1]


def test_wrecks_hold_a_fifth_of_the_price_and_burn_out():
    w = arena()
    q = scrap(w)
    assert q["oil"] == data.unit_def("coalition", "heavy").cost * .2
    w.kill(w.spawn_unit(0, "soldier", T(30), T(30)), 1)
    w.kill(w.spawn_building(0, "power_plant", 34, 30), 1)
    assert len(w.wrecks) == 1
    run(w, data.WRECK_LIFE + .5)
    assert not w.wrecks


def test_a_scavenger_strips_wrecks_and_delivers():
    w = arena()
    base(w, 1, "power_plant", "refinery")
    sc = w.spawn_unit(1, "scavenger", T(22), T(20))
    a, b = scrap(w, "ifv", 26), scrap(w, "ifv", 28, 24)
    assert w.smart_action([sc.id], a["x"], a["y"]) == "harvest"
    oil = w.players[1].oil
    w.cmd_smart([sc.id], a["x"], a["y"])
    assert sc.wreck_id == a["id"]
    assert run_until(w, lambda: not w.wrecks, 40)       # goes on with the second one
    assert sc.cargo == pytest.approx(a["max"] + b["max"], abs=2)
    assert run_until(w, lambda: sc.cargo == 0, 60)
    assert w.players[1].oil > oil + 200


def test_it_leaves_rigs_and_fields_alone_and_two_share_the_work():
    w = arena()
    base(w, 1, "refinery")
    s1 = w.spawn_unit(1, "scavenger", T(22), T(20))
    s2 = w.spawn_unit(1, "scavenger", T(22), T(21))
    for f in w.map.land_fields():
        assert w.cmd_harvest_field([s1.id], f.id) == 0
    run(w, 4)
    assert s1.order == s2.order == "idle"
    scrap(w, "heavy", 26, 20)
    scrap(w, "heavy", 28, 24)
    run(w, 3)
    assert {s1.wreck_id, s2.wreck_id} == {q["id"] for q in w.wrecks}


def test_unseen_wrecks_are_not_given_away():
    w = arena(fog=True)
    w.spawn_unit(1, "soldier", T(4), T(4))
    q = scrap(w, "heavy", 40, 40)
    assert q["seen"] == [0] or 1 not in q["seen"]
    assert w.wreck_at(q["x"], q["y"], 1) is None


def test_saved_games_go_on_the_same():
    w = World(5, "small", fog_of_war=False)     # (a real map: saves do not hold the terrain)
    hq = next(b for b in w.buildings_of(1) if b.role == "main_building")
    near = [w.pf.nearest_passable(int(hq.x // TILE) + dx, int(hq.y // TILE) + dy)
            for dx, dy in ((5, 5), (-5, 5), (5, -5))]
    p = [((x + .5) * TILE, (y + .5) * TILE) for x, y in near]
    u = w.spawn_unit(0, "minelayer", *p[0])
    w.cmd_lay_mine([u.id])
    sc = w.spawn_unit(1, "scavenger", *p[1])
    w.kill(w.spawn_unit(0, "heavy", *p[2]), 1)
    w.cmd_salvage([sc.id], w.wrecks[0]["id"])
    run(w, 1.5)
    assert sc.wreck_id is not None
    v = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert len(v.mines) == len(w.mines) and v.mines == w.mines and v.wrecks == w.wrecks
    run(w, 8)
    run(v, 8)
    assert json.dumps(w.to_dict(), sort_keys=True) == json.dumps(v.to_dict(), sort_keys=True)


@pytest.mark.parametrize("pid", (0, 1))
def test_the_ai_uses_them(pid):
    from wasteland.ai import AIController
    w = arena(size="medium")
    base(w, 0, "power_plant", "vehicle_factory", "repair_station", "refinery")
    w.spawn_building(1, "main_building", 80, 80)
    w.spawn_building(1, "refinery", 74, 80)
    ai = AIController(w, pid, "hard")
    own = w.buildings_of(pid)
    if pid == 0:
        u = layer(w, 10, 14)
        for _ in range(150):
            ai._manage_field_crews(own)
            run(w, 1)
        assert sum(1 for m in w.mines if m.get("land")) >= 7        # (it has reloaded once)
    else:
        u = w.spawn_unit(1, "scavenger", T(78), T(86))
        scrap(w, "heavy", 60, 70)
        w.wrecks[0]["seen"] = [0, 1]
        for _ in range(40):
            ai._manage_field_crews(own)
            run(w, 1)
        assert u.cargo > 0 or not w.wrecks
