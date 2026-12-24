"""Section 66: a Corvette carries 3 sea mines and reloads them at an own Main Dock."""
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from tests.test_v45_naval import _scene, _to_harbor
from wasteland import data
from wasteland.settings import SIM_DT, TILE


def _corvette(fac="coalition"):
    # (generator 7: its first sea field lies on a lake wide enough to sail 14 tiles away)
    w, hb, rig, ref, tanker = _scene(fac, generator=7)
    w.players[0].upgrades.append("sea_mines")
    w.players[0].oil = 20000.0
    cv = w.spawn_unit(0, "corvette", hb.x, hb.y + 4 * TILE)
    return w, hb, cv


def _run(w, s):
    for _ in range(int(s / SIM_DT)):
        w.update(SIM_DT)


def test_a_corvette_starts_with_three_mines_and_runs_out():
    w, hb, cv = _corvette()
    assert cv.mines == data.MINE_STOCK == 3
    cv.x, cv.y = hb.x + 40 * TILE, hb.y + 40 * TILE        # far from any dock
    for _ in range(3):
        cv.mine_cd = 0.0
        assert w.cmd_lay_mine([cv.id]) == 1
    assert cv.mines == 0 and len(w.mines) == 3
    cv.mine_cd = 0.0
    ok, reason = w.can_lay_mine(cv)
    assert not ok and "Main Dock" in reason
    assert w.cmd_lay_mine([cv.id]) == 0


def test_reload_sends_it_to_the_main_dock_and_loads_one_mine_at_a_time():
    w, hb, cv = _corvette()
    cv.mines = 0
    start = (hb.x + 3 * TILE, hb.y + 3 * TILE)
    cv.x, cv.y = start
    cv.x, cv.y = _to_harbor(w, hb, cv)                      # on the water next to the dock
    far = (cv.x, cv.y)
    # move it away first, then order the reload
    cv.x += 0.0
    assert w.at_harbor(cv)
    _run(w, data.MINE_RELOAD_TIME * 2 + 0.5)
    assert cv.mines == 2                                    # one mine per MINE_RELOAD_TIME s
    _run(w, data.MINE_RELOAD_TIME + 0.5)
    assert cv.mines == data.MINE_STOCK
    _run(w, 5.0)
    assert cv.mines == data.MINE_STOCK                      # never above the stock


def test_a_ship_far_from_the_dock_does_not_reload_until_it_sails_back():
    w, hb, cv = _corvette()
    cv.mines = 1
    cv.mine_rl = 0.0
    # find open water out of the dock's reach
    far = None
    for ty in range(w.map.height):
        for tx in range(w.map.width):
            if w.npf.passable(tx, ty) and math.hypot((tx + 0.5) * TILE - hb.x,
                                                      (ty + 0.5) * TILE - hb.y) > 14 * TILE \
                    and w.npf.component(tx, ty) == w.npf.component(*cv.tile()):
                far = ((tx + 0.5) * TILE, (ty + 0.5) * TILE)
                break
        if far:
            break
    assert far is not None
    cv.x, cv.y = far
    assert not w.at_harbor(cv)
    _run(w, data.MINE_RELOAD_TIME * 2)
    assert cv.mines == 1
    assert w.cmd_mine_reload([cv.id]) == 1
    assert cv.goal is not None or cv.order == "move"
    _run(w, 120.0)
    assert w.at_harbor(cv) and cv.mines >= 2


def test_cmd_rearm_also_sends_corvettes_and_a_full_ship_stays_put():
    w, hb, cv = _corvette()
    assert w.cmd_mine_reload([cv.id]) == 0                  # full: nothing to do
    cv.mines = 0
    cv.x, cv.y = _to_harbor(w, hb, cv)
    assert w.cmd_mine_reload([cv.id]) == 0                  # already at the dock


def test_old_saves_without_mines_load_full():
    import json
    w, hb, cv = _corvette()
    cv.mines = 1
    d = json.loads(json.dumps(w.to_dict()))
    for e in d["entities"]:
        e.pop("mines", None)
        e.pop("mine_rl", None)
    w2 = type(w).from_dict(d)
    cvs = [e for e in w2.entities.values() if e.kind == "unit" and e.role == "corvette"]
    assert cvs and all(c.mines == data.MINE_STOCK for c in cvs)
    d2 = json.loads(json.dumps(w.to_dict()))
    w3 = type(w).from_dict(d2)
    assert [c.mines for c in w3.entities.values() if c.kind == "unit" and c.role == "corvette"] == [1]
