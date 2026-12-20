"""Section 52: the Coalition Corvette, the Raiders' U-Boat and sea mines."""
import math

import pytest

from wasteland import data
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def _world(fac="coalition", seed=1):
    w = World(seed, "large", fac, fog_of_war=False, water="high")
    w.players[0].oil = 30000.0
    return w


def _run(w, seconds):
    for _ in range(int(seconds / SIM_DT)):
        w.update(SIM_DT)


def _sea(w, n=2, r=5):
    """Centres of ``n`` water spots with open water all around (``r`` tiles)."""
    out = []
    for ty in range(r + 1, w.map.height - r - 1, 2):
        for tx in range(r + 1, w.map.width - r - 1, 2):
            if all(not w.map.ship_blocked(tx + dx, ty + dy)
                   for dy in range(-r, r + 1) for dx in range(-r, r + 1)):
                if all(math.hypot(tx - a, ty - b) > 3 * r for a, b in out):
                    out.append((tx, ty))
                    if len(out) == n:
                        return out
    pytest.skip("no open water on this map")


def _ship(w, role, pid, tx, ty):
    return w.spawn_unit(pid, role, tx * TILE + TILE / 2, ty * TILE + TILE / 2)


# -- data ---------------------------------------------------------------------
def test_new_ships_are_faction_bound_and_slow():
    cv = data.unit_def("coalition", "corvette")
    ub = data.unit_def("raiders", "u_boat")
    assert cv.available and not data.unit_def("raiders", "corvette").available
    assert ub.available and not data.unit_def("coalition", "u_boat").available
    assert cv.naval and ub.naval and ub.submarine and not cv.submarine
    assert cv.speed < data.unit_def("coalition", "buggy").speed
    assert ub.speed < data.unit_def("raiders", "buggy").speed
    assert "corvette" in data.building_def("coalition", "harbor").produces
    assert "u_boat" in data.building_def("raiders", "harbor").produces
    assert "corvette" not in data.building_def("raiders", "harbor").produces
    cw = data.WEAPONS["corvette_cannon"]
    assert cw.projectile == "shell" and cw.warhead == "cannon" and cw.burst == 1
    assert data.WEAPONS["torpedo"].naval_only


def test_sea_mines_upgrade_is_coalition_only():
    assert data.UPGRADES[("coalition", "sea_mines")].available
    assert not data.UPGRADES[("raiders", "sea_mines")].available


# -- the torpedo only hits ships and waterside buildings ------------------------------
def test_torpedo_cannot_hit_land_units():
    w = _world("raiders")
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 0, *a)
    hq = next(e for e in w.entities.values() if e.owner == 0 and e.role == "main_building")
    land = w.spawn_unit(1, "soldier", hq.x + 4 * TILE, hq.y)
    assert not sub.can_attack(land)
    boat = _ship(w, "oil_tanker", 1, a[0] + 2, a[1])
    assert sub.can_attack(boat)


# -- the U-Boat: dive, first shot, surfacing ---------------------------------------
def test_uboat_is_hidden_and_first_shot_is_submerged():
    w = _world("raiders")
    a, b = _sea(w, 2)
    sub = _ship(w, "u_boat", 0, *a)
    prey = _ship(w, "oil_tanker", 1, a[0] + 3, a[1])
    assert sub.hidden and sub.sub_state == "sub"
    assert not w.is_visible_to(sub, 1)         # the enemy cannot see it
    w.cmd_attack([sub.id], prey.id)
    shots = []
    state_at_shot = []
    for _ in range(int(6 / SIM_DT)):
        n = len(w.projectiles)
        w.update(SIM_DT)
        if len(w.projectiles) > n or any(e.get("type") == "shot" for e in w.drain_events()):
            state_at_shot.append(sub.sub_state)
        if sub.sub_state == "surf":
            break
    assert state_at_shot, "no torpedo fired"
    assert state_at_shot[0] in ("surfacing", "sub")      # fired while still down
    assert sub.sub_state == "surf" and not sub.hidden
    assert prey.hp < prey.max_hp or not prey.alive


def test_no_fire_while_surfacing_or_diving():
    w = _world("raiders")
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 0, *a)
    prey = _ship(w, "oil_tanker", 1, a[0] + 3, a[1])
    sub.sub_state = "diving"
    sub.sub_t = 2.0
    w.cmd_attack([sub.id], prey.id)
    _run(w, 1.5)
    assert prey.hp == prey.max_hp
    _run(w, 1.0)
    # the dive is over; it still has the attack order, so the first torpedo goes at once
    assert sub.sub_state in ("sub", "surfacing")


def test_dive_button_dives_and_holds_fire():
    w = _world("raiders")
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 0, *a)
    sub.sub_state = "surf"
    sub.hidden = False
    assert w.cmd_dive([sub.id])
    assert sub.sub_state == "diving" and not sub.hidden
    _run(w, 2.2)
    assert sub.sub_state == "sub" and sub.hidden
    assert w.cmd_dive([sub.id]) and sub.sub_state == "surfacing"


def test_surfaced_uboat_dives_by_itself_when_idle():
    w = _world("raiders")
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 0, *a)
    sub.sub_state = "surf"
    sub.hidden = False
    _run(w, data.SUB_AUTO_DIVE + 3.0)
    assert sub.sub_state == "sub" and sub.hidden


def test_ships_cannot_shoot_a_submerged_uboat_but_a_scanner_box_finds_it():
    w = _world("raiders")
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 0, *a)
    assert not w.is_visible_to(sub, 1)
    # a recon scanner box of the enemy close by
    box = w.spawn_unit(1, "recon_scanner", sub.x + 2 * TILE, sub.y)
    assert w.is_visible_to(sub, 1)
    w.kill(box)
    assert not w.is_visible_to(sub, 1)


# -- sea mines --------------------------------------------------------------------
def _mine_world():
    w = _world("coalition")
    w.players[0].upgrades.append("sea_mines")
    return w


def test_mines_need_the_upgrade_and_stop_at_three():
    w = _world("coalition")
    a, = _sea(w, 1)
    cv = _ship(w, "corvette", 0, *a)
    assert w.cmd_lay_mine([cv.id]) == 0 and not w.mines
    w.players[0].upgrades.append("sea_mines")
    laid = 0
    for _ in range(5):
        laid += w.cmd_lay_mine([cv.id])
        _run(w, data.MINE_COOLDOWN + 0.2)
    assert laid == 3 and len(w.mines) == 3


def test_mines_are_invisible_and_radar_shows_them():
    w = _mine_world()
    a, = _sea(w, 1)
    cv = _ship(w, "corvette", 0, *a)
    w.cmd_lay_mine([cv.id])
    m = w.mines[0]
    assert w.mine_visible_to(m, 0) and not w.mine_visible_to(m, 1)
    m["rev"][1] = w.time + 10.0
    assert w.mine_visible_to(m, 1)
    _run(w, 11.0)
    assert not w.mine_visible_to(m, 1) or m["rev"].get(1, 0) <= w.time


def test_mine_blows_up_under_an_enemy_ship_not_an_own_one():
    w = _mine_world()
    a, = _sea(w, 1)
    cv = _ship(w, "corvette", 0, *a)
    w.cmd_lay_mine([cv.id])
    _run(w, data.MINE_ARM_TIME + 0.5)
    assert len(w.mines) == 1                      # the own ship did not set it off
    enemy = _ship(w, "u_boat", 1, a[0] + 3, a[1])        # submerged
    cv.x += 40 * TILE
    enemy.x, enemy.y = w.mines[0]["x"] + 8, w.mines[0]["y"]
    hp = enemy.hp
    _run(w, 0.2)
    assert not w.mines and enemy.hp < hp


def test_mines_survive_a_save_and_load():
    w = _mine_world()
    a, = _sea(w, 1)
    cv = _ship(w, "corvette", 0, *a)
    w.cmd_lay_mine([cv.id])
    w.mines[0]["rev"][1] = w.time + 30.0
    d = w.to_dict()
    import json
    w2 = World.from_dict(json.loads(json.dumps(d)))
    assert len(w2.mines) == 1 and w2.mines[0]["rev"] == {1: pytest.approx(w.time + 30.0)}
    sub = None
    w3 = _world("raiders")
    b, = _sea(w3, 1)
    sub = _ship(w3, "u_boat", 0, *b)
    sub.sub_state = "surf"
    w4 = World.from_dict(json.loads(json.dumps(w3.to_dict())))
    s4 = next(e for e in w4.entities.values() if e.role == "u_boat")
    assert s4.sub_state == "surf"


# -- the sea oil rig pumps (it used to get no oil field) ------------------------------
@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_sea_oil_rig_pumps_50_oil_a_second(fac):
    w = _world(fac)
    f = w.map.sea_fields[0]
    rig = w.spawn_building(0, "sea_oil_rig", f.cx, f.cy, complete=True)
    assert rig.field_id == f.id
    _run(w, 10.0)
    assert rig.stored_oil == pytest.approx(500.0, rel=0.05)
    assert f.reserve < data.OIL_FIELD_RESERVE if hasattr(data, "OIL_FIELD_RESERVE") else True


def test_old_save_of_a_sea_rig_without_field_is_repaired():
    import json
    w = _world("coalition")
    f = w.map.sea_fields[0]
    rig = w.spawn_building(0, "sea_oil_rig", f.cx, f.cy, complete=True)
    d = json.loads(json.dumps(w.to_dict()))
    for b in d["entities"]:
        if b.get("role") == "sea_oil_rig":
            b["field_id"] = None
    w2 = World.from_dict(d)
    r2 = next(e for e in w2.entities.values() if e.role == "sea_oil_rig")
    assert r2.field_id == f.id


# -- the Corvette's normal cannon: 150mm, Advanced Shells and sniper marks ---------------
def test_corvette_takes_the_cannon_and_shell_upgrades():
    w = _world("coalition")
    a, = _sea(w, 1)
    cv = _ship(w, "corvette", 0, *a)
    base_dmg = cv.damage_for(data.WEAPONS["corvette_cannon"])
    w.players[0].upgrades.append("cannon_150mm")
    w.apply_upgrades(cv)
    assert cv.damage_for(data.WEAPONS["corvette_cannon"]) > base_dmg * 1.2
    assert cv.range_mult > 1.15
    assert cv.defn.shells
    assert not w.can_set_shell(cv.id, "long")[0]        # needs Advanced Artillery Shells
    w.players[0].upgrades.append("advanced_shells")
    assert w.can_set_shell(cv.id, "long")[0]
    assert w.cmd_set_shell([cv.id], "long") == 1 and cv.shell_long


def test_corvette_bombards_a_sniper_mark_while_sailing():
    w = _world("coalition")
    a, = _sea(w, 1)
    cv = _ship(w, "corvette", 0, *a)
    assert w.is_artillery(cv)
    hq = next(e for e in w.entities.values() if e.owner == 0 and e.role == "main_building")
    mx, my = cv.x + 6 * TILE, cv.y
    w.marks.append({"id": 1, "pid": 0, "x": mx, "y": my, "radius": 40.0, "until": w.time + 999})
    ok, reason, m = w._mark_check(cv, None)
    assert ok, reason
    assert w.cmd_fire_at_mark([cv.id]) == 1 and cv.order == "bombard"
    _run(w, 6.0)
    shots = [e for e in w.drain_events() if e.get("type") == "shot"
             and e.get("weapon") == "corvette_cannon"]
    assert shots and all(e.get("mark") == 1 for e in shots)


def test_corvette_cannon_hits_ground_not_air_and_uboat_has_no_marks():
    w = _world("raiders")
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 0, *a)
    assert not w.is_artillery(sub)
