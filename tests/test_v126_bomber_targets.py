"""Where the computer player's Fire Bombers fly and when they hold their fire
(docs/ARCHITECTURE.md section 126)."""
import json
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import ai as rules
from wasteland import data, gunship
from wasteland.ai import PROFILES, AIController
from wasteland.settings import SIM_DT, TILE
from tests.test_v3_air import run, run_until
from test_v89_bomber_hawk_paradrop import ai_world


def plane_and_enemy(diff="hard", eye=None):
    """An AI plane parked at its base; ``eye``: tiles from the map's centre an own unit watches."""
    w, ai, _mb, af = ai_world(diff)
    b = w.spawn_unit(1, "bomber", af.x, af.y)
    gunship.on_spawn(w, b, af)
    fx, fy = w.map.width * TILE / 2, w.map.height * TILE / 2
    mb = next(m for m in w.buildings_of(0) if m.role == "main_building")
    ai.known_buildings[mb.id] = [mb.role, mb.x, mb.y, mb.tx, mb.ty, mb.w, mb.h, ai.time, 0]
    if eye is not None:
        e = w.spawn_unit(1, "buggy", fx + eye[0] * TILE, fy + eye[1] * TILE)
        e.weapons = []
    return w, ai, b, fx, fy


def foes(w, role, spots):
    out = [w.spawn_unit(0, role, x, y) for x, y in spots]
    for u in out:
        u.weapons = []
    return out


def rig_at(w, ai, x, y):
    """A finished enemy oil rig the AI has seen some time ago."""
    r = w.spawn_building(0, "oil_rig", int(x // TILE), int(y // TILE))
    ai.known_buildings[r.id] = [r.role, r.x, r.y, r.tx, r.ty, r.w, r.h, ai.time, 0]
    return r


def in_the_air(b, x, y, angle=0.0):
    b.gs_state, b.x, b.y, b.z, b.angle = gunship.AIR, x, y, 40.0, angle


def fly(w, ai, seconds, until=lambda: False):
    """The game with the AI's plane decisions (every think step) and nothing else of it."""
    t = 0.0
    while t < seconds and not until():
        if w.tick % max(1, int(ai.prof["think"] / SIM_DT)) == 0:
            ai._manage_fire_bombers(False)
        w.update(SIM_DT)
        t += SIM_DT


def test_every_difficulty_has_the_switches_and_easy_stays_as_it_was():
    assert [PROFILES[d]["bomber_aim"] for d in ("easy", "normal", "hard")] == [False, True, True]
    assert [PROFILES[d]["bomber_wait"] for d in ("easy", "normal", "hard")] == [150.0, 0.0, 0.0]
    w, ai, b, fx, fy = plane_and_enemy("easy")
    rig_at(w, ai, fx, fy)
    assert ai._fire_bomber_target(b, False) is None                 # groups in sight only
    ai._manage_fire_bombers(False)
    assert not b.gs_run and ai.fb_wait_t == ai.time and not ai.fb_goals
    ai.fb_look_t, ai.fb_wait_t = 0.0, ai.time - rules.BOMBER_RIG_AFTER
    ai._manage_fire_bombers(False)
    assert b.gs_run == "barrels"


def test_a_known_oil_rig_is_a_target_at_once_or_after_the_wait():
    w, ai, b, fx, fy = plane_and_enemy("hard")
    r = rig_at(w, ai, fx, fy)
    x, y, _ang, kind = ai._fire_bomber_target(b, False)
    assert kind == "barrels" and math.hypot(x - r.x, y - r.y) < TILE
    w, ai, b, fx, fy = plane_and_enemy("normal")
    rig_at(w, ai, fx, fy)
    assert ai._fire_bomber_target(b, False) is not None             # (since section 133)
    ai.prof = dict(ai.prof, bomber_wait=90.0)
    assert ai._fire_bomber_target(b, False) is None
    ai.fb_wait_t = ai.time - 90.0
    assert ai._fire_bomber_target(b, False) is not None


def test_the_damage_of_a_run_counts_what_the_line_covers():
    w, ai, b, fx, fy = plane_and_enemy()
    r = rig_at(w, ai, fx, fy)
    marks = ai._run_marks(b, "barrels")
    on = ai._run_harm(b, "barrels", r.x, r.y, 0.0, marks)
    beside = ai._run_harm(b, "barrels", r.x, r.y + 2.5 * TILE, 0.0, marks)
    assert on[0] > 3 * beside[0] > 0.0 and on[1] == 2
    assert ai._run_harm(b, "barrels", r.x, r.y + 8 * TILE, 0.0, marks) == (0.0, 0)
    assert on[0] > ai._run_harm(b, "guns", r.x, r.y, 0.0, marks)[0]


def test_armour_that_stands_gets_the_guns_and_what_drives_is_a_worse_target():
    w, ai, b, fx, fy = plane_and_enemy(eye=(0, 5))
    tanks = foes(w, "heavy", [(fx + k * TILE, fy) for k in (-2, 0, 2)])
    w.update(SIM_DT)
    in_the_air(b, fx - 18 * TILE, fy)
    assert ai._fire_bomber_target(b, False)[3] == "guns"
    still = ai._best_run(b, False)[1]
    for t in tanks:
        t.moving, t.angle = True, math.pi / 2       # across the line
    assert ai._best_run(b, False)[1] < still


def test_barrels_stay_off_the_own_troops_but_the_guns_do_not():
    w, ai, b, fx, fy = plane_and_enemy(eye=(0, 1))
    foes(w, "heavy", [(fx + k * TILE, fy) for k in (-1, 0, 1)])
    w.update(SIM_DT)
    assert ai._burns_own(b, fx, fy, 0.0, ai._own_ground(b))
    assert ai._fire_bomber_target(b, False)[3] == "guns"
    b.ammo = 0
    got = ai._fire_bomber_target(b, False)
    assert got is None or not ai._burns_own(b, *got[:3], ai._own_ground(b))


def test_the_way_home_counts_as_danger_too():
    w, ai, b, fx, fy = plane_and_enemy()
    calm = ai._route_risk(b, fx, fy, 0.0, "guns", [])
    assert calm == 0.0
    behind = [(fx + 6 * TILE, fy, 4 * TILE, 60.0)]          # reached only after the attack
    near = ai._route_risk(b, fx, fy, 0.0, "guns", behind)
    assert near > ai._plane_risk(b, fx - 8 * TILE, fy, behind) == 0.0
    b.hp /= 2.0
    assert ai._route_risk(b, fx, fy, 0.0, "guns", behind) == pytest.approx(2.0 * near)


def test_what_is_known_of_a_base_replaces_what_is_assumed():
    w, ai, b, fx, fy = plane_and_enemy()
    (bx, by), = ai._enemy_bases()
    dps, reach = rules.BOMBER_UNSEEN
    assumed = [g for g in ai._route_guns(b) if g[2] == reach * TILE]
    assert len(assumed) == 1 and 0.0 < assumed[0][3] < dps          # (the machine cannon is known)
    for k in range(3):
        ai.seen_units[900 + k] = ["aa_jeep", ai.time, bx + k * TILE, by + 4 * TILE, "coalition"]
    assert not [g for g in ai._route_guns(b) if g[2] == reach * TILE]
    assert sum(g[3] for g in ai._route_guns(b)) >= dps


def test_helicopters_lost_from_sight_are_still_reckoned_with():
    w, ai, b, fx, fy = plane_and_enemy()
    rig_at(w, ai, fx, fy)
    risk = ai._route_risk(b, fx, fy, 0.0, "barrels", ai._route_guns(b))
    helis = foes(w, "light_heli", [(fx, fy + k * TILE) for k in range(4)])
    before = len(ai._air_guns(b, True))
    for h in helis:             # seen a while ago; the place is in sight again and empty
        ai.seen_units[h.id] = [h.role, ai.time - 30.0, None, None, h.faction]
    assert len(ai._air_guns(b, True)) == before + 4
    assert len(ai._air_guns(b)) == before                           # (easy)
    assert ai._route_risk(b, fx, fy, 0.0, "barrels", ai._route_guns(b)) >= risk
    helis[0].alive = False                                          # (shot down)
    assert len(ai._air_guns(b, True)) == before + 3
    h = helis[1]                # seen where it was, but long ago: the same
    ai.seen_units[h.id] = [h.role, ai.time - 100.0, h.x, h.y, h.faction]
    assert len(ai._air_guns(b, True)) == before + 3
    ai.seen_units[h.id][1] = ai.time - 10.0
    assert (h.x, h.y) in [g[:2] for g in ai._air_guns(b, True)]


def test_a_dangerous_flight_must_be_worth_the_plane():
    w, ai, b, fx, fy = plane_and_enemy()
    rig_at(w, ai, fx, fy)
    price = b.defn.cost
    assert ai._plane_price(b, 0.0) == 0.0 and ai._plane_price(b, 0.1) < 0.02 * price
    assert ai._plane_price(b, 1.0) == ai._plane_price(b, 3.0) == price
    run_, worth = ai._best_run(b, False)
    assert run_ is not None and worth < price
    ai._plane_price = lambda u, risk, back=0.0: worth   # as dear as what it would hit
    assert ai._best_run(b, False)[0] is None


def test_in_the_air_only_the_danger_that_turning_back_would_spare_counts():
    w, ai, b, fx, fy = plane_and_enemy()
    rig_at(w, ai, fx, fy)
    guns = [(b.x + 0.5 * (fx - b.x), b.y + 0.5 * (fy - b.y), 5 * TILE, 200.0)]   # on the way
    ai._route_guns = lambda u: guns
    assert ai._best_run(b, False)[0] is None                        # from the airfield: no
    in_the_air(b, b.x + 0.7 * (fx - b.x), b.y + 0.7 * (fy - b.y),
               math.atan2(fy - b.y, fx - b.x))
    assert ai._back_risk(b, guns) > 0.8                             # it has to pass them anyway
    assert ai._best_run(b, False)[0] is not None


@pytest.mark.parametrize("diff", ["normal", "hard"])
def test_the_plane_holds_its_fire_when_the_target_has_left(diff):
    w, ai, b, fx, fy = plane_and_enemy(diff, eye=(-3, 3))
    men = foes(w, "heavy", [(fx + k * TILE, fy) for k in range(3)])
    w.update(SIM_DT)
    in_the_air(b, fx - 25 * TILE, fy)
    ai._manage_fire_bombers(False)
    assert b.gs_run and b.id in ai.fb_goals
    for m in men:
        w.kill(m)
    fly(w, ai, 14.0)
    assert (b.ammo, b.bombs) == (b.ammo_max, b.bombs_max)           # home with its load
    assert b.gs_state != gunship.AIR and ai.fb_stats["retreats"] == 1
    assert not b.gs_run and not ai.fb_goals


def test_without_its_target_it_takes_another_one_in_reach():
    w, ai, b, fx, fy = plane_and_enemy(eye=(-3, 3))
    men = foes(w, "heavy", [(fx + k * TILE, fy) for k in range(3)])
    w.update(SIM_DT)
    in_the_air(b, fx - 25 * TILE, fy)
    ai._manage_fire_bombers(False)
    for m in men:
        w.kill(m)
    rig = rig_at(w, ai, fx, fy - 14 * TILE)
    fly(w, ai, 25.0, lambda: b.bombs == 0)
    run(w, 3.0)
    assert b.bombs == 0 and (not rig.alive or rig.burn_t > 0.0)


def test_a_group_that_drives_on_is_hit_where_it_is():
    w, ai, b, fx, fy = plane_and_enemy(eye=(0, 4))
    trucks = foes(w, "cannon_truck", [(fx - k * TILE, fy) for k in range(4)])
    w.update(SIM_DT)
    in_the_air(b, fx - 6 * TILE, fy + 30 * TILE, -math.pi / 2)
    ai._manage_fire_bombers(False)
    assert b.gs_run
    w.cmd_move([t.id for t in trucks], fx + 15 * TILE, fy)
    fly(w, ai, 14.0, lambda: b.ammo == 0 or b.bombs == 0)
    run(w, 2.5)
    assert all(t.hp < t.max_hp for t in trucks) and trucks[0].x > fx + 8 * TILE


def test_a_target_too_close_for_the_middle_of_the_line_gets_its_beginning():
    w, ai, b, fx, fy = plane_and_enemy(eye=(0, 4))
    foes(w, "heavy", [(fx + k * TILE, fy) for k in range(3)])
    w.update(SIM_DT)
    in_the_air(b, fx - 8 * TILE, fy)
    b.bombs = 0
    run_ = ai._best_run(b, False, (fx, fy))[0]
    need = ai._run_start(b, "guns") + rules.BOMBER_SETTLE * TILE
    assert run_[3] == "guns" and run_[0] - b.x == pytest.approx(need, abs=2.0)
    assert run_[0] > fx + TILE
    assert w.cmd_bomber_run([b.id], "guns", *run_[:3])
    run(w, 0.1)
    assert b.gs_run_phase == "line"                         # no loop among the enemies
    assert run_until(w, lambda: b.ammo == 0, 5.0)


def test_after_turning_back_the_planes_rest_longer_each_time():
    w, ai, b, fx, fy = plane_and_enemy()
    rig_at(w, ai, fx, fy)
    rests = []
    for _ in range(5):
        in_the_air(b, fx - 30 * TILE, fy)
        ai._fly_run(b, (fx, fy, 0.0, "barrels"), 500.0)
        ai._plane_price = lambda *a: 1e9                    # (guns came into sight on the way)
        ai._follow_run(b, False)
        del ai._plane_price
        assert not b.gs_run
        rests.append(round(ai.fb_rest_t - ai.time))
    assert rests == [90, 180, 270, 300, 300]
    b.gs_state, b.gs_go, b.hp = gunship.PARKED, False, b.max_hp
    ai.fb_look_t = 0.0
    ai._manage_fire_bombers(False)
    assert not b.gs_run
    ai2 = AIController.from_dict(w, json.loads(json.dumps(ai.to_dict())))
    assert (ai2.fb_rest_t, ai2.fb_backs) == (ai.fb_rest_t, 5)
    ai.fb_look_t = 0.0
    ai._manage_fire_bombers(True)                           # (the base is under attack: now)
    assert b.gs_run


def test_what_a_defeated_player_left_is_no_target():
    w, ai, b, fx, fy = plane_and_enemy()
    rig_at(w, ai, fx, fy)
    assert ai._run_marks(b, "barrels")
    w.players[0].defeated = True
    assert ai._run_marks(b, "barrels") == []


def test_allied_players_are_no_targets():
    w, ai, b, fx, fy = plane_and_enemy(eye=(0, 4))
    foes(w, "heavy", [(fx + k * TILE, fy) for k in range(3)])
    rig_at(w, ai, fx + 8 * TILE, fy)
    w.update(SIM_DT)
    assert len(ai._run_marks(b, "guns")) >= 4
    w.hostile = lambda a, c: False
    w.allied = lambda a, c: True
    assert ai._run_marks(b, "guns") == [] and ai._fire_bomber_target(b, False) is None


def test_the_targets_of_planes_on_their_way_are_saved():
    w, ai, b, fx, fy = plane_and_enemy()
    rig_at(w, ai, fx, fy)
    ai._manage_fire_bombers(False)
    assert list(ai.fb_goals) == [b.id]
    d = json.loads(json.dumps(ai.to_dict()))
    assert AIController.from_dict(w, d).fb_goals == ai.fb_goals
    del d["fire_bombers"]["goals"]                          # an older save
    old = AIController.from_dict(w, d)
    assert old.fb_goals == {} and old.fb_ids == ai.fb_ids
    in_the_air(b, fx - 20 * TILE, fy)
    old._follow_run(b, False)
    assert b.id in old.fb_goals


def test_prices_and_weapons_come_from_the_stats_files():
    b = data.unit_def("raiders", "bomber").bomber
    assert data.WEAPONS[b.barrel].fire is not None and data.WEAPONS[b.gun].fire is None
