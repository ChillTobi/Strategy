"""More Fire Bombers that attack together, with their guns too (docs/ARCHITECTURE.md section 133)."""
import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import gunship
from wasteland import ai as rules
from wasteland.ai import PROFILES, AIController
from wasteland.settings import TILE

from test_v126_bomber_targets import foes, plane_and_enemy, rig_at


def wing(diff="normal", n=3):
    """``n`` bombers parked on the airfield, a group of enemy vehicles in sight."""
    w, ai, b, fx, fy = plane_and_enemy(diff, eye=(0, 5))
    af = next(a for a in w.buildings_of(1) if a.role == "airfield")
    planes = [b]
    for _ in range(n - 1):
        v = w.spawn_unit(1, "bomber", af.x, af.y)
        gunship.on_spawn(w, v, af)
        planes.append(v)
    foes(w, "heavy", [(fx + k * TILE, fy) for k in (-2, 0, 2)])
    foes(w, "soldier", [(fx + k * TILE, fy + TILE) for k in (-1, 0, 1)])
    w.players[1].oil = 20000.0
    return w, ai, planes


@pytest.mark.parametrize("diff", ["normal", "hard"])
def test_all_that_are_ready_attack_together_with_barrels_and_guns(diff):
    w, ai, planes = wing(diff)
    ai._manage_fire_bombers(False)
    assert all(p.gs_run for p in planes)
    assert {p.gs_run for p in planes} == {"guns", "barrels"}
    x, y = planes[0].gs_run_pos
    assert all(abs(p.gs_run_pos[0] - x) + abs(p.gs_run_pos[1] - y) < 8 * TILE for p in planes)
    assert ai.fb_stats["gun_runs"] + ai.fb_stats["barrel_runs"] == 3
    d = json.loads(json.dumps(ai.to_dict()))
    assert AIController.from_dict(w, d).to_dict() == d


def test_only_planes_that_can_pay_for_the_refuel_and_are_whole_come_along():
    w, ai, planes = wing()
    planes[2].hp = 0.3 * planes[2].max_hp
    ai._manage_fire_bombers(False)
    assert [bool(p.gs_run) for p in planes] == [True, True, False]
    w, ai, planes = wing()
    w.players[1].oil = 250.0
    ai._manage_fire_bombers(False)
    assert sum(bool(p.gs_run) for p in planes) == 1


def test_easy_sends_one_by_its_old_rules():
    w, ai, planes = wing("easy")
    assert PROFILES["easy"]["fire_bombers"] == 1 and ai.fb_wing == 0
    ai._manage_fire_bombers(False)
    assert ai.fb_wing == 0


def test_a_wing_shares_the_fire():
    w, ai, planes = wing()
    x, y = 30 * TILE, 30 * TILE
    ai.fb_wing = 0
    alone = ai._wing_share(planes[0], x, y)
    ai.fb_wing = 2
    assert alone == 1.0 and ai._wing_share(planes[0], x, y) == pytest.approx(
        1 / (1 + 2 * rules.BOMBER_COVER))


def test_normal_and_hard_keep_several_and_buy_them_before_the_gunship():
    assert PROFILES["normal"]["fire_bombers"] >= 3 and PROFILES["hard"]["fire_bombers"] >= 3
    w, ai, b, _fx, _fy = plane_and_enemy("normal")
    af = next(a for a in w.buildings_of(1) if a.role == "airfield")
    ai._save_for_big = lambda since: True
    w.players[1].oil = 100.0
    none, pick = (lambda r: 0), (lambda r: af)
    assert ai._train_fire_bomber(0, False, none, pick)              # saves for the second
    assert not ai._train_gunship(0, False, none, pick)              # ... and not for this one
    w.players[1].oil = 5000.0
    assert ai._train_fire_bomber(0, False, none, pick)
    assert [q["role"] for q in af.queue] == ["bomber"]
