"""Computer players on generator 8 maps (docs/ARCHITECTURE.md section 102): two broke sides
never freeze for ever, rich rigs get more harvesters, the third near rig waits for an army."""
import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import ai as ai_mod
from wasteland import data
from wasteland.ai import AIController
from wasteland.settings import SIM_DT, TILE

from test_v3_air import T, arena, run

#: arena oil fields: (20, 6) and (16, 12) near A, (56, 44) and (44, 54) near B, (32, 8) and (30, 56)
BASE = (("main_building", 4, 4), ("refinery", 10, 4), ("power_plant", 4, 16), ("power_plant", 4, 20),
        ("barracks", 4, 10), ("vehicle_factory", 9, 12), ("com_station", 24, 4))
BASE_B = (("main_building", 52, 50), ("refinery", 46, 46), ("power_plant", 40, 40),
          ("power_plant", 44, 40), ("barracks", 36, 44), ("vehicle_factory", 50, 38),
          ("com_station", 36, 50))


def field_arena():
    w = arena()
    w.map.start_positions = [(4, 4), (52, 52)]
    assert sorted((f.cx, f.cy) for f in w.map.land_fields()) == [
        (16, 12), (20, 6), (30, 56), (32, 8), (44, 54), (56, 44)]
    return w


def base(harvesters=0, dozers=1, station=False, skip=(), oil=100.0, diff="hard"):
    """A Coalition AI's base in the corner of an arena at 700 s; the enemy's far away."""
    w = field_arena()
    for role, x, y in BASE:
        if role not in skip:
            w.spawn_building(0, role, x, y)
    if station:
        w.spawn_building(0, "repair_station", 22, 14)
    w.spawn_building(1, "main_building", 54, 54)
    for i in range(dozers):
        w.spawn_unit(0, "bulldozer", T(8 + i), T(18))
    harv = [w.spawn_unit(0, "harvester", T(12 + 2 * i), T(24)) for i in range(harvesters)]
    w.players[0].oil = oil
    w.time = 700.0
    ai = AIController(w, 0, diff)
    ai.strict = True
    return w, ai, harv


def field_dist(ai, f):
    bx, by = ai._base_centre()
    return ai_mod._dist((f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE, bx, by) / TILE


def only_fields(w, ai, keep):
    """Dry every oil field for which ``keep(tiles from the base)`` is false."""
    left = []
    for f in w.map.all_fields:
        if f.offshore or not keep(field_dist(ai, f)):
            f.reserve = 0.0
        else:
            left.append(f)
    return left


def sell(w, ai):
    ai._emergency_sell(w.buildings_of(0), ai._classify_units()[0])


def play(w, ais, seconds, stop=lambda: False):
    end = w.time + seconds
    while w.time < end and not stop():
        w.update(SIM_DT)
        for a in ais:
            a.update(SIM_DT)
        w.drain_events()


# -- (a) the harvester on its way to be sold ---------------------------------------------------
def test_the_harvester_sent_to_be_sold_is_not_called_back():
    w, ai, harv = base(harvesters=4, station=True, oil=20.0)
    sell(w, ai)
    w.time += ai_mod.EMERGENCY_RIG_GRACE
    sell(w, ai)
    h = w.get(ai.emergency_harv[0])
    assert h is not None and h.order == "repair"
    other = next(u for u in harv if u is not h)
    other.hp *= 0.4
    assert w.cmd_repair([other.id], h.repair_id)
    ai._release_repairs(False)
    assert h.order == "repair" and other.order == "move"    # (without oil the others leave)
    ai._release_repairs(True)
    assert h.order == "repair"


def test_a_failed_drive_sells_a_building_instead():
    w, ai, harv = base(harvesters=4, station=True, oil=20.0)
    sell(w, ai)
    w.time += ai_mod.EMERGENCY_RIG_GRACE
    sell(w, ai)
    h, n = w.get(ai.emergency_harv[0]), len(w.buildings_of(0))
    w.cmd_move([h.id], T(30), T(30))                        # (something sent it elsewhere)
    w.time += 1.0
    sell(w, ai)
    assert ai.emergency_harv[0] is None and h.order == "move"
    assert ai.sold == 1 and len(w.buildings_of(0)) == n - 1
    # no new drive for a while (a save keeps that), later there is one again
    ai2 = AIController.from_dict(w, json.loads(json.dumps(ai.to_dict())))
    assert ai2.emergency_harv == ai.emergency_harv
    w.players[0].oil = 20.0
    w.time += ai_mod.EMERGENCY_SELL_PAUSE
    ai2._emergency_sell_harvester()
    assert ai2.emergency_harv[0] is None
    w.time += ai_mod.EMERGENCY_HARV_RETRY
    assert ai2._emergency_sell_harvester() and ai2.emergency_harv[0] is not None


# -- (b) the rig before everything else ---------------------------------------------------------
def test_without_a_rig_a_field_further_away_comes_before_the_factory():
    w, ai, _ = base(harvesters=2, skip=("vehicle_factory", "barracks"), oil=5000.0)
    only_fields(w, ai, lambda d: d > 17.5)
    w.time = 1000.0                                         # (contested fields are open too)
    own_b = w.buildings_of(0)
    assert ai._rig_candidate(own_b, False) is None and ai._rig_candidate(own_b, True) is not None
    assert ai._next_build(own_b) == "oil_rig" and ai.planned_essential
    # nothing to pump anywhere: the factory again
    only_fields(w, ai, lambda d: False)
    w.time += 100.0
    ai._rig_cache.clear()
    assert ai._next_build(own_b) == "barracks"


# -- (c) nobody left to fetch the oil -------------------------------------------------------------
@pytest.mark.parametrize("rig", [False, True])
def test_a_broke_player_without_a_harvester_sells_and_starts_again(rig):
    w, ai, _ = base(station=True, oil=100.0)
    f = min(w.map.land_fields(), key=lambda f: field_dist(ai, f))
    if rig:
        w.spawn_building(0, "oil_rig", *f.rig_spots[0])
    sell(w, ai)
    assert ai.sold == 0 and ai.emergency_need <= 500        # first a grace period
    w.time += ai_mod.EMERGENCY_RIG_GRACE
    sell(w, ai)
    assert ai.sold == 1
    assert ai.emergency_need >= data.unit_def("coalition", "harvester").cost
    play(w, [ai], 240.0, lambda: w.players[0].stats["oil_harvested"] > 0)
    assert w.players[0].stats["oil_harvested"] > 0 and ai.broke_t is None
    roles = [b.role for b in w.buildings_of(0)]
    assert "oil_rig" in roles and "vehicle_factory" in roles and "refinery" in roles


def test_a_player_with_a_tanker_or_oil_for_a_harvester_sells_nothing():
    w, ai, _ = base(oil=1600.0)
    ai.planned = "oil_rig"
    for _ in range(4):
        sell(w, ai)
        w.time += ai_mod.EMERGENCY_RIG_GRACE
    assert ai.sold == 0 and ai.broke_t is not None
    w, ai, _ = base(oil=100.0, dozers=2)
    w.apply_tanker(next(u for u in w.units_of(0) if u.role == "bulldozer"), True)
    for _ in range(4):
        sell(w, ai)
        w.time += ai_mod.EMERGENCY_RIG_GRACE
    assert ai.sold == 0 and ai.broke_t is None


def test_with_nothing_else_to_sell_a_new_refinery_brings_the_harvester():
    w, ai, _ = base(oil=150.0, skip=("barracks", "com_station"))
    play(w, [ai], 60.0, lambda: not any(b.role == "refinery" for b in w.buildings_of(0)))
    assert ai.sold == 2                                     # the factory, then the refinery
    play(w, [ai], 240.0, lambda: w.players[0].stats["oil_harvested"] > 0)
    assert w.players[0].stats["oil_harvested"] > 0


def test_a_free_harvester_is_never_sold():
    w, ai, harv = base(harvesters=4, station=True)
    for h in harv:
        h.paid = 0.0
    assert not ai._emergency_sell_harvester()
    harv[2].paid = 1000.0
    assert ai._emergency_sell_harvester() and ai.emergency_harv[0] == harv[2].id


# -- (d) the last stand ------------------------------------------------------------------------------
@pytest.mark.parametrize("diff", ["easy", "normal", "hard"])
def test_a_side_without_income_attacks_with_what_is_left(diff):
    w, ai, _ = base(diff=diff)
    only_fields(w, ai, lambda d: False)
    men = [w.spawn_unit(0, "soldier", T(24 + i), T(24)) for i in range(3)]
    ai.wave_no, ai.next_attack_t = 8, 0.0
    w.time = 2000.0
    ai.known_buildings = {}
    sell(w, ai)
    assert ai.broke_t == ai.time
    ai._maybe_launch(men)
    assert not ai.wave                                      # it still waits for a full wave
    w.time += ai_mod.LAST_STAND_AFTER
    ai2 = AIController.from_dict(w, json.loads(json.dumps(ai.to_dict())))
    w.players[0].oil = 5000.0
    ai2._maybe_launch(men)
    assert not ai2.wave                                     # (it can still buy an army)
    w.players[0].oil = 100.0
    ai2._maybe_launch(men)
    assert sorted(ai2.wave) == sorted(u.id for u in men)    # all of them, nobody stays home
    # with an income it goes on waiting
    f = min(w.map.land_fields(), key=lambda f: field_dist(ai, f))
    f.reserve = 9000.0
    w.spawn_building(0, "oil_rig", *f.rig_spots[0])
    w.spawn_unit(0, "harvester", T(12), T(24))
    sell(w, ai)
    assert ai.broke_t is None
    ai._maybe_launch(men)
    assert not ai.wave


def test_two_broke_sides_do_not_stand_still():
    """The frozen game of the review as an arena: A has harvesters, no factory and no oil; B has
    no harvester; no rigs, the near fields are dry.  Both must earn oil again."""
    w = field_arena()
    ais = []
    for pid, plan in enumerate((BASE, BASE_B)):
        x0, y0 = ((8, 22), (44, 34))[pid]
        for role, x, y in plan:
            w.spawn_building(pid, "repair_station" if pid == 0 and role == "vehicle_factory"
                             else role, x, y)
        for i in range(2):
            w.spawn_unit(pid, "bulldozer", T(x0 + i), T(y0))
        for i in range(5 if pid == 0 else 0):
            w.spawn_unit(pid, "harvester", T(x0 + 3 + i), T(y0 + 2))
        w.players[pid].oil = 25.0
        w.players[pid].is_ai = True
        ais.append(AIController(w, pid, "hard"))
        ais[pid].strict = True
        ais[pid].wave_no, ais[pid].next_attack_t = 8, 0.0
    for f in w.map.land_fields():
        # (no oil at the surface either: harvesters alone fetch nothing)
        f.reserve = 0.0 if min(field_dist(a, f) for a in ais) <= 17.5 else f.surface_floor
    assert any(f.reserve > 0 for f in w.map.land_fields())
    w.time = 1800.0
    got = [p.stats["oil_harvested"] for p in w.players]
    play(w, ais, 420.0, lambda: w.game_over or all(
        p.stats["oil_harvested"] > g for p, g in zip(w.players, got)))
    assert w.game_over or all(p.stats["oil_harvested"] > g for p, g in zip(w.players, got))


# -- harvesters for rich rigs -------------------------------------------------------------------------
def test_a_far_rich_rig_gets_more_than_two_harvesters():
    w, ai, _ = base()
    far = max(w.map.land_fields(), key=lambda f: field_dist(ai, f))
    w.spawn_building(0, "oil_rig", *far.rig_spots[0])
    far.rich = False
    assert ai._wanted_harvesters() == 2
    far.rich = True
    assert ai._wanted_harvesters() == 2 + ai_mod.RICH_EXTRA_HARVESTERS
    # next to the refinery the need decides, not the limit
    near = min(w.map.land_fields(), key=lambda f: field_dist(ai, f))
    w.kill(next(b for b in w.buildings_of(0) if b.role == "oil_rig"))
    w.spawn_building(0, "oil_rig", *near.rig_spots[0])
    near.rich = True
    assert ai._wanted_harvesters() <= 3


# -- the opening ---------------------------------------------------------------------------------------
def three_fields(diff="hard", gen=8, third=14, harvesters=2):
    """Two rigs next to the base and a third field ``third`` tiles away (generator 8)."""
    w, ai, _ = base(harvesters=harvesters, skip=("barracks", "vehicle_factory", "com_station"),
                    oil=600.0, diff=diff)
    w.map.generator = gen
    fields = sorted(w.map.land_fields(), key=lambda f: field_dist(ai, f))
    bx, by = ai._base_centre()
    fields[2].cx, fields[2].cy = bx / TILE - 0.5, by / TILE - 0.5 + third
    ai._rig_spots = lambda f, x, y: [f.rig_spots[0]]
    ai._pf = lambda: None
    w.time = 100.0
    return w, ai, fields


def plan(w, ai):
    ai._rig_cache.clear()
    return ai._next_build(w.buildings_of(0)), ai.planned_essential


@pytest.mark.parametrize("diff", ["easy", "normal", "hard"])
@pytest.mark.parametrize("third", [14, 20])
def test_the_third_rig_waits_for_an_army(diff, third):
    w, ai, fields = three_fields(diff, third=third)
    w.spawn_building(0, "oil_rig", *fields[0].rig_spots[0])
    assert plan(w, ai) == ("oil_rig", True)                 # the second one at once
    w.spawn_building(0, "oil_rig", *fields[1].rig_spots[0])
    assert plan(w, ai)[0] == "barracks"
    for role, x, y in (("barracks", 4, 10), ("vehicle_factory", 9, 12)):
        w.spawn_building(0, role, x, y)
    ai._army_ready = lambda: True                           # (a handful is not enough)
    assert plan(w, ai)[0] != "oil_rig"
    w.time = ai_mod.THIRD_RIG_AFTER[diff]
    assert plan(w, ai) == ("oil_rig", True)
    w.time = 100.0
    for i in range(ai_mod.THIRD_RIG_ARMY):
        w.spawn_unit(0, "soldier", T(24 + i), T(24))
    assert plan(w, ai) == ("oil_rig", True)


@pytest.mark.parametrize("gen", [3, 7])
def test_older_maps_keep_their_opening(gen):
    w, ai, fields = three_fields(gen=gen)
    for f in fields[:2]:
        w.spawn_building(0, "oil_rig", *f.rig_spots[0])
    assert plan(w, ai) == ("oil_rig", True) and not ai._opening({"hard": 1e9})
    w.map.generator = 8
    assert ai._opening({"hard": 1e9})
    ai._island_mode = lambda: True                          # (nobody walks over early)
    assert not ai._opening({"hard": 1e9})


def test_the_third_rigs_harvesters_and_refinery_wait_too():
    w, ai, fields = three_fields(third=20, harvesters=4)
    for role, x, y in (("barracks", 4, 10), ("vehicle_factory", 9, 12)):
        w.spawn_building(0, role, x, y)
    for f in (fields[0], fields[1], fields[5]):             # (the last one is far away)
        w.spawn_building(0, "oil_rig", *f.rig_spots[0])
    assert ai._far_rig(w.buildings_of(0)) is not None
    assert ai._wanted_harvesters() == 4 and plan(w, ai)[0] != "refinery"
    w.time = ai_mod.THIRD_RIG_HARVEST["hard"]
    assert ai._wanted_harvesters() > 4
    ai._army_ready = lambda: True
    assert plan(w, ai) == ("refinery", True)
