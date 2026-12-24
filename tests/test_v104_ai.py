"""Computer players on generator 8 maps (docs/ARCHITECTURE.md section 104): two broke sides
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
from wasteland.world import World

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


# -- (e) the last stand is one: everybody goes, and without any field left everything is sold --------
def dry(diff="hard", **kw):
    """A side without oil in the ground, broke for as long as a last stand needs."""
    w, ai, harv = base(diff=diff, **kw)
    only_fields(w, ai, lambda d: False)
    w.time = 2000.0
    sell(w, ai)
    assert ai.broke_t == w.time and not ai._last_stand()
    w.time += ai_mod.LAST_STAND_AFTER
    return w, ai, harv


def roles(w, pid=0):
    return sorted(b.role for b in w.buildings_of(pid))


def test_damaged_units_stay_in_the_last_wave():
    for broke in (False, True):
        w, ai, _ = dry()
        if not broke:
            ai.broke_t = None
        men = [w.spawn_unit(0, "heavy", T(24 + 2 * i), T(24)) for i in range(4)]
        for u in men:
            u.hp = 0.1 * u.max_hp
        ai.wave = [u.id for u in men]
        ai.wave_size0 = 12
        ai.wave_target = [T(44), T(44), None]
        ai._think_military()
        assert ai.wave == ([u.id for u in men] if broke else [])


def test_posts_guards_and_the_outpost_join_the_last_wave():
    w, ai, _ = dry(skip=[role for role, _, _ in BASE[1:]], dozers=0)
    gun = w.spawn_unit(0, "cannon_truck", T(24), T(24))
    flak = w.spawn_unit(0, "rocket_truck", T(27), T(24))
    jeep = w.spawn_unit(0, "patrol_jeep", T(30), T(24))
    man, scout = (w.spawn_unit(0, "soldier", T(24 + i), T(27)) for i in range(2))
    ai.known_buildings, ai.wave_no, ai.next_attack_t = {}, 8, 0.0
    ai.artillery, ai.artillery_t = {gun.id: [gun.x, gun.y]}, w.time + 100.0
    ai.aa_posts = {flak.id: [flak.x, flak.y]}
    ai.outpost = {"jeep": jeep.id, "snipers": [], "state": "post", "spot": [jeep.x, jeep.y],
                  "t": w.time}
    ai.escort, ai.scout_id = [man.id], scout.id
    w.cmd_fortify([gun.id, flak.id], True)
    broke_t, ai.broke_t = ai.broke_t, None
    play(w, [], 8.0)
    assert gun.fortify_state == flak.fortify_state == "fortified"
    ai._think_military()
    assert gun.id in ai.artillery and gun.fortify_state == "fortified"
    ai.broke_t = broke_t
    ai._think_military()
    assert not ai.wave                                      # (it waits until they are folded up)
    play(w, [ai], 20.0, lambda: bool(ai.wave))
    assert {gun.id, flak.id, jeep.id, man.id, scout.id} <= set(ai.wave)
    assert not ai.artillery and not ai.aa_posts and ai.outpost is None


def test_nothing_is_saved_or_sold_for_a_refinery_without_a_field():
    for oily in (True, False):
        w, ai, _ = base(skip=("refinery",), oil=300.0)
        f = min(w.map.land_fields(), key=lambda f: field_dist(ai, f))
        w.spawn_building(0, "oil_rig", *f.rig_spots[0])
        if not oily:
            only_fields(w, ai, lambda d: False)
        for _ in range(4):
            sell(w, ai)
            w.time += ai_mod.EMERGENCY_SELL_PAUSE
        assert bool(ai.sold) == bool(ai.emergency_need) == oily
        assert (plan(w, ai)[0] == "refinery") == ai._oil_left(w.buildings_of(0)) == oily
        if not oily:
            w.spawn_building(0, "refinery", 10, 4)
            assert ai._wanted_harvesters() == 0


def test_a_field_counts_only_where_this_side_could_pump():
    w, ai, _ = base()
    fields = sorted(w.map.land_fields(), key=lambda f: field_dist(ai, f))
    for f in fields[1:]:
        f.reserve = 0.0
    assert ai._oil_left([])
    rig = w.spawn_building(1, "oil_rig", *fields[0].rig_spots[0])       # somebody else's
    assert not ai._oil_left([])
    w.kill(rig)
    assert ai._oil_left([])
    fields[0].reserve, fields[-1].reserve = 0.0, 9000.0                 # next to the enemy
    assert not ai._oil_left([])
    rig = w.spawn_building(0, "oil_rig", *fields[-1].rig_spots[0])
    assert ai._oil_left([rig])


@pytest.mark.parametrize("diff", ["easy", "normal", "hard"])
def test_the_last_stand_turns_the_base_into_fighters(diff):
    w, ai, harv = dry(diff, harvesters=2, station=True, dozers=2, oil=60.0)
    ai.next_attack_t = 1e9
    w.spawn_building(0, "light_tower", 26, 12)
    w.spawn_building(0, "science_center", 30, 16)
    ai.planned, ai.planned_essential = "refinery", True
    play(w, [ai], 330.0)
    assert set(roles(w)) <= {"main_building", "barracks", "power_plant"} and "barracks" in roles(w)
    assert not [u for u in w.units_of(0) if u.defn.can_harvest]
    army = [u for u in w.units_of(0) if ai._is_fighter(u)]
    assert len(army) >= 25
    assert sum(u.role == "rocket_soldier" for u in army) >= 5           # (they bring walls down)


def test_with_a_field_left_the_base_is_not_sold_out():
    w, ai, _ = dry(oil=60.0, harvesters=2)
    f = min(w.map.land_fields(), key=lambda f: field_dist(ai, f))
    f.reserve = 9000.0
    ai._rig_cache.clear()
    assert ai._last_stand() and not ai._all_in(w.buildings_of(0))
    play(w, [ai], 240.0, lambda: w.players[0].stats["oil_harvested"] > 0)
    assert ai.sold <= 2 and "refinery" in roles(w) and "oil_rig" in roles(w)
    assert not ai._last_stand()                             # an income ends it
    # nobody got anything out of that field for ages: no hope either
    w, ai, _ = dry(oil=60.0)
    f = min(w.map.land_fields(), key=lambda f: field_dist(ai, f))
    f.reserve = 9000.0
    w.time = ai.broke_t + ai_mod.LAST_STAND_NO_HOPE
    assert ai._all_in(w.buildings_of(0))


def test_without_a_barracks_a_new_one_comes_first():
    w, ai, _ = dry(skip=("barracks", "vehicle_factory"), dozers=0, oil=60.0)
    ai.next_attack_t = 1e9
    play(w, [ai], 240.0, lambda: any(ai._is_fighter(u) for u in w.units_of(0)))
    assert "barracks" in roles(w) and any(ai._is_fighter(u) for u in w.units_of(0))


def test_a_refund_does_not_end_the_last_stand_and_a_save_keeps_it():
    w, ai, _ = dry()
    assert ai._last_stand()
    w.players[0].oil = ai_mod.LAST_STAND_OIL + 500.0
    d = json.loads(json.dumps(ai.to_dict()))
    assert ai._last_stand() and AIController.from_dict(w, d)._last_stand()
    del d["last_on"], d["emergency_t"]                      # an older save
    old = AIController.from_dict(w, d)
    assert old.last_on is False and not old._last_stand()
    w.players[0].oil = ai_mod.LAST_STAND_OFF_OIL
    assert not ai._last_stand()


def test_a_save_in_the_middle_of_the_sell_out_loses_nothing():
    w, ai, _ = dry(harvesters=1, station=True, oil=60.0)
    w.spawn_unit(0, "cannon_truck", T(24), T(24))
    play(w, [ai], 60.0)
    assert ai.last_on and ai.sold
    d = json.loads(json.dumps(ai.to_dict()))
    twin = AIController.from_dict(World.from_dict(json.loads(json.dumps(w.to_dict()))), d)
    assert json.loads(json.dumps(twin.to_dict())) == d
    assert twin.emergency_t == ai.emergency_t > 2000.0      # (else it would sell and leave early)
    own = twin.world.buildings_of(0)
    assert twin._all_in(own) and twin._trainer(own).id == ai._trainer(w.buildings_of(0)).id


def test_the_last_wave_runs_at_a_gun_it_cannot_see_and_shoots_it_first():
    w, ai, _ = dry()
    hq = next(b for b in w.buildings_of(1))
    w.spawn_unit(1, "bulldozer", hq.x - 3 * TILE, hq.y)
    men = [w.spawn_unit(0, "rocket_soldier", hq.x - (12 + i % 3) * TILE, hq.y + (i // 3) * TILE)
           for i in range(9)]
    ai.known_buildings = {hq.id: ["main_building", hq.x, hq.y, 0, 0, hq.w, hq.h, w.time]}
    ai.wave, ai.wave_size0 = [u.id for u in men], 9
    ai.wave_target, ai.wave_prog_t = [hq.x, hq.y, hq.id], w.time
    assert ai._last_stand() and ai._charge(men, men[0].x, men[0].y)
    assert all(u.moving and ai_mod._dist(*u.goal, hq.x, hq.y) < 6 * TILE for u in men)
    play(w, [ai], 10.0)
    left = [u for u in men if u.alive]
    assert left and hq.hp < hq.max_hp
    assert all(u.target_id == hq.id for u in left if u.order == "attack")


def test_two_sides_without_any_oil_fight_it_out():
    """The frozen end of the review: no field holds oil, one side (with more to sell) has
    fortified guns, both have buildings and nobody a full wave."""
    w = field_arena()
    ais = []
    for pid, plan_ in enumerate((BASE, BASE_B)):
        x0, y0 = ((22, 20), (40, 36))[pid]
        for role, x, y in plan_:
            w.spawn_building(pid, role, x, y)
        if pid == 0:
            w.spawn_building(0, "science_center", 30, 16)
            w.spawn_building(0, "repair_station", 22, 14)
            w.spawn_building(0, "vehicle_factory", 28, 22)
        for i in range(2):
            w.spawn_unit(pid, "bulldozer", T(x0 + i), T(y0))
        for i in range(3):
            u = w.spawn_unit(pid, "cannon_truck" if pid == 0 else "heavy", T(x0 + 2 * i), T(y0 + 2))
            u.hp *= 0.25
        w.players[pid].oil = 33.0
        w.players[pid].is_ai = True
        ais.append(AIController(w, pid, "hard"))
        ais[pid].strict = True
        ais[pid].wave_no, ais[pid].next_attack_t = 8, 0.0
        ais[pid].broke_t = 1500.0
    w.cmd_fortify([u.id for u in w.units_of(0) if u.role == "cannon_truck"], True)
    for f in w.map.all_fields:
        f.reserve = 0.0
    w.time = 1800.0
    play(w, ais, 1200.0, lambda: w.game_over)
    assert w.game_over and w.winner in (0, 1)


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
