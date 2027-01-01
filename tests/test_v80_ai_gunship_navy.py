"""section 84: the AI builds the airfield and gunships, starts its navy earlier and
trains Longbows for its anti-air posts."""
import json

import pytest

from wasteland import data, gunship
from wasteland.ai import AIController, PROFILES
from wasteland.settings import TILE

from test_v35_water_ai import connected_arena, know, run
from test_v57_ai_warships import lake_arena
from test_v69_ai_fleet_outpost import land_ai


def raider_ai(difficulty="normal", oil=20000.0):
    """The Raiders (player 1) as the AI with the buildings an airfield needs."""
    w, ai = connected_arena()
    ai = AIController(w, 1, difficulty)
    ai.strict = True
    ai.next_attack_t = 1e9
    hq = ai._hq()
    for i, role in enumerate(("barracks", "com_station", "science_center", "vehicle_factory",
                              "refinery")):
        w.spawn_building(1, role, hq.tx - 4 + 4 * (i % 3), hq.ty + 5 + 4 * (i // 3))
    for i in range(3):
        w.spawn_building(1, "power_plant", hq.tx - 4 + 3 * i, hq.ty - 5)
    w.players[1].oil = oil
    return w, ai, hq


def with_gunship(difficulty="normal"):
    w, ai, hq = raider_ai(difficulty)
    af = w.spawn_building(1, "airfield", hq.tx - 1, hq.ty + 14)
    g = w.spawn_unit(1, "gunship", af.x, af.y)
    gunship.on_spawn(w, g, af)
    return w, ai, af, g


def test_only_the_raiders_plan_an_airfield_once_it_is_due():
    for d in ("easy", "normal", "hard"):
        assert PROFILES[d]["gunships"] >= 1
    w, ai, hq = raider_ai()
    c = ai._role_counts(w.buildings_of(1))
    assert not ai._airfield_due(c)
    w.time = ai.prof["airfield_after"] + 1.0
    assert ai._airfield_due(c)
    ai.no_spot = {r: ai.time for r in data.BUILDING_ROLES if r != "airfield"}
    assert ai._next_build(w.buildings_of(1)) == "airfield"
    spot = ai._find_spot("airfield", w.buildings_of(1))
    assert spot is not None and w.can_place(1, "airfield", *spot)
    w2, coal = land_ai("hard")
    w2.time = 5000.0
    assert not coal._airfield_due({"com_station": 1, "science_center": 1})


def test_it_trains_a_gunship_and_flies_it_over_an_enemy_building():
    w, ai, hq = raider_ai()
    ai.prof = dict(ai.prof, fire_bombers=0)     # (they come first since section 133)
    w.spawn_building(1, "airfield", hq.tx - 1, hq.ty + 14)
    foe = [b for b in w.buildings_of(0)][0]
    ref = w.spawn_building(0, "refinery", foe.tx, foe.ty + 6)
    know(ai, ref)
    w.time = ai.prof["airfield_after"] + 300.0
    run(w, ai, 90, lambda: bool(ai._gunships()))
    g = ai._gunships()[0]
    run(w, ai, 2)
    assert ai.gs_stats["built"] == 1
    hp = ref.hp
    run(w, ai, 90, lambda: ref.hp < hp - 100)
    assert ref.hp < hp - 100, (g.gs_state, ai.gs_jobs)
    assert ai.gs_stats["sorties"] >= 1
    assert g.id not in ai.wave and g not in ai._classify_units()[2]


def test_a_shot_up_gunship_goes_home_and_a_repaired_one_flies_again():
    w, ai, af, g = with_gunship()
    foe = [b for b in w.buildings_of(0)][0]
    know(ai, foe)
    run(w, ai, 40, lambda: g.gs_state == gunship.AIR)
    run(w, ai, 3)
    g.hp = 0.3 * g.max_hp
    run(w, ai, 3)
    assert g.gs_state in (gunship.RETURN, gunship.HOLD) and g.gs_back is None
    assert ai.gs_stats["retreats"] == 1
    run(w, ai, 90, lambda: g.gs_state == gunship.PARKED and g.hp >= g.max_hp)
    assert g.hp >= g.max_hp


def test_no_sortie_without_oil_for_the_refuel_or_into_strong_flak():
    w, ai, af, g = with_gunship()
    foe = [b for b in w.buildings_of(0)][0]
    know(ai, foe)
    w.players[1].oil = 500.0
    ai._manage_gunships(False)
    assert not g.gs_go and not ai.gs_jobs
    w.players[1].oil = 9000.0
    flak = [w.spawn_building(0, "flak_tower", foe.tx + 4 * i, foe.ty + 6) for i in range(4)]
    know(ai, *flak)
    ai._manage_gunships(False)
    assert not g.gs_go and ai.gs_wait_t is not None


def test_gunship_state_round_trips():
    w, ai, af, g = with_gunship("hard")
    know(ai, [b for b in w.buildings_of(0)][0])
    run(w, ai, 12)
    assert ai.gs_jobs
    ai.gs_tried.append([1.0, 2.0, 3.0])
    d = json.loads(json.dumps(ai.to_dict()))
    b = AIController.from_dict(w, d)
    assert (b.gs_jobs, b.gs_ids, b.gs_tried, b.gs_stats) == \
        (ai.gs_jobs, ai.gs_ids, ai.gs_tried, ai.gs_stats)
    del d["gunships"]
    assert AIController.from_dict(w, d).gs_jobs == {}


@pytest.mark.parametrize("difficulty", ["easy", "normal", "hard"])
def test_water_shared_with_the_enemy_starts_a_navy_without_scouting(difficulty):
    w, ai, coal, raiders = lake_arena(difficulty, pid=1, shared=True)
    run(w, ai, 12)
    assert ai.navy_on and ai.navy_why == "shared" and ai._navy_goal()
    w.spawn_building(1, "vehicle_factory", 12, 34)
    w.spawn_building(1, "power_plant", 10, 46)
    w.time = ai.prof["navy_after"] + 1.0
    ai.no_spot = {r: ai.time for r in data.BUILDING_ROLES if r != "harbor"}
    assert ai._next_build(w.buildings_of(1)) == "harbor"


def test_a_longbow_is_trained_for_the_anti_air_post():
    w, ai = land_ai("normal")
    hq = ai._hq()
    for i, role in enumerate(("barracks", "vehicle_factory", "com_station")):
        w.spawn_building(0, role, hq.tx - 4 + 4 * i, hq.ty + 6)
    for i in range(3):
        w.spawn_building(0, "power_plant", hq.tx - 4 + 3 * i, hq.ty - 5)
    for i in range(5):
        w.spawn_unit(0, "soldier", hq.x + (3 + i) * TILE, hq.y + 4 * TILE)
    assert ai._aa_posts_wanted() == 0
    # a known enemy heliport is enough: one stands guard
    pad = w.spawn_building(1, "heliport", 10, 10)
    know(ai, pad)
    assert ai._aa_posts_wanted() == 1
    ai.prof = dict(ai.prof, weights=dict(ai.prof["weights"], rocket_truck=0.0))
    run(w, ai, 120, lambda: any(w.get(i).fortified for i in ai.aa_posts))
    assert len(ai.aa_posts) == 1 and w.get(next(iter(ai.aa_posts))).fortified
    ai.air_seen_t = ai.time
    assert ai._aa_posts_wanted() == 2
