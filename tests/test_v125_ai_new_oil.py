"""Computer players look for new oil before the old runs out (docs/ARCHITECTURE.md section 125)."""
import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import ai as ai_mod
from wasteland.ai import PROFILES, AIController
from wasteland.settings import TILE

from test_v109_ai import base, field_dist, only_fields
from test_v3_air import T


def ready(ai, army=True):
    ai._army_ready = lambda: army


def field(w, cx, cy):
    return next(f for f in w.map.land_fields() if (f.cx, f.cy) == (cx, cy))


def rig(w, f, reserve=None, complete=True):
    b = w.spawn_building(0, "oil_rig", *f.rig_spots[0], complete=complete)
    if reserve is not None:
        f.reserve = float(reserve)
    return b


def candidate(ai):
    """Id of the field the next expansion rig goes to."""
    ai._rig_cache.clear()
    spot = ai._rig_candidate(ai.world.buildings_of(0), True)
    return ai.world.map.field_at(*spot).id if spot else None


def plan(w, ai):
    ai._rig_cache.clear()
    return ai._next_build(w.buildings_of(0)), ai.planned_essential


def see(w, ai, role, x, y, pid=1):
    """An enemy unit at tile (x, y), as the AI remembers it."""
    u = w.spawn_unit(pid, role, T(x), T(y))
    ai.seen_units[u.id] = [role, w.time, u.x, u.y, u.faction]
    return u


def test_the_switches_exist_for_every_difficulty_and_easy_has_none():
    for prof in PROFILES.values():
        assert {"oil_ahead", "oil_short", "oil_far"} <= set(prof)
    easy, normal, hard = (PROFILES[d] for d in ("easy", "normal", "hard"))
    assert not easy["oil_ahead"] and not easy["oil_short"] and not easy["oil_far"]
    assert 0 < normal["oil_ahead"] < hard["oil_ahead"] and normal["oil_short"] < hard["oil_short"]
    assert hard["oil_far"] and not normal["oil_far"]


# -- noticing it in time -------------------------------------------------------------------------
@pytest.mark.parametrize("diff,low", [("easy", False), ("normal", False), ("hard", True)])
def test_a_field_counts_by_how_long_it_lasts(diff, low):
    w, ai, _ = base(diff=diff)
    a = rig(w, field(w, 20, 6), 30.0 * 250)                 # (250 s at 30 oil / s)
    b = rig(w, field(w, 16, 12))
    assert ai._rig_fading(a) == low and not ai._rig_fading(b)
    assert ai._lasting_rigs() == (1 if low else 2)
    field(w, 16, 12).reserve = 30.0 * 250
    assert ai._oil_running_low() == ai._contest_fields() == low
    w.time = 400.0
    assert not ai._contest_fields()                         # (never that early)


def test_a_fading_rig_does_not_count_as_one_of_the_rigs_wanted():
    w, ai, _ = base()
    ready(ai)
    only_fields(w, ai, lambda d: d < 30)
    fields = [field(w, 20, 6), field(w, 16, 12)]
    for f in fields:
        rig(w, f)
    ai._max_rigs = lambda: 2
    assert plan(w, ai)[0] != "oil_rig"
    fields[0].reserve = 30.0 * 200
    assert plan(w, ai) == ("oil_rig", True)                 # its replacement is started now
    rig(w, field(w, 32, 8))
    assert plan(w, ai)[0] != "oil_rig"


def test_the_next_rig_comes_before_a_refinery_for_a_far_one():
    w, ai, _ = base()
    ready(ai)
    rig(w, field(w, 32, 8))
    for f in (field(w, 20, 6), field(w, 16, 12)):
        f.reserve = 0.0
    field(w, 30, 56).cx, field(w, 30, 56).cy = 30, 40       # (a second one within reach)
    ai._rig_spots = lambda f, x, y: [(29, 39)] if f.cx == 30 else []
    ai.enemy_guess = (T(62), T(62))
    w.time = 1000.0                                         # (contested fields are open)
    assert ai._far_rig(w.buildings_of(0)) is not None
    assert plan(w, ai) == ("oil_rig", True)
    ai._rig_spots = lambda f, x, y: []
    assert plan(w, ai) == ("refinery", True)
    field(w, 32, 8).reserve = 30.0 * 250                    # (soon dry: not worth one)
    assert ai._far_rig(w.buildings_of(0)) is None


def test_refineries_at_dry_fields_do_not_forbid_one_at_the_new_field():
    w, ai, _ = base()
    ready(ai)
    ai._rig_candidate = lambda *a, **k: None
    rig(w, field(w, 30, 56))
    for f in (field(w, 20, 6), field(w, 16, 12)):
        f.reserve = 0.0
    w.spawn_building(0, "refinery", 14, 4)
    w.spawn_building(0, "refinery", 10, 20)
    assert ai._spare_refineries(w.buildings_of(0)) == 3
    assert plan(w, ai) == ("refinery", True)
    field(w, 20, 6).reserve = 30000.0
    rig(w, field(w, 20, 6))                                 # (they still have work there)
    assert ai._spare_refineries(w.buildings_of(0)) == 0
    assert plan(w, ai)[0] != "refinery"


# -- which field -----------------------------------------------------------------------------------
def test_a_lost_field_rests_shorter_while_oil_is_short_and_longer_each_time():
    w, ai, _ = base()
    ready(ai)
    f = field(w, 32, 8)
    only_fields(w, ai, lambda d: abs(d - field_dist(ai, f)) < 0.1)
    assert field_dist(ai, f) > ai_mod.NEAR_FIELD_TILES
    b = rig(w, f)
    ai._think_intel()
    w.kill(b)
    ai._think_intel()
    assert ai.field_losses == {f.id: 1}
    ai.seen_units.clear()
    assert candidate(ai) is None
    w.time += ai_mod.FIELD_REST_SHORT_S
    assert candidate(ai) == f.id                            # (no rig at all: back soon)
    ai.field_losses[f.id] = 3
    assert candidate(ai) is None
    w.time += 2 * ai_mod.FIELD_REST_SHORT_S
    assert candidate(ai) == f.id
    ai.field_losses[f.id] = 99
    assert candidate(ai) is None                            # ... but never longer than the old rest
    w.time = ai.field_lost[f.id] + ai_mod.FIELD_REST_S
    assert candidate(ai) == f.id


def test_a_site_shot_between_two_looks_counts_as_lost():
    w, ai, _ = base(oil=5000.0)
    f = field(w, 32, 8)
    only_fields(w, ai, lambda d: abs(d - field_dist(ai, f)) < 0.1)
    d = next(u for u in w.units_of(0) if u.role == "bulldozer")
    assert ai._try_build(d, "oil_rig", w.buildings_of(0))
    site = w.field_rig(f.id, 0)
    assert w.begin_construction(site) == ""          # (a blueprint cannot be shot)
    w.kill(site)
    assert candidate(ai) is None
    ai._think_intel()
    assert ai.field_losses == {f.id: 1} and f.id not in ai.own_rigs
    w.time += ai_mod.FIELD_REST_SHORT_S
    assert candidate(ai) == f.id


@pytest.mark.parametrize("diff", ["easy", "hard"])
def test_with_enough_rigs_or_on_easy_a_lost_field_rests_as_long_as_ever(diff):
    w, ai, _ = base(diff=diff)
    if diff == "hard":
        for c in ((20, 6), (16, 12), (30, 56)):
            rig(w, field(w, *c))
    f = field(w, 32, 8)
    ai.field_lost[f.id], ai.field_losses[f.id] = w.time, 1
    w.time += ai_mod.FIELD_REST_S - 1.0
    assert candidate(ai) != f.id
    w.time += 1.0
    if diff == "hard":
        assert candidate(ai) == f.id


def test_no_bulldozer_goes_where_an_armed_enemy_was_just_seen():
    w, ai, _ = base()
    f = field(w, 32, 8)
    only_fields(w, ai, lambda d: d > 17)
    assert candidate(ai) == f.id
    u = see(w, ai, "buggy", 34, 10)
    assert candidate(ai) != f.id
    ai.seen_units[u.id][1] = w.time - ai_mod.FIELD_WATCH_S
    assert candidate(ai) == f.id                            # (long gone)
    ai.seen_units.clear()
    see(w, ai, "harvester", 34, 10)
    see(w, ai, "light_heli", 34, 10)                        # (no guns; an aircraft is anywhere)
    assert candidate(ai) == f.id
    see(w, ai, "buggy", 18, 8)
    assert not ai._watched(T(18), T(8))                     # (building sites at home go on)


def test_a_rig_next_to_the_base_waits_until_the_raider_is_gone():
    w, ai, _ = base()
    f = field(w, 20, 6)
    only_fields(w, ai, lambda d: abs(d - field_dist(ai, f)) < 0.1)
    assert ai._rig_candidate_uncached(False) is not None
    u = see(w, ai, "light_tank", 24, 8)
    assert ai._rig_candidate_uncached(False) is None
    ai.seen_units[u.id][1] = w.time - ai_mod.FIELD_WATCH_NEAR_S
    assert ai._rig_candidate_uncached(False) is not None


def far_side(diff="hard", army=True):
    """Only the field (30, 56) is left: nearer to the enemy, but not at his base."""
    w, ai, _ = base(diff=diff)
    ready(ai, army)
    f = field(w, 30, 56)
    only_fields(w, ai, lambda d: d > 45)
    ai.known_buildings[1] = ["main_building", T(55), T(55), 54, 54, 3, 3, w.time, 1]
    d_enemy = ai_mod._dist(f.cx, f.cy, 54.5, 54.5)
    assert field_dist(ai, f) > ai_mod.EXPANSION_RATIO_LOW_OIL * d_enemy > 20
    return w, ai, f


@pytest.mark.parametrize("diff,army,claimed", [("hard", True, True), ("hard", False, False),
                                               ("normal", True, False), ("easy", True, False)])
def test_a_field_on_the_enemys_side_only_when_short_and_with_an_army(diff, army, claimed):
    w, ai, f = far_side(diff, army)
    ai._tile_visible = lambda x, y: True
    assert (candidate(ai) == f.id) == claimed
    f.reserve = 5000.0
    assert candidate(ai) is None                            # not worth it (and his home fields stay his)
    f.reserve = 30000.0
    ai._lasting_rigs = lambda: 3                            # (enough of them)
    w.time = 1000.0
    assert candidate(ai) is None


@pytest.mark.parametrize("diff", ["normal", "hard"])
def test_a_contested_field_is_looked_at_only_after_a_loss(diff):
    w, ai, _ = base(diff=diff)
    ready(ai)
    f = field(w, 30, 56)
    only_fields(w, ai, lambda d: d > 45)
    w.time = 1000.0                                         # (contested fields are open)
    x, y = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
    ai.enemy_guess = (x + field_dist(ai, f) * TILE, y)      # (just as far from the enemy)
    ai._tile_visible = lambda x, y: False
    assert candidate(ai) == f.id
    ai.field_lost[f.id], ai.field_losses[f.id] = w.time, 1
    w.time += ai_mod.FIELD_REST_SHORT_S
    assert candidate(ai) is None and ai.claim_wish == (f.id if diff == "hard" else None)
    w.time += ai_mod.FIELD_REST_S
    assert candidate(ai) == (None if diff == "hard" else f.id)
    ai._tile_visible = lambda x, y: True
    assert candidate(ai) == f.id


def test_a_field_next_to_another_enemy_is_his_too():
    w, ai, _ = base()
    ready(ai)
    f = field(w, 30, 56)
    only_fields(w, ai, lambda d: d > 45)
    ai.enemy_guess = (T(63), T(2))                          # (the nearest enemy, not this one)
    assert candidate(ai) == f.id
    w.players.append(type(w.players[1])(2, "raiders", True, 0))
    w.map.start_positions.append((60, 2))
    ai._tile_visible = lambda x, y: False
    assert candidate(ai) is None and ai.claim_wish == f.id


def test_the_way_to_a_far_field_does_not_lead_past_a_base():
    w, ai, f = far_side()
    assert ai._far_field_ok(T(30), T(56)) and not ai._far_field_ok(T(44), T(54))
    w.map.start_positions[1] = (18, 34)
    assert not ai._far_field_ok(T(30), T(56))
    w.players[1].defeated = True
    assert ai._far_field_ok(T(30), T(56))


def test_an_allys_home_fields_stay_his_but_the_way_may_lead_past_him():
    w, ai, f = far_side()
    w.players.append(type(w.players[1])(2, "raiders", True, 0))
    w.map.start_positions.append((18, 34))
    assert not ai._far_field_ok(T(30), T(56))
    w.allied = lambda a, b: {a, b} == {0, 2}
    assert ai._far_field_ok(T(30), T(56)) and not ai._far_field_ok(T(30), T(38))


def test_the_escort_looks_at_a_far_field_before_the_rig_is_paid():
    w, ai, f = far_side()
    seen = [False]
    ai._tile_visible = lambda x, y: seen[0]
    assert candidate(ai) is None and ai.claim_wish == f.id
    home = [w.spawn_unit(0, "soldier", T(10 + i), T(30)) for i in range(9)]
    left = ai._manage_escort(home, False)
    assert len(ai.escort) == 3 and len(left) == 6 and ai.claim == [f.id, w.time]
    x, y = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
    guard = w.get(ai.escort[0])
    assert guard.order == "move" and ai_mod._dist(*guard.goal, x, y) < 6 * TILE
    # saved with the game
    ai2 = AIController.from_dict(w, json.loads(json.dumps(ai.to_dict())))
    assert (ai2.claim, ai2.claim_wish) == (ai.claim, ai.claim_wish)
    # there: an armed enemy next to it still forbids the rig, the escort stays on it
    seen[0] = True
    foe = see(w, ai, "buggy", 32, 58)
    assert candidate(ai) is None and ai.claim_wish == f.id
    del ai.seen_units[foe.id]
    w.kill(foe)
    assert candidate(ai) == f.id and ai.claim_wish is None
    # in sight, but no oil or no bulldozer yet: they stay, for ``CLAIM_S`` at most
    since = ai.claim[1]
    w.time += 5.0
    ai._manage_escort(left, False)
    assert ai.claim == [f.id, since] and len(ai.escort) == 3
    # its site keeps them there
    b = rig(w, f, complete=False)
    ai._manage_escort(left, False)
    assert ai.claim is None and ai._contested_rig() is b and len(ai.escort) == 3


def test_a_far_field_nobody_gets_to_is_given_up():
    w, ai, f = far_side()
    ai._tile_visible = lambda x, y: False
    assert candidate(ai) is None and ai.claim_wish == f.id
    ai.staging = (T(14), T(14))
    ai._manage_escort([], False)
    w.time += 2 * ai_mod.CLAIM_S
    ai._manage_escort([w.spawn_unit(0, "soldier", T(10 + i), T(30)) for i in range(9)], False)
    assert ai.claim == [f.id, w.time] and ai.escort         # (the time runs from their start)
    w.time += ai_mod.CLAIM_S + 1.0
    ai._manage_escort([], False)
    assert ai.claim is None and ai.escort == [] and ai.field_losses == {f.id: 1}
    assert candidate(ai) is None and ai.claim_wish is None


def test_far_fields_come_after_every_other_one():
    w, ai, f = far_side()
    ai._tile_visible = lambda x, y: True
    field(w, 32, 8).reserve = 30000.0
    assert candidate(ai) == field(w, 32, 8).id
    rig(w, field(w, 32, 8))
    assert candidate(ai) is None                            # (a full rig: not that early)
    w.time = 1000.0
    assert candidate(ai) == f.id


def test_a_pocket_between_cliffs_next_to_the_field_does_not_forbid_it(monkeypatch):
    w, ai, _ = base()
    f = field(w, 20, 6)
    only_fields(w, ai, lambda d: abs(d - field_dist(ai, f)) < 0.1)
    real = ai._component
    x, y = ai._rig_spots(f, *ai._base_centre())[0]
    pocket = ai._ring_passable(x, y, 2, 2)
    monkeypatch.setattr(ai, "_component", lambda tx, ty: 77 if (tx, ty) == pocket else real(tx, ty))
    assert ai._rig_candidate_uncached(False) is not None
    monkeypatch.setattr(ai, "_component", lambda tx, ty: 77 if abs(tx - 20) < 6 else real(tx, ty))
    assert ai._rig_candidate_uncached(False) is None        # (no way at all)
    easy = AIController(w, 0, "easy")
    monkeypatch.setattr(easy, "_component", lambda tx, ty: 77 if (tx, ty) == pocket else real(tx, ty))
    assert easy._rig_candidate_uncached(False) is None      # (as it always was)


# -- the bulldozers --------------------------------------------------------------------------------
def test_a_far_site_waits_while_the_enemy_stands_there():
    w, ai, _ = base(oil=0.0)
    d = next(u for u in w.units_of(0) if u.role == "bulldozer")
    b = rig(w, field(w, 32, 8), complete=False)
    foe = see(w, ai, "buggy", 36, 8)
    ai._think_economy()
    assert d.order != "build"
    w.kill(foe)
    w.cmd_stop([d.id])
    ai.seen_units.clear()
    ai._think_economy()
    assert d.order == "build" and d.build_id == b.id
    # one that is at work there leaves
    d.x, d.y = T(34), T(12)
    see(w, ai, "buggy", 36, 12)
    w.update(0.05)
    ai._think_economy()
    assert d.order != "build"


@pytest.mark.parametrize("role,diff", [("refinery", "hard"), ("oil_rig", "normal")])
def test_an_enemy_beside_the_road_does_not_cost_the_site(role, diff):
    """The site decides whether a bulldozer turns round, not the place where it is just now."""
    w, ai, f = far_side(diff)
    site = rig(w, f, complete=False) if role == "oil_rig" else \
        w.spawn_building(0, role, 30, 54, complete=False)
    d = w.spawn_unit(0, "bulldozer", T(24), T(36))
    w.cmd_resume_build([d.id], site.id)
    see(w, ai, "buggy", 26, 36)
    ai._enemy_armed_near = lambda x, y, r: ai_mod._dist(x, y, T(26), T(36)) < r
    assert ai._watched(d.x, d.y) and not ai._watched(site.x, site.y)
    for _ in range(12):
        ai._think_economy()
        assert d.order == "build" and d.build_id == site.id
    assert ai.site_attempts.get(site.id, 0) == 0 and site.id not in ai.blacklist


def test_the_escort_of_a_rig_near_any_enemy_stays():
    """With three or more players the nearest enemy is not the only one next to a field."""
    w, ai, f = far_side()
    b = rig(w, f, complete=False)
    ex, ey = ai._enemy_base()
    ai._enemy_base = lambda: (T(200), T(2))                  # (the one the army goes for)
    assert not ai._contested(b.x, b.y)
    w.players.append(type(w.players[1])(2, "raiders", True, 0))
    w.map.start_positions.append((int(ex // TILE), int(ey // TILE)))
    assert ai._contested(b.x, b.y)
    ai.prof = PROFILES["normal"]
    assert not ai._contested(b.x, b.y)


def test_a_broke_side_takes_the_last_field_whoever_lives_next_to_it():
    w, ai, f = far_side(army=False)
    ai._enemy_base = lambda: (T(200), T(2))
    ai._tile_visible = lambda x, y: True
    w.players.append(type(w.players[1])(2, "raiders", True, 0))
    w.map.start_positions.append((f.cx + 4, f.cy + 4))
    assert ai._lasting_rigs() == 0 and candidate(ai) == f.id
    rig(w, field(w, 20, 6), 30000.0)
    assert ai._lasting_rigs() == 1 and candidate(ai) is None


def test_a_site_given_up_frees_the_field():
    w, ai, _ = base(oil=0.0)
    f = field(w, 32, 8)
    b = rig(w, f, complete=False)
    ai.site_attempts[b.id] = 6
    ai._think_economy()
    assert w.field_rig(f.id) is None and b.id in ai.blacklist


# -- saved with the game ---------------------------------------------------------------------------
def test_the_losses_are_saved_and_an_old_save_loads():
    w, ai, _ = base()
    ai.field_losses = {4: 2, 7: 1}
    d = json.loads(json.dumps(ai.to_dict()))
    assert AIController.from_dict(w, d).field_losses == {4: 2, 7: 1}
    del d["field_losses"]
    assert AIController.from_dict(w, d).field_losses == {}
