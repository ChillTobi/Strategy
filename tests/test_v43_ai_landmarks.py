"""AI regressions on generator 4 maps (ARCHITECTURE.md section 40).

1. A landmark squad never strips the army below what the next wave needs:
   no fresh landmark job while the first wave is due, squads only out of the
   home fighters above ``_wave_size()``, and the landmark garrisons stay a
   minor share of the army (seed 7, medium, hard: the first wave slipped from
   ~180 s to 415 s when 6 of 7 riflemen walked into a military base).
2. A uranium trip is called off when visible enemy bulldozers take the last
   loads first (no stuck order, no "No uranium left" for the AI's dozer), and
   a trip that fails all the same sends the dozer home and rests the source.
"""
import json

from wasteland import data
from wasteland.ai import (LANDMARK_ARMY_SHARE, LANDMARK_SQUAD_MILITARY, LANDMARK_WAVE_MARGIN,
                          URANIUM_RETRY_S, AIController)
from wasteland.settings import SIM_DT, TILE

from test_v34_landmarks_sim import T, base, centre, collect, lm_arena, run, site, take

# exceptions inside the AI must fail the tests
AIController.strict = True


# ---------------------------------------------------------------------------
# landmark squads
# ---------------------------------------------------------------------------
def _landmark_ai(n, dif="hard"):
    w = lm_arena()
    base(w, 1, hq=(14, 10), plant=(20, 14))
    for p in w.players:
        p.explored[:] = b"\x01" * len(p.explored)
    ai = AIController(w, 1, dif)
    sol = [w.spawn_unit(1, "soldier", T(16 + i % 5), T(16 + i // 5)) for i in range(n)]
    w.time = 400.0
    return w, ai, sol


def _garrisoned(w, pid=1):
    """Own infantry inside landmarks or walking there."""
    lm = {st["id"] for st in w.landmark_sites()}
    n = sum(1 for u in w.units_of(pid) if u.garrison_site in lm)
    for st in w.landmark_sites():
        b = w.get(st["bid"]) if st["bid"] is not None else None
        if b is not None and b.owner == pid:
            n += sum(1 for p in b.passengers if p.is_infantry)
    return n


def test_no_fresh_landmark_squad_while_the_first_wave_is_due():
    w, ai, sol = _landmark_ai(12)
    assert ai.wave_no == 0
    for due in (w.time + LANDMARK_WAVE_MARGIN - 1.0, w.time, w.time - 100.0):
        ai.next_attack_t = due
        home = ai._manage_landmarks(list(sol), False)
        assert len(home) == len(sol) and _garrisoned(w) == 0
        assert ai.landmark_garrisons == 0 and ai.loot_grabs == 0
    # ... once the first wave is out of the way, the squad goes
    ai.next_attack_t = w.time + LANDMARK_WAVE_MARGIN + 1.0
    home = ai._manage_landmarks(list(sol), False)
    assert ai.landmark_garrisons == LANDMARK_SQUAD_MILITARY
    assert len(home) == len(sol) - LANDMARK_SQUAD_MILITARY


def test_landmark_squads_only_come_out_of_the_spare_fighters():
    # the seed 7 situation: 7 riflemen, a first wave of 6 - nothing to spare
    w, ai, sol = _landmark_ai(7)
    ai.next_attack_t = w.time + 300.0
    assert ai._wave_size() == 6
    home = ai._manage_landmarks(list(sol), False)
    assert len(home) == 7 and _garrisoned(w) == 0
    # 10 riflemen: 4 spare go (a weaker squad, topped up later), 6 stay
    w, ai, sol = _landmark_ai(10)
    ai.next_attack_t = w.time + 300.0
    home = ai._manage_landmarks(list(sol), False)
    assert _garrisoned(w) == 4 and len(home) == 6
    assert sum(1 for u in home if ai._is_fighter(u)) >= ai._wave_size()
    # later waves are bigger: wave 3 of a hard AI needs 12
    w, ai, sol = _landmark_ai(14)
    ai.wave_no = 2
    ai.next_attack_t = w.time + 300.0
    assert ai._wave_size() == 12
    home = ai._manage_landmarks(list(sol), False)
    assert _garrisoned(w) == 2 and len(home) == 12


def test_landmark_garrisons_stay_a_minor_share_of_the_army():
    w, ai, sol = _landmark_ai(30)
    ai.next_attack_t = w.time + 300.0
    cap = max(LANDMARK_SQUAD_MILITARY, int(30 * LANDMARK_ARMY_SHARE))
    assert cap == 10
    for _ in range(4):
        home = ai._manage_landmarks([u for u in sol if u.alive and u.carried_by is None
                                     and u.garrison_site is None], False)
        run(w, 25.0)
    assert len(ai._manage_landmarks(home, False)) == len(home)
    assert sum(1 for st in w.landmark_sites()
               if st["bid"] is not None and w.get(st["bid"]).owner == 1) == 2
    assert _garrisoned(w) == cap == ai.landmark_garrisons
    assert sum(1 for u in home if ai._is_fighter(u)) >= ai._wave_size()


def test_landmark_budget_counts_held_garrisons():
    """Riflemen already inside landmarks count against the share."""
    w, ai, sol = _landmark_ai(8)
    ai.next_attack_t = w.time + 300.0
    take(w, 1, "military", 6)
    # army 14: share max(6, 4) = 6 - the military base already holds 6
    assert ai._manage_landmarks(list(sol), False) == sol
    assert _garrisoned(w) == 6 and ai.landmark_garrisons == 0


# ---------------------------------------------------------------------------
# uranium races
# ---------------------------------------------------------------------------
def _uranium_ai(fog=False):
    w = lm_arena(fog=fog)
    base(w, 1, hq=(48, 28), plant=(54, 36))
    for p in w.players:
        p.explored[:] = b"\x01" * len(p.explored)
    ai = AIController(w, 1, "normal")
    d1 = w.spawn_unit(1, "bulldozer", T(50), T(33))
    d2 = w.spawn_unit(1, "bulldozer", T(51), T(33))
    w.time = 400.0
    ai.threat_t = -1e9
    ai.planned = None
    return w, ai, [d1, d2]


def _enemy_loading(w, st):
    """An enemy bulldozer that has started loading at the plant."""
    cx, cy = centre(st)
    e = w.spawn_unit(0, "bulldozer", cx - 3 * TILE, cy)
    assert w.cmd_take_uranium([e.id], st["id"]) == 1
    collect(w, 20.0, lambda: e.uranium_t > 0.0)
    assert e.uranium_t > 0.0
    return e


def test_ai_calls_off_a_trip_when_the_enemy_loads_the_last_uranium():
    w, ai, dz = _uranium_ai()
    st = site(w, "nuclear")
    st["uranium"] = 1
    ai._manage_uranium(dz, w.buildings_of(1))
    assert ai.uranium_trips == 1
    d = next(u for u in dz if u.order == "take_uranium")
    run(w, 2.0)
    e = _enemy_loading(w, st)
    w.drain_events()
    ai._manage_uranium(dz, w.buildings_of(1))
    assert d.order != "take_uranium" and ai.uranium_job is None
    assert ai.uranium_aborts == 1 and ai.uranium_failed == {"s%d" % st["id"]: w.time}
    evs = collect(w, 15.0, lambda: e.uranium == 1)
    assert e.uranium == 1 and st["uranium"] == 0
    assert not [v for v in evs if v["type"] == "cannot_move" and v.get("pid") == 1]
    # nothing is tried again while the source rests (and the plant is empty)
    for _ in range(3):
        ai._manage_uranium(dz, w.buildings_of(1))
    assert ai.uranium_trips == 1
    # (saved)
    ai2 = AIController.from_dict(w, json.loads(json.dumps(ai.to_dict())))
    assert ai2.uranium_aborts == 1 and ai2.uranium_failed == ai.uranium_failed


def test_ai_keeps_its_trip_while_loads_are_left_or_it_loads_first():
    w, ai, dz = _uranium_ai()
    st = site(w, "nuclear")
    st["uranium"] = 2                       # one for the enemy, one for us
    ai._manage_uranium(dz, w.buildings_of(1))
    d = next(u for u in dz if u.order == "take_uranium")
    _enemy_loading(w, st)
    ai._manage_uranium(dz, w.buildings_of(1))
    assert d.order == "take_uranium" and ai.uranium_aborts == 0
    # the last load: ours started loading first, it finishes first
    w2, ai2, dz2 = _uranium_ai()
    st2 = site(w2, "nuclear")
    st2["uranium"] = 1
    ai2._manage_uranium(dz2, w2.buildings_of(1))
    d2 = next(u for u in dz2 if u.order == "take_uranium")
    collect(w2, 40.0, lambda: d2.uranium_t > 1.0)
    assert d2.uranium_t > 1.0
    cx, cy = centre(st2)
    e = w2.spawn_unit(0, "bulldozer", cx - 3 * TILE, cy)
    w2.cmd_take_uranium([e.id], st2["id"])
    collect(w2, 5.0, lambda: e.uranium_t > 0.0)
    ai2._manage_uranium(dz2, w2.buildings_of(1))
    assert d2.order == "take_uranium" and ai2.uranium_aborts == 0
    collect(w2, 15.0, lambda: d2.uranium == 1)
    assert d2.uranium == 1


def test_ai_does_not_start_a_trip_to_uranium_the_enemy_is_taking():
    w, ai, dz = _uranium_ai()
    st = site(w, "nuclear")
    st["uranium"] = 1
    _enemy_loading(w, st)
    ai._manage_uranium(dz, w.buildings_of(1))
    assert ai.uranium_trips == 0 and all(d.order != "take_uranium" for d in dz)


def test_uranium_claims_respect_the_fog():
    w, ai, dz = _uranium_ai(fog=True)
    st = site(w, "nuclear")
    st["uranium"] = 1
    e = _enemy_loading(w, st)
    run(w, SIM_DT)
    assert not w.is_visible_to(e, 1)
    assert ai._uranium_claims(dz[0], st["id"], None) == 0
    # an own scout next to the plant sees it
    cx, cy = centre(st)
    w.spawn_unit(1, "soldier", e.x - 3 * TILE, e.y)
    run(w, 0.5)
    assert w.is_visible_to(e, 1)
    assert ai._uranium_claims(dz[0], st["id"], None) == 1


def test_a_trip_that_fails_anyway_sends_the_dozer_home():
    """An enemy took the last load unseen (fog): the world refuses the trip,
    the AI rests the source and the dozer drives back to work."""
    w, ai, dz = _uranium_ai()
    st = site(w, "nuclear")
    ai._manage_uranium(dz, w.buildings_of(1))
    d = next(u for u in dz if u.order == "take_uranium")
    collect(w, 40.0, lambda: d.uranium_t > 0.0)
    st["uranium"] = 0                       # (gone)
    evs = collect(w, 1.0, lambda: d.order != "take_uranium")
    # (the world refuses it; an idle dozer in the radiation steps out of it)
    assert [v["reason"] for v in evs if v["type"] == "cannot_move"] == ["No uranium left"]
    assert d.order in ("idle", "move")
    ai._manage_uranium(dz, w.buildings_of(1))
    assert ai.uranium_job is None and ai.uranium_failed == {"s%d" % st["id"]: w.time}
    hq = ai._hq()
    assert d.order == "move" and d.moving
    collect(w, 40.0, lambda: not d.moving)
    assert abs(d.x - hq.x) + abs(d.y - hq.y) < 10 * TILE
    assert not w.in_radiation(d)
    w.time += URANIUM_RETRY_S + 1.0
    st["uranium"] = data.URANIUM_PER_SITE
    ai.planned = None
    ai._manage_uranium(dz, w.buildings_of(1))
    assert ai.uranium_trips == 2


def test_two_ais_loading_the_last_uranium_in_step_never_both_give_up():
    """Both dozers started loading the same tick: the world loads the lower
    id first, so only the other AI calls its trip off (no livelock where
    both rest the plant and nobody gets the last load)."""
    w, ai, dz = _uranium_ai()
    st = site(w, "nuclear")
    st["uranium"] = 1
    cx, cy = centre(st)
    e = w.spawn_unit(0, "bulldozer", cx - 3 * TILE, cy)      # (a higher id)
    ai0 = AIController(w, 0, "normal")
    d = dz[0]
    d.x, d.y = cx + 3 * TILE, cy
    for u in (d, e):
        u.order, u.uranium_site, u.uranium_drop, u.uranium_t = "take_uranium", st["id"], None, 1.5
    assert d.id < e.id
    assert ai._uranium_claims(d, st["id"], None) == 0         # ours loads first
    assert ai0._uranium_claims(e, st["id"], None) == 1        # theirs gives up
    e.uranium_t = 1.6                                         # loading longer: first
    assert ai._uranium_claims(d, st["id"], None) == 1
    assert ai0._uranium_claims(e, st["id"], None) == 0


def test_radiation_escape_never_ends_in_a_fire_or_back_in_the_zone():
    """The escape point burns and the nearest unburnt tile lies back inside
    the zone: the unit goes to a tile with neither (it would stand in the
    radiation otherwise)."""
    w, ai, dz = _uranium_ai()
    st = site(w, "nuclear")
    cx, cy = centre(st)
    u = w.spawn_unit(1, "soldier", cx + 3 * TILE, cy)
    u.order = "guard"
    run(w, 0.5)
    assert w.in_radiation(u)
    spot = w.radiation_escape(u)
    for dx, dy in ((0, 0), (0, -2), (0, 2), (2, 0), (2, -2), (2, 2), (0, -4), (0, 4)):
        w.add_fire(0, spot[0] + dx * TILE, spot[1] + dy * TILE, data.BARREL_FIRE)
    run(w, SIM_DT)
    pf = w.pf
    assert pf.burning(int(spot[0] // TILE), int(spot[1] // TILE))
    u.order = "guard"
    ai._escape_radiation([u])
    assert u.order == "move" and ai.rad_escapes == 1
    gx, gy = u.goal
    assert not pf.burning(int(gx // TILE), int(gy // TILE))
    assert w.radiation_at(gx, gy) == 0.0
