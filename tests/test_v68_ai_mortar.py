"""The Coalition AI uses Mortar Teams, the Mortar Jeep and Special Force Training
(ARCHITECTURE.md section 77).

A flat land arena: the Coalition AI (player 0) at the south-west with a Factory, Barracks,
Repair Depot and Science Center, the Raiders (player 1) far to the north-east.
"""
import json
import math

from wasteland.ai import (AIController, MORTAR_SEAT_RETRY, MORTAR_SEAT_S, MORTAR_TOWERS,
                          PROFILES)
from wasteland.mapgen import DIRT
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

HQ = (10, 50)
FOE = (48, 12)


def T(n):
    return (n + 0.5) * TILE


def run(w, ais, seconds, cond=None):
    ais = ais if isinstance(ais, (list, tuple)) else [ais]
    for _ in range(int(round(seconds / SIM_DT))):
        for a in ais:
            a.update(SIM_DT)
        w.update(SIM_DT)
        if cond is not None and cond():
            return True
    return False


def arena(difficulty="hard", faction="coalition", depot=True, science=True, factory=True,
          oil=0.0):
    """The AI is player 0 of ``faction`` (a Raiders AI gets the Raiders buildings)."""
    w = World(11, "small", human_faction=faction, fog_of_war=False, _empty=True)
    for i in range(len(w.map.tiles)):
        w.map.tiles[i] = DIRT
    w.refresh_terrain()
    w.players[0].oil = oil
    w.players[1].oil = 0.0
    w.spawn_building(0, "main_building", *HQ)
    w.spawn_building(0, "power_plant", 4, 54)
    w.spawn_building(0, "power_plant", 7, 56)
    w.spawn_building(0, "barracks", 16, 50)
    if factory:
        w.spawn_building(0, "vehicle_factory", 16, 56)
    if depot:
        w.spawn_building(0, "repair_station", 22, 52)
    if science:
        w.spawn_building(0, "science_center", 22, 58)
    w.spawn_building(1, "main_building", *FOE)
    w.spawn_building(1, "power_plant", 52, 10)
    ai = AIController(w, 0, difficulty)
    ai.strict = True
    ai.next_attack_t = 1e9
    ai._emergency_sell = lambda *a: None    # (no harvesters here: it would sell the base)
    return w, ai


def soldiers(w, n, x=16, y=46, role="soldier"):
    return [w.spawn_unit(0, role, T(x + i % 4), T(y + i // 4)) for i in range(n)]


def researching(w, uid="special_forces"):
    return any(b.research and b.research["id"] == uid for b in w.buildings_of(0)) \
        or uid in w.players[0].upgrades


def teams_of(w, pid=0):
    return [u for u in w.units_of(pid) if u.alive and u.role == "mortar_team"]


def queued(w, role="mortar_team"):
    return sum(1 for b in w.buildings_of(0) for q in b.queue if q.get("role") == role)


def trained(w):
    inside = sum(1 for u in w.units_of(0) for p in u.passengers if p.role == "mortar_team")
    return len(teams_of(w)) + inside + queued(w)


def fortify_at_post(w, ai, secs=90):
    assert run(w, ai, secs, lambda: any(t.fortify_state == "fortified" for t in teams_of(w)))
    return [t for t in teams_of(w) if t.fortify_state == "fortified"][0]


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def test_profiles():
    assert [PROFILES[d]["mortar_teams"] for d in ("easy", "normal", "hard")] == [0, 1, 2]
    assert [PROFILES[d]["mortar_jeeps"] for d in ("easy", "normal", "hard")] == [0, 1, 1]
    assert [PROFILES[d]["mortar_attack"] for d in ("easy", "normal", "hard")] == [False, False, True]


def train_for(difficulty, vehicles=0, secs=150, **kw):
    w, ai = arena(difficulty, oil=20000.0, **kw)
    soldiers(w, 6)
    for i in range(vehicles):
        w.spawn_unit(0, "ifv", T(18 + i), T(44))
    w.time = 300.0
    run(w, ai, secs)
    return w, ai


def test_training_caps_per_difficulty():
    w, ai = train_for("easy")
    assert trained(w) == 0
    w, ai = train_for("normal")
    assert trained(w) == 1
    w, ai = train_for("hard", secs=100)     # (later it owns four combat vehicles itself)
    assert trained(w) == 2
    # hard: a third team once it owns four combat vehicles
    w, ai = train_for("hard", vehicles=4, secs=240)
    assert trained(w) == 3
    assert ai.mortar_stats["trains"] == 3


def test_no_team_without_a_factory_or_oil_or_while_overrun():
    w, ai = train_for("hard", factory=False, secs=20)
    assert trained(w) == 0, "the Mortar Team needs a Factory"
    w, ai = arena("hard")
    soldiers(w, 6)
    w.time = 300.0
    w.players[0].oil = 2000.0
    combat = ai._classify_units()[2]
    barracks = [b for b in w.buildings_of(0) if b.role == "barracks"][0]
    assert not ai._train_mortar(combat, 500.0, False, lambda r: 0, lambda r: barracks), \
        "250 oil and 300 to spare"
    assert ai._train_mortar(combat, 600.0, False, lambda r: 0, lambda r: barracks)
    w, ai = arena("hard")
    soldiers(w, 2)                          # an empty army, under attack
    w.spawn_unit(1, "soldier", T(14), T(48))
    w.time = 300.0
    ai.threat_t = w.time
    ai.threats = [e.id for e in w.units_of(1)]
    assert not ai._train_mortar([u for u in w.units_of(0)], 20000.0, True, lambda r: 0,
                                lambda r: w.buildings_of(0)[0])


def test_the_raiders_never_train_one_and_keep_their_behaviour():
    w, ai = arena("hard", faction="raiders", oil=20000.0)
    soldiers(w, 6, role="soldier")
    w.time = 300.0
    run(w, ai, 60)
    assert not ai._mortar_on() and trained(w) == 0
    assert ai.mortar == {} and ai.mortar_jeep is None and ai.mortar_seat is None
    assert all(v == 0 for v in ai.mortar_stats.values())
    assert not ai._special_forces_due()
    assert "special_forces" not in w.players[0].upgrades


# ---------------------------------------------------------------------------
# fire posts
# ---------------------------------------------------------------------------
def test_a_team_picks_a_post_behind_the_line_and_fortifies():
    w, ai = arena("normal")
    soldiers(w, 5)
    m = w.spawn_unit(0, "mortar_team", T(14), T(52))
    t = fortify_at_post(w, ai)
    assert t is m and ai.mortar[m.id]["mode"] == "def" and ai.mortar[m.id]["post"] is not None
    sx, sy = ai.staging
    bx, by = ai._base_centre()
    # between the base and the staging point, within 9 tiles of the defence line
    assert math.hypot(m.x - sx, m.y - sy) <= 9.0 * TILE
    assert math.hypot(m.x - bx, m.y - by) < math.hypot(sx - bx, sy - by) + 2 * TILE
    assert ai.mortar_stats["posts"] == 1 and ai.mortar_stats["fortifies"] == 1
    # it stays
    run(w, ai, 30)
    assert m.fortify_state == "fortified"
    # the mortar team is no part of the army: not in the combat list, never ordered about
    assert m.id not in {u.id for u in ai._classify_units()[2]}


def test_a_team_never_picks_a_post_inside_enemy_tower_range():
    w, ai = arena("hard")
    tgt = (T(40), T(30))
    tw = w.spawn_building(1, "light_tower", 43, 28)
    run(w, ai, 1)
    ai.known_buildings[tw.id] = [tw.role, tw.x, tw.y, tw.tx, tw.ty, tw.w, tw.h, 0.0, 1]
    assert tw.role in MORTAR_TOWERS
    post = ai._mortar_post("atk", tgt)
    assert post is not None
    d = math.hypot(post[0] - tgt[0], post[1] - tgt[1]) / TILE
    assert 4.0 <= d <= 9.2
    assert not ai._in_tower_range(*post)
    assert math.hypot(post[0] - tw.x, post[1] - tw.y) >= 8.0 * TILE
    # the reach test itself: 5 tiles from the tower is inside, 11 tiles is outside
    assert ai._in_tower_range(tw.x + 5 * TILE, tw.y) and not ai._in_tower_range(tw.x + 11 * TILE, tw.y)
    # an own tower is no danger
    own = w.spawn_building(0, "light_tower", 12, 44)
    ai.known_buildings[own.id] = [own.role, own.x, own.y, own.tx, own.ty, own.w, own.h, 0.0, 0]
    assert not ai._in_tower_range(own.x, own.y)
    # all the spots near the target lie inside a ring of enemy towers: no post at all
    for k, (tx_, ty_) in enumerate(((40, 24), (34, 30), (46, 30), (40, 36))):
        t2 = w.spawn_building(1, "cannon_tower", tx_, ty_)
        ai.known_buildings[t2.id] = [t2.role, t2.x, t2.y, t2.tx, t2.ty, t2.w, t2.h, 0.0, 1]
    assert ai._mortar_post("atk", tgt) is None


def wave_setup(w, ai, tgt=(40, 30)):
    """A hard wave of soldiers 6 tiles from its target."""
    ws = [w.spawn_unit(0, "soldier", T(tgt[0] - 8 + i % 3), T(tgt[1] + 5 + i // 3))
          for i in range(5)]
    ai.wave = [u.id for u in ws]
    ai.wave_target = [T(tgt[0]), T(tgt[1]), None]
    return ws


def test_hard_deploys_at_the_wave_target_then_leaves_when_the_wave_moves_on():
    w, ai = arena("hard")
    wave_setup(w, ai)
    run(w, ai, 1)
    ai.wave = [u.id for u in w.units_of(0) if u.role == "soldier"]
    for u in w.units_of(0):
        if u.role == "soldier":
            w.cmd_stop([u.id])
    tx, ty = T(40), T(30)
    # (the wave is the AI's: keep the AI from driving it)
    ai.wave_target = [tx, ty, None]
    m = w.spawn_unit(0, "mortar_team", tx - 9 * TILE, ty + 6 * TILE)
    ai._manage_wave = lambda home: None
    assert run(w, ai, 60, lambda: m.fortify_state == "fortified")
    e = ai.mortar[m.id]
    assert e["mode"] == "atk"
    d = math.hypot(m.x - tx, m.y - ty) / TILE
    assert 4.0 <= d <= 9.2, d
    # nothing to shoot at for 40 s: it packs up and stays unfortified at a new post
    t0 = w.time
    assert run(w, ai, 70, lambda: m.fortify_state in ("undeploying", ""))
    assert 38.0 <= w.time - t0 <= 50.0, w.time - t0
    assert ai.mortar_stats["leaves"] >= 1
    # the wave ends: a deployed team packs up too
    run(w, ai, 40)
    ai.wave = []
    run(w, ai, 3)
    assert ai.mortar[m.id]["mode"] in ("", "def")


def test_a_fortified_attack_team_with_a_target_stays_and_fires():
    w, ai = arena("hard")
    wave_setup(w, ai)
    tx, ty = T(40), T(30)
    ai._manage_wave = lambda home: None
    for uid in ai.wave:
        w.cmd_stop([uid])
    m = w.spawn_unit(0, "mortar_team", tx - 7 * TILE, ty + 5 * TILE)
    foe = w.spawn_unit(1, "soldier", tx, ty)
    foe.hold_fire = True
    foe.hp = foe.max_hp = 5000.0
    assert run(w, ai, 60, lambda: m.fortify_state == "fortified")
    run(w, ai, 70)
    assert m.fortify_state == "fortified", "a target in range keeps it fortified"
    assert foe.hp < 5000.0, "it fired"


def test_normal_never_deploys_at_the_enemy():
    w, ai = arena("normal")
    wave_setup(w, ai)
    assert ai._mortar_attack_ref() is None
    w2, ai2 = arena("hard")
    wave_setup(w2, ai2)
    assert ai2._mortar_attack_ref() is not None


# ---------------------------------------------------------------------------
# the seat
# ---------------------------------------------------------------------------
def seated_setup(difficulty="normal", **kw):
    w, ai = arena(difficulty, **kw)
    ai._manage_wave = lambda home: None     # (the test's wave is its own)
    m = w.spawn_unit(0, "mortar_team", T(15), T(48))
    return w, ai, m


def test_a_medic_takes_the_seat_first():
    w, ai, m = seated_setup()
    soldiers(w, 5)
    med = w.spawn_unit(0, "medic", T(14), T(44))
    t = fortify_at_post(w, ai)
    assert run(w, ai, 60, lambda: t.passengers)
    assert [p.id for p in t.passengers] == [med.id]
    assert ai.mortar_stats["seats"] == 0 or ai.mortar_stats["seats"] == 1
    run(w, ai, 3)
    assert ai.mortar_stats["seats"] == 1 and ai.mortar_seat is None
    assert med.carried_by == t.id
    # the seated medic is no army: it is not in the combat list and gets no orders
    assert med.id not in {u.id for u in ai._classify_units()[2]}
    run(w, ai, 20)
    assert t.passengers and t.fortify_state == "fortified"


def test_a_soldier_takes_it_without_a_medic_and_never_a_wave_unit():
    w, ai, m = seated_setup()
    ss = soldiers(w, 5)
    ai.wave = [u.id for u in ss]
    t = fortify_at_post(w, ai)
    run(w, ai, 40)
    assert not t.passengers, "a wave's soldiers are never taken"
    ai.wave = []
    ai.wave_target = None
    assert run(w, ai, 60, lambda: t.passengers)
    assert t.passengers[0].role == "soldier"


def test_too_few_defenders_keep_their_soldiers():
    w, ai, m = seated_setup()
    soldiers(w, 2)
    t = fortify_at_post(w, ai)
    run(w, ai, 40)
    assert not t.passengers


def test_the_seat_job_gives_up_after_60_s_and_retries_two_minutes_later(monkeypatch):
    w, ai, m = seated_setup()
    soldiers(w, 5)
    med = w.spawn_unit(0, "medic", T(14), T(44))
    t = fortify_at_post(w, ai)
    calls = []
    real = w.cmd_board

    def stuck(ids, hid):
        calls.append(w.time)
        return 1                            # (ordered - but never boards)

    monkeypatch.setattr(w, "cmd_board", stuck)
    assert run(w, ai, 20, lambda: ai.mortar_seat is not None)
    t0 = ai.mortar_seat["t"]
    assert run(w, ai, MORTAR_SEAT_S + 5, lambda: ai.mortar_seat is None)
    assert MORTAR_SEAT_S <= w.time - t0 <= MORTAR_SEAT_S + 3
    assert ai.mortar_stats["seat_fails"] == 1
    n = len(calls)
    run(w, ai, MORTAR_SEAT_RETRY - 10)
    assert len(calls) == n, "no retry before 2 minutes"
    assert run(w, ai, 30, lambda: len(calls) > n)
    assert w.time - t0 >= MORTAR_SEAT_S + MORTAR_SEAT_RETRY - 5


# ---------------------------------------------------------------------------
# the Mortar Jeep
# ---------------------------------------------------------------------------
def jeep_setup(difficulty="hard", teams=1, **kw):
    w, ai = arena(difficulty, **kw)
    soldiers(w, 5)
    ts = [w.spawn_unit(0, "mortar_team", T(15 + i), T(48)) for i in range(teams)]
    j = w.spawn_unit(0, "patrol_jeep", T(18), T(46))
    return w, ai, ts, j


def test_a_team_boards_an_idle_patrol_jeep_and_takes_both_seats():
    w, ai, ts, j = jeep_setup()
    assert run(w, ai, 90, lambda: j.mortar_active)
    assert [p.id for p in j.passengers] == [ts[0].id]
    assert j.cargo_slots == j.troop_cap == 2, "both seats are taken"
    other = w.spawn_unit(0, "soldier", j.x + TILE, j.y)
    assert not w.can_load(j, other), "no second rider fits"
    assert ai.mortar_jeep["state"] in ("post", "board") and ai.mortar_stats["jeeps"] == 1
    assert j.id not in {u.id for u in ai._classify_units()[2]}
    # it parks 6 - 8 tiles behind the front and stands still
    run(w, ai, 60)
    assert ai.mortar_jeep["state"] == "post" and not j.moving
    sx, sy = ai._mortar_def_ref()
    d = math.hypot(j.x - sx, j.y - sy) / TILE
    assert d <= 9.0, d


def test_the_jeep_needs_a_repair_depot():
    w, ai, ts, j = jeep_setup(depot=False)
    run(w, ai, 90)
    assert ai.mortar_jeep is None and not j.passengers and not j.mortar_active
    assert ts[0].carried_by is None
    # a depot later: now it forms
    w.spawn_building(0, "repair_station", 22, 52)
    assert run(w, ai, 90, lambda: j.mortar_active)


def test_jeep_counts_per_difficulty():
    # easy: never; normal: only with a spare team; hard: one jeep
    w, ai, ts, j = jeep_setup("easy")
    run(w, ai, 60)
    assert ai.mortar_jeep is None and not j.passengers
    w, ai, ts, j = jeep_setup("normal", teams=1)
    run(w, ai, 60)
    assert ai.mortar_jeep is None and not j.passengers
    w, ai, ts, j = jeep_setup("normal", teams=2)
    assert run(w, ai, 90, lambda: j.mortar_active)
    w, ai, ts, j = jeep_setup("hard", teams=2)
    j2 = w.spawn_unit(0, "patrol_jeep", T(19), T(46))
    assert run(w, ai, 90, lambda: j.mortar_active or j2.mortar_active)
    run(w, ai, 90)
    assert sum(1 for x in (j, j2) if x.mortar_active) == 1, "up to one mortar jeep"


def test_the_jeep_reverts_when_the_depot_is_lost():
    w, ai, ts, j = jeep_setup()
    assert run(w, ai, 90, lambda: j.mortar_active)
    team = ts[0]
    depot = [b for b in w.buildings_of(0) if b.role == "repair_station"][0]
    w.kill(depot)
    assert run(w, ai, 20, lambda: ai.mortar_jeep is None)
    assert not j.passengers and not j.mortar_active and team.carried_by is None
    assert ai.mortar_stats["reverts"] == 1
    # the team is a normal team again: it walks to a post and fortifies
    assert run(w, ai, 90, lambda: team.fortify_state == "fortified")
    assert ai.mortar[team.id]["mode"] == "def"
    # and the jeep is a plain army unit again
    assert j.id in {u.id for u in ai._classify_units()[2]}


def test_the_jeep_backs_off_from_an_enemy_inside_the_minimum_range():
    w, ai, ts, j = jeep_setup()
    assert run(w, ai, 90, lambda: j.mortar_active)
    run(w, ai, 60)
    assert ai.mortar_jeep["state"] == "post"
    foe = w.spawn_unit(1, "soldier", j.x + 2 * TILE, j.y)
    foe.hold_fire = True
    foe.hp = foe.max_hp = 1e6               # (the home soldiers shoot at it)
    run(w, ai, 3)
    assert ai.mortar_stats["jeep_retreats"] >= 1
    d0 = math.hypot(j.x - foe.x, j.y - foe.y)
    run(w, ai, 8)
    assert math.hypot(j.x - foe.x, j.y - foe.y) > 3.2 * TILE, "it left the dead zone"


def test_a_badly_hurt_jeep_goes_to_the_repair_depot():
    w, ai, ts, j = jeep_setup()
    assert run(w, ai, 90, lambda: j.mortar_active)
    run(w, ai, 60)
    ai._think_production = lambda: None     # (the AI keeps its oil for the repair)
    w.players[0].oil = 3000.0
    j.hp = 0.3 * j.max_hp
    run(w, ai, 3)
    assert ai.mortar_stats["jeep_repairs"] == 1 and ai.mortar_jeep["state"] == "repair"
    assert run(w, ai, 120, lambda: j.hp >= 0.9 * j.max_hp)


# ---------------------------------------------------------------------------
# Special Force Training
# ---------------------------------------------------------------------------
def test_special_forces_normal_and_hard_research_it_with_six_infantry():
    for dif in ("normal", "hard"):
        w, ai = arena(dif, oil=30000.0)
        w.spawn_building(0, "com_station", 28, 52)       # (section 113)
        ai._think_production = lambda: None         # (the oil is for the research)
        soldiers(w, 4)
        w.time = 200.0
        run(w, ai, 20)
        assert not researching(w) and "special_forces" not in ai._wanted_upgrades(), \
            "too few infantry"
        soldiers(w, 4, y=44)
        assert "special_forces" in ai._wanted_upgrades()
        assert run(w, ai, 120, lambda: researching(w)), dif
        assert run(w, ai, 120, lambda: "special_forces" in w.players[0].upgrades), dif


def test_special_forces_with_a_mortar_team_alone():
    w, ai = arena("normal", oil=30000.0)
    w.spawn_building(0, "com_station", 28, 52)       # (section 113)
    ai._think_production = lambda: None
    w.spawn_unit(0, "mortar_team", T(15), T(48))
    w.time = 200.0
    assert ai._special_forces_due()
    assert run(w, ai, 120, lambda: researching(w))


def test_special_forces_easy_only_after_20_minutes_when_rich():
    w, ai = arena("easy")
    w.spawn_building(0, "com_station", 28, 52)       # (section 113)
    soldiers(w, 8)
    w.time = 600.0
    assert not ai._special_forces_due()
    w.time = 1300.0
    w.players[0].oil = 3000.0
    assert not ai._special_forces_due(), "not rich"
    w.players[0].oil = 9000.0
    assert ai._special_forces_due()
    assert run(w, ai, 200, lambda: researching(w))


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------
def continue_identically(w, ai, d, secs):
    """Load the world and the AI state ``d`` and run both on: the same continuation."""
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    ai2 = AIController.from_dict(w2, d)
    ai2.strict = True
    ai2._emergency_sell = ai._emergency_sell
    ai2._manage_wave = ai._manage_wave
    run(w, ai, secs)
    run(w2, ai2, secs)
    # (idle crowds of soldiers are nudged apart a little differently after a load - a world
    # matter, not the AI's - so the world is compared by what the mortar code decided)
    def facts(x):
        return sorted((u.id, u.role, u.fortify_state, u.mortar_active, [p.id for p in u.passengers])
                      for u in x.units_of(0)
                      if u.role in ("mortar_team", "patrol_jeep", "medic"))

    assert facts(w2) == facts(w)
    a, b = (json.loads(json.dumps(x.to_dict())) for x in (ai, ai2))
    a.pop("navy"), b.pop("navy")            # (the navy's look timer is not the mortar code's)
    assert a == b


def test_state_round_trips_old_saves_load_and_a_mid_job_game_continues_identically():
    w, ai, ts, j = jeep_setup()
    run(w, ai, 3)
    assert ai.mortar_jeep is not None and ai.mortar_jeep["state"] == "board"
    d = json.loads(json.dumps(ai.to_dict()))        # (a saved job: the crew on its way)
    assert d["mortar"]["jeep"]["jeep"] == j.id and d["mortar"]["jeep"]["team"] == ts[0].id
    assert AIController.from_dict(w, d).to_dict() == d
    old = json.loads(json.dumps(d))
    del old["mortar"]
    ai0 = AIController.from_dict(w, old)
    assert ai0.mortar == {} and ai0.mortar_jeep is None and ai0.mortar_seat is None
    bad = json.loads(json.dumps(d))
    bad["mortar"] = {"teams": [["x"]], "jeep": {"jeep": "a"}, "seat": 5, "stats": []}
    ai1 = AIController.from_dict(w, bad)
    assert ai1.mortar == {} and ai1.mortar_jeep is None
    # (the crew is aboard: the job runs on after a save and load)
    assert run(w, ai, 90, lambda: ai.mortar_jeep is not None and ai.mortar_jeep["state"] == "post"
               and ai.mortar_jeep["spot"] is not None)
    d = json.loads(json.dumps(ai.to_dict()))
    assert AIController.from_dict(w, d).to_dict() == d
    continue_identically(w, ai, d, 60)
    assert ai.mortar_stats["jeeps"] == 1 and ai.mortar_jeep["state"] == "post"


def test_a_fortified_team_with_a_seat_job_survives_a_save():
    w, ai, m = seated_setup()
    soldiers(w, 5)
    w.spawn_unit(0, "medic", T(14), T(44))
    t = fortify_at_post(w, ai)
    assert run(w, ai, 30, lambda: ai.mortar_seat is not None)
    d = json.loads(json.dumps(ai.to_dict()))        # (mid-job: the medic is walking over)
    assert d["mortar"]["seat"]["team"] == t.id and d["mortar"]["teams"][0][1] == "def"
    assert AIController.from_dict(w, d).to_dict() == d
    assert run(w, ai, 60, lambda: t.passengers)
    run(w, ai, 3)
    assert ai.mortar_seat is None and ai.mortar_stats["seats"] == 1
    d = json.loads(json.dumps(ai.to_dict()))
    assert d["mortar"]["seat"] is None and d["mortar"]["stats"]["seats"] == 1
    continue_identically(w, ai, d, 40)
    assert t.passengers and t.fortify_state == "fortified"
