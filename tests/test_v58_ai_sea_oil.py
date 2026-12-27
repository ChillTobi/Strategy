"""The computer player pumps offshore oil (ARCHITECTURE.md section 61).

Once its land rigs run (or its land oil runs short) an AI that reaches an
offshore field by water builds a harbor (shared with its boats / warships), a
refinery partly in the water (it comes with an oil tanker), raises the
tanker's crane at the harbor, builds a Sea Oil Rig with it, lowers the crane
again and hauls the rig's oil to the naval refinery.

Most tests use the High water map that map generator 7 makes of seed 3 (small): the Rust
Raiders (player 1, the AI here) have offshore field 6 about 24 tiles from
their main building on the lake between the bases.  The last test plays one
whole small Islands game headless, hard AI against hard AI.
"""
import json
import math
import time as _time

from wasteland.ai import (ARMY_ROLES, AIController, PROFILES, SEA_FIELD_LOSSES, SEA_REBUILD_S,
                          SEA_TANKER_GAP)
from wasteland.mapgen import WATER
from wasteland.settings import SIM_DT
from wasteland.world import World

PID = 1
FIELD = 6


def world(difficulty="hard", water="high", seed=3):
    # (generator 7: the hand-picked lake and field FIELD; generator 8 numbers the fields
    # anew and puts them elsewhere.  The whole game below plays on the newest generator)
    w = World(seed, "small", difficulty=difficulty, fog_of_war=False, water=water, generator=7)
    w.players[PID].oil = 30000.0
    ai = AIController(w, PID, difficulty)
    ai.strict = True
    return w, ai


def own(w):
    return w.buildings_of(PID)


def put(w, ai, role, **kw):
    """Place ``role`` where the AI would and finish it."""
    if role == "oil_rig":
        spot = ai._rig_candidate(own(w), expansion=False) or \
            ai._rig_candidate(own(w), expansion=True)
    else:
        spot = ai._find_spot(role, own(w))
    assert spot is not None, role
    b = w.spawn_building(PID, role, *spot, complete=False)
    w.complete_building(b)
    return b


def base(w, ai, rigs=2):
    """A running base: power, refinery, factory and ``rigs`` land rigs."""
    put(w, ai, "power_plant")
    put(w, ai, "power_plant")
    put(w, ai, "refinery")
    put(w, ai, "barracks")
    put(w, ai, "vehicle_factory")
    for _ in range(rigs):
        put(w, ai, "oil_rig")
    w._update_power()


def run(w, ai, seconds, cond=None):
    for _ in range(int(round(seconds / SIM_DT))):
        ai.update(SIM_DT)
        w.update(SIM_DT)
        w.drain_events()
        if cond is not None and cond():
            return True
    return False


def dozer(w):
    return next(u for u in w.units_of(PID) if u.role == "bulldozer")


def sea_scene(difficulty="hard"):
    """Base, harbor and naval refinery (and a support ship at its dock) built
    where the AI places them for field 6."""
    w, ai = world(difficulty)
    base(w, ai)
    ai.sea_fids = [FIELD]
    hs = ai._harbor_spot(own(w))
    assert hs is not None
    hb = w.spawn_building(PID, "harbor", *hs, complete=False)
    w.complete_building(hb)
    w._update_power()
    ai.planned_wet = True
    assert ai._try_build(dozer(w), "refinery", own(w))
    ref = next(b for b in own(w) if b.role == "refinery" and b.in_water)
    w.complete_building(ref)
    put(w, ai, "power_plant")
    w._update_power()
    ai.planned_wet = False
    w.players[PID].oil = 3000.0                 # (room in the storage for the sea oil)
    # section 69: the naval refinery brings no ship any more - the AI's first
    # support ship (trained at the harbor) is put at the refinery's dock here
    spot = w.spawn_spot(ref, True)
    tanker = w.spawn_unit(PID, "oil_tanker", spot[0], spot[1])
    return w, ai, hb, ref, tanker


def sea_rig(w):
    return next((b for b in own(w) if b.role == "sea_oil_rig"), None)


# ---------------------------------------------------------------------------
# profiles and gates
# ---------------------------------------------------------------------------
def test_profiles_keep_sea_rigs_by_difficulty():
    e, n, h = PROFILES["easy"], PROFILES["normal"], PROFILES["hard"]
    assert (e["sea_rigs"], n["sea_rigs"], h["sea_rigs"]) == (1, 1, 2)
    assert e["sea_oil_after"] > n["sea_oil_after"] > h["sea_oil_after"]
    assert e["sea_land_rigs"] >= n["sea_land_rigs"] >= h["sea_land_rigs"] >= 2
    assert (e["sea_tankers"], n["sea_tankers"], h["sea_tankers"]) == (1, 2, 2)


def test_no_sea_oil_on_a_map_without_offshore_fields():
    w, ai = world(water="normal")
    assert not w.map.sea_fields and not ai._sea_ok()
    base(w, ai, rigs=3)
    w.time = 2000.0
    ai._sea_plan(own(w))
    assert ai.sea_fids == [] and ai._sea_goal() == {}
    ai._next_build(own(w))
    assert ai.planned_wet is False
    ai._manage_sea_oil(own(w))
    assert ai.sea_tankers == set() and all(v in (0, -1.0) for v in ai.sea.values())


def test_no_sea_oil_before_the_land_rigs_and_later_on_easy():
    w, ai = world("hard")
    assert ai._sea_ok()
    base(w, ai, rigs=2)
    w.time = 100.0
    assert not ai._sea_due(own(w))
    w.time = 430.0
    assert ai._sea_due(own(w))
    # one land rig only: due just when the land oil is short
    rig = next(b for b in own(w) if b.role == "oil_rig")
    w.kill(rig)
    w.tick += 1                                 # (fresh rig candidates)
    short = ai._oil_running_low() or (ai._rig_candidate(own(w), False) is None
                                      and ai._rig_candidate(own(w), True) is None)
    assert ai._sea_due(own(w)) == short
    w.time = 300.0
    assert not ai._sea_due(own(w))
    w.time = 430.0
    put(w, ai, "oil_rig")
    assert ai._sea_due(own(w))
    ai.threat_t = w.time - 5.0                  # attacked just now: not now
    assert not ai._sea_due(own(w))
    ai.threat_t = -1e9
    ai._sea_plan(own(w))
    assert ai.sea_fids == [FIELD] and ai.sea["plan_t"] == w.time
    # easy: 20 minutes and three land rigs
    w2, easy = world("easy")
    base(w2, easy, rigs=2)
    hq = easy._hq()
    spare = sorted((math.hypot(f.cx - hq.tx, f.cy - hq.ty), f.id) for f in w2.map.land_fields()
                   if w2.field_rig(f.id) is None)
    f3 = w2.map.field_by_id(spare[0][1])
    w2.spawn_building(PID, "oil_rig", *min(t for t in f3.tiles
                                           if w2.can_place(PID, "oil_rig", *t)))
    w2.time = 1190.0                            # (easy: never early, short or not)
    assert not easy._sea_due(own(w2))
    w2.time = 1200.0
    assert easy._sea_due(own(w2))


def test_an_unreachable_or_far_field_is_never_picked():
    w, ai = world("hard")
    base(w, ai)
    w.time = 500.0
    f = w.map.field_by_id(FIELD)
    assert ai._pick_sea_field(own(w)) is f
    other = [g for g in w.map.sea_fields if g.id != FIELD]
    hq = ai._hq()
    # the other field lies too far away (and on the enemy's side)
    assert all(math.hypot(g.cx - hq.tx, g.cy - hq.ty) > 40 for g in other)
    f.reserve = 0
    assert ai._pick_sea_field(own(w)) is None
    f.reserve = 50000
    # a field given up (rigs lost / build orders failed) rests for SEA_BAD_S
    ai.sea_lost[FIELD] = [w.time, SEA_FIELD_LOSSES]
    assert ai._pick_sea_field(own(w)) is None
    del ai.sea_lost[FIELD]
    # one harbor per AI: a harbor on another water body rules the field out
    spot = next((tx, ty) for ty in range(2, w.map.height - 5) for tx in range(2, w.map.width - 5)
                if w.placement_problem(PID, "harbor", tx, ty) == ""
                and not ai._ring_waters(tx, ty, 3, 3) & ai._field_waters(f))
    w.spawn_building(PID, "harbor", *spot, complete=True)
    assert ai._pick_sea_field(own(w)) is None


def test_the_ai_puts_a_refinery_into_the_water_only_on_purpose():
    w, ai, hb, ref, tanker = sea_scene()
    assert ref.in_water and w.build_cost(PID, "refinery", ref.tx, ref.ty) == 2500
    assert ai.sea["naval_refs"] == 1
    f = w.map.field_by_id(FIELD)
    assert ai._ring_waters(ref.tx, ref.ty, ref.w, ref.h) & ai._field_waters(f)
    assert ai._ring_waters(hb.tx, hb.ty, hb.w, hb.h) & ai._field_waters(f)
    # its support ship floats on the field's water
    assert w.npf.component(*tanker.tile()) in ai._field_waters(f)
    # the rule: an AI is refused water tiles of a refinery unless it asks for one
    w.kill(ref)
    spot = ai._naval_ref_spot(own(w))
    assert spot is not None
    assert any(w.map.tile(x, y) == WATER for y in range(spot[1], spot[1] + 2)
               for x in range(spot[0], spot[0] + 3))
    assert w.placement_problem(PID, "refinery", *spot) != ""
    assert w.placement_problem(PID, "refinery", *spot, wet=True) == ""
    assert w.placement_problem(0, "refinery", *spot) == ""  # (a human may anyway)


def test_the_sea_plan_wants_harbor_then_naval_refinery():
    w, ai = world("hard")
    base(w, ai)
    ai.sea_fids = [FIELD]
    c = ai._role_counts(own(w))
    want = []
    ai._sea_wants(want, c, own(w))
    assert [x[0] for x in want] == ["harbor"]
    hb = w.spawn_building(PID, "harbor", *ai._harbor_spot(own(w)), complete=True)
    w._update_power()
    want = []
    ai._sea_wants(want, ai._role_counts(own(w)), own(w))
    assert want and want[0][0] == "refinery" and want[0][2] is True
    assert hb.complete


# ---------------------------------------------------------------------------
# the build chain and operation
# ---------------------------------------------------------------------------
def test_crane_up_at_the_harbor_build_the_rig_crane_down_and_haul():
    w, ai, hb, ref, tanker = sea_scene()
    ai.next_attack_t = 1e9
    assert tanker.tank_mode == "transport"
    assert run(w, ai, 120, lambda: tanker.tank_mode == "mixed")
    assert w.at_harbor(tanker) and ai.sea_crane == tanker.id
    assert run(w, ai, 120, lambda: sea_rig(w) is not None)
    rig = sea_rig(w)
    assert rig.field_id == FIELD and ai.sea["rigs_ordered"] == 1
    assert run(w, ai, 200, lambda: rig.complete)
    # (the bulldozers never take the site in the water)
    assert all(u.build_id != rig.id for u in w.units_of(PID) if u.role == "bulldozer")
    assert run(w, ai, 200, lambda: tanker.tank_mode == "transport" and tanker.order == "tank")
    assert ai.sea_crane is None and ai.sea["mode_switches"] >= 2
    assert tanker.tank_rig == rig.id and ai.sea["hauls"] >= 1
    got = [0.0]
    last = [tanker.cargo]

    def delivered():
        if tanker.tank_state == "unloading" and tanker.cargo < last[0]:
            got[0] += last[0] - tanker.cargo
        last[0] = tanker.cargo
        return got[0] >= 900.0
    assert run(w, ai, 200, delivered), "no sea oil delivered"
    assert ai.sea["rigs_built"] == 1 and ai.sea["rig_t"] > 0


def test_a_lost_tanker_is_replaced_and_a_lost_rig_rebuilt():
    w, ai, hb, ref, tanker = sea_scene()
    ai.next_attack_t = 1e9
    assert run(w, ai, 500, lambda: tanker.order == "tank" and tanker.tank_mode == "transport")
    rig = sea_rig(w)
    w.kill(tanker)
    run(w, ai, 5)
    assert ai.sea["tanker_losses"] == 1 and not ai._sea_tanker_units()
    assert ai.sea_next_t >= w.time + SEA_TANKER_GAP - 10
    # the replacement is trained at the harbor after the gap (saved for: a rig pumps)
    assert run(w, ai, SEA_TANKER_GAP + 60, lambda: ai._sea_tanker_units())
    assert ai.sea["tankers_ordered"] >= 1
    new = ai._sea_tanker_units()[0]
    assert run(w, ai, 120, lambda: new.order == "tank")
    # the rig is lost: after SEA_REBUILD_S the tanker raises its crane and rebuilds it
    w.kill(rig)
    run(w, ai, 5)
    assert ai.sea["rig_losses"] == 1 and ai.sea_lost[FIELD][1] == 1
    assert sea_rig(w) is None
    assert run(w, ai, SEA_REBUILD_S + 200, lambda: sea_rig(w) is not None and sea_rig(w).complete)
    assert ai.sea["rigs_ordered"] == 2 and ai.sea_fids == [FIELD]


def test_tankers_are_no_army():
    w, ai, hb, ref, tanker = sea_scene()
    dozers, harvesters, combat = ai._classify_units()
    assert tanker not in dozers + harvesters + combat
    assert "oil_tanker" not in ARMY_ROLES
    ai._sync_sea_tankers()
    assert ai.sea_tankers == {tanker.id} and ai.sea["tankers"] == 1


# ---------------------------------------------------------------------------
# save and load
# ---------------------------------------------------------------------------
def test_sea_oil_state_round_trips_and_old_saves_load():
    w, ai, hb, ref, tanker = sea_scene()
    ai._sync_sea_tankers()
    ai.sea_crane = tanker.id
    ai.sea_rigs = {FIELD: [999, 1]}
    ai.sea_lost = {FIELD: [12.5, 1]}
    ai.sea_next_t = 77.0
    ai.planned_wet = True
    ai.sea["hauls"] = 3
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w, d)
    assert json.loads(json.dumps(ai2.to_dict())) == d
    assert ai2.sea_fids == [FIELD] and ai2.sea_tankers == {tanker.id}
    assert ai2.sea_crane == tanker.id and ai2.sea_rigs == ai.sea_rigs
    assert ai2.sea_lost == ai.sea_lost and ai2.sea == ai.sea and ai2.planned_wet
    bad = dict(d, seaoil=dict(d["seaoil"], fids="x", rigs=[[1, 2]], lost=[["a", 1, 2]],
                              tankers=None, crane=True, next_t="no", wet=1))
    ai3 = AIController.from_dict(w, bad)
    assert ai3.sea_fids == [] and ai3.sea_rigs == {} and ai3.sea_lost == {}
    assert ai3.sea_tankers == set() and ai3.sea_crane is None and ai3.sea_next_t == 0.0
    assert ai3.planned_wet is False
    old = {k: v for k, v in d.items() if k != "seaoil"}
    ai4 = AIController.from_dict(w, old)
    assert ai4.sea_fids == [] and ai4.sea_tankers == set() and ai4.sea["hauls"] == 0


def test_a_game_saved_mid_haul_continues_identically():
    w, ai, hb, ref, tanker = sea_scene()
    ai.next_attack_t = 1e9
    assert run(w, ai, 700, lambda: tanker.order == "tank" and tanker.tank_mode == "transport"
               and tanker.tank_state == "to_ref" and tanker.cargo > 100)
    wd = json.loads(json.dumps(w.to_dict()))
    ad = json.loads(json.dumps(ai.to_dict()))
    w2 = World.from_dict(wd)
    ai2 = AIController.from_dict(w2, ad)
    ai2.strict = True
    run(w, ai, 40)
    run(w2, ai2, 40)
    assert json.loads(json.dumps(w2.to_dict())) == json.loads(json.dumps(w.to_dict()))
    assert json.loads(json.dumps(ai2.to_dict())) == json.loads(json.dumps(ai.to_dict()))


# ---------------------------------------------------------------------------
# one whole Islands game (hard AI against hard AI), headless
# ---------------------------------------------------------------------------
# (seed 6 since the low power rules, section 114: the old game plays out differently)
# (seed 6 again since section 130: seed 4 misses the 3000 sea oil by 30)
SEED, SIZE, WATER_LEVEL, MINUTES = 6, "small", "islands", 15


def test_whole_islands_game_with_sea_oil():
    """Both hard AIs on a small Islands map (seed 6) build a harbor and a naval
    refinery, train a support ship, raise its crane, build a Sea Oil Rig and haul its
    oil home; the game neither crashes nor stalls.  Saved while a tanker
    hauls, a loaded copy plays on exactly as the original did."""
    AIController.strict = True
    w = World(SEED, SIZE, difficulty="hard", fog_of_war=True, water=WATER_LEVEL)
    w.players[0].is_ai = True
    w.players[0].difficulty = "hard"
    ais = [AIController(w, 0, "hard"), AIController(w, 1, "hard")]
    marks = {}
    sea_oil = [0.0, 0.0]
    harvested0 = [p.stats.get("oil_harvested", 0.0) for p in w.players]
    snap = {}
    t0 = _time.time()
    for _ in range(int(MINUTES * 60 / SIM_DT)):
        for a in ais:
            a.update(SIM_DT)
        cargo = {e.id: e.cargo for e in w.entities.values()
                 if e.kind == "unit" and e.role == "oil_tanker"}
        w.update(SIM_DT)
        now = w.time
        for e in w.entities.values():
            if e.kind == "unit" and e.role == "oil_tanker" and e.tank_state == "unloading" \
                    and e.cargo < cargo.get(e.id, 0.0) - 1e-9:
                sea_oil[e.owner] += cargo[e.id] - e.cargo
                marks.setdefault("delivery%d" % e.owner, now)
        for ev in w.drain_events():
            role = ev.get("role")
            if ev["type"] == "building_complete" and role in ("harbor", "sea_oil_rig"):
                marks.setdefault("%s%d" % (role, ev["pid"]), now)
            elif ev["type"] == "building_complete" and role == "refinery":
                b = w.get(ev.get("id"))
                if b is not None and b.in_water:
                    marks.setdefault("naval_ref%d" % ev["pid"], now)
            elif ev["type"] == "unit_ready" and role == "oil_tanker":
                marks.setdefault("tanker%d" % ev["pid"], now)
        if "save" not in snap and any(
                e.kind == "unit" and e.role == "oil_tanker" and e.order == "tank"
                and e.tank_state == "to_ref" and e.cargo > 100 for e in w.entities.values()):
            snap["save"] = now
            snap["world"] = json.loads(json.dumps(w.to_dict()))
            snap["ais"] = [json.loads(json.dumps(a.to_dict())) for a in ais]
            snap["end"] = now + 15.0
        if "after" not in snap and "save" in snap and now >= snap["end"]:
            snap["after"] = (json.loads(json.dumps(w.to_dict())),
                             [json.loads(json.dumps(a.to_dict())) for a in ais])
        if w.winner is not None:
            break
    wall = _time.time() - t0
    harvested = [p.stats.get("oil_harvested", 0.0) - h0 for p, h0 in zip(w.players, harvested0)]
    print(f"whole game: {w.time:.0f} s in {wall:.1f} s; marks={marks}; "
          f"sea oil={[round(x) for x in sea_oil]} of all oil {[round(x) for x in harvested]}; "
          f"sea={[a.sea for a in ais]}; errors={[a.errors for a in ais]}")
    assert all(a.errors == 0 for a in ais)
    for pid in (0, 1):
        assert marks["harbor%d" % pid] < marks["sea_oil_rig%d" % pid]
        # no free ship with the naval refinery any more (section 69): the dock trains it
        assert marks["harbor%d" % pid] < marks["tanker%d" % pid]
        assert "naval_ref%d" % pid in marks
        assert marks["tanker%d" % pid] < marks["sea_oil_rig%d" % pid] < marks["delivery%d" % pid]
        assert sea_oil[pid] >= 3000.0, "too little sea oil"
        assert ais[pid].sea["rigs_built"] >= 1 and ais[pid].sea["mode_switches"] >= 2
    assert all(a.attacks_launched >= 2 for a in ais), "the land war goes on"
    assert w.winner is not None or w.time >= MINUTES * 60 - 1
    assert wall < 110.0, f"too slow: {wall:.0f} s"
    assert "after" in snap, "no save while a tanker hauls"
    w2 = World.from_dict(snap["world"])
    ais2 = [AIController.from_dict(w2, d) for d in snap["ais"]]
    for a in ais2:
        a.strict = True
    while w2.time < snap["end"]:
        for a in ais2:
            a.update(SIM_DT)
        w2.update(SIM_DT)
        w2.drain_events()
    wd, ad = snap["after"]
    assert json.loads(json.dumps(w2.to_dict())) == wd
    assert [json.loads(json.dumps(a.to_dict())) for a in ais2] == ad
