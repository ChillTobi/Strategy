"""The computer player escorts its oil tankers with warships (ARCHITECTURE.md
section 62).

While an own oil tanker hauls between a sea rig and a naval refinery (or
builds a rig with its crane) and there is a reason - an enemy warship on its
water, a tanker or sea rig hit or lost lately, known defences on its way, or
(hard) always while ships are spare - up to ``convoy_escorts`` ready warships
sail ahead of it, fight enemies that come near it and converge on its
attacker.  A sealift escort comes first; a ship that must be repaired leaves.

Most tests use the generated High water map of seed 3 (small) of
``test_v58_ai_sea_oil``: the Rust Raiders (player 1, the AI) haul the oil of
offshore field 6 to a naval refinery about 13 tiles away on the same lake
and keep U-Boats.  The last test plays one whole small Islands game headless,
hard AI against hard AI.
"""
import json
import math
import time as _time

from wasteland.ai import (CONVOY_ALERT_S, CONVOY_FAR_TILES, CONVOY_GUARD_TILES, CONVOY_KEEP_S,
                          AIController, PROFILES)
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

from test_v58_ai_sea_oil import FIELD, PID, run, sea_scene

FAR_REF = (20, 20)          # naval refinery spot on the lake, ~13 tiles from field 6


def haul_scene(difficulty="normal", ships=2):
    """The sea scene of section 61 with a sea rig on field 6, the naval
    refinery moved to ``FAR_REF`` (a long haul), the tanker hauling and
    ``ships`` U-Boats at the harbor."""
    w, ai, hb, ref, tanker = sea_scene(difficulty)
    ai.next_attack_t = 1e9
    f = w.map.field_by_id(FIELD)
    spot = min(t for t in f.tiles if w.can_place(PID, "sea_oil_rig", *t, builder=tanker))
    rig = w.spawn_building(PID, "sea_oil_rig", *spot, complete=False)
    w.complete_building(rig)
    w.kill(ref)
    assert w.placement_problem(PID, "refinery", *FAR_REF, wet=True) == ""
    ref = w.spawn_building(PID, "refinery", *FAR_REF, complete=False)
    w.complete_building(ref)
    w._update_power()
    run(w, ai, 1)
    w.cmd_tank_haul([tanker.id], rig.id)
    assert tanker.order == "tank"
    subs = [w.spawn_unit(PID, "u_boat", hb.x + (3 + i) * TILE, hb.y + 3 * TILE)
            for i in range(ships)]
    ai._sync_warships()
    assert len(ai.warships) == ships
    run(w, ai, 2)                               # (the fleet has a first look)
    return w, ai, hb, ref, rig, tanker, subs


def water_near(w, u, tiles):
    """A water tile of ``u``'s water body about ``tiles`` from it (px)."""
    c = w.npf.component(*u.tile())
    tx0, ty0 = u.tile()
    best = None
    for ty in range(ty0 - 13, ty0 + 14):
        for tx in range(tx0 - 13, tx0 + 14):
            if w.npf.passable(tx, ty) and w.npf.component(tx, ty) == c:
                k = (abs(math.hypot(tx - tx0, ty - ty0) - tiles), ty, tx)
                if best is None or k < best:
                    best = k
    return (best[2] + 0.5) * TILE, (best[1] + 0.5) * TILE


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y) / TILE


def hit(w, ai, tanker, amount=30.0):
    """A hit on the tanker (an alert) without an attacker."""
    tanker.hp -= amount


# ---------------------------------------------------------------------------
# profiles and when
# ---------------------------------------------------------------------------
def test_profiles_escort_by_difficulty():
    n = [PROFILES[d]["convoy_escorts"] for d in ("easy", "normal", "hard")]
    assert n == [0, 1, 2]
    assert [PROFILES[d]["convoy_always"] for d in ("easy", "normal", "hard")] == \
        [False, False, True]


def test_normal_escorts_only_with_a_reason():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("normal")
    run(w, ai, 40)
    assert ai.convoy == {} and ai.navy["convoys"] == 0, "no reason: ships stay at their posts"
    hit(w, ai, tanker)
    run(w, ai, 3)
    assert ai.navy["convoy_alerts"] == 1 and len(ai.convoy) == 1
    sid, tid = next(iter(ai.convoy.items()))
    assert tid == tanker.id and sid in ai.warships
    # the alert lapses: the escort ends, the ship goes back to its post
    run(w, ai, CONVOY_ALERT_S + 5)
    assert ai.convoy == {}
    assert ai.navy["convoy_s"] > CONVOY_ALERT_S - 10
    # known defences on the tanker's way are a reason as well
    tower = w.spawn_building(0, "cannon_tower", rig.tx + 4, rig.ty - 4)
    ai.known_buildings[tower.id] = [tower.role, tower.x, tower.y, tower.tx, tower.ty,
                                    tower.w, tower.h, ai.time, tower.owner]
    assert ai._sea_danger(rig.x, rig.y) > 0
    assert ai._convoy_reason(tanker) == "danger"
    run(w, ai, 30, lambda: ai.convoy)
    assert ai.convoy


def test_an_enemy_warship_on_the_water_is_an_alert():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("normal")
    run(w, ai, 5)
    assert ai.convoy == {}
    foe = w.spawn_unit(0, "corvette", ref.x + 2 * TILE, ref.y + 3 * TILE)
    foe.hold_fire = True
    run(w, ai, 3)
    assert ai.convoy_alert_t > w.time - 5 and ai.convoy


def test_a_short_pause_keeps_the_escort():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("normal")
    hit(w, ai, tanker)
    run(w, ai, 3)
    pair, n = dict(ai.convoy), ai.navy["convoys"]
    assert pair
    ai._convoy_active = lambda u: False         # (the tanker waits for new orders)
    run(w, ai, CONVOY_KEEP_S - 5)
    assert ai.convoy == pair and ai.navy["convoys"] == n
    assert AIController.from_dict(w, ai.to_dict()).convoy_seen == ai.convoy_seen != {}
    run(w, ai, 10)
    assert ai.convoy == {}, "a tanker that stays idle needs none"


def test_a_distant_escort_meets_the_tanker_on_its_route():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("normal")
    s, sent = subs[0], []
    ai._ship_go = lambda ship, x, y: sent.append((x, y))
    ai._convoy_dest = lambda u: (ref.x, ref.y)
    tanker.x, tanker.y = rig.x, rig.y
    d = math.hypot(ref.x - rig.x, ref.y - rig.y)
    s.x, s.y = ref.x, ref.y                     # it waits where the tanker is going
    ai._convoy_drive(s, tanker, 0)
    x, y = sent.pop()
    a, b = math.hypot(x - rig.x, y - rig.y), math.hypot(x - ref.x, y - ref.y)
    assert 0.3 * d < a < 0.8 * d and b < 0.8 * d, "they meet between the two"
    s.x, s.y = rig.x + 5 * TILE, rig.y          # close by: just ahead of it
    ai._convoy_drive(s, tanker, 0)
    assert not sent or math.hypot(sent[-1][0] - rig.x, sent[-1][1] - rig.y) < 5.5 * TILE


def test_easy_never_escorts():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("easy")
    for _ in range(5):
        hit(w, ai, tanker)
        run(w, ai, 5)
    assert ai.navy["convoy_alerts"] >= 1
    assert ai.convoy == {} and ai.navy["convoys"] == 0


def test_hard_escorts_always_but_keeps_one_ship_home():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("hard", ships=3)
    ai.fleet_next_t = 1e9                       # (no raid in the way)
    run(w, ai, 5)
    assert ai.navy["convoy_alerts"] == 0
    assert len(ai.convoy) == 2 and tanker.id in ai.convoy.values()
    assert set(ai.convoy.values()) <= ai.sea_tankers
    home = [s for s in subs if s.id not in ai.convoy]
    assert len(home) == 1
    # with two ships both may go (no ship kept for the harbor)
    w2, ai2, *_rest = haul_scene("hard", ships=2)
    ai2.fleet_next_t = 1e9
    run(w2, ai2, 5)
    assert len(ai2.convoy) == 2


# ---------------------------------------------------------------------------
# how
# ---------------------------------------------------------------------------
def test_the_escort_follows_the_tanker_over_a_haul():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("normal")
    hit(w, ai, tanker)
    run(w, ai, 3)
    sid = next(iter(ai.convoy))
    s = w.get(sid)
    assert run(w, ai, 60, lambda: dist(s, tanker) <= CONVOY_FAR_TILES)
    states = set()
    worst = 0.0
    ahead = 0
    for _ in range(240):                        # 120 s: trips both ways
        ai.convoy_alert_t = w.time               # (the reason holds)
        run(w, ai, 0.5)
        states.add(tanker.tank_state)
        worst = max(worst, dist(s, tanker))
        if tanker.moving and tanker.goal is not None:
            gx, gy = tanker.goal
            if math.hypot(s.x - gx, s.y - gy) < math.hypot(tanker.x - gx, tanker.y - gy):
                ahead += 1
    assert {"to_rig", "to_ref"} <= states, states
    assert ai.convoy == {sid: tanker.id}
    assert worst <= CONVOY_FAR_TILES + 2.5, worst
    assert ahead > 20, "the escort sails ahead of the tanker"


def test_the_escort_engages_a_threat_and_returns():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("normal")
    hit(w, ai, tanker)
    run(w, ai, 3)
    sid = next(iter(ai.convoy))
    s = w.get(sid)
    run(w, ai, 40, lambda: dist(s, tanker) <= CONVOY_FAR_TILES)
    fights = ai.navy["convoy_fights"]
    foe = w.spawn_unit(0, "corvette", *water_near(w, tanker, 6.0))
    foe.hp = 120.0
    assert run(w, ai, 60, lambda: not foe.alive), "the U-Boat sinks the corvette"
    assert ai.navy["convoy_fights"] > fights
    assert tanker.alive
    ai.convoy_alert_t = w.time
    assert run(w, ai, 40, lambda: dist(s, tanker) <= CONVOY_FAR_TILES)
    assert ai.convoy == {sid: tanker.id}
    # a ship out of the guard ring hits the tanker: the escort converges on it
    foe2 = w.spawn_unit(0, "corvette", *water_near(w, tanker, 11.0))
    foe2.hold_fire = True
    assert dist(foe2, tanker) > CONVOY_GUARD_TILES
    tanker.hp -= 30.0
    tanker.last_attacker = foe2.id
    assert run(w, ai, 3, lambda: s.target_id == foe2.id or (
        s.attack_pos is not None and
        math.hypot(s.attack_pos[0] - foe2.x, s.attack_pos[1] - foe2.y) < 2 * TILE))


def test_the_sealift_escort_comes_first_and_repair_ends_an_escort():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("normal")
    hit(w, ai, tanker)
    run(w, ai, 3)
    assert ai.convoy
    ai.airlift = {"sea": True, "state": "lift", "bz": [ref.x, ref.y], "lz": [ref.x, ref.y]}
    ai._manage_fleet(False)
    assert ai.convoy == {} and ai.fleet["kind"] == "escort"
    ai.airlift = None
    ai._manage_fleet(False)
    assert ai.fleet is None and len(ai.convoy) == 1
    sid = next(iter(ai.convoy))
    s = w.get(sid)
    s.hp = 0.3 * s.max_hp
    ai._manage_fleet(False)
    assert sid in ai.fleet_repair and sid not in ai.convoy
    # the other U-Boat takes over on the same think
    assert list(ai.convoy.values()) == [tanker.id]


# ---------------------------------------------------------------------------
# save and load
# ---------------------------------------------------------------------------
def test_convoy_state_round_trips_and_old_saves_load():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("normal")
    hit(w, ai, tanker)
    run(w, ai, 3)
    assert ai.convoy and ai.convoy_hp
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w, d)
    assert json.loads(json.dumps(ai2.to_dict())) == d
    assert ai2.convoy == ai.convoy and ai2.convoy_hp == ai.convoy_hp
    assert ai2.convoy_alert_t == ai.convoy_alert_t and ai2.convoy_tick_t == ai.convoy_tick_t
    bad = dict(d, navy=dict(d["navy"], convoy=[[1, "x"], [2]], convoy_alert_t="no",
                            convoy_hp={"a": 1}, convoy_tick_t=None))
    ai3 = AIController.from_dict(w, bad)
    assert ai3.convoy == {} and ai3.convoy_hp == {} and ai3.convoy_alert_t == -1e9
    assert ai3.convoy_tick_t == -1.0
    old_navy = {k: v for k, v in d["navy"].items() if not k.startswith("convoy")}
    old_navy["counters"] = {k: v for k, v in d["navy"]["counters"].items()
                            if not k.startswith("convoy")}
    ai4 = AIController.from_dict(w, dict(d, navy=old_navy))
    assert ai4.convoy == {} and ai4.navy["convoys"] == 0


def test_a_game_saved_mid_escort_continues_identically():
    w, ai, hb, ref, rig, tanker, subs = haul_scene("normal")
    hit(w, ai, tanker)
    assert run(w, ai, 60, lambda: ai.convoy and tanker.tank_state == "to_ref")
    wd = json.loads(json.dumps(w.to_dict()))
    ad = json.loads(json.dumps(ai.to_dict()))
    w2 = World.from_dict(wd)
    ai2 = AIController.from_dict(w2, ad)
    ai2.strict = True
    run(w, ai, 40)
    run(w2, ai2, 40)
    assert ai.convoy
    assert json.loads(json.dumps(w2.to_dict())) == json.loads(json.dumps(w.to_dict()))
    assert json.loads(json.dumps(ai2.to_dict())) == json.loads(json.dumps(ai.to_dict()))


# ---------------------------------------------------------------------------
# one whole Islands game (hard AI against hard AI), headless
# ---------------------------------------------------------------------------
SEED, SIZE, WATER_LEVEL, MINUTES = 10, "small", "islands", 15


def test_whole_islands_game_with_tanker_escorts():
    """Both hard AIs on a small Islands map (seed 10) pump sea
    oil and keep warships; the warships escort the tankers; the game neither
    crashes nor stalls."""
    AIController.strict = True
    w = World(SEED, SIZE, difficulty="hard", fog_of_war=True, water=WATER_LEVEL)
    w.players[0].is_ai = True
    w.players[0].difficulty = "hard"
    ais = [AIController(w, 0, "hard"), AIController(w, 1, "hard")]
    near = [0.0, 0.0]               # escort seconds with the ship within 6 tiles
    t0 = _time.time()
    for _ in range(int(MINUTES * 60 / SIM_DT)):
        for a in ais:
            a.update(SIM_DT)
        w.update(SIM_DT)
        w.drain_events()
        for pid, a in enumerate(ais):
            for sid, tid in a.convoy.items():
                s, u = w.get(sid), w.get(tid)
                if s is not None and u is not None and dist(s, u) <= 6.0:
                    near[pid] += SIM_DT
        if w.winner is not None:
            break
    wall = _time.time() - t0
    print(f"whole game: {w.time:.0f} s in {wall:.1f} s; "
          f"navy={[a.navy for a in ais]}; near={[round(x) for x in near]}; "
          f"sea={[a.sea for a in ais]}; errors={[a.errors for a in ais]}")
    assert all(a.errors == 0 for a in ais)
    total = sum(a.navy["convoy_s"] for a in ais)
    assert total >= 60.0, "escorts accompany the tankers"
    assert sum(near) >= 0.5 * total, "... close to them"
    assert all(a.sea["rigs_built"] >= 1 for a in ais)
    assert w.winner is not None or w.time >= MINUTES * 60 - 1
    assert wall < 110.0, f"too slow: {wall:.0f} s"
