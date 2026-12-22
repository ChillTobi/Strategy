"""Water layouts, Lakes and Islands: the computer player (ARCHITECTURE.md section 47).

Most tests use a hand-made island arena (a generator 1 small map, flat DIRT):
a water band ``width`` tiles wide over the whole map height between the AI
(player 1, Rust Raiders, main building at (6, 40)) and its enemy (player 0,
main building at (52, 8)).  No bridge joins the two lands, so the AI is in
island mode: ground armies cross by transport helicopter only.
"""
import json

import pytest

from wasteland import data
from wasteland.ai import AIController, LIFT_ORDER, LIFT_STALL_S
from wasteland.entities import point_rect_dist
from wasteland.mapgen import DIRT, OIL, WATER, GameMap
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

BAND = 22                # first water column
AI_HQ = (6, 40)
FOE_HQ = (52, 8)


def T(n):
    return (n + 0.5) * TILE


def paint(m, x0=BAND, x1=BAND + 20, water="islands"):
    """Flatten the map and put water over columns x0..x1-1 (oil fields there go)."""
    W = m.width
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL
    for y in range(m.height):
        for x in range(x0, x1):
            m.tiles[y * W + x] = WATER
    m.oil_fields = [f for f in m.oil_fields if all(not (x0 <= x < x1) for x, _ in f.tiles)]
    for i, f in enumerate(m.oil_fields):
        f.id = i
    m._field_of = [-1] * (W * m.height)
    for f in m.oil_fields:
        for tx, ty in f.tiles:
            m._field_of[ty * W + tx] = f.id
    m.barrels = [b for b in m.barrels if m.tiles[b[1] * W + b[0]] != WATER]
    m.bridges = []
    m.index_bridges()
    m.water = water
    m.start_positions = [FOE_HQ, AI_HQ]
    return m


def arena(width=20, fog=False, water="islands", weather=None, difficulty="normal",
          foe_hq=True):
    kw = {"weather": weather} if weather else {}
    w = World(11, "small", fog_of_war=fog, _empty=True, generator=1, **kw)
    if weather:
        w.storm_start = w.storm_end = 1e9          # (no storm unless a test asks)
    paint(w.map, BAND, BAND + width, water)
    w.water = water
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    hq = w.spawn_building(1, "main_building", *AI_HQ)
    foe = w.spawn_building(0, "main_building", *FOE_HQ) if foe_hq else None
    w.players[1].oil = 5000.0
    ai = AIController(w, 1, difficulty)
    ai.strict = True
    return w, ai, hq, foe


def know(ai, *blds):
    for b in blds:
        ai.known_buildings[b.id] = [b.role, b.x, b.y, b.tx, b.ty, b.w, b.h, ai.time, b.owner]


def lifter(w, ai, x, y, mode="transport"):
    h = w.spawn_unit(1, "heavy_heli", x, y)
    h.heli_mode = mode
    h.bombs = 0 if mode == "transport" else h.bombs
    ai.lifters.add(h.id)
    return h


def run(w, ai, seconds, cond=None, ais=()):
    evs = []
    for _ in range(int(round(seconds / SIM_DT))):
        ai.update(SIM_DT)
        for a in ais:
            a.update(SIM_DT)
        w.update(SIM_DT)
        evs += w.drain_events()
        if cond is not None and cond():
            break
    return evs


def right_land(u):
    return u.x >= (BAND + 20) * TILE


def connected_arena():
    w = World(11, "small", fog_of_war=False, _empty=True, generator=1)
    m = w.map
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL
    m.start_positions = [FOE_HQ, AI_HQ]
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    w.spawn_building(1, "main_building", *AI_HQ)
    w.spawn_building(0, "main_building", *FOE_HQ)
    ai = AIController(w, 1, "normal")
    ai.strict = True
    return w, ai


# ---------------------------------------------------------------------------
# 1-2: detection (land split, island mode) - cheap, cached, gated
# ---------------------------------------------------------------------------
def test_island_mode_detection_and_cache():
    w, ai, hq, foe = arena()
    pf = w.pf
    v = pf.tcomp_version
    pf.set_blocked(5, 5, True)
    pf.set_blocked(5, 5, False)
    assert pf.tcomp_version == v             # buildings never relabel the land
    assert ai._land_split() and ai._island_mode()
    assert ai._needs_air(T(5), T(5), T(50), T(30))
    assert not ai._needs_air(T(5), T(5), T(10), T(60))
    assert ai._water_rules()
    assert ai._reach_ok(T(5), T(5), T(10), T(60))
    assert not ai._reach_ok(T(5), T(5), T(50), T(30))
    key = ai._island_key
    assert ai._island_mode() and ai._island_key == key        # (cached per tick)


def test_connected_maps_never_enter_island_mode():
    w, ai = connected_arena()
    assert not ai._land_split() and not ai._island_mode() and not ai._water_rules()
    assert ai._reach_ok(T(5), T(5), T(50), T(30))
    assert ai._road_fields() is None and ai._home_field() is None
    # a generated map: same answer, and nothing of the airlift is touched
    w2 = World(3, "small", fog_of_war=False, generator=1)
    ai2 = AIController(w2, 1, "hard")
    ai2.strict = True
    for _ in range(int(20 / SIM_DT)):
        ai2.update(SIM_DT)
        w2.update(SIM_DT)
    assert not ai2._island_mode() and not ai2.lifters and ai2.airlift is None
    assert ai2.lift_trips == 0 and ai2.beachhead == []


def test_a_fallen_bridge_is_not_island_mode():
    from tests.test_v30_bridges import ai_arena, bring_down
    w, ai, hq, dz = ai_arena()
    w.spawn_building(0, "main_building", 52, 40)       # across the river
    w.map.start_positions = [(52, 40), (6, 40)]
    bring_down(w)
    assert ai._land_split()                           # (rebuild the bridge ...)
    assert not ai._island_mode()                      # ... no airlift)
    assert not ai._needs_air(T(10), T(40), T(52), T(40))


# ---------------------------------------------------------------------------
# 3-4: wave targets and the replan guard
# ---------------------------------------------------------------------------
def test_island_waves_pick_targets_by_flight_and_landed_waves_stay_on_their_land():
    w, ai, hq, foe = arena()
    ref = w.spawn_building(0, "refinery", 50, 30)
    rig = w.spawn_building(0, "oil_rig", 46, 56)
    know(ai, foe, ref, rig)
    ai.staging = ai._compute_staging()
    home_tank = w.spawn_unit(1, "heavy", T(12), T(40))
    # from home: by flight distance from the pickup zone, economy first
    t = ai._pick_target([home_tank])
    assert t is not None and t[2] in (ref.id, rig.id)
    # a landed wave prefers its own land (a target on the home land loses)
    own = w.spawn_building(0, "refinery", 4, 4)       # an enemy outpost on our land
    know(ai, own)
    landed = w.spawn_unit(1, "heavy", T(48), T(40))
    assert ai._pick_target([landed])[2] != own.id
    assert ai._pick_target([home_tank])[2] == own.id   # (reachable beats the flight)


def test_unreachable_wave_does_not_replan_every_think(monkeypatch):
    w, ai, hq, foe = arena()
    ref = w.spawn_building(0, "refinery", 50, 30)
    know(ai, ref)
    tanks = [w.spawn_unit(1, "heavy", T(10 + i), T(30)) for i in range(5)]
    calls = {"ft": 0}
    real = type(w.pf).find_tiles

    def counted(self, *a, **k):
        calls["ft"] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(type(w.pf), "find_tiles", counted)
    ai.wave = [u.id for u in tanks]
    ai.wave_size0 = len(tanks)
    ai.wave_target = [ref.x, ref.y, ref.id]
    ended = []
    real_end = ai._end_wave
    monkeypatch.setattr(ai, "_end_wave", lambda units, d: (ended.append(1), real_end(units, d)))
    run(w, ai, 60)
    assert calls["ft"] <= 10
    assert ended                    # no transport: the wave is called off ...
    assert all(not right_land(u) for u in tanks)
    assert ai.airlift is None


# ---------------------------------------------------------------------------
# 5-6: scout, far-shore threats
# ---------------------------------------------------------------------------
def test_ground_scout_is_not_sent_across_water(monkeypatch):
    w, ai, hq, foe = arena(fog=True)
    buggy = w.spawn_unit(1, "buggy", T(10), T(36))
    moves = []
    real = ai._move
    monkeypatch.setattr(ai, "_move", lambda ids, x, y: (moves.append((list(ids), x, y)),
                                                        real(ids, x, y)))
    ai.enemy_guess = (T(52), T(10))
    for _ in range(int(30 / ai.prof["think"])):
        ai._manage_scout([buggy])
        for _ in range(int(ai.prof["think"] / SIM_DT)):
            w.update(SIM_DT)
    sent = [m for m in moves if buggy.id in m[0]]
    assert len(sent) <= 3
    assert all(not ai._needs_air(buggy.x, buggy.y, x, y) for _i, x, y in sent)
    assert ai.scout_id is None or not ai._needs_air(buggy.x, buggy.y, *ai.enemy_guess)
    # a light helicopter scouts instead
    heli = w.spawn_unit(1, "light_heli", T(10), T(40))
    ai.scout_id = None
    ai._manage_scout([buggy, heli])
    assert ai.scout_id == heli.id and heli.order == "move"


def test_far_shore_enemy_does_not_pin_defence():
    w, ai, hq, foe = arena(width=4)                  # right land from x 26
    plant = w.spawn_building(1, "power_plant", 20, 30)   # the base radius grows to 22
    guard = w.spawn_unit(1, "heavy", T(12), T(40))
    # an enemy tank on the far shore inside the base radius, out of reach
    far = w.spawn_unit(0, "heavy", T(26), T(41))
    assert ((far.x - hq.x) ** 2 + (far.y - hq.y) ** 2) ** 0.5 < 22 * TILE
    assert all(far.ground_range() + TILE < point_rect_dist(far.x, far.y, *b.rect_px())
               for b in w.buildings_of(1))
    run(w, ai, 10)
    assert far.id not in ai.threats
    assert not ai.defending or not (guard.order == "attack" and guard.target_id == far.id)
    # contrast: a rocket truck that reaches the plant is still a threat
    rt = w.spawn_unit(0, "rocket_truck", T(26), T(33))
    assert point_rect_dist(rt.x, rt.y, *plant.rect_px()) <= rt.ground_range()
    ai._detect_threats([far, rt])
    assert plant.alive and rt.id in ai.threats and far.id not in ai.threats
    # the guard is not sent to the shore after it (it cannot get there)
    ai._defend([guard])
    assert not (guard.order == "attack" and guard.target_id == rt.id) or \
        ((guard.x - rt.x) ** 2 + (guard.y - rt.y) ** 2) ** 0.5 <= guard.range_vs(rt)


# ---------------------------------------------------------------------------
# 7-8: economy and side jobs never cross the water
# ---------------------------------------------------------------------------
def test_rig_candidate_skips_unreachable_fields_before_top4(monkeypatch):
    from wasteland.mapgen import OilField
    w, ai, hq, foe = arena(width=6)
    m = w.map
    for f in m.oil_fields:
        f.reserve = 0.0
    # four rich fields just across a narrow channel, one far on our own land
    fid = len(m.oil_fields)
    for k, (x, y, r) in enumerate([(28, 36, 9000.0), (28, 40, 9000.0), (28, 44, 9000.0),
                                   (28, 48, 9000.0), (10, 58, 4000.0)]):
        tiles = [(x + dx, y + dy) for dx in range(2) for dy in range(2)]
        for tx, ty in tiles:
            m.tiles[ty * m.width + tx] = OIL
            m._field_of[ty * m.width + tx] = fid + k
        m.oil_fields.append(OilField(fid + k, x, y, tiles, r))
    w.refresh_terrain()
    keep = m.oil_fields[-1]
    w.time = 500.0
    seen = []
    real = ai._rig_spots
    monkeypatch.setattr(ai, "_rig_spots", lambda f, bx, by: (seen.append(f.id), real(f, bx, by))[1])
    spot = ai._rig_candidate_uncached(expansion=True)
    assert spot is not None and spot[0] < BAND
    assert m.field_at(*spot).id == keep.id
    assert all(m.oil_fields[i].cx < BAND for i in seen)    # never tried across the water


def test_tanker_barrel_ruin_landmark_raid_skip_other_islands():
    w, ai, hq, foe = arena()
    m = w.map
    dz = w.spawn_unit(1, "bulldozer", T(12), T(40))
    ref = w.spawn_building(1, "refinery", 12, 44)
    for f in m.oil_fields:
        if f.cx < BAND:
            f.reserve = 0.0                 # only fields across the water are left
    assert ai._tanker_field(dz, [ref]) is None
    w.barrels.append({"id": 999, "x": T(BAND + 22), "y": T(40), "oil": 200.0})
    assert ai._nearest_barrel(dz) is None or ai._nearest_barrel(dz)["x"] < BAND * TILE
    rig = w.spawn_building(0, "oil_rig", BAND + 22, 30)
    know(ai, rig)
    eng = w.spawn_unit(1, "engineer", T(12), T(42))
    assert ai._raid_target(eng) is None
    assert ai._burn_target() is None
    # the same jobs on connected land are taken as before
    w2, ai2 = connected_arena()
    rig2 = w2.spawn_building(0, "oil_rig", BAND + 22, 30)
    know(ai2, rig2)
    eng2 = w2.spawn_unit(1, "engineer", T(12), T(42))
    assert ai2._raid_target(eng2) == rig2.id


# ---------------------------------------------------------------------------
# 9-10: transports (lifters)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dif", ["easy", "normal", "hard"])
def test_island_ai_trains_transports(dif):
    w, ai, hq, foe = arena(difficulty=dif)
    w.players[1].faction = "coalition"          # (section 89: the Raiders have no transports)
    ai = AIController(w, 1, dif)
    w.spawn_building(1, "barracks", 14, 34)
    pad = w.spawn_building(1, "heliport", 14, 46)
    w.spawn_unit(1, "bulldozer", T(10), T(36))
    w.players[1].oil = 20000.0
    w.time = ai.prof["airlift_after"] - 30.0
    ai._think_production()
    assert any(q.get("role") == "heavy_heli" for q in pad.queue)
    want = ai.prof["transports"]
    helis = [w.spawn_unit(1, "heavy_heli", T(16 + 2 * i), T(50)) for i in range(want + 1)]
    for h in helis:
        h.heli_mode = "transport"
        h.bombs = 0
    ai._sync_lifters()
    assert len(ai.lifters) == want
    assert ai.lifters == {h.id for h in helis[:want]}
    assert [h.id for h in ai._heavies()] == [helis[-1].id]      # the extra one bombs
    # a lost lifter is replaced (after heavy_gap)
    w.kill(helis[0])
    w.update(SIM_DT)
    ai._sync_lifters()
    assert helis[0].id not in ai.lifters and ai.lift_losses == 1
    assert ai.lift_next_t == pytest.approx(ai.time + ai.prof["heavy_gap"], abs=0.1)


def test_lifter_switches_to_transport_on_pad_and_stays():
    w, ai, hq, foe = arena()
    pad = w.spawn_building(1, "heliport", 14, 46)
    h = w.spawn_unit(1, "heavy_heli", pad.x, pad.y - 2 * TILE)
    assert h.heli_mode == "bomber"
    ai.lifters.add(h.id)
    for _ in range(int(20 / SIM_DT)):
        ai._ready_lifters()
        w.update(SIM_DT)
        if h.heli_mode == "transport":
            break
    assert h.heli_mode == "transport"
    ai._manage_bombers(False)
    run(w, ai, 4)
    assert h.heli_mode == "transport" and h.id not in {u.id for u in ai._heavies()}


# ---------------------------------------------------------------------------
# 11-12: landing zone, job order
# ---------------------------------------------------------------------------
def test_landing_zone_rules():
    w, ai, hq, foe = arena()
    ref = w.spawn_building(0, "refinery", 50, 30)
    tower = w.spawn_building(0, "cannon_tower", 46, 30)
    know(ai, ref, tower)
    h = lifter(w, ai, T(10), T(46))
    pz = ai._compute_staging()
    lz = ai._landing_zone(ref.x, ref.y, pz, h)
    assert lz is not None
    tx, ty = int(lz[0] // TILE), int(lz[1] // TILE)
    assert w.pf.passable(tx, ty)
    assert ai._ground_comp(*lz) == ai._ground_comp(ref.x, ref.y)
    assert ai._danger_at(*lz) == 0.0
    assert w.radiation_at(lz[0], lz[1], False) <= 0.0
    # in the fog with nothing explored over there: no landing zone, look first
    w2, ai2, hq2, foe2 = arena(fog=True)
    ref2 = w2.spawn_building(0, "refinery", 50, 30)
    know(ai2, ref2)
    exp = w2.players[1].explored
    for y in range(w2.map.height):
        for x in range(BAND, w2.map.width):
            exp[y * w2.map.width + x] = 0
    h2 = lifter(w2, ai2, T(10), T(46))
    hawk = w2.spawn_unit(1, "light_heli", T(10), T(44))
    assert ai2._landing_zone(ref2.x, ref2.y, ai2._compute_staging(), h2) is None
    ai2.wave = [w2.spawn_unit(1, "heavy", T(12), T(40)).id]
    ai2.wave_target = [ref2.x, ref2.y, ref2.id]
    ai2.staging = ai2._compute_staging()
    ai2.prof = dict(ai2.prof, airlift_after=0.0)
    assert not ai2._start_airlift(ai2._wave_units())
    assert ai2.lift_recons == 1 and hawk.order == "move"


def test_airlift_job_order():
    w, ai, hq, foe = arena()
    ai.staging = pz = ai._compute_staging()
    hs = [lifter(w, ai, pz[0] + (i - 1) * 3 * TILE, pz[1] - 4 * TILE) for i in range(3)]
    soldiers = [w.spawn_unit(1, "soldier", pz[0] + (i % 5) * TILE, pz[1] + (i // 5) * TILE)
                for i in range(9)]
    jeep = w.spawn_unit(1, "aa_jeep", pz[0] - 2 * TILE, pz[1] + 3 * TILE)
    tank = w.spawn_unit(1, "heavy", pz[0] + 3 * TILE, pz[1] + 3 * TILE)
    here = soldiers + [jeep, tank]
    n = ai._assign_lifts(here, pz)
    assert n == 3
    lifted = {h.carry_target_id for h in hs if h.carry_target_id is not None}
    assert lifted == {tank.id, jeep.id}
    assert LIFT_ORDER.index("heavy") < LIFT_ORDER.index("aa_jeep")
    # the vehicle at the top of LIFT_ORDER went to the first lifter
    assert hs[0].carry_target_id == tank.id
    inf = [h for h in hs if h.carry_target_id is None]
    assert len(inf) == 1 and inf[0].order == "pickup"
    assert 1 <= len(inf[0].load_ids) <= 10
    assert set(inf[0].load_ids) <= {s.id for s in soldiers}


# ---------------------------------------------------------------------------
# 13-14: a whole airlift; stall and survivors
# ---------------------------------------------------------------------------
def lift_setup(difficulty="normal", n_inf=8):
    w, ai, hq, foe = arena(difficulty=difficulty)
    ref = w.spawn_building(0, "refinery", 50, 30)
    know(ai, foe, ref)
    w.spawn_building(1, "heliport", 12, 50)
    hs = [lifter(w, ai, T(14 + 2 * i), T(46)) for i in range(2)]
    vehicles = [w.spawn_unit(1, "heavy", T(10), T(30)), w.spawn_unit(1, "aa_jeep", T(12), T(30))]
    inf = [w.spawn_unit(1, "soldier", T(8 + i % 3), T(32 + i // 3)) for i in range(n_inf)]
    ai.prof = dict(ai.prof)
    ai.prof["airlift_after"] = 0.0
    ai.next_attack_t = 0.0
    return w, ai, ref, hs, vehicles + inf


def test_airlift_delivers_and_hands_over():
    w, ai, ref, hs, units = lift_setup()
    seen = {"states": set(), "routed": False, "landed": 0}

    def watch():
        a = ai.airlift
        if a is not None:
            seen["states"].add(a["state"])
            if a["state"] == "assault" and ai.wave_route:
                seen["routed"] = True
        seen["landed"] = max(seen["landed"], sum(1 for u in units if u.alive
                                                 and w.get(u.id) is not None and right_land(u)))
        return seen["routed"] and seen["landed"] == len(units)

    evs = run(w, ai, 150, watch)
    assert ai.airlifts == 1 and ai.lift_trips >= 3
    assert {"assemble", "lift", "hold", "assault"} >= seen["states"] >= {"lift", "assault"}
    assert seen["landed"] >= int(0.6 * len(units))
    assert seen["routed"]
    assert not [e for e in evs if e["type"] == "unload_failed"]


def test_airlift_stall_and_survivors_hold(monkeypatch):
    w, ai, ref, hs, units = lift_setup()
    run(w, ai, 120, lambda: ai.airlift is not None and ai.airlift["first_drop_t"] is not None
        and not any(h.has_cargo for h in hs))
    assert ai.airlift is not None and any(right_land(u) for u in units if w.get(u.id))
    moves = []
    real = ai._move
    monkeypatch.setattr(ai, "_move", lambda ids, x, y: (moves.append((list(ids), x, y)),
                                                        real(ids, x, y)))
    for h in hs:
        w.kill(h)
    run(w, ai, LIFT_STALL_S + 5)
    assert ai.airlift is None
    assert ai.lift_losses == 2
    landed = [u for u in units if w.get(u.id) is not None and right_land(u)]
    assert landed and {u.id for u in landed} <= set(ai.beachhead) | set(ai.wave)
    for ids, x, y in moves:
        for i in ids:
            u = w.get(i)
            if u is not None and right_land(u):
                assert not ai._needs_air(u.x, u.y, x, y), "ordered across the water"


# ---------------------------------------------------------------------------
# 15: sandstorm - never unload over water
# ---------------------------------------------------------------------------
def storm_soon(w, eta):
    w.storm_start = w.time + eta
    w.storm_end = w.storm_start + data.STORM_DURATION
    for _ in range(3):
        w.update(SIM_DT)
    assert w.storm_info()["state"] == "warning"


def test_storm_warning_never_unloads_over_water():
    w, ai, hq, foe = arena(width=30, weather="sandstorm")
    ref = w.spawn_building(0, "refinery", 54, 30)
    know(ai, ref)
    ai.staging = ai._compute_staging()
    h = lifter(w, ai, T(BAND + 12), T(30))              # mid-channel (30 tiles wide)
    v = w.spawn_unit(1, "heavy", T(10), T(30))
    w.lift(h, v)
    ai.wave = [v.id]
    ai.wave_target = [ref.x, ref.y, ref.id]
    ai.airlift = {"tid": ref.id, "lz": [T(56), T(36)], "pz": list(ai.staging),
                  "state": "lift", "t": w.time, "prog_t": w.time, "first_drop_t": None,
                  "last_t": w.time, "n_there": 0, "sent": [], "esc_t": None, "lz_t": w.time}
    storm_soon(w, 6.0)                                  # cannot make the far shore
    evs = []
    for _ in range(int(12 / SIM_DT)):
        ai.update(SIM_DT)
        w.update(SIM_DT)
        evs += w.drain_events()
        if h.alive and h.order == "unload" and h.unload_pos is not None:
            tx, ty = int(h.unload_pos[0] // TILE), int(h.unload_pos[1] // TILE)
            assert w.pf.passable(tx, ty)
    assert not [e for e in evs if e["type"] in ("unload_failed", "storm_crash")]
    assert v.alive and w.get(v.id) is not None and v.carried_by is None


def test_storm_air_and_ferry_set_down_on_land():
    w, ai, hq, foe = arena(width=30, weather="sandstorm")
    ai.staging = ai._compute_staging()
    h = w.spawn_unit(1, "heavy_heli", T(BAND + 15), T(30))
    h.heli_mode = "transport"
    v = w.spawn_unit(1, "heavy", T(10), T(30))
    w.lift(h, v)
    storm_soon(w, 20.0)
    w.drain_events()
    ai._storm_air("warning")                 # (not a lifter: the plain rule)
    assert h.order == "unload"
    tx, ty = int(h.unload_pos[0] // TILE), int(h.unload_pos[1] // TILE)
    assert w.pf.passable(tx, ty)
    assert not [e for e in w.drain_events() if e["type"] == "unload_failed"]
    # the ferry's storm rule as well
    h2 = w.spawn_unit(1, "heavy_heli", T(BAND + 14), T(20))
    h2.heli_mode = "transport"
    v2 = w.spawn_unit(1, "heavy", T(10), T(20))
    w.lift(h2, v2)
    ai.ferry = {"heli": h2.id, "unit": v2.id, "dest": [T(50), T(20)], "state": "carry",
                "t": w.time}
    ai._manage_ferry()
    assert h2.order == "unload"
    tx, ty = int(h2.unload_pos[0] // TILE), int(h2.unload_pos[1] // TILE)
    assert w.pf.passable(tx, ty)
    assert not [e for e in w.drain_events() if e["type"] == "unload_failed"]


# ---------------------------------------------------------------------------
# 16: save / load
# ---------------------------------------------------------------------------
def test_airlift_save_load_round_trip():
    w, ai, ref, hs, units = lift_setup()
    run(w, ai, 30, lambda: ai.airlift is not None and ai.airlift["state"] == "lift")
    assert ai.airlift is not None and ai.lifters
    ai.beachhead = [units[-1].id]
    ai.beach_pt = [T(48), T(40)]
    ai.lift_lost = [[T(30), T(30), 12.0]]
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w, d)
    assert json.loads(json.dumps(ai2.to_dict())) == d
    assert ai2.airlift == ai.airlift and ai2.lifters == ai.lifters
    assert ai2.lift_trips == ai.lift_trips and ai2.airlifts == 1
    # malformed data loads the defaults
    bad = dict(d, airlift={"lz": "x"}, lifters="nope", beachhead=[1, "a", None],
               beach_pt=[1.0], lift_lost=[[1, 2]])
    ai3 = AIController.from_dict(w, bad)
    assert ai3.airlift is None and ai3.lifters == set() and ai3.beachhead == [1]
    assert ai3.beach_pt is None and ai3.lift_lost == []
    # an old save without the keys
    old = {k: v for k, v in d.items() if k not in (
        "airlift", "lifters", "beachhead", "beach_pt", "beach_evac", "lift_next_t",
        "lift_lost", "route_fail_t", "scout_t", "lift_recon_t")}
    old["counters"] = {k: v for k, v in d["counters"].items() if not k.startswith(
        ("lift", "airlifts"))}
    ai4 = AIController.from_dict(w, old)
    assert ai4.airlift is None and ai4.lifters == set() and ai4.beachhead == []
    assert ai4.lift_trips == 0 and ai4.airlifts == 0


def test_island_game_continues_identically_after_save_and_load(monkeypatch):
    w, ai, ref, hs, units = lift_setup()
    run(w, ai, 25)
    assert ai.airlift is not None
    wd = json.loads(json.dumps(w.to_dict()))
    ad = json.loads(json.dumps(ai.to_dict()))
    real = GameMap.from_dict

    def fake(md):
        return paint(real(md))

    monkeypatch.setattr(GameMap, "from_dict", staticmethod(fake))
    w2 = World.from_dict(wd)
    w2.water = "islands"
    ai2 = AIController.from_dict(w2, ad)
    ai2.prof = ai.prof
    ai2.strict = True
    run(w, ai, 30)
    run(w2, ai2, 30)
    assert json.loads(json.dumps(w2.to_dict())) == json.loads(json.dumps(w.to_dict()))
    assert json.loads(json.dumps(ai2.to_dict())) == json.loads(json.dumps(ai.to_dict()))


# ---------------------------------------------------------------------------
# 17-18: path work stays bounded
# ---------------------------------------------------------------------------
def test_repeated_snaps_across_water_use_the_cache():
    w, ai, hq, foe = arena()
    pf = w.pf
    before = pf.near_failures
    for _ in range(100):
        ai._snap(T(52), T(10))                    # island mode: own land only
    tank = w.spawn_unit(1, "heavy", T(10), T(30))
    for _ in range(100):
        w.cmd_move([tank.id], T(60), T(60))
        w.update(SIM_DT)
    assert pf.near_failures - before <= 1


def test_cut_off_ai_duel_path_work_is_bounded():
    w, ai, hq, foe = arena(difficulty="hard")
    ai0 = AIController(w, 0, "hard")
    ai0.strict = True
    for pid, x0 in ((1, 6), (0, 48)):
        for i in range(4):
            w.spawn_unit(pid, "heavy", T(x0 + i), T(30))
        w.spawn_unit(pid, "buggy", T(x0), T(34))
    pf = w.pf
    calls = {"none": 0}
    real = type(pf).nearest_passable

    def counted(self, *a, **k):
        r = real(self, *a, **k)
        if r is None:
            calls["none"] += 1
        return r

    import wasteland.pathfinding as pfm
    old = pfm.PathFinder.nearest_passable
    pfm.PathFinder.nearest_passable = counted
    try:
        run(w, ai, 120, ais=(ai0,))
    finally:
        pfm.PathFinder.nearest_passable = old
    assert calls["none"] <= 200
    assert pf.near_failures <= 200


# ---------------------------------------------------------------------------
# Lakes: ground distances round the water
# ---------------------------------------------------------------------------
def test_lakes_ground_distance_field_and_front_dir():
    # a lake between the starts with a land rim along the bottom: connected
    w = World(11, "small", fog_of_war=False, _empty=True, generator=1)
    m = w.map
    W = m.width
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL
    for y in range(0, m.height - 8):
        for x in range(BAND, BAND + 20):
            m.tiles[y * W + x] = WATER
    m.water = "lakes"
    w.water = "lakes"
    m.start_positions = [(52, 8), (6, 8)]
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    w.spawn_building(1, "main_building", 6, 8)
    foe = w.spawn_building(0, "main_building", 52, 8)
    ai = AIController(w, 1, "normal")
    know(ai, foe)
    assert not ai._island_mode() and ai._water_rules()
    f = ai._home_field()
    assert f is not None
    # straight across is about 46 tiles, round the lake much further
    assert ai._field_dist(f, T(54), T(10)) > 80 * TILE
    assert ai._road(T(8), T(12), T(54), T(10), f) > 80 * TILE
    fx, fy = ai._front_dir()
    assert fy > 0.5                       # toward the land rim, not over the water
    # normal water keeps the straight line
    w.water = "normal"
    ai._dfields.clear()
    fx2, fy2 = ai._front_dir()
    assert fx2 > 0.9 and ai._home_field() is None
