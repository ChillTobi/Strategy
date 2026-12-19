"""Sneaky attack approaches (ARCHITECTURE.md section 24): waves route around
known defences, normal / hard waves swing to a flank or the rear, hard waves
regroup at the flank point, slip past side fights and remember failed sides.
Easy waves stay direct and draw no random numbers."""
import json
import math

from wasteland import ai as ai_mod
from wasteland.ai import AIController, PROFILES
from wasteland.mapgen import MOUNTAIN
from wasteland.settings import SIM_DT, TILE

from test_world import T, arena, set_tiles

AIController.strict = True

STAGING = (T(6), T(31))


def step(w, ais, seconds, until=None):
    for _ in range(int(round(seconds / SIM_DT))):
        for a in ais:
            a.update(SIM_DT)
        w.update(SIM_DT)
        w.drain_events()
        if until is not None and until():
            return True
    return False


def known(ai, b):
    ai.known_buildings[b.id] = [b.role, b.x, b.y, b.tx, b.ty, b.w, b.h, ai.time]


def launch(ai, units, target, mode=None):
    ai.wave = [u.id for u in units]
    ai.wave_size0 = len(units)
    ai.wave_no = 1
    ai.attacks_launched = 1
    ai._reset_wave_nav()
    ai.next_attack_t = 1e9
    ai.wave_target = [target.x, target.y, target.id]
    known(ai, target)
    ai.staging = STAGING
    if mode is not None:
        return ai._apply_wave_mode(mode)
    return ai.wave_mode


def trucks(w, n=6, x=8, role="cannon_truck"):
    return [w.spawn_unit(1, role, T(x) + 12 * (k % 2), T(29 + k % 5)) for k in range(n)]


def lead_tile(units):
    gx = sum(u.x for u in units) / len(units)
    gy = sum(u.y for u in units) / len(units)
    lead = min(units, key=lambda u: math.hypot(u.x - gx, u.y - gy))
    return int(lead.x // TILE), int(lead.y // TILE)


def tower_dist(tile, b):
    return math.hypot((tile[0] + 0.5) * TILE - b.x, (tile[1] + 0.5) * TILE - b.y) / TILE


def bearing_dev(ax, ay, bx, by):
    """Angle (degrees, 0..180) between two directions."""
    d = math.atan2(ay, ax) - math.atan2(by, bx)
    return abs((d + math.pi) % (2 * math.pi) - math.pi) * 180 / math.pi


# ---------------------------------------------------------------------------
# M1: per-call cost list
# ---------------------------------------------------------------------------

def test_find_tiles_extra_list_is_private():
    w = arena()
    pf = AIController(w, 1, "hard")._pf()
    ov = list(pf.extra)
    for x in range(20, 23):
        for y in range(0, 41):
            ov[(y + 1) * pf.pw + x + 1] = 50.0
    before = list(pf.extra)
    r = pf.find_tiles(5, 20, 40, 20, extra=ov)
    assert len(r) > 2 and r[-1] == (40, 20)
    assert not any(20 <= x <= 22 and y <= 40 for x, y in r)
    assert pf.extra == before
    plain = pf.find_tiles(5, 20, 40, 20)
    assert plain == pf.find_tiles(5, 20, 40, 20, extra=list(pf.extra))
    assert all(y == 20 for _x, y in plain)


def test_profiles_have_sneak_keys():
    keys = ("route_danger", "route_margin", "route_units", "flank_chance", "rear_share",
            "flank_noise", "flank_regroup", "approach_memory", "sneak_conduct")
    for name, p in PROFILES.items():
        for k in keys:
            assert k in p, (name, k)
    assert PROFILES["easy"]["route_danger"] == 0 and PROFILES["easy"]["flank_chance"] == 0
    assert PROFILES["hard"]["flank_chance"] > PROFILES["normal"]["flank_chance"] > 0


# ---------------------------------------------------------------------------
# M2 / M3: mode choice and danger-aware routes
# ---------------------------------------------------------------------------

def test_easy_waves_stay_direct_without_rng():
    w = arena()
    target = w.spawn_building(0, "power_plant", 54, 30)
    ai = AIController(w, 1, "easy")
    units = trucks(w, role="soldier")
    launch(ai, units, target)
    ai.wave_no = 3
    st = ai.rng.getstate()
    for _ in range(50):
        assert ai._pick_wave_mode(units) == "direct"
    assert ai.rng.getstate() == st
    ai._plan_route(units, target.x, target.y)
    sx, sy = lead_tile(units)
    pf = ai._pf()
    assert ai.wave_route == pf.find_tiles(sx, sy, int(target.x // TILE), int(target.y // TILE))
    assert ai.rng.getstate() == st


def _picks(seed):
    w = arena(seed=seed)
    target = w.spawn_building(0, "power_plant", 54, 30)
    ai = AIController(w, 1, "hard")
    units = trucks(w)
    launch(ai, units, target)
    ai.wave_no = 2
    return ai, units, [ai._pick_wave_mode(units) for _ in range(30)]


def test_mode_choice_varies_on_hard_and_is_deterministic():
    ai, units, a = _picks(11)
    _ai2, _u2, b = _picks(11)
    assert a == b
    assert len(set(a)) >= 2
    assert "flank" in a or "rear" in a
    ai.wave_no = 1
    st = ai.rng.getstate()
    assert ai._pick_wave_mode(units) == "avoid"
    assert ai.rng.getstate() == st


def _tower_setup(difficulty, mode, tower_at=(30, 30)):
    w = arena()
    target = w.spawn_building(0, "power_plant", 54, 30)
    tower = w.spawn_building(0, "cannon_tower", *tower_at)
    ai = AIController(w, 1, difficulty)
    units = trucks(w)
    launch(ai, units, target, mode)
    known(ai, tower)
    return w, ai, units, target, tower


def test_avoid_route_skirts_known_tower():
    # route tiles stay out of the tower's real range (hard: even with the
    # +20 % range upgrade the AI cannot see)
    for diff, mode, gap in (("hard", "avoid", 11.3 + 1), ("normal", "avoid", 9.4 + 1)):
        w, ai, units, target, tower = _tower_setup(diff, mode)
        pf = ai._pf()
        before = list(pf.extra)
        ai._plan_route(units, target.x, target.y)
        r, rem = ai.wave_route, ai._route_rem
        assert r
        assert all(tower_dist(t, tower) > gap for t, left in zip(r, rem) if left > 4), diff
        assert ai.route_detours == 1
        assert pf.extra == before
    for diff, mode in (("easy", None), ("hard", "direct")):
        w, ai, units, target, tower = _tower_setup(diff, mode)
        ai._plan_route(units, target.x, target.y)
        assert any(tower_dist(t, tower) < 3 for t in ai.wave_route), diff
        assert ai.route_detours == 0


def test_no_known_defence_keeps_plain_route():
    w = arena()
    target = w.spawn_building(0, "power_plant", 54, 30)
    ai = AIController(w, 1, "hard")
    units = trucks(w)
    launch(ai, units, target, "avoid")
    assert ai._route_costs(target.x, target.y) is None
    ai._plan_route(units, target.x, target.y)
    sx, sy = lead_tile(units)
    assert ai.wave_route == ai._pf().find_tiles(sx, sy, int(target.x // TILE),
                                                int(target.y // TILE))


def test_target_inside_defence_cover_stays_bounded():
    w, ai, units, target, tower = _tower_setup("hard", "avoid", tower_at=(52, 30))
    ai._plan_route(units, target.x, target.y)
    pf = ai._pf()
    assert pf.last_expansions < ai_mod.ROUTE_MAX_EXP
    ex, ey = ai.wave_route[-1]
    assert math.hypot((ex + 0.5) * TILE - target.x, (ey + 0.5) * TILE - target.y) < 5 * TILE


def test_flank_point_geometry():
    w, ai, units, target, tower = _tower_setup("hard", "flank", tower_at=(44, 31))
    assert ai.wave_mode == "flank"
    wx, wy = ai.wave_wp
    dev = bearing_dev(wx - target.x, wy - target.y, STAGING[0] - target.x, STAGING[1] - target.y)
    assert dev >= 55
    pf = ai._pf()
    tx_, ty_ = int(wx // TILE), int(wy // TILE)
    assert 4 <= tx_ <= 59 and 4 <= ty_ <= 59
    assert pf.passable(tx_, ty_)
    assert pf.component(tx_, ty_) == pf.component(int(STAGING[0] // TILE), int(STAGING[1] // TILE))
    assert 0 <= ai.wave_side <= 7
    ai._plan_route(units, target.x, target.y)
    assert ai.wave_wp_i > 0
    last = ai.wave_route[-9:]
    sdx = sum(abs(last[k + 1][0] - last[k][0]) for k in range(len(last) - 1))
    sdy = sum(abs(last[k + 1][1] - last[k][1]) for k in range(len(last) - 1))
    assert sdy > sdx
    # the rear: well behind the target; here the map edge leaves no room
    # behind it, so the wave takes a flank instead
    mode = ai._apply_wave_mode("rear")
    assert mode == "flank"
    # with room behind the target the rear point is used
    w2 = arena()
    t2 = w2.spawn_building(0, "power_plant", 40, 30)
    ai2 = AIController(w2, 1, "hard")
    assert launch(ai2, trucks(w2), t2, "rear") == "rear"
    wx, wy = ai2.wave_wp
    assert bearing_dev(wx - t2.x, wy - t2.y, STAGING[0] - t2.x, STAGING[1] - t2.y) >= 120


def test_flank_point_near_corner_is_clamped():
    w = arena()
    target = w.spawn_building(0, "power_plant", 58, 58)
    ai = AIController(w, 1, "hard")
    units = trucks(w)
    pf = ai._pf()
    comp = pf.component(int(STAGING[0] // TILE), int(STAGING[1] // TILE))
    for mode in ("flank", "rear"):
        got = launch(ai, units, target, mode)
        if got != "avoid":
            tx_, ty_ = int(ai.wave_wp[0] // TILE), int(ai.wave_wp[1] // TILE)
            assert 4 <= tx_ <= 59 and 4 <= ty_ <= 59
            assert pf.passable(tx_, ty_) and pf.component(tx_, ty_) == comp
    # every candidate area walled off from the staging point: no waypoint
    set_tiles(w, [(30, y) for y in range(64)], MOUNTAIN)
    for mode in ("flank", "rear"):
        assert launch(ai, units, target, mode) == "avoid"
        assert ai.wave_wp is None and ai.wave_side == -1


# ---------------------------------------------------------------------------
# a flank wave in action
# ---------------------------------------------------------------------------

def test_flank_wave_regroups_then_arrives_without_going_direct():
    w, ai, units, target, tower = _tower_setup("hard", "flank", tower_at=(44, 31))
    assert ai.wave_mode == "flank"
    wx, wy = ai.wave_wp
    seen = {"direct": False, "min_tower": 1e9, "min_wp": 1e9}

    def until():
        seen["direct"] = seen["direct"] or ai.wave_direct
        alive = [u for u in units if u.alive]
        if alive:
            cx = sum(u.x for u in alive) / len(alive)
            cy = sum(u.y for u in alive) / len(alive)
            seen["min_wp"] = min(seen["min_wp"], math.hypot(cx - wx, cy - wy) / TILE)
        for u in units:
            if u.alive:
                seen["min_tower"] = min(seen["min_tower"],
                                        math.hypot(u.x - tower.x, u.y - tower.y) / TILE)
        alive = [u for u in units if u.alive]
        if not target.alive or not alive:
            return True
        cx = sum(u.x for u in alive) / len(alive)
        cy = sum(u.y for u in alive) / len(alive)
        return math.hypot(cx - target.x, cy - target.y) < 8 * TILE

    assert step(w, [ai], 150, until=until)
    assert ai.wave_wp is None
    assert seen["min_wp"] < 6                   # it came round through the flank point
    assert not seen["direct"]
    assert seen["min_tower"] > 8
    assert ai.wave_mode == "flank"


def test_hard_wave_holds_at_the_flank_point_until_regrouped():
    w, ai, units, target, tower = _tower_setup("hard", "flank", tower_at=(44, 31))
    ai._plan_route(units, target.x, target.y)
    wx, wy = ai.wave_wp
    for u in units[:3]:                         # half of the wave is there already
        u.x, u.y = wx, wy
    moved = []
    ai.world.cmd_move = lambda ids, x, y, queue=False: moved.append((list(ids), x, y))
    w.time += 5.0
    assert ai._at_waypoint(units) is True
    assert ai.wave_wp is not None and ai.wave_wp_t == w.time and ai.wave_prog_t == w.time
    assert moved and set(moved[0][0]) == {u.id for u in units[3:]} and moved[0][1:] == (wx, wy)
    # the stragglers do not come: after FLANK_REGROUP_S the push starts anyway
    w.time += ai_mod.FLANK_REGROUP_S + 0.1
    assert ai._at_waypoint(units) is False
    assert ai.wave_wp is None and ai.wave_wp_i == -1 and ai.wave_leg is None
    # a normal wave does not wait
    w, ai, units, target, tower = _tower_setup("normal", "flank", tower_at=(44, 31))
    if ai.wave_mode == "flank":
        ai._plan_route(units, target.x, target.y)
        assert ai._at_waypoint(units) is False and ai.wave_wp is None


def _far_flank(difficulty="hard", n=6, role="cannon_truck"):
    w = arena()
    target = w.spawn_building(0, "power_plant", 54, 30)
    ai = AIController(w, 1, difficulty)
    units = trucks(w, n=n, role=role)
    launch(ai, units, target, "flank")
    return w, ai, units, target


def test_sneaking_wave_skips_side_sieges():
    for mode, expect in (("flank", False), ("direct", True)):
        w, ai, units, target = _far_flank()
        ai._apply_wave_mode(mode)
        side = w.spawn_building(0, "cannon_tower", 14, 41)     # ~12 tiles from the wave
        known(ai, side)
        ai._plan_route(units, target.x, target.y)
        if mode == "flank":
            assert ai._sneaking()
        calls = []
        ai._start_siege = lambda *a, **k: calls.append(a) or False
        ai._drive_wave()
        assert bool(calls) == expect, mode


def test_sneaking_wave_ignores_bystanders_but_fights_back():
    # (a) an unarmed bystander: no fight
    w, ai, units, target = _far_flank()
    ai._plan_route(units, target.x, target.y)
    calls = []
    ai._wave_fight = lambda us, near, cx, cy: calls.append(list(near))
    w.spawn_unit(0, "harvester", T(16), T(31))
    ai._drive_wave()
    assert calls == []
    # (b) an armed unit that hit the wave: it fights back
    w, ai, units, target = _far_flank()
    ai._plan_route(units, target.x, target.y)
    calls = []
    ai._wave_fight = lambda us, near, cx, cy: calls.append(list(near))
    foe = w.spawn_unit(0, "soldier", T(17), T(31))
    units[0].last_attacker = foe.id
    ai._drive_wave()
    assert len(calls) == 1 and foe in calls[0]
    # ... but an order the enemy gave (its intent, invisible to a player) is no hit
    w, ai, units, target = _far_flank()
    ai._plan_route(units, target.x, target.y)
    calls = []
    ai._wave_fight = lambda us, near, cx, cy: calls.append(list(near))
    foe = w.spawn_unit(0, "soldier", T(17), T(31))
    foe.target_id = units[0].id
    ai._drive_wave()
    assert calls == []
    # ... an armed unit 8 tiles away that leaves the wave alone is passed by
    w, ai, units, target = _far_flank()
    ai._plan_route(units, target.x, target.y)
    calls = []
    ai._wave_fight = lambda us, near, cx, cy: calls.append(list(near))
    w.spawn_unit(0, "soldier", T(17), T(31))
    ai._drive_wave()
    assert calls == []
    # (c) a normal AI has no sneak conduct: it fights
    w, ai, units, target = _far_flank("normal")
    ai._apply_wave_mode("flank")
    ai._plan_route(units, target.x, target.y)
    assert not ai._sneaking()
    calls = []
    ai._wave_fight = lambda us, near, cx, cy: calls.append(list(near))
    foe = w.spawn_unit(0, "soldier", T(17), T(31))
    ai._drive_wave()
    assert len(calls) == 1 and foe in calls[0]


def test_flank_stall_degrades_to_avoid_then_direct():
    w, ai, units, target = _far_flank()
    assert ai.wave_mode == "flank"
    ai._plan_route(units, target.x, target.y)
    ai.wave_prog_t = w.time - 31
    ai.wave_best = 0
    ai._drive_wave()
    assert ai.wave_mode == "avoid" and ai.wave_wp is None
    assert ai.wave_direct is False and ai.flank_degrades == 1
    assert ai.wave_side >= 0                    # a later failure still marks the side
    ai._plan_route(units, target.x, target.y)
    ai.wave_prog_t = w.time - 31
    ai.wave_best = 0
    ai._drive_wave()
    assert ai.wave_direct is True and ai.flank_degrades == 1


def test_replans_refresh_the_watchdog_a_bounded_number_of_times():
    w, ai, units, target = _far_flank()
    for k in range(ai_mod.ROUTE_RESET_MAX):
        ai.wave_best = 5.0
        ai._plan_route(units, target.x, target.y)
        assert ai.wave_best == 1e9 and ai.wave_replans == k + 1
    ai.wave_best = 5.0
    ai._plan_route(units, target.x, target.y)
    assert ai.wave_best == 5.0
    # a direct wave never touches the watchdog
    ai._apply_wave_mode("direct")
    ai._reset_wave_nav()
    ai.wave_best = 5.0
    ai._plan_route(units, target.x, target.y)
    assert ai.wave_best == 5.0 and ai.wave_replans == 0


# ---------------------------------------------------------------------------
# M4: memory of failed approaches
# ---------------------------------------------------------------------------

def test_failed_side_is_avoided_next_time():
    w, ai, units, target = _far_flank()
    ai._plan_route(units, target.x, target.y)
    ai.wave_mode = "flank"
    ai.wave_side = 2
    ai._note_approach(True)
    assert ai.bad_sectors[0][0] == 2
    assert ai.flank_next is False
    assert ai.bad_route_cells and len(ai.bad_route_cells) <= ai_mod.MAX_BAD_CELLS
    assert ai.failed_approaches == 1
    for _ in range(5):
        ap = ai._approach_point(target.x, target.y, "flank")
        assert ap is not None and ap[2] not in (1, 2, 3)
    assert ai.approach_switches >= 1
    # the failed corridor is banded on the next plan
    assert ai._route_costs(target.x, target.y) is not None
    # a failed plain approach: the next wave must flank
    ai.wave_mode = "avoid"
    ai.wave_side = 4
    ai._note_approach(True)
    assert ai.flank_next is True
    ai.wave_no = 3
    assert ai._pick_wave_mode(units) in ("flank", "rear")
    assert ai.flank_next is False


def test_memory_per_difficulty():
    # normal: only the last failed side
    w, ai, units, target = _far_flank("normal")
    ai.wave_mode = "flank"
    ai.wave_side = 2
    ai._note_approach(True)
    ai.wave_side = 5
    ai._note_approach(True)
    assert [s for s, _t in ai.bad_sectors] == [5]
    assert ai.bad_sectors[0][1] == w.time + PROFILES["normal"]["approach_memory"]
    assert ai.bad_route_cells == []
    # easy: no memory
    w, ai, units, target = _far_flank("easy")
    ai.wave_mode = "flank"
    ai.wave_side = 2
    ai._note_approach(True)
    assert ai.bad_sectors == [] and ai.failed_approaches == 0
    # hard: several sides, forgotten after approach_memory
    w, ai, units, target = _far_flank("hard")
    ai._plan_route(units, target.x, target.y)
    ai.wave_mode = "flank"
    for side in (1, 2, 3, 4, 5):
        ai.wave_side = side
        ai._note_approach(True)
    assert [s for s, _t in ai.bad_sectors] == [2, 3, 4, 5]
    ai.wave_side = 5
    ai._note_approach(False)                    # success on side 5
    assert [s for s, _t in ai.bad_sectors] == [2, 3, 4] and ai.bad_route_cells == []
    w.time += 601
    ai.wave_no = 3
    ai._pick_wave_mode(units)
    assert ai.bad_sectors == []


def test_wave_end_resets_mode():
    w, ai, units, target = _far_flank()
    assert ai.wave_mode == "flank"
    ai.wave = []
    ai._manage_wave([])
    assert ai.wave_mode == "direct" and ai.wave_wp is None and ai.wave_side == -1
    # a re-target keeps the mode but drops the waypoint
    w, ai, units, target = _far_flank()
    assert ai.wave_mode == "flank" and ai.wave_wp is not None
    other = w.spawn_building(0, "refinery", 50, 8)
    del ai.known_buildings[target.id]
    known(ai, other)
    ai._choose_wave_target()
    assert ai.wave_target[2] == other.id
    assert ai.wave_mode == "flank" and ai.wave_wp is None and ai.wave_wp_i == -1


def _kill(w, units):
    for u in units:
        u.hp = 0
        u.alive = False
    w.update(SIM_DT)


def _near_target(ai):
    """The wave had come close to its target on its route."""
    ai.wave_route_i = len(ai.wave_route) - 6


def test_wave_wipe_out_and_recall_mark_the_side():
    # wiped out near the target, seen by the normal update (the military think
    # prunes dead ids before the wave is driven)
    w, ai, units, target = _far_flank()
    side = ai.wave_side
    ai._plan_route(units, target.x, target.y)
    _near_target(ai)
    _kill(w, units)
    ai._think_military()
    assert ai.wave == [] and ai.wave_mode == "direct" and ai.failed_approaches == 1
    assert [s for s, _t in ai.bad_sectors] == [side]
    # hard: only the corridor stretch the wave failed on is banded
    cw = (ai._pf().width + 3) // 4
    home = (lead_tile(units)[1] // 4) * cw + lead_tile(units)[0] // 4
    assert ai.bad_route_cells and home not in ai.bad_route_cells
    # wiped out in mid-field (far from the target): the side was never tested
    w, ai, units, target = _far_flank()
    ai._plan_route(units, target.x, target.y)
    _kill(w, units)
    ai._think_military()
    assert ai.wave == [] and ai.failed_approaches == 0 and ai.bad_sectors == []
    # the whole wave limps home (below retreat_hp) near the target
    w, ai, units, target = _far_flank()
    side = ai.wave_side
    ai._plan_route(units, target.x, target.y)
    _near_target(ai)
    for u in units:
        u.hp = u.max_hp * 0.1
    ai._think_military()
    assert ai.wave == [] and len(ai.retreating) == len(units)
    assert ai.failed_approaches == 1 and [s for s, _t in ai.bad_sectors] == [side]
    # a recall (heavy losses) in mid-field does not blame the side either
    w, ai, units, target = _far_flank(n=8)
    ai._plan_route(units, target.x, target.y)
    _kill(w, units[:6])
    ai._drive_wave()
    assert ai.wave == [] and ai.failed_approaches == 0 and ai.bad_sectors == []


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

NEW_KEYS = ("wave_mode", "wave_wp", "wave_wp_i", "wave_wp_t", "wave_side", "wave_replans",
            "flank_next", "bad_sectors", "bad_route_cells", "bad_route_until")
NEW_COUNTERS = ("avoid_waves", "flank_waves", "rear_waves", "route_detours",
                "approach_switches", "failed_approaches", "flank_degrades")


def test_sneaky_state_save_load():
    w, ai, units, target = _far_flank()
    ai._plan_route(units, target.x, target.y)
    ai.wave_mode = "rear"
    ai.wave_wp = [T(40), T(50)]
    ai.wave_wp_i = len(ai.wave_route) // 2
    ai.wave_wp_t = 12.5
    ai.wave_side = 3
    ai.wave_replans = 2
    ai.flank_next = True
    ai.bad_sectors = [[1, 900.0]]
    ai.bad_route_cells = [5, 6]
    ai.bad_route_until = 700.0
    for i, k in enumerate(NEW_COUNTERS):
        setattr(ai, k, i + 1)
    d = ai.to_dict()
    assert json.loads(json.dumps(d)) == d
    ai2 = AIController.from_dict(w, json.loads(json.dumps(d)))
    assert ai2.to_dict() == d
    assert ai2.wave_mode == "rear" and ai2.wave_wp == [T(40), T(50)]
    # an old save
    old = json.loads(json.dumps(d))
    for k in NEW_KEYS:
        del old[k]
    for k in NEW_COUNTERS:
        del old["counters"][k]
    o = AIController.from_dict(w, old)
    assert (o.wave_mode, o.wave_wp, o.wave_wp_i, o.wave_side) == ("direct", None, -1, -1)
    assert o.bad_sectors == [] and o.bad_route_cells == [] and o.flank_next is False
    assert o.wave_replans == 0 and o.bad_route_until == 0.0
    assert all(getattr(o, k) == 0 for k in NEW_COUNTERS)
    # a corrupt save
    bad = json.loads(json.dumps(d))
    bad.update(wave_mode="zigzag", wave_wp="x", wave_side=99, bad_sectors=[[9, "a"], "q"],
               bad_route_cells=["z", 3, True], wave_wp_t="?", wave_replans=None)
    o = AIController.from_dict(w, bad)
    assert (o.wave_mode, o.wave_wp, o.wave_wp_i, o.wave_side) == ("direct", None, -1, -1)
    assert o.bad_sectors == [] and o.bad_route_cells == [3]
    assert o.wave_wp_t == 0.0 and o.wave_replans == 0
    # non-finite numbers (json reads Infinity / NaN) fall back to the defaults
    bad = json.loads(json.dumps(d))
    bad.update(wave_side=math.inf, bad_sectors=[[math.inf, 1.0], [2, math.nan], [3, 50.0]],
               wave_wp=[math.nan, T(5)], wave_wp_t=math.inf, bad_route_until=math.nan,
               wave_wp_i=math.inf, wave_replans=math.nan)
    o = AIController.from_dict(w, json.loads(json.dumps(bad)))
    assert (o.wave_wp, o.wave_wp_i, o.wave_side) == (None, -1, -1)
    assert o.bad_sectors == [[3, 50.0]]
    assert o.wave_wp_t == 0.0 and o.bad_route_until == 0.0 and o.wave_replans == 0
    assert o.wave_mode == "rear" and o.flank_next is True
    # a waypoint index outside the route is dropped with the waypoint
    bad = json.loads(json.dumps(d))
    bad["wave_wp_i"] = 10 ** 6
    o = AIController.from_dict(w, bad)
    assert o.wave_wp is None and o.wave_wp_i == -1


def test_rear_wave_goes_round_and_kills_an_open_target():
    """Review fix: the rear point straight behind an undefended target used to
    lead the route past it; the sneak filter then hid the target and the
    wave went home without a shot."""
    w = arena(size="medium")
    target = w.spawn_building(0, "power_plant", 82, 47)
    ai = AIController(w, 1, "hard")
    comp = ("cannon_truck",) * 4 + ("buggy",) * 4
    units = [w.spawn_unit(1, comp[k], T(10) + 14 * (k % 2), T(45 + k % 6)) for k in range(8)]
    launch(ai, units, target)
    ai.staging = (T(10), T(48))
    ai.wave_no = 2
    assert ai._apply_wave_mode("rear") == "rear"
    ai._plan_route(units, target.x, target.y)
    # the way to the rear point keeps off the target
    first = ai.wave_route[:ai.wave_wp_i + 1]
    assert ai.wave_wp_i > 0
    assert min(tower_dist(t, target) for t in first) > ai_mod.FLANK_KEEP_OFF_TILES - 1
    ends = []
    end = ai._end_wave
    ai._end_wave = lambda us, delay: ends.append(delay) or end(us, delay)
    assert step(w, [ai], 120, until=lambda: not target.alive)
    assert ends == [] and all(u.alive for u in units)


def test_routed_wave_passes_side_defences_it_goes_round():
    w, ai, units, target, tower = _tower_setup("hard", "avoid", tower_at=(21, 31))
    other = w.spawn_building(0, "cannon_tower", 15, 31)       # in reach of the wave
    near = [tower, other, target]
    assert ai._pass_side_defences(units, near) == [other, target]
    units[0].last_attacker = tower.id                         # it hit the wave
    assert ai._pass_side_defences(units, near) == near
    units[0].last_attacker = None
    # a defence that covers the target is part of the target's approach
    cover = w.spawn_building(0, "cannon_tower", 52, 28)
    ai.wave_target = [T(53), T(31), target.id]
    assert cover in ai._pass_side_defences(units, [cover])
    # a direct wave (easy) fights it: the filter is not used
    w, ai, units, target, tower = _tower_setup("easy", None, tower_at=(21, 31))
    calls = []
    ai._wave_fight = lambda us, near, cx, cy: calls.append(list(near))
    ai._pass_side_defences = None                              # must not be called
    ai._plan_route(units, target.x, target.y)
    ai._drive_wave()
