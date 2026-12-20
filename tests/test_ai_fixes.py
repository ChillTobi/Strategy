"""Regression tests for AI fixes: attack waves follow the real route and
never ping-pong around obstacles, a stalled wave is called off, guessed
targets are replaced by real ones, ruined bases are searched, the oil economy
keeps going in the late game, and a side left without buildings or armed
units is defeated."""
import json
import math

import pytest

from wasteland import ai as ai_mod
from wasteland.ai import AIController
from wasteland.mapgen import MOUNTAIN
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

from test_world import T, arena, set_tiles

AIController.strict = True


def step(w, ais, seconds, until=None):
    for _ in range(int(round(seconds / SIM_DT))):
        for a in ais:
            a.update(SIM_DT)
        w.update(SIM_DT)
        w.drain_events()
        if until is not None and until():
            return True
    return False


def centroid(units):
    units = [u for u in units if u.alive]
    return (sum(u.x for u in units) / len(units), sum(u.y for u in units) / len(units))


def pocket_arena():
    """A U-shaped ridge open to the west; its inside faces a target in the east.

    A straight-line leg from inside the pocket points through the ridge, so
    the units' own path to it leads out west and around, and the next
    straight leg from out there points back into the pocket.
    """
    w = arena()
    wall = [(40, y) for y in range(5, 58)]
    wall += [(x, 5) for x in range(7, 41)] + [(x, 57) for x in range(7, 41)]
    set_tiles(w, wall, MOUNTAIN)
    return w


def launch(ai, units, target):
    ai.wave = [u.id for u in units]
    ai.wave_size0 = len(units)
    ai.wave_no = 1
    ai.attacks_launched = 1
    ai._reset_wave_nav()
    ai.next_attack_t = 1e9
    ai.wave_target = [target.x, target.y, target.id]
    ai.known_buildings[target.id] = [target.role, target.x, target.y, target.tx, target.ty,
                                     target.w, target.h, ai.time]


# ---------------------------------------------------------------------------
# ROB-2 / PLAY-2: legs follow the A* route, so a wave gets around a ridge
# ---------------------------------------------------------------------------

def test_wave_gets_around_a_ridge_instead_of_ping_ponging():
    w = pocket_arena()
    target = w.spawn_building(0, "power_plant", 54, 30)
    ai = AIController(w, 1, "normal")
    units = [w.spawn_unit(1, "soldier", T(34) + 12 * (k % 3), T(30) + 12 * (k // 3))
             for k in range(6)]
    launch(ai, units, target)
    legs = []
    seen = set()

    def reached():
        if ai.wave_leg is not None and ai.wave_leg not in seen:
            seen.add(ai.wave_leg)
            legs.append((ai.wave_leg, ai.wave_route_i, ai.wave_direct))
        cx, cy = centroid(units)
        return not target.alive or math.hypot(cx - target.x, cy - target.y) < 12 * TILE

    assert step(w, [ai], 300, until=reached), (centroid(units), legs)
    # every leg lay further along the one planned route: never back again
    route_legs = [i for (_leg, i, direct) in legs if not direct]
    assert route_legs == sorted(route_legs), legs
    assert not any(direct for (_l, _i, direct) in legs), legs
    assert ai.wave and ai.attacks_launched == 1


def test_route_legs_never_increase_the_path_distance():
    w = pocket_arena()
    target = w.spawn_building(0, "power_plant", 54, 30)
    ai = AIController(w, 1, "hard")
    units = [w.spawn_unit(1, "cannon_truck", T(34), T(28 + 2 * k)) for k in range(4)]
    launch(ai, units, target)
    ai.staging = (T(5), T(5))
    ai._drive_wave()
    assert ai.wave_route is not None
    # the route leads out of the pocket to the west first
    assert ai.wave_route[0][0] < 40 and min(x for x, _ in ai.wave_route) < 7
    leg = ai.wave_leg
    assert leg is not None and leg[0] < T(34)           # first leg: away from the wall
    rem0 = ai._route_rem[0]
    for k in range(20):
        step(w, [], 2.0)
        ai._drive_wave()
        if not target.alive or ai.wave_route is None:
            break
        assert ai._route_rem[ai.wave_route_i] <= rem0 + 1e-6
        rem0 = ai._route_rem[ai.wave_route_i]


def test_stalled_wave_goes_direct_then_is_called_off():
    w = arena()
    target = w.spawn_building(0, "power_plant", 50, 30)
    ai = AIController(w, 1, "normal")
    units = [w.spawn_unit(1, "soldier", T(10), T(28 + k)) for k in range(5)]
    launch(ai, units, target)
    moves = []
    w.cmd_move = lambda ids, x, y, queue=False: moves.append((list(ids), x, y))  # units stuck
    t0 = w.time
    assert step(w, [ai], ai_mod.WAVE_DIRECT_AFTER + 5, until=lambda: ai.wave_direct)
    # the direct order goes straight to the target
    assert any(abs(x - target.x) < 3 * TILE and abs(y - target.y) < 3 * TILE
               for _ids, x, y in moves)
    assert step(w, [ai], ai_mod.WAVE_ABORT_AFTER, until=lambda: not ai.wave)
    assert w.time - t0 <= ai_mod.WAVE_ABORT_AFTER + 5
    # the units are home units again and a new wave may launch soon
    assert ai.wave_target is None and ai.wave_route is None
    assert ai.next_attack_t <= w.time + 30.0 + 1e-6
    home = [u for u in units if u.id not in ai.wave]
    assert len(home) == 5


def test_wave_ignores_enemies_it_cannot_shoot():
    # cannon trucks cannot hit aircraft: a wave must not freeze facing enemy
    # helicopters (the "fight" never starts and the watchdog never fires).
    # (Since feature update 3 the helicopters' own guns hit aircraft.)
    w = arena()
    target = w.spawn_building(0, "power_plant", 50, 50)
    ai = AIController(w, 1, "normal")
    trucks = [w.spawn_unit(1, "cannon_truck", T(20), T(20 + k)) for k in range(3)]
    for k in range(3):
        w.spawn_unit(0, "light_heli", T(23), T(20 + k))
    launch(ai, trucks, target)
    ai.staging = (T(5), T(5))
    ai._drive_wave()
    assert ai.wave_leg is not None
    assert all(u.order == "move" for u in trucks)


def test_guessed_target_is_replaced_by_a_known_building():
    w = arena(fog=True)
    ai = AIController(w, 1, "hard")
    units = [w.spawn_unit(1, "buggy", T(10), T(10 + k)) for k in range(4)]
    plant = w.spawn_building(0, "power_plant", 50, 50)
    ai.staging = (T(5), T(5))
    ai.wave = [u.id for u in units]
    ai.wave_size0 = 4
    ai.wave_target = [T(40), T(5), None]
    assert not ai._target_gone()
    ai.known_buildings[plant.id] = ["power_plant", plant.x, plant.y, plant.tx, plant.ty,
                                    plant.w, plant.h, 0.0]
    assert ai._target_gone()
    ai._drive_wave()
    assert ai.wave_target is not None and ai.wave_target[2] == plant.id
    assert ai.wave_route and ai.wave_leg is not None


# ---------------------------------------------------------------------------
# PLAY-3: the area around a destroyed base is searched; hopeless sides lose
# ---------------------------------------------------------------------------

def test_wave_searches_around_a_destroyed_building():
    w = arena(fog=True)
    hq = w.spawn_building(0, "main_building", 30, 30)
    # a building out of the wave's sight, on the far side of the HQ
    plant = w.spawn_building(0, "power_plant", 38, 30)
    ai = AIController(w, 1, "normal")
    ai.enemy_guess = (T(4), T(60))          # the map-wide guess leads elsewhere
    units = [w.spawn_unit(1, "cannon_truck", T(24), T(29 + k)) for k in range(4)]
    ai.staging = (T(5), T(5))
    step(w, [], 0.5)
    ai._think_intel()
    assert hq.id in ai.known_buildings and plant.id not in ai.known_buildings
    launch(ai, units, hq)
    w.kill(hq)
    step(w, [], 0.5)
    ai._think_intel()
    assert hq.id not in ai.known_buildings
    assert ai.search_spots, "no search planned around the ruins"
    # without other known buildings the wave searches next to the ruins
    tgt = ai._pick_target(units)
    assert tgt[2] is None and math.hypot(tgt[0] - hq.x, tgt[1] - hq.y) <= \
        (ai_mod.RUIN_SEARCH_TILES + 1) * TILE
    assert step(w, [ai], 90, until=lambda: plant.id in ai.known_buildings)


def test_last_seen_enemy_units_are_hunted():
    w = arena(fog=True)
    ai = AIController(w, 1, "normal")
    ai.enemy_guess = (T(60), T(60))
    ai.seen_units = {500: ["bulldozer", 10.0, T(20), T(8)],
                     501: ["light_heli", 12.0, T(8), T(50)],      # aircraft: ignored
                     502: ["soldier", 5.0, T(40), T(8)],          # older sighting
                     503: ["soldier", 11.0, None, None]}          # position unknown
    assert ai._search_target(T(30), T(30)) == (T(20), T(8))
    ai.seen_units = {}
    assert ai._search_target(T(30), T(30)) == (T(60), T(60))
    # old (two-field) sightings still work for the unit mix
    ai.seen_units = {7: ["light_heli", 0.0]}
    assert ai._enemy_mix()["air"] > 0
    assert ai._search_target(T(30), T(30)) == (T(60), T(60))


def test_side_without_buildings_or_armed_units_is_defeated():
    w = arena()
    w.spawn_building(1, "main_building", 50, 50)
    w.spawn_unit(0, "bulldozer", T(8), T(8))
    w.spawn_unit(0, "harvester", T(9), T(8))
    medic = w.spawn_unit(0, "medic", T(10), T(8))
    soldier = w.spawn_unit(0, "soldier", T(11), T(8))
    w.update(SIM_DT)
    assert not w.players[0].defeated and w.winner is None      # a soldier still fights
    w.kill(soldier)
    w.update(SIM_DT)
    # feature update 3: the medic carries a sidearm and still counts as armed
    assert not w.players[0].defeated and medic.armed
    w.kill(medic)
    w.update(SIM_DT)
    assert w.players[0].defeated and w.winner == 1 and w.game_over


# ---------------------------------------------------------------------------
# PLAY-5: the economy goes on once the home fields run dry
# ---------------------------------------------------------------------------

def _own_field_rig(w, ai, pid=1):
    """Top-left of a free rig spot on the field nearest to ``pid``'s HQ."""
    hq = next(b for b in w.buildings_of(pid) if b.role == "main_building")
    fields = sorted(w.map.oil_fields, key=lambda f: math.hypot(f.cx - hq.tx, f.cy - hq.ty))
    for f in fields:
        spots = ai._rig_spots(f, hq.x, hq.y)
        if spots:
            return f, spots[0]
    raise AssertionError("no free field")


def test_spent_rigs_do_not_count_and_contested_fields_are_claimed():
    # generator 2: the contested field of this map is its centre field, which
    # generator 4 gives to the nuclear plant
    w = World(2, "medium", generator=2)
    ai = AIController(w, 1, "normal")
    bx, by = ai._base_centre()
    ex, ey = ai._enemy_base()

    def ratio(f):
        fx, fy = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
        return math.hypot(fx - bx, fy - by) / math.hypot(fx - ex, fy - ey)

    contested = [f for f in w.map.oil_fields
                 if ai_mod.EXPANSION_RATIO < ratio(f) <= ai_mod.EXPANSION_RATIO_LOW_OIL]
    assert contested, [round(ratio(f), 2) for f in w.map.oil_fields]
    # a rig on a dry field (storage empty) is spent and not counted
    f, (tx, ty) = _own_field_rig(w, ai)
    rig = w.spawn_building(1, "oil_rig", tx, ty)
    assert ai._role_counts(w.buildings_of(1))["oil_rig"] == 1
    f.reserve = 0.0
    rig.stored_oil = 0.0
    assert ai._rig_spent(rig)
    assert ai._role_counts(w.buildings_of(1))["oil_rig"] == 0
    # all safe fields are gone: early on nothing is claimed ...
    for g in w.map.oil_fields:
        if ratio(g) <= ai_mod.EXPANSION_RATIO:
            g.reserve = 0.0
    w.time = 300.0
    ai._rig_cache.clear()
    assert ai._rig_candidate(w.buildings_of(1), expansion=True) is None
    # ... but once the own oil runs low (or late in the game) contested fields are
    w.time = 500.0
    ai._rig_cache.clear()
    assert ai._oil_running_low()
    spot = ai._rig_candidate(w.buildings_of(1), expansion=True)
    assert spot is not None and w.map.field_at(*spot) in contested


def test_contested_rig_gets_an_escort():
    w = World(2, "medium")
    ai = AIController(w, 1, "normal")
    bx, by = ai._base_centre()
    ex, ey = ai._enemy_base()
    f = max(w.map.oil_fields, key=lambda f: math.hypot(f.cx * TILE - bx, f.cy * TILE - by)
            / math.hypot(f.cx * TILE - ex, f.cy * TILE - ey))
    spot = ai._rig_spots(f, bx, by)[0]
    rig = w.spawn_building(1, "oil_rig", *spot)
    assert ai._contested(rig.x, rig.y) and ai._contested_rig() is rig
    hq = next(b for b in w.buildings_of(1) if b.role == "main_building")
    army = [w.spawn_unit(1, "buggy", *ai._snap(hq.x + 4 * TILE + 16 * k, hq.y + 5 * TILE))
            for k in range(9)]
    ai._think_military()
    assert len(ai.escort) == 3
    for uid in ai.escort:
        u = w.get(uid)
        assert u.order == "move" and u.goal is not None
        assert math.hypot(u.goal[0] - rig.x, u.goal[1] - rig.y) < 6 * TILE
    # escorts are not used for attack waves
    ai.next_attack_t = 0.0
    ai._think_military()
    assert not set(ai.escort) & set(ai.wave)
    # rig lost: the escort comes home
    w.kill(rig)
    ai._think_military()
    assert ai.escort == []
    assert len(army) == 9


def test_new_ai_state_survives_save_load():
    w = pocket_arena()
    target = w.spawn_building(0, "power_plant", 54, 30)
    ai = AIController(w, 1, "normal")
    units = [w.spawn_unit(1, "soldier", T(34), T(28 + 2 * k)) for k in range(4)]
    launch(ai, units, target)
    ai.staging = (T(5), T(5))
    step(w, [ai], 20)
    ai._forget_building(target.id)
    ai.seen_units[999] = ["soldier", w.time, T(3), T(3)]
    ai.escort = [units[0].id]
    d = json.loads(json.dumps(ai.to_dict()))
    assert d["wave_route"] and d["search_spots"]
    ai2 = AIController.from_dict(w, d)
    assert ai2.to_dict() == d
    assert ai2._route_rem == ai._route_rem
