"""World queries, commands and movement."""
import math
import time

import pygame
import pytest

from wasteland import data
from wasteland.mapgen import DIRT, MOUNTAIN, OIL, WATER
from wasteland.settings import HEIGHT_SCALE, SIM_DT, TILE
from wasteland.world import World


def arena(fog=False, size="small", seed=11):
    # (generator 7: the scenery of a generator 8 map would stay below the paint, and the
    # arena's oil fields lie where these tests expect them)
    w = World(seed, size, fog_of_war=fog, _empty=True, generator=7)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def set_tiles(w, tiles, tt):
    for (x, y) in tiles:
        w.map.tiles[y * w.map.width + x] = tt
    w.refresh_terrain()


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond():
            return True
    return False


def T(t):
    return t * TILE + TILE / 2


def on_passable(w, u):
    return w.ground_passable(int(u.x // TILE), int(u.y // TILE))


def test_world_creation_all_sizes_and_factions():
    for size in ("small", "medium"):
        w = World(7, size, human_faction="raiders")
        assert w.map.width == {"small": 64, "medium": 96}[size]
        assert w.players[0].faction == "raiders" and w.players[1].faction == "coalition"
        # main building + bulldozer + buggy (Coalition: Patrol Jeep) each
        assert len(w.entities) == sum(1 + len(data.start_units(p.faction))
                                      for p in w.players)
        for u in w.units_of(0) + w.units_of(1):
            assert on_passable(w, u)
        # revealed around the start
        hq = next(b for b in w.buildings_of(0))
        assert w.players[0].explored[(hq.ty + 1) * w.map.width + hq.tx + 1] == 1


def test_single_unit_moves_to_target_around_obstacle():
    w = arena()
    set_tiles(w, [(20, y) for y in range(5, 30)], MOUNTAIN)
    u = w.spawn_unit(0, "buggy", T(12), T(24))     # off the arena's oil fields (they are not driven on)
    w.cmd_move([u.id], T(25), T(24))
    seen_blocked = False
    for _ in range(int(20 / SIM_DT)):
        w.update(SIM_DT)
        seen_blocked |= not on_passable(w, u)
        if u.order == "idle":
            break
    assert u.order == "idle" and not u.moving
    assert math.hypot(u.x - T(25), u.y - T(24)) < 4
    assert not seen_blocked


def test_terrain_speed_multiplier():
    w = arena()
    from wasteland.mapgen import ROAD, RUBBLE
    set_tiles(w, [(x, 10) for x in range(0, 60)], ROAD)
    set_tiles(w, [(x, 20) for x in range(0, 60)], RUBBLE)
    a = w.spawn_unit(0, "soldier", T(2), T(10))
    b = w.spawn_unit(0, "soldier", T(2), T(20))
    w.cmd_move([a.id], T(50), T(10))
    w.cmd_move([b.id], T(50), T(20))
    run(w, 5.0)
    da, db = a.x - T(2), b.x - T(2)
    assert da / db == pytest.approx(1.15 / 0.75, rel=0.05)


def test_group_move_spreads_into_formation():
    w = arena()
    units = [w.spawn_unit(0, "soldier", T(10) + (i % 4) * 12, T(10) + (i // 4) * 12)
             for i in range(12)]
    w.cmd_move([u.id for u in units], T(30), T(30))
    goals = {u.goal for u in units}
    assert len(goals) == len(units)              # unique formation slots
    assert run_until(w, lambda: all(u.order == "idle" for u in units), 30)
    for u in units:
        assert math.hypot(u.x - T(30), u.y - T(30)) < 4 * TILE
        assert on_passable(w, u)
    # nobody stands on top of another unit
    for i, a in enumerate(units):
        for b in units[i + 1:]:
            assert math.hypot(a.x - b.x, a.y - b.y) > 4


def test_formation_avoids_water():
    w = arena()
    lake = [(x, y) for x in range(28, 34) for y in range(28, 34)]
    set_tiles(w, lake, WATER)
    units = [w.spawn_unit(0, "buggy", T(10) + i * 20, T(10)) for i in range(6)]
    w.cmd_move([u.id for u in units], T(31), T(31))      # centre of the lake
    for u in units:
        assert w.ground_passable(int(u.goal[0] // TILE), int(u.goal[1] // TILE))
    assert run_until(w, lambda: all(not u.moving and not u.path_pending for u in units), 40)
    for u in units:
        assert on_passable(w, u)


def test_helicopter_flies_straight_over_anything():
    w = arena()
    set_tiles(w, [(x, y) for x in range(15, 25) for y in range(0, 64)], MOUNTAIN)
    h = w.spawn_unit(0, "light_heli", T(10), T(20))
    w.cmd_move([h.id], T(30), T(20))
    assert h.path == [(T(30), T(20))] and not h.path_pending
    t = data.unit_def("coalition", "light_heli")
    assert run_until(w, lambda: h.order == "idle", 20 * TILE / t.speed + 2.0)
    assert h.x == pytest.approx(T(30)) and h.z == data.HELI_ALTITUDE
    # several helicopters keep apart
    hs = [w.spawn_unit(0, "light_heli", T(5), T(5)) for _ in range(4)]
    run(w, 3.0)
    for i, a in enumerate(hs):
        for b in hs[i + 1:]:
            assert math.hypot(a.x - b.x, a.y - b.y) > 10


def test_units_never_stay_inside_new_building():
    w = arena()
    w.spawn_building(0, "main_building", 3, 3)
    dz = w.spawn_unit(0, "bulldozer", T(5), T(10))
    sols = [w.spawn_unit(0, "soldier", T(20) + i * 6, T(20)) for i in range(4)]
    w.players[0].oil = 5000
    assert w.cmd_build(dz.id, "barracks", 20, 20)        # right on top of the soldiers
    run(w, 4.0)
    for u in sols:
        assert on_passable(w, u)


def test_queue_move_waypoints():
    w = arena()
    u = w.spawn_unit(0, "buggy", T(5), T(5))
    w.cmd_move([u.id], T(10), T(5))
    w.cmd_move([u.id], T(10), T(10), queue=True)
    assert u.move_queue == [(T(10), T(10))]
    assert run_until(w, lambda: u.order == "idle", 20)
    assert math.hypot(u.x - T(10), u.y - T(10)) < 4


def test_stop_command():
    w = arena()
    u = w.spawn_unit(0, "buggy", T(5), T(5))
    w.cmd_move([u.id], T(40), T(5))
    run(w, 1.0)
    w.cmd_stop([u.id])
    x = u.x
    run(w, 1.0)
    assert u.order == "idle" and abs(u.x - x) < 2


def test_entity_at_and_units_in_rect():
    w = arena()
    b = w.spawn_building(1, "barracks", 10, 10)
    u = w.spawn_unit(0, "soldier", T(30), T(30))
    h = w.spawn_unit(0, "light_heli", T(40), T(40))
    w.update(SIM_DT)
    assert w.entity_at(T(10), T(11)) is b
    assert w.entity_at(u.x + 2, u.y) is u
    assert w.entity_at(h.x, h.y - h.z * HEIGHT_SCALE) is h      # drawn position
    assert w.entity_at(T(50), T(50)) is None
    assert w.entity_at(T(10), T(11), pid_filter=0) is None
    got = w.units_in_rect(pygame.Rect(T(29), T(29), 2 * TILE, 2 * TILE), 0)
    assert got == [u]
    assert w.units_in_rect((T(31), T(31), -3 * TILE, -3 * TILE), 0) == [u]
    assert w.units_in_rect(pygame.Rect(T(29), T(29), 2 * TILE, 2 * TILE), 1) == []
    near = w.entities_in_radius(T(30), T(30), 40)
    assert u in near and b not in near
    assert b in w.entities_in_radius(T(9), T(10), 20)


def test_blocked_unit_repaths_when_wall_appears():
    w = arena()
    u = w.spawn_unit(0, "soldier", T(5), T(20))
    w.cmd_move([u.id], T(40), T(20))
    run(w, 0.5)
    # a wall with a gap appears after the path was planned
    set_tiles(w, [(15, y) for y in range(0, 64) if y != 40], MOUNTAIN)
    assert run_until(w, lambda: u.order == "idle", 80)
    assert math.hypot(u.x - T(40), u.y - T(20)) < 2 * TILE


def test_rally_point_and_set_rally_ignores_non_producers():
    w = arena()
    bar = w.spawn_building(0, "barracks", 10, 10)
    pp = w.spawn_building(0, "power_plant", 20, 10)
    w.cmd_set_rally(bar.id, 500, 600)
    w.cmd_set_rally(pp.id, 500, 600)
    assert bar.rally == (500.0, 600.0) and pp.rally is None


def test_performance_300_entities():
    w = World(5, "medium", fog_of_war=True)
    roles = ["soldier", "rocket_soldier", "medic", "buggy", "cannon_truck", "aa_jeep",
             "heavy", "light_heli", "harvester", "bulldozer"]
    rng = w.rng
    for pid in (0, 1):
        sx, sy = w.map.start_positions[pid]
        n = 0
        while n < 140:
            x = (sx + rng.randint(-10, 10)) * TILE + 16
            y = (sy + rng.randint(-10, 10)) * TILE + 16
            if not w.passable_px(x, y):
                continue
            w.spawn_unit(pid, roles[n % len(roles)], x, y)
            n += 1
        for i in range(8):
            role = ("power_plant", "barracks")[i % 2]
            for r in range(3, 14):
                done = False
                for dx in range(-r, r + 1):
                    if w.can_place(pid, role, sx + dx, sy + r):
                        w.spawn_building(pid, role, sx + dx, sy + r)
                        done = True
                        break
                if done:
                    break
    assert len(w.entities) >= 290
    mid = w.map.width * TILE / 2
    for pid in (0, 1):
        ids = [u.id for u in w.units_of(pid) if u.role not in ("harvester", "bulldozer")]
        w.cmd_move(ids, mid + (pid - 0.5) * 160, mid)
    times = []
    for _ in range(30 * 20):
        t = time.perf_counter()
        w.update(SIM_DT)
        times.append(time.perf_counter() - t)
    avg = sum(times) / len(times)
    print(f"\navg update {avg * 1000:.2f} ms, max {max(times) * 1000:.1f} ms, "
          f"entities {len(w.entities)}")
    assert avg < 0.012
