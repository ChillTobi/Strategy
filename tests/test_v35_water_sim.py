"""Water layouts, Lakes and Islands: the simulation side (ARCHITECTURE.md section 47).

The arenas are generator 1 maps painted by hand (flat DIRT plus water), so
they do not depend on the generated Lakes / Islands layouts:

* ``island_arena``: a water band ``width`` tiles wide over the whole map
  height, left land and right land never joined (an Islands map).
* ``bridge_arena``: a 6 tile river with one bridge (as tests/test_v30_bridges.py).
* ``ocean_arena``: a large map with a 70 tile ocean, for goals far beyond
  the 64 tile ring search of ``PathFinder.nearest_passable``.
"""
import json

import pytest

from wasteland import data
from wasteland.entities import NO_LAND_ROUTE_REASON
from wasteland.mapgen import BRIDGE, DIRT, OIL, WATER, Bridge, GameMap
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

BAND = 22                # first water column of the island arena


def T(n):
    return (n + 0.5) * TILE


def flatten(m):
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL


def paint_band(m, x0, x1, water="islands"):
    """Water over columns x0..x1-1 (whole height); oil fields there go."""
    W = m.width
    flatten(m)
    for y in range(m.height):
        for x in range(x0, x1):
            m.tiles[y * W + x] = WATER
    m.oil_fields = [f for f in m.oil_fields if all(not (x0 <= x < x1) for x, _ in f.tiles)]
    m.bridges = []
    m.index_bridges()
    m.water = water
    return m


def finish(w):
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    return w


def island_arena(width=20, fog=False, size="small", water="islands"):
    w = World(11, size, fog_of_war=fog, _empty=True, generator=1)
    paint_band(w.map, BAND, BAND + width, water)
    w.water = water
    return finish(w)


def ocean_arena():
    """Large map (128): land x < 30, ocean x 30..99, land x >= 100."""
    w = World(11, "large", _empty=True, generator=1)
    paint_band(w.map, 30, 100)
    w.water = "islands"
    return finish(w)


RIVER = range(20, 26)
ROWS = (30, 31)


def paint_bridge(m):
    W = m.width
    flatten(m)
    for y in range(m.height):
        for x in RIVER:
            m.tiles[y * W + x] = WATER
    tiles = [(x, y) for x in RIVER for y in ROWS]
    for x, y in tiles:
        m.tiles[y * W + x] = BRIDGE
    m.bridges = [Bridge(0, tiles, True, 2, ((RIVER[0] - 1, ROWS[0]), (RIVER[-1] + 1, ROWS[0])),
                        "river")]
    m.index_bridges()
    return m


def bridge_arena():
    w = World(11, "small", fog_of_war=False, _empty=True, generator=1)
    paint_bridge(w.map)
    return finish(w)


def drop_bridge(w):
    w._collapse_bridge(w.bridges[0])
    w.drain_events()


def run(w, seconds, cond=None):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond is not None and cond():
            return True
    return cond is None


def homes(w, left=(4, 40), right=(52, 10)):
    """Main buildings: player 1 on the left land, player 0 on the right."""
    w.spawn_building(1, "main_building", *left)
    w.spawn_building(0, "main_building", *right)


def no_route(evs):
    return [e for e in evs if e["type"] == "cannot_move" and e.get("reason") == NO_LAND_ROUTE_REASON]


# ---------------------------------------------------------------------------
# terrain components: version, land split, potential components
# ---------------------------------------------------------------------------
def test_tcomp_version_bumps_only_on_terrain_change():
    w = bridge_arena()
    pf = w.pf
    v = pf.tcomp_version
    pf.set_blocked(5, 5, True)
    pf.set_blocked(5, 5, False)
    assert pf.tcomp_version == v
    pf.set_terrain(5, 5, True)               # already land: nothing changes
    assert pf.tcomp_version == v
    drop_bridge(w)                           # the deck falls
    assert pf.tcomp_version > v
    v = pf.tcomp_version
    w._restore_bridge(w.bridges[0])          # and stands again
    assert pf.tcomp_version > v
    v, sv = pf.tcomp_version, pf.static_version
    w.refresh_terrain()                      # the whole terrain re-read
    assert pf.tcomp_version > v and pf.static_version > sv


def test_land_split_and_potential_components_on_islands():
    w = island_arena()
    homes(w)
    assert w.land_comp_of(0) and w.land_comp_of(1)
    assert w.land_comp_of(0) != w.land_comp_of(1)
    assert w.land_split()
    left, right = w.potential_comp_at(T(5), T(5)), w.potential_comp_at(T(50), T(5))
    assert left and right and left != right
    # mid-band: open water; next to the shore: the nearest land
    assert w.potential_comp_at(T(BAND + 10), T(5)) == 0
    assert w.potential_comp_at(T(BAND + 1), T(5)) == left
    # a defeated player no longer counts
    w.players[0].defeated = True
    assert not w.land_split()
    w.players[0].defeated = False
    assert w.land_split()


def test_a_fallen_bridge_splits_the_land_but_not_the_potential_land():
    w = bridge_arena()
    homes(w, left=(4, 28), right=(40, 28))
    assert not w.land_split()
    left, right = w.potential_comp_at(T(10), T(30)), w.potential_comp_at(T(34), T(30))
    assert left == right != 0
    drop_bridge(w)
    assert w.land_split()                    # cut apart by water...
    assert w.terrain_comp_at(T(10), T(30)) != w.terrain_comp_at(T(34), T(30))
    # ... that a rebuilt bridge joins again: not an island
    assert w.potential_comp_at(T(10), T(30)) == w.potential_comp_at(T(34), T(30)) == left
    w._restore_bridge(w.bridges[0])
    assert not w.land_split()


def test_land_comp_falls_back_to_the_start_and_a_normal_map_is_not_split():
    w = World(5, "small", fog_of_war=False, generator=1)
    assert not w.land_split()
    comps = {w.land_comp_of(p.id) for p in w.players}
    assert len(comps) == 1 and 0 not in comps
    e = island_arena()                       # no main buildings: the starts
    sx, sy = e.map.start_positions[0]
    assert e.land_comp_of(0) == e.terrain_comp_at((sx + 1.5) * TILE, (sy + 1.5) * TILE)


# ---------------------------------------------------------------------------
# path finder: unreachable-goal cache and the far-shore fallback
# ---------------------------------------------------------------------------
def test_pathfinder_unreachable_cache():
    w = ocean_arena()
    pf = w.pf
    n0 = pf.near_failures
    paths = set()
    for i in range(100):
        # 100 requests into the same 4x4 block far across the ocean
        tiles = pf.find_tiles(10, 60, 116 + i % 4, 60 + (i // 4) % 4)
        paths.add(tiles[-1])
    assert pf.near_failures - n0 <= 1
    # the unit's nearest shore, the same for every goal of the block
    assert len(paths) == 1
    (ex, ey), = paths
    assert ex == 29 and abs(ey - 61) <= 1
    # building changes relabel the components: the cache is emptied
    pf.set_blocked(3, 3, True)
    pf.find_tiles(10, 60, 116, 60)
    assert pf.near_failures - n0 == 2
    pf.set_blocked(3, 3, False)


def test_unreachable_cache_never_changes_an_answer():
    w = ocean_arena()
    fresh = ocean_arena()
    comp = w.pf.component(10, 60)
    goals = [(x, y) for x in (40, 60, 90, 93, 94, 95, 96, 97, 110, 127)
             for y in (0, 30, 61, 62, 63, 127)]
    for _ in range(2):
        for gx, gy in goals:
            got = w.pf.nearest_passable(gx, gy, comp)
            fresh.pf._near_cache.clear()
            fresh.pf._near_exact.clear()
            assert got == fresh.pf.nearest_passable(gx, gy, comp), (gx, gy)
            assert w.pf.find_tiles(10, 60, gx, gy)[-1] == fresh.pf.find_tiles(10, 60, gx, gy)[-1]


def test_a_far_click_across_the_ocean_drives_to_the_nearest_shore():
    w = ocean_arena()
    j = w.spawn_unit(0, "patrol_jeep", T(10), T(60))
    w.cmd_move([j.id], T(116), T(60))
    assert run(w, 20, lambda: not j.moving and j.goal is None and not j.path_pending
               and j.x > T(20))
    assert T(26) <= j.x <= T(30) and abs(j.y - T(61)) <= 2 * TILE


def test_a_group_ordered_to_other_land_forms_up_on_its_own_shore():
    w = island_arena()
    units = [w.spawn_unit(0, "patrol_jeep", T(6 + 2 * i), T(30)) for i in range(4)]
    slots = w._formation(units, T(50), T(30))
    comp = w.pf.component(6, 30)
    for sx, sy in slots.values():
        tx, ty = int(sx // TILE), int(sy // TILE)
        assert w.pf.component(tx, ty) == comp
        assert BAND - 6 <= tx < BAND and abs(ty - 30) <= 6
    assert len(set(slots.values())) == 4


# ---------------------------------------------------------------------------
# commands: no-land-route notice, unload reasons, transport default
# ---------------------------------------------------------------------------
def test_a_ground_move_to_other_land_gives_one_notice():
    w = island_arena()
    ids = [w.spawn_unit(0, "patrol_jeep", T(6 + 2 * i), T(30)).id for i in range(3)]
    heli = w.spawn_unit(0, "heavy_heli", T(8), T(34))
    w.cmd_move(ids + [heli.id], T(50), T(30))
    evs = no_route(w.drain_events())
    assert len(evs) == 1
    assert evs[0]["pid"] == 0 and evs[0]["ids"] == ids
    w.cmd_smart(ids, T(50), T(30))
    assert len(no_route(w.drain_events())) == 1
    # an enemy on the other island, right-clicked: one notice too
    foe = w.spawn_unit(1, "patrol_jeep", T(50), T(20))
    w.cmd_smart(ids, foe.x, foe.y)
    assert len(no_route(w.drain_events())) == 1
    # own land, open water, aircraft alone: no notice
    w.cmd_move(ids, T(10), T(10))
    w.cmd_move(ids, T(BAND + 10), T(30))
    w.cmd_move([heli.id], T(50), T(30))
    assert not no_route(w.drain_events())
    # the units still drive to the shore
    run(w, 6)
    assert all(w.get(i).x > T(12) for i in ids)


def test_no_notice_across_a_fallen_bridge():
    w = bridge_arena()
    drop_bridge(w)
    j = w.spawn_unit(0, "patrol_jeep", T(10), T(30))
    w.cmd_move([j.id], T(34), T(30))
    w.cmd_smart([j.id], T(34), T(30))
    assert not no_route(w.drain_events())


def carrier(w, x, y):
    h = w.spawn_unit(0, "heavy_heli", x, y)
    h.heli_mode = "transport"
    h.bombs = 0
    v = w.spawn_unit(0, "patrol_jeep", T(5), T(5))
    w.lift(h, v)
    return h


def test_unload_failed_says_no_land_over_open_water():
    w = island_arena()
    h = carrier(w, T(BAND + 10), T(30))
    w.cmd_unload([h.id], T(BAND + 10), T(30))
    evs = [e for e in w.drain_events() if e["type"] == "unload_failed"]
    assert len(evs) == 1 and evs[0]["reason"] == "no_land"
    assert h.carried is not None and h.order != "unload"
    # within reach of the shore it works
    w.cmd_unload([h.id], T(BAND + 3), T(30))
    assert not [e for e in w.drain_events() if e["type"] == "unload_failed"]
    assert h.order == "unload"
    assert w.unload_fail_reason(T(BAND + 10), T(30)) == "no_land"
    assert w.unload_fail_reason(T(BAND + 3), T(30)) == "no_room"


def test_unload_failed_says_no_room_on_crowded_land():
    w = island_arena()
    h = carrier(w, T(10), T(30))
    for ty in range(30 - 9, 30 + 10):
        for tx in range(10 - 9, 10 + 10):
            w.pf.set_blocked(tx, ty, True)
    w.cmd_unload([h.id], T(10), T(30))
    evs = [e for e in w.drain_events() if e["type"] == "unload_failed"]
    assert len(evs) == 1 and evs[0]["reason"] == "no_room"


@pytest.mark.parametrize("water", ["islands", "normal", "high", "lakes"])
def test_a_new_transport_helicopter_comes_out_in_transport_mode_on_islands(water):
    w = island_arena(water=water)
    w.spawn_building(0, "power_plant", 44, 2)
    hp = w.spawn_building(0, "heliport", 50, 10)
    w.players[0].oil = 5000
    assert w.cmd_train(hp.id, "heavy_heli")
    assert run(w, 40, lambda: any(u.role == "heavy_heli" for u in w.units_of(0)))
    h = next(u for u in w.units_of(0) if u.role == "heavy_heli")
    if water == "islands":
        assert h.heli_mode == "transport" and h.bombs == 0
    else:
        assert h.heli_mode == "bomber" and h.bombs == data.unit_def("coalition", "heavy_heli").bomb_load.count


def test_nearest_land_drop_never_points_at_the_sea():
    w = island_arena()
    mid = T(BAND + 10)
    assert w.nearest_land_drop(mid, T(30), 8) is None
    x, y = w.nearest_land_drop(mid, T(30), 12)
    tx, ty = int(x // TILE), int(y // TILE)
    assert w.pf.passable(tx, ty) and tx in (BAND - 1, BAND + 20) and ty == 30
    assert w.nearest_land_drop(T(5), T(5)) == (T(5), T(5))
    # buildings are no drop spots
    w.spawn_building(0, "power_plant", 4, 4)
    x, y = w.nearest_land_drop(T(5), T(5), 6)
    assert w.building_grid[int(y // TILE) * w.map.width + int(x // TILE)] == 0


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------
def test_island_state_survives_save_and_load(monkeypatch):
    w = island_arena()
    homes(w)
    h = carrier(w, T(BAND + 4), T(30))
    j = w.spawn_unit(0, "patrol_jeep", T(50), T(30))
    w.cmd_move([j.id], T(5), T(30))
    w.drain_events()
    assert w.land_split()
    d = json.loads(json.dumps(w.to_dict()))
    real = GameMap.from_dict

    def fake(md):
        return paint_band(real(md), BAND, BAND + 20)

    monkeypatch.setattr(GameMap, "from_dict", staticmethod(fake))
    w2 = World.from_dict(d)
    w2.water = "islands"
    assert json.loads(json.dumps(w2.to_dict())) == d
    assert w2.land_split()
    assert w2.potential_comp_at(T(5), T(5)) != w2.potential_comp_at(T(50), T(5))
    assert w2.get(h.id).heli_mode == "transport" and w2.get(h.id).carried is not None
    run(w, 4)
    run(w2, 4)
    assert json.loads(json.dumps(w2.to_dict())) == json.loads(json.dumps(w.to_dict()))
