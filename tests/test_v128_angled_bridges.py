"""Section 128: bridges at an angle on maps made by hand."""
import json
import math

import pytest

from wasteland import custommap as cm, data, mapgen
from wasteland.mapgen import BRIDGE, WATER, Bridge, slant_tiles
from wasteland.world import World

TILE = data.TILE
DT = 1 / 30


def source(vertical=False):
    """A river, 5 tiles wide, between two starts."""
    s = cm.MapSource(64, seed=3)
    s.starts = [(30, 6), (30, 54)]
    if vertical:
        s.starts = [(6, 30), (54, 30)]
    for k in range(64):
        for j in range(30, 35):
            s.ground[(k * 64 + j) if vertical else (j * 64 + k)] = WATER
    s.tidy()
    return s


def world(high=True, p=(25, 25), q=(39, 39)):
    s = source()
    b = s.drag_bridge(p, q, 2, high)
    s.bridges.append(b)
    s.tidy()
    assert s.bridges == [b] and b[4] > 1
    m = s.build()
    who = [{"faction": f, "is_ai": False} for f in ("coalition", "raiders")]
    return s, World(1, m.width, _map=m, players=who, fog_of_war=False)


def run(w, secs, until=lambda: False):
    for _ in range(int(secs / DT)):
        w.update(DT)
        if until():
            return True
    return until()


@pytest.mark.parametrize("vertical", (False, True))
def test_every_direction_makes_a_bridge_units_can_cross(vertical):
    s = source(vertical)
    made = 0
    for deg in range(0, 360, 7):
        r = math.radians(deg)
        p = (round(32 - 9 * math.cos(r)), round(32 - 9 * math.sin(r)))
        q = (round(32 + 9 * math.cos(r)), round(32 + 9 * math.sin(r)))
        b = s.drag_bridge(p, q, 2, True, 20)
        if b is None:                       # (along the river)
            assert abs(math.cos(r) if vertical else math.sin(r)) < 0.4
            continue
        made += 1
        t = cm.MapSource(64)
        t.set_state(s.state())
        t.bridges.append(b)
        t.tidy()
        assert t.bridges == [b]
        m = t.build()
        bd = m.bridges[0]
        assert (b[4] > 1) == bool(bd.line)
        if bd.line:                         # (45 degrees, its ends along the shore)
            (ax, ay), (bx, by) = bd.line
            assert abs(bx - ax) == abs(by - ay) and bd.angle in (45.0, -45.0)
            assert bd.skew == ((1, 1) if (bd.angle > 0) == vertical else (-1, -1))
            want = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) % 180
            off = abs(bd.angle % 180 - want)
            assert min(off, 180 - off) < 25 and bd.width == 2
        # both banks are one land, tile by tile side by side
        lands = cm.land_areas(m)
        a, c = [(x + 1) + (y + 1) * 64 for x, y in s.starts]
        assert lands[a] and lands[a] == lands[c]
        assert cm.MapSource.from_map(m).bridges == t.bridges
    assert made >= 30


def test_file_and_digest():
    s = source()
    before = s.to_dict()
    assert before["format"] == 1            # (maps without one stay readable for older versions)
    s.bridges.append(s.drag_bridge((25, 25), (39, 39), 2, False))
    d = s.to_dict()
    assert d["format"] == 3 and cm.MapSource.from_dict(d).bridges == s.bridges
    d["bridges"][0][4] = 4
    with pytest.raises(cm.MapError):
        cm.MapSource.from_dict(d)
    bd = s.build().bridges[0]
    e = Bridge.from_dict(bd.to_dict())
    assert (e.line, e.tiles, e.span, e.slant, e.high) == (bd.line, bd.tiles, bd.span, bd.slant, bd.high)
    # moved to another map size it keeps its shape, without water it goes
    old = s.bridges[0]
    s.resize(96)
    assert s.bridges[0][2:] == old[2:] and s.bridges[0][0] == old[0] + 16
    for x, y, _end in slant_tiles(*cm.slant_ends(s.bridges[0])):
        s.ground[y * 96 + x] = cm.SAND
    s.tidy()
    assert not s.bridges


def test_the_longest_bridge_is_a_setting():
    s = cm.MapSource(96, seed=3)
    for x in range(96):
        for y in range(30, 55):
            s.ground[y * 96 + x] = WATER
    assert not s.find_bridge(40, 40) and not s.find_bridge(40, 40, 2, True, 24)
    b = s.find_bridge(40, 40, 2, True, 25)
    assert cm.bridge_length(b) == 25 and b[4] == 0
    c = s.drag_bridge((50, 28), (78, 56), 2, True, cm.BRIDGE_LONGEST)
    assert 26 <= cm.bridge_length(c) <= cm.BRIDGE_LONGEST and not s.drag_bridge((50, 28), (78, 56), 2, True, 25)
    s.bridges = [b, c]
    s.tidy()
    assert s.bridges == [b, c]
    s.bridges = [b]
    assert s.to_dict()["format"] == 3       # (older versions know 24 tiles at most)


def test_drive_across_blow_up_and_rebuild():
    s, w = world()
    bd = w.map.bridges[0]
    (ax, ay), (bx, by) = bd.line
    tank = w.spawn_unit(0, "heavy", (ax - 2) * TILE, (ay - 3) * TILE)
    goal = ((bx + 3) * TILE, (by + 4) * TILE)
    w.cmd_move([tank.id], *goal)
    seen = set()

    def there():
        seen.add((int(tank.x // TILE), int(tank.y // TILE)))
        return math.hypot(tank.x - goal[0], tank.y - goal[1]) < 1.5 * TILE
    assert run(w, 40, there)
    assert seen & set(bd.tiles)
    cx, cy = w.bridge_centre(0)
    assert w._bridge_dist(0, cx, cy) == 0.0
    # a corner of its box is open water: a blast there does nothing
    tx, ty, bw, bh = bd.rect_tiles()
    corner = ((tx + bw - 0.5) * TILE, (ty + 0.5) * TILE)
    assert w._bridge_dist(0, *corner) > TILE
    hp = w.bridge(0)["hp"]
    w.damage_bridges(*corner, 10.0, 500.0, "explosive", 1, direct=True)
    assert w.bridge(0)["hp"] == hp
    w.damage_bridges(cx, cy, 10.0, 1e6, "explosive", 1, direct=True)
    assert run(w, 10, lambda: w.bridge(0)["state"] == "destroyed")
    assert all(w.map.tile(x, y) == WATER for x, y in bd.tiles)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.map.bridges[0].line == bd.line and w2.bridge(0)["state"] == "destroyed"
    w = w2
    w.players[0].oil = 9000
    dozer = w.spawn_unit(0, "bulldozer", (ax - 3) * TILE, (ay - 4) * TILE)
    assert w.cmd_rebuild_bridge([dozer.id], 0) == 1
    assert run(w, 120, lambda: w.bridge(0)["state"] == "intact")
    assert all(w.map.tile(x, y) == BRIDGE for x, y in bd.tiles)


@pytest.mark.parametrize("high", (True, False))
def test_ships_pass_only_under_a_high_one(high):
    _s, w = world(high)
    ship = w.spawn_unit(0, "corvette", 12 * TILE, 32.5 * TILE)
    w.cmd_move([ship.id], 54 * TILE, 32.5 * TILE)
    assert run(w, 60, lambda: ship.x > 50 * TILE) == high


def test_lines_go_in_steps_of_45_degrees():
    a = (30, 30)
    for deg in range(0, 360, 5):
        r = math.radians(deg)
        b = mapgen.snap45(a, (round(30 + 20 * math.cos(r)), round(30 + 20 * math.sin(r))))
        dx, dy = b[0] - 30, b[1] - 30
        assert not dx or not dy or abs(dx) == abs(dy)
        assert abs(math.hypot(dx, dy) - 20) < 3
        off = (math.degrees(math.atan2(dy, dx)) - deg) % 360
        assert min(off, 360 - off) < 25
    assert mapgen.snap45((5, 5), (0, 1), 64) == (0, 0) and mapgen.snap45((5, 2), (0, -4), 64) == (3, 0)
    s = source()
    s.streets = [(5, 5, 9, 9, 1), (5, 5, 9, 8, 1)]
    s.tidy()
    assert s.streets == [(5, 5, 9, 9, 1)]


def test_a_road_goes_on_to_the_bridge_and_ends_in_the_sand():
    s = source()
    s.bridges = [s.drag_bridge((25, 25), (39, 39), 2, True), s.find_bridge(50, 32, 2, True)]
    m = s.build()
    lines, joined = mapgen.street_lines(m)
    assert len(lines) == 2 and not joined           # (short roads of the angled one)
    assert all(fade1 and not fade0 for *_xy, fade0, fade1, _on in lines)
    x, y = s.bridges[1][:2]
    s.streets = [(20, 20, 28, 28, 2), (x, 10, x, y - 2, 2)]
    m = s.build()
    lines, joined = mapgen.street_lines(m)
    assert joined == {(0, 0), (1, 0)}
    # the 2-lane road lies on the same two rows of tiles as the 2-lane bridge
    assert lines[1][0] == x + 1.0 == m.bridges[1].axis()[0][0]
    assert {t[0] for t in mapgen.street_tiles(s.streets[1])} == {x, x + 1}
    for i in (0, 1):                                # it fades only where it begins
        assert lines[i][5:7] == (True, False)
    from wasteland.sprites import bridge_approach_decals
    assert bridge_approach_decals(m, m.bridges[0]) == [] and len(bridge_approach_decals(m, m.bridges[1])) == 1


def test_streets_are_road_over_the_old_ground():
    s = source()
    s.streets = [(5, 20, 50, 20, 2), (8, 40, 26, 58, 1), (40, 24, 56, 40, 3)]
    s.ground[21 * 64 + 10] = cm.DIRT
    d = s.to_dict()
    assert d["format"] == 3 and cm.MapSource.from_dict(d).streets == s.streets
    m = s.build()
    for st in s.streets:
        tiles = mapgen.street_tiles(st)
        assert (st[0], st[1]) in tiles and (st[2], st[3]) in tiles
        for x, y in tiles:
            assert m.tile(x, y) == (WATER if 30 <= y < 35 else mapgen.ROAD)
    assert set(m.street_under.values()) <= {cm.SAND, cm.DIRT}
    back = cm.MapSource.from_map(m)
    assert back.streets == s.streets and back.ground == s.ground
    for bad in ([1, 2, 3, 4], [1, 2, 3, 64, 1], [1, 2, 3, 4, 99]):
        d["streets"] = [bad]
        with pytest.raises(cm.MapError):
            cm.MapSource.from_dict(d)


@pytest.mark.parametrize("to", ((40, 12), (30, 38), (11, 31), (3, 25)))
def test_a_track_from_tile_to_tile_is_drawn_straight(to):
    from wasteland.terrain import TerrainRenderer
    a = (8, 9)
    pts, _box = TerrainRenderer._rail_line(mapgen.tile_line(a, to))
    dx, dy = to[0] - a[0], to[1] - a[1]
    for x, y in pts:
        off = abs((x / TILE - 8.5) * dy - (y / TILE - 9.5) * dx) / math.hypot(dx, dy)
        assert off < 0.01


def test_long_curved_tracks_are_ready_at_once():
    import time
    from wasteland.terrain import TerrainRenderer
    run = []
    for a, b in zip(range(0, 150, 5), range(5, 155, 5)):
        run += mapgen.tile_line((a, a * a // 160), (b, b * b // 160))[:-1]
    t = time.perf_counter()
    TerrainRenderer._rail_line(run)
    assert len(run) > 250 and time.perf_counter() - t < 1.0
