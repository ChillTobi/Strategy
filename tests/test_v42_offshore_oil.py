"""Section 48: offshore oil fields (map generator 4).

"The oil fields are in the water, there is no island.  This is for naval
units later" - asked whether to keep oil fields in the water as offshore
fields, the user chose "Keep offshore fields".  An offshore field is an
``OilField`` with ``offshore = True`` whose 2x2 lies in open water (its tiles
stay WATER: impassable, never built on); land fields never end on an islet.
Naval units do not exist yet: every land system skips offshore fields.

This file holds the map part (generation, data, preview); the simulation,
AI and HUD parts live further down (see their own section headers).
"""
import functools
import math

import pytest

from wasteland import data
from wasteland.mapgen import (BRIDGE, GENERATOR_VERSION, OFFSHORE_BASIN_LAND_KEEP,
                              OFFSHORE_BASIN_R, OFFSHORE_SHORE, OIL, OIL_ISLET_AREA,
                              PASSABLE_TILES, WATER, WATER_SURFACE, GameMap, OilField,
                              mark_deep_fields)
from test_v24_mapgen import _components


@functools.lru_cache(maxsize=None)
def _gen(seed, size, np_=2, map_type="mixed", water="normal", generator=GENERATOR_VERSION,
         variant=None):
    return GameMap.generate(seed, size, np_, map_type=map_type, water=water,
                            generator=generator, variant=variant)


#: maps with offshore fields: (seed, size, players, map type, water)
OFFSHORE = [(2021, "small", 2, "mixed", "lakes"), (2063, "medium", 3, "mixed", "lakes"),
            (2085, "medium", 4, "mixed", "lakes"), (2147, "large", 5, "mixed", "lakes"),
            (2057, "medium", 2, "mountain", "islands"), (2085, "medium", 4, "mixed", "islands"),
            (4, "giant", 6, "mixed", "high")]


def _land_area(m, x0, y0):
    """Size of the 4-connected land (no water, no deck) area of (x0, y0)."""
    n = m.width
    start = y0 * n + x0
    seen = {start}
    stack = [start]
    while stack:
        i = stack.pop()
        x, y = i % n, i // n
        for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
            if ok and j not in seen and m.tiles[j] not in WATER_SURFACE:
                seen.add(j)
                stack.append(j)
    return len(seen)


# ---------------------------------------------------------------------------
# map: data
# ---------------------------------------------------------------------------

def test_oil_field_offshore_flag_and_dict():
    f = OilField(3, 10, 11, [(10, 11), (11, 11), (10, 12), (11, 12)])
    assert f.offshore is False
    d = f.to_dict()
    assert "offshore" not in d                    # a land field's dict is as before
    g = OilField.from_dict(d)
    assert not g.offshore and g.tiles == f.tiles and g.reserve == f.reserve
    o = OilField(4, 30, 31, [(30, 31), (31, 31), (30, 32), (31, 32)], reserve=1234.0,
                 offshore=True)
    o.reserve = 1000.0
    d = o.to_dict()
    assert d["offshore"] is True
    p = OilField.from_dict(d)
    assert p.offshore and p.reserve == 1000.0 and p.capacity == 1234.0 and p.rig_spots
    assert "offshore" in repr(p)


@pytest.mark.parametrize("case", OFFSHORE)
def test_offshore_fields_lie_in_open_water(case):
    m = _gen(*case)
    n, r = m.width, OFFSHORE_SHORE
    offs = [f for f in m.oil_fields if f.offshore]
    assert offs, case
    assert [f.id for f in m.oil_fields] == list(range(len(m.oil_fields)))
    for f in offs:
        assert len(f.tiles) == 4 and f.rig_spots == [min(f.tiles)]
        fx, fy = min(f.tiles)
        # water on all sides: the 2x2 and OFFSHORE_SHORE tiles round it
        for y in range(fy - r, fy + 2 + r):
            for x in range(fx - r, fx + 2 + r):
                assert 0 < x < n - 1 and 0 < y < n - 1
                assert m.tiles[y * n + x] == WATER, (f, x, y)
        for x, y in f.tiles:
            assert not m.ground_passable(x, y) and not m.buildable(x, y)
            assert m.offshore_at(x, y) is f and m.field_at(x, y) is None
        assert not f.deep
        assert f.reserve == f.capacity == data.OIL_FIELD_RESERVE * data.OFFSHORE_RESERVE_MULT
    assert m.offshore_at(-1, 0) is None and m.offshore_at(0, n) is None
    assert m.land_fields() == [f for f in m.oil_fields if not f.offshore]
    # never on a bridge line: no deck or abutment near
    for b in m.bridges:
        for f in offs:
            fx, fy = min(f.tiles)
            assert all(max(abs(x - fx - 0.5), abs(y - fy - 0.5)) > r for x, y in b.tiles), b


@pytest.mark.parametrize("case", OFFSHORE[:6])
def test_offshore_fields_come_in_symmetric_groups(case):
    m = _gen(*case)
    n, np_ = m.width, m.num_players
    k = 4 if np_ == 4 else (2 if np_ in (1, 2) else np_)
    offs = [f for f in m.oil_fields if f.offshore]
    assert len(offs) % k == 0
    c = n / 2.0
    for g in range(0, len(offs), k):
        grp = offs[g:g + k]
        radii = [math.hypot(min(f.tiles)[0] + 1 - c, min(f.tiles)[1] + 1 - c) for f in grp]
        assert max(radii) - min(radii) <= 1.5, radii
        if k in (2, 4):                         # exact turns of the 2x2
            x0, y0 = min(grp[0].tiles)
            if k == 2:
                assert min(grp[1].tiles) == (n - 2 - x0, n - 2 - y0)
            else:
                assert min(grp[1].tiles) == (n - 2 - y0, x0)


def test_offshore_fields_stay_off_starts_and_land_fields():
    for case in OFFSHORE + HIGH_BASINS[:3]:
        m = _gen(*case[:5], variant=0 if len(case) > 5 else None)
        offs = [f for f in m.oil_fields if f.offshore]
        for f in offs:
            for g in m.oil_fields:
                if g is not f:
                    # (a field in a dug basin, high water: its 8x8 of open
                    # water keeps the land fields off its shore)
                    keep = (OFFSHORE_BASIN_LAND_KEEP if m.water == "high" and not g.offshore
                            else 10.0)
                    assert math.hypot(f.cx - g.cx, f.cy - g.cy) >= keep - 0.5, (f, g)


#: high-water maps of every layout and of crowded and roomy sizes: (seed,
#: size, players, map type, water, layout).  The seed picks the layout; the
#: other candidate maps of generator 8 (section 102) have seeds of their own,
#: so these are the maps of variant 0
HIGH_BASINS = [(1, "medium", 2, "mixed", "high", "radial"),
               (2, "medium", 2, "mixed", "high", "bands"),
               (5, "medium", 2, "mixed", "high", "ring"),
               (6, "medium", 4, "mixed", "high", "lake"),
               (1, "large", 3, "mixed", "high", "ring"),
               (7, "large", 5, "mixed", "high", "ring"),
               (1, "small", 2, "mixed", "high", "radial"),
               (5, "small", 2, "mixed", "high", "ring"),
               (3, "medium", 4, "mixed", "high", "bands")]


@pytest.mark.parametrize("case", HIGH_BASINS)
def test_high_water_maps_get_offshore_fields_by_design(case):
    """Review finding: on High water offshore fields only came where they
    happened to fit (rivers are 3-3.8 tiles wide, too narrow for the 8x8 of
    open water), so ring / radial / bands maps had none.  Generator 4 now
    digs an open basin on every river course (the same profile point of
    every copy) and places a group of offshore fields there first."""
    from test_v35_water_layouts_map import _check_high
    m = _gen(*case[:5], variant=0)
    assert m.water_layout == case[5]
    _check_offshore_by_design(m, case)
    # the map is still a fair, joined high-water map (bridges, starts, homes)
    _check_high(m)
    # ... and so is the candidate the fairness check keeps, whatever its layout
    best = _gen(*case[:5])
    _check_offshore_by_design(best, case)
    _check_high(best)


def _check_offshore_by_design(m, case):
    n, r, np_ = m.width, OFFSHORE_SHORE, m.num_players
    k = 4 if np_ == 4 else (2 if np_ in (1, 2) else np_)
    offs = [f for f in m.oil_fields if f.offshore]
    assert offs and len(offs) % k == 0, (case, len(offs))
    decks = {t for b in m.bridges for t in b.tiles}
    for f in offs:
        fx, fy = min(f.tiles)
        for y in range(fy - r, fy + 2 + r):
            for x in range(fx - r, fx + 2 + r):
                assert m.tiles[y * n + x] == WATER and (x, y) not in decks, (f, x, y)


def test_offshore_basins_are_generator_4_high_water_only():
    """No basin (nor any other change) for the released generators or for
    other water levels: generators 2 and 3 stay byte-identical."""
    from wasteland.mapgen import _Generator
    import random
    for gen in (2, 3):
        m = GameMap.generate(5, "medium", 2, water="high", generator=gen)
        assert m.water_layout == "ring" and not any(f.offshore for f in m.oil_fields)
    g = _Generator(GameMap(64, 64, 0), random.Random(0), 2, water="high", generator=3)
    assert g._basin_core is None
    assert OFFSHORE_BASIN_R >= OFFSHORE_SHORE + 2   # (holds the 8x8 round a tile corner)


def test_home_fields_and_deep_marks_ignore_offshore_fields():
    for case in OFFSHORE[:4]:
        m = _gen(*case)
        np_ = m.num_players
        assert all(not f.offshore for f in m.oil_fields[:2 * np_])
        before = [f.deep for f in m.oil_fields]
        mark_deep_fields(m)
        assert [f.deep for f in m.oil_fields] == before
        assert not any(f.deep for f in m.oil_fields if f.offshore)


def test_barrels_never_on_offshore_fields():
    for case in OFFSHORE:
        m = _gen(*case)
        tiles = {t for f in m.oil_fields if f.offshore for t in f.tiles}
        assert not any((x, y) in tiles for x, y, _o in m.barrels)


def test_older_generators_and_normal_water_have_no_offshore_fields():
    for gen in (2, 3):
        for water in ("normal", "high"):
            m = GameMap.generate(4, "large", 4, water=water, generator=gen)
            assert not any(f.offshore for f in m.oil_fields)
            assert all(m.tiles[y * m.width + x] == OIL for f in m.oil_fields for x, y in f.tiles)
    assert not any(f.offshore for f in _gen(7, "huge", 6).oil_fields)


def test_offshore_fields_survive_the_map_dict():
    m = _gen(2063, "medium", 3, "mixed", "lakes")
    off = [f for f in m.oil_fields if f.offshore]
    off[0].reserve = 77.0
    try:
        r = GameMap.from_dict(m.to_dict())
    finally:
        off[0].reserve = off[0].capacity
    assert [(f.id, f.tiles, f.offshore) for f in r.oil_fields] == \
        [(f.id, f.tiles, f.offshore) for f in m.oil_fields]
    assert r.oil_fields[off[0].id].reserve == 77.0
    assert r.offshore_at(*off[0].tiles[0]) is r.oil_fields[off[0].id]


# ---------------------------------------------------------------------------
# map: no land field on an islet
# ---------------------------------------------------------------------------

def test_the_reported_islet_field_is_gone():
    """GameMap.generate(7, "huge", 6, water="normal", generator=4) had field
    17 on a 2x2 poured into a lake at (126..127, 36..37) (an islet)."""
    m = _gen(7, "huge", 6)
    n = m.width
    for f in m.oil_fields:
        assert not f.offshore
        fx, fy = min(f.tiles)
        assert all(m.tiles[y * n + x] == OIL for x, y in f.tiles)
        assert _land_area(m, fx, fy) >= OIL_ISLET_AREA, f
    assert not any(set(f.tiles) & {(126, 36), (127, 36), (126, 37), (127, 37)}
                   for f in m.oil_fields)


@pytest.mark.parametrize("case", [(7, "huge", 6, "mixed", "normal"),
                                  (3, "large", 4, "open", "high"),
                                  (2147, "large", 5, "mixed", "lakes"),
                                  (2161, "large", 6, "mountain", "islands"),
                                  (2, "medium", 3, "mountain", "high"),
                                  (11, "small", 2, "mixed", "normal")])
def test_land_fields_are_on_reachable_land(case):
    m = _gen(*case)
    n = m.width
    comps = _components(m)
    comp_of = {i: ci for ci, comp in enumerate(comps) for i in comp}
    homes = {comp_of.get((sy + 1) * n + sx + 1) for sx, sy in m.start_positions}
    for f in m.land_fields():
        fx, fy = min(f.tiles)
        assert all(m.tiles[y * n + x] == OIL for x, y in f.tiles)
        assert _land_area(m, fx, fy) >= OIL_ISLET_AREA, f
        ring = [(x, y) for y in range(fy - 1, fy + 3) for x in range(fx - 1, fx + 3)
                if (x, y) not in f.tiles]
        assert sum(1 for x, y in ring if m.tiles[y * n + x] not in WATER_SURFACE) >= 2
        ci = comp_of.get(fy * n + fx)
        if m.water == "islands":       # its island's main area (a start's or a neutral one)
            assert ci is not None and len(comps[ci]) >= 100
        else:
            assert ci in homes, f


def test_islands_keep_three_equal_land_fields_per_player():
    for case in [(2057, "medium", 2, "mountain", "islands"),
                 (2085, "medium", 4, "mixed", "islands"),
                 (2127, "large", 3, "mixed", "islands")]:
        m = _gen(*case)
        counts = [sum(1 for fid in il.fields if not m.oil_fields[fid].offshore)
                  for il in m.islands if not il.neutral]
        assert len(set(counts)) == 1 and counts[0] >= 3, counts
        assert not any(m.oil_fields[fid].offshore for il in m.islands for fid in il.fields)


def test_offshore_tiles_never_join_ground_areas():
    m = _gen(2085, "medium", 4, "mixed", "lakes")
    for f in m.oil_fields:
        if f.offshore:
            for x, y in f.tiles:
                assert m.tile(x, y) not in PASSABLE_TILES and m.tile(x, y) != BRIDGE


# ---------------------------------------------------------------------------
# map: preview
# ---------------------------------------------------------------------------

def test_preview_draws_offshore_fields_as_dark_slicks():
    from wasteland.preview import OFFSHORE_OIL, OIL_DOT, render_preview
    m = _gen(2063, "medium", 3, "mixed", "lakes")
    s = render_preview(m, 384)
    sc = 384 / m.width
    for f in m.oil_fields:
        if f.offshore:
            fx = sum(x for x, _ in f.tiles) / 4 + 0.5
            fy = sum(y for _, y in f.tiles) / 4 + 0.5
            assert tuple(s.get_at((int(fx * sc), int(fy * sc))))[:3] == OFFSHORE_OIL
    assert OFFSHORE_OIL != OIL_DOT


# ---------------------------------------------------------------------------
# simulation: every land system skips offshore fields
# ---------------------------------------------------------------------------

def _world(case=(2021, "small", 2, "mixed", "lakes"), fog=False):
    import json
    from wasteland.world import World
    seed, size, np_, mtype, water = case
    m = GameMap.from_dict(json.loads(json.dumps(_gen(*case).to_dict())))   # a fresh copy
    w = World(seed, size, fog_of_war=fog, _empty=True, _map=m, map_type=mtype, water=water)
    return w


def _offshore(w):
    offs = [f for f in w.map.oil_fields if f.offshore]
    assert offs
    return offs


def test_rig_placement_on_an_offshore_field_is_refused():
    from wasteland.world import OFFSHORE_OIL_REASON
    assert OFFSHORE_OIL_REASON == "Offshore oil - needs a Sea Oil Rig"
    w = _world()
    for f in _offshore(w):
        for fx, fy in f.rig_spots + f.tiles:
            assert w.placement_problem(0, "oil_rig", fx, fy) == OFFSHORE_OIL_REASON
            assert not w.can_place(0, "oil_rig", fx, fy)
        # any other building on the water: the plain terrain refusal
        fx, fy = min(f.tiles)
        assert w.placement_problem(0, "refinery", fx, fy) not in ("", OFFSHORE_OIL_REASON)
    # a land field still takes a rig
    land = w.map.land_fields()[0]
    assert any(w.can_place(0, "oil_rig", x, y) for x, y in land.rig_spots)


def test_human_placement_under_the_fog_reports_unexplored_first():
    from wasteland.world import OFFSHORE_OIL_REASON
    w = _world(fog=True)
    f = _offshore(w)[0]
    fx, fy = min(f.tiles)
    p = w.players[0]
    assert not p.is_ai
    W = w.map.width
    for x, y in f.tiles:
        p.explored[y * W + x] = 0
    assert w.placement_problem(0, "oil_rig", fx, fy) == "Unexplored area"
    for x, y in f.tiles:
        p.explored[y * W + x] = 1
    assert w.placement_problem(0, "oil_rig", fx, fy) == OFFSHORE_OIL_REASON


def test_harvesters_and_tankers_ignore_offshore_fields():
    from wasteland.world import OFFSHORE_FIELD_NOTE, OFFSHORE_OIL_REASON
    w = _world()
    offs = _offshore(w)
    h = w.spawn_unit(0, "harvester", (offs[0].cx + 0.5) * 32, (offs[0].cy + 0.5) * 32)
    for f in offs:
        assert w.field_problem(f.id) == OFFSHORE_OIL_REASON
        assert w.field_problem(f.id, h) == OFFSHORE_OIL_REASON
        assert not w.field_scoopable(f.id, h)
        assert w.oil_field_note(f.id) == OFFSHORE_FIELD_NOTE
        info = w.field_info(f.id)
        assert info["offshore"] is True and info["scoopable"] is False
        assert info["note"] == OFFSHORE_FIELD_NOTE
        assert w.offshore_at_px((f.cx + 0.5) * 32, (f.cy + 0.5) * 32) in offs
    land = w.map.land_fields()[0]
    assert w.field_info(land.id)["offshore"] is False
    assert w.offshore_at_px((land.cx + 0.5) * 32, (land.cy + 0.5) * 32) is None
    # the tanker share does not open them either
    h.tanker = True
    assert w.field_problem(offs[0].id, h) == OFFSHORE_OIL_REASON
    h.tanker = False
    # with every land field dry, no field is left to scoop (the offshore ones stay full)
    for f in w.map.land_fields():
        f.reserve = 0.0
    assert w.field_for(h) is None
    # an explicit order is refused with the reason, a direct call is a no-op
    w.drain_events()
    assert w.cmd_harvest_field([h.id], offs[0].id) == 0
    ev = [e for e in w.drain_events() if e.get("type") == "cannot_move"]
    assert ev and ev[0]["reason"] == OFFSHORE_OIL_REASON
    h.harvest_field(w, offs[0])
    assert h.order != "harvest" and h.field_id is None
    assert all(f.reserve == f.capacity for f in offs)


def test_offshore_tiles_stay_open_water_for_the_path_finder():
    """Land fields are blocked like buildings (section 37); offshore fields
    are water already and get no building block."""
    w = _world()
    for f in _offshore(w):
        for x, y in f.tiles:
            assert not w.pf.passable(x, y) and not w.ground_passable(x, y)
            assert w.pf._blocked_count[(y + 1) * w.pf.pw + x + 1] == 0
    land = w.map.land_fields()[0]
    x, y = land.tiles[0]
    assert w.pf._blocked_count[(y + 1) * w.pf.pw + x + 1] == 1


def test_ai_never_plans_offshore_fields(monkeypatch):
    from wasteland.ai import AIController
    w = _world()
    hq = w.spawn_building(1, "main_building", *w.map.start_positions[1])
    ref = w.spawn_building(1, "refinery", hq.tx + 4, hq.ty)
    ai = AIController(w, 1, "hard")
    offs = _offshore(w)
    centres = {((f.cx + 0.5) * 32, (f.cy + 0.5) * 32) for f in offs}
    off_tiles = {t for f in offs for t in f.tiles}
    # rigs: even if every spot were placeable, only land fields are candidates
    monkeypatch.setattr(type(w), "can_place", lambda self, *a, **k: True)
    w.time = 2000.0
    spot = ai._rig_candidate_uncached(True)
    assert spot is not None and spot not in off_tiles
    for f in w.map.land_fields():
        f.reserve = 0.0
    assert ai._rig_candidate_uncached(True) is None
    assert ai._rig_candidate_uncached(False) is None
    # tankers: no offshore field even when reachable and in range
    monkeypatch.setattr(AIController, "_reach_ok", lambda self, *a: True)
    dz = w.spawn_unit(1, "bulldozer", (offs[0].cx + 0.5) * 32, (offs[0].cy + 0.5) * 32)
    assert ai._tanker_field(dz, [ref]) is None
    # scouting: the enemy guess never goes to an offshore field
    ai.search_done = [f.id for f in w.map.land_fields()]
    for _ in range(4):
        ai._advance_guess()
        assert ai.enemy_guess not in centres


def test_a_short_ai_game_never_touches_offshore_fields():
    from wasteland.ai import AIController
    from wasteland.settings import SIM_DT
    from wasteland.world import World
    case = (2021, "small", 2, "mixed", "lakes")
    m = GameMap.from_dict(_gen(*case).to_dict())
    w = World(case[0], case[1], fog_of_war=True, _map=m, water=case[4], difficulty="hard")
    ais = [AIController(w, pid, "hard") for pid in (0, 1)]
    offs = _offshore(w)
    ids = {f.id for f in offs}
    for _ in range(int(90 / SIM_DT)):
        w.update(SIM_DT)
        for ai in ais:
            ai.update(SIM_DT)
    for e in w.entities.values():
        assert getattr(e, "field_id", None) not in ids, e
    assert all(f.reserve == f.capacity for f in offs)
    for ai in ais:
        assert not any(ai.enemy_guess == ((f.cx + 0.5) * 32, (f.cy + 0.5) * 32) for f in offs)


def test_offshore_fields_survive_a_world_save_and_load():
    import json
    from wasteland.world import World
    w = _world()
    offs = _offshore(w)
    land = w.map.land_fields()[0]
    land.reserve -= 500.0
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    assert [(f.id, f.tiles, f.offshore, f.reserve) for f in w2.map.oil_fields] == \
        [(f.id, f.tiles, f.offshore, f.reserve) for f in w.map.oil_fields]
    for f in offs:
        g = w2.map.oil_fields[f.id]
        assert g.offshore and w2.map.offshore_at(*f.tiles[0]) is g
        assert w2.map.field_at(*f.tiles[0]) is None
        assert w2.field_problem(f.id) == w.field_problem(f.id)


# ---------------------------------------------------------------------------
# render: an oil slick and a marker buoy on the water, a dark square on the
# minimap (the hover plate is tested with the bridges' plates in
# test_v42_bridge_height.test_hover_plates_in_a_lakes_game)
# ---------------------------------------------------------------------------

def _dry_copy(m):
    """A copy of ``m`` without its offshore fields (plain water there)."""
    import json
    d = json.loads(json.dumps(m.to_dict()))
    c = GameMap.from_dict(d)
    c.oil_fields = [f for f in c.oil_fields if not f.offshore]
    c.index_fields()
    return c


def test_terrain_draws_an_oil_slick_and_a_buoy():
    import pygame
    if not pygame.display.get_init():
        pygame.display.init()
    from wasteland.settings import TILE
    from wasteland.terrain import CHUNK, TerrainRenderer
    m = _gen(*OFFSHORE[0])
    offs = [f for f in m.oil_fields if f.offshore]
    assert offs
    tr = TerrainRenderer(m)
    plain = TerrainRenderer(_dry_copy(m))
    assert tr._offshore == offs and not plain._offshore
    assert tr._water_depth == plain._water_depth        # the tiles stay WATER
    for f in offs:
        x0 = min(x for x, _ in f.tiles) * TILE
        y0 = min(y for _, y in f.tiles) * TILE
        cx, cy = x0 + TILE, y0 + TILE                    # the centre of the 2x2
        key = (cx // CHUNK, cy // CHUNK)
        a, b = tr._chunk(*key), plain._chunk(*key)
        px, py = cx - key[0] * CHUNK, cy - key[1] * CHUNK
        slick = a.get_at((px, py))
        water = b.get_at((px, py))
        assert slick != water
        assert sum(slick[:3]) < sum(water[:3])          # dark crude over the water
        # the whole 2x2 is covered (more dark than light pixels changed)
        changed = sum(a.get_at((x, y)) != b.get_at((x, y))
                      for x in range(max(0, px - TILE + 4), min(CHUNK, px + TILE - 4), 3)
                      for y in range(max(0, py - TILE + 4), min(CHUNK, py + TILE - 4), 3))
        assert changed > 0.8 * ((2 * TILE - 8) // 3) ** 2 * 0.8
        # the rusty marker buoy off the slick's corner
        bx, by = tr.offshore_buoy(f)
        k2 = (int(bx) // CHUNK, int(by) // CHUNK)
        c = tr._chunk(*k2).get_at((int(bx) - k2[0] * CHUNK, int(by) - k2[1] * CHUNK - 2))
        assert tuple(c)[:3] == tr.BUOY_RUST
    # land oil fields look the same as before
    land = m.land_fields()[0]
    lx, ly = land.tiles[0][0] * TILE + 4, land.tiles[0][1] * TILE + 4
    k3 = (lx // CHUNK, ly // CHUNK)
    if not any(abs(f.cx - land.cx) < 8 and abs(f.cy - land.cy) < 8 for f in offs):
        assert tr._chunk(*k3).get_at((lx % CHUNK, ly % CHUNK)) == \
            plain._chunk(*k3).get_at((lx % CHUNK, ly % CHUNK))


def test_minimap_draws_offshore_fields_as_dark_squares():
    import pygame
    if not pygame.display.get_init():
        pygame.display.init()
    from wasteland.preview import OFFSHORE_OIL, OFFSHORE_RIM, OIL_DOT, RICH_OIL
    from wasteland.terrain import TerrainRenderer
    m = _gen(*OFFSHORE[0])
    tr = TerrainRenderer(m)
    size = m.width * 4
    mm = tr.minimap_base(size)
    sc = size / m.width
    for f in m.oil_fields:
        x = int((sum(p[0] for p in f.tiles) / 4 + 0.5) * sc)
        y = int((sum(p[1] for p in f.tiles) / 4 + 0.5) * sc)
        c = tuple(mm.get_at((x, y)))[:3]
        if f.offshore:
            assert c == OFFSHORE_OIL
            rad = max(2, int(round(sc * 1.6)))
            assert tuple(mm.get_at((x - rad - 1, y)))[:3] == OFFSHORE_RIM
        elif f.rich:                    # (section 102: a gold heart in a dark dot)
            assert c == RICH_OIL
            assert any(tuple(mm.get_at((x + d, y)))[:3] == OIL_DOT for d in range(1, 12))
        else:
            assert c == (10, 10, 10) or c == OIL_DOT or sum(c) < 60
