"""Plateaus in the simulation and the AI (ARCHITECTURE.md section 44).

The plateau map generator lands separately, so these tests paint hand-made
level maps: a flat DIRT arena with one or two raised rectangles, each with a
1-tile CLIFF rim (8-neighbour ring) and a 3-tile RAMP gap on its south side,
``m.levels`` / ``m.ramps`` / ``m.has_levels`` set, then
``World.refresh_terrain()`` re-reads passability and ``World.levels``.
"""
import json
import math

import pytest

from wasteland import data, mapgen
from wasteland.ai import AIController
from wasteland.entities import gap
from wasteland.mapgen import CLIFF, DIRT, OIL, RAMP, RAMP_S, GameMap
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

# level-1 plateau: tiles x 20..33, y 20..33 (rim included); ramp x 25..27 at y 33
P1 = (20, 20, 33, 33)
# level-2 plateau inside it: x 24..29, y 22..27, ramp x 26..27 at y 27
P2 = (24, 22, 29, 27)


def T(n):
    return (n + 0.5) * TILE


def flatten(m):
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL
    m.levels = bytearray(m.width * m.height)
    m.ramps = bytearray(m.width * m.height)
    m.has_levels = False


def plateau(m, x0, y0, x1, y1, level, ramp_xs):
    """Raise rect (x0..x1, y0..y1) to ``level``: CLIFF rim, RAMP tiles at
    ``ramp_xs`` on the south rim (climbing north)."""
    W = m.width
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            i = y * W + x
            m.levels[i] = level
            rim = x in (x0, x1) or y in (y0, y1)
            if rim:
                if y == y1 and x in ramp_xs:
                    m.tiles[i] = RAMP
                    m.ramps[i] = RAMP_S
                else:
                    m.tiles[i] = CLIFF
            else:
                m.tiles[i] = DIRT
    m.has_levels = True


def paint(m, two=False):
    flatten(m)
    plateau(m, *P1, 1, (25, 26, 27))
    if two:
        plateau(m, *P2, 2, (26, 27))


def arena(two=False, fog=False, seed=11, generator=2):
    w = World(seed, "small", fog_of_war=fog, _empty=True, generator=generator)
    paint(w.map, two)
    w.refresh_terrain()
    w.update(SIM_DT)
    w.drain_events()
    return w


def flat_arena(fog=False, seed=11):
    w = World(seed, "small", fog_of_war=fog, _empty=True, generator=2)
    flatten(w.map)
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


# -- the hand-made map itself -------------------------------------------------------
def test_hand_made_map_keeps_invariant_i1_and_ramps_lead_up():
    w = arena(two=True)
    m = w.map
    W = m.width
    for y in range(m.height):
        for x in range(W):
            if not m.ground_passable(x, y):
                continue
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if (dx or dy) and m.in_bounds(nx, ny) and m.ground_passable(nx, ny):
                        a, b = m.level_at(x, y), m.level_at(nx, ny)
                        assert a == b or RAMP in (m.tile(x, y), m.tile(nx, ny))
    # the tops are reachable from the plain (through the ramps)
    assert w.pf.reachable(5, 5, 22, 22) and w.pf.reachable(5, 5, 26, 24)
    assert w.levels is not None
    assert w.level_at(22, 22) == 1 and w.level_at(26, 24) == 2 and w.level_at(5, 5) == 0
    # a ramp counts as its lower level; a cliff as the plateau it rims
    assert w.level_at(26, 33) == 0 and w.level_at(26, 27) == 1 and w.level_at(20, 25) == 1
    assert w.level_px(T(26), T(24)) == 2 and w.level_at(-1, 5) == 0


def test_flat_and_old_maps_have_no_levels():
    w = flat_arena()
    assert w.levels is None and w.level_at(5, 5) == 0 and w.level_px(100.0, 100.0) == 0
    u = w.spawn_unit(0, "heavy", T(10), T(10))
    assert u._lv is None and u.terrain_level == 0 and u.elev_mult(u) == 1.0
    assert u.elev_top_mult() == 1.0 and u.elev_mult_level(0) == 1.0
    for gen in (1, 2):
        w1 = World(5, "small", "coalition", generator=gen)
        assert w1.levels is None
        assert all(e._lv is None for e in w1.entities.values())
    # a plateau map painted flat again (test arenas over generator 4 maps) is flat
    w2 = arena()
    assert w2.levels is not None
    v = w2.spawn_unit(0, "heavy", T(22), T(22))
    assert v._lv is not None
    flatten(w2.map)
    w2.refresh_terrain()
    assert w2.levels is None and v._lv is None and v.terrain_level == 0


# -- range bonus ----------------------------------------------------------------------
def test_range_bonus_only_shooting_down_at_ground_targets():
    w = arena(two=True)
    top = w.spawn_unit(0, "heavy", T(22), T(22))        # level 1
    peak = w.spawn_unit(0, "heavy", T(26), T(24))       # level 2
    low = w.spawn_unit(1, "heavy", T(10), T(10))        # level 0
    base = low.range_vs(top)
    assert top.terrain_level == 1 and peak.terrain_level == 2 and low.terrain_level == 0
    assert top.range_vs(low) == pytest.approx(base * 1.15)
    assert peak.range_vs(low) == pytest.approx(base * 1.30)
    assert peak.range_vs(top) == pytest.approx(base * 1.15)
    assert low.range_vs(top) == pytest.approx(base)          # no bonus shooting up
    assert top.reach_vs(w, low) == pytest.approx(base * 1.15)
    wpn = top.weapons[0]
    assert top.weapon_reach(w, wpn, low) == pytest.approx(top.weapon_range(wpn) * 1.15)
    assert top.elev_top_mult() == pytest.approx(1.15) and peak.elev_top_mult() == pytest.approx(1.3)
    assert low.elev_top_mult() == 1.0
    # the air layer: nothing to / from it
    heli = w.spawn_unit(1, "light_heli", T(10), T(12))
    heli.z = float(data.HELI_ALTITUDE)
    assert heli.air_layer and heli.terrain_level == -1
    aa = w.spawn_unit(0, "rocket_soldier", T(22), T(23))
    aa_low = w.spawn_unit(0, "rocket_soldier", T(10), T(14))
    assert aa.range_vs(heli) == pytest.approx(aa_low.range_vs(heli))
    assert heli.range_vs(low) == pytest.approx(heli.weapons[0].range_px * heli.range_mult)


def test_ramp_counts_as_its_lower_level():
    w = arena()
    on_ramp = w.spawn_unit(0, "heavy", T(26), T(33))
    low = w.spawn_unit(1, "heavy", T(26), T(40))
    assert on_ramp.terrain_level == 0
    assert on_ramp.range_vs(low) == pytest.approx(low.range_vs(on_ramp))


def test_minimum_range_is_not_scaled():
    w = arena()
    cat = w.spawn_unit(0, "catapult_truck", T(22), T(22)) if "catapult_truck" in \
        data.faction_units(w.players[0].faction) else None
    if cat is None:
        w.players[0].faction = "raiders"
        cat = w.spawn_unit(0, "catapult_truck", T(22), T(22))
    low = w.spawn_unit(1, "heavy", T(10), T(10))
    assert cat.min_range_vs(low) == pytest.approx(cat.weapons[0].min_range_px)
    assert cat.range_vs(low) == pytest.approx(cat.weapons[0].range_px * cat.range_mult * 1.15)


def test_unit_on_the_hill_hits_from_beyond_the_range_of_the_one_below():
    w = arena()
    top = w.spawn_unit(0, "heavy", T(26), T(31))
    base = top.range_vs(top)                      # (ground target, own level)
    # a foe straight south, at 1.1x the base range (gap) from the hill
    foe = w.spawn_unit(1, "heavy", T(26), T(31))
    foe.y = top.y + base * 1.1 + foe.defn.radius * 0.5
    w._buckets_dirty = True
    assert w.passable_px(foe.x, foe.y) and foe.terrain_level == 0
    assert base < gap(top, foe) < base * 1.15
    hp0, hp1 = top.hp, foe.hp
    for _ in range(int(6.0 / SIM_DT)):
        w.update(SIM_DT)
        if foe.hp < hp1:
            break
    assert foe.hp < hp1                           # hit from the hill ...
    assert top.hp == hp0                          # ... before the one below hits back


def test_tower_on_a_plateau_reaches_further_and_finds_targets():
    w = arena()
    tw = w.spawn_building(0, "light_tower", 22, 22)
    assert tw.terrain_level == 1
    low = w.spawn_unit(1, "soldier", T(10), T(10))
    assert tw.range_vs(low) == pytest.approx(tw.weapons[0].range_px * tw.range_mult * 1.15)
    # find_target looks as far as the elevated reach
    base = tw.weapons[0].range_px * tw.range_mult
    rng = tw.range_vs(low)
    low.y = tw.y
    low.x = tw.x - 1.1 * base
    while gap(tw, low) < 1.08 * base:
        low.x -= 2.0
    w._buckets_dirty = True
    assert base < gap(tw, low) < rng and low.terrain_level == 0
    assert w.find_target(tw) is low


def test_sight_grows_with_the_level():
    w = arena(two=True)
    top = w.spawn_unit(0, "soldier", T(22), T(22))
    peak = w.spawn_unit(0, "soldier", T(26), T(24))
    low = w.spawn_unit(0, "soldier", T(10), T(10))
    assert top.sight_tiles == pytest.approx(low.sight_tiles * 1.15)
    assert peak.sight_tiles == pytest.approx(low.sight_tiles * 1.30)
    # the fog radius covers the elevated range
    sn = w.spawn_unit(0, "sniper", T(22), T(23))
    assert sn.sight_px >= sn.range_vs(low)
    heli = w.spawn_unit(0, "light_heli", T(22), T(24))
    heli.z = float(data.HELI_ALTITUDE)
    heli2 = w.spawn_unit(0, "light_heli", T(10), T(12))
    heli2.z = float(data.HELI_ALTITUDE)
    assert heli.sight_tiles == pytest.approx(heli2.sight_tiles)


# -- ground points ----------------------------------------------------------------------
def _cannon(w, tx, ty, fortified=True):
    u = w.spawn_unit(0, "cannon_truck", T(tx), T(ty))
    if fortified:
        u.fortify_state = "fortified"
        u.fortify_t = 0.0
    return u


def test_fortified_truck_on_the_hill_accepts_attack_ground_further_down():
    w = arena()
    u = _cannon(w, 26, 31)
    assert u.immobile and u.terrain_level == 1
    rng = u.ground_range()
    x, y = u.x, u.y + rng * 1.1                    # level 0, beyond the base range
    assert w.level_px(x, y) == 0
    assert w._fixed_reach(u, None, x, y) == ""
    assert w.cmd_attack_ground([u.id], x, y) == 1 and u.order == "attack_ground"
    # beyond the elevated reach: refused
    v = _cannon(w, 22, 31)
    assert w._fixed_reach(v, None, v.x, v.y + rng * 1.2) != ""
    assert w.cmd_attack_ground([v.id], v.x, v.y + rng * 1.2) == 0
    # and it fires at the point
    w.drain_events()
    run(w, 4.0)
    assert any(e["type"] == "shot" and e.get("id") == u.id for e in w.drain_events())


def test_fire_spot_takes_a_plateau_tile_when_that_is_the_nearest_in_range():
    w = arena()
    u = w.spawn_unit(0, "heavy", T(26), T(25))          # on top
    rng = u.ground_range()
    # a point east of the hill, beyond 90 % of the base range from the
    # plateau's last tile (x 32) but within 90 % of its elevated reach
    x, y = T(32) + rng * 0.95, T(25)
    assert w.level_px(x, y) == 0
    spot = w.fire_spot(u, x, y, rng)
    assert spot is not None
    assert w.level_px(*spot) == 1 and int(spot[0] // TILE) == 32
    assert math.hypot(spot[0] - x, spot[1] - y) <= rng * 1.15 * 0.9 + 1e-6
    # on a flat map the same point needs a tile on the plain
    w2 = flat_arena()
    v = w2.spawn_unit(0, "heavy", T(26), T(25))
    s2 = w2.fire_spot(v, x, y, rng)
    assert math.hypot(s2[0] - x, s2[1] - y) <= rng * 0.9 + 1e-6


def test_artillery_mark_reach_grows_from_the_hill():
    w = arena()
    w.players[0].faction = "coalition"
    u = _cannon(w, 26, 31)
    rings = w.mark_rings({"pid": 0, "x": 0.0, "y": 0.0, "radius": TILE})
    assert rings["outer_levels"] == pytest.approx([rings["outer"] * 1.15, rings["outer"] * 1.30])
    inner, outer = w._artillery_rings(0, u.defn, TILE)
    d = outer * 1.08
    mark = {"id": 77, "pid": 0, "sniper": 0, "x": u.x, "y": u.y + d, "radius": TILE,
            "until": 1e9, "placed": 0.0}
    w.marks.append(mark)
    ok, reason, m = w._mark_check(u, 77)
    assert ok and m is mark
    v = _cannon(w, 10, 5)                     # the same distance on the plain
    mark2 = dict(mark, id=78, x=v.x, y=v.y + d)
    w.marks.append(mark2)
    assert not w._mark_check(v, 78)[0]


def test_designation_reaches_further_down():
    w = arena()
    sn = w.spawn_unit(0, "sniper", T(26), T(31))
    low = w.spawn_unit(1, "soldier", T(26), T(40))
    base = w.designate_range(sn)
    assert w.designate_range(sn, low) == pytest.approx(base * 1.15)
    assert w.designate_range(low, sn) == pytest.approx(w.designate_range(low))


# -- garrisons and save/load -------------------------------------------------------------
def _hill_site(w):
    st = {"id": 901, "kind": "low", "tx": 25, "ty": 24, "w": 2, "h": 2, "bid": None}
    w.sites.append(st)
    return st


def test_garrison_passengers_shoot_from_the_buildings_level_also_after_a_load(monkeypatch):
    w = arena()
    st = _hill_site(w)
    men = [w.spawn_unit(0, "soldier", T(24 + i), T(28)) for i in range(2)]
    for u in men:
        assert w.enter_site(u, st)
    b = w.get(st["bid"])
    assert b is not None and b.terrain_level == 1
    w.update(SIM_DT)
    assert all(p.terrain_level == 1 for p in b.passengers)
    low = w.spawn_unit(1, "soldier", T(26), T(40))
    p = b.passengers[0]
    assert p.range_vs(low) == pytest.approx(p.weapons[0].range_px * p.range_mult * 1.15)
    # a load keeps the levels on the garrison (the map is regenerated + painted)
    orig = GameMap.from_dict.__func__

    def from_dict(cls, d):
        m = orig(cls, d)
        paint(m)
        return m
    monkeypatch.setattr(GameMap, "from_dict", classmethod(from_dict))
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.levels is not None
    b2 = w2.get(st["bid"])
    assert b2.passengers and all(q._lv is not None and q.terrain_level == 1
                                 for q in b2.passengers)


def test_save_load_determinism_on_a_plateau_map(monkeypatch):
    w = arena(two=True)
    st = _hill_site(w)
    for i in range(2):
        assert w.enter_site(w.spawn_unit(0, "soldier", T(24 + i), T(28)), st)
    for i in range(3):
        w.spawn_unit(0, "heavy", T(22 + i), T(30))
        w.spawn_unit(1, "heavy", T(20 + 2 * i), T(42))
        w.spawn_unit(1, "soldier", T(30 + i), T(41))
    w.spawn_unit(0, "cannon_truck", T(26), T(24))
    run(w, 1.0)
    orig = GameMap.from_dict.__func__

    def from_dict(cls, d):
        m = orig(cls, d)
        paint(m, two=True)
        return m
    monkeypatch.setattr(GameMap, "from_dict", classmethod(from_dict))
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    for _ in range(int(8.0 / SIM_DT)):
        w.update(SIM_DT)
        w2.update(SIM_DT)
    a = json.loads(json.dumps(w.to_dict()))
    b = json.loads(json.dumps(w2.to_dict()))
    assert a["entities"] == b["entities"]
    assert a["rng"] == b["rng"]


def test_ai_tanker_switch_guard_survives_save_load():
    # the per-bulldozer flip-flop guard of tanker-mode switches is saved:
    # a load right after a switch must not switch the bulldozer back at once
    w = arena()
    ai = _ai(w)
    d = w.spawn_unit(1, "bulldozer", T(10), T(45))
    ai.tanker_t = {d.id: 1172.5}
    ai2 = AIController.from_dict(w, json.loads(json.dumps(ai.to_dict())))
    assert ai2.tanker_t == {d.id: 1172.5}
    ai3 = AIController.from_dict(w, {k: v for k, v in ai.to_dict().items() if k != "tanker_t"})
    assert ai3.tanker_t == {}               # (older saves)


# -- placements stay on the level ----------------------------------------------------------
def test_formation_onto_a_plateau_puts_every_slot_on_top():
    w = arena()
    units = [w.spawn_unit(0, "heavy", T(4 + 2 * (i % 12)), T(45 + 2 * (i // 12)))
             for i in range(16)]
    # next to the west rim: the plain below is as near as most of the top
    slots = w._formation(units, T(21), T(26))
    assert len(set(slots.values())) == 16
    for sx, sy in slots.values():
        assert w.level_px(sx, sy) == 1
    # (without the level rule some slots would lie at the foot of the cliff)
    w._on_level = lambda tx, ty, lv: True
    slots = w._formation(units, T(21), T(26))
    assert any(w.level_px(sx, sy) == 0 for sx, sy in slots.values())


def test_formation_on_flat_maps_is_unchanged():
    w = flat_arena()
    units = [w.spawn_unit(0, "heavy", T(8 + 2 * i), T(45)) for i in range(6)]
    slots = w._formation(units, T(23), T(22))
    assert len(set(slots.values())) == 6


def test_bail_and_garrison_exit_prefer_the_same_level():
    w = arena()
    p = w.spawn_unit(0, "soldier", T(10), T(10))
    w.entities.pop(p.id)
    # a point on the cliff rim: the nearest walkable tile below is as near as
    # the one on top - the top wins for a rider from the hill
    spot = w.bail_spot(T(20), T(26), p, level=1)
    assert spot is not None and w.level_px(*spot) == 1
    spot0 = w.bail_spot(T(20), T(26), p, level=0)
    assert spot0 is not None and w.level_px(*spot0) == 0
    # a garrison on the plateau edge gets out on top
    st = {"id": 902, "kind": "low", "tx": 21, "ty": 21, "w": 2, "h": 2, "bid": None}
    w.sites.append(st)
    men = [w.spawn_unit(0, "soldier", T(23), T(25 + i)) for i in range(4)]
    for u in men:
        assert w.enter_site(u, st)
    b = w.get(st["bid"])
    assert w.cmd_evacuate(b.id) == 4
    for u in men:
        assert w.level_px(u.x, u.y) == 1, (u.x / TILE, u.y / TILE)


def test_ground_carrier_passengers_step_out_on_its_level():
    w = arena()
    p = w.spawn_unit(0, "soldier", T(10), T(10))
    w.entities.pop(p.id)
    spot = w.drop_spot(T(20), T(26), p, max_radius=3, avoid_decks=False, level=1)
    assert spot is not None and w.level_px(*spot) == 1
    # no level given (aircraft set-downs): plain nearest point, any level
    assert w.drop_spot(T(20), T(26), p, max_radius=3) is not None


# -- AI -----------------------------------------------------------------------------------
def _ai(w, pid=1):
    w.players[pid].is_ai = True
    return AIController(w, pid, "normal")


def test_ai_danger_counts_the_extra_reach_of_a_tower_on_a_plateau():
    w = arena()
    ai = _ai(w)
    tw = w.spawn_building(0, "cannon_tower", 25, 27)
    ai.known_buildings[tw.id] = [tw.role, tw.x, tw.y, tw.tx, tw.ty, tw.w, tw.h, 0.0, 0]
    from wasteland.ai import DEFENSE_VALUE
    r = DEFENSE_VALUE["cannon_tower"][1] * TILE
    x, y = tw.x, tw.y + r * 1.1                  # below the hill
    assert w.level_px(x, y) == 0
    assert ai._danger_at(x, y) > 0.0
    assert ai._covers(ai.known_buildings[tw.id], DEFENSE_VALUE["cannon_tower"], x, y)
    # the same tower on the plain does not reach that far
    w2 = flat_arena()
    ai2 = _ai(w2)
    tw2 = w2.spawn_building(0, "cannon_tower", 25, 27)
    ai2.known_buildings[tw2.id] = [tw2.role, tw2.x, tw2.y, tw2.tx, tw2.ty, tw2.w, tw2.h, 0.0, 0]
    assert ai2._danger_at(tw2.x, tw2.y + r * 1.1) == 0.0


def test_ai_route_costs_widen_around_an_elevated_defence():
    w = arena()
    ai = _ai(w)
    ai.prof = dict(ai.prof, route_danger=1.0)
    tw = w.spawn_building(0, "cannon_tower", 25, 27)
    ai.known_buildings[tw.id] = [tw.role, tw.x, tw.y, tw.tx, tw.ty, tw.w, tw.h, 0.0, 0]
    costs = ai._route_costs(T(5), T(5))
    w2 = flat_arena()
    ai2 = _ai(w2)
    ai2.prof = dict(ai2.prof, route_danger=1.0)
    tw2 = w2.spawn_building(0, "cannon_tower", 25, 27)
    ai2.known_buildings[tw2.id] = [tw2.role, tw2.x, tw2.y, tw2.tx, tw2.ty, tw2.w, tw2.h, 0.0, 0]
    costs2 = ai2._route_costs(T(5), T(5))
    base = list(w.pf.extra)
    n = sum(1 for a, b in zip(costs, base) if a > b)
    n2 = sum(1 for a, b in zip(costs2, list(w2.pf.extra)) if a > b)
    assert n > n2


def test_ai_tower_spot_prefers_a_free_plateau():
    def spot_level(high):
        w = arena()
        ai = _ai(w, 0)
        w.spawn_building(0, "main_building", 40, 26)
        # the anchor just below the plateau's south rim
        ai._anchor = lambda role, own_b: (T(29), T(34), 10)
        if not high:
            ai._has_levels = lambda: False
        spot = ai._find_spot("light_tower", w.buildings_of(0))
        bw, bh = data.building_def(ai.faction, "light_tower").footprint
        return w.level_px((spot[0] + bw / 2.0) * TILE, (spot[1] + bh / 2.0) * TILE)
    assert spot_level(True) == 1
    assert spot_level(False) == 0           # (the plain spot is nearer)


def test_ai_siege_spot_uses_the_elevated_reach():
    w = arena()
    ai = _ai(w)
    # a defence on the plain south of the plateau; the wave comes from the
    # north (beside the ramp): the first ray step (12 tiles) ends just below the south rim, a
    # point 2 tiles further north is on top - and its reach is longer
    tx, ty = T(30), T(46)
    reach = 13 * TILE
    spot = ai._siege_spot_elevated(tx, ty, 0.0, -1.0, reach)
    assert spot is not None and w.level_px(*spot) == 1
    assert math.hypot(spot[0] - tx, spot[1] - ty) > reach
    assert math.hypot(spot[0] - tx, spot[1] - ty) <= reach * data.elev_range_mult(1, 0)


def test_ai_siege_spot_never_blocks_a_ramp():
    # the defence lined up with the ramp (x 25..27): the highest point of the
    # first ray step would be right on top of it, and the trucks fortified
    # side by side (+-1.3 tiles) would wall it off
    w = arena()
    ai = _ai(w)
    ud = data.UNITS[(ai.faction, "cannon_truck")]
    reach = data.WEAPONS[ud.weapons[0]].range_px * ud.fortify.mark_range_mult
    tx, ty = T(28), T(46)
    spot = ai._siege_spot_elevated(tx, ty, 0.0, -1.0, reach)
    assert spot is not None
    assert math.hypot(spot[0] - tx, spot[1] - ty) <= reach
    stx, sty = int(spot[0] // TILE), int(spot[1] // TILE)
    assert all(w.map.tile(stx + ax, sty + ay) != RAMP
               for ax in range(-2, 3) for ay in range(-2, 3))
    for off in (-1.3, 0.0, 1.3):
        gx, gy = int((spot[0] + off * TILE) // TILE), sty
        assert all(w.map.tile(gx + ax, gy + ay) != RAMP
                   for ax in (-1, 0, 1) for ay in (-1, 0, 1))


def test_ai_open_spot_prefers_high_ground_but_never_blocks_a_ramp():
    def spot(pt, high=True):
        w = arena()
        ai = _ai(w, 0)
        w.spawn_building(0, "main_building", 8, 40)
        ai.staging = (T(5), T(55))
        if not high:
            ai._has_levels = lambda: False
        s = ai._open_spot_near(T(pt[0]), T(pt[1]))
        assert s is not None
        return w, s
    w, s = spot((30, 35))
    assert w.level_px(*s) == 1
    w, s = spot((30, 35), high=False)
    assert w.level_px(*s) == 0
    # (a fortified truck at the top or the foot of a ramp would block it)
    for pt in ((26, 34), (26, 35)):
        w, s = spot(pt)
        tx, ty = int(s[0] // TILE), int(s[1] // TILE)
        assert all(w.map.tile(tx + ax, ty + ay) != RAMP
                   for ax in range(-2, 3) for ay in range(-2, 3))
