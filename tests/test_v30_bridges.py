"""Destroyable, rebuildable bridges: the simulation side (ARCHITECTURE.md section 32).

Most tests use a hand-made arena: flat DIRT, a 6 tile wide river (x 20..25)
over the whole map height and one 2 tile wide bridge across it (rows 30, 31).
"""
import json
import math

import pytest

from wasteland import data, mapgen
from wasteland.entities import Projectile
from wasteland.mapgen import BRIDGE, DIRT, OIL, WATER, Bridge, GameMap
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

RIVER = range(20, 26)
ROWS = (30, 31)
LEFT = (12, 30)          # a tile on the left bank
RIGHT = (34, 30)         # a tile on the right bank


def T(n):
    return (n + 0.5) * TILE


def paint(m):
    """Flatten the map, dig the river and lay the bridge deck."""
    W = m.width
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL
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


def arena(fog=False, seed=11):
    w = World(seed, "small", fog_of_war=fog, _empty=True, generator=1)
    paint(w.map)
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    return w


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def collect(w, seconds, cond=None):
    evs = []
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        evs += w.drain_events()
        if cond is not None and cond():
            break
    return evs


def deck_centre(w):
    return w.bridge_centre(0)


def crossable(w):
    return w.pf.reachable(LEFT[0], LEFT[1], RIGHT[0], RIGHT[1])


def blow(w, x=None, y=None, weapon="heavy_bomb", damage=None, target=None, owner=0):
    """A projectile of ``weapon`` lands at (x, y) (default: the deck centre)."""
    if x is None:
        x, y = deck_centre(w)
    wd = data.WEAPONS[weapon]
    p = Projectile(x, y, 0.0, wd, owner, target, x, y, 0.0,
                   wd.damage if damage is None else damage, None, force=True)
    w.projectile_impact(p, target)


def bring_down(w, by=0):
    b = w.bridges[0]
    b["hp"] = 1.0
    blow(w, owner=by)
    assert b["state"] == "collapsing"
    run(w, data.BRIDGE_COLLAPSE_DELAY + 0.2)
    assert b["state"] == "destroyed"


# ---------------------------------------------------------------------------
# state, queries
# ---------------------------------------------------------------------------
def test_the_arena_bridge_is_standing_and_crossable():
    w = arena()
    b = w.bridges[0]
    assert b["state"] == "intact" and b["id"] == 0
    assert b["max_hp"] == b["hp"] == data.BRIDGE_HP_PER_TILE * 12
    assert crossable(w)
    x, y = deck_centre(w)
    assert w.bridge_at(x, y) is b
    assert w.bridge_at(T(10), T(10)) is None
    assert w.bridge_def(0).horizontal
    assert w.bridge_rect_px(0) == (20 * TILE, 30 * TILE, 6 * TILE, 2 * TILE)
    assert (x, y) == (23 * TILE, 31 * TILE)


def test_bridge_at_with_a_player_needs_the_deck_explored():
    w = arena(fog=True)
    x, y = deck_centre(w)
    assert w.bridge_at(x, y) is not None
    m = w.map
    w.players[0].explored[int(y // TILE) * m.width + int(x // TILE)] = 0
    assert w.bridge_at(x, y, 0) is None
    w.players[0].explored[int(y // TILE) * m.width + int(x // TILE)] = 1
    # explored but maybe not in sight: the bridge as the player last saw it
    # (World.bridge_known), here unchanged since it was generated
    assert w.bridge_at(x, y, 0) == w.bridges[0]


# ---------------------------------------------------------------------------
# damage
# ---------------------------------------------------------------------------
def test_shells_from_an_attack_ground_order_wear_the_bridge_down():
    w = arena()
    b = w.bridges[0]
    x, y = deck_centre(w)
    tank = w.spawn_unit(0, "heavy", T(12), T(31))
    assert w.attack_action([tank.id], x, y) == "attack_bridge"
    assert w.attack_action([tank.id], T(30), T(10)) == "attack_ground"
    assert w.cmd_attack_at([tank.id], x, y) == "attack_bridge"
    assert tank.order == "attack_ground" and tank.fire_bridge == 0
    assert tank.status_text() == "Firing at the bridge"
    evs = collect(w, 8)
    assert b["hp"] < b["max_hp"]
    dmg = [e for e in evs if e["type"] == "bridge_damaged"]
    assert dmg and dmg[0]["id"] == 0 and dmg[0]["by"] == 0
    assert {"x", "y", "hp", "max_hp"} <= set(dmg[0])
    assert len(dmg) <= 9                       # throttled: about one a second
    # finish it off: the tank goes idle once the bridge is down
    b["hp"] = 1.0
    evs = collect(w, 6, lambda: b["state"] == "destroyed" and tank.order == "idle")
    assert b["state"] == "destroyed"
    assert tank.order == "idle" and tank.fire_pos is None and tank.fire_bridge is None
    ev = [e for e in evs if e["type"] == "bridge_destroyed"]
    assert len(ev) == 1 and ev[0]["by"] == 0 and ev[0]["horizontal"] is True
    assert (ev[0]["x0"], ev[0]["y0"], ev[0]["x1"], ev[0]["y1"]) == (
        20 * TILE, 30 * TILE, 26 * TILE, 32 * TILE)
    assert w.players[0].stats["bridges_destroyed"] == 1


@pytest.mark.parametrize("weapon", ["heavy_bomb", "cruise_missile", "salvo_rocket"])
def test_bombs_missiles_and_rockets_hurt_the_bridge(weapon):
    w = arena()
    b = w.bridges[0]
    blow(w, weapon=weapon)
    assert b["hp"] < b["max_hp"]


def test_a_splash_next_to_the_deck_counts_a_direct_hit_only_for_point_fire():
    w = arena()
    b = w.bridges[0]
    x, y = deck_centre(w)
    # a splash-less shot at a unit standing on the deck: nothing
    victim = w.spawn_unit(1, "buggy", x, y)
    blow(w, x, y, weapon="rocket_launcher", target=victim)
    assert b["hp"] == b["max_hp"]
    # the same rocket fired at the point (attack-ground) hits the deck
    blow(w, x, y, weapon="rocket_launcher")
    assert b["hp"] < b["max_hp"]
    # a bomb landing just off the deck still hurts with its splash
    hp = b["hp"]
    blow(w, x, y + TILE + 10, weapon="heavy_bomb")
    assert b["hp"] < hp


def test_machine_guns_and_air_bursts_do_nothing():
    w = arena()
    b = w.bridges[0]
    x, y = deck_centre(w)
    soldier = w.spawn_unit(0, "soldier", T(14), T(31))
    w.cmd_attack_ground([soldier.id], x, y)
    run(w, 6)
    assert b["hp"] == b["max_hp"]
    heli = w.spawn_unit(1, "heavy_heli", x, y)
    heli.z = 60.0
    blow(w, x, y, weapon="aa_cannon", damage=50000.0, target=heli)
    assert b["hp"] == b["max_hp"]


def test_a_barrel_blast_and_a_harvester_fireball_hurt_the_bridge():
    w = arena()
    b = w.bridges[0]
    x, y = deck_centre(w)
    w.barrels.append({"id": 77, "x": T(19), "y": T(30), "oil": 1000.0, "hp": 0.0,
                      "burn": 0.0, "fuse": 0.0})
    run(w, 0.2)
    assert b["hp"] < b["max_hp"]
    hp = b["hp"]
    h = w.spawn_unit(1, "harvester", T(26), T(31))
    h.cargo = h.defn.cargo_capacity
    w.kill(h, 0)
    assert b["hp"] < hp


# ---------------------------------------------------------------------------
# collapse
# ---------------------------------------------------------------------------
def test_the_collapse_kills_ground_units_on_the_deck_but_not_aircraft():
    w = arena()
    x, y = deck_centre(w)
    on_deck = w.spawn_unit(1, "buggy", T(22), T(30))
    on_deck2 = w.spawn_unit(0, "soldier", T(24), T(31))
    bank = w.spawn_unit(1, "buggy", T(18), T(30))
    heli = w.spawn_unit(1, "heavy_heli", x, y)
    b = w.bridges[0]
    b["hp"] = 1.0
    blow(w, T(20) - 4, T(28) + 20, weapon="heavy_bomb", damage=60.0, owner=0)
    assert b["state"] == "collapsing"
    evs = collect(w, data.BRIDGE_COLLAPSE_DELAY + 0.3)
    assert b["state"] == "destroyed"
    assert not on_deck.alive and not on_deck2.alive
    assert bank.alive and heli.alive
    ev = next(e for e in evs if e["type"] == "bridge_destroyed")
    assert ev["killed"] == 2 and ev["id"] == 0
    m = w.map
    assert all(m.tiles[ty * m.width + tx] == WATER for tx, ty in m.bridges[0].tiles)
    assert not m.bridge_intact(0)
    assert not w.pf.passable(22, 30) and not crossable(w)
    assert w.players[0].stats["units_killed"] >= 1


def test_barrels_on_the_deck_sink():
    w = arena()
    w.barrels.append({"id": 5, "x": T(23), "y": T(30), "oil": 500.0, "hp": 1e9, "burn": 0.0})
    bring_down(w)
    assert all(br["id"] != 5 for br in w.barrels)


def test_units_driving_across_re_path_when_the_bridge_falls():
    w = arena()
    u = w.spawn_unit(0, "buggy", T(10), T(30))
    w.cmd_move([u.id], T(36), T(30))
    run(w, 0.5)
    assert u.goal is not None
    bring_down(w)
    run(w, 25)
    assert u.alive
    assert u.x < 20 * TILE                  # it stays on its bank
    assert u.order == "idle" and not u.moving


def test_storm_landings_and_drop_spots_avoid_decks():
    w = arena()
    assert not w._storm_ground_ok(22, 30)
    assert w._storm_ground_ok(18, 30)
    v = w.spawn_unit(0, "buggy", T(5), T(5))
    x, y = deck_centre(w)
    spot = w.drop_spot(x, y, v)
    assert spot is not None and w.map.bridge_at(int(spot[0] // TILE), int(spot[1] // TILE)) is None


def test_a_ground_carrier_on_a_long_bridge_lets_its_passengers_out_on_the_deck():
    w = World(11, "small", fog_of_war=False, _empty=True, generator=1)
    m = w.map
    W = m.width
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL
    river = range(20, 28)                               # 8 wide: BRIDGE_MAX_LEN
    for y in range(m.height):
        for x in river:
            m.tiles[y * W + x] = WATER
    tiles = [(x, y) for x in river for y in (30, 31)]
    for x, y in tiles:
        m.tiles[y * W + x] = BRIDGE
    m.bridges = [Bridge(0, tiles, True, 2, ((19, 30), (28, 30)), "river")]
    m.index_bridges()
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    for role in ("ifv", "patrol_jeep"):
        u = w.spawn_unit(0, role, 24 * TILE, 31 * TILE)
        for k in range(2):
            p = w.spawn_unit(0, "soldier", T(5), T(5) + k * 20)
            w.entities.pop(p.id)
            p.carried_by = u.id
            u.passengers.append(p)
        w._buckets_dirty = True
        w.unload_here(u)
        evs = [e["type"] for e in w.drain_events()]
        assert not u.passengers and "unload" in evs and "unload_failed" not in evs, role
        w.kill(u)
        w.drain_events()
    # aircraft still never set anything down on the deck
    v = w.spawn_unit(0, "buggy", T(5), T(5))
    spot = w.drop_spot(24 * TILE, 31 * TILE, v)
    assert spot is not None and w.map.bridge_at(int(spot[0] // TILE), int(spot[1] // TILE)) is None


# ---------------------------------------------------------------------------
# harvesters
# ---------------------------------------------------------------------------
def test_a_harvester_gives_up_a_rig_cut_off_by_a_fallen_bridge():
    w = arena()
    w.spawn_building(0, "refinery", 8, 26)
    rig = w.spawn_building(0, "oil_rig", 36, 28)
    rig.stored_oil = 900.0
    h = w.spawn_unit(0, "harvester", T(12), T(33))
    assert w.rig_for(h) is rig
    bring_down(w)
    assert w.rig_for(h) is None and w.rig_with_oil(h, 100) is None
    # ordered to it anyway: it tries a few times, then stops
    w.cmd_harvest([h.id], rig.id)
    assert h.rig_id == rig.id
    ok = False
    for _ in range(int(60 / SIM_DT)):
        w.update(SIM_DT)
        if h.rig_id != rig.id or h.order == "idle":
            ok = True
            break
    assert ok
    assert h.x < 20 * TILE


def test_nearest_refinery_skips_one_across_the_water():
    w = arena()
    far = w.spawn_building(0, "refinery", 36, 26)
    assert w.nearest_refinery(0, T(12), T(33)) is far
    bring_down(w)
    assert w.nearest_refinery(0, T(12), T(33)) is None
    near = w.spawn_building(0, "refinery", 4, 40)
    assert w.nearest_refinery(0, T(12), T(33)) is near


# ---------------------------------------------------------------------------
# bulldozers: rebuild and repair
# ---------------------------------------------------------------------------
def test_a_bulldozer_rebuilds_paying_as_it_goes_and_stops_without_oil():
    w = arena()
    bring_down(w)
    b = w.bridges[0]
    p = w.players[0]
    p.oil = 10000.0
    dz = w.spawn_unit(0, "bulldozer", T(14), T(31))
    x, y = deck_centre(w)
    assert w.smart_action([dz.id], x, y) == "rebuild_bridge"
    w.cmd_smart([dz.id], x, y)
    assert dz.order == "rebuild_bridge" and dz.bridge_id == 0
    assert dz.status_text() == "Driving to the bridge"
    assert run_until(w, lambda: b["progress"] > 0.1, 30)
    assert dz.status_text().startswith("Rebuilding bridge ")
    total = w.bridge_rebuild_cost(0)
    assert total == data.BRIDGE_REBUILD_COST_PER_TILE * 12
    paid = 10000.0 - p.oil
    assert paid == pytest.approx(total * b["progress"], rel=1e-6)
    # oil runs out: the work stops, the bridge stays down
    p.oil = 15.0
    evs = collect(w, 3)
    assert p.oil == pytest.approx(0.0, abs=1e-6)
    assert dz.order == "idle" and dz.bridge_id is None
    assert any(e["type"] == "insufficient_oil" for e in evs)
    assert b["state"] == "destroyed" and 0.0 < b["progress"] < 1.0
    assert not crossable(w)
    # with oil again it finishes the job
    p.oil = 10000.0
    assert w.cmd_rebuild_bridge([dz.id], 0) == 1
    evs = collect(w, 60, lambda: b["state"] == "intact")
    assert b["state"] == "intact" and b["hp"] == b["max_hp"] and b["progress"] == 0.0
    assert any(e["type"] == "bridge_rebuilt" and e["by"] == 0 for e in evs)
    assert crossable(w) and w.map.bridge_intact(0)
    run(w, 0.5)
    assert dz.order == "idle"
    assert 10000.0 - p.oil == pytest.approx(total * (1.0 - 0.0), rel=0.2)


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond():
            return True
    return False


def test_two_bulldozers_from_both_banks_work_faster():
    w = arena()
    bring_down(w)
    b = w.bridges[0]
    w.players[0].oil = w.players[1].oil = 10000.0
    a = w.spawn_unit(0, "bulldozer", T(17), T(31))
    c = w.spawn_unit(1, "bulldozer", T(28), T(31))     # neutral: anybody may help
    assert w.cmd_rebuild_bridge([a.id], 0) == 1
    assert w.cmd_rebuild_bridge([c.id], 0) == 1
    assert run_until(w, lambda: b["state"] == "intact",
                     data.BRIDGE_REBUILD_TIME_PER_TILE * 12 * 0.75)


def test_a_bulldozer_repairs_a_damaged_bridge():
    w = arena()
    b = w.bridges[0]
    b["hp"] = b["max_hp"] * 0.5
    p = w.players[0]
    p.oil = 5000.0
    dz = w.spawn_unit(0, "bulldozer", T(14), T(31))
    x, y = deck_centre(w)
    assert w.smart_action([dz.id], x, y) == "repair_bridge"
    tank = w.spawn_unit(0, "heavy", T(14), T(33))
    assert w.smart_action([tank.id], x, y) == "move"
    w.cmd_smart([dz.id], x, y)
    assert dz.order == "rebuild_bridge"
    evs = collect(w, 60, lambda: b["hp"] >= b["max_hp"])
    assert b["hp"] == b["max_hp"]
    assert any(e["type"] == "bridge_repaired" for e in evs)
    assert dz.status_text() in ("Repairing bridge", "Idle")
    want = data.BRIDGE_REPAIR_COST * w.bridge_rebuild_cost(0) * 0.5
    assert 5000.0 - p.oil == pytest.approx(want, rel=1e-6)
    run(w, 0.3)
    assert dz.order == "idle"
    # an undamaged bridge needs no work
    assert w.cmd_rebuild_bridge([dz.id], 0) == 0
    assert w.smart_action([dz.id], x, y) == "move"


def test_a_cut_off_bulldozer_cannot_reach_the_bridge():
    w = arena()
    m = w.map
    W = m.width
    for y in range(8, 15):
        for x in range(38, 45):
            m.tiles[y * W + x] = WATER if (x in (38, 44) or y in (8, 14)) else DIRT
    w.refresh_terrain()
    bring_down(w)
    dz = w.spawn_unit(0, "bulldozer", T(41), T(11))
    assert w.cmd_rebuild_bridge([dz.id], 0) == 0
    evs = w.drain_events()
    assert any(e["type"] == "cannot_build" and e["reason"] == "Bridge unreachable" for e in evs)
    assert dz.order != "rebuild_bridge"


def test_tankers_and_other_units_do_not_rebuild():
    w = arena()
    bring_down(w)
    t = w.spawn_unit(0, "bulldozer", T(14), T(31))
    w.apply_tanker(t, True)                 # tanker mode (no main building in the arena)
    tank = w.spawn_unit(0, "heavy", T(14), T(33))
    assert w.cmd_rebuild_bridge([t.id, tank.id], 0) == 0


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------
def test_a_destroyed_half_rebuilt_bridge_survives_save_and_load(monkeypatch):
    w = arena()
    bring_down(w, by=1)
    b = w.bridges[0]
    b["progress"] = 0.5
    dz = w.spawn_unit(0, "bulldozer", T(14), T(31))
    w.players[0].oil = 0.0
    w.cmd_rebuild_bridge([dz.id], 0)
    d = json.loads(json.dumps(w.to_dict()))
    assert d["bridges"][0]["state"] == "destroyed"

    real = GameMap.from_dict

    def fake(md):
        return paint(real(md))          # the regenerated map has the deck standing

    monkeypatch.setattr(GameMap, "from_dict", staticmethod(fake))
    w2 = World.from_dict(d)
    b2 = w2.bridges[0]
    assert b2 == b
    assert not w2.map.bridge_intact(0)
    assert not w2.pf.passable(22, 30)
    assert not w2.pf.reachable(LEFT[0], LEFT[1], RIGHT[0], RIGHT[1])
    dz2 = w2.get(dz.id)
    assert dz2.order == "rebuild_bridge" and dz2.bridge_id == 0
    w2.players[0].oil = 10000.0
    assert run_until(w2, lambda: b2["state"] == "intact",
                     data.BRIDGE_REBUILD_TIME_PER_TILE * 12 * 0.6 + 6)
    assert w2.pf.reachable(LEFT[0], LEFT[1], RIGHT[0], RIGHT[1])


def test_an_old_save_loads_as_generator_1_without_bridges():
    w = World(3, "small", _empty=True, generator=1)
    d = json.loads(json.dumps(w.to_dict()))
    assert "generator" not in d["map"] and "water" not in d["map"]
    d.pop("bridges", None)
    w2 = World.from_dict(d)
    assert w2.map.generator == 1 and w2.map.bridges == [] and w2.bridges == []
    assert w2.water == "normal"
    assert w2.map.tiles == w.map.tiles


def test_unit_bridge_fields_default_for_old_saves():
    w = arena()
    u = w.spawn_unit(0, "bulldozer", T(5), T(5))
    d = u.to_dict()
    for k in ("bridge_id", "bridge_progress", "fire_bridge"):
        d.pop(k)
    from wasteland.entities import Unit
    u2 = Unit.from_dict(d)
    assert u2.bridge_id is None and u2.fire_bridge is None and u2.bridge_progress == 0.0


# ---------------------------------------------------------------------------
# a real generator-2 map
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("water", ["normal", "high"])
def test_a_generator_2_game_runs_and_its_bridges_can_fall(water):
    w = World(5, "small", water=water)
    assert w.map.generator == mapgen.GENERATOR_VERSION
    assert w.water == w.map.water == water
    assert len(w.bridges) == len(w.map.bridges)
    run(w, 1.0)
    if not w.bridges:
        return
    b = w.bridges[0]
    assert b["state"] == "intact" and w.map.bridge_intact(0)
    b["hp"] = 1.0
    x, y = w.bridge_centre(0)
    w.damage_bridges(x, y, TILE, 100.0, "bomb", 1, direct=True)
    run(w, data.BRIDGE_COLLAPSE_DELAY + 0.5)
    assert b["state"] == "destroyed" and not w.map.bridge_intact(0)
    d = json.loads(json.dumps(w.to_dict()))
    assert d["map"]["generator"] == mapgen.GENERATOR_VERSION
    w2 = World.from_dict(d)
    assert w2.water == water
    assert w2.bridges[0]["state"] == "destroyed" and not w2.map.bridge_intact(0)
    tx, ty = w.map.bridges[0].tiles[0]
    assert not w2.pf.passable(tx, ty)
    run(w2, 0.5)


def bank_arena():
    """A horizontal river (rows 20..25) under a vertical 2 wide bridge (x 30,
    31); a refinery at (27, 18) has only water and the deck on its south row."""
    w = World(11, "small", fog_of_war=False, _empty=True, generator=1)
    m = w.map
    W = m.width
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL
    for y in range(20, 26):
        for x in range(W):
            m.tiles[y * W + x] = WATER
    tiles = [(x, y) for x in (30, 31) for y in range(20, 26)]
    for x, y in tiles:
        m.tiles[y * W + x] = BRIDGE
    m.bridges = [Bridge(0, tiles, False, 2, ((30, 19), (30, 26)), "river")]
    m.index_bridges()
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    return w


def test_a_dock_never_stays_on_a_fallen_deck():
    w = bank_arena()
    ref = w.spawn_building(0, "refinery", 27, 18)
    dock = (int(ref.dock[0] // TILE), int(ref.dock[1] // TILE))
    assert w.map.bridge_at(*dock) is None and w.pf.passable(*dock)   # land, not the deck
    ref.dock = (T(30), T(20))                           # e.g. no land tile was free
    bring_down(w)
    dock = (int(ref.dock[0] // TILE), int(ref.dock[1] // TILE))
    assert w.pf.passable(*dock) and dock[1] < 20        # moved back onto the north bank
    south = w.ground_comp_at(T(30), T(34))
    assert not w.dock_reachable(ref, south)
    assert w.nearest_refinery(0, T(30), T(34)) is None
    assert w.nearest_refinery(0, T(30), T(12)) is ref
    # a dock reported on a blocked tile counts by the nearest land, not as unknown
    ref.dock = (T(30), T(20))
    assert not w.dock_reachable(ref, south)
    # a harvester from the north bank unloads on land, never on the water
    w._refresh_docks()
    h = w.spawn_unit(0, "harvester", T(30), T(10))
    h.cargo = h.defn.cargo_capacity
    h._go_refinery(w)
    for _ in range(int(40 / SIM_DT)):
        w.update(SIM_DT)
        t = (int(h.x // TILE), int(h.y // TILE))
        assert w.map.tile(*t) != WATER
    assert w.players[0].oil > 0


def test_only_weapons_that_hurt_bridges_may_be_ordered_at_one():
    w = arena()
    x, y = deck_centre(w)
    weak = [w.spawn_unit(0, r, T(16), T(28) + i * 12)
            for i, r in enumerate(("soldier", "buggy", "flamethrower", "sniper"))]
    for u in weak:
        assert u.ground_range() > 0.0 and not u.can_hurt_bridges(), u.role
    ids = [u.id for u in weak]
    assert w.attack_action(ids, x, y) == ""
    assert w.cmd_attack_ground(ids, x, y) == 0
    evs = w.drain_events()
    assert any(e["type"] == "cannot_move" and e["reason"] == "Cannot damage bridges" for e in evs)
    assert all(u.order != "attack_ground" and u.fire_bridge is None for u in weak)
    # off the deck they may still fire at the ground
    assert w.attack_action(ids, T(14), T(36)) == "attack_ground"
    # a mixed group: the tank shells the deck, the rest is refused
    tank = w.spawn_unit(0, "heavy", T(16), T(34))
    assert tank.can_hurt_bridges()
    assert w.attack_action(ids + [tank.id], x, y) == "attack_bridge"
    assert w.cmd_attack_ground(ids + [tank.id], x, y) == 1
    assert tank.fire_bridge == 0 and all(u.fire_bridge is None for u in weak)


# ---------------------------------------------------------------------------
# the computer player
# ---------------------------------------------------------------------------
def ai_arena():
    from wasteland.ai import AIController
    w = arena()
    hq = w.spawn_building(1, "main_building", 6, 40)
    w.spawn_building(1, "oil_rig", 36, 28)              # cut off once the bridge falls
    dz = w.spawn_unit(1, "bulldozer", T(10), T(36))
    w.players[1].oil = 5000.0
    ai = AIController(w, 1, "normal")
    return w, ai, hq, dz


def test_the_ai_rebuilds_a_bridge_that_cuts_off_its_rig():
    w, ai, hq, dz = ai_arena()
    assert not ai._rebuild_bridge(dz)                  # standing: nothing to do
    bring_down(w, by=0)
    w.players[1].oil = 100.0                           # no spare oil
    assert not ai._rebuild_bridge(dz)
    w.players[1].oil = 5000.0
    foe = w.spawn_unit(0, "heavy", T(18), T(33))       # a fight at the bridge
    assert not ai._rebuild_bridge(dz)
    w.kill(foe)
    assert ai._rebuild_bridge(dz)
    assert dz.order == "rebuild_bridge" and dz.bridge_id == 0
    assert ai.bridge_rebuilds == 1
    d = json.loads(json.dumps(ai.to_dict()))
    assert d["counters"]["bridge_rebuilds"] == 1
    from wasteland.ai import AIController
    del d["counters"]["bridge_rebuilds"]
    assert AIController.from_dict(w, d).bridge_rebuilds == 0


def test_the_ai_does_not_rebuild_a_bridge_it_does_not_need():
    from wasteland.ai import AIController
    w = arena()
    w.spawn_building(1, "main_building", 6, 40)
    dz = w.spawn_unit(1, "bulldozer", T(10), T(36))
    w.players[1].oil = 5000.0
    ai = AIController(w, 1, "normal")
    for f in w.map.oil_fields:
        f.reserve = 0.0                                 # no oil field to go for
    bring_down(w)
    assert not ai._rebuild_bridge(dz)


def test_ground_waves_prefer_targets_they_can_reach():
    w, ai, hq, dz = ai_arena()
    near = w.spawn_building(0, "refinery", 36, 40)      # across the river
    far = w.spawn_building(0, "refinery", 4, 4)         # same bank, further away
    for b in (near, far):
        ai.known_buildings[b.id] = [b.role, b.x, b.y, b.tx, b.ty, b.w, b.h, 0.0, b.owner]
    tank = w.spawn_unit(1, "heavy", T(16), T(42))
    assert ai._pick_target([tank])[2] == near.id
    bring_down(w)
    assert not ai._ground_reachable([tank], near.x, near.y)
    assert ai._ground_reachable([tank], far.x, far.y)
    assert ai._pick_target([tank])[2] == far.id


def two_river_arena():
    """The arena plus a second river (x 40..45) with bridge 1 (rows 30, 31):
    left bank | middle | right bank.  Player 1's HQ is on the left bank, its
    rig on the right bank."""
    from wasteland.ai import AIController
    w = World(11, "small", fog_of_war=False, _empty=True, generator=1)
    m = paint(w.map)
    W = m.width
    for y in range(m.height):
        for x in range(40, 46):
            m.tiles[y * W + x] = WATER
    tiles = [(x, y) for x in range(40, 46) for y in ROWS]
    for x, y in tiles:
        m.tiles[y * W + x] = BRIDGE
    m.bridges.append(Bridge(1, tiles, True, 2, ((39, 30), (46, 30)), "river"))
    m.index_bridges()
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    w.spawn_building(0, "main_building", 54, 4)          # keeps the game going
    hq = w.spawn_building(1, "main_building", 6, 40)
    w.spawn_building(1, "oil_rig", 52, 28)
    w.players[1].oil = 5000.0
    for f in w.map.oil_fields:
        f.reserve = 0.0
    ai = AIController(w, 1, "normal")
    return w, ai, hq


def drop(w, bid):
    b = w.bridges[bid]
    w._hurt_bridge(b, b["hp"] + 1.0, 0)
    run(w, data.BRIDGE_COLLAPSE_DELAY + 0.2)
    assert b["state"] == "destroyed"


def test_the_ai_rebuilds_a_chain_of_fallen_bridges_one_after_the_other():
    w, ai, hq = two_river_arena()
    dz = w.spawn_unit(1, "bulldozer", T(10), T(36))
    drop(w, 0)
    drop(w, 1)
    # no single bridge joins home and the rig: the first one of the chain
    assert ai._rebuild_bridge(dz)
    assert dz.order == "rebuild_bridge" and dz.bridge_id == 0
    w._restore_bridge(w.bridges[0])
    dz.clear_orders(w)
    assert ai._rebuild_bridge(dz)
    assert dz.bridge_id == 1


def test_a_cut_off_bulldozer_rebuilds_its_way_home_and_is_not_sent_across():
    w, ai, hq = two_river_arena()
    dz = w.spawn_unit(1, "bulldozer", T(32), T(36))     # in the middle
    drop(w, 0)
    hq.hp = hq.max_hp * 0.3
    assert ai._dozer_cut_off(dz, hq.x, hq.y)
    assert not ai._repair_building(dz, w.buildings_of(1))
    assert ai._rebuild_bridge(dz)
    assert dz.bridge_id == 0                            # the way home first
    # through the economy step: rebuild, never 'Building unreachable'
    dz.clear_orders(w)
    unreachable = 0
    for _ in range(int(20 / SIM_DT)):
        w.update(SIM_DT)
        ai.update(SIM_DT)
        for e in w.drain_events():
            if e["type"] == "cannot_build":
                unreachable += 1
    assert unreachable == 0
    assert dz.order == "rebuild_bridge" or w.bridges[0]["state"] == "intact"
