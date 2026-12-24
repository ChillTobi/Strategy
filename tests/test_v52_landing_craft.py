"""Section 52: the transport boat (Landing Craft / Scrap Ferry) - 5 vehicles or 20
infantry (a vehicle takes BOAT_VEHICLE_SLOTS of the 20 slots), a deck flak gun,
loading and unloading at a shore, everyone goes down with it."""
import json
import math

import pygame
import pytest
from test_content_ui import app, bank  # noqa: F401

from wasteland import data, models, saveload
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

VEHICLES = ("heavy", "ifv", "harvester", "patrol_jeep", "bulldozer", "cannon_truck")


def _run(w, seconds, until=None):
    for _ in range(int(seconds / SIM_DT)):
        w.update(SIM_DT)
        if until is not None and until():
            return True
    return until() if until is not None else True


def _scene(fac="coalition"):
    """A large water="high" map, a shore tile with open water to the east (in the
    largest water body) and land to the west; the boat lies 4 tiles out.  Map generator 7:
    its shore lies out of reach of both main buildings (on generator 8 the first such
    shore is within the machine cannon range of the enemy's, which shoots the troops)."""
    w = World(1, "large", fac, fog_of_war=False, water="high", generator=7)
    w.players[0].oil = 30000.0
    npf, pf, m = w.npf, w.pf, w.map
    sizes = {}
    for ty in range(m.height):
        for tx in range(m.width):
            c = npf.component(tx, ty)
            if c:
                sizes[c] = sizes.get(c, 0) + 1
    big = max(sizes, key=sizes.get)
    for ty in range(8, m.height - 8):
        for tx in range(8, m.width - 8):
            if not pf.passable(tx, ty) or m.bridge_at(tx, ty) is not None:
                continue
            if (all(npf.passable(tx + k, ty + d) and npf.component(tx + k, ty + d) == big
                    for k in range(1, 6) for d in (-1, 0, 1))
                    and all(pf.passable(tx - k, ty + d) for k in range(1, 7) for d in (-2, -1, 0, 1, 2))):
                boat = w.spawn_unit(0, "landing_craft", (tx + 4.5) * TILE, (ty + 0.5) * TILE)
                return w, boat, (tx, ty)
    pytest.skip("no straight shore on this map")


def _troops(w, shore, n, role="soldier"):
    tx, ty = shore
    return [w.spawn_unit(0, role, (tx - 5.5) * TILE + (i % 5) * 9,
                         (ty - 1.5) * TILE + (i // 5) * 9) for i in range(n)]


def _vehicles(w, shore, roles):
    tx, ty = shore
    return [w.spawn_unit(0, r, (tx - 3.5 - (i // 5) * 2) * TILE, (ty + 0.5 + i % 5 - 2) * TILE)
            for i, r in enumerate(roles)]


def _load(w, boat, units, seconds=40):
    return _run(w, seconds, lambda: boat.order != "pickup")


# -- data ---------------------------------------------------------------------
@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_data_price_capacity_gun_speed_and_harbor(fac):
    d = data.unit_def(fac, "landing_craft")
    assert d.name == {"coalition": "Landing Craft", "raiders": "Scrap Ferry"}[fac]
    assert d.cost == 1200 and d.available
    assert d.naval and d.boat_transport and d.ground_transport and not d.flying
    assert d.troop_capacity == 20 and d.vehicle_capacity == 5
    assert d.troop_capacity == d.vehicle_capacity * data.BOAT_VEHICLE_SLOTS
    assert d.produced_at == ("harbor",)
    assert "landing_craft" in data.building_def(fac, "harbor").produces
    assert d.weapons == ()                      # (section 69: no deck flak any more)
    for r in ("harvester", "bulldozer"):
        assert d.speed < data.unit_def(fac, r).speed
    assert "5 vehicles" in d.description and "20 infantry" in d.description


def test_the_ai_never_builds_it():
    from wasteland.ai import ARMY_ROLES
    assert "landing_craft" not in ARMY_ROLES


# -- loading ------------------------------------------------------------------
def test_five_vehicles_board_and_a_sixth_is_refused():
    w, boat, shore = _scene()
    vs = _vehicles(w, shore, VEHICLES)
    assert w.cmd_board([v.id for v in vs], boat.id) == 5
    assert boat.order == "pickup" and boat.land_pos is not None and boat.shore_pos is not None
    assert _load(w, boat, vs)
    assert len(boat.passengers) == 5 and boat.cargo_vehicles == 5
    assert boat.cargo_slots == 20 and boat.cargo_room == 0 and boat.vehicle_room == 0
    left = [v for v in vs if v.carried_by is None]
    assert len(left) == 1 and left[0].id in w.entities
    for v in vs:
        if v.carried_by is not None:
            assert v.carried_by == boat.id and v.id not in w.entities
    w.drain_events()
    assert w.cmd_board([left[0].id], boat.id) == 0
    assert any(e["type"] == "cannot_move" and e.get("reason") == "No room on board"
               for e in w.drain_events())


def test_twenty_troopers_board_and_the_21st_is_refused():
    w, boat, shore = _scene()
    inf = _troops(w, shore, 21)
    assert w.cmd_board([u.id for u in inf], boat.id) == 20
    assert _load(w, boat, inf)
    assert len(boat.passengers) == 20 and boat.cargo_room == 0
    rest = [u for u in inf if u.carried_by is None]
    assert len(rest) == 1
    assert w.cmd_board([rest[0].id], boat.id) == 0
    assert not w.boat_can_load(boat, rest[0])


def test_mixed_three_vehicles_and_eight_troopers_fill_it():
    w, boat, shore = _scene()
    vs = _vehicles(w, shore, ("heavy", "ifv", "bulldozer"))
    inf = _troops(w, shore, 9)
    # boat selected + LOAD / right-click on the units (cmd_load)
    assert w.cmd_load([boat.id], [u.id for u in vs + inf]) == 1
    assert len(boat.load_ids) == 3 + 8
    assert _load(w, boat, vs + inf)
    assert boat.cargo_vehicles == 3 and len(boat.passengers) == 11
    assert boat.cargo_slots == 20 and boat.cargo_room == 0
    assert sum(1 for u in inf if u.carried_by is None) == 1


def test_right_click_with_ground_units_on_the_boat_boards_it():
    w, boat, shore = _scene()
    vs = _vehicles(w, shore, ("heavy",))
    inf = _troops(w, shore, 2)
    ids = [u.id for u in vs + inf]
    assert w.smart_action(ids, boat.x, boat.y) == "pickup"
    w.cmd_smart(ids, boat.x, boat.y)
    assert all(u.order == "board" and u.board_id == boat.id for u in vs + inf)
    assert _load(w, boat, vs + inf)
    assert len(boat.passengers) == 3
    # the boat selected, right-click on own vehicle: load it
    v2 = _vehicles(w, shore, ("bulldozer",))[0]
    assert w.smart_action([boat.id], v2.x, v2.y) == "pickup"


def test_aircraft_ships_and_fortified_units_never_board():
    w, boat, shore = _scene()
    tx, ty = shore
    heli = w.spawn_unit(0, "light_heli", (tx - 3.5) * TILE, (ty + 0.5) * TILE)
    other = w.spawn_unit(0, "oil_tanker", boat.x, boat.y + 2 * TILE)
    enemy = w.spawn_unit(1, "soldier", (tx - 3.5) * TILE, (ty + 1.5) * TILE)
    for e in (heli, other, enemy, boat):
        assert not w.boat_can_load(boat, e)
    art = _vehicles(w, shore, ("cannon_truck",))[0]
    art.fortify_state = "fortified"
    assert not w.boat_can_load(boat, art)


def _inland(w, r=9):
    """A land tile with no water within ``r`` tiles (none of the boat's shores near)."""
    m, npf, pf = w.map, w.npf, w.pf
    for ty in range(r, m.height - r, 2):
        for tx in range(r, m.width - r, 2):
            if pf.passable(tx, ty) and not any(npf.passable(tx + i, ty + j)
                                               for i in range(-r, r + 1)
                                               for j in range(-r, r + 1)):
                return (tx + 0.5) * TILE, (ty + 0.5) * TILE
    pytest.skip("no inland tile")


def test_no_shore_the_boat_can_reach_is_refused(monkeypatch):
    w, boat, shore = _scene()
    inf = _troops(w, shore, 2)
    assert w.boat_berth(boat, inf[0].x, inf[0].y, data.BOAT_PICKUP_SEARCH, inf) is not None
    monkeypatch.setattr(data, "BOAT_PICKUP_SEARCH", 8)
    x, y = _inland(w)
    far = [w.spawn_unit(0, "soldier", x, y)]
    w.drain_events()
    assert w.cmd_board([far[0].id], boat.id) == 0
    assert boat.order != "pickup" and far[0].order != "board"
    assert any(e["type"] == "cannot_move" and e.get("reason") == "No shore the boat can reach"
               for e in w.drain_events())


# -- unloading ----------------------------------------------------------------
def test_unload_at_the_shore_and_refused_away_from_it():
    w, boat, shore = _scene()
    vs = _vehicles(w, shore, ("heavy", "ifv"))
    inf = _troops(w, shore, 4)
    w.cmd_board([u.id for u in vs + inf], boat.id)
    assert _load(w, boat, vs + inf) and len(boat.passengers) == 6
    # away from the shore: UNLOAD is refused
    tx, ty = shore
    boat.x, boat.y = (tx + 5.5) * TILE, (ty + 0.5) * TILE
    w.drain_events()
    assert w.boat_shore(boat) is None
    assert w.cmd_unload_here([boat.id]) == 0
    assert any(e["type"] == "unload_failed" and e.get("reason") == "Move the boat to a shore"
               for e in w.drain_events())
    assert len(boat.passengers) == 6
    # back at the shore: everybody out on land
    boat.x, boat.y = (tx + 1.5) * TILE, (ty + 0.5) * TILE
    assert w.boat_shore(boat) is not None
    w.drain_events()
    assert w.cmd_unload_here([boat.id]) == 1
    assert not boat.passengers
    ev = [e for e in w.drain_events() if e["type"] == "unload"]
    assert ev and ev[0].get("boat") and ev[0]["count"] == 6 and ev[0]["vehicles"] == 2
    for u in vs + inf:
        assert u.id in w.entities and u.carried_by is None
        assert w.pf.passable(int(u.x // TILE), int(u.y // TILE))
        assert not w.npf.passable(int(u.x // TILE), int(u.y // TILE)) or \
            w.map.bridge_at(int(u.x // TILE), int(u.y // TILE)) is not None


def test_unload_at_a_point_sails_to_the_nearest_shore():
    w, boat, shore = _scene()
    vs = _vehicles(w, shore, ("heavy", "bulldozer"))
    w.cmd_board([u.id for u in vs], boat.id)
    assert _load(w, boat, vs) and len(boat.passengers) == 2
    tx, ty = shore
    tgt = None
    for k in range(12, 60):
        for side in (1, -1):
            p = ((tx - 1.5) * TILE, (ty + side * k + 0.5) * TILE)
            b = w.boat_berth(boat, p[0], p[1], data.BOAT_UNLOAD_SEARCH)
            if b and math.hypot(b[0][0] - boat.x, b[0][1] - boat.y) > 8 * TILE:
                tgt = p
                break
        if tgt:
            break
    if tgt is None:
        pytest.skip("no second shore nearby")
    w.cmd_unload([boat.id], *tgt)
    assert boat.order == "unload" and boat.carry_state == "to_drop"
    assert _run(w, 90, lambda: boat.order != "unload")
    assert not boat.passengers
    for v in vs:
        assert v.id in w.entities
        assert math.hypot(v.x - boat.x, v.y - boat.y) < 6 * TILE
    # over open water / no shore within reach: refused at once
    w.cmd_board([u.id for u in vs], boat.id)
    assert _load(w, boat, vs) and len(boat.passengers) == 2
    w.drain_events()
    x, y = _inland(w)
    w.cmd_unload([boat.id], x, y)
    assert boat.order != "unload" and len(boat.passengers) == 2
    assert any(e["type"] == "unload_failed"
               and e.get("reason") == "No shore the boat can reach there"
               for e in w.drain_events())


# -- destruction --------------------------------------------------------------
def test_sinking_kills_everyone_on_board():
    w, boat, shore = _scene()
    vs = _vehicles(w, shore, ("ifv", "heavy"))
    riders = _troops(w, shore, 2)
    w.cmd_board([u.id for u in riders], vs[0].id)
    assert _run(w, 15, lambda: len(vs[0].passengers) == 2)
    inf = _troops(w, shore, 3)
    w.cmd_board([u.id for u in vs + inf], boat.id)
    assert _load(w, boat, vs + inf) and len(boat.passengers) == 5
    lost0 = w.players[0].stats["units_lost"]
    kills0 = w.players[1].stats["units_killed"]
    w.drain_events()
    w.kill(boat, 1, None)
    # boat + 2 vehicles + 3 troopers + the IFV's 2 riders
    assert w.players[0].stats["units_lost"] - lost0 == 8
    assert w.players[1].stats["units_killed"] - kills0 == 8
    evs = w.drain_events()
    dead = {e["id"] for e in evs if e["type"] == "destroyed"}
    assert {u.id for u in vs + inf + riders + [boat]} <= dead
    assert not any(e["type"] == "unload" and e.get("bailout") for e in evs)
    assert all(w.get(u.id) is None for u in vs + inf + riders)


# -- save / load --------------------------------------------------------------
def test_save_and_load_with_vehicles_carrying_riders():
    w, boat, shore = _scene()
    vs = _vehicles(w, shore, ("ifv", "bulldozer"))
    riders = _troops(w, shore, 3)
    w.cmd_board([u.id for u in riders], vs[0].id)
    assert _run(w, 15, lambda: len(vs[0].passengers) == 3)
    inf = _troops(w, shore, 2)
    w.cmd_board([u.id for u in vs + inf], boat.id)
    _run(w, 0.5)
    mid = World.from_dict(json.loads(json.dumps(w.to_dict())))   # mid-pickup
    b_mid = mid.get(boat.id)
    assert b_mid.order == "pickup" and b_mid.shore_pos == boat.shore_pos
    assert _load(w, boat, vs + inf) and len(boat.passengers) == 4
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    saveload.validate_world(w2)
    b2 = w2.get(boat.id)
    assert b2.cargo_vehicles == 2 and len(b2.passengers) == 4 and b2.cargo_slots == 10
    ifv2 = next(p for p in b2.passengers if p.role == "ifv")
    assert len(ifv2.passengers) == 3 and all(p.carried_by == ifv2.id for p in ifv2.passengers)
    assert all(p.carried_by == b2.id for p in b2.passengers)
    ids = {e.id for e in w2._all_entities()}
    assert {u.id for u in vs + riders + inf} <= ids
    assert w2.carrier_of(riders[0].id) is ifv2 and w2.carrier_of(vs[0].id) is b2
    assert json.dumps(w2.to_dict(), sort_keys=True) == json.dumps(d, sort_keys=True)
    _run(w2, 2)
    # and it unloads after the load, riders still inside their IFV
    tx, ty = shore
    b2.x, b2.y = (tx + 1.5) * TILE, (ty + 0.5) * TILE
    assert w2.cmd_unload_here([b2.id]) == 1 and not b2.passengers
    ifv_out = w2.get(vs[0].id)
    assert ifv_out is not None and len(ifv_out.passengers) == 3


def test_save_validation_accepts_boat_cargo(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    w, boat, shore = _scene()
    vs = _vehicles(w, shore, ("ifv",))
    w.cmd_board([vs[0].id], boat.id)
    assert _load(w, boat, vs) and len(boat.passengers) == 1
    path = saveload.save_game(str(tmp_path / "boat.sav"), w)
    w2 = saveload.load_game(path)[0]
    assert w2.get(boat.id).cargo_vehicles == 1


# -- front end ----------------------------------------------------------------
def test_model_renders_with_cargo_on_deck(bank):  # noqa: F811
    sb = bank
    for f in data.FACTION_IDS:
        um = models.unit_model(f, "landing_craft")
        # unarmed since section 69: no turret
        assert um.turret is None and {"load1", "load2", "load3"} <= set(um.extras)
    empty = sb.unit_body("coalition", "landing_craft", 0.6)[0]
    full = sb.unit_body("coalition", "landing_craft", 0.6, 0, "+load3")[0]
    raid = sb.unit_body("raiders", "landing_craft", 0.6)[0]
    tanker = sb.unit_body("coalition", "oil_tanker", 0.6)[0]
    imgs = {pygame.image.tobytes(s, "RGBA") for s in (empty, full, raid, tanker)}
    assert len(imgs) == 4


def test_ability_state_and_sounds():
    from wasteland import sound
    assert sound._WEAPON_SOUND["boat_flak"] == "flak"
    w, boat, shore = _scene()
    vs = _vehicles(w, shore, ("heavy",))
    inf = _troops(w, shore, 3)
    w.cmd_board([u.id for u in vs + inf], boat.id)
    assert _load(w, boat, vs + inf)
    ps = w.ability_state(boat.id)["passengers"]
    assert ps["boat"] and ps["vehicles"] == 1 and ps["infantry"] == 3
    assert ps["slots"] == 7 and ps["capacity"] == 20 and ps["vehicle_capacity"] == 5
    assert "7/20" in boat.status_text()


def test_hud_shows_cargo_and_the_unload_button(app):  # noqa: F811
    from test_v9_front import abil, info, select
    g = app.top
    w = g.world
    hq = next(e for e in w.entities.values() if e.kind == "building" and e.owner == 0)
    boat = w.spawn_unit(0, "landing_craft", hq.x, hq.y + 6 * TILE)
    tank = w.spawn_unit(0, "heavy", hq.x + TILE, hq.y + 6 * TILE)
    sol = [w.spawn_unit(0, "soldier", hq.x - TILE, hq.y + 6 * TILE + i * 8) for i in range(2)]
    w.board(boat, tank)
    for s in sol:
        w.board(boat, s)
    select(app, [boat])
    lines = info(g, boat)
    assert any("CARGO 1 veh + 2 inf" in t and "6/20 slots" in t for t in lines), lines
    b = abil(g, "unload")
    assert b is not None
    assert "load" in g.renderer._body_variant(boat)
    # Alt + right-click UNLOAD AT is offered for a loaded boat
    assert g.input.unload_at_units() == [boat]
    # the UNLOAD button away from a shore refuses with a notice, nobody leaves
    w.boat_shore = lambda u: None               # (it lies on land here: pretend open water)
    w.drain_events()
    g.hud._click_ability(b, 1)
    assert len(boat.passengers) == 3
    assert any(e["type"] == "unload_failed" for e in w.drain_events())
