"""Section 69 (naval update 3): the Support Ship (Tanker / Constructor), Cannon Towers
in the water, Concrete Sea Walls, the unarmed Landing Craft, the Corvette's Mining /
Auxiliary module with a Longbow or Bastion on its stern, the mine reload price and the
Trophy System on ships."""
import json
import math

import pytest
from test_content_ui import app, bank  # noqa: F401

from tests.test_v45_naval import _scene, _to_harbor
from tests.test_v52_landing_craft import _scene as _shore_scene
from wasteland import data, saveload
from wasteland.mapgen import WATER
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def _run(w, seconds, until=None):
    for _ in range(int(seconds / SIM_DT)):
        w.update(SIM_DT)
        if until is not None and until():
            return True
    return until() if until is not None else True


def _constructor(fac="coalition"):
    """The naval scene (plus a factory) with its support ship in Constructor mode at
    the Main Dock."""
    w, hb, rig, ref, tk = _scene(fac)
    spot = next((x, y) for y in range(2, w.map.height - 4) for x in range(2, w.map.width - 4)
                if w.placement_problem(0, "vehicle_factory", x, y) == "")
    w.spawn_building(0, "vehicle_factory", *spot, complete=True)
    w._update_power()
    _to_harbor(w, hb, tk)
    assert w.cmd_tank_mode([tk.id], "constructor")
    return w, hb, rig, ref, tk


def _open_water(w, ship, near, n=1, rmin=2.0, rmax=9.0):
    """``n`` open water tiles (free all round) in ``ship``'s water body near ``near``."""
    comp = w.npf.component(*ship.tile())
    cx, cy = near
    out = []
    for r in range(int(rmin), int(rmax) + 1):
        for ty in range(cy - r, cy + r + 1):
            for tx in range(cx - r, cx + r + 1):
                if max(abs(tx - cx), abs(ty - cy)) != r:
                    continue
                if all(w.map.in_bounds(tx + dx, ty + dy) and w.map.tile(tx + dx, ty + dy) == WATER
                       and w.npf.passable(tx + dx, ty + dy)
                       and w.npf.component(tx + dx, ty + dy) == comp
                       and w.map.bridge_at(tx + dx, ty + dy) is None
                       for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                    if all(max(abs(tx - a), abs(ty - b)) > 2 for a, b in out):
                        out.append((tx, ty))
                        if len(out) == n:
                            return out
    pytest.skip("no open water near the ship")


def _corvette_at_shore(module="aux"):
    """A Corvette lying at a straight shore (the landing craft scene)."""
    w, boat, shore = _shore_scene()
    tx, ty = shore
    w.kill(boat)
    cv = w.spawn_unit(0, "corvette", (tx + 1.5) * TILE, (ty + 0.5) * TILE)
    cv.ship_module = module
    assert w.boat_shore(cv) is not None
    return w, cv, shore


def _board(w, cv, role, shore):
    tx, ty = shore
    v = w.spawn_unit(0, role, (tx - 3.5) * TILE, (ty + 0.5) * TILE)
    w.cmd_smart([v.id], cv.x, cv.y)
    assert v.order == "board_deck"
    assert _run(w, 25, lambda: cv.deck is not None)
    return v


# -- data ---------------------------------------------------------------------------
@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_data_names_prices_and_menus(fac):
    tk = data.unit_def(fac, "oil_tanker")
    assert tk.name == {"coalition": "Support Ship", "raiders": "Support Barge"}[fac]
    assert tk.mixed_capacity == 0 and tk.cargo_capacity == 1000 and tk.crane_ship_repair > 0
    ref = data.building_def(fac, "refinery")
    assert ref.water_free_unit is None and ref.naval_cost == 2500
    tower = data.building_def(fac, "cannon_tower")
    assert tower.water_mode == "dual" and tower.naval_cost == tower.cost + 300
    sw = data.building_def(fac, "sea_wall")
    assert sw.cost == 70 and sw.wall and sw.water_mode == "sea"
    assert data.building_def(fac, "concrete_wall").cost == 30
    assert data.construction_menu(fac, naval=True) == ("sea_oil_rig", "cannon_tower", "sea_wall")
    land = data.construction_menu(fac)
    assert "cannon_tower" in land and "sea_wall" not in land and "sea_oil_rig" not in land
    assert data.unit_def(fac, "landing_craft").weapons == ()
    if fac == "coalition":
        assert data.building_def(fac, "cannon_tower").naval_cost == 1000
        cv = data.unit_def(fac, "corvette")
        assert cv.cost == 1800 and "module" in cv.abilities
        up = data.UPGRADES[(fac, "trophy_system")]
        assert up.cost == 3000
        assert {"corvette", "oil_tanker", "landing_craft", "heavy"} <= set(up.roles)
        for r in ("corvette", "oil_tanker", "landing_craft"):
            assert not data.unit_def(fac, r).trophy.needs_fortified
    assert data.MINE_RELOAD_COST == 500


# -- 1. the refinery in the water gives no ship ------------------------------------------
def test_a_water_refinery_brings_no_ship():
    w, hb, rig, ref, tk = _scene()
    ships0 = {e.id for e in w.entities.values() if e.kind == "unit" and e.defn.naval}
    w.kill(ref)
    r = w.spawn_building(0, "refinery", ref.tx, ref.ty, complete=False)
    assert r.in_water
    w.complete_building(r)
    ships = {e.id for e in w.entities.values() if e.kind == "unit" and e.defn.naval}
    assert ships == ships0


# -- 2. Support Ship modes ----------------------------------------------------------------
def test_constructor_loads_no_oil_and_needs_an_empty_hold():
    w, hb, rig, ref, tk = _scene()
    _to_harbor(w, hb, tk)
    tk.cargo = 50.0
    w.drain_events()
    assert not w.cmd_tank_mode([tk.id], "constructor")
    assert any("Unload the oil first" in e.get("reason", "") for e in w.drain_events())
    tk.cargo = 0.0
    assert w.cmd_tank_mode([tk.id], "constructor") and tk.tank_mode == "mixed"
    assert tk.tank_capacity == 0 and tk.builds and tk.can_fix_buildings
    rig.stored_oil = 800.0
    w.cmd_tank_haul([tk.id], rig.id)
    assert tk.order != "tank"
    assert any("loads no oil" in e.get("reason", "") for e in w.drain_events())
    assert w.cmd_tank_mode([tk.id], "tanker") and tk.tank_mode == "transport"
    assert tk.tank_capacity == 1000 and not tk.builds


def test_an_old_mixed_save_with_oil_unloads_but_loads_no_more():
    w, hb, rig, ref, tk = _scene()
    tk.tank_mode, tk.cargo = "mixed", 300.0
    rig.stored_oil = 1000.0
    w.players[0].oil = 100.0                       # (room in the oil storage)
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    t2 = w2.get(tk.id)
    assert t2.tank_mode == "mixed" and t2.cargo == 300.0
    oil0 = w2.players[0].oil
    w2.cmd_tank_unload([t2.id], ref.id)
    assert _run(w2, 120, lambda: t2.cargo <= 0.0)
    assert w2.players[0].oil > oil0
    _run(w2, 10)
    assert t2.cargo == 0.0 and t2.order != "tank"


def test_constructor_builds_a_cannon_tower_in_the_water_for_1000():
    w, hb, rig, ref, tk = _constructor()
    (tx, ty), = _open_water(w, tk, tk.tile())
    dz = next(u for u in w.units_of(0) if u.role == "bulldozer")
    assert w.placement_problem(0, "cannon_tower", tx, ty, builder=dz) != ""     # no bulldozer
    assert w.placement_problem(0, "cannon_tower", tx, ty, builder=tk) == ""
    assert w.build_cost(0, "cannon_tower", tx, ty) == 1000
    oil0 = w.players[0].oil
    assert w.cmd_build(tk.id, "cannon_tower", tx, ty)
    assert w.players[0].oil == pytest.approx(oil0 - 1000)
    tower = next(b for b in w.buildings_of(0) if b.role == "cannon_tower")
    assert tower.in_water and not w.npf.passable(tx, ty)
    assert _run(w, 90, lambda: tower.complete)
    # the crane cannot build it on land, a bulldozer still can (700)
    land = next((x, y) for y in range(w.map.height) for x in range(w.map.width)
                if w.placement_problem(0, "cannon_tower", x, y, builder=dz) == "")
    assert w.placement_problem(0, "cannon_tower", *land, builder=tk) != ""
    assert w.build_cost(0, "cannon_tower", *land) == 700


def test_a_water_tower_shoots_ships_and_needs_power():
    w, hb, rig, ref, tk = _constructor()
    (tx, ty), = _open_water(w, tk, tk.tile())
    tower = w.spawn_building(0, "cannon_tower", tx, ty, complete=True)
    w._update_power()
    assert tower.in_water and tower.powered
    spot, = _open_water(w, tk, (tx, ty), rmin=4, rmax=7)
    enemy = w.spawn_unit(1, "oil_tanker", (spot[0] + 0.5) * TILE, (spot[1] + 0.5) * TILE)
    hp0 = enemy.hp
    _run(w, 8)
    assert enemy.hp < hp0 or not enemy.alive


def test_sea_wall_line_is_built_by_the_crane_and_blocks_ships():
    w, hb, rig, ref, tk = _constructor()
    (cx, cy), = _open_water(w, tk, tk.tile(), rmin=3)
    cells = [(cx - 1, cy), (cx, cy), (cx + 1, cy)]
    dz = next(u for u in w.units_of(0) if u.role == "bulldozer")
    assert w.cmd_build_wall([dz.id], cells, role="sea_wall") == 0      # bulldozers cannot
    oil0 = w.players[0].oil
    assert w.cmd_build_wall([tk.id], cells) == 3                        # the crane's default
    assert w.players[0].oil == pytest.approx(oil0 - 210)
    walls = [b for b in w.buildings_of(0) if b.role == "sea_wall"]
    assert len(walls) == 3 and all(b.in_water for b in walls)
    assert all(not w.npf.passable(x, y) for x, y in cells)
    assert _run(w, 60, lambda: all(b.complete for b in walls))
    assert len(w.wall_links(walls[1])) == 2
    # the enemy can shoot it
    w.damage(walls[0], 50.0, by_pid=1)
    assert walls[0].hp < walls[0].max_hp


def test_the_constructor_repairs_own_ships_near_it_for_oil():
    w, hb, rig, ref, tk = _constructor()
    w.kill(hb)                                     # (no Main Dock repair meanwhile)
    spot, = _open_water(w, tk, tk.tile(), rmin=2, rmax=6)
    other = w.spawn_unit(0, "corvette", tk.x, tk.y)
    other.x, other.y = tk.x + 1.5 * TILE, tk.y
    if not w.npf.passable(*other.tile()):
        other.x, other.y = (spot[0] + 0.5) * TILE, (spot[1] + 0.5) * TILE
        tk.x, tk.y = other.x - 1.5 * TILE, other.y
    other.hp = other.max_hp * 0.5
    tk.hp = tk.max_hp * 0.5
    oil0 = w.players[0].oil
    _run(w, 4)
    assert other.hp > other.max_hp * 0.5 + 40          # ~15 hp/s
    assert tk.hp == pytest.approx(tk.max_hp * 0.5)       # not itself
    assert w.players[0].oil < oil0
    assert tk.crane_fix_ids == (other.id,)
    w.cmd_tank_mode([tk.id], "tanker")                   # (refused: not at the dock now)
    tk.tank_mode = "transport"
    hp1 = other.hp
    _run(w, 2)
    assert other.hp == pytest.approx(hp1)


# -- 5. the Landing Craft is unarmed ---------------------------------------------------------
def test_landing_craft_has_no_gun():
    w, boat, shore = _shore_scene()
    assert not boat.weapons and not boat.armed


# -- 6. the Corvette's module --------------------------------------------------------------
def test_module_switches_only_at_the_main_dock_and_aux_lays_no_mines():
    w, hb, rig, ref, tk = _scene()
    w.players[0].upgrades.append("sea_mines")
    cv = w.spawn_unit(0, "corvette", tk.x, tk.y)
    cv.x, cv.y = hb.x + 40 * TILE, hb.y + 40 * TILE
    w.drain_events()
    assert not w.cmd_ship_module([cv.id], "aux")
    assert any("Main Dock" in e.get("reason", "") for e in w.drain_events())
    _to_harbor(w, hb, cv)
    assert w.cmd_ship_module([cv.id], "aux") and cv.ship_module == "aux"
    ok, reason = w.can_lay_mine(cv)
    assert not ok and "Auxiliary" in reason
    cv.deck = w.spawn_unit(0, "heavy", cv.x, cv.y)
    w.entities.pop(cv.deck.id)
    assert not w.cmd_ship_module([cv.id], "mining")      # a tank on deck
    cv.deck = None
    assert w.cmd_ship_module([cv.id], "mining") and w.can_lay_mine(cv)[0]


def test_a_longbow_boards_at_the_shore_and_lends_its_rockets():
    w, cv, shore = _corvette_at_shore()
    v = _board(w, cv, "rocket_truck", shore)
    assert v.id not in w.entities and v.carried_by == cv.id
    ids = [x.id for x in cv.weapons]
    assert ids == ["corvette_cannon", "tank_rocket_aa", "tank_rocket_dz_ground"]
    heli = w.spawn_unit(1, "light_heli", cv.x + 5 * TILE, cv.y)
    assert cv.can_attack(heli)                           # AA
    tank = w.spawn_unit(1, "heavy", cv.x, cv.y + 4 * TILE)
    assert any(x.id == "corvette_cannon" for x in cv.weapons if cv.weapon_hits(x, tank))
    dz = data.WEAPONS["tank_rocket_dz_ground"]
    assert not cv.weapon_hits(dz, tank)                  # only designated ground targets
    w.is_designated = lambda tid, pid: tid == tank.id
    assert cv.weapon_hits(dz, tank)
    assert cv.weapon_reach(w, dz, tank) > cv.weapon_reach(w, data.WEAPONS["corvette_cannon"],
                                                          tank) * 1.2
    assert cv.mark_range(dz) == 0.0
    # a second tank is refused, the deck holds one
    w.drain_events()
    v2 = w.spawn_unit(0, "heavy", v.x, v.y)
    w.cmd_smart([v2.id], cv.x, cv.y)
    assert v2.order != "board_deck"


def test_a_bastion_gives_a_second_cannon_and_comes_back_unchanged():
    w, cv, shore = _corvette_at_shore()
    tx, ty = shore
    v = w.spawn_unit(0, "heavy", (tx - 3.5) * TILE, (ty + 0.5) * TILE)
    v.hp, v.kills, v.veterancy = 500.0, 4, 1
    w.cmd_smart([v.id], cv.x, cv.y)
    assert _run(w, 25, lambda: cv.deck is v)
    assert [x.id for x in cv.weapons] == ["corvette_cannon", "heavy_cannon"]
    _run(w, 3)
    assert w.cmd_unload_here([cv.id]) == 1
    assert cv.deck is None and [x.id for x in cv.weapons] == ["corvette_cannon"]
    out = w.get(v.id)
    assert out is v and v.hp == 500.0 and v.veterancy == 1 and v.kills == 4
    assert w.pf.passable(*v.tile())


def test_unload_away_from_shore_is_refused_and_alt_click_sails_there():
    w, cv, shore = _corvette_at_shore()
    v = _board(w, cv, "heavy", shore)
    tx, ty = shore
    cv.x += 4 * TILE                                    # out on the water
    assert w.boat_shore(cv) is None
    w.drain_events()
    assert w.cmd_unload_here([cv.id]) == 0 and cv.deck is v
    assert any(e["type"] == "unload_failed" for e in w.drain_events())
    w.cmd_unload([cv.id], (tx - 1.5) * TILE, (ty + 0.5) * TILE)
    assert cv.order == "deck_unload"
    assert _run(w, 40, lambda: cv.deck is None)
    assert w.get(v.id) is v


def test_the_tank_goes_down_with_the_corvette():
    w, cv, shore = _corvette_at_shore()
    v = _board(w, cv, "rocket_truck", shore)
    lost0 = w.players[0].stats["units_lost"]
    w.kill(cv, 1)
    assert not v.alive and w.get(v.id) is None
    assert w.players[0].stats["units_lost"] == lost0 + 2


def test_save_round_trip_with_a_loaded_corvette(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    w, cv, shore = _corvette_at_shore()
    v = _board(w, cv, "rocket_truck", shore)
    v_hp = v.hp
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    saveload.validate_world(w2)
    c2 = w2.get(cv.id)
    assert c2.ship_module == "aux" and c2.deck.role == "rocket_truck"
    assert c2.deck.hp == v_hp and c2.deck.carried_by == c2.id
    assert [x.id for x in c2.weapons] == [x.id for x in cv.weapons]
    assert v.id in {e.id for e in w2._all_entities()}
    assert json.dumps(w2.to_dict(), sort_keys=True) == json.dumps(d, sort_keys=True)
    # identical play on after the load
    _run(w, 3)
    _run(w2, 3)
    assert json.dumps(w2.to_dict(), sort_keys=True) == json.dumps(w.to_dict(), sort_keys=True)
    path = saveload.save_game(str(tmp_path / "deck.sav"), w)
    assert saveload.load_game(path)[0].get(cv.id).deck is not None


def test_support_ship_modes_round_trip():
    w, hb, rig, ref, tk = _constructor()
    other = w.spawn_unit(0, "oil_tanker", tk.x, tk.y)
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    assert w2.get(tk.id).tank_mode == "mixed" and w2.get(other.id).tank_mode == "transport"
    assert w2.get(tk.id).builds and not w2.get(other.id).builds
    # an old save without the module key: Mining
    cv = w.spawn_unit(0, "corvette", tk.x, tk.y)
    d = json.loads(json.dumps(w.to_dict()))
    for e in d["entities"]:
        e.pop("ship_module", None)
    assert World.from_dict(d).get(cv.id).ship_module == "mining"


# -- mine reload price -----------------------------------------------------------------
def test_a_mine_reload_costs_500_and_waits_without_oil():
    w, hb, rig, ref, tk = _scene()
    cv = w.spawn_unit(0, "corvette", tk.x, tk.y)
    _to_harbor(w, hb, cv)
    cv.mines = 1
    w.players[0].oil = 700.0
    _run(w, data.MINE_RELOAD_TIME + 0.3)
    assert cv.mines == 2 and w.players[0].oil == pytest.approx(200.0, abs=30)
    _run(w, data.MINE_RELOAD_TIME * 2)
    assert cv.mines == 2                              # no oil: it waits
    w.players[0].oil += 1000.0
    _run(w, 0.5)
    assert cv.mines == 3


# -- 7. the Trophy System on ships ------------------------------------------------------
@pytest.mark.parametrize("role", ["corvette", "oil_tanker", "landing_craft"])
def test_trophy_protects_ships_without_fortify(role):
    w, boat, shore = _shore_scene()
    ship = w.spawn_unit(0, role, boat.x, boat.y + 3 * TILE)
    w.players[0].upgrades.append("trophy_system")
    w.apply_upgrades(ship)
    assert w.ability_unlocked(0, role, "trophy")
    shooter = w.spawn_unit(1, "rocket_soldier", ship.x + 6 * TILE, ship.y)
    w.fire(shooter, data.WEAPONS[shooter.defn.weapons[0]], ship)
    assert any(pr.kind == "rocket" for pr in w.projectiles)
    w.drain_events()
    _run(w, 2.0)
    assert any(e["type"] == "intercept" and e["id"] == ship.id for e in w.drain_events())
    assert ship.trophy_cd > 0.0 or ship.hp == ship.max_hp


# -- 9. AI: it trains its own first support ship -------------------------------------
def test_the_ai_trains_its_first_support_ship_itself():
    from tests.test_v58_ai_sea_oil import sea_scene, PID
    w, ai, hb, ref, tanker = sea_scene()
    w.kill(tanker)
    ai._sync_sea_tankers()
    ai.sea_next_t = 0.0
    w.players[PID].oil = 5000.0
    queued = lambda r: sum(1 for b in w.buildings_of(PID) for q in b.queue if q["role"] == r)
    free = lambda r: hb if not hb.queue else None
    ai._train_sea_tankers(0.0, False, queued, free)
    assert queued("oil_tanker") == 1
    # the first one is saved for
    hb.queue.clear()
    w.players[PID].oil = 100.0
    assert ai._train_sea_tankers(0.0, False, queued, free) is True


# -- 10. front end --------------------------------------------------------------------
def test_models_show_crane_launcher_turret_and_sea_wall(bank):  # noqa: F811
    from wasteland import models
    for f in ("coalition", "raiders"):
        tk = models.unit_model(f, "oil_tanker")
        assert "crane" in tk.variants
        lc = models.unit_model(f, "landing_craft")
        assert lc.turret is None
        assert bank.building(f, "sea_wall")[0].get_width() > 10
        assert bank.wall(f, models.WALL_EW, "complete", sea=True)[0].get_width() > 10
    cv = models.unit_model("coalition", "corvette")
    assert {"vls", "turret2"} <= set(cv.variants) and "trophy" in cv.extras
    a = bank.unit_body("coalition", "corvette", 0.3, 0, "vls")[0]
    b = bank.unit_body("coalition", "corvette", 0.3, 0, "turret2")[0]
    c = bank.unit_body("coalition", "corvette", 0.3)[0]
    import pygame
    assert pygame.image.tobytes(a, "RGBA") != pygame.image.tobytes(c, "RGBA")
    assert pygame.image.tobytes(b, "RGBA") != pygame.image.tobytes(c, "RGBA")


def test_hud_mode_buttons_crane_menu_and_variants(app):  # noqa: F811
    from test_v9_front import abil, info, select
    g = app.top
    w = g.world
    hq = next(e for e in w.entities.values() if e.kind == "building" and e.owner == 0)
    tk = w.spawn_unit(0, "oil_tanker", hq.x, hq.y + 6 * TILE)
    select(app, [tk])
    b = abil(g, "shipmode")
    assert b is not None and b.name == "TANKER"
    assert "Main Dock" in b.reason
    assert any("Mode: Tanker" in t for t in info(g, tk))
    tk.tank_mode = "mixed"
    select(app, [tk])
    assert abil(g, "shipmode").name == "CONSTRUCTOR"
    assert g.renderer._body_variant(tk).startswith("crane")
    assert g.hud._construction_menu() == ("sea_oil_rig", "cannon_tower", "sea_wall")
    cv = w.spawn_unit(0, "corvette", hq.x + 2 * TILE, hq.y + 6 * TILE)
    select(app, [cv])
    m = abil(g, "module")
    assert m is not None and m.name == "MINING" and abil(g, "mine") is not None
    cv.ship_module = "aux"
    v = w.spawn_unit(0, "rocket_truck", cv.x, cv.y)
    w.deck_load(cv, v)
    select(app, [cv])
    assert abil(g, "module").name == "AUXILIARY" and abil(g, "mine") is None
    assert abil(g, "unload") is not None
    assert g.renderer._body_variant(cv).startswith("vls")
    assert any("Longbow" in t and "stern" in t for t in info(g, cv))
    assert g.input.unload_at_units() == [cv]
